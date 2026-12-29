"""Deterministic FunctionGemma-270M-IT FSM logit mask for Project Biscuit.

Guarantees 100% syntactically valid tool calls for our 5 Echo Dot tools
(``set_ring_light``, ``get_device_telemetry``, ``get_weather``, ``calculate``,
``get_time``) whenever ``<start_function_call>`` (48) is emitted:
- Exact ``call:<tool_name>{<keys>:<typed_values>}<end_function_call>`` syntax
- Allows argument keys in either sorted OR unsorted order, rejects duplicates & unknowns
- Enforces required keys before ``}``
- Enforces enum values (patterns, directions, weather units)
- Enforces safe numeric syntax & bounds (brightness 15..100, speed 0.35..3.0)
- Rejects unescaped quotes and raw control characters inside ``<escape>...<escape>``
- Cleanly allows ``<start_function_response>`` (50), ``<end_of_turn>`` (106), or
  ``<eos>`` (1) immediately after ``<end_function_call>`` (49).

Works with NumPy arrays and PyTorch tensors (lazy check; zero torch import cost).
Designed to mirror cleanly in C using a first-character token bucket table.
"""

from __future__ import annotations

import json
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, FrozenSet, List, Mapping, Optional, Sequence, Set, Tuple, Union

import numpy as np

from .tools_spec import (
    BRIGHTNESS_MAX,
    BRIGHTNESS_MIN,
    FUNCTION_GEMMA_SPECIAL_TOKENS,
    SPEED_MAX,
    SPEED_MIN,
    TOK_EFC,
    TOK_ESC,
    TOK_SFC,
    VALID_DIRECTIONS,
    VALID_PATTERNS,
    VALID_WEATHER_UNITS,
)

# Tool grammar definitions:
# arg_type in {"int_brightness", "float_speed", "color", "enum", "weather_loc", "math_expr", "tz"}
_TOOL_ARGS: Dict[str, Dict[str, Tuple[str, Optional[Tuple[str, ...]]]]] = {
    "set_ring_light": {
        "brightness": ("int_brightness", None),
        "color": ("color", None),
        "direction": ("enum", VALID_DIRECTIONS),
        "pattern": ("enum", VALID_PATTERNS),
        "speed": ("float_speed", None),
    },
    "get_device_telemetry": {},
    "get_weather": {
        "location": ("weather_loc", None),
        "units": ("enum", VALID_WEATHER_UNITS),
    },
    "calculate": {
        "expression": ("math_expr", None),
    },
    "get_time": {
        "timezone": ("tz", None),
    },
}

_TOOL_REQUIRED: Dict[str, FrozenSet[str]] = {
    "set_ring_light": frozenset(),
    "get_device_telemetry": frozenset(),
    "get_weather": frozenset({"location"}),
    "calculate": frozenset({"expression"}),
    "get_time": frozenset({"timezone"}),
}

_TOOL_NAMES: Tuple[str, ...] = tuple(sorted(_TOOL_ARGS.keys()))

_MATH_ALLOWED_CHARS = frozenset("0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ+-*/().,% ^×÷−")
_TZ_ALLOWED_CHARS = frozenset("0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ_/+ -")
_COLOR_NAME_CHARS = frozenset("abcdefghijklmnopqrstuvwxyz_")
_HEX_CHARS = frozenset("0123456789abcdefABCDEF")
_LOC_FORBIDDEN_CHARS = frozenset('"\'\\{}\n\r\t<>')
_COLOR_MAX_LEN = 20
_LOC_MAX_LEN = 64
_MATH_MAX_LEN = 96
_TZ_MAX_LEN = 48

_BYTE_FALLBACK_RE = re.compile(r"^<0x([0-9A-Fa-f]{2})>$")

# Canonical state tuples for fast memoization
# ("OUTSIDE",)
# ("CALL_PREFIX", prefix_progress_int)               # matching "call:"
# ("TOOL_NAME", partial_name)
# ("OBJ_OPEN", tool_name)                            # expecting "{"
# ("ARG_START_OR_END", tool_name, used_keys_fs)      # expecting key or "}"
# ("ARG_AFTER_COMMA", tool_name, used_keys_fs)       # expecting key only (no "}")
# ("KEY", tool_name, used_keys_fs, partial_key)      # matching arg key
# ("COLON", tool_name, used_keys_fs, key)            # expecting ":"
# ("VAL_START", tool_name, used_keys_fs, key)        # expecting value start
# ("VAL_INT", tool_name, used_keys_fs, key, digits)  # brightness int
# ("VAL_FLT", tool_name, used_keys_fs, key, num_str) # speed float
# ("VAL_STR", tool_name, used_keys_fs, key, text)    # inside <escape>...<escape>
# ("AFTER_VAL", tool_name, used_keys_fs)             # expecting "," or "}"
# ("EXPECT_EFC",)                                    # expecting <end_function_call>
# ("AFTER_EFC",)                                     # expecting stop token (50, 106, 1) [or 48 if multi]
# ("DONE",)

_State = Tuple[Any, ...]


def _brightness_prefix_ok(digits: str) -> bool:
    if not digits or not digits.isdigit():
        return False
    if len(digits) > 3:
        return False
    if digits.startswith("0"):
        return False
    if len(digits) == 1:
        return True  # '1'..'9' can extend to 15..99 or 100
    if len(digits) == 2:
        val = int(digits)
        return 10 <= val <= 99  # '10' can extend to '100'
    return int(digits) == BRIGHTNESS_MAX


def _brightness_complete_ok(digits: str) -> bool:
    return bool(digits) and digits.isdigit() and not digits.startswith("0") and (
        BRIGHTNESS_MIN <= int(digits) <= BRIGHTNESS_MAX
    )


def _speed_prefix_ok(s: str) -> bool:
    if not s:
        return False
    if s.count(".") > 1:
        return False
    if s.startswith("."):
        return False
    if "." in s:
        ip, fp = s.split(".", 1)
        if not ip.isdigit() or not (fp == "" or fp.isdigit()):
            return False
        if len(ip) != 1 or len(fp) > 3:
            return False
        iv = int(ip)
        if iv > 3:
            return False
        if iv == 3:
            return all(ch == "0" for ch in fp)
        if iv == 0:
            if len(fp) >= 1 and int(fp[0]) < 3:
                return False
            if len(fp) >= 2 and int(fp[:2]) < 35:
                return False
        return True
    # Integer prefix only
    return len(s) == 1 and s in "0123"


def _speed_complete_ok(s: str) -> bool:
    if not s or s.endswith(".") or not _speed_prefix_ok(s):
        return False
    try:
        val = float(s)
    except ValueError:
        return False
    return SPEED_MIN <= val <= SPEED_MAX


def _color_char_ok(partial: str, ch: str) -> bool:
    if len(partial) >= _COLOR_MAX_LEN:
        return False
    if not partial:
        return ch == "#" or ch in _COLOR_NAME_CHARS
    if partial.startswith("#"):
        return len(partial) < 7 and ch in _HEX_CHARS
    return ch in _COLOR_NAME_CHARS


def _color_complete_ok(s: str) -> bool:
    if not s:
        return False
    if s.startswith("#"):
        return len(s) in (4, 7) and all(c in _HEX_CHARS for c in s[1:])
    return len(s) >= 2 and all(c in _COLOR_NAME_CHARS for c in s)


def _step_string_char(arg_type: str, enum_vals: Optional[Tuple[str, ...]], text: str, ch: str) -> bool:
    if arg_type == "enum":
        assert enum_vals is not None
        nxt = text + ch
        return any(ev.startswith(nxt) for ev in enum_vals)
    if arg_type == "color":
        return _color_char_ok(text, ch)
    if arg_type == "weather_loc":
        if len(text) >= _LOC_MAX_LEN or ch in _LOC_FORBIDDEN_CHARS or ord(ch) < 32:
            return False
        if not text and ch == " ":
            return False
        return True
    if arg_type == "math_expr":
        if len(text) >= _MATH_MAX_LEN or ch not in _MATH_ALLOWED_CHARS:
            return False
        if not text and ch == " ":
            return False
        return True
    if arg_type == "tz":
        if len(text) >= _TZ_MAX_LEN or ch not in _TZ_ALLOWED_CHARS:
            return False
        if not text and ch == " ":
            return False
        return True
    return False


def _complete_string_ok(arg_type: str, enum_vals: Optional[Tuple[str, ...]], text: str) -> bool:
    if arg_type == "enum":
        assert enum_vals is not None
        return text in enum_vals
    if arg_type == "color":
        return _color_complete_ok(text)
    if arg_type in ("weather_loc", "math_expr", "tz"):
        return bool(text.strip())
    return False


class FunctionGemmaFSM:
    """Deterministic token-level FSM mask for FunctionGemma's 5 Echo Dot tools."""

    def __init__(
        self,
        vocab_pieces: Sequence[str],
        *,
        special_ids: Optional[Mapping[str, int]] = None,
        allow_multiple_calls: bool = False,
        atomic_ids: Optional[FrozenSet[int]] = None,
    ) -> None:
        self.vocab_size = len(vocab_pieces)
        self.allow_multiple_calls = bool(allow_multiple_calls)
        spec = dict(FUNCTION_GEMMA_SPECIAL_TOKENS)
        if special_ids:
            spec.update(special_ids)

        self.eos_id = spec["<eos>"]
        self.sfc_id = spec["<start_function_call>"]
        self.efc_id = spec["<end_function_call>"]
        self.sfr_id = spec["<start_function_response>"]
        self.esc_id = spec["<escape>"]
        self.eot_id = spec["<end_of_turn>"]

        self._special_id_set: FrozenSet[int] = (
            atomic_ids
            if atomic_ids is not None
            else frozenset(
                tid
                for name, tid in spec.items()
                if 0 <= tid < self.vocab_size
            )
        )

        # Decode SentencePiece '▁' -> ' ' for grammar stepping; exclude control/byte-fallback tokens
        self._pieces: List[str] = []
        self._first_char_buckets: Dict[str, List[int]] = defaultdict(list)
        for tid, raw_piece in enumerate(vocab_pieces):
            if tid in self._special_id_set or _BYTE_FALLBACK_RE.match(raw_piece):
                self._pieces.append("")
                continue
            dec = raw_piece.replace("▁", " ")
            self._pieces.append(dec)
            if dec:
                self._first_char_buckets[dec[0]].append(tid)

        # Cache per-state allowed token ID lists for fast repeated eval/rollout steps
        self._allowed_cache: Dict[_State, List[int]] = {}
        self._open_str_cache: Dict[Tuple[str, bool], List[int]] = {}
        self.state: _State = ("OUTSIDE",)

    @classmethod
    def from_tokenizer_json(
        cls,
        src: Union[str, Path, Mapping[str, Any]],
        *,
        allow_multiple_calls: bool = False,
    ) -> "FunctionGemmaFSM":
        data = json.loads(Path(src).read_text(encoding="utf-8")) if isinstance(src, (str, Path)) else src
        vocab: Mapping[str, int] = data["model"]["vocab"]
        pieces = [""] * len(vocab)
        for p, tid in vocab.items():
            pieces[tid] = p
        return cls(pieces, allow_multiple_calls=allow_multiple_calls)

    @classmethod
    def from_bsct_tokenizer(
        cls,
        bsct_tok: Any,
        *,
        allow_multiple_calls: bool = False,
    ) -> "FunctionGemmaFSM":
        pieces = [bsct_tok.piece_str(i) for i in range(bsct_tok.vocab_size)]
        return cls(pieces, allow_multiple_calls=allow_multiple_calls)

    @classmethod
    def from_hf_tokenizer(
        cls,
        hf_tok: Any,
        *,
        allow_multiple_calls: bool = False,
    ) -> "FunctionGemmaFSM":
        vocab = hf_tok.get_vocab()
        max_id = max(vocab.values()) + 1
        pieces = [""] * max_id
        for p, tid in vocab.items():
            pieces[tid] = p
        return cls(pieces, allow_multiple_calls=allow_multiple_calls)

    def reset(self) -> None:
        self.state = ("OUTSIDE",)

    def clone(self) -> "FunctionGemmaFSM":
        other = object.__new__(FunctionGemmaFSM)
        other.vocab_size = self.vocab_size
        other.allow_multiple_calls = self.allow_multiple_calls
        other.eos_id = self.eos_id
        other.sfc_id = self.sfc_id
        other.efc_id = self.efc_id
        other.sfr_id = self.sfr_id
        other.esc_id = self.esc_id
        other.eot_id = self.eot_id
        other._special_id_set = self._special_id_set
        other._pieces = self._pieces
        other._first_char_buckets = self._first_char_buckets
        other._allowed_cache = self._allowed_cache
        other._open_str_cache = self._open_str_cache
        other.state = self.state
        return other

    # ------------------------------------------------------------------
    # State transition engine (atomic token OR single decoded character)
    # ------------------------------------------------------------------

    def _step_special(self, st: _State, tid: int) -> Optional[_State]:
        kind = st[0]
        if kind == "OUTSIDE":
            if tid == self.sfc_id:
                return ("CALL_PREFIX", 0)
            return st
        if kind == "AFTER_EFC":
            if tid in (self.sfr_id, self.eot_id, self.eos_id):
                return ("DONE",)
            if self.allow_multiple_calls and tid == self.sfc_id:
                return ("CALL_PREFIX", 0)
            return None
        if kind == "EXPECT_EFC":
            return ("AFTER_EFC",) if tid == self.efc_id else None
        if kind == "VAL_START":
            _, tname, used, key = st
            arg_type, _ = _TOOL_ARGS[tname][key]
            if arg_type in ("color", "enum", "weather_loc", "math_expr", "tz") and tid == self.esc_id:
                return ("VAL_STR", tname, used, key, "")
            return None
        if kind == "VAL_STR":
            _, tname, used, key, text = st
            arg_type, enum_vals = _TOOL_ARGS[tname][key]
            if tid == self.esc_id and _complete_string_ok(arg_type, enum_vals, text):
                return ("AFTER_VAL", tname, used | {key})
            return None
        return None

    def _step_char(self, st: _State, ch: str) -> Optional[_State]:
        kind = st[0]
        if kind == "CALL_PREFIX":
            idx = st[1]
            target = "call:"
            if idx < len(target) and ch == target[idx]:
                nxt = idx + 1
                return ("TOOL_NAME", "") if nxt == len(target) else ("CALL_PREFIX", nxt)
            return None

        if kind == "TOOL_NAME":
            partial = st[1] + ch
            if any(name.startswith(partial) for name in _TOOL_NAMES):
                if partial in _TOOL_ARGS:
                    return ("OBJ_OPEN", partial)
                return ("TOOL_NAME", partial)
            return None

        if kind == "OBJ_OPEN":
            tname = st[1]
            if ch == "{":
                return ("ARG_START_OR_END", tname, frozenset())
            return None

        if kind in ("ARG_START_OR_END", "ARG_AFTER_COMMA"):
            tname, used = st[1], st[2]
            if kind == "ARG_START_OR_END" and ch == "}":
                if _TOOL_REQUIRED[tname].issubset(used):
                    return ("EXPECT_EFC",)
                return None
            remaining = [k for k in _TOOL_ARGS[tname] if k not in used]
            if any(k.startswith(ch) for k in remaining):
                if ch in remaining:
                    return ("COLON", tname, used, ch)
                return ("KEY", tname, used, ch)
            return None

        if kind == "KEY":
            tname, used, partial = st[1], st[2], st[3] + ch
            remaining = [k for k in _TOOL_ARGS[tname] if k not in used]
            if any(k.startswith(partial) for k in remaining):
                if partial in remaining:
                    return ("COLON", tname, used, partial)
                return ("KEY", tname, used, partial)
            return None

        if kind == "COLON":
            _, tname, used, key = st
            return ("VAL_START", tname, used, key) if ch == ":" else None

        if kind == "VAL_START":
            _, tname, used, key = st
            arg_type, _ = _TOOL_ARGS[tname][key]
            if arg_type == "int_brightness" and _brightness_prefix_ok(ch):
                return ("VAL_INT", tname, used, key, ch)
            if arg_type == "float_speed" and _speed_prefix_ok(ch):
                return ("VAL_FLT", tname, used, key, ch)
            return None

        if kind == "VAL_INT":
            _, tname, used, key, digits = st
            if ch.isdigit() and _brightness_prefix_ok(digits + ch):
                return ("VAL_INT", tname, used, key, digits + ch)
            if _brightness_complete_ok(digits):
                new_used = used | {key}
                if ch == "}":
                    if _TOOL_REQUIRED[tname].issubset(new_used):
                        return ("EXPECT_EFC",)
                    return None
                if ch == "," and len(new_used) < len(_TOOL_ARGS[tname]):
                    return ("ARG_AFTER_COMMA", tname, new_used)
            return None

        if kind == "VAL_FLT":
            _, tname, used, key, num_str = st
            if (ch.isdigit() or ch == ".") and _speed_prefix_ok(num_str + ch):
                return ("VAL_FLT", tname, used, key, num_str + ch)
            if _speed_complete_ok(num_str):
                new_used = used | {key}
                if ch == "}":
                    if _TOOL_REQUIRED[tname].issubset(new_used):
                        return ("EXPECT_EFC",)
                    return None
                if ch == "," and len(new_used) < len(_TOOL_ARGS[tname]):
                    return ("ARG_AFTER_COMMA", tname, new_used)
            return None

        if kind == "VAL_STR":
            _, tname, used, key, text = st
            arg_type, enum_vals = _TOOL_ARGS[tname][key]
            if _step_string_char(arg_type, enum_vals, text, ch):
                return ("VAL_STR", tname, used, key, text + ch)
            return None

        if kind == "AFTER_VAL":
            _, tname, used = st
            if ch == "}":
                return ("EXPECT_EFC",) if _TOOL_REQUIRED[tname].issubset(used) else None
            if ch == "," and len(used) < len(_TOOL_ARGS[tname]):
                return ("ARG_AFTER_COMMA", tname, used)
            return None

        return None

    def _allowed_first_chars(self, st: _State) -> Optional[Set[str]]:
        """Conservative superset of legal next characters for fast bucket filtering."""
        kind = st[0]
        if kind == "CALL_PREFIX":
            return {"call:"[st[1]]}
        if kind == "TOOL_NAME":
            p = st[1]
            return {name[len(p)] for name in _TOOL_NAMES if name.startswith(p) and len(name) > len(p)}
        if kind == "OBJ_OPEN":
            return {"{"}
        if kind in ("ARG_START_OR_END", "ARG_AFTER_COMMA"):
            tname, used = st[1], st[2]
            chars = {k[0] for k in _TOOL_ARGS[tname] if k not in used}
            if kind == "ARG_START_OR_END" and _TOOL_REQUIRED[tname].issubset(used):
                chars.add("}")
            return chars
        if kind == "KEY":
            tname, used, partial = st[1], st[2], st[3]
            return {
                k[len(partial)]
                for k in _TOOL_ARGS[tname]
                if k not in used and k.startswith(partial) and len(k) > len(partial)
            }
        if kind == "COLON":
            return {":"}
        if kind == "VAL_START":
            _, tname, _, key = st
            arg_type, _ = _TOOL_ARGS[tname][key]
            if arg_type == "int_brightness":
                return set("123456789")
            if arg_type == "float_speed":
                return set("0123")
            return set()  # string values must open with <escape> special token
        if kind == "VAL_INT":
            _, tname, used, key, digits = st
            chars = {d for d in "0123456789" if _brightness_prefix_ok(digits + d)}
            if _brightness_complete_ok(digits):
                new_used = used | {key}
                if _TOOL_REQUIRED[tname].issubset(new_used):
                    chars.add("}")
                if len(new_used) < len(_TOOL_ARGS[tname]):
                    chars.add(",")
            return chars
        if kind == "VAL_FLT":
            _, tname, used, key, num_str = st
            chars = {d for d in "0123456789." if _speed_prefix_ok(num_str + d)}
            if _speed_complete_ok(num_str):
                new_used = used | {key}
                if _TOOL_REQUIRED[tname].issubset(new_used):
                    chars.add("}")
                if len(new_used) < len(_TOOL_ARGS[tname]):
                    chars.add(",")
            return chars
        if kind == "VAL_STR":
            _, tname, _, key, text = st
            arg_type, enum_vals = _TOOL_ARGS[tname][key]
            if arg_type == "enum":
                assert enum_vals is not None
                return {ev[len(text)] for ev in enum_vals if ev.startswith(text) and len(ev) > len(text)}
            if arg_type == "color":
                if len(text) >= _COLOR_MAX_LEN:
                    return set()
                if not text:
                    return {"#"} | set(_COLOR_NAME_CHARS)
                if text.startswith("#"):
                    return set(_HEX_CHARS) if len(text) < 7 else set()
                return set(_COLOR_NAME_CHARS)
            if arg_type == "math_expr":
                return set(_MATH_ALLOWED_CHARS) if len(text) < _MATH_MAX_LEN else set()
            if arg_type == "tz":
                return set(_TZ_ALLOWED_CHARS) if len(text) < _TZ_MAX_LEN else set()
            if arg_type == "weather_loc":
                if len(text) >= _LOC_MAX_LEN:
                    return set()
                return None  # scan all non-special tokens lazily (only for open city names)
            return set()
        if kind == "AFTER_VAL":
            _, tname, used = st
            chars: Set[str] = set()
            if _TOOL_REQUIRED[tname].issubset(used):
                chars.add("}")
            if len(used) < len(_TOOL_ARGS[tname]):
                chars.add(",")
            return chars
        return set()

    def _advance_token_from(self, st: _State, tid: int) -> Optional[_State]:
        if tid in self._special_id_set:
            return self._step_special(st, tid)
        piece = self._pieces[tid]
        if not piece:
            return None
        cur = st
        for ch in piece:
            nxt = self._step_char(cur, ch)
            if nxt is None:
                return None
            cur = nxt
        return cur

    def feed_token(self, token_id: int) -> None:
        """Advance FSM state after emitting/selecting ``token_id``."""
        tid = int(token_id)
        if self.state[0] == "OUTSIDE":
            if tid == self.sfc_id:
                self.state = ("CALL_PREFIX", 0)
            return
        if self.state[0] == "DONE":
            return
        nxt = self._advance_token_from(self.state, tid)
        if nxt is not None:
            self.state = nxt
        else:
            # Defensive fallback when feeding unconstrained/external tokens
            self.state = ("DONE",)

    def allowed_token_ids(self) -> Optional[List[int]]:
        """Return allowed token IDs for current state, or ``None`` if unrestricted."""
        st = self.state
        if st[0] == "OUTSIDE":
            return None
        if st[0] == "DONE":
            return [tid for tid in (self.eot_id, self.eos_id, self.sfr_id) if 0 <= tid < self.vocab_size]

        if st[0] == "VAL_STR":
            _, tname, used, key, text = st
            arg_type, _ = _TOOL_ARGS[tname][key]
            if arg_type in ("weather_loc", "math_expr", "tz"):
                max_len = {"weather_loc": _LOC_MAX_LEN, "math_expr": _MATH_MAX_LEN, "tz": _TZ_MAX_LEN}[arg_type]
                rem = max_len - len(text)
                non_empty = len(text) > 0
                ckey = (arg_type, non_empty)
                base_ids = self._open_str_cache.get(ckey)
                if base_ids is None:
                    base_ids = []
                    # Probe validity against empty/non-empty sentinel text with full headroom
                    probe_st: _State = ("VAL_STR", tname, used, key, "a" if non_empty else "")
                    fchars = self._allowed_first_chars(probe_st)
                    if fchars is None:
                        for tid, piece in enumerate(self._pieces):
                            if piece and self._advance_token_from(probe_st, tid) is not None:
                                base_ids.append(tid)
                    else:
                        seen_b: Set[int] = set()
                        for ch in fchars:
                            for tid in self._first_char_buckets.get(ch, ()):
                                if tid not in seen_b and self._advance_token_from(probe_st, tid) is not None:
                                    base_ids.append(tid)
                                    seen_b.add(tid)
                    base_ids.sort()
                    self._open_str_cache[ckey] = base_ids
                out_ids = [tid for tid in base_ids if len(self._pieces[tid]) <= rem]
                if non_empty and self.esc_id < self.vocab_size:
                    out_ids.append(self.esc_id)
                    out_ids.sort()
                return out_ids

        cached = self._allowed_cache.get(st)
        if cached is not None:
            return cached

        allowed: List[int] = []
        # 1. Special tokens
        for tid in self._special_id_set:
            if 0 <= tid < self.vocab_size and self._step_special(st, tid) is not None:
                allowed.append(tid)

        # 2. Normal text tokens filtered by allowed first character
        first_chars = self._allowed_first_chars(st)
        if first_chars is None:
            for tid, piece in enumerate(self._pieces):
                if not piece:
                    continue
                if self._advance_token_from(st, tid) is not None:
                    allowed.append(tid)
        else:
            seen: Set[int] = set(allowed)
            for ch in first_chars:
                for tid in self._first_char_buckets.get(ch, ()):
                    if tid in seen:
                        continue
                    if self._advance_token_from(st, tid) is not None:
                        allowed.append(tid)
                        seen.add(tid)

        allowed.sort()
        self._allowed_cache[st] = allowed
        return allowed

    def apply_mask(self, logits: Any, *, inplace: bool = False) -> Any:
        """Set disallowed logits to ``-inf`` for NumPy array or PyTorch 1D tensor."""
        allowed = self.allowed_token_ids()
        if allowed is None:
            return logits
        if isinstance(logits, np.ndarray):
            out = logits if inplace else logits.copy()
            mask = np.ones(out.shape[-1], dtype=bool)
            if allowed:
                mask[np.asarray(allowed, dtype=np.int64)] = False
            out[..., mask] = -np.inf
            return out

        # PyTorch tensor without top-level torch import
        if hasattr(logits, "new_full") and hasattr(logits, "device"):
            import torch

            out = logits if inplace else logits.clone()
            bmask = torch.ones(out.shape[-1], dtype=torch.bool, device=out.device)
            if allowed:
                idx = torch.tensor(allowed, dtype=torch.long, device=out.device)
                bmask[idx] = False
            out[..., bmask] = float("-inf")
            return out

        raise TypeError(f"Unsupported logits type: {type(logits).__name__}")
