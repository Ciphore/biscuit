"""BSCT v2 binary writer, reader, GPT-2 byte-BPE tokenizer, and Qwen3 reference forward pass.

Preserves BSCT v1's exact 512-byte header layout (``engine/src/bsct.h``) at offsets
``0x00..0xD7``, places the 11 BSCT v2 extension ``uint32_t`` fields at ``0xD8..0x103``
(replacing the front of ``reserved[296]``), and zero-pads bytes ``0x104..0x1FF``.

Reuses verified ``QUANT_Q4_0_TILE`` / ``QUANT_I2_TILE`` / ``QUANT_Q8_0_ROW`` packers
and activation quantizers from ``training.bsct_format``.
"""

from __future__ import annotations

import heapq
import json
import math
import re
import struct
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

from training.bsct_format import (
    ACT_Q5_S8,
    ACT_Q8_0,
    BSCT_MAGIC,
    QUANT_I2_TILE,
    QUANT_Q4_0_TILE,
    QUANT_Q8_0_ROW,
    TOKEN_FLAG_ATOMIC,
    _extract_state_dict,
    _lookup_tensor,
    _normalize_merge_pair,
    _pad64_bytes,
    align64,
    decode_vocab_table,
    matrix_byte_size,
    pack_matrix,
    quant_dequant_act,
    unpack_matrix,
)

# ---------------------------------------------------------------------------
# BSCT v2 Format Constants (512-byte header, exact match to engine/src/bsct.h)
# ---------------------------------------------------------------------------

BSCT_V2_VERSION = 2
BSCT_V2_HEADER_SIZE = 512

# Offsets 0x00..0xD7 identical to v1 (216 bytes).
# Offsets 0xD8..0x103: 11 uint32_t v2 extension fields (44 bytes).
# Offsets 0x104..0x1FF: 252 zeroed reserved bytes.
BSCT_V2_EXT_OFFSET = 216  # 0xD8
BSCT_V2_HEADER_STRUCT = struct.Struct("<4s14I11I4f4Q64s11I252x")
VOCAB_HEADER_STRUCT = struct.Struct("<4I")
MERGE_STRUCT = struct.Struct("<3I")

assert BSCT_V2_HEADER_STRUCT.size == BSCT_V2_HEADER_SIZE, (
    f"BSCT v2 header size {BSCT_V2_HEADER_STRUCT.size} != {BSCT_V2_HEADER_SIZE}"
)

ARCH_GEMMA3 = 0
ARCH_QWEN3 = 1

KV_QUANT_FP16 = 0
KV_QUANT_Q8_0 = 1

TOK_TYPE_GEMMA_SP_BPE = 0
TOK_TYPE_GPT2_BYTE_BPE = 1

NO_BYTE_FALLBACK = 0xFFFFFFFF

QWEN3_SPECIAL_TOKEN_STRS: Tuple[str, ...] = (
    "<|endoftext|>",
    "<|im_start|>",
    "<|im_end|>",
    "<tool_call>",
    "</tool_call>",
    "<tool_response>",
    "</tool_response>",
    "<think>",
    "</think>",
)

# Exact Qwen3-0.6B dims after vocab surgery (151,936 -> 32,768 = 474,021,888 params)
QWEN3_474M_CONFIG: Dict[str, Any] = {
    "vocab_size": 32768,
    "hidden_size": 1024,
    "intermediate_size": 3072,
    "num_layers": 28,
    "num_heads": 16,
    "num_kv_heads": 8,
    "head_dim": 128,
    "max_seq_len": 768,
    "sliding_window": 0,
    "sliding_window_pattern": 1,
    "rope_local_theta": 1000000.0,
    "rope_global_theta": 1000000.0,
    "rms_norm_eps": 1e-6,
    "query_pre_attn_scalar": 128.0,
    "body_quant": QUANT_Q4_0_TILE,
    "lm_head_quant": QUANT_Q4_0_TILE,
    "act_quant_default": ACT_Q5_S8,
    "arch_type": ARCH_QWEN3,
    "kv_quant": KV_QUANT_Q8_0,
    "tok_type": TOK_TYPE_GPT2_BYTE_BPE,
}

# Exact header field order for offset inspection & tests
BSCT_V2_HEADER_FIELDS: Tuple[Tuple[str, str], ...] = (
    ("magic", "4s"),
    ("version", "I"),
    ("vocab_size", "I"),
    ("hidden_size", "I"),
    ("intermediate_size", "I"),
    ("num_layers", "I"),
    ("num_heads", "I"),
    ("num_kv_heads", "I"),
    ("head_dim", "I"),
    ("sliding_window", "I"),
    ("sliding_window_pattern", "I"),
    ("max_seq_len", "I"),
    ("body_quant", "I"),
    ("lm_head_quant", "I"),
    ("act_quant_default", "I"),
    ("bos_id", "I"),
    ("eos_id", "I"),
    ("eot_id", "I"),
    ("sot_id", "I"),
    ("sfd_id", "I"),
    ("efd_id", "I"),
    ("sfc_id", "I"),
    ("efc_id", "I"),
    ("sfr_id", "I"),
    ("efr_id", "I"),
    ("escape_id", "I"),
    ("rope_local_theta", "f"),
    ("rope_global_theta", "f"),
    ("rms_norm_eps", "f"),
    ("query_pre_attn_scalar", "f"),
    ("vocab_table_offset", "Q"),
    ("vocab_table_bytes", "Q"),
    ("weights_offset", "Q"),
    ("total_bytes", "Q"),
    ("model_name", "64s"),
    ("arch_type", "I"),
    ("kv_quant", "I"),
    ("tok_type", "I"),
    ("im_start_id", "I"),
    ("im_end_id", "I"),
    ("think_start_id", "I"),
    ("think_end_id", "I"),
    ("tc_start_id", "I"),
    ("tc_end_id", "I"),
    ("tr_start_id", "I"),
    ("tr_end_id", "I"),
)


def header_field_offsets() -> Dict[str, int]:
    """Return exact byte offsets of every named BSCT v2 header field."""
    offsets: Dict[str, int] = {}
    cursor = 0
    for name, fmt in BSCT_V2_HEADER_FIELDS:
        offsets[name] = cursor
        cursor += struct.calcsize("<" + fmt)
    assert cursor == 260, f"Unexpected end offset before reserved tail: {cursor}"
    return offsets


# ---------------------------------------------------------------------------
# GPT-2 byte-to-unicode table & Qwen2/Qwen3 pre-tokenization regex
# ---------------------------------------------------------------------------

@lru_cache(maxsize=1)
def bytes_to_unicode() -> Dict[int, str]:
    """Exact OpenAI GPT-2 / Qwen3 ``bytes_to_unicode()`` invertible mapping."""
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}


@lru_cache(maxsize=1)
def unicode_to_bytes() -> Dict[str, int]:
    """Inverse of ``bytes_to_unicode()``."""
    return {ch: b for b, ch in bytes_to_unicode().items()}


# Try optional `regex` module for exact Unicode `\p{L}` / `\p{N}` semantics;
# fall back to a faithful stdlib approximation matching ASCII + Unicode letters/digits.
try:
    import regex as _unicode_regex  # type: ignore

    _QWEN3_PRETOK_RE: Any = _unicode_regex.compile(
        r"(?i:'s|'t|'re|'ve|'m|'ll|'d)"
        r"|[^\r\n\p{L}\p{N}]?\p{L}+"
        r"|\p{N}"
        r"| ?[^\s\p{L}\p{N}]+[\r\n]*"
        r"|\s*[\r\n]+"
        r"|\s+(?!\S)"
        r"|\s+"
    )
    _HAS_REGEX_MOD = True
except ImportError:
    _HAS_REGEX_MOD = False
    # Build Unicode-aware character-class fallback covering Latin, accented, Cyrillic, Greek, etc.
    _LETTER_RANGES = r"A-Za-z\u00C0-\u024F\u0370-\u052F\u3040-\u30FF\u4E00-\u9FFF\uAC00-\uD7AF"
    _QWEN3_PRETOK_RE = re.compile(
        rf"(?i:'s|'t|'re|'ve|'m|'ll|'d)"
        rf"|[^\r\n{_LETTER_RANGES}0-9]?[{_LETTER_RANGES}]+"
        rf"|[0-9]"
        rf"| ?[^\s{_LETTER_RANGES}0-9]+[\r\n]*"
        rf"|\s*[\r\n]+"
        rf"|\s+(?!\S)"
        rf"|\s+"
    )


def qwen3_pretokenize(text: str) -> List[str]:
    """Split non-special text using Qwen3's GPT-2 byte-BPE pre-tokenizer rules."""
    if not text:
        return []
    return _QWEN3_PRETOK_RE.findall(text)


# ---------------------------------------------------------------------------
# Section 2 Encoder / Decoder for GPT-2 Byte-BPE
# ---------------------------------------------------------------------------

def _collect_full_vocab_with_added(tokenizer_json: Mapping[str, Any]) -> Tuple[List[str], set[int]]:
    """Return contiguous ``id_to_piece`` list and set of atomic special IDs."""
    model = tokenizer_json["model"]
    vocab: Mapping[str, int] = model["vocab"]
    added_tokens: Sequence[Mapping[str, Any]] = tokenizer_json.get("added_tokens") or []

    id_map: Dict[int, str] = {}
    for piece, tid in vocab.items():
        id_map[int(tid)] = piece
    atomic_ids: set[int] = set()
    for at in added_tokens:
        tid = int(at["id"])
        content = str(at["content"])
        if tid in id_map and id_map[tid] != content:
            raise ValueError(f"Conflicting added_token at id={tid}: {content!r} vs {id_map[tid]!r}")
        id_map[tid] = content
        if bool(at.get("special", False)) or content in QWEN3_SPECIAL_TOKEN_STRS:
            atomic_ids.add(tid)

    # Also mark any known Qwen3 special token present directly in vocab
    for s in QWEN3_SPECIAL_TOKEN_STRS:
        if s in vocab:
            atomic_ids.add(int(vocab[s]))

    if not id_map:
        raise ValueError("Empty tokenizer vocab")
    num_tokens = len(id_map)
    pieces: List[str] = []
    for tid in range(num_tokens):
        if tid not in id_map:
            raise ValueError(f"Vocab IDs must be contiguous 0..{num_tokens - 1}; missing {tid}")
        pieces.append(id_map[tid])
    return pieces, atomic_ids


def encode_qwen3_vocab_table(
    tokenizer_json: Mapping[str, Any],
    *,
    atomic_ids: Optional[frozenset[int]] = None,
) -> bytes:
    """Serialize Section 2 for ``tok_type == TOK_TYPE_GPT2_BYTE_BPE``."""
    pieces, detected_atomic = _collect_full_vocab_with_added(tokenizer_json)
    atomic = set(detected_atomic) if atomic_ids is None else set(atomic_ids)
    piece_to_id: Dict[str, int] = {}
    for tid, p in enumerate(pieces):
        if p not in piece_to_id:
            piece_to_id[p] = tid

    merges_raw: Sequence[Any] = tokenizer_json["model"].get("merges") or []
    merge_records: List[Tuple[int, int, int]] = []
    for entry in merges_raw:
        ls, rs = _normalize_merge_pair(entry)
        lid = piece_to_id.get(ls)
        rid = piece_to_id.get(rs)
        mid = piece_to_id.get(ls + rs)
        if lid is None or rid is None or mid is None:
            continue
        if lid in atomic or rid in atomic or mid in atomic:
            continue
        merge_records.append((lid, rid, mid))

    chunks: List[bytes] = [
        VOCAB_HEADER_STRUCT.pack(len(pieces), len(merge_records), NO_BYTE_FALLBACK, 0)
    ]
    for tid, piece in enumerate(pieces):
        raw = piece.encode("utf-8")
        if len(raw) > 65535:
            raise ValueError(f"Token {tid} exceeds uint16 UTF-8 byte length: {len(raw)}")
        flags = TOKEN_FLAG_ATOMIC if tid in atomic else 0
        chunks.append(struct.pack("<HB", len(raw), flags))
        chunks.append(raw)
    for lid, rid, mid in merge_records:
        chunks.append(MERGE_STRUCT.pack(lid, rid, mid))
    return b"".join(chunks)


class BsctQwen3Tokenizer:
    """Pure-Python GPT-2 byte-BPE tokenizer implementing ``BSCT_V2_SPEC.md`` §2."""

    def __init__(
        self,
        tokens: Sequence[Tuple[bytes, int]],
        merges: Sequence[Tuple[int, int, int]],
    ) -> None:
        self.tokens: List[Tuple[bytes, int]] = list(tokens)
        self.merges: List[Tuple[int, int, int]] = list(merges)
        self.vocab_size = len(self.tokens)
        self._b2u = bytes_to_unicode()
        self._u2b = unicode_to_bytes()

        self._piece_strs: List[str] = [raw.decode("utf-8", errors="replace") for raw, _ in self.tokens]
        self._atomic_ids: List[int] = [tid for tid, (_, fl) in enumerate(self.tokens) if fl & TOKEN_FLAG_ATOMIC]
        self._atomic_map: Dict[str, int] = {self._piece_strs[tid]: tid for tid in self._atomic_ids}
        self._atomic_set: frozenset[int] = frozenset(self._atomic_ids)

        if self._atomic_map:
            ordered = sorted(self._atomic_map.keys(), key=len, reverse=True)
            self._atomic_re: Optional[re.Pattern[str]] = re.compile(
                "(" + "|".join(re.escape(s) for s in ordered) + ")"
            )
        else:
            self._atomic_re = None

        self._piece_to_id: Dict[str, int] = {}
        self._byte_sym_to_id: Dict[str, int] = {}
        for tid, (_, fl) in enumerate(self.tokens):
            if fl & TOKEN_FLAG_ATOMIC:
                continue
            s = self._piece_strs[tid]
            if s not in self._piece_to_id:
                self._piece_to_id[s] = tid
            if len(s) == 1 and s in self._u2b:
                self._byte_sym_to_id[s] = tid

        self._merge_map: Dict[Tuple[int, int], Tuple[int, int]] = {}
        for rank, (lid, rid, mid) in enumerate(self.merges):
            key = (lid, rid)
            if key not in self._merge_map:
                self._merge_map[key] = (rank, mid)

    @classmethod
    def from_tokenizer_json(
        cls,
        src: Union[str, Path, Mapping[str, Any]],
        *,
        atomic_ids: Optional[frozenset[int]] = None,
    ) -> "BsctQwen3Tokenizer":
        data = json.loads(Path(src).read_text(encoding="utf-8")) if isinstance(src, (str, Path)) else src
        blob = encode_qwen3_vocab_table(data, atomic_ids=atomic_ids)
        tokens, merges, _, _ = decode_vocab_table(blob)
        return cls(tokens, merges)

    @classmethod
    def from_bsct(cls, path: Union[str, Path]) -> "BsctQwen3Tokenizer":
        p = Path(path)
        with p.open("rb") as fh:
            hdr = parse_bsct_v2_header(fh.read(BSCT_V2_HEADER_SIZE))
            fh.seek(hdr["vocab_table_offset"])
            vbuf = fh.read(hdr["vocab_table_bytes"])
        tokens, merges, _, _ = decode_vocab_table(vbuf)
        return cls(tokens, merges)

    def piece_bytes(self, tid: int) -> bytes:
        return self.tokens[tid][0]

    def piece_str(self, tid: int) -> str:
        return self._piece_strs[tid]

    def token_to_id(self, piece: str) -> Optional[int]:
        if piece in self._atomic_map:
            return self._atomic_map[piece]
        return self._piece_to_id.get(piece)

    def is_atomic(self, tid: int) -> bool:
        return tid in self._atomic_set

    def _encode_pretoken(self, chunk: str) -> List[int]:
        ids: List[int] = []
        b2u = self._b2u
        sym_map = self._byte_sym_to_id
        for b in chunk.encode("utf-8"):
            sym = b2u[b]
            tid = sym_map.get(sym)
            if tid is None:
                raise KeyError(
                    f"Missing GPT-2 base byte symbol {sym!r} (byte 0x{b:02X}) in tokenizer vocab"
                )
            ids.append(tid)

        n = len(ids)
        if n <= 1 or not self._merge_map:
            return ids

        # Doubly-linked list + min-heap for exact lowest-rank BPE merges
        prev_idx = list(range(-1, n - 1))
        next_idx = list(range(1, n)) + [-1]
        alive = [True] * n
        version = [0] * n
        heap: List[Tuple[int, int, int, int, int]] = []
        merge_map = self._merge_map

        for i in range(n - 1):
            m = merge_map.get((ids[i], ids[i + 1]))
            if m is not None:
                heapq.heappush(heap, (m[0], i, 0, 0, m[1]))

        while heap:
            _, li, vl, vr, mid = heapq.heappop(heap)
            if not alive[li] or version[li] != vl:
                continue
            ri = next_idx[li]
            if ri == -1 or not alive[ri] or version[ri] != vr:
                continue
            ids[li] = mid
            version[li] += 1
            alive[ri] = False
            version[ri] += 1
            rri = next_idx[ri]
            next_idx[li] = rri
            if rri != -1:
                prev_idx[rri] = li

            pli = prev_idx[li]
            if pli != -1 and alive[pli]:
                m_left = merge_map.get((ids[pli], ids[li]))
                if m_left is not None:
                    heapq.heappush(heap, (m_left[0], pli, version[pli], version[li], m_left[1]))
            if rri != -1 and alive[rri]:
                m_right = merge_map.get((ids[li], ids[rri]))
                if m_right is not None:
                    heapq.heappush(heap, (m_right[0], li, version[li], version[rri], m_right[1]))

        out: List[int] = []
        cur = 0
        while cur != -1:
            if alive[cur]:
                out.append(ids[cur])
            cur = next_idx[cur]
        return out

    def encode(self, text: str) -> List[int]:
        if not text:
            return []
        out: List[int] = []
        if self._atomic_re is None:
            for chunk in qwen3_pretokenize(text):
                out.extend(self._encode_pretoken(chunk))
            return out
        pos = 0
        for m in self._atomic_re.finditer(text):
            if m.start() > pos:
                for chunk in qwen3_pretokenize(text[pos : m.start()]):
                    out.extend(self._encode_pretoken(chunk))
            out.append(self._atomic_map[m.group(0)])
            pos = m.end()
        if pos < len(text):
            for chunk in qwen3_pretokenize(text[pos:]):
                out.extend(self._encode_pretoken(chunk))
        return out

    def decode(self, token_ids: Sequence[int], skip_special: bool = True) -> str:
        raw_bytes = bytearray()
        u2b = self._u2b
        for tid in token_ids:
            if not (0 <= tid < self.vocab_size):
                raise ValueError(f"Token ID {tid} out of range [0, {self.vocab_size})")
            raw, fl = self.tokens[tid]
            if fl & TOKEN_FLAG_ATOMIC:
                if not skip_special:
                    raw_bytes.extend(raw)
                continue
            piece = self._piece_strs[tid]
            for ch in piece:
                b = u2b.get(ch)
                if b is not None:
                    raw_bytes.append(b)
                else:
                    raw_bytes.extend(ch.encode("utf-8"))
        return raw_bytes.decode("utf-8", errors="replace")


# ---------------------------------------------------------------------------
# Header parsing & BSCT v2 Export / Load
# ---------------------------------------------------------------------------

def parse_bsct_v2_header(hdr_bytes: bytes) -> Dict[str, Any]:
    if len(hdr_bytes) < BSCT_V2_HEADER_SIZE:
        raise ValueError(f"Header too short: {len(hdr_bytes)} < {BSCT_V2_HEADER_SIZE}")
    vals = BSCT_V2_HEADER_STRUCT.unpack_from(hdr_bytes, 0)
    if vals[0] != BSCT_MAGIC:
        raise ValueError(f"Invalid BSCT magic: {vals[0]!r}")
    if vals[1] != BSCT_V2_VERSION:
        raise ValueError(f"Expected BSCT version {BSCT_V2_VERSION}, got {vals[1]}")
    keys = [name for name, _ in BSCT_V2_HEADER_FIELDS]
    out = dict(zip(keys, vals))
    out["model_name"] = out["model_name"].split(b"\x00", 1)[0].decode("ascii", errors="replace")
    return out


def _resolve_qwen3_special_ids(tok_dict: Mapping[str, Any]) -> Dict[str, int]:
    pieces, _ = _collect_full_vocab_with_added(tok_dict)
    p2i: Dict[str, int] = {p: i for i, p in enumerate(pieces)}
    eos_id = p2i.get("<|endoftext|>", 0)
    im_start = p2i.get("<|im_start|>", 0)
    im_end = p2i.get("<|im_end|>", eos_id)
    think_start = p2i.get("<think>", 0)
    think_end = p2i.get("</think>", 0)
    tc_start = p2i.get("<tool_call>", 0)
    tc_end = p2i.get("</tool_call>", 0)
    tr_start = p2i.get("<tool_response>", 0)
    tr_end = p2i.get("</tool_response>", 0)
    return {
        "bos_id": eos_id,
        "eos_id": eos_id,
        "eot_id": im_end,
        "sot_id": im_start,
        "sfd_id": 0,
        "efd_id": 0,
        "sfc_id": tc_start,
        "efc_id": tc_end,
        "sfr_id": tr_start,
        "efr_id": tr_end,
        "escape_id": 0,
        "im_start_id": im_start,
        "im_end_id": im_end,
        "think_start_id": think_start,
        "think_end_id": think_end,
        "tc_start_id": tc_start,
        "tc_end_id": tc_end,
        "tr_start_id": tr_start,
        "tr_end_id": tr_end,
    }


def _resolve_qwen3_config(
    raw_cfg: Mapping[str, Any],
    overrides: Optional[Mapping[str, Any]],
) -> Dict[str, Any]:
    cfg = dict(QWEN3_474M_CONFIG)
    mapping = {
        "vocab_size": "vocab_size",
        "hidden_size": "hidden_size",
        "intermediate_size": "intermediate_size",
        "num_hidden_layers": "num_layers",
        "num_layers": "num_layers",
        "num_attention_heads": "num_heads",
        "num_heads": "num_heads",
        "num_key_value_heads": "num_kv_heads",
        "num_kv_heads": "num_kv_heads",
        "head_dim": "head_dim",
        "rope_theta": "rope_global_theta",
        "rms_norm_eps": "rms_norm_eps",
        "sliding_window": "sliding_window",
    }
    for src_k, dst_k in mapping.items():
        if src_k in raw_cfg and raw_cfg[src_k] is not None:
            cfg[dst_k] = raw_cfg[src_k]
    if "sliding_window" not in raw_cfg or raw_cfg.get("sliding_window") is None:
        cfg["sliding_window"] = 0
    if "head_dim" not in raw_cfg:
        cfg["head_dim"] = int(cfg["hidden_size"]) // int(cfg["num_heads"])
    if overrides:
        cfg.update(overrides)
    if not overrides or "rope_local_theta" not in overrides:
        cfg["rope_local_theta"] = float(cfg["rope_global_theta"])
    if not overrides or "query_pre_attn_scalar" not in overrides:
        cfg["query_pre_attn_scalar"] = float(cfg["head_dim"])
    return cfg


def export_bsct_v2(
    model_source: Union[str, Path, Mapping[str, Any], Any],
    tokenizer_json: Union[str, Path, Mapping[str, Any]],
    output_path: Union[str, Path],
    *,
    body_quant: int = QUANT_Q4_0_TILE,
    lm_head_quant: int = QUANT_Q4_0_TILE,
    act_quant_default: int = ACT_Q5_S8,
    kv_quant: int = KV_QUANT_Q8_0,
    model_name: str = "biscuit-qwen3-474m-q4_0",
    max_seq_len: int = 768,
    config_overrides: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Export a Qwen3 checkpoint to a BSCT v2 binary file (``arch_type=1``)."""
    sd, raw_cfg = _extract_state_dict(model_source)
    tok_dict = (
        json.loads(Path(tokenizer_json).read_text(encoding="utf-8"))
        if isinstance(tokenizer_json, (str, Path))
        else tokenizer_json
    )
    cfg = _resolve_qwen3_config(raw_cfg, config_overrides)
    cfg["max_seq_len"] = int(max_seq_len)

    vocab_table = encode_qwen3_vocab_table(tok_dict)
    pieces, _ = _collect_full_vocab_with_added(tok_dict)
    vocab_size = len(pieces)
    if "vocab_size" in cfg and int(cfg["vocab_size"]) != vocab_size:
        raise ValueError(f"Config vocab_size {cfg['vocab_size']} != tokenizer vocab {vocab_size}")
    cfg["vocab_size"] = vocab_size

    h = int(cfg["hidden_size"])
    inter = int(cfg["intermediate_size"])
    n_layers = int(cfg["num_layers"])
    n_heads = int(cfg["num_heads"])
    n_kv = int(cfg["num_kv_heads"])
    hd = int(cfg["head_dim"])
    q_dim = n_heads * hd
    kv_dim = n_kv * hd

    if vocab_size % 16 != 0:
        raise ValueError(f"vocab_size must be multiple of 16, got {vocab_size}")
    if h % 32 != 0 or q_dim % 32 != 0 or inter % 32 != 0 or hd % 32 != 0:
        raise ValueError(
            f"Qwen3 dims must align to 32 (h={h}, q_dim={q_dim}, inter={inter}, hd={hd})"
        )

    sp_ids = _resolve_qwen3_special_ids(tok_dict)
    vocab_offset = BSCT_V2_HEADER_SIZE
    vocab_bytes = len(vocab_table)
    weights_offset = align64(vocab_offset + vocab_bytes)

    def _plain_norm(arr: np.ndarray, expected_len: int) -> bytes:
        v = arr.reshape(-1).astype(np.float32, copy=False)
        if v.size != expected_len:
            raise ValueError(f"RMSNorm length {v.size} != {expected_len}")
        # Plain Qwen3 RMSNorm weights — NO +1.0 pre-folding!
        return _pad64_bytes(np.ascontiguousarray(v, dtype="<f4").tobytes())

    tensor_blobs: List[bytes] = []

    # 1. embed_tokens (tied with lm_head)
    embed = _lookup_tensor(sd, "model.embed_tokens.weight", "embed_tokens.weight")
    if embed.shape != (vocab_size, h):
        raise ValueError(f"embed_tokens shape {embed.shape} != ({vocab_size}, {h})")
    tensor_blobs.append(_pad64_bytes(pack_matrix(embed, lm_head_quant)))

    # 2. Layers 0..L-1 (exact BSCT v2 Qwen3 order)
    for l in range(n_layers):
        p = f"model.layers.{l}"
        lp = f"layers.{l}"
        tensor_blobs.append(_plain_norm(_lookup_tensor(sd, f"{p}.input_layernorm.weight", f"{lp}.input_layernorm"), h))
        tensor_blobs.append(_plain_norm(_lookup_tensor(sd, f"{p}.self_attn.q_norm.weight", f"{lp}.q_norm"), hd))
        tensor_blobs.append(_plain_norm(_lookup_tensor(sd, f"{p}.self_attn.k_norm.weight", f"{lp}.k_norm"), hd))

        if f"{lp}.qkv_proj" in sd:
            qkv = sd[f"{lp}.qkv_proj"]
        else:
            q = _lookup_tensor(sd, f"{p}.self_attn.q_proj.weight")
            k = _lookup_tensor(sd, f"{p}.self_attn.k_proj.weight")
            v = _lookup_tensor(sd, f"{p}.self_attn.v_proj.weight")
            qkv = np.concatenate([q, k, v], axis=0)
        if qkv.shape != (q_dim + 2 * kv_dim, h):
            raise ValueError(f"layer {l} qkv_proj shape {qkv.shape} != ({q_dim + 2 * kv_dim}, {h})")
        tensor_blobs.append(_pad64_bytes(pack_matrix(qkv, body_quant)))

        o = _lookup_tensor(sd, f"{p}.self_attn.o_proj.weight", f"{lp}.o_proj")
        if o.shape != (h, q_dim):
            raise ValueError(f"layer {l} o_proj shape {o.shape} != ({h}, {q_dim})")
        tensor_blobs.append(_pad64_bytes(pack_matrix(o, body_quant)))

        tensor_blobs.append(
            _plain_norm(
                _lookup_tensor(sd, f"{p}.post_attention_layernorm.weight", f"{lp}.post_attention_layernorm"),
                h,
            )
        )

        if f"{lp}.gate_up_proj" in sd:
            gu = sd[f"{lp}.gate_up_proj"]
        else:
            gate = _lookup_tensor(sd, f"{p}.mlp.gate_proj.weight")
            up = _lookup_tensor(sd, f"{p}.mlp.up_proj.weight")
            gu = np.concatenate([gate, up], axis=0)
        if gu.shape != (2 * inter, h):
            raise ValueError(f"layer {l} gate_up_proj shape {gu.shape} != ({2 * inter}, {h})")
        tensor_blobs.append(_pad64_bytes(pack_matrix(gu, body_quant)))

        down = _lookup_tensor(sd, f"{p}.mlp.down_proj.weight", f"{lp}.down_proj")
        if down.shape != (h, inter):
            raise ValueError(f"layer {l} down_proj shape {down.shape} != ({h}, {inter})")
        tensor_blobs.append(_pad64_bytes(pack_matrix(down, body_quant)))

    # 3. final_norm (AFTER all layers per BSCT v2 Qwen3 spec!)
    final_norm = _lookup_tensor(sd, "model.norm.weight", "final_norm")
    tensor_blobs.append(_plain_norm(final_norm, h))

    weights_bytes = sum(len(b) for b in tensor_blobs)
    total_bytes = weights_offset + weights_bytes
    name_bytes = model_name.encode("ascii", errors="ignore")[:63]

    header_bytes = BSCT_V2_HEADER_STRUCT.pack(
        BSCT_MAGIC,
        BSCT_V2_VERSION,
        vocab_size,
        h,
        inter,
        n_layers,
        n_heads,
        n_kv,
        hd,
        int(cfg["sliding_window"]),
        int(cfg["sliding_window_pattern"]),
        int(cfg["max_seq_len"]),
        int(body_quant),
        int(lm_head_quant),
        int(act_quant_default),
        int(sp_ids["bos_id"]),
        int(sp_ids["eos_id"]),
        int(sp_ids["eot_id"]),
        int(sp_ids["sot_id"]),
        int(sp_ids["sfd_id"]),
        int(sp_ids["efd_id"]),
        int(sp_ids["sfc_id"]),
        int(sp_ids["efc_id"]),
        int(sp_ids["sfr_id"]),
        int(sp_ids["efr_id"]),
        int(sp_ids["escape_id"]),
        float(cfg["rope_local_theta"]),
        float(cfg["rope_global_theta"]),
        float(cfg["rms_norm_eps"]),
        float(cfg["query_pre_attn_scalar"]),
        vocab_offset,
        vocab_bytes,
        weights_offset,
        total_bytes,
        name_bytes,
        ARCH_QWEN3,
        int(kv_quant),
        TOK_TYPE_GPT2_BYTE_BPE,
        int(sp_ids["im_start_id"]),
        int(sp_ids["im_end_id"]),
        int(sp_ids["think_start_id"]),
        int(sp_ids["think_end_id"]),
        int(sp_ids["tc_start_id"]),
        int(sp_ids["tc_end_id"]),
        int(sp_ids["tr_start_id"]),
        int(sp_ids["tr_end_id"]),
    )

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as fh:
        fh.write(header_bytes)
        fh.write(vocab_table)
        pad_len = weights_offset - (vocab_offset + vocab_bytes)
        if pad_len > 0:
            fh.write(b"\x00" * pad_len)
        for blob in tensor_blobs:
            fh.write(blob)

    return parse_bsct_v2_header(header_bytes)


@dataclass
class BsctQwen3LayerWeights:
    input_layernorm: np.ndarray
    q_norm: np.ndarray
    k_norm: np.ndarray
    qkv_proj: np.ndarray
    o_proj: np.ndarray
    post_attention_layernorm: np.ndarray
    gate_up_proj: np.ndarray
    down_proj: np.ndarray


@dataclass
class BsctQwen3Model:
    header: Dict[str, Any]
    tokenizer: BsctQwen3Tokenizer
    embed_tokens: np.ndarray
    layers: List[BsctQwen3LayerWeights]
    final_norm: np.ndarray


def load_bsct_v2(path: Union[str, Path]) -> BsctQwen3Model:
    """Load and validate a BSCT v2 Qwen3 binary file."""
    p = Path(path)
    data = p.read_bytes()
    hdr = parse_bsct_v2_header(data[:BSCT_V2_HEADER_SIZE])
    if hdr["arch_type"] != ARCH_QWEN3:
        raise ValueError(f"Expected arch_type={ARCH_QWEN3} (QWEN3), got {hdr['arch_type']}")
    if len(data) != hdr["total_bytes"]:
        raise ValueError(f"File size {len(data)} != header total_bytes {hdr['total_bytes']}")
    v_off = hdr["vocab_table_offset"]
    v_len = hdr["vocab_table_bytes"]
    w_off = hdr["weights_offset"]
    if v_off % 64 != 0 or w_off % 64 != 0:
        raise ValueError("Section offsets must be 64-byte aligned")

    tokens, merges, _, _ = decode_vocab_table(data[v_off : v_off + v_len])
    if len(tokens) != hdr["vocab_size"]:
        raise ValueError(f"Token count {len(tokens)} != header vocab_size {hdr['vocab_size']}")
    tokenizer = BsctQwen3Tokenizer(tokens, merges)

    off = w_off
    mv = memoryview(data)

    def _read_f32(length: int) -> np.ndarray:
        nonlocal off
        if off % 64 != 0:
            raise ValueError(f"Unaligned tensor offset {off}")
        nbytes = length * 4
        arr = np.frombuffer(mv[off : off + nbytes], dtype="<f4").astype(np.float32, copy=True)
        off += align64(nbytes)
        return arr

    def _read_mat(n: int, k: int, qtype: int) -> np.ndarray:
        nonlocal off
        if off % 64 != 0:
            raise ValueError(f"Unaligned tensor offset {off}")
        nbytes = matrix_byte_size(n, k, qtype)
        mat = unpack_matrix(mv[off : off + nbytes], n, k, qtype)
        off += align64(nbytes)
        return mat

    vs = hdr["vocab_size"]
    h = hdr["hidden_size"]
    inter = hdr["intermediate_size"]
    n_layers = hdr["num_layers"]
    n_heads = hdr["num_heads"]
    n_kv = hdr["num_kv_heads"]
    hd = hdr["head_dim"]
    bq = hdr["body_quant"]
    lq = hdr["lm_head_quant"]
    q_dim = n_heads * hd
    kv_dim = n_kv * hd

    embed = _read_mat(vs, h, lq)
    layers: List[BsctQwen3LayerWeights] = []
    for _ in range(n_layers):
        layers.append(
            BsctQwen3LayerWeights(
                input_layernorm=_read_f32(h),
                q_norm=_read_f32(hd),
                k_norm=_read_f32(hd),
                qkv_proj=_read_mat(q_dim + 2 * kv_dim, h, bq),
                o_proj=_read_mat(h, q_dim, bq),
                post_attention_layernorm=_read_f32(h),
                gate_up_proj=_read_mat(2 * inter, h, bq),
                down_proj=_read_mat(h, inter, bq),
            )
        )
    final_norm = _read_f32(h)

    if off != hdr["total_bytes"]:
        raise ValueError(f"Trailing bytes mismatch: read to {off}, total_bytes={hdr['total_bytes']}")

    return BsctQwen3Model(
        header=hdr,
        tokenizer=tokenizer,
        embed_tokens=embed,
        layers=layers,
        final_norm=final_norm,
    )


# ---------------------------------------------------------------------------
# Pure-NumPy Qwen3 Reference Forward Pass (with optional Q8_0 KV cache)
# ---------------------------------------------------------------------------

def _rms_norm(x: np.ndarray, weight: np.ndarray, eps: float) -> np.ndarray:
    ms = np.mean(x * x, axis=-1, keepdims=True)
    return x * (1.0 / np.sqrt(ms + eps)) * weight


def _silu(z: np.ndarray) -> np.ndarray:
    zc = np.clip(z, -60.0, 60.0)
    return z * (1.0 / (1.0 + np.exp(-zc)))


def _apply_rope_half_split(vec: np.ndarray, pos: int, theta: float) -> np.ndarray:
    hd = vec.shape[-1]
    half = hd // 2
    idx = np.arange(half, dtype=np.float32)
    freq = 1.0 / np.power(np.float32(theta), (2.0 * idx) / np.float32(hd))
    ang = np.float32(pos) * freq
    c = np.cos(ang)
    s = np.sin(ang)
    v0 = vec[..., :half]
    v1 = vec[..., half:]
    out = np.empty_like(vec)
    out[..., :half] = v0 * c - v1 * s
    out[..., half:] = v1 * c + v0 * s
    return out


def quant_dequant_kv_q8_0(vec: np.ndarray) -> np.ndarray:
    """Group-32 symmetric ``Q8_0`` KV-cache round-trip matching ``BSCT_V2_SPEC.md``."""
    return quant_dequant_act(vec, qmax=127)


def bsct_v2_reference_forward(
    bsct_or_path: Union[str, Path, BsctQwen3Model],
    token_ids: Sequence[int],
    *,
    act_mode: str = "q5",
    kv_quant_mode: Optional[str] = None,
    return_all_logits: bool = False,
) -> np.ndarray:
    """Run exact ``BSCT_V2_SPEC.md`` §4 Qwen3 forward pass in pure NumPy.

    Args:
        bsct_or_path: ``.bsct`` path or loaded ``BsctQwen3Model``.
        token_ids: Input sequence token IDs.
        act_mode: ``"fp32"``, ``"q8"`` (Q8_0), or ``"q5"`` (Q5_S8).
        kv_quant_mode: ``None`` (follow header ``kv_quant``), ``"fp32"``, ``"fp16"``, or ``"q8_0"``.
        return_all_logits: If True, return ``(seq_len, vocab_size)``; else ``(vocab_size,)``.
    """
    if act_mode not in ("fp32", "q8", "q5"):
        raise ValueError(f"act_mode must be 'fp32', 'q8', or 'q5', got {act_mode!r}")
    model = load_bsct_v2(bsct_or_path) if isinstance(bsct_or_path, (str, Path)) else bsct_or_path
    hdr = model.header
    if kv_quant_mode is None:
        kv_quant_mode = "q8_0" if hdr["kv_quant"] == KV_QUANT_Q8_0 else "fp16"
    if kv_quant_mode not in ("fp32", "fp16", "q8_0"):
        raise ValueError(f"Invalid kv_quant_mode: {kv_quant_mode!r}")

    inter = hdr["intermediate_size"]
    n_layers = hdr["num_layers"]
    n_heads = hdr["num_heads"]
    n_kv = hdr["num_kv_heads"]
    hd = hdr["head_dim"]
    q_dim = n_heads * hd
    kv_dim = n_kv * hd
    win = hdr["sliding_window"]
    max_seq = hdr["max_seq_len"]
    eps = float(hdr["rms_norm_eps"])
    attn_scale = 1.0 / math.sqrt(float(hdr["query_pre_attn_scalar"]))
    theta = float(hdr["rope_global_theta"])

    if not token_ids:
        raise ValueError("token_ids must be non-empty")

    def _gemv(mat: np.ndarray, x: np.ndarray) -> np.ndarray:
        if act_mode == "q5":
            xq = quant_dequant_act(x, qmax=31)
        elif act_mode == "q8":
            xq = quant_dequant_act(x, qmax=127)
        else:
            xq = x
        return mat @ xq

    def _store_kv(arr: np.ndarray) -> np.ndarray:
        if kv_quant_mode == "q8_0":
            return quant_dequant_kv_q8_0(arr)
        if kv_quant_mode == "fp16":
            return arr.astype(np.float16).astype(np.float32)
        return arr

    k_caches = [np.zeros((max_seq, n_kv, hd), dtype=np.float32) for _ in range(n_layers)]
    v_caches = [np.zeros((max_seq, n_kv, hd), dtype=np.float32) for _ in range(n_layers)]
    all_logits: List[np.ndarray] = []
    group_size = n_heads // n_kv

    for pos, tok in enumerate(token_ids):
        # Qwen3: NO sqrt(hidden_size) embedding scale!
        x = model.embed_tokens[int(tok)].astype(np.float32, copy=True)
        for l in range(n_layers):
            lw = model.layers[l]
            h_in = _rms_norm(x, lw.input_layernorm, eps)
            qkv = _gemv(lw.qkv_proj, h_in)
            q = qkv[:q_dim].reshape(n_heads, hd)
            k = qkv[q_dim : q_dim + kv_dim].reshape(n_kv, hd)
            v = qkv[q_dim + kv_dim :].reshape(n_kv, hd)

            q = _rms_norm(q, lw.q_norm, eps)
            k = _rms_norm(k, lw.k_norm, eps)
            q = _apply_rope_half_split(q, pos, theta)
            k = _apply_rope_half_split(k, pos, theta)

            k_caches[l][pos] = _store_kv(k)
            v_caches[l][pos] = _store_kv(v)

            start_t = 0 if win <= 0 else max(0, pos - win + 1)
            k_slice = k_caches[l][start_t : pos + 1]
            v_slice = v_caches[l][start_t : pos + 1]

            attn_out = np.empty((n_heads, hd), dtype=np.float32)
            for head in range(n_heads):
                kvh = head // group_size
                scores = (k_slice[:, kvh, :] @ q[head]) * np.float32(attn_scale)
                scores = scores - np.max(scores)
                ex = np.exp(scores)
                probs = ex / np.sum(ex)
                attn_out[head] = probs @ v_slice[:, kvh, :]

            o = _gemv(lw.o_proj, attn_out.reshape(q_dim))
            x = x + o

            h2 = _rms_norm(x, lw.post_attention_layernorm, eps)
            gu = _gemv(lw.gate_up_proj, h2)
            gate = gu[:inter]
            up = gu[inter:]
            ff = _silu(gate) * up
            d = _gemv(lw.down_proj, ff)
            x = x + d

        if return_all_logits or pos == len(token_ids) - 1:
            x_final = _rms_norm(x, model.final_norm, eps)
            all_logits.append(_gemv(model.embed_tokens, x_final))

    if return_all_logits:
        return np.stack(all_logits, axis=0)
    return all_logits[-1]


# ---------------------------------------------------------------------------
# Synthetic Tiny Qwen3 BSCT v2 Fixture Generator (for unit tests & C engine)
# ---------------------------------------------------------------------------

def build_tiny_qwen3_tokenizer_json(vocab_size: int = 320) -> Dict[str, Any]:
    """Build a valid tiny GPT-2 byte-BPE tokenizer JSON covering all 256 bytes + 9 Qwen3 specials."""
    b2u = bytes_to_unicode()
    vocab: Dict[str, int] = {}
    tid = 0
    for b in range(256):
        vocab[b2u[b]] = tid
        tid += 1

    # Add common merged pieces before filling remaining slots up to vocab_size - len(specials)
    merges: List[List[str]] = []
    candidate_merges = [
        ("h", "e"),
        ("he", "l"),
        ("hel", "lo"),  # added below if intermediate exists
        ("l", "l"),
        ("ll", "o"),
        ("he", "ll"),
        ("hell", "o"),
        (b2u[0x20], "t"),
        (b2u[0x20] + "t", "h"),
        (b2u[0x20] + "th", "e"),
        (b2u[0x20], "w"),
        (b2u[0x20], "a"),
        ("i", "n"),
        ("e", "r"),
        ("o", "n"),
        ("r", "e"),
        ("a", "n"),
        ("s", "t"),
        ("c", "a"),
        ("l", "c"),
    ]
    n_special = len(QWEN3_SPECIAL_TOKEN_STRS)
    max_non_special = vocab_size - n_special
    for ls, rs in candidate_merges:
        if tid >= max_non_special:
            break
        merged = ls + rs
        if ls in vocab and rs in vocab and merged not in vocab:
            vocab[merged] = tid
            merges.append([ls, rs])
            tid += 1

    while tid < max_non_special:
        vocab[f"<unused{tid}>"] = tid
        tid += 1

    added_tokens: List[Dict[str, Any]] = []
    for sp in QWEN3_SPECIAL_TOKEN_STRS:
        added_tokens.append(
            {
                "id": tid,
                "content": sp,
                "single_word": False,
                "lstrip": False,
                "rstrip": False,
                "normalized": False,
                "special": True,
            }
        )
        tid += 1
    assert tid == vocab_size
    return {
        "model": {
            "type": "BPE",
            "vocab": vocab,
            "merges": merges,
        },
        "added_tokens": added_tokens,
    }


def build_tiny_qwen3_fixture(
    output_path: Union[str, Path],
    *,
    vocab_size: int = 320,
    hidden_size: int = 128,
    intermediate_size: int = 256,
    num_layers: int = 2,
    num_heads: int = 4,
    num_kv_heads: int = 2,
    head_dim: int = 32,
    max_seq_len: int = 64,
    kv_quant: int = KV_QUANT_Q8_0,
    seed: int = 2026,
) -> Tuple[Dict[str, Any], Dict[str, np.ndarray], Dict[str, Any]]:
    """Create a deterministic tiny Qwen3 BSCT v2 fixture and return ``(hdr, sd, tok_json)``."""
    rng = np.random.default_rng(seed)
    tok_json = build_tiny_qwen3_tokenizer_json(vocab_size)
    q_dim = num_heads * head_dim
    kv_dim = num_kv_heads * head_dim
    sd: Dict[str, np.ndarray] = {
        "model.embed_tokens.weight": (rng.standard_normal((vocab_size, hidden_size)) * 0.05).astype(np.float32),
        "model.norm.weight": (1.0 + rng.standard_normal((hidden_size,)) * 0.05).astype(np.float32),
    }
    for l in range(num_layers):
        p = f"model.layers.{l}"
        sd[f"{p}.input_layernorm.weight"] = (1.0 + rng.standard_normal((hidden_size,)) * 0.05).astype(np.float32)
        sd[f"{p}.self_attn.q_norm.weight"] = (1.0 + rng.standard_normal((head_dim,)) * 0.05).astype(np.float32)
        sd[f"{p}.self_attn.k_norm.weight"] = (1.0 + rng.standard_normal((head_dim,)) * 0.05).astype(np.float32)
        sd[f"{p}.self_attn.q_proj.weight"] = (rng.standard_normal((q_dim, hidden_size)) * 0.04).astype(np.float32)
        sd[f"{p}.self_attn.k_proj.weight"] = (rng.standard_normal((kv_dim, hidden_size)) * 0.04).astype(np.float32)
        sd[f"{p}.self_attn.v_proj.weight"] = (rng.standard_normal((kv_dim, hidden_size)) * 0.04).astype(np.float32)
        sd[f"{p}.self_attn.o_proj.weight"] = (rng.standard_normal((hidden_size, q_dim)) * 0.04).astype(np.float32)
        sd[f"{p}.post_attention_layernorm.weight"] = (1.0 + rng.standard_normal((hidden_size,)) * 0.05).astype(np.float32)
        sd[f"{p}.mlp.gate_proj.weight"] = (rng.standard_normal((intermediate_size, hidden_size)) * 0.04).astype(np.float32)
        sd[f"{p}.mlp.up_proj.weight"] = (rng.standard_normal((intermediate_size, hidden_size)) * 0.04).astype(np.float32)
        sd[f"{p}.mlp.down_proj.weight"] = (rng.standard_normal((hidden_size, intermediate_size)) * 0.04).astype(np.float32)

    hdr = export_bsct_v2(
        sd,
        tok_json,
        output_path,
        body_quant=QUANT_Q4_0_TILE,
        lm_head_quant=QUANT_Q4_0_TILE,
        act_quant_default=ACT_Q5_S8,
        kv_quant=kv_quant,
        model_name="biscuit-qwen3-tiny",
        max_seq_len=max_seq_len,
        config_overrides={
            "vocab_size": vocab_size,
            "hidden_size": hidden_size,
            "intermediate_size": intermediate_size,
            "num_layers": num_layers,
            "num_heads": num_heads,
            "num_kv_heads": num_kv_heads,
            "head_dim": head_dim,
            "sliding_window": 0,
            "rope_global_theta": 1000000.0,
        },
    )
    return hdr, sd, tok_json
