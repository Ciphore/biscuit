"""Exact FunctionGemma-270M-IT token contract, tool schemas, parser, and executors.

All special token strings, token IDs, and formatting rules are verified against
``unsloth/functiongemma-270m-it`` (``tokenizer_config.json``,
``added_tokens.json``, ``special_tokens_map.json``, ``generation_config.json``,
and ``chat_template.jinja``).
"""

from __future__ import annotations

import ast
import datetime as _dt
import hashlib
import math
import operator
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

# ---------------------------------------------------------------------------
# Exact verified unsloth/functiongemma-270m-it special tokens & token IDs
# ---------------------------------------------------------------------------

FUNCTION_GEMMA_SPECIAL_TOKENS: Dict[str, int] = {
    "<pad>": 0,
    "<eos>": 1,
    "<bos>": 2,
    "<unk>": 3,
    "<start_function_declaration>": 46,
    "<end_function_declaration>": 47,
    "<start_function_call>": 48,
    "<end_function_call>": 49,
    "<start_function_response>": 50,
    "<end_function_response>": 51,
    "<escape>": 52,
    "<start_of_turn>": 105,
    "<end_of_turn>": 106,
    "<start_of_image>": 255999,
    "<image_soft_token>": 262144,
    "<end_of_image>": 262145,
}

# Verified from tokenizer_config.json added_tokens_decoder[tid]["special"]
FUNCTION_GEMMA_SPECIAL_FLAGS: Dict[str, bool] = {
    "<pad>": True,
    "<eos>": True,
    "<bos>": True,
    "<unk>": True,
    "<start_function_declaration>": False,
    "<end_function_declaration>": False,
    "<start_function_call>": False,
    "<end_function_call>": False,
    "<start_function_response>": True,
    "<end_function_response>": False,
    "<escape>": False,
    "<start_of_turn>": True,
    "<end_of_turn>": True,
    "<start_of_image>": True,
    "<image_soft_token>": True,
    "<end_of_image>": True,
}

# Verified from generation_config.json
FUNCTION_GEMMA_EOS_IDS: Tuple[int, ...] = (1, 50, 106)
FUNCTION_GEMMA_GENERATION_CONFIG: Dict[str, Any] = {
    "bos_token_id": 2,
    "eos_token_id": list(FUNCTION_GEMMA_EOS_IDS),
    "pad_token_id": 0,
    "max_length": 32768,
    "do_sample": True,
    "top_k": 64,
    "top_p": 0.95,
}

# Shorthand string markers
TOK_BOS = "<bos>"
TOK_SOT = "<start_of_turn>"
TOK_EOT = "<end_of_turn>"
TOK_SFD = "<start_function_declaration>"
TOK_EFD = "<end_function_declaration>"
TOK_SFC = "<start_function_call>"
TOK_EFC = "<end_function_call>"
TOK_SFR = "<start_function_response>"
TOK_EFR = "<end_function_response>"
TOK_ESC = "<escape>"

# ---------------------------------------------------------------------------
# Hardware & domain constants for Project Biscuit's 5 real Echo Dot tools
# ---------------------------------------------------------------------------

VALID_PATTERNS: Tuple[str, ...] = (
    "solid",
    "spin",
    "comet",
    "chase",
    "breathe",
    "pulse",
    "wave",
    "aurora",
    "rainbow",
)

VALID_DIRECTIONS: Tuple[str, ...] = ("clockwise", "counterclockwise")

BRIGHTNESS_MIN = 15
BRIGHTNESS_MAX = 100
SPEED_MIN = 0.35
SPEED_MAX = 3.0

VALID_WEATHER_UNITS: Tuple[str, ...] = ("celsius", "fahrenheit")

CANONICAL_COLORS: Dict[str, str] = {
    "red": "#ff2a2a",
    "crimson": "#dc143c",
    "coral": "#ff6b57",
    "orange": "#ff7a00",
    "amber": "#ffb000",
    "gold": "#ffd000",
    "yellow": "#ffe600",
    "lime": "#84ff00",
    "green": "#18d65f",
    "emerald": "#00c875",
    "mint": "#4dffb8",
    "teal": "#00bfa6",
    "cyan": "#00e5ff",
    "aqua": "#00ffff",
    "sky": "#38bdf8",
    "blue": "#2563eb",
    "royal": "#3b5bdb",
    "indigo": "#4f46e5",
    "purple": "#9333ea",
    "violet": "#7c3aed",
    "magenta": "#ff00aa",
    "pink": "#ff4da6",
    "rose": "#ff3366",
    "white": "#ffffff",
    "warm_white": "#ffdfb0",
    "warm white": "#ffdfb0",
    "cool_white": "#dceeff",
    "cool white": "#dceeff",
    "ice": "#bfefff",
    "black": "#000000",
    "off": "#000000",
}

_HEX_RE = re.compile(r"^#?[0-9a-fA-F]{6}$")
_SHORT_HEX_RE = re.compile(r"^#([0-9a-fA-F])([0-9a-fA-F])([0-9a-fA-F])$")

_TIMEZONE_ALIASES: Dict[str, str] = {
    "utc": "UTC",
    "gmt": "UTC",
    "zulu": "UTC",
    "pst": "America/Los_Angeles",
    "pdt": "America/Los_Angeles",
    "pt": "America/Los_Angeles",
    "pacific": "America/Los_Angeles",
    "san francisco": "America/Los_Angeles",
    "sf": "America/Los_Angeles",
    "los angeles": "America/Los_Angeles",
    "la": "America/Los_Angeles",
    "seattle": "America/Los_Angeles",
    "vancouver": "America/Vancouver",
    "mst": "America/Denver",
    "mdt": "America/Denver",
    "mt": "America/Denver",
    "denver": "America/Denver",
    "phoenix": "America/Phoenix",
    "cst": "America/Chicago",
    "cdt": "America/Chicago",
    "ct": "America/Chicago",
    "chicago": "America/Chicago",
    "austin": "America/Chicago",
    "dallas": "America/Chicago",
    "mexico city": "America/Mexico_City",
    "est": "America/New_York",
    "edt": "America/New_York",
    "et": "America/New_York",
    "new york": "America/New_York",
    "nyc": "America/New_York",
    "boston": "America/New_York",
    "miami": "America/New_York",
    "toronto": "America/Toronto",
    "sao paulo": "America/Sao_Paulo",
    "london": "Europe/London",
    "uk": "Europe/London",
    "dublin": "Europe/Dublin",
    "lisbon": "Europe/Lisbon",
    "paris": "Europe/Paris",
    "berlin": "Europe/Berlin",
    "amsterdam": "Europe/Amsterdam",
    "madrid": "Europe/Madrid",
    "rome": "Europe/Rome",
    "zurich": "Europe/Zurich",
    "stockholm": "Europe/Stockholm",
    "istanbul": "Europe/Istanbul",
    "cairo": "Africa/Cairo",
    "dubai": "Asia/Dubai",
    "mumbai": "Asia/Kolkata",
    "delhi": "Asia/Kolkata",
    "bangalore": "Asia/Kolkata",
    "bengaluru": "Asia/Kolkata",
    "india": "Asia/Kolkata",
    "bangkok": "Asia/Bangkok",
    "singapore": "Asia/Singapore",
    "hong kong": "Asia/Hong_Kong",
    "shanghai": "Asia/Shanghai",
    "beijing": "Asia/Shanghai",
    "taipei": "Asia/Taipei",
    "seoul": "Asia/Seoul",
    "tokyo": "Asia/Tokyo",
    "osaka": "Asia/Tokyo",
    "japan": "Asia/Tokyo",
    "sydney": "Australia/Sydney",
    "melbourne": "Australia/Melbourne",
    "auckland": "Pacific/Auckland",
    "honolulu": "Pacific/Honolulu",
    "hawaii": "Pacific/Honolulu",
}


# ---------------------------------------------------------------------------
# Tool schemas (Full teacher format + Ultra-compact student format)
# ---------------------------------------------------------------------------

TOOL_SCHEMAS: List[Dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "set_ring_light",
            "description": (
                "Control the Echo Dot 12-LED ring light color, animation pattern, "
                "brightness, speed, and spin direction."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "color": {
                        "type": "string",
                        "description": (
                            "RGB hex color like #ff5500 or canonical color name "
                            "(e.g. cyan, coral, purple, warm_white, off)."
                        ),
                    },
                    "pattern": {
                        "type": "string",
                        "enum": list(VALID_PATTERNS),
                        "description": "LED ring animation pattern.",
                    },
                    "brightness": {
                        "type": "integer",
                        "description": "Brightness percentage from 15 to 100.",
                    },
                    "speed": {
                        "type": "number",
                        "description": "Animation speed multiplier from 0.35 to 3.0.",
                    },
                    "direction": {
                        "type": "string",
                        "enum": list(VALID_DIRECTIONS),
                        "description": "Animation rotation direction.",
                    },
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_device_telemetry",
            "description": (
                "Read live Echo Dot hardware and server telemetry including CPU "
                "temperature, CPU load, free RAM, active visitors, req/s, uptime, "
                "engine name, and current ring light state."
            ),
            "parameters": {
                "type": "object",
                "properties": {},
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get current weather conditions for a city or region.",
            "parameters": {
                "type": "object",
                "properties": {
                    "location": {
                        "type": "string",
                        "description": "City or region name, e.g. Tokyo or Seattle, WA.",
                    },
                    "units": {
                        "type": "string",
                        "enum": list(VALID_WEATHER_UNITS),
                        "description": "Temperature unit system (celsius or fahrenheit).",
                    },
                },
                "required": ["location"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calculate",
            "description": (
                "Evaluate a mathematical expression safely. Supports + - * / ** () %, "
                "sqrt, sin, cos, tan, log, log10, exp, abs, round, floor, ceil, pi, e."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": "Math expression to evaluate, e.g. sqrt(144) + 15 * 0.2.",
                    },
                },
                "required": ["expression"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_time",
            "description": "Get the current local time and date for a timezone or city name.",
            "parameters": {
                "type": "object",
                "properties": {
                    "timezone": {
                        "type": "string",
                        "description": "IANA timezone or city name, e.g. Asia/Tokyo, UTC, or London.",
                    },
                },
                "required": ["timezone"],
            },
        },
    },
]

# Ultra-compact student declarations: identical FunctionGemma syntax, minimal
# token overhead so the entire pinned KV-cache prefix stays tiny on 512 MiB RAM.
COMPACT_TOOL_SCHEMAS: List[Dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "set_ring_light",
            "description": "Set LED ring",
            "parameters": {
                "type": "object",
                "properties": {
                    "brightness": {"type": "integer", "description": "15-100"},
                    "color": {"type": "string", "description": "#RRGGBB or name"},
                    "direction": {
                        "type": "string",
                        "enum": list(VALID_DIRECTIONS),
                        "description": "dir",
                    },
                    "pattern": {
                        "type": "string",
                        "enum": list(VALID_PATTERNS),
                        "description": "mode",
                    },
                    "speed": {"type": "number", "description": "0.35-3.0"},
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_device_telemetry",
            "description": "Device stats",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Weather",
            "parameters": {
                "type": "object",
                "properties": {
                    "location": {"type": "string", "description": "city"},
                    "units": {
                        "type": "string",
                        "enum": list(VALID_WEATHER_UNITS),
                        "description": "unit",
                    },
                },
                "required": ["location"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calculate",
            "description": "Eval math",
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {"type": "string", "description": "expr"},
                },
                "required": ["expression"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_time",
            "description": "Local time",
            "parameters": {
                "type": "object",
                "properties": {
                    "timezone": {"type": "string", "description": "tz or city"},
                },
                "required": ["timezone"],
            },
        },
    },
]

TOOL_SCHEMA_MAP: Dict[str, Dict[str, Any]] = {
    t["function"]["name"]: t["function"] for t in TOOL_SCHEMAS
}


# ---------------------------------------------------------------------------
# Exact FunctionGemma formatting (matches chat_template.jinja byte-for-byte)
# ---------------------------------------------------------------------------

def format_argument(argument: Any, escape_keys: bool = True) -> str:
    """Format a value using FunctionGemma's exact ``format_argument`` macro."""
    if isinstance(argument, str):
        return f"{TOK_ESC}{argument}{TOK_ESC}"
    if isinstance(argument, bool):
        return "true" if argument else "false"
    if isinstance(argument, Mapping):
        parts: List[str] = []
        for key in sorted(argument.keys()):
            k_str = f"{TOK_ESC}{key}{TOK_ESC}" if escape_keys else str(key)
            parts.append(f"{k_str}:{format_argument(argument[key], escape_keys=escape_keys)}")
        return "{" + ",".join(parts) + "}"
    if isinstance(argument, (list, tuple)):
        return "[" + ",".join(format_argument(item, escape_keys=escape_keys) for item in argument) + "]"
    if isinstance(argument, float):
        if math.isfinite(argument) and argument.is_integer():
            return str(int(argument))
        return repr(round(argument, 6)).rstrip("0").rstrip(".") if "." in repr(round(argument, 6)) else repr(argument)
    if argument is None:
        return "null"
    return str(argument)


def _format_parameters(properties: Mapping[str, Any]) -> str:
    parts: List[str] = []
    for key in sorted(properties.keys()):
        value = properties[key]
        ftype = str(value.get("type", "string")).upper()
        desc = value.get("description", "")
        chunk = f"{key}:{{description:{TOK_ESC}{desc}{TOK_ESC}"
        if ftype == "STRING" and value.get("enum"):
            chunk += f",enum:{format_argument(list(value['enum']))}"
        elif ftype == "OBJECT":
            sub_props = value.get("properties") or {}
            chunk += f",properties:{{{_format_parameters(sub_props)}}}"
            if value.get("required"):
                req_items = ",".join(f"{TOK_ESC}{r}{TOK_ESC}" for r in value["required"])
                chunk += f",required:[{req_items}]"
        chunk += f",type:{TOK_ESC}{ftype}{TOK_ESC}}}"
        parts.append(chunk)
    return ",".join(parts)


def format_function_declaration(tool_data: Mapping[str, Any], *, wrapped: bool = True) -> str:
    """Format one tool schema exactly as ``FunctionGemma-270M-IT`` expects."""
    fn = tool_data["function"] if "function" in tool_data else tool_data
    name = fn["name"]
    desc = fn.get("description", "")
    params = fn.get("parameters") or {}
    body = f"declaration:{name}{{description:{TOK_ESC}{desc}{TOK_ESC}"
    if params:
        param_parts: List[str] = []
        if params.get("properties"):
            param_parts.append(f"properties:{{{_format_parameters(params['properties'])}}}")
        if params.get("required"):
            req = ",".join(f"{TOK_ESC}{r}{TOK_ESC}" for r in params["required"])
            param_parts.append(f"required:[{req}]")
        if params.get("type"):
            param_parts.append(f"type:{TOK_ESC}{str(params['type']).upper()}{TOK_ESC}")
        body += ",parameters:{" + ",".join(param_parts) + "}"
    body += "}"
    if wrapped:
        return f"{TOK_SFD}{body}{TOK_EFD}"
    return body


def render_tool_declarations(compact: bool = False) -> str:
    """Render all 5 tool declarations concatenated in native FunctionGemma syntax."""
    schemas = COMPACT_TOOL_SCHEMAS if compact else TOOL_SCHEMAS
    return "".join(format_function_declaration(s, wrapped=True) for s in schemas)


def format_function_call(
    name: str,
    arguments: Optional[Mapping[str, Any]] = None,
    *,
    include_trailing_response_token: bool = False,
) -> str:
    """Format a tool call in exact native FunctionGemma syntax."""
    args = arguments or {}
    parts = [
        f"{key}:{format_argument(args[key], escape_keys=False)}"
        for key in sorted(args.keys())
        if args[key] is not None
    ]
    out = f"{TOK_SFC}call:{name}{{{','.join(parts)}}}{TOK_EFC}"
    if include_trailing_response_token:
        out += TOK_SFR
    return out


def format_function_response(name: str, response: Mapping[str, Any]) -> str:
    """Format a tool response in exact native FunctionGemma syntax."""
    parts = [
        f"{key}:{format_argument(response[key], escape_keys=False)}"
        for key in sorted(response.keys())
    ]
    return f"{TOK_SFR}response:{name}{{{','.join(parts)}}}{TOK_EFR}"


# ---------------------------------------------------------------------------
# Strict FunctionGemma call parser
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ToolCall:
    name: str
    arguments: Dict[str, Any] = field(default_factory=dict)
    raw: str = ""


@dataclass(frozen=True)
class ParsedCalls:
    calls: List[ToolCall]
    errors: List[str]
    stray_text: str
    has_call_markup: bool

    @property
    def ok(self) -> bool:
        return not self.errors and (bool(self.calls) or not self.has_call_markup)


class _FGValueParser:
    """Recursive-descent parser for FunctionGemma's ``{k:v,...}`` arg syntax."""

    def __init__(self, text: str) -> None:
        self.text = text
        self.n = len(text)
        self.pos = 0

    def skip_ws(self) -> None:
        while self.pos < self.n and self.text[self.pos] in " \t\r\n":
            self.pos += 1

    def peek(self) -> str:
        return self.text[self.pos] if self.pos < self.n else ""

    def parse_object(self) -> Dict[str, Any]:
        self.skip_ws()
        if self.peek() != "{":
            raise ValueError(f"Expected '{{' at pos {self.pos}")
        self.pos += 1
        out: Dict[str, Any] = {}
        self.skip_ws()
        if self.peek() == "}":
            self.pos += 1
            return out
        while True:
            self.skip_ws()
            key = self._parse_key()
            if key in out:
                raise ValueError(f"Duplicate argument key: {key!r}")
            self.skip_ws()
            if self.peek() != ":":
                raise ValueError(f"Expected ':' after key {key!r} at pos {self.pos}")
            self.pos += 1
            self.skip_ws()
            out[key] = self.parse_value()
            self.skip_ws()
            ch = self.peek()
            if ch == ",":
                self.pos += 1
                self.skip_ws()
                if self.peek() == "}":
                    raise ValueError(f"Trailing comma at pos {self.pos}")
                continue
            if ch == "}":
                self.pos += 1
                return out
            raise ValueError(f"Expected ',' or '}}' at pos {self.pos}, got {ch!r}")

    def _parse_key(self) -> str:
        if self.text.startswith(TOK_ESC, self.pos):
            return self._parse_escaped_string()
        start = self.pos
        while self.pos < self.n and (self.text[self.pos].isalnum() or self.text[self.pos] in "_-"):
            self.pos += 1
        if self.pos == start:
            raise ValueError(f"Expected argument key at pos {self.pos}")
        return self.text[start : self.pos]

    def _parse_escaped_string(self) -> str:
        if not self.text.startswith(TOK_ESC, self.pos):
            raise ValueError(f"Expected {TOK_ESC} at pos {self.pos}")
        self.pos += len(TOK_ESC)
        end = self.text.find(TOK_ESC, self.pos)
        if end == -1:
            raise ValueError(f"Unterminated {TOK_ESC} string")
        val = self.text[self.pos : end]
        self.pos = end + len(TOK_ESC)
        return val

    def _parse_array(self) -> List[Any]:
        self.pos += 1  # consume '['
        items: List[Any] = []
        self.skip_ws()
        if self.peek() == "]":
            self.pos += 1
            return items
        while True:
            self.skip_ws()
            items.append(self.parse_value())
            self.skip_ws()
            ch = self.peek()
            if ch == ",":
                self.pos += 1
                self.skip_ws()
                if self.peek() == "]":
                    raise ValueError(f"Trailing comma in array at pos {self.pos}")
                continue
            if ch == "]":
                self.pos += 1
                return items
            raise ValueError(f"Expected ',' or ']' at pos {self.pos}, got {ch!r}")

    def parse_value(self) -> Any:
        self.skip_ws()
        if self.text.startswith(TOK_ESC, self.pos):
            return self._parse_escaped_string()
        ch = self.peek()
        if ch == "{":
            return self.parse_object()
        if ch == "[":
            return self._parse_array()
        # Unescaped literal: boolean, null, or number
        for lit, val in (("true", True), ("false", False), ("null", None)):
            if self.text.startswith(lit, self.pos):
                end = self.pos + len(lit)
                if end == self.n or self.text[end] in ",}] \t\r\n":
                    self.pos = end
                    return val
        num_match = re.match(r"-?(?:0|[1-9]\d*)(?:\.\d+)?(?:[eE][+-]?\d+)?", self.text[self.pos :])
        if num_match:
            raw_num = num_match.group(0)
            end = self.pos + len(raw_num)
            if end < self.n and self.text[end] not in ",}] \t\r\n":
                raise ValueError(f"Unexpected trailing characters in scalar at pos {self.pos}")
            self.pos = end
            if any(c in raw_num for c in ".eE"):
                return float(raw_num)
            return int(raw_num)
        raise ValueError(f"Invalid value at pos {self.pos}: {self.text[self.pos : self.pos + 24]!r}")


_CALL_NAME_RE = re.compile(r"^call:([A-Za-z_][A-Za-z0-9_]*)\s*(\{.*)$", re.DOTALL)


def parse_function_calls(text: str) -> ParsedCalls:
    """Strictly parse all ``<start_function_call>call:NAME{...}<end_function_call>`` blocks.

    Rejects unclosed tags, missing ``call:`` prefixes, malformed escaped strings,
    duplicate keys, trailing junk inside call blocks, and unescaped string values.
    """
    calls: List[ToolCall] = []
    errors: List[str] = []
    stray_parts: List[str] = []
    has_markup = (
        TOK_SFC in text
        or TOK_EFC in text
        or "call:" in text
        and (TOK_ESC in text or "{" in text)
    )

    # Strip trailing <start_function_response> stop marker if emitted right after EFC.
    cleaned = text
    idx = 0
    n = len(cleaned)
    while idx < n:
        start = cleaned.find(TOK_SFC, idx)
        if start == -1:
            tail = cleaned[idx:]
            if TOK_EFC in tail:
                errors.append(f"Unexpected closing {TOK_EFC} without matching {TOK_SFC}")
                tail = tail.replace(TOK_EFC, "")
            if tail.strip():
                stray_parts.append(tail.strip())
            break
        prefix = cleaned[idx:start]
        if TOK_EFC in prefix:
            errors.append(f"Unexpected closing {TOK_EFC} before {TOK_SFC}")
            prefix = prefix.replace(TOK_EFC, "")
        if prefix.strip():
            stray_parts.append(prefix.strip())

        end = cleaned.find(TOK_EFC, start + len(TOK_SFC))
        if end == -1:
            errors.append(f"Unclosed {TOK_SFC} tag")
            break
        # Reject nested <start_function_call> inside a block
        inner = cleaned[start + len(TOK_SFC) : end]
        if TOK_SFC in inner:
            errors.append(f"Nested {TOK_SFC} inside call block")
            idx = end + len(TOK_EFC)
            continue
        raw = cleaned[start : end + len(TOK_EFC)]
        m = _CALL_NAME_RE.match(inner.strip())
        if not m:
            errors.append(f"Malformed call block: {inner.strip()!r}")
            idx = end + len(TOK_EFC)
            continue
        name = m.group(1)
        arg_text = m.group(2)
        try:
            parser = _FGValueParser(arg_text)
            args = parser.parse_object()
            parser.skip_ws()
            if parser.pos != parser.n:
                raise ValueError(f"Trailing characters after '}}': {arg_text[parser.pos :]!r}")
            calls.append(ToolCall(name=name, arguments=args, raw=raw))
        except ValueError as exc:
            errors.append(f"Invalid arguments for {name}: {exc}")
        idx = end + len(TOK_EFC)

    # Remove bare trailing <start_function_response> from stray text since FunctionGemma
    # uses token 50 as a legal stop token right after <end_function_call>.
    stray_text = " ".join(stray_parts).strip()
    if stray_text == TOK_SFR:
        stray_text = ""
    elif stray_text.endswith(TOK_SFR) and calls:
        stray_text = stray_text[: -len(TOK_SFR)].strip()
    elif stray_text.endswith(TOK_EOT):
        stray_text = stray_text[: -len(TOK_EOT)].strip()

    return ParsedCalls(
        calls=calls,
        errors=errors,
        stray_text=stray_text,
        has_call_markup=has_markup,
    )


# ---------------------------------------------------------------------------
# Canonicalization & schema validation
# ---------------------------------------------------------------------------

def normalize_color(value: str) -> Optional[str]:
    """Normalize a color name or hex code to lowercase ``#rrggbb``."""
    raw = value.strip().lower()
    if raw in CANONICAL_COLORS:
        return CANONICAL_COLORS[raw]
    m_short = _SHORT_HEX_RE.match(raw)
    if m_short:
        r, g, b = m_short.groups()
        return f"#{r}{r}{g}{g}{b}{b}"
    if _HEX_RE.match(raw):
        return "#" + raw.lstrip("#")
    return None


def resolve_timezone(value: str) -> Optional[str]:
    """Resolve a city name, abbreviation, or IANA zone to a valid IANA name."""
    raw = value.strip()
    if not raw:
        return None
    low = re.sub(r"\s+", " ", raw.lower())
    if low in _TIMEZONE_ALIASES:
        return _TIMEZONE_ALIASES[low]
    # Try direct IANA lookup (case-preserving first, then simple title case).
    for candidate in (raw, raw.replace(" ", "_")):
        try:
            ZoneInfo(candidate)
            return candidate
        except ZoneInfoNotFoundError:
            continue
    return None


def normalize_expression(expr: str) -> str:
    """Lightly normalize harmless math formatting differences for comparison."""
    s = expr.strip()
    s = s.replace("×", "*").replace("÷", "/").replace("−", "-").replace("^", "**")
    s = re.sub(r"\s+", "", s)
    return s.lower()


def canonicalize_call(name: str, arguments: Mapping[str, Any]) -> Tuple[str, Dict[str, Any]]:
    """Canonicalize tool name and argument values for deterministic comparison."""
    cname = name.strip()
    out: Dict[str, Any] = {}
    for k in sorted(arguments.keys()):
        v = arguments[k]
        if v is None:
            continue
        if cname == "set_ring_light":
            if k == "color" and isinstance(v, str):
                norm = normalize_color(v)
                out[k] = norm if norm is not None else v.strip().lower()
            elif k in ("pattern", "direction") and isinstance(v, str):
                val = v.strip().lower().replace("-", "").replace(" ", "")
                if k == "direction":
                    if val in ("cw", "clockwise"):
                        val = "clockwise"
                    elif val in ("ccw", "counterclockwise", "anticlockwise"):
                        val = "counterclockwise"
                out[k] = val
            elif k == "brightness" and isinstance(v, (int, float)) and not isinstance(v, bool):
                out[k] = int(round(v))
            elif k == "speed" and isinstance(v, (int, float)) and not isinstance(v, bool):
                out[k] = round(float(v), 2)
            else:
                out[k] = v
        elif cname == "get_weather":
            if k == "location" and isinstance(v, str):
                out[k] = re.sub(r"\s+", " ", v.strip())
            elif k == "units" and isinstance(v, str):
                u = v.strip().lower()
                if u in ("c", "metric", "celsius", "centigrade"):
                    out[k] = "celsius"
                elif u in ("f", "imperial", "fahrenheit"):
                    out[k] = "fahrenheit"
                else:
                    out[k] = u
            else:
                out[k] = v
        elif cname == "calculate":
            if k == "expression" and isinstance(v, str):
                out[k] = v.strip().replace("×", "*").replace("÷", "/").replace("−", "-")
            else:
                out[k] = v
        elif cname == "get_time":
            if k == "timezone" and isinstance(v, str):
                resolved = resolve_timezone(v)
                out[k] = resolved if resolved is not None else v.strip()
            else:
                out[k] = v
        else:
            out[k] = v
    return cname, out


def validate_call(name: str, arguments: Mapping[str, Any]) -> Tuple[bool, List[str]]:
    """Validate a tool call strictly against schema, enums, types, and ranges."""
    errors: List[str] = []
    if name not in TOOL_SCHEMA_MAP:
        return False, [f"Unknown tool: {name!r}"]
    schema = TOOL_SCHEMA_MAP[name]
    params = schema["parameters"]
    props = params.get("properties", {})
    required = params.get("required", [])

    for req in required:
        if req not in arguments or arguments[req] is None:
            errors.append(f"Missing required argument: {req!r}")
    for key in arguments:
        if key not in props:
            errors.append(f"Unexpected argument {key!r} for tool {name!r}")

    if name == "set_ring_light":
        if "color" in arguments:
            c = arguments["color"]
            if not isinstance(c, str) or normalize_color(c) is None:
                errors.append(f"Invalid color: {c!r}")
        if "pattern" in arguments:
            p = arguments["pattern"]
            if not isinstance(p, str) or p.strip().lower() not in VALID_PATTERNS:
                errors.append(f"Invalid pattern: {p!r}; valid: {VALID_PATTERNS}")
        if "brightness" in arguments:
            b = arguments["brightness"]
            if isinstance(b, bool) or not isinstance(b, (int, float)):
                errors.append(f"brightness must be integer, got {type(b).__name__}")
            elif isinstance(b, float) and not b.is_integer():
                errors.append(f"brightness must be integer, got {b!r}")
            elif not (BRIGHTNESS_MIN <= int(b) <= BRIGHTNESS_MAX):
                errors.append(f"brightness {b} out of range [{BRIGHTNESS_MIN}, {BRIGHTNESS_MAX}]")
        if "speed" in arguments:
            s = arguments["speed"]
            if isinstance(s, bool) or not isinstance(s, (int, float)):
                errors.append(f"speed must be number, got {type(s).__name__}")
            elif not (SPEED_MIN <= float(s) <= SPEED_MAX):
                errors.append(f"speed {s} out of range [{SPEED_MIN}, {SPEED_MAX}]")
        if "direction" in arguments:
            d = arguments["direction"]
            if not isinstance(d, str) or d.strip().lower() not in VALID_DIRECTIONS:
                errors.append(f"Invalid direction: {d!r}; valid: {VALID_DIRECTIONS}")

    elif name == "get_weather":
        if "location" in arguments:
            loc = arguments["location"]
            if not isinstance(loc, str) or not loc.strip():
                errors.append("location must be a non-empty string")
        if "units" in arguments:
            u = arguments["units"]
            if not isinstance(u, str) or u.strip().lower() not in VALID_WEATHER_UNITS:
                errors.append(f"Invalid units: {u!r}; valid: {VALID_WEATHER_UNITS}")

    elif name == "calculate":
        if "expression" in arguments:
            expr = arguments["expression"]
            if not isinstance(expr, str) or not expr.strip():
                errors.append("expression must be a non-empty string")
            else:
                try:
                    safe_calculate(expr)
                except ValueError as exc:
                    errors.append(f"Invalid math expression: {exc}")

    elif name == "get_time":
        if "timezone" in arguments:
            tz = arguments["timezone"]
            if not isinstance(tz, str) or resolve_timezone(tz) is None:
                errors.append(f"Unrecognized timezone or city: {tz!r}")

    return len(errors) == 0, errors


# ---------------------------------------------------------------------------
# Safe math evaluator & deterministic mock/reference executors
# ---------------------------------------------------------------------------

_BIN_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY_OPS = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}
_MATH_FUNCS = {
    "sqrt": math.sqrt,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "log": math.log,
    "log10": math.log10,
    "exp": math.exp,
    "abs": abs,
    "round": round,
    "floor": math.floor,
    "ceil": math.ceil,
}
_MATH_CONSTS = {
    "pi": math.pi,
    "e": math.e,
}


def safe_calculate(expression: str) -> float:
    """Safely evaluate arithmetic/trig/log expressions via AST walking (no eval)."""
    cleaned = expression.strip().replace("^", "**").replace("×", "*").replace("÷", "/").replace("−", "-")
    if not cleaned:
        raise ValueError("Empty expression")
    if len(cleaned) > 256:
        raise ValueError("Expression too long")
    try:
        tree = ast.parse(cleaned, mode="eval")
    except SyntaxError as exc:
        raise ValueError(f"Syntax error: {exc.msg}") from exc

    def _eval(node: ast.AST) -> Any:
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            return float(node.value)
        if isinstance(node, ast.Name) and node.id in _MATH_CONSTS:
            return _MATH_CONSTS[node.id]
        if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
            left = _eval(node.left)
            right = _eval(node.right)
            if isinstance(node.op, ast.Pow) and abs(right) > 1000:
                raise ValueError("Exponent out of safe bounds")
            try:
                res = _BIN_OPS[type(node.op)](left, right)
            except (ZeroDivisionError, OverflowError, ValueError) as exc:
                raise ValueError(str(exc)) from exc
            if not isinstance(res, (int, float)) or not math.isfinite(res):
                raise ValueError("Non-finite result")
            return float(res)
        if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
            return float(_UNARY_OPS[type(node.op)](_eval(node.operand)))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _MATH_FUNCS:
            if node.keywords:
                raise ValueError("Keyword arguments are not supported")
            args = [_eval(a) for a in node.args]
            fn = _MATH_FUNCS[node.func.id]
            try:
                if node.func.id == "round" and len(args) == 2:
                    res = round(args[0], int(args[1]))
                else:
                    res = fn(*args)
            except (TypeError, ValueError, OverflowError) as exc:
                raise ValueError(str(exc)) from exc
            if not math.isfinite(res):
                raise ValueError("Non-finite result")
            return float(res)
        raise ValueError(f"Unsupported syntax node: {type(node).__name__}")

    result = _eval(tree)
    return int(result) if float(result).is_integer() and abs(result) < 1e15 else round(float(result), 6)


_WEATHER_CONDITIONS = (
    ("sunny and clear", 10, 0),
    ("partly cloudy", 35, 10),
    ("overcast", 78, 25),
    ("light rain", 86, 70),
    ("breezy and mild", 40, 15),
    ("crisp and clear", 15, 5),
    ("foggy", 92, 30),
)

DEFAULT_REFERENCE_NOW = _dt.datetime(2026, 12, 28, 18, 30, 0, tzinfo=_dt.timezone.utc)


def _det_seed(key: str) -> int:
    return int(hashlib.sha256(key.encode("utf-8")).hexdigest()[:8], 16)


def execute_tool(
    name: str,
    arguments: Optional[Mapping[str, Any]] = None,
    *,
    reference_now: Optional[_dt.datetime] = None,
    state: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Deterministic mock/reference executor for eval & RLVR rollouts."""
    args = dict(arguments or {})
    cname, cargs = canonicalize_call(name, args)
    ok, errs = validate_call(cname, cargs)
    if not ok:
        return {"ok": False, "error": "; ".join(errs)}

    if cname == "set_ring_light":
        ring = state if state is not None else {}
        color = cargs.get("color", ring.get("color", "#00e5ff"))
        pattern = cargs.get("pattern", ring.get("pattern", "solid"))
        brightness = cargs.get("brightness", ring.get("brightness", 80))
        speed = cargs.get("speed", ring.get("speed", 1.0))
        direction = cargs.get("direction", ring.get("direction", "clockwise"))
        if state is not None:
            state.update(
                color=color,
                pattern=pattern,
                brightness=brightness,
                speed=speed,
                direction=direction,
            )
        return {
            "ok": True,
            "color": color,
            "pattern": pattern,
            "brightness": brightness,
            "speed": speed,
            "direction": direction,
        }

    if cname == "get_device_telemetry":
        ring = state or {}
        return {
            "temp_c": 46.2,
            "cpu_pct": 18.4,
            "ram_free_mib": 194,
            "ram_total_mib": 512,
            "active_visitors": 7,
            "req_per_sec": 3.2,
            "uptime_hours": 142.5,
            "engine": "rust-biscuit",
            "ring_color": ring.get("color", "#00e5ff"),
            "ring_pattern": ring.get("pattern", "aurora"),
        }

    if cname == "get_weather":
        loc = cargs["location"]
        units = cargs.get("units", "fahrenheit")
        seed = _det_seed(loc.lower())
        condition, humidity_base, precip = _WEATHER_CONDITIONS[seed % len(_WEATHER_CONDITIONS)]
        temp_c = round(-2 + (seed % 34) + ((seed >> 8) % 10) * 0.1, 1)
        temp_f = round(temp_c * 9 / 5 + 32, 1)
        wind_kph = 5 + ((seed >> 12) % 24)
        if units == "celsius":
            return {
                "location": loc,
                "condition": condition,
                "temp": temp_c,
                "units": "celsius",
                "humidity_pct": min(98, humidity_base + (seed % 9)),
                "wind_kph": wind_kph,
                "precip_chance_pct": precip,
            }
        return {
            "location": loc,
            "condition": condition,
            "temp": temp_f,
            "units": "fahrenheit",
            "humidity_pct": min(98, humidity_base + (seed % 9)),
            "wind_mph": round(wind_kph * 0.621371, 1),
            "precip_chance_pct": precip,
        }

    if cname == "calculate":
        expr = cargs["expression"]
        val = safe_calculate(expr)
        return {"expression": expr, "result": val}

    if cname == "get_time":
        tz_name = cargs["timezone"]
        now = reference_now or DEFAULT_REFERENCE_NOW
        if now.tzinfo is None:
            now = now.replace(tzinfo=_dt.timezone.utc)
        local_dt = now.astimezone(ZoneInfo(tz_name))
        return {
            "timezone": tz_name,
            "local_time": local_dt.strftime("%H:%M"),
            "date": local_dt.strftime("%Y-%m-%d"),
            "weekday": local_dt.strftime("%A"),
            "utc_offset": local_dt.strftime("%z"),
        }

    return {"ok": False, "error": f"Unhandled tool: {cname}"}
