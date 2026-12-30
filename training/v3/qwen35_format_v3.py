"""Canonical Qwen3.5 v3 ChatML prompt, XML tool format, validators, and FSM.

Byte-for-byte synced with Project Biscuit's Qwen3.5 C runtime contract
(`engine/src/main.c`, `daemon.c`, `tools.c`, `fsm.c`) and
`training/v3/export_qwen35_bsct.py`.
"""

from __future__ import annotations

import ast
import datetime as _dt
import hashlib
import json
import math
import operator
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

# ---------------------------------------------------------------------------
# Special tokens (exact match to export_qwen35_bsct.QWEN35_SPECIAL_TOKENS)
# ---------------------------------------------------------------------------

TOK_ENDOFTEXT = "<|endoftext|>"
TOK_IM_START = "<|im_start|>"
TOK_IM_END = "<|im_end|>"
TOK_TC_START = "<tool_call>"
TOK_TC_END = "</tool_call>"
TOK_TR_START = "<tool_response>"
TOK_TR_END = "</tool_response>"
TOK_THINK_START = "<think>"
TOK_THINK_END = "</think>"

QWEN35_SPECIAL_TOKENS: Tuple[str, ...] = (
    TOK_ENDOFTEXT,
    TOK_IM_START,
    TOK_IM_END,
    TOK_TC_START,
    TOK_TC_END,
    TOK_TR_START,
    TOK_TR_END,
    TOK_THINK_START,
    TOK_THINK_END,
)

EMPTY_THINK_PREFIX = f"{TOK_THINK_START}\n\n{TOK_THINK_END}\n\n"

# ---------------------------------------------------------------------------
# Canonical System Prefix (MUST match engine/src/main.c BYTE-FOR-BYTE!)
# ---------------------------------------------------------------------------

QWEN35_SYSTEM_PREFIX_TEMPLATE = (
    "<|im_start|>system\n"
    "You are Biscuit, a sharp, dry-witted AI running locally on a 2016 Amazon Echo Dot (4x Cortex-A53, 512 MiB RAM).\n"
    "Current date: {DATE_ISO} ({DAY_OF_WEEK}).\n"
    "Be direct, concise, and accurate. Add subtle dry humor when appropriate, never fluff.\n"
    "Strict grounding rules:\n"
    "- Use tools for live facts, weather, time, crypto/FX, scores, news, slang, translations, LED ring control, telemetry, or multi-step math.\n"
    "- Never invent facts, names, dates, or numbers. If a tool result does not contain the answer or fails, say plainly that you cannot verify it.\n"
    "- For future events after {DATE_ISO}, state that the event has not happened yet.\n"
    "- For impossible tasks (like listing all digits of pi), deflect briefly with wit instead of looping.\n"
    "\n"
    "Available tools (emit inside <tool_call><function=NAME><parameter=KEY>VALUE</parameter></function></tool_call>):\n"
    "- get_time(timezone)\n"
    "- calculate(expression)\n"
    "- get_device_telemetry()\n"
    "- set_ring_light(color, pattern, brightness, speed, direction)\n"
    "- get_weather(location)\n"
    "- web_search(query)\n"
    "- translate(text, target_lang, source_lang)<|im_end|>"
)

DAY_NAMES: Tuple[str, ...] = (
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
    "Sunday",
)


def resolve_date_and_day(date_iso: str, day_of_week: Optional[str] = None) -> Tuple[str, str]:
    """Validate YYYY-MM-DD and return `(date_iso, weekday_name)`."""
    d = _dt.date.fromisoformat(str(date_iso).strip())
    iso = d.isoformat()
    dow = day_of_week.strip() if day_of_week else DAY_NAMES[d.weekday()]
    return iso, dow


def render_qwen35_system_prefix(
    date_iso: str,
    day_of_week: Optional[str] = None,
    *,
    trailing_newline: bool = False,
) -> str:
    """Render canonical Qwen3.5 system prefix with exact byte-for-byte fidelity.

    Set ``trailing_newline=True`` when concatenating directly before
    ``<|im_start|>user\\n``.
    """
    iso, dow = resolve_date_and_day(date_iso, day_of_week)
    out = QWEN35_SYSTEM_PREFIX_TEMPLATE.replace("{DATE_ISO}", iso).replace("{DAY_OF_WEEK}", dow)
    if trailing_newline:
        out += "\n"
    return out


def compute_system_prefix_sha256(date_iso: str = "2026-12-29", day_of_week: Optional[str] = None) -> str:
    """SHA-256 hex digest of the rendered system prefix (without trailing newline)."""
    return hashlib.sha256(render_qwen35_system_prefix(date_iso, day_of_week).encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# Tool schemas & constants (matching engine/src/tools.c)
# ---------------------------------------------------------------------------

VALID_TOOLS_V3: Tuple[str, ...] = (
    "calculate",
    "get_device_telemetry",
    "get_time",
    "get_weather",
    "set_ring_light",
    "translate",
    "web_search",
)

TOOL_PARAM_ORDER: Dict[str, Tuple[str, ...]] = {
    "get_time": ("timezone",),
    "calculate": ("expression",),
    "get_device_telemetry": (),
    "set_ring_light": ("color", "pattern", "brightness", "speed", "direction"),
    "get_weather": ("location", "units"),
    "web_search": ("query",),
    "translate": ("text", "target_lang", "source_lang"),
}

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
VALID_WEATHER_UNITS: Tuple[str, ...] = ("celsius", "fahrenheit")
BRIGHTNESS_MIN = 15
BRIGHTNESS_MAX = 100
SPEED_MIN = 0.35
SPEED_MAX = 3.0

# Mirror of engine/src/tools.c kLangTable
LANG_ALIASES: Dict[str, str] = {
    "english": "en", "en": "en",
    "spanish": "es", "espanol": "es", "español": "es", "castilian": "es", "es": "es",
    "french": "fr", "francais": "fr", "français": "fr", "fr": "fr",
    "german": "de", "deutsch": "de", "de": "de",
    "italian": "it", "italiano": "it", "it": "it",
    "portuguese": "pt", "pt-br": "pt", "pt-pt": "pt", "pt": "pt",
    "japanese": "ja", "nihongo": "ja", "ja": "ja", "jp": "ja",
    "chinese": "zh-CN", "mandarin": "zh-CN", "simplified chinese": "zh-CN",
    "traditional chinese": "zh-TW", "zh-cn": "zh-CN", "zh-tw": "zh-TW", "zh": "zh-CN",
    "korean": "ko", "ko": "ko", "kr": "ko",
    "arabic": "ar", "ar": "ar",
    "farsi": "fa", "persian": "fa", "fa": "fa",
    "russian": "ru", "ru": "ru",
    "hindi": "hi", "hi": "hi",
    "turkish": "tr", "tr": "tr",
    "dutch": "nl", "nl": "nl",
    "polish": "pl", "pl": "pl",
    "vietnamese": "vi", "vi": "vi",
    "thai": "th", "th": "th",
    "greek": "el", "el": "el",
    "hebrew": "he", "he": "he", "iw": "he",
    "swedish": "sv", "sv": "sv",
    "ukrainian": "uk", "uk": "uk",
}

LANG_LABELS: Dict[str, str] = {
    "en": "English", "es": "Spanish", "fr": "French", "de": "German",
    "it": "Italian", "pt": "Portuguese", "ja": "Japanese", "zh-CN": "Chinese",
    "zh-TW": "Chinese", "ko": "Korean", "ar": "Arabic", "fa": "Persian",
    "ru": "Russian", "hi": "Hindi", "tr": "Turkish", "nl": "Dutch",
    "pl": "Polish", "vi": "Vietnamese", "th": "Thai", "el": "Greek",
    "he": "Hebrew", "sv": "Swedish", "uk": "Ukrainian",
}

CANONICAL_COLORS: Dict[str, str] = {
    "red": "#ff2a2a",
    "crimson": "#dc143c",
    "coral": "#ff6b57",
    "orange": "#ff7a00",
    "amber": "#ffb000",
    "gold": "#ffd000",
    "yellow": "#ffe600",
    "lime": "#84ff00",
    "green": "#22c55e",
    "emerald": "#10b981",
    "mint": "#34d399",
    "teal": "#14b8a6",
    "cyan": "#00e5ff",
    "aqua": "#00ffff",
    "ice": "#a5f3fc",
    "sky": "#38bdf8",
    "blue": "#3b82f6",
    "cobalt": "#2563eb",
    "indigo": "#6366f1",
    "violet": "#8b5cf6",
    "purple": "#a855f7",
    "lavender": "#c084fc",
    "magenta": "#ff00ff",
    "pink": "#ec4899",
    "rose": "#f43f5e",
    "white": "#ffffff",
    "warm white": "#ffd7a8",
    "cool white": "#e0f2fe",
    "off": "#000000",
}

_HEX_RE = re.compile(r"^#[0-9a-fA-F]{6}$")
_HEX_SHORT_RE = re.compile(r"^#([0-9a-fA-F])([0-9a-fA-F])([0-9a-fA-F])$")
_WS_RE = re.compile(r"\s+")


def normalize_color(raw: Any) -> Optional[str]:
    if not isinstance(raw, str):
        return None
    s = _WS_RE.sub(" ", raw.strip().lower())
    if _HEX_RE.match(s):
        return s
    m = _HEX_SHORT_RE.match(s)
    if m:
        return f"#{m.group(1)*2}{m.group(2)*2}{m.group(3)*2}"
    if s in CANONICAL_COLORS:
        return CANONICAL_COLORS[s]
    return None


def resolve_lang_code(raw: Any) -> Optional[str]:
    if not isinstance(raw, str):
        return None
    s = _WS_RE.sub(" ", raw.strip().lower()).rstrip("?.!,")
    return LANG_ALIASES.get(s)


# ---------------------------------------------------------------------------
# Safe AST arithmetic evaluator (matches engine/src/tools.c calculate)
# ---------------------------------------------------------------------------

_BIN_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY_OPS = {ast.UAdd: operator.pos, ast.USub: operator.neg}
_SAFE_FUNCS = {
    "sqrt": math.sqrt,
    "abs": abs,
    "round": round,
    "floor": math.floor,
    "ceil": math.ceil,
}


def safe_calculate(expr: str) -> float:
    """Evaluate a pure arithmetic expression safely via Python AST."""
    if not isinstance(expr, str):
        raise ValueError("expression must be a string")
    cleaned = expr.strip().replace("^", "**").replace("×", "*").replace("÷", "/").replace("−", "-")
    cleaned = cleaned.replace(",", "")
    if not cleaned or len(cleaned) > 160:
        raise ValueError("expression empty or too long")
    try:
        tree = ast.parse(cleaned, mode="eval")
    except SyntaxError as exc:
        raise ValueError(f"syntax error: {exc}") from exc

    def _eval(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            return float(node.value)
        if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
            return float(_UNARY_OPS[type(node.op)](_eval(node.operand)))
        if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
            left = _eval(node.left)
            right = _eval(node.right)
            if isinstance(node.op, ast.Pow) and abs(right) > 12:
                raise ValueError("exponent too large")
            if isinstance(node.op, (ast.Div, ast.FloorDiv, ast.Mod)) and right == 0.0:
                raise ValueError("division by zero")
            val = float(_BIN_OPS[type(node.op)](left, right))
            if not math.isfinite(val):
                raise ValueError("non-finite result")
            return val
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _SAFE_FUNCS:
            if node.keywords:
                raise ValueError("keyword arguments disallowed")
            args = [_eval(a) for a in node.args]
            val = float(_SAFE_FUNCS[node.func.id](*args))
            if not math.isfinite(val):
                raise ValueError("non-finite result")
            return val
        if isinstance(node, ast.Name) and node.id in ("pi", "e"):
            return math.pi if node.id == "pi" else math.e
        raise ValueError(f"unsupported expression node: {type(node).__name__}")

    return _eval(tree)


def fmt_num_trim(val: float, decimals: int = 6) -> str:
    if abs(val - round(val)) < 1e-9 and abs(val) < 1e15:
        return str(int(round(val)))
    s = f"{val:.{decimals}f}".rstrip("0").rstrip(".")
    return "0" if s in ("-0", "") else s


# ---------------------------------------------------------------------------
# Tool canonicalization & validation (all 7 tools)
# ---------------------------------------------------------------------------

def canonicalize_call_v3(name: str, arguments: Optional[Mapping[str, Any]] = None) -> Tuple[str, Dict[str, Any]]:
    nm = (name or "").strip()
    raw = dict(arguments or {})
    out: Dict[str, Any] = {}

    if nm == "set_ring_light":
        if "color" in raw and raw["color"] is not None:
            col = normalize_color(str(raw["color"]))
            out["color"] = col if col is not None else str(raw["color"]).strip().lower()
        if "pattern" in raw and raw["pattern"] is not None:
            out["pattern"] = str(raw["pattern"]).strip().lower()
        if "brightness" in raw and raw["brightness"] is not None:
            try:
                out["brightness"] = int(round(float(raw["brightness"])))
            except (TypeError, ValueError):
                out["brightness"] = raw["brightness"]
        if "speed" in raw and raw["speed"] is not None:
            try:
                out["speed"] = round(float(raw["speed"]), 2)
            except (TypeError, ValueError):
                out["speed"] = raw["speed"]
        if "direction" in raw and raw["direction"] is not None:
            d = str(raw["direction"]).strip().lower()
            out["direction"] = "clockwise" if d == "cw" else ("counterclockwise" if d == "ccw" else d)
        for k, v in raw.items():
            if k not in out and v is not None:
                out[k] = v
        return nm, out

    if nm == "get_weather":
        if "location" in raw and raw["location"] is not None:
            out["location"] = _WS_RE.sub(" ", str(raw["location"]).strip())
        if "units" in raw and raw["units"] is not None:
            u = str(raw["units"]).strip().lower()
            if u in ("c", "metric", "celsius"):
                out["units"] = "celsius"
            elif u in ("f", "imperial", "fahrenheit"):
                out["units"] = "fahrenheit"
            else:
                out["units"] = u
        for k, v in raw.items():
            if k not in out and v is not None:
                out[k] = v
        return nm, out

    if nm == "get_time":
        if "timezone" in raw and raw["timezone"] is not None:
            out["timezone"] = _WS_RE.sub(" ", str(raw["timezone"]).strip())
        for k, v in raw.items():
            if k not in out and v is not None:
                out[k] = v
        return nm, out

    if nm == "calculate":
        if "expression" in raw and raw["expression"] is not None:
            out["expression"] = _WS_RE.sub(" ", str(raw["expression"]).strip())
        for k, v in raw.items():
            if k not in out and v is not None:
                out[k] = v
        return nm, out

    if nm == "web_search":
        if "query" in raw and raw["query"] is not None:
            out["query"] = _WS_RE.sub(" ", str(raw["query"]).strip())
        for k, v in raw.items():
            if k not in out and v is not None:
                out[k] = v
        return nm, out

    if nm == "translate":
        if "text" in raw and raw["text"] is not None:
            out["text"] = str(raw["text"]).strip()
        if "target_lang" in raw and raw["target_lang"] is not None:
            tl = resolve_lang_code(str(raw["target_lang"]))
            out["target_lang"] = tl if tl is not None else str(raw["target_lang"]).strip()
        if "source_lang" in raw and raw["source_lang"] is not None and str(raw["source_lang"]).strip():
            sl_raw = str(raw["source_lang"]).strip()
            sl = resolve_lang_code(sl_raw)
            out["source_lang"] = sl if sl is not None else sl_raw
        for k, v in raw.items():
            if k not in out and v is not None and str(v).strip() != "":
                out[k] = v
        return nm, out

    if nm == "get_device_telemetry":
        for k, v in raw.items():
            if v is not None:
                out[k] = v
        return nm, out

    return nm, raw


def validate_call_v3(name: str, arguments: Optional[Mapping[str, Any]] = None) -> Tuple[bool, List[str]]:
    nm, args = canonicalize_call_v3(name, arguments)
    errs: List[str] = []
    if nm not in VALID_TOOLS_V3:
        return False, [f"unknown tool: {nm!r}"]

    if nm == "get_device_telemetry":
        if args:
            errs.append(f"unexpected args for get_device_telemetry: {sorted(args.keys())}")
        return not errs, errs

    if nm == "get_time":
        extra = set(args.keys()) - {"timezone"}
        if extra:
            errs.append(f"unexpected args: {sorted(extra)}")
        tz = args.get("timezone")
        if not isinstance(tz, str) or len(tz.strip()) < 2:
            errs.append("get_time requires non-empty 'timezone'")
        return not errs, errs

    if nm == "calculate":
        extra = set(args.keys()) - {"expression"}
        if extra:
            errs.append(f"unexpected args: {sorted(extra)}")
        expr = args.get("expression")
        if not isinstance(expr, str) or not expr.strip():
            errs.append("calculate requires non-empty 'expression'")
        else:
            try:
                safe_calculate(expr)
            except ValueError as exc:
                errs.append(f"invalid expression: {exc}")
        return not errs, errs

    if nm == "web_search":
        extra = set(args.keys()) - {"query"}
        if extra:
            errs.append(f"unexpected args: {sorted(extra)}")
        q = args.get("query")
        if not isinstance(q, str) or len(q.strip()) < 2:
            errs.append("web_search requires 'query' (>= 2 chars)")
        elif len(q.strip()) > 160:
            errs.append("web_search query exceeds 160 chars")
        return not errs, errs

    if nm == "get_weather":
        extra = set(args.keys()) - {"location", "units"}
        if extra:
            errs.append(f"unexpected args: {sorted(extra)}")
        loc = args.get("location")
        if not isinstance(loc, str) or len(loc.strip()) < 2:
            errs.append("get_weather requires non-empty 'location'")
        if "units" in args and args["units"] not in VALID_WEATHER_UNITS:
            errs.append(f"invalid units: {args['units']!r}")
        return not errs, errs

    if nm == "set_ring_light":
        allowed = {"color", "pattern", "brightness", "speed", "direction"}
        extra = set(args.keys()) - allowed
        if extra:
            errs.append(f"unexpected args: {sorted(extra)}")
        if not args:
            errs.append("set_ring_light requires at least one parameter")
        if "color" in args and normalize_color(str(args["color"])) is None:
            errs.append(f"invalid color: {args['color']!r}")
        if "pattern" in args and args["pattern"] not in VALID_PATTERNS:
            errs.append(f"invalid pattern: {args['pattern']!r}")
        if "direction" in args and args["direction"] not in VALID_DIRECTIONS:
            errs.append(f"invalid direction: {args['direction']!r}")
        if "brightness" in args:
            b = args["brightness"]
            if not isinstance(b, (int, float)) or isinstance(b, bool) or not (BRIGHTNESS_MIN <= b <= BRIGHTNESS_MAX):
                errs.append(f"brightness out of range [{BRIGHTNESS_MIN}, {BRIGHTNESS_MAX}]: {b!r}")
        if "speed" in args:
            s = args["speed"]
            if not isinstance(s, (int, float)) or isinstance(s, bool) or not (SPEED_MIN <= s <= SPEED_MAX):
                errs.append(f"speed out of range [{SPEED_MIN}, {SPEED_MAX}]: {s!r}")
        return not errs, errs

    if nm == "translate":
        extra = set(args.keys()) - {"text", "target_lang", "source_lang"}
        if extra:
            errs.append(f"unexpected args: {sorted(extra)}")
        txt = args.get("text")
        if not isinstance(txt, str) or not txt.strip():
            errs.append("translate requires non-empty 'text'")
        tl = args.get("target_lang")
        if not isinstance(tl, str) or resolve_lang_code(tl) is None:
            errs.append(f"invalid or missing target_lang: {tl!r}")
        if "source_lang" in args:
            sl = args["source_lang"]
            if not isinstance(sl, str) or (sl.lower() != "autodetect" and resolve_lang_code(sl) is None):
                errs.append(f"invalid source_lang: {sl!r}")
        return not errs, errs

    return False, [f"unhandled tool: {nm!r}"]


# ---------------------------------------------------------------------------
# Native Qwen3.5 XML Tool Call Formatter & Parser
# ---------------------------------------------------------------------------

@dataclass
class ToolCallV3:
    name: str
    arguments: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ParsedXMLCalls:
    ok: bool
    calls: List[ToolCallV3] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)
    has_call_markup: bool = False
    stray_text: str = ""


def _order_args(name: str, args: Mapping[str, Any]) -> List[Tuple[str, Any]]:
    pref = TOOL_PARAM_ORDER.get(name, ())
    ordered: List[Tuple[str, Any]] = []
    seen: Set[str] = set()
    for k in pref:
        if k in args and args[k] is not None:
            ordered.append((k, args[k]))
            seen.add(k)
    for k, v in args.items():
        if k not in seen and v is not None:
            ordered.append((k, v))
    return ordered


def _format_param_value(val: Any) -> str:
    if isinstance(val, float):
        return fmt_num_trim(val, decimals=2)
    if isinstance(val, (dict, list)):
        return json.dumps(val, ensure_ascii=False)
    return str(val)


def format_xml_tool_call(name: str, arguments: Optional[Mapping[str, Any]] = None) -> str:
    """Format a tool call in exact Qwen3.5 native XML format."""
    args = dict(arguments or {})
    lines = [TOK_TC_START, f"<function={name}>"]
    for k, v in _order_args(name, args):
        lines.append(f"<parameter={k}>")
        lines.append(_format_param_value(v))
        lines.append("</parameter>")
    lines.append("</function>")
    lines.append(TOK_TC_END)
    return "\n".join(lines)


def format_qwen35_tool_response(payload: Mapping[str, Any]) -> str:
    """Format a tool response user turn matching the runtime template exactly."""
    body = json.dumps(dict(payload), ensure_ascii=False)
    return f"{TOK_IM_START}user\n{TOK_TR_START}\n{body}\n{TOK_TR_END}{TOK_IM_END}\n"


_TC_BLOCK_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)
_FN_BLOCK_RE = re.compile(r"^\s*<function=([a-zA-Z0-9_]+)>\s*(.*?)\s*</function>\s*$", re.DOTALL)
_PARAM_BLOCK_RE = re.compile(r"<parameter=([a-zA-Z0-9_]+)>\n?(.*?)\n?</parameter>", re.DOTALL)
_THINK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL)


def strip_qwen35_thinking(text: str) -> Tuple[str, str]:
    """Split `<think>...</think>` prefix from final assistant content.

    Returns `(thinking, answer)`. If `<think>` is opened without `</think>`,
    returns `(text, "")` so graders catch truncated thoughts cleanly.
    """
    s = text or ""
    if TOK_THINK_END in s:
        m = _THINK_RE.search(s)
        if m:
            thinking = m.group(1).strip()
            answer = s[m.end() :].lstrip("\n").strip()
            return thinking, answer
        # Orphan </think>: take everything after the last </think>
        idx = s.rfind(TOK_THINK_END)
        return s[:idx].replace(TOK_THINK_START, "").strip(), s[idx + len(TOK_THINK_END) :].lstrip("\n").strip()
    if TOK_THINK_START in s:
        return s.split(TOK_THINK_START, 1)[1].strip(), ""
    return "", s.strip()


def parse_xml_tool_calls(text: str) -> ParsedXMLCalls:
    """Parse zero or more Qwen3.5 XML `<tool_call>` blocks strictly."""
    _, body = strip_qwen35_thinking(text)
    has_markup = any(tok in body for tok in ("<tool_call>", "</tool_call>", "<function=", "</function>", "<parameter="))
    if not has_markup:
        return ParsedXMLCalls(ok=True, calls=[], errors=[], has_call_markup=False, stray_text=body.strip())

    # Reject dangling/unbalanced <tool_call> tags
    if body.count("<tool_call>") != body.count("</tool_call>") or "<tool_call>" not in body:
        return ParsedXMLCalls(
            ok=False,
            calls=[],
            errors=["unbalanced <tool_call> tags"],
            has_call_markup=True,
            stray_text=body.strip(),
        )

    calls: List[ToolCallV3] = []
    errors: List[str] = []
    stray_parts: List[str] = []
    pos = 0

    for m in _TC_BLOCK_RE.finditer(body):
        gap = body[pos : m.start()].strip()
        if gap:
            stray_parts.append(gap)
        pos = m.end()
        inner = m.group(1)
        fm = _FN_BLOCK_RE.match(inner)
        if not fm:
            errors.append(f"malformed <function=...> block: {inner[:80]!r}")
            continue
        fn_name = fm.group(1).strip()
        param_body = fm.group(2)
        args: Dict[str, Any] = {}
        ppos = 0
        if param_body.count("<parameter=") != param_body.count("</parameter>"):
            errors.append(f"unbalanced <parameter> tags in {fn_name}")
            continue
        for pm in _PARAM_BLOCK_RE.finditer(param_body):
            pgap = param_body[ppos : pm.start()].strip()
            if pgap:
                errors.append(f"stray content between parameters in {fn_name}: {pgap[:40]!r}")
            ppos = pm.end()
            pkey = pm.group(1).strip()
            pval_raw = pm.group(2)
            # Strip at most one leading/trailing newline added by pretty XML formatting
            if pval_raw.startswith("\n"):
                pval_raw = pval_raw[1:]
            if pval_raw.endswith("\n"):
                pval_raw = pval_raw[:-1]
            if pkey in args:
                errors.append(f"duplicate parameter {pkey!r} in {fn_name}")
                continue
            if fn_name == "set_ring_light" and pkey == "brightness":
                try:
                    args[pkey] = int(round(float(pval_raw.strip())))
                except ValueError:
                    args[pkey] = pval_raw.strip()
            elif fn_name == "set_ring_light" and pkey == "speed":
                try:
                    args[pkey] = float(pval_raw.strip())
                except ValueError:
                    args[pkey] = pval_raw.strip()
            else:
                args[pkey] = pval_raw
        ptail = param_body[ppos:].strip()
        if ptail:
            errors.append(f"trailing content inside <function={fn_name}>: {ptail[:40]!r}")
        calls.append(ToolCallV3(name=fn_name, arguments=args))

    tail = body[pos:].strip()
    if tail:
        stray_parts.append(tail)

    stray_text = "\n".join(stray_parts).strip()
    ok = (len(errors) == 0) and (len(calls) > 0)
    return ParsedXMLCalls(ok=ok, calls=calls, errors=errors, has_call_markup=True, stray_text=stray_text)


# ---------------------------------------------------------------------------
# ChatML Prompt Renderer & Target Formatter
# ---------------------------------------------------------------------------

def render_qwen35_prompt(
    messages: Sequence[Mapping[str, Any]],
    *,
    date_iso: str,
    day_of_week: Optional[str] = None,
    add_generation_prompt: bool = True,
    thinking_mode: str = "open",
) -> str:
    """Render conversation into canonical Qwen3.5 Biscuit ChatML format.

    ``thinking_mode``:
      - ``"open"``: ends generation prompt at ``<|im_start|>assistant\\n`` so the
        model chooses empty ``<think>\\n\\n</think>\\n\\n`` (90% of rows) or concise
        micro-``<think>`` (multi-step math / riddles).
      - ``"empty"``: ends generation prompt at
        ``<|im_start|>assistant\\n<think>\\n\\n</think>\\n\\n`` matching ``daemon.c``'s
        zero-latency empty-think prefill.
      - ``"none"``: omits ``<think>`` blocks on earlier turns (history-only helper).
    """
    if thinking_mode not in ("open", "empty", "none"):
        raise ValueError(f"invalid thinking_mode: {thinking_mode!r}")

    parts: List[str] = [render_qwen35_system_prefix(date_iso, day_of_week, trailing_newline=True)]
    for msg in messages:
        role = str(msg.get("role", "user"))
        if role == "system":
            continue
        if role == "tool":
            content = msg.get("content")
            if isinstance(content, Mapping):
                parts.append(format_qwen35_tool_response(content))
            else:
                parts.append(f"{TOK_IM_START}user\n{TOK_TR_START}\n{str(content).strip()}\n{TOK_TR_END}{TOK_IM_END}\n")
        elif role == "assistant":
            body_parts: List[str] = []
            reasoning = str(msg.get("reasoning_content") or "").strip()
            if thinking_mode != "none":
                if reasoning:
                    body_parts.append(f"{TOK_THINK_START}\n{reasoning}\n{TOK_THINK_END}\n\n")
                else:
                    body_parts.append(EMPTY_THINK_PREFIX)
            tcs = msg.get("tool_calls") or []
            if tcs:
                blocks = []
                for tc in tcs:
                    fn = tc.get("function", tc)
                    blocks.append(format_xml_tool_call(fn["name"], fn.get("arguments") or {}))
                body_parts.append("\n".join(blocks))
            content = str(msg.get("content") or "").strip()
            if content:
                if tcs:
                    body_parts.append("\n")
                body_parts.append(content)
            parts.append(f"{TOK_IM_START}assistant\n{''.join(body_parts)}{TOK_IM_END}\n")
        else:
            content = str(msg.get("content", "")).strip()
            parts.append(f"{TOK_IM_START}user\n{content}{TOK_IM_END}\n")

    if add_generation_prompt:
        parts.append(f"{TOK_IM_START}assistant\n")
        if thinking_mode == "empty":
            parts.append(EMPTY_THINK_PREFIX)
    return "".join(parts)


def format_qwen35_target(row: Mapping[str, Any], *, include_think: bool = True) -> str:
    """Format canonical assistant training target ending with `<|im_end|>`."""
    reasoning = str(row.get("reasoning_content") or "").strip()
    tcs = row.get("target_tool_calls") or row.get("expected", {}).get("tool_calls") or []
    parts: List[str] = []
    if include_think:
        if reasoning:
            parts.append(f"{TOK_THINK_START}\n{reasoning}\n{TOK_THINK_END}\n\n")
        else:
            parts.append(EMPTY_THINK_PREFIX)
    if tcs:
        parts.append("\n".join(format_xml_tool_call(tc["name"], tc.get("arguments") or {}) for tc in tcs))
    else:
        ref = str(row.get("reference_response") or "").strip()
        if ref.endswith(TOK_IM_END):
            ref = ref[: -len(TOK_IM_END)].rstrip()
        parts.append(ref)
    return "".join(parts) + TOK_IM_END


def estimate_qwen35_tokens(text: str) -> int:
    """Conservative token estimate (UTF-8 aware, safe for length gating)."""
    # English/JSON averages ~3.6 chars/tok; non-ASCII UTF-8 bytes cost ~1.5-2.0 tok/char
    raw = text.encode("utf-8")
    ascii_b = sum(1 for b in raw if b < 128)
    non_ascii_b = len(raw) - ascii_b
    return max(1, int(math.ceil(ascii_b / 3.4 + non_ascii_b / 1.5)))


# ---------------------------------------------------------------------------
# Lightweight 7-Tool XML Prefix-Validating FSM (for HF eval in Stage 4)
# ---------------------------------------------------------------------------

class Qwen35XMLToolFSM:
    """Constrains Qwen3.5 generation so `<tool_call>` blocks obey exact XML grammar.

    Enforces:
      - Valid `<tool_call>\\n<function=NAME>\\n` opening for only the 7 registered tools.
      - Optional `<parameter=KEY>\\nVALUE\\n</parameter>\\n` blocks with valid parameter names.
      - Clean `</function>\\n</tool_call><|im_end|>` closure (no runaway unclosed XML).
      - Disallows stray `<tool_response>`, `<|im_start|>`, `</tool_call>` outside call mode.
    """

    def __init__(
        self,
        piece_strs: Sequence[str],
        *,
        im_end_id: int,
        eos_id: int,
        tc_start_id: int,
        tc_end_id: int,
        think_start_id: int,
        think_end_id: int,
        tr_start_id: int,
        tr_end_id: int,
        im_start_id: int,
        allow_think: bool = True,
        max_call_chars: int = 384,
    ) -> None:
        self.piece_strs = list(piece_strs)
        self.im_end_id = int(im_end_id)
        self.eos_id = int(eos_id)
        self.tc_start_id = int(tc_start_id)
        self.tc_end_id = int(tc_end_id)
        self.think_start_id = int(think_start_id)
        self.think_end_id = int(think_end_id)
        self.tr_start_id = int(tr_start_id)
        self.tr_end_id = int(tr_end_id)
        self.im_start_id = int(im_start_id)
        self.allow_think = bool(allow_think)
        self.max_call_chars = int(max_call_chars)

        self.forbidden_free: Set[int] = {
            self.tc_end_id,
            self.tr_start_id,
            self.tr_end_id,
            self.im_start_id,
        }
        if not self.allow_think:
            self.forbidden_free.add(self.think_start_id)
            self.forbidden_free.add(self.think_end_id)

        self.in_think = False
        self.state = "FREE"  # FREE | IN_CALL | AFTER_CALL | DONE
        self.call_buf = ""
        self._fn_prefixes = tuple(f"\n<function={nm}>\n" for nm in VALID_TOOLS_V3)
        self._fn_prefixes_alt = tuple(f"<function={nm}>" for nm in VALID_TOOLS_V3)

    @classmethod
    def from_hf_tokenizer(cls, tok: Any, *, allow_think: bool = True) -> "Qwen35XMLToolFSM":
        vs = len(tok)
        pieces = [tok.decode([i], skip_special_tokens=False) for i in range(vs)]

        def _tid(s: str) -> int:
            v = tok.convert_tokens_to_ids(s)
            return int(v) if isinstance(v, int) and v >= 0 else -1

        return cls(
            pieces,
            im_end_id=_tid(TOK_IM_END),
            eos_id=_tid(TOK_ENDOFTEXT),
            tc_start_id=_tid(TOK_TC_START),
            tc_end_id=_tid(TOK_TC_END),
            think_start_id=_tid(TOK_THINK_START),
            think_end_id=_tid(TOK_THINK_END),
            tr_start_id=_tid(TOK_TR_START),
            tr_end_id=_tid(TOK_TR_END),
            im_start_id=_tid(TOK_IM_START),
            allow_think=allow_think,
        )

    def clone(self) -> "Qwen35XMLToolFSM":
        c = Qwen35XMLToolFSM(
            self.piece_strs,
            im_end_id=self.im_end_id,
            eos_id=self.eos_id,
            tc_start_id=self.tc_start_id,
            tc_end_id=self.tc_end_id,
            think_start_id=self.think_start_id,
            think_end_id=self.think_end_id,
            tr_start_id=self.tr_start_id,
            tr_end_id=self.tr_end_id,
            im_start_id=self.im_start_id,
            allow_think=self.allow_think,
            max_call_chars=self.max_call_chars,
        )
        c.in_think = self.in_think
        c.state = self.state
        c.call_buf = self.call_buf
        return c

    def _valid_call_prefix(self, buf: str) -> bool:
        """Return True if `buf` (after `<tool_call>`) can still become a valid XML call."""
        s = buf.lstrip("\n")
        if not s:
            return True
        if not s.startswith("<"):
            return False
        # Stage A: matching `<function=NAME>`
        if ">" not in s:
            return any(p.startswith(s) for p in self._fn_prefixes_alt)
        end_tag = s.find(">") + 1
        head = s[:end_tag]
        fn_name = None
        for nm in VALID_TOOLS_V3:
            if head == f"<function={nm}>":
                fn_name = nm
                break
        if fn_name is None:
            return False
        rest = s[end_tag:].lstrip("\n")
        if not rest:
            return True
        allowed_params = set(TOOL_PARAM_ORDER[fn_name]) | ({"units"} if fn_name == "get_weather" else set())
        seen_params: Set[str] = set()
        # Walk zero or more `<parameter=K>...</parameter>` blocks then `</function>`
        while rest:
            if rest.startswith("</function>"):
                tail = rest[len("</function>") :].lstrip("\n")
                return tail == ""
            if "</function>".startswith(rest):
                return True
            if not rest.startswith("<parameter="):
                return "<parameter=".startswith(rest)
            gt = rest.find(">")
            if gt == -1:
                partial_key = rest[len("<parameter=") :]
                return any(k.startswith(partial_key) and k not in seen_params for k in allowed_params)
            pkey = rest[len("<parameter=") : gt]
            if pkey not in allowed_params or pkey in seen_params:
                return False
            seen_params.add(pkey)
            after_open = rest[gt + 1 :]
            close_idx = after_open.find("</parameter>")
            if close_idx == -1:
                # Make sure no bogus `<function=` or `<tool_call>` injected inside param value
                return "<tool_call>" not in after_open and "</function>" not in after_open
            rest = after_open[close_idx + len("</parameter>") :].lstrip("\n")
        return True

    def _is_ready_to_close(self, buf: str) -> bool:
        s = buf.strip()
        if not s.endswith("</function>"):
            return False
        parsed = parse_xml_tool_calls(f"{TOK_TC_START}\n{s}\n{TOK_TC_END}")
        if not parsed.ok or len(parsed.calls) != 1:
            return False
        ok, _ = validate_call_v3(parsed.calls[0].name, parsed.calls[0].arguments)
        return ok

    def feed_token(self, token_id: int) -> None:
        tid = int(token_id)
        if tid in (self.im_end_id, self.eos_id):
            self.state = "DONE"
            return
        if self.state == "FREE":
            if tid == self.think_start_id:
                self.in_think = True
            elif tid == self.think_end_id:
                self.in_think = False
            elif not self.in_think and tid == self.tc_start_id:
                self.state = "IN_CALL"
                self.call_buf = ""
        elif self.state == "IN_CALL":
            if tid == self.tc_end_id:
                self.state = "AFTER_CALL"
            elif 0 <= tid < len(self.piece_strs):
                self.call_buf += self.piece_strs[tid]
        elif self.state == "AFTER_CALL":
            self.state = "DONE"

    def apply_mask(self, scores: Any, inplace: bool = True) -> Any:
        """Mask disallowed token logits to `-inf` (supports torch.Tensor or np.ndarray)."""
        neg_inf = float("-inf")
        n = min(len(scores), len(self.piece_strs))
        is_torch = hasattr(scores, "masked_fill_") and hasattr(scores, "device")

        def _apply_bad_indices(bad_indices: List[int]) -> Any:
            if not bad_indices:
                return scores
            if is_torch:
                import torch

                idx = torch.tensor(bad_indices, dtype=torch.long, device=scores.device)
                scores.index_fill_(0, idx, neg_inf)
            else:
                for i in bad_indices:
                    scores[i] = neg_inf
            return scores

        if self.state in ("DONE", "AFTER_CALL"):
            if is_torch:
                scores[:n].fill_(neg_inf)
                if 0 <= self.im_end_id < n:
                    scores[self.im_end_id] = 0.0
            else:
                for i in range(n):
                    if i != self.im_end_id:
                        scores[i] = neg_inf
            return scores
        if self.state == "FREE":
            bad = [fid for fid in self.forbidden_free if 0 <= fid < n]
            if self.in_think:
                if 0 <= self.tc_start_id < n:
                    bad.append(self.tc_start_id)
                if 0 <= self.think_start_id < n:
                    bad.append(self.think_start_id)
            return _apply_bad_indices(bad)
        # IN_CALL
        can_close = self._is_ready_to_close(self.call_buf)
        force_close = len(self.call_buf) >= self.max_call_chars
        if force_close:
            keep_id = self.tc_end_id if can_close else self.im_end_id
            if is_torch:
                scores[:n].fill_(neg_inf)
                if 0 <= keep_id < n:
                    scores[keep_id] = 0.0
            else:
                for i in range(n):
                    if i != keep_id:
                        scores[i] = neg_inf
            return scores
        special_ban = {
            self.im_end_id, self.eos_id, self.im_start_id, self.tc_start_id,
            self.tr_start_id, self.tr_end_id, self.think_start_id, self.think_end_id,
        }
        any_allowed = False
        allowed_ids: List[int] = []
        for i in range(n):
            if i == self.tc_end_id:
                if can_close:
                    any_allowed = True
                    allowed_ids.append(i)
                continue
            if i in special_ban:
                continue
            pc = self.piece_strs[i]
            if not pc:
                continue
            if self._valid_call_prefix(self.call_buf + pc):
                any_allowed = True
                allowed_ids.append(i)
        if not any_allowed and 0 <= self.im_end_id < n:
            if is_torch:
                scores[:n].fill_(neg_inf)
                scores[self.im_end_id] = 0.0
            else:
                for i in range(n):
                    scores[i] = neg_inf
                scores[self.im_end_id] = 0.0
            return scores
        if is_torch:
            import torch

            keep_mask = torch.zeros(n, dtype=torch.bool)
            if allowed_ids:
                keep_mask[allowed_ids] = True
            scores[:n].masked_fill_(~keep_mask.to(scores.device), neg_inf)
        else:
            allowed_set = set(allowed_ids)
            for i in range(n):
                if i not in allowed_set:
                    scores[i] = neg_inf
        return scores


__all__ = [
    "BRIGHTNESS_MAX",
    "BRIGHTNESS_MIN",
    "CANONICAL_COLORS",
    "DAY_NAMES",
    "EMPTY_THINK_PREFIX",
    "LANG_ALIASES",
    "LANG_LABELS",
    "QWEN35_SPECIAL_TOKENS",
    "QWEN35_SYSTEM_PREFIX_TEMPLATE",
    "SPEED_MAX",
    "SPEED_MIN",
    "TOK_ENDOFTEXT",
    "TOK_IM_END",
    "TOK_IM_START",
    "TOK_TC_END",
    "TOK_TC_START",
    "TOK_THINK_END",
    "TOK_THINK_START",
    "TOK_TR_END",
    "TOK_TR_START",
    "TOOL_PARAM_ORDER",
    "VALID_DIRECTIONS",
    "VALID_PATTERNS",
    "VALID_TOOLS_V3",
    "VALID_WEATHER_UNITS",
    "ParsedXMLCalls",
    "Qwen35XMLToolFSM",
    "ToolCallV3",
    "canonicalize_call_v3",
    "compute_system_prefix_sha256",
    "estimate_qwen35_tokens",
    "fmt_num_trim",
    "format_qwen35_target",
    "format_qwen35_tool_response",
    "format_xml_tool_call",
    "normalize_color",
    "parse_xml_tool_calls",
    "render_qwen35_prompt",
    "render_qwen35_system_prefix",
    "resolve_date_and_day",
    "resolve_lang_code",
    "safe_calculate",
    "strip_qwen35_thinking",
    "validate_call_v3",
]
