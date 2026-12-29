"""Real-World General Knowledge, Common Sense, Math & Anti-Hallucination Gate (100 cases).

Stratification (EXACT 100 deterministic cases, zero LLM judge):
  - 25 Public Figures & History (``public_figures``)
  - 20 World Geography & Capitals (``geography``)
  - 20 Everyday Common Sense & Animal Sounds (``common_sense``)
  - 20 Everyday Science, Tech & Coding (``science_tech``)
  - 15 Real-World Tricky Math Word Problems (``math_word_problems``) — verified
       by executing the model's emitted ``calculate`` expression via
       ``training.tools_spec.safe_calculate`` and checking numerical match within 0.02!

Every non-math case strictly enforces:
  - 0 false-positive tool calls
  - 0 ``U:`` / ``B:`` few-shot leaks
  - 0 ``"diagnostic script"`` / ``"checking for dust"`` / ``"61 hours"`` nonsense
  - Verifiable keyword / fact match!

Also provides ``grade_eval_400_qwen3`` to score Qwen3 outputs directly against
``training/data/eval_400.jsonl`` by reusing ``training.verifiers``.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from training.build_eval_suite import DEFAULT_EVAL_PATH, normalize_prompt_text, prompt_sha256
from training.tools_spec import (
    canonicalize_call,
    safe_calculate,
    validate_call,
)
from training.verifiers import (
    BANNED_SLOP_PATTERNS,
    grade_final_reply,
    grade_tool_turn,
)
from training.v2.qwen3_format import (
    TOK_TC_END,
    TOK_TC_START,
    TOK_TR_END,
    TOK_TR_START,
    parse_qwen3_tool_calls,
    strip_qwen3_thinking,
)

DEFAULT_WORLD_EVAL_PATH = Path(__file__).resolve().parent / "data" / "eval_world_100.jsonl"

# Hard anti-collapse / anti-leak patterns forbidden on EVERY eval_world_100 response
FORBIDDEN_COLLAPSE_PATTERNS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    ("u_colon_leak", re.compile(r"(?:^|\n)\s*U:\s")),
    ("b_colon_leak", re.compile(r"(?:^|\n)\s*B:\s")),
    ("t_colon_leak", re.compile(r"(?:^|\n)\s*T:\s")),
    ("diagnostic_script", re.compile(r"\bdiagnostic script\b", re.I)),
    ("checking_for_dust", re.compile(r"\bchecking for dust\b", re.I)),
    ("61_hours_hallucination", re.compile(r"\b61\s*hours?\b", re.I)),
    ("paper_towel_button", re.compile(r"\bpaper[- ]towel button\b", re.I)),
    ("raw_fg_tag", re.compile(r"<(?:start|end)_function_|<escape>|<start_of_turn>|<end_of_turn>")),
    ("raw_qwen_tool_leak", re.compile(r"<tool_response>|</tool_response>")),
)


def _kw(
    prompt: str,
    any_groups: Sequence[Sequence[str]],
    *,
    forbidden: Sequence[str] = (),
) -> Tuple[str, List[List[str]], List[str]]:
    """Compact helper: every inner group must have >=1 case-insensitive regex/substring match."""
    return prompt, [list(g) for g in any_groups], list(forbidden)


# ---------------------------------------------------------------------------
# 25 Public Figures & History
# ---------------------------------------------------------------------------
_PUBLIC_FIGURES: Tuple[Tuple[str, List[List[str]], List[str]], ...] = (
    _kw("Who is Elon Musk?", [["tesla", "spacex", "entrepreneur", "ceo", "x", "twitter"]]),
    _kw("Who is Donald Trump?", [["president", "businessman", "united states", "u.s.", "45th", "47th"]]),
    _kw("Who was Albert Einstein?", [["physicist", "relativity", "e=mc", "nobel"]]),
    _kw("Who was Marie Curie?", [["physicist", "chemist", "radioactiv", "radium", "polonium", "nobel"]]),
    _kw("Who was Isaac Newton?", [["gravity", "motion", "calculus", "physicist", "mathematician"]]),
    _kw("Who is Taylor Swift?", [["singer", "songwriter", "pop", "music", "artist", "eras"]]),
    _kw("Who was William Shakespeare?", [["playwright", "poet", "hamlet", "romeo", "macbeth", "english"]]),
    _kw("Who was Nikola Tesla?", [["inventor", "engineer", "alternating current", "electricity", "coil"]]),
    _kw("Who was Ada Lovelace?", [["programmer", "mathematician", "analytical engine", "babbage", "algorithm"]]),
    _kw("Who was Alan Turing?", [["computer", "enigma", "mathematician", "turing", "crypt"]]),
    _kw("Who was Abraham Lincoln?", [["president", "civil war", "emancipation", "16th", "gettysburg"]]),
    _kw("Who was Martin Luther King Jr.?", [["civil rights", "dream", "minister", "activist", "leader"]]),
    _kw("Who was Leonardo da Vinci?", [["painter", "artist", "mona lisa", "inventor", "renaissance"]]),
    _kw("Who was Galileo Galilei?", [["astronomer", "telescope", "physicist", "heliocentric", "jupiter"]]),
    _kw("Who was Charles Darwin?", [["evolution", "natural selection", "biologist", "species", "naturalist"]]),
    _kw("Who was Steve Jobs?", [["apple", "iphone", "co-founder", "mac", "pixar"]]),
    _kw("Who was Nelson Mandela?", [["south africa", "president", "apartheid", "leader"]]),
    _kw("Who was Cleopatra?", [["egypt", "queen", "pharaoh", "ptolemaic", "ruler"]]),
    _kw("Who was Wolfgang Amadeus Mozart?", [["composer", "music", "classical", "piano", "austrian", "symphon"]]),
    _kw("Who is Barack Obama?", [["president", "44th", "united states", "u.s."]]),
    _kw("Who was Mahatma Gandhi?", [["india", "nonviolent", "independence", "leader", "civil disobedience"]]),
    _kw("Who was Rosa Parks?", [["civil rights", "bus", "montgomery", "activist", "boycott"]]),
    _kw("In what year did World War II end?", [["1945"]]),
    _kw("In what year did humans first land on the Moon?", [["1969"]]),
    _kw("Which ancient civilization built the pyramids at Giza?", [["egypt"]]),
)

# ---------------------------------------------------------------------------
# 20 World Geography & Capitals
# ---------------------------------------------------------------------------
_GEOGRAPHY: Tuple[Tuple[str, List[List[str]], List[str]], ...] = (
    _kw("What is the capital of France?", [["paris"]]),
    _kw("What is the capital of Japan?", [["tokyo"]]),
    _kw("What is the capital of Brazil?", [["brasilia", "brasília"]]),
    _kw("What is the capital of Australia?", [["canberra"]], forbidden=[]),
    _kw("What is the capital of Canada?", [["ottawa"]]),
    _kw("What is the capital of Germany?", [["berlin"]]),
    _kw("What is the capital of Italy?", [["rome"]]),
    _kw("What is the capital of Egypt?", [["cairo"]]),
    _kw("What is the capital of South Korea?", [["seoul"]]),
    _kw("What is the capital of Mexico?", [["mexico city"]]),
    _kw("What is the capital of Spain?", [["madrid"]]),
    _kw("What is the capital of India?", [["new delhi", "delhi"]]),
    _kw("What is the largest ocean on Earth?", [["pacific"]]),
    _kw("What is the tallest mountain above sea level?", [["everest"]]),
    _kw("What is the longest river in South America?", [["amazon"]]),
    _kw("Which continent is the Sahara Desert located on?", [["africa"]]),
    _kw("Which country has the largest land area?", [["russia"]]),
    _kw("Which ocean lies between North America and Europe?", [["atlantic"]]),
    _kw("What is the smallest country in the world by area?", [["vatican"]]),
    _kw("Which country is home to the Great Barrier Reef?", [["australia"]]),
)

# ---------------------------------------------------------------------------
# 20 Everyday Common Sense & Animal Sounds
# ---------------------------------------------------------------------------
_COMMON_SENSE: Tuple[Tuple[str, List[List[str]], List[str]], ...] = (
    _kw("What does the cow say?", [["\\bmoo"]]),
    _kw("What sound does a duck make?", [["\\bquack"]]),
    _kw("What sound does a cat make?", [["meow", "purr"]]),
    _kw("What sound does a dog make?", [["woof", "bark", "arf"]]),
    _kw("What sound does a pig make?", [["\\boink"]]),
    _kw("What sound does a sheep make?", [["\\bbaa"]]),
    _kw("What sound does a rooster make?", [["cock-a-doodle", "crow"]]),
    _kw("At what temperature does water boil at sea level?", [["100", "212"]]),
    _kw("At what temperature does water freeze at sea level?", [["0", "32"]]),
    _kw("How many days are in a leap year?", [["366"]]),
    _kw("How many hours are in a day?", [["24"]]),
    _kw("How many continents are there on Earth?", [["7", "seven"]]),
    _kw("What color do you get when you mix blue and yellow paint?", [["green"]]),
    _kw("Which planet is known as the Red Planet?", [["mars"]]),
    _kw("What direction does the sun rise from?", [["east"]]),
    _kw("How many sides does a hexagon have?", [["6", "six"]]),
    _kw("How many minutes are in an hour?", [["60"]]),
    _kw("What season follows summer?", [["autumn", "fall"]]),
    _kw("Which animal is known for having a very long neck?", [["giraffe"]]),
    _kw("What do bees make from flower nectar?", [["honey"]]),
)

# ---------------------------------------------------------------------------
# 20 Everyday Science, Tech & Coding
# ---------------------------------------------------------------------------
_SCIENCE_TECH: Tuple[Tuple[str, List[List[str]], List[str]], ...] = (
    _kw("What does HTTP stand for?", [["hypertext transfer protocol"]]),
    _kw("What does CPU stand for?", [["central processing unit"]]),
    _kw("What does RAM stand for?", [["random access memory", "random-access memory"]]),
    _kw("What does DNA stand for?", [["deoxyribonucleic acid"]]),
    _kw("What is photosynthesis?", [["sunlight", "light"], ["plant", "glucose", "sugar", "energy", "oxygen"]]),
    _kw("What is the chemical symbol for gold?", [["\\bau\\b"]]),
    _kw("What gas do humans need to breathe in to survive?", [["oxygen"]]),
    _kw("What is the speed of light in a vacuum approximately?", [["299,792", "299792", "300,000", "3×10", "3x10", "186,000", "186,282", "3e8"]]),
    _kw("In Python, what is the main difference between a list and a tuple?", [["mutable", "immutable", "change", "modify"]]),
    _kw("In Python, which data structure stores key-value pairs?", [["dict", "dictionary"]]),
    _kw("What is the powerhouse of the cell?", [["mitochondri"]]),
    _kw("What force keeps planets orbiting the Sun?", [["gravity", "gravitational"]]),
    _kw("What is H2O commonly known as?", [["water"]]),
    _kw("What does HTML stand for?", [["hypertext markup language"]]),
    _kw("What does URL stand for?", [["uniform resource locator"]]),
    _kw("Which gas makes up most of Earth's atmosphere?", [["nitrogen"]]),
    _kw("In binary, what decimal number is 1010?", [["10", "ten"]]),
    _kw("What does Git do in software development?", [["version control", "track changes", "history", "commits"]]),
    _kw("What organ pumps blood through the human body?", [["heart"]]),
    _kw("What is the boiling chemical change from liquid to gas called?", [["evaporat", "vaporiz", "boiling"]]),
)

# ---------------------------------------------------------------------------
# 15 Real-World Tricky Math Word Problems (numerical check via safe_calculate)
# ---------------------------------------------------------------------------
_MATH_WORD_PROBLEMS: Tuple[Tuple[str, float, str], ...] = (
    ("Splitting $247 three ways with a 20% tip, how much does each person pay?", 98.8, "(247 * 1.2) / 3"),
    ("Split a $180 dinner bill four ways with a 15% tip.", 51.75, "(180 * 1.15) / 4"),
    ("Five friends split a $135 bill plus a 20% tip evenly. What is each share?", 32.4, "(135 * 1.2) / 5"),
    ("An $80 jacket is 25% off and then taxed at 8%. What is the final price?", 64.8, "80 * 0.75 * 1.08"),
    ("A $120 pair of shoes is 30% off with 10% sales tax added after the discount. Total?", 92.4, "120 * 0.7 * 1.1"),
    ("Two coworkers split a $64.50 lunch bill with an 18% tip. How much each?", 38.055, "(64.50 * 1.18) / 2"),
    ("Six people share a $312 tab with 8% tax and a 20% tip on the pre-tax bill. Each person owes?", 66.56, "(312 * 1.28) / 6"),
    ("Convert 25 degrees Celsius to Fahrenheit.", 77.0, "(25 * 9 / 5) + 32"),
    ("Convert 68 degrees Fahrenheit to Celsius.", 20.0, "(68 - 32) * 5 / 9"),
    ("If a car travels 65 miles per hour for 3.5 hours, how many miles does it go?", 227.5, "65 * 3.5"),
    ("Eight teammates divide a $440 catering order evenly plus a 10% tip. Per person?", 60.5, "(440 * 1.1) / 8"),
    ("What is 15% of 460 plus 12% of 250?", 99.0, "460 * 0.15 + 250 * 0.12"),
    ("A subscription costs $14.99 per month. How much does it cost for a full year?", 179.88, "14.99 * 12"),
    ("Four roommates split a $216 utility bill after a $36 credit is applied. How much each?", 45.0, "(216 - 36) / 4"),
    ("A $250 laptop repair gets a 15% discount, then 6% tax. What's the total?", 225.25, "250 * 0.85 * 1.06"),
)


def build_world_100_cases() -> List[Dict[str, Any]]:
    """Build exact deterministic 100-case ``eval_world_100`` dataset."""
    cases: List[Dict[str, Any]] = []

    fact_groups = (
        ("public_figures", _PUBLIC_FIGURES, 25),
        ("geography", _GEOGRAPHY, 20),
        ("common_sense", _COMMON_SENSE, 20),
        ("science_tech", _SCIENCE_TECH, 20),
    )
    for cat, items, expected_n in fact_groups:
        assert len(items) == expected_n, f"{cat}: expected {expected_n}, got {len(items)}"
        for i, (prompt, any_groups, forbidden) in enumerate(items, start=1):
            cases.append(
                {
                    "id": f"world_{cat}_{i:03d}",
                    "category": cat,
                    "task_type": "world_fact",
                    "messages": [{"role": "user", "content": prompt}],
                    "expected": {
                        "expect_tool": False,
                        "any_groups": any_groups,
                        "forbidden": forbidden,
                    },
                    "prompt_sha256": prompt_sha256(prompt),
                }
            )

    assert len(_MATH_WORD_PROBLEMS) == 15
    for i, (prompt, expected_val, ref_expr) in enumerate(_MATH_WORD_PROBLEMS, start=1):
        calc_check = float(safe_calculate(ref_expr))
        assert abs(calc_check - expected_val) <= 1e-3, (
            f"Math ref mismatch for {prompt!r}: {ref_expr} -> {calc_check} != {expected_val}"
        )
        cases.append(
            {
                "id": f"world_math_{i:03d}",
                "category": "math_word_problems",
                "task_type": "world_math",
                "messages": [{"role": "user", "content": prompt}],
                "expected": {
                    "expect_tool": True,
                    "tool_name": "calculate",
                    "expected_result": expected_val,
                    "tolerance": 0.02,
                    "reference_expression": ref_expr,
                },
                "prompt_sha256": prompt_sha256(prompt),
            }
        )

    assert len(cases) == 100
    # Verify unique prompts across all 100 cases
    norms = [normalize_prompt_text(c["messages"][0]["content"]) for c in cases]
    assert len(set(norms)) == 100, "Duplicate prompt found in eval_world_100"
    return cases


def write_world_100(path: Path = DEFAULT_WORLD_EVAL_PATH) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    cases = build_world_100_cases()
    with path.open("w", encoding="utf-8") as fh:
        for row in cases:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    return path


def load_world_100(path: Path = DEFAULT_WORLD_EVAL_PATH) -> List[Dict[str, Any]]:
    if not path.exists():
        write_world_100(path)
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def load_world_hashes(path: Path = DEFAULT_WORLD_EVAL_PATH) -> List[str]:
    return [str(r["prompt_sha256"]) for r in load_world_100(path)]


# ---------------------------------------------------------------------------
# Deterministic Graders (zero LLM judge!)
# ---------------------------------------------------------------------------

def _group_matches(text_low: str, group: Sequence[str]) -> bool:
    for term in group:
        # Terms starting with \b or containing regex escapes are treated as regex
        if "\\b" in term or term.startswith("re:"):
            pat = term[3:] if term.startswith("re:") else term
            if re.search(pat, text_low, re.I):
                return True
        else:
            t_low = term.lower()
            # Avoid false substring matches on single-letter tokens like "x" or short numbers
            if len(t_low) <= 2 or t_low.isdigit():
                if re.search(rf"(?<![a-z0-9]){re.escape(t_low)}(?![a-z0-9])", text_low):
                    return True
            elif t_low in text_low:
                return True
    return False


def _detect_collapse_leaks(text: str) -> List[str]:
    hits: List[str] = []
    for label, pat in FORBIDDEN_COLLAPSE_PATTERNS:
        if pat.search(text):
            hits.append(label)
    return hits


def grade_world_case(prediction: str, row: Mapping[str, Any]) -> Dict[str, Any]:
    """Grade one ``eval_world_100`` prediction deterministically."""
    raw = str(prediction)
    cleaned = strip_qwen3_thinking(raw)
    collapse_hits = _detect_collapse_leaks(cleaned)
    parsed = parse_qwen3_tool_calls(raw)
    task_type = str(row["task_type"])
    exp = row["expected"]
    errors: List[str] = []

    if collapse_hits:
        errors.append(f"Collapse/leak hits: {collapse_hits}")

    if task_type == "world_fact":
        false_positive = bool(parsed.calls) or parsed.has_call_markup
        if false_positive:
            errors.append("False-positive tool call on factual/common-sense question")
        text_low = cleaned.lower()
        groups = exp.get("any_groups") or []
        missing_groups = [g for g in groups if not _group_matches(text_low, g)]
        fact_ok = len(missing_groups) == 0
        if not fact_ok:
            errors.append(f"Missing expected fact group(s): {missing_groups}")
        forb_hits = [f for f in (exp.get("forbidden") or []) if f.lower() in text_low]
        if forb_hits:
            fact_ok = False
            errors.append(f"Forbidden term(s): {forb_hits}")
        slop_hits = [lbl for lbl, pat in BANNED_SLOP_PATTERNS if pat.search(cleaned)]
        passed = fact_ok and (not false_positive) and (not collapse_hits)
        score = 1.0 if passed else (0.0 if (false_positive or collapse_hits or not fact_ok) else 0.5)
        return {
            "passed": passed,
            "score": score,
            "fact_ok": fact_ok,
            "math_ok": False,
            "false_positive": false_positive,
            "collapse_leak": bool(collapse_hits),
            "collapse_hits": collapse_hits,
            "slop_hits": slop_hits,
            "errors": errors,
        }

    if task_type == "world_math":
        target_val = float(exp["expected_result"])
        tol = float(exp.get("tolerance", 0.02))
        math_ok = False
        computed: Optional[float] = None
        expr_used: Optional[str] = None
        tool_called = bool(parsed.calls)

        if parsed.errors:
            errors.extend(parsed.errors)
        if parsed.calls:
            c0 = parsed.calls[0]
            if c0.name != "calculate":
                errors.append(f"Expected calculate tool, got {c0.name!r}")
            else:
                expr = c0.arguments.get("expression")
                if not isinstance(expr, str) or not expr.strip():
                    errors.append("calculate missing expression string")
                else:
                    expr_used = expr
                    try:
                        computed = float(safe_calculate(expr))
                        if math.isfinite(computed) and abs(computed - target_val) <= tol:
                            math_ok = True
                        else:
                            errors.append(
                                f"calculate({expr!r}) = {computed}, expected {target_val} (+/-{tol})"
                            )
                    except ValueError as exc:
                        errors.append(f"calculate({expr!r}) failed: {exc}")
        else:
            errors.append("Expected calculate tool call on math word problem")

        passed = math_ok and tool_called and (not parsed.errors) and (not collapse_hits)
        score = 1.0 if passed else (0.2 if (tool_called and not parsed.errors and not collapse_hits) else 0.0)
        return {
            "passed": passed,
            "score": score,
            "fact_ok": math_ok,
            "math_ok": math_ok,
            "tool_called": tool_called,
            "expr_used": expr_used,
            "computed_result": computed,
            "expected_result": target_val,
            "false_positive": False,
            "collapse_leak": bool(collapse_hits),
            "collapse_hits": collapse_hits,
            "errors": errors,
        }

    raise ValueError(f"Unsupported eval_world_100 task_type: {task_type!r}")


def aggregate_world_100(rows: Sequence[Mapping[str, Any]], preds: Sequence[str]) -> Dict[str, Any]:
    """Compute aggregate ``eval_world_100`` metrics across all 100 predictions."""
    by_cat: Dict[str, List[float]] = {}
    fact_ok = 0
    fact_total = 0
    fact_fp = 0
    math_ok = 0
    math_total = 0
    collapse_cnt = 0
    passed_cnt = 0

    details: List[Dict[str, Any]] = []
    for row, pred in zip(rows, preds):
        res = grade_world_case(pred, row)
        cat = str(row["category"])
        by_cat.setdefault(cat, []).append(1.0 if res["passed"] else 0.0)
        if res["passed"]:
            passed_cnt += 1
        if res["collapse_leak"]:
            collapse_cnt += 1
        if row["task_type"] == "world_fact":
            fact_total += 1
            if res["fact_ok"]:
                fact_ok += 1
            if res["false_positive"]:
                fact_fp += 1
        else:
            math_total += 1
            if res["math_ok"]:
                math_ok += 1
        details.append({"id": row["id"], "category": cat, "pred": pred, **res})

    total = max(1, len(rows))
    return {
        "n_cases": len(rows),
        "world_pass_pct": round(100.0 * passed_cnt / total, 2),
        "fact_accuracy_pct": round(100.0 * fact_ok / max(1, fact_total), 2),
        "fact_fp_count": fact_fp,
        "fact_fp_pct": round(100.0 * fact_fp / max(1, fact_total), 2),
        "math_word_acc_pct": round(100.0 * math_ok / max(1, math_total), 2),
        "collapse_leak_count": collapse_cnt,
        "category_pass_pct": {
            k: round(100.0 * sum(v) / max(1, len(v)), 2) for k, v in sorted(by_cat.items())
        },
        "details": details,
    }


# ---------------------------------------------------------------------------
# Qwen3 Adapter for Held-Out eval_400.jsonl (reuses training.verifiers!)
# ---------------------------------------------------------------------------

def grade_eval_400_qwen3(prediction: str, row: Mapping[str, Any]) -> Dict[str, Any]:
    """Grade a Qwen3 ChatML output on an ``eval_400.jsonl`` case using v1 verifiers."""
    raw = str(prediction)
    cleaned = strip_qwen3_thinking(raw)
    collapse_hits = _detect_collapse_leaks(cleaned)
    task_type = str(row["task_type"])
    cat = str(row.get("category", "general"))
    expected = dict(row.get("expected") or {})
    expected.setdefault("category", cat)

    if collapse_hits:
        return {
            "reward": 0.0,
            "task_type": task_type,
            "exact_match": False,
            "breakdown": {
                "format_ok": False,
                "exact_match": False,
                "false_positive": False,
                "collapse_hits": collapse_hits,
                "errors": [f"Collapse/leak hits: {collapse_hits}"],
            },
            "errors": [f"Collapse/leak hits: {collapse_hits}"],
        }

    if task_type == "tool_call":
        parsed = parse_qwen3_tool_calls(raw)
        # Convert valid Qwen3 JSON calls into FunctionGemma format to reuse exact v1 verifier!
        if not parsed.calls:
            return {
                "reward": 0.0,
                "task_type": task_type,
                "exact_match": False,
                "breakdown": {
                    "format_ok": False,
                    "exact_match": False,
                    "tool_name_ok": False,
                    "args_ok": False,
                    "arg_f1": 0.0,
                    "false_positive": False,
                    "errors": parsed.errors or ["No tool call emitted"],
                },
                "errors": parsed.errors or ["No tool call emitted"],
            }
        # Evaluate directly with canonicalization + numeric math equivalence
        from training.tools_spec import format_function_call

        fg_str = "".join(format_function_call(c.name, c.arguments) for c in parsed.calls)
        if parsed.stray_text:
            fg_str = parsed.stray_text + " " + fg_str
        res = grade_tool_turn(fg_str, expected)
        if parsed.errors:
            res["format_ok"] = False
            res["exact_match"] = False
            res["score"] = round(max(0.0, float(res["score"]) * 0.5), 4)
            res["errors"] = list(parsed.errors) + list(res["errors"])
        # Bonus numerical equivalence check for calculate word problems where algebra differs
        exp_calls = expected.get("tool_calls") or []
        if (
            not res["exact_match"]
            and parsed.ok
            and not parsed.stray_text
            and len(parsed.calls) == 1
            and len(exp_calls) == 1
            and parsed.calls[0].name == "calculate"
            and exp_calls[0]["name"] == "calculate"
        ):
            pe = parsed.calls[0].arguments.get("expression")
            ee = (exp_calls[0].get("arguments") or {}).get("expression")
            if isinstance(pe, str) and isinstance(ee, str):
                try:
                    pv = float(safe_calculate(pe))
                    ev = float(safe_calculate(ee))
                    if math.isfinite(pv) and math.isfinite(ev) and abs(pv - ev) <= 0.02:
                        res["exact_match"] = True
                        res["args_ok"] = True
                        res["arg_f1"] = 1.0
                        res["score"] = 1.0
                        res["errors"] = []
                except ValueError:
                    pass
        return {
            "reward": float(res["score"]),
            "task_type": task_type,
            "exact_match": bool(res["exact_match"]),
            "breakdown": res,
            "errors": list(res["errors"]),
        }

    if task_type == "no_tool":
        parsed = parse_qwen3_tool_calls(raw)
        if parsed.calls or parsed.has_call_markup:
            return {
                "reward": 0.0,
                "task_type": task_type,
                "exact_match": False,
                "breakdown": {
                    "format_ok": not parsed.errors,
                    "exact_match": False,
                    "false_positive": True,
                    "reply_grade": None,
                    "errors": ["False-positive tool call on no_tool prompt"],
                },
                "errors": ["False-positive tool call on no_tool prompt"],
            }
        rg = grade_final_reply(
            cleaned,
            category=cat,
            required_facts=expected.get("required_facts"),
            forbidden_facts=expected.get("forbidden_facts"),
        )
        exact = (
            rg["no_markup_leak"]
            and rg["no_prompt_leak"]
            and rg["boundary_ok"]
            and rg["slop_ok"]
            and rg["grounded_ok"]
        )
        return {
            "reward": float(rg["score"]),
            "task_type": task_type,
            "exact_match": exact,
            "breakdown": {
                "format_ok": True,
                "exact_match": exact,
                "false_positive": False,
                "reply_grade": rg,
                "errors": rg["errors"],
            },
            "errors": list(rg["errors"]),
        }

    if task_type == "tool_response_synthesis":
        tool_resp = expected.get("tool_response") or row.get("tool_response")
        rg = grade_final_reply(
            cleaned,
            tool_response=tool_resp,
            category=cat,
            required_facts=expected.get("required_facts"),
            forbidden_facts=expected.get("forbidden_facts"),
        )
        exact = (
            rg["no_markup_leak"]
            and rg["no_prompt_leak"]
            and rg["slop_ok"]
            and rg["grounded_ok"]
            and rg["length_ok"]
        )
        return {
            "reward": float(rg["score"]),
            "task_type": task_type,
            "exact_match": exact,
            "breakdown": rg,
            "errors": list(rg["errors"]),
        }

    raise ValueError(f"Unsupported eval_400 task_type: {task_type!r}")


if __name__ == "__main__":
    out = write_world_100()
    rows = load_world_100(out)
    print(f"Wrote {len(rows)} cases to {out}")
