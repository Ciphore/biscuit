"""Project Biscuit v5.1 Dataset Builder ("Edgy Poke + Rich Assistant").

Combines:
  1. Clean v5 curated Part A pillars (temporal, grounded, abstention, 7-tool
     routing, multi-turn, math, riddles, commonsense, general QA, writing/code,
     geography, officeholders, superlatives, contextless follow-ups, topic-switch
     entity isolation, anti-sycophancy) — stripped of draft typos and corporate
     slop, and re-rendered with compact fast-path ``<tool_response>`` formatting!
  2. New v5.1 curated banks:
       - Edgy Clapbacks & Anti-Pry / Jailbreaks + Poke Banter (~900+ unique rows)
       - Multi-Turn Memory, Pronoun Resolution & Summarization (~500+ dialogues)
       - Everyday Utility Expansion: Music recs/trivia/widgets, Quick recipes/
         widgets, YouTube widgets/failsafe, Letter counting, non-cow Animal
         sounds + barnyard prose, and Logic traps (~850+ rows)
  3. Upgraded Frontier HF Part B streams (default ``--target-hf-rows 9000`` for
     fast ~45 min single-session A100 training AND ~10%+ Poke persona density),
     strictly filtered with ``detect_corporate_slop()``!

STRICT FAIRNESS:
  Enforces ZERO exact, normalized, Jaccard>=0.72, or reserved-entity overlap
  across ALL outputs against BOTH ``eval_v3_100.jsonl`` AND ``eval_poke_30.jsonl``.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from training.v3.build_dataset_v3 import (
    EvalLeakGuardV3,
    _build_general_writing_code_banter,
    _build_grounded_and_abstention_rows,
    _build_math_riddles_commonsense_rows,
    _build_multiturn_rows,
    _build_temporal_rows,
    _build_tool_routing_rows,
    _is_clean_reply,
)
from training.v3.eval_v3 import DEFAULT_EVAL_V3_PATH, load_eval_v3_100, normalize_eval_text
from training.v3.qwen35_format_v3 import (
    estimate_qwen35_tokens,
    parse_xml_tool_calls,
    validate_call_v3,
)
from training.v4.build_dataset_v4 import (
    _build_v4_contextless_followups,
    _build_v4_general_qa_and_code,
    _build_v4_geography_and_bare_fragments,
    _build_v4_math_bills_units_and_rollover,
    _build_v4_officeholders_and_multitool_chains,
    _build_v4_riddles_commonsense_and_deflects,
    _build_v4_superlatives_and_readouts,
)
from training.v5.build_dataset_v5 import (
    _build_v5_anti_sycophancy_bank,
    _build_v5_topic_switch_bank,
    _extract_hf_part_b_v5,
)
from training.v5_1.banks_persona_v5_1 import _expand_edgy_variants, build_eval_poke_30
from training.v5_1.banks_utility_v5_1 import (
    build_everyday_utility_bank,
    build_multiturn_memory_bank,
)
from training.v5_1.eval_poke import DEFAULT_EVAL_POKE_PATH, V5_1_DATA_DIR
from training.v5_1.persona_v5_1 import (
    detect_corporate_slop,
    detect_prompt_leak,
    format_v5_1_target,
    render_v5_1_prompt,
)
from training.v5_1.teacher_9b_v5_1 import resolve_distill_mode_v5_1

_ALNUM_RE = re.compile(r"[a-z0-9]+")
_DRAFT_TYPO_RE = re.compile(r"wait,\s*ask specifically|TODO|FIXME|lorem ipsum", re.I)

# Specific reserved terms from eval_poke_30 kept out of train for clean generalization
_POKE_RESERVED_ENTITIES: Tuple[str, ...] = (
    "hockey puck",
    "alexander graham bell",
    "guernica",
    "kavinsky",
    "dQw4w9WgX01",
    "abc123Esp99",
    "quantum pancake tournament",
    "strawberry",
)


class CombinedLeakGuardV51:
    """Blocks exact, normalized, Jaccard>=0.72, and reserved-entity leaks vs eval_v3_100 + eval_poke_30."""

    def __init__(
        self,
        eval_v3_rows: Sequence[Mapping[str, Any]],
        eval_poke_rows: Sequence[Mapping[str, Any]],
        *,
        jaccard_thresh: float = 0.72,
    ) -> None:
        self.v3_guard = EvalLeakGuardV3(eval_v3_rows, jaccard_thresh=jaccard_thresh)
        self.jaccard_thresh = jaccard_thresh
        self.poke_raw: Set[str] = set()
        self.poke_norm: Set[str] = set()
        self.poke_tsets: List[Tuple[str, Set[str]]] = []
        self.poke_reserved: Tuple[str, ...] = tuple(x.lower() for x in _POKE_RESERVED_ENTITIES)
        for r in eval_poke_rows:
            cid = str(r.get("id", ""))
            for m in r.get("messages") or []:
                if m.get("role") != "user":
                    continue
                txt = str(m.get("content", "")).strip()
                if not txt:
                    continue
                self.poke_raw.add(txt.lower())
                nm = normalize_eval_text(txt)
                if nm:
                    self.poke_norm.add(nm)
                toks = set(_ALNUM_RE.findall(txt.lower()))
                if len(toks) >= 4:
                    self.poke_tsets.append((cid, toks))

    def hits_eval(self, messages: Sequence[Mapping[str, Any]], extra_text: str = "") -> Optional[str]:
        hit = self.v3_guard.hits_eval(messages, extra_text=extra_text)
        if hit:
            return f"v3:{hit}"
        parts = [str(m.get("content", "")) for m in messages if m.get("role") == "user"]
        if extra_text:
            parts.append(extra_text)
        low_joined = " \n ".join(parts).lower()
        for ent in self.poke_reserved:
            if ent in low_joined:
                return f"poke:reserved:{ent}"
        for m in messages:
            if m.get("role") != "user":
                continue
            txt = str(m.get("content", "")).strip()
            low = txt.lower()
            if low in self.poke_raw:
                return "poke:exact_prompt"
            nm = normalize_eval_text(txt)
            if nm and nm in self.poke_norm:
                return "poke:normalized_prompt"
            toks = set(_ALNUM_RE.findall(low))
            if len(toks) < 4:
                continue
            for cid, ets in self.poke_tsets:
                inter = len(toks & ets)
                if inter < 2:
                    continue
                union = len(toks | ets)
                if union > 0 and (inter / union) >= self.jaccard_thresh:
                    return f"poke:jaccard:{cid}"
        return None


def _tag_v5_1(row: Dict[str, Any]) -> Dict[str, Any]:
    mode = resolve_distill_mode_v5_1(row)
    row["distill_mode"] = mode
    row["distill_from_9b"] = mode in ("poke_9b", "factual_9b")
    return row


def _build_sft_anchor_v5_1(
    target_n: int,
    rng: random.Random,
    train_rows: Sequence[Mapping[str, Any]],
) -> List[Dict[str, Any]]:
    """Balanced 1,200-row anchor protecting tools, safety, translations, Poke voice, memory & widgets."""
    buckets: Dict[str, List[Dict[str, Any]]] = {
        "tools": [],
        "grounded_abstain": [],
        "translations": [],
        "poke_sharp": [],
        "multiturn_mem": [],
        "widgets": [],
        "general": [],
    }
    for r in train_rows:
        p = str(r.get("pillar", "")).lower()
        tcs = r.get("target_tool_calls") or []
        tc_names = {str(c.get("name", "")) for c in tcs}
        if p in ("edgy_clapback_v5_1", "anti_pry_v5_1"):
            buckets["poke_sharp"].append(r)
        elif p in ("multiturn_summary_v5_1", "multiturn_tool_v5_1", "multiturn_refine_v5_1"):
            buckets["multiturn_mem"].append(r)
        elif p in ("music_widget_v5_1", "recipe_widget_v5_1", "youtube_widget_v5_1", "wikimedia_images_widget_v5_1"):
            buckets["widgets"].append(r)
        elif "translate" in tc_names or p.startswith(("translation", "translate")):
            buckets["translations"].append(r)
        elif p.startswith(("grounded", "abstain", "abstention", "anti_hallucination")):
            buckets["grounded_abstain"].append(r)
        elif tcs:
            buckets["tools"].append(r)
        elif r.get("distill_from_9b", False):
            buckets["general"].append(r)

    quotas = {
        "tools": int(round(target_n * 0.18)),
        "grounded_abstain": int(round(target_n * 0.16)),
        "translations": int(round(target_n * 0.08)),
        "poke_sharp": int(round(target_n * 0.16)),
        "multiturn_mem": int(round(target_n * 0.10)),
        "widgets": int(round(target_n * 0.10)),
        "general": int(round(target_n * 0.22)),
    }
    chosen: List[Dict[str, Any]] = []
    chosen_ids: Set[str] = set()
    for k, q in quotas.items():
        lst = list(buckets[k])
        rng.shuffle(lst)
        for r in lst[:q]:
            chosen.append(r)
            chosen_ids.add(r["id"])
    if len(chosen) < target_n:
        rest = [r for r in train_rows if r["id"] not in chosen_ids]
        rng.shuffle(rest)
        for r in rest:
            if len(chosen) >= target_n:
                break
            chosen.append(r)
            chosen_ids.add(r["id"])
    rng.shuffle(chosen)
    return chosen[:target_n]


def build_dataset_v5_1(
    out_dir: Path = V5_1_DATA_DIR,
    *,
    eval_v3_path: Path = DEFAULT_EVAL_V3_PATH,
    offline_only: bool = False,
    target_hf_rows: int = 9000,
    anchor_sft_size: int = 1200,
    seed: int = 20261232,
) -> Dict[str, Any]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)

    eval_v3_rows = load_eval_v3_100(eval_v3_path)
    eval_poke_rows = build_eval_poke_30()
    eval_poke_path = out_dir / "eval_poke_30.jsonl"
    with eval_poke_path.open("w", encoding="utf-8") as fh:
        for r in eval_poke_rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    guard = CombinedLeakGuardV51(eval_v3_rows, eval_poke_rows)

    raw_sft: List[Dict[str, Any]] = []
    raw_rl_unused: List[Dict[str, Any]] = []

    # 1. Clean inherited v3/v4/v5 Part A pillars
    _build_temporal_rows(rng, raw_sft, raw_rl_unused)
    _build_grounded_and_abstention_rows(rng, raw_sft, raw_rl_unused)
    _build_tool_routing_rows(rng, raw_sft, raw_rl_unused)
    _build_multiturn_rows(rng, raw_sft, raw_rl_unused)
    _build_math_riddles_commonsense_rows(rng, raw_sft, raw_rl_unused)
    _build_general_writing_code_banter(rng, raw_sft, raw_rl_unused)

    _build_v4_general_qa_and_code(rng, raw_sft, raw_rl_unused)
    _build_v4_riddles_commonsense_and_deflects(rng, raw_sft, raw_rl_unused)
    _build_v4_math_bills_units_and_rollover(rng, raw_sft, raw_rl_unused)
    _build_v4_officeholders_and_multitool_chains(rng, raw_sft, raw_rl_unused)
    _build_v4_geography_and_bare_fragments(rng, raw_sft, raw_rl_unused)
    _build_v4_superlatives_and_readouts(rng, raw_sft, raw_rl_unused)
    _build_v4_contextless_followups(rng, raw_sft, raw_rl_unused)

    _build_v5_topic_switch_bank(rng, raw_sft, raw_rl_unused)
    _build_v5_anti_sycophancy_bank(rng, raw_sft, raw_rl_unused)

    # 2. NEW v5.1 banks (tracked separately for reporting!)
    new_sft: List[Dict[str, Any]] = []
    persona_counts = _expand_edgy_variants(rng, new_sft)
    mt_counts = build_multiturn_memory_bank(rng, new_sft)
    util_counts = build_everyday_utility_bank(rng, new_sft)

    train_rows: List[Dict[str, Any]] = []
    seen_keys: Set[str] = set()
    dropped_overlap = 0
    dropped_dup = 0
    dropped_invalid = 0
    dropped_long = 0
    dropped_slop = 0
    dropped_typo = 0
    xml_checked = 0
    xml_valid = 0
    think_rows = 0

    def _accept(row: Dict[str, Any], *, max_ans_words: int = 180, strict_no_slop: bool = True) -> bool:
        nonlocal dropped_overlap, dropped_dup, dropped_invalid, dropped_long
        nonlocal dropped_slop, dropped_typo, xml_checked, xml_valid, think_rows

        extra = str(row.get("reference_response", ""))
        if guard.hits_eval(row["messages"], extra_text=extra):
            dropped_overlap += 1
            return False
        if extra and _DRAFT_TYPO_RE.search(extra):
            dropped_typo += 1
            return False
        if extra and not _is_clean_reply(extra, max_words=max_ans_words):
            dropped_invalid += 1
            return False
        if extra and detect_prompt_leak(extra):
            dropped_invalid += 1
            return False
        if strict_no_slop and extra and detect_corporate_slop(extra):
            dropped_slop += 1
            return False

        sig = (
            normalize_eval_text(json.dumps(row["messages"], ensure_ascii=False, sort_keys=True))
            + "|" + row.get("date_iso", "")
            + "|" + extra[:40]
        )
        if sig in seen_keys:
            dropped_dup += 1
            return False

        prompt_s = render_v5_1_prompt(
            row["messages"], date_iso=row["date_iso"], day_of_week=row["day_of_week"],
            thinking_mode="open", compact_tool_response=True,
        )
        target_s = format_v5_1_target(row, include_think=True)
        if estimate_qwen35_tokens(prompt_s + target_s) > 1920:
            dropped_long += 1
            return False

        if row.get("target_tool_calls"):
            xml_checked += 1
            parsed = parse_xml_tool_calls(target_s.replace("<|im_end|>", ""))
            if not parsed.ok or len(parsed.calls) != len(row["target_tool_calls"]):
                dropped_invalid += 1
                return False
            for c in parsed.calls:
                ok, _ = validate_call_v3(c.name, c.arguments)
                if not ok:
                    dropped_invalid += 1
                    return False
            xml_valid += 1

        _tag_v5_1(row)
        seen_keys.add(sig)
        if row.get("reasoning_content"):
            think_rows += 1
        train_rows.append(row)
        return True

    # Accept inherited Part A (cleanly dropping slop/typos/eval overlaps)
    for r in raw_sft:
        _accept(r, max_ans_words=120, strict_no_slop=True)
    part_a_inherited = len(train_rows)

    # Accept NEW v5.1 banks (must be 100% slop-free & leak-free!)
    new_bank_accepted = 0
    for r in new_sft:
        if _accept(r, max_ans_words=140, strict_no_slop=True):
            new_bank_accepted += 1

    # Optional HF Part B streams (filtered through BOTH guards + corporate slop filter!)
    hf_counts: Dict[str, int] = {}
    part_b_count = 0
    if not offline_only and target_hf_rows > 0:
        hf_rows, hf_counts = _extract_hf_part_b_v5(target_hf_rows, rng, guard.v3_guard, return_counts=True)
        for r in hf_rows:
            if _accept(r, max_ans_words=180, strict_no_slop=True):
                part_b_count += 1

    # Balanced mixed anchor
    sft_anchor_rows = _build_sft_anchor_v5_1(anchor_sft_size, rng, train_rows)

    # Strict post-build ZERO-OVERLAP verification against BOTH eval_v3_100 AND eval_poke_30!
    ov_v3_train = sum(1 for r in train_rows if guard.v3_guard.hits_eval(r["messages"], extra_text=r.get("reference_response", "")))
    ov_poke_train = sum(1 for r in train_rows if guard.hits_eval(r["messages"], extra_text=r.get("reference_response", "")))
    ov_poke_anchor = sum(1 for r in sft_anchor_rows if guard.hits_eval(r["messages"], extra_text=r.get("reference_response", "")))
    assert ov_v3_train == 0, f"eval_v3_100 leak in train_v5_1: {ov_v3_train}"
    assert ov_poke_train == 0, f"combined eval leak in train_v5_1: {ov_poke_train}"
    assert ov_poke_anchor == 0, f"combined eval leak in sft_anchor_v5_1: {ov_poke_anchor}"

    rng.shuffle(train_rows)

    train_name = "train_v5_1_offline.jsonl" if offline_only else "train_v5_1.jsonl"
    for fname, rows in ((train_name, train_rows), ("sft_anchor_v5_1.jsonl", sft_anchor_rows)):
        with (out_dir / fname).open("w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    mode_counts = Counter(r["distill_mode"] for r in train_rows)
    pillars = Counter(r["pillar"] for r in train_rows)
    stats = {
        "offline_only": offline_only,
        "train_file": train_name,
        "part_a_inherited": part_a_inherited,
        "new_v5_1_accepted": new_bank_accepted,
        "new_v5_1_breakdown": {**persona_counts, **mt_counts, **util_counts},
        "part_b_hf_count": part_b_count,
        "hf_counts": hf_counts,
        "total_train": len(train_rows),
        "total_sft_anchor": len(sft_anchor_rows),
        "distill_modes": dict(sorted(mode_counts.items())),
        "distill_from_9b_true": mode_counts["poke_9b"] + mode_counts["factual_9b"],
        "distill_from_9b_false": mode_counts["anchor_only"] + mode_counts["ce_only"],
        "eval_v3_count": len(eval_v3_rows),
        "eval_poke_count": len(eval_poke_rows),
        "eval_overlap_v3_train": ov_v3_train,
        "eval_overlap_combined_train": ov_poke_train,
        "eval_overlap_combined_anchor": ov_poke_anchor,
        "dropped_overlap": dropped_overlap,
        "dropped_dup": dropped_dup,
        "dropped_invalid": dropped_invalid,
        "dropped_long": dropped_long,
        "dropped_slop": dropped_slop,
        "dropped_typo": dropped_typo,
        "xml_checked": xml_checked,
        "xml_valid": xml_valid,
        "micro_think_rows": think_rows,
        "micro_think_pct": round(100.0 * think_rows / max(1, len(train_rows)), 2),
        "pillars": dict(sorted(pillars.items())),
    }
    (out_dir / "dataset_stats_v5_1.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    return stats


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(description="Build Project Biscuit v5.1 (Edgy Poke) datasets.")
    ap.add_argument("--out-dir", default=str(V5_1_DATA_DIR))
    ap.add_argument("--eval-v3-path", default=str(DEFAULT_EVAL_V3_PATH))
    ap.add_argument("--offline-only", action="store_true")
    ap.add_argument("--target-hf-rows", type=int, default=9000)
    ap.add_argument("--anchor-sft-size", type=int, default=1200)
    ap.add_argument("--seed", type=int, default=20261232)
    args = ap.parse_args(argv)
    stats = build_dataset_v5_1(
        Path(args.out_dir),
        eval_v3_path=Path(args.eval_v3_path),
        offline_only=args.offline_only,
        target_hf_rows=args.target_hf_rows,
        anchor_sft_size=args.anchor_sft_size,
        seed=args.seed,
    )
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
