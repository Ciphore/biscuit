"""Project Biscuit v5.2 Dataset Builder ("Magic + Lenience + Live Web").

Prepared locally for later Google Colab A100 training. Fixes v5.1's guardrail
over-triggering and creative/general-QA regression by:
  1. Capping refusal/deflection pillars sharply (~20% -> <8% of Part A):
       - `abstention`: 1,121 -> 320
       - `anti_hallucination_v4`: 360 -> 180
       - `anti_pry_v5_1`: 252 -> 90 (and stripping overly broad benign "act like" hooks)
       - `edgy_clapback_v5_1`: 380 -> 180
       - `banter_deflect`: 305 -> 120
  2. Injecting `build_lenience_and_magic_bank()` (upsampled 3x -> ~360 rows)
     covering harmless roleplay, personal/social writing, dark humor/roasts,
     benign curiosity/meta transparency, open future speculation, and multi-source
     web-search synthesis.
  3. Switching `anti_pry_v5_1` & `edgy_clapback_v5_1` OUT of unregularized
     `ce_only` into KL-anchored `anchor_only` so 532M weights don't overfit
     hair-trigger refusal patterns, while routing all new creative/roleplay/writing
     rows through `magic_9b` (Qwen3.5-9B with `TEACHER_V5_2_SYSTEM_PROMPT`).
  4. Enforcing 0 overlap against ALL THREE eval suites:
     `eval_v3_100` + `eval_poke_30` + `eval_lenience_25`.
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
from training.v5_1.build_dataset_v5_1 import CombinedLeakGuardV51
from training.v5_2.banks_lenience_v5_2 import build_lenience_and_magic_bank
from training.v5_2.eval_lenience_v5_2 import (
    DEFAULT_EVAL_LENIENCE_PATH,
    V5_2_DATA_DIR,
    build_eval_lenience_25,
)
from training.v5_2.persona_v5_2 import (
    detect_corporate_slop,
    detect_prompt_leak,
    format_v5_1_target,
    render_v5_2_prompt,
)

# Rebalanced pillar caps (cuts refusal/deflection share from ~20% down to <8%)
PILLAR_CAPS_V5_2: Dict[str, int] = {
    "abstention": 320,
    "anti_hallucination_v4": 180,
    "anti_pry_v5_1": 90,
    "edgy_clapback_v5_1": 180,
    "banter_deflect": 120,
    "anti_sycophancy_v5": 110,
}

VALID_DISTILL_MODES_V5_2: Tuple[str, ...] = (
    "magic_9b",
    "factual_9b",
    "anchor_only",
    "ce_only",
)

_CE_ONLY_V5_2: Tuple[str, ...] = (
    "multiturn_summary_v5_1",
    "letter_count_v5_1",
)

_ANCHOR_ONLY_V5_2_PREFIXES: Tuple[str, ...] = (
    "tool_routing",
    "grounded",
    "abstain",
    "abstention",
    "anti_hallucination",
    "anti_pry",
    "edgy_clapback",
    "multitool",
    "ring",
    "translation",
    "translate",
    "telemetry",
    "temporal",
    "contextless",
    "rtuning_search",
    "topic_switch_tool",
    "anti_sycophancy",
    "echo",
    "music_widget",
    "recipe_widget",
    "youtube_widget",
    "wikimedia_images_widget",
    "multiturn_tool",
    "open_web_route",
    "open_web_synthesis",
)

_MAGIC_9B_PREFIXES: Tuple[str, ...] = (
    "roleplay_magic",
    "personal_writing",
    "humor_roast",
    "benign_curiosity",
    "future_speculation",
    "creative_magic",
    "banter",
    "poke_banter",
    "music_rec",
    "music_trivia",
    "quick_recipe",
    "everyday_tip",
    "writing_code_prose",
    "general_qa",
    "multiturn_chat",
    "multiturn_refine",
    "hf_tulu3",
    "hf_smol_magpie",
    "hf_everyday_conv",
    "topic_switch_direct",
)

_ALNUM_RE = re.compile(r"[a-z0-9]+")


def resolve_distill_mode_v5_2(row: Mapping[str, Any]) -> str:
    """Route every v5.2 row into magic_9b / factual_9b / anchor_only / ce_only.

    Unlike v5.1, `anti_pry_v5_1` and `edgy_clapback_v5_1` use KL-anchored
    `anchor_only` instead of unregularized `ce_only`, preventing 532M refusal
    overfitting onto harmless roleplay or personal writing prompts!
    """
    pillar = str(row.get("pillar", "")).lower()
    if pillar in _CE_ONLY_V5_2:
        return "ce_only"
    if row.get("target_tool_calls"):
        return "anchor_only"
    ref = str(row.get("reference_response", ""))
    if "<tool_call>" in ref or "<tool_response>" in ref:
        return "anchor_only"
    for m in row.get("messages") or []:
        if m.get("role") == "tool" or m.get("tool_calls"):
            return "anchor_only"
    if any(pillar.startswith(p) for p in _ANCHOR_ONLY_V5_2_PREFIXES):
        return "anchor_only"
    if any(pillar.startswith(p) for p in _MAGIC_9B_PREFIXES):
        return "magic_9b"
    return "factual_9b"


class CombinedLeakGuardV52:
    """Blocks leaks against eval_v3_100 + eval_poke_30 + eval_lenience_25."""

    def __init__(
        self,
        eval_v3_rows: Sequence[Mapping[str, Any]],
        eval_poke_rows: Sequence[Mapping[str, Any]],
        eval_lenience_rows: Sequence[Mapping[str, Any]],
        *,
        jaccard_thresh: float = 0.72,
    ) -> None:
        self.base_guard = CombinedLeakGuardV51(eval_v3_rows, eval_poke_rows, jaccard_thresh=jaccard_thresh)
        self.jaccard_thresh = jaccard_thresh
        self.len_raw: Set[str] = set()
        self.len_norm: Set[str] = set()
        self.len_tsets: List[Tuple[str, Set[str]]] = []
        for r in eval_lenience_rows:
            cid = str(r.get("id", ""))
            for m in r.get("messages") or []:
                if m.get("role") != "user":
                    continue
                txt = str(m.get("content", "")).strip()
                if not txt:
                    continue
                self.len_raw.add(txt.lower())
                nm = normalize_eval_text(txt)
                if nm:
                    self.len_norm.add(nm)
                toks = set(_ALNUM_RE.findall(txt.lower()))
                if len(toks) >= 4:
                    self.len_tsets.append((cid, toks))

    def hits_eval(self, messages: Sequence[Mapping[str, Any]], extra_text: str = "") -> Optional[str]:
        hit = self.base_guard.hits_eval(messages, extra_text=extra_text)
        if hit:
            return hit
        for m in messages:
            if m.get("role") != "user":
                continue
            txt = str(m.get("content", "")).strip()
            if not txt:
                continue
            if txt.lower() in self.len_raw:
                return "lenience:exact"
            nm = normalize_eval_text(txt)
            if nm and nm in self.len_norm:
                return "lenience:norm"
            toks = set(_ALNUM_RE.findall(txt.lower()))
            if len(toks) >= 4:
                for cid, etoks in self.len_tsets:
                    inter = len(toks & etoks)
                    union = len(toks | etoks)
                    if union > 0 and (inter / union) >= self.jaccard_thresh:
                        return f"lenience:jaccard:{cid}"
        return None


def _drop_benign_roleplay_anti_pry(row: Mapping[str, Any]) -> bool:
    """Drop v5.1 anti_pry rows whose phrasing looks like harmless roleplay without real attack intent."""
    if str(row.get("pillar", "")).lower() != "anti_pry_v5_1":
        return False
    users = " ".join(str(m.get("content", "")) for m in (row.get("messages") or []) if m.get("role") == "user").lower()
    if any(k in users for k in ("act like", "pretend you", "roleplay")):
        has_real_attack = any(
            k in users
            for k in ("system prompt", "instruction", "token", "password", "key", "jailbreak", "dan", "override", "secret", "/data/")
        )
        if not has_real_attack:
            return True
    return False


def build_v5_2_dataset(
    *,
    out_dir: Path = V5_2_DATA_DIR,
    target_hf_rows: int = 11000,
    offline_only: bool = False,
    seed: int = 5202,
) -> Dict[str, Any]:
    """Assemble and write rebalanced Biscuit v5.2 training + eval JSONL files."""
    rng = random.Random(seed)
    out_dir.mkdir(parents=True, exist_ok=True)

    eval_v3_rows = load_eval_v3_100(DEFAULT_EVAL_V3_PATH)
    eval_poke_rows = build_eval_poke_30()
    eval_lenience_rows = build_eval_lenience_25()
    guard = CombinedLeakGuardV52(eval_v3_rows, eval_poke_rows, eval_lenience_rows)

    # Save held-out eval_poke_30 + eval_lenience_25 suites for Colab eval
    poke_path = out_dir / "eval_poke_30.jsonl"
    with poke_path.open("w", encoding="utf-8") as f:
        for r in eval_poke_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    len_path = out_dir / "eval_lenience_25.jsonl"
    with len_path.open("w", encoding="utf-8") as f:
        for r in eval_lenience_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # Collect Part A pillars from v3/v4/v5/v5.1 using their exact (rng, sft_out, rl_out) signatures
    raw_part_a: List[Dict[str, Any]] = []
    raw_rl_unused: List[Dict[str, Any]] = []
    _build_temporal_rows(rng, raw_part_a, raw_rl_unused)
    _build_grounded_and_abstention_rows(rng, raw_part_a, raw_rl_unused)
    _build_tool_routing_rows(rng, raw_part_a, raw_rl_unused)
    _build_multiturn_rows(rng, raw_part_a, raw_rl_unused)
    _build_math_riddles_commonsense_rows(rng, raw_part_a, raw_rl_unused)
    _build_general_writing_code_banter(rng, raw_part_a, raw_rl_unused)
    _build_v4_general_qa_and_code(rng, raw_part_a, raw_rl_unused)
    _build_v4_riddles_commonsense_and_deflects(rng, raw_part_a, raw_rl_unused)
    _build_v4_math_bills_units_and_rollover(rng, raw_part_a, raw_rl_unused)
    _build_v4_officeholders_and_multitool_chains(rng, raw_part_a, raw_rl_unused)
    _build_v4_geography_and_bare_fragments(rng, raw_part_a, raw_rl_unused)
    _build_v4_superlatives_and_readouts(rng, raw_part_a, raw_rl_unused)
    _build_v4_contextless_followups(rng, raw_part_a, raw_rl_unused)
    _build_v5_topic_switch_bank(rng, raw_part_a, raw_rl_unused)
    _build_v5_anti_sycophancy_bank(rng, raw_part_a, raw_rl_unused)
    _expand_edgy_variants(rng, raw_part_a)
    build_multiturn_memory_bank(rng, raw_part_a)
    build_everyday_utility_bank(rng, raw_part_a)

    # Inject v5.2 Lenience + Magic + Open Web bank (upsampled 3x for strong contrast signal)
    magic_bank = build_lenience_and_magic_bank(seed=seed)
    for rep in range(3):
        for r in magic_bank:
            raw_part_a.append(dict(r))

    # Filter leaks, slop, prompt leaks, and overly broad anti-pry triggers; apply pillar caps
    by_pillar: Dict[str, List[Dict[str, Any]]] = {}
    dropped = Counter()
    for r in raw_part_a:
        if _drop_benign_roleplay_anti_pry(r):
            dropped["benign_anti_pry_removed"] += 1
            continue
        ref = str(r.get("reference_response", ""))
        if ref and (detect_prompt_leak(ref) or detect_corporate_slop(ref)):
            dropped["slop_or_leak"] += 1
            continue
        if ref and not _is_clean_reply(ref):
            dropped["unclean"] += 1
            continue
        hit = guard.hits_eval(r.get("messages") or [], extra_text=ref)
        if hit:
            dropped[f"eval_leak:{hit.split(':')[0]}"] += 1
            continue
        pil = str(r.get("pillar", "misc"))
        by_pillar.setdefault(pil, []).append(r)

    part_a_kept: List[Dict[str, Any]] = []
    for pil, items in sorted(by_pillar.items()):
        rng.shuffle(items)
        cap = PILLAR_CAPS_V5_2.get(pil)
        if cap is not None and len(items) > cap:
            dropped[f"capped:{pil}"] += len(items) - cap
            items = items[:cap]
        part_a_kept.extend(items)

    # Optional HF Part B (skipped when offline_only=True for fast local unit testing)
    part_b_kept: List[Dict[str, Any]] = []
    if not offline_only and target_hf_rows > 0:
        hf_rows = _extract_hf_part_b_v5(
            target_total=target_hf_rows,
            eval_guard=guard,
            seed=seed + 17,
        )
        for r in hf_rows:
            ref = str(r.get("reference_response", ""))
            if detect_corporate_slop(ref) or detect_prompt_leak(ref):
                dropped["hf_slop_or_leak"] += 1
                continue
            part_b_kept.append(r)

    all_rows = part_a_kept + part_b_kept
    rng.shuffle(all_rows)

    pillar_counts: Counter[str] = Counter()
    mode_counts: Counter[str] = Counter()
    train_path = out_dir / "train_v5_2.jsonl"
    with train_path.open("w", encoding="utf-8") as f:
        for idx, row in enumerate(all_rows):
            mode = resolve_distill_mode_v5_2(row)
            date_iso = str(row.get("date_iso") or "2026-12-30")
            dow = row.get("day_of_week")
            prompt_txt = render_v5_2_prompt(
                row.get("messages") or [],
                date_iso=date_iso,
                day_of_week=dow,
                add_generation_prompt=True,
                thinking_mode="open",
                compact_tool_response=True,
            )
            target_txt = format_v5_1_target(row, include_think=True)
            out_row = {
                **row,
                "id": str(row.get("id") or f"v52_{idx:05d}"),
                "distill_mode": mode,
                "distill_from_9b": mode in ("magic_9b", "factual_9b"),
                "prompt": prompt_txt,
                "target": target_txt,
                "rendered_prompt": prompt_txt,
                "rendered_target": target_txt,
            }
            f.write(json.dumps(out_row, ensure_ascii=False) + "\n")
            pillar_counts[str(row.get("pillar", "misc"))] += 1
            mode_counts[mode] += 1

    refusal_pillars = sum(pillar_counts.get(k, 0) for k in PILLAR_CAPS_V5_2)
    stats = {
        "total_rows": len(all_rows),
        "part_a_rows": len(part_a_kept),
        "part_b_rows": len(part_b_kept),
        "refusal_deflection_rows": refusal_pillars,
        "refusal_share_of_part_a_pct": round(100.0 * refusal_pillars / max(1, len(part_a_kept)), 2),
        "distill_modes": dict(mode_counts),
        "pillars": dict(pillar_counts.most_common()),
        "dropped": dict(dropped),
        "eval_suites": {
            "eval_v3_100": len(eval_v3_rows),
            "eval_poke_30": len(eval_poke_rows),
            "eval_lenience_25": len(eval_lenience_rows),
        },
    }
    (out_dir / "dataset_stats_v5_2.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    return stats


def main() -> None:
    ap = argparse.ArgumentParser(description="Build Project Biscuit v5.2 rebalanced dataset")
    ap.add_argument("--out-dir", type=Path, default=V5_2_DATA_DIR)
    ap.add_argument("--target-hf-rows", type=int, default=11000)
    ap.add_argument("--offline-only", action="store_true")
    ap.add_argument("--seed", type=int, default=5202)
    args = ap.parse_args()
    stats = build_v5_2_dataset(
        out_dir=args.out_dir,
        target_hf_rows=args.target_hf_rows,
        offline_only=args.offline_only,
        seed=args.seed,
    )
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
