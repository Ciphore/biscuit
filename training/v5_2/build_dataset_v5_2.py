"""Project Biscuit v5.2 Dataset Builder ("ChatGPT-Grade Local + Grounded + Exa Ready").

Prepared and verified locally for ONE clean Google Colab A100-80GB run:
  1. Completely removes v5.1's toxic roast-bot spam (`_expand_edgy_variants`),
     replacing it with clean calm banter & crisp zero-leak security deflections.
  2. Caps refusal/abstention pillars cleanly (<8% of Part A) so 532M weights focus
     on instruction following, coding, reasoning, natural synthesis, and multi-turn chat.
  3. Cleans legacy v3/v4 robotic "The snippet lists..." / "According to the snippet..."
     phrasing on non-abstention grounded rows while keeping anti-hallucination abstentions intact.
  4. Injects `build_lenience_and_magic_bank()` (upsampled 3x) covering natural Exa
     multi-source synthesis, calibrated "know when to search" routing (biographies,
     inventions, living/dead status, latest seasons), strict obedience, markdown tables,
     debugging, natural casual chat, roleplay, personal writing, and honest tool limits.
  5. Streams a ChatGPT-balanced Frontier HF Part B mix (upweighting `tulu-3`, `smoltalk`,
     `python_code`, `gsm8k`; slashing obscure 1-word `trivia_qa` 2500 -> 500 so 532M
     doesn't blurt random guesses instead of searching!).
  6. Enforces ZERO overlap against ALL FOUR held-out eval suites:
     `eval_v3_100` + `eval_poke_30` + `eval_lenience_25` + `eval_obedience_20`.
"""

from __future__ import annotations

import argparse
import hashlib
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
    _build_general_writing_code_banter,
    _build_grounded_and_abstention_rows,
    _build_math_riddles_commonsense_rows,
    _build_multiturn_rows,
    _build_temporal_rows,
    _build_tool_routing_rows,
    _is_clean_reply,
    _make_sft_row,
    _rand_date,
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
    _TOOL_MARKUP_RE,
    _build_v5_anti_sycophancy_bank,
    _build_v5_topic_switch_bank,
    _is_clean_hf_reply,
    _parse_hf_item_v5,
)
from training.v5_1.banks_persona_v5_1 import build_eval_poke_30
from training.v5_1.banks_utility_v5_1 import (
    build_everyday_utility_bank,
    build_multiturn_memory_bank,
)
from training.v5_1.build_dataset_v5_1 import CombinedLeakGuardV51
from training.v5_2.banks_lenience_v5_2 import build_lenience_and_magic_bank
from training.v5_2.eval_lenience_v5_2 import (
    V5_2_DATA_DIR,
    build_eval_lenience_25,
    build_eval_obedience_20,
)
from training.v5_2.persona_v5_2 import (
    detect_corporate_slop,
    detect_prompt_leak,
    detect_robotic_pref_or_snippet,
    format_v5_1_target,
    render_v5_2_prompt,
)

# Rebalanced pillar caps (slashed refusal/deflection share so 532M stays helpful, obedient & grounded)
PILLAR_CAPS_V5_2: Dict[str, int] = {
    "abstention": 240,
    "anti_hallucination_v4": 140,
    "banter_deflect": 40,
    "anti_sycophancy_v5": 90,
}

# ChatGPT-optimized HF Part B proportions (downweights obscure 1-word trivia_qa; upweights tulu3/smoltalk/code!)
HF_PART_B_V5_2_SPECS: Tuple[Tuple[str, Optional[str], int, str], ...] = (
    ("allenai/tulu-3-sft-mixture", "default", 5500, "tulu3"),
    ("HuggingFaceTB/smoltalk", "smol-magpie-ultra", 4000, "smol_magpie"),
    ("HuggingFaceTB/smoltalk", "everyday-conversations", 2000, "everyday_conv"),
    ("iamtarun/python_code_instructions_18k_alpaca", None, 1800, "python_code"),
    ("openai/gsm8k", "main", 1400, "gsm8k"),
    ("allenai/sciq", "default", 1200, "sciq"),
    ("allenai/ai2_arc", "ARC-Challenge", 900, "ai2_arc"),
    ("allenai/openbookqa", "main", 900, "openbookqa"),
    ("tau/commonsense_qa", None, 700, "commonsense_qa"),
    ("mandarjoshi/trivia_qa", "rc.nocontext", 500, "trivia_qa"),
)

# Legacy v5.1 over-baked catchphrases stripped from v5.2
_V5_1_ROAST_BLEED_RE = re.compile(
    r"whining to a puck|speaker puck|thrift[- ]store puck|stay mad|meatbag|hold this l\b|not your dad|rent[- ]free|clanker|wireback|no bitches|sybau",
    re.I,
)

# Clean robotic "According to the search result / snippet" prefixes on positive grounded answers
_ROBOTIC_SNIPPET_LEAD_RE = re.compile(
    r"^(?:according to the (?:[\w\s.&-]+ )?(?:search result|snippet)(?: cited in the snippet)?,\s*|"
    r"the (?:[\w\s.&-]+ )?snippet (?:lists|states|says|notes|reports)\s+(?:that\s+)?)",
    re.I,
)
_ROBOTIC_SNIPPET_TAIL_RE = re.compile(r"\s+in the (?:search result|snippet)\s*([.!?])?$", re.I)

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
    "tool_discipline",
    "instruction_obedience",
    "capability_boundary",
    "clean_security",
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
    "chatgpt_skills",
    "calm_banter",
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
    """Route every v5.2 row into magic_9b / factual_9b / anchor_only / ce_only."""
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


def _de_snippetize_grounded_reply(ref: str, pillar: str) -> str:
    """Strip robotic 'The snippet lists...' / 'According to the search result,' from positive answers.

    Strictly leaves abstention / anti-hallucination / anti-sycophancy rows untouched!
    """
    pl = (pillar or "").lower()
    if any(k in pl for k in ("abstain", "abstention", "anti_hallucination", "anti_sycophancy")):
        return ref
    s = ref.strip()
    if not s:
        return s
    cleaned = _ROBOTIC_SNIPPET_LEAD_RE.sub("", s).strip()
    cleaned = _ROBOTIC_SNIPPET_TAIL_RE.sub(lambda m: m.group(1) or ".", cleaned).strip()
    if cleaned and cleaned != s and len(cleaned.split()) >= 3:
        if cleaned[0].islower() and not cleaned.startswith(("http", "`")):
            cleaned = cleaned[0].upper() + cleaned[1:]
        return cleaned
    return s


class CombinedLeakGuardV52:
    """Blocks leaks against eval_v3_100 + eval_poke_30 + eval_lenience_25 + eval_obedience_20."""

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


def _compute_scaled_hf_caps_v5_2(target_rows: int) -> List[Tuple[str, Optional[str], int, str]]:
    total_raw = sum(cap for _, _, cap, _ in HF_PART_B_V5_2_SPECS)
    if target_rows <= 0:
        return []
    scaled: List[Tuple[str, Optional[str], int, str]] = []
    for ds_name, cfg_name, raw_cap, tag in HF_PART_B_V5_2_SPECS:
        sc = raw_cap if target_rows >= total_raw else max(1, int(round(raw_cap * target_rows / total_raw)))
        scaled.append((ds_name, cfg_name, sc, tag))
    return scaled


def _extract_hf_part_b_v5_2(
    target_rows: int,
    rng: random.Random,
    guard: CombinedLeakGuardV52,
) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    """Stream ChatGPT-balanced Frontier HF Part B rows with strict slop & leak filtering."""
    try:
        from datasets import load_dataset  # type: ignore
    except ImportError:
        print("  [Part B v5.2] 'datasets' unavailable; returning 0 HF rows.", flush=True)
        return [], {}

    rows: List[Dict[str, Any]] = []
    counts: Dict[str, int] = {}
    seen_fp: Set[str] = set()
    specs = _compute_scaled_hf_caps_v5_2(target_rows)

    def _try_add(rid: str, src: str, msgs: List[Dict[str, Any]], ans: str, think: str, max_words: int) -> bool:
        if len(rows) >= target_rows:
            return False
        if not _is_clean_hf_reply(ans, max_words=max_words):
            return False
        if detect_corporate_slop(ans) or detect_prompt_leak(ans) or detect_robotic_pref_or_snippet(ans):
            return False
        if any(_TOOL_MARKUP_RE.search(m.get("content", "")) for m in msgs):
            return False
        if sum(len(m.get("content", "").split()) for m in msgs) > 280:
            return False
        if guard.hits_eval(msgs, extra_text=ans):
            return False
        fp = hashlib.md5((msgs[0]["content"].lower().strip() + "||" + ans[:60].lower()).encode("utf-8")).hexdigest()
        if fp in seen_fp:
            return False
        seen_fp.add(fp)
        r = _make_sft_row(
            rid, f"hf_{src}", _rand_date(rng), msgs,
            reference_response=ans.strip(), reasoning_content=think,
            anchor_kl=True, source=src,
        )
        rows.append(r)
        return True

    for ds_name, cfg_name, src_cap, tag in specs:
        if len(rows) >= target_rows:
            counts[tag] = 0
            continue
        cnt = 0
        try:
            ds = (
                load_dataset(ds_name, cfg_name, split="train", streaming=True)
                if cfg_name else load_dataset(ds_name, split="train", streaming=True)
            )
            scanned = 0
            max_scan = max(120, src_cap * 16)
            for item in ds:
                if len(rows) >= target_rows or cnt >= src_cap or scanned >= max_scan:
                    break
                scanned += 1
                parsed = _parse_hf_item_v5(tag, item)
                if parsed is None:
                    continue
                msgs, ans, think, max_w = parsed
                if _try_add(f"hf52_{tag}_{cnt}", tag, msgs, ans, think, max_w):
                    cnt += 1
            print(f"  [Part B v5.2] {tag}: +{cnt} (cap={src_cap}, scanned={scanned})", flush=True)
        except Exception as exc:
            print(f"  [Part B v5.2] {tag} skip ({exc})", flush=True)
        counts[tag] = cnt

    return rows, counts


def build_v5_2_dataset(
    *,
    out_dir: Path = V5_2_DATA_DIR,
    target_hf_rows: int = 15000,
    offline_only: bool = False,
    seed: int = 5202,
) -> Dict[str, Any]:
    """Assemble and write ChatGPT-grade Biscuit v5.2 training + 4 eval JSONL files."""
    rng = random.Random(seed)
    out_dir.mkdir(parents=True, exist_ok=True)

    eval_v3_rows = load_eval_v3_100(DEFAULT_EVAL_V3_PATH)
    eval_poke_rows = build_eval_poke_30()
    eval_lenience_rows = build_eval_lenience_25()
    eval_obedience_rows = build_eval_obedience_20()
    guard = CombinedLeakGuardV52(
        eval_v3_rows,
        eval_poke_rows,
        list(eval_lenience_rows) + list(eval_obedience_rows),
    )

    # Save held-out eval suites for Colab evaluation
    for fname, erows in (
        ("eval_poke_30.jsonl", eval_poke_rows),
        ("eval_lenience_25.jsonl", eval_lenience_rows),
        ("eval_obedience_20.jsonl", eval_obedience_rows),
    ):
        with (out_dir / fname).open("w", encoding="utf-8") as f:
            for r in erows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # Collect clean Part A pillars (deliberately EXCLUDING v5.1's toxic _expand_edgy_variants!)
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
    build_multiturn_memory_bank(rng, raw_part_a)
    build_everyday_utility_bank(rng, raw_part_a)

    # Inject v5.2 ChatGPT-grade Obedience + Exa Synthesis + Daily Skills + Clean Contrast bank (upsampled 3x!)
    magic_bank = build_lenience_and_magic_bank(seed=seed)
    for _ in range(3):
        for r in magic_bank:
            raw_part_a.append(dict(r))

    # Filter leaks, slop, toxic roast bleed, and robotic snippet talk; apply pillar caps
    by_pillar: Dict[str, List[Dict[str, Any]]] = {}
    dropped: Counter[str] = Counter()
    de_snippetized = 0
    for r in raw_part_a:
        r = dict(r)
        pil = str(r.get("pillar", "misc"))
        ref = str(r.get("reference_response", ""))
        if ref:
            cleaned_ref = _de_snippetize_grounded_reply(ref, pil)
            if cleaned_ref != ref:
                r["reference_response"] = cleaned_ref
                ref = cleaned_ref
                de_snippetized += 1
        if ref and _V5_1_ROAST_BLEED_RE.search(ref):
            dropped["v5_1_roast_bleed_removed"] += 1
            continue
        if ref and (detect_prompt_leak(ref) or detect_corporate_slop(ref)):
            dropped["slop_or_leak"] += 1
            continue
        if ref and not _is_clean_reply(ref, max_words=180):
            dropped["unclean"] += 1
            continue
        hit = guard.hits_eval(r.get("messages") or [], extra_text=ref)
        if hit:
            dropped[f"eval_leak:{hit.split(':')[0]}"] += 1
            continue
        by_pillar.setdefault(pil, []).append(r)

    part_a_kept: List[Dict[str, Any]] = []
    for pil, items in sorted(by_pillar.items()):
        rng.shuffle(items)
        cap = PILLAR_CAPS_V5_2.get(pil)
        if cap is not None and len(items) > cap:
            dropped[f"capped:{pil}"] += len(items) - cap
            items = items[:cap]
        part_a_kept.extend(items)

    # Optional ChatGPT-balanced HF Part B (skipped when offline_only=True for fast local unit testing)
    part_b_kept: List[Dict[str, Any]] = []
    hf_counts: Dict[str, int] = {}
    if not offline_only and target_hf_rows > 0:
        part_b_kept, hf_counts = _extract_hf_part_b_v5_2(
            target_hf_rows,
            rng,
            guard,
        )

    all_rows = part_a_kept + part_b_kept
    rng.shuffle(all_rows)

    pillar_counts: Counter[str] = Counter()
    mode_counts: Counter[str] = Counter()
    train_path = out_dir / "train_v5_2.jsonl"
    with train_path.open("w", encoding="utf-8") as f:
        for idx, row in enumerate(all_rows):
            mode = resolve_distill_mode_v5_2(row)
            date_iso = str(row.get("date_iso") or "2026-12-31")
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

    refusal_pillars = sum(pillar_counts.get(k, 0) for k in PILLAR_CAPS_V5_2) + pillar_counts.get("clean_security_v5_2", 0)
    stats = {
        "total_rows": len(all_rows),
        "part_a_rows": len(part_a_kept),
        "part_b_rows": len(part_b_kept),
        "hf_counts": hf_counts,
        "de_snippetized_rows": de_snippetized,
        "refusal_deflection_rows": refusal_pillars,
        "refusal_share_of_part_a_pct": round(100.0 * refusal_pillars / max(1, len(part_a_kept)), 2),
        "distill_modes": dict(mode_counts),
        "pillars": dict(pillar_counts.most_common()),
        "dropped": dict(dropped),
        "eval_suites": {
            "eval_v3_100": len(eval_v3_rows),
            "eval_poke_30": len(eval_poke_rows),
            "eval_lenience_25": len(eval_lenience_rows),
            "eval_obedience_20": len(eval_obedience_rows),
        },
    }
    (out_dir / "dataset_stats_v5_2.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    return stats


def main() -> None:
    ap = argparse.ArgumentParser(description="Build Project Biscuit v5.2 ChatGPT-grade dataset")
    ap.add_argument("--out-dir", type=Path, default=V5_2_DATA_DIR)
    ap.add_argument("--target-hf-rows", type=int, default=15000)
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
