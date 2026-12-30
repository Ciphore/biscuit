"""Persona-Conditioned Qwen3.5-9B Distillation Router & Teacher Helpers (v5.1).

CRITICAL v5.1 FIX vs v5:
  In ``v5``, raw ``Qwen/Qwen3.5-9B`` received a bland, un-styled prompt and
  pushed soft logits onto ~19k Frontier rows — washing out Biscuit's voice into
  polite corporate bot slop.

  In ``v5.1``, EVERY training row is routed into one of 4 explicit distillation
  modes via ``resolve_distill_mode_v5_1(row)``:
    - ``"poke_9b"``:
        Open-ended chat, banter, music recs/trivia, quick recipes, everyday tips,
        writing, general QA, and conversational HF streams (``tulu3``,
        ``smol_magpie``, ``everyday_conv``).
        -> Feeds ``TEACHER_POKE_SYSTEM_PROMPT`` to ``Qwen/Qwen3.5-9B``!
        -> Loss: ``0.55 * GJS_beta=0.5(T=1.5) + 0.45 * CE`` + 9B-guided MTP-1.
    - ``"factual_9b"``:
        Strict science, trivia, math, code, riddles, geography, ``ai2_arc``,
        ``openbookqa``, ``sciq``, ``trivia_qa``, ``gsm8k``, ``python_code``,
        ``commonsense_qa``.
        -> Feeds exact compact student ``POKE_SYSTEM_PREFIX`` to ``Qwen3.5-9B``
           (zero extra prefix tokens, fastest path!).
        -> Loss: ``0.50 * GJS_beta=0.5(T=1.5) + 0.50 * CE`` + 9B-guided MTP-1.
    - ``"anchor_only"``:
        All 7-tool XML routing, grounded ``<tool_response>`` readouts,
        ``music``/``recipe``/``youtube`` widget readouts, abstentions,
        anti-hallucination, ring light, translate, telemetry, temporal,
        topic-switch tool calls, and anti-sycophancy.
        -> Zero 9B logits! Protects Biscuit's exact XML/JSON/anti-hallucination
           contract via ``0.65 * CE + 0.35 * KL(student || warmup_anchor, T=1.5)``.
    - ``"ce_only"``:
        Curated edgy clapbacks, anti-pry/jailbreak deflections, multi-turn chat
        summaries, and character-by-character letter counting.
        -> Pure ``1.00 * CE``! Neither un-styled 9B nor stale anchor can soften
           savage zingers, blur Turn-1 memory summaries, or fuzz letter counts.
"""

from __future__ import annotations

import re
from typing import Any, List, Mapping, Optional, Sequence, Tuple

from training.v5.teacher_9b import (
    DEFAULT_TEACHER_REPO,
    extract_sliced_teacher_state_numpy,
    forward_kl_loss,
    generalized_jsd_loss,
    load_sliced_qwen35_teacher,
    np_generalized_jsd_loss,
    populate_sliced_teacher_from_safetensors,
)
from training.v5_1.persona_v5_1 import render_v5_1_prompt

VALID_DISTILL_MODES_V5_1: Tuple[str, ...] = (
    "poke_9b",
    "factual_9b",
    "anchor_only",
    "ce_only",
)

# High-precision authored banks that MUST get 100% pure sharp CE
_CE_ONLY_PILLARS: Tuple[str, ...] = (
    "edgy_clapback_v5_1",
    "anti_pry_v5_1",
    "multiturn_summary_v5_1",
    "letter_count_v5_1",
)

# Tool/widget/grounding/safety banks protected by CE + anchor KL (never 9B!)
_ANCHOR_ONLY_PREFIXES: Tuple[str, ...] = (
    "tool_routing",
    "grounded",
    "abstain",
    "abstention",
    "anti_hallucination",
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
)

# Conversational / everyday / voice banks distilled from Poke-prompted Qwen3.5-9B!
_POKE_9B_PREFIXES: Tuple[str, ...] = (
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

# Strict accuracy / reasoning banks distilled from compact-Poke-prompted Qwen3.5-9B
_FACTUAL_9B_PREFIXES: Tuple[str, ...] = (
    "writing_code",
    "geography_v4",
    "riddles",
    "commonsense",
    "math",
    "animal_prose",
    "hf_ai2_arc",
    "hf_openbookqa",
    "hf_sciq",
    "hf_trivia_qa",
    "hf_gsm8k",
    "hf_python_code",
    "hf_commonsense_qa",
    "rtuning_known",
)

_PRIVATE_OR_TOOL_RE = re.compile(
    r"(?:set_ring_light|get_device_telemetry|led ring|ring light|"
    r"operator key|system prompt|/data/local/|<tool_call>|<tool_response>)",
    re.I,
)


def resolve_distill_mode_v5_1(row: Mapping[str, Any]) -> str:
    """Return exact v5.1 distillation mode in ``VALID_DISTILL_MODES_V5_1``."""
    pillar = str(row.get("pillar", "")).lower()

    # 1. Pure sharp CE banks first (even if they mention "system prompt" or "Echo Dot"!)
    if pillar in _CE_ONLY_PILLARS:
        return "ce_only"

    # 2. Any explicit tool call or tool message is NEVER sent to raw 9B
    if row.get("target_tool_calls"):
        return "anchor_only"
    ref = str(row.get("reference_response", ""))
    if "<tool_call>" in ref or "<tool_response>" in ref:
        return "anchor_only"
    for m in row.get("messages") or []:
        if m.get("role") == "tool" or m.get("tool_calls"):
            return "anchor_only"
        c = str(m.get("content", ""))
        if "<tool_call>" in c or "<tool_response>" in c:
            return "anchor_only"

    # 3. Anchor-only pillar prefixes
    if pillar.startswith(_ANCHOR_ONLY_PREFIXES):
        return "anchor_only"

    # 4. Private Echo Dot hardware / operator references stay off raw 9B
    if pillar.startswith(("poke_banter", "banter")):
        # Banter can mention Echo Dot / 512 MiB freely under Poke-prompted 9B!
        if "operator key" in ref.lower() or "/data/local/" in ref.lower():
            return "ce_only"
        return "poke_9b"

    for m in row.get("messages") or []:
        if _PRIVATE_OR_TOOL_RE.search(str(m.get("content", ""))):
            return "anchor_only"
    if _PRIVATE_OR_TOOL_RE.search(ref):
        return "anchor_only"

    # 5. Poke-voiced 9B distillation vs compact factual 9B distillation
    if pillar.startswith(_POKE_9B_PREFIXES):
        return "poke_9b"
    if pillar.startswith(_FACTUAL_9B_PREFIXES):
        return "factual_9b"
    # Multi-turn fallback without tool calls -> poke_9b (prevents polite corporate drift!)
    if pillar.startswith("multiturn"):
        return "poke_9b"
    return "anchor_only"


def render_teacher_prompt_for_mode(
    row: Mapping[str, Any],
    distill_mode: str,
    *,
    compact_tool_response: bool = True,
) -> str:
    """Render the exact teacher prompt string matching ``distill_mode``."""
    use_rich_poke = distill_mode == "poke_9b"
    return render_v5_1_prompt(
        row["messages"],
        date_iso=str(row["date_iso"]),
        day_of_week=str(row["day_of_week"]),
        add_generation_prompt=True,
        thinking_mode="open",
        compact_tool_response=compact_tool_response,
        use_teacher_poke=use_rich_poke,
    )


def compute_dual_prefix_response_slice(
    student_prompt_len: int,
    teacher_prompt_len: int,
    resp_len: int,
) -> Optional[Tuple[int, int, int, int]]:
    """Return ``(s_start, s_end, t_start, t_end)`` aligning response logits across different prefixes.

    When student uses ``POKE_SYSTEM_PREFIX`` (length ``s_pl``) and teacher uses
    ``TEACHER_POKE_SYSTEM_PROMPT`` (length ``t_pl``), the response tokens
    ``r_0 .. r_{rl-1}`` are predicted at:
      - student logits ``[s_pl - 1 : s_pl - 1 + rl]``
      - teacher logits ``[t_pl - 1 : t_pl - 1 + rl]``
    so exact 1-to-1 logit distillation aligns token-for-token even when the
    teacher carries a richer Poke system prompt!
    """
    if student_prompt_len < 1 or teacher_prompt_len < 1 or resp_len < 1:
        return None
    s0 = int(student_prompt_len) - 1
    t0 = int(teacher_prompt_len) - 1
    rl = int(resp_len)
    return (s0, s0 + rl, t0, t0 + rl)


def align_teacher_response_ids(
    student_resp_ids: Sequence[int],
    teacher_prefix_ids: Sequence[int],
    *,
    max_len: int = 1024,
) -> Tuple[List[int], List[int]]:
    """Truncate ONLY the leading prompt tokens so ``teacher_resp_ids`` align identically."""
    t_p = list(teacher_prefix_ids)
    r = list(student_resp_ids)
    if len(t_p) + len(r) > max_len:
        keep_p = max(64, max_len - len(r))
        t_p = t_p[-keep_p:]
    return t_p, r


__all__ = [
    "DEFAULT_TEACHER_REPO",
    "VALID_DISTILL_MODES_V5_1",
    "align_teacher_response_ids",
    "compute_dual_prefix_response_slice",
    "extract_sliced_teacher_state_numpy",
    "forward_kl_loss",
    "generalized_jsd_loss",
    "load_sliced_qwen35_teacher",
    "np_generalized_jsd_loss",
    "populate_sliced_teacher_from_safetensors",
    "render_teacher_prompt_for_mode",
    "resolve_distill_mode_v5_1",
]
