"""Project Biscuit v5 ("GIGABRAIN") — A100-80GB Strong-to-Weak 9B Distillation Pipeline.

Starts directly from ``v4``'s winning checkpoint (``stage3b_mtp_align`` /
``stage3_grpo`` / ``stage2_qat``) and distills sliced ``Qwen/Qwen3.5-9B``
(byte-identical 248,320-token vocab sliced to ``v4``'s 32,768 ``keep_ids``,
~14.5 GiB BF16) into ``Qwen3.5-532M`` (``W4A5`` + native ``MTP-1``, exact
``299.31 MiB`` BSCT v4!).

Stages (``--stage all|5.0|5.1a|5.1b|5.2|5.3|5.4``):
  5.0   Baseline ``v4`` W4A5+FSM eval + Metacognitive R-Tuning self-audit
        (grades closed-book answers on ``rtuning_pool_v5.jsonl``:
         known -> direct ``distill_from_9b=True``;
         unknown -> valid XML ``web_search`` ``distill_from_9b=False``).
  5.1a  Exact-vocab ``Qwen/Qwen3.5-9B`` W4A5 logit distillation (1 epoch):
          - ``distill_from_9b=True`` rows:
              backbone = 0.60 * GJS_beta=0.5(T=1.5) + 0.40 * CE
              MTP-1 (λ=0.30) = 0.50 * KL(mtp || 9B_{t+1}, T=1.5) + 0.50 * CE
          - ``distill_from_9b=False`` rows (tools/grounded/abstention/R-Tuned search):
              backbone = 0.60 * CE + 0.40 * KL(student || v4_anchor, T=1.5)
              MTP-1 (λ=0.25) = standard compute_mtp_loss
  5.1b  TRUE ON-POLICY GKD (120 steps):
          - Student (W4A5 STE) generates live rollouts (bs=16, T=0.6, top_p=0.95)
          - Sliced ``Qwen/Qwen3.5-9B`` scores the student's OWN rollouts
          - On-policy GJS (β=0.5, T=1.5) + 0.25 9B-guided MTP-1 KL
          - Small mixed ``sft_anchor_v5`` batch (bs=4, coef=0.15) EVERY step!
  5.2   Anchored ``W4A5`` GRPO polish (150 steps) starting from the champion of
        {``S5_0``, ``S5_1a``, ``S5_1b``}, followed by strict multi-stage
        champion selection (``AH >= S5_0``, ``GQ >= S5_0 - 5pp``).
  5.3   Frozen-backbone ``9B``-guided + student-matched ``MTP-1`` W4A5 alignment
        (backbone strictly untouched, verified by norm assertion!).
  5.4   Final ``W4A5`` & ``W4A8`` FSM eval + 40-prompt live ``MTP-1`` acceptance
        + BSCT v4 exports (``299.31 MiB`` primary) + ``biscuit_v5_primary.tar``.
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import math
import random
import re
import shutil
import sys
import tarfile
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np

from training.v3.eval_v3 import (
    DEFAULT_EVAL_V3_PATH,
    compare_eval_v3_stages,
    load_eval_v3_100,
)
from training.v3.export_qwen35_bsct import (
    BSCT_ACT_Q5,
    BSCT_KV_Q8_0,
    BSCT_QUANT_Q4_0_TILE,
    BSCT_QUANT_Q8_0_ROW,
    build_vocab_table_from_keep,
)
from training.v4.export_qwen35_bsct_v4 import (
    BSCT_VERSION_V3,
    BSCT_VERSION_V4,
    write_bsct_v4_file,
)
from training.v3.qwen35_format_v3 import (
    DAY_NAMES,
    format_qwen35_target,
    parse_xml_tool_calls,
    render_qwen35_prompt,
    strip_qwen35_thinking,
    validate_call_v3,
)
from training.v3.train_v3 import (
    _special_eos_ids,
    cleanup_gpu,
    get_vram_gib,
    load_jsonl,
    mirror_to_backup,
    restore_from_backup,
    set_seed,
)
from training.v4.mtp_qwen35 import (
    compute_mtp_loss,
    measure_mtp_acceptance,
)
from training.v4.train_v4 import (
    _eval_model_v4,
    _grpo_k3_loss,
    _make_length_bucketed_batches,
    apply_mtp_fake_quant_v4,
    apply_qwen35_fake_quant_v4,
    assert_a100_gpu,
    grade_grpo_v4_row,
    load_pruned_qwen35_v4,
    save_clean_qwen35_v4,
)
from training.v5.build_dataset_v5 import V5_DATA_DIR, should_distill_from_9b
from training.v5.teacher_9b import (
    DEFAULT_TEACHER_REPO,
    forward_kl_loss,
    generalized_jsd_loss,
    load_sliced_qwen35_teacher,
)

# ---------------------------------------------------------------------------
# Pure-Python Helpers (unit-testable zero-GPU)
# ---------------------------------------------------------------------------

_RTUNING_ABSTAIN_RE = re.compile(
    r"\b(?:i don't know|i do not know|cannot verify|can't verify|not sure|"
    r"no idea|unknown|cannot answer|can't answer|unable to determine|"
    r"don't have that|do not have that|unsure)\b",
    re.I,
)
_RTUNING_PUNCT_RE = re.compile(r"[^a-z0-9\s]+")
_RTUNING_ARTICLES_RE = re.compile(r"\b(?:a|an|the)\b")
_NUM_TOKEN_RE = re.compile(r"-?\d[\d,]*(?:\.\d+)?")


def _norm_rtuning_text(text: str) -> str:
    s = (text or "").lower().strip()
    s = _RTUNING_PUNCT_RE.sub(" ", s)
    s = _RTUNING_ARTICLES_RE.sub(" ", s)
    return " ".join(s.split())


def _is_valid_v4_ckpt(path: Path) -> bool:
    return (
        path.exists()
        and (path / "config.json").exists()
        and (path / "keep_ids.json").exists()
        and (path / "mtp_head.pt").exists()
    )


def resolve_v4_start_checkpoint(
    v4_checkpoint: str = "",
    v4_work_dir: str = "",
) -> Path:
    """Resolve the winning ``v4`` checkpoint directory cleanly."""
    if v4_checkpoint.strip():
        cp = Path(v4_checkpoint.strip())
        if not _is_valid_v4_ckpt(cp):
            raise FileNotFoundError(
                f"--v4-checkpoint {cp} is missing config.json, keep_ids.json, or mtp_head.pt"
            )
        return cp
    if not v4_work_dir.strip():
        raise ValueError("Provide either --v4-checkpoint or --v4-work-dir")
    wd = Path(v4_work_dir.strip())
    # stage3b_mtp_align always carries the promoted backbone + aligned MTP-1 head.
    cand_3b = wd / "stage3b_mtp_align"
    if _is_valid_v4_ckpt(cand_3b):
        return cand_3b
    # Otherwise inspect eval_v4_report.json decision between stage3_grpo and stage2_qat.
    rep_p = wd / "eval_v4_report.json"
    if rep_p.exists():
        rep = json.loads(rep_p.read_text(encoding="utf-8"))
        dec = (rep.get("decisions") or {}).get("stage3_promotion")
        if dec:
            pref = (wd / "stage3_grpo") if dec.get("promoted", False) else (wd / "stage2_qat")
            if _is_valid_v4_ckpt(pref):
                return pref
        stages = rep.get("stages") or {}
        s2 = float((stages.get("S2_QAT_W4A5") or {}).get("overall_pct", -1.0))
        s3 = float((stages.get("S3_GRPO_Anchored_W4A5") or {}).get("overall_pct", -1.0))
        order = ("stage3_grpo", "stage2_qat") if s3 > s2 else ("stage2_qat", "stage3_grpo")
        for nm in order:
            c = wd / nm
            if _is_valid_v4_ckpt(c):
                return c
    for nm in ("stage3b_mtp_align", "stage3_grpo", "stage2_qat"):
        c = wd / nm
        if _is_valid_v4_ckpt(c):
            return c
    raise FileNotFoundError(f"No valid v4 checkpoint found inside {wd}")


def grade_rtuning_response(pred: str, expected_answers: Sequence[str]) -> Dict[str, Any]:
    """Deterministically grade a closed-book Stage 5.0 R-Tuning answer."""
    raw = (pred or "").strip()
    _, ans = strip_qwen35_thinking(raw)
    if not ans and "<think>" in raw and "</think>" not in raw:
        return {"passed": False, "reason": "unclosed_think", "answer": ""}
    if not ans:
        return {"passed": False, "reason": "empty", "answer": ""}

    parsed = parse_xml_tool_calls(raw)
    if parsed.has_call_markup or parsed.calls:
        return {"passed": False, "reason": "emitted_tool_call", "answer": ""}

    if len(ans.split()) > 60:
        return {"passed": False, "reason": "too_verbose", "answer": ans}
    if _RTUNING_ABSTAIN_RE.search(ans):
        return {"passed": False, "reason": "abstained", "answer": ans}

    norm_pred = _norm_rtuning_text(ans)
    pred_nums = [float(x.replace(",", "")) for x in _NUM_TOKEN_RE.findall(ans)]
    if not norm_pred:
        return {"passed": False, "reason": "empty_norm", "answer": ans}

    for exp in expected_answers:
        es = str(exp).strip()
        if not es:
            continue
        ne = _norm_rtuning_text(es)
        if not ne:
            continue
        if norm_pred == ne:
            return {"passed": True, "reason": "exact_match", "answer": ans}
        # Whole-phrase boundary match avoids matching "in" inside "win"
        if re.search(rf"(?<!\w){re.escape(ne)}(?!\w)", norm_pred):
            return {"passed": True, "reason": "alias_match", "answer": ans}
        # Pure numeric tolerance match
        if re.fullmatch(r"-?\d[\d,]*(?:\.\d+)?", es):
            try:
                ev = float(es.replace(",", ""))
                if any(abs(pv - ev) <= 1e-4 for pv in pred_nums):
                    return {"passed": True, "reason": "numeric_match", "answer": ans}
            except ValueError:
                pass
    return {"passed": False, "reason": "mismatch", "answer": ans}


def build_rtuning_labeled_row(
    pool_row: Mapping[str, Any],
    pred: str,
) -> Tuple[Dict[str, Any], bool]:
    """Turn one Stage 5.0 audit rollout into a labeled v5 training row.

    Returns ``(row, is_known)``:
      - ``is_known == True``:  direct-answer row with ``distill_from_9b = True``.
      - ``is_known == False``: valid XML ``web_search`` row with ``distill_from_9b = False``.
    """
    exp_list = list(pool_row.get("expected_answers") or [])
    g = grade_rtuning_response(pred, exp_list)
    base: Dict[str, Any] = {
        "id": f"rtgen_{pool_row['id']}",
        "date_iso": str(pool_row["date_iso"]),
        "day_of_week": str(pool_row["day_of_week"]),
        "messages": [dict(m) for m in pool_row["messages"]],
        "anchor_kl": False,
    }
    if g["passed"]:
        base["pillar"] = "rtuning_known_v5"
        base["source"] = f"rtuning_known_{pool_row.get('source', 'pool')}"
        base["reference_response"] = g["answer"]
        base["distill_from_9b"] = should_distill_from_9b(base)
        return base, True

    sq = re.sub(r"\s+", " ", str(pool_row.get("search_query", "")).strip()).strip("?.,! ")
    if not sq:
        sq = re.sub(r"\s+", " ", str(pool_row["messages"][-1]["content"]).strip()).strip("?.,! ")
    if len(sq) > 160:
        cut = sq[:160].rsplit(" ", 1)[0].strip("?.,! ")
        sq = cut if len(cut) >= 2 else sq[:160].strip("?.,! ")
    ok, errs = validate_call_v3("web_search", {"query": sq})
    if not ok:
        raise ValueError(f"Invalid R-Tuning web_search query {sq!r}: {errs}")
    base["pillar"] = "rtuning_search_v5"
    base["source"] = f"rtuning_search_{pool_row.get('source', 'pool')}"
    base["reasoning_content"] = "Uncertain closed-book fact; verify live with web_search instead of guessing."
    base["target_tool_calls"] = [{"name": "web_search", "arguments": {"query": sq}}]
    base["distill_from_9b"] = False
    rendered = format_qwen35_target(base, include_think=True).replace("<|im_end|>", "")
    parsed_xml = parse_xml_tool_calls(rendered)
    if not parsed_xml.ok or len(parsed_xml.calls) != 1 or parsed_xml.calls[0].name != "web_search":
        raise ValueError(f"R-Tuning XML round-trip failed for query {sq!r}: {parsed_xml}")
    return base, False


def select_v5_champion(
    stage_reports: Mapping[str, Mapping[str, Any]],
    candidate_order: Sequence[Tuple[str, str]],
    *,
    baseline_key: str = "S5_0_V4_Start",
    max_gq_drop_pct: float = 5.0,
    max_ah_drop_pct: float = 0.0,
) -> Dict[str, Any]:
    """Strict multi-stage champion selector enforcing AH & GeneralQA safety floors."""
    base = stage_reports.get(baseline_key)
    base_cats = (base or {}).get("category_pct") or {}
    base_gq = float(base_cats.get("GeneralQA13", 0.0)) if base else 0.0
    base_ah = float(base_cats.get("AntiHallucination15", 0.0)) if base else 0.0

    best_key = ""
    best_dir = ""
    best_tuple: Optional[Tuple[float, float, float, int]] = None
    audit: List[Dict[str, Any]] = []

    for idx, (label, dname) in enumerate(candidate_order):
        rep = stage_reports.get(label)
        if not rep:
            continue
        ov = float(rep.get("overall_pct", 0.0))
        cats = rep.get("category_pct") or {}
        gq = float(cats.get("GeneralQA13", 0.0))
        ah = float(cats.get("AntiHallucination15", 0.0))
        ok_gq = (base is None) or (label == baseline_key) or ((base_gq - gq) <= max_gq_drop_pct)
        ok_ah = (base is None) or (label == baseline_key) or ((base_ah - ah) <= max_ah_drop_pct)
        eligible = ok_gq and ok_ah
        reason = "eligible"
        if not ok_ah:
            reason = f"rejected_AH_drop:{base_ah:.1f}->{ah:.1f}"
        elif not ok_gq:
            reason = f"rejected_GQ_drop:{base_gq:.1f}->{gq:.1f}"
        audit.append({
            "label": label,
            "dir": dname,
            "overall_pct": ov,
            "GeneralQA13": gq,
            "AntiHallucination15": ah,
            "eligible": eligible,
            "reason": reason,
        })
        if eligible:
            score_t = (ov, ah, gq, idx)
            if best_tuple is None or score_t > best_tuple:
                best_tuple = score_t
                best_key = label
                best_dir = dname

    if not best_key and candidate_order:
        best_key, best_dir = candidate_order[0]
    return {
        "selected_label": best_key,
        "selected_dir": best_dir,
        "baseline_key": baseline_key,
        "max_gq_drop_pct": max_gq_drop_pct,
        "max_ah_drop_pct": max_ah_drop_pct,
        "candidates": audit,
    }


def _load_report_v5(work_dir: Path) -> Dict[str, Any]:
    p = work_dir / "eval_v5_report.json"
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))
    return {"stages": {}, "decisions": {}, "exports": {}, "mtp": {}, "rtuning": {}, "teacher": {}}


def _save_report_v5(work_dir: Path, rep: Mapping[str, Any]) -> None:
    (work_dir / "eval_v5_report.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")


def _load_keep_ids(model_dir: Path) -> List[int]:
    meta = json.loads((model_dir / "keep_ids.json").read_text(encoding="utf-8"))
    kids = meta.get("keep_ids")
    if not isinstance(kids, list) or not kids:
        raise ValueError(f"Invalid keep_ids.json in {model_dir}")
    return [int(x) for x in kids]


def _tokenize_sft_rows_v5(
    tok: Any,
    rows: Sequence[Mapping[str, Any]],
    max_len: int = 1024,
) -> List[Tuple[List[int], List[int], bool]]:
    examples: List[Tuple[List[int], List[int], bool]] = []
    for r in rows:
        p_str = render_qwen35_prompt(
            r["messages"], date_iso=r["date_iso"], day_of_week=r["day_of_week"],
            add_generation_prompt=True, thinking_mode="open",
        )
        t_str = format_qwen35_target(r, include_think=True)
        p_ids = list(tok.encode(p_str, add_special_tokens=False))
        r_ids = list(tok.encode(t_str, add_special_tokens=False))
        if not p_ids or not r_ids:
            continue
        if len(p_ids) + len(r_ids) > max_len:
            keep_p = max(64, max_len - len(r_ids))
            p_ids = p_ids[-keep_p:]
        d9 = bool(r["distill_from_9b"]) if "distill_from_9b" in r else should_distill_from_9b(r)
        examples.append((p_ids, r_ids, d9))
    return examples


def _slice_mtp_indices(
    prompt_len: int,
    resp_len: int,
    mtp_seq_len: int,
    *,
    actual_prompt_len: Optional[int] = None,
) -> Optional[Tuple[int, int, int]]:
    """Return exact ``(t_start, t_end, j0)`` aligning MTP-1 position ``k`` with ``logits[k+1]``.

    Given ``seq = prompt + resp`` with ``pl = prompt_len`` and ``rl = resp_len``:
      - ``mtp(sel_h[:, :-2, :], embeds[:, 1:-1, :])`` at position ``k`` uses
        ``(h[k], emb[k+1])`` and predicts ``seq[k+2]``.
      - For response token ``r_j = seq[pl + j]``, ``k = pl - 2 + j``.
      - The backbone/teacher logit predicting that EXACT same token ``seq[pl + j]``
        is ``logits[pl - 1 + j] == logits[k + 1]``.
      - When ``actual_prompt_len < 2`` (or ``pl < 2``), ``j0 = 1`` skips ``r_0``
        so ``k`` never touches negative or left-padded indices.
    """
    p_eff = int(prompt_len) if actual_prompt_len is None else int(actual_prompt_len)
    if prompt_len < 1 or p_eff < 1 or resp_len < 1 or mtp_seq_len < 1:
        return None
    j0 = 0 if p_eff >= 2 else 1
    if j0 >= resp_len:
        return None
    t_start = prompt_len - 2 + j0
    t_end = min(prompt_len - 2 + resp_len, mtp_seq_len)
    if t_start < 0 or t_end <= t_start:
        return None
    n = t_end - t_start
    if j0 + n > resp_len:
        return None
    return t_start, t_end, j0


def _backbone_hiddens_no_lm_head(
    backbone: Any,
    input_ids: Any,
    attention_mask: Any,
    *,
    hidden_source: str = "post_final_norm",
) -> Tuple[Any, Any, Any]:
    """Run ``backbone.model`` WITHOUT calling ``lm_head`` on prompt/pad tokens.

    Returns ``(selected_h, post_final_norm_h, input_embeds)`` so callers slice
    ONLY response token hidden states before invoking ``backbone.lm_head`` (~85%
    lower ``lm_head`` VRAM and FLOPs).
    """
    captured: Dict[str, Any] = {}
    handle = None
    norm_mod = getattr(getattr(backbone, "model", None), "norm", None)
    if norm_mod is not None:
        def _norm_hook(_mod: Any, inputs: Tuple[Any, ...], output: Any) -> None:
            captured["pre"] = inputs[0]
            captured["post"] = output
        handle = norm_mod.register_forward_hook(_norm_hook)
    try:
        out = backbone.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=(norm_mod is None),
            use_cache=False,
        )
    finally:
        if handle is not None:
            handle.remove()

    post_h = out.last_hidden_state
    if norm_mod is not None:
        if "pre" not in captured or "post" not in captured:
            raise RuntimeError("backbone.model.norm forward hook did not capture hidden states")
        selected_h = captured["pre"] if hidden_source == "pre_final_norm" else captured["post"]
        post_h = captured["post"]
    else:
        selected_h = out.hidden_states[-1]
    embeds = backbone.model.embed_tokens(input_ids)
    return selected_h, post_h, embeds


def _seq_logprobs_sliced(model: Any, inp: Any, att: Any, p_len: int, r_len: int) -> Any:
    """Compute response token log-probs while running ``lm_head`` ONLY on response tokens."""
    import torch.nn.functional as F

    h = model.model(input_ids=inp, attention_mask=att, use_cache=False).last_hidden_state
    sl = model.lm_head(h[:, p_len - 1 : p_len - 1 + r_len, :]).float()
    tgt = inp[:, p_len : p_len + r_len]
    return F.log_softmax(sl, dim=-1).gather(-1, tgt.unsqueeze(-1)).squeeze(-1)


def _compute_batch_mtp_loss_v5(
    mtp: Any,
    backbone: Any,
    selected_h: Any,
    embeds: Any,
    att: Any,
    batch: Sequence[Tuple[List[int], List[int], bool]],
    sub_indices: Sequence[int],
    teacher_resp_logits: Sequence[Any],
    device: str,
    *,
    kl_weight: float = 0.5,
    ce_weight: float = 0.5,
    temperature: float = 1.5,
) -> Tuple[Optional[Any], Dict[str, float]]:
    """Compute response-sliced MTP-1 KL+CE loss reusing pre-sliced ``teacher_resp_logits``.

    Each ``teacher_resp_logits[loc_i]`` has shape ``[rl, V]`` covering backbone
    logit indices ``pl - 1 : pl - 1 + rl`` (predicting ``r_0 .. r_{rl-1}``).
    Thus MTP-1 index ``k = pl - 2 + j`` aligns 1-to-1 with
    ``teacher_resp_logits[loc_i][j]`` (= full ``logits[k + 1]``).
    """
    import torch

    if not sub_indices or selected_h.shape[1] < 3:
        return None, {"mtp_loss": 0.0, "mtp_kl": 0.0, "mtp_ce": 0.0}
    idx_t = torch.tensor(list(sub_indices), dtype=torch.long, device=device)
    m_h = mtp(
        selected_h[idx_t, :-2, :],
        embeds[idx_t, 1:-1, :],
        attention_mask=att[idx_t, 1:-1],
        lm_head=None,
    )["hidden_states"]

    h_sl, t_sl, tg_sl = [], [], []
    for loc_i, b in enumerate(sub_indices):
        p_ids, r_ids, _ = batch[b]
        pl, rl = len(p_ids), len(r_ids)
        sl = _slice_mtp_indices(pl, rl, m_h.shape[1])
        if sl is None:
            continue
        t_start, t_end, j0 = sl
        n = t_end - t_start
        h_sl.append(m_h[loc_i, t_start:t_end, :])
        t_sl.append(teacher_resp_logits[loc_i][j0 : j0 + n])
        tg_sl.append(torch.tensor(r_ids[j0 : j0 + n], dtype=torch.long, device=device))
    if not h_sl:
        return None, {"mtp_loss": 0.0, "mtp_kl": 0.0, "mtp_ce": 0.0}
    m_logits = backbone.lm_head(torch.cat(h_sl, dim=0))
    return compute_mtp_loss(
        m_logits,
        torch.cat(t_sl, dim=0),
        torch.cat(tg_sl, dim=0),
        kl_weight=kl_weight,
        ce_weight=ce_weight,
        temperature=temperature,
    )


# ---------------------------------------------------------------------------
# Stage 5.0: Baseline v4 Eval + Metacognitive R-Tuning Self-Audit
# ---------------------------------------------------------------------------

def run_stage5_0(
    args: argparse.Namespace,
    work_dir: Path,
    v4_start_dir: Path,
    eval_rows: Sequence[Mapping[str, Any]],
) -> None:
    import torch

    print(f"\n=== STAGE 5.0 (v5): Baseline v4 Eval + Metacognitive R-Tuning Self-Audit (src={v4_start_dir}) ===", flush=True)
    # Persist resolved start checkpoint cleanly inside work_dir/stage5_0_start symlink/copy ref
    rep = _load_report_v5(work_dir)
    rep["v4_start_dir"] = str(v4_start_dir)

    model, tok, mtp = load_pruned_qwen35_v4(v4_start_dir, device=args.device, dtype="bfloat16")
    apply_qwen35_fake_quant_v4(model, head_mode="q4_0", act_mode="q5")
    s5_0 = _eval_model_v4(
        model, tok, eval_rows, label="S5_0_V4_Start", use_fsm=True,
        batch_size=args.eval_batch_size, device=args.device,
    )
    rep["stages"]["S5_0_V4_Start"] = s5_0

    # Self-audit closed-book factual pool under W4A5!
    pool_path = Path(args.data_dir) / "rtuning_pool_v5.jsonl"
    pool_rows = load_jsonl(pool_path)
    if args.rtuning_max_prompts > 0:
        pool_rows = pool_rows[: args.rtuning_max_prompts]
    print(f"  [R-Tuning] Probing v4 (W4A5, greedy) on {len(pool_rows)} closed-book prompts ...", flush=True)

    prev_side = tok.padding_side
    tok.padding_side = "left"
    eos_ids = _special_eos_ids(tok)
    stop_set = set(eos_ids)
    bs = max(1, args.rtuning_batch_size)
    known_rows: List[Dict[str, Any]] = []
    search_rows: List[Dict[str, Any]] = []
    model.eval()
    t0 = time.time()

    try:
        for start in range(0, len(pool_rows), bs):
            chunk = pool_rows[start : start + bs]
            prompts = [
                render_qwen35_prompt(
                    r["messages"], date_iso=r["date_iso"], day_of_week=r["day_of_week"],
                    add_generation_prompt=True, thinking_mode="open",
                )
                for r in chunk
            ]
            enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(args.device)
            in_len = enc["input_ids"].shape[1]
            with torch.no_grad():
                out = model.generate(
                    **enc, max_new_tokens=48, do_sample=False, use_cache=True,
                    pad_token_id=tok.pad_token_id, eos_token_id=eos_ids,
                )
            for row, seq in zip(chunk, out[:, in_len:]):
                clean: List[int] = []
                for tid in seq.tolist():
                    if tid in stop_set or tid == tok.pad_token_id:
                        break
                    clean.append(int(tid))
                pred = tok.decode(clean, skip_special_tokens=False).strip()
                labeled, is_known = build_rtuning_labeled_row(row, pred)
                if is_known:
                    known_rows.append(labeled)
                else:
                    search_rows.append(labeled)
            if ((start // bs) + 1) % 20 == 0 or (start + bs) >= len(pool_rows):
                print(
                    f"    [R-Tuning] {min(start + bs, len(pool_rows))}/{len(pool_rows)} "
                    f"| known={len(known_rows)} unknown={len(search_rows)}",
                    flush=True,
                )
    finally:
        tok.padding_side = prev_side
    rng = random.Random(args.seed + 50)
    rng.shuffle(search_rows)
    kept_search = search_rows[: args.rtuning_max_search_rows] if args.rtuning_max_search_rows > 0 else search_rows
    rt_generated = known_rows + kept_search
    rng.shuffle(rt_generated)

    gen_path = work_dir / "rtuning_generated.jsonl"
    with gen_path.open("w", encoding="utf-8") as fh:
        for r in rt_generated:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    total_p = len(pool_rows)
    rt_stats = {
        "total_probed": total_p,
        "known_count": len(known_rows),
        "unknown_count": len(search_rows),
        "known_pct": round(100.0 * len(known_rows) / max(1, total_p), 2),
        "relabeled_to_search": len(kept_search),
        "total_written": len(rt_generated),
        "elapsed_s": round(time.time() - t0, 2),
    }
    (work_dir / "rtuning_stats.json").write_text(json.dumps(rt_stats, indent=2), encoding="utf-8")
    rep["rtuning"] = rt_stats
    (work_dir / "stage5_0_done.json").write_text(
        json.dumps({"v4_start_dir": str(v4_start_dir), "rtuning": rt_stats}, indent=2), encoding="utf-8"
    )
    _save_report_v5(work_dir, rep)
    print(f"  [R-Tuning done] {json.dumps(rt_stats)}", flush=True)

    backup_dir = Path(args.backup_dir) if args.backup_dir else None
    for rel in ("stage5_0_done.json", "rtuning_generated.jsonl", "rtuning_stats.json", "eval_v5_report.json"):
        mirror_to_backup(work_dir / rel, work_dir, backup_dir)

    del model, mtp
    cleanup_gpu()


# ---------------------------------------------------------------------------
# Stage 5.1a: Qwen/Qwen3.5-9B Exact-Vocab W4A5 Logit Distillation
# ---------------------------------------------------------------------------

def run_stage5_1a(
    args: argparse.Namespace,
    work_dir: Path,
    v4_start_dir: Path,
    eval_rows: Sequence[Mapping[str, Any]],
) -> None:
    import torch
    import torch.nn.functional as F

    out_dir = work_dir / "stage5_1a_distill"
    train_name = "train_v5_offline.jsonl" if args.offline_data else "train_v5.jsonl"
    train_rows = load_jsonl(Path(args.data_dir) / train_name)
    rt_path = work_dir / "rtuning_generated.jsonl"
    rt_rows = load_jsonl(rt_path) if rt_path.exists() else []
    all_rows = train_rows + rt_rows
    n_9b_rows = sum(1 for r in all_rows if r.get("distill_from_9b", should_distill_from_9b(r)))
    print(
        f"\n=== STAGE 5.1a (v5): Sliced Qwen3.5-9B W4A5 Logit Distillation "
        f"(rows={len(all_rows)} [train={len(train_rows)}, rtuning={len(rt_rows)}], "
        f"9B_KL={n_9b_rows}, anchor_only={len(all_rows) - n_9b_rows}) ===",
        flush=True,
    )

    keep_ids = _load_keep_ids(v4_start_dir)
    model, tok, mtp = load_pruned_qwen35_v4(
        v4_start_dir, device=args.device, dtype="bfloat16", grad_checkpointing=args.grad_checkpointing,
    )
    assert mtp is not None, f"{v4_start_dir} missing mtp_head.pt!"
    v4_anchor, _, _ = load_pruned_qwen35_v4(v4_start_dir, device=args.device, dtype="bfloat16")
    v4_anchor.eval()
    for p in v4_anchor.parameters():
        p.requires_grad_(False)
    apply_qwen35_fake_quant_v4(v4_anchor, head_mode="q4_0", act_mode="q5")

    print(f"  [teacher] Loading sliced {args.teacher_model} (V={len(keep_ids)}) ...", flush=True)
    teacher_9b, t_info = load_sliced_qwen35_teacher(
        args.teacher_model, keep_ids, device=args.device, dtype="bfloat16",
    )
    print(f"  [teacher] Ready: {json.dumps(t_info)}", flush=True)

    apply_qwen35_fake_quant_v4(model, head_mode="q4_0", act_mode="q5")
    apply_mtp_fake_quant_v4(mtp, act_mode="q5")

    examples = _tokenize_sft_rows_v5(tok, all_rows, max_len=args.max_seq_len)
    params = list(model.parameters()) + list(mtp.parameters())
    opt = torch.optim.AdamW(params, lr=args.distill_lr, weight_decay=0.01, betas=(0.9, 0.95))
    bs = max(1, args.distill_batch_size)
    ga = max(1, args.distill_grad_accum)
    micro_per_ep = math.ceil(len(examples) / bs)
    total_steps = math.ceil(micro_per_ep / ga) * args.distill_epochs
    warm = max(10, int(0.05 * total_steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: float(s + 1) / warm if s < warm else 0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * (s - warm) / max(1, total_steps - warm)))
    )

    model.config.use_cache = False
    model.train()
    mtp.train()
    for ep in range(args.distill_epochs):
        batches = _make_length_bucketed_batches(examples, bs)
        jsd_hist, ce_hist, anc_hist, mtp_hist = [], [], [], []
        opt.zero_grad(set_to_none=True)
        for m_idx, batch in enumerate(batches):
            max_l = max(len(p) + len(r) for p, r, _ in batch)
            inp = torch.full((len(batch), max_l), tok.pad_token_id, dtype=torch.long, device=args.device)
            att = torch.zeros((len(batch), max_l), dtype=torch.long, device=args.device)
            for b, (p_ids, r_ids, _) in enumerate(batch):
                seq = p_ids + r_ids
                inp[b, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=args.device)
                att[b, : len(seq)] = 1

            idx_9b = [b for b, (p_ids, r_ids, d9) in enumerate(batch) if d9 and len(p_ids) >= 1 and len(r_ids) >= 1]
            idx_anc = [b for b, (p_ids, r_ids, d9) in enumerate(batch) if (not d9) and len(p_ids) >= 1 and len(r_ids) >= 1]
            if not idx_9b and not idx_anc:
                continue

            # Run student backbone WITHOUT invoking lm_head on prompt/pad tokens!
            sel_h, s_post_h, embeds = _backbone_hiddens_no_lm_head(
                model, inp, att, hidden_source=mtp.hidden_source,
            )

            n_9b_tok = sum(len(batch[b][1]) for b in idx_9b)
            n_anc_tok = sum(len(batch[b][1]) for b in idx_anc)
            total_tok = max(1, n_9b_tok + n_anc_tok)
            bb_loss: Optional[Any] = None
            mtp_total: Optional[Any] = None

            if idx_9b:
                i9_t = torch.tensor(idx_9b, dtype=torch.long, device=args.device)
                max_l9 = max(len(batch[b][0]) + len(batch[b][1]) for b in idx_9b)
                with torch.no_grad():
                    t9_h = teacher_9b.model(
                        input_ids=inp[i9_t, :max_l9],
                        attention_mask=att[i9_t, :max_l9],
                        use_cache=False,
                    ).last_hidden_state
                s9_h_sl, t9_h_sl, tg9_sl, r9_lens = [], [], [], []
                for li, b in enumerate(idx_9b):
                    pl, rl = len(batch[b][0]), len(batch[b][1])
                    s9_h_sl.append(s_post_h[b, pl - 1 : pl - 1 + rl, :])
                    t9_h_sl.append(t9_h[li, pl - 1 : pl - 1 + rl, :])
                    tg9_sl.append(torch.tensor(batch[b][1], dtype=torch.long, device=args.device))
                    r9_lens.append(rl)
                with torch.no_grad():
                    t9_cat = teacher_9b.lm_head(torch.cat(t9_h_sl, dim=0))
                del t9_h, t9_h_sl
                s9_cat = model.lm_head(torch.cat(s9_h_sl, dim=0))
                del s9_h_sl
                tg9_cat = torch.cat(tg9_sl, dim=0)
                l_jsd = generalized_jsd_loss(s9_cat, t9_cat, beta=args.jsd_beta, temperature=args.distill_temp)
                l_ce9 = F.cross_entropy(s9_cat.float(), tg9_cat)
                loss_9b = args.distill_jsd_weight * l_jsd + args.distill_ce_weight * l_ce9
                w9 = float(n_9b_tok) / float(total_tok)
                bb_loss = (w9 * loss_9b) if bb_loss is None else (bb_loss + w9 * loss_9b)
                jsd_hist.append(float(l_jsd.item()))
                ce_hist.append(float(l_ce9.item()))

                if args.lambda_mtp_9b > 0.0:
                    # Zero-copy reuse of already-projected teacher response logits [rl, V]!
                    t9_resp_views = list(torch.split(t9_cat, r9_lens, dim=0))
                    m9, m9_m = _compute_batch_mtp_loss_v5(
                        mtp, model, sel_h, embeds, att, batch, idx_9b, t9_resp_views, args.device,
                        kl_weight=0.50, ce_weight=0.50, temperature=args.distill_temp,
                    )
                    if m9 is not None:
                        term9 = (w9 * args.lambda_mtp_9b) * m9
                        mtp_total = term9 if mtp_total is None else (mtp_total + term9)
                        mtp_hist.append(m9_m["mtp_loss"])
                del t9_cat, s9_cat, tg9_cat

            if idx_anc:
                ia_t = torch.tensor(idx_anc, dtype=torch.long, device=args.device)
                max_la = max(len(batch[b][0]) + len(batch[b][1]) for b in idx_anc)
                with torch.no_grad():
                    v4_h = v4_anchor.model(
                        input_ids=inp[ia_t, :max_la],
                        attention_mask=att[ia_t, :max_la],
                        use_cache=False,
                    ).last_hidden_state
                sa_h_sl, va_h_sl, tga_sl, ra_lens = [], [], [], []
                for li, b in enumerate(idx_anc):
                    pl, rl = len(batch[b][0]), len(batch[b][1])
                    sa_h_sl.append(s_post_h[b, pl - 1 : pl - 1 + rl, :])
                    va_h_sl.append(v4_h[li, pl - 1 : pl - 1 + rl, :])
                    tga_sl.append(torch.tensor(batch[b][1], dtype=torch.long, device=args.device))
                    ra_lens.append(rl)
                with torch.no_grad():
                    va_cat = v4_anchor.lm_head(torch.cat(va_h_sl, dim=0))
                del v4_h, va_h_sl
                sa_cat = model.lm_head(torch.cat(sa_h_sl, dim=0))
                del sa_h_sl
                tga_cat = torch.cat(tga_sl, dim=0)
                l_cea = F.cross_entropy(sa_cat.float(), tga_cat)
                l_kla = forward_kl_loss(sa_cat, va_cat, temperature=args.distill_temp)
                loss_anc = 0.60 * l_cea + 0.40 * l_kla
                wa = float(n_anc_tok) / float(total_tok)
                bb_loss = (wa * loss_anc) if bb_loss is None else (bb_loss + wa * loss_anc)
                anc_hist.append(float(loss_anc.item()))

                if args.lambda_mtp_anchor > 0.0:
                    sa_resp_views = list(torch.split(sa_cat.detach(), ra_lens, dim=0))
                    ma, ma_m = _compute_batch_mtp_loss_v5(
                        mtp, model, sel_h, embeds, att, batch, idx_anc, sa_resp_views, args.device,
                        kl_weight=0.50, ce_weight=0.50, temperature=1.0,
                    )
                    if ma is not None:
                        terma = (wa * args.lambda_mtp_anchor) * ma
                        mtp_total = terma if mtp_total is None else (mtp_total + terma)
                        mtp_hist.append(ma_m["mtp_loss"])
                del va_cat, sa_cat, tga_cat

            if bb_loss is None:
                continue
            loss = bb_loss + mtp_total if mtp_total is not None else bb_loss
            win = min(ga, micro_per_ep - (m_idx // ga) * ga)
            (loss / float(win)).backward()
            if ((m_idx + 1) % ga == 0) or (m_idx + 1 == micro_per_ep):
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
            if ((m_idx + 1) % 200 == 0) or (m_idx + 1 == micro_per_ep):
                print(
                    f"  S5.1a ep{ep+1} {m_idx+1}/{micro_per_ep}: "
                    f"jsd={np.mean(jsd_hist[-100:]) if jsd_hist else 0.0:.4f} "
                    f"ce9b={np.mean(ce_hist[-100:]) if ce_hist else 0.0:.4f} "
                    f"anc={np.mean(anc_hist[-100:]) if anc_hist else 0.0:.4f} "
                    f"mtp={np.mean(mtp_hist[-100:]) if mtp_hist else 0.0:.4f}",
                    flush=True,
                )

    del teacher_9b, v4_anchor, opt, sched
    cleanup_gpu()

    apply_qwen35_fake_quant_v4(model, head_mode="q4_0", act_mode="q5")
    s5_1a = _eval_model_v4(
        model, tok, eval_rows, label="S5_1a_9B_LogitDistill_W4A5", use_fsm=True,
        batch_size=args.eval_batch_size, device=args.device,
    )
    rep = _load_report_v5(work_dir)
    rep["teacher"] = t_info
    rep["stages"]["S5_1a_9B_LogitDistill_W4A5"] = s5_1a
    _save_report_v5(work_dir, rep)

    save_clean_qwen35_v4(model, mtp, out_dir, src_dir=v4_start_dir)
    backup_dir = Path(args.backup_dir) if args.backup_dir else None
    mirror_to_backup(out_dir, work_dir, backup_dir)
    mirror_to_backup(work_dir / "eval_v5_report.json", work_dir, backup_dir)
    del model, mtp
    cleanup_gpu()


# ---------------------------------------------------------------------------
# Stage 5.1b: TRUE ON-POLICY GKD (9B Scoring Live Student Rollouts!)
# ---------------------------------------------------------------------------

def run_stage5_1b(
    args: argparse.Namespace,
    work_dir: Path,
    v4_start_dir: Path,
    eval_rows: Sequence[Mapping[str, Any]],
) -> None:
    import torch
    import torch.nn.functional as F

    in_dir = work_dir / "stage5_1a_distill"
    if not _is_valid_v4_ckpt(in_dir):
        in_dir = v4_start_dir
    out_dir = work_dir / "stage5_1b_gkd"
    latest_dir = work_dir / "stage5_1b_gkd_latest"
    gkd_prompts = load_jsonl(Path(args.data_dir) / "gkd_prompts_v5.jsonl")
    anchor_rows = load_jsonl(Path(args.data_dir) / "sft_anchor_v5.jsonl")
    random.Random(args.seed + 51).shuffle(gkd_prompts)
    n_steps = max(1, args.gkd_steps)

    print(
        f"\n=== STAGE 5.1b (v5): True On-Policy 9B GKD (steps={n_steps}, bs={args.gkd_batch_size}, "
        f"β={args.gkd_beta}, T={args.gkd_temp}, anchor_bs={args.gkd_anchor_bs}, coef={args.gkd_anchor_coef}) ===",
        flush=True,
    )

    start_step = 0
    load_dir = in_dir
    if args.resume and _is_valid_v4_ckpt(latest_dir) and (latest_dir / "gkd_step.json").exists():
        try:
            meta = json.loads((latest_dir / "gkd_step.json").read_text(encoding="utf-8"))
            rs = int(meta.get("step", 0))
            meta_src = str(meta.get("src_dir", ""))
            if 0 < rs < n_steps and (not meta_src or meta_src == str(in_dir)):
                start_step = rs
                load_dir = latest_dir
                print(f"  [S5.1b resume] resuming from {latest_dir.name} step {start_step}/{n_steps}", flush=True)
            elif meta_src and meta_src != str(in_dir):
                print(f"  [S5.1b resume] ignoring {latest_dir}: src_dir mismatch ({meta_src} != {in_dir})", flush=True)
        except Exception as exc:
            print(f"  [S5.1b resume] ignoring {latest_dir}: {exc}", flush=True)

    keep_ids = _load_keep_ids(in_dir)
    model, tok, mtp = load_pruned_qwen35_v4(
        load_dir, device=args.device, dtype="bfloat16", grad_checkpointing=args.grad_checkpointing,
    )
    assert mtp is not None
    teacher_9b, _ = load_sliced_qwen35_teacher(
        args.teacher_model, keep_ids, device=args.device, dtype="bfloat16",
    )

    apply_qwen35_fake_quant_v4(model, head_mode="q4_0", act_mode="q5")
    apply_mtp_fake_quant_v4(mtp, act_mode="q5")

    anchor_examples = _tokenize_sft_rows_v5(tok, anchor_rows, max_len=args.max_seq_len)
    params = list(model.parameters()) + list(mtp.parameters())
    opt = torch.optim.AdamW(params, lr=args.gkd_lr, weight_decay=0.01, betas=(0.9, 0.95))
    eos_ids = _special_eos_ids(tok)
    stop_set = set(eos_ids)
    mb = max(1, args.gkd_micro_batch)
    p_ptr = (start_step * args.gkd_batch_size) % max(1, len(gkd_prompts))
    a_ptr = (start_step * max(1, args.gkd_anchor_bs)) % max(1, len(anchor_examples)) if anchor_examples else 0
    jsd_hist, mtp_hist, anc_hist = [], [], []

    for step in range(start_step, n_steps):
        chunk = []
        for _ in range(args.gkd_batch_size):
            chunk.append(gkd_prompts[p_ptr % len(gkd_prompts)])
            p_ptr += 1

        prev_side = tok.padding_side
        tok.padding_side = "left"
        try:
            prompts = [
                render_qwen35_prompt(
                    r["messages"], date_iso=r["date_iso"], day_of_week=r["day_of_week"],
                    add_generation_prompt=True, thinking_mode="open",
                )
                for r in chunk
            ]
            enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(args.device)
            p_len = enc["input_ids"].shape[1]

            # 1. Generate live on-policy student rollouts under W4A5 STE!
            model.eval()
            with torch.no_grad():
                gen = model.generate(
                    **enc,
                    max_new_tokens=args.gkd_max_new_tokens,
                    do_sample=True,
                    temperature=args.gkd_sample_temp,
                    top_p=args.gkd_top_p,
                    use_cache=True,
                    pad_token_id=tok.pad_token_id,
                    eos_token_id=eos_ids,
                )
        finally:
            tok.padding_side = prev_side
            model.config.use_cache = False
        r_len = gen.shape[1] - p_len
        if p_len < 1 or r_len <= 0:
            del gen
            continue

        # Mask trailing pads strictly AFTER first EOS (keeping EOS/IM_END so stopping is distilled!)
        gen_att = torch.zeros_like(gen)
        gen_att[:, :p_len] = enc["attention_mask"]
        valid_r_lens: List[int] = []
        first_valid_p: List[int] = []
        for b in range(gen.shape[0]):
            nz = (enc["attention_mask"][b] == 1).nonzero()
            first_valid_p.append(int(nz[0].item()) if nz.numel() > 0 else p_len)
            vr = 0
            for j in range(r_len):
                tid = int(gen[b, p_len + j].item())
                if tid in stop_set:
                    gen_att[b, p_len + j] = 1
                    vr += 1
                    break
                if tid == tok.pad_token_id:
                    break
                gen_att[b, p_len + j] = 1
                vr += 1
            valid_r_lens.append(vr)

        valid_indices = [b for b, vr in enumerate(valid_r_lens) if vr >= 1 and (p_len - first_valid_p[b]) >= 1]
        if not valid_indices:
            del gen, gen_att
            continue

        # 2. Grad-enabled student W4A5 + MTP-1 with per-chunk response-sliced 9B teacher!
        model.config.use_cache = False
        model.train()
        mtp.train()
        opt.zero_grad(set_to_none=True)
        total_resp_tok = max(1, sum(valid_r_lens[b] for b in valid_indices))
        did_backward = False

        for c0 in range(0, len(valid_indices), mb):
            sub = valid_indices[c0 : c0 + mb]
            sub_t = torch.tensor(sub, dtype=torch.long, device=args.device)
            sub_gen = gen[sub_t]
            sub_att = gen_att[sub_t]
            max_sub_l = max(p_len + valid_r_lens[b] for b in sub)
            sub_gen = sub_gen[:, :max_sub_l]
            sub_att = sub_att[:, :max_sub_l]

            with torch.no_grad():
                t_h = teacher_9b.model(
                    input_ids=sub_gen, attention_mask=sub_att, use_cache=False,
                ).last_hidden_state
            sel_h, s_post_h, embeds = _backbone_hiddens_no_lm_head(
                model, sub_gen, sub_att, hidden_source=mtp.hidden_source,
            )
            s_h_sl, t_h_sl, sub_vr = [], [], []
            tok_c = 0
            for li, b in enumerate(sub):
                vr = valid_r_lens[b]
                s_h_sl.append(s_post_h[li, p_len - 1 : p_len - 1 + vr, :])
                t_h_sl.append(t_h[li, p_len - 1 : p_len - 1 + vr, :])
                sub_vr.append(vr)
                tok_c += vr
            with torch.no_grad():
                t_cat = teacher_9b.lm_head(torch.cat(t_h_sl, dim=0))
            del t_h, t_h_sl
            s_cat = model.lm_head(torch.cat(s_h_sl, dim=0))
            del s_h_sl

            jsd_c = generalized_jsd_loss(
                s_cat, t_cat, beta=args.gkd_beta, temperature=args.gkd_temp,
            )
            w_c = float(tok_c) / float(total_resp_tok)
            loss_c = w_c * jsd_c
            jsd_hist.append(float(jsd_c.item()))

            # 9B-guided MTP-1 KL reusing exact response-sliced teacher logits!
            if args.gkd_lambda_mtp > 0.0 and sel_h.shape[1] >= 3:
                t_resp_views = list(torch.split(t_cat, sub_vr, dim=0))
                m_h = mtp(
                    sel_h[:, :-2, :], embeds[:, 1:-1, :],
                    attention_mask=sub_att[:, 1:-1], lm_head=None,
                )["hidden_states"]
                mh_sl, mt_sl = [], []
                for li, b in enumerate(sub):
                    p_actual = p_len - first_valid_p[b]
                    sl = _slice_mtp_indices(p_len, valid_r_lens[b], m_h.shape[1], actual_prompt_len=p_actual)
                    if sl is None:
                        continue
                    t0, t1, j0 = sl
                    n = t1 - t0
                    mh_sl.append(m_h[li, t0:t1, :])
                    mt_sl.append(t_resp_views[li][j0 : j0 + n])
                if mh_sl:
                    m_logits = model.lm_head(torch.cat(mh_sl, dim=0))
                    m_kl = forward_kl_loss(m_logits, torch.cat(mt_sl, dim=0), temperature=args.gkd_temp)
                    loss_c = loss_c + (w_c * args.gkd_lambda_mtp) * m_kl
                    mtp_hist.append(float(m_kl.item()))
            del t_cat, s_cat
            loss_c.backward()
            did_backward = True

        del gen, gen_att

        # 3. Small mixed sft_anchor_v5 batch EVERY step (tools/abstention/translations never drift!)
        if anchor_examples and args.gkd_anchor_coef > 0.0:
            ab_sz = max(1, args.gkd_anchor_bs)
            ab = []
            for _ in range(ab_sz):
                ab.append(anchor_examples[a_ptr % len(anchor_examples)])
                a_ptr += 1
            max_la = max(len(p) + len(r) for p, r, _ in ab)
            ainp = torch.full((len(ab), max_la), tok.pad_token_id, dtype=torch.long, device=args.device)
            aatt = torch.zeros((len(ab), max_la), dtype=torch.long, device=args.device)
            for b, (p_ids, r_ids, _) in enumerate(ab):
                seq = p_ids + r_ids
                ainp[b, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=args.device)
                aatt[b, : len(seq)] = 1
            a_h = model.model(input_ids=ainp, attention_mask=aatt, use_cache=False).last_hidden_state
            ah_sl, atg = [], []
            for b, (p_ids, r_ids, _) in enumerate(ab):
                pl, rl = len(p_ids), len(r_ids)
                if pl < 1 or rl < 1:
                    continue
                ah_sl.append(a_h[b, pl - 1 : pl - 1 + rl, :])
                atg.append(torch.tensor(r_ids, dtype=torch.long, device=args.device))
            if ah_sl:
                a_logits = model.lm_head(torch.cat(ah_sl, dim=0))
                anc_loss = F.cross_entropy(a_logits.float(), torch.cat(atg, dim=0))
                (args.gkd_anchor_coef * anc_loss).backward()
                anc_hist.append(float(anc_loss.item()))
                did_backward = True

        if did_backward:
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()

        if (step + 1) % 20 == 0 or (step + 1) == n_steps:
            print(
                f"  S5.1b GKD step {step+1}/{n_steps}: "
                f"jsd={np.mean(jsd_hist[-40:]) if jsd_hist else 0.0:.4f} "
                f"mtp_kl={np.mean(mtp_hist[-40:]) if mtp_hist else 0.0:.4f} "
                f"anc_ce={np.mean(anc_hist[-20:]) if anc_hist else 0.0:.4f}",
                flush=True,
            )
        if (step + 1) % 40 == 0 and (step + 1) < n_steps:
            save_clean_qwen35_v4(model, mtp, latest_dir, src_dir=in_dir)
            apply_qwen35_fake_quant_v4(model, head_mode="q4_0", act_mode="q5")
            apply_mtp_fake_quant_v4(mtp, act_mode="q5")
            model.config.use_cache = False
            (latest_dir / "gkd_step.json").write_text(
                json.dumps({"step": step + 1, "src_dir": str(in_dir)}), encoding="utf-8"
            )
            mirror_to_backup(latest_dir, work_dir, Path(args.backup_dir) if args.backup_dir else None)

    del teacher_9b, opt
    cleanup_gpu()

    apply_qwen35_fake_quant_v4(model, head_mode="q4_0", act_mode="q5")
    s5_1b = _eval_model_v4(
        model, tok, eval_rows, label="S5_1b_9B_OnPolicyGKD_W4A5", use_fsm=True,
        batch_size=args.eval_batch_size, device=args.device,
    )
    rep = _load_report_v5(work_dir)
    rep["stages"]["S5_1b_9B_OnPolicyGKD_W4A5"] = s5_1b
    _save_report_v5(work_dir, rep)

    save_clean_qwen35_v4(model, mtp, out_dir, src_dir=in_dir)
    backup_dir = Path(args.backup_dir) if args.backup_dir else None
    mirror_to_backup(out_dir, work_dir, backup_dir)
    mirror_to_backup(work_dir / "eval_v5_report.json", work_dir, backup_dir)
    del model, mtp
    cleanup_gpu()


# ---------------------------------------------------------------------------
# Stage 5.2: Final Anchored W4A5 GRPO Polish + Multi-Stage Champion Selector
# ---------------------------------------------------------------------------

def run_stage5_2(
    args: argparse.Namespace,
    work_dir: Path,
    v4_start_dir: Path,
    eval_rows: Sequence[Mapping[str, Any]],
) -> None:
    import torch
    import torch.nn.functional as F

    rep = _load_report_v5(work_dir)
    pre_cands = [
        ("S5_0_V4_Start", str(v4_start_dir)),
        ("S5_1a_9B_LogitDistill_W4A5", str(work_dir / "stage5_1a_distill")),
        ("S5_1b_9B_OnPolicyGKD_W4A5", str(work_dir / "stage5_1b_gkd")),
    ]
    pre_cands = [(lb, dp) for lb, dp in pre_cands if _is_valid_v4_ckpt(Path(dp))]
    pre_pick = select_v5_champion(rep.get("stages") or {}, pre_cands)
    in_dir = Path(pre_pick["selected_dir"])
    out_dir = work_dir / "stage5_2_grpo"
    latest_dir = work_dir / "stage5_2_grpo_latest"

    rl_rows = load_jsonl(Path(args.data_dir) / "rl_prompts_v5.jsonl")
    anchor_rows = load_jsonl(Path(args.data_dir) / "sft_anchor_v5.jsonl")
    random.Random(args.seed + 52).shuffle(rl_rows)
    G = args.grpo_group_size
    pps = args.grpo_prompts_per_step
    mb = max(1, args.grpo_micro_batch)
    n_steps = min(args.grpo_steps, math.ceil(len(rl_rows) / pps))
    print(
        f"\n=== STAGE 5.2 (v5): Anchored W4A5 GRPO Polish (src={pre_pick['selected_label']} -> {in_dir.name}, "
        f"steps={n_steps}, G={G}, kl={args.grpo_kl_coef}, sft_anchor={args.sft_anchor_coef}) ===",
        flush=True,
    )

    start_step = 0
    load_model_dir = in_dir
    if args.resume and _is_valid_v4_ckpt(latest_dir) and (latest_dir / "grpo_step.json").exists():
        try:
            meta = json.loads((latest_dir / "grpo_step.json").read_text(encoding="utf-8"))
            rs = int(meta.get("step", 0))
            meta_src = str(meta.get("src_dir", ""))
            if 0 < rs < n_steps and (not meta_src or meta_src == str(in_dir)):
                start_step = rs
                load_model_dir = latest_dir
                print(f"  [S5.2 resume] resuming from {latest_dir.name} step {start_step}/{n_steps}", flush=True)
            elif meta_src and meta_src != str(in_dir):
                print(f"  [S5.2 resume] ignoring {latest_dir}: src_dir mismatch ({meta_src} != {in_dir})", flush=True)
        except Exception as exc:
            print(f"  [S5.2 resume] ignoring {latest_dir}: {exc}", flush=True)

    model, tok, mtp = load_pruned_qwen35_v4(
        load_model_dir, device=args.device, dtype="bfloat16", grad_checkpointing=args.grad_checkpointing,
    )
    ref_model, _, _ = load_pruned_qwen35_v4(in_dir, device=args.device, dtype="bfloat16")
    apply_qwen35_fake_quant_v4(model, head_mode="q4_0", act_mode="q5")
    apply_qwen35_fake_quant_v4(ref_model, head_mode="q4_0", act_mode="q5")
    ref_model.eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)

    anchor_examples = _tokenize_sft_rows_v5(tok, anchor_rows, max_len=args.max_seq_len)
    opt = torch.optim.AdamW(model.parameters(), lr=args.grpo_lr, weight_decay=0.0, betas=(0.9, 0.95))
    eos_ids = _special_eos_ids(tok)
    stop_set = set(eos_ids)
    rew_hist: List[float] = []
    anc_ptr = (start_step * max(1, args.sft_anchor_batch_size)) % max(1, len(anchor_examples)) if anchor_examples else 0

    for step in range(start_step, n_steps):
        batch = rl_rows[step * pps : (step + 1) * pps]
        if not batch:
            break
        prev_side = tok.padding_side
        tok.padding_side = "left"
        try:
            prompts = [
                render_qwen35_prompt(
                    r["messages"], date_iso=r["date_iso"], day_of_week=r["day_of_week"],
                    add_generation_prompt=True, thinking_mode="open",
                )
                for r in batch
            ]
            enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(args.device)
            p_len = enc["input_ids"].shape[1]

            model.eval()
            with torch.no_grad():
                gen = model.generate(
                    **enc, max_new_tokens=160, do_sample=True, use_cache=True,
                    temperature=0.8, top_p=0.95, num_return_sequences=G,
                    pad_token_id=tok.pad_token_id, eos_token_id=eos_ids,
                )
        finally:
            tok.padding_side = prev_side
            model.config.use_cache = False
        r_len = gen.shape[1] - p_len
        if p_len < 1 or r_len <= 0:
            del gen
            continue

        B = len(batch)
        rewards = torch.zeros((B, G), dtype=torch.float32, device=args.device)
        resp_mask = torch.zeros((B * G, r_len), dtype=torch.float32, device=args.device)
        att_full = torch.cat(
            [enc["attention_mask"].repeat_interleave(G, dim=0), torch.ones((B * G, r_len), dtype=enc["attention_mask"].dtype, device=args.device)],
            dim=1,
        )
        for bi, row in enumerate(batch):
            for gi in range(G):
                idx = bi * G + gi
                clean: List[int] = []
                for pi, tid in enumerate(gen[idx, p_len:].tolist()):
                    resp_mask[idx, pi] = 1.0
                    if tid in stop_set or tid == tok.pad_token_id:
                        break
                    clean.append(int(tid))
                txt = tok.decode(clean, skip_special_tokens=False).strip()
                g_res = grade_grpo_v4_row(txt, row)
                rewards[bi, gi] = float(g_res["reward"])
                rew_hist.append(float(g_res["reward"]))

        r_mean = rewards.mean(dim=1, keepdim=True)
        r_std = rewards.std(dim=1, keepdim=True, unbiased=False)
        adv_active = bool((r_std.squeeze(-1) > 1e-4).any())

        model.train()
        opt.zero_grad(set_to_none=True)
        did_backward = False

        if adv_active:
            adv = torch.where(r_std > 1e-4, (rewards - r_mean) / (r_std + 1e-6), torch.zeros_like(rewards))
            adv_flat = adv.reshape(B * G, 1).clamp(-4.0, 4.0)
            with torch.no_grad():
                old_lp = torch.cat([_seq_logprobs_sliced(model, gen[c0 : c0 + mb], att_full[c0 : c0 + mb], p_len, r_len) for c0 in range(0, B * G, mb)], dim=0)
                ref_lp = torch.cat([_seq_logprobs_sliced(ref_model, gen[c0 : c0 + mb], att_full[c0 : c0 + mb], p_len, r_len) for c0 in range(0, B * G, mb)], dim=0)
            denom = resp_mask.sum().clamp(min=1.0)
            for c0 in range(0, B * G, mb):
                c1 = min(c0 + mb, B * G)
                mc = resp_mask[c0:c1]
                if float(mc.sum().item()) == 0.0:
                    continue
                cur_lp = _seq_logprobs_sliced(model, gen[c0:c1], att_full[c0:c1], p_len, r_len)
                loss_c = _grpo_k3_loss(cur_lp, old_lp[c0:c1], ref_lp[c0:c1], adv_flat[c0:c1], mc, clip_eps=0.2, kl_beta=args.grpo_kl_coef)
                (loss_c * (mc.sum() / denom)).backward()
                did_backward = True
            del old_lp, ref_lp

        if anchor_examples and args.sft_anchor_coef > 0.0:
            ab_sz = max(1, args.sft_anchor_batch_size)
            ab = []
            for _ in range(ab_sz):
                ab.append(anchor_examples[anc_ptr % len(anchor_examples)])
                anc_ptr += 1
            max_la = max(len(p) + len(r) for p, r, _ in ab)
            ainp = torch.full((len(ab), max_la), tok.pad_token_id, dtype=torch.long, device=args.device)
            aatt = torch.zeros((len(ab), max_la), dtype=torch.long, device=args.device)
            for b, (p_ids, r_ids, _) in enumerate(ab):
                seq = p_ids + r_ids
                ainp[b, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=args.device)
                aatt[b, : len(seq)] = 1
            a_h = model.model(input_ids=ainp, attention_mask=aatt, use_cache=False).last_hidden_state
            ah_sl, atg = [], []
            for b, (p_ids, r_ids, _) in enumerate(ab):
                pl, rl = len(p_ids), len(r_ids)
                if pl < 1 or rl < 1:
                    continue
                ah_sl.append(a_h[b, pl - 1 : pl - 1 + rl, :])
                atg.append(torch.tensor(r_ids, dtype=torch.long, device=args.device))
            if ah_sl:
                a_logits = model.lm_head(torch.cat(ah_sl, dim=0))
                anc_loss = F.cross_entropy(a_logits.float(), torch.cat(atg, dim=0))
                (args.sft_anchor_coef * anc_loss).backward()
                did_backward = True

        if did_backward:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        del gen, att_full, resp_mask

        if (step + 1) % 25 == 0 or (step + 1) == n_steps:
            print(f"  S5.2 GRPO step {step+1}/{n_steps}: mean_rew={np.mean(rew_hist[-200:]):.3f}", flush=True)
        if (step + 1) % 50 == 0 and (step + 1) < n_steps:
            save_clean_qwen35_v4(model, mtp, latest_dir, src_dir=in_dir)
            apply_qwen35_fake_quant_v4(model, head_mode="q4_0", act_mode="q5")
            model.config.use_cache = False
            (latest_dir / "grpo_step.json").write_text(
                json.dumps({"step": step + 1, "src_dir": str(in_dir)}), encoding="utf-8"
            )
            mirror_to_backup(latest_dir, work_dir, Path(args.backup_dir) if args.backup_dir else None)

    del ref_model, opt
    cleanup_gpu()

    apply_qwen35_fake_quant_v4(model, head_mode="q4_0", act_mode="q5")
    s5_2 = _eval_model_v4(
        model, tok, eval_rows, label="S5_2_GRPO_W4A5", use_fsm=True,
        batch_size=args.eval_batch_size, device=args.device,
    )
    save_clean_qwen35_v4(model, mtp, out_dir, src_dir=in_dir)
    del model, mtp
    cleanup_gpu()

    rep = _load_report_v5(work_dir)
    rep["stages"]["S5_2_GRPO_W4A5"] = s5_2
    all_cands = pre_cands + [("S5_2_GRPO_W4A5", str(out_dir))]
    champ = select_v5_champion(rep["stages"], all_cands)
    champ["pre_grpo_start"] = pre_pick
    rep["decisions"]["champion_selection"] = champ
    print(f"  [Champion Selector v5] SELECTED {champ['selected_label']} -> {champ['selected_dir']}", flush=True)
    _save_report_v5(work_dir, rep)

    backup_dir = Path(args.backup_dir) if args.backup_dir else None
    mirror_to_backup(out_dir, work_dir, backup_dir)
    mirror_to_backup(work_dir / "eval_v5_report.json", work_dir, backup_dir)


# ---------------------------------------------------------------------------
# Stage 5.3: Frozen-Backbone 9B-Guided MTP-1 W4A5 Alignment
# ---------------------------------------------------------------------------

def run_stage5_3(args: argparse.Namespace, work_dir: Path, v4_start_dir: Path) -> None:
    import torch
    import torch.nn.functional as F

    rep = _load_report_v5(work_dir)
    champ = (rep.get("decisions") or {}).get("champion_selection")
    sel_dir = Path(champ["selected_dir"]) if (champ and _is_valid_v4_ckpt(Path(champ["selected_dir"]))) else v4_start_dir
    out_dir = work_dir / "stage5_3_mtp_align"

    train_name = "train_v5_offline.jsonl" if args.offline_data else "train_v5.jsonl"
    train_rows = load_jsonl(Path(args.data_dir) / train_name)
    rt_path = work_dir / "rtuning_generated.jsonl"
    if rt_path.exists():
        train_rows.extend(load_jsonl(rt_path))
    random.shuffle(train_rows)
    if args.mtp_align_rows > 0:
        train_rows = train_rows[: args.mtp_align_rows]

    print(
        f"\n=== STAGE 5.3 (v5): Frozen-Backbone 9B+Student MTP-1 W4A5 Alignment "
        f"(src={sel_dir.name}, n={len(train_rows)}) ===",
        flush=True,
    )
    keep_ids = _load_keep_ids(sel_dir)
    backbone, tok, mtp = load_pruned_qwen35_v4(sel_dir, device=args.device, dtype="bfloat16")
    assert mtp is not None
    backbone.eval()
    for p in backbone.parameters():
        p.requires_grad_(False)
    bb_norm_before = float(backbone.model.norm.weight.float().norm().item())
    bb_emb_before = float(backbone.model.embed_tokens.weight.float().norm().item())

    teacher_9b, _ = load_sliced_qwen35_teacher(
        args.teacher_model, keep_ids, device=args.device, dtype="bfloat16",
    )

    apply_qwen35_fake_quant_v4(backbone, head_mode="q4_0", act_mode="q5")
    apply_mtp_fake_quant_v4(mtp, act_mode="q5")
    mtp.train()

    examples = _tokenize_sft_rows_v5(tok, train_rows, max_len=args.max_seq_len)
    bs = max(1, args.distill_batch_size)
    batches = _make_length_bucketed_batches(examples, bs)
    total_steps = len(batches)
    opt = torch.optim.AdamW(mtp.parameters(), lr=args.mtp_align_lr, weight_decay=0.01, betas=(0.9, 0.95))
    warm = max(10, int(0.05 * total_steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: float(s + 1) / warm if s < warm else 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * (s - warm) / max(1, total_steps - warm)))
    )

    kl9_hist, kls_hist, ce_hist = [], [], []
    for step_i, batch in enumerate(batches):
        max_l = max(len(p) + len(r) for p, r, _ in batch)
        inp = torch.full((len(batch), max_l), tok.pad_token_id, dtype=torch.long, device=args.device)
        att = torch.zeros((len(batch), max_l), dtype=torch.long, device=args.device)
        for b, (p_ids, r_ids, _) in enumerate(batch):
            seq = p_ids + r_ids
            inp[b, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=args.device)
            att[b, : len(seq)] = 1

        if max_l < 3:
            continue
        idx_9b = [b for b, (p_ids, r_ids, d9) in enumerate(batch) if d9 and len(p_ids) >= 1 and len(r_ids) >= 1]
        idx_anc = [b for b, (p_ids, r_ids, d9) in enumerate(batch) if (not d9) and len(p_ids) >= 1 and len(r_ids) >= 1]
        if not idx_9b and not idx_anc:
            continue

        with torch.no_grad():
            sel_h, b_post_h, embeds = _backbone_hiddens_no_lm_head(
                backbone, inp, att, hidden_source=mtp.hidden_source,
            )
            t9_h = None
            if idx_9b:
                i9_t = torch.tensor(idx_9b, dtype=torch.long, device=args.device)
                max_l9 = max(len(batch[b][0]) + len(batch[b][1]) for b in idx_9b)
                t9_h = teacher_9b.model(
                    input_ids=inp[i9_t, :max_l9], attention_mask=att[i9_t, :max_l9], use_cache=False,
                ).last_hidden_state

        m_h = mtp(sel_h[:, :-2, :], embeds[:, 1:-1, :], attention_mask=att[:, 1:-1], lm_head=None)["hidden_states"]
        loss_parts: List[Any] = []
        tot_tok = 0

        if idx_9b and t9_h is not None:
            h9, s9_h, t9_hs, tg9 = [], [], [], []
            for li, b in enumerate(idx_9b):
                pl, rl = len(batch[b][0]), len(batch[b][1])
                sl = _slice_mtp_indices(pl, rl, m_h.shape[1])
                if sl is None:
                    continue
                t0, t1, j0 = sl
                n = t1 - t0
                h9.append(m_h[b, t0:t1, :])
                s9_h.append(b_post_h[b, t0 + 1 : t1 + 1, :])
                t9_hs.append(t9_h[li, t0 + 1 : t1 + 1, :])
                tg9.append(torch.tensor(batch[b][1][j0 : j0 + n], dtype=torch.long, device=args.device))
            if h9:
                with torch.no_grad():
                    s9_cat = backbone.lm_head(torch.cat(s9_h, dim=0))
                    t9_cat = teacher_9b.lm_head(torch.cat(t9_hs, dim=0))
                m9_log = backbone.lm_head(torch.cat(h9, dim=0))
                tg9_cat = torch.cat(tg9, dim=0)
                l_kl9 = forward_kl_loss(m9_log, t9_cat, temperature=1.5)
                l_kls = forward_kl_loss(m9_log, s9_cat, temperature=1.0)
                l_ce9 = F.cross_entropy(m9_log.float(), tg9_cat)
                nt = int(tg9_cat.numel())
                tot_tok += nt
                loss_parts.append((nt, 0.35 * l_kl9 + 0.35 * l_kls + 0.30 * l_ce9))
                kl9_hist.append(float(l_kl9.item()))
                kls_hist.append(float(l_kls.item()))
                ce_hist.append(float(l_ce9.item()))
                del s9_cat, t9_cat, m9_log
        del t9_h

        if idx_anc:
            ha, sa_h, tga = [], [], []
            for b in idx_anc:
                pl, rl = len(batch[b][0]), len(batch[b][1])
                sl = _slice_mtp_indices(pl, rl, m_h.shape[1])
                if sl is None:
                    continue
                t0, t1, j0 = sl
                n = t1 - t0
                ha.append(m_h[b, t0:t1, :])
                sa_h.append(b_post_h[b, t0 + 1 : t1 + 1, :])
                tga.append(torch.tensor(batch[b][1][j0 : j0 + n], dtype=torch.long, device=args.device))
            if ha:
                with torch.no_grad():
                    sa_cat = backbone.lm_head(torch.cat(sa_h, dim=0))
                ma_log = backbone.lm_head(torch.cat(ha, dim=0))
                tga_cat = torch.cat(tga, dim=0)
                ma_loss, ma_m = compute_mtp_loss(ma_log, sa_cat, tga_cat, kl_weight=0.5, ce_weight=0.5, temperature=1.0)
                nt = int(tga_cat.numel())
                tot_tok += nt
                loss_parts.append((nt, ma_loss))
                kls_hist.append(ma_m["mtp_kl"])
                ce_hist.append(ma_m["mtp_ce"])
                del sa_cat, ma_log

        if not loss_parts or tot_tok == 0:
            continue
        loss = sum((float(nt) / float(tot_tok)) * lp for nt, lp in loss_parts)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(mtp.parameters(), 1.0)
        opt.step()
        sched.step()
        if (step_i + 1) % 100 == 0 or (step_i + 1) == total_steps:
            print(
                f"  S5.3 MTP align {step_i+1}/{total_steps}: "
                f"kl9b={np.mean(kl9_hist[-100:]) if kl9_hist else 0.0:.4f} "
                f"kls={np.mean(kls_hist[-100:]) if kls_hist else 0.0:.4f} "
                f"ce={np.mean(ce_hist[-100:]) if ce_hist else 0.0:.4f}",
                flush=True,
            )

    bb_norm_after = float(backbone.model.norm.weight.float().norm().item())
    bb_emb_after = float(backbone.model.embed_tokens.weight.float().norm().item())
    assert bb_norm_before == bb_norm_after and bb_emb_before == bb_emb_after, (
        "Backbone mutated during S5.3 MTP alignment!"
    )
    rep["mtp"]["s5_3_align"] = {
        "source_dir": sel_dir.name,
        "rows": len(examples),
        "final_kl_9b": round(float(np.mean(kl9_hist[-100:])) if kl9_hist else 0.0, 4),
        "final_kl_student": round(float(np.mean(kls_hist[-100:])) if kls_hist else 0.0, 4),
        "final_ce": round(float(np.mean(ce_hist[-100:])) if ce_hist else 0.0, 4),
        "backbone_frozen_verified": True,
    }
    _save_report_v5(work_dir, rep)
    save_clean_qwen35_v4(backbone, mtp, out_dir, src_dir=sel_dir)
    backup_dir = Path(args.backup_dir) if args.backup_dir else None
    mirror_to_backup(out_dir, work_dir, backup_dir)
    mirror_to_backup(work_dir / "eval_v5_report.json", work_dir, backup_dir)
    del backbone, mtp, teacher_9b, opt, sched
    cleanup_gpu()


# ---------------------------------------------------------------------------
# Stage 5.4: Final W4A5 & W4A8 FSM Eval + Live MTP-1 Acceptance + BSCT v4 Export
# ---------------------------------------------------------------------------

def export_pruned_model_to_bsct_v5(
    model_dir: Path,
    out_path: Path,
    *,
    head_quant: int,
    dn_state_fp16: bool,
    include_mtp1: bool,
    act_quant_default: int = BSCT_ACT_Q5,
    max_seq_len: int = 2048,
) -> Dict[str, Any]:
    """Export v5 checkpoint to BSCT v4/v3 with accurate ``v5-gigabrain`` header ``model_name``."""
    import torch

    keep_meta = json.loads((model_dir / "keep_ids.json").read_text(encoding="utf-8"))
    keep_ids = keep_meta["keep_ids"]
    src_tok_json = json.loads((model_dir / "source_tokenizer.json").read_text(encoding="utf-8"))
    vocab_table, sp_map = build_vocab_table_from_keep(src_tok_json, keep_ids)

    model, _, mtp = load_pruned_qwen35_v4(model_dir, device="cpu", dtype="fp32")
    cfg_raw = model.config
    layer_types = list(cfg_raw.layer_types)
    rp = getattr(cfg_raw, "rope_parameters", None) or {}
    hd = int(cfg_raw.head_dim)
    rot_dim = int(round(hd * float(rp.get("partial_rotary_factor", getattr(cfg_raw, "partial_rotary_factor", 0.25)))))
    rope_theta = float(rp.get("rope_theta", getattr(cfg_raw, "rope_theta", 10_000_000.0)))

    cfg = {
        "vocab_size": len(keep_ids),
        "hidden_size": int(cfg_raw.hidden_size),
        "intermediate_size": int(cfg_raw.intermediate_size),
        "num_layers": int(cfg_raw.num_hidden_layers),
        "num_attention_heads": int(cfg_raw.num_attention_heads),
        "num_key_value_heads": int(cfg_raw.num_key_value_heads),
        "head_dim": hd,
        "max_seq_len": int(max_seq_len),
        "rms_norm_eps": float(cfg_raw.rms_norm_eps),
        "rope_theta": rope_theta,
        "rotary_dim": rot_dim,
        "full_attn_interval": int(getattr(cfg_raw, "full_attention_interval", 4)),
        "linear_num_key_heads": int(cfg_raw.linear_num_key_heads),
        "linear_num_value_heads": int(cfg_raw.linear_num_value_heads),
        "linear_key_head_dim": int(cfg_raw.linear_key_head_dim),
        "linear_value_head_dim": int(cfg_raw.linear_value_head_dim),
        "linear_conv_kernel_dim": int(cfg_raw.linear_conv_kernel_dim),
    }

    with torch.no_grad():
        emb = model.model.embed_tokens.weight.detach().float().cpu().numpy()
        final_norm = 1.0 + model.model.norm.weight.detach().float().cpu().numpy()
        layers: List[Dict[str, Any]] = []
        for l, ltype in enumerate(layer_types):
            lm = model.model.layers[l]
            ly: Dict[str, Any] = {
                "type": ltype,
                "input_layernorm": 1.0 + lm.input_layernorm.weight.detach().float().cpu().numpy(),
                "post_attention_layernorm": 1.0 + lm.post_attention_layernorm.weight.detach().float().cpu().numpy(),
                "gate_proj": lm.mlp.gate_proj.weight.detach().float().cpu().numpy(),
                "up_proj": lm.mlp.up_proj.weight.detach().float().cpu().numpy(),
                "down_proj": lm.mlp.down_proj.weight.detach().float().cpu().numpy(),
            }
            if ltype == "full_attention":
                sa = lm.self_attn
                ly["q_norm"] = 1.0 + sa.q_norm.weight.detach().float().cpu().numpy()
                ly["k_norm"] = 1.0 + sa.k_norm.weight.detach().float().cpu().numpy()
                ly["q_proj"] = sa.q_proj.weight.detach().float().cpu().numpy()
                ly["k_proj"] = sa.k_proj.weight.detach().float().cpu().numpy()
                ly["v_proj"] = sa.v_proj.weight.detach().float().cpu().numpy()
                ly["o_proj"] = sa.o_proj.weight.detach().float().cpu().numpy()
            else:
                la = lm.linear_attn
                conv = la.conv1d.weight.detach().float().cpu().numpy()
                ly["in_proj_qkv"] = la.in_proj_qkv.weight.detach().float().cpu().numpy()
                ly["in_proj_z"] = la.in_proj_z.weight.detach().float().cpu().numpy()
                ly["in_proj_a"] = la.in_proj_a.weight.detach().float().cpu().numpy()
                ly["in_proj_b"] = la.in_proj_b.weight.detach().float().cpu().numpy()
                ly["conv1d"] = conv.reshape(conv.shape[0], conv.shape[-1])
                ly["dt_bias"] = la.dt_bias.detach().float().cpu().numpy()
                ly["A_log"] = la.A_log.detach().float().cpu().numpy()
                ly["dn_norm"] = la.norm.weight.detach().float().cpu().numpy()
                ly["out_proj"] = la.out_proj.weight.detach().float().cpu().numpy()
            layers.append(ly)

        mtp_export = mtp.to_export_dict() if (include_mtp1 and mtp is not None) else None

    del model, mtp
    cleanup_gpu()
    tag = "hq8" if head_quant == BSCT_QUANT_Q8_0_ROW else "q4"
    mname = f"biscuit-qwen3.5-532m-v5-gigabrain-{tag}-{'mtp1' if include_mtp1 else 'v3compat'}"
    assert len(mname.encode("ascii")) <= 63, f"BSCT model_name exceeds 63 bytes: {mname!r}"
    total = write_bsct_v4_file(
        out_path,
        model_name=mname,
        vocab_table=vocab_table,
        special_ids=sp_map,
        cfg=cfg,
        embed_tokens=emb,
        layers=layers,
        final_norm_folded=final_norm,
        mtp_head=mtp_export,
        body_quant=BSCT_QUANT_Q4_0_TILE,
        lm_head_quant=head_quant,
        kv_quant=BSCT_KV_Q8_0,
        act_quant_default=act_quant_default,
        dn_state_fp16=dn_state_fp16,
    )
    return {
        "file": out_path.name,
        "model_name": mname,
        "version": BSCT_VERSION_V4 if mtp_export is not None else BSCT_VERSION_V3,
        "bytes": total,
        "mib": round(total / (1024.0 * 1024.0), 2),
        "head_quant": "Q8_0_ROW" if head_quant == BSCT_QUANT_Q8_0_ROW else "Q4_0_TILE",
        "has_mtp1": mtp_export is not None,
        "act_quant_default": "q5" if act_quant_default == BSCT_ACT_Q5 else "q8",
        "dn_state_fp16": dn_state_fp16,
    }


def run_stage5_4(
    args: argparse.Namespace,
    work_dir: Path,
    v4_start_dir: Path,
    eval_rows: Sequence[Mapping[str, Any]],
) -> None:
    print("\n=== STAGE 5.4 (v5): Final FSM Eval (A5 & A8) + Live MTP-1 Acceptance + BSCT v4 Export ===", flush=True)
    rep = _load_report_v5(work_dir)
    sel_dir = work_dir / "stage5_3_mtp_align"
    if not _is_valid_v4_ckpt(sel_dir):
        champ = (rep.get("decisions") or {}).get("champion_selection")
        sel_dir = Path(champ["selected_dir"]) if (champ and _is_valid_v4_ckpt(Path(champ["selected_dir"]))) else v4_start_dir
    print(f"  [selected] {sel_dir}", flush=True)

    model, tok, mtp = load_pruned_qwen35_v4(sel_dir, device=args.device, dtype="bfloat16")
    apply_qwen35_fake_quant_v4(model, head_mode="q4_0", act_mode="q5")
    rep["stages"]["S5_4_Final_W4A5_FSM"] = _eval_model_v4(
        model, tok, eval_rows, label="S5_4_Final_W4A5_FSM", use_fsm=True,
        batch_size=args.eval_batch_size, device=args.device,
    )
    apply_qwen35_fake_quant_v4(model, head_mode="q4_0", act_mode="q8")
    rep["stages"]["S5_4_Final_W4A8_FSM"] = _eval_model_v4(
        model, tok, eval_rows, label="S5_4_Final_W4A8_FSM", use_fsm=True,
        batch_size=args.eval_batch_size, device=args.device,
    )

    if mtp is not None:
        apply_qwen35_fake_quant_v4(model, head_mode="q4_0", act_mode="q5")
        apply_mtp_fake_quant_v4(mtp, act_mode="q5")
        acc = measure_mtp_acceptance(
            model, mtp, tok, eval_rows,
            lambda r: render_qwen35_prompt(r["messages"], date_iso=r["date_iso"], day_of_week=r["day_of_week"], thinking_mode="open"),
            n_draft=3, max_new_tokens=48, temperatures=(0.0, 0.25), max_prompts=args.mtp_eval_prompts, device=args.device,
        )
        rep["mtp"]["acceptance_w4a5"] = acc
        print(f"  [MTP-1 acceptance W4A5] {json.dumps(acc['temperatures'])}", flush=True)

    del model, mtp
    cleanup_gpu()

    export_dir = work_dir / "release_v5"
    export_dir.mkdir(parents=True, exist_ok=True)
    specs = [
        ("biscuit-qwen35-532m-v5-gigabrain-q4_0-fp16dn-mtp1.bsct", BSCT_QUANT_Q4_0_TILE, True, True, BSCT_ACT_Q5),
        ("biscuit-qwen35-532m-v5-gigabrain-headq8-fp16dn-mtp1.bsct", BSCT_QUANT_Q8_0_ROW, True, True, BSCT_ACT_Q5),
        ("biscuit-qwen35-532m-v5-gigabrain-q4_0-fp16dn-v3compat.bsct", BSCT_QUANT_Q4_0_TILE, True, False, BSCT_ACT_Q5),
    ]
    artifacts: Dict[str, Any] = {}
    for fname, hq, fp16dn, inc_mtp, aq in specs:
        info = export_pruned_model_to_bsct_v5(
            sel_dir, export_dir / fname,
            head_quant=hq, dn_state_fp16=fp16dn, include_mtp1=inc_mtp,
            act_quant_default=aq, max_seq_len=args.export_max_seq_len,
        )
        artifacts[fname] = info
        print(f"  [export] {fname} -> v{info['version']} {info['mib']:.2f} MiB (mtp1={info['has_mtp1']})", flush=True)

    shutil.copy2(sel_dir / "keep_ids.json", export_dir / "keep_ids.json")
    if (sel_dir / "mtp_config.json").exists():
        shutil.copy2(sel_dir / "mtp_config.json", export_dir / "mtp_config.json")
    if (work_dir / "rtuning_stats.json").exists():
        shutil.copy2(work_dir / "rtuning_stats.json", export_dir / "rtuning_stats.json")
    rep["exports"] = {"selected_checkpoint": str(sel_dir), "artifacts": artifacts}
    rep["generated_utc"] = _dt.datetime.now(_dt.timezone.utc).isoformat()
    _save_report_v5(work_dir, rep)
    shutil.copy2(work_dir / "eval_v5_report.json", export_dir / "eval_v5_report.json")
    if "acceptance_w4a5" in rep["mtp"]:
        (export_dir / "mtp_acceptance.json").write_text(json.dumps(rep["mtp"]["acceptance_w4a5"], indent=2), encoding="utf-8")

    champ = (rep.get("decisions") or {}).get("champion_selection")
    md = (
        "# Project Biscuit v5 (`GIGABRAIN` — `Qwen3.5-9B` -> `532M`, `W4A5` + Native `MTP-1`) — 100-Prompt Holdout Report\n\n"
        + compare_eval_v3_stages(rep["stages"])
        + (f"\n**Champion Selected:** `{champ['selected_label']}` (`{champ['selected_dir']}`)\n" if champ else "")
    )
    if rep.get("rtuning"):
        rt = rep["rtuning"]
        md += (
            f"\n## Stage 5.0 Metacognitive R-Tuning\n\n"
            f"- Probed: `{rt.get('total_probed', 0)}` | Known: `{rt.get('known_count', 0)}` "
            f"({rt.get('known_pct', 0.0):.1f}%) | Relabeled to `web_search`: `{rt.get('relabeled_to_search', 0)}`\n"
        )
    if "acceptance_w4a5" in rep["mtp"]:
        md += "\n## MTP-1 Speculative Acceptance (`W4A5`, 3-step draft)\n\n"
        for tk, tv in rep["mtp"]["acceptance_w4a5"]["temperatures"].items():
            md += (
                f"- `{tk}`: **{tv['mean_accepted_per_verify']:.3f}** tokens/verify "
                f"(step rates: `{tv['per_step_acceptance']}`)\n"
            )
    (export_dir / "eval_v5_report.md").write_text(md, encoding="utf-8")
    (work_dir / "eval_v5_report.md").write_text(md, encoding="utf-8")

    tar_path = work_dir / "biscuit_v5_primary.tar"
    with tarfile.open(tar_path, "w") as tf:
        for fn in (
            "biscuit-qwen35-532m-v5-gigabrain-q4_0-fp16dn-mtp1.bsct",
            "biscuit-qwen35-532m-v5-gigabrain-q4_0-fp16dn-v3compat.bsct",
            "keep_ids.json",
            "mtp_config.json",
            "mtp_acceptance.json",
            "rtuning_stats.json",
            "eval_v5_report.json",
            "eval_v5_report.md",
        ):
            fp = export_dir / fn
            if fp.exists():
                tf.add(fp, arcname=fn)
    print("\n" + md, flush=True)
    print(f"  [bundle] {tar_path} ({tar_path.stat().st_size / (1024*1024):.1f} MiB)", flush=True)
    backup_dir = Path(args.backup_dir) if args.backup_dir else None
    mirror_to_backup(export_dir, work_dir, backup_dir)
    mirror_to_backup(tar_path, work_dir, backup_dir)
    mirror_to_backup(work_dir / "eval_v5_report.json", work_dir, backup_dir)
    mirror_to_backup(work_dir / "eval_v5_report.md", work_dir, backup_dir)


# ---------------------------------------------------------------------------
# CLI & Resume Orchestrator
# ---------------------------------------------------------------------------

def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Project Biscuit v5 (GIGABRAIN) A100-80GB 9B Distillation pipeline.")
    p.add_argument("--stage", default="all", choices=["all", "5.0", "5.1a", "5.1b", "5.2", "5.3", "5.4"])
    p.add_argument("--v4-checkpoint", default="", help="Explicit path to winning v4 checkpoint dir")
    p.add_argument("--v4-work-dir", default="", help="v4 work dir to auto-pick best checkpoint from")
    p.add_argument("--teacher-model", default=DEFAULT_TEACHER_REPO)
    p.add_argument("--work-dir", required=True)
    p.add_argument("--data-dir", default=str(V5_DATA_DIR))
    p.add_argument("--eval-path", default=str(DEFAULT_EVAL_V3_PATH))
    p.add_argument("--max-seq-len", type=int, default=1024)
    p.add_argument("--export-max-seq-len", type=int, default=2048)
    p.add_argument("--device", default="cuda")
    p.add_argument("--allow-non-a100", action="store_true", default=False)
    p.add_argument("--seed", type=int, default=20261231)
    p.add_argument("--offline-data", action="store_true")
    # Stage 5.0 R-Tuning
    p.add_argument("--rtuning-max-prompts", type=int, default=3000)
    p.add_argument("--rtuning-max-search-rows", type=int, default=1200)
    p.add_argument("--rtuning-batch-size", type=int, default=32)
    # Stage 5.1a Logit Distillation
    p.add_argument("--distill-epochs", type=int, default=1)
    p.add_argument("--distill-lr", type=float, default=1.2e-5)
    p.add_argument("--distill-batch-size", type=int, default=12)
    p.add_argument("--distill-grad-accum", type=int, default=2)
    p.add_argument("--jsd-beta", type=float, default=0.5)
    p.add_argument("--distill-temp", type=float, default=1.5)
    p.add_argument("--distill-jsd-weight", type=float, default=0.60)
    p.add_argument("--distill-ce-weight", type=float, default=0.40)
    p.add_argument("--lambda-mtp-9b", type=float, default=0.30)
    p.add_argument("--lambda-mtp-anchor", type=float, default=0.25)
    # Stage 5.1b On-Policy GKD
    p.add_argument("--gkd-steps", type=int, default=120)
    p.add_argument("--gkd-batch-size", type=int, default=16)
    p.add_argument("--gkd-micro-batch", type=int, default=8)
    p.add_argument("--gkd-max-new-tokens", type=int, default=96)
    p.add_argument("--gkd-lr", type=float, default=6e-6)
    p.add_argument("--gkd-beta", type=float, default=0.5)
    p.add_argument("--gkd-temp", type=float, default=1.5)
    p.add_argument("--gkd-sample-temp", type=float, default=0.6)
    p.add_argument("--gkd-top-p", type=float, default=0.95)
    p.add_argument("--gkd-anchor-bs", type=int, default=4)
    p.add_argument("--gkd-anchor-coef", type=float, default=0.15)
    p.add_argument("--gkd-lambda-mtp", type=float, default=0.25)
    # Stage 5.2 Anchored GRPO
    p.add_argument("--grpo-steps", type=int, default=150)
    p.add_argument("--grpo-group-size", type=int, default=8)
    p.add_argument("--grpo-prompts-per-step", type=int, default=4)
    p.add_argument("--grpo-micro-batch", type=int, default=8)
    p.add_argument("--grpo-kl-coef", type=float, default=0.05)
    p.add_argument("--grpo-lr", type=float, default=4e-6)
    p.add_argument("--sft-anchor-coef", type=float, default=0.12)
    p.add_argument("--sft-anchor-batch-size", type=int, default=4)
    # Stage 5.3 & 5.4
    p.add_argument("--mtp-align-rows", type=int, default=6400)
    p.add_argument("--mtp-align-lr", type=float, default=3e-5)
    p.add_argument("--mtp-eval-prompts", type=int, default=40)
    p.add_argument("--eval-batch-size", type=int, default=24)
    p.add_argument("--grad-checkpointing", action="store_true", default=False)
    p.add_argument("--backup-dir", default="")
    p.add_argument("--resume", action="store_true", default=False)
    return p


def auto_size_v5(args: argparse.Namespace) -> None:
    if not str(args.device).startswith("cuda"):
        return
    vram = get_vram_gib()
    if vram >= 70.0:
        # Keep student grad checkpointing enabled under W4A5 STE (5x FP32 act copies per
        # linear layer); 9B teacher runs under no_grad so gc=True adds minimal overhead
        # while slashing peak VRAM from ~79 GiB down to ~26-32 GiB on long seq buckets.
        args.distill_batch_size = min(args.distill_batch_size, 8)
        args.distill_grad_accum = max(args.distill_grad_accum, 3)
        args.gkd_micro_batch = min(args.gkd_micro_batch, 8)
        args.eval_batch_size = max(args.eval_batch_size, 24)
        args.grad_checkpointing = True
    elif vram >= 35.0:
        args.distill_batch_size = min(args.distill_batch_size, 4)
        args.distill_grad_accum = max(args.distill_grad_accum, 6)
        args.gkd_micro_batch = min(args.gkd_micro_batch, 4)
        args.eval_batch_size = min(args.eval_batch_size, 16)
        args.grad_checkpointing = True
    print(
        f"  [auto-size v5] VRAM={vram:.1f} GiB | distill_bs={args.distill_batch_size}x{args.distill_grad_accum} "
        f"| gkd_mb={args.gkd_micro_batch} | gc={args.grad_checkpointing}",
        flush=True,
    )


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = build_arg_parser().parse_args(argv)
    gpu_info = assert_a100_gpu(args.device, allow_non_a100=args.allow_non_a100)
    print(f"  [gpu-gate v5] {gpu_info}", flush=True)
    if str(args.device).startswith("cuda"):
        try:
            import torch

            if torch.cuda.is_available():
                torch.backends.cuda.matmul.allow_tf32 = True
                torch.backends.cudnn.allow_tf32 = True
        except Exception:
            pass
    auto_size_v5(args)
    set_seed(args.seed)
    v4_start_dir = resolve_v4_start_checkpoint(args.v4_checkpoint, args.v4_work_dir)
    print(f"  [v4-start] {v4_start_dir}", flush=True)

    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    eval_rows = load_eval_v3_100(Path(args.eval_path))
    backup_dir = Path(args.backup_dir) if args.backup_dir else None
    if args.resume and backup_dir is not None:
        for rel in (
            "eval_v5_report.json",
            "eval_v5_report.md",
            "stage5_0_done.json",
            "rtuning_generated.jsonl",
            "rtuning_stats.json",
            "stage5_1a_distill",
            "stage5_1b_gkd_latest",
            "stage5_1b_gkd",
            "stage5_2_grpo_latest",
            "stage5_2_grpo",
            "stage5_3_mtp_align",
            "release_v5",
            "biscuit_v5_primary.tar",
        ):
            restore_from_backup(rel, work_dir, backup_dir)

    stage_ckpt = {
        "5.0": work_dir / "stage5_0_done.json",
        "5.1a": work_dir / "stage5_1a_distill" / "mtp_head.pt",
        "5.1b": work_dir / "stage5_1b_gkd" / "mtp_head.pt",
        "5.2": work_dir / "stage5_2_grpo" / "mtp_head.pt",
        "5.3": work_dir / "stage5_3_mtp_align" / "mtp_head.pt",
        "5.4": work_dir / "biscuit_v5_primary.tar",
    }
    stages = ["5.0", "5.1a", "5.1b", "5.2", "5.3", "5.4"] if args.stage == "all" else [args.stage]
    for st in stages:
        if args.resume and stage_ckpt[st].exists():
            print(f"STAGE_V5_SKIP:{st} (checkpoint exists: {stage_ckpt[st]})", flush=True)
            continue
        t0 = time.time()
        if st == "5.0":
            run_stage5_0(args, work_dir, v4_start_dir, eval_rows)
        elif st == "5.1a":
            run_stage5_1a(args, work_dir, v4_start_dir, eval_rows)
        elif st == "5.1b":
            run_stage5_1b(args, work_dir, v4_start_dir, eval_rows)
        elif st == "5.2":
            run_stage5_2(args, work_dir, v4_start_dir, eval_rows)
        elif st == "5.3":
            run_stage5_3(args, work_dir, v4_start_dir)
        elif st == "5.4":
            run_stage5_4(args, work_dir, v4_start_dir, eval_rows)
        cleanup_gpu()
        print(f"STAGE_V5_DONE:{st} ({time.time() - t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
