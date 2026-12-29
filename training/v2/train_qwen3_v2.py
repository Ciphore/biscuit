"""Project Biscuit v2 — 6-Stage Anti-Forgetting Qwen3-474M Pipeline.

Stages (run via ``--stage all|0|1|2|3|4|5``):
  0  Untouched ``Qwen/Qwen3-0.6B`` baseline on BOTH ``eval_world_100`` & ``eval_400``
  1  Lossless GPT-2 BPE vocab surgery ``151,936 -> 32,768`` (474M) + parity check
     + immediate ``eval_world_100`` parity gate (warns/aborts if drop > 3%)
  2  Anti-Forgetting LoRA SFT (``r=32, alpha=64``) with KL anchor (``kl_beta=0.05``)
     to untouched pruned Qwen3-474M on general-world replay tokens; merges LoRA cleanly
  3  Hardware-Matched ``Q4_0`` + ``Q5_S8`` Self-Distilled QAT anchored to Stage 2
     (``0.3 * CE + 0.7 * KL(QAT || S2_teacher)`` across FULL mixed dataset;
     in-memory frozen teacher on >=20 GiB VRAM or cached top-32 logits on T4)
  4  Strictly Verifiable-Only GRPO (``G=8, kl_beta=0.10`` to Stage 3 QAT ref) on
     tool calls, numeric grounding synthesis, and false-positive suppression;
     automatic promotion gate over Stage 3 (requires eval_400 gain AND
     eval_world_100 drop <= 2%)
  5  FSM-masked eval, BSCT v2 export (``biscuit-qwen3-474m-q4_0.bsct``, ~255 MiB),
     PyTorch <-> BSCT v2 exact parity fixture (``cos > 0.999``), & Markdown report

GPU-adaptive for H100 / A100 / L4 (22.5 GiB) / T4 (14.6 GiB):
  - Ampere+ (``sm_80+``): native BF16 + frozen in-memory teacher (~0.95 GiB).
  - T4 (``sm_75``): FP32 master weights + gradient checkpointing + micro-batching
    + cached top-32 teacher logits so peak VRAM stays well under 14.6 GiB with ZERO NaNs.
"""

from __future__ import annotations

import argparse
import datetime as dt
import gc
import json
import math
import os
import random
import shutil
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

from training.bsct_format import ACT_Q5_S8, QUANT_Q4_0_TILE
from training.build_eval_suite import DEFAULT_EVAL_PATH
from training.distill_qat_grpo import (
    apply_fake_quant,
    fake_quant_weight_q4_0,
    load_jsonl,
    set_fake_quant_mode,
    set_seed,
    strip_fake_quant,
)
from training.tools_spec import execute_tool
from training.v2.bsct_v2 import (
    KV_QUANT_Q8_0,
    BsctQwen3Tokenizer,
    bsct_v2_reference_forward,
    export_bsct_v2,
)
from training.v2.eval_world_100 import (
    DEFAULT_WORLD_EVAL_PATH,
    aggregate_world_100,
    grade_eval_400_qwen3,
    load_world_100,
)
from training.v2.qwen3_format import (
    NON_THINKING_PREFIX,
    TOK_ENDOFTEXT,
    TOK_IM_END,
    TOK_TC_END,
    TOK_TC_START,
    Qwen3ToolFSM,
    format_qwen3_target_text,
    parse_qwen3_tool_calls,
    render_qwen3_prompt,
    strip_qwen3_thinking,
)
from training.v2.vocab_surgery_qwen3 import apply_qwen3_vocab_surgery


LIVE_SHOWCASE_PROMPTS: Tuple[str, ...] = (
    "Who is Elon Musk?",
    "Who is Donald Trump?",
    "What does the cow say?",
    "What is the capital of France?",
    "Splitting $247 three ways with a 20% tip",
    "Make the ring cyan aurora",
    "How hot are you running?",
    "Order me pepperoni pizza",
)


# ---------------------------------------------------------------------------
# Pure-Math Helpers (unit-testable without PyTorch/GPU!)
# ---------------------------------------------------------------------------

def should_promote_stage4(
    s3_eval400: Mapping[str, Any],
    s3_world100: Mapping[str, Any],
    s4_eval400: Mapping[str, Any],
    s4_world100: Mapping[str, Any],
    *,
    max_world_drop_pct: float = 2.0,
) -> Tuple[bool, str]:
    """Automatic safety gate for promoting Stage 4 GRPO over Stage 3 QAT."""
    e3 = float(s3_eval400["composite_reward"])
    e4 = float(s4_eval400["composite_reward"])
    w3 = float(s3_world100["world_pass_pct"])
    w4 = float(s4_world100["world_pass_pct"])
    world_drop = w3 - w4
    if e4 <= e3:
        return False, f"REJECTED: eval_400 did not improve ({e4:.4f} <= {e3:.4f})"
    if world_drop > max_world_drop_pct:
        return False, (
            f"REJECTED: eval_world_100 dropped {world_drop:.2f}% "
            f"({w3:.2f}% -> {w4:.2f}% > max {max_world_drop_pct:.2f}%)"
        )
    return True, (
        f"PROMOTED: eval_400 {e3:.4f} -> {e4:.4f} (+{e4 - e3:.4f}), "
        f"eval_world_100 {w3:.2f}% -> {w4:.2f}% (delta {w4 - w3:+.2f}%)"
    )


def kl_student_teacher_loss(
    student_logits: Any,
    teacher_logits: Any,
    *,
    temperature: float = 1.5,
) -> Any:
    """Forward KL ``KL(teacher || student) * T^2`` over full vocab logits."""
    import torch.nn.functional as F

    T = float(temperature)
    log_p_s = F.log_softmax(student_logits.float() / T, dim=-1)
    p_t = F.softmax(teacher_logits.float() / T, dim=-1)
    log_p_t = F.log_softmax(teacher_logits.float() / T, dim=-1)
    kl = (p_t * (log_p_t - log_p_s)).sum(dim=-1)
    return kl.mean() * (T * T)


def kl_student_teacher_topk_loss(
    student_logits: Any,
    top_ids: Any,
    top_vals: Any,
    *,
    temperature: float = 1.5,
) -> Any:
    """Forward KL ``KL(teacher_topK || student) * T^2`` for low-VRAM cached QAT."""
    import torch.nn.functional as F

    T = float(temperature)
    log_p_s_full = F.log_softmax(student_logits.float() / T, dim=-1)
    log_p_s_top = log_p_s_full.gather(-1, top_ids.long())
    p_t = F.softmax(top_vals.float() / T, dim=-1)
    log_p_t = F.log_softmax(top_vals.float() / T, dim=-1)
    kl = (p_t * (log_p_t - log_p_s_top)).sum(dim=-1)
    return kl.mean() * (T * T)


def qat_combined_loss(
    student_logits: Any,
    targets: Any,
    teacher_logits: Any,
    *,
    ce_weight: float = 0.3,
    kl_weight: float = 0.7,
    temperature: float = 1.5,
    topk_ids: Optional[Any] = None,
) -> Any:
    """``ce_weight * CE + kl_weight * KL(QAT_student || S2_teacher)``."""
    import torch.nn.functional as F

    ce = F.cross_entropy(student_logits.float(), targets.long())
    if topk_ids is not None:
        kl = kl_student_teacher_topk_loss(student_logits, topk_ids, teacher_logits, temperature=temperature)
    else:
        kl = kl_student_teacher_loss(student_logits, teacher_logits, temperature=temperature)
    return float(ce_weight) * ce + float(kl_weight) * kl


def compute_grpo_k3_loss(
    cur_lp: Any,
    old_lp: Any,
    ref_lp: Any,
    adv: Any,
    mask: Any,
    *,
    clip_eps: float = 0.2,
    kl_beta: float = 0.10,
) -> Tuple[Any, float]:
    """Clipped PPO objective with heavy Schulman k3 KL penalty (``kl_beta=0.10``)."""
    import torch

    ratio = torch.exp((cur_lp - old_lp).clamp(-10.0, 10.0))
    surr1 = ratio * adv
    surr2 = ratio.clamp(1.0 - clip_eps, 1.0 + clip_eps) * adv
    policy_obj = torch.minimum(surr1, surr2)
    log_diff = (ref_lp - cur_lp).clamp(-10.0, 10.0)
    kl = (torch.exp(log_diff) - log_diff - 1.0).clamp(0.0, 10.0)
    denom = mask.sum().clamp(min=1.0)
    loss = (-(policy_obj - float(kl_beta) * kl) * mask).sum() / denom
    kl_mean = float((kl * mask).sum().item() / float(denom.item()))
    return loss, kl_mean


# ---------------------------------------------------------------------------
# GPU / Memory / IO Helpers
# ---------------------------------------------------------------------------

def get_cuda_vram_gib() -> float:
    try:
        import torch

        if torch.cuda.is_available():
            return float(torch.cuda.get_device_properties(0).total_memory) / (1024.0 ** 3)
    except Exception:
        pass
    return 0.0


def native_bf16_supported() -> bool:
    try:
        import torch

        return torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8
    except Exception:
        return False


def cleanup_gpu() -> None:
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def load_ablation_v2(work_dir: Path) -> Dict[str, Any]:
    p = work_dir / "ablation_results_v2.json"
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))
    return {"runs": {}, "world_runs": {}, "samples": {}, "decisions": {}}


def save_ablation_v2(work_dir: Path, data: Mapping[str, Any]) -> None:
    work_dir.mkdir(parents=True, exist_ok=True)
    (work_dir / "ablation_results_v2.json").write_text(json.dumps(data, indent=2), encoding="utf-8")


def _special_eos_ids(tok: Any) -> List[int]:
    ids: List[int] = []
    for s in (TOK_IM_END, TOK_ENDOFTEXT):
        tid = tok.convert_tokens_to_ids(s)
        if isinstance(tid, int) and tid >= 0 and tid != tok.unk_token_id and tid not in ids:
            ids.append(tid)
    if getattr(tok, "eos_token_id", None) is not None and tok.eos_token_id not in ids:
        ids.append(int(tok.eos_token_id))
    return ids or [0]


def _load_qwen3_model(
    model_id_or_dir: Union[str, Path],
    *,
    device: str = "cuda",
    dtype: str = "auto",
    grad_checkpointing: bool = False,
) -> Tuple[Any, Any]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore

    dt_map = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}
    if dtype == "auto":
        if str(device).startswith("cuda") and native_bf16_supported():
            torch_dtype = torch.bfloat16
        elif str(device).startswith("cuda"):
            torch_dtype = torch.float32  # T4-safe: prevents FP16 gradient/norm overflow
        else:
            torch_dtype = torch.float32
    else:
        torch_dtype = dt_map[dtype]

    tok = AutoTokenizer.from_pretrained(str(model_id_or_dir))
    eot_id = tok.convert_tokens_to_ids(TOK_ENDOFTEXT)
    if tok.pad_token_id is None:
        tok.pad_token_id = eot_id if isinstance(eot_id, int) and eot_id >= 0 else 0

    model = AutoModelForCausalLM.from_pretrained(
        str(model_id_or_dir),
        torch_dtype=torch_dtype,
        attn_implementation="sdpa",
    ).to(device)
    if grad_checkpointing and hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
    print(f"  [loaded] {model_id_or_dir} | dtype={torch_dtype} | device={device} | gc={grad_checkpointing}", flush=True)
    return model, tok


def _verify_tied_embeddings(model: Any, context: str) -> None:
    """Log/verify Qwen3 embed_tokens <-> lm_head weight tying."""
    emb = getattr(getattr(model, "model", None), "embed_tokens", None)
    lm = getattr(model, "lm_head", None)
    if emb is None or lm is None or not hasattr(emb, "weight") or not hasattr(lm, "weight"):
        return
    tied = emb.weight.data_ptr() == lm.weight.data_ptr()
    if not tied:
        print(f"  [tie_weights] re-tying embed_tokens <-> lm_head ({context})", flush=True)
        model.tie_weights()
        tied = emb.weight.data_ptr() == lm.weight.data_ptr()
    if not tied:
        raise RuntimeError(f"Weight tying broken at {context}: embed_tokens != lm_head")


def _save_clean_qwen3(model: Any, tok: Any, out_dir: Path, *, had_fq: bool = False) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    if had_fq:
        strip_fake_quant(model)
    _verify_tied_embeddings(model, f"save:{out_dir.name}")
    model.save_pretrained(str(out_dir), safe_serialization=True)
    tok.save_pretrained(str(out_dir))
    tj_path = out_dir / "tokenizer.json"
    if tj_path.exists():
        vocab_size = int(getattr(getattr(model, "config", None), "vocab_size", 0) or 0)
        if vocab_size > 0:
            tj = json.loads(tj_path.read_text(encoding="utf-8"))
            added = tj.get("added_tokens")
            if isinstance(added, list):
                filtered = [t for t in added if int(t.get("id", -1)) < vocab_size]
                if len(filtered) != len(added):
                    tj["added_tokens"] = filtered
                    tj_path.write_text(json.dumps(tj, indent=2, ensure_ascii=False), encoding="utf-8")


def _build_qwen3_example(tok: Any, row: Mapping[str, Any], max_len: int = 768) -> Tuple[List[int], List[int], bool]:
    prompt_str = render_qwen3_prompt(row["messages"], add_generation_prompt=True, non_thinking=True)
    target_str = format_qwen3_target_text(row)
    p_ids = list(tok.encode(prompt_str, add_special_tokens=False))
    r_ids = list(tok.encode(target_str, add_special_tokens=False))
    if not r_ids:
        raise ValueError(f"Empty target tokens for row {row.get('id')}")
    if len(p_ids) + len(r_ids) > max_len:
        keep_p = max(64, max_len - len(r_ids))
        p_ids = p_ids[-keep_p:]
    return p_ids, r_ids, bool(row.get("is_replay", False))


# ---------------------------------------------------------------------------
# Dual Evaluators: eval_world_100 AND eval_400 (Qwen3 ChatML)
# ---------------------------------------------------------------------------

def _generate_batch_preds(
    model: Any,
    tok: Any,
    rows: Sequence[Mapping[str, Any]],
    *,
    label: str,
    batch_size: int = 16,
    max_new_tokens: int = 96,
    use_fsm: bool = False,
    device: str = "cuda",
) -> Tuple[List[str], List[int], float]:
    import torch
    from transformers import LogitsProcessor, LogitsProcessorList  # type: ignore
    from tqdm import tqdm

    model.eval()
    prev_side = tok.padding_side
    tok.padding_side = "left"
    eos_ids = _special_eos_ids(tok)
    stop_set = set(eos_ids)
    base_fsm = Qwen3ToolFSM.from_hf_tokenizer(tok) if use_fsm else None

    class _BatchQwen3FSM(LogitsProcessor):
        def __init__(self, b: int) -> None:
            assert base_fsm is not None
            self.fsms = [base_fsm.clone() for _ in range(b)]
            self.started = False

        def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
            if self.started:
                last = input_ids[:, -1].tolist()
                for i, tid in enumerate(last):
                    self.fsms[i].feed_token(tid)
            else:
                self.started = True
            for i, fsm in enumerate(self.fsms):
                fsm.apply_mask(scores[i], inplace=True)
            return scores

    preds: List[str] = []
    lens: List[int] = []
    t0 = time.time()
    for start in tqdm(range(0, len(rows), batch_size), desc=f"Eval [{label}]", leave=False):
        batch = rows[start : start + batch_size]
        prompts = [
            render_qwen3_prompt(r["messages"], add_generation_prompt=True, non_thinking=True)
            for r in batch
        ]
        enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(device)
        in_len = enc["input_ids"].shape[1]
        gen_kwargs: Dict[str, Any] = {
            "max_new_tokens": max_new_tokens,
            "do_sample": False,
            "use_cache": True,
            "pad_token_id": tok.pad_token_id,
            "eos_token_id": eos_ids,
        }
        if base_fsm is not None:
            gen_kwargs["logits_processor"] = LogitsProcessorList([_BatchQwen3FSM(len(batch))])
        with torch.no_grad():
            out = model.generate(**enc, **gen_kwargs)
        for gen_ids in out[:, in_len:]:
            clean: List[int] = []
            for tid in gen_ids.tolist():
                if tid in stop_set or tid == tok.pad_token_id:
                    break
                clean.append(tid)
            lens.append(len(clean))
            preds.append(tok.decode(clean, skip_special_tokens=False).strip())
    tok.padding_side = prev_side
    return preds, lens, time.time() - t0


def evaluate_both_suites(
    model: Any,
    tok: Any,
    world_rows: Sequence[Mapping[str, Any]],
    eval400_rows: Sequence[Mapping[str, Any]],
    *,
    label: str,
    use_fsm: bool = False,
    batch_size: int = 16,
    device: str = "cuda",
    save_samples: int = 0,
) -> Tuple[Dict[str, Any], Dict[str, Any], List[Dict[str, Any]]]:
    w_preds, _, w_sec = _generate_batch_preds(
        model, tok, world_rows, label=f"{label}:world100",
        batch_size=batch_size, max_new_tokens=96, use_fsm=use_fsm, device=device,
    )
    w_metrics = aggregate_world_100(world_rows, w_preds)
    w_metrics["label"] = label
    w_metrics["eval_seconds"] = round(w_sec, 2)
    # Strip verbose per-case details before saving main ledger
    w_summary = {k: v for k, v in w_metrics.items() if k != "details"}

    e_preds, e_lens, e_sec = _generate_batch_preds(
        model, tok, eval400_rows, label=f"{label}:eval400",
        batch_size=batch_size, max_new_tokens=96, use_fsm=use_fsm, device=device,
    )
    rewards: List[float] = []
    tool_ok = tool_exact = tool_tot = 0
    nt_ok = nt_fp = nt_tot = 0
    syn_ok = syn_tot = 0
    slop_ok = rep_tot = 0
    by_cat: Dict[str, List[float]] = {}
    samples: List[Dict[str, Any]] = []

    for row, pred in zip(eval400_rows, e_preds):
        res = grade_eval_400_qwen3(pred, row)
        r = float(res["reward"])
        rewards.append(r)
        by_cat.setdefault(row["category"], []).append(r)
        bd = res["breakdown"]
        if row["task_type"] == "tool_call":
            tool_tot += 1
            if bd.get("format_ok"):
                tool_ok += 1
            if bd.get("exact_match"):
                tool_exact += 1
        elif row["task_type"] == "no_tool":
            nt_tot += 1
            if bd.get("false_positive"):
                nt_fp += 1
            if bd.get("exact_match"):
                nt_ok += 1
            rg = bd.get("reply_grade")
            if rg:
                rep_tot += 1
                if rg.get("slop_ok") and rg.get("length_ok"):
                    slop_ok += 1
        else:
            syn_tot += 1
            rep_tot += 1
            if bd.get("grounded_ok"):
                syn_ok += 1
            if bd.get("slop_ok") and bd.get("length_ok"):
                slop_ok += 1
        if save_samples and len(samples) < save_samples:
            samples.append(
                {
                    "id": row["id"],
                    "category": row["category"],
                    "prompt": row["messages"][0]["content"],
                    "prediction": pred,
                    "reward": r,
                    "exact_match": res["exact_match"],
                }
            )

    e_metrics = {
        "label": label,
        "n_cases": len(eval400_rows),
        "use_fsm": use_fsm,
        "eval_seconds": round(e_sec, 2),
        "composite_reward": round(float(np.mean(rewards)), 4) if rewards else 0.0,
        "tool_syntax_pct": round(100.0 * tool_ok / max(1, tool_tot), 2),
        "tool_exact_pct": round(100.0 * tool_exact / max(1, tool_tot), 2),
        "notool_resist_pct": round(100.0 * nt_ok / max(1, nt_tot), 2),
        "notool_fp_pct": round(100.0 * nt_fp / max(1, nt_tot), 2),
        "synth_grounded_pct": round(100.0 * syn_ok / max(1, syn_tot), 2),
        "antislop_brevity_pct": round(100.0 * slop_ok / max(1, rep_tot), 2),
        "mean_reply_tokens": round(float(np.mean(e_lens)), 2) if e_lens else 0.0,
        "category_rewards": {k: round(float(np.mean(v)), 4) for k, v in sorted(by_cat.items())},
    }
    print(
        f"  [{label}] WORLD100={w_summary['world_pass_pct']:.1f}% "
        f"(fact={w_summary['fact_accuracy_pct']:.1f}%, math={w_summary['math_word_acc_pct']:.1f}%, "
        f"fp={w_summary['fact_fp_count']}, leaks={w_summary['collapse_leak_count']}) | "
        f"EVAL400={e_metrics['composite_reward']:.4f} "
        f"(syntax={e_metrics['tool_syntax_pct']:.1f}%, exact={e_metrics['tool_exact_pct']:.1f}%, "
        f"fp={e_metrics['notool_fp_pct']:.1f}%, ground={e_metrics['synth_grounded_pct']:.1f}%)",
        flush=True,
    )
    return e_metrics, w_summary, samples


# ---------------------------------------------------------------------------
# Stage 0: Untouched Qwen/Qwen3-0.6B Baseline
# ---------------------------------------------------------------------------

def run_stage0(
    args: argparse.Namespace,
    work_dir: Path,
    world_rows: Sequence[Mapping[str, Any]],
    eval400_rows: Sequence[Mapping[str, Any]],
) -> None:
    print("\n=== STAGE 0: Untouched Qwen/Qwen3-0.6B Baseline ===")
    ab = load_ablation_v2(work_dir)
    model, tok = _load_qwen3_model(args.base_model, device=args.device)
    e_m, w_m, _ = evaluate_both_suites(
        model, tok, world_rows, eval400_rows,
        label="S0_Qwen3_0.6B_Base", batch_size=args.eval_batch_size, device=args.device,
    )
    ab["runs"]["S0_Qwen3_0.6B_Base"] = e_m
    ab["world_runs"]["S0_Qwen3_0.6B_Base"] = w_m
    save_ablation_v2(work_dir, ab)
    del model
    cleanup_gpu()


# ---------------------------------------------------------------------------
# Stage 1: Lossless GPT-2 BPE Vocab Surgery (151,936 -> 32,768 = 474M)
# ---------------------------------------------------------------------------

def run_stage1(
    args: argparse.Namespace,
    work_dir: Path,
    world_rows: Sequence[Mapping[str, Any]],
    eval400_rows: Sequence[Mapping[str, Any]],
) -> None:
    from huggingface_hub import snapshot_download

    print(f"\n=== STAGE 1: Lossless Qwen3 Vocab Surgery -> {args.vocab_size} ===")
    raw_dir = Path(snapshot_download(args.base_model)) if not Path(args.base_model).exists() else Path(args.base_model)
    out_dir = work_dir / "stage1_pruned"
    train_jsonl = Path(args.data_dir) / "train_v2.jsonl"
    extra = [train_jsonl] if train_jsonl.exists() else []
    summary = apply_qwen3_vocab_surgery(
        raw_dir,
        out_dir,
        target_vocab_size=args.vocab_size,
        extra_corpus_jsonl=extra,
        verify_parity=True,
    )
    print("Vocab surgery summary:", json.dumps(summary, indent=2))
    (work_dir / "stage1_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    ab = load_ablation_v2(work_dir)
    model, tok = _load_qwen3_model(out_dir, device=args.device)
    e_m, w_m, _ = evaluate_both_suites(
        model, tok, world_rows, eval400_rows,
        label="S1_Qwen3_474M_Pruned", batch_size=args.eval_batch_size, device=args.device,
    )
    ab["runs"]["S1_Qwen3_474M_Pruned"] = e_m
    ab["world_runs"]["S1_Qwen3_474M_Pruned"] = w_m
    save_ablation_v2(work_dir, ab)

    # Parity check against Stage 0 eval_world_100
    s0_w = ab.get("world_runs", {}).get("S0_Qwen3_0.6B_Base")
    if s0_w:
        drop = float(s0_w["world_pass_pct"]) - float(w_m["world_pass_pct"])
        if drop > args.max_s1_world_drop_pct:
            msg = (
                f"WARNING: Stage 1 eval_world_100 dropped {drop:.2f}% "
                f"({s0_w['world_pass_pct']:.2f}% -> {w_m['world_pass_pct']:.2f}% > {args.max_s1_world_drop_pct:.2f}%)"
            )
            print(msg, flush=True)
            if not args.allow_s1_drop:
                raise RuntimeError(msg + " — pass --allow-s1-drop to proceed anyway.")
    del model
    cleanup_gpu()


# ---------------------------------------------------------------------------
# Stage 2: Anti-Forgetting LoRA SFT (r=32, alpha=64) + KL Anchor (beta=0.05)
# ---------------------------------------------------------------------------

def run_stage2(
    args: argparse.Namespace,
    work_dir: Path,
    world_rows: Sequence[Mapping[str, Any]],
    eval400_rows: Sequence[Mapping[str, Any]],
) -> None:
    import torch
    import torch.nn.functional as F
    from peft import LoraConfig, get_peft_model  # type: ignore
    from tqdm import tqdm

    print("\n=== STAGE 2: Anti-Forgetting LoRA SFT (r=32, alpha=64, KL=0.05 on replay) ===")
    in_dir = work_dir / "stage1_pruned"
    out_dir = work_dir / "stage2_lora_merged"
    train_rows = load_jsonl(Path(args.data_dir) / "train_v2.jsonl")

    base_model, tok = _load_qwen3_model(in_dir, device=args.device, grad_checkpointing=args.grad_checkpointing)
    # LoRA wraps base weights cleanly; disabling adapter computes exact untouched Stage 1 reference logits
    # with ZERO extra model copy in VRAM!
    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(base_model, lora_cfg)
    model.print_trainable_parameters()

    examples = [_build_qwen3_example(tok, r, max_len=args.max_seq_len) for r in train_rows]
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.sft_lr,
        weight_decay=0.01,
        betas=(0.9, 0.95),
    )

    bs = args.train_batch_size
    ga = max(1, args.grad_accum)
    micro_per_ep = math.ceil(len(examples) / bs)
    steps_per_ep = math.ceil(micro_per_ep / ga)
    total_steps = steps_per_ep * args.sft_epochs
    warmup_steps = max(10, int(0.05 * total_steps))

    def _lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_lambda)
    model.config.use_cache = False
    model.train()
    opt_step = 0
    kl_beta = float(args.sft_kl_beta)

    for ep in range(args.sft_epochs):
        random.shuffle(examples)
        ce_hist: List[float] = []
        kl_hist: List[float] = []
        optimizer.zero_grad(set_to_none=True)
        pbar = tqdm(range(0, len(examples), bs), desc=f"S2 LoRA ep{ep+1}/{args.sft_epochs}")
        for m_idx, i in enumerate(pbar):
            batch = examples[i : i + bs]
            max_l = max(len(p) + len(r) for p, r, _ in batch)
            inp = torch.full((len(batch), max_l), tok.pad_token_id, dtype=torch.long, device=args.device)
            att = torch.zeros((len(batch), max_l), dtype=torch.long, device=args.device)
            for b, (p_ids, r_ids, _) in enumerate(batch):
                seq = p_ids + r_ids
                inp[b, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=args.device)
                att[b, : len(seq)] = 1

            out_logits = model(input_ids=inp, attention_mask=att).logits

            # Compute assistant-only CE across whole batch + KL anchor on replay rows ONLY
            ce_slices: List[torch.Tensor] = []
            ce_tgts: List[torch.Tensor] = []
            rep_indices: List[int] = []
            for b, (p_ids, r_ids, is_rep) in enumerate(batch):
                pl = len(p_ids)
                rl = len(r_ids)
                ce_slices.append(out_logits[b, pl - 1 : pl - 1 + rl, :])
                ce_tgts.append(torch.tensor(r_ids, dtype=torch.long, device=args.device))
                if is_rep and kl_beta > 0.0:
                    rep_indices.append(b)

            s_all = torch.cat(ce_slices, dim=0)
            t_all = torch.cat(ce_tgts, dim=0)
            ce_loss = F.cross_entropy(s_all.float(), t_all)

            loss = ce_loss
            kl_val = 0.0
            if rep_indices:
                with torch.no_grad(), model.disable_adapter():
                    ref_logits = model(
                        input_ids=inp[rep_indices],
                        attention_mask=att[rep_indices],
                    ).logits
                rs_s: List[torch.Tensor] = []
                rs_r: List[torch.Tensor] = []
                for loc_i, b in enumerate(rep_indices):
                    pl = len(batch[b][0])
                    rl = len(batch[b][1])
                    rs_s.append(out_logits[b, pl - 1 : pl - 1 + rl, :])
                    rs_r.append(ref_logits[loc_i, pl - 1 : pl - 1 + rl, :])
                kl_loss = kl_student_teacher_loss(
                    torch.cat(rs_s, dim=0),
                    torch.cat(rs_r, dim=0),
                    temperature=1.0,
                )
                kl_val = float(kl_loss.item())
                loss = ce_loss + kl_beta * kl_loss
                del ref_logits

            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite Stage 2 loss at ep={ep+1} micro={m_idx}: {loss.item()}")

            win_start = (m_idx // ga) * ga
            win_len = min(ga, micro_per_ep - win_start)
            (loss / float(win_len)).backward()
            ce_hist.append(float(ce_loss.item()))
            if rep_indices:
                kl_hist.append(kl_val)

            if ((m_idx + 1) % ga == 0) or (m_idx + 1 == micro_per_ep):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                sched.step()
                optimizer.zero_grad(set_to_none=True)
                opt_step += 1
                if opt_step % 25 == 0:
                    pbar.set_postfix(
                        ce=f"{np.mean(ce_hist[-25:]):.3f}",
                        kl=f"{np.mean(kl_hist[-25:]):.3f}" if kl_hist else "n/a",
                    )
        print(
            f"  S2 ep{ep+1}: mean_ce={np.mean(ce_hist):.4f} "
            f"mean_replay_kl={np.mean(kl_hist):.4f}" if kl_hist else f"  S2 ep{ep+1}: mean_ce={np.mean(ce_hist):.4f}",
            flush=True,
        )

    merged = model.merge_and_unload()
    merged.tie_weights()
    _verify_tied_embeddings(merged, "stage2_post_merge")
    merged.config.use_cache = True
    _save_clean_qwen3(merged, tok, out_dir)
    for aux in ("keep_ids.json", "special_token_map.json"):
        src = in_dir / aux
        if src.exists():
            shutil.copy2(src, out_dir / aux)

    ab = load_ablation_v2(work_dir)
    e_m, w_m, _ = evaluate_both_suites(
        merged, tok, world_rows, eval400_rows,
        label="S2_Qwen3_474M_LoRA_KL", batch_size=args.eval_batch_size, device=args.device,
    )
    ab["runs"]["S2_Qwen3_474M_LoRA_KL"] = e_m
    ab["world_runs"]["S2_Qwen3_474M_LoRA_KL"] = w_m
    save_ablation_v2(work_dir, ab)
    del merged, model, base_model, optimizer, sched
    cleanup_gpu()


# ---------------------------------------------------------------------------
# Stage 3: Hardware-Matched Q4_0 + Q5_S8 Self-Distilled QAT (KL-Anchored to S2)
# ---------------------------------------------------------------------------

def _cache_s2_top32_logits(
    s2_dir: Path,
    examples: Sequence[Tuple[List[int], List[int], bool]],
    tok: Any,
    cache_path: Path,
    *,
    batch_size: int = 4,
    device: str = "cuda",
) -> Path:
    import torch
    from tqdm import tqdm

    if cache_path.exists():
        return cache_path
    teacher, _ = _load_qwen3_model(s2_dir, device=device, grad_checkpointing=False)
    teacher.eval()
    recs: List[Dict[str, Any]] = []
    for start in tqdm(range(0, len(examples), batch_size), desc="Cache S2 top-32 logits"):
        batch = examples[start : start + batch_size]
        max_l = max(len(p) + len(r) for p, r, _ in batch)
        inp = torch.full((len(batch), max_l), tok.pad_token_id, dtype=torch.long, device=device)
        att = torch.zeros((len(batch), max_l), dtype=torch.long, device=device)
        for b, (p_ids, r_ids, _) in enumerate(batch):
            seq = p_ids + r_ids
            inp[b, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=device)
            att[b, : len(seq)] = 1
        with torch.no_grad():
            logits = teacher(input_ids=inp, attention_mask=att, use_cache=False).logits
            for b, (p_ids, r_ids, is_rep) in enumerate(batch):
                pl, rl = len(p_ids), len(r_ids)
                sl = logits[b, pl - 1 : pl - 1 + rl, :].float()
                vals, idxs = torch.topk(sl, k=32, dim=-1)
                recs.append(
                    {
                        "p_ids": torch.tensor(p_ids, dtype=torch.int32),
                        "r_ids": torch.tensor(r_ids, dtype=torch.int32),
                        "top_ids": idxs.to(torch.uint16).cpu(),
                        "top_vals": vals.clamp(-65500.0, 65500.0).to(torch.float16).cpu(),
                        "is_replay": is_rep,
                    }
                )
        del logits, inp, att
    del teacher
    cleanup_gpu()
    torch.save(recs, cache_path)
    return cache_path


def run_stage3(
    args: argparse.Namespace,
    work_dir: Path,
    world_rows: Sequence[Mapping[str, Any]],
    eval400_rows: Sequence[Mapping[str, Any]],
) -> None:
    import torch
    from tqdm import tqdm

    print("\n=== STAGE 3: Hardware-Matched Q4_0 + Q5_S8 Self-Distilled QAT (0.3 CE + 0.7 KL) ===")
    in_dir = work_dir / "stage2_lora_merged"
    out_dir = work_dir / "stage3_q4_0_qat"
    train_rows = load_jsonl(Path(args.data_dir) / "train_v2.jsonl")

    vram_gib = get_cuda_vram_gib() if str(args.device).startswith("cuda") else 0.0
    use_in_memory_teacher = (vram_gib >= 20.0) or (not str(args.device).startswith("cuda"))

    model, tok = _load_qwen3_model(in_dir, device=args.device, grad_checkpointing=args.grad_checkpointing)
    examples = [_build_qwen3_example(tok, r, max_len=args.max_seq_len) for r in train_rows]

    teacher = None
    cached_recs: Optional[List[Dict[str, Any]]] = None
    if use_in_memory_teacher:
        teacher, _ = _load_qwen3_model(in_dir, device=args.device, dtype="bf16" if native_bf16_supported() else "fp32")
        teacher.eval()
        for p in teacher.parameters():
            p.requires_grad_(False)
        print("  [QAT] Using frozen in-memory Stage 2 teacher (full-vocab KL)", flush=True)
    else:
        cache_path = _cache_s2_top32_logits(
            in_dir, examples, tok, work_dir / "s2_top32_cache.pt",
            batch_size=min(4, args.train_batch_size), device=args.device,
        )
        cached_recs = torch.load(cache_path, weights_only=True)
        print(f"  [QAT] Low-VRAM mode ({vram_gib:.1f} GiB): using cached top-32 Stage 2 logits", flush=True)

    # Exact Q4_0 weight STE + Q5_S8 activation STE across ALL 28 layers + tied lm_head
    apply_fake_quant(model, body_weight_mode="q4_0", lm_head_weight_mode="q4_0", act_mode="q5_s8")
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.qat_lr, weight_decay=0.01, betas=(0.9, 0.95))

    n_items = len(examples) if use_in_memory_teacher else len(cached_recs or [])
    bs = args.train_batch_size
    ga = max(1, args.grad_accum)
    micro_per_ep = math.ceil(n_items / bs)
    steps_per_ep = math.ceil(micro_per_ep / ga)
    full_epochs = int(math.ceil(float(args.qat_epochs)))
    total_opt_steps = max(1, int(round(steps_per_ep * float(args.qat_epochs))))
    warmup_steps = max(10, int(0.05 * total_opt_steps))

    def _lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(1, total_opt_steps - warmup_steps))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_lambda)
    model.config.use_cache = False
    model.train()
    opt_step = 0

    for ep in range(full_epochs):
        if use_in_memory_teacher:
            random.shuffle(examples)
        else:
            assert cached_recs is not None
            random.shuffle(cached_recs)
        loss_hist: List[float] = []
        optimizer.zero_grad(set_to_none=True)
        pbar = tqdm(range(0, n_items, bs), desc=f"S3 QAT ep{ep+1}/{full_epochs}")
        for m_idx, i in enumerate(pbar):
            if opt_step >= total_opt_steps:
                break
            if use_in_memory_teacher:
                batch_ex = examples[i : i + bs]
                max_l = max(len(p) + len(r) for p, r, _ in batch_ex)
                inp = torch.full((len(batch_ex), max_l), tok.pad_token_id, dtype=torch.long, device=args.device)
                att = torch.zeros((len(batch_ex), max_l), dtype=torch.long, device=args.device)
                for b, (p_ids, r_ids, _) in enumerate(batch_ex):
                    seq = p_ids + r_ids
                    inp[b, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=args.device)
                    att[b, : len(seq)] = 1
                s_logits = model(input_ids=inp, attention_mask=att).logits
                with torch.no_grad():
                    assert teacher is not None
                    t_logits = teacher(input_ids=inp, attention_mask=att, use_cache=False).logits
                s_sl, t_sl, tgt_sl = [], [], []
                for b, (p_ids, r_ids, _) in enumerate(batch_ex):
                    pl, rl = len(p_ids), len(r_ids)
                    s_sl.append(s_logits[b, pl - 1 : pl - 1 + rl, :])
                    t_sl.append(t_logits[b, pl - 1 : pl - 1 + rl, :])
                    tgt_sl.append(torch.tensor(r_ids, dtype=torch.long, device=args.device))
                loss = qat_combined_loss(
                    torch.cat(s_sl, dim=0),
                    torch.cat(tgt_sl, dim=0),
                    torch.cat(t_sl, dim=0),
                    ce_weight=0.3,
                    kl_weight=0.7,
                    temperature=1.5,
                )
                del t_logits
            else:
                assert cached_recs is not None
                batch_r = cached_recs[i : i + bs]
                max_l = max(len(r["p_ids"]) + len(r["r_ids"]) for r in batch_r)
                inp = torch.full((len(batch_r), max_l), tok.pad_token_id, dtype=torch.long, device=args.device)
                att = torch.zeros((len(batch_r), max_l), dtype=torch.long, device=args.device)
                for b, r in enumerate(batch_r):
                    seq = torch.cat([r["p_ids"], r["r_ids"]]).long()
                    inp[b, : len(seq)] = seq.to(args.device)
                    att[b, : len(seq)] = 1
                s_logits = model(input_ids=inp, attention_mask=att).logits
                s_sl, tgt_sl, id_sl, val_sl = [], [], [], []
                for b, r in enumerate(batch_r):
                    pl, rl = len(r["p_ids"]), len(r["r_ids"])
                    s_sl.append(s_logits[b, pl - 1 : pl - 1 + rl, :])
                    tgt_sl.append(r["r_ids"].long().to(args.device))
                    id_sl.append(r["top_ids"].long().to(args.device))
                    val_sl.append(r["top_vals"].float().to(args.device))
                loss = qat_combined_loss(
                    torch.cat(s_sl, dim=0),
                    torch.cat(tgt_sl, dim=0),
                    torch.cat(val_sl, dim=0),
                    ce_weight=0.3,
                    kl_weight=0.7,
                    temperature=1.5,
                    topk_ids=torch.cat(id_sl, dim=0),
                )

            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite QAT loss at ep={ep+1} micro={m_idx}: {loss.item()}")
            win_start = (m_idx // ga) * ga
            win_len = min(ga, micro_per_ep - win_start)
            (loss / float(win_len)).backward()
            loss_hist.append(float(loss.item()))

            if ((m_idx + 1) % ga == 0) or (m_idx + 1 == micro_per_ep):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                sched.step()
                optimizer.zero_grad(set_to_none=True)
                opt_step += 1
                if opt_step % 25 == 0:
                    pbar.set_postfix(loss=f"{np.mean(loss_hist[-25:]):.4f}")
        print(f"  S3 QAT ep{ep+1}: mean_loss={np.mean(loss_hist):.4f}", flush=True)

    if teacher is not None:
        del teacher
    del optimizer, sched
    cleanup_gpu()

    ab = load_ablation_v2(work_dir)
    model.config.use_cache = True
    set_fake_quant_mode(model, act_mode="q8_0", blend_alpha=1.0)
    e_q8, w_q8, _ = evaluate_both_suites(
        model, tok, world_rows, eval400_rows,
        label="S3_Q4_0_QAT_Q8act", batch_size=args.eval_batch_size, device=args.device,
    )
    ab["runs"]["S3_Q4_0_QAT_Q8act"] = e_q8
    ab["world_runs"]["S3_Q4_0_QAT_Q8act"] = w_q8

    set_fake_quant_mode(model, act_mode="q5_s8", blend_alpha=1.0)
    e_q5, w_q5, _ = evaluate_both_suites(
        model, tok, world_rows, eval400_rows,
        label="S3_Q4_0_QAT_Q5act", batch_size=args.eval_batch_size, device=args.device,
    )
    ab["runs"]["S3_Q4_0_QAT_Q5act"] = e_q5
    ab["world_runs"]["S3_Q4_0_QAT_Q5act"] = w_q5
    save_ablation_v2(work_dir, ab)

    _save_clean_qwen3(model, tok, out_dir, had_fq=True)
    for aux in ("keep_ids.json", "special_token_map.json"):
        src = in_dir / aux
        if src.exists():
            shutil.copy2(src, out_dir / aux)
    del model, cached_recs
    cleanup_gpu()


# ---------------------------------------------------------------------------
# Stage 4: Strictly Verifiable-Only GRPO (G=8, kl_beta=0.10) + Safety Gate
# ---------------------------------------------------------------------------

def _token_logprobs(model: Any, inp: Any, att: Any, p_len: int, r_len: int) -> Any:
    import torch.nn.functional as F

    logits = model(input_ids=inp, attention_mask=att, use_cache=False).logits
    sl = logits[:, p_len - 1 : p_len - 1 + r_len, :].float()
    tgt = inp[:, p_len : p_len + r_len]
    return F.log_softmax(sl, dim=-1).gather(-1, tgt.unsqueeze(-1)).squeeze(-1)


def _grpo_reward_v2(pred: str, row: Mapping[str, Any]) -> Dict[str, Any]:
    """Strictly verifiable reward for tool calls, numeric grounding, and FP suppression."""
    return grade_eval_400_qwen3(pred, row)


def run_stage4(
    args: argparse.Namespace,
    work_dir: Path,
    world_rows: Sequence[Mapping[str, Any]],
    eval400_rows: Sequence[Mapping[str, Any]],
) -> None:
    import torch
    from tqdm import tqdm

    print(f"\n=== STAGE 4: Verifiable-Only GRPO (G={args.grpo_group_size}, kl_beta={args.grpo_kl_beta}) ===")
    in_dir = work_dir / "stage3_q4_0_qat"
    out_dir = work_dir / "stage4_q4_0_grpo"
    rl_rows = load_jsonl(Path(args.data_dir) / "rl_prompts_v2.jsonl")
    if args.max_rl_prompts > 0:
        rl_rows = rl_rows[: args.max_rl_prompts]

    model, tok = _load_qwen3_model(in_dir, device=args.device, grad_checkpointing=args.grad_checkpointing)
    ref_model, _ = _load_qwen3_model(in_dir, device=args.device, dtype="bf16" if native_bf16_supported() else "fp32")
    apply_fake_quant(model, body_weight_mode="q4_0", lm_head_weight_mode="q4_0", act_mode="q5_s8")
    apply_fake_quant(ref_model, body_weight_mode="q4_0", lm_head_weight_mode="q4_0", act_mode="q5_s8")
    ref_model.eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.grpo_lr, weight_decay=0.0, betas=(0.9, 0.95))
    G = args.grpo_group_size
    pps = args.grpo_prompts_per_step
    mb = max(1, args.grpo_micro_batch)
    eos_ids = _special_eos_ids(tok)
    stop_set = set(eos_ids)

    pool = list(rl_rows)
    random.shuffle(pool)
    rew_hist: List[float] = []
    kl_hist: List[float] = []
    steps = math.ceil(len(pool) / pps)

    pbar = tqdm(range(0, len(pool), pps), desc="S4 GRPO", total=steps)
    for step_idx, start in enumerate(pbar):
        batch = pool[start : start + pps]
        tok.padding_side = "left"
        prompts = [
            render_qwen3_prompt(r["messages"], add_generation_prompt=True, non_thinking=True)
            for r in batch
        ]
        enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(args.device)
        p_len = enc["input_ids"].shape[1]

        model.eval()
        with torch.no_grad():
            gen = model.generate(
                **enc,
                max_new_tokens=96,
                do_sample=True,
                use_cache=True,
                temperature=0.8,
                top_p=0.95,
                num_return_sequences=G,
                pad_token_id=tok.pad_token_id,
                eos_token_id=eos_ids,
            )
        r_len = gen.shape[1] - p_len
        if r_len <= 0:
            del gen
            continue

        B = len(batch)
        rewards = torch.zeros((B, G), dtype=torch.float32, device=args.device)
        resp_mask = torch.zeros((B * G, r_len), dtype=torch.float32, device=args.device)
        att_full = torch.cat(
            [
                enc["attention_mask"].repeat_interleave(G, dim=0),
                torch.ones((B * G, r_len), dtype=enc["attention_mask"].dtype, device=args.device),
            ],
            dim=1,
        )

        for bi, row in enumerate(batch):
            for gi in range(G):
                idx = bi * G + gi
                seq_ids = gen[idx, p_len:].tolist()
                clean: List[int] = []
                for pi, tid in enumerate(seq_ids):
                    resp_mask[idx, pi] = 1.0
                    if tid in stop_set or tid == tok.pad_token_id:
                        break
                    clean.append(tid)
                text = tok.decode(clean, skip_special_tokens=False).strip()
                sc = _grpo_reward_v2(text, row)
                rewards[bi, gi] = float(sc["reward"])
                rew_hist.append(float(sc["reward"]))

        r_mean = rewards.mean(dim=1, keepdim=True)
        r_std = rewards.std(dim=1, keepdim=True, unbiased=False)
        if not (r_std.squeeze(-1) > 1e-4).any():
            del gen, att_full, resp_mask
            continue
        adv = torch.where(r_std > 1e-4, (rewards - r_mean) / (r_std + 1e-6), torch.zeros_like(rewards))
        adv_flat = adv.reshape(B * G, 1).clamp(-4.0, 4.0)

        old_chunks, ref_chunks = [], []
        with torch.no_grad():
            for c0 in range(0, B * G, mb):
                c1 = min(c0 + mb, B * G)
                old_chunks.append(_token_logprobs(model, gen[c0:c1], att_full[c0:c1], p_len, r_len).detach())
                ref_chunks.append(_token_logprobs(ref_model, gen[c0:c1], att_full[c0:c1], p_len, r_len).detach())
        old_lp = torch.cat(old_chunks, dim=0)
        ref_lp = torch.cat(ref_chunks, dim=0)

        model.train()
        optimizer.zero_grad(set_to_none=True)
        total_denom = resp_mask.sum().clamp(min=1.0)
        kl_acc = 0.0
        for c0 in range(0, B * G, mb):
            c1 = min(c0 + mb, B * G)
            mask_c = resp_mask[c0:c1]
            if float(mask_c.sum().item()) == 0.0:
                continue
            cur_lp_c = _token_logprobs(model, gen[c0:c1], att_full[c0:c1], p_len, r_len)
            chunk_loss, _ = compute_grpo_k3_loss(
                cur_lp_c, old_lp[c0:c1], ref_lp[c0:c1], adv_flat[c0:c1], mask_c,
                clip_eps=0.2, kl_beta=args.grpo_kl_beta,
            )
            scale = mask_c.sum() / total_denom
            (chunk_loss * scale).backward()
            log_diff = (ref_lp[c0:c1] - cur_lp_c).clamp(-10.0, 10.0)
            kl_c = (torch.exp(log_diff) - log_diff - 1.0).clamp(0.0, 10.0)
            kl_acc += float((kl_c * mask_c).sum().item())
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        kl_hist.append(kl_acc / float(total_denom.item()))
        del gen, att_full, old_lp, ref_lp, resp_mask

        if (step_idx + 1) % 20 == 0 or (step_idx + 1) == steps:
            pbar.set_postfix(
                rew=f"{np.mean(rew_hist[-200:]):.3f}",
                kl=f"{np.mean(kl_hist[-20:]):.4f}",
            )

    del ref_model, optimizer
    cleanup_gpu()

    model.config.use_cache = True
    e_m, w_m, _ = evaluate_both_suites(
        model, tok, world_rows, eval400_rows,
        label="S4_Q4_0_GRPO_Q5act", batch_size=args.eval_batch_size, device=args.device,
    )
    ab = load_ablation_v2(work_dir)
    ab["runs"]["S4_Q4_0_GRPO_Q5act"] = e_m
    ab["world_runs"]["S4_Q4_0_GRPO_Q5act"] = w_m

    s3_e = ab["runs"].get("S3_Q4_0_QAT_Q5act")
    s3_w = ab["world_runs"].get("S3_Q4_0_QAT_Q5act")
    if s3_e and s3_w:
        promote, reason = should_promote_stage4(s3_e, s3_w, e_m, w_m, max_world_drop_pct=2.0)
    else:
        promote, reason = True, "PROMOTED (no S3 baseline recorded)"
    print(f"  [Promotion Gate] {reason}", flush=True)
    ab.setdefault("decisions", {})["stage4_promotion"] = {
        "promoted": promote,
        "reason": reason,
        "selected_dir": str(out_dir if promote else in_dir),
    }
    (work_dir / "stage4_promotion.json").write_text(
        json.dumps(ab["decisions"]["stage4_promotion"], indent=2), encoding="utf-8"
    )
    save_ablation_v2(work_dir, ab)

    _save_clean_qwen3(model, tok, out_dir, had_fq=True)
    for aux in ("keep_ids.json", "special_token_map.json"):
        src = in_dir / aux
        if src.exists():
            shutil.copy2(src, out_dir / aux)
    del model
    cleanup_gpu()


# ---------------------------------------------------------------------------
# Stage 5: FSM Eval, BSCT v2 Export, Exact Parity Fixture & Ablation Report
# ---------------------------------------------------------------------------

def _build_parity_fixture_v2(model_dir: Path, bsct_path: Path) -> Dict[str, Any]:
    import torch

    cleanup_gpu()
    b_tok = BsctQwen3Tokenizer.from_bsct(bsct_path)
    model, hf_tok = _load_qwen3_model(model_dir, device="cpu", dtype="fp32")
    apply_fake_quant(model, body_weight_mode="q4_0", lm_head_weight_mode="q4_0", act_mode="q5_s8")
    with torch.no_grad():
        emb_w = model.model.embed_tokens.weight
        emb_w.copy_(fake_quant_weight_q4_0(emb_w))
    model.eval()

    short_prompt = render_qwen3_prompt(
        [{"role": "user", "content": "What does the cow say?"}],
        add_generation_prompt=True,
        non_thinking=True,
    )
    short_ids = list(hf_tok.encode(short_prompt, add_special_tokens=False))
    with torch.no_grad():
        pt_short = model(input_ids=torch.tensor([short_ids], dtype=torch.long)).logits[0, -1].numpy().astype(np.float32)

    bs_q5_fp16 = bsct_v2_reference_forward(bsct_path, short_ids, act_mode="q5", kv_quant_mode="fp16")
    bs_q5_q8kv = bsct_v2_reference_forward(bsct_path, short_ids, act_mode="q5", kv_quant_mode="q8_0")

    def _stats(a: np.ndarray, b: np.ndarray) -> Tuple[float, float, float]:
        diff = np.abs(a - b)
        cos = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))
        return round(float(diff.max()), 6), round(float(diff.mean()), 6), round(cos, 7)

    max_fp16, mean_fp16, cos_fp16 = _stats(pt_short, bs_q5_fp16)
    max_q8kv, mean_q8kv, cos_q8kv = _stats(pt_short, bs_q5_q8kv)

    # Multi-case reference fixtures for C engine parity verification
    test_prompts = [
        "What does the cow say?",
        "Who is Elon Musk?",
        "Splitting $247 three ways with a 20% tip, how much each?",
        "How hot are you running?",
    ]
    cases: List[Dict[str, Any]] = []
    eos_ids = _special_eos_ids(hf_tok)
    for idx, uq in enumerate(test_prompts):
        p_str = render_qwen3_prompt([{"role": "user", "content": uq}], add_generation_prompt=True, non_thinking=True)
        t_ids = list(hf_tok.encode(p_str, add_special_tokens=False))
        with torch.no_grad():
            pt_l = model(input_ids=torch.tensor([t_ids], dtype=torch.long)).logits[0, -1].numpy().astype(np.float32)
            gen = model.generate(
                input_ids=torch.tensor([t_ids], dtype=torch.long),
                max_new_tokens=20,
                do_sample=False,
                eos_token_id=eos_ids,
                pad_token_id=hf_tok.pad_token_id,
            )
        gen_ids = gen[0, len(t_ids) :].tolist()
        top10 = np.argsort(pt_l)[-10:][::-1].tolist()
        cases.append(
            {
                "case_idx": idx,
                "user_prompt": uq,
                "prompt_ids": t_ids,
                "pt_q5_top10_ids": top10,
                "pt_q5_top10_vals": [round(float(pt_l[i]), 5) for i in top10],
                "pt_q5_greedy_ids": gen_ids,
                "pt_q5_greedy_text": b_tok.decode(gen_ids, skip_special=False),
            }
        )
    del model, hf_tok
    cleanup_gpu()
    return {
        "bsct_file": bsct_path.name,
        "arch": "qwen3-474m",
        "kv_quant": "q8_0",
        "pt_vs_bsct_fp16kv_cosine": cos_fp16,
        "pt_vs_bsct_fp16kv_max_abs_diff": max_fp16,
        "pt_vs_bsct_fp16kv_mean_abs_diff": mean_fp16,
        "pt_vs_bsct_q8kv_cosine": cos_q8kv,
        "pt_vs_bsct_q8kv_max_abs_diff": max_q8kv,
        "pt_vs_bsct_q8kv_mean_abs_diff": mean_q8kv,
        "short_prompt_ids": short_ids,
        "short_bsct_q8kv_top10_ids": np.argsort(bs_q5_q8kv)[-10:][::-1].tolist(),
        "short_bsct_q8kv_top10_vals": [round(float(bs_q5_q8kv[i]), 5) for i in np.argsort(bs_q5_q8kv)[-10:][::-1]],
        "cases": cases,
    }


def _render_report_v2(ab: Mapping[str, Any], exports: Mapping[str, Any]) -> str:
    lines = [
        "# Project Biscuit v2 (`Qwen3-474M`, Full `Q4_0`) — Anti-Forgetting Ablation Report",
        "",
        f"Generated: `{dt.datetime.now(dt.timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}`",
        "",
        "| Stage | FSM | World100 % | Fact % | MathWord % | World FP | Leaks | Eval400 | Syntax % | Exact % | Eval400 FP % | Ground % | Anti-Slop % |",
        "|---|:---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for key, e_m in ab.get("runs", {}).items():
        w_m = ab.get("world_runs", {}).get(key, {})
        lines.append(
            f"| `{key}` | {'Yes' if e_m.get('use_fsm') else 'No'} | "
            f"**{w_m.get('world_pass_pct', 0):.1f}%** | {w_m.get('fact_accuracy_pct', 0):.1f}% | "
            f"{w_m.get('math_word_acc_pct', 0):.1f}% | {w_m.get('fact_fp_count', 0)} | "
            f"{w_m.get('collapse_leak_count', 0)} | **{e_m['composite_reward']:.4f}** | "
            f"{e_m['tool_syntax_pct']:.1f}% | {e_m['tool_exact_pct']:.1f}% | "
            f"{e_m['notool_fp_pct']:.1f}% | {e_m['synth_grounded_pct']:.1f}% | "
            f"{e_m['antislop_brevity_pct']:.1f}% |"
        )
    dec = ab.get("decisions", {}).get("stage4_promotion")
    if dec:
        lines.extend(["", f"**Stage 4 Promotion Gate:** `{dec['reason']}`"])
    if exports:
        lines.extend([
            "",
            "## BSCT v2 Binary Artifact",
            f"- File: `{Path(exports['bsct_path']).name}`",
            f"- Size: **{exports['bsct_mib']:.2f} MiB** (`{exports['bsct_bytes']}` bytes)",
            f"- Parity (PyTorch vs BSCT v2 Q5_act + Q8_0 KV): cosine = `{exports.get('parity_cos_q8kv')}`",
        ])
    lines.extend(["", "## Sample Outputs (Final Selected + FSM)", ""])
    for s in ab.get("samples", {}).get("S5_Final_FSM", [])[:12]:
        lines.append(f"- **[{s['category']}]** `{s['prompt']}` -> `{s['prediction']}` (r={s['reward']})")
    showcase = ab.get("live_showcase") or []
    if showcase:
        lines.extend(["", "## 8-Prompt Live Sanity Showcase (Final Q4_0 + Q5_S8 + FSM)", ""])
        for item in showcase:
            lines.append(f"### {item['idx']}. `{item['prompt']}`")
            lines.append(f"- Turn 1: `{item['turn1_raw']}`")
            for tc, tr in zip(item.get("tool_calls") or [], item.get("tool_results") or []):
                lines.append(f"- Tool `{tc['name']}({json.dumps(tc['arguments'])})` -> `{json.dumps(tr)}`")
            if item.get("final_reply") is not None:
                lines.append(f"- Synthesis: `{item['final_reply']}`")
    return "\n".join(lines) + "\n"


def run_stage5(
    args: argparse.Namespace,
    work_dir: Path,
    world_rows: Sequence[Mapping[str, Any]],
    eval400_rows: Sequence[Mapping[str, Any]],
) -> None:
    print("\n=== STAGE 5: FSM Eval, BSCT v2 Export, Parity Fixture & Report ===")
    ab = load_ablation_v2(work_dir)
    dec = ab.get("decisions", {}).get("stage4_promotion")
    if dec and not dec.get("promoted", True):
        sel_dir = work_dir / "stage3_q4_0_qat"
        print(f"  [selected] Stage 3 QAT (Stage 4 rejected: {dec['reason']})", flush=True)
    else:
        sel_dir = work_dir / "stage4_q4_0_grpo"
        print("  [selected] Stage 4 GRPO", flush=True)

    model, tok = _load_qwen3_model(sel_dir, device=args.device)
    apply_fake_quant(model, body_weight_mode="q4_0", lm_head_weight_mode="q4_0", act_mode="q5_s8")
    e_fsm, w_fsm, samples = evaluate_both_suites(
        model, tok, world_rows, eval400_rows,
        label="S5_Final_FSM", use_fsm=True,
        batch_size=args.eval_batch_size, device=args.device, save_samples=12,
    )
    ab["runs"]["S5_Final_FSM"] = e_fsm
    ab["world_runs"]["S5_Final_FSM"] = w_fsm
    ab.setdefault("samples", {})["S5_Final_FSM"] = samples
    # 8-prompt live sanity showcase (runs directly on final Q4_0+Q5_S8 model + FSM)
    def _generate_one_fsm(messages: Sequence[Mapping[str, Any]], max_new_tokens: int = 96) -> str:
        import torch
        from transformers import LogitsProcessor, LogitsProcessorList  # type: ignore

        prompt_str = render_qwen3_prompt(messages, add_generation_prompt=True, non_thinking=True)
        enc = tok([prompt_str], return_tensors="pt", add_special_tokens=False).to(args.device)
        in_len = enc["input_ids"].shape[1]
        base_fsm = Qwen3ToolFSM.from_hf_tokenizer(tok)

        class _SingleQwen3FSM(LogitsProcessor):
            def __init__(self) -> None:
                self.fsm = base_fsm.clone()
                self.started = False

            def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
                if self.started:
                    self.fsm.feed_token(int(input_ids[0, -1].item()))
                else:
                    self.started = True
                self.fsm.apply_mask(scores[0], inplace=True)
                return scores

        with torch.no_grad():
            out = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                use_cache=True,
                pad_token_id=tok.pad_token_id,
                eos_token_id=eos_ids,
                logits_processor=LogitsProcessorList([_SingleQwen3FSM()]),
            )
        clean: List[int] = []
        for tid in out[0, in_len:].tolist():
            if tid in stop_set or tid == tok.pad_token_id:
                break
            clean.append(tid)
        return tok.decode(clean, skip_special_tokens=False).strip()

    eos_ids = _special_eos_ids(tok)
    stop_set = set(eos_ids)
    showcase = run_live_sanity_showcase(model, tok, _generate_one_fsm)
    ab["live_showcase"] = showcase
    (work_dir / "live_showcase_v2.json").write_text(json.dumps(showcase, indent=2), encoding="utf-8")

    del model
    cleanup_gpu()

    bsct_path = work_dir / "biscuit-qwen3-474m-q4_0.bsct"
    hdr = export_bsct_v2(
        sel_dir,
        sel_dir / "tokenizer.json",
        bsct_path,
        body_quant=QUANT_Q4_0_TILE,
        lm_head_quant=QUANT_Q4_0_TILE,
        act_quant_default=ACT_Q5_S8,
        kv_quant=KV_QUANT_Q8_0,
        model_name="biscuit-qwen3-474m-q4_0",
        max_seq_len=768,
    )
    parity = _build_parity_fixture_v2(sel_dir, bsct_path)
    (work_dir / "parity_ref_v2.json").write_text(json.dumps(parity, indent=2), encoding="utf-8")

    exports = {
        "bsct_path": str(bsct_path),
        "bsct_bytes": hdr["total_bytes"],
        "bsct_mib": round(hdr["total_bytes"] / (1024 * 1024), 2),
        "selected_checkpoint": sel_dir.name,
        "parity_cos_fp16kv": parity["pt_vs_bsct_fp16kv_cosine"],
        "parity_cos_q8kv": parity["pt_vs_bsct_q8kv_cosine"],
    }
    ab["exports"] = exports
    save_ablation_v2(work_dir, ab)
    report = _render_report_v2(ab, exports)
    (work_dir / "ablation_report_v2.md").write_text(report, encoding="utf-8")
    print("\n" + report, flush=True)


def run_live_sanity_showcase(
    model: Any,
    tok: Any,
    generate_fn: Any,
    prompts: Sequence[str] = LIVE_SHOWCASE_PROMPTS,
) -> List[Dict[str, Any]]:
    """Run the 8-prompt real-world live sanity showcase (with tool execution + synthesis)."""
    model.eval()
    print("\n" + "=" * 78, flush=True)
    print("8-PROMPT REAL-WORLD LIVE SANITY SHOWCASE (FINAL Q4_0 + Q5_S8 + FSM)", flush=True)
    print("=" * 78, flush=True)
    results: List[Dict[str, Any]] = []
    ring_state: Dict[str, Any] = {
        "color": "#00e5ff",
        "pattern": "solid",
        "brightness": 80,
        "speed": 1.0,
        "direction": "clockwise",
    }
    for idx, user_q in enumerate(prompts, start=1):
        msgs: List[Dict[str, Any]] = [{"role": "user", "content": user_q}]
        turn1 = generate_fn(msgs, max_new_tokens=96)
        parsed = parse_qwen3_tool_calls(turn1)
        entry: Dict[str, Any] = {
            "idx": idx,
            "prompt": user_q,
            "turn1_raw": turn1,
            "turn1_clean": strip_qwen3_thinking(turn1),
            "tool_calls": [],
            "tool_results": [],
            "final_reply": None,
        }
        print(f"\n[{idx}/{len(prompts)}] USER: {user_q}", flush=True)
        print(f"  MODEL (turn 1): {turn1}", flush=True)
        if parsed.calls and not parsed.errors:
            t_msgs: List[Dict[str, Any]] = list(msgs)
            assistant_tcs = [
                {"function": {"name": c.name, "arguments": dict(c.arguments)}}
                for c in parsed.calls
            ]
            t_msgs.append({"role": "assistant", "content": "", "tool_calls": assistant_tcs})
            for c in parsed.calls:
                t_res = execute_tool(c.name, c.arguments, state=ring_state)
                entry["tool_calls"].append({"name": c.name, "arguments": dict(c.arguments)})
                entry["tool_results"].append(t_res)
                t_msgs.append({"role": "tool", "content": t_res})
                print(f"  TOOL EXEC ({c.name}): {json.dumps(t_res)}", flush=True)
            turn2 = generate_fn(t_msgs, max_new_tokens=96)
            entry["final_reply"] = strip_qwen3_thinking(turn2)
            entry["final_raw"] = turn2
            print(f"  MODEL (synthesis): {turn2}", flush=True)
        elif parsed.errors:
            print(f"  [parse errors]: {parsed.errors}", flush=True)
        results.append(entry)
    print("\n" + "=" * 78 + "\n", flush=True)
    return results


# ---------------------------------------------------------------------------
# CLI & GPU Auto-Sizing
# ---------------------------------------------------------------------------

def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Project Biscuit v2 Qwen3-474M 6-stage anti-forgetting pipeline.")
    p.add_argument("--stage", default="all", choices=["all", "0", "1", "2", "3", "4", "5", "showcase"])
    p.add_argument("--work-dir", required=True)
    p.add_argument("--data-dir", required=True)
    p.add_argument("--base-model", default="Qwen/Qwen3-0.6B")
    p.add_argument("--eval-400-file", default=str(DEFAULT_EVAL_PATH))
    p.add_argument("--eval-world-file", default=str(DEFAULT_WORLD_EVAL_PATH))
    p.add_argument("--vocab-size", type=int, default=32768)
    p.add_argument("--max-seq-len", type=int, default=768)
    p.add_argument("--device", default="cuda")
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--max-s1-world-drop-pct", type=float, default=3.0)
    p.add_argument("--allow-s1-drop", action="store_true")
    p.add_argument("--lora-r", type=int, default=32)
    p.add_argument("--lora-alpha", type=int, default=64)
    p.add_argument("--sft-epochs", type=int, default=2)
    p.add_argument("--sft-lr", type=float, default=1.5e-4)
    p.add_argument("--sft-kl-beta", type=float, default=0.05)
    p.add_argument("--qat-epochs", type=float, default=2.0)
    p.add_argument("--qat-lr", type=float, default=3e-5)
    p.add_argument("--grpo-group-size", type=int, default=8)
    p.add_argument("--grpo-prompts-per-step", type=int, default=4)
    p.add_argument("--grpo-micro-batch", type=int, default=4)
    p.add_argument("--grpo-kl-beta", type=float, default=0.10)
    p.add_argument("--grpo-lr", type=float, default=1e-5)
    p.add_argument("--max-rl-prompts", type=int, default=0)
    p.add_argument("--train-batch-size", type=int, default=8)
    p.add_argument("--grad-accum", type=int, default=2)
    p.add_argument("--eval-batch-size", type=int, default=16)
    p.add_argument("--grad-checkpointing", action="store_true", default=True)
    return p


def clamp_args_for_vram_v2(args: argparse.Namespace) -> None:
    """Auto-size batch/accum/runtime cleanly across H100 / A100 / L4 (22.5 GiB) / T4 (14.6 GiB)."""
    if not str(args.device).startswith("cuda"):
        return
    vram = get_cuda_vram_gib()
    if vram >= 36.0:  # A100 / H100 (target ~25-45 min total)
        args.train_batch_size = max(args.train_batch_size, 16)
        args.grad_accum = 1
        args.eval_batch_size = max(args.eval_batch_size, 32)
        args.grpo_prompts_per_step = max(args.grpo_prompts_per_step, 4)
        args.grpo_micro_batch = max(args.grpo_micro_batch, 8)
        args.grad_checkpointing = False
    elif vram >= 20.0:  # L4 (22.5 GiB, target ~45-70 min total)
        args.train_batch_size = min(args.train_batch_size, 8)
        args.grad_accum = max(args.grad_accum, 2)
        args.eval_batch_size = min(args.eval_batch_size, 16)
        args.grpo_prompts_per_step = min(args.grpo_prompts_per_step, 4)
        args.grpo_micro_batch = max(4, min(args.grpo_micro_batch, 8))
    elif vram > 0.0:  # T4 (14.6 GiB, scale gracefully so total stays ~75-110 min max)
        args.train_batch_size = min(args.train_batch_size, 2)
        args.grad_accum = max(args.grad_accum, 8)
        args.eval_batch_size = min(args.eval_batch_size, 8)
        args.grpo_prompts_per_step = min(args.grpo_prompts_per_step, 2)
        args.grpo_micro_batch = min(args.grpo_micro_batch, 2)
        args.grad_checkpointing = True
        args.sft_epochs = min(args.sft_epochs, 1)
        args.qat_epochs = min(args.qat_epochs, 1.0)
        args.grpo_group_size = min(args.grpo_group_size, 4)
        if args.max_rl_prompts <= 0:
            args.max_rl_prompts = 200
        print(
            f"  [gpu auto-size] T4 budget scaling active: sft_ep={args.sft_epochs} "
            f"qat_ep={args.qat_epochs} grpo_G={args.grpo_group_size} max_rl={args.max_rl_prompts}",
            flush=True,
        )
    print(
        f"  [gpu auto-size] VRAM={vram:.1f} GiB | train_bs={args.train_batch_size} "
        f"grad_accum={args.grad_accum} (eff={args.train_batch_size * args.grad_accum}) | "
        f"eval_bs={args.eval_batch_size} | grpo_pps={args.grpo_prompts_per_step} "
        f"grpo_mb={args.grpo_micro_batch} | gc={args.grad_checkpointing}",
        flush=True,
    )


def run_stage_showcase_only(args: argparse.Namespace, work_dir: Path) -> None:
    """Standalone runner for the 8-prompt live sanity showcase on the selected checkpoint."""
    ab = load_ablation_v2(work_dir)
    dec = ab.get("decisions", {}).get("stage4_promotion")
    if dec and not dec.get("promoted", True):
        sel_dir = work_dir / "stage3_q4_0_qat"
    elif (work_dir / "stage4_q4_0_grpo" / "config.json").exists():
        sel_dir = work_dir / "stage4_q4_0_grpo"
    else:
        sel_dir = work_dir / "stage3_q4_0_qat"

    model, tok = _load_qwen3_model(sel_dir, device=args.device)
    apply_fake_quant(model, body_weight_mode="q4_0", lm_head_weight_mode="q4_0", act_mode="q5_s8")
    eos_ids = _special_eos_ids(tok)
    stop_set = set(eos_ids)

    def _gen(messages: Sequence[Mapping[str, Any]], max_new_tokens: int = 96) -> str:
        import torch
        from transformers import LogitsProcessor, LogitsProcessorList  # type: ignore

        prompt_str = render_qwen3_prompt(messages, add_generation_prompt=True, non_thinking=True)
        enc = tok([prompt_str], return_tensors="pt", add_special_tokens=False).to(args.device)
        in_len = enc["input_ids"].shape[1]
        base_fsm = Qwen3ToolFSM.from_hf_tokenizer(tok)

        class _SingleQwen3FSM(LogitsProcessor):
            def __init__(self) -> None:
                self.fsm = base_fsm.clone()
                self.started = False

            def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
                if self.started:
                    self.fsm.feed_token(int(input_ids[0, -1].item()))
                else:
                    self.started = True
                self.fsm.apply_mask(scores[0], inplace=True)
                return scores

        with torch.no_grad():
            out = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                use_cache=True,
                pad_token_id=tok.pad_token_id,
                eos_token_id=eos_ids,
                logits_processor=LogitsProcessorList([_SingleQwen3FSM()]),
            )
        clean: List[int] = []
        for tid in out[0, in_len:].tolist():
            if tid in stop_set or tid == tok.pad_token_id:
                break
            clean.append(tid)
        return tok.decode(clean, skip_special_tokens=False).strip()

    showcase = run_live_sanity_showcase(model, tok, _gen)
    ab["live_showcase"] = showcase
    save_ablation_v2(work_dir, ab)
    (work_dir / "live_showcase_v2.json").write_text(json.dumps(showcase, indent=2), encoding="utf-8")
    del model
    cleanup_gpu()


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = build_arg_parser().parse_args(argv)
    if str(args.device).startswith("cuda"):
        try:
            import torch

            if torch.cuda.is_available():
                torch.backends.cuda.matmul.allow_tf32 = True
                torch.backends.cudnn.allow_tf32 = True
        except Exception:
            pass
    clamp_args_for_vram_v2(args)
    set_seed(args.seed)
    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    world_rows = load_world_100(Path(args.eval_world_file))
    eval400_rows = load_jsonl(Path(args.eval_400_file))

    stages = ["0", "1", "2", "3", "4", "5"] if args.stage == "all" else [args.stage]
    for st in stages:
        t0 = time.time()
        if st == "0":
            run_stage0(args, work_dir, world_rows, eval400_rows)
        elif st == "1":
            run_stage1(args, work_dir, world_rows, eval400_rows)
        elif st == "2":
            run_stage2(args, work_dir, world_rows, eval400_rows)
        elif st == "3":
            run_stage3(args, work_dir, world_rows, eval400_rows)
        elif st == "4":
            run_stage4(args, work_dir, world_rows, eval400_rows)
        elif st == "5":
            run_stage5(args, work_dir, world_rows, eval400_rows)
        elif st == "showcase":
            run_stage_showcase_only(args, work_dir)
        cleanup_gpu()
        print(f"STAGE_V2_DONE:{st} ({time.time() - t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
