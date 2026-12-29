"""Project Biscuit 7-stage L4/A100/H100 post-training, QAT, GRPO & BSCT export pipeline.

Stages (run via ``--stage all|0|1|2|3|4a|4b|5|6``):
  0  Baseline ``unsloth/functiongemma-270m-it`` (BF16 + simulated Q4_0 PTQ)
  1  BPE Vocabulary Surgery ``262,144 -> 24,576`` (~116M params) + parity check
  2  Hard-label SFT warmup (student compact prompt, assistant-only loss)
  3  Context + Soft-Logit Knowledge Distillation (12B teacher top-32 cache -> G-JSD)
  4a Hardware-matched QAT: ``Q4_0`` weights + ``Q5_S8`` 5-bit activations
  4b Hardware-matched QAT: ``I2`` 1.58-bit ternary weights + ``Q5_S8`` activations
  5  On-policy GRPO / RLVR (G=8, clipped PPO, k3 KL) on BOTH 4a and 4b branches
  6  FSM-masked eval, ``.bsct`` exports, ``parity_ref.json``, & ablation report

Designed for Google Colab Pro+ L4 (22.5 GiB), A100, or H100 (and gracefully T4)
with VRAM-aware teacher auto-selection and crash-proof resumable checkpoints in
``--work-dir``. Open-source safe: zero secrets or local paths.
"""

from __future__ import annotations

import argparse
import copy
import datetime as dt
import gc
import json
import math
import os
import random
import shutil
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

from .bsct_format import (
    ACT_Q5_S8,
    QUANT_I2_TILE,
    QUANT_Q4_0_TILE,
    BsctBpeTokenizer,
    bsct_reference_forward,
    export_bsct,
)
from .build_eval_suite import DEFAULT_EVAL_PATH
from .fsm_mask import FunctionGemmaFSM
from .persona import render_prompt
from .synth_dataset import _native_bf16_supported, cleanup_gpu, get_cuda_vram_gib, get_model_device, load_teacher_model
from .tools_spec import TOK_EOT, TOK_SFR
from .verifiers import grpo_composite_reward
from .vocab_surgery import apply_vocab_surgery


# ---------------------------------------------------------------------------
# Pure-math quantization specs (shared conceptually with bsct_format.py)
# ---------------------------------------------------------------------------

def round_half_away_torch(x: Any) -> Any:
    """Round half away from zero in PyTorch — matches C ``roundf()``."""
    import torch

    return torch.sign(x) * torch.floor(torch.abs(x) + 0.5)


def fake_quant_weight_q4_0(w: Any) -> Any:
    """Exact ``QUANT_Q4_0_TILE`` group-32 symmetric STE weight fake-quant."""
    import torch

    orig_shape = w.shape
    wb = w.float().reshape(orig_shape[0], -1, 32)
    amax = wb.abs().amax(dim=-1, keepdim=True)
    d = torch.where(amax > 0.0, amax / 7.0, torch.zeros_like(amax)).to(torch.float16).float()
    safe_d = torch.where(d > 0.0, d, torch.ones_like(d))
    q = torch.where(d > 0.0, round_half_away_torch(wb / safe_d).clamp(-8.0, 7.0) * d, torch.zeros_like(wb))
    q = q.reshape(orig_shape).to(w.dtype)
    return w + (q - w).detach()


def fake_quant_weight_i2(w: Any) -> Any:
    """Exact ``QUANT_I2_TILE`` group-128 BitLinear ternary STE weight fake-quant."""
    import torch

    orig_shape = w.shape
    wb = w.float().reshape(orig_shape[0], -1, 128)
    d_raw = wb.abs().mean(dim=-1, keepdim=True)
    d = torch.where(d_raw >= 1e-8, d_raw, torch.zeros_like(d_raw)).to(torch.float16).float()
    safe_d = torch.where(d > 0.0, d, torch.ones_like(d))
    q = torch.where(d > 0.0, round_half_away_torch(wb / safe_d).clamp(-1.0, 1.0) * d, torch.zeros_like(wb))
    q = q.reshape(orig_shape).to(w.dtype)
    return w + (q - w).detach()


def fake_quant_act_group32(x: Any, qmax: int) -> Any:
    """Exact group-32 symmetric activation STE fake-quant (``qmax=31`` Q5_S8, ``127`` Q8_0)."""
    import torch

    orig_shape = x.shape
    xb = x.float().reshape(-1, 32)
    amax = xb.abs().amax(dim=-1, keepdim=True)
    d = torch.where(amax > 0.0, amax / float(qmax), torch.zeros_like(amax)).to(torch.float16).float()
    safe_d = torch.where(d > 0.0, d, torch.ones_like(d))
    q = torch.where(
        d > 0.0,
        round_half_away_torch(xb / safe_d).clamp(-float(qmax), float(qmax)) * d,
        torch.zeros_like(xb),
    )
    q = q.reshape(orig_shape).to(x.dtype)
    return x + (q - x).detach()


def _make_fake_quant_modules():
    """Lazily define PyTorch STE modules so this file imports cleanly without torch."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class FakeQuantLinear(nn.Module):
        def __init__(
            self,
            base: nn.Linear,
            weight_mode: str = "q4_0",
            act_mode: str = "q5_s8",
        ) -> None:
            super().__init__()
            self.weight = base.weight  # share exact Parameter (zero copy)
            self.bias = base.bias
            self.in_features = base.in_features
            self.out_features = base.out_features
            self.weight_mode = weight_mode
            self.act_mode = act_mode
            self.blend_alpha = 1.0

        def _quant_w(self, w: torch.Tensor) -> torch.Tensor:
            if self.weight_mode == "q4_0":
                wq = fake_quant_weight_q4_0(w)
            elif self.weight_mode == "i2":
                wq = fake_quant_weight_i2(w)
            else:
                return w
            if self.blend_alpha >= 1.0:
                return wq
            return w + self.blend_alpha * (wq - w)

        def _quant_x(self, x: torch.Tensor) -> torch.Tensor:
            if self.act_mode == "q5_s8":
                return fake_quant_act_group32(x, 31)
            if self.act_mode == "q8_0":
                return fake_quant_act_group32(x, 127)
            return x

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return F.linear(self._quant_x(x), self._quant_w(self.weight), self.bias)

    return FakeQuantLinear


def apply_fake_quant(
    model: Any,
    *,
    body_weight_mode: str = "q4_0",
    lm_head_weight_mode: str = "q4_0",
    act_mode: str = "q5_s8",
    quant_lm_head: bool = True,
) -> Any:
    """Wrap all 18 transformer linear layers (and tied ``lm_head``) with exact STE fake-quant."""
    import torch.nn as nn

    FakeQuantLinear = _make_fake_quant_modules()
    layers = model.model.layers
    for layer in layers:
        for attr in ("q_proj", "k_proj", "v_proj", "o_proj"):
            mod = getattr(layer.self_attn, attr)
            if isinstance(mod, nn.Linear):
                setattr(layer.self_attn, attr, FakeQuantLinear(mod, body_weight_mode, act_mode))
            elif hasattr(mod, "weight_mode"):
                mod.weight_mode = body_weight_mode
                mod.act_mode = act_mode
        for attr in ("gate_proj", "up_proj", "down_proj"):
            mod = getattr(layer.mlp, attr)
            if isinstance(mod, nn.Linear):
                setattr(layer.mlp, attr, FakeQuantLinear(mod, body_weight_mode, act_mode))
            elif hasattr(mod, "weight_mode"):
                mod.weight_mode = body_weight_mode
                mod.act_mode = act_mode

    if quant_lm_head:
        lm = model.lm_head
        if isinstance(lm, nn.Linear):
            model.lm_head = FakeQuantLinear(lm, lm_head_weight_mode, act_mode)
        elif hasattr(lm, "weight_mode"):
            lm.weight_mode = lm_head_weight_mode
            lm.act_mode = act_mode
    return model


def set_fake_quant_mode(
    model: Any,
    *,
    act_mode: Optional[str] = None,
    blend_alpha: Optional[float] = None,
) -> None:
    for mod in model.modules():
        if hasattr(mod, "weight_mode") and hasattr(mod, "blend_alpha"):
            if act_mode is not None:
                mod.act_mode = act_mode
            if blend_alpha is not None:
                mod.blend_alpha = float(blend_alpha)


def strip_fake_quant(model: Any) -> Any:
    """Restore plain ``nn.Linear`` wrappers (preserving exact parameter tensors & tying)."""
    import torch.nn as nn

    def _unwrap(mod: Any) -> Any:
        if hasattr(mod, "weight_mode") and hasattr(mod, "in_features"):
            lin = nn.Linear(mod.in_features, mod.out_features, bias=(mod.bias is not None))
            lin.weight = mod.weight
            if mod.bias is not None:
                lin.bias = mod.bias
            return lin
        return mod

    for layer in model.model.layers:
        for attr in ("q_proj", "k_proj", "v_proj", "o_proj"):
            setattr(layer.self_attn, attr, _unwrap(getattr(layer.self_attn, attr)))
        for attr in ("gate_proj", "up_proj", "down_proj"):
            setattr(layer.mlp, attr, _unwrap(getattr(layer.mlp, attr)))
    model.lm_head = _unwrap(model.lm_head)
    model.tie_weights()
    return model


# ---------------------------------------------------------------------------
# Utilities: seeding, JSONL loading, ablation ledger
# ---------------------------------------------------------------------------

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def load_jsonl(path: Union[str, Path]) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def load_ablation(work_dir: Path) -> Dict[str, Any]:
    p = work_dir / "ablation_results.json"
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))
    return {"runs": {}, "samples": {}}


def save_ablation(work_dir: Path, data: Mapping[str, Any]) -> None:
    work_dir.mkdir(parents=True, exist_ok=True)
    (work_dir / "ablation_results.json").write_text(json.dumps(data, indent=2), encoding="utf-8")


def _assistant_target_text(row: Mapping[str, Any]) -> str:
    ref = str(row["reference_response"]).strip()
    if row["task_type"] == "tool_call":
        # Exact FunctionGemma stop convention: <start_function_response> right after <end_function_call>
        return ref if ref.endswith(TOK_SFR) else ref + TOK_SFR
    return ref if ref.endswith(TOK_EOT) else ref + TOK_EOT


def _build_training_example(tok: Any, row: Mapping[str, Any], max_len: int = 1024) -> Tuple[List[int], List[int], int]:
    prompt_str = render_prompt(row["messages"], mode="student", add_generation_prompt=True, include_bos=True)
    target_str = _assistant_target_text(row)
    prompt_ids = list(tok.encode(prompt_str, add_special_tokens=False))
    resp_ids = list(tok.encode(target_str, add_special_tokens=False))
    if not resp_ids:
        raise ValueError(f"Empty tokenized response for row {row.get('id')}")
    if len(prompt_ids) + len(resp_ids) > max_len:
        keep_prompt = max(64, max_len - len(resp_ids))
        prompt_ids = prompt_ids[-keep_prompt:]
    return prompt_ids, resp_ids, len(prompt_ids)


# ---------------------------------------------------------------------------
# Generalized JSD Loss (exact 33-bin top-32 teacher + tail probability mass)
# ---------------------------------------------------------------------------

def generalized_jsd_topk_loss(
    student_logits: Any,
    top_ids: Any,
    top_vals: Any,
    *,
    temperature: float = 1.5,
    beta: float = 0.5,
) -> Any:
    """Compute Generalized JSD between student full-vocab logits and teacher top-32 logits.

    Args:
        student_logits: ``(N, V)`` float logits at assistant target positions.
        top_ids: ``(N, K)`` long tensor of pruned-vocab indices (``K=32``).
        top_vals: ``(N, K)`` float teacher logit values at ``top_ids``.
    """
    import torch
    import torch.nn.functional as F

    T = float(temperature)
    s_scaled = student_logits.float() / T
    t_scaled = top_vals.float() / T

    log_ps_full = F.log_softmax(s_scaled, dim=-1)
    log_ps_top = log_ps_full.gather(-1, top_ids.long())
    ps_top = log_ps_top.exp()
    ps_tail = (1.0 - ps_top.sum(dim=-1)).clamp(min=1e-8)

    pt_top = F.softmax(t_scaled, dim=-1)
    log_pt_top = F.log_softmax(t_scaled, dim=-1)

    m_top = ((1.0 - beta) * pt_top + beta * ps_top).clamp(min=1e-8)
    log_m_top = m_top.log()

    kl_t_m = (pt_top * (log_pt_top - log_m_top)).sum(dim=-1)
    # Tail contribution: pt_tail = 0 => m_tail = beta * ps_tail => ps_tail * (-log(beta))
    tail_kl_s = ps_tail * (-math.log(max(beta, 1e-8)))
    kl_s_m = (ps_top * (log_ps_top - log_m_top)).sum(dim=-1) + tail_kl_s

    gjsd = (1.0 - beta) * kl_t_m + beta * kl_s_m
    return gjsd.mean() * (T * T)


# ---------------------------------------------------------------------------
# Shared Evaluator (400 held-out cases, optional FSM mask, batched greedy)
# ---------------------------------------------------------------------------

def evaluate_model(
    model: Any,
    tok: Any,
    eval_rows: Sequence[Mapping[str, Any]],
    *,
    label: str = "eval",
    use_fsm: bool = False,
    batch_size: int = 32,
    max_new_tokens: int = 64,
    device: str = "cuda",
    save_samples: int = 0,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    import torch
    from transformers import LogitsProcessor, LogitsProcessorList  # type: ignore
    from tqdm import tqdm

    model.eval()
    prev_padding_side = tok.padding_side
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = 0

    base_fsm = FunctionGemmaFSM.from_hf_tokenizer(tok, allow_multiple_calls=False) if use_fsm else None

    class _BatchFSMLogitsProcessor(LogitsProcessor):
        def __init__(self, n_batch: int, prompt_len: int) -> None:
            assert base_fsm is not None
            self.fsms = [base_fsm.clone() for _ in range(n_batch)]
            self.prompt_len = prompt_len
            self.step_seen = False

        def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
            if self.step_seen:
                last_toks = input_ids[:, -1].tolist()
                for i, tid in enumerate(last_toks):
                    self.fsms[i].feed_token(tid)
            else:
                self.step_seen = True
            for i, fsm in enumerate(self.fsms):
                fsm.apply_mask(scores[i], inplace=True)
            return scores

    eos_ids = [1, 50, 106]
    preds: List[str] = []
    token_lens: List[int] = []

    t0 = time.time()
    for start in tqdm(range(0, len(eval_rows), batch_size), desc=f"Eval [{label}]", leave=False):
        batch = eval_rows[start : start + batch_size]
        prompts = [
            render_prompt(r["messages"], mode="student", add_generation_prompt=True, include_bos=True)
            for r in batch
        ]
        enc = tok(
            prompts,
            return_tensors="pt",
            padding=True,
            add_special_tokens=False,
        ).to(device)
        in_len = enc["input_ids"].shape[1]

        gen_kwargs: Dict[str, Any] = {
            "max_new_tokens": max_new_tokens,
            "do_sample": False,
            "pad_token_id": tok.pad_token_id,
            "eos_token_id": eos_ids,
        }
        if base_fsm is not None:
            gen_kwargs["logits_processor"] = LogitsProcessorList(
                [_BatchFSMLogitsProcessor(len(batch), in_len)]
            )

        with torch.no_grad():
            out = model.generate(**enc, **gen_kwargs)

        for row_idx, gen_ids in enumerate(out[:, in_len:]):
            ids_list = gen_ids.tolist()
            # Truncate cleanly at first stop token
            clean_ids: List[int] = []
            for tid in ids_list:
                if tid in (0, 1, 106):
                    break
                if tid == 50:
                    clean_ids.append(tid)
                    break
                clean_ids.append(tid)
            token_lens.append(len(clean_ids))
            text = tok.decode(clean_ids, skip_special_tokens=False)
            preds.append(text.strip())

    elapsed = time.time() - t0
    tok.padding_side = prev_padding_side

    # Aggregate rich metrics across all 8 categories
    rewards: List[float] = []
    tool_syntax_ok = 0
    tool_exact = 0
    tool_total = 0
    notool_ok = 0
    notool_fp = 0
    notool_total = 0
    synth_grounded = 0
    synth_total = 0
    slop_ok_cnt = 0
    reply_total = 0
    by_cat: Dict[str, List[float]] = {}
    sample_records: List[Dict[str, Any]] = []

    for row, pred, tlen in zip(eval_rows, preds, token_lens):
        res = grpo_composite_reward(pred, row)
        r = float(res["reward"])
        rewards.append(r)
        cat = row["category"]
        by_cat.setdefault(cat, []).append(r)
        bd = res["breakdown"]

        if row["task_type"] == "tool_call":
            tool_total += 1
            if bd.get("format_ok"):
                tool_syntax_ok += 1
            if bd.get("exact_match"):
                tool_exact += 1
        elif row["task_type"] == "no_tool":
            notool_total += 1
            if bd.get("false_positive"):
                notool_fp += 1
            if bd.get("exact_match"):
                notool_ok += 1
            rg = bd.get("reply_grade")
            if rg:
                reply_total += 1
                if rg.get("slop_ok") and rg.get("length_ok"):
                    slop_ok_cnt += 1
        else:
            synth_total += 1
            reply_total += 1
            if bd.get("grounded_ok"):
                synth_grounded += 1
            if bd.get("slop_ok") and bd.get("length_ok"):
                slop_ok_cnt += 1

        if save_samples and len(sample_records) < save_samples:
            sample_records.append(
                {
                    "id": row["id"],
                    "category": cat,
                    "prompt": row["messages"][0]["content"],
                    "prediction": pred,
                    "reward": r,
                    "exact_match": res["exact_match"],
                }
            )

    metrics = {
        "label": label,
        "n_cases": len(eval_rows),
        "use_fsm": use_fsm,
        "eval_seconds": round(elapsed, 2),
        "composite_reward": round(float(np.mean(rewards)), 4) if rewards else 0.0,
        "tool_syntax_pct": round(100.0 * tool_syntax_ok / max(1, tool_total), 2),
        "tool_exact_pct": round(100.0 * tool_exact / max(1, tool_total), 2),
        "notool_resist_pct": round(100.0 * notool_ok / max(1, notool_total), 2),
        "notool_fp_pct": round(100.0 * notool_fp / max(1, notool_total), 2),
        "synth_grounded_pct": round(100.0 * synth_grounded / max(1, synth_total), 2),
        "antislop_brevity_pct": round(100.0 * slop_ok_cnt / max(1, reply_total), 2),
        "mean_reply_tokens": round(float(np.mean(token_lens)), 2) if token_lens else 0.0,
        "category_rewards": {k: round(float(np.mean(v)), 4) for k, v in sorted(by_cat.items())},
    }
    print(
        f"  [{label}] reward={metrics['composite_reward']:.4f} | "
        f"syntax={metrics['tool_syntax_pct']:.1f}% | exact={metrics['tool_exact_pct']:.1f}% | "
        f"resist={metrics['notool_resist_pct']:.1f}% (fp={metrics['notool_fp_pct']:.1f}%) | "
        f"grounded={metrics['synth_grounded_pct']:.1f}% | antislop={metrics['antislop_brevity_pct']:.1f}% | "
        f"toks={metrics['mean_reply_tokens']:.1f} ({elapsed:.1f}s)"
    )
    return metrics, sample_records


def _load_student(model_dir_or_id: Union[str, Path], device: str = "cuda", dtype: str = "auto"):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore

    dt_map = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}
    if dtype == "auto":
        if str(device).startswith("cuda") and torch.cuda.is_available() and _native_bf16_supported():
            torch_dtype = torch.bfloat16
        else:
            # Gemma-3 overflows FP16 (65504) to NaN during SFT/QAT/GRPO!
            # Use full FP32 on Tesla T4 (sm_75) or CPU (116M weights = 0.46 GiB; 270M eval = 1.08 GiB).
            torch_dtype = torch.float32
    else:
        torch_dtype = dt_map[dtype]
    tok = AutoTokenizer.from_pretrained(str(model_dir_or_id))
    if tok.pad_token_id is None:
        tok.pad_token_id = 0
    model = AutoModelForCausalLM.from_pretrained(
        str(model_dir_or_id),
        torch_dtype=torch_dtype,
        attn_implementation="sdpa",
    ).to(device)
    print(f"  [student loaded] {model_dir_or_id} | dtype={torch_dtype} | device={device}", flush=True)
    return model, tok


def _save_clean_student(model: Any, tok: Any, out_dir: Path, *, had_fq: bool = False) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    if had_fq:
        strip_fake_quant(model)
    model.save_pretrained(str(out_dir), safe_serialization=True)
    tok.save_pretrained(str(out_dir))


# ---------------------------------------------------------------------------
# Stage 0: Baseline 270M (BF16 + simulated Q4_0 PTQ)
# ---------------------------------------------------------------------------

def run_stage0(args: argparse.Namespace, work_dir: Path, eval_rows: Sequence[Mapping[str, Any]]) -> None:
    print("\n=== STAGE 0: Baseline 270M (BF16 & Q4_0 PTQ) ===")
    ab = load_ablation(work_dir)
    model, tok = _load_student(args.student_model, device=args.device)
    m_bf16, _ = evaluate_model(model, tok, eval_rows, label="S0_270M_BF16", batch_size=args.eval_batch_size, device=args.device)
    ab["runs"]["S0_270M_BF16"] = m_bf16

    apply_fake_quant(model, body_weight_mode="q4_0", lm_head_weight_mode="q4_0", act_mode="q5_s8")
    m_ptq, _ = evaluate_model(model, tok, eval_rows, label="S0_270M_Q4_PTQ_Q5act", batch_size=args.eval_batch_size, device=args.device)
    ab["runs"]["S0_270M_Q4_PTQ_Q5act"] = m_ptq
    save_ablation(work_dir, ab)
    del model
    cleanup_gpu()


# ---------------------------------------------------------------------------
# Stage 1: Vocab Surgery 262k -> 24,576
# ---------------------------------------------------------------------------

def run_stage1(args: argparse.Namespace, work_dir: Path, eval_rows: Sequence[Mapping[str, Any]]) -> None:
    print("\n=== STAGE 1: BPE Vocab Surgery 262k -> {} ===".format(args.vocab_size))
    from huggingface_hub import snapshot_download

    raw_dir = Path(snapshot_download(args.student_model)) if not Path(args.student_model).exists() else Path(args.student_model)
    out_dir = work_dir / "stage1_pruned"
    extra = [Path(args.data_dir) / "train_curated.jsonl"]
    summary = apply_vocab_surgery(
        raw_dir,
        out_dir,
        target_vocab_size=args.vocab_size,
        extra_corpus_jsonl=[p for p in extra if p.exists()],
        verify_parity=True,
    )
    print("Vocab surgery summary:", json.dumps(summary, indent=2))
    (work_dir / "stage1_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    ab = load_ablation(work_dir)
    model, tok = _load_student(out_dir, device=args.device)
    m, _ = evaluate_model(model, tok, eval_rows, label="S1_116M_Pruned_BF16", batch_size=args.eval_batch_size, device=args.device)
    ab["runs"]["S1_116M_Pruned_BF16"] = m
    save_ablation(work_dir, ab)
    del model
    cleanup_gpu()


# ---------------------------------------------------------------------------
# Stage 2: Hard-label SFT Warmup
# ---------------------------------------------------------------------------

def run_stage2(args: argparse.Namespace, work_dir: Path, eval_rows: Sequence[Mapping[str, Any]]) -> None:
    import torch
    import torch.nn.functional as F
    from tqdm import tqdm

    print("\n=== STAGE 2: Hard-label SFT Warmup ===")
    in_dir = work_dir / "stage1_pruned"
    out_dir = work_dir / "stage2_sft"
    train_rows = load_jsonl(Path(args.data_dir) / "train_curated.jsonl")

    model, tok = _load_student(in_dir, device=args.device)
    examples = [_build_training_example(tok, r, max_len=args.max_seq_len) for r in train_rows]

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.sft_lr, weight_decay=0.01, betas=(0.9, 0.95))
    bs = args.train_batch_size
    grad_accum = max(1, int(getattr(args, "grad_accum", 1)))
    micro_steps_per_ep = math.ceil(len(examples) / bs)
    opt_steps_per_ep = math.ceil(micro_steps_per_ep / grad_accum)
    total_steps = opt_steps_per_ep * args.sft_epochs
    warmup_steps = max(10, int(0.05 * total_steps))

    def _lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_lambda)
    prev_cache = getattr(model.config, "use_cache", True)
    model.config.use_cache = False
    model.train()
    opt_step = 0
    for ep in range(args.sft_epochs):
        random.shuffle(examples)
        ep_losses: List[float] = []
        optimizer.zero_grad(set_to_none=True)
        pbar = tqdm(range(0, len(examples), bs), desc=f"SFT ep{ep+1}/{args.sft_epochs}")
        for m_idx, i in enumerate(pbar):
            batch = examples[i : i + bs]
            max_l = max(len(p) + len(r) for p, r, _ in batch)
            inp = torch.full((len(batch), max_l), tok.pad_token_id, dtype=torch.long, device=args.device)
            att = torch.zeros((len(batch), max_l), dtype=torch.long, device=args.device)
            lbl = torch.full((len(batch), max_l), -100, dtype=torch.long, device=args.device)
            for b, (p_ids, r_ids, plen) in enumerate(batch):
                seq = p_ids + r_ids
                inp[b, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=args.device)
                att[b, : len(seq)] = 1
                lbl[b, plen : len(seq)] = torch.tensor(r_ids, dtype=torch.long, device=args.device)

            out = model(input_ids=inp, attention_mask=att)
            shift_logits = out.logits[:, :-1, :].contiguous()
            shift_labels = lbl[:, 1:].contiguous()
            loss = F.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)).float(),
                shift_labels.view(-1),
                ignore_index=-100,
            )
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite SFT loss detected at ep={ep+1} micro={m_idx}: {loss.item()}")
            win_start = (m_idx // grad_accum) * grad_accum
            win_len = min(grad_accum, micro_steps_per_ep - win_start)
            (loss / float(win_len)).backward()
            ep_losses.append(float(loss.item()))

            if ((m_idx + 1) % grad_accum == 0) or (m_idx + 1 == micro_steps_per_ep):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                sched.step()
                optimizer.zero_grad(set_to_none=True)
                opt_step += 1
                if opt_step % 20 == 0:
                    pbar.set_postfix(loss=f"{np.mean(ep_losses[-20:]):.4f}")
        print(f"  SFT epoch {ep+1} mean loss: {np.mean(ep_losses):.4f}")

    model.config.use_cache = prev_cache
    _save_clean_student(model, tok, out_dir)
    # Copy keep_ids.json forward for downstream convenience
    shutil.copy2(in_dir / "keep_ids.json", out_dir / "keep_ids.json")

    ab = load_ablation(work_dir)
    m, _ = evaluate_model(model, tok, eval_rows, label="S2_116M_SFT_BF16", batch_size=args.eval_batch_size, device=args.device)
    ab["runs"]["S2_116M_SFT_BF16"] = m
    save_ablation(work_dir, ab)
    del model, optimizer, sched
    cleanup_gpu()


# ---------------------------------------------------------------------------
# Stage 3: Context + Soft-Logit Knowledge Distillation (12B Teacher Top-32)
# ---------------------------------------------------------------------------

def _resolve_teacher_backbone_and_head(teacher: Any) -> Tuple[Optional[Any], Optional[Any], str]:
    """Locate the inner text backbone (pre-``lm_head``) and output head for Gemma-3 / CausalLM."""
    lm_head = teacher.get_output_embeddings() if hasattr(teacher, "get_output_embeddings") else None
    if lm_head is None or not hasattr(lm_head, "weight"):
        lm_head = getattr(teacher, "lm_head", None)
    if lm_head is None or not hasattr(lm_head, "weight"):
        return None, None, "no_lm_head"

    # Prefer teacher.model.language_model (transformers >=4.52 Gemma3ForConditionalGeneration)
    # before teacher.language_model to avoid deprecated property warnings.
    outer_model = getattr(teacher, "model", None)
    if outer_model is not None and getattr(outer_model, "language_model", None) is not None:
        return outer_model.language_model, lm_head, "model.language_model"

    lang_model = getattr(teacher, "language_model", None)
    if lang_model is not None:
        inner = getattr(lang_model, "model", None)
        if inner is not None and inner is not lm_head:
            return inner, lm_head, "language_model.model"
        return lang_model, lm_head, "language_model"

    if outer_model is not None:
        return outer_model, lm_head, "model"

    return None, lm_head, "no_backbone"


def _get_final_logit_softcapping(teacher: Any) -> Optional[float]:
    """Return positive ``final_logit_softcapping`` from ``text_config`` or ``config``, if set."""
    cfg = getattr(teacher, "config", None)
    if cfg is None:
        return None
    text_cfg = getattr(cfg, "text_config", None)
    for c in (text_cfg, cfg):
        if c is None:
            continue
        cap = getattr(c, "final_logit_softcapping", None)
        if cap is not None:
            cap_f = float(cap)
            if cap_f > 0.0:
                return cap_f
    return None


def _compute_pruned_teacher_logits_batch(
    teacher: Any,
    inner_backbone: Optional[Any],
    pruned_w: Optional[Any],
    pruned_b: Optional[Any],
    keep_ids_t: Any,
    softcap: Optional[float],
    inp: Any,
    att: Any,
    t_prompt_lens: Sequence[int],
    resp_lens: Sequence[int],
) -> List[Any]:
    """Compute float32 pruned-vocab logits ONLY at assistant response positions.

    Avoids materializing ``(B, max_l, 262208)`` full-sequence logits (1,275x less VRAM).
    Falls back cleanly to ``logits_to_keep`` or full ``teacher(...)`` if the inner
    backbone cannot be invoked directly.
    """
    import torch
    import torch.nn.functional as F

    max_l = inp.shape[1]
    out_list: List[Any] = []

    if inner_backbone is not None and pruned_w is not None:
        try:
            bb_out = inner_backbone(input_ids=inp, attention_mask=att, use_cache=False)
            hidden = bb_out.last_hidden_state if hasattr(bb_out, "last_hidden_state") else bb_out[0]
            try:
                for b in range(len(t_prompt_lens)):
                    tp_len = t_prompt_lens[b]
                    rl = resp_lens[b]
                    h_resp = hidden[b, tp_len - 1 : tp_len - 1 + rl, :]
                    h_proj = h_resp.to(device=pruned_w.device, dtype=pruned_w.dtype)
                    pruned_logits = F.linear(h_proj, pruned_w, pruned_b).float()
                    if softcap is not None:
                        pruned_logits = torch.tanh(pruned_logits / softcap) * softcap
                    out_list.append(pruned_logits)
            finally:
                del hidden, bb_out
            return out_list
        except (TypeError, AttributeError):
            out_list.clear()

    # Fallback: request only the trailing slice that covers all response positions
    max_tail = max(1, max(max_l - (t_prompt_lens[b] - 1) for b in range(len(t_prompt_lens))))
    try:
        logits = teacher(input_ids=inp, attention_mask=att, logits_to_keep=max_tail).logits
    except TypeError:
        logits = teacher(input_ids=inp, attention_mask=att).logits
    offset = max_l - logits.shape[1]
    try:
        for b in range(len(t_prompt_lens)):
            tp_len = t_prompt_lens[b]
            rl = resp_lens[b]
            start = (tp_len - 1) - offset
            pos_logits = logits[b, start : start + rl, :].float()
            if pos_logits.device != keep_ids_t.device:
                pos_logits = pos_logits.to(keep_ids_t.device)
            out_list.append(pos_logits.index_select(-1, keep_ids_t))
    finally:
        del logits
    return out_list


def _balance_kd_records(
    records: Sequence[Dict[str, Any]],
    *,
    desc_prefix: str = "KD",
    no_tool_target: int = 500,
    no_tool_cap: int = 4,
    synth_target: int = 240,
    synth_cap: int = 8,
) -> List[Dict[str, Any]]:
    """Rebalance cached KD/QAT records by ``task_type`` without dropping any unique row.

    Targets ~47% ``tool_call`` / ~36% ``no_tool`` / ~17% ``tool_response_synthesis``
    on typical curated datasets (e.g. 672 / 169 / 34 -> 672 / 507 / 238).
    """
    if not records or not all("task_type" in r for r in records):
        print(f"  [{desc_prefix} balance] No task_type metadata in cache; using {len(records)} raw records")
        return list(records)

    by_type: Dict[str, List[Dict[str, Any]]] = {}
    for r in records:
        by_type.setdefault(str(r["task_type"]), []).append(r)

    def _repeat_factor(count: int, target: int, cap: int) -> int:
        if count <= 0:
            return 1
        return max(1, min(cap, int(round(float(target) / float(count)))))

    balanced: List[Dict[str, Any]] = []
    counts: Dict[str, int] = {}
    factors: Dict[str, int] = {}
    for tt, items in sorted(by_type.items()):
        if tt == "tool_call":
            f = 1
        elif tt == "no_tool":
            f = _repeat_factor(len(items), no_tool_target, no_tool_cap)
        elif tt == "tool_response_synthesis":
            f = _repeat_factor(len(items), synth_target, synth_cap)
        else:
            f = 1
        factors[tt] = f
        counts[tt] = len(items) * f
        for _ in range(f):
            balanced.extend(items)

    total = max(1, len(balanced))
    parts = [
        f"{tt}={counts.get(tt, 0)} ({100.0 * counts.get(tt, 0) / total:.1f}%, {factors.get(tt, 1)}x)"
        for tt in sorted(counts)
    ]
    print(f"  [{desc_prefix} balance] {len(records)} -> {len(balanced)} records | " + " | ".join(parts), flush=True)
    return balanced


def _cache_teacher_logits(
    args: argparse.Namespace,
    work_dir: Path,
    train_rows: Sequence[Mapping[str, Any]],
    student_tok: Any,
    keep_ids: Sequence[int],
) -> Path:
    import torch
    from tqdm import tqdm

    cache_path = work_dir / "teacher_top32_cache.pt"
    if cache_path.exists() and not args.rebuild_cache:
        print(f"  Reusing cached teacher logits at {cache_path}")
        return cache_path

    vram_gib = get_cuda_vram_gib()
    teacher_mode = "teacher_fast" if (0.0 < vram_gib < 20.0) else "teacher"
    print(f"  Phase 3a: Caching top-32 logits from {args.teacher_model} (mode={teacher_mode})...")
    teacher, teacher_tok, resolved_teacher = load_teacher_model(args.teacher_model, padding_side="right")
    teacher_device = get_model_device(teacher)

    inner_backbone, lm_head, layout = _resolve_teacher_backbone_and_head(teacher)
    softcap = _get_final_logit_softcapping(teacher)
    pruned_w = None
    pruned_b = None
    if inner_backbone is not None and lm_head is not None:
        head_keep_ids = torch.tensor(keep_ids, dtype=torch.long, device=lm_head.weight.device)
        pruned_w = lm_head.weight.index_select(0, head_keep_ids).detach()
        lm_bias = getattr(lm_head, "bias", None)
        pruned_b = lm_bias.index_select(0, head_keep_ids).detach() if lm_bias is not None else None
        del head_keep_ids
    keep_ids_t = torch.tensor(keep_ids, dtype=torch.long, device=teacher_device)
    topk = 32
    t_bs = args.teacher_batch_size
    if 0.0 < vram_gib < 20.0:
        t_bs = min(t_bs, 2)
    print(
        f"  [cache path] layout={layout} | sliced_lm_head={pruned_w is not None} | "
        f"softcap={softcap} | teacher_bs={t_bs}",
        flush=True,
    )

    records: List[Dict[str, Any]] = []
    for start in tqdm(range(0, len(train_rows), t_bs), desc=f"Cache top-32 ({resolved_teacher.split('/')[-1]})"):
        batch_rows = train_rows[start : start + t_bs]
        seqs: List[List[int]] = []
        s_prompt_lens: List[int] = []
        t_prompt_lens: List[int] = []
        s_prompts: List[List[int]] = []
        s_resps: List[List[int]] = []

        for r in batch_rows:
            sp_ids, sr_ids, sp_len = _build_training_example(student_tok, r, max_len=args.max_seq_len)
            t_prompt_str = render_prompt(r["messages"], mode=teacher_mode, add_generation_prompt=True, include_bos=True)
            # Use teacher's native 262k tokenizer on the long teacher prompt, while mapping
            # the student's response IDs via keep_ids for guaranteed 1-to-1 logit alignment.
            t_prompt_orig = list(teacher_tok.encode(t_prompt_str, add_special_tokens=False))
            t_resp_orig = [keep_ids[i] for i in sr_ids]
            seqs.append(t_prompt_orig + t_resp_orig)
            s_prompts.append(sp_ids)
            s_resps.append(sr_ids)
            s_prompt_lens.append(sp_len)
            t_prompt_lens.append(len(t_prompt_orig))

        max_l = max(len(s) for s in seqs)
        inp = torch.zeros((len(seqs), max_l), dtype=torch.long, device=teacher_device)
        att = torch.zeros((len(seqs), max_l), dtype=torch.long, device=teacher_device)
        for b, s in enumerate(seqs):
            inp[b, : len(s)] = torch.tensor(s, dtype=torch.long, device=teacher_device)
            att[b, : len(s)] = 1

        with torch.no_grad():
            pruned_logits_list = _compute_pruned_teacher_logits_batch(
                teacher,
                inner_backbone,
                pruned_w,
                pruned_b,
                keep_ids_t,
                softcap,
                inp,
                att,
                t_prompt_lens,
                [len(r) for r in s_resps],
            )
            for b, pruned_logits in enumerate(pruned_logits_list):
                vals, idxs = torch.topk(pruned_logits, k=topk, dim=-1)
                records.append(
                    {
                        "s_prompt_ids": torch.tensor(s_prompts[b], dtype=torch.int32),
                        "s_resp_ids": torch.tensor(s_resps[b], dtype=torch.int32),
                        "top_ids": idxs.to(torch.uint16).cpu(),
                        "top_vals": vals.clamp(-65500.0, 65500.0).to(torch.float16).cpu(),
                        "task_type": str(batch_rows[b].get("task_type", "tool_call")),
                        "category": str(batch_rows[b].get("category", "unknown")),
                    }
                )
            del pruned_logits_list, inp, att

    del teacher, inner_backbone, lm_head, pruned_w, pruned_b, keep_ids_t
    cleanup_gpu()

    torch.save(records, cache_path)
    mb = cache_path.stat().st_size / (1024 * 1024)
    print(f"  Cached {len(records)} examples -> {cache_path} ({mb:.1f} MiB)")
    return cache_path


def _compute_selective_kd_loss(
    tool_logits: Optional[Any],
    tool_targets: Optional[Any],
    nl_logits: Optional[Any],
    nl_targets: Optional[Any],
    nl_top_ids: Optional[Any],
    nl_top_vals: Optional[Any],
    *,
    temperature: float = 1.5,
    beta: float = 0.5,
    ce_weight: float = 0.3,
) -> Tuple[Any, Dict[str, Any]]:
    """Compute token-weighted Task-Routed Selective Context + Soft-Logit KD loss.

    - ``tool_call`` tokens: 100% hard-label Cross-Entropy (``ce_weight=1.0, jsd_weight=0.0``)
      so a general-chat teacher never corrupts FunctionGemma's custom control tokens
      (``<start_function_call>``=48, ``<end_function_call>``=49,
      ``<start_function_response>``=50, ``<escape>``=52).
    - Non-``tool_call`` tokens (``no_tool``, ``tool_response_synthesis``):
      ``ce_weight * CE + (1 - ce_weight) * Generalized_JSD(T, beta)`` from the
      teacher top-32 cache.

    Handles tool-only and non-tool-only mini-batches without division by zero,
    and never invokes ``generalized_jsd_topk_loss`` on ``tool_call`` tokens.
    """
    import torch.nn.functional as F

    n_tool = int(tool_targets.shape[0]) if tool_targets is not None else 0
    n_nl = int(nl_targets.shape[0]) if nl_targets is not None else 0
    total_tokens = n_tool + n_nl
    if total_tokens <= 0:
        raise ValueError("Selective KD batch contains zero assistant response tokens.")

    total_loss: Optional[Any] = None
    ce_tool_val: Optional[float] = None
    ce_nl_val: Optional[float] = None
    jsd_nl_val: Optional[float] = None

    if n_tool > 0 and tool_logits is not None and tool_targets is not None:
        ce_tool_sum = F.cross_entropy(tool_logits.float(), tool_targets, reduction="sum")
        ce_tool_val = float(ce_tool_sum.item()) / float(n_tool)
        total_loss = ce_tool_sum

    if (
        n_nl > 0
        and nl_logits is not None
        and nl_targets is not None
        and nl_top_ids is not None
        and nl_top_vals is not None
    ):
        ce_nl_sum = F.cross_entropy(nl_logits.float(), nl_targets, reduction="sum")
        jsd_nl_mean = generalized_jsd_topk_loss(
            nl_logits,
            nl_top_ids,
            nl_top_vals,
            temperature=temperature,
            beta=beta,
        )
        jsd_nl_sum = jsd_nl_mean * float(n_nl)
        ce_nl_val = float(ce_nl_sum.item()) / float(n_nl)
        jsd_nl_val = float(jsd_nl_mean.item())
        nl_loss_sum = float(ce_weight) * ce_nl_sum + (1.0 - float(ce_weight)) * jsd_nl_sum
        total_loss = nl_loss_sum if total_loss is None else total_loss + nl_loss_sum

    assert total_loss is not None
    loss = total_loss / float(total_tokens)
    stats: Dict[str, Any] = {
        "n_tool": n_tool,
        "n_nl": n_nl,
        "ce_tool": ce_tool_val,
        "ce_nl": ce_nl_val,
        "jsd_nl": jsd_nl_val,
        "tool_jsd_weight": 0.0,
        "nl_jsd_weight": float(1.0 - float(ce_weight)),
    }
    return loss, stats


def _train_kd_loop(
    model: Any,
    tok: Any,
    records: List[Dict[str, Any]],
    *,
    epochs: int,
    batch_size: int,
    grad_accum: int = 1,
    lr: float,
    temperature: float = 1.5,
    beta: float = 0.5,
    ce_weight: float = 0.3,
    device: str = "cuda",
    desc_prefix: str = "KD",
    progressive_ternary_warmup_epochs: float = 0.0,
) -> None:
    import torch
    from tqdm import tqdm

    def _fmt_mean(vals: Sequence[float], digits: int = 4) -> str:
        return f"{float(np.mean(vals)):.{digits}f}" if vals else "n/a"

    grad_accum = max(1, int(grad_accum))
    records = _balance_kd_records(records, desc_prefix=desc_prefix)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01, betas=(0.9, 0.95))
    micro_steps_per_ep = math.ceil(len(records) / batch_size)
    steps_per_ep = math.ceil(micro_steps_per_ep / grad_accum)
    total_steps = steps_per_ep * epochs
    warmup_steps = max(10, int(0.05 * total_steps))
    alpha_warmup_steps = int(progressive_ternary_warmup_epochs * steps_per_ep)

    def _lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_lambda)
    prev_cache = getattr(model.config, "use_cache", True)
    model.config.use_cache = False
    model.train()
    step = 0
    for ep in range(epochs):
        random.shuffle(records)
        ep_ce_tool: List[float] = []
        ep_ce_nl: List[float] = []
        ep_jsd_nl: List[float] = []
        optimizer.zero_grad(set_to_none=True)
        pbar = tqdm(range(0, len(records), batch_size), desc=f"{desc_prefix} ep{ep+1}/{epochs}")
        for m_idx, i in enumerate(pbar):
            if alpha_warmup_steps > 0:
                alpha = min(1.0, float(step + 1) / float(alpha_warmup_steps))
                set_fake_quant_mode(model, blend_alpha=alpha)

            batch = records[i : i + batch_size]
            seqs = [torch.cat([r["s_prompt_ids"], r["s_resp_ids"]]).long() for r in batch]
            plens = [len(r["s_prompt_ids"]) for r in batch]
            rlens = [len(r["s_resp_ids"]) for r in batch]
            max_l = max(len(s) for s in seqs)

            inp = torch.full((len(batch), max_l), tok.pad_token_id, dtype=torch.long, device=device)
            att = torch.zeros((len(batch), max_l), dtype=torch.long, device=device)
            for b, s in enumerate(seqs):
                inp[b, : len(s)] = s.to(device)
                att[b, : len(s)] = 1

            logits = model(input_ids=inp, attention_mask=att).logits  # (B, max_l, V)

            # Route assistant target tokens by task_type:
            #   - tool_call -> 100% hard-label CE (protects FunctionGemma control tokens 48/49/50/52)
            #   - no_tool / tool_response_synthesis -> ce_weight * CE + (1 - ce_weight) * G-JSD
            tool_s_list: List[torch.Tensor] = []
            tool_tgt_list: List[torch.Tensor] = []
            nl_s_list: List[torch.Tensor] = []
            nl_tgt_list: List[torch.Tensor] = []
            nl_top_id_list: List[torch.Tensor] = []
            nl_top_val_list: List[torch.Tensor] = []
            for b, r in enumerate(batch):
                pl = plens[b]
                rl = rlens[b]
                s_slice = logits[b, pl - 1 : pl - 1 + rl, :]
                tgt_slice = r["s_resp_ids"].long()
                if r.get("task_type") == "tool_call":
                    tool_s_list.append(s_slice)
                    tool_tgt_list.append(tgt_slice)
                else:
                    nl_s_list.append(s_slice)
                    nl_tgt_list.append(tgt_slice)
                    nl_top_id_list.append(r["top_ids"].long())
                    nl_top_val_list.append(r["top_vals"].float())

            tool_s = torch.cat(tool_s_list, dim=0) if tool_s_list else None
            tool_tgt = torch.cat(tool_tgt_list, dim=0).to(device) if tool_tgt_list else None
            nl_s = torch.cat(nl_s_list, dim=0) if nl_s_list else None
            nl_tgt = torch.cat(nl_tgt_list, dim=0).to(device) if nl_tgt_list else None
            nl_t_ids = torch.cat(nl_top_id_list, dim=0).to(device) if nl_top_id_list else None
            nl_t_vals = torch.cat(nl_top_val_list, dim=0).to(device) if nl_top_val_list else None

            loss, loss_stats = _compute_selective_kd_loss(
                tool_s,
                tool_tgt,
                nl_s,
                nl_tgt,
                nl_t_ids,
                nl_t_vals,
                temperature=temperature,
                beta=beta,
                ce_weight=ce_weight,
            )
            if not torch.isfinite(loss):
                raise RuntimeError(
                    f"Non-finite {desc_prefix} loss at ep={ep+1} micro={m_idx}: "
                    f"ce_tool={loss_stats['ce_tool']} ce_nl={loss_stats['ce_nl']} jsd_nl={loss_stats['jsd_nl']}"
                )

            win_start = (m_idx // grad_accum) * grad_accum
            win_len = min(grad_accum, micro_steps_per_ep - win_start)
            (loss / float(win_len)).backward()

            if loss_stats["ce_tool"] is not None:
                ep_ce_tool.append(loss_stats["ce_tool"])
            if loss_stats["ce_nl"] is not None:
                ep_ce_nl.append(loss_stats["ce_nl"])
            if loss_stats["jsd_nl"] is not None:
                ep_jsd_nl.append(loss_stats["jsd_nl"])

            if ((m_idx + 1) % grad_accum == 0) or (m_idx + 1 == micro_steps_per_ep):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                sched.step()
                optimizer.zero_grad(set_to_none=True)
                step += 1
                if step % 20 == 0:
                    pbar.set_postfix(
                        ce_tool=_fmt_mean(ep_ce_tool[-20:], 3),
                        ce_nl=_fmt_mean(ep_ce_nl[-20:], 3),
                        jsd_nl=_fmt_mean(ep_jsd_nl[-20:], 3),
                    )
        print(
            f"  {desc_prefix} ep{ep+1}: ce_tool={_fmt_mean(ep_ce_tool)} "
            f"ce_nl={_fmt_mean(ep_ce_nl)} jsd_nl={_fmt_mean(ep_jsd_nl)}",
            flush=True,
        )
    model.config.use_cache = prev_cache


def run_stage3(args: argparse.Namespace, work_dir: Path, eval_rows: Sequence[Mapping[str, Any]]) -> None:
    import torch
    from transformers import AutoTokenizer  # type: ignore

    print("\n=== STAGE 3: Task-Routed Selective Context + Soft-Logit Distillation (Teacher -> 116M Student) ===")
    in_dir = work_dir / "stage2_sft"
    out_dir = work_dir / "stage3_kd"
    keep_ids = json.loads((work_dir / "stage1_pruned" / "keep_ids.json").read_text(encoding="utf-8"))
    train_rows = load_jsonl(Path(args.data_dir) / "train_curated.jsonl")

    student_tok = AutoTokenizer.from_pretrained(str(in_dir))
    if student_tok.pad_token_id is None:
        student_tok.pad_token_id = 0
    cache_path = _cache_teacher_logits(args, work_dir, train_rows, student_tok, keep_ids)
    records = torch.load(cache_path, weights_only=True)

    model, tok = _load_student(in_dir, device=args.device)
    _train_kd_loop(
        model,
        tok,
        records,
        epochs=args.kd_epochs,
        batch_size=args.train_batch_size,
        grad_accum=args.grad_accum,
        lr=args.kd_lr,
        temperature=1.5,
        beta=0.5,
        ce_weight=0.3,
        device=args.device,
        desc_prefix="S3_SelKD",
    )
    _save_clean_student(model, tok, out_dir)
    shutil.copy2(work_dir / "stage1_pruned" / "keep_ids.json", out_dir / "keep_ids.json")

    ab = load_ablation(work_dir)
    m, _ = evaluate_model(
        model,
        tok,
        eval_rows,
        label="S3_116M_SelectiveKD_BF16",
        batch_size=args.eval_batch_size,
        device=args.device,
    )
    # Preserve any prior naive-KD negative ablation entry (S3_116M_KD_BF16) side-by-side.
    ab["runs"]["S3_116M_SelectiveKD_BF16"] = m
    save_ablation(work_dir, ab)
    del model, records
    cleanup_gpu()


# ---------------------------------------------------------------------------
# Stage 4A (Q4_0 + Q5_S8 QAT) & Stage 4B (I2 Ternary + Q5_S8 QAT)
# ---------------------------------------------------------------------------

def run_stage4a(args: argparse.Namespace, work_dir: Path, eval_rows: Sequence[Mapping[str, Any]]) -> None:
    import torch

    print("\n=== STAGE 4A: Q4_0 + Q5_S8 Hardware-Matched QAT ===")
    in_dir = work_dir / "stage3_kd"
    out_dir = work_dir / "stage4a_q4_0_qat"
    records = torch.load(work_dir / "teacher_top32_cache.pt", weights_only=True)

    model, tok = _load_student(in_dir, device=args.device)
    apply_fake_quant(model, body_weight_mode="q4_0", lm_head_weight_mode="q4_0", act_mode="q5_s8")
    _train_kd_loop(
        model,
        tok,
        records,
        epochs=args.qat_q4_epochs,
        batch_size=args.train_batch_size,
        grad_accum=args.grad_accum,
        lr=args.qat_q4_lr,
        temperature=1.5,
        beta=0.5,
        ce_weight=0.3,
        device=args.device,
        desc_prefix="S4A_Q4_Q5",
    )

    ab = load_ablation(work_dir)
    set_fake_quant_mode(model, act_mode="q8_0", blend_alpha=1.0)
    m_q8, _ = evaluate_model(model, tok, eval_rows, label="S4A_Q4_0_QAT_Q8act", batch_size=args.eval_batch_size, device=args.device)
    ab["runs"]["S4A_Q4_0_QAT_Q8act"] = m_q8

    set_fake_quant_mode(model, act_mode="q5_s8", blend_alpha=1.0)
    m_q5, _ = evaluate_model(model, tok, eval_rows, label="S4A_Q4_0_QAT_Q5act", batch_size=args.eval_batch_size, device=args.device)
    ab["runs"]["S4A_Q4_0_QAT_Q5act"] = m_q5
    save_ablation(work_dir, ab)

    _save_clean_student(model, tok, out_dir, had_fq=True)
    shutil.copy2(work_dir / "stage1_pruned" / "keep_ids.json", out_dir / "keep_ids.json")
    del model, records
    cleanup_gpu()


def run_stage4b(args: argparse.Namespace, work_dir: Path, eval_rows: Sequence[Mapping[str, Any]]) -> None:
    import torch

    print("\n=== STAGE 4B: I2 1.58-bit Ternary + Q5_S8 Hardware-Matched QAT ===")
    in_dir = work_dir / "stage3_kd"
    out_dir = work_dir / "stage4b_i2_qat"
    records = torch.load(work_dir / "teacher_top32_cache.pt", weights_only=True)

    model, tok = _load_student(in_dir, device=args.device)
    apply_fake_quant(model, body_weight_mode="i2", lm_head_weight_mode="q4_0", act_mode="q5_s8")
    _train_kd_loop(
        model,
        tok,
        records,
        epochs=args.qat_i2_epochs,
        batch_size=args.train_batch_size,
        grad_accum=args.grad_accum,
        lr=args.qat_i2_lr,
        temperature=1.5,
        beta=0.5,
        ce_weight=0.3,
        device=args.device,
        desc_prefix="S4B_I2_Q5",
        progressive_ternary_warmup_epochs=0.5,
    )

    ab = load_ablation(work_dir)
    set_fake_quant_mode(model, act_mode="q8_0", blend_alpha=1.0)
    m_q8, _ = evaluate_model(model, tok, eval_rows, label="S4B_I2_QAT_Q8act", batch_size=args.eval_batch_size, device=args.device)
    ab["runs"]["S4B_I2_QAT_Q8act"] = m_q8

    set_fake_quant_mode(model, act_mode="q5_s8", blend_alpha=1.0)
    m_q5, _ = evaluate_model(model, tok, eval_rows, label="S4B_I2_QAT_Q5act", batch_size=args.eval_batch_size, device=args.device)
    ab["runs"]["S4B_I2_QAT_Q5act"] = m_q5
    save_ablation(work_dir, ab)

    _save_clean_student(model, tok, out_dir, had_fq=True)
    shutil.copy2(work_dir / "stage1_pruned" / "keep_ids.json", out_dir / "keep_ids.json")
    del model, records
    cleanup_gpu()


# ---------------------------------------------------------------------------
# Stage 5: On-Policy GRPO / RLVR (both Q4_0 and I2 branches)
# ---------------------------------------------------------------------------

def _token_logprobs(model: Any, inp: Any, att: Any, prompt_len: int, resp_len: int) -> Any:
    import torch.nn.functional as F

    logits = model(input_ids=inp, attention_mask=att, use_cache=False).logits  # (B, L, V)
    shift_logits = logits[:, prompt_len - 1 : prompt_len - 1 + resp_len, :].float()
    targets = inp[:, prompt_len : prompt_len + resp_len]
    log_probs = F.log_softmax(shift_logits, dim=-1)
    return log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)  # (B, resp_len)


def _grpo_microbatch_logprobs(
    model: Any,
    ref_model: Any,
    gen: Any,
    att_full: Any,
    p_len: int,
    r_len: int,
    micro_batch: int,
) -> Tuple[Any, Any]:
    """Compute detached ``old_lp`` and ``ref_lp`` in micro-batches along dim 0."""
    import torch

    total_n = int(gen.shape[0])
    mb = max(1, int(micro_batch))
    old_lp_chunks: List[Any] = []
    ref_lp_chunks: List[Any] = []
    with torch.no_grad():
        for c0 in range(0, total_n, mb):
            c1 = min(c0 + mb, total_n)
            old_lp_chunks.append(_token_logprobs(model, gen[c0:c1], att_full[c0:c1], p_len, r_len).detach())
            ref_lp_chunks.append(_token_logprobs(ref_model, gen[c0:c1], att_full[c0:c1], p_len, r_len).detach())
    old_lp = torch.cat(old_lp_chunks, dim=0)
    ref_lp = torch.cat(ref_lp_chunks, dim=0)
    del old_lp_chunks, ref_lp_chunks
    return old_lp, ref_lp


def _grpo_microbatch_backward(
    model: Any,
    optimizer: Any,
    gen: Any,
    att_full: Any,
    old_lp: Any,
    ref_lp: Any,
    adv_flat: Any,
    resp_mask: Any,
    p_len: int,
    r_len: int,
    *,
    micro_batch: int,
    clip_eps: float = 0.2,
    kl_beta: float = 0.04,
    step_label: str = "grpo",
) -> Tuple[float, float]:
    """Exact micro-batched GRPO clipped PPO + k3 KL forward/backward.

    Normalizes every chunk by the global ``total_denom = resp_mask.sum().clamp(min=1.0)``
    across all ``B * G`` rollouts and accumulates gradients via ``chunk_loss.backward()``,
    matching full-batch loss and gradients exactly while cutting peak activation VRAM.
    """
    import torch

    total_n = int(gen.shape[0])
    mb = max(1, int(micro_batch))
    optimizer.zero_grad(set_to_none=True)
    total_denom = resp_mask.sum().clamp(min=1.0)
    total_denom_val = float(total_denom.item())
    loss_sum = 0.0
    kl_sum = 0.0

    for c0 in range(0, total_n, mb):
        c1 = min(c0 + mb, total_n)
        mask_c = resp_mask[c0:c1]
        if float(mask_c.sum().item()) == 0.0:
            continue
        gen_c = gen[c0:c1]
        att_c = att_full[c0:c1]
        old_lp_c = old_lp[c0:c1]
        ref_lp_c = ref_lp[c0:c1]
        adv_c = adv_flat[c0:c1]

        cur_lp_c = _token_logprobs(model, gen_c, att_c, p_len, r_len)
        ratio = torch.exp((cur_lp_c - old_lp_c).clamp(-10.0, 10.0))
        surr1 = ratio * adv_c
        surr2 = ratio.clamp(1.0 - clip_eps, 1.0 + clip_eps) * adv_c
        policy_obj = torch.minimum(surr1, surr2)

        # Schulman unbiased k3 KL estimator
        log_diff = (ref_lp_c - cur_lp_c).clamp(-10.0, 10.0)
        kl = (torch.exp(log_diff) - log_diff - 1.0).clamp(0.0, 10.0)
        chunk_loss = (-(policy_obj - kl_beta * kl) * mask_c).sum() / total_denom
        if not torch.isfinite(chunk_loss):
            raise RuntimeError(f"Non-finite GRPO loss at {step_label} chunk={c0}:{c1}: {chunk_loss.item()}")

        chunk_loss.backward()
        loss_sum += float(chunk_loss.item())
        kl_sum += float((kl * mask_c).sum().item())
        del cur_lp_c, ratio, surr1, surr2, policy_obj, log_diff, kl, chunk_loss

    return loss_sum, kl_sum / total_denom_val


def _run_grpo_branch(
    *,
    branch_name: str,
    in_dir: Path,
    out_dir: Path,
    body_weight_mode: str,
    rl_rows: Sequence[Mapping[str, Any]],
    args: argparse.Namespace,
    eval_rows: Sequence[Mapping[str, Any]],
) -> Dict[str, Any]:
    import torch
    from tqdm import tqdm

    print(f"\n--- GRPO Branch: {branch_name} ({body_weight_mode} + q5_s8) ---")
    model, tok = _load_student(in_dir, device=args.device)
    ref_model, _ = _load_student(in_dir, device=args.device)
    apply_fake_quant(model, body_weight_mode=body_weight_mode, lm_head_weight_mode="q4_0", act_mode="q5_s8")
    apply_fake_quant(ref_model, body_weight_mode=body_weight_mode, lm_head_weight_mode="q4_0", act_mode="q5_s8")
    ref_model.eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.grpo_lr, weight_decay=0.0, betas=(0.9, 0.95))
    G = args.grpo_group_size
    prompts_per_step = args.grpo_prompts_per_step
    mb = max(1, int(getattr(args, "grpo_micro_batch", 4)))
    clip_eps = 0.2
    kl_beta = 0.04
    eos_ids = [1, 50, 106]
    print(f"  [grpo cfg] prompts_per_step={prompts_per_step} | G={G} | B*G={prompts_per_step*G} | micro_batch={mb}", flush=True)

    pool = list(rl_rows)
    random.shuffle(pool)
    steps = math.ceil(len(pool) / prompts_per_step)
    reward_hist: List[float] = []
    exact_hist: List[float] = []
    kl_hist: List[float] = []

    pbar = tqdm(range(0, len(pool), prompts_per_step), desc=f"GRPO {branch_name}", total=steps)
    for step_idx, start in enumerate(pbar):
        batch_rows = pool[start : start + prompts_per_step]
        tok.padding_side = "left"
        prompt_strs = [
            render_prompt(r["messages"], mode="student", add_generation_prompt=True, include_bos=True)
            for r in batch_rows
        ]
        enc = tok(prompt_strs, return_tensors="pt", padding=True, add_special_tokens=False).to(args.device)
        p_len = enc["input_ids"].shape[1]

        model.eval()
        with torch.no_grad():
            gen = model.generate(
                **enc,
                max_new_tokens=64,
                do_sample=True,
                temperature=0.85,
                top_p=0.95,
                num_return_sequences=G,
                pad_token_id=tok.pad_token_id,
                eos_token_id=eos_ids,
            )
        r_len = gen.shape[1] - p_len
        if r_len <= 0:
            del gen
            continue

        # Score all B * G rollouts with exact deterministic verifier
        B = len(batch_rows)
        rewards = torch.zeros((B, G), dtype=torch.float32, device=args.device)
        resp_mask = torch.zeros((B * G, r_len), dtype=torch.float32, device=args.device)
        att_full = torch.cat(
            [
                enc["attention_mask"].repeat_interleave(G, dim=0),
                torch.ones((B * G, r_len), dtype=enc["attention_mask"].dtype, device=args.device),
            ],
            dim=1,
        )

        for bi in range(B):
            row = batch_rows[bi]
            for gi in range(G):
                idx = bi * G + gi
                seq_ids = gen[idx, p_len:].tolist()
                clean_ids: List[int] = []
                for pos_i, tid in enumerate(seq_ids):
                    resp_mask[idx, pos_i] = 1.0
                    if tid in (0, 1, 106):
                        break
                    clean_ids.append(tid)
                    if tid == 50:
                        break
                text = tok.decode(clean_ids, skip_special_tokens=False).strip()
                sc = grpo_composite_reward(text, row)
                rewards[bi, gi] = float(sc["reward"])
                reward_hist.append(float(sc["reward"]))
                exact_hist.append(1.0 if sc["exact_match"] else 0.0)

        # Group-normalize advantages; skip zero-variance groups
        r_mean = rewards.mean(dim=1, keepdim=True)
        r_std = rewards.std(dim=1, keepdim=True, unbiased=False)
        valid_groups = (r_std.squeeze(-1) > 1e-4)
        if not valid_groups.any():
            del gen, att_full, resp_mask
            continue
        adv = torch.where(r_std > 1e-4, (rewards - r_mean) / (r_std + 1e-6), torch.zeros_like(rewards))
        adv_flat = adv.reshape(B * G, 1).clamp(-4.0, 4.0)

        old_lp, ref_lp = _grpo_microbatch_logprobs(model, ref_model, gen, att_full, p_len, r_len, mb)

        model.train()
        _loss_val, kl_val = _grpo_microbatch_backward(
            model,
            optimizer,
            gen,
            att_full,
            old_lp,
            ref_lp,
            adv_flat,
            resp_mask,
            p_len,
            r_len,
            micro_batch=mb,
            clip_eps=clip_eps,
            kl_beta=kl_beta,
            step_label=f"{branch_name} step={step_idx}",
        )
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        kl_hist.append(kl_val)
        del gen, att_full, old_lp, ref_lp, resp_mask

        if (step_idx + 1) % 25 == 0 or (step_idx + 1) == steps:
            pbar.set_postfix(
                rew=f"{np.mean(reward_hist[-200:]):.3f}",
                ex=f"{np.mean(exact_hist[-200:]):.3f}",
                kl=f"{np.mean(kl_hist[-25:]):.4f}",
            )

    del ref_model
    cleanup_gpu()

    model.config.use_cache = True
    metrics, _ = evaluate_model(
        model,
        tok,
        eval_rows,
        label=branch_name,
        use_fsm=False,
        batch_size=args.eval_batch_size,
        device=args.device,
    )
    _save_clean_student(model, tok, out_dir, had_fq=True)
    shutil.copy2(in_dir / "keep_ids.json", out_dir / "keep_ids.json")
    del model, optimizer
    cleanup_gpu()
    return metrics


def run_stage5(args: argparse.Namespace, work_dir: Path, eval_rows: Sequence[Mapping[str, Any]]) -> None:
    print("\n=== STAGE 5: On-Policy GRPO / RLVR (Both Q4_0 & I2 Ternary Branches) ===")
    rl_rows = load_jsonl(Path(args.data_dir) / "rl_prompts.jsonl")
    if args.max_rl_prompts and args.max_rl_prompts > 0:
        rl_rows = rl_rows[: args.max_rl_prompts]

    ab = load_ablation(work_dir)
    m_q4 = _run_grpo_branch(
        branch_name="S5_Q4_0_GRPO_Q5act",
        in_dir=work_dir / "stage4a_q4_0_qat",
        out_dir=work_dir / "stage5_q4_0_grpo",
        body_weight_mode="q4_0",
        rl_rows=rl_rows,
        args=args,
        eval_rows=eval_rows,
    )
    ab["runs"]["S5_Q4_0_GRPO_Q5act"] = m_q4
    save_ablation(work_dir, ab)
    cleanup_gpu()

    m_i2 = _run_grpo_branch(
        branch_name="S5_I2_GRPO_Q5act",
        in_dir=work_dir / "stage4b_i2_qat",
        out_dir=work_dir / "stage5_i2_grpo",
        body_weight_mode="i2",
        rl_rows=rl_rows,
        args=args,
        eval_rows=eval_rows,
    )
    ab["runs"]["S5_I2_GRPO_Q5act"] = m_i2
    save_ablation(work_dir, ab)


# ---------------------------------------------------------------------------
# Stage 6: FSM Eval, BSCT Exports, Numerical Parity Fixtures & Report
# ---------------------------------------------------------------------------

def _build_parity_fixture(
    model_dir: Path,
    bsct_path: Path,
    body_weight_mode: str,
) -> Dict[str, Any]:
    import torch

    cleanup_gpu()
    tok = BsctBpeTokenizer.from_bsct(bsct_path)
    model, hf_tok = _load_student(model_dir, device="cpu", dtype="fp32")
    apply_fake_quant(model, body_weight_mode=body_weight_mode, lm_head_weight_mode="q4_0", act_mode="q5_s8")
    # Match BSCT_SPEC.md §4 step 1: dequantize embed_tokens rows via Q4_0 before sqrt(hidden_size) scaling
    with torch.no_grad():
        emb_w = model.model.embed_tokens.weight
        emb_w.copy_(fake_quant_weight_q4_0(emb_w))
    model.eval()

    # Short prompt for fast exact pure-NumPy BSCT vs PyTorch CPU logit diff (<2s)
    short_ids = list(hf_tok.encode("<bos><start_of_turn>user\nhi biscuit<end_of_turn>\n<start_of_turn>model\n", add_special_tokens=False))
    with torch.no_grad():
        pt_short = model(input_ids=torch.tensor([short_ids], dtype=torch.long)).logits[0, -1].numpy().astype(np.float32)
    bs_short = bsct_reference_forward(bsct_path, short_ids, act_mode="q5")
    short_diff = np.abs(pt_short - bs_short)
    short_cos = float(np.dot(pt_short, bs_short) / (np.linalg.norm(pt_short) * np.linalg.norm(bs_short) + 1e-12))

    prompts = [
        render_prompt([{"role": "user", "content": "hey biscuit what's up"}], mode="student", add_generation_prompt=True, include_bos=True),
        render_prompt([{"role": "user", "content": "turn the led ring cyan aurora"}], mode="student", add_generation_prompt=True, include_bos=True),
        render_prompt([{"role": "user", "content": "how hot are you running?"}], mode="student", add_generation_prompt=True, include_bos=True),
    ]
    cases: List[Dict[str, Any]] = []
    for idx, p_str in enumerate(prompts):
        token_ids = list(hf_tok.encode(p_str, add_special_tokens=False))
        with torch.no_grad():
            pt_logits = model(input_ids=torch.tensor([token_ids], dtype=torch.long)).logits[0, -1].numpy().astype(np.float32)
            gen_out = model.generate(
                input_ids=torch.tensor([token_ids], dtype=torch.long),
                max_new_tokens=16,
                do_sample=False,
                eos_token_id=[1, 50, 106],
                pad_token_id=0,
            )
        gen_16 = gen_out[0, len(token_ids) :].tolist()
        top10_idx = np.argsort(pt_logits)[-10:][::-1].tolist()
        top10_val = [round(float(pt_logits[i]), 5) for i in top10_idx]

        cases.append(
            {
                "case_idx": idx,
                "prompt_len": len(token_ids),
                "prompt_ids": token_ids,
                "pt_q5_top10_ids": top10_idx,
                "pt_q5_top10_vals": top10_val,
                "pt_q5_greedy_ids": gen_16,
                "pt_q5_greedy_text": tok.decode(gen_16, skip_special_tokens=False),
            }
        )
    del model, hf_tok
    cleanup_gpu()
    return {
        "bsct_file": bsct_path.name,
        "body_quant": body_weight_mode,
        "short_prompt_ids": short_ids,
        "pt_vs_bsct_short_max_abs_diff": round(float(short_diff.max()), 6),
        "pt_vs_bsct_short_mean_abs_diff": round(float(short_diff.mean()), 6),
        "pt_vs_bsct_short_cosine": round(short_cos, 7),
        "short_bsct_top10_ids": np.argsort(bs_short)[-10:][::-1].tolist(),
        "short_bsct_top10_vals": [round(float(bs_short[i]), 5) for i in np.argsort(bs_short)[-10:][::-1]],
        "cases": cases,
    }


def _render_ablation_markdown(ab: Mapping[str, Any], exports: Mapping[str, Any]) -> str:
    lines = [
        "# Project Biscuit 116M — 7-Stage Silicon-to-RL Co-Design Ablation Report",
        "",
        f"Generated: `{dt.datetime.now(dt.timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}`",
        "",
        "| Stage / Model | Size (MiB) | FSM | Reward | Tool Syntax % | Tool Exact % | No-Tool Resist % | FP % | Grounded % | Anti-Slop % | Mean Toks |",
        "|---|---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for key, m in ab.get("runs", {}).items():
        size_mib = "—"
        if "I2" in key and "i2_mib" in exports:
            size_mib = f"{exports['i2_mib']:.1f}"
        elif "Q4" in key and "q4_0_mib" in exports:
            size_mib = f"{exports['q4_0_mib']:.1f}"
        lines.append(
            f"| `{key}` | {size_mib} | {'Yes' if m.get('use_fsm') else 'No'} | "
            f"**{m['composite_reward']:.4f}** | {m['tool_syntax_pct']:.1f}% | "
            f"{m['tool_exact_pct']:.1f}% | {m['notool_resist_pct']:.1f}% | "
            f"{m['notool_fp_pct']:.1f}% | {m['synth_grounded_pct']:.1f}% | "
            f"{m['antislop_brevity_pct']:.1f}% | {m['mean_reply_tokens']:.1f} |"
        )
    lines.extend(["", "## Sample Outputs (Final Q4_0 + GRPO + FSM)", ""])
    for s in ab.get("samples", {}).get("S6_Q4_0_GRPO_FSM", [])[:10]:
        lines.append(f"- **[{s['category']}]** `{s['prompt']}` -> `{s['prediction']}` (r={s['reward']})")
    return "\n".join(lines) + "\n"


def run_stage6(args: argparse.Namespace, work_dir: Path, eval_rows: Sequence[Mapping[str, Any]]) -> None:
    print("\n=== STAGE 6: FSM Eval, BSCT Export, Parity Fixtures & Report ===")
    ab = load_ablation(work_dir)
    q4_dir = work_dir / "stage5_q4_0_grpo"
    i2_dir = work_dir / "stage5_i2_grpo"

    # Evaluate final Q4_0 + GRPO WITH FSM
    m_q4, tok_q4 = _load_student(q4_dir, device=args.device)
    apply_fake_quant(m_q4, body_weight_mode="q4_0", lm_head_weight_mode="q4_0", act_mode="q5_s8")
    met_q4_fsm, sam_q4 = evaluate_model(
        m_q4, tok_q4, eval_rows, label="S6_Q4_0_GRPO_FSM", use_fsm=True,
        batch_size=args.eval_batch_size, device=args.device, save_samples=12,
    )
    ab["runs"]["S6_Q4_0_GRPO_FSM"] = met_q4_fsm
    ab.setdefault("samples", {})["S6_Q4_0_GRPO_FSM"] = sam_q4
    del m_q4
    cleanup_gpu()

    # Evaluate final I2 + GRPO WITH FSM
    m_i2, tok_i2 = _load_student(i2_dir, device=args.device)
    apply_fake_quant(m_i2, body_weight_mode="i2", lm_head_weight_mode="q4_0", act_mode="q5_s8")
    met_i2_fsm, sam_i2 = evaluate_model(
        m_i2, tok_i2, eval_rows, label="S6_I2_GRPO_FSM", use_fsm=True,
        batch_size=args.eval_batch_size, device=args.device, save_samples=12,
    )
    ab["runs"]["S6_I2_GRPO_FSM"] = met_i2_fsm
    ab.setdefault("samples", {})["S6_I2_GRPO_FSM"] = sam_i2
    del m_i2
    cleanup_gpu()

    # Export BOTH .bsct v1 binaries
    q4_bsct = work_dir / "biscuit-116m-q4_0.bsct"
    i2_bsct = work_dir / "biscuit-116m-i2.bsct"
    h_q4 = export_bsct(
        q4_dir, q4_dir / "tokenizer.json", q4_bsct,
        body_quant=QUANT_Q4_0_TILE, lm_head_quant=QUANT_Q4_0_TILE,
        act_quant_default=ACT_Q5_S8, model_name="biscuit-116m-q4_0",
    )
    h_i2 = export_bsct(
        i2_dir, i2_dir / "tokenizer.json", i2_bsct,
        body_quant=QUANT_I2_TILE, lm_head_quant=QUANT_Q4_0_TILE,
        act_quant_default=ACT_Q5_S8, model_name="biscuit-116m-i2",
    )
    exports = {
        "q4_0_path": str(q4_bsct),
        "q4_0_bytes": h_q4["total_bytes"],
        "q4_0_mib": round(h_q4["total_bytes"] / (1024 * 1024), 2),
        "i2_path": str(i2_bsct),
        "i2_bytes": h_i2["total_bytes"],
        "i2_mib": round(h_i2["total_bytes"] / (1024 * 1024), 2),
    }
    print("BSCT exports:", json.dumps(exports, indent=2))
    ab["exports"] = exports

    # Generate numerical parity fixtures for the C NEON engine
    parity = {
        "q4_0": _build_parity_fixture(q4_dir, q4_bsct, "q4_0"),
        "i2": _build_parity_fixture(i2_dir, i2_bsct, "i2"),
    }
    (work_dir / "parity_ref.json").write_text(json.dumps(parity, indent=2), encoding="utf-8")

    save_ablation(work_dir, ab)
    report = _render_ablation_markdown(ab, exports)
    (work_dir / "ablation_report.md").write_text(report, encoding="utf-8")
    print("\n" + report)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Project Biscuit 7-stage H100 post-training & export pipeline.")
    p.add_argument("--stage", default="all", choices=["all", "0", "1", "2", "3", "4a", "4b", "5", "6"])
    p.add_argument("--work-dir", required=True, help="Directory for checkpoints, cache, BSCT exports, and reports")
    p.add_argument("--data-dir", required=True, help="Directory containing train_curated.jsonl and rl_prompts.jsonl")
    p.add_argument("--eval-file", default=str(DEFAULT_EVAL_PATH), help="Held-out eval_400.jsonl path")
    p.add_argument("--student-model", default="unsloth/functiongemma-270m-it")
    p.add_argument("--teacher-model", default="auto", help="HF teacher model ID or 'auto' (3-tier VRAM: 12B BF16 / 12B bnb-4bit / 4B on-the-fly NF4+FP32)")
    p.add_argument("--vocab-size", type=int, default=24576)
    p.add_argument("--max-seq-len", type=int, default=1024)
    p.add_argument("--device", default="cuda")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-eval", type=int, default=0, help="Optional limit for quick smoke testing (0 = all 400)")
    p.add_argument("--eval-batch-size", type=int, default=32)
    p.add_argument("--train-batch-size", type=int, default=16)
    p.add_argument("--grad-accum", type=int, default=1, help="Gradient accumulation steps (auto-bumped to 2 on <20 GiB VRAM)")
    p.add_argument("--teacher-batch-size", type=int, default=8)
    p.add_argument("--sft-epochs", type=int, default=2)
    p.add_argument("--sft-lr", type=float, default=2e-4)
    p.add_argument("--kd-epochs", type=int, default=3)
    p.add_argument("--kd-lr", type=float, default=1e-4)
    p.add_argument("--qat-q4-epochs", type=int, default=2)
    p.add_argument("--qat-q4-lr", type=float, default=5e-5)
    p.add_argument("--qat-i2-epochs", type=int, default=3)
    p.add_argument("--qat-i2-lr", type=float, default=1e-4)
    p.add_argument("--grpo-group-size", type=int, default=8)
    p.add_argument("--grpo-prompts-per-step", type=int, default=4)
    p.add_argument("--grpo-micro-batch", type=int, default=8, help="GRPO logprob/backward micro-batch size (auto-clamped to <=4 on <20 GiB VRAM)")
    p.add_argument("--grpo-lr", type=float, default=1e-5)
    p.add_argument("--max-rl-prompts", type=int, default=0, help="0 = use all rl_prompts.jsonl")
    p.add_argument("--rebuild-cache", action="store_true")
    return p


def _clamp_args_for_vram(args: argparse.Namespace) -> None:
    """Auto-clamp batch sizes on <20 GiB GPUs (e.g. Tesla T4 14.6 GiB) so nothing OOMs."""
    if not str(args.device).startswith("cuda"):
        return
    vram_gib = get_cuda_vram_gib()
    if 0.0 < vram_gib < 20.0:
        old = (args.teacher_batch_size, args.train_batch_size, args.grad_accum, args.eval_batch_size, args.grpo_prompts_per_step, args.grpo_micro_batch)
        args.teacher_batch_size = min(args.teacher_batch_size, 2)
        if args.train_batch_size > 8:
            args.train_batch_size = 8
            args.grad_accum = max(args.grad_accum, 2)
        args.eval_batch_size = min(args.eval_batch_size, 16)
        args.grpo_prompts_per_step = min(args.grpo_prompts_per_step, 2)
        args.grpo_micro_batch = min(args.grpo_micro_batch, 4)
        new = (args.teacher_batch_size, args.train_batch_size, args.grad_accum, args.eval_batch_size, args.grpo_prompts_per_step, args.grpo_micro_batch)
        if new != old:
            print(
                f"  [vram clamp] VRAM={vram_gib:.1f} GiB (<20 GiB): "
                f"teacher_bs={old[0]}->{new[0]}, train_bs={old[1]}->{new[1]}, "
                f"grad_accum={old[2]}->{new[2]} (eff={new[1]*new[2]}), "
                f"eval_bs={old[3]}->{new[3]}, grpo_prompts={old[4]}->{new[4]}, "
                f"grpo_mb={old[5]}->{new[5]}",
                flush=True,
            )


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = build_arg_parser().parse_args(argv)
    _clamp_args_for_vram(args)
    set_seed(args.seed)
    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    eval_rows = load_jsonl(args.eval_file)
    if args.max_eval and args.max_eval > 0:
        eval_rows = eval_rows[: args.max_eval]

    stages = ["0", "1", "2", "3", "4a", "4b", "5", "6"] if args.stage == "all" else [args.stage]
    for st in stages:
        t0 = time.time()
        if st == "0":
            run_stage0(args, work_dir, eval_rows)
        elif st == "1":
            run_stage1(args, work_dir, eval_rows)
        elif st == "2":
            run_stage2(args, work_dir, eval_rows)
        elif st == "3":
            run_stage3(args, work_dir, eval_rows)
        elif st == "4a":
            run_stage4a(args, work_dir, eval_rows)
        elif st == "4b":
            run_stage4b(args, work_dir, eval_rows)
        elif st == "5":
            run_stage5(args, work_dir, eval_rows)
        elif st == "6":
            run_stage6(args, work_dir, eval_rows)
        cleanup_gpu()
        print(f"Stage {st} completed in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
