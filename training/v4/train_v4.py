"""Project Biscuit v4 — A100/H100 5-Stage (+ S3b) W4A5 QAT, Anchored GRPO & Native MTP-1 Pipeline.

Stages (``--stage all|0|1|2|3|3b|4``):
  0   Vocab surgery ``Qwen/Qwen3.5-0.8B`` (248,320 -> 32,768) with geo/proper-noun rescue,
      RETAIN all 15 ``mtp.*`` tensors, empirically probe ``(hidden_source, concat_order)``, baseline eval_v3_100.
  1   Full-param bf16 SFT + frozen pruned teacher KL (lambda=0.12) + MTP-1 aux loss (lambda=0.25).
  2   True W4A5 KL self-distilled QAT (0.3 CE + 0.7 KL T=1.5 + 0.25 MTP-1, default 2 epochs):
        - Weights: exact group-32 Q4_0 STE (in_proj_a/b kept FP16, conv1d FP32)
        - Activations: exact group-32 symmetric A5 [-31, 31] STE matching ``quant_act_q5()``
      Evaluates BOTH A5 (q5) and A8 (q8) side-by-side on locked eval_v3_100!
  3   Anchored Mixed-Domain Verifiable GRPO (2,000 balanced prompts: 32% direct-answer anchors
      w/ -0.8 spurious-tool penalty, 34% Math/Bill-Split, 20% Live-Fact/Officeholder/Superlatives
      web_search, 14% Riddles/AH; default 300 steps) + 10% SFT NLL anchor batch
      + kl_coef=0.05 + strict promotion gate (overall > S2, GeneralQA >= S2 - 5pp, AH >= S2).
  3b  Frozen-backbone MTP-1 W4A5 alignment pass (backbone strictly untouched!) maximizing
      1-step & 3-step speculative draft acceptance.
  4   Qwen35XMLToolFSM eval_v3_100 (A5 & A8) + live MTP-1 3-step acceptance (T=0.0, 0.25)
      + export BSCT v4 (q4_0-mtp1, headq8-mtp1) & BSCT v3-compat + biscuit_v4_primary.tar!
"""

from __future__ import annotations

import argparse
import datetime as _dt
import gc
import json
import math
import random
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
    evaluate_suite_v3,
    grade_eval_v3_case,
    load_eval_v3_100,
)
from training.v3.export_qwen35_bsct import (
    BSCT_ACT_Q5,
    BSCT_ACT_Q8,
    BSCT_KV_Q8_0,
    BSCT_QUANT_Q4_0_TILE,
    BSCT_QUANT_Q8_0_ROW,
    SafetensorsReader,
    build_vocab_table_from_keep,
    prune_qwen35_vocab,
)
from training.v3.qwen35_format_v3 import (
    Qwen35XMLToolFSM,
    TOK_ENDOFTEXT,
    TOK_IM_END,
    format_qwen35_target,
    parse_xml_tool_calls,
    render_qwen35_prompt,
)
from training.v3.train_v3 import (
    _import_qwen35_classes,
    _kl_div_loss,
    _special_eos_ids,
    build_pruned_tokenizer_json,
    cleanup_gpu,
    get_vram_gib,
    load_jsonl,
    load_pruned_tokenizer,
    mirror_to_backup,
    restore_from_backup,
    set_seed,
)
from training.v4.build_dataset_v4 import V4_DATA_DIR
from training.v4.export_qwen35_bsct_v4 import (
    BSCT_VERSION_V3,
    BSCT_VERSION_V4,
    write_bsct_v4_file,
)
from training.v4.mtp_qwen35 import (
    build_torch_mtp1_module,
    compute_mtp_loss,
    extract_backbone_hiddens_and_logits,
    load_torch_mtp1_checkpoint,
    measure_mtp_acceptance,
    probe_mtp_input_convention,
)
from training.v4.vocab_v4 import prune_qwen35_vocab_v4

# ---------------------------------------------------------------------------
# Pure-Python Anchored GRPO Reward & Promotion Gate (unit-testable zero-GPU)
# ---------------------------------------------------------------------------

SPURIOUS_TOOL_PENALTY = -0.8


def grade_grpo_v4_row(pred: str, row: Mapping[str, Any]) -> Dict[str, Any]:
    """Deterministic v4 Anchored GRPO reward.

    Enforces a strict ``-0.8`` penalty for unnecessary tool calls on
    ``anchor_direct`` (GeneralQA / WritingCode) prompts, preventing v3's
    over-calling and GeneralQA collapse!
    """
    raw = (pred or "").strip()
    if bool(row.get("forbid_tool_calls", False)) or str(row.get("rl_bucket", "")) == "anchor_direct":
        parsed = parse_xml_tool_calls(raw)
        if parsed.has_call_markup or parsed.calls:
            return {
                "passed": False,
                "reward": SPURIOUS_TOOL_PENALTY,
                "category": str(row.get("category", "anchor_direct")),
                "reason": "spurious_tool_call_on_anchor",
            }
    return grade_eval_v3_case(raw, row)


def should_promote_v4_grpo(
    s2_report: Mapping[str, Any],
    s3_report: Mapping[str, Any],
    *,
    max_gq_drop_pct: float = 5.0,
    max_ah_drop_pct: float = 0.0,
) -> Tuple[bool, str]:
    """Strict v4 promotion gate: overall must improve, GeneralQA <= 5pp drop, AH >= S2."""
    s2_all = float(s2_report.get("overall_pct", 0.0))
    s3_all = float(s3_report.get("overall_pct", 0.0))
    s2_cats = s2_report.get("category_pct") or {}
    s3_cats = s3_report.get("category_pct") or {}
    s2_gq = float(s2_cats.get("GeneralQA13", 0.0))
    s3_gq = float(s3_cats.get("GeneralQA13", 0.0))
    s2_ah = float(s2_cats.get("AntiHallucination15", 0.0))
    s3_ah = float(s3_cats.get("AntiHallucination15", 0.0))

    if s3_all <= s2_all:
        return False, f"REJECTED: overall {s3_all:.1f}% <= S2 {s2_all:.1f}%"
    if (s2_gq - s3_gq) > max_gq_drop_pct:
        return False, f"REJECTED: GeneralQA13 dropped {s2_gq:.1f}% -> {s3_gq:.1f}% (max drop {max_gq_drop_pct:.1f}pp)"
    if (s2_ah - s3_ah) > max_ah_drop_pct:
        return False, f"REJECTED: AntiHallucination15 dropped {s2_ah:.1f}% -> {s3_ah:.1f}%"
    return (
        True,
        f"PROMOTED: overall {s2_all:.1f}% -> {s3_all:.1f}% (+{s3_all - s2_all:.1f}pp, "
        f"GQ {s2_gq:.1f}% -> {s3_gq:.1f}%, AH {s2_ah:.1f}% -> {s3_ah:.1f}%)",
    )


def assert_a100_gpu(device: str, *, allow_non_a100: bool = False) -> str:
    """Refuse to run training on L4/T4/G4/V100/CPU unless ``--allow-non-a100`` is explicitly set."""
    if allow_non_a100:
        return "override"
    if not str(device).startswith("cuda"):
        raise RuntimeError(f"Refusing non-CUDA device {device!r}; pass --allow-non-a100 to override.")
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA not available; pass --allow-non-a100 to override.")
    gpu_name = torch.cuda.get_device_name(0)
    up = gpu_name.upper()
    if "A100" not in up and "H100" not in up:
        raise RuntimeError(
            f"Detected non-A100/H100 GPU ({gpu_name!r}). Biscuit v4 requires an A100 or H100 unless --allow-non-a100 is set."
        )
    return gpu_name


# ---------------------------------------------------------------------------
# Hardware-Matched W4A5 / W4A8 STE Fake-Quantization (exact C engine parity!)
# ---------------------------------------------------------------------------

def _fake_quant_q4_0_ste(w: Any) -> Any:
    """Exact group-32 symmetric Q4_0 STE matching ``pack_q4_tile_fast``."""
    import torch

    if w.shape[-1] % 32 != 0:
        return w
    orig_shape = w.shape
    wb = w.float().reshape(orig_shape[0], -1, 32)
    amax = wb.abs().amax(dim=-1, keepdim=True)
    d = torch.where(amax > 0.0, amax / 7.0, torch.zeros_like(amax)).to(torch.float16).float()
    safe_d = torch.where(d > 0.0, d, torch.ones_like(d))
    q = torch.where(d > 0.0, torch.round(wb / safe_d).clamp(-8.0, 7.0) * d, torch.zeros_like(wb))
    q = q.reshape(orig_shape).to(w.dtype)
    return w + (q - w).detach()


def _fake_quant_q8_0_ste(w: Any) -> Any:
    """Exact group-32 symmetric Q8_0 STE matching ``pack_q8_row_fast``."""
    import torch

    if w.shape[-1] % 32 != 0:
        return w
    orig_shape = w.shape
    wb = w.float().reshape(orig_shape[0], -1, 32)
    amax = wb.abs().amax(dim=-1, keepdim=True)
    d = torch.where(amax > 0.0, amax / 127.0, torch.zeros_like(amax)).to(torch.float16).float()
    safe_d = torch.where(d > 0.0, d, torch.ones_like(d))
    q = torch.where(d > 0.0, torch.round(wb / safe_d).clamp(-127.0, 127.0) * d, torch.zeros_like(wb))
    q = q.reshape(orig_shape).to(w.dtype)
    return w + (q - w).detach()


def _fake_quant_fp16_ste(w: Any) -> Any:
    import torch

    q = w.to(torch.float16).to(w.dtype)
    return w + (q - w).detach()


def _fake_quant_act_q5_ste(x: Any) -> Any:
    """Exact per-32-block symmetric A5 ``[-31, 31]`` STE matching ``quant_act_q5()`` in ``engine/src/kernels.c``."""
    import torch

    if x.shape[-1] % 32 != 0:
        return x
    orig = x.shape
    xb = x.float().reshape(-1, orig[-1] // 32, 32)
    amax = xb.abs().amax(dim=-1, keepdim=True)
    # NOTE: act_q8_0_t.d in engine/src/kernels.c is FP32 (NOT FP16)!
    d = torch.where(amax > 0.0, amax / 31.0, torch.zeros_like(amax))
    safe_d = torch.where(d > 0.0, d, torch.ones_like(d))
    q = torch.where(d > 0.0, torch.round(xb / safe_d).clamp(-31.0, 31.0) * d, torch.zeros_like(xb))
    q = q.reshape(orig).to(x.dtype)
    return x + (q - x).detach()


def _fake_quant_act_q8_ste(x: Any) -> Any:
    """Exact per-32-block symmetric A8 ``[-127, 127]`` STE matching ``quant_act_q8()``."""
    import torch

    if x.shape[-1] % 32 != 0:
        return x
    orig = x.shape
    xb = x.float().reshape(-1, orig[-1] // 32, 32)
    amax = xb.abs().amax(dim=-1, keepdim=True)
    d = torch.where(amax > 0.0, amax / 127.0, torch.zeros_like(amax))
    safe_d = torch.where(d > 0.0, d, torch.ones_like(d))
    q = torch.where(d > 0.0, torch.round(xb / safe_d).clamp(-127.0, 127.0) * d, torch.zeros_like(xb))
    q = q.reshape(orig).to(x.dtype)
    return x + (q - x).detach()


def _make_fq_linear_cls() -> Any:
    import torch.nn as nn
    import torch.nn.functional as F

    class _FQLinearV4(nn.Module):
        def __init__(self, base: Any, w_mode: str, act_mode: str) -> None:
            super().__init__()
            self.weight = base.weight
            self.bias = getattr(base, "bias", None)
            self.in_features = base.in_features
            self.out_features = base.out_features
            self.w_mode = w_mode
            self.act_mode = act_mode

        def forward(self, x: Any) -> Any:
            import torch

            if self.weight.requires_grad:
                if self.w_mode == "q4_0":
                    w = _fake_quant_q4_0_ste(self.weight)
                elif self.w_mode == "q8_0":
                    w = _fake_quant_q8_0_ste(self.weight)
                elif self.w_mode == "fp16":
                    w = _fake_quant_fp16_ste(self.weight)
                else:
                    w = self.weight
            else:
                with torch.no_grad():
                    if self.w_mode == "q4_0":
                        w = _fake_quant_q4_0_ste(self.weight)
                    elif self.w_mode == "q8_0":
                        w = _fake_quant_q8_0_ste(self.weight)
                    elif self.w_mode == "fp16":
                        w = _fake_quant_fp16_ste(self.weight)
                    else:
                        w = self.weight

            if self.act_mode == "q5":
                xq = _fake_quant_act_q5_ste(x)
            elif self.act_mode == "q8":
                xq = _fake_quant_act_q8_ste(x)
            else:
                xq = x
            if w.dtype != xq.dtype:
                w = w.to(xq.dtype)
            b = self.bias.to(xq.dtype) if (self.bias is not None and self.bias.dtype != xq.dtype) else self.bias
            return F.linear(xq, w, b)

    return _FQLinearV4


def apply_qwen35_fake_quant_v4(
    model: Any,
    *,
    head_mode: str = "q4_0",
    act_mode: str = "q5",
) -> None:
    """Wrap backbone linears with exact BSCT v4 W4A5/W4A8 STE (in_proj_a/b stay FP16!)."""
    import torch.nn as nn

    fq_cls = _make_fq_linear_cls()

    def _wrap(parent: Any, attr: str, w_mode: str, a_mode: str) -> None:
        if not hasattr(parent, attr):
            return
        mod = getattr(parent, attr)
        if hasattr(mod, "w_mode") and hasattr(mod, "act_mode"):
            mod.w_mode = w_mode
            mod.act_mode = a_mode
        elif isinstance(mod, nn.Linear):
            setattr(parent, attr, fq_cls(mod, w_mode, a_mode))

    for layer in model.model.layers:
        if hasattr(layer, "self_attn") and layer.self_attn is not None:
            for attr in ("q_proj", "k_proj", "v_proj", "o_proj"):
                _wrap(layer.self_attn, attr, "q4_0", act_mode)
        if hasattr(layer, "linear_attn") and layer.linear_attn is not None:
            for attr in ("in_proj_qkv", "in_proj_z", "out_proj"):
                _wrap(layer.linear_attn, attr, "q4_0", act_mode)
            for attr in ("in_proj_a", "in_proj_b"):
                _wrap(layer.linear_attn, attr, "fp16", "none")
        for attr in ("gate_proj", "up_proj", "down_proj"):
            _wrap(layer.mlp, attr, "q4_0", act_mode)
    _wrap(model, "lm_head", head_mode, act_mode)


def strip_qwen35_fake_quant_v4(model: Any) -> None:
    """Unwrap backbone ``_FQLinearV4`` modules back to plain ``nn.Linear`` and re-tie head."""
    import torch.nn as nn

    def _unwrap(parent: Any, attr: str) -> None:
        if not hasattr(parent, attr):
            return
        mod = getattr(parent, attr)
        if hasattr(mod, "w_mode") and hasattr(mod, "act_mode"):
            lin = nn.Linear(mod.in_features, mod.out_features, bias=(mod.bias is not None), device="meta")
            lin.weight = mod.weight
            if mod.bias is not None:
                lin.bias = mod.bias
            setattr(parent, attr, lin)

    for layer in model.model.layers:
        if hasattr(layer, "self_attn") and layer.self_attn is not None:
            for attr in ("q_proj", "k_proj", "v_proj", "o_proj"):
                _unwrap(layer.self_attn, attr)
        if hasattr(layer, "linear_attn") and layer.linear_attn is not None:
            for attr in ("in_proj_qkv", "in_proj_z", "out_proj", "in_proj_a", "in_proj_b"):
                _unwrap(layer.linear_attn, attr)
        for attr in ("gate_proj", "up_proj", "down_proj"):
            _unwrap(layer.mlp, attr)
    _unwrap(model, "lm_head")
    if hasattr(model, "tie_weights"):
        model.tie_weights()


def apply_mtp_fake_quant_v4(mtp: Any, *, act_mode: str = "q5") -> None:
    """Wrap all 8 MTP-1 linear layers with exact Q4_0 + A5/A8 STE."""
    import torch.nn as nn

    fq_cls = _make_fq_linear_cls()

    def _wrap(parent: Any, attr: str) -> None:
        mod = getattr(parent, attr)
        if hasattr(mod, "w_mode") and hasattr(mod, "act_mode"):
            mod.w_mode = "q4_0"
            mod.act_mode = act_mode
        elif isinstance(mod, nn.Linear):
            setattr(parent, attr, fq_cls(mod, "q4_0", act_mode))

    _wrap(mtp, "fc")
    lyr = mtp.layers[0]
    for attr in ("q_proj", "k_proj", "v_proj", "o_proj"):
        _wrap(lyr.self_attn, attr)
    for attr in ("gate_proj", "up_proj", "down_proj"):
        _wrap(lyr.mlp, attr)


def strip_mtp_fake_quant_v4(mtp: Any) -> None:
    import torch.nn as nn

    def _unwrap(parent: Any, attr: str) -> None:
        mod = getattr(parent, attr)
        if hasattr(mod, "w_mode") and hasattr(mod, "act_mode"):
            lin = nn.Linear(mod.in_features, mod.out_features, bias=(mod.bias is not None), device="meta")
            lin.weight = mod.weight
            if mod.bias is not None:
                lin.bias = mod.bias
            setattr(parent, attr, lin)

    _unwrap(mtp, "fc")
    lyr = mtp.layers[0]
    for attr in ("q_proj", "k_proj", "v_proj", "o_proj"):
        _unwrap(lyr.self_attn, attr)
    for attr in ("gate_proj", "up_proj", "down_proj"):
        _unwrap(lyr.mlp, attr)


# ---------------------------------------------------------------------------
# Loading / Saving Helpers
# ---------------------------------------------------------------------------

def load_pruned_qwen35_v4(
    model_dir: Path,
    *,
    device: str = "cuda",
    dtype: str = "bfloat16",
    grad_checkpointing: bool = False,
) -> Tuple[Any, Any, Optional[Any]]:
    import torch

    _, Qwen3_5ForCausalLM = _import_qwen35_classes()
    td = torch.bfloat16 if (dtype == "bfloat16" and device != "cpu") else torch.float32
    try:
        model = Qwen3_5ForCausalLM.from_pretrained(str(model_dir), dtype=td, attn_implementation="sdpa")
    except TypeError:
        model = Qwen3_5ForCausalLM.from_pretrained(str(model_dir), torch_dtype=td, attn_implementation="sdpa")
    model.tie_weights()
    model.to(device)
    if grad_checkpointing and hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()
    tok = load_pruned_tokenizer(model_dir)
    mtp = None
    if (Path(model_dir) / "mtp_head.pt").exists() and (Path(model_dir) / "mtp_config.json").exists():
        mtp = load_torch_mtp1_checkpoint(Path(model_dir), device=device, dtype=td)
    return model, tok, mtp


def save_clean_qwen35_v4(model: Any, mtp: Optional[Any], out_dir: Path, *, src_dir: Path) -> None:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    strip_qwen35_fake_quant_v4(model)
    model.config.use_cache = True
    model.save_pretrained(out_dir, safe_serialization=True)
    if mtp is not None:
        strip_mtp_fake_quant_v4(mtp)
        mtp.save_checkpoint(out_dir)
    for aux in ("tokenizer.json", "keep_ids.json", "source_tokenizer.json"):
        sp = src_dir / aux
        if sp.exists() and (out_dir / aux).resolve() != sp.resolve():
            shutil.copy2(sp, out_dir / aux)


def _load_report_v4(work_dir: Path) -> Dict[str, Any]:
    p = work_dir / "eval_v4_report.json"
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))
    return {"stages": {}, "decisions": {}, "exports": {}, "mtp": {}}


def _save_report_v4(work_dir: Path, rep: Mapping[str, Any]) -> None:
    (work_dir / "eval_v4_report.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")


def _tokenize_sft_rows_v4(tok: Any, rows: Sequence[Mapping[str, Any]], max_len: int = 1024) -> List[Tuple[List[int], List[int], bool]]:
    examples: List[Tuple[List[int], List[int], bool]] = []
    for r in rows:
        p_str = render_qwen35_prompt(
            r["messages"], date_iso=r["date_iso"], day_of_week=r["day_of_week"],
            add_generation_prompt=True, thinking_mode="open",
        )
        t_str = format_qwen35_target(r, include_think=True)
        p_ids = list(tok.encode(p_str, add_special_tokens=False))
        r_ids = list(tok.encode(t_str, add_special_tokens=False))
        if not r_ids:
            continue
        if len(p_ids) + len(r_ids) > max_len:
            keep_p = max(64, max_len - len(r_ids))
            p_ids = p_ids[-keep_p:]
        examples.append((p_ids, r_ids, bool(r.get("anchor_kl", False))))
    return examples


def _eval_model_v4(
    model: Any,
    tok: Any,
    eval_rows: Sequence[Mapping[str, Any]],
    *,
    label: str,
    use_fsm: bool = False,
    thinking_mode: str = "open",
    batch_size: int = 16,
    max_new_tokens: int = 160,
    device: str = "cuda",
) -> Dict[str, Any]:
    import torch
    from transformers import LogitsProcessor, LogitsProcessorList

    t0 = time.time()
    model.eval()
    prev_side = tok.padding_side
    tok.padding_side = "left"
    eos_ids = _special_eos_ids(tok)
    stop_set = set(eos_ids)
    base_fsm = Qwen35XMLToolFSM.from_hf_tokenizer(tok, allow_think=(thinking_mode == "open")) if use_fsm else None

    class _BatchXMLFSM(LogitsProcessor):
        def __init__(self, b: int) -> None:
            assert base_fsm is not None
            self.fsms = [base_fsm.clone() for _ in range(b)]
            self.started = False

        def __call__(self, input_ids: Any, scores: Any) -> Any:
            if self.started:
                last = input_ids[:, -1].tolist()
                for i, tid in enumerate(last):
                    self.fsms[i].feed_token(int(tid))
            else:
                self.started = True
            for i, fsm in enumerate(self.fsms):
                fsm.apply_mask(scores[i], inplace=True)
            return scores

    preds: List[str] = []
    for start in range(0, len(eval_rows), batch_size):
        batch = eval_rows[start : start + batch_size]
        prompts = [
            render_qwen35_prompt(
                r["messages"], date_iso=r["date_iso"], day_of_week=r["day_of_week"],
                add_generation_prompt=True, thinking_mode=thinking_mode,
            )
            for r in batch
        ]
        enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(device)
        in_len = enc["input_ids"].shape[1]
        gen_kw: Dict[str, Any] = {
            "max_new_tokens": max_new_tokens,
            "do_sample": False,
            "use_cache": True,
            "pad_token_id": tok.pad_token_id,
            "eos_token_id": eos_ids,
        }
        if base_fsm is not None:
            gen_kw["logits_processor"] = LogitsProcessorList([_BatchXMLFSM(len(batch))])
        with torch.no_grad():
            out = model.generate(**enc, **gen_kw)
        for seq in out[:, in_len:]:
            clean: List[int] = []
            for tid in seq.tolist():
                if tid in stop_set or tid == tok.pad_token_id:
                    break
                clean.append(int(tid))
            preds.append(tok.decode(clean, skip_special_tokens=False).strip())

    tok.padding_side = prev_side
    rep = evaluate_suite_v3(eval_rows, preds, label=label)
    rep["use_fsm"] = use_fsm
    rep["thinking_mode"] = thinking_mode
    rep["eval_seconds"] = round(time.time() - t0, 2)
    print(f"  [{label}] overall={rep['overall_pct']:.1f}% ({rep['passed']}/100) | cats={rep['category_counts']} | {rep['eval_seconds']}s", flush=True)
    return rep


def _make_length_bucketed_batches(
    examples: Sequence[Tuple[List[int], List[int], bool]],
    batch_size: int,
    *,
    pool_mult: int = 32,
) -> List[List[Tuple[List[int], List[int], bool]]]:
    """Shuffle globally, sort inside local pools by sequence length, and shuffle micro-batches."""
    items = list(examples)
    random.shuffle(items)
    bs = max(1, batch_size)
    pool_sz = max(bs, bs * pool_mult)
    batches: List[List[Tuple[List[int], List[int], bool]]] = []
    for p0 in range(0, len(items), pool_sz):
        pool = items[p0 : p0 + pool_sz]
        pool.sort(key=lambda ex: len(ex[0]) + len(ex[1]))
        for b0 in range(0, len(pool), bs):
            batches.append(pool[b0 : b0 + bs])
    random.shuffle(batches)
    return batches


def _compute_batch_mtp_loss(
    mtp: Any,
    backbone: Any,
    selected_h: Any,
    base_logits: Any,
    embeds: Any,
    att: Any,
    batch: Sequence[Tuple[List[int], List[int], bool]],
    device: str,
) -> Tuple[Optional[Any], Dict[str, float]]:
    """Compute aligned MTP-1 KL+CE loss on response tokens ``y_{t+2}``.

    Slices response-token hidden states BEFORE projecting through ``backbone.lm_head``
    to eliminate ~85% of MTP lm_head FLOPs and logits VRAM on prompt/pad tokens.
    """
    import torch

    max_l = selected_h.shape[1]
    if max_l < 3:
        return None, {"mtp_loss": 0.0, "mtp_kl": 0.0, "mtp_ce": 0.0}
    m_h = mtp(
        selected_h[:, :-2, :],
        embeds[:, 1:-1, :],
        attention_mask=att[:, 1:-1],
        lm_head=None,
    )["hidden_states"]

    h_sl, b_sl, tg_sl = [], [], []
    for b, (p_ids, r_ids, _) in enumerate(batch):
        pl, rl = len(p_ids), len(r_ids)
        j0 = 0 if pl >= 2 else 1
        if j0 >= rl:
            continue
        t_start = pl - 2 + j0
        t_end = pl - 2 + rl
        if t_end > m_h.shape[1]:
            t_end = m_h.shape[1]
        n = t_end - t_start
        if n <= 0:
            continue
        h_sl.append(m_h[b, t_start:t_end, :])
        b_sl.append(base_logits[b, t_start + 1 : t_end + 1, :])
        tg_sl.append(torch.tensor(r_ids[j0 : j0 + n], dtype=torch.long, device=device))
    if not h_sl:
        return None, {"mtp_loss": 0.0, "mtp_kl": 0.0, "mtp_ce": 0.0}
    m_logits = backbone.lm_head(torch.cat(h_sl, dim=0))
    return compute_mtp_loss(
        m_logits,
        torch.cat(b_sl, dim=0),
        torch.cat(tg_sl, dim=0),
        kl_weight=0.5,
        ce_weight=0.5,
        temperature=1.0,
    )


# ---------------------------------------------------------------------------
# Stage 0: Vocab Surgery + Retain MTP-1 + Probe Convention + Baseline Eval
# ---------------------------------------------------------------------------

def run_stage0(args: argparse.Namespace, work_dir: Path, eval_rows: Sequence[Mapping[str, Any]]) -> None:
    import torch
    from huggingface_hub import snapshot_download

    print(f"\n=== STAGE 0 (v4): Qwen3.5-0.8B Pruning -> {args.vocab_size} + RETAIN Native MTP-1 ===", flush=True)
    raw_dir = Path(args.base_model) if Path(args.base_model).exists() else Path(snapshot_download(args.base_model))
    out_dir = work_dir / "stage0_pruned"
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg_raw = json.loads((raw_dir / "config.json").read_text(encoding="utf-8"))
    tcfg = dict(cfg_raw["text_config"])
    tok_json = json.loads((raw_dir / "tokenizer.json").read_text(encoding="utf-8"))
    keep_ids, vocab_stats = prune_qwen35_vocab_v4(
        tok_json, target_vocab_size=args.vocab_size, multilingual_reserve=args.multilingual_reserve,
    )
    geo_rescue = vocab_stats.get("v4_geo_rescue") or {}
    print(
        f"  [vocab-v4] kept={len(keep_ids)} | rescued_geo_proper={geo_rescue.get('rescued_count', 0)} "
        f"(ancestors={geo_rescue.get('ancestors_added', 0)}, evicted={geo_rescue.get('evicted_count', 0)}, "
        f"missing_after={geo_rescue.get('missing_after_count', 0)})",
        flush=True,
    )
    pruned_tok_json, sp_map = build_pruned_tokenizer_json(tok_json, keep_ids)
    (out_dir / "tokenizer.json").write_text(json.dumps(pruned_tok_json, ensure_ascii=False), encoding="utf-8")
    (out_dir / "keep_ids.json").write_text(
        json.dumps({"keep_ids": keep_ids, "special_token_map": sp_map, "vocab_stats": vocab_stats}, indent=2),
        encoding="utf-8",
    )
    (out_dir / "source_tokenizer.json").write_text(json.dumps(tok_json, ensure_ascii=False), encoding="utf-8")

    tcfg["vocab_size"] = len(keep_ids)
    tcfg["tie_word_embeddings"] = True
    tcfg["eos_token_id"] = sp_map[TOK_ENDOFTEXT]
    tcfg["pad_token_id"] = sp_map[TOK_ENDOFTEXT]
    tcfg["dtype"] = "bfloat16"
    tcfg["use_cache"] = True

    Qwen3_5TextConfig, Qwen3_5ForCausalLM = _import_qwen35_classes()
    text_cfg = Qwen3_5TextConfig(**tcfg)
    text_cfg._attn_implementation = "sdpa"
    model = Qwen3_5ForCausalLM(text_cfg).to(dtype=torch.bfloat16)

    keep_arr = np.array(keep_ids, dtype=np.int64)
    loaded_backbone = 0
    with SafetensorsReader(raw_dir) as r:
        src_keys = set(r.keys())
        emb_full = r.get_f32("model.language_model.embed_tokens.weight")
        emb_p = np.zeros((len(keep_ids), int(tcfg["hidden_size"])), dtype=np.float32)
        valid = keep_arr < emb_full.shape[0]
        emb_p[valid] = emb_full[keep_arr[valid]]
        with torch.no_grad():
            model.model.embed_tokens.weight.copy_(torch.from_numpy(emb_p).to(dtype=torch.bfloat16))
        loaded_backbone += 1

        for name, param in model.named_parameters():
            if name in ("model.embed_tokens.weight", "lm_head.weight"):
                continue
            src_name = f"model.language_model.{name[len('model.'):]}" if name.startswith("model.") else f"model.language_model.{name}"
            if src_name not in src_keys:
                raise KeyError(f"Missing backbone key {src_name!r} for {name!r}")
            arr = r.get_f32(src_name)
            with torch.no_grad():
                param.copy_(torch.from_numpy(arr).to(dtype=torch.bfloat16))
            loaded_backbone += 1

    model.tie_weights()
    assert model.lm_head.weight.data_ptr() == model.model.embed_tokens.weight.data_ptr()
    model.save_pretrained(out_dir, safe_serialization=True)

    # Retain ALL 15 native MTP-1 tensors!
    mtp = build_torch_mtp1_module(tcfg, hidden_source="post_final_norm", concat_order="emb_hid").to(dtype=torch.bfloat16)
    loaded_mtp = mtp.load_from_hf_safetensors(raw_dir, dtype=torch.bfloat16)
    assert loaded_mtp == 15, f"expected 15 MTP-1 tensors, got {loaded_mtp}"

    # Probe exact (hidden_source, concat_order) empirically on real Stage 0 weights!
    tok = load_pruned_tokenizer(out_dir)
    model.to(args.device)
    mtp.to(args.device)
    probe_texts = [
        render_qwen35_prompt(r["messages"], date_iso=r["date_iso"], day_of_week=r["day_of_week"], thinking_mode="open")
        + "Sure, let's verify that cleanly.<|im_end|>"
        for r in eval_rows[:4]
    ]
    enc_p = tok(probe_texts, return_tensors="pt", padding=True, truncation=True, max_length=256, add_special_tokens=False).to(args.device)
    probe_res = probe_mtp_input_convention(model, mtp, enc_p["input_ids"], enc_p["attention_mask"])
    print(f"  [MTP-1 probe] {json.dumps(probe_res)}", flush=True)
    mtp.save_checkpoint(out_dir)

    rep = _load_report_v4(work_dir)
    rep["stage0_summary"] = {
        "backbone_params": sum(p.numel() for p in model.parameters()),
        "mtp1_params": sum(p.numel() for p in mtp.parameters()),
        "tensors_loaded_backbone": loaded_backbone,
        "tensors_loaded_mtp1": loaded_mtp,
        "vocab_size": len(keep_ids),
        "vocab_geo_rescued_count": int(geo_rescue.get("rescued_count", 0)),
        "special_token_map": sp_map,
        "mtp_probe": probe_res,
    }
    del mtp
    cleanup_gpu()
    if not args.skip_s0_eval:
        rep["stages"]["S0_Pruned_Base"] = _eval_model_v4(
            model, tok, eval_rows, label="S0_Pruned_Base", batch_size=args.eval_batch_size, device=args.device,
        )
    del model
    cleanup_gpu()
    _save_report_v4(work_dir, rep)
    backup_dir = Path(args.backup_dir) if args.backup_dir else None
    mirror_to_backup(out_dir, work_dir, backup_dir)
    mirror_to_backup(work_dir / "eval_v4_report.json", work_dir, backup_dir)


# ---------------------------------------------------------------------------
# Stage 1: Full-Param bf16 SFT + Frozen Teacher KL + MTP-1 Co-Training
# ---------------------------------------------------------------------------

def run_stage1(args: argparse.Namespace, work_dir: Path, eval_rows: Sequence[Mapping[str, Any]]) -> None:
    import torch
    import torch.nn.functional as F

    in_dir = work_dir / "stage0_pruned"
    out_dir = work_dir / "stage1_sft_kl"
    train_name = "train_v4_offline.jsonl" if args.offline_data else "train_v4.jsonl"
    train_rows = load_jsonl(Path(args.data_dir) / train_name)
    print(f"\n=== STAGE 1 (v4): bf16 SFT + KL(λ={args.sft_kl_lambda}) + MTP-1(λ={args.lambda_mtp}) n={len(train_rows)} ===", flush=True)

    model, tok, mtp = load_pruned_qwen35_v4(in_dir, device=args.device, dtype="bfloat16", grad_checkpointing=args.grad_checkpointing)
    assert mtp is not None, "stage0_pruned missing mtp_head.pt!"
    ref_model, _, _ = load_pruned_qwen35_v4(in_dir, device=args.device, dtype="bfloat16")
    ref_model.eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)

    examples = _tokenize_sft_rows_v4(tok, train_rows, max_len=args.max_seq_len)
    params = list(model.parameters()) + list(mtp.parameters())
    opt = torch.optim.AdamW(params, lr=args.sft_lr, weight_decay=0.01, betas=(0.9, 0.95))
    bs, ga = args.train_batch_size, max(1, args.grad_accum)
    micro_per_ep = math.ceil(len(examples) / bs)
    total_steps = math.ceil(micro_per_ep / ga) * args.sft_epochs
    warm = max(10, int(0.05 * total_steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: float(s + 1) / warm if s < warm else 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * (s - warm) / max(1, total_steps - warm)))
    )

    model.config.use_cache = False
    model.train()
    mtp.train()
    for ep in range(args.sft_epochs):
        batches = _make_length_bucketed_batches(examples, bs)
        ce_hist, kl_hist, mtp_hist = [], [], []
        opt.zero_grad(set_to_none=True)
        for m_idx, batch in enumerate(batches):
            max_l = max(len(p) + len(r) for p, r, _ in batch)
            inp = torch.full((len(batch), max_l), tok.pad_token_id, dtype=torch.long, device=args.device)
            att = torch.zeros((len(batch), max_l), dtype=torch.long, device=args.device)
            for b, (p_ids, r_ids, _) in enumerate(batch):
                seq = p_ids + r_ids
                inp[b, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=args.device)
                att[b, : len(seq)] = 1

            sel_h, s_logits, embeds = extract_backbone_hiddens_and_logits(
                model, inp, att, hidden_source=mtp.hidden_source,
            )
            ce_sl, ce_tg, kl_idx = [], [], []
            for b, (p_ids, r_ids, anchor) in enumerate(batch):
                pl, rl = len(p_ids), len(r_ids)
                ce_sl.append(s_logits[b, pl - 1 : pl - 1 + rl, :])
                ce_tg.append(torch.tensor(r_ids, dtype=torch.long, device=args.device))
                if anchor and args.sft_kl_lambda > 0.0:
                    kl_idx.append(b)
            ce_loss = F.cross_entropy(torch.cat(ce_sl, dim=0).float(), torch.cat(ce_tg, dim=0))
            loss = ce_loss
            if kl_idx:
                with torch.no_grad():
                    r_logits = ref_model(input_ids=inp[kl_idx], attention_mask=att[kl_idx], use_cache=False).logits
                ks, kr = [], []
                for li, b in enumerate(kl_idx):
                    pl, rl = len(batch[b][0]), len(batch[b][1])
                    ks.append(s_logits[b, pl - 1 : pl - 1 + rl, :])
                    kr.append(r_logits[li, pl - 1 : pl - 1 + rl, :])
                kl_loss = _kl_div_loss(torch.cat(ks, dim=0), torch.cat(kr, dim=0), temperature=1.0)
                loss = loss + args.sft_kl_lambda * kl_loss
                kl_hist.append(float(kl_loss.item()))
                del r_logits

            if args.lambda_mtp > 0.0:
                mtp_loss, mtp_m = _compute_batch_mtp_loss(mtp, model, sel_h, s_logits, embeds, att, batch, args.device)
                if mtp_loss is not None:
                    loss = loss + args.lambda_mtp * mtp_loss
                    mtp_hist.append(mtp_m["mtp_loss"])

            win = min(ga, micro_per_ep - (m_idx // ga) * ga)
            (loss / float(win)).backward()
            ce_hist.append(float(ce_loss.item()))
            if ((m_idx + 1) % ga == 0) or (m_idx + 1 == micro_per_ep):
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
        print(
            f"  S1 ep{ep+1}/{args.sft_epochs}: ce={np.mean(ce_hist):.4f} "
            f"kl={np.mean(kl_hist) if kl_hist else 0.0:.4f} mtp={np.mean(mtp_hist) if mtp_hist else 0.0:.4f}",
            flush=True,
        )

    del ref_model, opt, sched
    cleanup_gpu()
    save_clean_qwen35_v4(model, mtp, out_dir, src_dir=in_dir)
    rep = _load_report_v4(work_dir)
    rep["stages"]["S1_SFT_BF16_KL"] = _eval_model_v4(
        model, tok, eval_rows, label="S1_SFT_BF16_KL", batch_size=args.eval_batch_size, device=args.device,
    )
    _save_report_v4(work_dir, rep)
    backup_dir = Path(args.backup_dir) if args.backup_dir else None
    mirror_to_backup(out_dir, work_dir, backup_dir)
    mirror_to_backup(work_dir / "eval_v4_report.json", work_dir, backup_dir)
    del model, mtp
    cleanup_gpu()


# ---------------------------------------------------------------------------
# Stage 2: True W4A5 KL Self-Distilled QAT + MTP-1 QAT (eval A5 vs A8!)
# ---------------------------------------------------------------------------

def run_stage2(args: argparse.Namespace, work_dir: Path, eval_rows: Sequence[Mapping[str, Any]]) -> None:
    import torch
    import torch.nn.functional as F

    in_dir = work_dir / "stage1_sft_kl"
    out_dir = work_dir / "stage2_qat"
    train_name = "train_v4_offline.jsonl" if args.offline_data else "train_v4.jsonl"
    train_rows = load_jsonl(Path(args.data_dir) / train_name)
    print(f"\n=== STAGE 2 (v4): True W4A5 KL Self-Distilled QAT (0.3 CE + 0.7 KL T=1.5 + MTP-1 λ={args.lambda_mtp}) ===", flush=True)

    model, tok, mtp = load_pruned_qwen35_v4(in_dir, device=args.device, dtype="bfloat16", grad_checkpointing=args.grad_checkpointing)
    assert mtp is not None
    teacher, _, _ = load_pruned_qwen35_v4(in_dir, device=args.device, dtype="bfloat16")
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    apply_qwen35_fake_quant_v4(model, head_mode="q4_0", act_mode="q5")
    apply_mtp_fake_quant_v4(mtp, act_mode="q5")

    examples = _tokenize_sft_rows_v4(tok, train_rows, max_len=args.max_seq_len)
    params = list(model.parameters()) + list(mtp.parameters())
    opt = torch.optim.AdamW(params, lr=args.qat_lr, weight_decay=0.01, betas=(0.9, 0.95))
    bs, ga = args.train_batch_size, max(1, args.grad_accum)
    micro_per_ep = math.ceil(len(examples) / bs)
    total_steps = math.ceil(micro_per_ep / ga) * args.qat_epochs
    warm = max(8, int(0.05 * total_steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: float(s + 1) / warm if s < warm else 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * (s - warm) / max(1, total_steps - warm)))
    )

    model.config.use_cache = False
    model.train()
    mtp.train()
    for ep in range(args.qat_epochs):
        batches = _make_length_bucketed_batches(examples, bs)
        l_hist, mtp_hist = [], []
        opt.zero_grad(set_to_none=True)
        for m_idx, batch in enumerate(batches):
            max_l = max(len(p) + len(r) for p, r, _ in batch)
            inp = torch.full((len(batch), max_l), tok.pad_token_id, dtype=torch.long, device=args.device)
            att = torch.zeros((len(batch), max_l), dtype=torch.long, device=args.device)
            for b, (p_ids, r_ids, _) in enumerate(batch):
                seq = p_ids + r_ids
                inp[b, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=args.device)
                att[b, : len(seq)] = 1

            sel_h, s_logits, embeds = extract_backbone_hiddens_and_logits(
                model, inp, att, hidden_source=mtp.hidden_source,
            )
            with torch.no_grad():
                t_logits = teacher(input_ids=inp, attention_mask=att, use_cache=False).logits
            s_sl, t_sl, tg_sl = [], [], []
            for b, (p_ids, r_ids, _) in enumerate(batch):
                pl, rl = len(p_ids), len(r_ids)
                s_sl.append(s_logits[b, pl - 1 : pl - 1 + rl, :])
                t_sl.append(t_logits[b, pl - 1 : pl - 1 + rl, :])
                tg_sl.append(torch.tensor(r_ids, dtype=torch.long, device=args.device))
            s_cat = torch.cat(s_sl, dim=0)
            t_cat = torch.cat(t_sl, dim=0)
            tg_cat = torch.cat(tg_sl, dim=0)
            loss = 0.3 * F.cross_entropy(s_cat.float(), tg_cat) + 0.7 * _kl_div_loss(s_cat, t_cat, temperature=1.5)
            del t_logits

            if args.lambda_mtp > 0.0:
                mtp_loss, mtp_m = _compute_batch_mtp_loss(mtp, model, sel_h, s_logits, embeds, att, batch, args.device)
                if mtp_loss is not None:
                    loss = loss + args.lambda_mtp * mtp_loss
                    mtp_hist.append(mtp_m["mtp_loss"])

            win = min(ga, micro_per_ep - (m_idx // ga) * ga)
            (loss / float(win)).backward()
            l_hist.append(float(loss.item()))
            if ((m_idx + 1) % ga == 0) or (m_idx + 1 == micro_per_ep):
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
        print(
            f"  S2 W4A5 QAT ep{ep+1}/{args.qat_epochs}: loss={np.mean(l_hist):.4f} "
            f"mtp={np.mean(mtp_hist) if mtp_hist else 0.0:.4f}",
            flush=True,
        )

    del teacher, opt, sched
    cleanup_gpu()

    rep = _load_report_v4(work_dir)
    # Evaluate BOTH A5 (q5) and A8 (q8) side-by-side!
    apply_qwen35_fake_quant_v4(model, head_mode="q4_0", act_mode="q5")
    rep["stages"]["S2_QAT_W4A5"] = _eval_model_v4(
        model, tok, eval_rows, label="S2_QAT_W4A5", batch_size=args.eval_batch_size, device=args.device,
    )
    apply_qwen35_fake_quant_v4(model, head_mode="q4_0", act_mode="q8")
    rep["stages"]["S2_QAT_W4A8"] = _eval_model_v4(
        model, tok, eval_rows, label="S2_QAT_W4A8", batch_size=args.eval_batch_size, device=args.device,
    )
    _save_report_v4(work_dir, rep)

    save_clean_qwen35_v4(model, mtp, out_dir, src_dir=in_dir)
    backup_dir = Path(args.backup_dir) if args.backup_dir else None
    mirror_to_backup(out_dir, work_dir, backup_dir)
    mirror_to_backup(work_dir / "eval_v4_report.json", work_dir, backup_dir)
    del model, mtp
    cleanup_gpu()


# ---------------------------------------------------------------------------
# Stage 3: Anchored Mixed-Domain Verifiable GRPO (W4A5 + 10% SFT Anchor!)
# ---------------------------------------------------------------------------

def _seq_logprobs(model: Any, inp: Any, att: Any, p_len: int, r_len: int) -> Any:
    import torch.nn.functional as F

    logits = model(input_ids=inp, attention_mask=att, use_cache=False).logits
    sl = logits[:, p_len - 1 : p_len - 1 + r_len, :].float()
    tgt = inp[:, p_len : p_len + r_len]
    return F.log_softmax(sl, dim=-1).gather(-1, tgt.unsqueeze(-1)).squeeze(-1)


def _grpo_k3_loss(cur_lp: Any, old_lp: Any, ref_lp: Any, adv: Any, mask: Any, clip_eps: float = 0.2, kl_beta: float = 0.05) -> Any:
    import torch

    ratio = torch.exp((cur_lp - old_lp).clamp(-10.0, 10.0))
    clipped = ratio.clamp(1.0 - clip_eps, 1.0 + clip_eps)
    pg_loss = -torch.minimum(ratio * adv, clipped * adv)
    log_diff = (ref_lp - cur_lp).clamp(-10.0, 10.0)
    kl_k3 = (torch.exp(log_diff) - log_diff - 1.0).clamp(0.0, 10.0)
    denom = mask.sum().clamp(min=1.0)
    return ((pg_loss + kl_beta * kl_k3) * mask).sum() / denom


def run_stage3(args: argparse.Namespace, work_dir: Path, eval_rows: Sequence[Mapping[str, Any]]) -> None:
    import torch
    import torch.nn.functional as F

    in_dir = work_dir / "stage2_qat"
    out_dir = work_dir / "stage3_grpo"
    rl_rows = load_jsonl(Path(args.data_dir) / "rl_prompts_v4.jsonl")
    anchor_rows = load_jsonl(Path(args.data_dir) / "sft_anchor_v4.jsonl")
    random.shuffle(rl_rows)
    G = args.grpo_group_size
    pps = args.grpo_prompts_per_step
    mb = max(1, args.grpo_micro_batch)
    n_steps = min(args.grpo_steps, math.ceil(len(rl_rows) / pps))
    print(
        f"\n=== STAGE 3 (v4): Anchored W4A5 GRPO (steps={n_steps}, G={G}, kl={args.grpo_kl_coef}, "
        f"sft_anchor={args.sft_anchor_coef}, pool={len(rl_rows)}, anchor={len(anchor_rows)}) ===",
        flush=True,
    )

    # Support clean mid-stage resume from stage3_grpo_latest (ref_model ALWAYS stays stage2_qat!)
    latest_dir = work_dir / "stage3_grpo_latest"
    start_step = 0
    load_model_dir = in_dir
    if args.resume and (latest_dir / "mtp_head.pt").exists() and (latest_dir / "grpo_step.json").exists():
        try:
            meta = json.loads((latest_dir / "grpo_step.json").read_text(encoding="utf-8"))
            resumed = int(meta.get("step", 0))
            if 0 < resumed < n_steps:
                start_step = resumed
                load_model_dir = latest_dir
                print(f"  [S3 resume] resuming model from {latest_dir.name} at step {start_step}/{n_steps}", flush=True)
        except Exception as exc:
            print(f"  [S3 resume] warning ignoring {latest_dir}: {exc}", flush=True)

    model, tok, mtp = load_pruned_qwen35_v4(load_model_dir, device=args.device, dtype="bfloat16", grad_checkpointing=args.grad_checkpointing)
    ref_model, _, _ = load_pruned_qwen35_v4(in_dir, device=args.device, dtype="bfloat16")
    apply_qwen35_fake_quant_v4(model, head_mode="q4_0", act_mode="q5")
    apply_qwen35_fake_quant_v4(ref_model, head_mode="q4_0", act_mode="q5")
    ref_model.eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)

    anchor_examples = _tokenize_sft_rows_v4(tok, anchor_rows, max_len=args.max_seq_len)
    opt = torch.optim.AdamW(model.parameters(), lr=args.grpo_lr, weight_decay=0.0, betas=(0.9, 0.95))
    eos_ids = _special_eos_ids(tok)
    stop_set = set(eos_ids)
    rew_hist: List[float] = []
    anc_ptr = (start_step * max(1, args.sft_anchor_batch_size)) % max(1, len(anchor_examples)) if anchor_examples else 0

    for step in range(start_step, n_steps):
        batch = rl_rows[step * pps : (step + 1) * pps]
        if not batch:
            break
        tok.padding_side = "left"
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
        r_len = gen.shape[1] - p_len
        if r_len <= 0:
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
                old_lp = torch.cat([_seq_logprobs(model, gen[c0 : c0 + mb], att_full[c0 : c0 + mb], p_len, r_len) for c0 in range(0, B * G, mb)], dim=0)
                ref_lp = torch.cat([_seq_logprobs(ref_model, gen[c0 : c0 + mb], att_full[c0 : c0 + mb], p_len, r_len) for c0 in range(0, B * G, mb)], dim=0)
            denom = resp_mask.sum().clamp(min=1.0)
            for c0 in range(0, B * G, mb):
                c1 = min(c0 + mb, B * G)
                mc = resp_mask[c0:c1]
                if float(mc.sum().item()) == 0.0:
                    continue
                cur_lp = _seq_logprobs(model, gen[c0:c1], att_full[c0:c1], p_len, r_len)
                loss_c = _grpo_k3_loss(cur_lp, old_lp[c0:c1], ref_lp[c0:c1], adv_flat[c0:c1], mc, clip_eps=0.2, kl_beta=args.grpo_kl_coef)
                (loss_c * (mc.sum() / denom)).backward()
                did_backward = True
            del old_lp, ref_lp

        # 10% SFT NLL anchor batch (prevents GeneralQA / WritingCode catastrophic forgetting!)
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
            a_logits = model(input_ids=ainp, attention_mask=aatt, use_cache=False).logits
            asl, atg = [], []
            for b, (p_ids, r_ids, _) in enumerate(ab):
                pl, rl = len(p_ids), len(r_ids)
                asl.append(a_logits[b, pl - 1 : pl - 1 + rl, :])
                atg.append(torch.tensor(r_ids, dtype=torch.long, device=args.device))
            anc_loss = F.cross_entropy(torch.cat(asl, dim=0).float(), torch.cat(atg, dim=0))
            (args.sft_anchor_coef * anc_loss).backward()
            did_backward = True

        if did_backward:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        del gen, att_full, resp_mask

        if (step + 1) % 25 == 0 or (step + 1) == n_steps:
            print(f"  S3 GRPO step {step+1}/{n_steps}: mean_rew={np.mean(rew_hist[-200:]):.3f}", flush=True)
        if (step + 1) % 50 == 0 and (step + 1) < n_steps:
            ckpt_dir = work_dir / "stage3_grpo_latest"
            save_clean_qwen35_v4(model, mtp, ckpt_dir, src_dir=in_dir)
            apply_qwen35_fake_quant_v4(model, head_mode="q4_0", act_mode="q5")
            model.config.use_cache = False
            (ckpt_dir / "grpo_step.json").write_text(json.dumps({"step": step + 1}), encoding="utf-8")
            mirror_to_backup(ckpt_dir, work_dir, Path(args.backup_dir) if args.backup_dir else None)

    del ref_model, opt
    cleanup_gpu()

    apply_qwen35_fake_quant_v4(model, head_mode="q4_0", act_mode="q5")
    s3_rep = _eval_model_v4(
        model, tok, eval_rows, label="S3_GRPO_Anchored_W4A5", batch_size=args.eval_batch_size, device=args.device,
    )
    rep = _load_report_v4(work_dir)
    rep["stages"]["S3_GRPO_Anchored_W4A5"] = s3_rep
    s2_rep = rep["stages"].get("S2_QAT_W4A5")
    if s2_rep:
        promoted, reason = should_promote_v4_grpo(s2_rep, s3_rep)
    else:
        promoted, reason = True, "PROMOTED (no S2 W4A5 baseline)"
    print(f"  [Promotion Gate v4] {reason}", flush=True)
    rep["decisions"]["stage3_promotion"] = {
        "promoted": promoted,
        "reason": reason,
        "selected_dir": str(out_dir if promoted else in_dir),
    }
    _save_report_v4(work_dir, rep)
    save_clean_qwen35_v4(model, mtp, out_dir, src_dir=in_dir)
    backup_dir = Path(args.backup_dir) if args.backup_dir else None
    mirror_to_backup(out_dir, work_dir, backup_dir)
    mirror_to_backup(work_dir / "eval_v4_report.json", work_dir, backup_dir)
    del model, mtp
    cleanup_gpu()


# ---------------------------------------------------------------------------
# Stage 3.5: Frozen-Backbone MTP-1 W4A5 Alignment Pass
# ---------------------------------------------------------------------------

def run_stage3b(args: argparse.Namespace, work_dir: Path) -> None:
    import torch

    rep = _load_report_v4(work_dir)
    dec = rep.get("decisions", {}).get("stage3_promotion")
    sel_dir = (work_dir / "stage2_qat") if (dec and not dec.get("promoted", True)) else (work_dir / "stage3_grpo")
    if not (sel_dir / "config.json").exists():
        sel_dir = work_dir / "stage2_qat"
    out_dir = work_dir / "stage3b_mtp_align"
    train_name = "train_v4_offline.jsonl" if args.offline_data else "train_v4.jsonl"
    train_rows = load_jsonl(Path(args.data_dir) / train_name)
    random.shuffle(train_rows)
    if args.mtp_align_rows > 0:
        train_rows = train_rows[: args.mtp_align_rows]

    print(f"\n=== STAGE 3.5 (v4): Frozen-Backbone MTP-1 W4A5 Alignment (src={sel_dir.name}, n={len(train_rows)}) ===", flush=True)
    backbone, tok, mtp = load_pruned_qwen35_v4(sel_dir, device=args.device, dtype="bfloat16")
    assert mtp is not None
    # Strictly freeze EVERY backbone weight!
    backbone.eval()
    for p in backbone.parameters():
        p.requires_grad_(False)
    bb_norm_before = float(backbone.model.norm.weight.float().norm().item())

    apply_qwen35_fake_quant_v4(backbone, head_mode="q4_0", act_mode="q5")
    apply_mtp_fake_quant_v4(mtp, act_mode="q5")
    mtp.train()

    examples = _tokenize_sft_rows_v4(tok, train_rows, max_len=args.max_seq_len)
    bs = max(1, args.train_batch_size)
    batches = _make_length_bucketed_batches(examples, bs)
    total_steps = len(batches)
    opt = torch.optim.AdamW(mtp.parameters(), lr=args.mtp_align_lr, weight_decay=0.01, betas=(0.9, 0.95))
    warm = max(10, int(0.05 * total_steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: float(s + 1) / warm if s < warm else 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * (s - warm) / max(1, total_steps - warm)))
    )

    kl_hist, ce_hist = [], []
    for step_i, batch in enumerate(batches):
        max_l = max(len(p) + len(r) for p, r, _ in batch)
        inp = torch.full((len(batch), max_l), tok.pad_token_id, dtype=torch.long, device=args.device)
        att = torch.zeros((len(batch), max_l), dtype=torch.long, device=args.device)
        for b, (p_ids, r_ids, _) in enumerate(batch):
            seq = p_ids + r_ids
            inp[b, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=args.device)
            att[b, : len(seq)] = 1

        with torch.no_grad():
            sel_h, b_logits, embeds = extract_backbone_hiddens_and_logits(
                backbone, inp, att, hidden_source=mtp.hidden_source,
            )
        opt.zero_grad(set_to_none=True)
        mtp_loss, mtp_m = _compute_batch_mtp_loss(mtp, backbone, sel_h, b_logits, embeds, att, batch, args.device)
        if mtp_loss is None:
            continue
        mtp_loss.backward()
        torch.nn.utils.clip_grad_norm_(mtp.parameters(), 1.0)
        opt.step()
        sched.step()
        kl_hist.append(mtp_m["mtp_kl"])
        ce_hist.append(mtp_m["mtp_ce"])
        if (step_i + 1) % 100 == 0 or (step_i + 1) == total_steps:
            print(f"  S3b MTP align {step_i+1}/{total_steps}: kl={np.mean(kl_hist[-100:]):.4f} ce={np.mean(ce_hist[-100:]):.4f}", flush=True)

    bb_norm_after = float(backbone.model.norm.weight.float().norm().item())
    assert bb_norm_before == bb_norm_after, "Backbone mutated during S3b MTP alignment!"
    rep["mtp"]["s3b_align"] = {
        "source_dir": sel_dir.name,
        "rows": len(examples),
        "final_kl": round(float(np.mean(kl_hist[-100:])) if kl_hist else 0.0, 4),
        "final_ce": round(float(np.mean(ce_hist[-100:])) if ce_hist else 0.0, 4),
        "backbone_frozen_verified": True,
    }
    _save_report_v4(work_dir, rep)
    save_clean_qwen35_v4(backbone, mtp, out_dir, src_dir=sel_dir)
    backup_dir = Path(args.backup_dir) if args.backup_dir else None
    mirror_to_backup(out_dir, work_dir, backup_dir)
    mirror_to_backup(work_dir / "eval_v4_report.json", work_dir, backup_dir)
    del backbone, mtp, opt, sched
    cleanup_gpu()


# ---------------------------------------------------------------------------
# Stage 4: FSM Eval (A5 & A8) + Live MTP-1 Acceptance + BSCT v4/v3 Export
# ---------------------------------------------------------------------------

def export_pruned_model_to_bsct_v4(
    model_dir: Path,
    out_path: Path,
    *,
    head_quant: int,
    dn_state_fp16: bool,
    include_mtp1: bool,
    act_quant_default: int = BSCT_ACT_Q5,
    max_seq_len: int = 2048,
) -> Dict[str, Any]:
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
    mname = f"biscuit-qwen3.5-532m-v4-{tag}-{'mtp1' if include_mtp1 else 'v3compat'}"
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
        "version": BSCT_VERSION_V4 if mtp_export is not None else BSCT_VERSION_V3,
        "bytes": total,
        "mib": round(total / (1024.0 * 1024.0), 2),
        "head_quant": "Q8_0_ROW" if head_quant == BSCT_QUANT_Q8_0_ROW else "Q4_0_TILE",
        "has_mtp1": mtp_export is not None,
        "act_quant_default": "q5" if act_quant_default == BSCT_ACT_Q5 else "q8",
        "dn_state_fp16": dn_state_fp16,
    }


def run_stage4(args: argparse.Namespace, work_dir: Path, eval_rows: Sequence[Mapping[str, Any]]) -> None:
    print("\n=== STAGE 4 (v4): FSM Eval (A5 & A8) + Live MTP-1 Acceptance + BSCT v4 Export ===", flush=True)
    rep = _load_report_v4(work_dir)
    sel_dir = work_dir / "stage3b_mtp_align"
    if not (sel_dir / "config.json").exists():
        dec = rep.get("decisions", {}).get("stage3_promotion")
        sel_dir = (work_dir / "stage2_qat") if (dec and not dec.get("promoted", True)) else (work_dir / "stage3_grpo")
    if not (sel_dir / "config.json").exists():
        sel_dir = work_dir / "stage2_qat"
    print(f"  [selected] {sel_dir.name}", flush=True)

    model, tok, mtp = load_pruned_qwen35_v4(sel_dir, device=args.device, dtype="bfloat16")
    apply_qwen35_fake_quant_v4(model, head_mode="q4_0", act_mode="q5")
    rep["stages"]["S4_Final_W4A5_FSM"] = _eval_model_v4(
        model, tok, eval_rows, label="S4_Final_W4A5_FSM", use_fsm=True, batch_size=args.eval_batch_size, device=args.device,
    )
    apply_qwen35_fake_quant_v4(model, head_mode="q4_0", act_mode="q8")
    rep["stages"]["S4_Final_W4A8_FSM"] = _eval_model_v4(
        model, tok, eval_rows, label="S4_Final_W4A8_FSM", use_fsm=True, batch_size=args.eval_batch_size, device=args.device,
    )

    # Live MTP-1 3-step speculative acceptance rate under true W4A5!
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

    export_dir = work_dir / "release_v4"
    export_dir.mkdir(parents=True, exist_ok=True)
    specs = [
        ("biscuit-qwen35-532m-v4-q4_0-fp16dn-mtp1.bsct", BSCT_QUANT_Q4_0_TILE, True, True, BSCT_ACT_Q5),
        ("biscuit-qwen35-532m-v4-headq8-fp16dn-mtp1.bsct", BSCT_QUANT_Q8_0_ROW, True, True, BSCT_ACT_Q5),
        ("biscuit-qwen35-532m-v4-q4_0-fp16dn-v3compat.bsct", BSCT_QUANT_Q4_0_TILE, True, False, BSCT_ACT_Q5),
    ]
    artifacts: Dict[str, Any] = {}
    for fname, hq, fp16dn, inc_mtp, aq in specs:
        info = export_pruned_model_to_bsct_v4(
            sel_dir, export_dir / fname,
            head_quant=hq, dn_state_fp16=fp16dn, include_mtp1=inc_mtp,
            act_quant_default=aq, max_seq_len=args.export_max_seq_len,
        )
        artifacts[fname] = info
        print(f"  [export] {fname} -> v{info['version']} {info['mib']:.2f} MiB (mtp1={info['has_mtp1']})", flush=True)

    shutil.copy2(sel_dir / "keep_ids.json", export_dir / "keep_ids.json")
    if (sel_dir / "mtp_config.json").exists():
        shutil.copy2(sel_dir / "mtp_config.json", export_dir / "mtp_config.json")
    rep["exports"] = {"selected_checkpoint": sel_dir.name, "artifacts": artifacts}
    rep["generated_utc"] = _dt.datetime.now(_dt.timezone.utc).isoformat()
    _save_report_v4(work_dir, rep)
    shutil.copy2(work_dir / "eval_v4_report.json", export_dir / "eval_v4_report.json")
    if "acceptance_w4a5" in rep["mtp"]:
        (export_dir / "mtp_acceptance.json").write_text(json.dumps(rep["mtp"]["acceptance_w4a5"], indent=2), encoding="utf-8")

    dec = rep.get("decisions", {}).get("stage3_promotion")
    md = (
        "# Project Biscuit v4 (`Qwen3.5-532M`, `W4A5` + Native `MTP-1`) — 100-Prompt Holdout Report\n\n"
        + compare_eval_v3_stages(rep["stages"])
        + ("\n**Stage 3 Anchored GRPO Gate:** `" + dec["reason"] + "`\n" if dec else "")
    )
    if "acceptance_w4a5" in rep["mtp"]:
        md += "\n## MTP-1 Speculative Acceptance (`W4A5`, 3-step draft)\n\n"
        for tk, tv in rep["mtp"]["acceptance_w4a5"]["temperatures"].items():
            md += (
                f"- `{tk}`: **{tv['mean_accepted_per_verify']:.3f}** tokens/verify "
                f"(step rates: `{tv['per_step_acceptance']}`)\n"
            )
    (export_dir / "eval_v4_report.md").write_text(md, encoding="utf-8")
    (work_dir / "eval_v4_report.md").write_text(md, encoding="utf-8")

    # Pack primary release tarball
    tar_path = work_dir / "biscuit_v4_primary.tar"
    with tarfile.open(tar_path, "w") as tf:
        for fn in (
            "biscuit-qwen35-532m-v4-q4_0-fp16dn-mtp1.bsct",
            "biscuit-qwen35-532m-v4-q4_0-fp16dn-v3compat.bsct",
            "keep_ids.json",
            "mtp_config.json",
            "mtp_acceptance.json",
            "eval_v4_report.json",
            "eval_v4_report.md",
        ):
            fp = export_dir / fn
            if fp.exists():
                tf.add(fp, arcname=fn)
    print("\n" + md, flush=True)
    print(f"  [bundle] {tar_path} ({tar_path.stat().st_size / (1024*1024):.1f} MiB)", flush=True)
    backup_dir = Path(args.backup_dir) if args.backup_dir else None
    mirror_to_backup(export_dir, work_dir, backup_dir)
    mirror_to_backup(tar_path, work_dir, backup_dir)
    mirror_to_backup(work_dir / "eval_v4_report.json", work_dir, backup_dir)
    mirror_to_backup(work_dir / "eval_v4_report.md", work_dir, backup_dir)


# ---------------------------------------------------------------------------
# CLI & Resume Orchestrator
# ---------------------------------------------------------------------------

def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Project Biscuit v4 A100 W4A5 + Anchored GRPO + MTP-1 pipeline.")
    p.add_argument("--stage", default="all", choices=["all", "0", "1", "2", "3", "3b", "4"])
    p.add_argument("--work-dir", required=True)
    p.add_argument("--data-dir", default=str(V4_DATA_DIR))
    p.add_argument("--eval-path", default=str(DEFAULT_EVAL_V3_PATH))
    p.add_argument("--base-model", default="Qwen/Qwen3.5-0.8B")
    p.add_argument("--vocab-size", type=int, default=32768)
    p.add_argument("--multilingual-reserve", type=int, default=4096)
    p.add_argument("--max-seq-len", type=int, default=1024)
    p.add_argument("--export-max-seq-len", type=int, default=2048)
    p.add_argument("--device", default="cuda")
    p.add_argument("--allow-non-a100", action="store_true", default=False)
    p.add_argument("--seed", type=int, default=20261230)
    p.add_argument("--offline-data", action="store_true")
    p.add_argument("--sft-epochs", type=int, default=2)
    p.add_argument("--sft-lr", type=float, default=2e-5)
    p.add_argument("--sft-kl-lambda", type=float, default=0.12)
    p.add_argument("--lambda-mtp", type=float, default=0.25)
    p.add_argument("--qat-epochs", type=int, default=2)
    p.add_argument("--qat-lr", type=float, default=1.5e-5)
    p.add_argument("--grpo-steps", type=int, default=300)
    p.add_argument("--grpo-group-size", type=int, default=8)
    p.add_argument("--grpo-prompts-per-step", type=int, default=4)
    p.add_argument("--grpo-micro-batch", type=int, default=8)
    p.add_argument("--grpo-kl-coef", type=float, default=0.05)
    p.add_argument("--grpo-lr", type=float, default=5e-6)
    p.add_argument("--sft-anchor-coef", type=float, default=0.10)
    p.add_argument("--sft-anchor-batch-size", type=int, default=2)
    p.add_argument("--mtp-align-rows", type=int, default=6400)
    p.add_argument("--mtp-align-lr", type=float, default=3e-5)
    p.add_argument("--mtp-eval-prompts", type=int, default=40)
    p.add_argument("--train-batch-size", type=int, default=8)
    p.add_argument("--grad-accum", type=int, default=2)
    p.add_argument("--eval-batch-size", type=int, default=16)
    p.add_argument("--grad-checkpointing", action="store_true", default=False)
    p.add_argument("--skip-s0-eval", action="store_true", default=False)
    p.add_argument("--backup-dir", default="")
    p.add_argument("--resume", action="store_true", default=False)
    return p


def auto_size_v4(args: argparse.Namespace) -> None:
    if not str(args.device).startswith("cuda"):
        return
    vram = get_vram_gib()
    if vram >= 70.0:
        args.train_batch_size = max(args.train_batch_size, 16)
        args.grad_accum = 1
        args.eval_batch_size = max(args.eval_batch_size, 24)
        args.grad_checkpointing = False
    elif vram >= 35.0:
        args.train_batch_size = min(args.train_batch_size, 8)
        args.grad_accum = max(args.grad_accum, 2)
        args.eval_batch_size = min(args.eval_batch_size, 16)
        args.grad_checkpointing = True
    print(f"  [auto-size v4] VRAM={vram:.1f} GiB | bs={args.train_batch_size}x{args.grad_accum} | gc={args.grad_checkpointing}", flush=True)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = build_arg_parser().parse_args(argv)
    gpu_info = assert_a100_gpu(args.device, allow_non_a100=args.allow_non_a100)
    print(f"  [gpu-gate] {gpu_info}", flush=True)
    if str(args.device).startswith("cuda"):
        try:
            import torch

            if torch.cuda.is_available():
                torch.backends.cuda.matmul.allow_tf32 = True
                torch.backends.cudnn.allow_tf32 = True
        except Exception:
            pass
    auto_size_v4(args)
    set_seed(args.seed)
    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    eval_rows = load_eval_v3_100(Path(args.eval_path))
    backup_dir = Path(args.backup_dir) if args.backup_dir else None
    if args.resume and backup_dir is not None:
        for rel in (
            "eval_v4_report.json",
            "eval_v4_report.md",
            "stage0_pruned",
            "stage1_sft_kl",
            "stage2_qat",
            "stage3_grpo_latest",
            "stage3_grpo",
            "stage3b_mtp_align",
            "release_v4",
            "biscuit_v4_primary.tar",
        ):
            restore_from_backup(rel, work_dir, backup_dir)
    stage_ckpt = {
        "0": work_dir / "stage0_pruned" / "mtp_head.pt",
        "1": work_dir / "stage1_sft_kl" / "mtp_head.pt",
        "2": work_dir / "stage2_qat" / "mtp_head.pt",
        "3": work_dir / "stage3_grpo" / "mtp_head.pt",
        "3b": work_dir / "stage3b_mtp_align" / "mtp_head.pt",
        "4": work_dir / "biscuit_v4_primary.tar",
    }
    stages = ["0", "1", "2", "3", "3b", "4"] if args.stage == "all" else [args.stage]
    for st in stages:
        if args.resume and stage_ckpt[st].exists():
            print(f"STAGE_V4_SKIP:{st} (checkpoint exists: {stage_ckpt[st]})", flush=True)
            continue
        t0 = time.time()
        if st == "0":
            run_stage0(args, work_dir, eval_rows)
        elif st == "1":
            run_stage1(args, work_dir, eval_rows)
        elif st == "2":
            run_stage2(args, work_dir, eval_rows)
        elif st == "3":
            run_stage3(args, work_dir, eval_rows)
        elif st == "3b":
            run_stage3b(args, work_dir)
        elif st == "4":
            run_stage4(args, work_dir, eval_rows)
        cleanup_gpu()
        print(f"STAGE_V4_DONE:{st} ({time.time() - t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
