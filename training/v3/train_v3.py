"""Project Biscuit v3 — A100 5-Stage Qwen3.5-0.8B Post-Training & BSCT v3 Pipeline.

Stages (``--stage all|0|1|2|3|4``):
  0  Vocab surgery ``Qwen/Qwen3.5-0.8B`` text-only (248,320 -> 32,768 = ~532M,
     vision tower & MTP discarded) + baseline 100-prompt ``eval_v3.py`` run
  1  KL-anchored full-parameter bf16 SFT (frozen pruned base teacher KL λ=0.15;
     two 532M bf16 models fit in ~2.1 GiB VRAM on A100!)
  2  KL self-distilled QAT (0.3 CE + 0.7 KL, T=1.5) with Q4_0 STE fake-quant on
     body linears + ``lm_head`` (keeping ``in_proj_a``/``in_proj_b`` in FP16!);
     evaluates ``Q4_0`` vs ``headq8`` side-by-side on ``eval_v3.py``
  3  Verifiable-only GRPO (180-200 steps, G=8, kl_coef=0.04) with deterministic
     rewards from ``eval_v3.grade_grpo_v3_row`` + strict holdout promotion gate
  4  ``Qwen35XMLToolFSM`` ``eval_v3.py`` + exports 3 BSCT v3 binaries via
     ``export_qwen35_bsct.write_bsct_v3_file`` + release tarball:
       - biscuit-qwen35-532m-v3-q4_0-fp16dn.bsct   (288.3 MiB, primary)
       - biscuit-qwen35-532m-v3-q4_0-fp32dn.bsct   (288.3 MiB, FP32 DN fallback)
       - biscuit-qwen35-532m-v3-headq8-fp16dn.bsct (304.3 MiB, Q8 lm_head)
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
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np

from training.v3.eval_v3 import (
    DEFAULT_EVAL_V3_PATH,
    V3_DATA_DIR,
    compare_eval_v3_stages,
    evaluate_suite_v3,
    grade_grpo_v3_row,
    load_eval_v3_100,
)
from training.v3.export_qwen35_bsct import (
    BSCT_ACT_Q8,
    BSCT_KV_Q8_0,
    BSCT_QUANT_Q4_0_TILE,
    BSCT_QUANT_Q8_0_ROW,
    QWEN35_SPECIAL_TOKENS,
    SafetensorsReader,
    build_vocab_table_from_keep,
    normalize_merge_pair,
    prune_qwen35_vocab,
    write_bsct_v3_file,
)
from training.v3.qwen35_format_v3 import (
    Qwen35XMLToolFSM,
    TOK_ENDOFTEXT,
    TOK_IM_END,
    format_qwen35_target,
    render_qwen35_prompt,
)

# ---------------------------------------------------------------------------
# Pure-Python Helpers (unit-testable zero-GPU)
# ---------------------------------------------------------------------------

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except Exception:
        pass


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as fh:
        for ln in fh:
            if ln.strip():
                rows.append(json.loads(ln))
    return rows


def should_promote_v3_grpo(
    s2_report: Mapping[str, Any],
    s3_report: Mapping[str, Any],
    *,
    max_ah_drop_pct: float = 0.0,
) -> Tuple[bool, str]:
    """Strictly promote Stage 3 GRPO only if overall holdout score improves without AntiHallucination drop."""
    s2_all = float(s2_report.get("overall_pct", 0.0))
    s3_all = float(s3_report.get("overall_pct", 0.0))
    s2_ah = float((s2_report.get("category_pct") or {}).get("AntiHallucination15", 0.0))
    s3_ah = float((s3_report.get("category_pct") or {}).get("AntiHallucination15", 0.0))
    if s3_all <= s2_all:
        return False, f"REJECTED: overall {s3_all:.1f}% <= S2 {s2_all:.1f}%"
    if (s2_ah - s3_ah) > max_ah_drop_pct:
        return False, f"REJECTED: AntiHallucination15 regressed {s2_ah:.1f}% -> {s3_ah:.1f}%"
    return True, f"PROMOTED: overall {s2_all:.1f}% -> {s3_all:.1f}% (+{s3_all - s2_all:.1f}pp, AH {s2_ah:.1f}% -> {s3_ah:.1f}%)"


def build_pruned_tokenizer_json(
    tok_json: Mapping[str, Any],
    keep_ids: Sequence[int],
) -> Tuple[Dict[str, Any], Dict[str, int]]:
    """Build a valid HF `tokenizer.json` pruned strictly to `keep_ids` (matching BSCT v3 vocab table)."""
    orig_vocab: Mapping[str, int] = tok_json["model"]["vocab"]
    id_to_str: Dict[int, str] = {int(tid): s for s, tid in orig_vocab.items()}
    str_to_old: Dict[str, int] = {s: int(tid) for s, tid in orig_vocab.items()}
    added_by_id: Dict[int, Mapping[str, Any]] = {}
    special_old: Set[int] = set()
    for at in tok_json.get("added_tokens") or []:
        tid = int(at["id"])
        content = str(at["content"])
        id_to_str[tid] = content
        str_to_old.setdefault(content, tid)
        added_by_id[tid] = at
        if bool(at.get("special", False)) or content in QWEN35_SPECIAL_TOKENS:
            special_old.add(tid)
    for sp in QWEN35_SPECIAL_TOKENS:
        if sp in str_to_old:
            special_old.add(str_to_old[sp])

    old_to_new: Dict[int, int] = {old: new for new, old in enumerate(keep_ids)}
    new_vocab: Dict[str, int] = {}
    new_added: List[Dict[str, Any]] = []
    for new_id, old_id in enumerate(keep_ids):
        if old_id in added_by_id:
            entry = dict(added_by_id[old_id])
            entry["id"] = new_id
            new_added.append(entry)
        else:
            new_vocab[id_to_str[old_id]] = new_id

    kept_base_strs = set(new_vocab.keys())
    new_merges: List[str] = []
    for entry in tok_json["model"].get("merges") or []:
        ls, rs = normalize_merge_pair(entry)
        if ls in kept_base_strs and rs in kept_base_strs and (ls + rs) in kept_base_strs:
            new_merges.append(f"{ls} {rs}")

    new_tok = dict(tok_json)
    new_model = dict(tok_json["model"])
    new_model["vocab"] = new_vocab
    new_model["merges"] = new_merges
    new_tok["model"] = new_model
    new_tok["added_tokens"] = new_added

    sp_map = {sp: old_to_new[str_to_old[sp]] for sp in QWEN35_SPECIAL_TOKENS if sp in str_to_old and str_to_old[sp] in old_to_new}
    return new_tok, sp_map


# ---------------------------------------------------------------------------
# GPU / Model Helpers
# ---------------------------------------------------------------------------

def cleanup_gpu() -> None:
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def get_vram_gib() -> float:
    try:
        import torch

        if torch.cuda.is_available():
            return torch.cuda.get_device_properties(0).total_memory / (1024.0 ** 3)
    except Exception:
        pass
    return 0.0


def load_pruned_tokenizer(model_dir: Path) -> Any:
    from transformers import PreTrainedTokenizerFast

    tok = PreTrainedTokenizerFast(tokenizer_file=str(model_dir / "tokenizer.json"))
    tok.eos_token = TOK_ENDOFTEXT
    tok.pad_token = TOK_ENDOFTEXT
    tok.bos_token = None
    return tok


def _special_eos_ids(tok: Any) -> List[int]:
    ids: List[int] = []
    for sp in (TOK_IM_END, TOK_ENDOFTEXT):
        tid = tok.convert_tokens_to_ids(sp)
        if isinstance(tid, int) and tid >= 0 and tid not in ids:
            ids.append(tid)
    return ids


def _import_qwen35_classes() -> Tuple[Any, Any]:
    """Import Qwen3_5TextConfig and Qwen3_5ForCausalLM (requires transformers>=4.57)."""
    try:
        from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
        from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForCausalLM
        return Qwen3_5TextConfig, Qwen3_5ForCausalLM
    except ImportError as exc:
        raise ImportError(
            "Qwen3_5ForCausalLM not found in installed transformers. "
            "Install transformers>=4.57.0 (or git+https://github.com/huggingface/transformers.git)."
        ) from exc


def instantiate_pruned_qwen35_from_base(
    raw_dir: Path,
    out_dir: Path,
    *,
    vocab_size: int = 32768,
    multilingual_reserve: int = 4096,
    dtype_str: str = "bfloat16",
) -> Dict[str, Any]:
    """Extract text-only `Qwen3_5ForCausalLM`, discard vision tower + MTP, prune vocab -> `32,768`."""
    import torch

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg_raw = json.loads((raw_dir / "config.json").read_text(encoding="utf-8"))
    tcfg = dict(cfg_raw["text_config"])
    tok_json = json.loads((raw_dir / "tokenizer.json").read_text(encoding="utf-8"))

    keep_ids, vocab_stats = prune_qwen35_vocab(
        tok_json, target_vocab_size=vocab_size, multilingual_reserve=multilingual_reserve
    )
    pruned_tok_json, sp_map = build_pruned_tokenizer_json(tok_json, keep_ids)
    (out_dir / "tokenizer.json").write_text(json.dumps(pruned_tok_json, ensure_ascii=False), encoding="utf-8")
    (out_dir / "keep_ids.json").write_text(
        json.dumps({"keep_ids": keep_ids, "special_token_map": sp_map, "vocab_stats": vocab_stats}, indent=2),
        encoding="utf-8",
    )
    # Keep original source tokenizer.json path reference for BSCT export exact parity
    (out_dir / "source_tokenizer.json").write_text(json.dumps(tok_json, ensure_ascii=False), encoding="utf-8")

    # Configure text-only Qwen3_5ForCausalLM with pure PyTorch fallback (zero FLA/causal-conv1d needed)
    tcfg["vocab_size"] = len(keep_ids)
    tcfg["tie_word_embeddings"] = True
    tcfg["eos_token_id"] = sp_map[TOK_ENDOFTEXT]
    tcfg["pad_token_id"] = sp_map[TOK_ENDOFTEXT]
    tcfg["dtype"] = dtype_str
    tcfg["use_cache"] = True

    Qwen3_5TextConfig, Qwen3_5ForCausalLM = _import_qwen35_classes()
    text_cfg = Qwen3_5TextConfig(**tcfg)
    text_cfg._attn_implementation = "sdpa"
    dtype = torch.bfloat16 if dtype_str == "bfloat16" else torch.float32
    model = Qwen3_5ForCausalLM(text_cfg).to(dtype=dtype)

    # Copy ONLY model.language_model.* weights from safetensors (discard vision + MTP!)
    keep_arr = np.array(keep_ids, dtype=np.int64)
    sd = model.state_dict()
    loaded = 0
    with SafetensorsReader(raw_dir) as r:
        src_keys = set(r.keys())
        emb_full = r.get_f32("model.language_model.embed_tokens.weight")
        emb_p = np.zeros((len(keep_ids), int(tcfg["hidden_size"])), dtype=np.float32)
        valid = keep_arr < emb_full.shape[0]
        emb_p[valid] = emb_full[keep_arr[valid]]
        with torch.no_grad():
            model.model.embed_tokens.weight.copy_(torch.from_numpy(emb_p).to(dtype=dtype))
        loaded += 1

        for name, param in model.named_parameters():
            if name in ("model.embed_tokens.weight", "lm_head.weight"):
                continue
            src_name = (
                f"model.language_model.{name[len('model.'):]}"
                if name.startswith("model.")
                else f"model.language_model.{name}"
            )
            if src_name not in src_keys:
                raise KeyError(f"Expected safetensors key {src_name!r} missing for {name!r}")
            arr = r.get_f32(src_name)
            if tuple(arr.shape) != tuple(param.shape):
                raise ValueError(f"Shape mismatch for {name}: {arr.shape} vs {tuple(param.shape)}")
            with torch.no_grad():
                param.copy_(torch.from_numpy(arr).to(dtype=dtype))
            loaded += 1

    model.tie_weights()
    assert model.lm_head.weight.data_ptr() == model.model.embed_tokens.weight.data_ptr(), "embeddings not tied!"
    model.save_pretrained(out_dir, safe_serialization=True)

    # Sanity-check pruned tokenizer
    tok = load_pruned_tokenizer(out_dir)
    assert len(tok) == len(keep_ids), f"tokenizer size {len(tok)} != {len(keep_ids)}"
    for sp, sid in sp_map.items():
        assert tok.convert_tokens_to_ids(sp) == sid, f"special token mismatch for {sp}"

    n_params = sum(p.numel() for p in model.parameters())
    return {
        "params": n_params,
        "params_m": round(n_params / 1e6, 2),
        "tensors_loaded": loaded,
        "vocab_size": len(keep_ids),
        "special_token_map": sp_map,
        "vocab_stats": vocab_stats,
        "tied": True,
    }


def load_pruned_qwen35(model_dir: Path, *, device: str = "cuda", dtype: str = "bfloat16", grad_checkpointing: bool = False) -> Tuple[Any, Any]:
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
    return model, tok


def save_clean_qwen35(model: Any, out_dir: Path, *, src_dir: Path) -> None:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    strip_qwen35_fake_quant(model)
    model.tie_weights()
    model.config.use_cache = True
    model.save_pretrained(out_dir, safe_serialization=True)
    for aux in ("tokenizer.json", "keep_ids.json", "source_tokenizer.json"):
        sp = src_dir / aux
        if sp.exists() and (out_dir / aux).resolve() != sp.resolve():
            shutil.copy2(sp, out_dir / aux)


# ---------------------------------------------------------------------------
# Hardware-Matched Q4_0 / Q8_0 STE Fake-Quantization (in_proj_a/b stay FP16!)
# ---------------------------------------------------------------------------

def _fake_quant_q4_0_ste(w: Any) -> Any:
    """Exact Q4_0_TILE group-32 STE matching `export_qwen35_bsct.pack_q4_tile_fast`."""
    import torch

    orig_shape = w.shape
    wb = w.float().reshape(orig_shape[0], -1, 32)
    amax = wb.abs().amax(dim=-1, keepdim=True)
    d = torch.where(amax > 0.0, amax / 7.0, torch.zeros_like(amax)).to(torch.float16).float()
    safe_d = torch.where(d > 0.0, d, torch.ones_like(d))
    q = torch.where(d > 0.0, torch.round(wb / safe_d).clamp(-8.0, 7.0) * d, torch.zeros_like(wb))
    q = q.reshape(orig_shape).to(w.dtype)
    return w + (q - w).detach()


def _fake_quant_q8_0_ste(w: Any) -> Any:
    """Exact Q8_0_ROW group-32 STE matching `export_qwen35_bsct.pack_q8_row_fast`."""
    import torch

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


def _fake_quant_act_q8_ste(x: Any) -> Any:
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


def apply_qwen35_fake_quant(model: Any, *, head_mode: str = "q4_0", quant_acts: bool = True) -> None:
    """Wrap Qwen3.5 quantized linear layers with exact BSCT v3 STE fake-quant.

    Keeps `linear_attn.in_proj_a` and `linear_attn.in_proj_b` strictly in FP16!
    """
    import torch.nn as nn
    import torch.nn.functional as F

    class _FQLinear(nn.Module):
        def __init__(self, base: Any, w_mode: str, q_act: bool) -> None:
            super().__init__()
            self.weight = base.weight
            self.bias = getattr(base, "bias", None)
            self.in_features = base.in_features
            self.out_features = base.out_features
            self.w_mode = w_mode
            self.q_act = q_act

        def forward(self, x: Any) -> Any:
            if self.w_mode == "q4_0":
                w = _fake_quant_q4_0_ste(self.weight)
                xq = _fake_quant_act_q8_ste(x) if self.q_act else x
            elif self.w_mode == "q8_0":
                w = _fake_quant_q8_0_ste(self.weight)
                xq = _fake_quant_act_q8_ste(x) if self.q_act else x
            elif self.w_mode == "fp16":
                w = _fake_quant_fp16_ste(self.weight)
                xq = x
            else:
                w, xq = self.weight, x
            return F.linear(xq, w, self.bias)

    def _wrap(parent: Any, attr: str, w_mode: str, q_act: bool) -> None:
        if not hasattr(parent, attr):
            return
        mod = getattr(parent, attr)
        if hasattr(mod, "w_mode"):
            mod.w_mode = w_mode
            mod.q_act = q_act
        elif isinstance(mod, nn.Linear):
            setattr(parent, attr, _FQLinear(mod, w_mode, q_act))

    for layer in model.model.layers:
        if hasattr(layer, "self_attn") and layer.self_attn is not None:
            for attr in ("q_proj", "k_proj", "v_proj", "o_proj"):
                _wrap(layer.self_attn, attr, "q4_0", quant_acts)
        if hasattr(layer, "linear_attn") and layer.linear_attn is not None:
            for attr in ("in_proj_qkv", "in_proj_z", "out_proj"):
                _wrap(layer.linear_attn, attr, "q4_0", quant_acts)
            # CRITICAL: Keep in_proj_a & in_proj_b in FP16 (exact BSCT v3 layout!)
            for attr in ("in_proj_a", "in_proj_b"):
                _wrap(layer.linear_attn, attr, "fp16", False)
        for attr in ("gate_proj", "up_proj", "down_proj"):
            _wrap(layer.mlp, attr, "q4_0", quant_acts)

    _wrap(model, "lm_head", head_mode, quant_acts)


def strip_qwen35_fake_quant(model: Any) -> None:
    """Unwrap `_FQLinear` modules back to plain `nn.Linear` sharing the exact Parameter tensors."""
    import torch.nn as nn

    def _unwrap(parent: Any, attr: str) -> None:
        if not hasattr(parent, attr):
            return
        mod = getattr(parent, attr)
        if hasattr(mod, "w_mode"):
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


# ---------------------------------------------------------------------------
# Losses & Generation / Evaluation
# ---------------------------------------------------------------------------

def _kl_div_loss(student_logits: Any, teacher_logits: Any, temperature: float = 1.0) -> Any:
    import torch.nn.functional as F

    T = float(temperature)
    s_lp = F.log_softmax(student_logits.float() / T, dim=-1)
    t_p = F.softmax(teacher_logits.float() / T, dim=-1)
    return F.kl_div(s_lp, t_p, reduction="batchmean") * (T * T)


def _grpo_k3_loss(cur_lp: Any, old_lp: Any, ref_lp: Any, adv: Any, mask: Any, clip_eps: float = 0.2, kl_beta: float = 0.04) -> Any:
    import torch

    ratio = torch.exp((cur_lp - old_lp).clamp(-10.0, 10.0))
    clipped = ratio.clamp(1.0 - clip_eps, 1.0 + clip_eps)
    pg_loss = -torch.minimum(ratio * adv, clipped * adv)
    log_diff = (ref_lp - cur_lp).clamp(-10.0, 10.0)
    kl_k3 = (torch.exp(log_diff) - log_diff - 1.0).clamp(0.0, 10.0)
    denom = mask.sum().clamp(min=1.0)
    return ((pg_loss + kl_beta * kl_k3) * mask).sum() / denom


def _eval_model_v3(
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


def _tokenize_sft_rows(tok: Any, rows: Sequence[Mapping[str, Any]], max_len: int = 1024) -> List[Tuple[List[int], List[int], bool]]:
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


def _load_report(work_dir: Path) -> Dict[str, Any]:
    p = work_dir / "eval_v3_report.json"
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))
    return {"stages": {}, "decisions": {}, "exports": {}}


def _save_report(work_dir: Path, rep: Mapping[str, Any]) -> None:
    (work_dir / "eval_v3_report.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")


def mirror_to_backup(src: Path, work_dir: Path, backup_dir: Optional[Path]) -> None:
    """Best-effort mirror of checkpoint dir/file from `work_dir` to optional `backup_dir` (e.g. Google Drive)."""
    if backup_dir is None or not src.exists():
        return
    try:
        backup_dir.mkdir(parents=True, exist_ok=True)
        rel = src.resolve().relative_to(work_dir.resolve())
        dst = backup_dir / rel
        if src.resolve() == dst.resolve():
            return
        if src.is_dir():
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copytree(src, dst, dirs_exist_ok=True)
        else:
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
        print(f"  [backup] mirrored {rel} -> {dst}", flush=True)
    except Exception as exc:
        print(f"  [backup] warning: failed mirroring {src.name}: {exc}", flush=True)


def restore_from_backup(rel_name: str, work_dir: Path, backup_dir: Optional[Path]) -> None:
    """Restore missing checkpoint/report from `backup_dir` into `work_dir` when resuming."""
    if backup_dir is None:
        return
    dst = work_dir / rel_name
    src = backup_dir / rel_name
    if dst.exists() or not src.exists():
        return
    try:
        if src.resolve() == dst.resolve():
            return
        if src.is_dir():
            shutil.copytree(src, dst, dirs_exist_ok=True)
        else:
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
        print(f"  [resume] restored {rel_name} from {src}", flush=True)
    except Exception as exc:
        print(f"  [resume] warning: failed restoring {rel_name}: {exc}", flush=True)


# ---------------------------------------------------------------------------
# Stage 0: Vocab Surgery + Baseline Eval
# ---------------------------------------------------------------------------

def run_stage0(args: argparse.Namespace, work_dir: Path, eval_rows: Sequence[Mapping[str, Any]]) -> None:
    from huggingface_hub import snapshot_download

    print(f"\n=== STAGE 0: Qwen3.5-0.8B Text-Only Extraction & Vocab Pruning -> {args.vocab_size} ===", flush=True)
    raw_dir = Path(args.base_model) if Path(args.base_model).exists() else Path(snapshot_download(args.base_model))
    out_dir = work_dir / "stage0_pruned"
    info = instantiate_pruned_qwen35_from_base(
        raw_dir, out_dir, vocab_size=args.vocab_size, multilingual_reserve=args.multilingual_reserve, dtype_str="bfloat16"
    )
    print(json.dumps(info, indent=2), flush=True)
    rep = _load_report(work_dir)
    rep["stage0_summary"] = info
    if not args.skip_s0_eval:
        model, tok = load_pruned_qwen35(out_dir, device=args.device, dtype="bfloat16")
        rep["stages"]["S0_Pruned_Base"] = _eval_model_v3(
            model, tok, eval_rows, label="S0_Pruned_Base", batch_size=args.eval_batch_size, device=args.device
        )
        del model
        cleanup_gpu()
    _save_report(work_dir, rep)
    backup_dir = Path(args.backup_dir) if args.backup_dir else None
    mirror_to_backup(out_dir, work_dir, backup_dir)
    mirror_to_backup(work_dir / "eval_v3_report.json", work_dir, backup_dir)


# ---------------------------------------------------------------------------
# Stage 1: KL-Anchored Full-Param bf16 SFT (λ=0.15)
# ---------------------------------------------------------------------------

def run_stage1(args: argparse.Namespace, work_dir: Path, eval_rows: Sequence[Mapping[str, Any]]) -> None:
    import torch
    import torch.nn.functional as F

    in_dir = work_dir / "stage0_pruned"
    out_dir = work_dir / "stage1_sft_kl"
    train_path = Path(args.data_dir) / ("train_v3_offline.jsonl" if args.offline_data else "train_v3.jsonl")
    train_rows = load_jsonl(train_path)
    print(f"\n=== STAGE 1: Full-Param bf16 SFT + Frozen-Base KL (λ={args.sft_kl_lambda}, n={len(train_rows)}) ===", flush=True)

    model, tok = load_pruned_qwen35(in_dir, device=args.device, dtype="bfloat16", grad_checkpointing=args.grad_checkpointing)
    ref_model, _ = load_pruned_qwen35(in_dir, device=args.device, dtype="bfloat16")
    ref_model.eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)

    examples = _tokenize_sft_rows(tok, train_rows, max_len=args.max_seq_len)
    opt = torch.optim.AdamW(model.parameters(), lr=args.sft_lr, weight_decay=0.01, betas=(0.9, 0.95))
    bs, ga = args.train_batch_size, max(1, args.grad_accum)
    micro_per_ep = math.ceil(len(examples) / bs)
    total_steps = math.ceil(micro_per_ep / ga) * args.sft_epochs
    warm = max(10, int(0.05 * total_steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: float(s + 1) / warm if s < warm else 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * (s - warm) / max(1, total_steps - warm)))
    )

    model.config.use_cache = False
    model.train()
    for ep in range(args.sft_epochs):
        random.shuffle(examples)
        ce_hist: List[float] = []
        kl_hist: List[float] = []
        opt.zero_grad(set_to_none=True)
        for m_idx, i in enumerate(range(0, len(examples), bs)):
            batch = examples[i : i + bs]
            max_l = max(len(p) + len(r) for p, r, _ in batch)
            inp = torch.full((len(batch), max_l), tok.pad_token_id, dtype=torch.long, device=args.device)
            att = torch.zeros((len(batch), max_l), dtype=torch.long, device=args.device)
            for b, (p_ids, r_ids, _) in enumerate(batch):
                seq = p_ids + r_ids
                inp[b, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=args.device)
                att[b, : len(seq)] = 1

            s_logits = model(input_ids=inp, attention_mask=att, use_cache=False).logits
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
                loss = ce_loss + args.sft_kl_lambda * kl_loss
                kl_hist.append(float(kl_loss.item()))
                del r_logits

            win = min(ga, micro_per_ep - (m_idx // ga) * ga)
            (loss / float(win)).backward()
            ce_hist.append(float(ce_loss.item()))
            if ((m_idx + 1) % ga == 0) or (m_idx + 1 == micro_per_ep):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
        print(f"  S1 ep{ep+1}/{args.sft_epochs}: ce={np.mean(ce_hist):.4f} kl={np.mean(kl_hist) if kl_hist else 0.0:.4f}", flush=True)

    del ref_model, opt, sched
    cleanup_gpu()
    save_clean_qwen35(model, out_dir, src_dir=in_dir)
    rep = _load_report(work_dir)
    rep["stages"]["S1_SFT_BF16_KL"] = _eval_model_v3(
        model, tok, eval_rows, label="S1_SFT_BF16_KL", batch_size=args.eval_batch_size, device=args.device
    )
    _save_report(work_dir, rep)
    backup_dir = Path(args.backup_dir) if args.backup_dir else None
    mirror_to_backup(out_dir, work_dir, backup_dir)
    mirror_to_backup(work_dir / "eval_v3_report.json", work_dir, backup_dir)
    del model
    cleanup_gpu()


# ---------------------------------------------------------------------------
# Stage 2: KL Self-Distilled QAT (Q4_0 vs headq8 side-by-side!)
# ---------------------------------------------------------------------------

def run_stage2(args: argparse.Namespace, work_dir: Path, eval_rows: Sequence[Mapping[str, Any]]) -> None:
    import torch
    import torch.nn.functional as F

    in_dir = work_dir / "stage1_sft_kl"
    out_dir = work_dir / "stage2_qat"
    train_path = Path(args.data_dir) / ("train_v3_offline.jsonl" if args.offline_data else "train_v3.jsonl")
    train_rows = load_jsonl(train_path)
    print(f"\n=== STAGE 2: KL Self-Distilled QAT (0.3 CE + 0.7 KL, T=1.5, in_proj_a/b=FP16) ===", flush=True)

    model, tok = load_pruned_qwen35(in_dir, device=args.device, dtype="bfloat16", grad_checkpointing=args.grad_checkpointing)
    teacher, _ = load_pruned_qwen35(in_dir, device=args.device, dtype="bfloat16")
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    apply_qwen35_fake_quant(model, head_mode="q4_0", quant_acts=True)
    examples = _tokenize_sft_rows(tok, train_rows, max_len=args.max_seq_len)
    opt = torch.optim.AdamW(model.parameters(), lr=args.qat_lr, weight_decay=0.01, betas=(0.9, 0.95))
    bs, ga = args.train_batch_size, max(1, args.grad_accum)
    micro_per_ep = math.ceil(len(examples) / bs)
    total_steps = math.ceil(micro_per_ep / ga) * args.qat_epochs
    warm = max(8, int(0.05 * total_steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: float(s + 1) / warm if s < warm else 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * (s - warm) / max(1, total_steps - warm)))
    )

    model.config.use_cache = False
    model.train()
    for ep in range(args.qat_epochs):
        random.shuffle(examples)
        l_hist: List[float] = []
        opt.zero_grad(set_to_none=True)
        for m_idx, i in enumerate(range(0, len(examples), bs)):
            batch = examples[i : i + bs]
            max_l = max(len(p) + len(r) for p, r, _ in batch)
            inp = torch.full((len(batch), max_l), tok.pad_token_id, dtype=torch.long, device=args.device)
            att = torch.zeros((len(batch), max_l), dtype=torch.long, device=args.device)
            for b, (p_ids, r_ids, _) in enumerate(batch):
                seq = p_ids + r_ids
                inp[b, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=args.device)
                att[b, : len(seq)] = 1

            s_logits = model(input_ids=inp, attention_mask=att, use_cache=False).logits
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
            win = min(ga, micro_per_ep - (m_idx // ga) * ga)
            (loss / float(win)).backward()
            l_hist.append(float(loss.item()))
            if ((m_idx + 1) % ga == 0) or (m_idx + 1 == micro_per_ep):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
        print(f"  S2 QAT ep{ep+1}/{args.qat_epochs}: loss={np.mean(l_hist):.4f}", flush=True)

    del teacher, opt, sched
    cleanup_gpu()

    rep = _load_report(work_dir)
    # Compare Q4_0 vs headq8 side-by-side!
    apply_qwen35_fake_quant(model, head_mode="q4_0", quant_acts=True)
    rep["stages"]["S2_QAT_Q4_0"] = _eval_model_v3(
        model, tok, eval_rows, label="S2_QAT_Q4_0", batch_size=args.eval_batch_size, device=args.device
    )
    apply_qwen35_fake_quant(model, head_mode="q8_0", quant_acts=True)
    rep["stages"]["S2_QAT_HeadQ8"] = _eval_model_v3(
        model, tok, eval_rows, label="S2_QAT_HeadQ8", batch_size=args.eval_batch_size, device=args.device
    )
    _save_report(work_dir, rep)

    save_clean_qwen35(model, out_dir, src_dir=in_dir)
    backup_dir = Path(args.backup_dir) if args.backup_dir else None
    mirror_to_backup(out_dir, work_dir, backup_dir)
    mirror_to_backup(work_dir / "eval_v3_report.json", work_dir, backup_dir)
    del model
    cleanup_gpu()


# ---------------------------------------------------------------------------
# Stage 3: Verifiable-Only GRPO (G=8, kl_coef=0.04, 190 steps)
# ---------------------------------------------------------------------------

def _seq_logprobs(model: Any, inp: Any, att: Any, p_len: int, r_len: int) -> Any:
    import torch.nn.functional as F

    logits = model(input_ids=inp, attention_mask=att, use_cache=False).logits
    sl = logits[:, p_len - 1 : p_len - 1 + r_len, :].float()
    tgt = inp[:, p_len : p_len + r_len]
    return F.log_softmax(sl, dim=-1).gather(-1, tgt.unsqueeze(-1)).squeeze(-1)


def run_stage3(args: argparse.Namespace, work_dir: Path, eval_rows: Sequence[Mapping[str, Any]]) -> None:
    import torch

    in_dir = work_dir / "stage2_qat"
    out_dir = work_dir / "stage3_grpo"
    rl_rows = load_jsonl(Path(args.data_dir) / "rl_prompts_v3.jsonl")
    random.shuffle(rl_rows)
    G = args.grpo_group_size
    pps = args.grpo_prompts_per_step
    mb = max(1, args.grpo_micro_batch)
    n_steps = min(args.grpo_steps, math.ceil(len(rl_rows) / pps))
    print(f"\n=== STAGE 3: Verifiable-Only GRPO (steps={n_steps}, G={G}, kl_coef={args.grpo_kl_coef}) ===", flush=True)

    model, tok = load_pruned_qwen35(in_dir, device=args.device, dtype="bfloat16", grad_checkpointing=args.grad_checkpointing)
    ref_model, _ = load_pruned_qwen35(in_dir, device=args.device, dtype="bfloat16")
    apply_qwen35_fake_quant(model, head_mode="q4_0", quant_acts=True)
    apply_qwen35_fake_quant(ref_model, head_mode="q4_0", quant_acts=True)
    ref_model.eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)

    opt = torch.optim.AdamW(model.parameters(), lr=args.grpo_lr, weight_decay=0.0, betas=(0.9, 0.95))
    eos_ids = _special_eos_ids(tok)
    stop_set = set(eos_ids)
    rew_hist: List[float] = []

    for step in range(n_steps):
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
                g_res = grade_grpo_v3_row(txt, row)
                rewards[bi, gi] = float(g_res["reward"])
                rew_hist.append(float(g_res["reward"]))

        r_mean = rewards.mean(dim=1, keepdim=True)
        r_std = rewards.std(dim=1, keepdim=True, unbiased=False)
        if not (r_std.squeeze(-1) > 1e-4).any():
            del gen, att_full, resp_mask
            continue
        adv = torch.where(r_std > 1e-4, (rewards - r_mean) / (r_std + 1e-6), torch.zeros_like(rewards))
        adv_flat = adv.reshape(B * G, 1).clamp(-4.0, 4.0)

        with torch.no_grad():
            old_lp = torch.cat([_seq_logprobs(model, gen[c0 : c0 + mb], att_full[c0 : c0 + mb], p_len, r_len) for c0 in range(0, B * G, mb)], dim=0)
            ref_lp = torch.cat([_seq_logprobs(ref_model, gen[c0 : c0 + mb], att_full[c0 : c0 + mb], p_len, r_len) for c0 in range(0, B * G, mb)], dim=0)

        model.train()
        opt.zero_grad(set_to_none=True)
        denom = resp_mask.sum().clamp(min=1.0)
        for c0 in range(0, B * G, mb):
            c1 = min(c0 + mb, B * G)
            mc = resp_mask[c0:c1]
            if float(mc.sum().item()) == 0.0:
                continue
            cur_lp = _seq_logprobs(model, gen[c0:c1], att_full[c0:c1], p_len, r_len)
            loss_c = _grpo_k3_loss(cur_lp, old_lp[c0:c1], ref_lp[c0:c1], adv_flat[c0:c1], mc, clip_eps=0.2, kl_beta=args.grpo_kl_coef)
            (loss_c * (mc.sum() / denom)).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        del gen, att_full, old_lp, ref_lp, resp_mask
        if (step + 1) % 25 == 0 or (step + 1) == n_steps:
            print(f"  S3 GRPO step {step+1}/{n_steps}: mean_rew={np.mean(rew_hist[-200:]):.3f}", flush=True)
        if (step + 1) % 50 == 0 and (step + 1) < n_steps:
            ckpt_dir = work_dir / "stage3_grpo_latest"
            save_clean_qwen35(model, ckpt_dir, src_dir=in_dir)
            apply_qwen35_fake_quant(model, head_mode="q4_0", quant_acts=True)
            (ckpt_dir / "grpo_step.json").write_text(json.dumps({"step": step + 1}), encoding="utf-8")
            mirror_to_backup(ckpt_dir, work_dir, Path(args.backup_dir) if args.backup_dir else None)

    del ref_model, opt
    cleanup_gpu()

    apply_qwen35_fake_quant(model, head_mode="q4_0", quant_acts=True)
    s3_rep = _eval_model_v3(
        model, tok, eval_rows, label="S3_GRPO_Q4_0", batch_size=args.eval_batch_size, device=args.device
    )
    rep = _load_report(work_dir)
    rep["stages"]["S3_GRPO_Q4_0"] = s3_rep
    s2_rep = rep["stages"].get("S2_QAT_Q4_0")
    if s2_rep:
        promoted, reason = should_promote_v3_grpo(s2_rep, s3_rep)
    else:
        promoted, reason = True, "PROMOTED (no S2 Q4_0 baseline)"
    print(f"  [Promotion Gate] {reason}", flush=True)
    rep["decisions"]["stage3_promotion"] = {
        "promoted": promoted,
        "reason": reason,
        "selected_dir": str(out_dir if promoted else in_dir),
    }
    _save_report(work_dir, rep)
    save_clean_qwen35(model, out_dir, src_dir=in_dir)
    backup_dir = Path(args.backup_dir) if args.backup_dir else None
    mirror_to_backup(out_dir, work_dir, backup_dir)
    mirror_to_backup(work_dir / "eval_v3_report.json", work_dir, backup_dir)
    del model
    cleanup_gpu()


# ---------------------------------------------------------------------------
# Stage 4: FSM Eval + 3 BSCT v3 Exports + Release Tarball
# ---------------------------------------------------------------------------

def export_pruned_model_to_bsct_v3(
    model_dir: Path,
    out_path: Path,
    *,
    head_quant: int,
    dn_state_fp16: bool,
    max_seq_len: int = 2048,
) -> Dict[str, Any]:
    """Export trained pruned `Qwen3_5ForCausalLM` directly using `export_qwen35_bsct.write_bsct_v3_file`."""
    import torch

    keep_meta = json.loads((model_dir / "keep_ids.json").read_text(encoding="utf-8"))
    keep_ids = keep_meta["keep_ids"]
    src_tok_json = json.loads((model_dir / "source_tokenizer.json").read_text(encoding="utf-8"))
    vocab_table, sp_map = build_vocab_table_from_keep(src_tok_json, keep_ids)

    model, _ = load_pruned_qwen35(model_dir, device="cpu", dtype="fp32")
    cfg_raw = model.config
    layer_types = list(cfg_raw.layer_types)
    rp = getattr(cfg_raw, "rope_parameters", None) or {}
    hd = int(cfg_raw.head_dim)
    rot_dim = int(round(hd * float(rp.get("partial_rotary_factor", getattr(cfg_raw, "partial_rotary_factor", 0.25)))))
    rope_theta = float(rp.get("rope_theta", getattr(cfg_raw, "rope_theta", 10000000.0)))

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
        # CRITICAL: zero-centered RMSNorm -> pre-fold 1.0 + w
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
                # CRITICAL: linear_attn.norm.weight is PLAIN w (NOT 1.0 + w!)
                ly["dn_norm"] = la.norm.weight.detach().float().cpu().numpy()
                ly["out_proj"] = la.out_proj.weight.detach().float().cpu().numpy()
            layers.append(ly)

    del model
    cleanup_gpu()
    mname = f"biscuit-qwen3.5-532m-v3-{'hq8' if head_quant == BSCT_QUANT_Q8_0_ROW else 'q4'}-{'fp16dn' if dn_state_fp16 else 'fp32dn'}"
    total = write_bsct_v3_file(
        out_path,
        model_name=mname,
        vocab_table=vocab_table,
        special_ids=sp_map,
        cfg=cfg,
        embed_tokens=emb,
        layers=layers,
        final_norm_folded=final_norm,
        body_quant=BSCT_QUANT_Q4_0_TILE,
        lm_head_quant=head_quant,
        kv_quant=BSCT_KV_Q8_0,
        act_quant_default=BSCT_ACT_Q8,
        dn_state_fp16=dn_state_fp16,
    )
    return {
        "file": out_path.name,
        "bytes": total,
        "mib": round(total / (1024.0 * 1024.0), 2),
        "head_quant": "Q8_0_ROW" if head_quant == BSCT_QUANT_Q8_0_ROW else "Q4_0_TILE",
        "dn_state_fp16": dn_state_fp16,
    }


def run_stage4(args: argparse.Namespace, work_dir: Path, eval_rows: Sequence[Mapping[str, Any]]) -> None:
    print("\n=== STAGE 4: FSM Holdout Eval + BSCT v3 Exports + Release Bundle ===", flush=True)
    rep = _load_report(work_dir)
    dec = rep.get("decisions", {}).get("stage3_promotion")
    sel_dir = (work_dir / "stage2_qat") if (dec and not dec.get("promoted", True)) else (work_dir / "stage3_grpo")
    if not (sel_dir / "config.json").exists():
        sel_dir = work_dir / "stage2_qat"
    print(f"  [selected] {sel_dir.name}", flush=True)

    model, tok = load_pruned_qwen35(sel_dir, device=args.device, dtype="bfloat16")
    apply_qwen35_fake_quant(model, head_mode="q4_0", quant_acts=True)
    rep["stages"]["S4_Final_Q4_0_FSM"] = _eval_model_v3(
        model, tok, eval_rows, label="S4_Final_Q4_0_FSM", use_fsm=True, batch_size=args.eval_batch_size, device=args.device
    )
    del model
    cleanup_gpu()

    export_dir = work_dir / "release_v3"
    export_dir.mkdir(parents=True, exist_ok=True)
    specs = [
        ("biscuit-qwen35-532m-v3-q4_0-fp16dn.bsct", BSCT_QUANT_Q4_0_TILE, True),
        ("biscuit-qwen35-532m-v3-q4_0-fp32dn.bsct", BSCT_QUANT_Q4_0_TILE, False),
        ("biscuit-qwen35-532m-v3-headq8-fp16dn.bsct", BSCT_QUANT_Q8_0_ROW, True),
    ]
    artifacts: Dict[str, Any] = {}
    for fname, hq, fp16dn in specs:
        out_p = export_dir / fname
        info = export_pruned_model_to_bsct_v3(sel_dir, out_p, head_quant=hq, dn_state_fp16=fp16dn, max_seq_len=args.export_max_seq_len)
        artifacts[fname] = info
        print(f"  [export] {fname} -> {info['mib']:.2f} MiB", flush=True)

    shutil.copy2(sel_dir / "keep_ids.json", export_dir / "keep_ids.json")
    rep["exports"] = {"selected_checkpoint": sel_dir.name, "artifacts": artifacts}
    rep["generated_utc"] = _dt.datetime.now(_dt.timezone.utc).isoformat()
    _save_report(work_dir, rep)
    shutil.copy2(work_dir / "eval_v3_report.json", export_dir / "eval_v3_report.json")

    md = (
        "# Project Biscuit v3 (`Qwen3.5-532M`) — 100-Prompt Holdout Evaluation Report\n\n"
        + compare_eval_v3_stages(rep["stages"])
        + ("\n**Stage 3 Promotion Gate:** `" + dec["reason"] + "`\n" if dec else "")
    )
    (export_dir / "eval_v3_report.md").write_text(md, encoding="utf-8")
    (work_dir / "eval_v3_report.md").write_text(md, encoding="utf-8")

    tar_path = work_dir / "biscuit_v3_release.tar.gz"
    with tarfile.open(tar_path, "w:gz") as tf:
        for fp in sorted(export_dir.iterdir()):
            tf.add(fp, arcname=fp.name)
    print("\n" + md, flush=True)
    print(f"  [bundle] {tar_path} ({tar_path.stat().st_size / (1024*1024):.1f} MiB)", flush=True)
    backup_dir = Path(args.backup_dir) if args.backup_dir else None
    mirror_to_backup(export_dir, work_dir, backup_dir)
    mirror_to_backup(tar_path, work_dir, backup_dir)
    mirror_to_backup(work_dir / "eval_v3_report.json", work_dir, backup_dir)
    mirror_to_backup(work_dir / "eval_v3_report.md", work_dir, backup_dir)


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Project Biscuit v3 A100 Qwen3.5 post-training pipeline.")
    p.add_argument("--stage", default="all", choices=["all", "0", "1", "2", "3", "4"])
    p.add_argument("--work-dir", required=True)
    p.add_argument("--data-dir", default=str(V3_DATA_DIR))
    p.add_argument("--base-model", default="Qwen/Qwen3.5-0.8B")
    p.add_argument("--vocab-size", type=int, default=32768)
    p.add_argument("--multilingual-reserve", type=int, default=4096)
    p.add_argument("--max-seq-len", type=int, default=1024)
    p.add_argument("--export-max-seq-len", type=int, default=2048)
    p.add_argument("--device", default="cuda")
    p.add_argument("--seed", type=int, default=20261229)
    p.add_argument("--offline-data", action="store_true")
    p.add_argument("--sft-epochs", type=int, default=2)
    p.add_argument("--sft-lr", type=float, default=2e-5)
    p.add_argument("--sft-kl-lambda", type=float, default=0.15)
    p.add_argument("--qat-epochs", type=int, default=1)
    p.add_argument("--qat-lr", type=float, default=1.5e-5)
    p.add_argument("--grpo-steps", type=int, default=190)
    p.add_argument("--grpo-group-size", type=int, default=8)
    p.add_argument("--grpo-prompts-per-step", type=int, default=4)
    p.add_argument("--grpo-micro-batch", type=int, default=8)
    p.add_argument("--grpo-kl-coef", type=float, default=0.04)
    p.add_argument("--grpo-lr", type=float, default=6e-6)
    p.add_argument("--train-batch-size", type=int, default=8)
    p.add_argument("--grad-accum", type=int, default=2)
    p.add_argument("--eval-batch-size", type=int, default=16)
    p.add_argument("--grad-checkpointing", action="store_true", default=False)
    p.add_argument("--skip-s0-eval", action="store_true", default=False)
    p.add_argument("--backup-dir", default="", help="Optional mirror dir (e.g. /content/drive/MyDrive/biscuit_v3_work)")
    p.add_argument("--resume", action="store_true", default=False, help="Restore from --backup-dir and skip completed stages")
    return p


def auto_size(args: argparse.Namespace) -> None:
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
    print(f"  [auto-size] VRAM={vram:.1f} GiB | bs={args.train_batch_size}x{args.grad_accum} | gc={args.grad_checkpointing}", flush=True)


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
    auto_size(args)
    set_seed(args.seed)
    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    eval_path = Path(args.data_dir) / "eval_v3_100.jsonl"
    eval_rows = load_eval_v3_100(eval_path if eval_path.exists() else DEFAULT_EVAL_V3_PATH)
    backup_dir = Path(args.backup_dir) if args.backup_dir else None
    if args.resume and backup_dir is not None:
        for rel in ("eval_v3_report.json", "stage0_pruned", "stage1_sft_kl", "stage2_qat", "stage3_grpo"):
            restore_from_backup(rel, work_dir, backup_dir)
    stage_ckpt = {
        "0": work_dir / "stage0_pruned" / "config.json",
        "1": work_dir / "stage1_sft_kl" / "config.json",
        "2": work_dir / "stage2_qat" / "config.json",
        "3": work_dir / "stage3_grpo" / "config.json",
        "4": work_dir / "biscuit_v3_release.tar.gz",
    }
    stages = ["0", "1", "2", "3", "4"] if args.stage == "all" else [args.stage]
    for st in stages:
        if args.resume and stage_ckpt[st].exists():
            print(f"STAGE_V3_SKIP:{st} (checkpoint exists: {stage_ckpt[st]})", flush=True)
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
        elif st == "4":
            run_stage4(args, work_dir, eval_rows)
        cleanup_gpu()
        print(f"STAGE_V3_DONE:{st} ({time.time() - t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
