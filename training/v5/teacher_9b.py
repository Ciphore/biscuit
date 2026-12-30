"""Sliced Qwen3.5-9B Teacher Loader & Exact Generalized JSD Loss (Project Biscuit v5).

Why this works mathematically with ZERO tokenizer translation:
  ``Qwen/Qwen3.5-9B`` and ``Qwen/Qwen3.5-0.8B`` share the BYTE-IDENTICAL
  248,320-token ``tokenizer.json`` (verified sha256:
  ``5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42``).
  Loading ONLY ``model.language_model.*`` + ``lm_head.weight`` (skipping all
  333 ``model.visual.*`` and 15 ``mtp.*`` tensors) and slicing both
  ``embed_tokens.weight`` and ``lm_head.weight`` by ``v4``'s exact 32,768
  ``keep_ids`` yields an 18x larger BF16 teacher (~7.188B params, 13.39 GiB
  weights) that consumes identical token IDs (0..32767) and outputs exact
  ``[B, T, 32768]`` logits!

Pure-NumPy helpers (``extract_sliced_teacher_state_numpy``,
``np_generalized_jsd_loss``) enable full zero-GPU parity tests.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np

from training.v3.export_qwen35_bsct import SafetensorsReader
from training.v3.train_v3 import _import_qwen35_classes

DEFAULT_TEACHER_REPO = "Qwen/Qwen3.5-9B"

# Skip vision encoder and MTP tensors when loading text-only distillation teacher.
_SKIP_PREFIXES = ("model.visual.", "visual.", "mtp.")


def _should_skip_teacher_key(key: str) -> bool:
    return key.startswith(_SKIP_PREFIXES)


def _resolve_backbone_src_key(param_name: str, src_keys: Set[str]) -> Optional[str]:
    """Map ``Qwen3_5ForCausalLM`` parameter name to safetensors key."""
    candidates: List[str] = []
    if param_name.startswith("model."):
        candidates.append(f"model.language_model.{param_name[len('model.'):]}")
    else:
        candidates.append(f"model.language_model.{param_name}")
    candidates.append(param_name)
    for cand in candidates:
        if cand in src_keys and not _should_skip_teacher_key(cand):
            return cand
    return None


def _slice_rows(arr: np.ndarray, keep_arr: np.ndarray, hidden_size: int) -> np.ndarray:
    out = np.zeros((len(keep_arr), int(hidden_size)), dtype=np.float32)
    valid = (keep_arr >= 0) & (keep_arr < arr.shape[0])
    out[valid] = arr[keep_arr[valid]]
    return out


def populate_sliced_teacher_from_safetensors(
    raw_dir: Path,
    keep_ids: Sequence[int],
    param_targets: Mapping[str, Tuple[int, ...]],
    assign_fn: Callable[[str, np.ndarray], None],
    *,
    hidden_size: Optional[int] = None,
) -> Dict[str, Any]:
    """Stream-load & slice teacher safetensors into ``param_targets`` with 100% check.

    Handles both untied (separate ``lm_head.weight`` + ``embed_tokens.weight``,
    like ``Qwen/Qwen3.5-9B``) and tied (no ``lm_head.weight`` -> fallback to
    ``embed_tokens.weight``) checkpoints while strictly skipping all
    ``model.visual.*`` and ``mtp.*`` keys.

    Raises ``KeyError`` / ``ValueError`` / ``RuntimeError`` if ANY parameter in
    ``param_targets`` is missing, shape-mismatched, or left unpopulated.
    """
    keep_arr = np.asarray(keep_ids, dtype=np.int64)
    if keep_arr.ndim != 1 or len(keep_arr) == 0:
        raise ValueError("keep_ids must be a non-empty 1-D sequence of token IDs")
    if "model.embed_tokens.weight" not in param_targets:
        raise KeyError("param_targets missing 'model.embed_tokens.weight'")

    emb_shape = tuple(param_targets["model.embed_tokens.weight"])
    h_size = int(hidden_size) if hidden_size is not None else int(emb_shape[1])
    if emb_shape != (len(keep_arr), h_size):
        raise ValueError(f"embed_tokens shape {emb_shape} != ({len(keep_arr)}, {h_size})")

    populated: Set[str] = set()
    skipped_visual = 0
    skipped_mtp = 0

    with SafetensorsReader(Path(raw_dir)) as reader:
        all_keys = reader.keys()
        src_keys = set(all_keys)
        for k in all_keys:
            if k.startswith(("model.visual.", "visual.")):
                skipped_visual += 1
            elif k.startswith("mtp."):
                skipped_mtp += 1

        emb_src = "model.language_model.embed_tokens.weight"
        if emb_src not in src_keys:
            if "model.embed_tokens.weight" in src_keys:
                emb_src = "model.embed_tokens.weight"
            else:
                raise KeyError("Teacher safetensors missing embed_tokens.weight")

        emb_full = reader.get_f32(emb_src)
        if emb_full.ndim != 2 or emb_full.shape[1] != h_size:
            raise ValueError(f"Teacher embed_tokens shape {emb_full.shape} incompatible with H={h_size}")
        if int(keep_arr.max()) >= emb_full.shape[0] or int(keep_arr.min()) < 0:
            raise ValueError(
                f"keep_ids range [{int(keep_arr.min())}, {int(keep_arr.max())}] "
                f"out of bounds for teacher vocab {emb_full.shape[0]}"
            )
        emb_sliced = _slice_rows(emb_full, keep_arr, h_size)
        assign_fn("model.embed_tokens.weight", emb_sliced)
        populated.add("model.embed_tokens.weight")

        # Handle untied lm_head.weight (Qwen3.5-9B) vs tied fallback cleanly
        lm_head_used_fallback = False
        if "lm_head.weight" in param_targets:
            lm_shape = tuple(param_targets["lm_head.weight"])
            if lm_shape != (len(keep_arr), h_size):
                raise ValueError(f"lm_head shape {lm_shape} != ({len(keep_arr)}, {h_size})")
            if "lm_head.weight" in src_keys:
                del emb_full
                lm_full = reader.get_f32("lm_head.weight")
                if lm_full.ndim != 2 or lm_full.shape[1] != h_size or int(keep_arr.min()) < 0 or int(keep_arr.max()) >= lm_full.shape[0]:
                    raise ValueError(f"Teacher lm_head.weight shape {lm_full.shape} incompatible with keep_ids/H={h_size}")
                lm_sliced = _slice_rows(lm_full, keep_arr, h_size)
                del lm_full
                assign_fn("lm_head.weight", lm_sliced)
                del lm_sliced
            else:
                lm_head_used_fallback = True
                assign_fn("lm_head.weight", emb_sliced.copy())
                del emb_full
            populated.add("lm_head.weight")
        else:
            del emb_full
        del emb_sliced

        # Stream-load every remaining backbone parameter strictly once
        for name in sorted(param_targets.keys()):
            if name in ("model.embed_tokens.weight", "lm_head.weight"):
                continue
            exp_shape = tuple(param_targets[name])
            src_key = _resolve_backbone_src_key(name, src_keys)
            if src_key is None:
                raise KeyError(f"Missing teacher safetensors tensor for parameter {name!r}")
            arr = reader.get_f32(src_key)
            if tuple(arr.shape) != exp_shape:
                raise ValueError(f"Shape mismatch for {name!r} (from {src_key!r}): {tuple(arr.shape)} != {exp_shape}")
            assign_fn(name, arr)
            del arr
            populated.add(name)

    missing = sorted(set(param_targets.keys()) - populated)
    if missing:
        raise RuntimeError(f"Unpopulated teacher parameters ({len(missing)}): {missing[:10]}")

    return {
        "populated_count": len(populated),
        "skipped_visual": skipped_visual,
        "skipped_mtp": skipped_mtp,
        "lm_head_used_fallback": lm_head_used_fallback,
        "vocab_size": int(len(keep_arr)),
        "hidden_size": h_size,
    }


def extract_sliced_teacher_state_numpy(
    raw_dir: Path,
    keep_ids: Sequence[int],
    param_targets: Mapping[str, Tuple[int, ...]],
) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
    """Pure-NumPy helper for zero-GPU unit tests of safetensors slicing parity."""
    state: Dict[str, np.ndarray] = {}
    info = populate_sliced_teacher_from_safetensors(
        raw_dir,
        keep_ids,
        param_targets,
        lambda name, arr: state.__setitem__(name, np.array(arr, dtype=np.float32, copy=True)),
    )
    return state, info


def load_sliced_qwen35_teacher(
    teacher_repo: str = DEFAULT_TEACHER_REPO,
    keep_ids: Sequence[int] = (),
    *,
    device: str = "cuda",
    dtype: str = "bfloat16",
    attn_implementation: str = "sdpa",
) -> Tuple[Any, Dict[str, Any]]:
    """Load vocabulary-sliced ``Qwen/Qwen3.5-9B`` text backbone in BF16 (13.39 GiB VRAM).

    Skips all 333 ``model.visual.*`` and 15 ``mtp.*`` tensors, slices both
    ``embed_tokens.weight`` and ``lm_head.weight`` by ``keep_ids``, allocates
    directly on ``device`` via ``meta`` + ``to_empty`` (avoiding ~40 GiB FP32
    CPU RAM spike), restores exact FP32 RoPE buffers, asserts 100% of
    ``model.named_parameters()`` are populated, freezes every weight, and
    returns ``(teacher_model, load_info)``.
    """
    import torch

    if not keep_ids:
        raise ValueError("keep_ids must be non-empty")

    local_path = Path(teacher_repo)
    if local_path.exists():
        raw_dir = local_path
    else:
        from huggingface_hub import snapshot_download

        raw_dir = Path(
            snapshot_download(
                teacher_repo,
                allow_patterns=["config.json", "model.safetensors*", "tokenizer*.json"],
            )
        )

    cfg_raw = json.loads((raw_dir / "config.json").read_text(encoding="utf-8"))
    tcfg = dict(cfg_raw["text_config"]) if "text_config" in cfg_raw else dict(cfg_raw)
    tcfg["vocab_size"] = len(keep_ids)
    # Qwen/Qwen3.5-9B is untied (separate embed_tokens & lm_head). Setting False
    # also works cleanly when lm_head is absent via populate_sliced_teacher_from_safetensors.
    tcfg["tie_word_embeddings"] = False
    # Raw Qwen3.5-9B eos_token_id (248044) is out of bounds for vocab_size=32768;
    # teacher is forward-only (never calls .generate), so clear eos/pad IDs cleanly.
    tcfg["eos_token_id"] = None
    tcfg["pad_token_id"] = None
    tcfg["dtype"] = dtype
    tcfg["use_cache"] = False

    Qwen3_5TextConfig, Qwen3_5ForCausalLM = _import_qwen35_classes()
    text_cfg = Qwen3_5TextConfig(**tcfg)
    text_cfg._attn_implementation = attn_implementation
    text_cfg.tie_word_embeddings = False

    td = torch.bfloat16 if dtype == "bfloat16" else torch.float32
    target_device = torch.device(device)

    # Allocate on meta in target dtype first, then materialize directly on target_device
    # to avoid ~40 GiB FP32 CPU RAM spike and slow random init of 7.19B parameters.
    prev_default_dtype = torch.get_default_dtype()
    try:
        torch.set_default_dtype(td)
        with torch.device("meta"):
            model = Qwen3_5ForCausalLM(text_cfg)
    finally:
        torch.set_default_dtype(prev_default_dtype)

    model = model.to_empty(device=target_device)
    # Reinitialize non-persistent RoPE buffers (inv_freq / original_inv_freq) in exact FP32!
    rot_emb = getattr(getattr(model, "model", None), "rotary_emb", None)
    if rot_emb is not None:
        fresh_rot = type(rot_emb)(config=text_cfg)
        model.model.rotary_emb = fresh_rot.to(device=target_device)

    param_map = dict(model.named_parameters())
    param_shapes = {n: tuple(p.shape) for n, p in param_map.items()}

    def _assign(name: str, arr: np.ndarray) -> None:
        with torch.no_grad():
            p = param_map[name]
            p.copy_(torch.from_numpy(arr).to(device=p.device, dtype=td))

    info = populate_sliced_teacher_from_safetensors(
        raw_dir,
        keep_ids,
        param_shapes,
        _assign,
        hidden_size=int(tcfg["hidden_size"]),
    )

    for b_name, buf in model.named_buffers():
        if buf.is_floating_point() and not bool(torch.all(torch.isfinite(buf)).item()):
            raise RuntimeError(f"Non-finite buffer {b_name!r} after teacher materialization")

    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    total_params = sum(p.numel() for p in model.parameters())
    tied = bool(model.lm_head.weight.data_ptr() == model.model.embed_tokens.weight.data_ptr())
    if not info["lm_head_used_fallback"] and tied:
        raise RuntimeError("Untied teacher unexpectedly shares embed_tokens and lm_head storage")
    info["teacher_repo"] = str(teacher_repo)
    info["total_params"] = int(total_params)
    info["total_params_b"] = round(total_params / 1e9, 3)
    info["est_vram_gib_bf16"] = round((total_params * 2) / (1024.0 ** 3), 2)
    info["tied"] = tied
    return model, info


# ---------------------------------------------------------------------------
# Numerically Stable Generalized JSD & Forward KL (PyTorch + pure-NumPy)
# ---------------------------------------------------------------------------

def _validate_jsd_hparams(beta: float, temperature: float) -> Tuple[float, float]:
    b = float(beta)
    t = float(temperature)
    if not (0.0 <= b <= 1.0):
        raise ValueError(f"beta must be in [0.0, 1.0], got {beta}")
    if not (t > 0.0 and math.isfinite(t)):
        raise ValueError(f"temperature must be finite and > 0, got {temperature}")
    return b, t


def generalized_jsd_loss(
    student_logits: Any,
    teacher_logits: Any,
    *,
    beta: float = 0.5,
    temperature: float = 1.5,
) -> Any:
    """Exact temperature-scaled Generalized Jensen-Shannon Divergence (GKD, ICLR 2024).

    Computed strictly in ``float32`` via ``log_softmax`` + ``logaddexp`` for zero
    ``NaN`` / ``Inf`` even on extreme logits (e.g. ``±40``):
      - ``beta = 0.0`` -> pure forward KL:  ``T^2 * KL(p_T || p_S)``
      - ``beta = 1.0`` -> pure reverse KL:  ``T^2 * KL(p_S || p_T)``
      - ``0 < beta < 1`` -> ``T^2 * (beta * KL(p_S || m) + (1 - beta) * KL(p_T || m))``
        where ``m = beta * p_S + (1 - beta) * p_T`` (symmetric at ``beta = 0.5``).
    """
    import torch
    import torch.nn.functional as F

    b, t = _validate_jsd_hparams(beta, temperature)
    if student_logits.shape != teacher_logits.shape:
        raise ValueError(
            f"Logit shape mismatch in generalized_jsd_loss: {tuple(student_logits.shape)} != {tuple(teacher_logits.shape)}"
        )
    if student_logits.numel() == 0 or student_logits.shape[0] == 0:
        raise ValueError("generalized_jsd_loss received empty logits tensor")

    log_p_s = F.log_softmax(student_logits.float() / t, dim=-1)
    log_p_t = F.log_softmax(teacher_logits.detach().float() / t, dim=-1)

    if b == 0.0:
        p_t = torch.exp(log_p_t)
        kl = torch.where(p_t > 0.0, p_t * (log_p_t - log_p_s), 0.0).sum(dim=-1)
        return (kl.clamp_min(0.0).mean()) * (t * t)

    if b == 1.0:
        p_s = torch.exp(log_p_s)
        kl = torch.where(p_s > 0.0, p_s * (log_p_s - log_p_t), 0.0).sum(dim=-1)
        return (kl.clamp_min(0.0).mean()) * (t * t)

    log_m = torch.logaddexp(log_p_s + math.log(b), log_p_t + math.log(1.0 - b))
    p_s = torch.exp(log_p_s)
    kl_s_m = torch.where(p_s > 0.0, p_s * (log_p_s - log_m), 0.0).sum(dim=-1)
    del p_s
    p_t = torch.exp(log_p_t)
    kl_t_m = torch.where(p_t > 0.0, p_t * (log_p_t - log_m), 0.0).sum(dim=-1)
    del p_t
    jsd = (b * kl_s_m + (1.0 - b) * kl_t_m).clamp_min(0.0)
    return jsd.mean() * (t * t)


def forward_kl_loss(
    student_logits: Any,
    teacher_logits: Any,
    *,
    temperature: float = 1.5,
) -> Any:
    """Temperature-scaled forward KL ``T^2 * KL(p_T || p_S)`` (safe float32)."""
    return generalized_jsd_loss(student_logits, teacher_logits, beta=0.0, temperature=temperature)


def np_log_softmax(z: np.ndarray) -> np.ndarray:
    zf = np.asarray(z, dtype=np.float64)
    zmax = np.max(zf, axis=-1, keepdims=True)
    shifted = zf - zmax
    return shifted - np.log(np.sum(np.exp(shifted), axis=-1, keepdims=True))


def np_generalized_jsd_loss(
    student_logits: np.ndarray,
    teacher_logits: np.ndarray,
    *,
    beta: float = 0.5,
    temperature: float = 1.5,
) -> float:
    """Pure-NumPy float64 mirror of ``generalized_jsd_loss`` for zero-GPU verification."""
    b, t = _validate_jsd_hparams(beta, temperature)
    log_p_s = np_log_softmax(np.asarray(student_logits, dtype=np.float64) / t)
    log_p_t = np_log_softmax(np.asarray(teacher_logits, dtype=np.float64) / t)
    p_s = np.exp(log_p_s)
    p_t = np.exp(log_p_t)

    if b == 0.0:
        term = np.where(p_t > 0.0, p_t * (log_p_t - log_p_s), 0.0)
        return float(max(0.0, np.mean(np.sum(term, axis=-1))) * (t * t))

    if b == 1.0:
        term = np.where(p_s > 0.0, p_s * (log_p_s - log_p_t), 0.0)
        return float(max(0.0, np.mean(np.sum(term, axis=-1))) * (t * t))

    log_m = np.logaddexp(log_p_s + math.log(b), log_p_t + math.log(1.0 - b))
    kl_s_m = np.sum(np.where(p_s > 0.0, p_s * (log_p_s - log_m), 0.0), axis=-1)
    kl_t_m = np.sum(np.where(p_t > 0.0, p_t * (log_p_t - log_m), 0.0), axis=-1)
    jsd = np.maximum(0.0, b * kl_s_m + (1.0 - b) * kl_t_m)
    return float(np.mean(jsd) * (t * t))


__all__ = [
    "DEFAULT_TEACHER_REPO",
    "extract_sliced_teacher_state_numpy",
    "forward_kl_loss",
    "generalized_jsd_loss",
    "load_sliced_qwen35_teacher",
    "np_generalized_jsd_loss",
    "populate_sliced_teacher_from_safetensors",
]
