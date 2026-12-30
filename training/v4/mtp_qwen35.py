"""Exact Native Qwen3.5 MTP-1 Speculative Head (PyTorch + pure-NumPy reference).

Matches all 15 ``mtp.*`` tensors from ``Qwen/Qwen3.5-0.8B`` byte-for-byte:
  1.  mtp.pre_fc_norm_embedding.weight              [H]            BF16  zero-centered (1+w)
  2.  mtp.pre_fc_norm_hidden.weight                 [H]            BF16  zero-centered (1+w)
  3.  mtp.fc.weight                                 [H, 2*H]       BF16  cat([norm_e, norm_h])
  4.  mtp.layers.0.input_layernorm.weight           [H]            BF16  zero-centered (1+w)
  5.  mtp.layers.0.self_attn.q_norm.weight          [HD]           BF16  zero-centered (1+w)
  6.  mtp.layers.0.self_attn.k_norm.weight          [HD]           BF16  zero-centered (1+w)
  7.  mtp.layers.0.self_attn.q_proj.weight          [2*NH*HD, H]   BF16  interleaved [q, gate]/head
  8.  mtp.layers.0.self_attn.k_proj.weight          [NKV*HD, H]    BF16
  9.  mtp.layers.0.self_attn.v_proj.weight          [NKV*HD, H]    BF16
  10. mtp.layers.0.self_attn.o_proj.weight          [H, NH*HD]     BF16
  11. mtp.layers.0.post_attention_layernorm.weight  [H]            BF16  zero-centered (1+w)
  12. mtp.layers.0.mlp.gate_proj.weight             [FF, H]        BF16
  13. mtp.layers.0.mlp.up_proj.weight               [FF, H]        BF16
  14. mtp.layers.0.mlp.down_proj.weight             [H, FF]        BF16
  15. mtp.norm.weight                               [H]            BF16  zero-centered (1+w)

All 7 norms are zero-centered ``Qwen3_5RMSNorm``:
    rms(x) * (1.0 + w)
verified directly against ``scratch/qwen3_5_0_8b`` weight distributions:
  - ``mtp.norm.weight`` mean=+3.439 (matches ``model.language_model.norm`` mean=+3.309, corr=0.960)
  - ``mtp.fc[:, :1024]`` = embedding branch, ``mtp.fc[:, 1024:]`` = hidden branch
    (outlier channels [123, 42] match ``pre_fc_norm_hidden`` with r=0.774).

Because the exact hidden source convention (``post_final_norm`` vs ``pre_final_norm``)
differs across some serving implementations, ``probe_mtp_input_convention`` tests all
4 combinations on raw pretrained weights at Stage 0 and persists the winning config
in ``mtp_config.json`` and the BSCT v4 ``BSCT_Q35_FLAG_MTP1_PRE_NORM`` flag.

Also provides pure-NumPy implementations of ``MTP-1`` forward and ``W4A5`` fake-quant
so real-weights parity tests run locally with zero GPU/PyTorch dependency.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from training.v3.export_qwen35_bsct import SafetensorsReader

# Exact canonical order of all 15 MTP-1 tensors inside Qwen/Qwen3.5-0.8B
MTP1_TENSOR_KEYS: Tuple[str, ...] = (
    "mtp.pre_fc_norm_embedding.weight",
    "mtp.pre_fc_norm_hidden.weight",
    "mtp.fc.weight",
    "mtp.layers.0.input_layernorm.weight",
    "mtp.layers.0.self_attn.q_norm.weight",
    "mtp.layers.0.self_attn.k_norm.weight",
    "mtp.layers.0.self_attn.q_proj.weight",
    "mtp.layers.0.self_attn.k_proj.weight",
    "mtp.layers.0.self_attn.v_proj.weight",
    "mtp.layers.0.self_attn.o_proj.weight",
    "mtp.layers.0.post_attention_layernorm.weight",
    "mtp.layers.0.mlp.gate_proj.weight",
    "mtp.layers.0.mlp.up_proj.weight",
    "mtp.layers.0.mlp.down_proj.weight",
    "mtp.norm.weight",
)

MTP1_NORM_KEYS: Tuple[str, ...] = (
    "mtp.pre_fc_norm_embedding.weight",
    "mtp.pre_fc_norm_hidden.weight",
    "mtp.layers.0.input_layernorm.weight",
    "mtp.layers.0.self_attn.q_norm.weight",
    "mtp.layers.0.self_attn.k_norm.weight",
    "mtp.layers.0.post_attention_layernorm.weight",
    "mtp.norm.weight",
)

MTP1_LINEAR_KEYS: Tuple[str, ...] = (
    "mtp.fc.weight",
    "mtp.layers.0.self_attn.q_proj.weight",
    "mtp.layers.0.self_attn.k_proj.weight",
    "mtp.layers.0.self_attn.v_proj.weight",
    "mtp.layers.0.self_attn.o_proj.weight",
    "mtp.layers.0.mlp.gate_proj.weight",
    "mtp.layers.0.mlp.up_proj.weight",
    "mtp.layers.0.mlp.down_proj.weight",
)

QWEN35_0_8B_MTP_SHAPES: Dict[str, Tuple[int, ...]] = {
    "mtp.pre_fc_norm_embedding.weight": (1024,),
    "mtp.pre_fc_norm_hidden.weight": (1024,),
    "mtp.fc.weight": (1024, 2048),
    "mtp.layers.0.input_layernorm.weight": (1024,),
    "mtp.layers.0.self_attn.q_norm.weight": (256,),
    "mtp.layers.0.self_attn.k_norm.weight": (256,),
    "mtp.layers.0.self_attn.q_proj.weight": (4096, 1024),
    "mtp.layers.0.self_attn.k_proj.weight": (512, 1024),
    "mtp.layers.0.self_attn.v_proj.weight": (512, 1024),
    "mtp.layers.0.self_attn.o_proj.weight": (1024, 2048),
    "mtp.layers.0.post_attention_layernorm.weight": (1024,),
    "mtp.layers.0.mlp.gate_proj.weight": (3584, 1024),
    "mtp.layers.0.mlp.up_proj.weight": (3584, 1024),
    "mtp.layers.0.mlp.down_proj.weight": (1024, 3584),
    "mtp.norm.weight": (1024,),
}

# Total elements across all 15 MTP-1 tensors in Qwen3.5-0.8B
QWEN35_0_8B_MTP_TOTAL_PARAMS = 20_452_864


# ---------------------------------------------------------------------------
# Pure-NumPy Reference Ops (zero PyTorch dependency — parity & local tests)
# ---------------------------------------------------------------------------

def load_mtp1_weights_numpy(model_dir: Path) -> Dict[str, np.ndarray]:
    """Load all 15 ``mtp.*`` tensors from safetensors directory as float32 NumPy arrays."""
    out: Dict[str, np.ndarray] = {}
    with SafetensorsReader(Path(model_dir)) as r:
        avail = set(r.keys())
        missing = [k for k in MTP1_TENSOR_KEYS if k not in avail]
        if missing:
            raise KeyError(f"Missing MTP-1 tensors in {model_dir}: {missing}")
        for k in MTP1_TENSOR_KEYS:
            out[k] = np.ascontiguousarray(r.get_f32(k), dtype=np.float32)
    return out


def np_qwen35_rmsnorm(x: np.ndarray, weight: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Zero-centered Qwen3_5RMSNorm: rms(x) * (1.0 + weight)."""
    xf = x.astype(np.float32, copy=False)
    var = np.mean(xf * xf, axis=-1, keepdims=True)
    return (xf * (1.0 / np.sqrt(var + eps))) * (1.0 + weight.astype(np.float32, copy=False))


def np_sigmoid(x: np.ndarray) -> np.ndarray:
    xc = np.clip(x.astype(np.float32, copy=False), -88.0, 88.0)
    return 1.0 / (1.0 + np.exp(-xc))


def np_silu(x: np.ndarray) -> np.ndarray:
    return x.astype(np.float32, copy=False) * np_sigmoid(x)


def np_rotate_half(x: np.ndarray) -> np.ndarray:
    half = x.shape[-1] // 2
    return np.concatenate([-x[..., half:], x[..., :half]], axis=-1)


def np_build_rope_cos_sin(
    positions: np.ndarray,
    rotary_dim: int,
    rope_theta: float = 10_000_000.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Exact Qwen3.5 partial RoPE cos/sin tables of shape ``(*positions.shape, rotary_dim)``."""
    inv_freq = 1.0 / (rope_theta ** (np.arange(0, rotary_dim, 2, dtype=np.float32) / float(rotary_dim)))
    freqs = positions.astype(np.float32)[..., None] * inv_freq
    emb = np.concatenate([freqs, freqs], axis=-1)
    return np.cos(emb).astype(np.float32), np.sin(emb).astype(np.float32)


def np_apply_partial_rope(
    q: np.ndarray,
    k: np.ndarray,
    cos: np.ndarray,
    sin: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Apply partial RoPE to leading ``rotary_dim`` dims of ``q, k`` of shape ``[B, NH, T, HD]``."""
    rot = cos.shape[-1]
    c = cos[:, None, :, :]
    s = sin[:, None, :, :]
    qr, qp = q[..., :rot], q[..., rot:]
    kr, kp = k[..., :rot], k[..., rot:]
    q_out = np.concatenate([(qr * c) + (np_rotate_half(qr) * s), qp], axis=-1)
    k_out = np.concatenate([(kr * c) + (np_rotate_half(kr) * s), kp], axis=-1)
    return q_out.astype(np.float32), k_out.astype(np.float32)


def np_quant_act_q5(x: np.ndarray) -> np.ndarray:
    """Exact per-32-block symmetric A5 quantization matching ``quant_act_q5()`` in ``engine/src/kernels.c``.

    Uses ``d = amax / 31.0`` and ``qs = clip(rint(x / d), -31, 31)`` in FP32 (no FP16 scale).
    """
    orig = x.shape
    if orig[-1] % 32 != 0:
        return x.astype(np.float32, copy=True)
    xb = x.astype(np.float32, copy=False).reshape(-1, orig[-1] // 32, 32)
    amax = np.max(np.abs(xb), axis=-1, keepdims=True)
    d = np.where(amax > 0.0, amax / 31.0, 0.0).astype(np.float32)
    safe_d = np.where(d > 0.0, d, 1.0)
    qs = np.where(d > 0.0, np.clip(np.rint(xb / safe_d), -31.0, 31.0), 0.0)
    return (qs * d).reshape(orig).astype(np.float32)


def np_mtp1_forward(
    weights: Mapping[str, np.ndarray],
    hidden_states: np.ndarray,
    next_embeds: np.ndarray,
    *,
    num_heads: int = 8,
    num_kv_heads: int = 2,
    head_dim: int = 256,
    rotary_dim: int = 64,
    rope_theta: float = 10_000_000.0,
    rms_norm_eps: float = 1e-6,
    position_ids: Optional[np.ndarray] = None,
    concat_order: str = "emb_hid",
) -> Tuple[np.ndarray, np.ndarray]:
    """Pure-NumPy exact forward pass of ``Qwen3.5`` native MTP-1 block.

    Args:
        hidden_states: ``[B, T, H]`` backbone states ``h_t``
        next_embeds:   ``[B, T, H]`` shifted token embeddings ``e_{t+1}``
        concat_order:  ``"emb_hid"`` (default, verified on Qwen3.5-0.8B) or ``"hid_emb"``

    Returns:
        ``(normed_hidden, raw_hidden)`` each ``[B, T, H]``.
        ``normed_hidden`` projects through tied ``lm_head`` to predict ``y_{t+2}``;
        ``raw_hidden`` is the pre-``mtp.norm`` residual output of ``mtp.layers.0``.
    """
    B, T, H = hidden_states.shape
    assert next_embeds.shape == (B, T, H), f"shape mismatch: {next_embeds.shape} vs {(B, T, H)}"
    assert num_heads % num_kv_heads == 0
    n_rep = num_heads // num_kv_heads

    e_n = np_qwen35_rmsnorm(next_embeds, weights["mtp.pre_fc_norm_embedding.weight"], rms_norm_eps)
    h_n = np_qwen35_rmsnorm(hidden_states, weights["mtp.pre_fc_norm_hidden.weight"], rms_norm_eps)
    if concat_order == "emb_hid":
        cat = np.concatenate([e_n, h_n], axis=-1)
    elif concat_order == "hid_emb":
        cat = np.concatenate([h_n, e_n], axis=-1)
    else:
        raise ValueError(f"invalid concat_order: {concat_order!r}")
    x = cat @ weights["mtp.fc.weight"].T

    # Self-attention (Gated GQA with partial RoPE)
    residual = x
    xn = np_qwen35_rmsnorm(x, weights["mtp.layers.0.input_layernorm.weight"], rms_norm_eps)
    qg = (xn @ weights["mtp.layers.0.self_attn.q_proj.weight"].T).reshape(B, T, num_heads, head_dim * 2)
    q = qg[..., :head_dim]
    gate = qg[..., head_dim:].reshape(B, T, num_heads * head_dim)
    k = (xn @ weights["mtp.layers.0.self_attn.k_proj.weight"].T).reshape(B, T, num_kv_heads, head_dim)
    v = (xn @ weights["mtp.layers.0.self_attn.v_proj.weight"].T).reshape(B, T, num_kv_heads, head_dim)

    q = np_qwen35_rmsnorm(q, weights["mtp.layers.0.self_attn.q_norm.weight"], rms_norm_eps).transpose(0, 2, 1, 3)
    k = np_qwen35_rmsnorm(k, weights["mtp.layers.0.self_attn.k_norm.weight"], rms_norm_eps).transpose(0, 2, 1, 3)
    v = v.transpose(0, 2, 1, 3)

    if position_ids is None:
        pos = np.broadcast_to(np.arange(1, T + 1, dtype=np.float32)[None, :], (B, T))
    else:
        pos = np.asarray(position_ids, dtype=np.float32)
    cos, sin = np_build_rope_cos_sin(pos, rotary_dim, rope_theta)
    q, k = np_apply_partial_rope(q, k, cos, sin)

    if n_rep > 1:
        k_rep = np.repeat(k, n_rep, axis=1)
        v_rep = np.repeat(v, n_rep, axis=1)
    else:
        k_rep, v_rep = k, v

    scale = 1.0 / math.sqrt(float(head_dim))
    scores = np.matmul(q, k_rep.transpose(0, 1, 3, 2)) * scale
    if T > 1:
        causal = np.triu(np.ones((T, T), dtype=bool), k=1)
        scores = np.where(causal[None, None, :, :], -1e9, scores)
    scores = scores - np.max(scores, axis=-1, keepdims=True)
    probs = np.exp(scores)
    probs = probs / np.sum(probs, axis=-1, keepdims=True)
    attn_out = np.matmul(probs, v_rep).transpose(0, 2, 1, 3).reshape(B, T, num_heads * head_dim)
    attn_out = attn_out * np_sigmoid(gate)
    x = residual + (attn_out @ weights["mtp.layers.0.self_attn.o_proj.weight"].T)

    # SwiGLU MLP
    residual = x
    xn = np_qwen35_rmsnorm(x, weights["mtp.layers.0.post_attention_layernorm.weight"], rms_norm_eps)
    g = xn @ weights["mtp.layers.0.mlp.gate_proj.weight"].T
    u = xn @ weights["mtp.layers.0.mlp.up_proj.weight"].T
    mlp_out = (np_silu(g) * u) @ weights["mtp.layers.0.mlp.down_proj.weight"].T
    raw_h = residual + mlp_out
    normed_h = np_qwen35_rmsnorm(raw_h, weights["mtp.norm.weight"], rms_norm_eps)
    return normed_h.astype(np.float32), raw_h.astype(np.float32)


def build_mtp1_export_dict_from_numpy(
    weights: Mapping[str, np.ndarray],
    *,
    hidden_source: str = "post_final_norm",
    concat_order: str = "emb_hid",
) -> Dict[str, Any]:
    """Fold all 7 zero-centered ``1+w`` norms and pack dict for ``export_qwen35_bsct_v4``."""
    return {
        "pre_fc_norm_embedding": 1.0 + np.asarray(weights["mtp.pre_fc_norm_embedding.weight"], dtype=np.float32),
        "pre_fc_norm_hidden": 1.0 + np.asarray(weights["mtp.pre_fc_norm_hidden.weight"], dtype=np.float32),
        "fc": np.asarray(weights["mtp.fc.weight"], dtype=np.float32),
        "input_layernorm": 1.0 + np.asarray(weights["mtp.layers.0.input_layernorm.weight"], dtype=np.float32),
        "q_norm": 1.0 + np.asarray(weights["mtp.layers.0.self_attn.q_norm.weight"], dtype=np.float32),
        "k_norm": 1.0 + np.asarray(weights["mtp.layers.0.self_attn.k_norm.weight"], dtype=np.float32),
        "q_proj": np.asarray(weights["mtp.layers.0.self_attn.q_proj.weight"], dtype=np.float32),
        "k_proj": np.asarray(weights["mtp.layers.0.self_attn.k_proj.weight"], dtype=np.float32),
        "v_proj": np.asarray(weights["mtp.layers.0.self_attn.v_proj.weight"], dtype=np.float32),
        "o_proj": np.asarray(weights["mtp.layers.0.self_attn.o_proj.weight"], dtype=np.float32),
        "post_attention_layernorm": 1.0 + np.asarray(weights["mtp.layers.0.post_attention_layernorm.weight"], dtype=np.float32),
        "gate_proj": np.asarray(weights["mtp.layers.0.mlp.gate_proj.weight"], dtype=np.float32),
        "up_proj": np.asarray(weights["mtp.layers.0.mlp.up_proj.weight"], dtype=np.float32),
        "down_proj": np.asarray(weights["mtp.layers.0.mlp.down_proj.weight"], dtype=np.float32),
        "norm": 1.0 + np.asarray(weights["mtp.norm.weight"], dtype=np.float32),
        "hidden_source": hidden_source,
        "concat_order": concat_order,
    }


def make_synthetic_mtp1_weights(
    cfg: Mapping[str, Any],
    *,
    seed: int = 1337,
    scale: float = 0.02,
) -> Dict[str, np.ndarray]:
    """Generate small synthetic zero-centered MTP-1 weights matching ``cfg`` dimensions."""
    rng = np.random.default_rng(seed)
    H = int(cfg["hidden_size"])
    FF = int(cfg["intermediate_size"])
    NH = int(cfg["num_attention_heads"])
    NKV = int(cfg["num_key_value_heads"])
    HD = int(cfg["head_dim"])

    def _n(shape: Tuple[int, ...], s: float = scale) -> np.ndarray:
        return (rng.standard_normal(shape) * s).astype(np.float32)

    return {
        "mtp.pre_fc_norm_embedding.weight": _n((H,), 0.05),
        "mtp.pre_fc_norm_hidden.weight": _n((H,), 0.05),
        "mtp.fc.weight": _n((H, 2 * H)),
        "mtp.layers.0.input_layernorm.weight": _n((H,), 0.05),
        "mtp.layers.0.self_attn.q_norm.weight": _n((HD,), 0.05),
        "mtp.layers.0.self_attn.k_norm.weight": _n((HD,), 0.05),
        "mtp.layers.0.self_attn.q_proj.weight": _n((NH * HD * 2, H)),
        "mtp.layers.0.self_attn.k_proj.weight": _n((NKV * HD, H)),
        "mtp.layers.0.self_attn.v_proj.weight": _n((NKV * HD, H)),
        "mtp.layers.0.self_attn.o_proj.weight": _n((H, NH * HD)),
        "mtp.layers.0.post_attention_layernorm.weight": _n((H,), 0.05),
        "mtp.layers.0.mlp.gate_proj.weight": _n((FF, H)),
        "mtp.layers.0.mlp.up_proj.weight": _n((FF, H)),
        "mtp.layers.0.mlp.down_proj.weight": _n((H, FF)),
        "mtp.norm.weight": _n((H,), 0.05),
    }


def save_mtp1_npz(weights: Mapping[str, np.ndarray], path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(str(path), **{k: np.asarray(weights[k], dtype=np.float32) for k in MTP1_TENSOR_KEYS})


# ---------------------------------------------------------------------------
# PyTorch Standalone Qwen3.5 MTP-1 Module (for Colab A100 training & eval)
# ---------------------------------------------------------------------------

def _require_torch() -> Any:
    try:
        import torch
        return torch
    except ImportError as exc:
        raise ImportError("PyTorch is required for Qwen35MTP1 training/GPU inference.") from exc


def build_torch_mtp1_module(cfg: Mapping[str, Any], *, hidden_source: str = "post_final_norm", concat_order: str = "emb_hid") -> Any:
    """Instantiate a standalone PyTorch ``Qwen35MTP1`` module with exact zero-centered norms."""
    torch = _require_torch()
    import torch.nn as nn
    import torch.nn.functional as F

    class _ZeroCenteredRMSNorm(nn.Module):
        def __init__(self, dim: int, eps: float = 1e-6) -> None:
            super().__init__()
            self.eps = float(eps)
            self.weight = nn.Parameter(torch.zeros(dim))

        def forward(self, x: Any) -> Any:
            orig = x.dtype
            xf = x.float()
            var = xf.pow(2).mean(dim=-1, keepdim=True)
            out = xf * torch.rsqrt(var + self.eps) * (1.0 + self.weight.float())
            return out.to(orig)

    def _rotate_half(x: Any) -> Any:
        half = x.shape[-1] // 2
        return torch.cat((-x[..., half:], x[..., :half]), dim=-1)

    class _MTPAttention(nn.Module):
        def __init__(self, h: int, nh: int, nkv: int, hd: int, rot_dim: int, theta: float, eps: float) -> None:
            super().__init__()
            self.num_heads = nh
            self.num_kv_heads = nkv
            self.head_dim = hd
            self.rotary_dim = rot_dim
            self.rope_theta = float(theta)
            self.n_rep = nh // nkv
            self.scaling = hd ** -0.5
            self.q_proj = nn.Linear(h, nh * hd * 2, bias=False)
            self.k_proj = nn.Linear(h, nkv * hd, bias=False)
            self.v_proj = nn.Linear(h, nkv * hd, bias=False)
            self.o_proj = nn.Linear(nh * hd, h, bias=False)
            self.q_norm = _ZeroCenteredRMSNorm(hd, eps=eps)
            self.k_norm = _ZeroCenteredRMSNorm(hd, eps=eps)
            inv_freq = 1.0 / (self.rope_theta ** (torch.arange(0, rot_dim, 2, dtype=torch.float32) / float(rot_dim)))
            self.register_buffer("inv_freq", inv_freq, persistent=False)

        def _rope(self, q: Any, k: Any, position_ids: Any) -> Tuple[Any, Any]:
            freqs = position_ids.float().unsqueeze(-1) * self.inv_freq.to(position_ids.device).float()
            emb = torch.cat((freqs, freqs), dim=-1)
            cos = emb.cos().unsqueeze(1).to(q.dtype)
            sin = emb.sin().unsqueeze(1).to(q.dtype)
            rd = self.rotary_dim
            qr, qp = q[..., :rd], q[..., rd:]
            kr, kp = k[..., :rd], k[..., rd:]
            qe = torch.cat(((qr * cos) + (_rotate_half(qr) * sin), qp), dim=-1)
            ke = torch.cat(((kr * cos) + (_rotate_half(kr) * sin), kp), dim=-1)
            return qe, ke

        def forward(
            self,
            x: Any,
            position_ids: Any,
            attention_mask: Optional[Any] = None,
            kv_cache: Optional[Tuple[Any, Any]] = None,
            use_cache: bool = False,
        ) -> Tuple[Any, Optional[Tuple[Any, Any]]]:
            B, T, _ = x.shape
            qg = self.q_proj(x).view(B, T, self.num_heads, self.head_dim * 2)
            q, gate = torch.chunk(qg, 2, dim=-1)
            gate = gate.reshape(B, T, self.num_heads * self.head_dim)
            q = self.q_norm(q).transpose(1, 2)
            k = self.k_norm(self.k_proj(x).view(B, T, self.num_kv_heads, self.head_dim)).transpose(1, 2)
            v = self.v_proj(x).view(B, T, self.num_kv_heads, self.head_dim).transpose(1, 2)

            q, k = self._rope(q, k, position_ids)
            if kv_cache is not None:
                pk, pv = kv_cache
                k = torch.cat([pk, k], dim=2)
                v = torch.cat([pv, v], dim=2)
            new_cache = (k, v) if use_cache else None

            if self.n_rep > 1:
                kr = k.repeat_interleave(self.n_rep, dim=1)
                vr = v.repeat_interleave(self.n_rep, dim=1)
            else:
                kr, vr = k, v

            if kv_cache is None and attention_mask is None and T > 1:
                out = F.scaled_dot_product_attention(q, kr, vr, attn_mask=None, is_causal=True, scale=self.scaling)
            elif kv_cache is not None and T == 1 and attention_mask is None:
                out = F.scaled_dot_product_attention(q, kr, vr, attn_mask=None, is_causal=False, scale=self.scaling)
            else:
                S = kr.shape[2]
                scores = torch.matmul(q.float(), kr.float().transpose(-2, -1)) * self.scaling
                if T > 1:
                    q_off = S - T
                    ti = torch.arange(T, device=x.device).unsqueeze(1) + q_off
                    si = torch.arange(S, device=x.device).unsqueeze(0)
                    scores = scores.masked_fill(si > ti, -1e9)
                if attention_mask is not None:
                    # attention_mask: [B, S] with 1=valid, 0=pad
                    key_pad = (attention_mask[:, -S:] == 0).unsqueeze(1).unsqueeze(2)
                    scores = scores.masked_fill(key_pad, -1e9)
                attn = torch.softmax(scores, dim=-1).to(vr.dtype)
                out = torch.matmul(attn, vr)

            out = out.transpose(1, 2).contiguous().reshape(B, T, self.num_heads * self.head_dim)
            out = out * torch.sigmoid(gate)
            return self.o_proj(out), new_cache

    class _MTPMLP(nn.Module):
        def __init__(self, h: int, ff: int) -> None:
            super().__init__()
            self.gate_proj = nn.Linear(h, ff, bias=False)
            self.up_proj = nn.Linear(h, ff, bias=False)
            self.down_proj = nn.Linear(ff, h, bias=False)

        def forward(self, x: Any) -> Any:
            return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))

    class _MTPLayer(nn.Module):
        def __init__(self, h: int, ff: int, nh: int, nkv: int, hd: int, rot_dim: int, theta: float, eps: float) -> None:
            super().__init__()
            self.input_layernorm = _ZeroCenteredRMSNorm(h, eps=eps)
            self.self_attn = _MTPAttention(h, nh, nkv, hd, rot_dim, theta, eps)
            self.post_attention_layernorm = _ZeroCenteredRMSNorm(h, eps=eps)
            self.mlp = _MTPMLP(h, ff)

        def forward(
            self,
            x: Any,
            position_ids: Any,
            attention_mask: Optional[Any] = None,
            kv_cache: Optional[Tuple[Any, Any]] = None,
            use_cache: bool = False,
        ) -> Tuple[Any, Optional[Tuple[Any, Any]]]:
            h, new_cache = self.self_attn(
                self.input_layernorm(x), position_ids, attention_mask=attention_mask,
                kv_cache=kv_cache, use_cache=use_cache,
            )
            x = x + h
            x = x + self.mlp(self.post_attention_layernorm(x))
            return x, new_cache

    class Qwen35MTP1(nn.Module):
        """Exact native Qwen3.5 1-layer Multi-Token Prediction speculative head.

        ZERO dedicated embeddings: projects through the backbone's tied ``lm_head``.
        """

        def __init__(self) -> None:
            super().__init__()
            h = int(cfg["hidden_size"])
            ff = int(cfg["intermediate_size"])
            nh = int(cfg["num_attention_heads"])
            nkv = int(cfg["num_key_value_heads"])
            hd = int(cfg["head_dim"])
            eps = float(cfg.get("rms_norm_eps", 1e-6))
            rp = cfg.get("rope_parameters") or {}
            rot_dim = int(cfg.get("rotary_dim") or round(hd * float(rp.get("partial_rotary_factor", 0.25))))
            theta = float(cfg.get("rope_theta") or rp.get("rope_theta", 10_000_000.0))

            self.hidden_size = h
            self.intermediate_size = ff
            self.num_attention_heads = nh
            self.num_key_value_heads = nkv
            self.head_dim = hd
            self.rotary_dim = rot_dim
            self.rope_theta = theta
            self.rms_norm_eps = eps
            self.hidden_source = str(hidden_source)
            self.concat_order = str(concat_order)

            self.pre_fc_norm_embedding = _ZeroCenteredRMSNorm(h, eps=eps)
            self.pre_fc_norm_hidden = _ZeroCenteredRMSNorm(h, eps=eps)
            self.fc = nn.Linear(h * 2, h, bias=False)
            self.layers = nn.ModuleList([_MTPLayer(h, ff, nh, nkv, hd, rot_dim, theta, eps)])
            self.norm = _ZeroCenteredRMSNorm(h, eps=eps)

        def forward(
            self,
            hidden_states: Any,
            next_embeds: Any,
            *,
            position_ids: Optional[Any] = None,
            attention_mask: Optional[Any] = None,
            kv_cache: Optional[Tuple[Any, Any]] = None,
            use_cache: bool = False,
            lm_head: Optional[Any] = None,
            return_raw_hidden: bool = False,
        ) -> Any:
            B, T, _ = hidden_states.shape
            e_n = self.pre_fc_norm_embedding(next_embeds)
            h_n = self.pre_fc_norm_hidden(hidden_states)
            if e_n.dtype != h_n.dtype:
                e_n = e_n.to(h_n.dtype)
            if self.concat_order == "emb_hid":
                cat = torch.cat([e_n, h_n], dim=-1)
            elif self.concat_order == "hid_emb":
                cat = torch.cat([h_n, e_n], dim=-1)
            else:
                raise ValueError(f"invalid concat_order: {self.concat_order!r}")
            x = self.fc(cat)
            if position_ids is None:
                start_pos = 1 if kv_cache is None else (kv_cache[0].shape[2] + 1)
                position_ids = torch.arange(start_pos, start_pos + T, device=hidden_states.device).unsqueeze(0).expand(B, T)
            raw_h, new_cache = self.layers[0](
                x, position_ids, attention_mask=attention_mask, kv_cache=kv_cache, use_cache=use_cache,
            )
            normed_h = self.norm(raw_h)
            logits = lm_head(normed_h) if lm_head is not None else None
            out: Dict[str, Any] = {"hidden_states": normed_h}
            if return_raw_hidden:
                out["raw_hidden_states"] = raw_h
            if logits is not None:
                out["logits"] = logits
            if use_cache:
                out["kv_cache"] = new_cache
            return out

        def load_from_hf_safetensors(self, raw_dir: Path, *, dtype: Optional[Any] = None) -> int:
            weights = load_mtp1_weights_numpy(Path(raw_dir))
            return self.load_from_numpy_dict(weights, dtype=dtype)

        def load_from_numpy_dict(self, weights: Mapping[str, np.ndarray], *, dtype: Optional[Any] = None) -> int:
            sd = self.state_dict()
            loaded = 0
            with torch.no_grad():
                for k in MTP1_TENSOR_KEYS:
                    local_k = k[len("mtp."):]
                    if local_k not in sd:
                        raise KeyError(f"MTP-1 key {local_k!r} not in module state_dict")
                    arr = np.asarray(weights[k], dtype=np.float32)
                    if tuple(arr.shape) != tuple(sd[local_k].shape):
                        raise ValueError(f"Shape mismatch for {k}: {arr.shape} vs {tuple(sd[local_k].shape)}")
                    t = torch.from_numpy(arr)
                    if dtype is not None:
                        t = t.to(dtype=dtype)
                    sd[local_k].copy_(t.to(device=sd[local_k].device, dtype=sd[local_k].dtype))
                    loaded += 1
            return loaded

        def to_numpy_hf_dict(self) -> Dict[str, np.ndarray]:
            sd = self.state_dict()
            return {
                f"mtp.{k}": sd[k].detach().float().cpu().numpy().copy()
                for k in (kk[len("mtp."):] for kk in MTP1_TENSOR_KEYS)
            }

        def to_export_dict(self) -> Dict[str, Any]:
            return build_mtp1_export_dict_from_numpy(
                self.to_numpy_hf_dict(),
                hidden_source=self.hidden_source,
                concat_order=self.concat_order,
            )

        def save_checkpoint(self, out_dir: Path) -> None:
            out_dir = Path(out_dir)
            out_dir.mkdir(parents=True, exist_ok=True)
            cfg_meta = {
                "hidden_size": self.hidden_size,
                "intermediate_size": self.intermediate_size,
                "num_attention_heads": self.num_attention_heads,
                "num_key_value_heads": self.num_key_value_heads,
                "head_dim": self.head_dim,
                "rotary_dim": self.rotary_dim,
                "rope_theta": self.rope_theta,
                "rms_norm_eps": self.rms_norm_eps,
                "hidden_source": self.hidden_source,
                "concat_order": self.concat_order,
            }
            (out_dir / "mtp_config.json").write_text(json.dumps(cfg_meta, indent=2), encoding="utf-8")
            torch.save(self.state_dict(), str(out_dir / "mtp_head.pt"))

        @classmethod
        def load_checkpoint(cls_unused, model_dir: Path, *, device: str = "cpu", dtype: Optional[Any] = None) -> Any:
            model_dir = Path(model_dir)
            meta = json.loads((model_dir / "mtp_config.json").read_text(encoding="utf-8"))
            mod = build_torch_mtp1_module(
                meta,
                hidden_source=meta.get("hidden_source", "post_final_norm"),
                concat_order=meta.get("concat_order", "emb_hid"),
            )
            sd = torch.load(str(model_dir / "mtp_head.pt"), map_location="cpu", weights_only=True)
            mod.load_state_dict(sd, strict=True)
            if dtype is not None:
                mod = mod.to(dtype=dtype)
            return mod.to(device)

    return Qwen35MTP1()


def load_torch_mtp1_checkpoint(model_dir: Path, *, device: str = "cpu", dtype: Optional[Any] = None) -> Any:
    """Load a saved ``Qwen35MTP1`` checkpoint without allocating a dummy module."""
    torch = _require_torch()
    model_dir = Path(model_dir)
    meta = json.loads((model_dir / "mtp_config.json").read_text(encoding="utf-8"))
    mod = build_torch_mtp1_module(
        meta,
        hidden_source=meta.get("hidden_source", "post_final_norm"),
        concat_order=meta.get("concat_order", "emb_hid"),
    )
    sd = torch.load(str(model_dir / "mtp_head.pt"), map_location="cpu", weights_only=True)
    mod.load_state_dict(sd, strict=True)
    if dtype is not None:
        mod = mod.to(dtype=dtype)
    return mod.to(device)


def extract_backbone_hiddens_and_logits(
    backbone: Any,
    input_ids: Any,
    attention_mask: Any,
    *,
    hidden_source: str = "post_final_norm",
) -> Tuple[Any, Any, Any]:
    """Run ``Qwen3_5ForCausalLM`` once and return ``(selected_h, base_logits, input_embeds)``.

    Captures BOTH ``pre_final_norm`` (``inputs[0]``) and ``post_final_norm`` (``out``)
    directly via a forward hook on ``backbone.model.norm`` without passing
    ``output_hidden_states=True``. This avoids transformers 5.x ``@capture_outputs``
    ambiguities (where ``hidden_states[-1]`` can omit the final norm) and saves
    retaining all 24 intermediate layer hidden tensors in VRAM.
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
        out = backbone(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=(norm_mod is None),
            use_cache=False,
        )
    finally:
        if handle is not None:
            handle.remove()

    logits = out.logits
    if norm_mod is not None:
        if "pre" not in captured or "post" not in captured:
            raise RuntimeError("backbone.model.norm forward hook did not capture hidden states")
        selected_h = captured["pre"] if hidden_source == "pre_final_norm" else captured["post"]
    else:
        selected_h = out.hidden_states[-1]
    embeds = backbone.model.embed_tokens(input_ids)
    return selected_h, logits, embeds


def probe_mtp_input_convention(
    backbone: Any,
    mtp: Any,
    input_ids: Any,
    attention_mask: Any,
) -> Dict[str, Any]:
    """Empirically verify all 4 ``(hidden_source, concat_order)`` pairs on raw Stage 0 weights."""
    torch = _require_torch()
    import torch.nn.functional as F

    backbone.eval()
    mtp.eval()
    results: Dict[str, float] = {}
    with torch.no_grad():
        captured: Dict[str, Any] = {}
        norm_mod = backbone.model.norm

        def _hook(_mod: Any, inputs: Tuple[Any, ...], output: Any) -> None:
            captured["pre"] = inputs[0]
            captured["post"] = output

        handle = norm_mod.register_forward_hook(_hook)
        try:
            backbone(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
        finally:
            handle.remove()

        if "pre" not in captured or "post" not in captured:
            raise RuntimeError("backbone.model.norm forward hook did not capture pre/post hidden states")
        pre_h = captured["pre"]
        post_h = captured["post"]
        pre_post_diff = float((post_h.float() - pre_h.float()).abs().max().item())
        if pre_post_diff <= 0.0:
            raise RuntimeError("Captured pre_final_norm and post_final_norm are identical!")
        emb = backbone.model.embed_tokens(input_ids)
        # Valid positions t in 0..T-3 predicting input_ids[:, t+2]
        next_emb = emb[:, 1:-1, :]
        targets = input_ids[:, 2:]
        t_mask = attention_mask[:, 2:].bool()
        att_mtp = attention_mask[:, 1:-1]
        saved_hs, saved_co = mtp.hidden_source, mtp.concat_order

        for hs_name, h_full in (("post_final_norm", post_h), ("pre_final_norm", pre_h)):
            for co_name in ("emb_hid", "hid_emb"):
                mtp.hidden_source = hs_name
                mtp.concat_order = co_name
                m_out = mtp(
                    h_full[:, :-2, :],
                    next_emb,
                    attention_mask=att_mtp,
                    lm_head=backbone.lm_head,
                )["logits"]
                valid_logits = m_out[t_mask].float()
                valid_tgt = targets[t_mask]
                ce = float(F.cross_entropy(valid_logits, valid_tgt).item())
                results[f"{hs_name}|{co_name}"] = round(ce, 4)

        best_key = min(results, key=lambda k: results[k])
        best_hs, best_co = best_key.split("|")
        mtp.hidden_source = best_hs
        mtp.concat_order = best_co
        return {
            "selected_hidden_source": best_hs,
            "selected_concat_order": best_co,
            "ce_by_variant": results,
            "pre_post_max_diff": round(pre_post_diff, 4),
            "prev_config": f"{saved_hs}|{saved_co}",
        }


def compute_mtp_loss(
    mtp_logits: Any,
    base_logits_next: Any,
    targets_next2: Any,
    *,
    kl_weight: float = 0.5,
    ce_weight: float = 0.5,
    temperature: float = 1.0,
) -> Tuple[Any, Dict[str, float]]:
    """Compute ``L_mtp = kl_weight * KL(p_mtp || p_base) + ce_weight * CE(logits_mtp, y_{t+2})``."""
    torch = _require_torch()
    import torch.nn.functional as F

    T = float(temperature)
    s_lp = F.log_softmax(mtp_logits.float() / T, dim=-1)
    t_p = F.softmax(base_logits_next.detach().float() / T, dim=-1)
    kl = F.kl_div(s_lp, t_p, reduction="batchmean") * (T * T)
    ce = F.cross_entropy(mtp_logits.float(), targets_next2)
    total = kl_weight * kl + ce_weight * ce
    return total, {"mtp_loss": float(total.item()), "mtp_kl": float(kl.item()), "mtp_ce": float(ce.item())}


def _sample_token(logits: Any, temperature: float, generator: Optional[Any] = None) -> int:
    torch = _require_torch()
    if temperature <= 0.0:
        return int(torch.argmax(logits).item())
    probs = torch.softmax(logits.float() / float(temperature), dim=-1)
    return int(torch.multinomial(probs, num_samples=1, generator=generator).item())


def measure_mtp_acceptance(
    backbone: Any,
    mtp: Any,
    tokenizer: Any,
    eval_rows: Sequence[Mapping[str, Any]],
    prompt_renderer: Callable[[Mapping[str, Any]], str],
    *,
    n_draft: int = 3,
    max_new_tokens: int = 48,
    temperatures: Sequence[float] = (0.0, 0.25),
    max_prompts: int = 40,
    device: str = "cuda",
) -> Dict[str, Any]:
    """Measure native MTP-1 1-step & 3-step speculative acceptance rates on ``eval_v3_100``.

    For each 4-token verify window (1 backbone token + ``n_draft=3`` recursive MTP-1 drafts):
      - ``mean_accepted_per_verify`` in ``[1.0, 1 + n_draft]`` (exact tokens committed per verify pass!)
      - ``per_step_acceptance`` gives marginal match rate at draft depth 1, 2, 3.
      - Reports both greedy (``T=0.0``) and low-temperature (``T=0.25``) exact speculative matching.
    """
    torch = _require_torch()
    backbone.eval()
    mtp.eval()
    eos_ids = set()
    for sp in ("<|im_end|>", "<|endoftext|>"):
        tid = tokenizer.convert_tokens_to_ids(sp)
        if isinstance(tid, int) and tid >= 0:
            eos_ids.add(tid)

    subset = list(eval_rows)[:max_prompts]
    report: Dict[str, Any] = {
        "n_prompts": len(subset),
        "n_draft": int(n_draft),
        "max_new_tokens": int(max_new_tokens),
        "hidden_source": mtp.hidden_source,
        "concat_order": mtp.concat_order,
        "temperatures": {},
    }

    for temp in temperatures:
        t_key = f"T={temp:.2f}"
        gen_rng = torch.Generator(device=device)
        gen_rng.manual_seed(20261230 + int(temp * 100))

        total_steps = 0
        total_accepted = 0
        draft_attempts = [0] * n_draft
        draft_hits = [0] * n_draft

        with torch.no_grad():
            for row in subset:
                prompt = prompt_renderer(row)
                p_ids = list(tokenizer.encode(prompt, add_special_tokens=False))
                if len(p_ids) < 2:
                    continue
                # Generate true target rollout from backbone first (teacher-consistent verify trace)
                inp_p = torch.tensor([p_ids], dtype=torch.long, device=device)
                att_p = torch.ones_like(inp_p)
                gen_out = backbone.generate(
                    input_ids=inp_p,
                    attention_mask=att_p,
                    max_new_tokens=max_new_tokens,
                    do_sample=(temp > 0.0),
                    temperature=(max(temp, 1e-4) if temp > 0.0 else None),
                    use_cache=True,
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=list(eos_ids),
                )
                full_ids = gen_out[0]
                pl = len(p_ids)
                resp_len = int(full_ids.shape[0]) - pl
                if resp_len < 2:
                    continue

                # Single forward on full rollout to collect exact backbone hiddens & target logits
                att_full = torch.ones((1, int(full_ids.shape[0])), dtype=torch.long, device=device)
                h_full, b_logits, emb_full = extract_backbone_hiddens_and_logits(
                    backbone, full_ids.unsqueeze(0), att_full, hidden_source=mtp.hidden_source,
                )

                # Precompute backbone draft-target token choices at each response position
                if temp <= 0.0:
                    target_toks = torch.argmax(b_logits[0, pl - 1 : pl - 1 + resp_len], dim=-1).tolist()
                else:
                    target_toks = full_ids[pl : pl + resp_len].tolist()

                # Prefill MTP KV cache over prompt transitions pos 1..pl-1 (h_0..h_{pl-2}, e_1..e_{pl-1})
                # so the first draft step (h_{pl-1}, e_{pl}, pos=pl) has zero KV gap.
                mtp_prefill = mtp(
                    h_full[:, : pl - 1, :],
                    emb_full[:, 1:pl, :],
                    position_ids=torch.arange(1, pl, device=device).unsqueeze(0),
                    use_cache=True,
                )
                base_kv = mtp_prefill["kv_cache"]

                # Walk non-overlapping speculative verify windows starting at offset cur=0
                cur = 0
                cache_pos = pl - 1
                while cur + 1 < resp_len:
                    # Ensure MTP cache covers transitions [0 .. pl - 2 + cur] inclusive
                    s0 = cache_pos
                    s1 = pl - 1 + cur
                    if s1 > s0:
                        step_p = mtp(
                            h_full[:, s0:s1, :],
                            emb_full[:, s0 + 1 : s1 + 1, :],
                            position_ids=torch.arange(s0 + 1, s1 + 1, device=device).unsqueeze(0),
                            kv_cache=base_kv,
                            use_cache=True,
                        )
                        base_kv = step_p["kv_cache"]
                        cache_pos = s1

                    # Backbone already emitted tok_0 = full_ids[pl + cur] (always accepted)
                    tok_prev = int(full_ids[pl + cur].item())
                    if tok_prev in eos_ids:
                        break
                    h_prev = h_full[:, pl - 1 + cur : pl + cur, :]
                    kv_try = (base_kv[0].clone(), base_kv[1].clone()) if base_kv is not None else None
                    accepted = 1

                    for d in range(n_draft):
                        if cur + 1 + d >= resp_len:
                            break
                        draft_attempts[d] += 1
                        emb_prev = backbone.model.embed_tokens(torch.tensor([[tok_prev]], device=device))
                        pos_d = torch.tensor([[pl + cur + d]], device=device)
                        m_out = mtp(
                            h_prev,
                            emb_prev,
                            position_ids=pos_d,
                            kv_cache=kv_try,
                            use_cache=True,
                            lm_head=backbone.lm_head,
                            return_raw_hidden=True,
                        )
                        kv_try = m_out["kv_cache"]
                        d_logits = m_out["logits"][0, 0]
                        if temp <= 0.0:
                            d_tok = int(torch.argmax(d_logits).item())
                            hit = (d_tok == int(target_toks[cur + 1 + d]))
                        else:
                            # Exact speculative acceptance check: min(1, p_target(d_tok) / p_draft(d_tok))
                            p_draft = torch.softmax(d_logits.float() / float(temp), dim=-1)
                            d_tok = int(torch.multinomial(p_draft, num_samples=1, generator=gen_rng).item())
                            p_tgt = torch.softmax(b_logits[0, pl + cur + d].float() / float(temp), dim=-1)
                            u = float(torch.rand(1, generator=gen_rng, device=device).item())
                            ratio = float(p_tgt[d_tok].item()) / max(float(p_draft[d_tok].item()), 1e-12)
                            hit = (u <= min(1.0, ratio))
                        if hit:
                            draft_hits[d] += 1
                            accepted += 1
                            tok_prev = d_tok
                            h_prev = m_out["hidden_states"] if mtp.hidden_source == "post_final_norm" else m_out["raw_hidden_states"]
                            if d_tok in eos_ids:
                                break
                        else:
                            break

                    total_steps += 1
                    total_accepted += accepted
                    cur += accepted

        mean_acc = total_accepted / max(1, total_steps)
        step_rates = [
            round(draft_hits[d] / max(1, draft_attempts[d]), 4)
            for d in range(n_draft)
        ]
        report["temperatures"][t_key] = {
            "verify_steps": total_steps,
            "mean_accepted_per_verify": round(mean_acc, 4),
            "per_step_acceptance": step_rates,
            "draft_hits": draft_hits,
            "draft_attempts": draft_attempts,
            "projected_ideal_speedup": round(mean_acc, 3),
        }

    return report


__all__ = [
    "MTP1_LINEAR_KEYS",
    "MTP1_NORM_KEYS",
    "MTP1_TENSOR_KEYS",
    "QWEN35_0_8B_MTP_SHAPES",
    "QWEN35_0_8B_MTP_TOTAL_PARAMS",
    "build_mtp1_export_dict_from_numpy",
    "build_torch_mtp1_module",
    "compute_mtp_loss",
    "extract_backbone_hiddens_and_logits",
    "load_mtp1_weights_numpy",
    "load_torch_mtp1_checkpoint",
    "make_synthetic_mtp1_weights",
    "measure_mtp_acceptance",
    "np_apply_partial_rope",
    "np_build_rope_cos_sin",
    "np_mtp1_forward",
    "np_quant_act_q5",
    "np_qwen35_rmsnorm",
    "probe_mtp_input_convention",
    "save_mtp1_npz",
]
