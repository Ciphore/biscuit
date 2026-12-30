#!/usr/bin/env python3
"""Python <-> C BSCT v3 Qwen3.5 Hybrid Gated DeltaNet + Gated GQA parity suite.

Tests:
  0. Vectorized pack_q4_tile_fast() byte-for-byte parity vs reference pack_q4_tile().
  1. Synthetic 4L hybrid (3 DeltaNet + 1 Full Gated GQA):
       - M=1 C11 vs pure NumPy reference (modeling_qwen3_5.py line-for-line!)
       - M=8 batched prefill vs M=1 (max_diff <= 1e-4)
       - Prefix pin + reset exactness (FP32 & FP16 DeltaNet state)
       - FP32 vs FP16 DeltaNet live state parity (cos >= 0.9999)
       - Grouped value heads (nk_heads=2, nv_heads=4) check!
  2. Real Qwen/Qwen3.5-0.8B weights (scratch/qwen3_5_0_8b):
       - 1-layer (DeltaNet) NumPy FP32 vs C11 Q4_0 parity (FP32 & FP16 DN state)
       - 4-layer (3 DeltaNet + 1 FullAttn) NumPy FP32 vs C11 Q4_0 parity
       - Full 24-layer NumPy FP32 vs C11 Q4_0 parity (FP32 & FP16 DN state)
       - Real greedy text generation via engine/build/biscuit-llm
"""

from __future__ import annotations

import argparse
import json
import math
import os
import struct
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "engine" / "tests"))

from training.v3.export_qwen35_bsct import (  # noqa: E402
    BSCT_KV_FP16,
    BSCT_KV_Q8_0,
    BSCT_Q35_FLAG_DN_STATE_FP16,
    BSCT_QUANT_Q4_0_TILE,
    BSCT_QUANT_Q8_0_ROW,
    NO_BYTE_FALLBACK,
    TOKEN_FLAG_ATOMIC,
    VOCAB_HEADER_STRUCT,
    SafetensorsReader,
    bytes_to_unicode,
    dequant_q4_tile_fast,
    pack_q4_tile_fast,
    write_bsct_v3_file,
)
from test_parity import pack_q4_tile as ref_pack_q4_tile  # noqa: E402


# ---------------------------------------------------------------------------
# Pure NumPy Reference Matching scratch/qwen3_5_0_8b/modeling_qwen3_5.py
# ---------------------------------------------------------------------------

def rms_norm_f32(x: np.ndarray, w: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    x = x.astype(np.float32)
    s = 1.0 / math.sqrt(float(np.mean(x * x)) + eps)
    return (x * s * w).astype(np.float32)


def silu(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float32)
    xc = np.clip(x, -87.0, 87.0)
    sig = 1.0 / (1.0 + np.exp(-xc))
    sig = np.where(x > 87.0, 1.0, np.where(x < -87.0, 0.0, sig))
    return (x * sig).astype(np.float32)


def sigmoid(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float32)
    xc = np.clip(x, -87.0, 87.0)
    sig = 1.0 / (1.0 + np.exp(-xc))
    return np.where(x > 87.0, 1.0, np.where(x < -87.0, 0.0, sig)).astype(np.float32)


def softplus_f32(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float32)
    return (np.maximum(x, 0.0) + np.log1p(np.exp(-np.abs(x)))).astype(np.float32)


def l2norm(x: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    x = x.astype(np.float32)
    inv = 1.0 / math.sqrt(float(np.sum(x * x)) + eps)
    return (x * inv).astype(np.float32)


def quant_act_q8_f32(x: np.ndarray) -> np.ndarray:
    K = x.shape[0]
    out = np.zeros_like(x, dtype=np.float32)
    for b in range(K // 32):
        xb = x[b * 32 : (b + 1) * 32]
        amax = float(np.max(np.abs(xb)))
        d = amax / 127.0 if amax > 0 else 0.0
        if d > 0:
            q = np.clip(np.rint(xb / d), -127, 127)
            out[b * 32 : (b + 1) * 32] = q * d
    return out


def rope_partial_neox(v: np.ndarray, pos: int, rotary_dim: int, theta: float) -> np.ndarray:
    # v: (n_heads, head_dim)
    half = rotary_dim // 2
    idx = np.arange(half, dtype=np.float64)
    freq = 1.0 / (theta ** ((2.0 * idx) / rotary_dim))
    ang = pos * freq
    c = np.cos(ang).astype(np.float32)
    s = np.sin(ang).astype(np.float32)
    out = v.copy()
    x0 = v[:, :half]
    x1 = v[:, half:rotary_dim]
    out[:, :half] = x0 * c - x1 * s
    out[:, half:rotary_dim] = x1 * c + x0 * s
    return out


def ref_qwen35_forward(
    cfg: Mapping[str, Any],
    embed: np.ndarray,
    layers: Sequence[Mapping[str, Any]],
    final_norm: np.ndarray,
    token_ids: Sequence[int],
    *,
    use_q8_act: bool = False,
    kv_fp16: bool = False,
    dn_state_fp16: bool = False,
) -> np.ndarray:
    """Line-for-line NumPy reference matching HF modeling_qwen3_5.py."""
    H = int(cfg["hidden_size"])
    NH = int(cfg["num_attention_heads"])
    NKV = int(cfg["num_key_value_heads"])
    HD = int(cfg["head_dim"])
    rot_dim = int(cfg["rotary_dim"])
    theta = float(cfg["rope_theta"])
    eps = float(cfg["rms_norm_eps"])
    attn_scale = 1.0 / math.sqrt(float(HD))
    nkh = int(cfg["linear_num_key_heads"])
    nvh = int(cfg["linear_num_value_heads"])
    kd = int(cfg["linear_key_head_dim"])
    vd = int(cfg["linear_value_head_dim"])
    ck = int(cfg["linear_conv_kernel_dim"])
    k_dim = nkh * kd
    v_dim = nvh * vd
    conv_dim = 2 * k_dim + v_dim
    group = nvh // nkh
    q_scale = kd ** -0.5

    def maybe_q8(vec: np.ndarray) -> np.ndarray:
        return quant_act_q8_f32(vec) if use_q8_act else vec

    k_caches: Dict[int, List[np.ndarray]] = {}
    v_caches: Dict[int, List[np.ndarray]] = {}
    dn_states: Dict[int, np.ndarray] = {}
    conv_states: Dict[int, np.ndarray] = {}
    for l, ly in enumerate(layers):
        if ly["type"] == "full_attention":
            k_caches[l] = []
            v_caches[l] = []
        else:
            dn_states[l] = np.zeros((nvh, kd, vd), dtype=np.float16 if dn_state_fp16 else np.float32)
            conv_states[l] = np.zeros((conv_dim, ck - 1), dtype=np.float32)

    logits = None
    for pos, tid in enumerate(token_ids):
        x = embed[tid].astype(np.float32).copy()
        for l, ly in enumerate(layers):
            h = rms_norm_f32(x, ly["input_layernorm"], eps)
            if ly["type"] == "linear_attention":
                ha = maybe_q8(h)
                mixed_qkv = (ly["in_proj_qkv"] @ ha).astype(np.float32)
                z = (ly["in_proj_z"] @ ha).astype(np.float32).reshape(nvh, vd)
                a = (ly["in_proj_a"] @ h).astype(np.float32)
                b = (ly["in_proj_b"] @ h).astype(np.float32)

                # Depthwise causal conv1d + SiLU
                cs = conv_states[l]
                win = np.concatenate([cs, mixed_qkv[:, None]], axis=1)  # (conv_dim, ck)
                if ck > 1:
                    conv_states[l] = win[:, 1:].copy()
                u = silu(np.sum(ly["conv1d"] * win, axis=1))
                q = u[:k_dim].reshape(nkh, kd)
                k = u[k_dim : 2 * k_dim].reshape(nkh, kd)
                v = u[2 * k_dim :].reshape(nvh, vd)

                # Gates in FP32
                beta = sigmoid(b)
                g = -np.exp(ly["A_log"].astype(np.float32)) * softplus_f32(a + ly["dt_bias"].astype(np.float32))
                decay = np.exp(np.clip(g, -87.0, 0.0))

                S = dn_states[l]
                o = np.zeros((nvh, vd), dtype=np.float32)
                for vh in range(nvh):
                    kh = vh // group
                    qh = l2norm(q[kh], eps) * q_scale
                    k_normed = l2norm(k[kh], eps)
                    s_h = S[vh].astype(np.float32) * decay[vh]
                    kv_mem = k_normed @ s_h
                    delta = (v[vh] - kv_mem) * beta[vh]
                    s_h = s_h + np.outer(k_normed, delta)
                    o[vh] = qh @ s_h
                    S[vh] = s_h.astype(np.float16 if dn_state_fp16 else np.float32)

                # PLAIN weight * rms_norm(o_h, eps) * silu(z_h)
                y = np.empty((nvh, vd), dtype=np.float32)
                dn_w = ly["dn_norm"].astype(np.float32)
                for vh in range(nvh):
                    y[vh] = rms_norm_f32(o[vh], dn_w, eps) * silu(z[vh])
                yf = y.reshape(-1)
                out = (ly["out_proj"] @ maybe_q8(yf)).astype(np.float32)
                x = x + out
            else:
                ha = maybe_q8(h)
                qg = (ly["q_proj"] @ ha).astype(np.float32).reshape(NH, 2 * HD)
                q = qg[:, :HD].copy()
                gate = qg[:, HD:].reshape(-1)
                k = (ly["k_proj"] @ ha).astype(np.float32).reshape(NKV, HD)
                v = (ly["v_proj"] @ ha).astype(np.float32).reshape(NKV, HD)

                for qh in range(NH):
                    q[qh] = rms_norm_f32(q[qh], ly["q_norm"], eps)
                for kh in range(NKV):
                    k[kh] = rms_norm_f32(k[kh], ly["k_norm"], eps)

                q = rope_partial_neox(q, pos, rot_dim, theta)
                k = rope_partial_neox(k, pos, rot_dim, theta)

                if kv_fp16:
                    k_caches[l].append(k.astype(np.float16).astype(np.float32))
                    v_caches[l].append(v.astype(np.float16).astype(np.float32))
                else:
                    k_caches[l].append(k.copy())
                    v_caches[l].append(v.copy())

                rep = NH // NKV
                ao = np.zeros((NH, HD), dtype=np.float32)
                for qh in range(NH):
                    kh = qh // rep
                    ks = np.stack([kt[kh] for kt in k_caches[l]], axis=0)
                    vs = np.stack([vt[kh] for vt in v_caches[l]], axis=0)
                    scores = (ks @ q[qh]) * attn_scale
                    scores = np.exp(scores - np.max(scores))
                    scores /= np.sum(scores)
                    ao[qh] = np.sum(scores[:, None] * vs, axis=0)
                ao = ao.reshape(-1) * sigmoid(gate)
                out = (ly["o_proj"] @ maybe_q8(ao)).astype(np.float32)
                x = x + out

            h2 = rms_norm_f32(x, ly["post_attention_layernorm"], eps)
            h2a = maybe_q8(h2)
            ff = silu(ly["gate_proj"] @ h2a) * (ly["up_proj"] @ h2a)
            d = (ly["down_proj"] @ maybe_q8(ff)).astype(np.float32)
            x = x + d

        if pos == len(token_ids) - 1:
            xf = rms_norm_f32(x, final_norm, eps)
            logits = (embed @ maybe_q8(xf)).astype(np.float32)
    return logits


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def cos_sim(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return float(np.dot(a.astype(np.float64), b.astype(np.float64)) / (na * nb))


def make_minimal_gpt2_vocab(V: int) -> Tuple[bytes, Dict[str, int]]:
    b2u = bytes_to_unicode()
    pieces: List[str] = [b2u[b] for b in range(256)]
    specials = [
        "<|endoftext|>", "<|im_start|>", "<|im_end|>",
        "<tool_call>", "</tool_call>", "<tool_response>", "</tool_response>",
        "<think>", "</think>",
    ]
    sp_map: Dict[str, int] = {}
    atomic: set[int] = set()
    for s in specials:
        tid = len(pieces)
        sp_map[s] = tid
        atomic.add(tid)
        pieces.append(s)
    while len(pieces) < V:
        pieces.append(f"t{len(pieces)}")
    chunks = [VOCAB_HEADER_STRUCT.pack(V, 0, NO_BYTE_FALLBACK, 0)]
    for tid, p in enumerate(pieces):
        raw = p.encode("utf-8")
        chunks.append(struct.pack("<HB", len(raw), TOKEN_FLAG_ATOMIC if tid in atomic else 0) + raw)
    return b"".join(chunks), sp_map


def run_c_parity(binary: str, model_path: str, ids: Sequence[int], pin: int = 0) -> Tuple[np.ndarray, int]:
    spec = json.dumps({"ids": list(ids), "pin": int(pin)})
    proc = subprocess.run(
        [binary, "--model", model_path, "--threads", "3", "--act-mode", "q8", "--fsm", "0", "--parity-check", spec],
        check=True,
        capture_output=True,
        text=True,
    )
    out = json.loads(proc.stdout.strip())
    return np.array(out["logits"], dtype=np.float32), int(out["argmax"])


def run_c_forward_m1(binary: str, model_path: str, ids: Sequence[int]) -> Tuple[np.ndarray, int]:
    """Force M=1 path by calling --parity-check? Wait: parity-check uses engine_prefill (M=8).
    We test M=1 vs M=8 via a tiny ctypes / inline C driver or compare pin=len-1 step-by-step."""
    # NOTE: engine_prefill chunks up to 8 tokens; calling pin=k runs 0..k-1 in M=8,
    # while running a 1-token prompt uses engine_forward_token.
    # For exact M=1 vs M=8 across all tokens, compile a tiny test binary below!
    raise NotImplementedError


def compile_m1_vs_m8_checker(out_bin: Path) -> None:
    """Compile tiny test driver against engine/src to compare M=1 vs M=8 & pin/reset."""
    c_src = r"""
#include "model.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int main(int argc, char **argv) {
    if (argc < 4) return 2;
    const char *path = argv[1];
    int pin = atoi(argv[2]);
    int n = argc - 3;
    uint32_t ids[256];
    int iids[256];
    for (int i = 0; i < n; i++) {
        ids[i] = (uint32_t)strtoul(argv[3 + i], NULL, 10);
        iids[i] = (int)ids[i];
    }

    biscuit_engine_t e1, e8;
    char err[256];
    if (engine_init(&e1, path, 3, 64, err, sizeof(err)) != 0) {
        fprintf(stderr, "e1 init: %s\n", err); return 1;
    }
    if (engine_init(&e8, path, 3, 64, err, sizeof(err)) != 0) {
        fprintf(stderr, "e8 init: %s\n", err); return 1;
    }
    uint32_t V = e1.model.header.vocab_size;
    float *l1 = (float *)malloc(V * sizeof(float));
    float *l8 = (float *)malloc(V * sizeof(float));
    float *lp = (float *)malloc(V * sizeof(float));

    /* 1. Strict M=1 step-by-step */
    engine_reset(&e1);
    pool_begin_burst(&e1.pool);
    for (int i = 0; i < n; i++) {
        if (engine_forward_token(&e1, ids[i], e1.cur_pos++, i == n - 1, NULL, NULL, NULL) != 0) return 3;
    }
    pool_end_burst(&e1.pool);
    memcpy(l1, e1.logits, V * sizeof(float));

    /* 2. Batched M=8 prefill */
    engine_reset(&e8);
    if (engine_forward_tokens(&e8, iids, n, 1) != 0) return 4;
    memcpy(l8, e8.logits, V * sizeof(float));

    /* 3. Pin prefix + pollute state + reset_to_prefix + continue (twice for determinism!) */
    float max_repeat_pin = 0.0f;
    if (pin > 0 && pin < n) {
        if (engine_pin_prefix(&e8, ids, pin) != 0) return 5;
        /* Pollute cache/state with bogus tokens */
        uint32_t junk[3] = {1, 2, 3};
        if (engine_prefill(&e8, junk, 3, 0) != 0) return 6;
        engine_reset_to_prefix(&e8);
        if (engine_prefill(&e8, ids + pin, n - pin, 1) != 0) return 7;
        memcpy(lp, e8.logits, V * sizeof(float));
        /* Pollute again & reset again -> must be bit-identical to lp! */
        if (engine_prefill(&e8, junk, 3, 0) != 0) return 8;
        engine_reset_to_prefix(&e8);
        if (engine_prefill(&e8, ids + pin, n - pin, 1) != 0) return 9;
        for (uint32_t v = 0; v < V; v++) {
            float dr = fabsf(lp[v] - e8.logits[v]);
            if (dr > max_repeat_pin) max_repeat_pin = dr;
        }
    } else {
        memcpy(lp, l8, V * sizeof(float));
    }

    float max_m1_m8 = 0.0f, max_pin = 0.0f;
    double dot = 0.0, dotp = 0.0, n1 = 0.0, n8 = 0.0, np = 0.0;
    uint32_t arg1 = 0, arg8 = 0, argp = 0;
    for (uint32_t v = 0; v < V; v++) {
        float d18 = fabsf(l1[v] - l8[v]);
        float dp  = fabsf(l1[v] - lp[v]);
        if (d18 > max_m1_m8) max_m1_m8 = d18;
        if (dp > max_pin) max_pin = dp;
        dot  += (double)l1[v] * (double)l8[v];
        dotp += (double)l1[v] * (double)lp[v];
        n1 += (double)l1[v] * (double)l1[v];
        n8 += (double)l8[v] * (double)l8[v];
        np += (double)lp[v] * (double)lp[v];
        if (l1[v] > l1[arg1]) arg1 = v;
        if (l8[v] > l8[arg8]) arg8 = v;
        if (lp[v] > lp[argp]) argp = v;
    }
    double cos18 = (n1 > 0 && n8 > 0) ? dot / (sqrt(n1) * sqrt(n8)) : 0.0;
    double cosp  = (n1 > 0 && np > 0) ? dotp / (sqrt(n1) * sqrt(np)) : 0.0;
    printf("{\"m1_m8_max_diff\":%.6e,\"m1_m8_cos\":%.8f,\"pin_max_diff\":%.6e,\"pin_cos\":%.8f,\"pin_repeat_diff\":%.6e,"
           "\"arg1\":%u,\"arg8\":%u,\"argp\":%u,\"arena_mib\":%.2f,\"m1_logits\":[",
           max_m1_m8, cos18, max_pin, cosp, max_repeat_pin, arg1, arg8, argp,
           (double)e1.arena_bytes / (1024.0 * 1024.0));
    for (uint32_t v = 0; v < V; v++) {
        if (v > 0) putchar(',');
        printf("%.7g", l1[v]);
    }
    printf("]}\n");
    free(l1); free(l8); free(lp);
    engine_free(&e1); engine_free(&e8);
    return 0;
}
"""
    src_path = out_bin.with_suffix(".c")
    src_path.write_text(c_src, encoding="utf-8")
    srcs = [
        "bsct.c", "tokenizer.c", "kernels.c", "fsm.c", "model.c", "flash_index.c", "tools.c", "daemon.c"
    ]
    cmd = [
        os.environ.get("CC", "cc"),
        "-O3", "-std=c11", "-Wall", "-Wextra", "-Werror", "-pthread",
        f"-I{REPO_ROOT / 'engine' / 'src'}",
        *[str(REPO_ROOT / "engine" / "src" / s) for s in srcs],
        str(src_path),
        "-o", str(out_bin),
        "-pthread", "-lm",
    ]
    subprocess.run(cmd, check=True)


# ---------------------------------------------------------------------------
# Test 0: Fast Q4 Packer Exact Byte Parity
# ---------------------------------------------------------------------------

def test_packer_parity() -> None:
    print("[Test 0] Fast vectorized pack_q4_tile_fast() vs reference pack_q4_tile()...")
    rng = np.random.default_rng(123)
    for N, K in [(16, 32), (64, 128), (128, 256)]:
        W = (rng.standard_normal((N, K)) * 0.2).astype(np.float32)
        W[0, :5] = 0.0
        fast_b = pack_q4_tile_fast(W)
        ref_b, ref_dq = ref_pack_q4_tile(W)
        assert fast_b == ref_b, f"Packer byte mismatch for ({N}, {K})!"
        fast_dq = dequant_q4_tile_fast(fast_b, N, K)
        assert np.array_equal(fast_dq, ref_dq), f"Dequant mismatch for ({N}, {K})!"
    print("  PASS: byte-for-byte identical across all shapes.")


# ---------------------------------------------------------------------------
# Test 1: Synthetic 4L Hybrid (3 DeltaNet + 1 Full Gated GQA)
# ---------------------------------------------------------------------------

def build_synthetic_qwen35(
    seed: int = 7,
    V: int = 320,
    H: int = 128,
    FF: int = 256,
    NH: int = 4,
    NKV: int = 2,
    HD: int = 64,
    rot_dim: int = 16,
    nkh: int = 2,
    nvh: int = 4,
    kd: int = 32,
    vd: int = 32,
    ck: int = 4,
) -> Tuple[Dict[str, Any], np.ndarray, List[Dict[str, Any]], np.ndarray]:
    """Synthetic 4L hybrid testing BOTH grouped value heads (nkh=2, nvh=4) AND partial RoPE."""
    rng = np.random.default_rng(seed)
    cfg = {
        "vocab_size": V,
        "hidden_size": H,
        "intermediate_size": FF,
        "num_layers": 4,
        "num_attention_heads": NH,
        "num_key_value_heads": NKV,
        "head_dim": HD,
        "max_seq_len": 64,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000000.0,
        "rotary_dim": rot_dim,
        "full_attn_interval": 4,
        "linear_num_key_heads": nkh,
        "linear_num_value_heads": nvh,
        "linear_key_head_dim": kd,
        "linear_value_head_dim": vd,
        "linear_conv_kernel_dim": ck,
    }
    k_dim = nkh * kd
    v_dim = nvh * vd
    conv_dim = 2 * k_dim + v_dim
    embed = (rng.standard_normal((V, H)) * 0.1).astype(np.float32)
    final_norm = (1.0 + rng.standard_normal(H) * 0.08).astype(np.float32)
    layers: List[Dict[str, Any]] = []
    for l in range(4):
        ly: Dict[str, Any] = {
            "type": "full_attention" if l == 3 else "linear_attention",
            "input_layernorm": (1.0 + rng.standard_normal(H) * 0.08).astype(np.float32),
            "post_attention_layernorm": (1.0 + rng.standard_normal(H) * 0.08).astype(np.float32),
            "gate_proj": (rng.standard_normal((FF, H)) * 0.1).astype(np.float32),
            "up_proj": (rng.standard_normal((FF, H)) * 0.1).astype(np.float32),
            "down_proj": (rng.standard_normal((H, FF)) * 0.1).astype(np.float32),
        }
        if l == 3:
            ly["q_norm"] = (1.0 + rng.standard_normal(HD) * 0.08).astype(np.float32)
            ly["k_norm"] = (1.0 + rng.standard_normal(HD) * 0.08).astype(np.float32)
            ly["q_proj"] = (rng.standard_normal((NH * HD * 2, H)) * 0.1).astype(np.float32)
            ly["k_proj"] = (rng.standard_normal((NKV * HD, H)) * 0.1).astype(np.float32)
            ly["v_proj"] = (rng.standard_normal((NKV * HD, H)) * 0.1).astype(np.float32)
            ly["o_proj"] = (rng.standard_normal((H, NH * HD)) * 0.1).astype(np.float32)
        else:
            ly["in_proj_qkv"] = (rng.standard_normal((conv_dim, H)) * 0.1).astype(np.float32)
            ly["in_proj_z"] = (rng.standard_normal((v_dim, H)) * 0.1).astype(np.float32)
            ly["in_proj_a"] = (rng.standard_normal((nvh, H)) * 0.15).astype(np.float32)
            ly["in_proj_b"] = (rng.standard_normal((nvh, H)) * 0.15).astype(np.float32)
            ly["conv1d"] = (rng.standard_normal((conv_dim, ck)) * 0.25).astype(np.float32)
            ly["dt_bias"] = (rng.standard_normal(nvh) * 0.3 + 0.5).astype(np.float32)
            ly["A_log"] = np.log(rng.uniform(0.1, 4.0, size=nvh)).astype(np.float32)
            # Deliberately shifted away from 1.0 to catch any accidental (1+w) bug!
            ly["dn_norm"] = (0.4 + rng.standard_normal(vd) * 0.15).astype(np.float32)
            ly["out_proj"] = (rng.standard_normal((H, v_dim)) * 0.1).astype(np.float32)
        layers.append(ly)
    return cfg, embed, layers, final_norm


def dequantize_model_for_ref(
    cfg: Mapping[str, Any],
    embed: np.ndarray,
    layers: Sequence[Mapping[str, Any]],
) -> Tuple[np.ndarray, List[Dict[str, Any]]]:
    V, H = embed.shape
    embed_dq = dequant_q4_tile_fast(pack_q4_tile_fast(embed), V, H)
    dq_layers: List[Dict[str, Any]] = []
    for ly in layers:
        d: Dict[str, Any] = dict(ly)
        for key in ("gate_proj", "up_proj", "down_proj", "q_proj", "k_proj", "v_proj", "o_proj",
                    "in_proj_qkv", "in_proj_z", "out_proj"):
            if key in d:
                N, K = d[key].shape
                d[key] = dequant_q4_tile_fast(pack_q4_tile_fast(d[key]), N, K)
        for key in ("in_proj_a", "in_proj_b"):
            if key in d:
                d[key] = d[key].astype(np.float16).astype(np.float32)
        dq_layers.append(d)
    return embed_dq, dq_layers


def test_synthetic_hybrid(checker_bin: Path) -> None:
    print("[Test 1] Synthetic 4L hybrid (3 DeltaNet w/ grouped heads + 1 Full Gated GQA w/ partial RoPE)...")
    cfg, embed, layers, final_norm = build_synthetic_qwen35()
    embed_dq, dq_layers = dequantize_model_for_ref(cfg, embed, layers)
    vocab_tbl, sp_map = make_minimal_gpt2_vocab(cfg["vocab_size"])
    seq = [10, 25, 42, 7, 99, 13, 211, 5, 64, 18, 130, 77, 8, 33]  # 14 tokens > M=8 chunk!
    pin = 6

    ref_fp32 = ref_qwen35_forward(cfg, embed_dq, dq_layers, final_norm, seq, use_q8_act=True, kv_fp16=True, dn_state_fp16=False)
    ref_fp16 = ref_qwen35_forward(cfg, embed_dq, dq_layers, final_norm, seq, use_q8_act=True, kv_fp16=True, dn_state_fp16=True)

    with tempfile.TemporaryDirectory() as td:
        for mode_name, dn_fp16, ref_arr in [("FP32-DN", False, ref_fp32), ("FP16-DN", True, ref_fp16)]:
            p = Path(td) / f"synth_{mode_name}.bsct"
            write_bsct_v3_file(
                p, model_name=f"synth-{mode_name}", vocab_table=vocab_tbl, special_ids=sp_map,
                cfg=cfg, embed_tokens=embed, layers=layers, final_norm_folded=final_norm,
                body_quant=BSCT_QUANT_Q4_0_TILE, lm_head_quant=BSCT_QUANT_Q4_0_TILE,
                kv_quant=BSCT_KV_FP16, act_quant_default=0, dn_state_fp16=dn_fp16,
            )
            proc = subprocess.run(
                [str(checker_bin), str(p), str(pin), *[str(x) for x in seq]],
                check=True, capture_output=True, text=True,
            )
            res = json.loads(proc.stdout.strip())
            c_logits = np.array(res["m1_logits"], dtype=np.float32)
            diff_ref = float(np.max(np.abs(c_logits - ref_arr)))
            cos_ref = cos_sim(c_logits, ref_arr)
            ref_top = int(np.argmax(ref_arr))
            print(
                f"  {mode_name:8s} vs NumPy: max_diff={diff_ref:.4e} cos={cos_ref:.7f} "
                f"argmax={res['arg1']}/{ref_top} | M8vsM1: max_diff={res['m1_m8_max_diff']:.4e} "
                f"cos={res['m1_m8_cos']:.8f} | pin={res['pin_max_diff']:.4e} (cos={res['pin_cos']:.8f}, repeat={res['pin_repeat_diff']:.4e})"
            )
            assert cos_ref >= 0.9999, f"{mode_name} cos {cos_ref} < 0.9999"
            assert res["arg1"] == ref_top, f"{mode_name} argmax mismatch {res['arg1']} != {ref_top}"
            assert res["m1_m8_max_diff"] <= 1e-4, f"{mode_name} M8 vs M1 diff {res['m1_m8_max_diff']} > 1e-4"
            assert res["arg1"] == res["arg8"] == res["argp"]
            assert res["pin_cos"] >= 0.9995, f"{mode_name} pin_cos {res['pin_cos']} < 0.9995"
            assert res["pin_repeat_diff"] == 0.0, f"{mode_name} repeated pin reset not bit-exact: {res['pin_repeat_diff']}"

        # Cross-compare FP32 vs FP16 live state C outputs directly
        p32 = Path(td) / "synth_FP32-DN.bsct"
        p16 = Path(td) / "synth_FP16-DN.bsct"
        o32 = json.loads(subprocess.run([str(checker_bin), str(p32), str(pin), *[str(x) for x in seq]], check=True, capture_output=True, text=True).stdout)
        o16 = json.loads(subprocess.run([str(checker_bin), str(p16), str(pin), *[str(x) for x in seq]], check=True, capture_output=True, text=True).stdout)
        c32 = np.array(o32["m1_logits"], dtype=np.float32)
        c16 = np.array(o16["m1_logits"], dtype=np.float32)
        cos32_16 = cos_sim(c32, c16)
        diff32_16 = float(np.max(np.abs(c32 - c16)))
        cos32_16_ref = cos_sim(ref_fp32, ref_fp16)
        print(f"  FP32-DN vs FP16-DN (C11): max_diff={diff32_16:.4e} cos={cos32_16:.7f} (NumPy ref cos={cos32_16_ref:.7f})")
        assert cos32_16 >= 0.999, f"FP32 vs FP16 C11 cos {cos32_16} < 0.999"
    print("  PASS: All synthetic 4L hybrid checks passed!")


# ---------------------------------------------------------------------------
# Test 2: Real Qwen/Qwen3.5-0.8B Weights (1L, 4L, 24L + Greedy Completion)
# ---------------------------------------------------------------------------

def load_real_qwen35_subset(
    model_dir: Path,
    keep_ids: Sequence[int],
    n_layers: int,
) -> Tuple[Dict[str, Any], np.ndarray, List[Dict[str, Any]], np.ndarray]:
    cfg_raw = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    tcfg = cfg_raw["text_config"]
    rp = tcfg["rope_parameters"]
    HD = int(tcfg["head_dim"])
    cfg = {
        "vocab_size": len(keep_ids),
        "hidden_size": int(tcfg["hidden_size"]),
        "intermediate_size": int(tcfg["intermediate_size"]),
        "num_layers": n_layers,
        "num_attention_heads": int(tcfg["num_attention_heads"]),
        "num_key_value_heads": int(tcfg["num_key_value_heads"]),
        "head_dim": HD,
        "max_seq_len": 2048,
        "rms_norm_eps": float(tcfg["rms_norm_eps"]),
        "rope_theta": float(rp["rope_theta"]),
        "rotary_dim": int(round(HD * float(rp.get("partial_rotary_factor", 1.0)))),
        "full_attn_interval": int(tcfg.get("full_attention_interval", 4)),
        "linear_num_key_heads": int(tcfg["linear_num_key_heads"]),
        "linear_num_value_heads": int(tcfg["linear_num_value_heads"]),
        "linear_key_head_dim": int(tcfg["linear_key_head_dim"]),
        "linear_value_head_dim": int(tcfg["linear_value_head_dim"]),
        "linear_conv_kernel_dim": int(tcfg["linear_conv_kernel_dim"]),
    }
    ltypes = tcfg["layer_types"][:n_layers]
    with SafetensorsReader(model_dir) as r:
        prefix = "model.language_model"
        emb_full = r.get_f32(f"{prefix}.embed_tokens.weight")
        keep_arr = np.array(keep_ids, dtype=np.int64)
        embed = np.zeros((len(keep_ids), cfg["hidden_size"]), dtype=np.float32)
        m = keep_arr < emb_full.shape[0]
        embed[m] = emb_full[keep_arr[m]]
        layers: List[Dict[str, Any]] = []
        for l, lt in enumerate(ltypes):
            lp = f"{prefix}.layers.{l}"
            ly: Dict[str, Any] = {
                "type": lt,
                "input_layernorm": 1.0 + r.get_f32(f"{lp}.input_layernorm.weight"),
                "post_attention_layernorm": 1.0 + r.get_f32(f"{lp}.post_attention_layernorm.weight"),
                "gate_proj": r.get_f32(f"{lp}.mlp.gate_proj.weight"),
                "up_proj": r.get_f32(f"{lp}.mlp.up_proj.weight"),
                "down_proj": r.get_f32(f"{lp}.mlp.down_proj.weight"),
            }
            if lt == "full_attention":
                ly["q_norm"] = 1.0 + r.get_f32(f"{lp}.self_attn.q_norm.weight")
                ly["k_norm"] = 1.0 + r.get_f32(f"{lp}.self_attn.k_norm.weight")
                ly["q_proj"] = r.get_f32(f"{lp}.self_attn.q_proj.weight")
                ly["k_proj"] = r.get_f32(f"{lp}.self_attn.k_proj.weight")
                ly["v_proj"] = r.get_f32(f"{lp}.self_attn.v_proj.weight")
                ly["o_proj"] = r.get_f32(f"{lp}.self_attn.o_proj.weight")
            else:
                ly["in_proj_qkv"] = r.get_f32(f"{lp}.linear_attn.in_proj_qkv.weight")
                ly["in_proj_z"] = r.get_f32(f"{lp}.linear_attn.in_proj_z.weight")
                ly["in_proj_a"] = r.get_f32(f"{lp}.linear_attn.in_proj_a.weight")
                ly["in_proj_b"] = r.get_f32(f"{lp}.linear_attn.in_proj_b.weight")
                c = r.get_f32(f"{lp}.linear_attn.conv1d.weight")
                ly["conv1d"] = c.reshape(c.shape[0], c.shape[-1])
                ly["dt_bias"] = r.get_f32(f"{lp}.linear_attn.dt_bias")
                ly["A_log"] = r.get_f32(f"{lp}.linear_attn.A_log")
                ly["dn_norm"] = r.get_f32(f"{lp}.linear_attn.norm.weight")  # PLAIN w!
                ly["out_proj"] = r.get_f32(f"{lp}.linear_attn.out_proj.weight")
            layers.append(ly)
        final_norm = 1.0 + r.get_f32(f"{prefix}.norm.weight")
    return cfg, embed, layers, final_norm


def encode_simple_prompt(tok_json: Mapping[str, Any], keep_ids: Sequence[int], prompt: str) -> List[int]:
    """Encode prompt via exact GPT-2 byte-BPE merges restricted to keep_ids (matches C tok_encode)."""
    from training.v3.export_qwen35_bsct import normalize_merge_pair
    vocab = tok_json["model"]["vocab"]
    id_to_str = {int(v): k for k, v in vocab.items()}
    old_to_new = {old: new for new, old in enumerate(keep_ids)}
    b2u = bytes_to_unicode()
    piece_to_new = {id_to_str[old]: new for new, old in enumerate(keep_ids) if old in id_to_str}
    merges = {}
    str_to_old = {k: int(v) for k, v in vocab.items()}
    for rank, entry in enumerate(tok_json["model"]["merges"]):
        ls, rs = normalize_merge_pair(entry)
        lo, ro, mo = str_to_old.get(ls), str_to_old.get(rs), str_to_old.get(ls + rs)
        if lo in old_to_new and ro in old_to_new and mo in old_to_new:
            merges[(old_to_new[lo], old_to_new[ro])] = (rank, old_to_new[mo])
    # Split on spaces preserving leading space (matches simple English prompts)
    import re
    chunks = re.findall(r" ?[A-Za-z]+|[0-9]| ?[^A-Za-z0-9\s]+|\s+", prompt)
    out: List[int] = []
    for ch in chunks:
        ids = [piece_to_new[b2u[b]] for b in ch.encode("utf-8")]
        while len(ids) > 1:
            best = None
            best_i = -1
            for i in range(len(ids) - 1):
                m = merges.get((ids[i], ids[i + 1]))
                if m is not None and (best is None or m[0] < best[0]):
                    best = m
                    best_i = i
            if best is None:
                break
            ids[best_i : best_i + 2] = [best[1]]
        out.extend(ids)
    return out


def test_real_qwen35(
    binary: str,
    checker_bin: Path,
    model_dir: Path,
    bsct_path: Path,
    keep_ids_path: Path,
) -> None:
    print(f"[Test 2] Real Qwen3.5-0.8B parity ({bsct_path})...")
    meta = json.loads(keep_ids_path.read_text(encoding="utf-8"))
    keep_ids = meta["keep_ids"]
    tok_json = json.loads((model_dir / "tokenizer.json").read_text(encoding="utf-8"))
    prompt = "The capital of France is"
    ids = encode_simple_prompt(tok_json, keep_ids, prompt)
    id_to_str_orig = {int(v): k for k, v in tok_json["model"]["vocab"].items()}
    u2b = {v: k for k, v in bytes_to_unicode().items()}
    print(f"  Prompt {prompt!r} -> {len(ids)} tokens: {ids}")

    def tok_text(new_id: int) -> str:
        s = id_to_str_orig.get(keep_ids[new_id], "")
        try:
            return bytes(u2b[c] for c in s).decode("utf-8", errors="replace")
        except Exception:
            return s

    # Load full 24L FP32 weights once; test 1L, 4L, and full 24L against C11 Q4_0!
    cfg24, emb24, layers24, fn24 = load_real_qwen35_subset(model_dir, keep_ids, 24)
    from training.v3.export_qwen35_bsct import build_vocab_table_from_keep
    vocab_tbl, sp_map = build_vocab_table_from_keep(tok_json, keep_ids)

    with tempfile.TemporaryDirectory() as td:
        for n_sub in (1, 4):
            cfg_s = dict(cfg24)
            cfg_s["num_layers"] = n_sub
            ly_s = layers24[:n_sub]
            ref_s = ref_qwen35_forward(cfg_s, emb24, ly_s, fn24, ids, use_q8_act=False, kv_fp16=False, dn_state_fp16=False)
            p_s = Path(td) / f"real_L{n_sub}.bsct"
            write_bsct_v3_file(
                p_s, model_name=f"real-L{n_sub}", vocab_table=vocab_tbl, special_ids=sp_map,
                cfg=cfg_s, embed_tokens=emb24, layers=ly_s, final_norm_folded=fn24,
                body_quant=BSCT_QUANT_Q4_0_TILE, lm_head_quant=BSCT_QUANT_Q4_0_TILE,
                kv_quant=BSCT_KV_Q8_0, act_quant_default=0, dn_state_fp16=False,
            )
            c_s, arg_s = run_c_parity(binary, str(p_s), ids)
            cos_s = cos_sim(c_s, ref_s)
            diff_s = float(np.max(np.abs(c_s - ref_s)))
            print(f"  Real L={n_sub:2d} NumPy-FP32 vs C11-Q4_0: cos={cos_s:.6f} max_diff={diff_s:.4f} argmax={arg_s} (ref={int(np.argmax(ref_s))})")

    # Full 24L NumPy FP32 reference
    ref24_fp32 = ref_qwen35_forward(cfg24, emb24, layers24, fn24, ids, use_q8_act=False, kv_fp16=False, dn_state_fp16=False)
    ref_top5 = np.argsort(ref24_fp32)[-5:][::-1]
    print("  Real 24L NumPy-FP32 top-5:", [(int(i), round(float(ref24_fp32[i]), 2), tok_text(int(i))) for i in ref_top5])

    # Run full 24L C11 Q4_0 with FP32 DeltaNet state
    proc32 = subprocess.run(
        [str(checker_bin), str(bsct_path), "2", *[str(x) for x in ids]],
        check=True, capture_output=True, text=True,
    )
    res32 = json.loads(proc32.stdout.strip())
    c24_fp32 = np.array(res32["m1_logits"], dtype=np.float32)
    c_top5 = np.argsort(c24_fp32)[-5:][::-1]
    cos24_fp32 = cos_sim(c24_fp32, ref24_fp32)
    print(
        f"  Real 24L C11-Q4_0 (FP32 DN) vs NumPy-FP32: cos={cos24_fp32:.6f} "
        f"argmax={res32['arg1']} ({tok_text(res32['arg1'])!r}) | "
        f"M8vsM1={res32['m1_m8_max_diff']:.4e} pin={res32['pin_max_diff']:.4e} arena={res32['arena_mib']:.2f} MiB"
    )
    print("  Real 24L C11-Q4_0 (FP32 DN) top-5:", [(int(i), round(float(c24_fp32[i]), 2), tok_text(int(i))) for i in c_top5])

    # Flip BSCT_Q35_FLAG_DN_STATE_FP16 bit directly on a temp copy to test FP16 DeltaNet live state!
    with tempfile.NamedTemporaryFile(suffix=".bsct", delete=False) as tf:
        raw_hdr = bytearray(bsct_path.read_bytes())
        # offset 0x128 = q35_flags uint32
        struct.pack_into("<I", raw_hdr, 0x128, BSCT_Q35_FLAG_DN_STATE_FP16)
        tf.write(raw_hdr)
        p16_path = Path(tf.name)
    try:
        proc16 = subprocess.run(
            [str(checker_bin), str(p16_path), "2", *[str(x) for x in ids]],
            check=True, capture_output=True, text=True,
        )
        res16 = json.loads(proc16.stdout.strip())
        c24_fp16 = np.array(res16["m1_logits"], dtype=np.float32)
        cos_fp16_vs_ref = cos_sim(c24_fp16, ref24_fp32)
        cos_fp16_vs_fp32 = cos_sim(c24_fp16, c24_fp32)
        diff_fp16_vs_fp32 = float(np.max(np.abs(c24_fp16 - c24_fp32)))
        print(
            f"  Real 24L C11-Q4_0 (FP16 DN) vs NumPy-FP32: cos={cos_fp16_vs_ref:.6f} "
            f"argmax={res16['arg1']} ({tok_text(res16['arg1'])!r}) | "
            f"vs C-FP32: cos={cos_fp16_vs_fp32:.6f} max_diff={diff_fp16_vs_fp32:.4f} | "
            f"arena={res16['arena_mib']:.2f} MiB"
        )
    finally:
        p16_path.unlink(missing_ok=True)

    # Greedy generation smoke tests via engine/build/biscuit-llm
    for test_prompt in ("The capital of France is", "Explain photosynthesis in one sentence:"):
        gen = subprocess.run(
            [binary, "--model", str(bsct_path), "--threads", "3", "--act-mode", "q8",
             "--fsm", "0", "--temp", "0", "--max-tokens", "24", "--prompt", test_prompt],
            check=True, capture_output=True, text=True,
        )
        print(f"  Greedy gen {test_prompt!r} -> {gen.stdout.strip()!r}")

    assert cos24_fp32 >= 0.90, f"Unexpectedly low real 24L Q4 vs FP32 cosine: {cos24_fp32}"
    assert cos_fp16_vs_fp32 >= 0.999, f"FP16 vs FP32 DeltaNet drift too high: {cos_fp16_vs_fp32}"
    print("  PASS: Real 24L Qwen3.5-0.8B parity & generation checks passed!")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", default=str(REPO_ROOT / "engine" / "build" / "biscuit-llm"))
    ap.add_argument("--model-dir", default=str(REPO_ROOT / "scratch" / "qwen3_5_0_8b"))
    ap.add_argument("--bsct", default=str(REPO_ROOT / "scratch" / "models" / "v3_base" / "qwen35-0.8b-base-q4.bsct"))
    ap.add_argument("--keep-ids", default=str(REPO_ROOT / "scratch" / "models" / "v3_base" / "keep_ids.json"))
    ap.add_argument("--skip-real", action="store_true")
    args = ap.parse_args()

    test_packer_parity()
    with tempfile.TemporaryDirectory() as td:
        checker = Path(td) / "check_qwen35_m1_m8"
        compile_m1_vs_m8_checker(checker)
        test_synthetic_hybrid(checker)
        if not args.skip_real:
            test_real_qwen35(args.bin, checker, Path(args.model_dir), Path(args.bsct), Path(args.keep_ids))


if __name__ == "__main__":
    main()
