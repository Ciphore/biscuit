#!/usr/bin/env python3
"""BSCT v4 Exporter for Qwen3.5 Hybrid Gated DeltaNet + Gated GQA + Native MTP-1.

Pure Python + NumPy (zero PyTorch/safetensors dependency).
Reuses byte-exact packers and vocab-pruning helpers from ``training.v3.export_qwen35_bsct``.

BSCT v4 Format Specification:
  - Header: exact same 512-byte ``BSCT_V3_HEADER_STRUCT`` layout:
      * ``version = 4`` (``BSCT_VERSION_V4 = 4``) when MTP-1 is appended;
        ``version = 3`` (exact backward-compat BSCT v3!) when ``mtp_head=None``.
      * ``arch_type = BSCT_ARCH_QWEN3_5 = 2``
      * ``act_quant_default = BSCT_ACT_Q5 = 1`` for W4A5-trained v4 checkpoints!
      * ``q35_flags``:
          - bit 0 (``1u << 0``): ``BSCT_Q35_FLAG_DN_STATE_FP16``
          - bit 2 (``1u << 2``): ``BSCT_Q35_FLAG_HAS_MTP1``
          - bit 3 (``1u << 3``): ``BSCT_Q35_FLAG_MTP1_PRE_NORM``
            (1 = MTP receives pre-final-norm layer-23 hidden state;
             0 = MTP receives post-final-norm hidden state)
  - Vocab section: identical 64B-aligned GPT-2 byte-BPE table (32,768 tokens).
  - Weights section: identical BSCT v3 layout up through ``final_norm``, then
    when ``BSCT_Q35_FLAG_HAS_MTP1`` is set, appends the 64B-aligned MTP-1 block:
      1. ``mtp.pre_fc_norm_embedding``  [H]             FP32 folded (1+w)
      2. ``mtp.pre_fc_norm_hidden``     [H]             FP32 folded (1+w)
      3. ``mtp.fc``                     [H, 2*H]        ``body_quant`` (Q4_0_TILE)
      4. ``mtp.layers.0`` (identical tensor order to a backbone ``full_attention`` layer!):
         - ``input_layernorm``          [H]             FP32 folded (1+w)
         - ``q_norm``                   [HD]            FP32 folded (1+w)
         - ``k_norm``                   [HD]            FP32 folded (1+w)
         - ``qkv_proj`` (cat Q,K,V)     [2*q+2*kv, H]   ``body_quant`` (Q4_0_TILE)
         - ``o_proj``                   [H, q_dim]      ``body_quant`` (Q4_0_TILE)
         - ``post_attention_layernorm`` [H]             FP32 folded (1+w)
         - ``gate_up_proj`` (cat G,U)   [2*FF, H]       ``body_quant`` (Q4_0_TILE)
         - ``down_proj``                [H, FF]         ``body_quant`` (Q4_0_TILE)
      5. ``mtp.norm``                   [H]             FP32 folded (1+w)

Exact Qwen3.5-532M + MTP-1 byte sizes (vocab=32,768, Q4_0_TILE, fp16dn):
  - BSCT v3 backbone (no MTP):   302,328,128 B = 288.32 MiB
  - MTP-1 block overhead:         11,524,096 B =  10.99 MiB
  - BSCT v4 Q4_0 + MTP-1:        313,852,224 B = 299.31 MiB
  - BSCT v4 HeadQ8 + MTP-1:      330,629,440 B = 315.31 MiB
"""

from __future__ import annotations

import argparse
import json
import struct
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np

from training.v3.export_qwen35_bsct import (
    BSCT_ACT_Q5,
    BSCT_ACT_Q8,
    BSCT_ARCH_QWEN3_5,
    BSCT_HEADER_SIZE,
    BSCT_KV_FP16,
    BSCT_KV_Q8_0,
    BSCT_MAGIC,
    BSCT_Q35_FLAG_DN_STATE_FP16,
    BSCT_QUANT_Q4_0_TILE,
    BSCT_QUANT_Q8_0_ROW,
    BSCT_TOK_GPT2_BPE,
    BSCT_V3_HEADER_STRUCT,
    BSCT_VERSION_V3,
    SafetensorsReader,
    align64,
    build_vocab_table_from_keep,
    pack_matrix,
    prune_qwen35_vocab,
)
from training.v4.mtp_qwen35 import (
    build_mtp1_export_dict_from_numpy,
    load_mtp1_weights_numpy,
)

# BSCT v4 constants (exact extension of engine/src/bsct.h)
BSCT_VERSION_V4 = 4
BSCT_Q35_FLAG_HAS_MTP1 = 1 << 2        # 0x04
BSCT_Q35_FLAG_MTP1_PRE_NORM = 1 << 3   # 0x08 (1 = pre-final-norm h_t, 0 = post-final-norm h_t)


def matrix_bytes(quant: int, N: int, K: int) -> int:
    if quant == BSCT_QUANT_Q4_0_TILE:
        assert N % 16 == 0 and K % 32 == 0, f"Q4_0_TILE misaligned: ({N}, {K})"
        return (N // 16) * (K // 32) * 288
    if quant == BSCT_QUANT_Q8_0_ROW:
        assert K % 32 == 0, f"Q8_0_ROW misaligned: ({N}, {K})"
        return N * (K // 32) * 34
    raise ValueError(f"Unsupported quant: {quant}")


def estimate_mtp1_block_bytes(cfg: Mapping[str, Any], body_quant: int = BSCT_QUANT_Q4_0_TILE) -> int:
    """Compute exact 64B-aligned byte overhead of the appended MTP-1 block."""
    H = int(cfg["hidden_size"])
    FF = int(cfg["intermediate_size"])
    NH = int(cfg["num_attention_heads"])
    NKV = int(cfg["num_key_value_heads"])
    HD = int(cfg["head_dim"])
    q_dim = NH * HD
    kv_dim = NKV * HD
    qkv_dim = 2 * q_dim + 2 * kv_dim
    sizes = [
        H * 4,                            # pre_fc_norm_embedding
        H * 4,                            # pre_fc_norm_hidden
        matrix_bytes(body_quant, H, 2 * H),       # fc
        H * 4,                            # input_layernorm
        HD * 4,                           # q_norm
        HD * 4,                           # k_norm
        matrix_bytes(body_quant, qkv_dim, H),     # qkv_proj (Q+gate, K, V)
        matrix_bytes(body_quant, H, q_dim),       # o_proj
        H * 4,                            # post_attention_layernorm
        matrix_bytes(body_quant, 2 * FF, H),      # gate_up_proj
        matrix_bytes(body_quant, H, FF),          # down_proj
        H * 4,                            # mtp.norm
    ]
    return sum(align64(sz) for sz in sizes)


def _validate_mtp1_export_dict(mtp: Mapping[str, Any], cfg: Mapping[str, Any]) -> None:
    H = int(cfg["hidden_size"])
    FF = int(cfg["intermediate_size"])
    NH = int(cfg["num_attention_heads"])
    NKV = int(cfg["num_key_value_heads"])
    HD = int(cfg["head_dim"])
    expected_shapes = {
        "pre_fc_norm_embedding": (H,),
        "pre_fc_norm_hidden": (H,),
        "fc": (H, 2 * H),
        "input_layernorm": (H,),
        "q_norm": (HD,),
        "k_norm": (HD,),
        "q_proj": (NH * HD * 2, H),
        "k_proj": (NKV * HD, H),
        "v_proj": (NKV * HD, H),
        "o_proj": (H, NH * HD),
        "post_attention_layernorm": (H,),
        "gate_proj": (FF, H),
        "up_proj": (FF, H),
        "down_proj": (H, FF),
        "norm": (H,),
    }
    for key, exp_shape in expected_shapes.items():
        if key not in mtp:
            raise KeyError(f"MTP-1 export dict missing {key!r}")
        got = tuple(np.asarray(mtp[key]).shape)
        if got != exp_shape:
            raise ValueError(f"MTP-1 tensor {key!r} shape {got} != expected {exp_shape}")
    hs = str(mtp.get("hidden_source", "post_final_norm"))
    if hs not in ("post_final_norm", "pre_final_norm"):
        raise ValueError(f"Invalid MTP-1 hidden_source: {hs!r}")


def write_bsct_v4_file(
    out_path: Path,
    *,
    model_name: str,
    vocab_table: bytes,
    special_ids: Mapping[str, int],
    cfg: Mapping[str, Any],
    embed_tokens: np.ndarray,
    layers: Sequence[Mapping[str, Any]],
    final_norm_folded: np.ndarray,
    mtp_head: Optional[Mapping[str, Any]] = None,
    body_quant: int = BSCT_QUANT_Q4_0_TILE,
    lm_head_quant: int = BSCT_QUANT_Q4_0_TILE,
    kv_quant: int = BSCT_KV_Q8_0,
    act_quant_default: int = BSCT_ACT_Q5,
    dn_state_fp16: bool = True,
) -> int:
    """Write a complete 64-byte aligned BSCT v4 (or v3-compat if ``mtp_head=None``) file."""
    V = int(cfg["vocab_size"])
    H = int(cfg["hidden_size"])
    FF = int(cfg["intermediate_size"])
    L = int(cfg["num_layers"])
    NH = int(cfg["num_attention_heads"])
    NKV = int(cfg["num_key_value_heads"])
    HD = int(cfg["head_dim"])
    MAXS = int(cfg["max_seq_len"])
    EPS = float(cfg["rms_norm_eps"])
    ROPE_THETA = float(cfg["rope_theta"])
    ROT_DIM = int(cfg["rotary_dim"])
    FULL_INT = int(cfg.get("full_attn_interval", 4))
    LIN_NKH = int(cfg["linear_num_key_heads"])
    LIN_NVH = int(cfg["linear_num_value_heads"])
    LIN_KD = int(cfg["linear_key_head_dim"])
    LIN_VD = int(cfg["linear_value_head_dim"])
    LIN_CK = int(cfg["linear_conv_kernel_dim"])

    assert len(layers) == L
    assert embed_tokens.shape == (V, H)
    assert final_norm_folded.shape == (H,)

    full_attn_mask = 0
    for l, ly in enumerate(layers):
        if ly["type"] == "full_attention":
            full_attn_mask |= 1 << l

    q35_flags = BSCT_Q35_FLAG_DN_STATE_FP16 if dn_state_fp16 else 0
    version = BSCT_VERSION_V3
    if mtp_head is not None:
        _validate_mtp1_export_dict(mtp_head, cfg)
        version = BSCT_VERSION_V4
        q35_flags |= BSCT_Q35_FLAG_HAS_MTP1
        if str(mtp_head.get("hidden_source", "post_final_norm")) == "pre_final_norm":
            q35_flags |= BSCT_Q35_FLAG_MTP1_PRE_NORM

    weights_buf = bytearray()

    def append_bytes(raw: bytes) -> None:
        pad = align64(len(weights_buf)) - len(weights_buf)
        if pad:
            weights_buf.extend(b"\x00" * pad)
        weights_buf.extend(raw)
        pad2 = align64(len(weights_buf)) - len(weights_buf)
        if pad2:
            weights_buf.extend(b"\x00" * pad2)

    append_bytes(pack_matrix(embed_tokens, lm_head_quant))

    for ly in layers:
        append_bytes(np.ascontiguousarray(ly["input_layernorm"], dtype=np.float32).tobytes())
        if ly["type"] == "full_attention":
            append_bytes(np.ascontiguousarray(ly["q_norm"], dtype=np.float32).tobytes())
            append_bytes(np.ascontiguousarray(ly["k_norm"], dtype=np.float32).tobytes())
            qkv = np.concatenate([ly["q_proj"], ly["k_proj"], ly["v_proj"]], axis=0)
            append_bytes(pack_matrix(qkv, body_quant))
            append_bytes(pack_matrix(ly["o_proj"], body_quant))
        else:
            append_bytes(pack_matrix(ly["in_proj_qkv"], body_quant))
            append_bytes(pack_matrix(ly["in_proj_z"], body_quant))
            append_bytes(np.ascontiguousarray(ly["in_proj_a"], dtype=np.float16).tobytes())
            append_bytes(np.ascontiguousarray(ly["in_proj_b"], dtype=np.float16).tobytes())
            append_bytes(np.ascontiguousarray(ly["conv1d"], dtype=np.float32).tobytes())
            append_bytes(np.ascontiguousarray(ly["dt_bias"], dtype=np.float32).tobytes())
            append_bytes(np.ascontiguousarray(ly["A_log"], dtype=np.float32).tobytes())
            # CRITICAL: linear_attn.norm.weight is PLAIN w (NOT 1 + w)!
            append_bytes(np.ascontiguousarray(ly["dn_norm"], dtype=np.float32).tobytes())
            append_bytes(pack_matrix(ly["out_proj"], body_quant))
        append_bytes(np.ascontiguousarray(ly["post_attention_layernorm"], dtype=np.float32).tobytes())
        gu = np.concatenate([ly["gate_proj"], ly["up_proj"]], axis=0)
        append_bytes(pack_matrix(gu, body_quant))
        append_bytes(pack_matrix(ly["down_proj"], body_quant))

    append_bytes(np.ascontiguousarray(final_norm_folded, dtype=np.float32).tobytes())

    # Append cleanly 64B-aligned Native MTP-1 block (BSCT v4)
    if mtp_head is not None:
        append_bytes(np.ascontiguousarray(mtp_head["pre_fc_norm_embedding"], dtype=np.float32).tobytes())
        append_bytes(np.ascontiguousarray(mtp_head["pre_fc_norm_hidden"], dtype=np.float32).tobytes())
        append_bytes(pack_matrix(mtp_head["fc"], body_quant))
        append_bytes(np.ascontiguousarray(mtp_head["input_layernorm"], dtype=np.float32).tobytes())
        append_bytes(np.ascontiguousarray(mtp_head["q_norm"], dtype=np.float32).tobytes())
        append_bytes(np.ascontiguousarray(mtp_head["k_norm"], dtype=np.float32).tobytes())
        mtp_qkv = np.concatenate([mtp_head["q_proj"], mtp_head["k_proj"], mtp_head["v_proj"]], axis=0)
        append_bytes(pack_matrix(mtp_qkv, body_quant))
        append_bytes(pack_matrix(mtp_head["o_proj"], body_quant))
        append_bytes(np.ascontiguousarray(mtp_head["post_attention_layernorm"], dtype=np.float32).tobytes())
        mtp_gu = np.concatenate([mtp_head["gate_proj"], mtp_head["up_proj"]], axis=0)
        append_bytes(pack_matrix(mtp_gu, body_quant))
        append_bytes(pack_matrix(mtp_head["down_proj"], body_quant))
        append_bytes(np.ascontiguousarray(mtp_head["norm"], dtype=np.float32).tobytes())

    voff = BSCT_HEADER_SIZE
    vbytes = len(vocab_table)
    woff = align64(voff + vbytes)
    total = woff + len(weights_buf)

    eos_id = int(special_ids.get("<|endoftext|>", 0))
    im_start_id = int(special_ids.get("<|im_start|>", 0))
    im_end_id = int(special_ids.get("<|im_end|>", eos_id))
    think_start_id = int(special_ids.get("<think>", 0))
    think_end_id = int(special_ids.get("</think>", 0))
    tc_start_id = int(special_ids.get("<tool_call>", 0))
    tc_end_id = int(special_ids.get("</tool_call>", 0))
    tr_start_id = int(special_ids.get("<tool_response>", 0))
    tr_end_id = int(special_ids.get("</tool_response>", 0))

    hdr = BSCT_V3_HEADER_STRUCT.pack(
        BSCT_MAGIC,
        version,
        V,
        H,
        FF,
        L,
        NH,
        NKV,
        HD,
        0,          # sliding_window
        1,          # sliding_window_pattern
        MAXS,
        body_quant,
        lm_head_quant,
        act_quant_default,
        eos_id,
        eos_id,
        im_end_id,
        im_start_id,
        0, 0, 0, 0, 0, 0, 0,
        ROPE_THETA,
        ROPE_THETA,
        EPS,
        float(HD),
        voff,
        vbytes,
        woff,
        total,
        model_name.encode("ascii", errors="replace")[:63].ljust(64, b"\x00"),
        BSCT_ARCH_QWEN3_5,
        kv_quant,
        BSCT_TOK_GPT2_BPE,
        im_start_id,
        im_end_id,
        think_start_id,
        think_end_id,
        tc_start_id,
        tc_end_id,
        tr_start_id,
        tr_end_id,
        0,          # tensor_quant_flags
        0, 0, 0, 0, # per-tensor Q8 masks
        q35_flags,
        FULL_INT,
        full_attn_mask,
        LIN_NKH,
        LIN_NVH,
        LIN_KD,
        LIN_VD,
        LIN_CK,
        ROT_DIM,
    )
    assert len(hdr) == BSCT_HEADER_SIZE

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as fh:
        fh.write(hdr)
        fh.write(vocab_table)
        pad = woff - (voff + vbytes)
        if pad:
            fh.write(b"\x00" * pad)
        fh.write(weights_buf)
    return total


def parse_and_verify_bsct_v4(path: Path) -> Dict[str, Any]:
    """Read back a BSCT v3/v4 file header and verify exact tensor section offsets & alignment."""
    raw = Path(path).read_bytes()
    if len(raw) < BSCT_HEADER_SIZE:
        raise ValueError("File smaller than 512-byte BSCT header")
    fields = BSCT_V3_HEADER_STRUCT.unpack_from(raw, 0)
    magic = fields[0]
    if magic != BSCT_MAGIC:
        raise ValueError(f"Bad BSCT magic: {magic!r}")
    (
        _magic, version, V, H, FF, L, NH, NKV, HD, _sw, _swp, maxs,
        body_q, head_q, act_q, _bos, eos, eot, sot,
        _f0, _f1, _f2, _f3, _f4, _f5, _f6,
        _rlt, _rgt, eps, qpas,
        voff, vbytes, woff, total,
        mname_b, arch, kv_q, tok_t,
        im_s, im_e, th_s, th_e, tc_s, tc_e, tr_s, tr_e,
        tqf, _m0, _m1, _m2, _m3,
        q35_flags, full_int, full_mask,
        lin_nkh, lin_nvh, lin_kd, lin_vd, lin_ck, rot_dim,
    ) = fields
    if total != len(raw):
        raise ValueError(f"total_bytes mismatch: header={total} file={len(raw)}")
    if version not in (BSCT_VERSION_V3, BSCT_VERSION_V4):
        raise ValueError(f"Unsupported version: {version}")
    if arch != BSCT_ARCH_QWEN3_5:
        raise ValueError(f"Expected BSCT_ARCH_QWEN3_5=2, got {arch}")

    q_dim = NH * HD
    kv_dim = NKV * HD
    qkv_dim = 2 * q_dim + 2 * kv_dim
    lin_k_dim = lin_nkh * lin_kd
    lin_v_dim = lin_nvh * lin_vd
    conv_dim = 2 * lin_k_dim + lin_v_dim

    cur = woff

    def take(nbytes: int) -> Tuple[int, int]:
        nonlocal cur
        off = align64(cur)
        end = off + nbytes
        if end > total:
            raise ValueError(f"Truncated tensor at {off}+{nbytes} > {total}")
        cur = align64(end)
        return off, nbytes

    offsets: Dict[str, Tuple[int, int]] = {}
    offsets["embed_tokens"] = take(matrix_bytes(head_q, V, H))
    for l in range(L):
        is_full = bool(full_mask & (1 << l))
        offsets[f"layer.{l}.input_layernorm"] = take(H * 4)
        if is_full:
            offsets[f"layer.{l}.q_norm"] = take(HD * 4)
            offsets[f"layer.{l}.k_norm"] = take(HD * 4)
            offsets[f"layer.{l}.qkv_proj"] = take(matrix_bytes(body_q, qkv_dim, H))
            offsets[f"layer.{l}.o_proj"] = take(matrix_bytes(body_q, H, q_dim))
        else:
            offsets[f"layer.{l}.in_proj_qkv"] = take(matrix_bytes(body_q, conv_dim, H))
            offsets[f"layer.{l}.in_proj_z"] = take(matrix_bytes(body_q, lin_v_dim, H))
            offsets[f"layer.{l}.in_proj_a"] = take(lin_nvh * H * 2)
            offsets[f"layer.{l}.in_proj_b"] = take(lin_nvh * H * 2)
            offsets[f"layer.{l}.conv1d"] = take(conv_dim * lin_ck * 4)
            offsets[f"layer.{l}.dt_bias"] = take(lin_nvh * 4)
            offsets[f"layer.{l}.A_log"] = take(lin_nvh * 4)
            offsets[f"layer.{l}.dn_norm"] = take(lin_vd * 4)
            offsets[f"layer.{l}.out_proj"] = take(matrix_bytes(body_q, H, lin_v_dim))
        offsets[f"layer.{l}.post_attention_layernorm"] = take(H * 4)
        offsets[f"layer.{l}.gate_up_proj"] = take(matrix_bytes(body_q, 2 * FF, H))
        offsets[f"layer.{l}.down_proj"] = take(matrix_bytes(body_q, H, FF))
    offsets["final_norm"] = take(H * 4)

    has_mtp1 = bool(q35_flags & BSCT_Q35_FLAG_HAS_MTP1)
    if has_mtp1:
        offsets["mtp.pre_fc_norm_embedding"] = take(H * 4)
        offsets["mtp.pre_fc_norm_hidden"] = take(H * 4)
        offsets["mtp.fc"] = take(matrix_bytes(body_q, H, 2 * H))
        offsets["mtp.input_layernorm"] = take(H * 4)
        offsets["mtp.q_norm"] = take(HD * 4)
        offsets["mtp.k_norm"] = take(HD * 4)
        offsets["mtp.qkv_proj"] = take(matrix_bytes(body_q, qkv_dim, H))
        offsets["mtp.o_proj"] = take(matrix_bytes(body_q, H, q_dim))
        offsets["mtp.post_attention_layernorm"] = take(H * 4)
        offsets["mtp.gate_up_proj"] = take(matrix_bytes(body_q, 2 * FF, H))
        offsets["mtp.down_proj"] = take(matrix_bytes(body_q, H, FF))
        offsets["mtp.norm"] = take(H * 4)

    if cur != total:
        raise ValueError(f"Unconsumed trailing bytes: cursor={cur} != total={total}")

    return {
        "version": version,
        "arch": arch,
        "model_name": mname_b.split(b"\x00", 1)[0].decode("ascii", errors="replace"),
        "vocab_size": V,
        "hidden_size": H,
        "intermediate_size": FF,
        "num_layers": L,
        "num_heads": NH,
        "num_kv_heads": NKV,
        "head_dim": HD,
        "rotary_dim": rot_dim,
        "max_seq_len": maxs,
        "body_quant": body_q,
        "lm_head_quant": head_q,
        "act_quant_default": act_q,
        "kv_quant": kv_q,
        "q35_flags": q35_flags,
        "has_mtp1": has_mtp1,
        "mtp1_pre_norm": bool(q35_flags & BSCT_Q35_FLAG_MTP1_PRE_NORM),
        "dn_state_fp16": bool(q35_flags & BSCT_Q35_FLAG_DN_STATE_FP16),
        "full_attn_mask": full_mask,
        "vocab_table_offset": voff,
        "vocab_table_bytes": vbytes,
        "weights_offset": woff,
        "total_bytes": total,
        "tensor_offsets": offsets,
    }


def export_qwen35_v4_from_dir(
    model_dir: Path,
    out_path: Path,
    *,
    vocab_size: int = 32768,
    multilingual_reserve: int = 4096,
    max_seq_len: int = 2048,
    head_quant: int = BSCT_QUANT_Q4_0_TILE,
    kv_quant: int = BSCT_KV_Q8_0,
    act_quant: int = BSCT_ACT_Q5,
    dn_state_fp16: bool = True,
    include_mtp1: bool = True,
    mtp_hidden_source: str = "post_final_norm",
    num_layers_override: Optional[int] = None,
) -> Dict[str, Any]:
    """Export raw Hugging Face Qwen3.5 checkpoint (+ native MTP-1!) straight to BSCT v4."""
    t0 = time.monotonic()
    model_dir = Path(model_dir)
    cfg_raw = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    tcfg = cfg_raw["text_config"]
    tok_json = json.loads((model_dir / "tokenizer.json").read_text(encoding="utf-8"))
    keep_ids, vocab_stats = prune_qwen35_vocab(
        tok_json, target_vocab_size=vocab_size, multilingual_reserve=multilingual_reserve,
    )
    vocab_table, sp_map = build_vocab_table_from_keep(tok_json, keep_ids)

    layer_types = list(tcfg["layer_types"])
    L = len(layer_types) if num_layers_override is None else min(int(num_layers_override), len(layer_types))
    layer_types = layer_types[:L]
    rp = tcfg["rope_parameters"]
    HD = int(tcfg["head_dim"])
    rot_dim = int(round(HD * float(rp.get("partial_rotary_factor", 1.0))))
    cfg = {
        "vocab_size": len(keep_ids),
        "hidden_size": int(tcfg["hidden_size"]),
        "intermediate_size": int(tcfg["intermediate_size"]),
        "num_layers": L,
        "num_attention_heads": int(tcfg["num_attention_heads"]),
        "num_key_value_heads": int(tcfg["num_key_value_heads"]),
        "head_dim": HD,
        "max_seq_len": int(max_seq_len),
        "rms_norm_eps": float(tcfg["rms_norm_eps"]),
        "rope_theta": float(rp["rope_theta"]),
        "rotary_dim": rot_dim,
        "full_attn_interval": int(tcfg.get("full_attention_interval", 4)),
        "linear_num_key_heads": int(tcfg["linear_num_key_heads"]),
        "linear_num_value_heads": int(tcfg["linear_num_value_heads"]),
        "linear_key_head_dim": int(tcfg["linear_key_head_dim"]),
        "linear_value_head_dim": int(tcfg["linear_value_head_dim"]),
        "linear_conv_kernel_dim": int(tcfg["linear_conv_kernel_dim"]),
    }

    with SafetensorsReader(model_dir) as r:
        prefix = "model.language_model"
        emb_full = r.get_f32(f"{prefix}.embed_tokens.weight")
        keep_arr = np.array(keep_ids, dtype=np.int64)
        embed_pruned = np.zeros((len(keep_ids), cfg["hidden_size"]), dtype=np.float32)
        valid = keep_arr < emb_full.shape[0]
        embed_pruned[valid] = emb_full[keep_arr[valid]]

        layers: List[Dict[str, Any]] = []
        for l in range(L):
            lp = f"{prefix}.layers.{l}"
            ltype = layer_types[l]
            ly: Dict[str, Any] = {
                "type": ltype,
                "input_layernorm": 1.0 + r.get_f32(f"{lp}.input_layernorm.weight"),
                "post_attention_layernorm": 1.0 + r.get_f32(f"{lp}.post_attention_layernorm.weight"),
                "gate_proj": r.get_f32(f"{lp}.mlp.gate_proj.weight"),
                "up_proj": r.get_f32(f"{lp}.mlp.up_proj.weight"),
                "down_proj": r.get_f32(f"{lp}.mlp.down_proj.weight"),
            }
            if ltype == "full_attention":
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
                conv = r.get_f32(f"{lp}.linear_attn.conv1d.weight")
                ly["conv1d"] = conv.reshape(conv.shape[0], conv.shape[-1])
                ly["dt_bias"] = r.get_f32(f"{lp}.linear_attn.dt_bias")
                ly["A_log"] = r.get_f32(f"{lp}.linear_attn.A_log")
                ly["dn_norm"] = r.get_f32(f"{lp}.linear_attn.norm.weight")
                ly["out_proj"] = r.get_f32(f"{lp}.linear_attn.out_proj.weight")
            layers.append(ly)

        final_norm = 1.0 + r.get_f32(f"{prefix}.norm.weight")

    mtp_export = None
    if include_mtp1:
        mtp_np = load_mtp1_weights_numpy(model_dir)
        mtp_export = build_mtp1_export_dict_from_numpy(mtp_np, hidden_source=mtp_hidden_source)

    mname = f"biscuit-qwen3.5-532m-v4-L{L}-{'mtp1' if include_mtp1 else 'nomtp'}"
    total = write_bsct_v4_file(
        out_path,
        model_name=mname,
        vocab_table=vocab_table,
        special_ids=sp_map,
        cfg=cfg,
        embed_tokens=embed_pruned,
        layers=layers,
        final_norm_folded=final_norm,
        mtp_head=mtp_export,
        body_quant=BSCT_QUANT_Q4_0_TILE,
        lm_head_quant=head_quant,
        kv_quant=kv_quant,
        act_quant_default=act_quant,
        dn_state_fp16=dn_state_fp16,
    )
    return {
        "out_path": str(out_path),
        "version": BSCT_VERSION_V4 if include_mtp1 else BSCT_VERSION_V3,
        "total_bytes": total,
        "total_mib": round(total / (1024 * 1024), 2),
        "mtp1_bytes": estimate_mtp1_block_bytes(cfg, BSCT_QUANT_Q4_0_TILE) if include_mtp1 else 0,
        "has_mtp1": include_mtp1,
        "elapsed_s": round(time.monotonic() - t0, 2),
    }


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(description="Export Qwen3.5 checkpoint (+ native MTP-1) to BSCT v4.")
    ap.add_argument("--model-dir", default="scratch/qwen3_5_0_8b")
    ap.add_argument("--out", required=True)
    ap.add_argument("--vocab-size", type=int, default=32768)
    ap.add_argument("--multilingual-reserve", type=int, default=4096)
    ap.add_argument("--max-seq-len", type=int, default=2048)
    ap.add_argument("--head-quant", choices=["q4", "q8"], default="q4")
    ap.add_argument("--kv-quant", choices=["fp16", "q8"], default="q8")
    ap.add_argument("--act-quant", choices=["q5", "q8"], default="q5")
    ap.add_argument("--no-mtp1", action="store_true")
    ap.add_argument("--mtp-hidden-source", choices=["post_final_norm", "pre_final_norm"], default="post_final_norm")
    ap.add_argument("--no-dn-fp16", action="store_true")
    ap.add_argument("--num-layers", type=int, default=None)
    args = ap.parse_args(argv)
    res = export_qwen35_v4_from_dir(
        Path(args.model_dir),
        Path(args.out),
        vocab_size=args.vocab_size,
        multilingual_reserve=args.multilingual_reserve,
        max_seq_len=args.max_seq_len,
        head_quant=BSCT_QUANT_Q8_0_ROW if args.head_quant == "q8" else BSCT_QUANT_Q4_0_TILE,
        kv_quant=BSCT_KV_Q8_0 if args.kv_quant == "q8" else BSCT_KV_FP16,
        act_quant=BSCT_ACT_Q5 if args.act_quant == "q5" else BSCT_ACT_Q8,
        dn_state_fp16=not args.no_dn_fp16,
        include_mtp1=not args.no_mtp1,
        mtp_hidden_source=args.mtp_hidden_source,
        num_layers_override=args.num_layers,
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
