"""BSCT v2 / v2.1 exporter supporting Q4_0, Head-Q8, and Mixed-Precision Q8/Q4.

Compatibility with ``engine/src/bsct.c`` (512-byte header, ``version = 2``):
  - ``profile="q4_0"``:   ``lm_head=Q4_0_TILE``, all layers ``Q4_0_TILE``
                          (~255.2 MiB, **100% compatible** with unmodified ``bsct.c``).
  - ``profile="headq8"``: ``lm_head=Q8_0_ROW``, all layers ``Q4_0_TILE``
                          (~271.2 MiB, **100% compatible** with unmodified ``bsct.c``!).
  - ``profile="mixed"``:  ``lm_head=Q8_0_ROW``, sensitive layers ``{0,1,2,25,26,27}``
                          in ``Q8_0_ROW``, middle layers ``3..24`` in ``Q4_0_TILE``
                          (~316.2 MiB, ~366 MiB total RAM with Q8_0 KV cache < 468 MiB).
                          Stores ``engine/src/bsct.h``'s per-tensor mixed-precision
                          descriptor at ``0x104..0x127`` (36 bytes, ``<I4Q``):
                          ``tensor_quant_flags = BSCT_TQF_PER_TENSOR_Q8 (1)`` plus
                          ``q8_qkv_mask``, ``q8_o_mask``, ``q8_gate_up_mask``, and
                          ``q8_down_mask`` (all set to ``layer_q8_mask`` for the
                          ``mixed`` profile). Directly supported by ``engine/src/bsct.c``.
"""

from __future__ import annotations

import json
import math
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple, Union

import numpy as np

from training.bsct_format import (
    ACT_Q5_S8,
    BSCT_MAGIC,
    QUANT_Q4_0_TILE,
    QUANT_Q8_0_ROW,
    _extract_state_dict,
    _lookup_tensor,
    _pad64_bytes,
    align64,
    decode_vocab_table,
    matrix_byte_size,
    pack_matrix,
    quant_dequant_act,
    unpack_matrix,
)
from training.v2.bsct_v2 import (
    ARCH_QWEN3,
    BSCT_V2_HEADER_SIZE,
    BSCT_V2_HEADER_STRUCT,
    BSCT_V2_VERSION,
    KV_QUANT_Q8_0,
    QWEN3_474M_CONFIG,
    TOK_TYPE_GPT2_BYTE_BPE,
    BsctQwen3LayerWeights,
    BsctQwen3Tokenizer,
    _apply_rope_half_split,
    _collect_full_vocab_with_added,
    _resolve_qwen3_config,
    _resolve_qwen3_special_ids,
    _rms_norm,
    _silu,
    build_tiny_qwen3_tokenizer_json,
    encode_qwen3_vocab_table,
    parse_bsct_v2_header,
    quant_dequant_kv_q8_0,
)

# Exact match to engine/src/bsct.h (offsets 0x104..0x127, 36 bytes):
#   0x104: uint32_t tensor_quant_flags (bit 0 = BSCT_TQF_PER_TENSOR_Q8 = 1)
#   0x108: uint64_t q8_qkv_mask
#   0x110: uint64_t q8_o_mask
#   0x118: uint64_t q8_gate_up_mask
#   0x120: uint64_t q8_down_mask
MIXED_EXT_OFFSET = 0x104  # 260
BSCT_TQF_PER_TENSOR_Q8 = 1
MIXED_EXT_STRUCT = struct.Struct("<I4Q")  # 36 bytes: flags + 4 uint64 masks (0x104..0x127)

DEFAULT_SENSITIVE_LAYERS_28: Tuple[int, ...] = (0, 1, 2, 25, 26, 27)
EXPORT_PROFILES: Tuple[str, ...] = ("q4_0", "headq8", "mixed")


def sensitive_layers_for_model(num_layers: int, edge_layers: int = 3) -> Tuple[int, ...]:
    """Select first ``edge_layers`` + last ``edge_layers`` (default ``0..2`` & ``25..27``)."""
    if num_layers <= 2 * edge_layers:
        return tuple(range(num_layers))
    return tuple(list(range(edge_layers)) + list(range(num_layers - edge_layers, num_layers)))


def layer_q8_mask_from_indices(indices: Sequence[int], num_layers: int) -> int:
    mask = 0
    for idx in indices:
        if 0 <= int(idx) < num_layers:
            mask |= 1 << int(idx)
    return mask


def parse_per_tensor_q8_ext(header_bytes: bytes) -> Dict[str, int]:
    """Parse ``engine/src/bsct.h`` per-tensor Q8 fields at ``0x104..0x127``."""
    zero = {
        "tensor_quant_flags": 0,
        "q8_qkv_mask": 0,
        "q8_o_mask": 0,
        "q8_gate_up_mask": 0,
        "q8_down_mask": 0,
    }
    if len(header_bytes) < MIXED_EXT_OFFSET + MIXED_EXT_STRUCT.size:
        return zero
    flags, qkv_m, o_m, gu_m, down_m = MIXED_EXT_STRUCT.unpack_from(header_bytes, MIXED_EXT_OFFSET)
    if (flags & BSCT_TQF_PER_TENSOR_Q8) == 0:
        return zero
    return {
        "tensor_quant_flags": int(flags),
        "q8_qkv_mask": int(qkv_m),
        "q8_o_mask": int(o_m),
        "q8_gate_up_mask": int(gu_m),
        "q8_down_mask": int(down_m),
    }


def parse_mixed_ext(header_bytes: bytes) -> int:
    """Return union ``layer_q8_mask`` from a 512-byte BSCT v2 header (0 if uniform body)."""
    ext = parse_per_tensor_q8_ext(header_bytes)
    if (ext["tensor_quant_flags"] & BSCT_TQF_PER_TENSOR_Q8) == 0:
        return 0
    return int(
        ext["q8_qkv_mask"]
        | ext["q8_o_mask"]
        | ext["q8_gate_up_mask"]
        | ext["q8_down_mask"]
    )


def estimate_qwen3_474m_sizes(
    *,
    vocab_size: int = 32768,
    hidden_size: int = 1024,
    intermediate_size: int = 3072,
    num_layers: int = 28,
    num_heads: int = 16,
    num_kv_heads: int = 8,
    head_dim: int = 128,
    max_seq_len: int = 768,
    vocab_table_bytes: int = 690_000,
    sensitive_layers: Sequence[int] = DEFAULT_SENSITIVE_LAYERS_28,
) -> Dict[str, Any]:
    """Compute exact byte / MiB footprint for Q4_0, Head-Q8, and Mixed Q8/Q4."""
    q_dim = num_heads * head_dim
    kv_dim = num_kv_heads * head_dim
    qkv_dim = q_dim + 2 * kv_dim
    gu_dim = 2 * intermediate_size

    def _mat_pair(n: int, k: int, qtype: int) -> int:
        return align64(matrix_byte_size(n, k, qtype))

    def _layer_bytes(qtype: int) -> int:
        norms = (
            align64(hidden_size * 4)
            + align64(head_dim * 4)
            + align64(head_dim * 4)
            + align64(hidden_size * 4)
        )
        mats = (
            _mat_pair(qkv_dim, hidden_size, qtype)
            + _mat_pair(hidden_size, q_dim, qtype)
            + _mat_pair(gu_dim, hidden_size, qtype)
            + _mat_pair(hidden_size, intermediate_size, qtype)
        )
        return norms + mats

    base_overhead = align64(BSCT_V2_HEADER_SIZE + vocab_table_bytes) + align64(hidden_size * 4)
    embed_q4 = _mat_pair(vocab_size, hidden_size, QUANT_Q4_0_TILE)
    embed_q8 = _mat_pair(vocab_size, hidden_size, QUANT_Q8_0_ROW)
    l_q4 = _layer_bytes(QUANT_Q4_0_TILE)
    l_q8 = _layer_bytes(QUANT_Q8_0_ROW)
    sens_set = {i for i in sensitive_layers if 0 <= i < num_layers}
    n_q8_layers = len(sens_set)
    n_q4_layers = num_layers - n_q8_layers

    # Q8_0 KV cache (2 bytes scale + 32 bytes qs per 32 elems = 34 B/block) + ~5 MiB scratch arena
    kv_q8_bytes = num_layers * 2 * max_seq_len * (kv_dim // 32) * 34
    scratch_bytes = 5 * 1024 * 1024

    def _pack(total_b: int) -> Dict[str, Any]:
        ram_total = total_b + kv_q8_bytes + scratch_bytes
        return {
            "file_bytes": int(total_b),
            "file_mib": round(total_b / (1024 * 1024), 2),
            "kv_q8_mib": round(kv_q8_bytes / (1024 * 1024), 2),
            "est_runtime_ram_mib": round(ram_total / (1024 * 1024), 2),
            "fits_468_mib": ram_total <= 468 * 1024 * 1024,
        }

    return {
        "q4_0": _pack(base_overhead + embed_q4 + num_layers * l_q4),
        "headq8": _pack(base_overhead + embed_q8 + num_layers * l_q4),
        "mixed": {
            **_pack(base_overhead + embed_q8 + n_q8_layers * l_q8 + n_q4_layers * l_q4),
            "q8_layers": sorted(sens_set),
            "q4_layers_count": n_q4_layers,
            "q8_layers_count": n_q8_layers,
        },
        "layer_q4_mib": round(l_q4 / (1024 * 1024), 4),
        "layer_q8_mib": round(l_q8 / (1024 * 1024), 4),
        "embed_q4_mib": round(embed_q4 / (1024 * 1024), 2),
        "embed_q8_mib": round(embed_q8 / (1024 * 1024), 2),
    }


def export_bsct_v2_1(
    model_source: Union[str, Path, Mapping[str, Any], Any],
    tokenizer_json: Union[str, Path, Mapping[str, Any]],
    output_path: Union[str, Path],
    *,
    profile: str = "mixed",
    q8_layers: Optional[Sequence[int]] = None,
    act_quant_default: int = ACT_Q5_S8,
    kv_quant: int = KV_QUANT_Q8_0,
    model_name: Optional[str] = None,
    max_seq_len: int = 768,
    config_overrides: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Export Qwen3 checkpoint to BSCT v2 (``q4_0``/``headq8``) or v2.1 ``mixed`` binary."""
    if profile not in EXPORT_PROFILES:
        raise ValueError(f"Unsupported profile {profile!r}; expected one of {EXPORT_PROFILES}")

    sd, raw_cfg = _extract_state_dict(model_source)
    tok_dict = (
        json.loads(Path(tokenizer_json).read_text(encoding="utf-8"))
        if isinstance(tokenizer_json, (str, Path))
        else tokenizer_json
    )
    cfg = _resolve_qwen3_config(raw_cfg, config_overrides)
    cfg["max_seq_len"] = int(max_seq_len)

    vocab_table = encode_qwen3_vocab_table(tok_dict)
    pieces, _ = _collect_full_vocab_with_added(tok_dict)
    vocab_size = len(pieces)
    if "vocab_size" in cfg and int(cfg["vocab_size"]) != vocab_size:
        raise ValueError(f"Config vocab_size {cfg['vocab_size']} != tokenizer vocab {vocab_size}")
    cfg["vocab_size"] = vocab_size

    h = int(cfg["hidden_size"])
    inter = int(cfg["intermediate_size"])
    n_layers = int(cfg["num_layers"])
    n_heads = int(cfg["num_heads"])
    n_kv = int(cfg["num_kv_heads"])
    hd = int(cfg["head_dim"])
    q_dim = n_heads * hd
    kv_dim = n_kv * hd

    if vocab_size % 16 != 0:
        raise ValueError(f"vocab_size must be multiple of 16, got {vocab_size}")
    if h % 32 != 0 or q_dim % 32 != 0 or inter % 32 != 0 or hd % 32 != 0:
        raise ValueError(f"Qwen3 dims must align to 32 (h={h}, q_dim={q_dim}, inter={inter}, hd={hd})")

    body_quant = QUANT_Q4_0_TILE
    if profile == "q4_0":
        lm_head_quant = QUANT_Q4_0_TILE
        q8_set: Set[int] = set()
        default_name = "biscuit-qwen3-474m-v2_1-q4_0"
    elif profile == "headq8":
        lm_head_quant = QUANT_Q8_0_ROW
        q8_set = set()
        default_name = "biscuit-qwen3-474m-v2_1-headq8"
    else:
        lm_head_quant = QUANT_Q8_0_ROW
        chosen = sensitive_layers_for_model(n_layers) if q8_layers is None else tuple(q8_layers)
        q8_set = {int(i) for i in chosen if 0 <= int(i) < n_layers}
        if n_layers > 64:
            raise ValueError(f"layer_q8_mask supports up to 64 layers, got {n_layers}")
        default_name = "biscuit-qwen3-474m-v2_1-mixed"

    layer_q8_mask = layer_q8_mask_from_indices(sorted(q8_set), n_layers)
    sp_ids = _resolve_qwen3_special_ids(tok_dict)
    vocab_offset = BSCT_V2_HEADER_SIZE
    vocab_bytes = len(vocab_table)
    weights_offset = align64(vocab_offset + vocab_bytes)

    def _plain_norm(arr: np.ndarray, expected_len: int) -> bytes:
        v = arr.reshape(-1).astype(np.float32, copy=False)
        if v.size != expected_len:
            raise ValueError(f"RMSNorm length {v.size} != {expected_len}")
        return _pad64_bytes(np.ascontiguousarray(v, dtype="<f4").tobytes())

    tensor_blobs: List[bytes] = []

    embed = _lookup_tensor(sd, "model.embed_tokens.weight", "embed_tokens.weight")
    if embed.shape != (vocab_size, h):
        raise ValueError(f"embed_tokens shape {embed.shape} != ({vocab_size}, {h})")
    tensor_blobs.append(_pad64_bytes(pack_matrix(embed, lm_head_quant)))

    for l in range(n_layers):
        lq = QUANT_Q8_0_ROW if l in q8_set else body_quant
        p = f"model.layers.{l}"
        lp = f"layers.{l}"
        tensor_blobs.append(_plain_norm(_lookup_tensor(sd, f"{p}.input_layernorm.weight", f"{lp}.input_layernorm"), h))
        tensor_blobs.append(_plain_norm(_lookup_tensor(sd, f"{p}.self_attn.q_norm.weight", f"{lp}.q_norm"), hd))
        tensor_blobs.append(_plain_norm(_lookup_tensor(sd, f"{p}.self_attn.k_norm.weight", f"{lp}.k_norm"), hd))

        if f"{lp}.qkv_proj" in sd:
            qkv = sd[f"{lp}.qkv_proj"]
        else:
            q = _lookup_tensor(sd, f"{p}.self_attn.q_proj.weight")
            k = _lookup_tensor(sd, f"{p}.self_attn.k_proj.weight")
            v = _lookup_tensor(sd, f"{p}.self_attn.v_proj.weight")
            qkv = np.concatenate([q, k, v], axis=0)
        if qkv.shape != (q_dim + 2 * kv_dim, h):
            raise ValueError(f"layer {l} qkv_proj shape {qkv.shape} != ({q_dim + 2 * kv_dim}, {h})")
        tensor_blobs.append(_pad64_bytes(pack_matrix(qkv, lq)))

        o = _lookup_tensor(sd, f"{p}.self_attn.o_proj.weight", f"{lp}.o_proj")
        if o.shape != (h, q_dim):
            raise ValueError(f"layer {l} o_proj shape {o.shape} != ({h}, {q_dim})")
        tensor_blobs.append(_pad64_bytes(pack_matrix(o, lq)))

        tensor_blobs.append(
            _plain_norm(_lookup_tensor(sd, f"{p}.post_attention_layernorm.weight", f"{lp}.post_attention_layernorm"), h)
        )

        if f"{lp}.gate_up_proj" in sd:
            gu = sd[f"{lp}.gate_up_proj"]
        else:
            gate = _lookup_tensor(sd, f"{p}.mlp.gate_proj.weight")
            up = _lookup_tensor(sd, f"{p}.mlp.up_proj.weight")
            gu = np.concatenate([gate, up], axis=0)
        if gu.shape != (2 * inter, h):
            raise ValueError(f"layer {l} gate_up_proj shape {gu.shape} != ({2 * inter}, {h})")
        tensor_blobs.append(_pad64_bytes(pack_matrix(gu, lq)))

        down = _lookup_tensor(sd, f"{p}.mlp.down_proj.weight", f"{lp}.down_proj")
        if down.shape != (h, inter):
            raise ValueError(f"layer {l} down_proj shape {down.shape} != ({h}, {inter})")
        tensor_blobs.append(_pad64_bytes(pack_matrix(down, lq)))

    final_norm = _lookup_tensor(sd, "model.norm.weight", "final_norm")
    tensor_blobs.append(_plain_norm(final_norm, h))

    weights_bytes = sum(len(b) for b in tensor_blobs)
    total_bytes = weights_offset + weights_bytes
    eff_name = (model_name or default_name).encode("ascii", errors="ignore")[:63]

    header_ba = bytearray(
        BSCT_V2_HEADER_STRUCT.pack(
            BSCT_MAGIC,
            BSCT_V2_VERSION,
            vocab_size,
            h,
            inter,
            n_layers,
            n_heads,
            n_kv,
            hd,
            int(cfg["sliding_window"]),
            int(cfg["sliding_window_pattern"]),
            int(cfg["max_seq_len"]),
            int(body_quant),
            int(lm_head_quant),
            int(act_quant_default),
            int(sp_ids["bos_id"]),
            int(sp_ids["eos_id"]),
            int(sp_ids["eot_id"]),
            int(sp_ids["sot_id"]),
            int(sp_ids["sfd_id"]),
            int(sp_ids["efd_id"]),
            int(sp_ids["sfc_id"]),
            int(sp_ids["efc_id"]),
            int(sp_ids["sfr_id"]),
            int(sp_ids["efr_id"]),
            int(sp_ids["escape_id"]),
            float(cfg["rope_local_theta"]),
            float(cfg["rope_global_theta"]),
            float(cfg["rms_norm_eps"]),
            float(cfg["query_pre_attn_scalar"]),
            vocab_offset,
            vocab_bytes,
            weights_offset,
            total_bytes,
            eff_name,
            ARCH_QWEN3,
            int(kv_quant),
            TOK_TYPE_GPT2_BYTE_BPE,
            int(sp_ids["im_start_id"]),
            int(sp_ids["im_end_id"]),
            int(sp_ids["think_start_id"]),
            int(sp_ids["think_end_id"]),
            int(sp_ids["tc_start_id"]),
            int(sp_ids["tc_end_id"]),
            int(sp_ids["tr_start_id"]),
            int(sp_ids["tr_end_id"]),
        )
    )
    if layer_q8_mask != 0:
        MIXED_EXT_STRUCT.pack_into(
            header_ba,
            MIXED_EXT_OFFSET,
            BSCT_TQF_PER_TENSOR_Q8,
            layer_q8_mask,
            layer_q8_mask,
            layer_q8_mask,
            layer_q8_mask,
        )
    assert len(header_ba) == BSCT_V2_HEADER_SIZE

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as fh:
        fh.write(header_ba)
        fh.write(vocab_table)
        pad_len = weights_offset - (vocab_offset + vocab_bytes)
        if pad_len > 0:
            fh.write(b"\x00" * pad_len)
        for blob in tensor_blobs:
            fh.write(blob)

    hdr = parse_bsct_v2_header(bytes(header_ba))
    ext = parse_per_tensor_q8_ext(bytes(header_ba))
    hdr.update(ext)
    hdr["profile"] = profile
    hdr["layer_q8_mask"] = layer_q8_mask
    hdr["q8_layers"] = sorted(q8_set)
    hdr["unmodified_c_engine_compatible"] = True
    return hdr


@dataclass
class BsctQwen3V21Model:
    header: Dict[str, Any]
    layer_q8_mask: int
    tokenizer: BsctQwen3Tokenizer
    embed_tokens: np.ndarray
    layers: List[BsctQwen3LayerWeights]
    final_norm: np.ndarray


def load_bsct_v2_1(path: Union[str, Path]) -> BsctQwen3V21Model:
    """Load and validate uniform BSCT v2 OR mixed-precision v2.1 Qwen3 file."""
    data = Path(path).read_bytes()
    hdr_bytes = data[:BSCT_V2_HEADER_SIZE]
    hdr = parse_bsct_v2_header(hdr_bytes)
    if hdr["arch_type"] != ARCH_QWEN3:
        raise ValueError(f"Expected arch_type={ARCH_QWEN3}, got {hdr['arch_type']}")
    if len(data) != hdr["total_bytes"]:
        raise ValueError(f"File size {len(data)} != header total_bytes {hdr['total_bytes']}")
    ext = parse_per_tensor_q8_ext(hdr_bytes)
    hdr.update(ext)
    use_pt_q8 = (ext["tensor_quant_flags"] & BSCT_TQF_PER_TENSOR_Q8) != 0
    mask = (
        ext["q8_qkv_mask"] | ext["q8_o_mask"] | ext["q8_gate_up_mask"] | ext["q8_down_mask"]
        if use_pt_q8
        else 0
    )
    hdr["layer_q8_mask"] = mask
    hdr["q8_layers"] = [i for i in range(hdr["num_layers"]) if (mask >> i) & 1]

    v_off, v_len, w_off = hdr["vocab_table_offset"], hdr["vocab_table_bytes"], hdr["weights_offset"]
    tokens, merges, _, _ = decode_vocab_table(data[v_off : v_off + v_len])
    if len(tokens) != hdr["vocab_size"]:
        raise ValueError(f"Token count {len(tokens)} != vocab_size {hdr['vocab_size']}")
    tokenizer = BsctQwen3Tokenizer(tokens, merges)

    off = w_off
    mv = memoryview(data)

    def _read_f32(length: int) -> np.ndarray:
        nonlocal off
        nbytes = length * 4
        arr = np.frombuffer(mv[off : off + nbytes], dtype="<f4").astype(np.float32, copy=True)
        off += align64(nbytes)
        return arr

    def _read_mat(n: int, k: int, qtype: int) -> np.ndarray:
        nonlocal off
        nbytes = matrix_byte_size(n, k, qtype)
        mat = unpack_matrix(mv[off : off + nbytes], n, k, qtype)
        off += align64(nbytes)
        return mat

    vs, h, inter = hdr["vocab_size"], hdr["hidden_size"], hdr["intermediate_size"]
    n_layers, n_heads, n_kv, hd = hdr["num_layers"], hdr["num_heads"], hdr["num_kv_heads"], hdr["head_dim"]
    q_dim, kv_dim = n_heads * hd, n_kv * hd

    embed = _read_mat(vs, h, hdr["lm_head_quant"])
    layers: List[BsctQwen3LayerWeights] = []
    for l in range(n_layers):
        bit = 1 << l
        qq = QUANT_Q8_0_ROW if (use_pt_q8 and (ext["q8_qkv_mask"] & bit)) else hdr["body_quant"]
        oq = QUANT_Q8_0_ROW if (use_pt_q8 and (ext["q8_o_mask"] & bit)) else hdr["body_quant"]
        gq = QUANT_Q8_0_ROW if (use_pt_q8 and (ext["q8_gate_up_mask"] & bit)) else hdr["body_quant"]
        dq = QUANT_Q8_0_ROW if (use_pt_q8 and (ext["q8_down_mask"] & bit)) else hdr["body_quant"]
        layers.append(
            BsctQwen3LayerWeights(
                input_layernorm=_read_f32(h),
                q_norm=_read_f32(hd),
                k_norm=_read_f32(hd),
                qkv_proj=_read_mat(q_dim + 2 * kv_dim, h, qq),
                o_proj=_read_mat(h, q_dim, oq),
                post_attention_layernorm=_read_f32(h),
                gate_up_proj=_read_mat(2 * inter, h, gq),
                down_proj=_read_mat(h, inter, dq),
            )
        )
    final_norm = _read_f32(h)
    if off != hdr["total_bytes"]:
        raise ValueError(f"Trailing bytes mismatch: read to {off}, total_bytes={hdr['total_bytes']}")
    return BsctQwen3V21Model(
        header=hdr,
        layer_q8_mask=mask,
        tokenizer=tokenizer,
        embed_tokens=embed,
        layers=layers,
        final_norm=final_norm,
    )


def bsct_v2_1_reference_forward(
    bsct_or_path: Union[str, Path, BsctQwen3V21Model],
    token_ids: Sequence[int],
    *,
    act_mode: str = "q5",
    kv_quant_mode: Optional[str] = None,
) -> np.ndarray:
    """Exact pure-NumPy Qwen3 forward pass for uniform OR mixed-precision BSCT v2.1."""
    model = load_bsct_v2_1(bsct_or_path) if isinstance(bsct_or_path, (str, Path)) else bsct_or_path
    hdr = model.header
    if kv_quant_mode is None:
        kv_quant_mode = "q8_0" if hdr["kv_quant"] == KV_QUANT_Q8_0 else "fp16"

    inter, n_layers = hdr["intermediate_size"], hdr["num_layers"]
    n_heads, n_kv, hd = hdr["num_heads"], hdr["num_kv_heads"], hdr["head_dim"]
    q_dim, kv_dim = n_heads * hd, n_kv * hd
    eps = float(hdr["rms_norm_eps"])
    attn_scale = 1.0 / math.sqrt(float(hdr["query_pre_attn_scalar"]))
    theta = float(hdr["rope_global_theta"])
    max_seq = hdr["max_seq_len"]
    mask = model.layer_q8_mask
    use_pt_q8 = (hdr.get("tensor_quant_flags", 0) & BSCT_TQF_PER_TENSOR_Q8) != 0
    q8_qkv_m = hdr.get("q8_qkv_mask", mask)
    q8_o_m = hdr.get("q8_o_mask", mask)
    q8_gu_m = hdr.get("q8_gate_up_mask", mask)
    q8_down_m = hdr.get("q8_down_mask", mask)

    def _gemv(mat: np.ndarray, x: np.ndarray, qtype: int) -> np.ndarray:
        if qtype == QUANT_Q8_0_ROW:
            xq = quant_dequant_act(x, qmax=127) if act_mode != "fp32" else x
        elif act_mode == "q5":
            xq = quant_dequant_act(x, qmax=31)
        elif act_mode == "q8":
            xq = quant_dequant_act(x, qmax=127)
        else:
            xq = x
        return mat @ xq

    def _store_kv(arr: np.ndarray) -> np.ndarray:
        if kv_quant_mode == "q8_0":
            return quant_dequant_kv_q8_0(arr)
        if kv_quant_mode == "fp16":
            return arr.astype(np.float16).astype(np.float32)
        return arr

    k_caches = [np.zeros((max_seq, n_kv, hd), dtype=np.float32) for _ in range(n_layers)]
    v_caches = [np.zeros((max_seq, n_kv, hd), dtype=np.float32) for _ in range(n_layers)]
    group_size = n_heads // n_kv

    for pos, tok in enumerate(token_ids):
        x = model.embed_tokens[int(tok)].astype(np.float32, copy=True)
        for l in range(n_layers):
            bit = 1 << l
            qq = QUANT_Q8_0_ROW if (use_pt_q8 and (q8_qkv_m & bit)) else hdr["body_quant"]
            oq = QUANT_Q8_0_ROW if (use_pt_q8 and (q8_o_m & bit)) else hdr["body_quant"]
            gq = QUANT_Q8_0_ROW if (use_pt_q8 and (q8_gu_m & bit)) else hdr["body_quant"]
            dq = QUANT_Q8_0_ROW if (use_pt_q8 and (q8_down_m & bit)) else hdr["body_quant"]
            lw = model.layers[l]
            h_in = _rms_norm(x, lw.input_layernorm, eps)
            qkv = _gemv(lw.qkv_proj, h_in, qq)
            q = _apply_rope_half_split(_rms_norm(qkv[:q_dim].reshape(n_heads, hd), lw.q_norm, eps), pos, theta)
            k = _apply_rope_half_split(_rms_norm(qkv[q_dim : q_dim + kv_dim].reshape(n_kv, hd), lw.k_norm, eps), pos, theta)
            v = qkv[q_dim + kv_dim :].reshape(n_kv, hd)
            k_caches[l][pos] = _store_kv(k)
            v_caches[l][pos] = _store_kv(v)
            k_slice = k_caches[l][: pos + 1]
            v_slice = v_caches[l][: pos + 1]
            attn_out = np.empty((n_heads, hd), dtype=np.float32)
            for head in range(n_heads):
                kvh = head // group_size
                scores = (k_slice[:, kvh, :] @ q[head]) * np.float32(attn_scale)
                scores = scores - np.max(scores)
                ex = np.exp(scores)
                attn_out[head] = (ex / np.sum(ex)) @ v_slice[:, kvh, :]
            x = x + _gemv(lw.o_proj, attn_out.reshape(q_dim), oq)
            h2 = _rms_norm(x, lw.post_attention_layernorm, eps)
            gu = _gemv(lw.gate_up_proj, h2, gq)
            x = x + _gemv(lw.down_proj, _silu(gu[:inter]) * gu[inter:], dq)

        if pos == len(token_ids) - 1:
            x_final = _rms_norm(x, model.final_norm, eps)
            return _gemv(model.embed_tokens, x_final, hdr["lm_head_quant"])
    raise ValueError("token_ids must be non-empty")


def build_tiny_qwen3_v2_1_fixture(
    output_path: Union[str, Path],
    *,
    profile: str = "mixed",
    num_layers: int = 4,
    seed: int = 2027,
) -> Tuple[Dict[str, Any], Dict[str, np.ndarray], Dict[str, Any]]:
    """Build tiny deterministic Qwen3 BSCT v2.1 fixture for zero-GPU unit tests."""
    vocab_size, hidden_size, intermediate_size = 320, 128, 256
    num_heads, num_kv_heads, head_dim = 4, 2, 32
    rng = np.random.default_rng(seed)
    tok_json = build_tiny_qwen3_tokenizer_json(vocab_size)
    q_dim, kv_dim = num_heads * head_dim, num_kv_heads * head_dim
    sd: Dict[str, np.ndarray] = {
        "model.embed_tokens.weight": (rng.standard_normal((vocab_size, hidden_size)) * 0.05).astype(np.float32),
        "model.norm.weight": (1.0 + rng.standard_normal((hidden_size,)) * 0.05).astype(np.float32),
    }
    for l in range(num_layers):
        p = f"model.layers.{l}"
        sd[f"{p}.input_layernorm.weight"] = (1.0 + rng.standard_normal((hidden_size,)) * 0.05).astype(np.float32)
        sd[f"{p}.self_attn.q_norm.weight"] = (1.0 + rng.standard_normal((head_dim,)) * 0.05).astype(np.float32)
        sd[f"{p}.self_attn.k_norm.weight"] = (1.0 + rng.standard_normal((head_dim,)) * 0.05).astype(np.float32)
        sd[f"{p}.self_attn.q_proj.weight"] = (rng.standard_normal((q_dim, hidden_size)) * 0.04).astype(np.float32)
        sd[f"{p}.self_attn.k_proj.weight"] = (rng.standard_normal((kv_dim, hidden_size)) * 0.04).astype(np.float32)
        sd[f"{p}.self_attn.v_proj.weight"] = (rng.standard_normal((kv_dim, hidden_size)) * 0.04).astype(np.float32)
        sd[f"{p}.self_attn.o_proj.weight"] = (rng.standard_normal((hidden_size, q_dim)) * 0.04).astype(np.float32)
        sd[f"{p}.post_attention_layernorm.weight"] = (1.0 + rng.standard_normal((hidden_size,)) * 0.05).astype(np.float32)
        sd[f"{p}.mlp.gate_proj.weight"] = (rng.standard_normal((intermediate_size, hidden_size)) * 0.04).astype(np.float32)
        sd[f"{p}.mlp.up_proj.weight"] = (rng.standard_normal((intermediate_size, hidden_size)) * 0.04).astype(np.float32)
        sd[f"{p}.mlp.down_proj.weight"] = (rng.standard_normal((hidden_size, intermediate_size)) * 0.04).astype(np.float32)

    q8_layers = (0, num_layers - 1) if profile == "mixed" else ()
    hdr = export_bsct_v2_1(
        sd,
        tok_json,
        output_path,
        profile=profile,
        q8_layers=q8_layers,
        max_seq_len=64,
        config_overrides={
            "vocab_size": vocab_size,
            "hidden_size": hidden_size,
            "intermediate_size": intermediate_size,
            "num_layers": num_layers,
            "num_heads": num_heads,
            "num_kv_heads": num_kv_heads,
            "head_dim": head_dim,
            "sliding_window": 0,
            "rope_global_theta": 1000000.0,
        },
    )
    return hdr, sd, tok_json
