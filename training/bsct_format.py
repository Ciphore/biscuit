"""BSCT v1 binary model writer, reader, embedded BPE tokenizer, and reference forward pass.

Implements ``training/BSCT_SPEC.md`` byte-for-byte with vectorized NumPy packers for:
- ``QUANT_Q4_0_TILE`` (1): 16x32 bit-serial T-MAC tiles (288 bytes/tile)
- ``QUANT_I2_TILE``   (2): 16x128 ternary bit-serial T-MAC tiles (544 bytes/tile)
- ``QUANT_Q8_0_ROW``  (3): row-major 32-element Q8_0 blocks (34 bytes/block)

Also implements Section 2 (embedded BPE vocab + integer-ID merges table),
the pure-Python ``BsctBpeTokenizer`` reference implementation, and a NumPy
reference Gemma-3 forward pass supporting ``fp32``, ``q8``, and ``q5`` activations.
"""

from __future__ import annotations

import heapq
import json
import math
import re
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

# ---------------------------------------------------------------------------
# BSCT v1 Format Constants (exact match to training/BSCT_SPEC.md)
# ---------------------------------------------------------------------------

BSCT_MAGIC = b"BSCT"
BSCT_VERSION = 1
HEADER_SIZE = 512
HEADER_STRUCT = struct.Struct("<4s14I11I4f4Q64s296x")
VOCAB_HEADER_STRUCT = struct.Struct("<4I")
MERGE_STRUCT = struct.Struct("<3I")

assert HEADER_STRUCT.size == HEADER_SIZE, f"Header struct size {HEADER_STRUCT.size} != {HEADER_SIZE}"

QUANT_Q4_0_TILE = 1
QUANT_I2_TILE = 2
QUANT_Q8_0_ROW = 3

ACT_Q8_0 = 0
ACT_Q5_S8 = 1

Q4_0_TILE_BYTES = 288
I2_TILE_BYTES = 544
Q8_0_BLOCK_BYTES = 34

DEFAULT_BYTE_FALLBACK_START = 238
DEFAULT_BYTE_FALLBACK_COUNT = 256

TOKEN_FLAG_ATOMIC = 1

ATOMIC_CONTROL_IDS: frozenset[int] = frozenset(
    {0, 1, 2, 3, 46, 47, 48, 49, 50, 51, 52, 105, 106}
)

# Default Gemma-3 / FunctionGemma-270M-IT architectural defaults
DEFAULT_CONFIG: Dict[str, Any] = {
    "hidden_size": 640,
    "intermediate_size": 2048,
    "num_layers": 18,
    "num_heads": 4,
    "num_kv_heads": 1,
    "head_dim": 256,
    "sliding_window": 512,
    "sliding_window_pattern": 6,
    "max_seq_len": 1024,
    "bos_id": 2,
    "eos_id": 1,
    "eot_id": 106,
    "sot_id": 105,
    "sfd_id": 46,
    "efd_id": 47,
    "sfc_id": 48,
    "efc_id": 49,
    "sfr_id": 50,
    "efr_id": 51,
    "escape_id": 52,
    "rope_local_theta": 10000.0,
    "rope_global_theta": 1000000.0,
    "rms_norm_eps": 1e-6,
    "query_pre_attn_scalar": 256.0,
}


def align64(x: int) -> int:
    """Round ``x`` up to the next 64-byte boundary."""
    return (x + 63) & ~63


def _round_half_away(x: np.ndarray) -> np.ndarray:
    """Round half away from zero — matches C ``roundf()`` exactly."""
    return np.copysign(np.floor(np.abs(x) + 0.5), x)


def _pad64_bytes(data: bytes) -> bytes:
    rem = len(data) & 63
    return data if rem == 0 else data + b"\x00" * (64 - rem)


# ---------------------------------------------------------------------------
# Vectorized Quantization Packers & Unpackers (bit-exact with BSCT_SPEC.md)
# ---------------------------------------------------------------------------

def pack_q4_0_tile(weight: np.ndarray) -> bytes:
    """Pack FP32/FP16 matrix ``(N, K)`` into ``QUANT_Q4_0_TILE`` (16x32, 288 B/tile)."""
    w = np.ascontiguousarray(weight, dtype=np.float32)
    if w.ndim != 2:
        raise ValueError(f"Expected 2D weight matrix, got shape {w.shape}")
    n, k = w.shape
    if n % 16 != 0 or k % 32 != 0:
        raise ValueError(f"QUANT_Q4_0_TILE requires N%16==0 and K%32==0, got ({n}, {k})")

    nt = n // 16
    nb = k // 32
    wb = w.reshape(n, nb, 32)
    amax = np.max(np.abs(wb), axis=2)
    d_fp16 = np.where(amax > 0.0, amax / 7.0, 0.0).astype(np.float16)
    d_f32 = d_fp16.astype(np.float32)
    safe_d = np.where(d_f32 > 0.0, d_f32, 1.0)[..., None]
    q_signed = np.where(d_f32[..., None] > 0.0, np.clip(_round_half_away(wb / safe_d), -8.0, 7.0), 0.0)
    q = (q_signed + 8.0).astype(np.uint8)  # [0..15]

    # Scales: (nt, nb, 16) float16 little-endian -> (nt, nb, 32) uint8
    dw = d_fp16.reshape(nt, 16, nb).transpose(0, 2, 1).astype("<f2", copy=False)
    dw_bytes = np.ascontiguousarray(dw).view(np.uint8).reshape(nt, nb, 32)

    # Bit-planes: bp[g][p][j] = (hi_nib << 4) | lo_nib
    # Reshape q: (nt, 16, nb, 8, 4) -> (nt, nb, 8, 16, 4) [rt, b, g, r_local, c]
    q_t = q.reshape(nt, 16, nb, 8, 4).transpose(0, 2, 3, 1, 4)
    r_lo = q_t[:, :, :, :8, :]   # (nt, nb, 8, 8, 4)
    r_hi = q_t[:, :, :, 8:, :]   # (nt, nb, 8, 8, 4)

    bp = np.empty((nt, nb, 8, 4, 8), dtype=np.uint8)
    bit_weights = np.array([1, 2, 4, 8], dtype=np.uint8)
    for p in range(4):
        lo_nib = np.sum(((r_lo >> p) & 1) * bit_weights, axis=-1, dtype=np.uint8)
        hi_nib = np.sum(((r_hi >> p) & 1) * bit_weights, axis=-1, dtype=np.uint8)
        bp[:, :, :, p, :] = (hi_nib << 4) | lo_nib

    tiles = np.empty((nt, nb, Q4_0_TILE_BYTES), dtype=np.uint8)
    tiles[:, :, :32] = dw_bytes
    tiles[:, :, 32:] = bp.reshape(nt, nb, 256)
    return tiles.tobytes()


def unpack_q4_0_tile(buf: Union[bytes, memoryview, np.ndarray], n: int, k: int) -> np.ndarray:
    """Dequantize ``QUANT_Q4_0_TILE`` buffer back to float32 matrix ``(N, K)``."""
    if n % 16 != 0 or k % 32 != 0:
        raise ValueError(f"QUANT_Q4_0_TILE requires N%16==0 and K%32==0, got ({n}, {k})")
    nt = n // 16
    nb = k // 32
    expected = nt * nb * Q4_0_TILE_BYTES
    raw = np.frombuffer(buf, dtype=np.uint8)
    if raw.size != expected:
        raise ValueError(f"Expected {expected} bytes for Q4_0_TILE ({n},{k}), got {raw.size}")

    tiles = raw.reshape(nt, nb, Q4_0_TILE_BYTES)
    dw = np.ascontiguousarray(tiles[:, :, :32]).view("<f2").reshape(nt, nb, 16).astype(np.float32)
    bp = tiles[:, :, 32:].reshape(nt, nb, 8, 4, 8)  # [rt, b, g, p, j]

    q_lo = np.zeros((nt, nb, 8, 8, 4), dtype=np.uint8)
    q_hi = np.zeros((nt, nb, 8, 8, 4), dtype=np.uint8)
    for p in range(4):
        byte_p = bp[:, :, :, p, :]  # (nt, nb, 8, 8)
        lo_nib = byte_p & 0x0F
        hi_nib = (byte_p >> 4) & 0x0F
        for c in range(4):
            q_lo[:, :, :, :, c] |= ((lo_nib >> c) & 1) << p
            q_hi[:, :, :, :, c] |= ((hi_nib >> c) & 1) << p

    q_full = np.concatenate([q_lo, q_hi], axis=3)  # (nt, nb, 8, 16, 4)
    # Transpose back to (nt, 16, nb, 8, 4) -> (n, nb, 32)
    q_mat = q_full.transpose(0, 3, 1, 2, 4).reshape(n, nb, 32).astype(np.float32) - 8.0
    d_mat = dw.transpose(0, 2, 1).reshape(n, nb, 1)
    return (q_mat * d_mat).reshape(n, k)


def pack_i2_tile(weight: np.ndarray) -> bytes:
    """Pack FP32/FP16 matrix ``(N, K)`` into ``QUANT_I2_TILE`` (16x128 ternary, 544 B/tile)."""
    w = np.ascontiguousarray(weight, dtype=np.float32)
    if w.ndim != 2:
        raise ValueError(f"Expected 2D weight matrix, got shape {w.shape}")
    n, k = w.shape
    if n % 16 != 0 or k % 128 != 0:
        raise ValueError(f"QUANT_I2_TILE requires N%16==0 and K%128==0, got ({n}, {k})")

    nt = n // 16
    nb128 = k // 128
    wb = w.reshape(n, nb128, 128)
    d_raw = np.mean(np.abs(wb), axis=2)
    d_fp16 = np.where(d_raw >= 1e-8, d_raw, 0.0).astype(np.float16)
    d_f32 = d_fp16.astype(np.float32)
    safe_d = np.where(d_f32 > 0.0, d_f32, 1.0)[..., None]
    t = np.where(d_f32[..., None] > 0.0, np.clip(_round_half_away(wb / safe_d), -1.0, 1.0), 0.0).astype(np.int8)

    dw = d_fp16.reshape(nt, 16, nb128).transpose(0, 2, 1).astype("<f2", copy=False)
    dw_bytes = np.ascontiguousarray(dw).view(np.uint8).reshape(nt, nb128, 32)

    # Reshape t: (nt, 16, nb128, 4, 8, 4) -> (nt, nb128, 4, 8, 16, 4)
    t_t = t.reshape(nt, 16, nb128, 4, 8, 4).transpose(0, 2, 3, 4, 1, 5)
    t_lo = t_t[:, :, :, :, :8, :]
    t_hi = t_t[:, :, :, :, 8:, :]

    bit_weights = np.array([1, 2, 4, 8], dtype=np.uint8)
    pos_lo = np.sum((t_lo == 1).astype(np.uint8) * bit_weights, axis=-1, dtype=np.uint8)
    pos_hi = np.sum((t_hi == 1).astype(np.uint8) * bit_weights, axis=-1, dtype=np.uint8)
    neg_lo = np.sum((t_lo == -1).astype(np.uint8) * bit_weights, axis=-1, dtype=np.uint8)
    neg_hi = np.sum((t_hi == -1).astype(np.uint8) * bit_weights, axis=-1, dtype=np.uint8)

    pi = (pos_hi << 4) | pos_lo  # (nt, nb128, 4, 8, 8)
    ni = (neg_hi << 4) | neg_lo  # (nt, nb128, 4, 8, 8)
    planes = np.stack([pi, ni], axis=4)  # (nt, nb128, 4, 8, 2, 8)

    tiles = np.empty((nt, nb128, I2_TILE_BYTES), dtype=np.uint8)
    tiles[:, :, :32] = dw_bytes
    tiles[:, :, 32:] = planes.reshape(nt, nb128, 512)
    return tiles.tobytes()


def unpack_i2_tile(buf: Union[bytes, memoryview, np.ndarray], n: int, k: int) -> np.ndarray:
    """Dequantize ``QUANT_I2_TILE`` buffer back to float32 matrix ``(N, K)``."""
    if n % 16 != 0 or k % 128 != 0:
        raise ValueError(f"QUANT_I2_TILE requires N%16==0 and K%128==0, got ({n}, {k})")
    nt = n // 16
    nb128 = k // 128
    expected = nt * nb128 * I2_TILE_BYTES
    raw = np.frombuffer(buf, dtype=np.uint8)
    if raw.size != expected:
        raise ValueError(f"Expected {expected} bytes for I2_TILE ({n},{k}), got {raw.size}")

    tiles = raw.reshape(nt, nb128, I2_TILE_BYTES)
    dw = np.ascontiguousarray(tiles[:, :, :32]).view("<f2").reshape(nt, nb128, 16).astype(np.float32)
    planes = tiles[:, :, 32:].reshape(nt, nb128, 4, 8, 2, 8)
    pi = planes[:, :, :, :, 0, :]
    ni = planes[:, :, :, :, 1, :]

    t_lo = np.zeros((nt, nb128, 4, 8, 8, 4), dtype=np.int8)
    t_hi = np.zeros((nt, nb128, 4, 8, 8, 4), dtype=np.int8)
    for c in range(4):
        p_lo = ((pi & 0x0F) >> c) & 1
        p_hi = ((pi >> 4) >> c) & 1
        n_lo = ((ni & 0x0F) >> c) & 1
        n_hi = ((ni >> 4) >> c) & 1
        t_lo[:, :, :, :, :, c] = p_lo.astype(np.int8) - n_lo.astype(np.int8)
        t_hi[:, :, :, :, :, c] = p_hi.astype(np.int8) - n_hi.astype(np.int8)

    t_full = np.concatenate([t_lo, t_hi], axis=4)  # (nt, nb128, 4, 8, 16, 4)
    t_mat = t_full.transpose(0, 4, 1, 2, 3, 5).reshape(n, nb128, 128).astype(np.float32)
    d_mat = dw.transpose(0, 2, 1).reshape(n, nb128, 1)
    return (t_mat * d_mat).reshape(n, k)


def pack_q8_0_row(weight: np.ndarray) -> bytes:
    """Pack FP32/FP16 matrix ``(N, K)`` into ``QUANT_Q8_0_ROW`` (34 B per 32-elem block)."""
    w = np.ascontiguousarray(weight, dtype=np.float32)
    if w.ndim != 2:
        raise ValueError(f"Expected 2D weight matrix, got shape {w.shape}")
    n, k = w.shape
    if k % 32 != 0:
        raise ValueError(f"QUANT_Q8_0_ROW requires K%32==0, got ({n}, {k})")

    nb = k // 32
    wb = w.reshape(n * nb, 32)
    amax = np.max(np.abs(wb), axis=1)
    d_fp16 = np.where(amax > 0.0, amax / 127.0, 0.0).astype("<f2")
    d_f32 = d_fp16.astype(np.float32)
    safe_d = np.where(d_f32 > 0.0, d_f32, 1.0)[:, None]
    qs = np.where(d_f32[:, None] > 0.0, np.clip(_round_half_away(wb / safe_d), -127.0, 127.0), 0.0).astype(np.int8)

    out = np.empty((n * nb, Q8_0_BLOCK_BYTES), dtype=np.uint8)
    out[:, :2] = np.ascontiguousarray(d_fp16).view(np.uint8).reshape(n * nb, 2)
    out[:, 2:] = qs.view(np.uint8)
    return out.tobytes()


def unpack_q8_0_row(buf: Union[bytes, memoryview, np.ndarray], n: int, k: int) -> np.ndarray:
    """Dequantize ``QUANT_Q8_0_ROW`` buffer back to float32 matrix ``(N, K)``."""
    if k % 32 != 0:
        raise ValueError(f"QUANT_Q8_0_ROW requires K%32==0, got ({n}, {k})")
    nb = k // 32
    expected = n * nb * Q8_0_BLOCK_BYTES
    raw = np.frombuffer(buf, dtype=np.uint8)
    if raw.size != expected:
        raise ValueError(f"Expected {expected} bytes for Q8_0_ROW ({n},{k}), got {raw.size}")

    blocks = raw.reshape(n * nb, Q8_0_BLOCK_BYTES)
    d = np.ascontiguousarray(blocks[:, :2]).view("<f2").reshape(n * nb, 1).astype(np.float32)
    qs = blocks[:, 2:].view(np.int8).astype(np.float32)
    return (qs * d).reshape(n, k)


def pack_matrix(weight: np.ndarray, quant_type: int) -> bytes:
    if quant_type == QUANT_Q4_0_TILE:
        return pack_q4_0_tile(weight)
    if quant_type == QUANT_I2_TILE:
        return pack_i2_tile(weight)
    if quant_type == QUANT_Q8_0_ROW:
        return pack_q8_0_row(weight)
    raise ValueError(f"Unsupported quant_type: {quant_type}")


def unpack_matrix(buf: Union[bytes, memoryview, np.ndarray], n: int, k: int, quant_type: int) -> np.ndarray:
    if quant_type == QUANT_Q4_0_TILE:
        return unpack_q4_0_tile(buf, n, k)
    if quant_type == QUANT_I2_TILE:
        return unpack_i2_tile(buf, n, k)
    if quant_type == QUANT_Q8_0_ROW:
        return unpack_q8_0_row(buf, n, k)
    raise ValueError(f"Unsupported quant_type: {quant_type}")


def matrix_byte_size(n: int, k: int, quant_type: int) -> int:
    if quant_type == QUANT_Q4_0_TILE:
        return (n // 16) * (k // 32) * Q4_0_TILE_BYTES
    if quant_type == QUANT_I2_TILE:
        return (n // 16) * (k // 128) * I2_TILE_BYTES
    if quant_type == QUANT_Q8_0_ROW:
        return n * (k // 32) * Q8_0_BLOCK_BYTES
    raise ValueError(f"Unsupported quant_type: {quant_type}")


def quant_dequant_act(x: np.ndarray, qmax: int = 31) -> np.ndarray:
    """Group-32 symmetric activation fake-quantization matching C engine (fp16 scale).

    Use ``qmax=31`` for ``Q5_S8`` (1-LUT T-MAC) and ``qmax=127`` for ``Q8_0``.
    """
    arr = np.asarray(x, dtype=np.float32)
    orig_shape = arr.shape
    k = orig_shape[-1]
    if k % 32 != 0:
        raise ValueError(f"Activation last dim must be divisible by 32, got {k}")
    xb = arr.reshape(-1, 32)
    amax = np.max(np.abs(xb), axis=1)
    d_fp16 = np.where(amax > 0.0, amax / float(qmax), 0.0).astype(np.float16)
    d = d_fp16.astype(np.float32)[:, None]
    safe_d = np.where(d > 0.0, d, 1.0)
    q = np.where(d > 0.0, np.clip(_round_half_away(xb / safe_d), -float(qmax), float(qmax)), 0.0)
    return (q * d).reshape(orig_shape)


# ---------------------------------------------------------------------------
# Section 2: Embedded BPE Tokenizer Table & Pure-Python Reference Tokenizer
# ---------------------------------------------------------------------------

def _normalize_merge_pair(pair: Union[str, Sequence[str]]) -> Tuple[str, str]:
    if isinstance(pair, str):
        parts = pair.split(" ")
        if len(parts) != 2:
            raise ValueError(f"Invalid space-separated merge string: {pair!r}")
        return parts[0], parts[1]
    if len(pair) != 2:
        raise ValueError(f"Expected 2-element merge pair, got {pair!r}")
    return str(pair[0]), str(pair[1])


def encode_vocab_table(
    tokenizer_json: Mapping[str, Any],
    *,
    byte_fallback_start: int = DEFAULT_BYTE_FALLBACK_START,
    atomic_ids: Optional[frozenset[int]] = None,
) -> bytes:
    """Serialize Section 2 (embedded BPE vocab + integer-ID merges) from ``tokenizer.json``."""
    model = tokenizer_json["model"]
    vocab: Mapping[str, int] = model["vocab"]
    merges_raw: Sequence[Any] = model.get("merges") or []
    num_tokens = len(vocab)

    id_to_piece: List[Optional[str]] = [None] * num_tokens
    for piece, tid in vocab.items():
        if not (0 <= tid < num_tokens):
            raise ValueError(f"Token ID {tid} out of range [0, {num_tokens})")
        id_to_piece[tid] = piece
    if any(p is None for p in id_to_piece):
        raise ValueError("Vocab IDs must be contiguous 0..num_tokens-1")

    atomic = ATOMIC_CONTROL_IDS if atomic_ids is None else atomic_ids
    # Filter & convert merges to integer IDs preserving original priority rank order
    merge_records: List[Tuple[int, int, int]] = []
    for entry in merges_raw:
        left_s, right_s = _normalize_merge_pair(entry)
        left_id = vocab.get(left_s)
        right_id = vocab.get(right_s)
        merged_id = vocab.get(left_s + right_s)
        if left_id is None or right_id is None or merged_id is None:
            continue
        if left_id in atomic or right_id in atomic:
            continue
        merge_records.append((left_id, right_id, merged_id))

    chunks: List[bytes] = [
        VOCAB_HEADER_STRUCT.pack(num_tokens, len(merge_records), byte_fallback_start, 0)
    ]
    for tid, piece in enumerate(id_to_piece):
        assert piece is not None
        raw = piece.encode("utf-8")
        if len(raw) > 65535:
            raise ValueError(f"Token {tid} exceeds uint16 UTF-8 byte length: {len(raw)}")
        flags = TOKEN_FLAG_ATOMIC if tid in atomic else 0
        chunks.append(struct.pack("<HB", len(raw), flags))
        chunks.append(raw)

    for left_id, right_id, merged_id in merge_records:
        chunks.append(MERGE_STRUCT.pack(left_id, right_id, merged_id))

    return b"".join(chunks)


def decode_vocab_table(
    buf: Union[bytes, memoryview],
) -> Tuple[List[Tuple[bytes, int]], List[Tuple[int, int, int]], int, int]:
    """Parse Section 2 bytes into ``(tokens, merges, byte_fallback_start, flags)``."""
    mv = memoryview(buf)
    if len(mv) < VOCAB_HEADER_STRUCT.size:
        raise ValueError("Truncated vocab table header")
    num_tokens, num_merges, byte_fallback_start, flags = VOCAB_HEADER_STRUCT.unpack_from(mv, 0)
    off = VOCAB_HEADER_STRUCT.size
    tokens: List[Tuple[bytes, int]] = []
    for tid in range(num_tokens):
        if off + 3 > len(mv):
            raise ValueError(f"Truncated token record header at tid={tid}")
        tlen, tflags = struct.unpack_from("<HB", mv, off)
        off += 3
        if off + tlen > len(mv):
            raise ValueError(f"Truncated token bytes at tid={tid}")
        tokens.append((bytes(mv[off : off + tlen]), tflags))
        off += tlen

    merges_bytes = num_merges * MERGE_STRUCT.size
    if off + merges_bytes > len(mv):
        raise ValueError("Truncated merges table")
    merges = [
        MERGE_STRUCT.unpack_from(mv, off + i * MERGE_STRUCT.size)
        for i in range(num_merges)
    ]
    return tokens, merges, byte_fallback_start, flags


class BsctBpeTokenizer:
    """Pure-Python reference BPE tokenizer implementing ``BSCT_SPEC.md`` §2 exactly."""

    def __init__(
        self,
        tokens: Sequence[Tuple[bytes, int]],
        merges: Sequence[Tuple[int, int, int]],
        *,
        byte_fallback_start: int = DEFAULT_BYTE_FALLBACK_START,
    ) -> None:
        self.tokens: List[Tuple[bytes, int]] = list(tokens)
        self.merges: List[Tuple[int, int, int]] = list(merges)
        self.byte_fallback_start = int(byte_fallback_start)
        self.vocab_size = len(self.tokens)

        self._piece_strs: List[str] = [raw.decode("utf-8", errors="replace") for raw, _ in self.tokens]
        self._atomic_ids: List[int] = [tid for tid, (_, fl) in enumerate(self.tokens) if fl & TOKEN_FLAG_ATOMIC]
        self._atomic_map: Dict[str, int] = {self._piece_strs[tid]: tid for tid in self._atomic_ids}
        self._atomic_set: frozenset[int] = frozenset(self._atomic_ids)

        # Build regex matching atomic control tokens (longest-first to avoid prefix collisions)
        if self._atomic_map:
            ordered = sorted(self._atomic_map.keys(), key=len, reverse=True)
            self._atomic_re: Optional[re.Pattern[str]] = re.compile(
                "(" + "|".join(re.escape(s) for s in ordered) + ")"
            )
        else:
            self._atomic_re = None

        # Non-atomic single-codepoint lookup map (excludes atomic tokens and byte-fallback range)
        bf_end = self.byte_fallback_start + DEFAULT_BYTE_FALLBACK_COUNT
        self._char_to_id: Dict[str, int] = {}
        self._token_to_id: Dict[str, int] = {}
        for tid, (raw, fl) in enumerate(self.tokens):
            if fl & TOKEN_FLAG_ATOMIC:
                continue
            s = self._piece_strs[tid]
            self._token_to_id[s] = tid
            if len(s) == 1 and not (self.byte_fallback_start <= tid < bf_end):
                self._char_to_id[s] = tid

        # Build (left_id, right_id) -> (rank, merged_id), keeping lowest rank on duplicate pairs
        self._merge_map: Dict[Tuple[int, int], Tuple[int, int]] = {}
        for rank, (lid, rid, mid) in enumerate(self.merges):
            key = (lid, rid)
            if key not in self._merge_map:
                self._merge_map[key] = (rank, mid)

    @classmethod
    def from_tokenizer_json(
        cls,
        src: Union[str, Path, Mapping[str, Any]],
        *,
        byte_fallback_start: int = DEFAULT_BYTE_FALLBACK_START,
        atomic_ids: Optional[frozenset[int]] = None,
    ) -> "BsctBpeTokenizer":
        data = json.loads(Path(src).read_text(encoding="utf-8")) if isinstance(src, (str, Path)) else src
        blob = encode_vocab_table(data, byte_fallback_start=byte_fallback_start, atomic_ids=atomic_ids)
        tokens, merges, bf_start, _ = decode_vocab_table(blob)
        return cls(tokens, merges, byte_fallback_start=bf_start)

    @classmethod
    def from_bsct(cls, path: Union[str, Path]) -> "BsctBpeTokenizer":
        p = Path(path)
        with p.open("rb") as fh:
            hdr_bytes = fh.read(HEADER_SIZE)
            hdr = parse_bsct_header(hdr_bytes)
            fh.seek(hdr["vocab_table_offset"])
            vbuf = fh.read(hdr["vocab_table_bytes"])
        tokens, merges, bf_start, _ = decode_vocab_table(vbuf)
        return cls(tokens, merges, byte_fallback_start=bf_start)

    def piece_bytes(self, tid: int) -> bytes:
        return self.tokens[tid][0]

    def piece_str(self, tid: int) -> str:
        return self._piece_strs[tid]

    def is_atomic(self, tid: int) -> bool:
        return tid in self._atomic_set

    def _bpe_encode_segment(self, text: str) -> List[int]:
        if not text:
            return []
        norm = text.replace(" ", "▁")
        ids: List[int] = []
        bf_start = self.byte_fallback_start
        char_map = self._char_to_id
        for ch in norm:
            tid = char_map.get(ch)
            if tid is not None:
                ids.append(tid)
            else:
                for b in ch.encode("utf-8"):
                    ids.append(bf_start + b)

        n = len(ids)
        if n <= 1 or not self._merge_map:
            return ids

        # Doubly-linked list + min-heap for O(n log n) exact lowest-rank BPE merging
        prev_idx = list(range(-1, n - 1))
        next_idx = list(range(1, n)) + [-1]
        alive = [True] * n
        version = [0] * n
        heap: List[Tuple[int, int, int, int, int]] = []  # (rank, left_pos, ver_l, ver_r, merged_id)
        merge_map = self._merge_map

        for i in range(n - 1):
            m = merge_map.get((ids[i], ids[i + 1]))
            if m is not None:
                rank, mid = m
                heapq.heappush(heap, (rank, i, 0, 0, mid))

        while heap:
            rank, li, vl, vr, mid = heapq.heappop(heap)
            if not alive[li] or version[li] != vl:
                continue
            ri = next_idx[li]
            if ri == -1 or not alive[ri] or version[ri] != vr:
                continue
            # Apply merge
            ids[li] = mid
            version[li] += 1
            alive[ri] = False
            version[ri] += 1
            rri = next_idx[ri]
            next_idx[li] = rri
            if rri != -1:
                prev_idx[rri] = li

            # Push newly formed neighbor pairs
            pli = prev_idx[li]
            if pli != -1 and alive[pli]:
                m_left = merge_map.get((ids[pli], ids[li]))
                if m_left is not None:
                    heapq.heappush(heap, (m_left[0], pli, version[pli], version[li], m_left[1]))
            if rri != -1 and alive[rri]:
                m_right = merge_map.get((ids[li], ids[rri]))
                if m_right is not None:
                    heapq.heappush(heap, (m_right[0], li, version[li], version[rri], m_right[1]))

        out: List[int] = []
        cur = 0
        while cur != -1:
            if alive[cur]:
                out.append(ids[cur])
            cur = next_idx[cur]
        return out

    def encode(self, text: str, add_bos: bool = False) -> List[int]:
        """Encode ``text`` into exact BSCT BPE token IDs."""
        out: List[int] = []
        if add_bos:
            bos_id = self._atomic_map.get("<bos>")
            if bos_id is not None:
                out.append(bos_id)
        if not text:
            return out
        if self._atomic_re is None:
            out.extend(self._bpe_encode_segment(text))
            return out
        pos = 0
        for m in self._atomic_re.finditer(text):
            if m.start() > pos:
                out.extend(self._bpe_encode_segment(text[pos : m.start()]))
            out.append(self._atomic_map[m.group(0)])
            pos = m.end()
        if pos < len(text):
            out.extend(self._bpe_encode_segment(text[pos:]))
        return out

    def decode(self, token_ids: Sequence[int], skip_special: bool = True) -> str:
        """Decode BSCT token IDs back to UTF-8 text per ``BSCT_SPEC.md`` §2."""
        buf = bytearray()
        bf_start = self.byte_fallback_start
        bf_end = bf_start + DEFAULT_BYTE_FALLBACK_COUNT
        sp_utf8 = "▁".encode("utf-8")
        for tid in token_ids:
            if not (0 <= tid < self.vocab_size):
                raise ValueError(f"Token ID {tid} out of range [0, {self.vocab_size})")
            raw, fl = self.tokens[tid]
            if fl & TOKEN_FLAG_ATOMIC:
                if not skip_special:
                    buf.extend(raw)
                continue
            if bf_start <= tid < bf_end:
                buf.append(tid - bf_start)
                continue
            if sp_utf8 in raw:
                buf.extend(raw.replace(sp_utf8, b" "))
            else:
                buf.extend(raw)
        return buf.decode("utf-8", errors="replace")


# ---------------------------------------------------------------------------
# Header parsing & BSCT v1 Export / Load
# ---------------------------------------------------------------------------

def parse_bsct_header(hdr_bytes: bytes) -> Dict[str, Any]:
    if len(hdr_bytes) < HEADER_SIZE:
        raise ValueError(f"Header too short: {len(hdr_bytes)} < {HEADER_SIZE}")
    vals = HEADER_STRUCT.unpack_from(hdr_bytes, 0)
    magic = vals[0]
    if magic != BSCT_MAGIC:
        raise ValueError(f"Invalid BSCT magic: {magic!r}")
    version = vals[1]
    if version != BSCT_VERSION:
        raise ValueError(f"Unsupported BSCT version: {version}")
    keys = (
        "magic",
        "version",
        "vocab_size",
        "hidden_size",
        "intermediate_size",
        "num_layers",
        "num_heads",
        "num_kv_heads",
        "head_dim",
        "sliding_window",
        "sliding_window_pattern",
        "max_seq_len",
        "body_quant",
        "lm_head_quant",
        "act_quant_default",
        "bos_id",
        "eos_id",
        "eot_id",
        "sot_id",
        "sfd_id",
        "efd_id",
        "sfc_id",
        "efc_id",
        "sfr_id",
        "efr_id",
        "escape_id",
        "rope_local_theta",
        "rope_global_theta",
        "rms_norm_eps",
        "query_pre_attn_scalar",
        "vocab_table_offset",
        "vocab_table_bytes",
        "weights_offset",
        "total_bytes",
        "model_name",
    )
    out = dict(zip(keys, vals))
    out["model_name"] = out["model_name"].split(b"\x00", 1)[0].decode("ascii", errors="replace")
    return out


def _as_np_f32(tensor: Any) -> np.ndarray:
    if isinstance(tensor, np.ndarray):
        return np.ascontiguousarray(tensor, dtype=np.float32)
    # PyTorch tensor support without hard-importing torch
    if hasattr(tensor, "detach"):
        t = tensor.detach().cpu()
        if str(getattr(t, "dtype", "")) == "torch.bfloat16":
            t = t.float()
        return np.ascontiguousarray(t.numpy(), dtype=np.float32)
    return np.ascontiguousarray(np.asarray(tensor, dtype=np.float32))


def _lookup_tensor(state_dict: Mapping[str, Any], *names: str) -> np.ndarray:
    for name in names:
        if name in state_dict:
            return _as_np_f32(state_dict[name])
    raise KeyError(f"None of expected tensors found: {names}")


def _extract_state_dict(source: Union[str, Path, Mapping[str, Any], Any]) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
    """Extract float32 numpy state dict and config dict from path, dict, or nn.Module."""
    if isinstance(source, Mapping):
        return {k: _as_np_f32(v) for k, v in source.items()}, {}

    if isinstance(source, (str, Path)):
        src_dir = Path(source)
        cfg_path = src_dir / "config.json"
        cfg = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.exists() else {}
        try:
            from safetensors import safe_open
        except ImportError as exc:
            raise ImportError("safetensors is required to load weights from a directory") from exc

        sd: Dict[str, np.ndarray] = {}
        index_path = src_dir / "model.safetensors.index.json"
        if index_path.exists():
            idx = json.loads(index_path.read_text(encoding="utf-8"))
            files = sorted(set(idx["weight_map"].values()))
        else:
            files = ["model.safetensors"]
        for fname in files:
            fpath = src_dir / fname
            with safe_open(str(fpath), framework="pt") as sf:
                for key in sf.keys():
                    sd[key] = _as_np_f32(sf.get_tensor(key))
        return sd, cfg

    if hasattr(source, "state_dict"):
        raw_sd = source.state_dict()
        cfg = {}
        if hasattr(source, "config"):
            c = source.config
            if hasattr(c, "to_dict"):
                cfg = c.to_dict()
        return {k: _as_np_f32(v) for k, v in raw_sd.items()}, cfg

    raise TypeError(f"Unsupported model source type: {type(source).__name__}")


def _resolve_config(raw_cfg: Mapping[str, Any], overrides: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
    cfg = dict(DEFAULT_CONFIG)
    text_cfg = raw_cfg.get("text_config") if isinstance(raw_cfg.get("text_config"), Mapping) else raw_cfg
    mapping = {
        "vocab_size": "vocab_size",
        "hidden_size": "hidden_size",
        "intermediate_size": "intermediate_size",
        "num_hidden_layers": "num_layers",
        "num_layers": "num_layers",
        "num_attention_heads": "num_heads",
        "num_heads": "num_heads",
        "num_key_value_heads": "num_kv_heads",
        "num_kv_heads": "num_kv_heads",
        "head_dim": "head_dim",
        "sliding_window": "sliding_window",
        "_sliding_window_pattern": "sliding_window_pattern",
        "sliding_window_pattern": "sliding_window_pattern",
        "rope_local_base_freq": "rope_local_theta",
        "rope_local_theta": "rope_local_theta",
        "rope_theta": "rope_global_theta",
        "rope_global_theta": "rope_global_theta",
        "rms_norm_eps": "rms_norm_eps",
        "query_pre_attn_scalar": "query_pre_attn_scalar",
    }
    for src_key, dst_key in mapping.items():
        if src_key in text_cfg and text_cfg[src_key] is not None:
            cfg[dst_key] = text_cfg[src_key]
    if overrides:
        cfg.update(overrides)
    return cfg


def export_bsct(
    model_source: Union[str, Path, Mapping[str, Any], Any],
    tokenizer_json: Union[str, Path, Mapping[str, Any]],
    output_path: Union[str, Path],
    *,
    body_quant: int = QUANT_Q4_0_TILE,
    lm_head_quant: int = QUANT_Q4_0_TILE,
    act_quant_default: int = ACT_Q5_S8,
    model_name: str = "biscuit-116m",
    pre_fold_norm: bool = True,
    max_seq_len: int = 1024,
    config_overrides: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Export a Gemma-3 / FunctionGemma checkpoint to a BSCT v1 binary file."""
    sd, raw_cfg = _extract_state_dict(model_source)
    tok_dict = (
        json.loads(Path(tokenizer_json).read_text(encoding="utf-8"))
        if isinstance(tokenizer_json, (str, Path))
        else tokenizer_json
    )
    cfg = _resolve_config(raw_cfg, config_overrides)
    cfg["max_seq_len"] = int(max_seq_len)

    vocab_table = encode_vocab_table(tok_dict)
    vocab_size = len(tok_dict["model"]["vocab"])
    if "vocab_size" in cfg and int(cfg["vocab_size"]) != vocab_size:
        raise ValueError(f"Config vocab_size {cfg['vocab_size']} != tokenizer vocab {vocab_size}")
    cfg["vocab_size"] = vocab_size

    h = int(cfg["hidden_size"])
    inter = int(cfg["intermediate_size"])
    n_layers = int(cfg["num_layers"])
    n_heads = int(cfg["num_heads"])
    n_kv = int(cfg["num_kv_heads"])
    hd = int(cfg["head_dim"])

    if vocab_size % 16 != 0:
        raise ValueError(f"vocab_size must be multiple of 16, got {vocab_size}")
    if h % 32 != 0 or (body_quant == QUANT_I2_TILE and h % 128 != 0):
        raise ValueError(f"hidden_size {h} incompatible with body_quant={body_quant}")
    if body_quant == QUANT_I2_TILE and (inter % 128 != 0 or (n_heads * hd) % 128 != 0):
        raise ValueError(f"intermediate/attn dims ({inter}, {n_heads*hd}) must be % 128 == 0 for I2")

    vocab_offset = HEADER_SIZE
    vocab_bytes = len(vocab_table)
    weights_offset = align64(vocab_offset + vocab_bytes)

    def _norm(arr: np.ndarray, expected_len: int) -> bytes:
        v = arr.reshape(-1).astype(np.float32, copy=False)
        if v.size != expected_len:
            raise ValueError(f"RMSNorm length {v.size} != {expected_len}")
        if pre_fold_norm:
            v = v + 1.0
        return _pad64_bytes(np.ascontiguousarray(v, dtype="<f4").tobytes())

    tensor_blobs: List[bytes] = []

    # 1. embed_tokens (tied with lm_head)
    embed = _lookup_tensor(sd, "model.embed_tokens.weight", "language_model.model.embed_tokens.weight", "embed_tokens.weight")
    if embed.shape != (vocab_size, h):
        raise ValueError(f"embed_tokens shape {embed.shape} != ({vocab_size}, {h})")
    tensor_blobs.append(_pad64_bytes(pack_matrix(embed, lm_head_quant)))

    # 2. final_norm
    final_norm = _lookup_tensor(sd, "model.norm.weight", "language_model.model.norm.weight", "final_norm")
    tensor_blobs.append(_norm(final_norm, h))

    # 3. Layers
    q_dim = n_heads * hd
    kv_dim = n_kv * hd
    for l in range(n_layers):
        p = f"model.layers.{l}"
        lp = f"layers.{l}"
        tensor_blobs.append(_norm(_lookup_tensor(sd, f"{p}.input_layernorm.weight", f"{lp}.input_layernorm"), h))
        tensor_blobs.append(_norm(_lookup_tensor(sd, f"{p}.self_attn.q_norm.weight", f"{lp}.q_norm"), hd))
        tensor_blobs.append(_norm(_lookup_tensor(sd, f"{p}.self_attn.k_norm.weight", f"{lp}.k_norm"), hd))
        tensor_blobs.append(_norm(_lookup_tensor(sd, f"{p}.post_attention_layernorm.weight", f"{lp}.post_attention_layernorm"), h))
        tensor_blobs.append(_norm(_lookup_tensor(sd, f"{p}.pre_feedforward_layernorm.weight", f"{lp}.pre_feedforward_layernorm"), h))
        tensor_blobs.append(_norm(_lookup_tensor(sd, f"{p}.post_feedforward_layernorm.weight", f"{lp}.post_feedforward_layernorm"), h))

        if f"{lp}.qkv_proj" in sd:
            qkv = sd[f"{lp}.qkv_proj"]
        else:
            q = _lookup_tensor(sd, f"{p}.self_attn.q_proj.weight")
            k = _lookup_tensor(sd, f"{p}.self_attn.k_proj.weight")
            v = _lookup_tensor(sd, f"{p}.self_attn.v_proj.weight")
            qkv = np.concatenate([q, k, v], axis=0)
        if qkv.shape != (q_dim + 2 * kv_dim, h):
            raise ValueError(f"layer {l} qkv_proj shape {qkv.shape} != ({q_dim + 2 * kv_dim}, {h})")
        tensor_blobs.append(_pad64_bytes(pack_matrix(qkv, body_quant)))

        o = _lookup_tensor(sd, f"{p}.self_attn.o_proj.weight", f"{lp}.o_proj")
        if o.shape != (h, q_dim):
            raise ValueError(f"layer {l} o_proj shape {o.shape} != ({h}, {q_dim})")
        tensor_blobs.append(_pad64_bytes(pack_matrix(o, body_quant)))

        if f"{lp}.gate_up_proj" in sd:
            gu = sd[f"{lp}.gate_up_proj"]
        else:
            gate = _lookup_tensor(sd, f"{p}.mlp.gate_proj.weight")
            up = _lookup_tensor(sd, f"{p}.mlp.up_proj.weight")
            gu = np.concatenate([gate, up], axis=0)
        if gu.shape != (2 * inter, h):
            raise ValueError(f"layer {l} gate_up_proj shape {gu.shape} != ({2 * inter}, {h})")
        tensor_blobs.append(_pad64_bytes(pack_matrix(gu, body_quant)))

        down = _lookup_tensor(sd, f"{p}.mlp.down_proj.weight", f"{lp}.down_proj")
        if down.shape != (h, inter):
            raise ValueError(f"layer {l} down_proj shape {down.shape} != ({h}, {inter})")
        tensor_blobs.append(_pad64_bytes(pack_matrix(down, body_quant)))

    weights_bytes = sum(len(b) for b in tensor_blobs)
    total_bytes = weights_offset + weights_bytes
    name_bytes = model_name.encode("ascii", errors="ignore")[:63]

    header_bytes = HEADER_STRUCT.pack(
        BSCT_MAGIC,
        BSCT_VERSION,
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
        int(cfg["bos_id"]),
        int(cfg["eos_id"]),
        int(cfg["eot_id"]),
        int(cfg["sot_id"]),
        int(cfg["sfd_id"]),
        int(cfg["efd_id"]),
        int(cfg["sfc_id"]),
        int(cfg["efc_id"]),
        int(cfg["sfr_id"]),
        int(cfg["efr_id"]),
        int(cfg["escape_id"]),
        float(cfg["rope_local_theta"]),
        float(cfg["rope_global_theta"]),
        float(cfg["rms_norm_eps"]),
        float(cfg["query_pre_attn_scalar"]),
        vocab_offset,
        vocab_bytes,
        weights_offset,
        total_bytes,
        name_bytes,
    )

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as fh:
        fh.write(header_bytes)
        fh.write(vocab_table)
        pad_len = weights_offset - (vocab_offset + vocab_bytes)
        if pad_len > 0:
            fh.write(b"\x00" * pad_len)
        for blob in tensor_blobs:
            fh.write(blob)

    return parse_bsct_header(header_bytes)


@dataclass
class BsctLayerWeights:
    input_layernorm: np.ndarray
    q_norm: np.ndarray
    k_norm: np.ndarray
    post_attention_layernorm: np.ndarray
    pre_feedforward_layernorm: np.ndarray
    post_feedforward_layernorm: np.ndarray
    qkv_proj: np.ndarray
    o_proj: np.ndarray
    gate_up_proj: np.ndarray
    down_proj: np.ndarray


@dataclass
class BsctModel:
    header: Dict[str, Any]
    tokenizer: BsctBpeTokenizer
    embed_tokens: np.ndarray
    final_norm: np.ndarray
    layers: List[BsctLayerWeights]


def load_bsct(path: Union[str, Path]) -> BsctModel:
    """Load and validate a BSCT v1 binary file, dequantizing tensors to float32."""
    p = Path(path)
    data = p.read_bytes()
    hdr = parse_bsct_header(data[:HEADER_SIZE])
    if len(data) != hdr["total_bytes"]:
        raise ValueError(f"File size {len(data)} != header total_bytes {hdr['total_bytes']}")
    v_off = hdr["vocab_table_offset"]
    v_len = hdr["vocab_table_bytes"]
    w_off = hdr["weights_offset"]
    if v_off % 64 != 0 or w_off % 64 != 0:
        raise ValueError("Section offsets must be 64-byte aligned")

    tokens, merges, bf_start, _ = decode_vocab_table(data[v_off : v_off + v_len])
    if len(tokens) != hdr["vocab_size"]:
        raise ValueError(f"Token count {len(tokens)} != header vocab_size {hdr['vocab_size']}")
    tokenizer = BsctBpeTokenizer(tokens, merges, byte_fallback_start=bf_start)

    off = w_off
    mv = memoryview(data)

    def _read_f32(length: int) -> np.ndarray:
        nonlocal off
        if off % 64 != 0:
            raise ValueError(f"Unaligned tensor offset {off}")
        nbytes = length * 4
        arr = np.frombuffer(mv[off : off + nbytes], dtype="<f4").astype(np.float32, copy=True)
        off += align64(nbytes)
        return arr

    def _read_mat(n: int, k: int, qtype: int) -> np.ndarray:
        nonlocal off
        if off % 64 != 0:
            raise ValueError(f"Unaligned tensor offset {off}")
        nbytes = matrix_byte_size(n, k, qtype)
        mat = unpack_matrix(mv[off : off + nbytes], n, k, qtype)
        off += align64(nbytes)
        return mat

    vs = hdr["vocab_size"]
    h = hdr["hidden_size"]
    inter = hdr["intermediate_size"]
    n_layers = hdr["num_layers"]
    n_heads = hdr["num_heads"]
    n_kv = hdr["num_kv_heads"]
    hd = hdr["head_dim"]
    bq = hdr["body_quant"]
    lq = hdr["lm_head_quant"]
    q_dim = n_heads * hd
    kv_dim = n_kv * hd

    embed = _read_mat(vs, h, lq)
    final_norm = _read_f32(h)
    layers: List[BsctLayerWeights] = []
    for _ in range(n_layers):
        layers.append(
            BsctLayerWeights(
                input_layernorm=_read_f32(h),
                q_norm=_read_f32(hd),
                k_norm=_read_f32(hd),
                post_attention_layernorm=_read_f32(h),
                pre_feedforward_layernorm=_read_f32(h),
                post_feedforward_layernorm=_read_f32(h),
                qkv_proj=_read_mat(q_dim + 2 * kv_dim, h, bq),
                o_proj=_read_mat(h, q_dim, bq),
                gate_up_proj=_read_mat(2 * inter, h, bq),
                down_proj=_read_mat(h, inter, bq),
            )
        )

    if off != hdr["total_bytes"]:
        raise ValueError(f"Trailing bytes mismatch: read to {off}, total_bytes={hdr['total_bytes']}")

    return BsctModel(
        header=hdr,
        tokenizer=tokenizer,
        embed_tokens=embed,
        final_norm=final_norm,
        layers=layers,
    )


# ---------------------------------------------------------------------------
# Reference Gemma-3 Forward Pass (exact match to BSCT_SPEC.md §4)
# ---------------------------------------------------------------------------

def _rms_norm(x: np.ndarray, weight_folded: np.ndarray, eps: float) -> np.ndarray:
    ms = np.mean(x * x, axis=-1, keepdims=True)
    return x * (1.0 / np.sqrt(ms + eps)) * weight_folded


def _gelu_pytorch_tanh(z: np.ndarray) -> np.ndarray:
    return 0.5 * z * (1.0 + np.tanh(0.7978845608028654 * (z + 0.044715 * z * z * z)))


def _apply_rope_half_split(vec: np.ndarray, pos: int, theta: float) -> np.ndarray:
    """Apply Gemma-3 half-split RoPE to vector shape ``(..., head_dim)``."""
    hd = vec.shape[-1]
    half = hd // 2
    idx = np.arange(half, dtype=np.float32)
    freq = 1.0 / np.power(np.float32(theta), (2.0 * idx) / np.float32(hd))
    ang = np.float32(pos) * freq
    c = np.cos(ang)
    s = np.sin(ang)
    v0 = vec[..., :half]
    v1 = vec[..., half:]
    out = np.empty_like(vec)
    out[..., :half] = v0 * c - v1 * s
    out[..., half:] = v1 * c + v0 * s
    return out


def bsct_reference_forward(
    bsct_or_path: Union[str, Path, BsctModel],
    token_ids: Sequence[int],
    *,
    act_mode: str = "q5",
    return_all_logits: bool = False,
) -> np.ndarray:
    """Run exact ``BSCT_SPEC.md`` §4 Gemma-3 forward pass in NumPy.

    Args:
        bsct_or_path: Path to ``.bsct`` file or already loaded ``BsctModel``.
        token_ids: Sequence of input token IDs.
        act_mode: ``"fp32"`` (no activation quant), ``"q8"`` (``Q8_0`` group-32),
            or ``"q5"`` (``Q5_S8`` group-32).
        return_all_logits: If True, return ``(seq_len, vocab_size)``; else last token ``(vocab_size,)``.
    """
    if act_mode not in ("fp32", "q8", "q5"):
        raise ValueError(f"act_mode must be 'fp32', 'q8', or 'q5', got {act_mode!r}")
    model = load_bsct(bsct_or_path) if isinstance(bsct_or_path, (str, Path)) else bsct_or_path
    hdr = model.header
    h = hdr["hidden_size"]
    inter = hdr["intermediate_size"]
    n_layers = hdr["num_layers"]
    n_heads = hdr["num_heads"]
    n_kv = hdr["num_kv_heads"]
    hd = hdr["head_dim"]
    q_dim = n_heads * hd
    kv_dim = n_kv * hd
    win = hdr["sliding_window"]
    win_pat = hdr["sliding_window_pattern"]
    max_seq = hdr["max_seq_len"]
    eps = float(hdr["rms_norm_eps"])
    attn_scale = 1.0 / math.sqrt(float(hdr["query_pre_attn_scalar"]))
    emb_scale = math.sqrt(float(h))
    rope_local = float(hdr["rope_local_theta"])
    rope_global = float(hdr["rope_global_theta"])

    if not token_ids:
        raise ValueError("token_ids must be non-empty")

    def _gemv(mat: np.ndarray, x: np.ndarray) -> np.ndarray:
        if act_mode == "q5":
            xq = quant_dequant_act(x, qmax=31)
        elif act_mode == "q8":
            xq = quant_dequant_act(x, qmax=127)
        else:
            xq = x
        return mat @ xq

    k_caches = [np.zeros((max_seq, n_kv, hd), dtype=np.float32) for _ in range(n_layers)]
    v_caches = [np.zeros((max_seq, n_kv, hd), dtype=np.float32) for _ in range(n_layers)]
    all_logits: List[np.ndarray] = []

    for pos, tok in enumerate(token_ids):
        x = model.embed_tokens[int(tok)].astype(np.float32, copy=True) * np.float32(emb_scale)
        for l in range(n_layers):
            lw = model.layers[l]
            is_full = ((l + 1) % win_pat) == 0
            theta = rope_global if is_full else rope_local

            h_in = _rms_norm(x, lw.input_layernorm, eps)
            qkv = _gemv(lw.qkv_proj, h_in)
            q = qkv[:q_dim].reshape(n_heads, hd)
            k = qkv[q_dim : q_dim + kv_dim].reshape(n_kv, hd)
            v = qkv[q_dim + kv_dim :].reshape(n_kv, hd)

            q = _rms_norm(q, lw.q_norm, eps)
            k = _rms_norm(k, lw.k_norm, eps)
            q = _apply_rope_half_split(q, pos, theta)
            k = _apply_rope_half_split(k, pos, theta)

            k_caches[l][pos] = k
            v_caches[l][pos] = v

            start_t = 0 if is_full else max(0, pos - win + 1)
            k_slice = k_caches[l][start_t : pos + 1]  # (T, n_kv, hd)
            v_slice = v_caches[l][start_t : pos + 1]  # (T, n_kv, hd)

            group_size = n_heads // n_kv
            attn_out = np.empty((n_heads, hd), dtype=np.float32)
            for head in range(n_heads):
                kvh = head // group_size
                scores = (k_slice[:, kvh, :] @ q[head]) * np.float32(attn_scale)
                scores = scores - np.max(scores)
                ex = np.exp(scores)
                probs = ex / np.sum(ex)
                attn_out[head] = probs @ v_slice[:, kvh, :]

            o = _gemv(lw.o_proj, attn_out.reshape(q_dim))
            x = x + _rms_norm(o, lw.post_attention_layernorm, eps)

            h2 = _rms_norm(x, lw.pre_feedforward_layernorm, eps)
            gu = _gemv(lw.gate_up_proj, h2)
            gate = gu[:inter]
            up = gu[inter:]
            ff = _gelu_pytorch_tanh(gate) * up
            d = _gemv(lw.down_proj, ff)
            x = x + _rms_norm(d, lw.post_feedforward_layernorm, eps)

        if return_all_logits or pos == len(token_ids) - 1:
            x_final = _rms_norm(x, model.final_norm, eps)
            all_logits.append(_gemv(model.embed_tokens, x_final))

    if return_all_logits:
        return np.stack(all_logits, axis=0)
    return all_logits[-1]


# ---------------------------------------------------------------------------
# Synthetic Tiny BSCT Fixture Generator (for C-engine & unit-test parity)
# ---------------------------------------------------------------------------

def build_tiny_synthetic_fixture(
    output_path: Union[str, Path],
    *,
    body_quant: int = QUANT_Q4_0_TILE,
    lm_head_quant: int = QUANT_Q4_0_TILE,
    vocab_size: int = 512,
    hidden_size: int = 128,
    intermediate_size: int = 256,
    num_layers: int = 2,
    num_heads: int = 2,
    num_kv_heads: int = 1,
    head_dim: int = 64,
    sliding_window: int = 32,
    sliding_window_pattern: int = 2,
    max_seq_len: int = 64,
    seed: int = 1234,
) -> Dict[str, Any]:
    """Generate a deterministic tiny Gemma-3 BSCT file for C engine verification."""
    rng = np.random.default_rng(seed)
    vocab: Dict[str, int] = {}
    specials = {
        0: "<pad>",
        1: "<eos>",
        2: "<bos>",
        3: "<unk>",
        46: "<start_function_declaration>",
        47: "<end_function_declaration>",
        48: "<start_function_call>",
        49: "<end_function_call>",
        50: "<start_function_response>",
        51: "<end_function_response>",
        52: "<escape>",
        105: "<start_of_turn>",
        106: "<end_of_turn>",
        107: "\n",
    }
    for tid in range(vocab_size):
        if tid in specials:
            vocab[specials[tid]] = tid
        elif DEFAULT_BYTE_FALLBACK_START <= tid < DEFAULT_BYTE_FALLBACK_START + 256:
            vocab[f"<0x{tid - DEFAULT_BYTE_FALLBACK_START:02X}>"] = tid
        elif tid == 494:
            vocab["▁"] = tid
        elif tid == 495:
            vocab["h"] = tid
        elif tid == 496:
            vocab["e"] = tid
        elif tid == 497:
            vocab["l"] = tid
        elif tid == 498:
            vocab["o"] = tid
        elif tid == 499:
            vocab["he"] = tid
        elif tid == 500:
            vocab["ll"] = tid
        elif tid == 501:
            vocab["hello"] = tid
        elif tid == 502:
            vocab["▁h"] = tid
        elif tid == 503:
            vocab["▁he"] = tid
        elif tid == 504:
            vocab["i"] = tid
        elif tid == 505:
            vocab["!"] = tid
        elif tid == 506:
            vocab["a"] = tid
        elif tid == 507:
            vocab["b"] = tid
        elif tid == 508:
            vocab["c"] = tid
        elif tid == 509:
            vocab["t"] = tid
        elif tid == 510:
            vocab["r"] = tid
        elif tid == 511:
            vocab["s"] = tid
        else:
            vocab[f"<unused{tid}>"] = tid

    tok_json = {
        "model": {
            "type": "BPE",
            "byte_fallback": True,
            "vocab": vocab,
            "merges": [
                ["h", "e"],
                ["l", "l"],
                ["▁", "h"],
                ["▁", "he"],
            ],
        }
    }

    q_dim = num_heads * head_dim
    kv_dim = num_kv_heads * head_dim
    sd: Dict[str, np.ndarray] = {
        "model.embed_tokens.weight": (rng.standard_normal((vocab_size, hidden_size)) * 0.05).astype(np.float32),
        "model.norm.weight": (rng.standard_normal((hidden_size,)) * 0.1).astype(np.float32),
    }
    for l in range(num_layers):
        p = f"model.layers.{l}"
        sd[f"{p}.input_layernorm.weight"] = (rng.standard_normal((hidden_size,)) * 0.1).astype(np.float32)
        sd[f"{p}.self_attn.q_norm.weight"] = (rng.standard_normal((head_dim,)) * 0.1).astype(np.float32)
        sd[f"{p}.self_attn.k_norm.weight"] = (rng.standard_normal((head_dim,)) * 0.1).astype(np.float32)
        sd[f"{p}.post_attention_layernorm.weight"] = (rng.standard_normal((hidden_size,)) * 0.1).astype(np.float32)
        sd[f"{p}.pre_feedforward_layernorm.weight"] = (rng.standard_normal((hidden_size,)) * 0.1).astype(np.float32)
        sd[f"{p}.post_feedforward_layernorm.weight"] = (rng.standard_normal((hidden_size,)) * 0.1).astype(np.float32)
        sd[f"{p}.self_attn.q_proj.weight"] = (rng.standard_normal((q_dim, hidden_size)) * 0.04).astype(np.float32)
        sd[f"{p}.self_attn.k_proj.weight"] = (rng.standard_normal((kv_dim, hidden_size)) * 0.04).astype(np.float32)
        sd[f"{p}.self_attn.v_proj.weight"] = (rng.standard_normal((kv_dim, hidden_size)) * 0.04).astype(np.float32)
        sd[f"{p}.self_attn.o_proj.weight"] = (rng.standard_normal((hidden_size, q_dim)) * 0.04).astype(np.float32)
        sd[f"{p}.mlp.gate_proj.weight"] = (rng.standard_normal((intermediate_size, hidden_size)) * 0.04).astype(np.float32)
        sd[f"{p}.mlp.up_proj.weight"] = (rng.standard_normal((intermediate_size, hidden_size)) * 0.04).astype(np.float32)
        sd[f"{p}.mlp.down_proj.weight"] = (rng.standard_normal((hidden_size, intermediate_size)) * 0.04).astype(np.float32)

    return export_bsct(
        sd,
        tok_json,
        output_path,
        body_quant=body_quant,
        lm_head_quant=lm_head_quant,
        act_quant_default=ACT_Q5_S8,
        model_name="biscuit-tiny-fixture",
        pre_fold_norm=True,
        max_seq_len=max_seq_len,
        config_overrides={
            "vocab_size": vocab_size,
            "hidden_size": hidden_size,
            "intermediate_size": intermediate_size,
            "num_layers": num_layers,
            "num_heads": num_heads,
            "num_kv_heads": num_kv_heads,
            "head_dim": head_dim,
            "sliding_window": sliding_window,
            "sliding_window_pattern": sliding_window_pattern,
            "query_pre_attn_scalar": float(head_dim),
        },
    )
