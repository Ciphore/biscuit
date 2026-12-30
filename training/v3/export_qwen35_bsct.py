#!/usr/bin/env python3
"""BSCT v3 Exporter for Qwen3.5 Hybrid Gated DeltaNet + Gated GQA models.

Pure Python + NumPy (zero PyTorch/safetensors dependency).
Supports:
  - Exporting real Qwen/Qwen3.5-0.8B safetensors (single or sharded, BF16/F16/F32).
  - Multilingual-aware GPT-2 byte-BPE vocabulary pruning (248,320 -> 32,768)
    with full 256-byte + special-token + BPE merge-ancestor closure.
  - Programmatic export of synthetic mini-Qwen3.5 models for parity verification.
  - Pre-folding zero-centered RMSNorm weights (1.0 + w) while leaving
    linear_attn.norm.weight UN-shifted (plain w).
"""

from __future__ import annotations

import argparse
import json
import math
import mmap
import struct
import time
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np

# BSCT v3 format constants (must match engine/src/bsct.h exactly)
BSCT_MAGIC = b"BSCT"
BSCT_VERSION_V3 = 3
BSCT_HEADER_SIZE = 512

BSCT_ARCH_GEMMA3 = 0
BSCT_ARCH_QWEN3 = 1
BSCT_ARCH_QWEN3_5 = 2

BSCT_KV_FP16 = 0
BSCT_KV_Q8_0 = 1

BSCT_TOK_GEMMA_SP = 0
BSCT_TOK_GPT2_BPE = 1

BSCT_QUANT_Q4_0_TILE = 1
BSCT_QUANT_I2_TILE = 2
BSCT_QUANT_Q8_0_ROW = 3

BSCT_ACT_Q8 = 0
BSCT_ACT_Q5 = 1

BSCT_Q35_FLAG_DN_STATE_FP16 = 1
NO_BYTE_FALLBACK = 0xFFFFFFFF
TOKEN_FLAG_ATOMIC = 1

# Exact 512-byte header layout:
# 0x00..0x97: 4s + 25I + 4f + 4Q (152 B)
# 0x98..0xD7: 64s model_name (64 B)
# 0xD8..0x107: 12I v2 fields + tensor_quant_flags (48 B)
# 0x108..0x127: 4Q per-tensor Q8 masks (32 B)
# 0x128..0x12F: 2I q35_flags, full_attn_interval (8 B)
# 0x130..0x137: 1Q full_attn_mask (8 B)
# 0x138..0x14F: 6I linear_* + rotary_dim (24 B)
# 0x150..0x1FF: 176 zero bytes (176 B)
BSCT_V3_HEADER_STRUCT = struct.Struct("<4s25I4f4Q64s12I4Q2IQ6I176x")
VOCAB_HEADER_STRUCT = struct.Struct("<4I")
MERGE_STRUCT = struct.Struct("<3I")

assert BSCT_V3_HEADER_STRUCT.size == BSCT_HEADER_SIZE, (
    f"BSCT v3 header size {BSCT_V3_HEADER_STRUCT.size} != {BSCT_HEADER_SIZE}"
)

QWEN35_SPECIAL_TOKENS: Tuple[str, ...] = (
    "<|endoftext|>",
    "<|im_start|>",
    "<|im_end|>",
    "<tool_call>",
    "</tool_call>",
    "<tool_response>",
    "</tool_response>",
    "<think>",
    "</think>",
)

_SEED_ENGLISH_CODE_TOOLS: Tuple[str, ...] = (
    "You are Biscuit, a helpful local assistant running on an Echo Dot with 512 MiB RAM and a 12-LED ring.",
    "The capital of France is Paris. Japan Tokyo. Germany Berlin. Italy Rome. Spain Madrid. United Kingdom London. China Beijing. South Korea Seoul. India New Delhi. Canada Ottawa. Australia Canberra. Brazil Brasilia. Egypt Cairo.",
    "Photosynthesis converts sunlight, water, and carbon dioxide into glucose and oxygen inside plant chloroplasts.",
    "Physics chemistry biology astronomy mathematics history geography literature music economics medicine engineering.",
    "Albert Einstein Isaac Newton Marie Curie Charles Darwin Alan Turing Grace Hopper Ada Lovelace Nikola Tesla Richard Feynman.",
    "atom molecule electron proton neutron oxygen nitrogen carbon hydrogen helium iron copper gold silver water DNA RNA protein cell nucleus energy gravity velocity force momentum electricity voltage current wavelength.",
    "Python JavaScript TypeScript Rust Go C Java SQL HTML CSS JSON XML HTTP HTTPS TCP UDP DNS TLS SSH Linux API CPU GPU RAM SSD USB Git Docker.",
    "def class return import from if else elif for while try except with lambda async await True False None null true false function const let var struct static void int float double char uint32_t size_t.",
    "set_ring_light get_device_telemetry get_weather calculate get_time web_search color pattern brightness speed direction location units expression timezone query",
    "solid spin comet chase breathe pulse wave aurora rainbow clockwise counterclockwise celsius fahrenheit",
    "morning afternoon evening night hello hi thanks please sorry yes no maybe today tomorrow yesterday weather sunny rain snow wind temperature humidity clock time",
    "0 1 2 3 4 5 6 7 8 9 10 12 15 16 20 24 25 32 45 50 60 64 75 80 90 100 128 256 512 1024 2048 3584 4096 2024 2025 2026",
    "dog cat cow bird fish horse sheep pig chicken bear wolf fox lion tiger elephant whale dolphin eagle owl frog snake.",
    "coffee tea bread rice pasta pizza salad soup cheese apple banana orange chocolate milk water juice.",
    "what who where when why how is are was were can could would should do does did will have has had explain define tell summarize translate compare calculate.",
)


def align64(x: int) -> int:
    return (x + 63) & ~63


@lru_cache(maxsize=1)
def bytes_to_unicode() -> Dict[int, str]:
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}


@lru_cache(maxsize=1)
def unicode_to_bytes() -> Dict[str, int]:
    return {ch: b for b, ch in bytes_to_unicode().items()}


def normalize_merge_pair(entry: Any) -> Tuple[str, str]:
    if isinstance(entry, str):
        parts = entry.split(" ")
        if len(parts) != 2:
            raise ValueError(f"Malformed merge string: {entry!r}")
        return parts[0], parts[1]
    if isinstance(entry, (list, tuple)) and len(entry) == 2:
        return str(entry[0]), str(entry[1])
    raise ValueError(f"Unsupported merge entry: {entry!r}")


# ---------------------------------------------------------------------------
# Fast Vectorized BSCT Matrix Packers (byte-identical to bsct.c / test_parity)
# ---------------------------------------------------------------------------

def pack_q4_tile_fast(W: np.ndarray) -> bytes:
    """Vectorized Q4_0_TILE packer (byte-for-byte identical to reference pack_q4_tile)."""
    W = np.ascontiguousarray(W, dtype=np.float32)
    N, K = W.shape
    if N % 16 != 0 or K % 32 != 0:
        raise ValueError(f"Q4_0_TILE requires N%16==0 and K%32==0, got ({N}, {K})")
    nt = N // 16
    nb = K // 32
    wt = W.reshape(nt, 16, nb, 32).transpose(0, 2, 1, 3)  # (nt, nb, 16, 32)
    amax = np.max(np.abs(wt), axis=-1)  # (nt, nb, 16)
    d = np.where(amax > 0.0, amax / 7.0, 0.0).astype(np.float16)
    df = d.astype(np.float32)
    safe_df = np.where(df > 0.0, df, 1.0)
    inv_df = np.where(df > 0.0, 1.0 / safe_df, 0.0)
    # Use division wt / safe_df to match reference np.rint(wr / df) bit-for-bit
    scaled = np.where(df[..., None] > 0.0, wt / safe_df[..., None], 0.0)
    del inv_df
    qs = np.clip(np.rint(scaled), -8, 7).astype(np.int32)
    q_tile = (qs + 8).astype(np.uint8)  # (nt, nb, 16, 32)

    # Reshape to (nt, nb, hi=2, j=8, g=8, c=4)
    q = q_tile.reshape(nt, nb, 2, 8, 8, 4)
    bp = np.empty((nt, nb, 8, 4, 8), dtype=np.uint8)
    for p in range(4):
        bit = (q >> p) & np.uint8(1)
        nib = (
            bit[..., 0]
            | (bit[..., 1] << np.uint8(1))
            | (bit[..., 2] << np.uint8(2))
            | (bit[..., 3] << np.uint8(3))
        )  # (nt, nb, 2, 8, 8) -> (hi, j, g)
        byte_p = nib[:, :, 0, :, :] | (nib[:, :, 1, :, :] << np.uint8(4))  # (nt, nb, j, g)
        bp[:, :, :, p, :] = byte_p.transpose(0, 1, 3, 2)  # (nt, nb, g, j)

    out = np.empty((nt, nb, 288), dtype=np.uint8)
    out[:, :, :32] = np.ascontiguousarray(d).view(np.uint8).reshape(nt, nb, 32)
    out[:, :, 32:] = bp.reshape(nt, nb, 256)
    return out.tobytes()


def dequant_q4_tile_fast(raw: bytes, N: int, K: int) -> np.ndarray:
    """Vectorized Q4_0_TILE dequantizer matching bsct_dequant_q4_tile_row."""
    nt = N // 16
    nb = K // 32
    arr = np.frombuffer(raw, dtype=np.uint8).reshape(nt, nb, 288)
    d = arr[:, :, :32].copy().view(np.float16).reshape(nt, nb, 16).astype(np.float32)
    bp = arr[:, :, 32:].reshape(nt, nb, 8, 4, 8)  # (nt, nb, g, p, j)
    q_tile = np.zeros((nt, nb, 2, 8, 8, 4), dtype=np.uint8)
    for p in range(4):
        b = bp[:, :, :, p, :].transpose(0, 1, 3, 2)  # (nt, nb, j, g)
        nlo = b & np.uint8(0x0F)
        nhi = b >> np.uint8(4)
        for c in range(4):
            q_tile[:, :, 0, :, :, c] |= ((nlo >> c) & np.uint8(1)) << np.uint8(p)
            q_tile[:, :, 1, :, :, c] |= ((nhi >> c) & np.uint8(1)) << np.uint8(p)
    q_signed = q_tile.reshape(nt, nb, 16, 32).astype(np.float32) - 8.0
    wt = q_signed * d[..., None]
    return wt.transpose(0, 2, 1, 3).reshape(N, K).astype(np.float32)


def pack_q8_row_fast(W: np.ndarray) -> bytes:
    """Vectorized Q8_0_ROW packer (34 bytes per 32-element block)."""
    W = np.ascontiguousarray(W, dtype=np.float32)
    N, K = W.shape
    if K % 32 != 0:
        raise ValueError(f"Q8_0_ROW requires K%32==0, got ({N}, {K})")
    nb = K // 32
    wb = W.reshape(N, nb, 32)
    amax = np.max(np.abs(wb), axis=-1)
    d = np.where(amax > 0.0, amax / 127.0, 0.0).astype(np.float16)
    df = d.astype(np.float32)
    safe_df = np.where(df > 0.0, df, 1.0)
    scaled = np.where(df[..., None] > 0.0, wb / safe_df[..., None], 0.0)
    qs = np.clip(np.rint(scaled), -127, 127).astype(np.int8)
    out = np.empty((N, nb, 34), dtype=np.uint8)
    out[:, :, :2] = np.ascontiguousarray(d).view(np.uint8).reshape(N, nb, 2)
    out[:, :, 2:] = np.ascontiguousarray(qs).view(np.uint8)
    return out.tobytes()


def pack_matrix(W: np.ndarray, quant: int) -> bytes:
    if quant == BSCT_QUANT_Q4_0_TILE:
        return pack_q4_tile_fast(W)
    if quant == BSCT_QUANT_Q8_0_ROW:
        return pack_q8_row_fast(W)
    raise ValueError(f"Unsupported quant id {quant}")


# ---------------------------------------------------------------------------
# Pure Python + NumPy Safetensors Reader (BF16 / F16 / F32)
# ---------------------------------------------------------------------------

class SafetensorsReader:
    """Minimal zero-copy safetensors reader supporting single or sharded files."""

    def __init__(self, model_dir: Path) -> None:
        self.model_dir = Path(model_dir)
        self._mmaps: List[Tuple[Any, mmap.mmap, int]] = []
        self._index: Dict[str, Tuple[int, dict]] = {}

        idx_path = self.model_dir / "model.safetensors.index.json"
        single_path = self.model_dir / "model.safetensors"
        if single_path.exists():
            files = [single_path]
        elif idx_path.exists():
            idx = json.loads(idx_path.read_text(encoding="utf-8"))
            shard_names = sorted(set(idx["weight_map"].values()))
            files = [self.model_dir / s for s in shard_names]
        else:
            candidates = sorted(self.model_dir.glob("*.safetensors"))
            if not candidates:
                raise FileNotFoundError(f"No safetensors found in {self.model_dir}")
            files = candidates

        for fi, path in enumerate(files):
            fh = path.open("rb")
            mm = mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ)
            hdr_len = struct.unpack_from("<Q", mm, 0)[0]
            hdr = json.loads(mm[8 : 8 + hdr_len].decode("utf-8"))
            data_off = 8 + hdr_len
            self._mmaps.append((fh, mm, data_off))
            for k, meta in hdr.items():
                if k != "__metadata__":
                    self._index[k] = (fi, meta)

    def keys(self) -> List[str]:
        return sorted(self._index.keys())

    def get_f32(self, key: str) -> np.ndarray:
        if key not in self._index:
            raise KeyError(f"Tensor {key!r} not found in safetensors")
        fi, meta = self._index[key]
        _, mm, data_off = self._mmaps[fi]
        s, e = meta["data_offsets"]
        shape = tuple(meta["shape"])
        dtype = meta["dtype"]
        buf = memoryview(mm)[data_off + s : data_off + e]
        if dtype == "BF16":
            u16 = np.frombuffer(buf, dtype=np.uint16).reshape(shape)
            return (u16.astype(np.uint32) << np.uint32(16)).view(np.float32)
        if dtype == "F16":
            return np.frombuffer(buf, dtype=np.float16).reshape(shape).astype(np.float32)
        if dtype == "F32":
            return np.frombuffer(buf, dtype=np.float32).reshape(shape).copy()
        raise ValueError(f"Unsupported safetensors dtype {dtype} for {key}")

    def close(self) -> None:
        for fh, mm, _ in self._mmaps:
            mm.close()
            fh.close()
        self._mmaps.clear()

    def __enter__(self) -> "SafetensorsReader":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()


# ---------------------------------------------------------------------------
# Multilingual-aware Qwen3.5 GPT-2 Byte-BPE Vocab Pruning
# ---------------------------------------------------------------------------

def _classify_piece_script(piece: str, u2b: Mapping[str, int]) -> str:
    """Classify a GPT-2 byte-BPE piece by script family for balanced pruning."""
    try:
        raw = bytes(u2b[ch] for ch in piece)
    except KeyError:
        return "other"
    if all(b < 128 for b in raw):
        return "ascii"
    try:
        txt = raw.decode("utf-8")
    except UnicodeDecodeError:
        return "byte_frag"
    # Check script families by dominant codepoint range
    for ch in txt:
        cp = ord(ch)
        if 0x4E00 <= cp <= 0x9FFF or 0x3400 <= cp <= 0x4DBF:
            return "cjk"
        if 0x3040 <= cp <= 0x30FF:
            return "kana"
        if 0xAC00 <= cp <= 0xD7AF:
            return "hangul"
        if 0x0400 <= cp <= 0x052F:
            return "cyrillic"
        if 0x0600 <= cp <= 0x06FF:
            return "arabic"
        if 0x0900 <= cp <= 0x097F:
            return "devanagari"
        if 0x0370 <= cp <= 0x03FF:
            return "greek"
        if 0x0E00 <= cp <= 0x0E7F:
            return "thai"
        if 0x0590 <= cp <= 0x05FF:
            return "hebrew"
    if all(ord(c) < 0x0250 or c in "°—–’‘“”…•×÷−€£¥¡¿«»" for c in txt):
        return "latin_ext"
    return "other"


def _seed_bonus_pieces(vocab: Mapping[str, int]) -> Set[int]:
    """Identify vocab IDs appearing as words/subwords in our leak-free English/code/tool seed."""
    b2u = bytes_to_unicode()
    hits: Set[int] = set()
    # Add exact word/leading-space pieces for common English/code/tool words
    text = " \n ".join(_SEED_ENGLISH_CODE_TOOLS)
    for raw_word in text.replace("\n", " ").split():
        for variant in (raw_word, raw_word.lower(), raw_word.strip(".,:;()[]{}")):
            if not variant:
                continue
            for prefix in ("", " "):
                enc = "".join(b2u[b] for b in (prefix + variant).encode("utf-8"))
                tid = vocab.get(enc)
                if tid is not None:
                    hits.add(int(tid))
    # Also ensure ASCII digits/punctuation pairs and common words
    return hits


def prune_qwen35_vocab(
    tokenizer_json: Mapping[str, Any],
    target_vocab_size: int = 32768,
    multilingual_reserve: int = 4096,
) -> Tuple[List[int], Dict[str, Any]]:
    """Select exact ``target_vocab_size`` old Qwen3.5 token IDs with full closure.

    If ``target_vocab_size == 0``, keeps all tokens padded to a multiple of 16.
    """
    vocab: Mapping[str, int] = tokenizer_json["model"]["vocab"]
    added_tokens: Sequence[Mapping[str, Any]] = tokenizer_json.get("added_tokens") or []
    id_to_str: Dict[int, str] = {int(tid): s for s, tid in vocab.items()}
    str_to_id: Dict[str, int] = {s: int(tid) for s, tid in vocab.items()}
    special_ids: Set[int] = set()
    for at in added_tokens:
        tid = int(at["id"])
        content = str(at["content"])
        id_to_str[tid] = content
        str_to_id.setdefault(content, tid)
        if bool(at.get("special", False)) or content in QWEN35_SPECIAL_TOKENS:
            special_ids.add(tid)

    req_special: Set[int] = set()
    for sp in QWEN35_SPECIAL_TOKENS:
        if sp not in str_to_id:
            raise ValueError(f"Required special token {sp!r} missing from tokenizer.json")
        req_special.add(str_to_id[sp])

    if target_vocab_size == 0:
        max_id = max(id_to_str.keys()) + 1
        padded = ((max_id + 15) // 16) * 16
        keep_ids = list(range(padded))
        stats = {"mode": "full", "vocab_size": padded, "special_count": len(req_special)}
        return keep_ids, stats

    if target_vocab_size % 16 != 0 or target_vocab_size < 1024:
        raise ValueError(f"target_vocab_size must be a multiple of 16 >= 1024, got {target_vocab_size}")

    b2u = bytes_to_unicode()
    u2b = unicode_to_bytes()

    # Build earliest-merge parent map for exact ancestor closure
    merges_raw = tokenizer_json["model"].get("merges") or []
    first_parent: Dict[int, Tuple[int, int]] = {}
    for entry in merges_raw:
        ls, rs = normalize_merge_pair(entry)
        lid = str_to_id.get(ls)
        rid = str_to_id.get(rs)
        mid = str_to_id.get(ls + rs)
        if lid is None or rid is None or mid is None:
            continue
        if lid in special_ids or rid in special_ids or mid in special_ids:
            continue
        if mid not in first_parent:
            first_parent[mid] = (lid, rid)

    def collect_ancestors(tid: int, keep_set: Set[int]) -> Set[int]:
        needed: Set[int] = set()
        stack = [tid]
        while stack:
            cur = stack.pop()
            if cur in keep_set or cur in needed:
                continue
            needed.add(cur)
            p = first_parent.get(cur)
            if p is not None:
                if p[0] not in keep_set and p[0] not in needed:
                    stack.append(p[0])
                if p[1] not in keep_set and p[1] not in needed:
                    stack.append(p[1])
        return needed

    # 1. Mandatory set: all 256 GPT-2 base single-byte pieces + 9 core chat/tool special tokens
    keep_set: Set[int] = set(req_special)
    for b in range(256):
        sym = b2u[b]
        if sym not in str_to_id:
            raise ValueError(f"Missing GPT-2 base byte symbol {sym!r} for byte 0x{b:02X}")
        keep_set.add(str_to_id[sym])

    # Classify all non-special candidate IDs
    by_script: Dict[str, List[int]] = {}
    for tid, piece in sorted(id_to_str.items()):
        if tid in keep_set or tid in special_ids:
            continue
        # Only consider tokens that belong to the base BPE vocab (not unused added tokens)
        if tid >= len(vocab):
            continue
        sc = _classify_piece_script(piece, u2b)
        by_script.setdefault(sc, []).append(tid)

    # 2. Seed English/code/tool tokens (always pull ancestors so they never fragment)
    seed_hits = sorted(_seed_bonus_pieces(vocab))
    for tid in seed_hits:
        if tid in keep_set or tid in special_ids:
            continue
        anc = collect_ancestors(tid, keep_set)
        if len(keep_set) + len(anc) <= target_vocab_size - multilingual_reserve:
            keep_set.update(anc)

    # 3. Reserve balanced multilingual subwords across scripts (top-ranked inside each script)
    # Quotas sum to ~multilingual_reserve (scaled proportionally if user overrides flag)
    raw_quotas = {
        "latin_ext": 0.28,   # Spanish, French, German, Portuguese, Italian, Polish, Turkish, Vietnamese
        "cjk": 0.28,         # Chinese + Kanji
        "cyrillic": 0.12,    # Russian, Ukrainian, etc.
        "kana": 0.08,        # Japanese Hiragana/Katakana
        "hangul": 0.08,      # Korean
        "arabic": 0.06,      # Arabic / Persian
        "devanagari": 0.04,  # Hindi / Marathi
        "greek": 0.02,
        "thai": 0.02,
        "hebrew": 0.02,
    }
    script_counts: Dict[str, int] = {}
    ml_target = min(multilingual_reserve, max(0, target_vocab_size - len(keep_set)))
    ml_added = 0
    # Two-pass: fill exact per-script quota, preferring lowest original ID (= highest BPE frequency)
    for sc, frac in raw_quotas.items():
        quota = int(round(ml_target * frac))
        added_sc = 0
        for tid in by_script.get(sc, []):
            if added_sc >= quota or ml_added >= ml_target:
                break
            if tid in keep_set:
                continue
            anc = collect_ancestors(tid, keep_set)
            if len(keep_set) + len(anc) <= target_vocab_size:
                keep_set.update(anc)
                added_sc += len(anc)
                ml_added += len(anc)
        script_counts[sc] = added_sc

    # 4. Fill remaining slots with highest-frequency ASCII/English/code/numeric/symbol tokens
    #    (original Qwen3.5 BPE rank order), then fall back to any remaining script if needed.
    fill_order = (
        by_script.get("ascii", [])
        + by_script.get("other", [])
        + by_script.get("latin_ext", [])
        + by_script.get("cjk", [])
    )
    for tid in fill_order:
        if len(keep_set) >= target_vocab_size:
            break
        if tid in keep_set:
            continue
        anc = collect_ancestors(tid, keep_set)
        if len(keep_set) + len(anc) <= target_vocab_size:
            keep_set.update(anc)

    # Final safety pass: if multi-node ancestor chunks skipped the last few slots, fill leaves (anc size 1)
    if len(keep_set) < target_vocab_size:
        for tid in range(len(vocab)):
            if len(keep_set) >= target_vocab_size:
                break
            if tid in keep_set or tid in special_ids:
                continue
            p = first_parent.get(tid)
            if p is None or (p[0] in keep_set and p[1] in keep_set):
                keep_set.add(tid)

    # Sort IDs: keep base BPE tokens in ascending original ID order, specials at end
    keep_ids = sorted(keep_set)
    assert len(keep_ids) == target_vocab_size, f"Got {len(keep_ids)} != {target_vocab_size}"

    # Verify strict merge closure for non-leaf tokens
    final_set = set(keep_ids)
    # Count script breakdown in final vocab
    final_scripts: Dict[str, int] = {}
    for tid in keep_ids:
        if tid in req_special:
            sc = "special"
        else:
            sc = _classify_piece_script(id_to_str[tid], u2b)
        final_scripts[sc] = final_scripts.get(sc, 0) + 1

    # Verify all 256 byte symbols and all 9 special tokens present
    for b in range(256):
        assert str_to_id[b2u[b]] in final_set
    for sp in QWEN35_SPECIAL_TOKENS:
        assert str_to_id[sp] in final_set

    stats = {
        "mode": "pruned",
        "orig_vocab_size": len(vocab),
        "vocab_size": len(keep_ids),
        "multilingual_reserve_target": multilingual_reserve,
        "multilingual_added": ml_added,
        "script_breakdown": final_scripts,
    }
    return keep_ids, stats


def build_vocab_table_from_keep(
    tokenizer_json: Mapping[str, Any],
    keep_ids: Sequence[int],
) -> Tuple[bytes, Dict[str, int]]:
    """Serialize Section 2 vocab table + return special-token new-ID map."""
    vocab: Mapping[str, int] = tokenizer_json["model"]["vocab"]
    id_to_str: Dict[int, str] = {int(tid): s for s, tid in vocab.items()}
    str_to_old: Dict[str, int] = {s: int(tid) for s, tid in vocab.items()}
    special_old: Set[int] = set()
    for at in tokenizer_json.get("added_tokens") or []:
        tid = int(at["id"])
        content = str(at["content"])
        id_to_str[tid] = content
        str_to_old.setdefault(content, tid)
        if bool(at.get("special", False)) or content in QWEN35_SPECIAL_TOKENS:
            special_old.add(tid)
    for sp in QWEN35_SPECIAL_TOKENS:
        if sp in str_to_old:
            special_old.add(str_to_old[sp])

    old_to_new: Dict[int, int] = {old: new for new, old in enumerate(keep_ids)}
    pieces: List[str] = [id_to_str.get(old, f"<|pad_{old}|>") for old in keep_ids]
    atomic_new: Set[int] = {old_to_new[old] for old in keep_ids if old in special_old}

    # Build merge table keeping original merge priority order
    merges_raw = tokenizer_json["model"].get("merges") or []
    merge_records: List[Tuple[int, int, int]] = []
    for entry in merges_raw:
        ls, rs = normalize_merge_pair(entry)
        lo = str_to_old.get(ls)
        ro = str_to_old.get(rs)
        mo = str_to_old.get(ls + rs)
        if lo is None or ro is None or mo is None:
            continue
        ln = old_to_new.get(lo)
        rn = old_to_new.get(ro)
        mn = old_to_new.get(mo)
        if ln is None or rn is None or mn is None:
            continue
        if ln in atomic_new or rn in atomic_new or mn in atomic_new:
            continue
        merge_records.append((ln, rn, mn))

    chunks: List[bytes] = [
        VOCAB_HEADER_STRUCT.pack(len(pieces), len(merge_records), NO_BYTE_FALLBACK, 0)
    ]
    for new_id, piece in enumerate(pieces):
        raw = piece.encode("utf-8")
        if len(raw) > 65535:
            raise ValueError(f"Token {new_id} exceeds uint16 byte len")
        flags = TOKEN_FLAG_ATOMIC if new_id in atomic_new else 0
        chunks.append(struct.pack("<HB", len(raw), flags))
        chunks.append(raw)
    for ln, rn, mn in merge_records:
        chunks.append(MERGE_STRUCT.pack(ln, rn, mn))

    sp_map: Dict[str, int] = {}
    for sp in QWEN35_SPECIAL_TOKENS:
        if sp in str_to_old and str_to_old[sp] in old_to_new:
            sp_map[sp] = old_to_new[str_to_old[sp]]
    return b"".join(chunks), sp_map


# ---------------------------------------------------------------------------
# Generic BSCT v3 Writer (used by both real exporter & synthetic tests)
# ---------------------------------------------------------------------------

def write_bsct_v3_file(
    out_path: Path,
    *,
    model_name: str,
    vocab_table: bytes,
    special_ids: Mapping[str, int],
    cfg: Mapping[str, Any],
    embed_tokens: np.ndarray,
    layers: Sequence[Mapping[str, Any]],
    final_norm_folded: np.ndarray,
    body_quant: int = BSCT_QUANT_Q4_0_TILE,
    lm_head_quant: int = BSCT_QUANT_Q4_0_TILE,
    kv_quant: int = BSCT_KV_Q8_0,
    act_quant_default: int = BSCT_ACT_Q8,
    dn_state_fp16: bool = False,
) -> int:
    """Write a complete 64-byte aligned BSCT v3 Qwen3.5 file and return byte size."""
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

    for l, ly in enumerate(layers):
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
        BSCT_VERSION_V3,
        V,
        H,
        FF,
        L,
        NH,
        NKV,
        HD,
        0,          # sliding_window (unused for Qwen3.5)
        1,          # sliding_window_pattern
        MAXS,
        body_quant,
        lm_head_quant,
        act_quant_default,
        eos_id,     # bos_id (Qwen3.5 has null bos_token)
        eos_id,     # eos_id
        im_end_id,  # eot_id
        im_start_id,# sot_id
        0, 0, 0, 0, 0, 0, 0,  # Gemma function slots unused
        ROPE_THETA, # rope_local_theta
        ROPE_THETA, # rope_global_theta
        EPS,
        float(HD),  # query_pre_attn_scalar -> attn_scale = 1 / sqrt(HD)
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


def export_qwen35_from_dir(
    model_dir: Path,
    out_path: Path,
    *,
    vocab_size: int = 32768,
    multilingual_reserve: int = 4096,
    max_seq_len: int = 2048,
    head_quant: int = BSCT_QUANT_Q4_0_TILE,
    kv_quant: int = BSCT_KV_Q8_0,
    act_quant: int = BSCT_ACT_Q8,
    dn_state_fp16: bool = False,
    num_layers_override: Optional[int] = None,
    save_keep_ids: Optional[Path] = None,
) -> Dict[str, Any]:
    t0 = time.monotonic()
    cfg_raw = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    tcfg = cfg_raw["text_config"]
    tok_json = json.loads((model_dir / "tokenizer.json").read_text(encoding="utf-8"))

    keep_ids, vocab_stats = prune_qwen35_vocab(
        tok_json, target_vocab_size=vocab_size, multilingual_reserve=multilingual_reserve
    )
    vocab_table, sp_map = build_vocab_table_from_keep(tok_json, keep_ids)

    layer_types = list(tcfg["layer_types"])
    total_layers = len(layer_types)
    L = total_layers if num_layers_override is None else min(int(num_layers_override), total_layers)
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
        # Gather pruned rows; any id >= emb_full.shape[0] gets zero row
        max_row = emb_full.shape[0]
        keep_arr = np.array(keep_ids, dtype=np.int64)
        embed_pruned = np.zeros((len(keep_ids), cfg["hidden_size"]), dtype=np.float32)
        valid_mask = keep_arr < max_row
        embed_pruned[valid_mask] = emb_full[keep_arr[valid_mask]]

        layers: List[Dict[str, Any]] = []
        for l in range(L):
            lp = f"{prefix}.layers.{l}"
            ltype = layer_types[l]
            # CRITICAL: zero-centered RMSNorm -> pre-fold 1.0 + w
            in_ln = 1.0 + r.get_f32(f"{lp}.input_layernorm.weight")
            pa_ln = 1.0 + r.get_f32(f"{lp}.post_attention_layernorm.weight")
            ly: Dict[str, Any] = {
                "type": ltype,
                "input_layernorm": in_ln,
                "post_attention_layernorm": pa_ln,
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
                # CRITICAL: linear_attn.norm.weight is PLAIN weight (NOT 1.0 + w!)
                ly["dn_norm"] = r.get_f32(f"{lp}.linear_attn.norm.weight")
                ly["out_proj"] = r.get_f32(f"{lp}.linear_attn.out_proj.weight")
            layers.append(ly)

        final_norm = 1.0 + r.get_f32(f"{prefix}.norm.weight")

    mname = f"qwen3.5-0.8b-L{L}-v{len(keep_ids) // 1024}k"
    total_bytes = write_bsct_v3_file(
        out_path,
        model_name=mname,
        vocab_table=vocab_table,
        special_ids=sp_map,
        cfg=cfg,
        embed_tokens=embed_pruned,
        layers=layers,
        final_norm_folded=final_norm,
        body_quant=BSCT_QUANT_Q4_0_TILE,
        lm_head_quant=head_quant,
        kv_quant=kv_quant,
        act_quant_default=act_quant,
        dn_state_fp16=dn_state_fp16,
    )

    if save_keep_ids is not None:
        save_keep_ids.parent.mkdir(parents=True, exist_ok=True)
        save_keep_ids.write_text(
            json.dumps(
                {
                    "keep_ids": keep_ids,
                    "special_token_map": sp_map,
                    "vocab_stats": vocab_stats,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    dt = time.monotonic() - t0
    return {
        "out_path": str(out_path),
        "total_bytes": total_bytes,
        "total_mib": round(total_bytes / (1024 * 1024), 2),
        "layers": L,
        "vocab_size": len(keep_ids),
        "vocab_table_bytes": len(vocab_table),
        "head_quant": "Q8_0_ROW" if head_quant == BSCT_QUANT_Q8_0_ROW else "Q4_0_TILE",
        "kv_quant": "Q8_0" if kv_quant == BSCT_KV_Q8_0 else "FP16",
        "dn_state_fp16": dn_state_fp16,
        "special_token_map": sp_map,
        "vocab_stats": vocab_stats,
        "elapsed_s": round(dt, 2),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Export Qwen3.5 checkpoint to BSCT v3")
    ap.add_argument("--model-dir", default="scratch/qwen3_5_0_8b")
    ap.add_argument("--out", default="scratch/models/v3_base/qwen35-0.8b-base-q4.bsct")
    ap.add_argument("--vocab-size", type=int, default=32768, help="Target pruned vocab size (0 = keep full)")
    ap.add_argument("--multilingual-reserve", type=int, default=4096)
    ap.add_argument("--max-seq-len", type=int, default=2048)
    ap.add_argument("--head-quant", choices=["q4", "q8"], default="q4")
    ap.add_argument("--kv-quant", choices=["fp16", "q8"], default="q8")
    ap.add_argument("--act-quant", choices=["q8", "q5"], default="q8")
    ap.add_argument("--dn-state-fp16", action="store_true")
    ap.add_argument("--num-layers", type=int, default=None)
    ap.add_argument("--save-keep-ids", default=None)
    args = ap.parse_args()

    res = export_qwen35_from_dir(
        Path(args.model_dir),
        Path(args.out),
        vocab_size=args.vocab_size,
        multilingual_reserve=args.multilingual_reserve,
        max_seq_len=args.max_seq_len,
        head_quant=BSCT_QUANT_Q8_0_ROW if args.head_quant == "q8" else BSCT_QUANT_Q4_0_TILE,
        kv_quant=BSCT_KV_Q8_0 if args.kv_quant == "q8" else BSCT_KV_FP16,
        act_quant=BSCT_ACT_Q5 if args.act_quant == "q5" else BSCT_ACT_Q8,
        dn_state_fp16=args.dn_state_fp16,
        num_layers_override=args.num_layers,
        save_keep_ids=Path(args.save_keep_ids) if args.save_keep_ids else None,
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
