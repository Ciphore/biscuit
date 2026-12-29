# BSCT v2 — Project Biscuit Binary Model Format Specification

Zero-copy, 64-byte-aligned binary format extending BSCT v1 to support both **Gemma 3 (`arch_type = 0`)** and **Qwen3 (`arch_type = 1`, vocab-pruned `474M`)** on 64-bit ARMv8.0 Cortex-A53 (`MT8163`, 512 MiB RAM) using hand-tuned T-MAC NEON `vqtbl1q_u8` bit-serial kernels.

> **Header Size Compatibility Note (verified against `engine/src/bsct.h`):**
> `bsct_header_t` in `engine/src/bsct.h` is **512 bytes** (`_Static_assert(sizeof(bsct_header_t) == 512)`), with `model_name[64]` at offset `152` (`0x98..0xD7`) and `uint8_t reserved[296]` starting at offset **`216` (`0xD8..0x1FF`)**.
> BSCT v2 preserves **every single v1 field at its exact offset `0x00..0xD7`** and places its 11 new `uint32_t` extension fields at the start of `reserved[]` (`0xD8..0x103`, 44 bytes), leaving `252` zero-filled bytes (`0x104..0x1FF`) to total **512 bytes**.

All multi-byte integers and floats are **little-endian**. Every major section and every tensor starts on a **64-byte boundary** (zero-padded between tensors).

---

## 1. File Header (512 bytes, offset `0x000..0x1FF`)

### Base v1 Fields (exact unchanged offsets `0x00..0xD7`)

| Offset (dec) | Offset (hex) | Type | Field | Qwen3-474M Value / Description |
|---:|---:|---|---|---|
| 0 | `0x00` | `char[4]` | `magic` | `"BSCT"` (`0x42, 0x53, 0x43, 0x54`) |
| 4 | `0x04` | `u32` | `version` | **`2`** |
| 8 | `0x08` | `u32` | `vocab_size` | `32768` (must be `% 16 == 0`) |
| 12 | `0x0C` | `u32` | `hidden_size` | `1024` |
| 16 | `0x10` | `u32` | `intermediate_size` | `3072` |
| 20 | `0x14` | `u32` | `num_layers` | `28` |
| 24 | `0x18` | `u32` | `num_heads` | `16` |
| 28 | `0x1C` | `u32` | `num_kv_heads` | `8` |
| 32 | `0x20` | `u32` | `head_dim` | `128` |
| 36 | `0x24` | `u32` | `sliding_window` | `0` (disabled; full causal attention on all layers) |
| 40 | `0x28` | `u32` | `sliding_window_pattern` | `1` (every layer is full attention) |
| 44 | `0x2C` | `u32` | `max_seq_len` | `768` |
| 48 | `0x30` | `u32` | `body_quant` | `1` = `QUANT_Q4_0_TILE` |
| 52 | `0x34` | `u32` | `lm_head_quant` | `1` = `QUANT_Q4_0_TILE` |
| 56 | `0x38` | `u32` | `act_quant_default` | `1` = `ACT_Q5_S8` (1-LUT `[-31..+31]`) |
| 60 | `0x3C` | `u32` | `bos_id` | Remapped `<|endoftext|>` (used as base/pad token ID; Qwen3 has no distinct BOS) |
| 64 | `0x40` | `u32` | `eos_id` | Remapped `<|endoftext|>` |
| 68 | `0x44` | `u32` | `eot_id` | Remapped `<|im_end|>` |
| 72 | `0x48` | `u32` | `sot_id` | Remapped `<|im_start|>` |
| 76 | `0x4C` | `u32` | `sfd_id` | `0` (unused for Qwen3) |
| 80 | `0x50` | `u32` | `efd_id` | `0` (unused for Qwen3) |
| 84 | `0x54` | `u32` | `sfc_id` | Remapped `<tool_call>` (aliases `tc_start_id`) |
| 88 | `0x58` | `u32` | `efc_id` | Remapped `</tool_call>` (aliases `tc_end_id`) |
| 92 | `0x5C` | `u32` | `sfr_id` | Remapped `<tool_response>` (aliases `tr_start_id`) |
| 96 | `0x60` | `u32` | `efr_id` | Remapped `</tool_response>` (aliases `tr_end_id`) |
| 100 | `0x64` | `u32` | `escape_id` | `0` (unused for Qwen3) |
| 104 | `0x68` | `f32` | `rope_local_theta` | `1000000.0f` |
| 108 | `0x6C` | `f32` | `rope_global_theta` | `1000000.0f` |
| 112 | `0x70` | `f32` | `rms_norm_eps` | `1e-6f` |
| 116 | `0x74` | `f32` | `query_pre_attn_scalar` | `128.0f` (`= (float)head_dim`, attn scale `= 1 / sqrt(128)`) |
| 120 | `0x78` | `u64` | `vocab_table_offset` | `512` (64-byte aligned start of Section 2) |
| 128 | `0x80` | `u64` | `vocab_table_bytes` | Exact byte length of Section 2 |
| 136 | `0x88` | `u64` | `weights_offset` | `align64(vocab_table_offset + vocab_table_bytes)` |
| 144 | `0x90` | `u64` | `total_bytes` | Total file size in bytes |
| 152 | `0x98` | `char[64]` | `model_name` | Null-terminated ASCII identifier, e.g. `"biscuit-qwen3-474m-q4_0"` |

### BSCT v2 Extension Fields (replacing start of `reserved[296]` at offset `0xD8..0x1FF`)

| Offset (dec) | Offset (hex) | Type | Field | Value / Description |
|---:|---:|---|---|---|
| 216 | `0xD8` | `u32` | `arch_type` | `0` = `GEMMA3`, `1` = `QWEN3` |
| 220 | `0xDC` | `u32` | `kv_quant` | `0` = `FP16`, `1` = `Q8_0` |
| 224 | `0xE0` | `u32` | `tok_type` | `0` = `GEMMA_SP_BPE`, `1` = `GPT2_BYTE_BPE` |
| 228 | `0xE4` | `u32` | `im_start_id` | `<|im_start|>` token ID |
| 232 | `0xE8` | `u32` | `im_end_id` | `<|im_end|>` token ID |
| 236 | `0xEC` | `u32` | `think_start_id` | `<think>` token ID |
| 240 | `0xF0` | `u32` | `think_end_id` | `</think>` token ID |
| 244 | `0xF4` | `u32` | `tc_start_id` | `<tool_call>` token ID |
| 248 | `0xF8` | `u32` | `tc_end_id` | `</tool_call>` token ID |
| 252 | `0xFC` | `u32` | `tr_start_id` | `<tool_response>` token ID |
| 256 | `0x100` | `u32` | `tr_end_id` | `</tool_response>` token ID |
| 260 | `0x104` | `u8[252]` | `reserved` | Zero-filled (`0x00`) to byte `512` (`0x200`) |

---

## 2. Embedded Tokenizer Table (offset `vocab_table_offset = 512`, 64-byte aligned)

Identical binary container to BSCT v1:

1. Sub-header (16 bytes, `<4I`):
   - `u32 num_tokens` (must equal `header.vocab_size`)
   - `u32 num_merges`
   - `u32 byte_fallback_start` (`0xFFFFFFFF` when `tok_type == 1`, since GPT-2 byte-BPE represents all 256 raw bytes natively via `bytes_to_unicode()`)
   - `u32 flags` (`0`)
2. Token table (`num_tokens` sequential variable-length records for IDs `0 .. num_tokens - 1`):
   - `u16 len` (UTF-8 byte length of piece string)
   - `u8 flags` (`bit 0 = 1` for atomic special/control tokens matched before pre-tokenization: `<|endoftext|>`, `<|im_start|>`, `<|im_end|>`, `<tool_call>`, `</tool_call>`, `<tool_response>`, `</tool_response>`, `<think>`, `</think>`)
   - `u8 bytes[len]` (raw UTF-8 bytes of the GPT-2 byte-BPE piece string, e.g. `Ġhello` where `Ġ` = `U+0120` encodes space `0x20`, `Ċ` = `U+010A` encodes `\n` `0x0A`)
3. Merge table (`num_merges` records, sorted by BPE merge priority rank `0 .. num_merges - 1`):
   - `u32 left_id`
   - `u32 right_id`
   - `u32 merged_id`

### Encoding Rules (`tok_type == 1`, `GPT2_BYTE_BPE`)
1. Split input text around atomic special tokens (`flags & 1`), longest-first, emitting their exact atomic IDs.
2. For each non-atomic segment, split into pre-tokens with the exact Qwen2/Qwen3 regex:
   ```text
   (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
   ```
   (Single-digit `\p{N}` splitting matches Qwen3's exact `Split(behavior=Isolated)` digit rule!)
3. Encode each pre-token's UTF-8 bytes through GPT-2 `bytes_to_unicode()` into a sequence of single-character Unicode symbols, then look up each symbol's token ID (all 256 byte symbols are guaranteed present after vocab surgery!).
4. Iteratively merge the adjacent pair `(id[i], id[i+1])` with the **lowest merge rank** until no mergeable pair remains.

### Decoding Rules (`tok_type == 1`, `GPT2_BYTE_BPE`)
1. Atomic special tokens emit empty string if `skip_special=true`, else their literal UTF-8 bytes.
2. Normal tokens map each Unicode codepoint through `unicode_to_bytes()` (inverse of GPT-2 `bytes_to_unicode()`) and accumulate raw bytes; decode the complete byte buffer as UTF-8 (`errors="replace"`).

---

## 3. Weight Tensors (`arch_type == 1`, `QWEN3`, starting at `weights_offset`)

All quantized matrices use the **exact same `QUANT_Q4_0_TILE` (16×32, 288 B/tile)** layout as BSCT v1.
Every tensor starts on a **64-byte boundary**.

All Qwen3 RMSNorm weights are stored as **plain `float32`** (NOT `1.0 + w` pre-folded!).

### Exact Tensor Order

1. `embed_tokens` (tied with `lm_head`): `(V, H)` = `(32768, 1024)`, `lm_head_quant` (`QUANT_Q4_0_TILE`) — `18,874,368` B (`18.00 MiB`)
2. For each layer `l = 0 .. num_layers - 1` (`0..27`):
   1. `layers[l].input_layernorm`: `float32 (H,)` = `(1024,)` — `4,096` B
   2. `layers[l].q_norm`: `float32 (head_dim,)` = `(128,)` — `512` B
   3. `layers[l].k_norm`: `float32 (head_dim,)` = `(128,)` — `512` B
   4. `layers[l].qkv_proj` (fused `[q_proj; k_proj; v_proj]`): `(q_dim + 2*kv_dim, H)` = `(4096, 1024)`, `body_quant` (`QUANT_Q4_0_TILE`) — `2,359,296` B
   5. `layers[l].o_proj`: `(H, q_dim)` = `(1024, 2048)`, `body_quant` (`QUANT_Q4_0_TILE`) — `1,179,648` B
   6. `layers[l].post_attention_layernorm`: `float32 (H,)` = `(1024,)` — `4,096` B
   7. `layers[l].gate_up_proj` (fused `[gate_proj; up_proj]`): `(2*FF, H)` = `(6144, 1024)`, `body_quant` (`QUANT_Q4_0_TILE`) — `3,538,944` B
   8. `layers[l].down_proj`: `(H, FF)` = `(1024, 3072)`, `body_quant` (`QUANT_Q4_0_TILE`) — `1,769,472` B
3. `final_norm`: `float32 (H,)` = `(1024,)` — `4,096` B

### Exact Qwen3-474M Size Breakdown (`Q4_0_TILE`)
- Parameter count: `474,021,888` (`embed=33.55M`, `28 layers=440.47M`, `final_norm=1024`).
- Total weight tensor bytes: `266,862,592` B (**`254.50 MiB`**).
- Header (`512` B) + GPT-2 byte-BPE vocab table (`~0.8 MiB`) + weights = **`~255.3 MiB`**.
- `Q8_0` KV cache (`L=28, kv_dim=1024, max_seq_len=768`): `28 × 2 × 768 × (1024/32) × 34` = **`44.59 MiB`** (vs `86.0 MiB` in FP16!).
- Every matrix dimension (`32768, 1024, 3072, 2048, 4096, 6144, 128`) is an exact multiple of `16`, `32`, and `128`.

---

## 4. Exact Qwen3 Forward-Pass Math (`arch_type == 1`)

For input token `tok` at sequence position `pos`:
1. `x = dequant_row(embed_tokens, tok)` (**NO** `sqrt(hidden_size)` scaling!).
2. For each layer `l = 0 .. num_layers - 1`:
   - `h = rms_norm(x, input_layernorm, rms_norm_eps)` (plain weight multiplication)
   - `[q, k, v] = gemv(qkv_proj, h)` (`q`: `16 × 128`, `k`: `8 × 128`, `v`: `8 × 128`)
   - Apply `rms_norm(..., q_norm, rms_norm_eps)` per Q head (`0..15`) and `rms_norm(..., k_norm, rms_norm_eps)` per K head (`0..7`).
   - Apply half-split RoPE at position `pos` with `theta = rope_global_theta` (`1000000.0f`) on all layers:
     - For `i = 0 .. head_dim/2 - 1`: `freq = 1.0f / powf(theta, (2.0f * i) / head_dim)`, `ang = pos * freq`, rotate `(v[i], v[i + half])` by `(cos(ang), sin(ang))`.
   - Store `k`, `v` into KV cache at slot `pos`:
     - If `kv_quant == 0 (FP16)`: round to IEEE-754 `fp16`.
     - If `kv_quant == 1 (Q8_0)`: group-32 symmetric quantization per 32-elem block (`d = fp16(amax / 127.0f)`, `qs[j] = clamp(roundf(v[j] / d), -127, 127)`).
   - Grouped-Query Attention (`group_size = num_heads / num_kv_heads = 2`; Q head `h` uses KV head `h / 2`):
     - Attend causally over `t ∈ [0 .. pos]` (or `[max(0, pos - sliding_window + 1) .. pos]` if `sliding_window > 0`).
     - `score[t] = dot(q[head], dequant(K[t, kvh])) / sqrtf(query_pre_attn_scalar)` (`1 / sqrt(128)`).
     - `probs = softmax(scores)`, `attn_out[head] = sum_t probs[t] * dequant(V[t, kvh])`.
   - `o = gemv(o_proj, attn_out)`
   - `x = x + o` (NO `post_attention_layernorm` before residual add!)
   - `h2 = rms_norm(x, post_attention_layernorm, rms_norm_eps)`
   - `[gate, up] = gemv(gate_up_proj, h2)`
   - `ff = silu(gate) * up`, where `silu(z) = z / (1.0f + expf(-z))`
   - `d = gemv(down_proj, ff)`
   - `x = x + d` (NO `post_feedforward_layernorm`!)
3. `x_final = rms_norm(x, final_norm, rms_norm_eps)`
4. `logits = gemv(embed_tokens, x_final)` (`vocab_size` floats).
