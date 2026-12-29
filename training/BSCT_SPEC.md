# BSCT v1 — Project Biscuit Binary Model Format Specification

Zero-copy, 64-byte-aligned binary format for running vocab-pruned `Gemma3ForCausalLM` (`FunctionGemma-270M-IT`) models on 64-bit ARMv8.0 Cortex-A53 (`MT8163`, 512 MiB RAM) using hand-tuned T-MAC NEON `vqtbl1q_u8` bit-serial kernels.

Every matrix dimension of `FunctionGemma-116M (24k)` (`640, 1024, 1536, 2048, 4096, 24576`) is an exact multiple of both `16` (row tile) and `128` (k-block), eliminating all tail loops and padding.

All multi-byte integers and floats are **little-endian**. All major sections and every tensor start on a **64-byte boundary** (zero-padded between tensors).

---

## 1. File Header (512 bytes, offset `0`)

| Offset | Type | Field | Value / Description |
|---:|---|---|---|
| 0 | `char[4]` | `magic` | `"BSCT"` (`0x42, 0x53, 0x43, 0x54`) |
| 4 | `u32` | `version` | `1` |
| 8 | `u32` | `vocab_size` | e.g. `24576` (must be `% 16 == 0`) |
| 12 | `u32` | `hidden_size` | `640` |
| 16 | `u32` | `intermediate_size` | `2048` |
| 20 | `u32` | `num_layers` | `18` |
| 24 | `u32` | `num_heads` | `4` |
| 28 | `u32` | `num_kv_heads` | `1` |
| 32 | `u32` | `head_dim` | `256` |
| 36 | `u32` | `sliding_window` | `512` |
| 40 | `u32` | `sliding_window_pattern` | `6` (layer `l` is full-attn iff `(l + 1) % 6 == 0`: layers `5, 11, 17`) |
| 44 | `u32` | `max_seq_len` | `1024` |
| 48 | `u32` | `body_quant` | `1` = `QUANT_Q4_0_TILE`, `2` = `QUANT_I2_TILE` |
| 52 | `u32` | `lm_head_quant` | `1` = `QUANT_Q4_0_TILE`, `3` = `QUANT_Q8_0_ROW` |
| 56 | `u32` | `act_quant_default` | `0` = `Q8_0` (2-LUT / exact), `1` = `Q5_S8` (1-LUT `[-31..+31]`) |
| 60 | `u32` | `bos_id` | `2` |
| 64 | `u32` | `eos_id` | `1` |
| 68 | `u32` | `eot_id` | `106` (`<end_of_turn>`) |
| 72 | `u32` | `sot_id` | `105` (`<start_of_turn>`) |
| 76 | `u32` | `sfd_id` | `46` (`<start_function_declaration>`) |
| 80 | `u32` | `efd_id` | `47` (`<end_function_declaration>`) |
| 84 | `u32` | `sfc_id` | `48` (`<start_function_call>`) |
| 88 | `u32` | `efc_id` | `49` (`<end_function_call>`) |
| 92 | `u32` | `sfr_id` | `50` (`<start_function_response>`) |
| 96 | `u32` | `efr_id` | `51` (`<end_function_response>`) |
| 100 | `u32` | `escape_id` | `52` (`<escape>`) |
| 104 | `f32` | `rope_local_theta` | `10000.0f` |
| 108 | `f32` | `rope_global_theta` | `1000000.0f` |
| 112 | `f32` | `rms_norm_eps` | `1e-6f` |
| 116 | `f32` | `query_pre_attn_scalar` | `256.0f` (attn scale = `1.0f / sqrtf(query_pre_attn_scalar)`) |
| 120 | `u64` | `vocab_table_offset` | 64-byte aligned offset to Section 2 (`512`) |
| 128 | `u64` | `vocab_table_bytes` | Exact byte length of Section 2 |
| 136 | `u64` | `weights_offset` | 64-byte aligned offset to Section 3 |
| 144 | `u64` | `total_bytes` | Total file size in bytes |
| 152 | `char[64]` | `model_name` | Null-terminated ASCII model identifier |
| 216 | `u8[296]` | `reserved` | Zero-filled (`0x00`) |

---

## 2. Embedded BPE Tokenizer Table (offset `vocab_table_offset`, 64-byte aligned)

1. Sub-header (16 bytes):
   - `u32 num_tokens` (must equal `header.vocab_size`)
   - `u32 num_merges`
   - `u32 byte_fallback_start` (`238`, covering `<0x00>..<0xFF>` at IDs `238..493`)
   - `u32 flags` (`0`)
2. Token table (`num_tokens` sequential variable-length records for IDs `0 .. num_tokens - 1`):
   - `u16 len` (UTF-8 byte length of piece string)
   - `u8 flags` (`bit 0 = 1` for atomic control/special tokens matched before BPE: `<pad>`, `<eos>`, `<bos>`, `<unk>`, `<start_function_declaration>`, `<end_function_declaration>`, `<start_function_call>`, `<end_function_call>`, `<start_function_response>`, `<end_function_response>`, `<escape>`, `<start_of_turn>`, `<end_of_turn>`)
   - `u8 bytes[len]` (raw UTF-8 piece bytes; SentencePiece space is `▁` = `0xE2 0x96 0x81`)
3. Merge table (`num_merges` records, sorted by BPE merge priority rank `0 .. num_merges - 1`):
   - `u32 left_id`
   - `u32 right_id`
   - `u32 merged_id`

**Encoding Rules (exact FunctionGemma BPE parity):**
1. Split input text around atomic control tokens (`flags & 1`), preserving exact atomic IDs.
2. For each non-atomic text segment:
   - Replace every ASCII space `' '` (`0x20`) with `'▁'` (`0xE2 0x96 0x81`).
   - Split segment into chunks using Gemma's `MergedWithPrevious` space-split rule (actually identical to encoding the whole segment when spaces are replaced by `▁`, except split *after* each `▁` run only if `Split(' ', MergedWithPrevious)` — wait: `normalizer` runs BEFORE `pre_tokenizer` in HF tokenizers! Because `normalizer` replaces `' '` with `'▁'` BEFORE `pre_tokenizer` splits on `' '`, `pre_tokenizer` finds NO `' '` left, so the entire normalized non-atomic segment is tokenized as ONE sequence of UTF-8 codepoints with byte-fallback `<0xXX>` for any codepoint not in vocab! Note: verify this directly against `AutoTokenizer` in `vocab_surgery.py`!).
   - Map each UTF-8 character to its vocab ID (or its UTF-8 bytes to `byte_fallback_start + byte_val` if absent).
   - Iteratively merge the adjacent pair `(id[i], id[i+1])` with the **lowest merge rank** until no mergeable pair remains.

**Decoding Rules:**
1. Atomic control tokens render as empty string (or their literal string when `skip_special=false`).
2. Byte-fallback IDs `byte_fallback_start .. byte_fallback_start + 255` emit raw byte `id - byte_fallback_start`.
3. Normal tokens emit their UTF-8 bytes with `'▁'` (`0xE2 0x96 0x81`) replaced by ASCII `' '`.

---

## 3. Weight Tensors (starting at `weights_offset`, EVERY tensor 64-byte aligned)

Let `align64(x) = (x + 63) & ~63`.

### Quantization Binary Layouts

#### `QUANT_Q4_0_TILE` (`1`) — 16-row × 32-col T-MAC bit-serial tiles
For matrix `W` of shape `(N, K)` (`N % 16 == 0`, `K % 32 == 0`), `nb = K / 32`, total size `(N / 16) * nb * 288` bytes.
- Quantization per row `r`, block `b = 0..nb-1` (32 floats `w[0..31]`):
  - `amax = max(|w[j]|)`
  - `d = amax / 7.0f` (stored as IEEE-754 `fp16`; if `amax == 0`, `d = 0`)
  - `q_signed = clamp(round(w[j] / d), -8, 7)` (or `0` if `d == 0`)
  - `q = q_signed + 8` (`uint8_t ∈ [0..15]`)
- Tile `(rt = r / 16, b)` at byte offset `((rt * nb) + b) * 288`:
  - `uint16_t dw[16]` (`32` bytes): `fp16` scales for rows `rt*16 + 0 .. rt*16 + 15`.
  - `uint8_t bp[8][4][8]` (`256` bytes): for group `g = 0..7` (cols `b*32 + g*4 + c`, `c = 0..3`), for bit-plane `p = 0..3`, for `j = 0..7`:
    - `lo_nib = sum_{c=0..3} (((q[rt*16 + j,     b*32 + g*4 + c] >> p) & 1) << c)`
    - `hi_nib = sum_{c=0..3} (((q[rt*16 + j + 8, b*32 + g*4 + c] >> p) & 1) << c)`
    - `bp[g][p][j] = (hi_nib << 4) | lo_nib`

#### `QUANT_I2_TILE` (`2`) — 16-row × 128-col T-MAC ternary bit-serial tiles
For matrix `W` of shape `(N, K)` (`N % 16 == 0`, `K % 128 == 0`), `nb128 = K / 128`, total size `(N / 16) * nb128 * 544` bytes.
- Quantization per row `r`, block `b = 0..nb128-1` (128 floats `w[0..127]`):
  - `d = mean(|w[j]|)` (BitNet 1.58b `absmean` scale, stored as IEEE-754 `fp16`; if `d < 1e-8`, `d = 0`)
  - `t = clamp(round(w[j] / d), -1, 1)` (`int8_t ∈ {-1, 0, +1}`, or `0` if `d == 0`)
- Tile `(rt = r / 16, b)` at byte offset `((rt * nb128) + b) * 544`:
  - `uint16_t dw[16]` (`32` bytes): `fp16` scales for rows `rt*16 + 0 .. rt*16 + 15`.
  - `uint8_t planes[4][8][2][8]` (`512` bytes): for sub-block `sb = 0..3` (32 cols), group `g = 0..7` (4 cols `b*128 + sb*32 + g*4 + c`, `c = 0..3`):
    - `planes[sb][g][0][j]` (`pi`, `8` bytes): low nibble = 4-bit mask where bit `c` is `1` iff `t[rt*16 + j, ...] == +1`; high nibble = same for row `rt*16 + j + 8`.
    - `planes[sb][g][1][j]` (`ni`, `8` bytes): low nibble = 4-bit mask where bit `c` is `1` iff `t[rt*16 + j, ...] == -1`; high nibble = same for row `rt*16 + j + 8`.

#### `QUANT_Q8_0_ROW` (`3`) — Row-major 32-element `Q8_0` blocks
For matrix `W` of shape `(N, K)` (`K % 32 == 0`), `nb = K / 32`, total size `N * nb * 34` bytes.
- Per row `r`, block `b`: `uint16_t d` (`fp16`, `amax / 127.0f`) followed by `int8_t qs[32]` (`clamp(round(w / d), -127, 127)`).

---

### Exact Tensor Order (each padded to 64-byte alignment)

All RMSNorm vectors are stored as `float32` with Gemma 3's `(1.0f + weight)` **ALREADY PRE-FOLDED** so inference simply multiplies `x * scale * norm[i]`.

1. `embed_tokens` (tied with `lm_head`): shape `(vocab_size, hidden_size)`, quantized with `lm_head_quant`.
2. `final_norm`: shape `(hidden_size,)`, `float32` (`1 + w`).
3. For each layer `l = 0 .. num_layers - 1`:
   1. `layers[l].input_layernorm`: `(hidden_size,)`, `float32` (`1 + w`)
   2. `layers[l].q_norm`: `(head_dim,)`, `float32` (`1 + w`)
   3. `layers[l].k_norm`: `(head_dim,)`, `float32` (`1 + w`)
   4. `layers[l].post_attention_layernorm`: `(hidden_size,)`, `float32` (`1 + w`)
   5. `layers[l].pre_feedforward_layernorm`: `(hidden_size,)`, `float32` (`1 + w`)
   6. `layers[l].post_feedforward_layernorm`: `(hidden_size,)`, `float32` (`1 + w`)
   7. `layers[l].qkv_proj` (FUSED `[q_proj; k_proj; v_proj]`): shape `((num_heads + 2*num_kv_heads) * head_dim, hidden_size)` = `(1536, 640)`, quantized with `body_quant`
   8. `layers[l].o_proj`: shape `(hidden_size, num_heads * head_dim)` = `(640, 1024)`, quantized with `body_quant`
   9. `layers[l].gate_up_proj` (FUSED `[gate_proj; up_proj]`): shape `(2 * intermediate_size, hidden_size)` = `(4096, 640)`, quantized with `body_quant`
   10. `layers[l].down_proj`: shape `(hidden_size, intermediate_size)` = `(640, 2048)`, quantized with `body_quant`

---

## 4. Exact Gemma 3 Forward-Pass Math

For input token `tok` at sequence position `pos`:
1. `x = dequant_row(embed_tokens, tok) * sqrtf((float)hidden_size)` (`sqrt(640) = 25.29822128f`).
2. For each layer `l = 0 .. num_layers - 1`:
   - `h = rms_norm(x, input_layernorm, rms_norm_eps)`
   - `[q, k, v] = gemv(qkv_proj, h)` (`q`: `num_heads × head_dim`, `k`: `num_kv_heads × head_dim`, `v`: `num_kv_heads × head_dim`)
   - Apply `rms_norm(..., q_norm)` per Q head (`0..3`) and `rms_norm(..., k_norm)` per K head (`0..0`).
   - Apply Gemma-3 half-split RoPE at position `pos`:
     - `theta = ((l + 1) % sliding_window_pattern == 0) ? rope_global_theta : rope_local_theta`
     - For `i = 0 .. head_dim/2 - 1`: `freq = 1.0f / powf(theta, (2.0f * i) / head_dim)`, `ang = pos * freq`, rotate `(v[i], v[i + head_dim/2])` by `(cos(ang), sin(ang))`:
       - `out[i] = v[i]*c - v[i+half]*s`
       - `out[i+half] = v[i+half]*c + v[i]*s`
   - Store `k`, `v` into FP16 KV cache at slot `pos % cache_cap` (`cache_cap = sliding_window` for sliding layers, `max_seq_len` for full layers).
   - Multi-Query Attention (`4` Q heads share `1` KV head):
     - Attend over valid positions `t ∈ [max(0, pos - win + 1) .. pos]` where `win = is_full ? max_seq_len : sliding_window`.
     - `score[t] = dot(q[head], K[t]) / sqrtf(query_pre_attn_scalar)`
     - `probs = softmax(scores)`, `attn_out[head] = sum_t probs[t] * V[t]`
   - `o = gemv(o_proj, attn_out)`
   - `x = x + rms_norm(o, post_attention_layernorm, rms_norm_eps)`
   - `h2 = rms_norm(x, pre_feedforward_layernorm, rms_norm_eps)`
   - `[gate, up] = gemv(gate_up_proj, h2)`
   - `ff = gelu_pytorch_tanh(gate) * up`, where `gelu_pytorch_tanh(z) = 0.5f * z * (1.0f + tanhf(0.7978845608f * (z + 0.044715f * z * z * z)))`
   - `d = gemv(down_proj, ff)`
   - `x = x + rms_norm(d, post_feedforward_layernorm, rms_norm_eps)`
3. `x_final = rms_norm(x, final_norm, rms_norm_eps)`
4. `logits = gemv(embed_tokens, x_final)` (`vocab_size` floats).
