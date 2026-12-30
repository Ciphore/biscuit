#ifndef BISCUIT_BSCT_H
#define BISCUIT_BSCT_H

#include <stddef.h>
#include <stdint.h>

#define BSCT_MAGIC "BSCT"
#define BSCT_VERSION 1u
#define BSCT_VERSION_V2 2u
#define BSCT_VERSION_V3 3u
#define BSCT_VERSION_V4 4u
#define BSCT_HEADER_SIZE 512u
#define BSCT_ALIGN 64u

#define BSCT_ARCH_GEMMA3  0u
#define BSCT_ARCH_QWEN3   1u
#define BSCT_ARCH_QWEN3_5 2u

#define BSCT_Q35_FLAG_DN_STATE_FP16  1u
#define BSCT_Q35_FLAG_HAS_MTP1       (1u << 2)
#define BSCT_Q35_FLAG_MTP1_PRE_NORM  (1u << 3)

#define BSCT_KV_FP16 0u
#define BSCT_KV_Q8_0 1u

#define BSCT_TOK_GEMMA_SP 0u
#define BSCT_TOK_GPT2_BPE 1u

#define BSCT_QUANT_Q4_0_TILE 1u
#define BSCT_QUANT_I2_TILE   2u
#define BSCT_QUANT_Q8_0_ROW  3u

#define BSCT_ACT_Q8 0u
#define BSCT_ACT_Q5 1u

#define BSCT_Q4_TILE_BYTES 288u /* 16 * 2B fp16 scales + 256B bit-planes */
#define BSCT_I2_TILE_BYTES 544u /* 16 * 2B fp16 scales + 512B +/- planes */
#define BSCT_Q8_BLOCK_BYTES 34u /* 2B fp16 scale + 32B int8 values */

#define BSCT_MAX_LAYERS 64u
#define BISCUIT_MAX_LAYERS 32u

typedef struct {
    char     magic[4];
    uint32_t version;
    uint32_t vocab_size;
    uint32_t hidden_size;
    uint32_t intermediate_size;
    uint32_t num_layers;
    uint32_t num_heads;
    uint32_t num_kv_heads;
    uint32_t head_dim;
    uint32_t sliding_window;
    uint32_t sliding_window_pattern;
    uint32_t max_seq_len;
    uint32_t body_quant;
    uint32_t lm_head_quant;
    uint32_t act_quant_default;
    uint32_t bos_id;
    uint32_t eos_id;
    uint32_t eot_id;
    uint32_t sot_id;
    uint32_t sfd_id;
    uint32_t efd_id;
    uint32_t sfc_id;
    uint32_t efc_id;
    uint32_t sfr_id;
    uint32_t efr_id;
    uint32_t escape_id;
    float    rope_local_theta;
    float    rope_global_theta;
    float    rms_norm_eps;
    float    query_pre_attn_scalar;
    uint64_t vocab_table_offset;
    uint64_t vocab_table_bytes;
    uint64_t weights_offset;
    uint64_t total_bytes;
    char     model_name[64];
    /* BSCT v2 fields inside the original 296-byte reserved tail (offset 0xD8) */
    uint32_t arch_type;      /* 0 = BSCT_ARCH_GEMMA3, 1 = BSCT_ARCH_QWEN3 */
    uint32_t kv_quant;       /* 0 = BSCT_KV_FP16, 1 = BSCT_KV_Q8_0 */
    uint32_t tok_type;       /* 0 = BSCT_TOK_GEMMA_SP, 1 = BSCT_TOK_GPT2_BPE */
    uint32_t im_start_id;
    uint32_t im_end_id;
    uint32_t think_start_id;
    uint32_t think_end_id;
    uint32_t tc_start_id;
    uint32_t tc_end_id;
    uint32_t tr_start_id;
    uint32_t tr_end_id;
    uint32_t tensor_quant_flags; /* bit 0: per-tensor Q8_0_ROW masks valid */
    uint64_t q8_qkv_mask;        /* bit l: layer l qkv_proj is Q8_0_ROW */
    uint64_t q8_o_mask;          /* bit l: layer l o_proj is Q8_0_ROW */
    uint64_t q8_gate_up_mask;    /* bit l: layer l gate_up_proj is Q8_0_ROW */
    uint64_t q8_down_mask;       /* bit l: layer l down_proj is Q8_0_ROW */
    /* BSCT v3 fields (offset 0x128..0x14F) for Qwen3.5 Hybrid Gated DeltaNet */
    uint32_t q35_flags;          /* bit 0: BSCT_Q35_FLAG_DN_STATE_FP16 */
    uint32_t full_attn_interval; /* e.g. 4 => layers 3,7,11,... are full_attention */
    uint64_t full_attn_mask;     /* bit l: 1 = full_attention, 0 = linear_attention */
    uint32_t linear_num_k_heads;
    uint32_t linear_num_v_heads;
    uint32_t linear_key_head_dim;
    uint32_t linear_val_head_dim;
    uint32_t linear_conv_kernel;
    uint32_t rotary_dim;         /* 0 => full head_dim */
    uint8_t  reserved_v3[176];
} bsct_header_t;

#define BSCT_TQF_PER_TENSOR_Q8 1u

_Static_assert(sizeof(bsct_header_t) == 512, "bsct_header_t must be 512 bytes");
_Static_assert(offsetof(bsct_header_t, model_name) == 0x98, "model_name offset must remain 0x98");
_Static_assert(offsetof(bsct_header_t, arch_type) == 0xD8, "arch_type offset must be 0xD8");
_Static_assert(offsetof(bsct_header_t, kv_quant) == 0xDC, "kv_quant offset must be 0xDC");
_Static_assert(offsetof(bsct_header_t, tok_type) == 0xE0, "tok_type offset must be 0xE0");
_Static_assert(offsetof(bsct_header_t, tr_end_id) == 0x100, "tr_end_id offset must be 0x100");
_Static_assert(offsetof(bsct_header_t, tensor_quant_flags) == 0x104, "tensor_quant_flags offset must be 0x104");
_Static_assert(offsetof(bsct_header_t, q8_qkv_mask) == 0x108, "q8_qkv_mask offset must be 0x108");
_Static_assert(offsetof(bsct_header_t, q35_flags) == 0x128, "q35_flags offset must be 0x128");
_Static_assert(offsetof(bsct_header_t, full_attn_mask) == 0x130, "full_attn_mask offset must be 0x130");
_Static_assert(offsetof(bsct_header_t, rotary_dim) == 0x14C, "rotary_dim offset must be 0x14C");
_Static_assert(offsetof(bsct_header_t, reserved_v3) == 0x150, "reserved_v3 offset must be 0x150");

typedef struct {
    const float    *input_layernorm;
    const float    *q_norm;
    const float    *k_norm;
    const float    *post_attention_layernorm;
    const float    *pre_feedforward_layernorm;
    const float    *post_feedforward_layernorm;
    const uint8_t  *qkv_proj;      /* Qwen3.5 full: [2*q_dim+2*kv_dim,H]; linear: in_proj_qkv [conv_dim,H] */
    const uint8_t  *o_proj;        /* Qwen3.5 linear: out_proj [H,val_dim] */
    const uint8_t  *gate_up_proj;
    const uint8_t  *down_proj;
    /* BSCT v3 Qwen3.5 Gated DeltaNet fields (NULL on v1/v2 or full_attention layers) */
    const uint8_t  *in_proj_z;     /* [val_dim, H] */
    const uint16_t *in_proj_a;     /* [nv_heads, H], FP16 */
    const uint16_t *in_proj_b;     /* [nv_heads, H], FP16 */
    const float    *conv1d;        /* [conv_dim, conv_k], FP32 */
    const float    *dt_bias;       /* [nv_heads], FP32 */
    const float    *A_log;         /* [nv_heads], FP32 */
    const float    *dn_norm;       /* [v_head_dim], FP32 (PLAIN weight, NOT 1+w) */
    uint8_t         qkv_quant;
    uint8_t         o_quant;
    uint8_t         gate_up_quant;
    uint8_t         down_quant;
    uint8_t         z_quant;
    uint8_t         is_full_attn;
} bsct_layer_t;

typedef struct {
    int            fd;
    const uint8_t *map_base;
    size_t         map_size;
    bsct_header_t  header;

    const uint8_t *vocab_table;
    size_t         vocab_table_bytes;

    const uint8_t *embed_tokens;
    const float   *final_norm;
    bsct_layer_t   layers[BSCT_MAX_LAYERS];

    size_t body_bytes;
    size_t lm_head_bytes;

    /* BSCT v4 Native MTP-1 speculative head (zeroed on v1/v2/v3) */
    uint8_t        has_mtp1;
    uint8_t        mtp1_pre_norm;
    const float   *mtp_pre_fc_norm_emb;
    const float   *mtp_pre_fc_norm_hid;
    const uint8_t *mtp_fc;
    bsct_layer_t   mtp_layer;
    const float   *mtp_norm;
    size_t         mtp_bytes;
} bsct_model_t;

static inline uint64_t bsct_align64(uint64_t x) {
    return (x + 63ULL) & ~63ULL;
}

float    bsct_f16_to_f32(uint16_t h);
uint16_t bsct_f32_to_f16(float x);

size_t bsct_matrix_bytes(uint32_t quant, uint32_t N, uint32_t K);
const char *bsct_quant_name(uint32_t quant);
const char *bsct_arch_name(uint32_t arch);
const char *bsct_kv_quant_name(uint32_t kv_quant);

/* Load and strictly validate a BSCT v1, v2, v3, or v4 file using read-only mmap. */
int  bsct_load(bsct_model_t *m, const char *path, char *err_buf, size_t err_cap);
void bsct_close(bsct_model_t *m);

/* Row dequantization helpers for embed_tokens lookup & parity tests. */
void bsct_dequant_q4_tile_row(const uint8_t *w, uint32_t row, uint32_t K, float *out);
void bsct_dequant_i2_tile_row(const uint8_t *w, uint32_t row, uint32_t K, float *out);
void bsct_dequant_q8_row(const uint8_t *w, uint32_t row, uint32_t K, float *out);
void bsct_dequant_embed_row(const bsct_model_t *m, uint32_t tok, float *out);

#endif /* BISCUIT_BSCT_H */
