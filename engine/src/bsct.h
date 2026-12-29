#ifndef BISCUIT_BSCT_H
#define BISCUIT_BSCT_H

#include <stddef.h>
#include <stdint.h>

#define BSCT_MAGIC "BSCT"
#define BSCT_VERSION 1u
#define BSCT_HEADER_SIZE 512u
#define BSCT_ALIGN 64u

#define BSCT_QUANT_Q4_0_TILE 1u
#define BSCT_QUANT_I2_TILE   2u
#define BSCT_QUANT_Q8_0_ROW  3u

#define BSCT_ACT_Q8 0u
#define BSCT_ACT_Q5 1u

#define BSCT_Q4_TILE_BYTES 288u /* 16 * 2B fp16 scales + 256B bit-planes */
#define BSCT_I2_TILE_BYTES 544u /* 16 * 2B fp16 scales + 512B +/- planes */
#define BSCT_Q8_BLOCK_BYTES 34u /* 2B fp16 scale + 32B int8 values */

#define BSCT_MAX_LAYERS 64u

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
    uint8_t  reserved[296];
} bsct_header_t;

_Static_assert(sizeof(bsct_header_t) == 512, "bsct_header_t must be 512 bytes");

typedef struct {
    const float   *input_layernorm;
    const float   *q_norm;
    const float   *k_norm;
    const float   *post_attention_layernorm;
    const float   *pre_feedforward_layernorm;
    const float   *post_feedforward_layernorm;
    const uint8_t *qkv_proj;
    const uint8_t *o_proj;
    const uint8_t *gate_up_proj;
    const uint8_t *down_proj;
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
} bsct_model_t;

static inline uint64_t bsct_align64(uint64_t x) {
    return (x + 63ULL) & ~63ULL;
}

float    bsct_f16_to_f32(uint16_t h);
uint16_t bsct_f32_to_f16(float x);

size_t bsct_matrix_bytes(uint32_t quant, uint32_t N, uint32_t K);
const char *bsct_quant_name(uint32_t quant);

/* Load and strictly validate a BSCT v1 file using read-only mmap. */
int  bsct_load(bsct_model_t *m, const char *path, char *err_buf, size_t err_cap);
void bsct_close(bsct_model_t *m);

/* Row dequantization helpers for embed_tokens lookup & parity tests. */
void bsct_dequant_q4_tile_row(const uint8_t *w, uint32_t row, uint32_t K, float *out);
void bsct_dequant_i2_tile_row(const uint8_t *w, uint32_t row, uint32_t K, float *out);
void bsct_dequant_q8_row(const uint8_t *w, uint32_t row, uint32_t K, float *out);
void bsct_dequant_embed_row(const bsct_model_t *m, uint32_t tok, float *out);

#endif /* BISCUIT_BSCT_H */
