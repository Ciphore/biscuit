#ifndef BISCUIT_KERNELS_H
#define BISCUIT_KERNELS_H

#include <pthread.h>
#include <stdatomic.h>
#include <stddef.h>
#include <stdint.h>

#define BISCUIT_MAX_THREADS 4

#define KERNEL_Q4_TBL_NVZ 0
#define KERNEL_Q4_TBL_S8  1
#define KERNEL_I2_TBL_NVZ 2
#define KERNEL_I2_TBL_S8  3
#define KERNEL_Q8_SMULL   4

#define Q4_TILE_B 288
#define I2_TILE_B 544
#define BISCUIT_PREFILL_BATCH 32
#define BISCUIT_DELTA_CHUNK 8
#define BISCUIT_TMAC_B 4
#define BISCUIT_SPEC_MAX_B 4

typedef struct __attribute__((packed)) {
    uint16_t d;
    int8_t   qs[32];
} block_q8_0_t;

typedef struct {
    float  d;
    int8_t qs[32];
} act_q8_0_t;

typedef struct {
    uint8_t lo[16];
    uint8_t hi[16];
} lut16_t;

typedef struct {
    int8_t v[16];
} lut8_t;

/* Activation quantization & LUT builders */
void quant_act_q8(const float *x, act_q8_0_t *q8, int K);
void quant_act_q5(const float *x, act_q8_0_t *q5, int K);
void quant_act_batch_transpose(const float *xb, int B, int K, int row_stride, int act_mode, int8_t *xt_buf, float *xd_buf);
void build_lut16(const act_q8_0_t *q8, lut16_t *l16, int32_t *bsum, int nb);
void build_lut8(const act_q8_0_t *q5, lut8_t *l8, int32_t *bsum5, int nb);

/* All 5 verified ARMv8.0 Cortex-A53 NEON T-MAC / SMULL kernels (with scalar fallback) */
void gemv_q4_tbl_nvz(const uint8_t *w, const act_q8_0_t *x, const lut16_t *luts, const int32_t *bsum, float *y, int r0, int r1, int K);
void gemv_q4_tbl_s8(const uint8_t *w, const act_q8_0_t *q5, const lut8_t *l8, const int32_t *bsum5, float *y, int r0, int r1, int K);
void gemm_q4_tbl_s8_b4(const uint8_t *w, const act_q8_0_t *xq_b, const lut8_t *l8_b, const int32_t *bsum_b, float *y, int r0, int r1, int N, int K, int B);
void gemm_q4_tile(const uint8_t *w, const int8_t *xt_buf, const float *xd_buf, float *y, int r0, int r1, int N, int K, int B);
void gemv_i2_tbl_nvz(const uint8_t *w, const act_q8_0_t *x, const lut16_t *luts, float *y, int r0, int r1, int K);
void gemv_i2_tbl_s8(const uint8_t *w, const act_q8_0_t *q5, const lut8_t *l8, float *y, int r0, int r1, int K);
void gemv_q8_smull(const block_q8_0_t *w, const act_q8_0_t *x, float *y, int r0, int r1, int K);

/* Vectorized layer helpers (NEON on aarch64, scalar elsewhere) */
void vec_rms_norm(float *out, const float *x, const float *weight, int n, float eps);
void vec_add(float *dst, const float *src, int n);
void vec_scale(float *dst, float s, int n);
void vec_rope_precompute(const float *inv_freq, int half_dim, int pos, float *cos_out, float *sin_out);
void vec_rope_apply(float *v, int n_heads, int head_dim, const float *cos_t, const float *sin_t);
void vec_rope_apply_partial(float *v, int n_heads, int head_dim, int rotary_dim, const float *cos_t, const float *sin_t);
void vec_gelu_tanh_mul(float *out, const float *gate, const float *up, int n);
void vec_silu_mul(float *out, const float *gate, const float *up, int n);
void vec_sigmoid_mul(float *out, const float *x, const float *gate, int n);
void vec_store_kv_f16(uint16_t *dst_f16, const float *src, int n);
void vec_load_f16_to_f32(float *dst, const uint16_t *src_f16, int n);
void kv_quantize_q8_0(block_q8_0_t *dst, const float *src, int n);

/* Qwen3.5 Gated DeltaNet helpers (pure ARMv8.0 NEON, ZERO FP16 ALU / LSE / DOT) */
void gemm_f16_matvec(const uint16_t *w, const float *x_in, int in_stride, float *y_out, int out_stride, int N, int K, int B);
void vec_causal_conv1d_step(float *out_silu, const float *x_in, float *conv_state, const float *weight, int conv_dim, int conv_k);
void vec_dn_gated_rms_norm(float *out, const float *o, const float *z, const float *weight, int n_heads, int v_head_dim, float eps);
void gated_delta_step_head(
    float *o_h,
    void *state_h,
    int state_is_fp16,
    const float *q_h,
    const float *k_h,
    const float *v_h,
    float decay,
    float beta,
    int k_dim,
    int v_dim
);
void gated_delta_chunk_head(
    float *o_h,
    int out_stride,
    void *state_h,
    int state_is_fp16,
    const float *q_h,
    int q_stride,
    const float *k_h,
    int k_stride,
    const float *v_h,
    int v_stride,
    const float *decay,
    int decay_stride,
    const float *beta,
    int beta_stride,
    int k_dim,
    int v_dim,
    int B
);
void vec_attn_mqa_layer(
    float *attn_out,
    const float *q,
    const uint16_t *k_cache,
    const uint16_t *v_cache,
    int num_heads,
    int head_dim,
    int pos,
    int window,
    int cache_cap,
    float attn_scale,
    float *scores_scratch
);
void vec_attn_gqa_layer_f16(
    float *attn_out,
    const float *q,
    const uint16_t *k_cache,
    const uint16_t *v_cache,
    int num_heads,
    int num_kv_heads,
    int head_dim,
    int pos,
    int window,
    int cache_cap,
    float attn_scale
);
void vec_attn_gqa_layer_q8(
    float *attn_out,
    const float *q,
    const block_q8_0_t *k_cache,
    const block_q8_0_t *v_cache,
    int num_heads,
    int num_kv_heads,
    int head_dim,
    int pos,
    int window,
    int cache_cap,
    float attn_scale
);

/* Pin calling thread to a specific CPU core (no-op on non-Linux). */
int biscuit_pin_cpu(int cpu);

/* 3-Thread spin-then-park worker pool (pure ARMv8.0 acquire/release, ZERO LSE!). */
#define POOL_ACTIVE 0
#define POOL_IDLE   1
#define POOL_STOP   2

#define POOL_JOB_GEMV        0
#define POOL_JOB_ATTN_F16    1
#define POOL_JOB_ATTN_Q8     2
#define POOL_JOB_GEMM_Q4     3
#define POOL_JOB_DELTA_STEP    4
#define POOL_JOB_DELTA_CHUNK   5
#define POOL_JOB_GEMM_Q4_TBL_S8 6
#define POOL_JOB_CONV1D_BATCH  7

struct biscuit_pool;
typedef struct {
    struct biscuit_pool *pool;
    int tid;
    int cpu;
} biscuit_warg_t;

typedef struct {
    _Alignas(64) atomic_int done_epoch;
} biscuit_done_slot_t;

typedef struct biscuit_pool {
    int num_threads;
    int started;
    pthread_t threads[BISCUIT_MAX_THREADS];
    biscuit_warg_t wargs[BISCUIT_MAX_THREADS];

    pthread_mutex_t mu;
    pthread_cond_t  cv;

    _Alignas(64) atomic_int state;
    _Alignas(64) atomic_int epoch;
    int local_epoch;
    biscuit_done_slot_t done[BISCUIT_MAX_THREADS];

    /* Current job descriptor */
    int job_kind;
    int kernel;
    int N;
    int K;
    const void        *w;
    const act_q8_0_t  *x;
    const lut16_t     *l16;
    const lut8_t      *l8;
    const int32_t     *bsum;
    const act_q8_0_t  *xq_b;
    const lut8_t      *l8_b;
    const int32_t     *bsum_b;
    const int8_t      *xt_buf;
    const float       *xd_buf;
    int                B;
    float             *y;

    /* Parallel attention job descriptor */
    float       *attn_out;
    const float *attn_q;
    const void  *attn_k;
    const void  *attn_v;
    int          attn_num_heads;
    int          attn_num_kv_heads;
    int          attn_head_dim;
    int          attn_pos;
    int          attn_window;
    int          attn_cache_cap;
    float        attn_scale;

    /* Parallel Gated DeltaNet job descriptor */
    float       *dn_out;
    void        *dn_state;
    int          dn_state_fp16;
    const float *dn_q;
    const float *dn_k;
    const float *dn_v;
    const float *dn_decay;
    const float *dn_beta;
    int          dn_nk_heads;
    int          dn_nv_heads;
    int          dn_k_dim;
    int          dn_v_dim;
    int          dn_q_stride;
    int          dn_k_stride;
    int          dn_v_stride;
    int          dn_batch;

    /* Parallel causal conv1d batch job descriptor */
    float       *conv_out;
    const float *conv_in;
    float       *conv_state;
    const float *conv_w;
    int          conv_dim;
    int          conv_k;
    int          conv_batch;
} biscuit_pool_t;

int  pool_init(biscuit_pool_t *p, int num_threads);
void pool_destroy(biscuit_pool_t *p);
void pool_begin_burst(biscuit_pool_t *p);
void pool_end_burst(biscuit_pool_t *p);
void pool_dispatch(
    biscuit_pool_t *p,
    int kernel,
    const void *w,
    const act_q8_0_t *x,
    const lut16_t *l16,
    const lut8_t *l8,
    const int32_t *bsum,
    float *y,
    int N,
    int K
);
void pool_dispatch_gemm_q4(
    biscuit_pool_t *p,
    const uint8_t *w,
    const int8_t *xt_buf,
    const float *xd_buf,
    float *y,
    int N,
    int K,
    int B
);
void pool_dispatch_gemm_q4_tbl_s8(
    biscuit_pool_t *p,
    const uint8_t *w,
    const act_q8_0_t *xq_b,
    const lut8_t *l8_b,
    const int32_t *bsum_b,
    float *y,
    int N,
    int K,
    int B
);
void pool_dispatch_attn_f16(
    biscuit_pool_t *p,
    float *attn_out,
    const float *q,
    const uint16_t *k_cache,
    const uint16_t *v_cache,
    int num_heads,
    int num_kv_heads,
    int head_dim,
    int pos,
    int window,
    int cache_cap,
    float attn_scale
);
void pool_dispatch_attn_q8(
    biscuit_pool_t *p,
    float *attn_out,
    const float *q,
    const block_q8_0_t *k_cache,
    const block_q8_0_t *v_cache,
    int num_heads,
    int num_kv_heads,
    int head_dim,
    int pos,
    int window,
    int cache_cap,
    float attn_scale
);
void pool_dispatch_delta_step(
    biscuit_pool_t *p,
    float *dn_out,
    void *dn_state,
    int state_is_fp16,
    const float *q,
    const float *k,
    const float *v,
    const float *decay,
    const float *beta,
    int nk_heads,
    int nv_heads,
    int k_dim,
    int v_dim
);
void pool_dispatch_delta_chunk(
    biscuit_pool_t *p,
    float *dn_out,
    void *dn_state,
    int state_is_fp16,
    const float *q,
    const float *k,
    const float *v,
    int q_stride,
    int k_stride,
    int v_stride,
    const float *decay,
    const float *beta,
    int nk_heads,
    int nv_heads,
    int k_dim,
    int v_dim,
    int B
);
void pool_dispatch_conv1d_batch(
    biscuit_pool_t *p,
    float *out_b,
    const float *in_b,
    float *conv_state,
    const float *weight,
    int conv_dim,
    int conv_k,
    int B
);

#endif /* BISCUIT_KERNELS_H */
