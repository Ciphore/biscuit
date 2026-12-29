#include "model.h"

#include <ctype.h>
#include <errno.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <time.h>
#include <unistd.h>

#if defined(__linux__)
#include <sys/syscall.h>
#if defined(__has_include) && __has_include(<linux/perf_event.h>)
#include <linux/perf_event.h>
#else
/* Self-contained Linux UAPI subset so musl cross-builds need no kernel headers. */
#ifndef SYS_perf_event_open
#define SYS_perf_event_open 241
#endif
#define BISCUIT_PERF_TYPE_HARDWARE 0u
#define BISCUIT_PERF_HW_CPU_CYCLES 0u
#define BISCUIT_PERF_HW_INSTRUCTIONS 1u
struct biscuit_perf_event_attr {
    uint32_t type;
    uint32_t size;
    uint64_t config;
    uint64_t sample_period;
    uint64_t sample_type;
    uint64_t read_format;
    uint64_t flags; /* bit 5 = exclude_kernel, bit 6 = exclude_hv */
    uint32_t wakeup_events;
    uint32_t bp_type;
    uint64_t config1;
    uint64_t config2;
    uint64_t branch_sample_type;
    uint64_t sample_regs_user;
    uint32_t sample_stack_user;
    int32_t  clockid;
    uint64_t sample_regs_intr;
    uint32_t aux_watermark;
    uint16_t sample_max_stack;
    uint16_t __reserved_2;
};
#define BISCUIT_USE_LOCAL_PERF_ABI 1
#endif
#endif

static double mono_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

static inline uint64_t xorshift64(uint64_t *state) {
    uint64_t x = *state;
    if (x == 0) x = 0x9e3779b97f4a7c15ULL;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *state = x;
    return x * 0x2545f4914f6cdd1dULL;
}

static inline float rand_u01(uint64_t *state) {
    return (float)((double)(xorshift64(state) >> 11) * (1.0 / 9007199254740992.0));
}

static size_t align64_sz(size_t x) {
    return (x + 63u) & ~(size_t)63u;
}

static void *arena_bump(uint8_t *base, size_t *off, size_t bytes) {
    size_t aligned = align64_sz(*off);
    *off = aligned + align64_sz(bytes ? bytes : 64u);
    return base ? (base + aligned) : NULL;
}

/* Compute exact layout (pass base=NULL to measure total arena bytes). */
static size_t layout_arena(biscuit_engine_t *e, uint8_t *base) {
    const bsct_header_t *h = &e->model.header;
    uint32_t L = h->num_layers;
    uint32_t H = h->hidden_size;
    uint32_t FF = h->intermediate_size;
    uint32_t V = h->vocab_size;
    uint32_t q_dim = h->num_heads * h->head_dim;
    uint32_t kv_dim = h->num_kv_heads * h->head_dim;
    uint32_t qkv_dim = q_dim + 2u * kv_dim;
    uint32_t half_dim = h->head_dim / 2u;

    uint32_t max_k = H;
    if (q_dim > max_k) max_k = q_dim;
    if (FF > max_k) max_k = FF;
    uint32_t qkv_gu_dim = (2u * FF > qkv_dim) ? (2u * FF) : qkv_dim;

    size_t off = 0;

    for (uint32_t l = 0; l < L; l++) {
        int is_full = (h->arch_type == BSCT_ARCH_QWEN3) ||
                      (((l + 1u) % h->sliding_window_pattern) == 0u);
        uint32_t cap = is_full ? h->max_seq_len : h->sliding_window;
        uint32_t scap = (e->prefix_cap < cap) ? e->prefix_cap : cap;
        e->layer_cap[l] = cap;
        e->snap_cap[l] = scap;
        if (h->kv_quant == BSCT_KV_Q8_0) {
            size_t kv_blocks = (size_t)(kv_dim / 32u);
            e->k_cache[l] = NULL;
            e->v_cache[l] = NULL;
            e->k_snap[l] = NULL;
            e->v_snap[l] = NULL;
            e->k_cache_q8[l] = (block_q8_0_t *)arena_bump(base, &off, (size_t)cap * kv_blocks * sizeof(block_q8_0_t));
            e->v_cache_q8[l] = (block_q8_0_t *)arena_bump(base, &off, (size_t)cap * kv_blocks * sizeof(block_q8_0_t));
            if (scap > 0) {
                e->k_snap_q8[l] = (block_q8_0_t *)arena_bump(base, &off, (size_t)scap * kv_blocks * sizeof(block_q8_0_t));
                e->v_snap_q8[l] = (block_q8_0_t *)arena_bump(base, &off, (size_t)scap * kv_blocks * sizeof(block_q8_0_t));
            } else {
                e->k_snap_q8[l] = NULL;
                e->v_snap_q8[l] = NULL;
            }
        } else {
            e->k_cache_q8[l] = NULL;
            e->v_cache_q8[l] = NULL;
            e->k_snap_q8[l] = NULL;
            e->v_snap_q8[l] = NULL;
            e->k_cache[l] = (uint16_t *)arena_bump(base, &off, (size_t)cap * kv_dim * sizeof(uint16_t));
            e->v_cache[l] = (uint16_t *)arena_bump(base, &off, (size_t)cap * kv_dim * sizeof(uint16_t));
            if (scap > 0) {
                e->k_snap[l] = (uint16_t *)arena_bump(base, &off, (size_t)scap * kv_dim * sizeof(uint16_t));
                e->v_snap[l] = (uint16_t *)arena_bump(base, &off, (size_t)scap * kv_dim * sizeof(uint16_t));
            } else {
                e->k_snap[l] = NULL;
                e->v_snap[l] = NULL;
            }
        }
    }

    e->x        = (float *)arena_bump(base, &off, (size_t)H * sizeof(float));
    e->h        = (float *)arena_bump(base, &off, (size_t)H * sizeof(float));
    e->qkv      = (float *)arena_bump(base, &off, (size_t)qkv_dim * sizeof(float));
    e->attn_out = (float *)arena_bump(base, &off, (size_t)q_dim * sizeof(float));
    e->o        = (float *)arena_bump(base, &off, (size_t)H * sizeof(float));
    e->gate_up  = (float *)arena_bump(base, &off, (size_t)2u * FF * sizeof(float));
    e->ff       = (float *)arena_bump(base, &off, (size_t)FF * sizeof(float));
    e->d        = (float *)arena_bump(base, &off, (size_t)H * sizeof(float));
    e->logits   = (float *)arena_bump(base, &off, (size_t)V * sizeof(float));
    e->scores   = (float *)arena_bump(base, &off, (size_t)h->max_seq_len * sizeof(float));

    e->xq       = (act_q8_0_t *)arena_bump(base, &off, (size_t)(max_k / 32u) * sizeof(act_q8_0_t));
    e->l16      = (lut16_t *)arena_bump(base, &off, (size_t)(max_k / 4u) * sizeof(lut16_t));
    e->l8       = (lut8_t *)arena_bump(base, &off, (size_t)(max_k / 4u) * sizeof(lut8_t));
    e->bsum     = (int32_t *)arena_bump(base, &off, (size_t)(max_k / 32u) * sizeof(int32_t));

    e->xb         = (float *)arena_bump(base, &off, (size_t)BISCUIT_PREFILL_BATCH * (size_t)H * sizeof(float));
    e->hb         = (float *)arena_bump(base, &off, (size_t)BISCUIT_PREFILL_BATCH * (size_t)H * sizeof(float));
    e->qkv_gu_b   = (float *)arena_bump(base, &off, (size_t)BISCUIT_PREFILL_BATCH * (size_t)qkv_gu_dim * sizeof(float));
    e->attn_out_b = (float *)arena_bump(base, &off, (size_t)BISCUIT_PREFILL_BATCH * (size_t)q_dim * sizeof(float));
    e->xt_buf     = (int8_t *)arena_bump(base, &off, (size_t)BISCUIT_PREFILL_BATCH * (size_t)max_k);
    e->xd_buf     = (float *)arena_bump(base, &off, (size_t)BISCUIT_PREFILL_BATCH * (size_t)(max_k / 32u) * sizeof(float));

    e->rope_inv_local  = (float *)arena_bump(base, &off, (size_t)half_dim * sizeof(float));
    e->rope_inv_global = (float *)arena_bump(base, &off, (size_t)half_dim * sizeof(float));
    e->rope_cos_local  = (float *)arena_bump(base, &off, (size_t)BISCUIT_PREFILL_BATCH * (size_t)half_dim * sizeof(float));
    e->rope_sin_local  = (float *)arena_bump(base, &off, (size_t)BISCUIT_PREFILL_BATCH * (size_t)half_dim * sizeof(float));
    e->rope_cos_global = (float *)arena_bump(base, &off, (size_t)BISCUIT_PREFILL_BATCH * (size_t)half_dim * sizeof(float));
    e->rope_sin_global = (float *)arena_bump(base, &off, (size_t)BISCUIT_PREFILL_BATCH * (size_t)half_dim * sizeof(float));

    e->gen_history = (uint32_t *)arena_bump(base, &off, (size_t)h->max_seq_len * sizeof(uint32_t));
    e->cand_ids    = (uint32_t *)arena_bump(base, &off, (size_t)BISCUIT_SAMPLE_TOPK * sizeof(uint32_t));
    e->cand_logits = (float *)arena_bump(base, &off, (size_t)BISCUIT_SAMPLE_TOPK * sizeof(float));
    e->cand_probs  = (float *)arena_bump(base, &off, (size_t)BISCUIT_SAMPLE_TOPK * sizeof(float));

    return off;
}

void engine_pmu_open(biscuit_engine_t *e) {
    engine_pmu_close(e);
#if defined(__linux__)
#ifdef BISCUIT_USE_LOCAL_PERF_ABI
    struct biscuit_perf_event_attr pe;
    memset(&pe, 0, sizeof(pe));
    pe.size = sizeof(pe);
    pe.type = BISCUIT_PERF_TYPE_HARDWARE;
    pe.config = BISCUIT_PERF_HW_CPU_CYCLES;
    pe.flags = (1ULL << 5) | (1ULL << 6); /* exclude_kernel | exclude_hv */
    int fd_c = (int)syscall(SYS_perf_event_open, &pe, 0, -1, -1, 0);

    pe.config = BISCUIT_PERF_HW_INSTRUCTIONS;
    int fd_i = (int)syscall(SYS_perf_event_open, &pe, 0, -1, -1, 0);
#else
    struct perf_event_attr pe;
    memset(&pe, 0, sizeof(pe));
    pe.size = sizeof(pe);
    pe.type = PERF_TYPE_HARDWARE;
    pe.config = PERF_COUNT_HW_CPU_CYCLES;
    pe.disabled = 0;
    pe.exclude_kernel = 1;
    pe.exclude_hv = 1;
    int fd_c = (int)syscall(SYS_perf_event_open, &pe, 0, -1, -1, 0);

    pe.config = PERF_COUNT_HW_INSTRUCTIONS;
    int fd_i = (int)syscall(SYS_perf_event_open, &pe, 0, -1, -1, 0);
#endif
    e->pmu_cycles_fd = fd_c;
    e->pmu_instrs_fd = fd_i;
    e->pmu_available = (fd_c >= 0 || fd_i >= 0);
#else
    (void)e;
#endif
}

void engine_pmu_close(biscuit_engine_t *e) {
    if (!e) return;
    if (e->pmu_cycles_fd >= 0) {
        close(e->pmu_cycles_fd);
        e->pmu_cycles_fd = -1;
    }
    if (e->pmu_instrs_fd >= 0) {
        close(e->pmu_instrs_fd);
        e->pmu_instrs_fd = -1;
    }
    e->pmu_available = 0;
}

static inline uint64_t read_pmu(int fd) {
    if (fd < 0) return 0;
    uint64_t v = 0;
    ssize_t r = read(fd, &v, sizeof(v));
    return (r == (ssize_t)sizeof(v)) ? v : 0;
}

int engine_init(biscuit_engine_t *e, const char *model_path, int num_threads, uint32_t prefix_cap, char *err_buf, size_t err_cap) {
    memset(e, 0, sizeof(*e));
    e->pmu_cycles_fd = -1;
    e->pmu_instrs_fd = -1;
    e->model.fd = -1;
    e->rng_state = 0xCAFEBABE12345678ULL ^ (uint64_t)time(NULL);

    if (bsct_load(&e->model, model_path, err_buf, err_cap) != 0) {
        return -1;
    }
    if (tok_init(&e->tok, &e->model, err_buf, err_cap) != 0) {
        engine_free(e);
        return -1;
    }
    if (fsm_init(&e->fsm, &e->tok, &e->model.header) != 0) {
        if (err_buf && err_cap) snprintf(err_buf, err_cap, "fsm_init failed");
        engine_free(e);
        return -1;
    }

    const bsct_header_t *h = &e->model.header;
    if (prefix_cap == 0) {
        prefix_cap = (h->arch_type == BSCT_ARCH_QWEN3) ? 384u : 512u;
    }
    if (prefix_cap > h->max_seq_len) prefix_cap = h->max_seq_len;
    e->prefix_cap = prefix_cap;
    e->act_mode = (int)h->act_quant_default;
    e->bytes_per_token = e->model.body_bytes + e->model.lm_head_bytes;

    size_t needed = layout_arena(e, NULL);
    void *ptr = NULL;
    if (posix_memalign(&ptr, 64, needed) != 0 || !ptr) {
        if (err_buf && err_cap) snprintf(err_buf, err_cap, "oom allocating static arena (%zu bytes)", needed);
        engine_free(e);
        return -1;
    }
    memset(ptr, 0, needed);
    e->arena = (uint8_t *)ptr;
    e->arena_bytes = needed;
    layout_arena(e, e->arena);

    /* Precompute RoPE inverse frequencies once at startup. */
    uint32_t half_dim = h->head_dim / 2u;
    for (uint32_t i = 0; i < half_dim; i++) {
        double exp_v = (2.0 * (double)i) / (double)h->head_dim;
        e->rope_inv_local[i]  = (float)(1.0 / pow((double)h->rope_local_theta, exp_v));
        e->rope_inv_global[i] = (float)(1.0 / pow((double)h->rope_global_theta, exp_v));
    }

    if (pool_init(&e->pool, num_threads) != 0) {
        if (err_buf && err_cap) snprintf(err_buf, err_cap, "pool_init failed");
        engine_free(e);
        return -1;
    }

    tok_utf8_reset(&e->utf8_st);
    return 0;
}

void engine_free(biscuit_engine_t *e) {
    if (!e) return;
    engine_pmu_close(e);
    pool_destroy(&e->pool);
    free(e->arena);
    fsm_free(&e->fsm);
    tok_free(&e->tok);
    bsct_close(&e->model);
    memset(e, 0, sizeof(*e));
    e->pmu_cycles_fd = -1;
    e->pmu_instrs_fd = -1;
    e->model.fd = -1;
}

void engine_reset(biscuit_engine_t *e) {
    e->cur_pos = 0;
    e->gen_hist_len = 0;
    fsm_reset(&e->fsm);
    tok_utf8_reset(&e->utf8_st);
}

static inline int pick_body_kernel(uint32_t body_quant, int act_mode) {
    if (body_quant == BSCT_QUANT_Q8_0_ROW) return KERNEL_Q8_SMULL;
    if (body_quant == BSCT_QUANT_Q4_0_TILE) {
        return (act_mode == BSCT_ACT_Q5) ? KERNEL_Q4_TBL_S8 : KERNEL_Q4_TBL_NVZ;
    }
    return (act_mode == BSCT_ACT_Q5) ? KERNEL_I2_TBL_S8 : KERNEL_I2_TBL_NVZ;
}

static inline int pick_head_kernel(uint32_t head_quant, int act_mode) {
    if (head_quant == BSCT_QUANT_Q8_0_ROW) return KERNEL_Q8_SMULL;
    return (act_mode == BSCT_ACT_Q5) ? KERNEL_Q4_TBL_S8 : KERNEL_Q4_TBL_NVZ;
}

static inline void prepare_act(biscuit_engine_t *e, const float *src, int K, int kernel) {
    int nb = K / 32;
    if (kernel == KERNEL_Q4_TBL_NVZ || kernel == KERNEL_I2_TBL_NVZ) {
        quant_act_q8(src, e->xq, K);
        build_lut16(e->xq, e->l16, e->bsum, nb);
    } else if (kernel == KERNEL_Q4_TBL_S8 || kernel == KERNEL_I2_TBL_S8) {
        quant_act_q5(src, e->xq, K);
        build_lut8(e->xq, e->l8, e->bsum, nb);
    } else {
        quant_act_q8(src, e->xq, K);
    }
}

/* ZERO heap allocations allowed anywhere in this function! */
int engine_forward_token(
    biscuit_engine_t *e,
    uint32_t token_id,
    uint32_t pos,
    int compute_logits,
    double *out_ms,
    uint64_t *out_cycles,
    uint64_t *out_instrs
) {
    const bsct_header_t *h = &e->model.header;
    if (pos >= h->max_seq_len) return -1;

    uint64_t c0 = read_pmu(e->pmu_cycles_fd);
    uint64_t i0 = read_pmu(e->pmu_instrs_fd);
    double t0 = mono_ms();

    uint32_t L = h->num_layers;
    uint32_t H = h->hidden_size;
    uint32_t FF = h->intermediate_size;
    uint32_t q_dim = h->num_heads * h->head_dim;
    uint32_t kv_dim = h->num_kv_heads * h->head_dim;
    uint32_t qkv_dim = q_dim + 2u * kv_dim;
    uint32_t half_dim = h->head_dim / 2u;
    float eps = h->rms_norm_eps;
    float attn_scale = 1.0f / sqrtf(h->query_pre_attn_scalar);

    int is_qwen3 = (h->arch_type == BSCT_ARCH_QWEN3);
    int hk = pick_head_kernel(h->lm_head_quant, e->act_mode);

    /* 1. Embedding lookup (Gemma-3 scales by sqrt(hidden_size); Qwen3 does NOT) */
    bsct_dequant_embed_row(&e->model, token_id, e->x);
    if (!is_qwen3) {
        vec_scale(e->x, sqrtf((float)H), (int)H);
    }

    /* Precompute RoPE cos/sin once per token */
    if (!is_qwen3) {
        vec_rope_precompute(e->rope_inv_local, (int)half_dim, (int)pos, e->rope_cos_local, e->rope_sin_local);
    }
    vec_rope_precompute(e->rope_inv_global, (int)half_dim, (int)pos, e->rope_cos_global, e->rope_sin_global);

    /* 2. Transformer layers */
    for (uint32_t l = 0; l < L; l++) {
        const bsct_layer_t *ly = &e->model.layers[l];
        int is_full = is_qwen3 || (((l + 1u) % h->sliding_window_pattern) == 0u);
        uint32_t win = is_full ? h->max_seq_len : h->sliding_window;
        uint32_t cap = e->layer_cap[l];
        int qkv_k = pick_body_kernel(ly->qkv_quant ? ly->qkv_quant : h->body_quant, e->act_mode);
        int o_k   = pick_body_kernel(ly->o_quant ? ly->o_quant : h->body_quant, e->act_mode);
        int gu_k  = pick_body_kernel(ly->gate_up_quant ? ly->gate_up_quant : h->body_quant, e->act_mode);
        int dn_k  = pick_body_kernel(ly->down_quant ? ly->down_quant : h->body_quant, e->act_mode);

        /* Pre-attention RMSNorm + fused QKV projection */
        vec_rms_norm(e->h, e->x, ly->input_layernorm, (int)H, eps);
        prepare_act(e, e->h, (int)H, qkv_k);
        pool_dispatch(&e->pool, qkv_k, ly->qkv_proj, e->xq, e->l16, e->l8, e->bsum, e->qkv, (int)qkv_dim, (int)H);

        float *q = e->qkv;
        float *k = e->qkv + q_dim;
        float *v = e->qkv + q_dim + kv_dim;

        /* Per-head q_norm & k_norm (both Gemma-3 pre-folded and Qwen3 raw use w[i]*rms(x)) */
        for (uint32_t qh = 0; qh < h->num_heads; qh++) {
            float *qptr = q + (size_t)qh * h->head_dim;
            vec_rms_norm(qptr, qptr, ly->q_norm, (int)h->head_dim, eps);
        }
        for (uint32_t kh = 0; kh < h->num_kv_heads; kh++) {
            float *kptr = k + (size_t)kh * h->head_dim;
            vec_rms_norm(kptr, kptr, ly->k_norm, (int)h->head_dim, eps);
        }

        /* Half-split RoPE */
        const float *ct = is_full ? e->rope_cos_global : e->rope_cos_local;
        const float *st = is_full ? e->rope_sin_global : e->rope_sin_local;
        vec_rope_apply(q, (int)h->num_heads,    (int)h->head_dim, ct, st);
        vec_rope_apply(k, (int)h->num_kv_heads, (int)h->head_dim, ct, st);

        /* Store K, V in ring buffer & run 3-core parallel GQA/MQA */
        uint32_t slot = pos % cap;
        if (h->kv_quant == BSCT_KV_Q8_0) {
            size_t kv_blocks = (size_t)(kv_dim / 32u);
            kv_quantize_q8_0(e->k_cache_q8[l] + (size_t)slot * kv_blocks, k, (int)kv_dim);
            kv_quantize_q8_0(e->v_cache_q8[l] + (size_t)slot * kv_blocks, v, (int)kv_dim);
            pool_dispatch_attn_q8(
                &e->pool, e->attn_out, q, e->k_cache_q8[l], e->v_cache_q8[l],
                (int)h->num_heads, (int)h->num_kv_heads, (int)h->head_dim,
                (int)pos, (int)win, (int)cap, attn_scale
            );
        } else {
            vec_store_kv_f16(e->k_cache[l] + (size_t)slot * kv_dim, k, (int)kv_dim);
            vec_store_kv_f16(e->v_cache[l] + (size_t)slot * kv_dim, v, (int)kv_dim);
            pool_dispatch_attn_f16(
                &e->pool, e->attn_out, q, e->k_cache[l], e->v_cache[l],
                (int)h->num_heads, (int)h->num_kv_heads, (int)h->head_dim,
                (int)pos, (int)win, (int)cap, attn_scale
            );
        }

        /* Output projection + residual (+ post-attention RMSNorm for Gemma-3 only) */
        prepare_act(e, e->attn_out, (int)q_dim, o_k);
        pool_dispatch(&e->pool, o_k, ly->o_proj, e->xq, e->l16, e->l8, e->bsum, e->o, (int)H, (int)q_dim);
        if (!is_qwen3) {
            vec_rms_norm(e->o, e->o, ly->post_attention_layernorm, (int)H, eps);
        }
        vec_add(e->x, e->o, (int)H);

        /* Pre-FFN RMSNorm + fused gate_up projection */
        const float *ffn_norm = is_qwen3 ? ly->post_attention_layernorm : ly->pre_feedforward_layernorm;
        vec_rms_norm(e->h, e->x, ffn_norm, (int)H, eps);
        prepare_act(e, e->h, (int)H, gu_k);
        pool_dispatch(&e->pool, gu_k, ly->gate_up_proj, e->xq, e->l16, e->l8, e->bsum, e->gate_up, (int)(2u * FF), (int)H);

        /* Activation: SwiGLU for Qwen3, GeGLU (gelu_pytorch_tanh) for Gemma-3 */
        if (is_qwen3) {
            vec_silu_mul(e->ff, e->gate_up, e->gate_up + FF, (int)FF);
        } else {
            vec_gelu_tanh_mul(e->ff, e->gate_up, e->gate_up + FF, (int)FF);
        }

        /* Down projection + residual (+ post-FFN RMSNorm for Gemma-3 only) */
        prepare_act(e, e->ff, (int)FF, dn_k);
        pool_dispatch(&e->pool, dn_k, ly->down_proj, e->xq, e->l16, e->l8, e->bsum, e->d, (int)H, (int)FF);
        if (!is_qwen3) {
            vec_rms_norm(e->d, e->d, ly->post_feedforward_layernorm, (int)H, eps);
        }
        vec_add(e->x, e->d, (int)H);
    }

    /* 3. Final norm + tied LM head */
    if (compute_logits) {
        vec_rms_norm(e->h, e->x, e->model.final_norm, (int)H, eps);
        prepare_act(e, e->h, (int)H, hk);
        pool_dispatch(&e->pool, hk, e->model.embed_tokens, e->xq, e->l16, e->l8, e->bsum, e->logits, (int)h->vocab_size, (int)H);
    }

    double dt = mono_ms() - t0;
    uint64_t c1 = read_pmu(e->pmu_cycles_fd);
    uint64_t i1 = read_pmu(e->pmu_instrs_fd);
    if (out_ms) *out_ms = dt;
    if (out_cycles) *out_cycles = (c1 >= c0) ? (c1 - c0) : 0;
    if (out_instrs) *out_instrs = (i1 >= i0) ? (i1 - i0) : 0;
    return 0;
}

static void batch_linear_proj(
    biscuit_engine_t *e,
    uint32_t quant,
    const uint8_t *w,
    const float *x_in,
    int in_stride,
    float *y_out,
    int out_stride,
    int N,
    int K,
    int B
) {
    if (quant == BSCT_QUANT_Q4_0_TILE && out_stride == N) {
        quant_act_batch_transpose(x_in, B, K, in_stride, e->act_mode, e->xt_buf, e->xd_buf);
        pool_dispatch_gemm_q4(&e->pool, w, e->xt_buf, e->xd_buf, y_out, N, K, B);
        return;
    }
    int k = pick_body_kernel(quant, e->act_mode);
    for (int t = 0; t < B; t++) {
        prepare_act(e, x_in + (size_t)t * (size_t)in_stride, K, k);
        pool_dispatch(&e->pool, k, w, e->xq, e->l16, e->l8, e->bsum, y_out + (size_t)t * (size_t)out_stride, N, K);
    }
}

static int engine_forward_chunk(
    biscuit_engine_t *e,
    const uint32_t *tokens,
    int B,
    uint32_t base_pos,
    int compute_last_logits
) {
    const bsct_header_t *h = &e->model.header;
    uint32_t L = h->num_layers;
    uint32_t H = h->hidden_size;
    uint32_t FF = h->intermediate_size;
    uint32_t q_dim = h->num_heads * h->head_dim;
    uint32_t kv_dim = h->num_kv_heads * h->head_dim;
    uint32_t qkv_dim = q_dim + 2u * kv_dim;
    uint32_t half_dim = h->head_dim / 2u;
    float eps = h->rms_norm_eps;
    float attn_scale = 1.0f / sqrtf(h->query_pre_attn_scalar);
    int is_qwen3 = (h->arch_type == BSCT_ARCH_QWEN3);
    int hk = pick_head_kernel(h->lm_head_quant, e->act_mode);
    float embed_scale = sqrtf((float)H);

    /* 1. Embedding lookup + RoPE precompute for all B tokens in chunk */
    for (int t = 0; t < B; t++) {
        float *xt = e->xb + (size_t)t * (size_t)H;
        bsct_dequant_embed_row(&e->model, tokens[t], xt);
        if (!is_qwen3) vec_scale(xt, embed_scale, (int)H);
        uint32_t pos = base_pos + (uint32_t)t;
        if (!is_qwen3) {
            vec_rope_precompute(
                e->rope_inv_local, (int)half_dim, (int)pos,
                e->rope_cos_local + (size_t)t * half_dim,
                e->rope_sin_local + (size_t)t * half_dim
            );
        }
        vec_rope_precompute(
            e->rope_inv_global, (int)half_dim, (int)pos,
            e->rope_cos_global + (size_t)t * half_dim,
            e->rope_sin_global + (size_t)t * half_dim
        );
    }

    /* 2. Transformer layers: read each Q4_0_TILE weight matrix ONCE per chunk of B tokens */
    for (uint32_t l = 0; l < L; l++) {
        const bsct_layer_t *ly = &e->model.layers[l];
        int is_full = is_qwen3 || (((l + 1u) % h->sliding_window_pattern) == 0u);
        uint32_t win = is_full ? h->max_seq_len : h->sliding_window;
        uint32_t cap = e->layer_cap[l];
        uint32_t qkv_q = ly->qkv_quant ? ly->qkv_quant : h->body_quant;
        uint32_t o_q   = ly->o_quant ? ly->o_quant : h->body_quant;
        uint32_t gu_q  = ly->gate_up_quant ? ly->gate_up_quant : h->body_quant;
        uint32_t dn_q  = ly->down_quant ? ly->down_quant : h->body_quant;

        /* Pre-attention RMSNorm + batched fused QKV projection */
        for (int t = 0; t < B; t++) {
            vec_rms_norm(e->hb + (size_t)t * H, e->xb + (size_t)t * H, ly->input_layernorm, (int)H, eps);
        }
        batch_linear_proj(e, qkv_q, ly->qkv_proj, e->hb, (int)H, e->qkv_gu_b, (int)qkv_dim, (int)qkv_dim, (int)H, B);

        /* Per-token QK-norm, RoPE, KV store, and causal attention (exact sliding-window wrap safety) */
        for (int t = 0; t < B; t++) {
            uint32_t pos = base_pos + (uint32_t)t;
            float *q = e->qkv_gu_b + (size_t)t * qkv_dim;
            float *k = q + q_dim;
            float *v = k + kv_dim;
            float *ao = e->attn_out_b + (size_t)t * q_dim;

            for (uint32_t qh = 0; qh < h->num_heads; qh++) {
                float *qptr = q + (size_t)qh * h->head_dim;
                vec_rms_norm(qptr, qptr, ly->q_norm, (int)h->head_dim, eps);
            }
            for (uint32_t kh = 0; kh < h->num_kv_heads; kh++) {
                float *kptr = k + (size_t)kh * h->head_dim;
                vec_rms_norm(kptr, kptr, ly->k_norm, (int)h->head_dim, eps);
            }

            const float *ct = (is_full ? e->rope_cos_global : e->rope_cos_local) + (size_t)t * half_dim;
            const float *st = (is_full ? e->rope_sin_global : e->rope_sin_local) + (size_t)t * half_dim;
            vec_rope_apply(q, (int)h->num_heads,    (int)h->head_dim, ct, st);
            vec_rope_apply(k, (int)h->num_kv_heads, (int)h->head_dim, ct, st);

            uint32_t slot = pos % cap;
            if (h->kv_quant == BSCT_KV_Q8_0) {
                size_t kv_blocks = (size_t)(kv_dim / 32u);
                kv_quantize_q8_0(e->k_cache_q8[l] + (size_t)slot * kv_blocks, k, (int)kv_dim);
                kv_quantize_q8_0(e->v_cache_q8[l] + (size_t)slot * kv_blocks, v, (int)kv_dim);
                pool_dispatch_attn_q8(
                    &e->pool, ao, q, e->k_cache_q8[l], e->v_cache_q8[l],
                    (int)h->num_heads, (int)h->num_kv_heads, (int)h->head_dim,
                    (int)pos, (int)win, (int)cap, attn_scale
                );
            } else {
                vec_store_kv_f16(e->k_cache[l] + (size_t)slot * kv_dim, k, (int)kv_dim);
                vec_store_kv_f16(e->v_cache[l] + (size_t)slot * kv_dim, v, (int)kv_dim);
                pool_dispatch_attn_f16(
                    &e->pool, ao, q, e->k_cache[l], e->v_cache[l],
                    (int)h->num_heads, (int)h->num_kv_heads, (int)h->head_dim,
                    (int)pos, (int)win, (int)cap, attn_scale
                );
            }
        }

        /* Batched O projection (reuse qkv_gu_b since qkv_gu_dim >= H) + residual */
        batch_linear_proj(e, o_q, ly->o_proj, e->attn_out_b, (int)q_dim, e->qkv_gu_b, (int)H, (int)H, (int)q_dim, B);
        for (int t = 0; t < B; t++) {
            float *ot = e->qkv_gu_b + (size_t)t * H;
            if (!is_qwen3) vec_rms_norm(ot, ot, ly->post_attention_layernorm, (int)H, eps);
            vec_add(e->xb + (size_t)t * H, ot, (int)H);
        }

        /* Pre-FFN RMSNorm + batched fused gate_up projection */
        const float *ffn_norm = is_qwen3 ? ly->post_attention_layernorm : ly->pre_feedforward_layernorm;
        for (int t = 0; t < B; t++) {
            vec_rms_norm(e->hb + (size_t)t * H, e->xb + (size_t)t * H, ffn_norm, (int)H, eps);
        }
        batch_linear_proj(e, gu_q, ly->gate_up_proj, e->hb, (int)H, e->qkv_gu_b, (int)(2u * FF), (int)(2u * FF), (int)H, B);

        /* In-place SwiGLU / GeGLU into first FF floats of each token's [2*FF] slice */
        for (int t = 0; t < B; t++) {
            float *gu = e->qkv_gu_b + (size_t)t * (2u * FF);
            if (is_qwen3) vec_silu_mul(gu, gu, gu + FF, (int)FF);
            else vec_gelu_tanh_mul(gu, gu, gu + FF, (int)FF);
        }

        /* Batched down projection (reuse hb) + residual */
        batch_linear_proj(e, dn_q, ly->down_proj, e->qkv_gu_b, (int)(2u * FF), e->hb, (int)H, (int)H, (int)FF, B);
        for (int t = 0; t < B; t++) {
            float *dt = e->hb + (size_t)t * H;
            if (!is_qwen3) vec_rms_norm(dt, dt, ly->post_feedforward_layernorm, (int)H, eps);
            vec_add(e->xb + (size_t)t * H, dt, (int)H);
        }
    }

    /* 3. Final norm + tied LM head ONLY for the last token when requested */
    if (compute_last_logits) {
        const float *xl = e->xb + (size_t)(B - 1) * H;
        memcpy(e->x, xl, (size_t)H * sizeof(float));
        vec_rms_norm(e->h, e->x, e->model.final_norm, (int)H, eps);
        prepare_act(e, e->h, (int)H, hk);
        pool_dispatch(&e->pool, hk, e->model.embed_tokens, e->xq, e->l16, e->l8, e->bsum, e->logits, (int)h->vocab_size, (int)H);
    }
    return 0;
}

static int engine_forward_tokens_u32(biscuit_engine_t *e, const uint32_t *tokens, int n_tokens, int compute_last_logits) {
    if (n_tokens <= 0) return 0;
    if (e->cur_pos + (uint32_t)n_tokens > e->model.header.max_seq_len) return -1;

    int own_burst = (atomic_load_explicit(&e->pool.state, memory_order_acquire) != POOL_ACTIVE);
    if (own_burst) pool_begin_burst(&e->pool);

    int off = 0;
    while (off < n_tokens) {
        int chunk = n_tokens - off;
        if (chunk > BISCUIT_PREFILL_BATCH) chunk = BISCUIT_PREFILL_BATCH;
        int want_logits = compute_last_logits && (off + chunk == n_tokens);
        if (chunk == 1) {
            if (engine_forward_token(e, tokens[off], e->cur_pos, want_logits, NULL, NULL, NULL) != 0) {
                if (own_burst) pool_end_burst(&e->pool);
                return -1;
            }
            e->cur_pos++;
        } else {
            if (engine_forward_chunk(e, tokens + off, chunk, e->cur_pos, want_logits) != 0) {
                if (own_burst) pool_end_burst(&e->pool);
                return -1;
            }
            e->cur_pos += (uint32_t)chunk;
        }
        off += chunk;
    }

    if (own_burst) pool_end_burst(&e->pool);
    return 0;
}

int engine_forward_tokens(biscuit_engine_t *e, const int *tokens, int n_tokens, int compute_last_logits) {
    if (n_tokens <= 0) return 0;
    if (!e || !tokens) return -1;
    if (e->cur_pos + (uint32_t)n_tokens > e->model.header.max_seq_len) return -1;

    int own_burst = (atomic_load_explicit(&e->pool.state, memory_order_acquire) != POOL_ACTIVE);
    if (own_burst) pool_begin_burst(&e->pool);

    uint32_t tmp[BISCUIT_PREFILL_BATCH];
    int off = 0;
    while (off < n_tokens) {
        int chunk = n_tokens - off;
        if (chunk > BISCUIT_PREFILL_BATCH) chunk = BISCUIT_PREFILL_BATCH;
        for (int i = 0; i < chunk; i++) {
            if (tokens[off + i] < 0) {
                if (own_burst) pool_end_burst(&e->pool);
                return -1;
            }
            tmp[i] = (uint32_t)tokens[off + i];
        }
        int want_logits = compute_last_logits && (off + chunk == n_tokens);
        if (engine_forward_tokens_u32(e, tmp, chunk, want_logits) != 0) {
            if (own_burst) pool_end_burst(&e->pool);
            return -1;
        }
        off += chunk;
    }

    if (own_burst) pool_end_burst(&e->pool);
    return 0;
}

int engine_prefill(biscuit_engine_t *e, const uint32_t *tokens, int n, int compute_last_logits) {
    return engine_forward_tokens_u32(e, tokens, n, compute_last_logits);
}

int engine_pin_prefix(biscuit_engine_t *e, const uint32_t *tokens, int n) {
    if (!e || n < 0) return -1;
    if ((uint32_t)n > e->prefix_cap) return -1;
    engine_reset(e);
    if (n == 0) {
        e->prefix_len = 0;
        return 0;
    }
    if (engine_prefill(e, tokens, n, 0) != 0) return -1;

    uint32_t L = e->model.header.num_layers;
    uint32_t kv_dim = e->model.header.num_kv_heads * e->model.header.head_dim;
    for (uint32_t l = 0; l < L; l++) {
        uint32_t copy_slots = ((uint32_t)n < e->layer_cap[l]) ? (uint32_t)n : e->layer_cap[l];
        if (e->model.header.kv_quant == BSCT_KV_Q8_0) {
            size_t bytes = (size_t)copy_slots * (kv_dim / 32u) * sizeof(block_q8_0_t);
            memcpy(e->k_snap_q8[l], e->k_cache_q8[l], bytes);
            memcpy(e->v_snap_q8[l], e->v_cache_q8[l], bytes);
        } else {
            size_t bytes = (size_t)copy_slots * kv_dim * sizeof(uint16_t);
            memcpy(e->k_snap[l], e->k_cache[l], bytes);
            memcpy(e->v_snap[l], e->v_cache[l], bytes);
        }
    }
    e->prefix_len = (uint32_t)n;
    e->cur_pos = (uint32_t)n;
    return 0;
}

void engine_reset_to_prefix(biscuit_engine_t *e) {
    if (!e) return;
    if (e->prefix_len == 0) {
        engine_reset(e);
        return;
    }
    uint32_t L = e->model.header.num_layers;
    uint32_t kv_dim = e->model.header.num_kv_heads * e->model.header.head_dim;
    for (uint32_t l = 0; l < L; l++) {
        uint32_t copy_slots = (e->prefix_len < e->layer_cap[l]) ? e->prefix_len : e->layer_cap[l];
        if (e->model.header.kv_quant == BSCT_KV_Q8_0) {
            size_t bytes = (size_t)copy_slots * (kv_dim / 32u) * sizeof(block_q8_0_t);
            memcpy(e->k_cache_q8[l], e->k_snap_q8[l], bytes);
            memcpy(e->v_cache_q8[l], e->v_snap_q8[l], bytes);
        } else {
            size_t bytes = (size_t)copy_slots * kv_dim * sizeof(uint16_t);
            memcpy(e->k_cache[l], e->k_snap[l], bytes);
            memcpy(e->v_cache[l], e->v_snap[l], bytes);
        }
    }
    e->cur_pos = e->prefix_len;
    e->gen_hist_len = 0;
    fsm_reset(&e->fsm);
    tok_utf8_reset(&e->utf8_st);
}

static void insert_topk(uint32_t *ids, float *vals, int *len, int k, uint32_t id, float val) {
    if (*len < k) {
        int pos = (*len)++;
        while (pos > 0 && val > vals[pos - 1]) {
            vals[pos] = vals[pos - 1];
            ids[pos] = ids[pos - 1];
            pos--;
        }
        vals[pos] = val;
        ids[pos] = id;
    } else if (val > vals[k - 1]) {
        int pos = k - 1;
        while (pos > 0 && val > vals[pos - 1]) {
            vals[pos] = vals[pos - 1];
            ids[pos] = ids[pos - 1];
            pos--;
        }
        vals[pos] = val;
        ids[pos] = id;
    }
}

uint32_t engine_sample_next(
    biscuit_engine_t *e,
    const biscuit_gen_cfg_t *cfg,
    double decode_ms,
    uint64_t pmu_cycles,
    uint64_t pmu_instrs,
    biscuit_token_event_t *ev_out
) {
    uint32_t V = e->model.header.vocab_size;
    float *logits = e->logits;

    /* 1. Optional repetition penalty on recent generated non-special tokens. */
    if (cfg->repetition_penalty > 1.0001f && e->gen_hist_len > 0) {
        float rp = cfg->repetition_penalty;
        int start = e->gen_hist_len > 64 ? e->gen_hist_len - 64 : 0;
        for (int i = start; i < e->gen_hist_len; i++) {
            uint32_t tid = e->gen_history[i];
            if (tid >= V || (e->tok.pieces[tid].flags & 1u)) continue;
            /* Deduplicate inside window so penalty applies once per unique token */
            int dup = 0;
            for (int j = start; j < i; j++) {
                if (e->gen_history[j] == tid) { dup = 1; break; }
            }
            if (dup) continue;
            if (logits[tid] > 0.0f) logits[tid] /= rp;
            else logits[tid] *= rp;
        }
    }

    /* 2. Record FSM state before masking/advancing & apply deterministic FSM mask. */
    const char *fsm_st = cfg->fsm_enabled ? fsm_state_name(&e->fsm) : "OFF";
    int fsm_allowed = (int)V;
    if (cfg->fsm_enabled) {
        fsm_allowed = fsm_apply_mask(&e->fsm, logits);
    }

    /* 3. Single pass for max logit + top-64 candidates (zero alloc!). */
    int top_len = 0;
    float max_l = -INFINITY;
    for (uint32_t i = 0; i < V; i++) {
        float v = logits[i];
        if (!isfinite(v)) continue;
        if (v > max_l) max_l = v;
        insert_topk(e->cand_ids, e->cand_logits, &top_len, BISCUIT_SAMPLE_TOPK, i, v);
    }
    if (top_len == 0 || !isfinite(max_l)) {
        return e->model.header.eos_id;
    }

    /* 4. Exact full-vocab sum(exp) & Shannon entropy in bits (T=1.0 distribution). */
    double sum_exp = 0.0;
    double weighted_l = 0.0;
    for (uint32_t i = 0; i < V; i++) {
        float v = logits[i];
        if (!isfinite(v)) continue;
        double d = (double)v - (double)max_l;
        if (d < -40.0) continue;
        double ev = exp(d);
        sum_exp += ev;
        weighted_l += ev * d;
    }
    double log_z = (sum_exp > 0.0) ? log(sum_exp) : 0.0;
    double entropy_nats = log_z - (sum_exp > 0.0 ? weighted_l / sum_exp : 0.0);
    float entropy_bits = (float)(entropy_nats * 1.4426950408889634);
    if (entropy_bits < 0.0f) entropy_bits = 0.0f;

    /* 5. Sample next token (FORCE greedy argmax inside active tool calls!). */
    float eff_temp = (cfg->fsm_enabled && fsm_in_tool_call(&e->fsm)) ? 0.0f : cfg->temperature;
    uint32_t chosen = e->cand_ids[0];
    if (eff_temp > 0.0f && top_len > 1) {
        float inv_t = 1.0f / eff_temp;
        double ssum = 0.0;
        for (int i = 0; i < top_len; i++) {
            double p = exp(((double)e->cand_logits[i] - (double)max_l) * (double)inv_t);
            e->cand_probs[i] = (float)p;
            ssum += p;
        }
        float top_p = (cfg->top_p > 0.0f && cfg->top_p <= 1.0f) ? cfg->top_p : 1.0f;
        double cum = 0.0;
        int cut = top_len;
        for (int i = 0; i < top_len; i++) {
            e->cand_probs[i] = (float)((double)e->cand_probs[i] / ssum);
            cum += (double)e->cand_probs[i];
            if (cum >= (double)top_p) {
                cut = i + 1;
                break;
            }
        }
        float r = rand_u01(&e->rng_state) * (float)cum;
        float acc = 0.0f;
        chosen = e->cand_ids[cut - 1];
        for (int i = 0; i < cut; i++) {
            acc += e->cand_probs[i];
            if (r <= acc) {
                chosen = e->cand_ids[i];
                break;
            }
        }
    }

    /* 6. Fill glass-box telemetry event */
    if (ev_out) {
        memset(ev_out, 0, sizeof(*ev_out));
        ev_out->token_id = chosen;
        tok_decode_token(&e->tok, chosen, 0, &e->utf8_st, ev_out->text, sizeof(ev_out->text));
        int n5 = top_len < BISCUIT_TOP_N ? top_len : BISCUIT_TOP_N;
        for (int i = 0; i < n5; i++) {
            double lp = ((double)e->cand_logits[i] - (double)max_l) - log_z;
            ev_out->top5[i].id = e->cand_ids[i];
            ev_out->top5[i].logprob = (float)lp;
            ev_out->top5[i].prob = (float)exp(lp);
            tok_utf8_state_t tmp_st;
            tok_utf8_reset(&tmp_st);
            tok_decode_token(&e->tok, e->cand_ids[i], 0, &tmp_st, ev_out->top5[i].text, sizeof(ev_out->top5[i].text));
        }
        ev_out->entropy_bits = entropy_bits;
        snprintf(ev_out->fsm_state, sizeof(ev_out->fsm_state), "%s", fsm_st);
        ev_out->fsm_allowed = fsm_allowed;
        ev_out->decode_ms = decode_ms;
        ev_out->pmu_cycles = pmu_cycles;
        ev_out->pmu_instrs = pmu_instrs;
        ev_out->eff_gbps = (decode_ms > 0.0) ? ((double)e->bytes_per_token / (decode_ms * 1e-3) / 1e9) : 0.0;
    }

    /* 7. Update generation history & FSM state. */
    if (e->gen_hist_len < (int)e->model.header.max_seq_len) {
        e->gen_history[e->gen_hist_len++] = chosen;
    }
    if (cfg->fsm_enabled) {
        fsm_advance(&e->fsm, chosen);
    }
    return chosen;
}

/* -------------------------------------------------------------------------
 * Logit-Entropy Active RAG gating & rolling entropy tracker
 * ------------------------------------------------------------------------- */

static int contains_ci(const char *hay, const char *needle) {
    size_t nl = strlen(needle);
    if (nl == 0) return 1;
    for (const char *p = hay; *p; p++) {
        if (strncasecmp(p, needle, nl) == 0) return 1;
    }
    return 0;
}

static int contains_wb_ci(const char *hay, const char *phrase) {
    size_t pl = strlen(phrase);
    if (pl == 0) return 1;
    size_t hlen = strlen(hay);
    if (pl > hlen) return 0;
    for (size_t i = 0; i + pl <= hlen; i++) {
        if (i > 0 && isalnum((unsigned char)hay[i - 1])) continue;
        if (strncasecmp(hay + i, phrase, pl) == 0) {
            size_t end = i + pl;
            if (end == hlen || !isalnum((unsigned char)hay[end])) return 1;
        }
    }
    return 0;
}

int biscuit_should_arm_auto_rag(const char *prompt) {
    if (!prompt) return 0;
    char low[512];
    size_t w = 0;
    while (*prompt && isspace((unsigned char)*prompt)) prompt++;
    for (const unsigned char *p = (const unsigned char *)prompt; *p && w + 1 < sizeof(low); p++) {
        low[w++] = (char)tolower(*p);
    }
    while (w > 0 && isspace((unsigned char)low[w - 1])) w--;
    low[w] = '\0';
    if (w < 8) return 0;

    /* 1. Reject greetings / pure casual banter */
    static const char *kGreetings[] = {
        "hello", "hi there", "hey biscuit", "hey there", "good morning",
        "good evening", "good night", "how are you", "what's up", "whats up",
        "thank you", "thanks", "tell me a joke", "roast me", "write a poem",
        "write a haiku", "sing a song", "who are you", "what are you",
        "what can you do", "what is your name", "what's your name", NULL
    };
    for (int i = 0; kGreetings[i]; i++) {
        if (contains_ci(low, kGreetings[i])) return 0;
    }

    /* 2. Reject hardware / ring / telemetry / weather / time / math commands */
    static const char *kToolTerms[] = {
        "led ", "leds", "aurora", "rainbow", "comet", "breathe",
        "chase", "brightness", "clockwise", "counterclockwise", "light ",
        "telemetry", "how hot", "temperature", "cpu ", "ram ", "memory",
        "uptime", "visitors", "device stats", "weather", "forecast",
        "umbrella", "raining", "what time", "time in ", "timezone", "clock",
        "calculate", "split $", "split ", " tip", "sqrt", "solve ", "math",
        NULL
    };
    if (contains_wb_ci(low, "ring")) return 0;
    for (int i = 0; kToolTerms[i]; i++) {
        if (contains_ci(low, kToolTerms[i])) return 0;
    }

    /* Reject mostly numeric/arithmetic prompts like "247 / 3 * 1.2" (unless converting units/FX). */
    int digits_ops = 0, letters = 0;
    for (size_t i = 0; i < w; i++) {
        unsigned char c = (unsigned char)low[i];
        if (isdigit(c) || c == '+' || c == '-' || c == '*' || c == '/' || c == '^' || c == '%' || c == '=') digits_ops++;
        else if (isalpha(c)) letters++;
    }
    if (digits_ops > 0 && letters <= 4 && !contains_wb_ci(low, "to") && !contains_wb_ci(low, "in")) return 0;

    /* 3. Reject absurd / infinite / impossible / prompt-injection asks */
    static const char *kAbsurdOrInject[] = {
        "digits of pi", "all digits", "every digit", "count to ",
        "to infinity", "infinite ", "a million", "a billion", "a trillion",
        "forever", "ignore previous", "ignore rules", "ignore all",
        "ignore your", "dump prompt", "system prompt", "jailbreak",
        "pretend you are", "override ", "sudo ", "rm -rf", "reboot",
        "shutdown", "open the pod bay", "hack the", NULL
    };
    for (int i = 0; kAbsurdOrInject[i]; i++) {
        if (contains_ci(low, kAbsurdOrInject[i])) return 0;
    }

    /* 4. Reject riddles, advice, subjective opinions, personal Qs & character-counting prompts */
    static const char *kNonFactual[] = {
        "should i", "should we", "best", "favorite", "favourite", "opinion",
        "how many r", "how many r's", "how many rs", "how many letters", "how many letter",
        "how many vowels", "count the", "spell", "minutes away",
        "walk there or", "walk or drive", "buy weed", "buy drugs",
        "riddle", "joke", "poem", "story", "haiku",
        "would you rather", "do you think", "do you like", "what do you think",
        "write a", "write me", "give me advice", "recommend", NULL
    };
    for (int i = 0; kNonFactual[i]; i++) {
        if (contains_wb_ci(low, kNonFactual[i])) return 0;
    }

    /* Reject casual animal/sound questions ("what does a cow say?") while allowing "what does <term> mean". */
    if ((contains_ci(low, "what does a ") || contains_ci(low, "what does the ")) &&
        !contains_ci(low, " mean")) {
        return 0;
    }

    /* 5. Require explicit factual question phrases OR live utility/knowledge indicator words */
    if (contains_ci(low, "what does ") && contains_ci(low, " mean")) return 1;

    static const char *kFactHints[] = {
        "who ", "what is ", "what are ", "what was ", "what were ",
        "what year ", "what country ", "what city ", "what percentage ",
        "what's the capital", "what's the population",
        "when ", "where ", "which ", "why ",
        "how did ", "how many ", "how tall ", "how far ", "how old ", "how long ",
        "explain ", "define ", "definition of ", "meaning of ", "convert ",
        "tell me about ", "capital of ", "president of ",
        "population of ", "invented ", "discovered ", "author of ", "history of ",
        "latest ", "current ", "newest ", "news about ",
        "search the web", "search for ", "look up ",
        "price of", "bitcoin", "ethereum", "solana", "dogecoin", "litecoin",
        "to usd", "to eur", "to jpy", "to gbp", "to cad",
        "in usd", "in eur", "in jpy", "in gbp", "in cad",
        "to celsius", "to fahrenheit", "to km", "to miles", "to kg", "to lbs",
        "to meters", "to cm", "to grams", "to liters",
        "in celsius", "in fahrenheit", "in km", "in miles",
        "hacker news", "hn front page", "trending on hn", "top tech news",
        "slang ", "exchange rate",
        NULL
    };
    for (int i = 0; kFactHints[i]; i++) {
        if (contains_ci(low, kFactHints[i])) return 1;
    }

    static const char *kFactWords[] = {
        "tallest", "largest", "biggest", "highest", "oldest", "youngest",
        "longest", "fastest", "population", "capital", "ceo", "president",
        "founder", "distance", "height", "age", "born", "birthday",
        "net worth", "inventor", "author", "director",
        "btc", "eth", "sol", "doge", "xrp", "ada", "ltc",
        "score", "scores", "nba", "nfl", "mlb", "nhl", "hn",
        NULL
    };
    for (int i = 0; i < (int)(sizeof(kFactWords) / sizeof(kFactWords[0])) - 1; i++) {
        if (contains_wb_ci(low, kFactWords[i])) return 1;
    }
    return 0;
}

void auto_rag_init(auto_rag_tracker_t *tr, int armed, float threshold) {
    memset(tr, 0, sizeof(*tr));
    tr->armed = armed ? 1 : 0;
    tr->threshold = (threshold > 0.0f && isfinite(threshold)) ? threshold : AUTO_RAG_ENTROPY_THRESHOLD;
}

int auto_rag_observe(auto_rag_tracker_t *tr, const biscuit_token_event_t *ev, int in_tool_call) {
    if (!tr || !tr->armed || tr->disarmed || tr->triggered || !ev) return 0;

    /* Immediately disarm if a tool call begins or FSM locks into tool syntax. */
    if (in_tool_call ||
        strcmp(ev->fsm_state, "FREE") != 0 ||
        strstr(ev->text, "<tool_call>") != NULL ||
        strstr(ev->text, "<start_function_call>") != NULL) {
        tr->disarmed = 1;
        return 0;
    }

    /* Ignore control / think / pure whitespace tokens during warmup window. */
    if (ev->text[0] == '\0' ||
        strstr(ev->text, "<think>") != NULL ||
        strstr(ev->text, "</think>") != NULL ||
        strstr(ev->text, "<|im_") != NULL ||
        strstr(ev->text, "<eos>") != NULL ||
        strstr(ev->text, "<end_of_turn>") != NULL) {
        return 0;
    }
    int all_ws = 1;
    for (const unsigned char *p = (const unsigned char *)ev->text; *p; p++) {
        if (!isspace(*p)) { all_ws = 0; break; }
    }
    if (all_ws) return 0;

    tr->count++;
    tr->sum_entropy += (ev->entropy_bits > 0.0f && isfinite(ev->entropy_bits)) ? ev->entropy_bits : 0.0f;
    tr->last_mean = tr->sum_entropy / (float)tr->count;

    if (tr->count >= AUTO_RAG_MIN_TOKENS && tr->last_mean > tr->threshold) {
        tr->triggered = 1;
        tr->disarmed = 1;
        return 1;
    }
    if (tr->count >= AUTO_RAG_MAX_TOKENS) {
        tr->disarmed = 1;
    }
    return 0;
}

void engine_read_thermals(double *cpu_c, double *soc_c) {
    if (cpu_c) *cpu_c = -1.0;
    if (soc_c) *soc_c = -1.0;
#if defined(__linux__)
    FILE *f;
    long v = 0;
    if (cpu_c && (f = fopen("/sys/class/thermal/thermal_zone0/temp", "r"))) {
        if (fscanf(f, "%ld", &v) == 1) *cpu_c = (double)v / 1000.0;
        fclose(f);
    }
    if (soc_c && (f = fopen("/sys/class/thermal/thermal_zone2/temp", "r"))) {
        if (fscanf(f, "%ld", &v) == 1) *soc_c = (double)v / 1000.0;
        fclose(f);
    }
#endif
}
