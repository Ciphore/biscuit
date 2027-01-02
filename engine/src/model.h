#ifndef BISCUIT_MODEL_H
#define BISCUIT_MODEL_H

#include "bsct.h"
#include "fsm.h"
#include "kernels.h"
#include "tokenizer.h"

#include <stddef.h>
#include <stdint.h>

#define BISCUIT_TOP_N 5
#define BISCUIT_SAMPLE_TOPK 64
#define BISCUIT_DEFAULT_MIN_P 0.08f

typedef struct {
    uint32_t id;
    float    prob;
    float    logprob;
    char     text[48];
} biscuit_cand_t;

typedef struct {
    uint32_t       token_id;
    char           text[64];
    biscuit_cand_t top5[BISCUIT_TOP_N];
    float          entropy_bits;
    char           fsm_state[16];
    int            fsm_allowed;
    double         decode_ms;
    uint64_t       pmu_cycles;
    uint64_t       pmu_instrs;
    double         eff_gbps;
} biscuit_token_event_t;

typedef struct {
    int   act_mode;           /* BSCT_ACT_Q8 (0) or BSCT_ACT_Q5 (1) */
    int   fsm_enabled;        /* 0 or 1 */
    float temperature;        /* <= 0 means greedy */
    float top_p;              /* 0..1 */
    float min_p;              /* 0 = default (BISCUIT_DEFAULT_MIN_P), <0 = off, (0,1) = min-p cutoff */
    float repetition_penalty; /* 1.0 = off */
    int   max_tokens;
    int   mtp_draft;          /* 0 = off, 1..3 = native MTP-1 draft tokens per verify */
} biscuit_gen_cfg_t;

typedef struct {
    int         num_threads;
    uint32_t    prefix_cap;       /* 0 = auto (512 Gemma3, 384 Qwen3/3.5) */
    uint32_t    max_seq_cap;      /* 0 = h->max_seq_len; else clamp runtime kv_cap */
    int         mtp_draft;        /* -1 = model default (3 if v4 MTP-1), 0 = off, 1..3 */
    const char *prefix_snap_path; /* NULL/empty = in-RAM snap; else spill prefix snap to disk */
} biscuit_engine_opts_t;

typedef struct {
    bsct_model_t  model;
    tokenizer_t   tok;
    biscuit_fsm_t fsm;
    biscuit_pool_t pool;

    /* Single aligned static arena allocated ONCE at startup! */
    uint8_t *arena;
    size_t   arena_bytes;

    /* Arena pointers (FP16 KV cache when kv_quant==0, Q8_0 KV cache when kv_quant==1) */
    uint16_t     *k_cache[BSCT_MAX_LAYERS];
    uint16_t     *v_cache[BSCT_MAX_LAYERS];
    uint16_t     *k_snap[BSCT_MAX_LAYERS];
    uint16_t     *v_snap[BSCT_MAX_LAYERS];
    block_q8_0_t *k_cache_q8[BSCT_MAX_LAYERS];
    block_q8_0_t *v_cache_q8[BSCT_MAX_LAYERS];
    block_q8_0_t *k_snap_q8[BSCT_MAX_LAYERS];
    block_q8_0_t *v_snap_q8[BSCT_MAX_LAYERS];
    uint32_t      layer_cap[BSCT_MAX_LAYERS];
    uint32_t      snap_cap[BSCT_MAX_LAYERS];
    uint32_t      kv_cap;
    uint32_t      prefix_cap;
    int           prefix_snap_on_disk;
    int           prefix_snap_direct;
    int           prefix_snap_fd;
    uint8_t      *prefix_snap_bounce;
    size_t        prefix_snap_bounce_cap;
    char          prefix_snap_path[512];

    /* BSCT v3 Qwen3.5 Gated DeltaNet live state (FP32 or FP16) + FP16 prefix snapshot */
    void         *dn_state[BSCT_MAX_LAYERS];
    uint16_t     *dn_snap[BSCT_MAX_LAYERS];
    float        *dn_conv_state[BSCT_MAX_LAYERS];
    uint16_t     *dn_conv_snap[BSCT_MAX_LAYERS];
    float        *dn_z_b;
    float        *dn_y_b;
    float        *dn_a_b;
    float        *dn_b_b;
    float        *dn_conv_out;
    float        *dn_decay;
    float        *dn_beta;
    float        *dn_conv_out_b;
    float        *dn_decay_b;
    float        *dn_beta_b;
    float        *q_tmp;
    float        *attn_gate_b;

    float *x;
    float *h;
    float *qkv;
    float *attn_out;
    float *o;
    float *gate_up;
    float *ff;
    float *d;
    float *logits;
    float *scores;

    act_q8_0_t *xq;
    lut16_t    *l16;
    lut8_t     *l8;
    int32_t    *bsum;

    /* T-MAC Q5 B=4 batch LUT scratch (~74 KiB, enables T-MAC prefill on v3 & v4!) */
    act_q8_0_t *xq_b;
    lut8_t     *l8_b;
    int32_t    *bsum_b;

    /* BSCT v4 Native MTP-1 KV cache, hidden states & exact DeltaNet SpecDec rollback */
    uint16_t     *mtp_k_cache;
    uint16_t     *mtp_v_cache;
    uint16_t     *mtp_k_snap;
    uint16_t     *mtp_v_snap;
    block_q8_0_t *mtp_k_cache_q8;
    block_q8_0_t *mtp_v_cache_q8;
    block_q8_0_t *mtp_k_snap_q8;
    block_q8_0_t *mtp_v_snap_q8;
    float        *mtp_cat;
    float        *mtp_h_prev;
    float        *mtp_h_snap;
    float        *mtp_h_chunk;
    float        *mtp_h_draft;
    float        *verify_logits;
    float        *draft_probs;
    float        *target_probs;
    uint32_t     *spec_hist;
    void         *dn_spec_snap[BSCT_MAX_LAYERS];
    float        *dn_conv_spec_snap[BSCT_MAX_LAYERS];
    float        *dn_replay_conv_in[BSCT_MAX_LAYERS];
    float        *dn_replay_decay[BSCT_MAX_LAYERS];
    float        *dn_replay_beta[BSCT_MAX_LAYERS];

    /* Batched prefill scratch (B up to BISCUIT_PREFILL_BATCH=32) */
    float  *xb;
    float  *hb;
    float  *qkv_gu_b;
    float  *attn_out_b;
    int8_t *xt_buf;
    float  *xd_buf;

    float *rope_inv_local;
    float *rope_inv_global;
    float *rope_cos_local;
    float *rope_sin_local;
    float *rope_cos_global;
    float *rope_sin_global;

    uint32_t *gen_history;
    int       gen_hist_len;

    uint32_t *cand_ids;
    float    *cand_logits;
    float    *cand_probs;

    /* Runtime sequence state */
    uint32_t prefix_len;
    uint32_t cur_pos;
    int      act_mode;
    int      pmu_cycles_fd;
    int      pmu_instrs_fd;
    int      pmu_available;
    uint64_t rng_state;
    tok_utf8_state_t utf8_st;
    size_t   bytes_per_token;

    /* Native MTP-1 speculative decoding state & telemetry */
    int      mtp_alloc_k;
    int      mtp_draft_k;
    int      mtp_sync_enabled;
    int      mtp_has_h_prev;
    uint32_t mtp_synced_pos;
    int      mtp_prefix_has_h_prev;
    uint32_t mtp_prefix_synced_pos;
    uint64_t mtp_verify_steps;
    uint64_t mtp_accepted_tokens;
    uint64_t mtp_turn_verify_steps;
    uint64_t mtp_turn_accepted_tokens;
} biscuit_engine_t;

int  engine_init(biscuit_engine_t *e, const char *model_path, int num_threads, uint32_t prefix_cap, char *err_buf, size_t err_cap);
int  engine_init_ex(biscuit_engine_t *e, const char *model_path, const biscuit_engine_opts_t *opts, char *err_buf, size_t err_cap);
void engine_free(biscuit_engine_t *e);

/* Open/close Linux PMUv3 hardware counters on the calling thread. */
void engine_pmu_open(biscuit_engine_t *e);
void engine_pmu_close(biscuit_engine_t *e);

/* Reset full KV cache to empty (pos = 0). */
void engine_reset(biscuit_engine_t *e);

/* Boot-time KV prefix pinning: prefills tokens once and snapshots KV state. */
int  engine_pin_prefix(biscuit_engine_t *e, const uint32_t *tokens, int n);

/* Restore KV cache to the pinned prefix snapshot (<0.8 ms memcpy). */
void engine_reset_to_prefix(biscuit_engine_t *e);

/* Run one token forward pass at sequence position `pos`.
 * Passing compute_logits == 0 skips the final RMSNorm and lm_head matvec completely. */
int  engine_forward_token(
    biscuit_engine_t *e,
    uint32_t token_id,
    uint32_t pos,
    int compute_logits,
    double *out_ms,
    uint64_t *out_cycles,
    uint64_t *out_instrs
);

/* Batched prefill forward pass starting at e->cur_pos (processes chunks of up to B=32). */
int  engine_forward_tokens(biscuit_engine_t *e, const int *tokens, int n_tokens, int compute_last_logits);

/* Prefill a sequence of tokens starting at e->cur_pos. */
int  engine_prefill(biscuit_engine_t *e, const uint32_t *tokens, int n, int compute_last_logits);

/* Compute glass-box telemetry, apply FSM mask & sampling, and advance FSM state. */
uint32_t engine_sample_next(
    biscuit_engine_t *e,
    const biscuit_gen_cfg_t *cfg,
    double decode_ms,
    uint64_t pmu_cycles,
    uint64_t pmu_instrs,
    biscuit_token_event_t *ev_out
);

/* Emit a deterministic FSM-forced token (computed with lm_head skipped) while keeping
 * telemetry event, UTF-8 decoder, generation history, and FSM state in exact sync.
 * Returns 0 on success, -1 on invalid arguments. */
int engine_sample_forced_token(
    biscuit_engine_t *e,
    uint32_t forced_id,
    const biscuit_gen_cfg_t *cfg,
    double step_ms,
    uint64_t cyc,
    uint64_t ins,
    biscuit_token_event_t *out_ev
);

/* Run one native MTP-1 step on transition (h_in, tok_in) at sequence position `pos` (>= 1).
 * Cache slot is (pos - 1) % max_seq_len so slot 0 holds (h_0, tok_1).
 * When compute_logits != 0, writes tied lm_head logits into e->logits. */
int engine_mtp_draft_step(
    biscuit_engine_t *e,
    const float *h_in,
    uint32_t tok_in,
    uint32_t pos,
    int compute_logits,
    float *out_h_next
);

/* Batched B-token verify forward pass (2 <= B <= BISCUIT_SPEC_MAX_B): snapshots DeltaNet/conv
 * state for zero-GEMM rollback, stores B MTP hidden states in e->mtp_h_chunk, and computes
 * all B lm_head logits in e->verify_logits via one batched projection. */
int engine_forward_chunk_verify(
    biscuit_engine_t *e,
    const uint32_t *tokens,
    int B,
    uint32_t base_pos
);

/* Roll back DeltaNet/conv state after a B-token verify pass to k accepted tokens (1 <= k <= B). */
void engine_spec_rollback_dn(biscuit_engine_t *e, int k, int B);

/* Execute one full lossless MTP-1 speculative step starting from an already-emitted,
 * unfed token t0 at e->cur_pos. Emits 0..max_new_emit new token events into out_evs. */
int engine_spec_step(
    biscuit_engine_t *e,
    uint32_t t0,
    const biscuit_gen_cfg_t *cfg,
    int max_new_emit,
    biscuit_token_event_t *out_evs,
    int *out_emitted,
    uint32_t *out_last_tok,
    int *out_last_fed
);

static inline double engine_mtp_accept_mean(const biscuit_engine_t *e) {
    if (!e || e->mtp_verify_steps == 0) return 0.0;
    return (double)e->mtp_accepted_tokens / (double)e->mtp_verify_steps;
}

static inline double engine_mtp_turn_accept_mean(const biscuit_engine_t *e) {
    if (!e || e->mtp_turn_verify_steps == 0) return 0.0;
    return (double)e->mtp_turn_accepted_tokens / (double)e->mtp_turn_verify_steps;
}

#define AUTO_RAG_ENTROPY_THRESHOLD 2.2f
#define AUTO_RAG_MIN_TOKENS 6
#define AUTO_RAG_MAX_TOKENS 16

typedef struct {
    int   armed;
    int   disarmed;
    int   triggered;
    int   count;
    float threshold;
    float sum_entropy;
    float last_mean;
    float recent[3];
    int   recent_idx;
    int   recent_count;
} auto_rag_tracker_t;

/* Guardrail: returns 1 only when prompt looks like a factual/knowledge question
 * (excludes greetings, hardware/ring/weather/math/time commands, impossible/infinite asks, injections). */
int  biscuit_should_arm_auto_rag(const char *prompt);
void auto_rag_init(auto_rag_tracker_t *tr, int armed, float threshold);
/* Observe one generated non-tool, non-think token; returns 1 on the exact step Active RAG triggers. */
int  auto_rag_observe(auto_rag_tracker_t *tr, const biscuit_token_event_t *ev, int in_tool_call);
/* Check at end-of-turn stop token whether short uncertain draft should trigger Active RAG. */
int  auto_rag_check_on_stop(auto_rag_tracker_t *tr, int in_tool_call);

/* Read Echo Dot thermal sensors in Celsius (-1.0 if unavailable). */
void engine_read_thermals(double *cpu_c, double *soc_c);

#endif /* BISCUIT_MODEL_H */
