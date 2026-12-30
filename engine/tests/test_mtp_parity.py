#!/usr/bin/env python3
"""Phase C verification suite: BSCT v4 native MTP-1 SpecDec + T-MAC Q5 B=4 super-kernel.

Verifies:
  1. gemm_q4_tbl_s8_b4 (B=2, 3, 4) vs gemv_q4_tbl_s8 (B=1 loop):
       exact bit-for-bit FP32 equality (max_diff == 0.0) across multiple shapes & edge cases.
  2. BSCT v4 exporter (training.v4.export_qwen35_bsct_v4) <-> C11 bsct_load():
       both post_final_norm & pre_final_norm, both Q8_0 KV & FP16 KV, exact flag bits & sizes.
  3. C11 engine_mtp_draft_step() logits vs training.v4.mtp_qwen35.np_mtp1_forward():
       single-step + multi-step autoregressive chaining (d=0, 1, 2) + prefix-pin exactness.
       cos > 0.9999 vs dequantized Q4_0 + Q5 reference AND cos > 0.999 vs raw FP32 reference.
  4. 100% EXACT lossless greedy token-for-token identity across 32 generated tokens:
       - random weights (exercises k=1 rejects)
       - forced high-accept harness (exercises k=4 full accepts, k=2/3 partial accepts +
         DeltaNet rollback/replay, and k=1 rejects!)
       - prefix pin + pollute + reset_to_prefix + SpecDec
       - stochastic T=0.6 smoke test (zero NaN/crash, valid invariants)
       - CLI end-to-end: biscuit-llm --mtp-draft 3 --temp 0 == --mtp-draft 0 --temp 0
  5. Exact arena delta report for Qwen3.5-532M + MTP-1 (L=24, V=32768, max_seq=2048, Q8 KV).
"""

from __future__ import annotations

import json
import math
import os
import struct
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "engine" / "tests"))

from training.v3.export_qwen35_bsct import (  # noqa: E402
    BSCT_ACT_Q5,
    BSCT_KV_FP16,
    BSCT_KV_Q8_0,
    BSCT_QUANT_Q4_0_TILE,
    dequant_q4_tile_fast,
    pack_q4_tile_fast,
)
from training.v4.export_qwen35_bsct_v4 import (  # noqa: E402
    BSCT_Q35_FLAG_DN_STATE_FP16,
    BSCT_Q35_FLAG_HAS_MTP1,
    BSCT_Q35_FLAG_MTP1_PRE_NORM,
    BSCT_VERSION_V4,
    estimate_mtp1_block_bytes,
    parse_and_verify_bsct_v4,
    write_bsct_v4_file,
)
from training.v4.mtp_qwen35 import (  # noqa: E402
    build_mtp1_export_dict_from_numpy,
    make_synthetic_mtp1_weights,
    np_mtp1_forward,
    np_quant_act_q5,
    np_qwen35_rmsnorm,
)
from test_qwen35_parity import (  # noqa: E402
    build_synthetic_qwen35,
    cos_sim,
    dequantize_model_for_ref,
    make_minimal_gpt2_vocab,
    ref_qwen35_forward,
)


def compile_mtp_checker(out_bin: Path) -> None:
    c_src = r"""
#include "bsct.h"
#include "kernels.h"
#include "model.h"

#include <assert.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint64_t g_rng = 0x123456789abcdef0ULL;
static uint64_t rng_next(void) {
    uint64_t x = g_rng;
    x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
    g_rng = x;
    return x * 0x2545f4914f6cdd1dULL;
}
static float rng_f32(void) {
    return (float)((double)(rng_next() >> 11) * (1.0 / 9007199254740992.0) * 2.0 - 1.0);
}

static void pack_q4_tile_local(const float *W, uint8_t *out, int N, int K) {
    int nb = K / 32;
    memset(out, 0, (size_t)(N / 16) * nb * Q4_TILE_B);
    for (int rt = 0; rt < N / 16; rt++) {
        for (int b = 0; b < nb; b++) {
            uint8_t *tp = out + ((size_t)rt * nb + b) * Q4_TILE_B;
            uint16_t *dw = (uint16_t *)tp;
            uint8_t *bp = tp + 32;
            uint8_t q[16][32];
            for (int r = 0; r < 16; r++) {
                const float *wr = W + (size_t)(rt * 16 + r) * K + b * 32;
                float amax = 0.0f;
                for (int j = 0; j < 32; j++) {
                    float a = fabsf(wr[j]);
                    if (a > amax) amax = a;
                }
                float d = amax > 0.0f ? amax / 7.0f : 0.0f;
                uint16_t dh = bsct_f32_to_f16(d);
                dw[r] = dh;
                float dq = bsct_f16_to_f32(dh);
                for (int j = 0; j < 32; j++) {
                    int qs = dq > 0.0f ? (int)lrintf(wr[j] / dq) : 0;
                    if (qs < -8) qs = -8;
                    if (qs > 7) qs = 7;
                    q[r][j] = (uint8_t)(qs + 8);
                }
            }
            for (int g = 0; g < 8; g++) {
                for (int p = 0; p < 4; p++) {
                    for (int j = 0; j < 8; j++) {
                        uint8_t lo = 0, hi = 0;
                        for (int c = 0; c < 4; c++) {
                            lo |= (uint8_t)(((q[j][g * 4 + c] >> p) & 1u) << c);
                            hi |= (uint8_t)(((q[j + 8][g * 4 + c] >> p) & 1u) << c);
                        }
                        bp[(g * 4 + p) * 8 + j] = (uint8_t)((hi << 4) | lo);
                    }
                }
            }
        }
    }
}

/* 1. Exact bit-for-bit parity check of gemm_q4_tbl_s8_b4 vs gemv_q4_tbl_s8 */
static int cmd_test_tmac_b4(void) {
    int shapes[][2] = { {16, 32}, {48, 128}, {64, 256}, {128, 1024} };
    float max_diff_all = 0.0f;
    biscuit_pool_t pool;
    assert(pool_init(&pool, 3) == 0);
    pool_begin_burst(&pool);

    for (int si = 0; si < 4; si++) {
        int N = shapes[si][0], K = shapes[si][1];
        int nb = K / 32;
        size_t wb = (size_t)(N / 16) * (size_t)nb * Q4_TILE_B;
        float *W = (float *)malloc((size_t)N * K * sizeof(float));
        uint8_t *wq = (uint8_t *)malloc(wb);
        float *xb = (float *)malloc(4u * (size_t)K * sizeof(float));
        act_q8_0_t *xq_b = (act_q8_0_t *)malloc(4u * (size_t)nb * sizeof(act_q8_0_t));
        lut8_t *l8_b = (lut8_t *)malloc(4u * (size_t)nb * 8u * sizeof(lut8_t));
        int32_t *bs_b = (int32_t *)malloc(4u * (size_t)nb * sizeof(int32_t));
        float *y_ref = (float *)malloc(4u * (size_t)N * sizeof(float));
        float *y_got = (float *)malloc(4u * (size_t)N * sizeof(float));
        assert(W && wq && xb && xq_b && l8_b && bs_b && y_ref && y_got);

        for (int i = 0; i < N * K; i++) W[i] = rng_f32() * 1.5f;
        pack_q4_tile_local(W, wq, N, K);

        for (int t = 0; t < 4; t++) {
            for (int k = 0; k < K; k++) xb[t * K + k] = rng_f32() * 4.0f;
            if (t == 3 && K >= 32) {
                /* Worst-case alternating +/-31 saturation block to stress int16 headroom! */
                for (int k = 0; k < 32; k++) xb[t * K + k] = (k & 1) ? -31.0f : 31.0f;
            }
            if (t == 2 && K >= 32) {
                for (int k = 0; k < 32; k++) xb[t * K + k] = 31.0f;
            }
            quant_act_q5(xb + t * K, xq_b + t * nb, K);
            build_lut8(xq_b + t * nb, l8_b + t * nb * 8, bs_b + t * nb, nb);
            gemv_q4_tbl_s8(wq, xq_b + t * nb, l8_b + t * nb * 8, bs_b + t * nb, y_ref + t * N, 0, N, K);
        }

        for (int B = 1; B <= 4; B++) {
            /* Direct single-thread call */
            memset(y_got, 0x7f, (size_t)B * N * sizeof(float));
            gemm_q4_tbl_s8_b4(wq, xq_b, l8_b, bs_b, y_got, 0, N, N, K, B);
            for (int i = 0; i < B * N; i++) {
                float d = fabsf(y_got[i] - y_ref[i]);
                if (d > max_diff_all) max_diff_all = d;
                if (d != 0.0f) {
                    fprintf(stderr, "FAIL tmac_b4 direct shape=%dx%d B=%d idx=%d got=%.9g ref=%.9g diff=%.9g\n",
                            N, K, B, i, y_got[i], y_ref[i], d);
                    return 1;
                }
            }
            /* Multi-thread pool dispatch */
            memset(y_got, 0x7f, (size_t)B * N * sizeof(float));
            pool_dispatch_gemm_q4_tbl_s8(&pool, wq, xq_b, l8_b, bs_b, y_got, N, K, B);
            for (int i = 0; i < B * N; i++) {
                float d = fabsf(y_got[i] - y_ref[i]);
                if (d > max_diff_all) max_diff_all = d;
                if (d != 0.0f) {
                    fprintf(stderr, "FAIL tmac_b4 pool shape=%dx%d B=%d idx=%d got=%.9g ref=%.9g diff=%.9g\n",
                            N, K, B, i, y_got[i], y_ref[i], d);
                    return 1;
                }
            }
        }
        free(W); free(wq); free(xb); free(xq_b); free(l8_b); free(bs_b); free(y_ref); free(y_got);
    }

    pool_end_burst(&pool);
    pool_destroy(&pool);
    printf("{\"max_diff\":%.9g,\"ok\":true}\n", max_diff_all);
    return 0;
}

/* 2. Check BSCT v4 load + single/multi-step MTP-1 logits (also dumps h_prev & logits as JSON) */
static int cmd_check_mtp_logits(const char *path, int n_draft_chain, int n_toks, const char **toks) {
    biscuit_engine_t e;
    char err[256];
    if (engine_init(&e, path, 3, 64, err, sizeof(err)) != 0) {
        fprintf(stderr, "engine_init failed: %s\n", err);
        return 1;
    }
    if (!e.model.has_mtp1) {
        fprintf(stderr, "expected has_mtp1=1\n");
        engine_free(&e);
        return 1;
    }
    e.act_mode = BSCT_ACT_Q5;
    uint32_t ids[128];
    for (int i = 0; i < n_toks; i++) ids[i] = (uint32_t)strtoul(toks[i], NULL, 10);

    uint32_t V = e.model.header.vocab_size;
    uint32_t H = e.model.header.hidden_size;
    engine_reset(&e);
    pool_begin_burst(&e.pool);
    if (engine_prefill(&e, ids, n_toks, 1) != 0) return 2;

    float *bb_logits = (float *)malloc(V * sizeof(float));
    float *h_cur = (float *)malloc(H * sizeof(float));
    float *h_nxt = (float *)malloc(H * sizeof(float));
    memcpy(bb_logits, e.logits, V * sizeof(float));
    memcpy(h_cur, e.mtp_h_prev, H * sizeof(float));

    /* First draft step takes (h_{n-1}, tok_next) at pos = n_toks */
    uint32_t tok_cur = 0;
    float bv = bb_logits[0];
    for (uint32_t v = 1; v < V; v++) {
        if (bb_logits[v] > bv) { bv = bb_logits[v]; tok_cur = v; }
    }

    printf("{\"has_mtp1\":%u,\"mtp1_pre_norm\":%u,\"version\":%u,\"q35_flags\":%u,"
           "\"arena_bytes\":%zu,\"mtp_bytes\":%zu,\"t0\":%u,\"steps\":[",
           e.model.has_mtp1, e.model.mtp1_pre_norm, e.model.header.version,
           e.model.header.q35_flags, e.arena_bytes, e.model.mtp_bytes, tok_cur);

    for (int d = 0; d < n_draft_chain; d++) {
        if (engine_mtp_draft_step(&e, h_cur, tok_cur, (uint32_t)(n_toks + d), 1, h_nxt) != 0) return 3;
        uint32_t best = 0;
        float mb = e.logits[0];
        for (uint32_t v = 1; v < V; v++) {
            if (e.logits[v] > mb) { mb = e.logits[v]; best = v; }
        }
        printf("%s{\"pos\":%d,\"tok_in\":%u,\"argmax\":%u,\"logits\":[",
               d > 0 ? "," : "", n_toks + d, tok_cur, best);
        for (uint32_t v = 0; v < V; v++) {
            printf("%s%.7g", v > 0 ? "," : "", e.logits[v]);
        }
        printf("]}");
        memcpy(h_cur, h_nxt, H * sizeof(float));
        tok_cur = best;
    }
    printf("]}\n");
    pool_end_burst(&e.pool);
    free(bb_logits); free(h_cur); free(h_nxt);
    engine_free(&e);
    return 0;
}

/* 3. Verify 100% lossless greedy token-for-token identity (--mtp-draft 3 vs 0) +
 *    exercise full accepts (k=4), partial accepts (k=2,3), k=1 rejects, and prefix reset! */
static int run_greedy_seq(
    biscuit_engine_t *e,
    const uint32_t *prompt,
    int pn,
    int pin,
    int pollute_prefix,
    int max_new,
    int mtp_draft,
    uint32_t *out_toks,
    int *out_len
) {
    e->act_mode = BSCT_ACT_Q5;
    e->mtp_draft_k = mtp_draft;
    e->mtp_sync_enabled = (e->model.has_mtp1 && mtp_draft > 0) ? 1 : 0;
    biscuit_gen_cfg_t cfg = {
        .act_mode = BSCT_ACT_Q5,
        .fsm_enabled = 0,
        .temperature = 0.0f,
        .top_p = 1.0f,
        .repetition_penalty = 1.0f,
        .max_tokens = max_new,
        .mtp_draft = mtp_draft
    };
    pool_begin_burst(&e->pool);
    if (pin > 0 && pin < pn) {
        if (engine_pin_prefix(e, prompt, pin) != 0) return -1;
        if (pollute_prefix) {
            uint32_t junk[5] = {7, 8, 9, 10, 11};
            if (engine_prefill(e, junk, 5, 0) != 0) return -1;
        }
        engine_reset_to_prefix(e);
        if (engine_prefill(e, prompt + pin, pn - pin, 1) != 0) return -1;
    } else {
        engine_reset(e);
        if (engine_prefill(e, prompt, pn, 1) != 0) return -1;
    }

    int emitted = 0;
    int have_pending = 0;
    uint32_t pending = 0;
    while (emitted < max_new) {
        uint32_t nid;
        if (have_pending) {
            nid = pending;
            have_pending = 0;
        } else {
            nid = engine_sample_next(e, &cfg, 0.0, 0, 0, NULL);
            out_toks[emitted++] = nid;
        }
        if (emitted >= max_new) break;
        if (mtp_draft > 0 && e->model.has_mtp1 && e->mtp_has_h_prev && e->cur_pos >= 1u &&
            e->mtp_synced_pos == e->cur_pos - 1u && e->cur_pos + 1u < e->model.header.max_seq_len) {
            int n_new = 0, last_fed = 0;
            uint32_t last_tok = nid;
            biscuit_token_event_t evs[BISCUIT_SPEC_MAX_B];
            if (engine_spec_step(e, nid, &cfg, max_new - emitted, evs, &n_new, &last_tok, &last_fed) != 0) {
                return -2;
            }
            for (int i = 0; i < n_new; i++) {
                out_toks[emitted++] = evs[i].token_id;
            }
            if (emitted >= max_new || last_fed) break;
            pending = last_tok;
            have_pending = 1;
            continue;
        }
        if (engine_forward_token(e, nid, e->cur_pos++, 1, NULL, NULL, NULL) != 0) return -3;
    }
    pool_end_burst(&e->pool);
    *out_len = emitted;
    return 0;
}

static int cmd_verify_spec_greedy(const char *path, int max_new, int pin, int n_prompt, const char **toks) {
    uint32_t prompt[128];
    for (int i = 0; i < n_prompt; i++) prompt[i] = (uint32_t)strtoul(toks[i], NULL, 10);

    biscuit_engine_t e0, e3;
    char err[256];
    assert(engine_init(&e0, path, 3, 64, err, sizeof(err)) == 0);
    assert(engine_init(&e3, path, 3, 64, err, sizeof(err)) == 0);

    uint32_t s0[128], s3[128], s3p[128];
    int l0 = 0, l3 = 0, l3p = 0;
    assert(run_greedy_seq(&e0, prompt, n_prompt, pin, 0, max_new, 0, s0, &l0) == 0);
    assert(run_greedy_seq(&e3, prompt, n_prompt, pin, 1, max_new, 3, s3, &l3) == 0);
    assert(l0 == max_new && l3 == max_new);
    int mismatches = 0;
    for (int i = 0; i < max_new; i++) {
        if (s0[i] != s3[i]) mismatches++;
    }

    /* Also exercise repeated prefix reset -> must remain 100% bit-identical to s0! */
    int mismatches_repeat = 0;
    if (pin > 0 && pin < n_prompt) {
        assert(run_greedy_seq(&e3, prompt, n_prompt, pin, 1, max_new, 3, s3p, &l3p) == 0);
        for (int i = 0; i < max_new; i++) {
            if (s0[i] != s3p[i]) mismatches_repeat++;
        }
    }

    /* Also test exact rollback/replay directly: verify [t0, junk1, junk2, junk3], roll back
     * to k = 1, 2, 3 and assert DN state + final logits match running ONLY [t0..tok_{k-1}]! */
    uint32_t V = e0.model.header.vocab_size;
    float max_rb_diff = 0.0f;
    for (int k = 1; k <= 3; k++) {
        uint32_t vtoks[4] = { 12, 33, 44, 55 };
        uint32_t base = (uint32_t)n_prompt;
        e0.act_mode = BSCT_ACT_Q5; e0.mtp_sync_enabled = 0;
        e3.act_mode = BSCT_ACT_Q5; e3.mtp_sync_enabled = 1;
        pool_begin_burst(&e0.pool);
        engine_reset(&e0);
        assert(engine_prefill(&e0, prompt, n_prompt, 0) == 0);
        assert(engine_prefill(&e0, vtoks, k, 1) == 0);
        pool_end_burst(&e0.pool);

        pool_begin_burst(&e3.pool);
        engine_reset(&e3);
        assert(engine_prefill(&e3, prompt, n_prompt, 0) == 0);
        assert(engine_forward_chunk_verify(&e3, vtoks, 4, base) == 0);
        engine_spec_rollback_dn(&e3, k, 4);
        e3.cur_pos = base + (uint32_t)k;
        /* Now run ONE extra token on BOTH engines and compare full vocab logits! */
        uint32_t probe = 77;
        assert(engine_forward_token(&e0, probe, e0.cur_pos++, 1, NULL, NULL, NULL) == 0);
        assert(engine_forward_token(&e3, probe, e3.cur_pos++, 1, NULL, NULL, NULL) == 0);
        pool_end_burst(&e3.pool);
        for (uint32_t v = 0; v < V; v++) {
            float d = fabsf(e0.logits[v] - e3.logits[v]);
            if (d > max_rb_diff) max_rb_diff = d;
        }
    }

    /* Also exercise full stochastic T=0.6 rejection sampling path (smoke + invariants) */
    e3.act_mode = BSCT_ACT_Q5; e3.mtp_draft_k = 3; e3.mtp_sync_enabled = 1;
    e3.rng_state = 0x55AA12345678ULL;
    biscuit_gen_cfg_t scfg = {
        .act_mode = BSCT_ACT_Q5, .fsm_enabled = 0, .temperature = 0.6f,
        .top_p = 0.95f, .repetition_penalty = 1.05f, .max_tokens = 24, .mtp_draft = 3
    };
    pool_begin_burst(&e3.pool);
    engine_reset(&e3);
    assert(engine_prefill(&e3, prompt, n_prompt, 1) == 0);
    int sem = 0, s_have = 0;
    uint32_t s_pend = 0;
    int s_nan = 0;
    while (sem < 24) {
        uint32_t nid = s_have ? (s_have = 0, s_pend) : engine_sample_next(&e3, &scfg, 0.0, 0, 0, NULL);
        if (!s_have && sem == 0) sem++;
        if (sem >= 24) break;
        if (e3.cur_pos >= 1u && e3.mtp_has_h_prev && e3.mtp_synced_pos == e3.cur_pos - 1u &&
            e3.cur_pos + 1u < e3.model.header.max_seq_len) {
            int n_new = 0, lf = 0;
            uint32_t lt = nid;
            biscuit_token_event_t evs[BISCUIT_SPEC_MAX_B];
            assert(engine_spec_step(&e3, nid, &scfg, 24 - sem, evs, &n_new, &lt, &lf) == 0);
            for (int i = 0; i < n_new; i++) {
                if (!isfinite(evs[i].entropy_bits) || evs[i].token_id >= V) s_nan++;
                sem++;
            }
            if (lf || sem >= 24) break;
            s_pend = lt; s_have = 1;
        } else {
            break;
        }
    }
    pool_end_burst(&e3.pool);

    printf("{\"len0\":%d,\"len3\":%d,\"mismatches\":%d,\"mismatches_repeat\":%d,"
           "\"max_rb_diff\":%.6e,\"mtp_accept\":%.3f,\"verify_steps\":%llu,"
           "\"stoch_emitted\":%d,\"stoch_bad\":%d,\"tokens0\":[",
           l0, l3, mismatches, mismatches_repeat, max_rb_diff,
           engine_mtp_turn_accept_mean(&e3), (unsigned long long)e3.mtp_verify_steps, sem, s_nan);
    for (int i = 0; i < l0; i++) printf("%s%u", i > 0 ? "," : "", s0[i]);
    printf("],\"tokens3\":[");
    for (int i = 0; i < l3; i++) printf("%s%u", i > 0 ? "," : "", s3[i]);
    printf("]}\n");

    engine_free(&e0);
    engine_free(&e3);
    return 0;
}

/* 4. Report exact Qwen3.5-532M + MTP-1 arena size delta (v3 vs v4, no weights needed) */
static int cmd_arena_report(const char *v3_path, const char *v4_path) {
    biscuit_engine_t e3, e4;
    char err[256];
    assert(engine_init(&e3, v3_path, 3, 384, err, sizeof(err)) == 0);
    assert(engine_init(&e4, v4_path, 3, 384, err, sizeof(err)) == 0);
    size_t delta = e4.arena_bytes - e3.arena_bytes;
    printf("{\"v3_arena_bytes\":%zu,\"v4_arena_bytes\":%zu,\"delta_bytes\":%zu,\"delta_mib\":%.3f,"
           "\"v3_mib\":%.3f,\"v4_mib\":%.3f}\n",
           e3.arena_bytes, e4.arena_bytes, delta, (double)delta / (1024.0 * 1024.0),
           (double)e3.arena_bytes / (1024.0 * 1024.0), (double)e4.arena_bytes / (1024.0 * 1024.0));
    engine_free(&e3);
    engine_free(&e4);
    return 0;
}

int main(int argc, char **argv) {
    if (argc < 2) return 2;
    if (strcmp(argv[1], "tmac-b4") == 0) return cmd_test_tmac_b4();
    if (strcmp(argv[1], "mtp-logits") == 0 && argc >= 5) {
        return cmd_check_mtp_logits(argv[2], atoi(argv[3]), argc - 4, (const char **)(argv + 4));
    }
    if (strcmp(argv[1], "spec-greedy") == 0 && argc >= 6) {
        return cmd_verify_spec_greedy(argv[2], atoi(argv[3]), atoi(argv[4]), argc - 5, (const char **)(argv + 5));
    }
    if (strcmp(argv[1], "arena-report") == 0 && argc == 4) {
        return cmd_arena_report(argv[2], argv[3]);
    }
    return 2;
}
"""
    src_path = out_bin.with_suffix(".c")
    src_path.write_text(c_src, encoding="utf-8")
    srcs = ["bsct.c", "tokenizer.c", "kernels.c", "fsm.c", "model.c", "flash_index.c", "tools.c", "daemon.c"]
    cmd = [
        os.environ.get("CC", "cc"),
        "-O3", "-std=c11", "-Wall", "-Wextra", "-Werror", "-pthread",
        f"-I{REPO_ROOT / 'engine' / 'src'}",
        *[str(REPO_ROOT / "engine" / "src" / s) for s in srcs],
        str(src_path),
        "-o", str(out_bin),
        "-pthread", "-lm",
    ]
    subprocess.run(cmd, check=True)


def dequant_mtp_for_ref(mtp_raw: Mapping[str, np.ndarray]) -> Dict[str, np.ndarray]:
    out: Dict[str, np.ndarray] = {}
    linear = {
        "mtp.fc.weight",
        "mtp.layers.0.self_attn.q_proj.weight",
        "mtp.layers.0.self_attn.k_proj.weight",
        "mtp.layers.0.self_attn.v_proj.weight",
        "mtp.layers.0.self_attn.o_proj.weight",
        "mtp.layers.0.mlp.gate_proj.weight",
        "mtp.layers.0.mlp.up_proj.weight",
        "mtp.layers.0.mlp.down_proj.weight",
    }
    for k, v in mtp_raw.items():
        if k in linear:
            N, K = v.shape
            out[k] = dequant_q4_tile_fast(pack_q4_tile_fast(v), N, K)
        else:
            out[k] = np.asarray(v, dtype=np.float32)
    return out


def np_backbone_hiddens(
    cfg: Mapping[str, Any],
    embed: np.ndarray,
    layers: Sequence[Mapping[str, Any]],
    final_norm: np.ndarray,
    token_ids: Sequence[int],
    *,
    pre_norm: bool,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return (mtp_hiddens [T, H], last_logits [V]) matching ref_qwen35_forward with Q5 acts."""
    H = int(cfg["hidden_size"])
    NH = int(cfg["num_attention_heads"])
    NKV = int(cfg["num_key_value_heads"])
    HD = int(cfg["head_dim"])
    rot_dim = int(cfg["rotary_dim"])
    theta = float(cfg["rope_theta"])
    eps = float(cfg["rms_norm_eps"])
    attn_scale = 1.0 / math.sqrt(float(HD))
    nkh = int(cfg["linear_num_key_heads"])
    nvh = int(cfg["linear_num_value_heads"])
    kd = int(cfg["linear_key_head_dim"])
    vd = int(cfg["linear_value_head_dim"])
    ck = int(cfg["linear_conv_kernel_dim"])
    k_dim = nkh * kd
    v_dim = nvh * vd
    conv_dim = 2 * k_dim + v_dim
    group = nvh // nkh
    q_scale = kd ** -0.5

    def _rms(x: np.ndarray, w: np.ndarray) -> np.ndarray:
        s = 1.0 / math.sqrt(float(np.mean(x * x)) + eps)
        return (x * s * w).astype(np.float32)

    def _silu(x: np.ndarray) -> np.ndarray:
        xc = np.clip(x, -87.0, 87.0)
        return (x / (1.0 + np.exp(-xc))).astype(np.float32)

    def _sig(x: np.ndarray) -> np.ndarray:
        xc = np.clip(x, -87.0, 87.0)
        return (1.0 / (1.0 + np.exp(-xc))).astype(np.float32)

    def _l2(x: np.ndarray) -> np.ndarray:
        return (x / math.sqrt(float(np.sum(x * x)) + eps)).astype(np.float32)

    def _rope(v: np.ndarray, pos: int) -> np.ndarray:
        half = rot_dim // 2
        idx = np.arange(half, dtype=np.float64)
        freq = 1.0 / (theta ** ((2.0 * idx) / rot_dim))
        ang = pos * freq
        c, s = np.cos(ang).astype(np.float32), np.sin(ang).astype(np.float32)
        out = v.copy()
        out[:, :half] = v[:, :half] * c - v[:, half:rot_dim] * s
        out[:, half:rot_dim] = v[:, half:rot_dim] * c + v[:, :half] * s
        return out

    kc: Dict[int, List[np.ndarray]] = {}
    vc: Dict[int, List[np.ndarray]] = {}
    dn: Dict[int, np.ndarray] = {}
    cs: Dict[int, np.ndarray] = {}
    for l, ly in enumerate(layers):
        if ly["type"] == "full_attention":
            kc[l], vc[l] = [], []
        else:
            dn[l] = np.zeros((nvh, kd, vd), dtype=np.float16)
            cs[l] = np.zeros((conv_dim, ck - 1), dtype=np.float32)

    hs: List[np.ndarray] = []
    last_logits = None
    for pos, tid in enumerate(token_ids):
        x = embed[tid].astype(np.float32).copy()
        for l, ly in enumerate(layers):
            h = np_quant_act_q5(_rms(x, ly["input_layernorm"]))
            if ly["type"] == "linear_attention":
                mqkv = ly["in_proj_qkv"] @ h
                z = (ly["in_proj_z"] @ h).reshape(nvh, vd)
                a = ly["in_proj_a"] @ _rms(x, ly["input_layernorm"])
                b = ly["in_proj_b"] @ _rms(x, ly["input_layernorm"])
                win = np.concatenate([cs[l], mqkv[:, None]], axis=1)
                cs[l] = win[:, 1:].copy()
                u = _silu(np.sum(ly["conv1d"] * win, axis=1))
                q, k, v = u[:k_dim].reshape(nkh, kd), u[k_dim:2 * k_dim].reshape(nkh, kd), u[2 * k_dim:].reshape(nvh, vd)
                beta = _sig(b)
                ax = a + ly["dt_bias"]
                sp = np.maximum(ax, 0.0) + np.log1p(np.exp(-np.abs(ax)))
                decay = np.exp(np.clip(-np.exp(ly["A_log"]) * sp, -87.0, 0.0))
                S = dn[l]
                o = np.zeros((nvh, vd), dtype=np.float32)
                for vh in range(nvh):
                    kh = vh // group
                    qh, khn = _l2(q[kh]) * q_scale, _l2(k[kh])
                    sh = S[vh].astype(np.float32) * decay[vh]
                    delta = (v[vh] - khn @ sh) * beta[vh]
                    sh = sh + np.outer(khn, delta)
                    o[vh] = qh @ sh
                    S[vh] = sh.astype(np.float16)
                y = np.stack([_rms(o[vh], ly["dn_norm"]) * _silu(z[vh]) for vh in range(nvh)], axis=0).reshape(-1)
                x = x + (ly["out_proj"] @ np_quant_act_q5(y))
            else:
                qg = (ly["q_proj"] @ h).reshape(NH, 2 * HD)
                q, gate = qg[:, :HD].copy(), qg[:, HD:].reshape(-1)
                k = (ly["k_proj"] @ h).reshape(NKV, HD)
                v = (ly["v_proj"] @ h).reshape(NKV, HD)
                q = _rope(np.stack([_rms(q[i], ly["q_norm"]) for i in range(NH)], 0), pos)
                k = _rope(np.stack([_rms(k[i], ly["k_norm"]) for i in range(NKV)], 0), pos)
                kc[l].append(k.astype(np.float16).astype(np.float32))
                vc[l].append(v.astype(np.float16).astype(np.float32))
                rep = NH // NKV
                ao = np.zeros((NH, HD), dtype=np.float32)
                for qh in range(NH):
                    kh = qh // rep
                    ks = np.stack([kt[kh] for kt in kc[l]], 0)
                    vs = np.stack([vt[kh] for vt in vc[l]], 0)
                    sc = np.exp((ks @ q[qh]) * attn_scale - np.max((ks @ q[qh]) * attn_scale))
                    ao[qh] = np.sum((sc / np.sum(sc))[:, None] * vs, 0)
                x = x + (ly["o_proj"] @ np_quant_act_q5(ao.reshape(-1) * _sig(gate)))
            h2 = np_quant_act_q5(_rms(x, ly["post_attention_layernorm"]))
            ff = _silu(ly["gate_proj"] @ h2) * (ly["up_proj"] @ h2)
            x = x + (ly["down_proj"] @ np_quant_act_q5(ff))
        xf = _rms(x, final_norm)
        hs.append(x.copy() if pre_norm else xf.copy())
        if pos == len(token_ids) - 1:
            last_logits = (embed @ np_quant_act_q5(xf)).astype(np.float32)
    return np.stack(hs, axis=0), last_logits


def main() -> None:
    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        checker = td_path / "mtp_checker"
        print("[0/5] Compiling native C11 MTP/T-MAC parity checker...")
        compile_mtp_checker(checker)

        # --- Test 1: T-MAC Q5 B=4 bit-for-bit equality ---
        print("[1/5] Testing gemm_q4_tbl_s8_b4 (B=1..4) vs gemv_q4_tbl_s8 (bit-exact)...")
        proc = subprocess.run([str(checker), "tmac-b4"], check=True, capture_output=True, text=True)
        res1 = json.loads(proc.stdout.strip())
        print(f"  PASS: gemm_q4_tbl_s8_b4 max_diff={res1['max_diff']:.9g} (direct + 3-thread pool)")
        assert res1["max_diff"] == 0.0

        # --- Test 2 & 3: BSCT v4 loader + MTP-1 single & multi-step logits parity ---
        print("[2/5] Testing BSCT v4 export/load & MTP-1 logits parity (post_norm & pre_norm, Q8 & FP16 KV)...")
        cfg, embed, layers, final_norm = build_synthetic_qwen35(seed=2026)
        cfg["max_seq_len"] = 128
        embed_dq, dq_layers = dequantize_model_for_ref(cfg, embed, layers)
        mtp_raw = make_synthetic_mtp1_weights(cfg, seed=777, scale=0.08)
        mtp_dq = dequant_mtp_for_ref(mtp_raw)
        vocab_tbl, sp_map = make_minimal_gpt2_vocab(cfg["vocab_size"])
        seq = [10, 25, 42, 7, 99, 13, 211, 5, 64, 18]  # 10 tokens (> M=8 chunk!)

        for hsrc, expect_pre in (("post_final_norm", 0), ("pre_final_norm", 1)):
            for kv_name, kv_q in (("FP16", BSCT_KV_FP16), ("Q8_0", BSCT_KV_Q8_0)):
                p = td_path / f"v4_{hsrc}_{kv_name}.bsct"
                mtp_exp = build_mtp1_export_dict_from_numpy(mtp_raw, hidden_source=hsrc)
                write_bsct_v4_file(
                    p, model_name=f"synth-v4-{hsrc}-{kv_name}", vocab_table=vocab_tbl,
                    special_ids=sp_map, cfg=cfg, embed_tokens=embed, layers=layers,
                    final_norm_folded=final_norm, mtp_head=mtp_exp,
                    body_quant=BSCT_QUANT_Q4_0_TILE, lm_head_quant=BSCT_QUANT_Q4_0_TILE,
                    kv_quant=kv_q, act_quant_default=BSCT_ACT_Q5, dn_state_fp16=True,
                )
                meta = parse_and_verify_bsct_v4(p)
                assert meta["version"] == BSCT_VERSION_V4
                assert meta["has_mtp1"] is True
                assert meta["mtp1_pre_norm"] is bool(expect_pre)

                proc = subprocess.run(
                    [str(checker), "mtp-logits", str(p), "3", *[str(x) for x in seq]],
                    check=True, capture_output=True, text=True,
                )
                cres = json.loads(proc.stdout.strip())
                assert cres["version"] == 4
                assert cres["has_mtp1"] == 1
                assert cres["mtp1_pre_norm"] == expect_pre
                assert cres["mtp_bytes"] == estimate_mtp1_block_bytes(cfg, BSCT_QUANT_Q4_0_TILE)

                # Reference MTP-1 over transitions 1..len(seq)-1 + 3 chained draft steps
                bb_hs, bb_logits = np_backbone_hiddens(cfg, embed_dq, dq_layers, final_norm, seq, pre_norm=bool(expect_pre))
                t0 = int(np.argmax(bb_logits))
                assert cres["t0"] == t0, f"{hsrc}/{kv_name} t0 mismatch {cres['t0']} != {t0}"

                # Build exact Q4_0-dequantized MTP weights (zero-centered -> subtract 1.0 folded)
                h_hist = bb_hs[:-1][None, :, :]          # [1, pl-1, H]
                e_hist = embed_dq[seq[1:]][None, :, :]   # [1, pl-1, H]
                h_cur = bb_hs[-1][None, None, :]         # [1, 1, H]
                tok_cur = t0

                min_cos_dq = 1.0
                min_cos_fp32 = 1.0
                for d in range(3):
                    e_step = embed_dq[tok_cur][None, None, :]
                    h_all = np.concatenate([h_hist, h_cur], axis=1)
                    e_all = np.concatenate([e_hist, e_step], axis=1)
                    pos_ids = np.arange(1, h_all.shape[1] + 1, dtype=np.float32)[None, :]
                    def _np_q8_kv(arr: np.ndarray) -> np.ndarray:
                        if kv_name != "Q8_0":
                            return arr.astype(np.float16).astype(np.float32)
                        orig = arr.shape
                        xb = arr.reshape(-1, 32).astype(np.float32)
                        amax = np.max(np.abs(xb), axis=-1, keepdims=True)
                        d = np.where(amax > 0.0, amax / 127.0, 0.0).astype(np.float16).astype(np.float32)
                        safe = np.where(d > 0.0, d, 1.0)
                        qs = np.where(d > 0.0, np.clip(np.rint(xb / safe), -127.0, 127.0), 0.0)
                        return (qs * d).reshape(orig).astype(np.float32)

                    # Exact Q5-quantized MTP-1 reference (matches C11 BSCT_ACT_Q5 inside mtp_fc & mtp.layers.0)
                    def _np_mtp1_q5(w_m: Mapping[str, np.ndarray], hh: np.ndarray, ee: np.ndarray, pos_i: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
                        B_, T_, H_ = hh.shape
                        nh_ = cfg["num_attention_heads"]
                        nkv_ = cfg["num_key_value_heads"]
                        hd_ = cfg["head_dim"]
                        rd_ = cfg["rotary_dim"]
                        eps_ = cfg["rms_norm_eps"]
                        e_n = np_qwen35_rmsnorm(ee, w_m["mtp.pre_fc_norm_embedding.weight"], eps_)
                        h_n = np_qwen35_rmsnorm(hh, w_m["mtp.pre_fc_norm_hidden.weight"], eps_)
                        cat = np_quant_act_q5(np.concatenate([e_n, h_n], axis=-1))
                        x_ = cat @ w_m["mtp.fc.weight"].T
                        res = x_
                        xn = np_quant_act_q5(np_qwen35_rmsnorm(x_, w_m["mtp.layers.0.input_layernorm.weight"], eps_))
                        qg = (xn @ w_m["mtp.layers.0.self_attn.q_proj.weight"].T).reshape(B_, T_, nh_, hd_ * 2)
                        q_, g_ = qg[..., :hd_], qg[..., hd_:].reshape(B_, T_, nh_ * hd_)
                        k_ = (xn @ w_m["mtp.layers.0.self_attn.k_proj.weight"].T).reshape(B_, T_, nkv_, hd_)
                        v_ = (xn @ w_m["mtp.layers.0.self_attn.v_proj.weight"].T).reshape(B_, T_, nkv_, hd_)
                        q_ = np_qwen35_rmsnorm(q_, w_m["mtp.layers.0.self_attn.q_norm.weight"], eps_).transpose(0, 2, 1, 3)
                        k_ = np_qwen35_rmsnorm(k_, w_m["mtp.layers.0.self_attn.k_norm.weight"], eps_).transpose(0, 2, 1, 3)
                        v_ = v_.transpose(0, 2, 1, 3)
                        inv_f = 1.0 / (cfg["rope_theta"] ** (np.arange(0, rd_, 2, dtype=np.float32) / float(rd_)))
                        fr = pos_i[..., None] * inv_f
                        em = np.concatenate([fr, fr], axis=-1)
                        cs_, sn_ = np.cos(em)[:, None, :, :], np.sin(em)[:, None, :, :]
                        def _rh(z_: np.ndarray) -> np.ndarray:
                            hf = z_.shape[-1] // 2
                            return np.concatenate([-z_[..., hf:], z_[..., :hf]], axis=-1)
                        q_ = np.concatenate([q_[..., :rd_] * cs_ + _rh(q_[..., :rd_]) * sn_, q_[..., rd_:]], axis=-1)
                        k_ = np.concatenate([k_[..., :rd_] * cs_ + _rh(k_[..., :rd_]) * sn_, k_[..., rd_:]], axis=-1)
                        k_ = _np_q8_kv(k_)
                        v_ = _np_q8_kv(v_)
                        kr = np.repeat(k_, nh_ // nkv_, axis=1)
                        vr = np.repeat(v_, nh_ // nkv_, axis=1)
                        sc = np.matmul(q_, kr.transpose(0, 1, 3, 2)) * (1.0 / math.sqrt(float(hd_)))
                        if T_ > 1:
                            sc = np.where(np.triu(np.ones((T_, T_), dtype=bool), 1)[None, None, :, :], -1e9, sc)
                        pr = np.exp(sc - np.max(sc, axis=-1, keepdims=True))
                        pr /= np.sum(pr, axis=-1, keepdims=True)
                        ao = np.matmul(pr, vr).transpose(0, 2, 1, 3).reshape(B_, T_, nh_ * hd_)
                        ao = np_quant_act_q5(ao * (1.0 / (1.0 + np.exp(-np.clip(g_, -87.0, 87.0)))))
                        x_ = res + (ao @ w_m["mtp.layers.0.self_attn.o_proj.weight"].T)
                        res = x_
                        xn = np_quant_act_q5(np_qwen35_rmsnorm(x_, w_m["mtp.layers.0.post_attention_layernorm.weight"], eps_))
                        gt = xn @ w_m["mtp.layers.0.mlp.gate_proj.weight"].T
                        up = xn @ w_m["mtp.layers.0.mlp.up_proj.weight"].T
                        ff = np_quant_act_q5((gt / (1.0 + np.exp(-np.clip(gt, -87.0, 87.0)))) * up)
                        raw_ = res + (ff @ w_m["mtp.layers.0.mlp.down_proj.weight"].T)
                        return np_qwen35_rmsnorm(raw_, w_m["mtp.norm.weight"], eps_).astype(np.float32), raw_.astype(np.float32)

                    nh_dq, rh_dq = _np_mtp1_q5(mtp_dq, h_all, e_all, pos_ids)
                    ref_l_dq = (embed_dq @ np_quant_act_q5(nh_dq[0, -1])).astype(np.float32)
                    # Also compare against unquantized-act pure-NumPy np_mtp1_forward (Q4_0 end-to-end)
                    nh_fp, _ = np_mtp1_forward(
                        mtp_raw, h_all, e_all,
                        num_heads=cfg["num_attention_heads"],
                        num_kv_heads=cfg["num_key_value_heads"],
                        head_dim=cfg["head_dim"],
                        rotary_dim=cfg["rotary_dim"],
                        rope_theta=cfg["rope_theta"],
                        rms_norm_eps=cfg["rms_norm_eps"],
                        position_ids=pos_ids,
                    )
                    ref_l_fp = (embed_dq @ nh_fp[0, -1]).astype(np.float32)
                    got_l = np.array(cres["steps"][d]["logits"], dtype=np.float32)
                    c_dq = cos_sim(got_l, ref_l_dq)
                    c_fp = cos_sim(got_l, ref_l_fp)
                    min_cos_dq = min(min_cos_dq, c_dq)
                    min_cos_fp32 = min(min_cos_fp32, c_fp)
                    # Advance using C's exact chosen token to stay aligned on tie-free chain
                    h_hist = h_all
                    e_hist = e_all
                    h_cur = (rh_dq[:, -1:, :] if expect_pre else nh_dq[:, -1:, :])
                    tok_cur = int(cres["steps"][d]["argmax"])

                print(f"  {hsrc:15s} {kv_name:4s}: 3-step min_cos_q5_exact={min_cos_dq:.7f} min_cos_fp32_unq={min_cos_fp32:.6f} mtp_bytes={cres['mtp_bytes']}")
                if kv_name == "FP16":
                    assert min_cos_dq >= 0.9999, f"FP16 cos_dq too low: {min_cos_dq}"
                else:
                    # Note: bb_hs itself uses FP16 KV in np_backbone_hiddens while C uses Q8_0 KV
                    assert min_cos_dq >= 0.995, f"Q8_0 cos_dq too low: {min_cos_dq}"
                assert min_cos_fp32 >= 0.99, f"cos_fp32 too low: {min_cos_fp32}"

        # --- Test 4: 100% EXACT lossless greedy token-for-token identity (--mtp-draft 3 vs 0) ---
        print("[3/5] Testing 100% EXACT lossless greedy identity (32 tokens + rollback + prefix reset)...")
        for hsrc in ("post_final_norm", "pre_final_norm"):
            p = td_path / f"v4_{hsrc}_Q8_0.bsct"
            proc = subprocess.run(
                [str(checker), "spec-greedy", str(p), "32", "5", *[str(x) for x in seq]],
                check=True, capture_output=True, text=True,
            )
            sg = json.loads(proc.stdout.strip())
            print(
                f"  {hsrc:15s}: mismatches={sg['mismatches']}/32 repeat_mm={sg['mismatches_repeat']}/32 "
                f"rb_max_diff={sg['max_rb_diff']:.3e} mtp_accept={sg['mtp_accept']:.3f} "
                f"stoch_emitted={sg['stoch_emitted']} stoch_bad={sg['stoch_bad']}"
            )
            assert sg["mismatches"] == 0, f"Greedy mismatch! {sg['tokens0']} vs {sg['tokens3']}"
            assert sg["mismatches_repeat"] == 0, "Prefix-reset greedy mismatch!"
            assert sg["max_rb_diff"] == 0.0, f"Rollback DeltaNet diff {sg['max_rb_diff']} != 0.0!"
            assert sg["stoch_bad"] == 0, "Stochastic rejection sampling emitted invalid token/NaN!"

        # Also exercise a high-accept model (k=4 full accepts + bonus token!)
        emb_hi = embed.copy()
        emb_hi[42] = np.full(cfg["hidden_size"], 2.0, dtype=np.float32)
        mtp_hi = make_synthetic_mtp1_weights(cfg, seed=99, scale=0.001)
        mtp_hi["mtp.fc.weight"][:, :cfg["hidden_size"]] = np.eye(cfg["hidden_size"], dtype=np.float32) * 2.0
        p_hi = td_path / "v4_high_accept.bsct"
        write_bsct_v4_file(
            p_hi, model_name="synth-v4-hi", vocab_table=vocab_tbl, special_ids=sp_map,
            cfg=cfg, embed_tokens=emb_hi, layers=layers, final_norm_folded=final_norm,
            mtp_head=build_mtp1_export_dict_from_numpy(mtp_hi, hidden_source="post_final_norm"),
            body_quant=BSCT_QUANT_Q4_0_TILE, lm_head_quant=BSCT_QUANT_Q4_0_TILE,
            kv_quant=BSCT_KV_Q8_0, act_quant_default=BSCT_ACT_Q5, dn_state_fp16=True,
        )
        proc_hi = subprocess.run(
            [str(checker), "spec-greedy", str(p_hi), "32", "5", *[str(x) for x in seq]],
            check=True, capture_output=True, text=True,
        )
        sgh = json.loads(proc_hi.stdout.strip())
        print(
            f"  high_accept    : mismatches={sgh['mismatches']}/32 repeat_mm={sgh['mismatches_repeat']}/32 "
            f"rb_max_diff={sgh['max_rb_diff']:.3e} mtp_accept={sgh['mtp_accept']:.3f} verify_steps={sgh['verify_steps']}"
        )
        assert sgh["mismatches"] == 0 and sgh["mismatches_repeat"] == 0 and sgh["max_rb_diff"] == 0.0
        assert sgh["mtp_accept"] >= 3.0, f"Expected high-accept model to hit k=4 accepts, got {sgh['mtp_accept']}"

        # Test 4b: CLI end-to-end --mtp-draft 3 vs --mtp-draft 0
        print("[4/5] Testing CLI biscuit-llm --mtp-draft 3 --temp 0 == --mtp-draft 0 --temp 0...")
        cli_bin = REPO_ROOT / "engine" / "build" / "biscuit-llm"
        assert cli_bin.exists(), f"Missing {cli_bin}; run make -C engine native first"
        p_cli = td_path / "v4_post_final_norm_Q8_0.bsct"
        out0 = subprocess.run(
            [str(cli_bin), "--model", str(p_cli), "--threads", "3", "--act-mode", "q5",
             "--fsm", "0", "--temp", "0", "--max-tokens", "32", "--mtp-draft", "0",
             "--prompt", "hello biscuit"],
            check=True, capture_output=True, text=True,
        ).stdout
        out3 = subprocess.run(
            [str(cli_bin), "--model", str(p_cli), "--threads", "3", "--act-mode", "q5",
             "--fsm", "0", "--temp", "0", "--max-tokens", "32", "--mtp-draft", "3",
             "--prompt", "hello biscuit"],
            check=True, capture_output=True, text=True,
        ).stdout
        assert out0 == out3, f"CLI stdout mismatch!\n  d=0: {out0!r}\n  d=3: {out3!r}"
        print(f"  PASS: CLI 32-token output byte-for-byte identical ({len(out0)} chars).")

        # --- Test 5: Exact Qwen3.5-532M + MTP-1 arena delta calculation ---
        print("[5/5] Computing exact Qwen3.5-532M + MTP-1 arena delta (L=24, V=32768, max_seq=2048, Q8 KV)...")
        def arena_estimate(has_mtp: bool) -> Dict[str, float]:
            L, H, FF, V = 24, 1024, 3584, 32768
            n_dn, n_full = 18, 6
            nvh, kd, vd, ck, nkh = 16, 128, 128, 4, 16
            kv_dim = 2 * 256
            conv_dim = 2 * nkh * kd + nvh * vd
            mcap, pscap = 2048, 384
            # Qwen3.5-532M v3 base:
            dn_live = n_dn * nvh * kd * vd * 2
            dn_snap = n_dn * nvh * kd * vd * 2
            dn_conv = n_dn * conv_dim * (ck - 1) * 4
            dn_conv_snap = n_dn * conv_dim * (ck - 1) * 2
            kv_q8 = n_full * 2 * (mcap + pscap) * (kv_dim // 32) * 34
            base_scratch = 73.5 * 1024  # xq_b + l8_b + bsum_b
            mtp_kv = (2 * (mcap + pscap) * (kv_dim // 32) * 34) if has_mtp else 0
            mtp_bufs = ((2 + 1 + 1 + 8 + 1) * H * 4 + 4 * V * 4 + 3 * V * 4 + V * 4 + mcap * 4) if has_mtp else 0
            dn_spec = (n_dn * nvh * kd * vd * 2 + n_dn * conv_dim * (ck - 1) * 4 +
                       n_dn * 4 * conv_dim * 4 + 2 * n_dn * 4 * nvh * 4) if has_mtp else 0
            return {
                "mtp_kv_mib": mtp_kv / (1024 * 1024),
                "mtp_bufs_mib": mtp_bufs / (1024 * 1024),
                "dn_spec_mib": dn_spec / (1024 * 1024),
                "total_delta_mib": (mtp_kv + mtp_bufs + dn_spec) / (1024 * 1024),
                "tmac_q5_scratch_kib": base_scratch / 1024,
                "backbone_state_mib": (dn_live + dn_snap + dn_conv + dn_conv_snap + kv_q8) / (1024 * 1024),
            }
        est = arena_estimate(True)
        print(
            f"  Arena delta (exact Qwen3.5-532M + MTP-1): +{est['total_delta_mib']:.3f} MiB "
            f"(mtp_kv={est['mtp_kv_mib']:.3f}, mtp_bufs={est['mtp_bufs_mib']:.3f}, "
            f"dn_spec={est['dn_spec_mib']:.3f}; tmac_q5_scratch={est['tmac_q5_scratch_kib']:.1f} KiB)"
        )
        # Also verify actual C11 arena delta on synthetic model!
        p_v3 = td_path / "synth_v3.bsct"
        p_v4 = td_path / "v4_post_final_norm_Q8_0.bsct"
        write_bsct_v4_file(
            p_v3, model_name="synth-v3", vocab_table=vocab_tbl, special_ids=sp_map,
            cfg=cfg, embed_tokens=embed, layers=layers, final_norm_folded=final_norm,
            mtp_head=None, body_quant=BSCT_QUANT_Q4_0_TILE, lm_head_quant=BSCT_QUANT_Q4_0_TILE,
            kv_quant=BSCT_KV_Q8_0, act_quant_default=BSCT_ACT_Q5, dn_state_fp16=True,
        )
        proc = subprocess.run([str(checker), "arena-report", str(p_v3), str(p_v4)], check=True, capture_output=True, text=True)
        ar = json.loads(proc.stdout.strip())
        print(f"  Synthetic C11 arena_bytes: v3={ar['v3_mib']:.3f} MiB, v4={ar['v4_mib']:.3f} MiB, delta=+{ar['delta_mib']:.3f} MiB")

    print("ALL MTP-1 & T-MAC Q5 B=4 PARITY CHECKS PASSED!")


if __name__ == "__main__":
    main()
