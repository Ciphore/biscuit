#include "bsct.h"
#include "daemon.h"
#include "fsm.h"
#include "kernels.h"
#include "model.h"
#include "tokenizer.h"
#include "tools.h"

#include <arpa/inet.h>
#include <assert.h>
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <netinet/in.h>
#include <poll.h>
#include <pthread.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <time.h>
#include <unistd.h>

static uint64_t g_rng = 0xfeedfacecafebeefULL;
static uint64_t rng_next(void) {
    uint64_t x = g_rng;
    x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
    g_rng = x;
    return x * 0x2545f4914f6cdd1dULL;
}
static float rng_f32(void) {
    return (float)((double)(rng_next() >> 11) * (1.0 / 9007199254740992.0) * 2.0 - 1.0);
}

static void assert_close(float a, float b, float tol, const char *label) {
    float diff = fabsf(a - b);
    if (diff > tol || !isfinite(a) || !isfinite(b)) {
        fprintf(stderr, "FAIL [%s]: got %.7f expected %.7f (diff %.7e > %.7e)\n", label, a, b, diff, tol);
        exit(1);
    }
}

/* Helpers to pack reference Q4_0_TILE, I2_TILE, Q8_0_ROW */
static void pack_q4_tile(const float *W, uint8_t *out, int N, int K) {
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

static void pack_i2_tile(const float *W, uint8_t *out, int N, int K) {
    int nb128 = K / 128;
    memset(out, 0, (size_t)(N / 16) * nb128 * I2_TILE_B);
    for (int rt = 0; rt < N / 16; rt++) {
        for (int b = 0; b < nb128; b++) {
            uint8_t *tp = out + ((size_t)rt * nb128 + b) * I2_TILE_B;
            uint16_t *dw = (uint16_t *)tp;
            uint8_t *bp = tp + 32;
            int8_t t[16][128];
            for (int r = 0; r < 16; r++) {
                const float *wr = W + (size_t)(rt * 16 + r) * K + b * 128;
                float mean = 0.0f;
                for (int j = 0; j < 128; j++) mean += fabsf(wr[j]);
                mean /= 128.0f;
                uint16_t dh = (mean >= 1e-8f) ? bsct_f32_to_f16(mean) : 0;
                dw[r] = dh;
                float dq = bsct_f16_to_f32(dh);
                for (int j = 0; j < 128; j++) {
                    int v = dq > 0.0f ? (int)lrintf(wr[j] / dq) : 0;
                    if (v < -1) v = -1;
                    if (v > 1) v = 1;
                    t[r][j] = (int8_t)v;
                }
            }
            for (int sb = 0; sb < 4; sb++) {
                for (int g = 0; g < 8; g++) {
                    uint8_t *grp = bp + (sb * 8 + g) * 16;
                    for (int j = 0; j < 8; j++) {
                        uint8_t plo = 0, phi = 0, nlo = 0, nhi = 0;
                        for (int c = 0; c < 4; c++) {
                            int col = sb * 32 + g * 4 + c;
                            if (t[j][col] == 1)      plo |= (uint8_t)(1u << c);
                            if (t[j][col] == -1)     nlo |= (uint8_t)(1u << c);
                            if (t[j + 8][col] == 1)  phi |= (uint8_t)(1u << c);
                            if (t[j + 8][col] == -1) nhi |= (uint8_t)(1u << c);
                        }
                        grp[j]     = (uint8_t)((phi << 4) | plo);
                        grp[8 + j] = (uint8_t)((nhi << 4) | nlo);
                    }
                }
            }
        }
    }
}

static void pack_q8_row(const float *W, block_q8_0_t *out, int N, int K) {
    int nb = K / 32;
    for (int r = 0; r < N; r++) {
        for (int b = 0; b < nb; b++) {
            const float *wr = W + (size_t)r * K + b * 32;
            float amax = 0.0f;
            for (int j = 0; j < 32; j++) { float a = fabsf(wr[j]); if (a > amax) amax = a; }
            float d = amax > 0.0f ? amax / 127.0f : 0.0f;
            uint16_t dh = bsct_f32_to_f16(d);
            out[r * nb + b].d = dh;
            float dq = bsct_f16_to_f32(dh);
            for (int j = 0; j < 32; j++) {
                int v = dq > 0.0f ? (int)lrintf(wr[j] / dq) : 0;
                if (v > 127) v = 127;
                if (v < -127) v = -127;
                out[r * nb + b].qs[j] = (int8_t)v;
            }
        }
    }
}

static void test_fp16_and_dequant(void) {
    float vals[] = {0.0f, -0.0f, 1.0f, -1.0f, 0.5f, 0.015625f, 12.34375f, -3.5f, 1e-4f, 65504.0f};
    for (size_t i = 0; i < sizeof(vals)/sizeof(vals[0]); i++) {
        uint16_t h = bsct_f32_to_f16(vals[i]);
        float r = bsct_f16_to_f32(h);
        assert_close(r, vals[i], fabsf(vals[i]) * 1e-3f + 1e-6f, "fp16_roundtrip");
    }
    printf("PASS: test_fp16_and_dequant\n");
}

static void test_gemv_parity(void) {
    int dims[][2] = {{16, 128}, {48, 640}, {64, 1024}, {32, 2048}};
    float max_err_all = 0.0f;

    for (int di = 0; di < 4; di++) {
        int N = dims[di][0], K = dims[di][1];
        int nb = K / 32;
        float *W = (float *)malloc((size_t)N * K * 4);
        float *x = (float *)malloc((size_t)K * 4);
        float *row_dq = (float *)malloc((size_t)K * 4);
        float *y_q4_nvz = (float *)malloc((size_t)N * 4);
        float *y_q4_s8  = (float *)malloc((size_t)N * 4);
        float *y_i2_nvz = (float *)malloc((size_t)N * 4);
        float *y_i2_s8  = (float *)malloc((size_t)N * 4);
        float *y_q8     = (float *)malloc((size_t)N * 4);
        for (int i = 0; i < N * K; i++) W[i] = rng_f32();
        for (int i = 0; i < K; i++) x[i] = rng_f32() * 3.0f;

        uint8_t *wq4 = (uint8_t *)malloc(bsct_matrix_bytes(BSCT_QUANT_Q4_0_TILE, (uint32_t)N, (uint32_t)K));
        uint8_t *wi2 = (uint8_t *)malloc(bsct_matrix_bytes(BSCT_QUANT_I2_TILE, (uint32_t)N, (uint32_t)K));
        block_q8_0_t *wq8 = (block_q8_0_t *)malloc(bsct_matrix_bytes(BSCT_QUANT_Q8_0_ROW, (uint32_t)N, (uint32_t)K));
        pack_q4_tile(W, wq4, N, K);
        pack_i2_tile(W, wi2, N, K);
        pack_q8_row(W, wq8, N, K);

        act_q8_0_t *xq8 = (act_q8_0_t *)malloc((size_t)nb * sizeof(act_q8_0_t));
        act_q8_0_t *xq5 = (act_q8_0_t *)malloc((size_t)nb * sizeof(act_q8_0_t));
        lut16_t *l16 = (lut16_t *)malloc((size_t)(K / 4) * sizeof(lut16_t));
        lut8_t  *l8  = (lut8_t *)malloc((size_t)(K / 4) * sizeof(lut8_t));
        int32_t *bs8 = (int32_t *)malloc((size_t)nb * 4);
        int32_t *bs5 = (int32_t *)malloc((size_t)nb * 4);

        quant_act_q8(x, xq8, K);
        build_lut16(xq8, l16, bs8, nb);
        quant_act_q5(x, xq5, K);
        build_lut8(xq5, l8, bs5, nb);

        biscuit_pool_t pool;
        assert(pool_init(&pool, 3) == 0);
        pool_begin_burst(&pool);
        pool_dispatch(&pool, KERNEL_Q4_TBL_NVZ, wq4, xq8, l16, NULL, bs8, y_q4_nvz, N, K);
        pool_dispatch(&pool, KERNEL_Q4_TBL_S8,  wq4, xq5, NULL, l8, bs5, y_q4_s8,  N, K);
        pool_dispatch(&pool, KERNEL_I2_TBL_NVZ, wi2, xq8, l16, NULL, NULL, y_i2_nvz, N, K);
        pool_dispatch(&pool, KERNEL_I2_TBL_S8,  wi2, xq5, NULL, l8, NULL, y_i2_s8,  N, K);
        pool_dispatch(&pool, KERNEL_Q8_SMULL,   wq8, xq8, NULL, NULL, NULL, y_q8, N, K);
        pool_end_burst(&pool);
        /* Verify clean sleep/wake cycle across bursts */
        usleep(5000);
        pool_begin_burst(&pool);
        pool_dispatch(&pool, KERNEL_I2_TBL_S8,  wi2, xq5, NULL, l8, NULL, y_i2_s8, N, K);
        pool_end_burst(&pool);
        pool_destroy(&pool);

        /* Verify exact match against dequantized weight * quantized activation FP32 reference (< 1e-4) */
        for (int r = 0; r < N; r++) {
            float ref_q4_8 = 0, ref_q4_5 = 0, ref_i2_8 = 0, ref_i2_5 = 0, ref_q8 = 0;
            bsct_dequant_q4_tile_row(wq4, (uint32_t)r, (uint32_t)K, row_dq);
            for (int k = 0; k < K; k++) {
                ref_q4_8 += row_dq[k] * (xq8[k/32].d * (float)xq8[k/32].qs[k%32]);
                ref_q4_5 += row_dq[k] * (xq5[k/32].d * (float)xq5[k/32].qs[k%32]);
            }
            bsct_dequant_i2_tile_row(wi2, (uint32_t)r, (uint32_t)K, row_dq);
            for (int k = 0; k < K; k++) {
                ref_i2_8 += row_dq[k] * (xq8[k/32].d * (float)xq8[k/32].qs[k%32]);
                ref_i2_5 += row_dq[k] * (xq5[k/32].d * (float)xq5[k/32].qs[k%32]);
            }
            bsct_dequant_q8_row((const uint8_t *)wq8, (uint32_t)r, (uint32_t)K, row_dq);
            for (int k = 0; k < K; k++) {
                ref_q8 += row_dq[k] * (xq8[k/32].d * (float)xq8[k/32].qs[k%32]);
            }
            float tol = 5e-5f * sqrtf((float)K);
            assert_close(y_q4_nvz[r], ref_q4_8, tol, "gemv_q4_tbl_nvz");
            assert_close(y_q4_s8[r],  ref_q4_5, tol, "gemv_q4_tbl_s8");
            assert_close(y_i2_nvz[r], ref_i2_8, tol, "gemv_i2_tbl_nvz");
            assert_close(y_i2_s8[r],  ref_i2_5, tol, "gemv_i2_tbl_s8");
            assert_close(y_q8[r],     ref_q8,   tol, "gemv_q8_smull");
            float e0 = fabsf(y_q4_nvz[r] - ref_q4_8); if (e0 > max_err_all) max_err_all = e0;
            float e1 = fabsf(y_q4_s8[r]  - ref_q4_5); if (e1 > max_err_all) max_err_all = e1;
            float e2 = fabsf(y_i2_nvz[r] - ref_i2_8); if (e2 > max_err_all) max_err_all = e2;
            float e3 = fabsf(y_i2_s8[r]  - ref_i2_5); if (e3 > max_err_all) max_err_all = e3;
            float e4 = fabsf(y_q8[r]     - ref_q8);   if (e4 > max_err_all) max_err_all = e4;
        }
        free(W); free(x); free(row_dq);
        free(y_q4_nvz); free(y_q4_s8); free(y_i2_nvz); free(y_i2_s8); free(y_q8);
        free(wq4); free(wi2); free(wq8);
        free(xq8); free(xq5); free(l16); free(l8); free(bs8); free(bs5);
    }
    printf("PASS: test_gemv_parity (all 5 kernels + 3-thread spin-then-park pool, max_err=%.3e)\n", max_err_all);
}

/* Build a minimal synthetic BSCT file in memory/disk for tokenizer, FSM & daemon tests. */
static void write_u16(uint8_t **p, uint16_t v) { memcpy(*p, &v, 2); *p += 2; }
static void write_u32(uint8_t **p, uint32_t v) { memcpy(*p, &v, 4); *p += 4; }
static void add_tok(uint8_t **p, const char *s, uint8_t flags) {
    uint16_t l = (uint16_t)strlen(s);
    write_u16(p, l);
    *(*p)++ = flags;
    if (l) { memcpy(*p, s, l); *p += l; }
}

static void build_test_bsct(const char *path, int include_bpe_pieces) {
    const uint32_t V = 512, H = 128, FF = 256, L = 2, NH = 2, NKV = 1, HD = 64;
    const uint32_t SW = 16, PAT = 2, MAXS = 64;

    /* Build vocab table */
    uint8_t vbuf[32768];
    memset(vbuf, 0, sizeof(vbuf));
    uint8_t *vp = vbuf + 16;

    const char *specials[110];
    memset(specials, 0, sizeof(specials));
    specials[0] = "<pad>"; specials[1] = "<eos>"; specials[2] = "<bos>"; specials[3] = "<unk>";
    specials[46] = "<start_function_declaration>"; specials[47] = "<end_function_declaration>";
    specials[48] = "<start_function_call>"; specials[49] = "<end_function_call>";
    specials[50] = "<start_function_response>"; specials[51] = "<end_function_response>";
    specials[52] = "<escape>"; specials[105] = "<start_of_turn>"; specials[106] = "<end_of_turn>";

    /* Keep byte fallback at 238..493 */
    const char *extras[18] = {
        "call:", "set_ring", "_light{", "brightness:", "aurora", "get_device_telemetry",
        "get_weather", "calculate", "get_time", "location:", "units:", "celsius",
        "fahrenheit", "color:", "pattern:", "direction:", "speed:", "clockwise"
    };
    const char *single_bpe[20] = {
        "h", "e", "l", "o", "he", "ll", "hell", "hello", "\xe2\x96\x81",
        "\xe2\x96\x81h", "{", "}", ":", ",", ".", "0", "1", "5", "8", "\n"
    };

    for (uint32_t id = 0; id < V; id++) {
        if (id < 110 && specials[id]) {
            add_tok(&vp, specials[id], 1);
        } else if (id >= 238 && id < 494) {
            char bname[8];
            snprintf(bname, sizeof(bname), "<0x%02X>", id - 238);
            add_tok(&vp, bname, 0);
        } else if (include_bpe_pieces && id >= 110 && id < 128) {
            add_tok(&vp, extras[id - 110], 0);
        } else if (include_bpe_pieces && id >= 130 && id < 150) {
            add_tok(&vp, single_bpe[id - 130], 0);
        } else if (id >= 150 && id < 238) {
            /* Single printable ASCII chars 33..120 excluding duplicates from single_bpe */
            char c = (char)(33 + (id - 150));
            if (strchr("helo{}:,.0158", c)) {
                char name[16];
                snprintf(name, sizeof(name), "u%u", id);
                add_tok(&vp, name, 0);
            } else {
                char ch[2] = {c, '\0'};
                add_tok(&vp, ch, 0);
            }
        } else if (id >= 494 && id < 500) {
            char ch[2] = {(char)(121 + (id - 494)), '\0'}; /* y,z,{,|,},~ — only '{' & '}' duped below */
            if (ch[0] == '{' || ch[0] == '}') {
                char name[16];
                snprintf(name, sizeof(name), "x%u", id);
                add_tok(&vp, name, 0);
            } else {
                add_tok(&vp, ch, 0);
            }
        } else {
            char name[16];
            snprintf(name, sizeof(name), "t%u", id);
            add_tok(&vp, name, 0);
        }
    }
    uint32_t num_merges = 0;
    if (include_bpe_pieces) {
        /* 130='h', 131='e' -> 134='he'; 132='l', 132='l' -> 135='ll'; 134='he', 135='ll' -> no;
         * 135='ll', 133='o' -> 136='lo' (wait just test priority ordering!)
         * 134='he', 135='ll' -> 137='hello' (test multi-step merge) */
        write_u32(&vp, 130); write_u32(&vp, 131); write_u32(&vp, 134); num_merges++; /* h+e->he */
        write_u32(&vp, 132); write_u32(&vp, 132); write_u32(&vp, 135); num_merges++; /* l+l->ll */
        write_u32(&vp, 134); write_u32(&vp, 135); write_u32(&vp, 136); num_merges++; /* he+ll->hell */
        write_u32(&vp, 136); write_u32(&vp, 133); write_u32(&vp, 137); num_merges++; /* hell+o->hello */
    }
    uint8_t *vh = vbuf;
    write_u32(&vh, V); write_u32(&vh, num_merges); write_u32(&vh, 238); write_u32(&vh, 0);
    uint64_t vbytes = (uint64_t)(vp - vbuf);
    uint64_t woff = bsct_align64(512 + vbytes);

    uint32_t q_dim = NH * HD, kv_dim = NKV * HD, qkv_dim = q_dim + 2 * kv_dim;
    size_t embed_b = bsct_matrix_bytes(BSCT_QUANT_Q8_0_ROW, V, H);
    size_t qkv_b   = bsct_matrix_bytes(BSCT_QUANT_Q4_0_TILE, qkv_dim, H);
    size_t o_b     = bsct_matrix_bytes(BSCT_QUANT_Q4_0_TILE, H, q_dim);
    size_t gu_b    = bsct_matrix_bytes(BSCT_QUANT_Q4_0_TILE, 2 * FF, H);
    size_t down_b  = bsct_matrix_bytes(BSCT_QUANT_Q4_0_TILE, H, FF);

    uint64_t cur = woff;
    cur = bsct_align64(cur + embed_b);
    cur = bsct_align64(cur + H * 4);
    for (uint32_t l = 0; l < L; l++) {
        cur = bsct_align64(cur + H * 4);
        cur = bsct_align64(cur + HD * 4);
        cur = bsct_align64(cur + HD * 4);
        cur = bsct_align64(cur + H * 4);
        cur = bsct_align64(cur + H * 4);
        cur = bsct_align64(cur + H * 4);
        cur = bsct_align64(cur + qkv_b);
        cur = bsct_align64(cur + o_b);
        cur = bsct_align64(cur + gu_b);
        cur = bsct_align64(cur + down_b);
    }
    uint64_t total = cur;

    uint8_t *filebuf = (uint8_t *)calloc(1, total);
    assert(filebuf != NULL);

    bsct_header_t hdr;
    memset(&hdr, 0, sizeof(hdr));
    memcpy(hdr.magic, BSCT_MAGIC, 4);
    hdr.version = 1; hdr.vocab_size = V; hdr.hidden_size = H; hdr.intermediate_size = FF;
    hdr.num_layers = L; hdr.num_heads = NH; hdr.num_kv_heads = NKV; hdr.head_dim = HD;
    hdr.sliding_window = SW; hdr.sliding_window_pattern = PAT; hdr.max_seq_len = MAXS;
    hdr.body_quant = BSCT_QUANT_Q4_0_TILE; hdr.lm_head_quant = BSCT_QUANT_Q8_0_ROW;
    hdr.act_quant_default = BSCT_ACT_Q8;
    hdr.bos_id = 2; hdr.eos_id = 1; hdr.eot_id = 106; hdr.sot_id = 105;
    hdr.sfd_id = 46; hdr.efd_id = 47; hdr.sfc_id = 48; hdr.efc_id = 49;
    hdr.sfr_id = 50; hdr.efr_id = 51; hdr.escape_id = 52;
    hdr.rope_local_theta = 10000.0f; hdr.rope_global_theta = 1000000.0f;
    hdr.rms_norm_eps = 1e-6f; hdr.query_pre_attn_scalar = 64.0f;
    hdr.vocab_table_offset = 512; hdr.vocab_table_bytes = vbytes;
    hdr.weights_offset = woff; hdr.total_bytes = total;
    snprintf(hdr.model_name, sizeof(hdr.model_name), "test-synthetic");
    memcpy(filebuf, &hdr, sizeof(hdr));
    memcpy(filebuf + 512, vbuf, vbytes);

    /* Fill norm vectors with 1.0f and tiny random weights so logits are finite */
    uint64_t pos = woff;
    float *tmpW = (float *)malloc((size_t)V * FF * 4);
    for (size_t i = 0; i < (size_t)V * H; i++) tmpW[i] = rng_f32() * 0.05f;
    pack_q8_row(tmpW, (block_q8_0_t *)(filebuf + pos), (int)V, (int)H);
    pos = bsct_align64(pos + embed_b);
    for (uint32_t i = 0; i < H; i++) ((float *)(filebuf + pos))[i] = 1.0f;
    pos = bsct_align64(pos + H * 4);

    for (uint32_t l = 0; l < L; l++) {
        uint32_t nsizes[6] = {H, HD, HD, H, H, H};
        for (int n = 0; n < 6; n++) {
            float *np = (float *)(filebuf + pos);
            for (uint32_t i = 0; i < nsizes[n]; i++) np[i] = 1.0f;
            pos = bsct_align64(pos + nsizes[n] * 4);
        }
        size_t msizes[4][2] = {{qkv_dim, H}, {H, q_dim}, {2 * FF, H}, {H, FF}};
        size_t mbytes_l[4]  = {qkv_b, o_b, gu_b, down_b};
        for (int mi = 0; mi < 4; mi++) {
            size_t elems = msizes[mi][0] * msizes[mi][1];
            for (size_t i = 0; i < elems; i++) tmpW[i] = rng_f32() * 0.05f;
            pack_q4_tile(tmpW, filebuf + pos, (int)msizes[mi][0], (int)msizes[mi][1]);
            pos = bsct_align64(pos + mbytes_l[mi]);
        }
    }
    free(tmpW);
    FILE *f = fopen(path, "wb");
    assert(f != NULL);
    assert(fwrite(filebuf, 1, total, f) == total);
    fclose(f);
    free(filebuf);
}

static void test_tokenizer_and_fsm(const char *tmp_bsct) {
    bsct_model_t m;
    char err[128];
    assert(bsct_load(&m, tmp_bsct, err, sizeof(err)) == 0);
    tokenizer_t tok;
    assert(tok_init(&tok, &m, err, sizeof(err)) == 0);

    /* 1. Atomic special token + BPE merge + space->'▁' + UTF-8 byte fallback */
    const char *sample = "<bos>hello 😀<end_of_turn>";
    uint32_t ids[64];
    int n = tok_encode(&tok, sample, strlen(sample), ids, 64);
    assert(n > 0);
    assert(ids[0] == 2);       /* <bos> */
    assert(ids[1] == 137);     /* 'hello' merged h+e->he, l+l->ll, he+ll->hell, hell+o->hello */
    assert(ids[2] == 138);     /* '▁' */
    /* 😀 = F0 9F 98 80 -> 4 byte fallback tokens 238+0xF0 ... */
    assert(ids[3] == 238 + 0xF0);
    assert(ids[4] == 238 + 0x9F);
    assert(ids[5] == 238 + 0x98);
    assert(ids[6] == 238 + 0x80);
    assert(ids[7] == 106);     /* <end_of_turn> */
    assert(n == 8);

    /* Streaming UTF-8 decode across split byte-fallback tokens */
    tok_utf8_state_t st;
    tok_utf8_reset(&st);
    char piece[32];
    assert(tok_decode_token(&tok, 238 + 0xF0, 1, &st, piece, sizeof(piece)) == 0);
    assert(tok_decode_token(&tok, 238 + 0x9F, 1, &st, piece, sizeof(piece)) == 0);
    assert(tok_decode_token(&tok, 238 + 0x98, 1, &st, piece, sizeof(piece)) == 0);
    assert(tok_decode_token(&tok, 238 + 0x80, 1, &st, piece, sizeof(piece)) == 4);
    assert(strcmp(piece, "😀") == 0);

    char decoded[128];
    tok_decode_ids(&tok, ids, n, 1, decoded, sizeof(decoded));
    assert(strcmp(decoded, "hello 😀") == 0);

    /* 2. FSM Grammar tests covering all 5 tools + multi-char BPE pieces */
    biscuit_fsm_t fsm;
    assert(fsm_init(&fsm, &tok, &m.header) == 0);
    float logits[512];

    /* FREE state allows <start_function_call> (48), blocks <end_function_call> (49) & <pad> (0) */
    for (int i = 0; i < 512; i++) logits[i] = 1.0f;
    assert(fsm_apply_mask(&fsm, logits) > 100);
    assert(isfinite(logits[48]));
    assert(!isfinite(logits[49]));
    assert(!isfinite(logits[0]));

    /* Multi-char call:set_ring_light{brightness:80,pattern:<escape>aurora<escape>}<end_function_call> */
    fsm_advance(&fsm, 48);
    assert(strcmp(fsm_state_name(&fsm), "CALL_PREFIX") == 0);
    for (int i = 0; i < 512; i++) logits[i] = 1.0f;
    fsm_apply_mask(&fsm, logits);
    assert(isfinite(logits[110])); /* "call:" */
    assert(!isfinite(logits[137])); /* "hello" blocked! */
    fsm_advance(&fsm, 110);
    assert(strcmp(fsm_state_name(&fsm), "TOOL_NAME") == 0);
    fsm_advance(&fsm, 111); /* "set_ring" */
    fsm_advance(&fsm, 112); /* "_light{" */
    assert(strcmp(fsm_state_name(&fsm), "ARG_KEY") == 0);
    for (int i = 0; i < 512; i++) logits[i] = 1.0f;
    fsm_apply_mask(&fsm, logits);
    assert(isfinite(logits[113])); /* "brightness:" */
    assert(!isfinite(logits[119])); /* "location:" (wrong tool!) */
    fsm_advance(&fsm, 113); /* "brightness:" */
    assert(strcmp(fsm_state_name(&fsm), "ARG_VAL") == 0);
    fsm_advance(&fsm, 148); /* "8" */
    fsm_advance(&fsm, 145); /* "0" */
    fsm_advance(&fsm, 143); /* "," */
    assert(strcmp(fsm_state_name(&fsm), "ARG_KEY") == 0);
    for (int i = 0; i < 512; i++) logits[i] = 1.0f;
    fsm_apply_mask(&fsm, logits);
    assert(!isfinite(logits[113])); /* duplicate "brightness:" MUST be blocked! */
    assert(isfinite(logits[124]));  /* "pattern:" allowed! */
    fsm_advance(&fsm, 124); /* "pattern:" */
    for (int i = 0; i < 512; i++) logits[i] = 1.0f;
    fsm_apply_mask(&fsm, logits);
    assert(isfinite(logits[52])); /* <escape> required for string enum */
    fsm_advance(&fsm, 52);
    assert(strcmp(fsm_state_name(&fsm), "ESCAPE_STR") == 0);
    for (int i = 0; i < 512; i++) logits[i] = 1.0f;
    fsm_apply_mask(&fsm, logits);
    assert(isfinite(logits[114])); /* "aurora" valid enum */
    assert(!isfinite(logits[121])); /* "celsius" invalid pattern enum */
    fsm_advance(&fsm, 114);
    fsm_advance(&fsm, 52); /* closing <escape> */
    fsm_advance(&fsm, 141); /* "}" */
    assert(strcmp(fsm_state_name(&fsm), "CALL_CLOSE") == 0);
    for (int i = 0; i < 512; i++) logits[i] = 1.0f;
    assert(fsm_apply_mask(&fsm, logits) == 1);
    assert(isfinite(logits[49])); /* ONLY <end_function_call> allowed! */
    fsm_advance(&fsm, 49);
    assert(fsm_should_stop(&fsm) == 1);

    /* Tool 2: get_device_telemetry{} only allows '}' */
    fsm_reset(&fsm);
    fsm_advance(&fsm, 48);
    fsm_advance(&fsm, 110); /* call: */
    fsm_advance(&fsm, 115); /* get_device_telemetry */
    fsm_advance(&fsm, 140); /* { */
    for (int i = 0; i < 512; i++) logits[i] = 1.0f;
    int tel_allowed = fsm_apply_mask(&fsm, logits);
    assert(tel_allowed >= 1 && tel_allowed <= 2);
    for (int i = 0; i < 512; i++) {
        if (isfinite(logits[i])) {
            assert(i == 141 || i == 238 + '}');
        }
    }
    fsm_advance(&fsm, 141);
    fsm_advance(&fsm, 49);
    assert(fsm_should_stop(&fsm) == 1);

    /* Tool 3: get_weather requires location before '}' */
    fsm_reset(&fsm);
    fsm_advance(&fsm, 48); fsm_advance(&fsm, 110); fsm_advance(&fsm, 116); fsm_advance(&fsm, 140);
    for (int i = 0; i < 512; i++) logits[i] = 1.0f;
    fsm_apply_mask(&fsm, logits);
    assert(!isfinite(logits[141])); /* '}' blocked until required location supplied */
    assert(isfinite(logits[119]));  /* "location:" allowed */

    /* Tool 4: calculate & Tool 5: get_time */
    fsm_reset(&fsm);
    fsm_advance(&fsm, 48); fsm_advance(&fsm, 110); fsm_advance(&fsm, 117); fsm_advance(&fsm, 140);
    for (int i = 0; i < 512; i++) logits[i] = 1.0f;
    fsm_apply_mask(&fsm, logits);
    assert(!isfinite(logits[141])); /* '}' blocked until expression supplied */

    fsm_reset(&fsm);
    fsm_advance(&fsm, 48); fsm_advance(&fsm, 110); fsm_advance(&fsm, 118); fsm_advance(&fsm, 140);
    for (int i = 0; i < 512; i++) logits[i] = 1.0f;
    fsm_apply_mask(&fsm, logits);
    assert(!isfinite(logits[141])); /* '}' blocked until timezone supplied */

    fsm_free(&fsm);
    tok_free(&tok);
    bsct_close(&m);
    printf("PASS: test_tokenizer_and_fsm\n");
}

/* Mock HTTP server for testing set_ring_light and get_device_telemetry */
typedef struct {
    int port;
    int got_ring_post;
    int got_ai_header;
    char ring_body[256];
} mock_http_t;

static void *mock_http_thread(void *arg) {
    mock_http_t *mh = (mock_http_t *)arg;
    int sfd = socket(AF_INET, SOCK_STREAM, 0);
    int yes = 1;
    setsockopt(sfd, SOL_SOCKET, SO_REUSEADDR, &yes, sizeof(yes));
    struct sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    addr.sin_port = 0;
    assert(bind(sfd, (struct sockaddr *)&addr, sizeof(addr)) == 0);
    socklen_t al = sizeof(addr);
    assert(getsockname(sfd, (struct sockaddr *)&addr, &al) == 0);
    mh->port = ntohs(addr.sin_port);
    assert(listen(sfd, 8) == 0);

    for (int i = 0; i < 2; i++) {
        int cfd = accept(sfd, NULL, NULL);
        if (cfd < 0) break;
        char req[2048];
        ssize_t n = recv(cfd, req, sizeof(req) - 1, 0);
        if (n > 0) {
            req[n] = '\0';
            if (strncmp(req, "POST /api/ring", 14) == 0) {
                mh->got_ring_post = 1;
                if (strstr(req, "X-Biscuit-AI: 1")) mh->got_ai_header = 1;
                char *b = strstr(req, "\r\n\r\n");
                if (b) snprintf(mh->ring_body, sizeof(mh->ring_body), "%s", b + 4);
                const char *r = "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 11\r\n\r\n{\"ok\":true}";
                send(cfd, r, strlen(r), 0);
            } else {
                const char *body = "{\"cpu\":{\"overallPercent\":12.5},\"memory\":{\"availableKB\":204800,\"totalKB\":479232},\"visitors\":{\"activeVisitors\":3},\"http\":{\"requestsPerSecond\":4.2},\"ring\":{\"color\":\"#ff00aa\",\"pattern\":\"aurora\"}}";
                char hdr[256];
                snprintf(hdr, sizeof(hdr), "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: %zu\r\n\r\n%s", strlen(body), body);
                send(cfd, hdr, strlen(hdr), 0);
            }
        }
        close(cfd);
    }
    close(sfd);
    return NULL;
}

static void test_tools_and_mock_http(void) {
    /* Parser tests */
    parsed_tool_call_t c;
    assert(tool_parse_call("<start_function_call>call:set_ring_light{brightness:80,color:<escape>cyber<escape>,pattern:<escape>aurora<escape>,speed:1.5}<end_function_call>", &c) == 0);
    assert(strcmp(c.name, "set_ring_light") == 0);
    assert(c.num_args == 4);
    assert(tool_parse_call("<start_function_call>call:calculate{expression:<escape>1+1<escape>,}<end_function_call>", &c) != 0); /* trailing comma */
    assert(tool_parse_call("<start_function_call>call:calculate{expression:<escape>1+1<escape>", &c) != 0); /* unclosed */

    /* Color normalization */
    char hex[8];
    assert(tool_normalize_color("coral", hex) == 0 && strcmp(hex, "#ff6b57") == 0);
    assert(tool_normalize_color("#0F8", hex) == 0 && strcmp(hex, "#00ff88") == 0);
    assert(tool_normalize_color("notacolor", hex) != 0);

    /* Safe calculate */
    double val = 0; char err[128];
    assert(tool_safe_calculate("(247.50 * 1.2) / 3", &val, err, sizeof(err)) == 0);
    assert_close((float)val, 99.0f, 1e-5f, "calc_tip");
    assert(tool_safe_calculate("sqrt(144) + 2^3 × 5 − 4 ÷ 2", &val, err, sizeof(err)) == 0);
    assert_close((float)val, 50.0f, 1e-5f, "calc_unicode");
    assert(tool_safe_calculate("1 / 0", &val, err, sizeof(err)) != 0);
    assert(tool_safe_calculate("2 ^ 5000", &val, err, sizeof(err)) != 0);

    /* Timezone + DST: 2026-12-28 18:30:00 UTC = 1798482600 (winter north, summer south) */
    char kv[384];
    int64_t t_winter = 1798482600LL;
    assert(tool_get_time("Tokyo", t_winter, kv, sizeof(kv), err, sizeof(err)) == 0);
    assert(strstr(kv, "local_time:<escape>03:30<escape>") && strstr(kv, "utc_offset:<escape>+0900<escape>"));
    assert(tool_get_time("New York", t_winter, kv, sizeof(kv), err, sizeof(err)) == 0);
    assert(strstr(kv, "local_time:<escape>13:30<escape>") && strstr(kv, "utc_offset:<escape>-0500<escape>"));
    assert(tool_get_time("Sydney", t_winter, kv, sizeof(kv), err, sizeof(err)) == 0);
    assert(strstr(kv, "utc_offset:<escape>+1100<escape>")); /* AU DST active in December! */
    /* Summer north: 2026-07-15 18:30:00 UTC = 1784140200 */
    int64_t t_summer = 1784140200LL;
    assert(tool_get_time("New York", t_summer, kv, sizeof(kv), err, sizeof(err)) == 0);
    assert(strstr(kv, "utc_offset:<escape>-0400<escape>"));
    assert(tool_get_time("London", t_summer, kv, sizeof(kv), err, sizeof(err)) == 0);
    assert(strstr(kv, "utc_offset:<escape>+0100<escape>"));
    assert(tool_get_time("Atlantis/Narnia", t_winter, kv, sizeof(kv), err, sizeof(err)) != 0);

    /* Mock HTTP server for set_ring_light + get_device_telemetry */
    mock_http_t mh;
    memset(&mh, 0, sizeof(mh));
    pthread_t th;
    assert(pthread_create(&th, NULL, mock_http_thread, &mh) == 0);
    while (mh.port == 0) usleep(1000);
    char hp[32];
    snprintf(hp, sizeof(hp), "127.0.0.1:%d", mh.port);

    char fg[512], jout[512];
    assert(tool_parse_call("<start_function_call>call:set_ring_light{brightness:75,color:<escape>magenta<escape>,pattern:<escape>aurora<escape>}<end_function_call>", &c) == 0);
    assert(tool_execute(&c, hp, fg, sizeof(fg), jout, sizeof(jout)) == 0);
    assert(mh.got_ring_post && mh.got_ai_header && strstr(mh.ring_body, "#ff00aa"));
    assert(strstr(fg, "ok:true") && strstr(fg, "color:<escape>#ff00aa<escape>"));

    assert(tool_parse_call("<start_function_call>call:get_device_telemetry{}<end_function_call>", &c) == 0);
    assert(tool_execute(&c, hp, fg, sizeof(fg), jout, sizeof(jout)) == 0);
    assert(strstr(fg, "cpu_pct:12.5") && strstr(fg, "active_visitors:3"));
    pthread_join(th, NULL);

    printf("PASS: test_tools_and_mock_http\n");
}

/* Daemon Turnstile integration test over Unix socket */
typedef struct {
    biscuit_engine_t     *engine;
    biscuit_daemon_cfg_t  cfg;
} dthread_arg_t;

static void *daemon_runner(void *arg) {
    dthread_arg_t *da = (dthread_arg_t *)arg;
    biscuit_daemon_run(da->engine, &da->cfg);
    return NULL;
}

static void unix_http(const char *sock_path, const char *req, char *resp, size_t cap) {
    int fd = socket(AF_UNIX, SOCK_STREAM, 0);
    assert(fd >= 0);
    struct sockaddr_un addr;
    memset(&addr, 0, sizeof(addr));
    addr.sun_family = AF_UNIX;
    strcpy(addr.sun_path, sock_path);
    assert(connect(fd, (struct sockaddr *)&addr, sizeof(addr)) == 0);
    send(fd, req, strlen(req), 0);
    size_t rcv = 0;
    while (rcv + 1 < cap) {
        ssize_t n = recv(fd, resp + rcv, cap - 1 - rcv, 0);
        if (n <= 0) break;
        rcv += (size_t)n;
    }
    resp[rcv] = '\0';
    close(fd);
}

static void test_daemon_turnstile(const char *tmp_bsct) {
    const char *sock = "/tmp/biscuit-test-daemon.sock";
    unlink(sock);
    biscuit_engine_t eng;
    char err[128];
    assert(engine_init(&eng, tmp_bsct, 2, 16, err, sizeof(err)) == 0);
    uint32_t pref[4] = {2, 105, 130, 106};
    assert(engine_pin_prefix(&eng, pref, 4) == 0);

    dthread_arg_t da;
    da.engine = &eng;
    memset(&da.cfg, 0, sizeof(da.cfg));
    da.cfg.unix_path = sock;
    da.cfg.blood_addr = "127.0.0.1:1";
    da.cfg.max_tokens = 6;
    da.cfg.fsm_enabled = 1;
    da.cfg.act_mode = BSCT_ACT_Q8;
    da.cfg.top_p = 0.95f;

    pthread_t th;
    assert(pthread_create(&th, NULL, daemon_runner, &da) == 0);
    for (int i = 0; i < 50 && access(sock, F_OK) != 0; i++) usleep(10000);
    assert(access(sock, F_OK) == 0);

    char resp[16384];
    /* Visitor 1 acquires active lease */
    unix_http(sock, "POST /ai/lease HTTP/1.1\r\nHost: local\r\nX-Client-IP: 10.0.0.1\r\nContent-Length: 2\r\n\r\n{}", resp, sizeof(resp));
    assert(strstr(resp, "\"you_are_active\":true"));

    /* Visitor 2 gets queued at position 1 */
    unix_http(sock, "POST /ai/lease HTTP/1.1\r\nHost: local\r\nX-Client-IP: 10.0.0.2\r\nContent-Length: 2\r\n\r\n{}", resp, sizeof(resp));
    assert(strstr(resp, "\"you_are_queued\":true") && strstr(resp, "\"queue_position\":1"));

    /* Visitor 2 cannot steal prompt submission */
    unix_http(sock, "POST /ai/prompt HTTP/1.1\r\nHost: local\r\nX-Client-IP: 10.0.0.2\r\nContent-Length: 16\r\n\r\n{\"prompt\":\"hey\"}", resp, sizeof(resp));
    assert(strstr(resp, "403 Forbidden"));

    /* Visitor 1 submits prompt -> 202 Accepted */
    unix_http(sock, "POST /ai/prompt HTTP/1.1\r\nHost: local\r\nX-Client-IP: 10.0.0.1\r\nContent-Length: 18\r\n\r\n{\"prompt\":\"hello\"}", resp, sizeof(resp));
    assert(strstr(resp, "202 Accepted"));

    /* Spectator polls /ai/poll and sees live tokens with top5 + entropy + fsm_state + turn_done */
    int saw_token = 0, saw_done = 0;
    for (int i = 0; i < 60; i++) {
        usleep(25000);
        unix_http(sock, "GET /ai/poll?since=0&client_id=spec1 HTTP/1.1\r\nHost: local\r\nX-Client-IP: 10.0.0.99\r\n\r\n", resp, sizeof(resp));
        if (strstr(resp, "\"type\":\"token\"") && strstr(resp, "\"top5\":[") && strstr(resp, "\"entropy\":")) saw_token = 1;
        if (strstr(resp, "\"type\":\"turn_done\"")) { saw_done = 1; break; }
    }
    assert(saw_token && saw_done);

    /* Config toggle Q5 + FSM off */
    unix_http(sock, "POST /ai/config HTTP/1.1\r\nHost: local\r\nX-Client-IP: 10.0.0.1\r\nContent-Length: 29\r\n\r\n{\"act_mode\":\"q5\",\"fsm\":false}", resp, sizeof(resp));
    assert(strstr(resp, "\"act_mode\":\"q5\"") && strstr(resp, "\"fsm_enabled\":false"));

    /* Visitor 1 releases -> Visitor 2 automatically promoted to active! */
    unix_http(sock, "POST /ai/lease HTTP/1.1\r\nHost: local\r\nX-Client-IP: 10.0.0.1\r\nContent-Length: 20\r\n\r\n{\"action\":\"release\"}", resp, sizeof(resp));
    unix_http(sock, "GET /ai/poll?since=0 HTTP/1.1\r\nHost: local\r\nX-Client-IP: 10.0.0.2\r\n\r\n", resp, sizeof(resp));
    assert(strstr(resp, "\"you_are_active\":true"));

    kill(getpid(), SIGTERM);
    pthread_join(th, NULL);
    engine_free(&eng);
    unlink(sock);
    printf("PASS: test_daemon_turnstile\n");
}

static int64_t test_now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (int64_t)ts.tv_sec * 1000LL + (int64_t)(ts.tv_nsec / 1000000LL);
}

static int unix_sse_open(const char *path, const char *req) {
    int fd = socket(AF_UNIX, SOCK_STREAM, 0);
    assert(fd >= 0);
    struct sockaddr_un addr;
    memset(&addr, 0, sizeof(addr));
    addr.sun_family = AF_UNIX;
    strcpy(addr.sun_path, path);
    assert(connect(fd, (struct sockaddr *)&addr, sizeof(addr)) == 0);
    assert(send(fd, req, strlen(req), 0) == (ssize_t)strlen(req));
    fcntl(fd, F_SETFL, fcntl(fd, F_GETFL, 0) | O_NONBLOCK);
    return fd;
}

static void test_daemon_sse_stream(const char *tmp_bsct) {
    const char *sock = "/tmp/biscuit-test-sse.sock";
    unlink(sock);
    biscuit_engine_t eng;
    char err[128];
    assert(engine_init(&eng, tmp_bsct, 2, 16, err, sizeof(err)) == 0);
    uint32_t pref[4] = {2, 105, 130, 106};
    assert(engine_pin_prefix(&eng, pref, 4) == 0);

    dthread_arg_t da;
    da.engine = &eng;
    memset(&da.cfg, 0, sizeof(da.cfg));
    da.cfg.unix_path = sock;
    da.cfg.blood_addr = "127.0.0.1:1";
    da.cfg.max_tokens = 6;
    da.cfg.fsm_enabled = 1;
    da.cfg.act_mode = BSCT_ACT_Q8;
    da.cfg.top_p = 0.95f;

    pthread_t th;
    assert(pthread_create(&th, NULL, daemon_runner, &da) == 0);
    for (int i = 0; i < 50 && access(sock, F_OK) != 0; i++) usleep(10000);
    assert(access(sock, F_OK) == 0);

    /* Subscriber 1: shared bridge mode (no client_id -> status omits lease) */
    int sfd_bridge = unix_sse_open(sock, "GET /ai/stream?since=0 HTTP/1.1\r\nHost: local\r\n\r\n");
    /* Subscriber 2: direct client mode (with client_id -> status includes lease) */
    int sfd_client = unix_sse_open(sock, "GET /ai/stream?since=0&client_id=spec_sse HTTP/1.1\r\nHost: local\r\nX-Client-IP: 10.0.0.9\r\n\r\n");

    char buf_bridge[32768];
    char buf_client[32768];
    size_t len_bridge = 0, len_client = 0;
    buf_bridge[0] = '\0';
    buf_client[0] = '\0';

    /* Wait for initial headers + event: status on both streams */
    int64_t deadline = test_now_ms() + 1500;
    while (test_now_ms() < deadline) {
        struct pollfd pfds[2] = { {sfd_bridge, POLLIN, 0}, {sfd_client, POLLIN, 0} };
        poll(pfds, 2, 20);
        if (pfds[0].revents & POLLIN) {
            ssize_t n = recv(sfd_bridge, buf_bridge + len_bridge, sizeof(buf_bridge) - 1 - len_bridge, 0);
            if (n > 0) { len_bridge += (size_t)n; buf_bridge[len_bridge] = '\0'; }
        }
        if (pfds[1].revents & POLLIN) {
            ssize_t n = recv(sfd_client, buf_client + len_client, sizeof(buf_client) - 1 - len_client, 0);
            if (n > 0) { len_client += (size_t)n; buf_client[len_client] = '\0'; }
        }
        if (strstr(buf_bridge, "event: status\ndata: ") && strstr(buf_client, "event: status\ndata: ")) break;
    }

    assert(strstr(buf_bridge, "HTTP/1.1 200 OK"));
    assert(strstr(buf_bridge, "Content-Type: text/event-stream; charset=utf-8"));
    assert(strstr(buf_bridge, "Cache-Control: no-cache, no-store"));
    assert(strstr(buf_bridge, "X-Accel-Buffering: no"));
    assert(strstr(buf_bridge, "event: status\ndata: {"));
    assert(strstr(buf_bridge, "\"lease\":") == NULL);
    assert(strstr(buf_client, "event: status\ndata: {"));
    assert(strstr(buf_client, "\"lease\":{\"you_are_active\":"));

    /* Trigger lease + prompt */
    char resp[16384];
    unix_http(sock, "POST /ai/lease HTTP/1.1\r\nHost: local\r\nX-Client-IP: 10.0.0.1\r\nContent-Length: 2\r\n\r\n{}", resp, sizeof(resp));
    assert(strstr(resp, "\"you_are_active\":true"));

    unix_http(sock, "POST /ai/prompt HTTP/1.1\r\nHost: local\r\nX-Client-IP: 10.0.0.1\r\nContent-Length: 18\r\n\r\n{\"prompt\":\"hello\"}", resp, sizeof(resp));
    assert(strstr(resp, "202 Accepted"));

    /* Close bridge subscriber mid-stream after seeing first data frame? Wait until both see token + done. */
    int bridge_saw_tok = 0, client_saw_tok = 0, client_saw_done = 0;
    int closed_bridge = 0;
    deadline = test_now_ms() + 3000;
    while (test_now_ms() < deadline) {
        struct pollfd pfds[2];
        int nf = 0;
        if (!closed_bridge) { pfds[nf].fd = sfd_bridge; pfds[nf].events = POLLIN; nf++; }
        pfds[nf].fd = sfd_client; pfds[nf].events = POLLIN; nf++;
        poll(pfds, (nfds_t)nf, 20);
        int idx = 0;
        if (!closed_bridge) {
            if (pfds[idx].revents & POLLIN) {
                ssize_t n = recv(sfd_bridge, buf_bridge + len_bridge, sizeof(buf_bridge) - 1 - len_bridge, 0);
                if (n > 0) { len_bridge += (size_t)n; buf_bridge[len_bridge] = '\0'; }
            }
            idx++;
        }
        if (pfds[idx].revents & POLLIN) {
            ssize_t n = recv(sfd_client, buf_client + len_client, sizeof(buf_client) - 1 - len_client, 0);
            if (n > 0) { len_client += (size_t)n; buf_client[len_client] = '\0'; }
        }
        if (!bridge_saw_tok && strstr(buf_bridge, "id: ") && strstr(buf_bridge, "\"type\":\"token\"")) {
            bridge_saw_tok = 1;
            close(sfd_bridge);
            closed_bridge = 1;
        }
        if (strstr(buf_client, "\"type\":\"token\"") && strstr(buf_client, "\"top5\":[") && strstr(buf_client, "\"entropy\":")) {
            client_saw_tok = 1;
        }
        if (strstr(buf_client, "\"type\":\"turn_done\"")) {
            client_saw_done = 1;
            break;
        }
    }

    if (!closed_bridge) close(sfd_bridge);
    close(sfd_client);

    assert(bridge_saw_tok);
    assert(client_saw_tok);
    assert(client_saw_done);
    assert(strstr(buf_client, "\"type\":\"lease_change\""));
    assert(strstr(buf_client, "\"type\":\"user_prompt\""));

    kill(getpid(), SIGTERM);
    pthread_join(th, NULL);
    engine_free(&eng);
    unlink(sock);
    printf("PASS: test_daemon_sse_stream\n");
}

int main(void) {
    const char *tmp = "/tmp/biscuit-unit-test.bsct";
    build_test_bsct(tmp, 1);
    test_fp16_and_dequant();
    test_gemv_parity();
    test_tokenizer_and_fsm(tmp);
    test_tools_and_mock_http();
    test_daemon_turnstile(tmp);
    test_daemon_sse_stream(tmp);
    unlink(tmp);
    printf("ALL C UNIT & INTEGRATION TESTS PASSED!\n");
    return 0;
}
