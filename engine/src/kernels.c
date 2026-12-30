#include "kernels.h"
#include "bsct.h"

#include <math.h>
#include <string.h>

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

#if defined(__linux__)
#include <sys/syscall.h>
#include <unistd.h>
#ifndef SYS_sched_setaffinity
#define SYS_sched_setaffinity 122
#endif
#endif

int biscuit_pin_cpu(int cpu) {
#if defined(__linux__)
    if (cpu < 0 || cpu >= 64) return -1;
    uint64_t mask = 1ULL << cpu;
    return (int)syscall(SYS_sched_setaffinity, 0, sizeof(mask), &mask);
#else
    (void)cpu;
    return 0;
#endif
}

static inline void cpu_relax(void) {
#if defined(__aarch64__)
    __asm__ __volatile__("yield" ::: "memory");
#elif defined(__x86_64__) || defined(_M_X64)
    __asm__ __volatile__("pause" ::: "memory");
#else
    __asm__ __volatile__("" ::: "memory");
#endif
}

#if defined(__aarch64__)
static inline float32x4_t neon_exp_f32(float32x4_t x) {
    /* Cody-Waite range reduction + degree-6 Estrin polynomial on [-ln2/2, ln2/2].
     * Max relative error < 2e-7 on [-87, 87]; returns 0 for x < -87. */
    const float32x4_t v_min = vdupq_n_f32(-87.0f);
    const float32x4_t v_max = vdupq_n_f32(87.0f);
    const float32x4_t v_log2e = vdupq_n_f32(1.4426950408889634f);
    const float32x4_t v_ln2_hi = vdupq_n_f32(0.693145751953125f);
    const float32x4_t v_ln2_lo = vdupq_n_f32(1.428606765330187045e-6f);
    const float32x4_t v_one = vdupq_n_f32(1.0f);
    const float32x4_t v_c2  = vdupq_n_f32(0.5f);
    const float32x4_t v_c3  = vdupq_n_f32(0.16666666666666666f);
    const float32x4_t v_c4  = vdupq_n_f32(0.041666666666666664f);
    const float32x4_t v_c5  = vdupq_n_f32(0.008333333333333333f);
    const float32x4_t v_c6  = vdupq_n_f32(0.001388888888888889f);

    uint32x4_t mask = vcgeq_f32(x, v_min);
    float32x4_t xc = vminq_f32(vmaxq_f32(x, v_min), v_max);
    int32x4_t k = vcvtnq_s32_f32(vmulq_f32(xc, v_log2e));
    float32x4_t kf = vcvtq_f32_s32(k);
    float32x4_t r = vfmsq_f32(xc, kf, v_ln2_hi);
    r = vfmsq_f32(r, kf, v_ln2_lo);

    float32x4_t r2 = vmulq_f32(r, r);
    float32x4_t r4 = vmulq_f32(r2, r2);
    float32x4_t p01 = vaddq_f32(v_one, r);
    float32x4_t p23 = vfmaq_f32(v_c2, v_c3, r);
    float32x4_t p45 = vfmaq_f32(v_c4, v_c5, r);
    float32x4_t p2345 = vfmaq_f32(p23, p45, r2);
    float32x4_t p23456 = vfmaq_f32(p2345, v_c6, r4);
    float32x4_t p = vfmaq_f32(p01, p23456, r2);

    int32x4_t e = vshlq_n_s32(vaddq_s32(k, vdupq_n_s32(127)), 23);
    float32x4_t res = vmulq_f32(p, vreinterpretq_f32_s32(e));
    return vreinterpretq_f32_u32(vandq_u32(vreinterpretq_u32_f32(res), mask));
}

static inline float32x4_t neon_rcp_f32(float32x4_t d) {
    /* 1 / d for strictly positive finite d via ARMv8.0 estimate + 2 NR steps (< 1e-6 rel err). */
    float32x4_t r = vrecpeq_f32(d);
    r = vmulq_f32(r, vrecpsq_f32(d, r));
    r = vmulq_f32(r, vrecpsq_f32(d, r));
    return r;
}

static inline float32x4_t neon_gelu_sig2_f32(float32x4_t z) {
    /* 0.5 * z * (1 + tanh(inner)) == z / (1 + exp(-2 * inner)), avoiding cancellation near -1. */
    const float32x4_t v_k = vdupq_n_f32(0.7978845608028654f);
    const float32x4_t v_c = vdupq_n_f32(0.044715f);
    const float32x4_t v_m2 = vdupq_n_f32(-2.0f);
    const float32x4_t v_one = vdupq_n_f32(1.0f);
    const float32x4_t v_sat = vdupq_n_f32(9.0f);
    const float32x4_t v_nsat = vdupq_n_f32(-9.0f);

    float32x4_t z2 = vmulq_f32(z, z);
    float32x4_t inner = vmulq_f32(v_k, vfmaq_f32(z, vmulq_f32(v_c, z2), z));
    uint32x4_t pos_sat = vcgtq_f32(inner, v_sat);
    uint32x4_t neg_sat = vcltq_f32(inner, v_nsat);
    float32x4_t u = vmulq_f32(vminq_f32(vmaxq_f32(inner, v_nsat), v_sat), v_m2);
    float32x4_t sig = neon_rcp_f32(vaddq_f32(v_one, neon_exp_f32(u)));
    sig = vbslq_f32(pos_sat, v_one, sig);
    sig = vreinterpretq_f32_u32(vbicq_u32(vreinterpretq_u32_f32(sig), neg_sat));
    return vmulq_f32(z, sig);
}

static inline float32x4_t neon_silu_f32(float32x4_t z) {
    /* z / (1 + exp(-z)) with safe saturation for |z| > 87. */
    const float32x4_t v_one = vdupq_n_f32(1.0f);
    const float32x4_t v_hi = vdupq_n_f32(87.0f);
    const float32x4_t v_lo = vdupq_n_f32(-87.0f);
    uint32x4_t pos_sat = vcgtq_f32(z, v_hi);
    uint32x4_t neg_sat = vcltq_f32(z, v_lo);
    float32x4_t nz = vnegq_f32(vminq_f32(vmaxq_f32(z, v_lo), v_hi));
    float32x4_t sig = neon_rcp_f32(vaddq_f32(v_one, neon_exp_f32(nz)));
    sig = vbslq_f32(pos_sat, v_one, sig);
    sig = vreinterpretq_f32_u32(vbicq_u32(vreinterpretq_u32_f32(sig), neg_sat));
    return vmulq_f32(z, sig);
}

static inline float32x4_t neon_sigmoid_f32(float32x4_t z) {
    /* 1 / (1 + exp(-z)) with safe saturation for |z| > 87. */
    const float32x4_t v_one = vdupq_n_f32(1.0f);
    const float32x4_t v_hi = vdupq_n_f32(87.0f);
    const float32x4_t v_lo = vdupq_n_f32(-87.0f);
    uint32x4_t pos_sat = vcgtq_f32(z, v_hi);
    uint32x4_t neg_sat = vcltq_f32(z, v_lo);
    float32x4_t nz = vnegq_f32(vminq_f32(vmaxq_f32(z, v_lo), v_hi));
    float32x4_t sig = neon_rcp_f32(vaddq_f32(v_one, neon_exp_f32(nz)));
    sig = vbslq_f32(pos_sat, v_one, sig);
    sig = vreinterpretq_f32_u32(vbicq_u32(vreinterpretq_u32_f32(sig), neg_sat));
    return sig;
}

static inline void quant_act_block_neon(const float *xb, act_q8_0_t *out, float inv_qmax, int8_t qmin, int8_t qmax) {
    float32x4_t x0 = vld1q_f32(xb + 0);
    float32x4_t x1 = vld1q_f32(xb + 4);
    float32x4_t x2 = vld1q_f32(xb + 8);
    float32x4_t x3 = vld1q_f32(xb + 12);
    float32x4_t x4 = vld1q_f32(xb + 16);
    float32x4_t x5 = vld1q_f32(xb + 20);
    float32x4_t x6 = vld1q_f32(xb + 24);
    float32x4_t x7 = vld1q_f32(xb + 28);

    float32x4_t m01 = vmaxq_f32(vabsq_f32(x0), vabsq_f32(x1));
    float32x4_t m23 = vmaxq_f32(vabsq_f32(x2), vabsq_f32(x3));
    float32x4_t m45 = vmaxq_f32(vabsq_f32(x4), vabsq_f32(x5));
    float32x4_t m67 = vmaxq_f32(vabsq_f32(x6), vabsq_f32(x7));
    float32x4_t vmax = vmaxq_f32(vmaxq_f32(m01, m23), vmaxq_f32(m45, m67));
    float amax = vmaxvq_f32(vmax);

    float d = amax > 0.0f ? amax / inv_qmax : 0.0f;
    float id = d > 0.0f ? 1.0f / d : 0.0f;
    out->d = d;

    /* Exact IEEE fmul + fcvtns (round-to-nearest-even) matching scalar lrintf(xb[j] * id). */
    int16x8_t q01 = vcombine_s16(vqmovn_s32(vcvtnq_s32_f32(vmulq_n_f32(x0, id))),
                                 vqmovn_s32(vcvtnq_s32_f32(vmulq_n_f32(x1, id))));
    int16x8_t q23 = vcombine_s16(vqmovn_s32(vcvtnq_s32_f32(vmulq_n_f32(x2, id))),
                                 vqmovn_s32(vcvtnq_s32_f32(vmulq_n_f32(x3, id))));
    int16x8_t q45 = vcombine_s16(vqmovn_s32(vcvtnq_s32_f32(vmulq_n_f32(x4, id))),
                                 vqmovn_s32(vcvtnq_s32_f32(vmulq_n_f32(x5, id))));
    int16x8_t q67 = vcombine_s16(vqmovn_s32(vcvtnq_s32_f32(vmulq_n_f32(x6, id))),
                                 vqmovn_s32(vcvtnq_s32_f32(vmulq_n_f32(x7, id))));

    int8x16_t lo = vcombine_s8(vqmovn_s16(q01), vqmovn_s16(q23));
    int8x16_t hi = vcombine_s8(vqmovn_s16(q45), vqmovn_s16(q67));
    int8x16_t vmin_v = vdupq_n_s8(qmin);
    lo = vmaxq_s8(lo, vmin_v);
    hi = vmaxq_s8(hi, vmin_v);
    if (qmax < 127) {
        int8x16_t vmax_v = vdupq_n_s8(qmax);
        lo = vminq_s8(lo, vmax_v);
        hi = vminq_s8(hi, vmax_v);
    }
    vst1q_s8(out->qs, lo);
    vst1q_s8(out->qs + 16, hi);
}
#endif

void quant_act_q8(const float *x, act_q8_0_t *q8, int K) {
    int nb = K / 32;
    for (int b = 0; b < nb; b++) {
        const float *xb = x + b * 32;
#if defined(__aarch64__)
        quant_act_block_neon(xb, &q8[b], 127.0f, -127, 127);
#else
        float amax = 0.0f;
        for (int j = 0; j < 32; j++) {
            float a = fabsf(xb[j]);
            if (a > amax) amax = a;
        }
        float d = amax > 0.0f ? amax / 127.0f : 0.0f;
        float id = d > 0.0f ? 1.0f / d : 0.0f;
        q8[b].d = d;
        for (int j = 0; j < 32; j++) {
            int v = (int)lrintf(xb[j] * id);
            if (v > 127) v = 127;
            if (v < -127) v = -127;
            q8[b].qs[j] = (int8_t)v;
        }
#endif
    }
}

void quant_act_q5(const float *x, act_q8_0_t *q5, int K) {
    int nb = K / 32;
    for (int b = 0; b < nb; b++) {
        const float *xb = x + b * 32;
#if defined(__aarch64__)
        quant_act_block_neon(xb, &q5[b], 31.0f, -31, 31);
#else
        float amax = 0.0f;
        for (int j = 0; j < 32; j++) {
            float a = fabsf(xb[j]);
            if (a > amax) amax = a;
        }
        float d = amax > 0.0f ? amax / 31.0f : 0.0f;
        float id = d > 0.0f ? 1.0f / d : 0.0f;
        q5[b].d = d;
        for (int j = 0; j < 32; j++) {
            int v = (int)lrintf(xb[j] * id);
            if (v > 31) v = 31;
            if (v < -31) v = -31;
            q5[b].qs[j] = (int8_t)v;
        }
#endif
    }
}

#if defined(__aarch64__)
#define BUILD_LUT16_GROUP(dst, va0, va1, va2, va3, z16, g) do { \
    int16x8_t d0_ = vdupq_laneq_s16((va0), (g)); \
    int16x8_t d1_ = vdupq_laneq_s16((va1), (g)); \
    int16x8_t d2_ = vdupq_laneq_s16((va2), (g)); \
    int16x8_t d3_ = vdupq_laneq_s16((va3), (g)); \
    int16x8_t t0_ = vtrn1q_s16((z16), d0_); \
    int16x8_t t1_ = vreinterpretq_s16_s32(vtrn1q_s32(vreinterpretq_s32_s16((z16)), vreinterpretq_s32_s16(d1_))); \
    int16x8_t t2_ = vreinterpretq_s16_s64(vtrn1q_s64(vreinterpretq_s64_s16((z16)), vreinterpretq_s64_s16(d2_))); \
    int16x8_t lo8_ = vaddq_s16(vaddq_s16(t0_, t1_), t2_); \
    int16x8_t hi8_ = vaddq_s16(lo8_, d3_); \
    uint8x16_t ulo_ = vreinterpretq_u8_s16(lo8_); \
    uint8x16_t uhi_ = vreinterpretq_u8_s16(hi8_); \
    vst1q_u8((dst)->lo, vuzp1q_u8(ulo_, uhi_)); \
    vst1q_u8((dst)->hi, vuzp2q_u8(ulo_, uhi_)); \
} while (0)

#define BUILD_LUT8_GROUP(dst, va0, va1, va2, va3, z8, g) do { \
    int8x16_t d0_ = vdupq_lane_s8((va0), (g)); \
    int8x16_t d1_ = vdupq_lane_s8((va1), (g)); \
    int8x16_t d2_ = vdupq_lane_s8((va2), (g)); \
    int8x16_t d3_ = vdupq_lane_s8((va3), (g)); \
    int8x16_t t0_ = vtrn1q_s8((z8), d0_); \
    int8x16_t t1_ = vreinterpretq_s8_s16(vtrn1q_s16(vreinterpretq_s16_s8((z8)), vreinterpretq_s16_s8(d1_))); \
    int8x16_t t2_ = vreinterpretq_s8_s32(vtrn1q_s32(vreinterpretq_s32_s8((z8)), vreinterpretq_s32_s8(d2_))); \
    int8x16_t t3_ = vreinterpretq_s8_s64(vtrn1q_s64(vreinterpretq_s64_s8((z8)), vreinterpretq_s64_s8(d3_))); \
    vst1q_s8((dst)->v, vaddq_s8(vaddq_s8(t0_, t1_), vaddq_s8(t2_, t3_))); \
} while (0)
#endif

void build_lut16(const act_q8_0_t *q8, lut16_t *l16, int32_t *bsum, int nb) {
#if defined(__aarch64__)
    const int16x8_t z16 = vdupq_n_s16(0);
    for (int b = 0; b < nb; b++) {
        const int8x8x4_t q4 = vld4_s8(q8[b].qs);
        const int16x8_t va0 = vmovl_s8(q4.val[0]);
        const int16x8_t va1 = vmovl_s8(q4.val[1]);
        const int16x8_t va2 = vmovl_s8(q4.val[2]);
        const int16x8_t va3 = vmovl_s8(q4.val[3]);
        bsum[b] = (int32_t)vaddvq_s16(vaddq_s16(vaddq_s16(va0, va1), vaddq_s16(va2, va3)));
        lut16_t *out = l16 + b * 8;
        BUILD_LUT16_GROUP(out + 0, va0, va1, va2, va3, z16, 0);
        BUILD_LUT16_GROUP(out + 1, va0, va1, va2, va3, z16, 1);
        BUILD_LUT16_GROUP(out + 2, va0, va1, va2, va3, z16, 2);
        BUILD_LUT16_GROUP(out + 3, va0, va1, va2, va3, z16, 3);
        BUILD_LUT16_GROUP(out + 4, va0, va1, va2, va3, z16, 4);
        BUILD_LUT16_GROUP(out + 5, va0, va1, va2, va3, z16, 5);
        BUILD_LUT16_GROUP(out + 6, va0, va1, va2, va3, z16, 6);
        BUILD_LUT16_GROUP(out + 7, va0, va1, va2, va3, z16, 7);
    }
#else
    for (int b = 0; b < nb; b++) {
        int32_t s = 0;
        for (int g = 0; g < 8; g++) {
            int16_t a0 = q8[b].qs[g * 4 + 0];
            int16_t a1 = q8[b].qs[g * 4 + 1];
            int16_t a2 = q8[b].qs[g * 4 + 2];
            int16_t a3 = q8[b].qs[g * 4 + 3];
            s += a0 + a1 + a2 + a3;
            for (int m = 0; m < 16; m++) {
                uint16_t u = (uint16_t)((m & 1 ? a0 : 0) + (m & 2 ? a1 : 0) +
                                        (m & 4 ? a2 : 0) + (m & 8 ? a3 : 0));
                l16[b * 8 + g].lo[m] = (uint8_t)(u & 0xFFu);
                l16[b * 8 + g].hi[m] = (uint8_t)(u >> 8);
            }
        }
        bsum[b] = s;
    }
#endif
}

void build_lut8(const act_q8_0_t *q5, lut8_t *l8, int32_t *bsum5, int nb) {
#if defined(__aarch64__)
    const int8x16_t z8 = vdupq_n_s8(0);
    for (int b = 0; b < nb; b++) {
        const int8x8x4_t q4 = vld4_s8(q5[b].qs);
        const int8x8_t s01 = vadd_s8(q4.val[0], q4.val[1]);
        const int8x8_t s23 = vadd_s8(q4.val[2], q4.val[3]);
        bsum5[b] = (int32_t)vaddvq_s16(vaddl_s8(s01, s23));
        lut8_t *out = l8 + b * 8;
        BUILD_LUT8_GROUP(out + 0, q4.val[0], q4.val[1], q4.val[2], q4.val[3], z8, 0);
        BUILD_LUT8_GROUP(out + 1, q4.val[0], q4.val[1], q4.val[2], q4.val[3], z8, 1);
        BUILD_LUT8_GROUP(out + 2, q4.val[0], q4.val[1], q4.val[2], q4.val[3], z8, 2);
        BUILD_LUT8_GROUP(out + 3, q4.val[0], q4.val[1], q4.val[2], q4.val[3], z8, 3);
        BUILD_LUT8_GROUP(out + 4, q4.val[0], q4.val[1], q4.val[2], q4.val[3], z8, 4);
        BUILD_LUT8_GROUP(out + 5, q4.val[0], q4.val[1], q4.val[2], q4.val[3], z8, 5);
        BUILD_LUT8_GROUP(out + 6, q4.val[0], q4.val[1], q4.val[2], q4.val[3], z8, 6);
        BUILD_LUT8_GROUP(out + 7, q4.val[0], q4.val[1], q4.val[2], q4.val[3], z8, 7);
    }
#else
    for (int b = 0; b < nb; b++) {
        int32_t s = 0;
        for (int g = 0; g < 8; g++) {
            int8_t a0 = q5[b].qs[g * 4 + 0];
            int8_t a1 = q5[b].qs[g * 4 + 1];
            int8_t a2 = q5[b].qs[g * 4 + 2];
            int8_t a3 = q5[b].qs[g * 4 + 3];
            s += a0 + a1 + a2 + a3;
            for (int m = 0; m < 16; m++) {
                l8[b * 8 + g].v[m] = (int8_t)((m & 1 ? a0 : 0) + (m & 2 ? a1 : 0) +
                                              (m & 4 ? a2 : 0) + (m & 8 ? a3 : 0));
            }
        }
        bsum5[b] = s;
    }
#endif
}

void quant_act_batch_transpose(const float *xb, int B, int K, int row_stride, int act_mode, int8_t *xt_buf, float *xd_buf) {
    int nb = K / 32;
    int ng = (B + 7) / 8;
    float inv_qmax = (act_mode == 1) ? 31.0f : 127.0f;
    int8_t qmin = (act_mode == 1) ? -31 : -127;
    int8_t qmax = (act_mode == 1) ? 31 : 127;
    /* Layout: [nb][ng][32][8], where ng = (B + 7) / 8.
     * For B <= 8, ng == 1 so layout is identical to [nb][32][8]. */
    if (ng == 1) {
        if (B < 8) {
            memset(xt_buf, 0, (size_t)K * 8u);
            memset(xd_buf, 0, 8u * (size_t)nb * sizeof(float));
        }
        for (int t = 0; t < B; t++) {
            const float *xt = xb + (size_t)t * (size_t)row_stride;
            for (int b = 0; b < nb; b++) {
                const float *src = xt + (size_t)b * 32u;
                act_q8_0_t tmp;
#if defined(__aarch64__)
                quant_act_block_neon(src, &tmp, inv_qmax, qmin, qmax);
#else
                float amax = 0.0f;
                for (int j = 0; j < 32; j++) {
                    float a = fabsf(src[j]);
                    if (a > amax) amax = a;
                }
                float d = amax > 0.0f ? amax / inv_qmax : 0.0f;
                float id = d > 0.0f ? 1.0f / d : 0.0f;
                tmp.d = d;
                for (int j = 0; j < 32; j++) {
                    int v = (int)lrintf(src[j] * id);
                    if (v > (int)qmax) v = (int)qmax;
                    if (v < (int)qmin) v = (int)qmin;
                    tmp.qs[j] = (int8_t)v;
                }
#endif
                xd_buf[(size_t)t * (size_t)nb + (size_t)b] = tmp.d;
                int8_t *dst = xt_buf + (size_t)b * 256u + (size_t)t;
                for (int j = 0; j < 32; j++) {
                    dst[(size_t)j * 8u] = tmp.qs[j];
                }
            }
        }
        return;
    }

    if (B < ng * 8) {
        memset(xt_buf, 0, (size_t)nb * (size_t)ng * 256u);
        memset(xd_buf, 0, (size_t)(ng * 8) * (size_t)nb * sizeof(float));
    }
    for (int tg = 0; tg < ng; tg++) {
        int t0 = tg * 8;
        int tn = B - t0;
        if (tn > 8) tn = 8;
        for (int b = 0; b < nb; b++) {
            int8_t rows[8][32] __attribute__((aligned(16)));
            for (int i = 0; i < tn; i++) {
                int t = t0 + i;
                const float *src = xb + (size_t)t * (size_t)row_stride + (size_t)b * 32u;
                act_q8_0_t tmp;
#if defined(__aarch64__)
                quant_act_block_neon(src, &tmp, inv_qmax, qmin, qmax);
                memcpy(rows[i], tmp.qs, 32u);
#else
                float amax = 0.0f;
                for (int j = 0; j < 32; j++) {
                    float a = fabsf(src[j]);
                    if (a > amax) amax = a;
                }
                float d = amax > 0.0f ? amax / inv_qmax : 0.0f;
                float id = d > 0.0f ? 1.0f / d : 0.0f;
                tmp.d = d;
                for (int j = 0; j < 32; j++) {
                    int v = (int)lrintf(src[j] * id);
                    if (v > (int)qmax) v = (int)qmax;
                    if (v < (int)qmin) v = (int)qmin;
                    rows[i][j] = (int8_t)v;
                }
#endif
                xd_buf[(size_t)t * (size_t)nb + (size_t)b] = tmp.d;
            }
            for (int i = tn; i < 8; i++) {
                memset(rows[i], 0, 32u);
            }
            int8_t *dst_blk = xt_buf + ((size_t)b * (size_t)ng + (size_t)tg) * 256u;
#if defined(__aarch64__)
            for (int c = 0; c < 4; c++) {
                int8x8_t a0 = vld1_s8(rows[0] + c * 8), a1 = vld1_s8(rows[1] + c * 8);
                int8x8_t a2 = vld1_s8(rows[2] + c * 8), a3 = vld1_s8(rows[3] + c * 8);
                int8x8_t a4 = vld1_s8(rows[4] + c * 8), a5 = vld1_s8(rows[5] + c * 8);
                int8x8_t a6 = vld1_s8(rows[6] + c * 8), a7 = vld1_s8(rows[7] + c * 8);
                int8x8x2_t t01 = vtrn_s8(a0, a1), t23 = vtrn_s8(a2, a3);
                int8x8x2_t t45 = vtrn_s8(a4, a5), t67 = vtrn_s8(a6, a7);
                int16x4x2_t s02 = vtrn_s16(vreinterpret_s16_s8(t01.val[0]), vreinterpret_s16_s8(t23.val[0]));
                int16x4x2_t s13 = vtrn_s16(vreinterpret_s16_s8(t01.val[1]), vreinterpret_s16_s8(t23.val[1]));
                int16x4x2_t s46 = vtrn_s16(vreinterpret_s16_s8(t45.val[0]), vreinterpret_s16_s8(t67.val[0]));
                int16x4x2_t s57 = vtrn_s16(vreinterpret_s16_s8(t45.val[1]), vreinterpret_s16_s8(t67.val[1]));
                int32x2x2_t u04 = vtrn_s32(vreinterpret_s32_s16(s02.val[0]), vreinterpret_s32_s16(s46.val[0]));
                int32x2x2_t u15 = vtrn_s32(vreinterpret_s32_s16(s13.val[0]), vreinterpret_s32_s16(s57.val[0]));
                int32x2x2_t u26 = vtrn_s32(vreinterpret_s32_s16(s02.val[1]), vreinterpret_s32_s16(s46.val[1]));
                int32x2x2_t u37 = vtrn_s32(vreinterpret_s32_s16(s13.val[1]), vreinterpret_s32_s16(s57.val[1]));
                int8_t *dst = dst_blk + (size_t)c * 64u;
                vst1_s8(dst + 0,  vreinterpret_s8_s32(u04.val[0]));
                vst1_s8(dst + 8,  vreinterpret_s8_s32(u15.val[0]));
                vst1_s8(dst + 16, vreinterpret_s8_s32(u26.val[0]));
                vst1_s8(dst + 24, vreinterpret_s8_s32(u37.val[0]));
                vst1_s8(dst + 32, vreinterpret_s8_s32(u04.val[1]));
                vst1_s8(dst + 40, vreinterpret_s8_s32(u15.val[1]));
                vst1_s8(dst + 48, vreinterpret_s8_s32(u26.val[1]));
                vst1_s8(dst + 56, vreinterpret_s8_s32(u37.val[1]));
            }
#else
            for (int j = 0; j < 32; j++) {
                for (int i = 0; i < 8; i++) {
                    dst_blk[(size_t)j * 8u + (size_t)i] = rows[i][j];
                }
            }
#endif
        }
    }
}

#if defined(__aarch64__)

/* 0: Q4_0_TBL_NVZ (exact Q8_0 activation, 2-LUT ARMv8.0 T-MAC) */
void gemv_q4_tbl_nvz(const uint8_t *w, const act_q8_0_t *x, const lut16_t *luts, const int32_t *bsum, float *y, int r0, int r1, int K) {
    const int nb = K / 32;
    const uint8x8_t m0f = vdup_n_u8(0x0F);
    for (int r = r0; r < r1; r += 16) {
        const uint8_t *tbase = w + (size_t)(r / 16) * nb * Q4_TILE_B;
        float32x4_t fs0 = vdupq_n_f32(0), fs1 = vdupq_n_f32(0), fs2 = vdupq_n_f32(0), fs3 = vdupq_n_f32(0);
        for (int b = 0; b < nb; b++) {
            const uint8_t *tp = tbase + (size_t)b * Q4_TILE_B;
            __builtin_prefetch(tp + Q4_TILE_B * 2, 0, 0);
            const uint16_t *dw = (const uint16_t *)tp;
            const uint8_t *bp = tp + 32;
            uint16x8_t b0l_u = vdupq_n_u16(0), b0h_u = vdupq_n_u16(0), b1l_u = vdupq_n_u16(0), b1h_u = vdupq_n_u16(0);
            uint16x8_t b2l_u = vdupq_n_u16(0), b2h_u = vdupq_n_u16(0), b3l_u = vdupq_n_u16(0), b3h_u = vdupq_n_u16(0);
            int16x8_t  b0l_s = vdupq_n_s16(0), b0h_s = vdupq_n_s16(0), b1l_s = vdupq_n_s16(0), b1h_s = vdupq_n_s16(0);
            int16x8_t  b2l_s = vdupq_n_s16(0), b2h_s = vdupq_n_s16(0), b3l_s = vdupq_n_s16(0), b3h_s = vdupq_n_s16(0);
            for (int g = 0; g < 8; g++) {
                const uint8x16_t llo = vld1q_u8(luts[b * 8 + g].lo);
                const uint8x16_t lhi = vld1q_u8(luts[b * 8 + g].hi);
                uint8x8_t idx; uint8x16_t i16, vl, vh;
                idx = vld1_u8(bp + 0);  i16 = vcombine_u8(vand_u8(idx, m0f), vshr_n_u8(idx, 4)); vl = vqtbl1q_u8(llo, i16); vh = vqtbl1q_u8(lhi, i16); b0l_u = vaddw_u8(b0l_u, vget_low_u8(vl)); b0h_u = vaddw_u8(b0h_u, vget_high_u8(vl)); b0l_s = vaddw_s8(b0l_s, vget_low_s8(vreinterpretq_s8_u8(vh))); b0h_s = vaddw_s8(b0h_s, vget_high_s8(vreinterpretq_s8_u8(vh)));
                idx = vld1_u8(bp + 8);  i16 = vcombine_u8(vand_u8(idx, m0f), vshr_n_u8(idx, 4)); vl = vqtbl1q_u8(llo, i16); vh = vqtbl1q_u8(lhi, i16); b1l_u = vaddw_u8(b1l_u, vget_low_u8(vl)); b1h_u = vaddw_u8(b1h_u, vget_high_u8(vl)); b1l_s = vaddw_s8(b1l_s, vget_low_s8(vreinterpretq_s8_u8(vh))); b1h_s = vaddw_s8(b1h_s, vget_high_s8(vreinterpretq_s8_u8(vh)));
                idx = vld1_u8(bp + 16); i16 = vcombine_u8(vand_u8(idx, m0f), vshr_n_u8(idx, 4)); vl = vqtbl1q_u8(llo, i16); vh = vqtbl1q_u8(lhi, i16); b2l_u = vaddw_u8(b2l_u, vget_low_u8(vl)); b2h_u = vaddw_u8(b2h_u, vget_high_u8(vl)); b2l_s = vaddw_s8(b2l_s, vget_low_s8(vreinterpretq_s8_u8(vh))); b2h_s = vaddw_s8(b2h_s, vget_high_s8(vreinterpretq_s8_u8(vh)));
                idx = vld1_u8(bp + 24); i16 = vcombine_u8(vand_u8(idx, m0f), vshr_n_u8(idx, 4)); vl = vqtbl1q_u8(llo, i16); vh = vqtbl1q_u8(lhi, i16); b3l_u = vaddw_u8(b3l_u, vget_low_u8(vl)); b3h_u = vaddw_u8(b3h_u, vget_high_u8(vl)); b3l_s = vaddw_s8(b3l_s, vget_low_s8(vreinterpretq_s8_u8(vh))); b3h_s = vaddw_s8(b3h_s, vget_high_s8(vreinterpretq_s8_u8(vh)));
                bp += 32;
            }
            uint16x8_t sl_u = vaddq_u16(vaddq_u16(b0l_u, vshlq_n_u16(b1l_u, 1)), vaddq_u16(vshlq_n_u16(b2l_u, 2), vshlq_n_u16(b3l_u, 3)));
            int16x8_t  sl_s = vaddq_s16(vaddq_s16(b0l_s, vshlq_n_s16(b1l_s, 1)), vaddq_s16(vshlq_n_s16(b2l_s, 2), vshlq_n_s16(b3l_s, 3)));
            uint16x8_t sh_u = vaddq_u16(vaddq_u16(b0h_u, vshlq_n_u16(b1h_u, 1)), vaddq_u16(vshlq_n_u16(b2h_u, 2), vshlq_n_u16(b3h_u, 3)));
            int16x8_t  sh_s = vaddq_s16(vaddq_s16(b0h_s, vshlq_n_s16(b1h_s, 1)), vaddq_s16(vshlq_n_s16(b2h_s, 2), vshlq_n_s16(b3h_s, 3)));
            int32x4_t bias = vdupq_n_s32(bsum[b] * 8);
            int32x4_t i0 = vsubq_s32(vaddq_s32(vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(sl_u))),  vshll_n_s16(vget_low_s16(sl_s),  8)), bias);
            int32x4_t i1 = vsubq_s32(vaddq_s32(vreinterpretq_s32_u32(vmovl_u16(vget_high_u16(sl_u))), vshll_n_s16(vget_high_s16(sl_s), 8)), bias);
            int32x4_t i2 = vsubq_s32(vaddq_s32(vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(sh_u))),  vshll_n_s16(vget_low_s16(sh_s),  8)), bias);
            int32x4_t i3 = vsubq_s32(vaddq_s32(vreinterpretq_s32_u32(vmovl_u16(vget_high_u16(sh_u))), vshll_n_s16(vget_high_s16(sh_s), 8)), bias);
            float dx = x[b].d;
            fs0 = vmlaq_n_f32(fs0, vmulq_f32(vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(dw + 0))),  vcvtq_f32_s32(i0)), dx);
            fs1 = vmlaq_n_f32(fs1, vmulq_f32(vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(dw + 4))),  vcvtq_f32_s32(i1)), dx);
            fs2 = vmlaq_n_f32(fs2, vmulq_f32(vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(dw + 8))),  vcvtq_f32_s32(i2)), dx);
            fs3 = vmlaq_n_f32(fs3, vmulq_f32(vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(dw + 12))), vcvtq_f32_s32(i3)), dx);
        }
        vst1q_f32(y + r, fs0);
        vst1q_f32(y + r + 4, fs1);
        vst1q_f32(y + r + 8, fs2);
        vst1q_f32(y + r + 12, fs3);
    }
}

/* 1: Q4_0_TBL_S8 (5-bit activation, 1-LUT ARMv8.0 T-MAC) */
void gemv_q4_tbl_s8(const uint8_t *w, const act_q8_0_t *q5, const lut8_t *l8, const int32_t *bsum5, float *y, int r0, int r1, int K) {
    const int nb = K / 32;
    const uint8x8_t m0f = vdup_n_u8(0x0F);
    for (int r = r0; r < r1; r += 16) {
        const uint8_t *tbase = w + (size_t)(r / 16) * nb * Q4_TILE_B;
        float32x4_t fs0 = vdupq_n_f32(0), fs1 = vdupq_n_f32(0), fs2 = vdupq_n_f32(0), fs3 = vdupq_n_f32(0);
        for (int b = 0; b < nb; b++) {
            const uint8_t *tp = tbase + (size_t)b * Q4_TILE_B;
            __builtin_prefetch(tp + Q4_TILE_B * 2, 0, 0);
            const uint16_t *dw = (const uint16_t *)tp;
            const uint8_t *bp = tp + 32;
            int16x8_t b0l = vdupq_n_s16(0), b0h = vdupq_n_s16(0), b1l = vdupq_n_s16(0), b1h = vdupq_n_s16(0);
            int16x8_t b2l = vdupq_n_s16(0), b2h = vdupq_n_s16(0), b3l = vdupq_n_s16(0), b3h = vdupq_n_s16(0);
            for (int g = 0; g < 8; g++) {
                const int8x16_t lut = vld1q_s8(l8[b * 8 + g].v);
                uint8x8_t idx; uint8x16_t i16; int8x16_t v;
                idx = vld1_u8(bp + 0);  i16 = vcombine_u8(vand_u8(idx, m0f), vshr_n_u8(idx, 4)); v = vqtbl1q_s8(lut, i16); b0l = vaddw_s8(b0l, vget_low_s8(v)); b0h = vaddw_s8(b0h, vget_high_s8(v));
                idx = vld1_u8(bp + 8);  i16 = vcombine_u8(vand_u8(idx, m0f), vshr_n_u8(idx, 4)); v = vqtbl1q_s8(lut, i16); b1l = vaddw_s8(b1l, vget_low_s8(v)); b1h = vaddw_s8(b1h, vget_high_s8(v));
                idx = vld1_u8(bp + 16); i16 = vcombine_u8(vand_u8(idx, m0f), vshr_n_u8(idx, 4)); v = vqtbl1q_s8(lut, i16); b2l = vaddw_s8(b2l, vget_low_s8(v)); b2h = vaddw_s8(b2h, vget_high_s8(v));
                idx = vld1_u8(bp + 24); i16 = vcombine_u8(vand_u8(idx, m0f), vshr_n_u8(idx, 4)); v = vqtbl1q_s8(lut, i16); b3l = vaddw_s8(b3l, vget_low_s8(v)); b3h = vaddw_s8(b3h, vget_high_s8(v));
                bp += 32;
            }
            int16x8_t bias = vdupq_n_s16((int16_t)(bsum5[b] * 8));
            int16x8_t al = vsubq_s16(vaddq_s16(vaddq_s16(b0l, vshlq_n_s16(b1l, 1)), vaddq_s16(vshlq_n_s16(b2l, 2), vshlq_n_s16(b3l, 3))), bias);
            int16x8_t ah = vsubq_s16(vaddq_s16(vaddq_s16(b0h, vshlq_n_s16(b1h, 1)), vaddq_s16(vshlq_n_s16(b2h, 2), vshlq_n_s16(b3h, 3))), bias);
            float dx = q5[b].d;
            fs0 = vmlaq_n_f32(fs0, vmulq_f32(vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(dw + 0))),  vcvtq_f32_s32(vmovl_s16(vget_low_s16(al)))),  dx);
            fs1 = vmlaq_n_f32(fs1, vmulq_f32(vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(dw + 4))),  vcvtq_f32_s32(vmovl_s16(vget_high_s16(al)))), dx);
            fs2 = vmlaq_n_f32(fs2, vmulq_f32(vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(dw + 8))),  vcvtq_f32_s32(vmovl_s16(vget_low_s16(ah)))),  dx);
            fs3 = vmlaq_n_f32(fs3, vmulq_f32(vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(dw + 12))), vcvtq_f32_s32(vmovl_s16(vget_high_s16(ah)))), dx);
        }
        vst1q_f32(y + r, fs0);
        vst1q_f32(y + r + 4, fs1);
        vst1q_f32(y + r + 8, fs2);
        vst1q_f32(y + r + 12, fs3);
    }
}

/* 1b: Q4_0_TBL_S8_B4 (5-bit activation, 1-LUT ARMv8.0 T-MAC batched B=2..4).
 * Loads & splits each 4-bit weight bitplane index ONCE per g and reuses it across
 * all B tokens with zero stack spills inside the g loop:
 *   - B=2,3,4 fold bitplane weights (1,2,4,8) directly via saddw + smlal/smlal2 into
 *     only 2 int16x8 accumulators per token (max |sum|=14880, |sum-bias|<=22816 <= 32767).
 *   - B=2 keeps all 8 float32x4 accumulators in registers (zero fs[][] stack traffic;
 *     -13.2% faster than 16-acc saddw+fs[][] on Cortex-A53!).
 * Bit-for-bit identical to running gemv_q4_tbl_s8 independently on each token! */
static inline void gemm_q4_tbl_s8_b2_neon(
    const uint8_t *w,
    const act_q8_0_t *xq_b,
    const lut8_t *l8_b,
    const int32_t *bsum_b,
    float *y,
    int r0,
    int r1,
    int N,
    int K
) {
    const int nb = K / 32;
    const size_t l_stride = (size_t)nb * 8u;
    const uint8x8_t m0f = vdup_n_u8(0x0F);
    const int8x16_t c2q = vdupq_n_s8(2);
    const int8x16_t c4q = vdupq_n_s8(4);
    const int8x16_t c8q = vdupq_n_s8(8);

    for (int r = r0; r < r1; r += 16) {
        const uint8_t *tbase = w + (size_t)(r / 16) * (size_t)nb * Q4_TILE_B;
        float32x4_t f00 = vdupq_n_f32(0), f01 = f00, f02 = f00, f03 = f00;
        float32x4_t f10 = f00, f11 = f00, f12 = f00, f13 = f00;

        for (int b = 0; b < nb; b++) {
            const uint8_t *tp = tbase + (size_t)b * Q4_TILE_B;
            __builtin_prefetch(tp + Q4_TILE_B * 2, 0, 0);
            const uint16_t *dw = (const uint16_t *)tp;
            const uint8_t *bp = tp + 32;
            const lut8_t *lt0 = l8_b + (size_t)b * 8u;
            const lut8_t *lt1 = lt0 + l_stride;

            int16x8_t al0 = vdupq_n_s16(0), ah0 = al0;
            int16x8_t al1 = al0, ah1 = al0;

            for (int g = 0; g < 8; g++) {
                uint8x8_t r0b = vld1_u8(bp + 0);
                uint8x8_t r1b = vld1_u8(bp + 8);
                uint8x8_t r2b = vld1_u8(bp + 16);
                uint8x8_t r3b = vld1_u8(bp + 24);
                bp += 32;
                uint8x16_t i0 = vcombine_u8(vand_u8(r0b, m0f), vshr_n_u8(r0b, 4));
                uint8x16_t i1 = vcombine_u8(vand_u8(r1b, m0f), vshr_n_u8(r1b, 4));
                uint8x16_t i2 = vcombine_u8(vand_u8(r2b, m0f), vshr_n_u8(r2b, 4));
                uint8x16_t i3 = vcombine_u8(vand_u8(r3b, m0f), vshr_n_u8(r3b, 4));

                const int8x16_t lut0 = vld1q_s8(lt0[g].v);
                int8x16_t v0 = vqtbl1q_s8(lut0, i0);
                int8x16_t v1 = vqtbl1q_s8(lut0, i1);
                int8x16_t v2 = vqtbl1q_s8(lut0, i2);
                int8x16_t v3 = vqtbl1q_s8(lut0, i3);
                al0 = vaddw_s8(al0, vget_low_s8(v0));
                ah0 = vaddw_high_s8(ah0, v0);
                al0 = vmlal_s8(al0, vget_low_s8(v1), vget_low_s8(c2q));
                ah0 = vmlal_high_s8(ah0, v1, c2q);
                al0 = vmlal_s8(al0, vget_low_s8(v2), vget_low_s8(c4q));
                ah0 = vmlal_high_s8(ah0, v2, c4q);
                al0 = vmlal_s8(al0, vget_low_s8(v3), vget_low_s8(c8q));
                ah0 = vmlal_high_s8(ah0, v3, c8q);

                const int8x16_t lut1 = vld1q_s8(lt1[g].v);
                v0 = vqtbl1q_s8(lut1, i0);
                v1 = vqtbl1q_s8(lut1, i1);
                v2 = vqtbl1q_s8(lut1, i2);
                v3 = vqtbl1q_s8(lut1, i3);
                al1 = vaddw_s8(al1, vget_low_s8(v0));
                ah1 = vaddw_high_s8(ah1, v0);
                al1 = vmlal_s8(al1, vget_low_s8(v1), vget_low_s8(c2q));
                ah1 = vmlal_high_s8(ah1, v1, c2q);
                al1 = vmlal_s8(al1, vget_low_s8(v2), vget_low_s8(c4q));
                ah1 = vmlal_high_s8(ah1, v2, c4q);
                al1 = vmlal_s8(al1, vget_low_s8(v3), vget_low_s8(c8q));
                ah1 = vmlal_high_s8(ah1, v3, c8q);
            }

            float32x4_t dw0 = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(dw + 0)));
            float32x4_t dw1 = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(dw + 4)));
            float32x4_t dw2 = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(dw + 8)));
            float32x4_t dw3 = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(dw + 12)));

            int16x8_t bias0 = vdupq_n_s16((int16_t)(bsum_b[b] * 8));
            int16x8_t s0l = vsubq_s16(al0, bias0);
            int16x8_t s0h = vsubq_s16(ah0, bias0);
            float dx0 = xq_b[b].d;
            f00 = vmlaq_n_f32(f00, vmulq_f32(dw0, vcvtq_f32_s32(vmovl_s16(vget_low_s16(s0l)))),  dx0);
            f01 = vmlaq_n_f32(f01, vmulq_f32(dw1, vcvtq_f32_s32(vmovl_s16(vget_high_s16(s0l)))), dx0);
            f02 = vmlaq_n_f32(f02, vmulq_f32(dw2, vcvtq_f32_s32(vmovl_s16(vget_low_s16(s0h)))),  dx0);
            f03 = vmlaq_n_f32(f03, vmulq_f32(dw3, vcvtq_f32_s32(vmovl_s16(vget_high_s16(s0h)))), dx0);

            int16x8_t bias1 = vdupq_n_s16((int16_t)(bsum_b[nb + b] * 8));
            int16x8_t s1l = vsubq_s16(al1, bias1);
            int16x8_t s1h = vsubq_s16(ah1, bias1);
            float dx1 = xq_b[nb + b].d;
            f10 = vmlaq_n_f32(f10, vmulq_f32(dw0, vcvtq_f32_s32(vmovl_s16(vget_low_s16(s1l)))),  dx1);
            f11 = vmlaq_n_f32(f11, vmulq_f32(dw1, vcvtq_f32_s32(vmovl_s16(vget_high_s16(s1l)))), dx1);
            f12 = vmlaq_n_f32(f12, vmulq_f32(dw2, vcvtq_f32_s32(vmovl_s16(vget_low_s16(s1h)))),  dx1);
            f13 = vmlaq_n_f32(f13, vmulq_f32(dw3, vcvtq_f32_s32(vmovl_s16(vget_high_s16(s1h)))), dx1);
        }
        vst1q_f32(y + r + 0,      f00);
        vst1q_f32(y + r + 4,      f01);
        vst1q_f32(y + r + 8,      f02);
        vst1q_f32(y + r + 12,     f03);
        vst1q_f32(y + N + r + 0,  f10);
        vst1q_f32(y + N + r + 4,  f11);
        vst1q_f32(y + N + r + 8,  f12);
        vst1q_f32(y + N + r + 12, f13);
    }
}

#define TMAC_Q4_S8_ACC_TOK(al_, ah_, lt_, i0_, i1_, i2_, i3_, c2q_, c4q_, c8q_) do { \
    const int8x16_t lut_ = vld1q_s8((lt_).v);                                        \
    int8x16_t v0_ = vqtbl1q_s8(lut_, (i0_));                                         \
    int8x16_t v1_ = vqtbl1q_s8(lut_, (i1_));                                         \
    int8x16_t v2_ = vqtbl1q_s8(lut_, (i2_));                                         \
    int8x16_t v3_ = vqtbl1q_s8(lut_, (i3_));                                         \
    (al_) = vaddw_s8((al_), vget_low_s8(v0_));                                       \
    (ah_) = vaddw_high_s8((ah_), v0_);                                               \
    (al_) = vmlal_s8((al_), vget_low_s8(v1_), vget_low_s8(c2q_));                    \
    (ah_) = vmlal_high_s8((ah_), v1_, (c2q_));                                       \
    (al_) = vmlal_s8((al_), vget_low_s8(v2_), vget_low_s8(c4q_));                    \
    (ah_) = vmlal_high_s8((ah_), v2_, (c4q_));                                       \
    (al_) = vmlal_s8((al_), vget_low_s8(v3_), vget_low_s8(c8q_));                    \
    (ah_) = vmlal_high_s8((ah_), v3_, (c8q_));                                       \
} while (0)

static inline void gemm_q4_tbl_s8_b3_neon(
    const uint8_t *w,
    const act_q8_0_t *xq_b,
    const lut8_t *l8_b,
    const int32_t *bsum_b,
    float *y,
    int r0,
    int r1,
    int N,
    int K
) {
    const int nb = K / 32;
    const size_t l_stride = (size_t)nb * 8u;
    const uint8x8_t m0f = vdup_n_u8(0x0F);
    const int8x16_t c2q = vdupq_n_s8(2);
    const int8x16_t c4q = vdupq_n_s8(4);
    const int8x16_t c8q = vdupq_n_s8(8);

    for (int r = r0; r < r1; r += 16) {
        const uint8_t *tbase = w + (size_t)(r / 16) * (size_t)nb * Q4_TILE_B;
        float fs[3][16];
        memset(fs, 0, sizeof(fs));

        for (int b = 0; b < nb; b++) {
            const uint8_t *tp = tbase + (size_t)b * Q4_TILE_B;
            __builtin_prefetch(tp + Q4_TILE_B * 2, 0, 0);
            const uint16_t *dw = (const uint16_t *)tp;
            const uint8_t *bp = tp + 32;
            const lut8_t *lt0 = l8_b + (size_t)b * 8u;
            const lut8_t *lt1 = lt0 + l_stride;
            const lut8_t *lt2 = lt1 + l_stride;

            int16x8_t al0 = vdupq_n_s16(0), ah0 = vdupq_n_s16(0);
            int16x8_t al1 = vdupq_n_s16(0), ah1 = vdupq_n_s16(0);
            int16x8_t al2 = vdupq_n_s16(0), ah2 = vdupq_n_s16(0);

            for (int g = 0; g < 8; g++) {
                uint8x8_t r0b = vld1_u8(bp + 0);
                uint8x8_t r1b = vld1_u8(bp + 8);
                uint8x8_t r2b = vld1_u8(bp + 16);
                uint8x8_t r3b = vld1_u8(bp + 24);
                bp += 32;
                uint8x16_t i0 = vcombine_u8(vand_u8(r0b, m0f), vshr_n_u8(r0b, 4));
                uint8x16_t i1 = vcombine_u8(vand_u8(r1b, m0f), vshr_n_u8(r1b, 4));
                uint8x16_t i2 = vcombine_u8(vand_u8(r2b, m0f), vshr_n_u8(r2b, 4));
                uint8x16_t i3 = vcombine_u8(vand_u8(r3b, m0f), vshr_n_u8(r3b, 4));

                TMAC_Q4_S8_ACC_TOK(al0, ah0, lt0[g], i0, i1, i2, i3, c2q, c4q, c8q);
                TMAC_Q4_S8_ACC_TOK(al1, ah1, lt1[g], i0, i1, i2, i3, c2q, c4q, c8q);
                TMAC_Q4_S8_ACC_TOK(al2, ah2, lt2[g], i0, i1, i2, i3, c2q, c4q, c8q);
            }

            float32x4_t dw0 = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(dw + 0)));
            float32x4_t dw1 = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(dw + 4)));
            float32x4_t dw2 = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(dw + 8)));
            float32x4_t dw3 = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(dw + 12)));

            const int16x8_t als[3] = { al0, al1, al2 };
            const int16x8_t ahs[3] = { ah0, ah1, ah2 };
            for (int t = 0; t < 3; t++) {
                int16x8_t bias = vdupq_n_s16((int16_t)(bsum_b[(size_t)t * (size_t)nb + (size_t)b] * 8));
                int16x8_t sl = vsubq_s16(als[t], bias);
                int16x8_t sh = vsubq_s16(ahs[t], bias);
                float dx = xq_b[(size_t)t * (size_t)nb + (size_t)b].d;
                float *ft = fs[t];
                vst1q_f32(ft + 0,  vmlaq_n_f32(vld1q_f32(ft + 0),  vmulq_f32(dw0, vcvtq_f32_s32(vmovl_s16(vget_low_s16(sl)))),  dx));
                vst1q_f32(ft + 4,  vmlaq_n_f32(vld1q_f32(ft + 4),  vmulq_f32(dw1, vcvtq_f32_s32(vmovl_s16(vget_high_s16(sl)))), dx));
                vst1q_f32(ft + 8,  vmlaq_n_f32(vld1q_f32(ft + 8),  vmulq_f32(dw2, vcvtq_f32_s32(vmovl_s16(vget_low_s16(sh)))),  dx));
                vst1q_f32(ft + 12, vmlaq_n_f32(vld1q_f32(ft + 12), vmulq_f32(dw3, vcvtq_f32_s32(vmovl_s16(vget_high_s16(sh)))), dx));
            }
        }
        for (int t = 0; t < 3; t++) {
            float *yt = y + (size_t)t * (size_t)N + (size_t)r;
            vst1q_f32(yt + 0,  vld1q_f32(fs[t] + 0));
            vst1q_f32(yt + 4,  vld1q_f32(fs[t] + 4));
            vst1q_f32(yt + 8,  vld1q_f32(fs[t] + 8));
            vst1q_f32(yt + 12, vld1q_f32(fs[t] + 12));
        }
    }
}

static void gemm_q4_tbl_s8_b4_neon(
    const uint8_t *w,
    const act_q8_0_t *xq_b,
    const lut8_t *l8_b,
    const int32_t *bsum_b,
    float *y,
    int r0,
    int r1,
    int N,
    int K
) {
    const int nb = K / 32;
    const size_t l_stride = (size_t)nb * 8u;
    const uint8x8_t m0f = vdup_n_u8(0x0F);
    const int8x16_t c2q = vdupq_n_s8(2);
    const int8x16_t c4q = vdupq_n_s8(4);
    const int8x16_t c8q = vdupq_n_s8(8);

    for (int r = r0; r < r1; r += 16) {
        const uint8_t *tbase = w + (size_t)(r / 16) * (size_t)nb * Q4_TILE_B;
        float fs[4][16];
        memset(fs, 0, sizeof(fs));

        for (int b = 0; b < nb; b++) {
            const uint8_t *tp = tbase + (size_t)b * Q4_TILE_B;
            __builtin_prefetch(tp + Q4_TILE_B * 2, 0, 0);
            const uint16_t *dw = (const uint16_t *)tp;
            const uint8_t *bp = tp + 32;
            const lut8_t *lt0 = l8_b + (size_t)b * 8u;
            const lut8_t *lt1 = lt0 + l_stride;
            const lut8_t *lt2 = lt1 + l_stride;
            const lut8_t *lt3 = lt2 + l_stride;

            int16x8_t al0 = vdupq_n_s16(0), ah0 = vdupq_n_s16(0);
            int16x8_t al1 = vdupq_n_s16(0), ah1 = vdupq_n_s16(0);
            int16x8_t al2 = vdupq_n_s16(0), ah2 = vdupq_n_s16(0);
            int16x8_t al3 = vdupq_n_s16(0), ah3 = vdupq_n_s16(0);

            for (int g = 0; g < 8; g++) {
                uint8x8_t r0b = vld1_u8(bp + 0);
                uint8x8_t r1b = vld1_u8(bp + 8);
                uint8x8_t r2b = vld1_u8(bp + 16);
                uint8x8_t r3b = vld1_u8(bp + 24);
                bp += 32;
                uint8x16_t i0 = vcombine_u8(vand_u8(r0b, m0f), vshr_n_u8(r0b, 4));
                uint8x16_t i1 = vcombine_u8(vand_u8(r1b, m0f), vshr_n_u8(r1b, 4));
                uint8x16_t i2 = vcombine_u8(vand_u8(r2b, m0f), vshr_n_u8(r2b, 4));
                uint8x16_t i3 = vcombine_u8(vand_u8(r3b, m0f), vshr_n_u8(r3b, 4));

                TMAC_Q4_S8_ACC_TOK(al0, ah0, lt0[g], i0, i1, i2, i3, c2q, c4q, c8q);
                TMAC_Q4_S8_ACC_TOK(al1, ah1, lt1[g], i0, i1, i2, i3, c2q, c4q, c8q);
                TMAC_Q4_S8_ACC_TOK(al2, ah2, lt2[g], i0, i1, i2, i3, c2q, c4q, c8q);
                TMAC_Q4_S8_ACC_TOK(al3, ah3, lt3[g], i0, i1, i2, i3, c2q, c4q, c8q);
            }

            float32x4_t dw0 = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(dw + 0)));
            float32x4_t dw1 = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(dw + 4)));
            float32x4_t dw2 = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(dw + 8)));
            float32x4_t dw3 = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(dw + 12)));

            const int16x8_t als[4] = { al0, al1, al2, al3 };
            const int16x8_t ahs[4] = { ah0, ah1, ah2, ah3 };
            for (int t = 0; t < 4; t++) {
                int16x8_t bias = vdupq_n_s16((int16_t)(bsum_b[(size_t)t * (size_t)nb + (size_t)b] * 8));
                int16x8_t sl = vsubq_s16(als[t], bias);
                int16x8_t sh = vsubq_s16(ahs[t], bias);
                float dx = xq_b[(size_t)t * (size_t)nb + (size_t)b].d;
                float *ft = fs[t];
                vst1q_f32(ft + 0,  vmlaq_n_f32(vld1q_f32(ft + 0),  vmulq_f32(dw0, vcvtq_f32_s32(vmovl_s16(vget_low_s16(sl)))),  dx));
                vst1q_f32(ft + 4,  vmlaq_n_f32(vld1q_f32(ft + 4),  vmulq_f32(dw1, vcvtq_f32_s32(vmovl_s16(vget_high_s16(sl)))), dx));
                vst1q_f32(ft + 8,  vmlaq_n_f32(vld1q_f32(ft + 8),  vmulq_f32(dw2, vcvtq_f32_s32(vmovl_s16(vget_low_s16(sh)))),  dx));
                vst1q_f32(ft + 12, vmlaq_n_f32(vld1q_f32(ft + 12), vmulq_f32(dw3, vcvtq_f32_s32(vmovl_s16(vget_high_s16(sh)))), dx));
            }
        }
        for (int t = 0; t < 4; t++) {
            float *yt = y + (size_t)t * (size_t)N + (size_t)r;
            vst1q_f32(yt + 0,  vld1q_f32(fs[t] + 0));
            vst1q_f32(yt + 4,  vld1q_f32(fs[t] + 4));
            vst1q_f32(yt + 8,  vld1q_f32(fs[t] + 8));
            vst1q_f32(yt + 12, vld1q_f32(fs[t] + 12));
        }
    }
}

void gemm_q4_tbl_s8_b4(
    const uint8_t *w,
    const act_q8_0_t *xq_b,
    const lut8_t *l8_b,
    const int32_t *bsum_b,
    float *y,
    int r0,
    int r1,
    int N,
    int K,
    int B
) {
    if (B <= 0) return;
    if (B > BISCUIT_TMAC_B) B = BISCUIT_TMAC_B;
    if (B == 1) {
        gemv_q4_tbl_s8(w, xq_b, l8_b, bsum_b, y, r0, r1, K);
    } else if (B == 2) {
        gemm_q4_tbl_s8_b2_neon(w, xq_b, l8_b, bsum_b, y, r0, r1, N, K);
    } else if (B == 3) {
        gemm_q4_tbl_s8_b3_neon(w, xq_b, l8_b, bsum_b, y, r0, r1, N, K);
    } else {
        gemm_q4_tbl_s8_b4_neon(w, xq_b, l8_b, bsum_b, y, r0, r1, N, K);
    }
}

/* Batched Q4_0_TILE GEMM (B in 1..8): unpacks each 4-bit tile ONCE into signed [-8, 7]
 * column vectors and accumulates across all B tokens with pure ARMv8.0 vmull_s8/vmlal_s8.
 * Exact integer math parity with gemv_q4_tbl_s8 / gemv_q4_tbl_nvz:
 *   Q5 ([-31,31]): max |sum_32| = 7936 <= 32767
 *   Q8 ([-127,127]): max |sum_32| = 32512 <= 32767 (zero int16 overflow!) */
static void gemm_q4_tile_b8_neon(
    const uint8_t *w,
    const int8_t *xt_buf,
    const float *xd_buf,
    float *y,
    int r0,
    int r1,
    int N,
    int K,
    int B
) {
    const int nb = K / 32;
    const uint8x8_t m0f = vdup_n_u8(0x0F);
    const uint8x16_t v1 = vdupq_n_u8(0x01);
    const int8x16_t v8 = vdupq_n_s8(8);

    for (int r = r0; r < r1; r += 16) {
        const uint8_t *tbase = w + (size_t)(r / 16) * (size_t)nb * Q4_TILE_B;
        float fs[8][16];
        memset(fs, 0, sizeof(fs));

        for (int b = 0; b < nb; b++) {
            const uint8_t *tp = tbase + (size_t)b * Q4_TILE_B;
            __builtin_prefetch(tp + Q4_TILE_B * 2, 0, 0);
            const uint16_t *dw = (const uint16_t *)tp;
            const uint8_t *bp = tp + 32;
            const int8_t *xtp = xt_buf + (size_t)b * 256u;

            int16x8_t al0 = vdupq_n_s16(0), ah0 = vdupq_n_s16(0);
            int16x8_t al1 = vdupq_n_s16(0), ah1 = vdupq_n_s16(0);
            int16x8_t al2 = vdupq_n_s16(0), ah2 = vdupq_n_s16(0);
            int16x8_t al3 = vdupq_n_s16(0), ah3 = vdupq_n_s16(0);
            int16x8_t al4 = vdupq_n_s16(0), ah4 = vdupq_n_s16(0);
            int16x8_t al5 = vdupq_n_s16(0), ah5 = vdupq_n_s16(0);
            int16x8_t al6 = vdupq_n_s16(0), ah6 = vdupq_n_s16(0);
            int16x8_t al7 = vdupq_n_s16(0), ah7 = vdupq_n_s16(0);

            for (int g = 0; g < 8; g++) {
                uint8x8_t raw0 = vld1_u8(bp + 0);
                uint8x8_t raw1 = vld1_u8(bp + 8);
                uint8x8_t raw2 = vld1_u8(bp + 16);
                uint8x8_t raw3 = vld1_u8(bp + 24);
                bp += 32;

                uint8x16_t p0 = vcombine_u8(vand_u8(raw0, m0f), vshr_n_u8(raw0, 4));
                uint8x16_t p1 = vcombine_u8(vand_u8(raw1, m0f), vshr_n_u8(raw1, 4));
                uint8x16_t p2 = vcombine_u8(vand_u8(raw2, m0f), vshr_n_u8(raw2, 4));
                uint8x16_t p3 = vcombine_u8(vand_u8(raw3, m0f), vshr_n_u8(raw3, 4));

                for (int c = 0; c < 4; c++) {
                    uint8x16_t b0 = vandq_u8(p0, v1);
                    uint8x16_t b1 = vandq_u8(p1, v1);
                    uint8x16_t q  = vsliq_n_u8(b0, b1, 1);
                    b0 = vandq_u8(p2, v1);
                    q  = vsliq_n_u8(q, b0, 2);
                    b1 = vandq_u8(p3, v1);
                    q  = vsliq_n_u8(q, b1, 3);
                    int8x16_t wq = vsubq_s8(vreinterpretq_s8_u8(q), v8);
                    int8x8_t wlo = vget_low_s8(wq);
                    int8x8_t whi = vget_high_s8(wq);

                    int8x8_t xv = vld1_s8(xtp);
                    xtp += 8;

                    int8x8_t xd;
                    xd = vdup_lane_s8(xv, 0); al0 = vmlal_s8(al0, wlo, xd); ah0 = vmlal_s8(ah0, whi, xd);
                    xd = vdup_lane_s8(xv, 1); al1 = vmlal_s8(al1, wlo, xd); ah1 = vmlal_s8(ah1, whi, xd);
                    xd = vdup_lane_s8(xv, 2); al2 = vmlal_s8(al2, wlo, xd); ah2 = vmlal_s8(ah2, whi, xd);
                    xd = vdup_lane_s8(xv, 3); al3 = vmlal_s8(al3, wlo, xd); ah3 = vmlal_s8(ah3, whi, xd);
                    xd = vdup_lane_s8(xv, 4); al4 = vmlal_s8(al4, wlo, xd); ah4 = vmlal_s8(ah4, whi, xd);
                    xd = vdup_lane_s8(xv, 5); al5 = vmlal_s8(al5, wlo, xd); ah5 = vmlal_s8(ah5, whi, xd);
                    xd = vdup_lane_s8(xv, 6); al6 = vmlal_s8(al6, wlo, xd); ah6 = vmlal_s8(ah6, whi, xd);
                    xd = vdup_lane_s8(xv, 7); al7 = vmlal_s8(al7, wlo, xd); ah7 = vmlal_s8(ah7, whi, xd);

                    if (c < 3) {
                        p0 = vshrq_n_u8(p0, 1);
                        p1 = vshrq_n_u8(p1, 1);
                        p2 = vshrq_n_u8(p2, 1);
                        p3 = vshrq_n_u8(p3, 1);
                    }
                }
            }

            float32x4_t dw0 = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(dw + 0)));
            float32x4_t dw1 = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(dw + 4)));
            float32x4_t dw2 = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(dw + 8)));
            float32x4_t dw3 = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(dw + 12)));

            const int16x8_t als[8] = { al0, al1, al2, al3, al4, al5, al6, al7 };
            const int16x8_t ahs[8] = { ah0, ah1, ah2, ah3, ah4, ah5, ah6, ah7 };
            for (int t = 0; t < B; t++) {
                float dx = xd_buf[(size_t)t * (size_t)nb + (size_t)b];
                float *ft = fs[t];
                vst1q_f32(ft + 0,  vmlaq_n_f32(vld1q_f32(ft + 0),  vmulq_f32(dw0, vcvtq_f32_s32(vmovl_s16(vget_low_s16(als[t])))),  dx));
                vst1q_f32(ft + 4,  vmlaq_n_f32(vld1q_f32(ft + 4),  vmulq_f32(dw1, vcvtq_f32_s32(vmovl_s16(vget_high_s16(als[t])))), dx));
                vst1q_f32(ft + 8,  vmlaq_n_f32(vld1q_f32(ft + 8),  vmulq_f32(dw2, vcvtq_f32_s32(vmovl_s16(vget_low_s16(ahs[t])))),  dx));
                vst1q_f32(ft + 12, vmlaq_n_f32(vld1q_f32(ft + 12), vmulq_f32(dw3, vcvtq_f32_s32(vmovl_s16(vget_high_s16(ahs[t])))), dx));
            }
        }

        for (int t = 0; t < B; t++) {
            float *yt = y + (size_t)t * (size_t)N + (size_t)r;
            vst1q_f32(yt + 0,  vld1q_f32(fs[t] + 0));
            vst1q_f32(yt + 4,  vld1q_f32(fs[t] + 4));
            vst1q_f32(yt + 8,  vld1q_f32(fs[t] + 8));
            vst1q_f32(yt + 12, vld1q_f32(fs[t] + 12));
        }
    }
}

static void gemm_q4_tile_b4_neon(
    const uint8_t *w,
    const int8_t *xt_buf,
    const float *xd_buf,
    float *y,
    int r0,
    int r1,
    int N,
    int K,
    int B
) {
    const int nb = K / 32;
    const uint8x8_t m0f = vdup_n_u8(0x0F);
    const uint8x16_t v1 = vdupq_n_u8(0x01);
    const int8x16_t v8 = vdupq_n_s8(8);

    for (int r = r0; r < r1; r += 16) {
        const uint8_t *tbase = w + (size_t)(r / 16) * (size_t)nb * Q4_TILE_B;
        float32x4_t f00 = vdupq_n_f32(0), f01 = vdupq_n_f32(0), f02 = vdupq_n_f32(0), f03 = vdupq_n_f32(0);
        float32x4_t f10 = vdupq_n_f32(0), f11 = vdupq_n_f32(0), f12 = vdupq_n_f32(0), f13 = vdupq_n_f32(0);
        float32x4_t f20 = vdupq_n_f32(0), f21 = vdupq_n_f32(0), f22 = vdupq_n_f32(0), f23 = vdupq_n_f32(0);
        float32x4_t f30 = vdupq_n_f32(0), f31 = vdupq_n_f32(0), f32 = vdupq_n_f32(0), f33 = vdupq_n_f32(0);

        for (int b = 0; b < nb; b++) {
            const uint8_t *tp = tbase + (size_t)b * Q4_TILE_B;
            __builtin_prefetch(tp + Q4_TILE_B * 2, 0, 0);
            const uint16_t *dw = (const uint16_t *)tp;
            const uint8_t *bp = tp + 32;
            const int8_t *xtp = xt_buf + (size_t)b * 256u;

            int16x8_t al0 = vdupq_n_s16(0), ah0 = vdupq_n_s16(0);
            int16x8_t al1 = vdupq_n_s16(0), ah1 = vdupq_n_s16(0);
            int16x8_t al2 = vdupq_n_s16(0), ah2 = vdupq_n_s16(0);
            int16x8_t al3 = vdupq_n_s16(0), ah3 = vdupq_n_s16(0);

            for (int g = 0; g < 8; g++) {
                uint8x8_t raw0 = vld1_u8(bp + 0);
                uint8x8_t raw1 = vld1_u8(bp + 8);
                uint8x8_t raw2 = vld1_u8(bp + 16);
                uint8x8_t raw3 = vld1_u8(bp + 24);
                bp += 32;

                uint8x16_t p0 = vcombine_u8(vand_u8(raw0, m0f), vshr_n_u8(raw0, 4));
                uint8x16_t p1 = vcombine_u8(vand_u8(raw1, m0f), vshr_n_u8(raw1, 4));
                uint8x16_t p2 = vcombine_u8(vand_u8(raw2, m0f), vshr_n_u8(raw2, 4));
                uint8x16_t p3 = vcombine_u8(vand_u8(raw3, m0f), vshr_n_u8(raw3, 4));

                for (int c = 0; c < 4; c++) {
                    uint8x16_t b0 = vandq_u8(p0, v1);
                    uint8x16_t b1 = vandq_u8(p1, v1);
                    uint8x16_t q  = vsliq_n_u8(b0, b1, 1);
                    b0 = vandq_u8(p2, v1);
                    q  = vsliq_n_u8(q, b0, 2);
                    b1 = vandq_u8(p3, v1);
                    q  = vsliq_n_u8(q, b1, 3);
                    int8x16_t wq = vsubq_s8(vreinterpretq_s8_u8(q), v8);
                    int8x8_t wlo = vget_low_s8(wq);
                    int8x8_t whi = vget_high_s8(wq);

                    int8x8_t xv = vld1_s8(xtp);
                    xtp += 8;

                    int8x8_t xd;
                    xd = vdup_lane_s8(xv, 0); al0 = vmlal_s8(al0, wlo, xd); ah0 = vmlal_s8(ah0, whi, xd);
                    xd = vdup_lane_s8(xv, 1); al1 = vmlal_s8(al1, wlo, xd); ah1 = vmlal_s8(ah1, whi, xd);
                    xd = vdup_lane_s8(xv, 2); al2 = vmlal_s8(al2, wlo, xd); ah2 = vmlal_s8(ah2, whi, xd);
                    xd = vdup_lane_s8(xv, 3); al3 = vmlal_s8(al3, wlo, xd); ah3 = vmlal_s8(ah3, whi, xd);

                    if (c < 3) {
                        p0 = vshrq_n_u8(p0, 1);
                        p1 = vshrq_n_u8(p1, 1);
                        p2 = vshrq_n_u8(p2, 1);
                        p3 = vshrq_n_u8(p3, 1);
                    }
                }
            }

            float32x4_t dw0 = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(dw + 0)));
            float32x4_t dw1 = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(dw + 4)));
            float32x4_t dw2 = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(dw + 8)));
            float32x4_t dw3 = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(dw + 12)));

            float dx0 = xd_buf[0 * (size_t)nb + (size_t)b];
            f00 = vmlaq_n_f32(f00, vmulq_f32(dw0, vcvtq_f32_s32(vmovl_s16(vget_low_s16(al0)))),  dx0);
            f01 = vmlaq_n_f32(f01, vmulq_f32(dw1, vcvtq_f32_s32(vmovl_s16(vget_high_s16(al0)))), dx0);
            f02 = vmlaq_n_f32(f02, vmulq_f32(dw2, vcvtq_f32_s32(vmovl_s16(vget_low_s16(ah0)))),  dx0);
            f03 = vmlaq_n_f32(f03, vmulq_f32(dw3, vcvtq_f32_s32(vmovl_s16(vget_high_s16(ah0)))), dx0);
            if (B > 1) {
                float dx1 = xd_buf[1 * (size_t)nb + (size_t)b];
                f10 = vmlaq_n_f32(f10, vmulq_f32(dw0, vcvtq_f32_s32(vmovl_s16(vget_low_s16(al1)))),  dx1);
                f11 = vmlaq_n_f32(f11, vmulq_f32(dw1, vcvtq_f32_s32(vmovl_s16(vget_high_s16(al1)))), dx1);
                f12 = vmlaq_n_f32(f12, vmulq_f32(dw2, vcvtq_f32_s32(vmovl_s16(vget_low_s16(ah1)))),  dx1);
                f13 = vmlaq_n_f32(f13, vmulq_f32(dw3, vcvtq_f32_s32(vmovl_s16(vget_high_s16(ah1)))), dx1);
            }
            if (B > 2) {
                float dx2 = xd_buf[2 * (size_t)nb + (size_t)b];
                f20 = vmlaq_n_f32(f20, vmulq_f32(dw0, vcvtq_f32_s32(vmovl_s16(vget_low_s16(al2)))),  dx2);
                f21 = vmlaq_n_f32(f21, vmulq_f32(dw1, vcvtq_f32_s32(vmovl_s16(vget_high_s16(al2)))), dx2);
                f22 = vmlaq_n_f32(f22, vmulq_f32(dw2, vcvtq_f32_s32(vmovl_s16(vget_low_s16(ah2)))),  dx2);
                f23 = vmlaq_n_f32(f23, vmulq_f32(dw3, vcvtq_f32_s32(vmovl_s16(vget_high_s16(ah2)))), dx2);
            }
            if (B > 3) {
                float dx3 = xd_buf[3 * (size_t)nb + (size_t)b];
                f30 = vmlaq_n_f32(f30, vmulq_f32(dw0, vcvtq_f32_s32(vmovl_s16(vget_low_s16(al3)))),  dx3);
                f31 = vmlaq_n_f32(f31, vmulq_f32(dw1, vcvtq_f32_s32(vmovl_s16(vget_high_s16(al3)))), dx3);
                f32 = vmlaq_n_f32(f32, vmulq_f32(dw2, vcvtq_f32_s32(vmovl_s16(vget_low_s16(ah3)))),  dx3);
                f33 = vmlaq_n_f32(f33, vmulq_f32(dw3, vcvtq_f32_s32(vmovl_s16(vget_high_s16(ah3)))), dx3);
            }
        }

        vst1q_f32(y + 0 * (size_t)N + r + 0,  f00); vst1q_f32(y + 0 * (size_t)N + r + 4,  f01);
        vst1q_f32(y + 0 * (size_t)N + r + 8,  f02); vst1q_f32(y + 0 * (size_t)N + r + 12, f03);
        if (B > 1) {
            vst1q_f32(y + 1 * (size_t)N + r + 0,  f10); vst1q_f32(y + 1 * (size_t)N + r + 4,  f11);
            vst1q_f32(y + 1 * (size_t)N + r + 8,  f12); vst1q_f32(y + 1 * (size_t)N + r + 12, f13);
        }
        if (B > 2) {
            vst1q_f32(y + 2 * (size_t)N + r + 0,  f20); vst1q_f32(y + 2 * (size_t)N + r + 4,  f21);
            vst1q_f32(y + 2 * (size_t)N + r + 8,  f22); vst1q_f32(y + 2 * (size_t)N + r + 12, f23);
        }
        if (B > 3) {
            vst1q_f32(y + 3 * (size_t)N + r + 0,  f30); vst1q_f32(y + 3 * (size_t)N + r + 4,  f31);
            vst1q_f32(y + 3 * (size_t)N + r + 8,  f32); vst1q_f32(y + 3 * (size_t)N + r + 12, f33);
        }
    }
}

static inline void unpack_q4_sub8_neon(const uint8_t *bp, int8_t *wq_buf) {
    const uint8x8_t m0f = vdup_n_u8(0x0F);
    const uint8x16_t v1 = vdupq_n_u8(0x01);
    const int8x16_t v8 = vdupq_n_s8(8);
    for (int g = 0; g < 8; g++) {
        uint8x8_t r0b = vld1_u8(bp + 0), r1b = vld1_u8(bp + 8);
        uint8x8_t r2b = vld1_u8(bp + 16), r3b = vld1_u8(bp + 24);
        bp += 32;
        uint8x16_t p0 = vcombine_u8(vand_u8(r0b, m0f), vshr_n_u8(r0b, 4));
        uint8x16_t p1 = vcombine_u8(vand_u8(r1b, m0f), vshr_n_u8(r1b, 4));
        uint8x16_t p2 = vcombine_u8(vand_u8(r2b, m0f), vshr_n_u8(r2b, 4));
        uint8x16_t p3 = vcombine_u8(vand_u8(r3b, m0f), vshr_n_u8(r3b, 4));
        for (int c = 0; c < 4; c++) {
            uint8x16_t q = vsliq_n_u8(vandq_u8(p0, v1), vandq_u8(p1, v1), 1);
            q = vsliq_n_u8(q, vandq_u8(p2, v1), 2);
            q = vsliq_n_u8(q, vandq_u8(p3, v1), 3);
            vst1q_s8(wq_buf + (g * 4 + c) * 16, vsubq_s8(vreinterpretq_s8_u8(q), v8));
            if (c < 3) {
                p0 = vshrq_n_u8(p0, 1); p1 = vshrq_n_u8(p1, 1);
                p2 = vshrq_n_u8(p2, 1); p3 = vshrq_n_u8(p3, 1);
            }
        }
    }
}

static inline void dot_q4_32x16_x8_contig(const int8_t *wq_buf, const int8_t *xtp, int16x8_t *o_al, int16x8_t *o_ah) {
    int16x8_t al0, ah0, al1, ah1, al2, ah2, al3, ah3;
    int16x8_t al4, ah4, al5, ah5, al6, ah6, al7, ah7;
    {
        int8x16_t wq = vld1q_s8(wq_buf);
        int8x8_t wlo = vget_low_s8(wq), whi = vget_high_s8(wq);
        int8x8_t xv = vld1_s8(xtp);
        int8x8_t xd;
        xd = vdup_lane_s8(xv, 0); al0 = vmull_s8(wlo, xd); ah0 = vmull_s8(whi, xd);
        xd = vdup_lane_s8(xv, 1); al1 = vmull_s8(wlo, xd); ah1 = vmull_s8(whi, xd);
        xd = vdup_lane_s8(xv, 2); al2 = vmull_s8(wlo, xd); ah2 = vmull_s8(whi, xd);
        xd = vdup_lane_s8(xv, 3); al3 = vmull_s8(wlo, xd); ah3 = vmull_s8(whi, xd);
        xd = vdup_lane_s8(xv, 4); al4 = vmull_s8(wlo, xd); ah4 = vmull_s8(whi, xd);
        xd = vdup_lane_s8(xv, 5); al5 = vmull_s8(wlo, xd); ah5 = vmull_s8(whi, xd);
        xd = vdup_lane_s8(xv, 6); al6 = vmull_s8(wlo, xd); ah6 = vmull_s8(whi, xd);
        xd = vdup_lane_s8(xv, 7); al7 = vmull_s8(wlo, xd); ah7 = vmull_s8(whi, xd);
    }
    for (int k = 1; k < 32; k++) {
        int8x16_t wq = vld1q_s8(wq_buf + k * 16);
        int8x8_t wlo = vget_low_s8(wq), whi = vget_high_s8(wq);
        int8x8_t xv = vld1_s8(xtp + k * 8);
        int8x8_t xd;
        xd = vdup_lane_s8(xv, 0); al0 = vmlal_s8(al0, wlo, xd); ah0 = vmlal_s8(ah0, whi, xd);
        xd = vdup_lane_s8(xv, 1); al1 = vmlal_s8(al1, wlo, xd); ah1 = vmlal_s8(ah1, whi, xd);
        xd = vdup_lane_s8(xv, 2); al2 = vmlal_s8(al2, wlo, xd); ah2 = vmlal_s8(ah2, whi, xd);
        xd = vdup_lane_s8(xv, 3); al3 = vmlal_s8(al3, wlo, xd); ah3 = vmlal_s8(ah3, whi, xd);
        xd = vdup_lane_s8(xv, 4); al4 = vmlal_s8(al4, wlo, xd); ah4 = vmlal_s8(ah4, whi, xd);
        xd = vdup_lane_s8(xv, 5); al5 = vmlal_s8(al5, wlo, xd); ah5 = vmlal_s8(ah5, whi, xd);
        xd = vdup_lane_s8(xv, 6); al6 = vmlal_s8(al6, wlo, xd); ah6 = vmlal_s8(ah6, whi, xd);
        xd = vdup_lane_s8(xv, 7); al7 = vmlal_s8(al7, wlo, xd); ah7 = vmlal_s8(ah7, whi, xd);
    }
    o_al[0]=al0; o_ah[0]=ah0; o_al[1]=al1; o_ah[1]=ah1; o_al[2]=al2; o_ah[2]=ah2; o_al[3]=al3; o_ah[3]=ah3;
    o_al[4]=al4; o_ah[4]=ah4; o_al[5]=al5; o_ah[5]=ah5; o_al[6]=al6; o_ah[6]=ah6; o_al[7]=al7; o_ah[7]=ah7;
}

static inline void dot_q4_32x32_x4_contig(
    const int8_t *wq0_buf, const int8_t *wq1_buf, const int8_t *xtp,
    int16x8_t *o_al, int16x8_t *o_ah
) {
    int16x8_t a00, a01, a02, a03, a10, a11, a12, a13;
    int16x8_t b00, b01, b02, b03, b10, b11, b12, b13;
    {
        int8x16_t w0 = vld1q_s8(wq0_buf), w1 = vld1q_s8(wq1_buf);
        int8x8_t w0l = vget_low_s8(w0), w0h = vget_high_s8(w0);
        int8x8_t w1l = vget_low_s8(w1), w1h = vget_high_s8(w1);
        int8x8_t xv = vld1_s8(xtp);
        int8x8_t xd;
        xd = vdup_lane_s8(xv, 0); a00=vmull_s8(w0l,xd); a01=vmull_s8(w0h,xd); b00=vmull_s8(w1l,xd); b01=vmull_s8(w1h,xd);
        xd = vdup_lane_s8(xv, 1); a02=vmull_s8(w0l,xd); a03=vmull_s8(w0h,xd); b02=vmull_s8(w1l,xd); b03=vmull_s8(w1h,xd);
        xd = vdup_lane_s8(xv, 2); a10=vmull_s8(w0l,xd); a11=vmull_s8(w0h,xd); b10=vmull_s8(w1l,xd); b11=vmull_s8(w1h,xd);
        xd = vdup_lane_s8(xv, 3); a12=vmull_s8(w0l,xd); a13=vmull_s8(w0h,xd); b12=vmull_s8(w1l,xd); b13=vmull_s8(w1h,xd);
    }
    for (int k = 1; k < 32; k++) {
        int8x16_t w0 = vld1q_s8(wq0_buf + k * 16), w1 = vld1q_s8(wq1_buf + k * 16);
        int8x8_t w0l = vget_low_s8(w0), w0h = vget_high_s8(w0);
        int8x8_t w1l = vget_low_s8(w1), w1h = vget_high_s8(w1);
        int8x8_t xv = vld1_s8(xtp + k * 8);
        int8x8_t xd;
        xd = vdup_lane_s8(xv, 0); a00=vmlal_s8(a00,w0l,xd); a01=vmlal_s8(a01,w0h,xd); b00=vmlal_s8(b00,w1l,xd); b01=vmlal_s8(b01,w1h,xd);
        xd = vdup_lane_s8(xv, 1); a02=vmlal_s8(a02,w0l,xd); a03=vmlal_s8(a03,w0h,xd); b02=vmlal_s8(b02,w1l,xd); b03=vmlal_s8(b03,w1h,xd);
        xd = vdup_lane_s8(xv, 2); a10=vmlal_s8(a10,w0l,xd); a11=vmlal_s8(a11,w0h,xd); b10=vmlal_s8(b10,w1l,xd); b11=vmlal_s8(b11,w1h,xd);
        xd = vdup_lane_s8(xv, 3); a12=vmlal_s8(a12,w0l,xd); a13=vmlal_s8(a13,w0h,xd); b12=vmlal_s8(b12,w1l,xd); b13=vmlal_s8(b13,w1h,xd);
    }
    o_al[0]=a00; o_ah[0]=a01; o_al[1]=a02; o_ah[1]=a03; o_al[2]=a10; o_ah[2]=a11; o_al[3]=a12; o_ah[3]=a13;
    o_al[4]=b00; o_ah[4]=b01; o_al[5]=b02; o_ah[5]=b03; o_al[6]=b10; o_ah[6]=b11; o_al[7]=b12; o_ah[7]=b13;
}

/* Fast B=9..32 Q4_0_TILE GEMM (exact parity for both Q5 & Q8 activations).
 * Unpacks each 16-row tile ONCE into 512B L1d buffer, then runs 1:4 dup:smlal
 * across pairs of tiles (32 rows x 4 tokens per inner pass; odd tail uses 16x8). */
static void gemm_q4_tile_grp8_single_neon(
    const uint8_t *w, const int8_t *xt_buf, const float *xd_buf,
    float *y, int r0, int r1, int N, int K, int B
) {
    const int nb = K / 32;
    const int ng = (B + 7) / 8;
    int8_t wq_buf[512] __attribute__((aligned(64)));
    for (int r = r0; r < r1; r += 16) {
        const uint8_t *tbase = w + (size_t)(r / 16) * (size_t)nb * Q4_TILE_B;
        float fs[BISCUIT_PREFILL_BATCH][16];
        memset(fs, 0, (size_t)B * 16u * sizeof(float));
        for (int b = 0; b < nb; b++) {
            const uint8_t *tp = tbase + (size_t)b * Q4_TILE_B;
            __builtin_prefetch(tp + Q4_TILE_B * 2, 0, 0);
            const uint16_t *dw = (const uint16_t *)tp;
            unpack_q4_sub8_neon(tp + 32, wq_buf);
            float32x4_t dw0 = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(dw + 0)));
            float32x4_t dw1 = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(dw + 4)));
            float32x4_t dw2 = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(dw + 8)));
            float32x4_t dw3 = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(dw + 12)));
            for (int tg = 0; tg < ng; tg++) {
                int t0 = tg * 8;
                int tn = B - t0;
                if (tn > 8) tn = 8;
                int16x8_t als[8], ahs[8];
                dot_q4_32x16_x8_contig(wq_buf, xt_buf + ((size_t)b * (size_t)ng + (size_t)tg) * 256u, als, ahs);
                for (int t = 0; t < tn; t++) {
                    int ti = t0 + t;
                    float dx = xd_buf[(size_t)ti * (size_t)nb + (size_t)b];
                    float *ft = fs[ti];
                    vst1q_f32(ft + 0,  vmlaq_n_f32(vld1q_f32(ft + 0),  vmulq_f32(dw0, vcvtq_f32_s32(vmovl_s16(vget_low_s16(als[t])))),  dx));
                    vst1q_f32(ft + 4,  vmlaq_n_f32(vld1q_f32(ft + 4),  vmulq_f32(dw1, vcvtq_f32_s32(vmovl_s16(vget_high_s16(als[t])))), dx));
                    vst1q_f32(ft + 8,  vmlaq_n_f32(vld1q_f32(ft + 8),  vmulq_f32(dw2, vcvtq_f32_s32(vmovl_s16(vget_low_s16(ahs[t])))),  dx));
                    vst1q_f32(ft + 12, vmlaq_n_f32(vld1q_f32(ft + 12), vmulq_f32(dw3, vcvtq_f32_s32(vmovl_s16(vget_high_s16(ahs[t])))), dx));
                }
            }
        }
        for (int t = 0; t < B; t++) {
            float *yt = y + (size_t)t * (size_t)N + (size_t)r;
            vst1q_f32(yt + 0,  vld1q_f32(fs[t] + 0));
            vst1q_f32(yt + 4,  vld1q_f32(fs[t] + 4));
            vst1q_f32(yt + 8,  vld1q_f32(fs[t] + 8));
            vst1q_f32(yt + 12, vld1q_f32(fs[t] + 12));
        }
    }
}

static void gemm_q4_tile_grp8_2tile_neon(
    const uint8_t *w, const int8_t *xt_buf, const float *xd_buf,
    float *y, int r0, int r1, int N, int K, int B
) {
    const int nb = K / 32;
    const int ng = (B + 7) / 8;
    int8_t wq0[512] __attribute__((aligned(64)));
    int8_t wq1[512] __attribute__((aligned(64)));
    for (int r = r0; r < r1; r += 32) {
        if (r + 32 > r1) {
            gemm_q4_tile_grp8_single_neon(w, xt_buf, xd_buf, y, r, r1, N, K, B);
            break;
        }
        const uint8_t *tb0 = w + (size_t)(r / 16) * (size_t)nb * Q4_TILE_B;
        const uint8_t *tb1 = tb0 + (size_t)nb * Q4_TILE_B;
        float fs0[BISCUIT_PREFILL_BATCH][16], fs1[BISCUIT_PREFILL_BATCH][16];
        memset(fs0, 0, (size_t)B * 16u * sizeof(float));
        memset(fs1, 0, (size_t)B * 16u * sizeof(float));
        for (int b = 0; b < nb; b++) {
            const uint8_t *tp0 = tb0 + (size_t)b * Q4_TILE_B;
            const uint8_t *tp1 = tb1 + (size_t)b * Q4_TILE_B;
            __builtin_prefetch(tp0 + Q4_TILE_B * 2, 0, 0);
            __builtin_prefetch(tp1 + Q4_TILE_B * 2, 0, 0);
            unpack_q4_sub8_neon(tp0 + 32, wq0);
            unpack_q4_sub8_neon(tp1 + 32, wq1);
            const uint16_t *d0 = (const uint16_t *)tp0, *d1 = (const uint16_t *)tp1;
            float32x4_t a0 = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(d0 + 0)));
            float32x4_t a1 = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(d0 + 4)));
            float32x4_t a2 = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(d0 + 8)));
            float32x4_t a3 = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(d0 + 12)));
            float32x4_t e0 = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(d1 + 0)));
            float32x4_t e1 = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(d1 + 4)));
            float32x4_t e2 = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(d1 + 8)));
            float32x4_t e3 = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(d1 + 12)));
            for (int tg = 0; tg < ng; tg++) {
                int t0 = tg * 8;
                const int8_t *xb = xt_buf + ((size_t)b * (size_t)ng + (size_t)tg) * 256u;
                for (int sub = 0; sub < 2; sub++) {
                    int base_t = t0 + sub * 4;
                    if (base_t >= B) break;
                    int16x8_t als[8], ahs[8];
                    dot_q4_32x32_x4_contig(wq0, wq1, xb + sub * 4, als, ahs);
                    int lim = B - base_t;
                    if (lim > 4) lim = 4;
                    for (int t = 0; t < lim; t++) {
                        int ti = base_t + t;
                        float dx = xd_buf[(size_t)ti * (size_t)nb + (size_t)b];
                        float *f0 = fs0[ti], *f1 = fs1[ti];
                        vst1q_f32(f0 + 0,  vmlaq_n_f32(vld1q_f32(f0 + 0),  vmulq_f32(a0, vcvtq_f32_s32(vmovl_s16(vget_low_s16(als[t])))),     dx));
                        vst1q_f32(f0 + 4,  vmlaq_n_f32(vld1q_f32(f0 + 4),  vmulq_f32(a1, vcvtq_f32_s32(vmovl_s16(vget_high_s16(als[t])))),    dx));
                        vst1q_f32(f0 + 8,  vmlaq_n_f32(vld1q_f32(f0 + 8),  vmulq_f32(a2, vcvtq_f32_s32(vmovl_s16(vget_low_s16(ahs[t])))),     dx));
                        vst1q_f32(f0 + 12, vmlaq_n_f32(vld1q_f32(f0 + 12), vmulq_f32(a3, vcvtq_f32_s32(vmovl_s16(vget_high_s16(ahs[t])))),    dx));
                        vst1q_f32(f1 + 0,  vmlaq_n_f32(vld1q_f32(f1 + 0),  vmulq_f32(e0, vcvtq_f32_s32(vmovl_s16(vget_low_s16(als[4 + t])))), dx));
                        vst1q_f32(f1 + 4,  vmlaq_n_f32(vld1q_f32(f1 + 4),  vmulq_f32(e1, vcvtq_f32_s32(vmovl_s16(vget_high_s16(als[4 + t])))),dx));
                        vst1q_f32(f1 + 8,  vmlaq_n_f32(vld1q_f32(f1 + 8),  vmulq_f32(e2, vcvtq_f32_s32(vmovl_s16(vget_low_s16(ahs[4 + t])))), dx));
                        vst1q_f32(f1 + 12, vmlaq_n_f32(vld1q_f32(f1 + 12), vmulq_f32(e3, vcvtq_f32_s32(vmovl_s16(vget_high_s16(ahs[4 + t])))),dx));
                    }
                }
            }
        }
        for (int t = 0; t < B; t++) {
            float *yt = y + (size_t)t * (size_t)N + (size_t)r;
            vst1q_f32(yt + 0,  vld1q_f32(fs0[t] + 0));
            vst1q_f32(yt + 4,  vld1q_f32(fs0[t] + 4));
            vst1q_f32(yt + 8,  vld1q_f32(fs0[t] + 8));
            vst1q_f32(yt + 12, vld1q_f32(fs0[t] + 12));
            vst1q_f32(yt + 16, vld1q_f32(fs1[t] + 0));
            vst1q_f32(yt + 20, vld1q_f32(fs1[t] + 4));
            vst1q_f32(yt + 24, vld1q_f32(fs1[t] + 8));
            vst1q_f32(yt + 28, vld1q_f32(fs1[t] + 12));
        }
    }
}

void gemm_q4_tile(const uint8_t *w, const int8_t *xt_buf, const float *xd_buf, float *y, int r0, int r1, int N, int K, int B) {
    if (B <= 0) return;
    if (B > BISCUIT_PREFILL_BATCH) B = BISCUIT_PREFILL_BATCH;
    if (B <= 4) gemm_q4_tile_b4_neon(w, xt_buf, xd_buf, y, r0, r1, N, K, B);
    else if (B <= 8) gemm_q4_tile_b8_neon(w, xt_buf, xd_buf, y, r0, r1, N, K, B);
    else gemm_q4_tile_grp8_2tile_neon(w, xt_buf, xd_buf, y, r0, r1, N, K, B);
}

/* 2: I2_TBL_NVZ (exact Q8_0 activation, 2-LUT ternary T-MAC) */
void gemv_i2_tbl_nvz(const uint8_t *w, const act_q8_0_t *x, const lut16_t *luts, float *y, int r0, int r1, int K) {
    const int nb128 = K / 128;
    const uint8x8_t m0f = vdup_n_u8(0x0F);
    for (int r = r0; r < r1; r += 16) {
        const uint8_t *tbase = w + (size_t)(r / 16) * nb128 * I2_TILE_B;
        float32x4_t fs0 = vdupq_n_f32(0), fs1 = vdupq_n_f32(0), fs2 = vdupq_n_f32(0), fs3 = vdupq_n_f32(0);
        for (int b = 0; b < nb128; b++) {
            const uint8_t *tp = tbase + (size_t)b * I2_TILE_B;
            __builtin_prefetch(tp + I2_TILE_B, 0, 0);
            const uint16_t *dw = (const uint16_t *)tp;
            const uint8_t *bp = tp + 32;
            float32x4_t vw0 = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(dw + 0)));
            float32x4_t vw1 = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(dw + 4)));
            float32x4_t vw2 = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(dw + 8)));
            float32x4_t vw3 = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(dw + 12)));
            for (int sb = 0; sb < 4; sb++) {
                int16x8_t al_u = vdupq_n_s16(0), ah_u = vdupq_n_s16(0), al_s = vdupq_n_s16(0), ah_s = vdupq_n_s16(0);
                for (int g = 0; g < 8; g++) {
                    const uint8x16_t llo = vld1q_u8(luts[(b * 4 + sb) * 8 + g].lo);
                    const uint8x16_t lhi = vld1q_u8(luts[(b * 4 + sb) * 8 + g].hi);
                    uint8x8_t pi = vld1_u8(bp), ni = vld1_u8(bp + 8);
                    bp += 16;
                    uint8x16_t p16 = vcombine_u8(vand_u8(pi, m0f), vshr_n_u8(pi, 4));
                    uint8x16_t n16 = vcombine_u8(vand_u8(ni, m0f), vshr_n_u8(ni, 4));
                    uint8x16_t pvl = vqtbl1q_u8(llo, p16), pvh = vqtbl1q_u8(lhi, p16);
                    uint8x16_t nvl = vqtbl1q_u8(llo, n16), nvh = vqtbl1q_u8(lhi, n16);
                    al_u = vaddq_s16(al_u, vreinterpretq_s16_u16(vsubl_u8(vget_low_u8(pvl), vget_low_u8(nvl))));
                    ah_u = vaddq_s16(ah_u, vreinterpretq_s16_u16(vsubl_u8(vget_high_u8(pvl), vget_high_u8(nvl))));
                    al_s = vaddq_s16(al_s, vsubl_s8(vget_low_s8(vreinterpretq_s8_u8(pvh)), vget_low_s8(vreinterpretq_s8_u8(nvh))));
                    ah_s = vaddq_s16(ah_s, vsubl_s8(vget_high_s8(vreinterpretq_s8_u8(pvh)), vget_high_s8(vreinterpretq_s8_u8(nvh))));
                }
                int32x4_t i0 = vaddq_s32(vmovl_s16(vget_low_s16(al_u)),  vshll_n_s16(vget_low_s16(al_s),  8));
                int32x4_t i1 = vaddq_s32(vmovl_s16(vget_high_s16(al_u)), vshll_n_s16(vget_high_s16(al_s), 8));
                int32x4_t i2 = vaddq_s32(vmovl_s16(vget_low_s16(ah_u)),  vshll_n_s16(vget_low_s16(ah_s),  8));
                int32x4_t i3 = vaddq_s32(vmovl_s16(vget_high_s16(ah_u)), vshll_n_s16(vget_high_s16(ah_s), 8));
                float dx = x[b * 4 + sb].d;
                fs0 = vmlaq_n_f32(fs0, vmulq_f32(vw0, vcvtq_f32_s32(i0)), dx);
                fs1 = vmlaq_n_f32(fs1, vmulq_f32(vw1, vcvtq_f32_s32(i1)), dx);
                fs2 = vmlaq_n_f32(fs2, vmulq_f32(vw2, vcvtq_f32_s32(i2)), dx);
                fs3 = vmlaq_n_f32(fs3, vmulq_f32(vw3, vcvtq_f32_s32(i3)), dx);
            }
        }
        vst1q_f32(y + r, fs0);
        vst1q_f32(y + r + 4, fs1);
        vst1q_f32(y + r + 8, fs2);
        vst1q_f32(y + r + 12, fs3);
    }
}

/* 3: I2_TBL_S8 (5-bit activation, 1-LUT ternary T-MAC) */
void gemv_i2_tbl_s8(const uint8_t *w, const act_q8_0_t *q5, const lut8_t *l8, float *y, int r0, int r1, int K) {
    const int nb128 = K / 128;
    const uint8x8_t m0f = vdup_n_u8(0x0F);
    for (int r = r0; r < r1; r += 16) {
        const uint8_t *tbase = w + (size_t)(r / 16) * nb128 * I2_TILE_B;
        float32x4_t fs0 = vdupq_n_f32(0), fs1 = vdupq_n_f32(0), fs2 = vdupq_n_f32(0), fs3 = vdupq_n_f32(0);
        for (int b = 0; b < nb128; b++) {
            const uint8_t *tp = tbase + (size_t)b * I2_TILE_B;
            __builtin_prefetch(tp + I2_TILE_B, 0, 0);
            const uint16_t *dw = (const uint16_t *)tp;
            const uint8_t *bp = tp + 32;
            float32x4_t vw0 = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(dw + 0)));
            float32x4_t vw1 = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(dw + 4)));
            float32x4_t vw2 = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(dw + 8)));
            float32x4_t vw3 = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(dw + 12)));
            for (int sb = 0; sb < 4; sb++) {
                int16x8_t al = vdupq_n_s16(0), ah = vdupq_n_s16(0);
                for (int g = 0; g < 8; g++) {
                    const int8x16_t lut = vld1q_s8(l8[(b * 4 + sb) * 8 + g].v);
                    uint8x8_t pi = vld1_u8(bp), ni = vld1_u8(bp + 8);
                    bp += 16;
                    uint8x16_t p16 = vcombine_u8(vand_u8(pi, m0f), vshr_n_u8(pi, 4));
                    uint8x16_t n16 = vcombine_u8(vand_u8(ni, m0f), vshr_n_u8(ni, 4));
                    int8x16_t pv = vqtbl1q_s8(lut, p16), nv = vqtbl1q_s8(lut, n16);
                    al = vaddq_s16(al, vsubl_s8(vget_low_s8(pv), vget_low_s8(nv)));
                    ah = vaddq_s16(ah, vsubl_s8(vget_high_s8(pv), vget_high_s8(nv)));
                }
                float dx = q5[b * 4 + sb].d;
                fs0 = vmlaq_n_f32(fs0, vmulq_f32(vw0, vcvtq_f32_s32(vmovl_s16(vget_low_s16(al)))),  dx);
                fs1 = vmlaq_n_f32(fs1, vmulq_f32(vw1, vcvtq_f32_s32(vmovl_s16(vget_high_s16(al)))), dx);
                fs2 = vmlaq_n_f32(fs2, vmulq_f32(vw2, vcvtq_f32_s32(vmovl_s16(vget_low_s16(ah)))),  dx);
                fs3 = vmlaq_n_f32(fs3, vmulq_f32(vw3, vcvtq_f32_s32(vmovl_s16(vget_high_s16(ah)))), dx);
            }
        }
        vst1q_f32(y + r, fs0);
        vst1q_f32(y + r + 4, fs1);
        vst1q_f32(y + r + 8, fs2);
        vst1q_f32(y + r + 12, fs3);
    }
}

/* 4: Q8_0_SMULL (4-row unrolled, single x load, hardware fcvtl, vpaddq_s32 horizontal reduce).
 * Requires qs values in [-127, 127] so 2 * 127^2 = 32258 <= 32767 (no int16 overflow). */
void gemv_q8_smull(const block_q8_0_t *w, const act_q8_0_t *x, float *y, int r0, int r1, int K) {
    const int nb = K / 32;
    int r = r0;
    for (; r + 4 <= r1; r += 4) {
        const block_q8_0_t *w0 = w + (size_t)r * nb;
        const block_q8_0_t *w1 = w0 + nb;
        const block_q8_0_t *w2 = w1 + nb;
        const block_q8_0_t *w3 = w2 + nb;
        float32x4_t fs = vdupq_n_f32(0.0f);
        for (int b = 0; b < nb; b++) {
            __builtin_prefetch(&w0[b + 4], 0, 0);
            __builtin_prefetch(&w1[b + 4], 0, 0);
            __builtin_prefetch(&w2[b + 4], 0, 0);
            __builtin_prefetch(&w3[b + 4], 0, 0);

            const int8x16_t xl = vld1q_s8(x[b].qs);
            const int8x16_t xh = vld1q_s8(x[b].qs + 16);
            const int8x8_t xll = vget_low_s8(xl), xlh = vget_high_s8(xl);
            const int8x8_t xhl = vget_low_s8(xh), xhh = vget_high_s8(xh);

            const int8x16_t w0l = vld1q_s8(w0[b].qs), w0h = vld1q_s8(w0[b].qs + 16);
            int16x8_t p0a = vmlal_s8(vmull_s8(vget_low_s8(w0l),  xll), vget_low_s8(w0h),  xhl);
            int16x8_t p0b = vmlal_s8(vmull_s8(vget_high_s8(w0l), xlh), vget_high_s8(w0h), xhh);
            int32x4_t a0  = vpadalq_s16(vpaddlq_s16(p0a), p0b);

            const int8x16_t w1l = vld1q_s8(w1[b].qs), w1h = vld1q_s8(w1[b].qs + 16);
            int16x8_t p1a = vmlal_s8(vmull_s8(vget_low_s8(w1l),  xll), vget_low_s8(w1h),  xhl);
            int16x8_t p1b = vmlal_s8(vmull_s8(vget_high_s8(w1l), xlh), vget_high_s8(w1h), xhh);
            int32x4_t a1  = vpadalq_s16(vpaddlq_s16(p1a), p1b);

            const int8x16_t w2l = vld1q_s8(w2[b].qs), w2h = vld1q_s8(w2[b].qs + 16);
            int16x8_t p2a = vmlal_s8(vmull_s8(vget_low_s8(w2l),  xll), vget_low_s8(w2h),  xhl);
            int16x8_t p2b = vmlal_s8(vmull_s8(vget_high_s8(w2l), xlh), vget_high_s8(w2h), xhh);
            int32x4_t a2  = vpadalq_s16(vpaddlq_s16(p2a), p2b);

            const int8x16_t w3l = vld1q_s8(w3[b].qs), w3h = vld1q_s8(w3[b].qs + 16);
            int16x8_t p3a = vmlal_s8(vmull_s8(vget_low_s8(w3l),  xll), vget_low_s8(w3h),  xhl);
            int16x8_t p3b = vmlal_s8(vmull_s8(vget_high_s8(w3l), xlh), vget_high_s8(w3h), xhh);
            int32x4_t a3  = vpadalq_s16(vpaddlq_s16(p3a), p3b);

            int32x4_t isum = vpaddq_s32(vpaddq_s32(a0, a1), vpaddq_s32(a2, a3));
            uint16x4_t dh4 = vdup_n_u16(0);
            dh4 = vld1_lane_u16(&w0[b].d, dh4, 0);
            dh4 = vld1_lane_u16(&w1[b].d, dh4, 1);
            dh4 = vld1_lane_u16(&w2[b].d, dh4, 2);
            dh4 = vld1_lane_u16(&w3[b].d, dh4, 3);
            float32x4_t dw4 = vcvt_f32_f16(vreinterpret_f16_u16(dh4));
            fs = vmlaq_n_f32(fs, vmulq_f32(dw4, vcvtq_f32_s32(isum)), x[b].d);
        }
        vst1q_f32(y + r, fs);
    }
    for (; r + 2 <= r1; r += 2) {
        const block_q8_0_t *w0 = w + (size_t)r * nb;
        const block_q8_0_t *w1 = w0 + nb;
        float32x4_t fs = vdupq_n_f32(0.0f);
        for (int b = 0; b < nb; b++) {
            const int8x16_t xl = vld1q_s8(x[b].qs), xh = vld1q_s8(x[b].qs + 16);
            const int8x16_t w0l = vld1q_s8(w0[b].qs), w0h = vld1q_s8(w0[b].qs + 16);
            int16x8_t p0a = vmlal_s8(vmull_s8(vget_low_s8(w0l),  vget_low_s8(xl)),  vget_low_s8(w0h),  vget_low_s8(xh));
            int16x8_t p0b = vmlal_s8(vmull_s8(vget_high_s8(w0l), vget_high_s8(xl)), vget_high_s8(w0h), vget_high_s8(xh));
            int32x4_t a0  = vpadalq_s16(vpaddlq_s16(p0a), p0b);

            const int8x16_t w1l = vld1q_s8(w1[b].qs), w1h = vld1q_s8(w1[b].qs + 16);
            int16x8_t p1a = vmlal_s8(vmull_s8(vget_low_s8(w1l),  vget_low_s8(xl)),  vget_low_s8(w1h),  vget_low_s8(xh));
            int16x8_t p1b = vmlal_s8(vmull_s8(vget_high_s8(w1l), vget_high_s8(xl)), vget_high_s8(w1h), vget_high_s8(xh));
            int32x4_t a1  = vpadalq_s16(vpaddlq_s16(p1a), p1b);

            int32x4_t isum = vpaddq_s32(vpaddq_s32(a0, a1), vdupq_n_s32(0));
            uint16x4_t dh4 = vdup_n_u16(0);
            dh4 = vld1_lane_u16(&w0[b].d, dh4, 0);
            dh4 = vld1_lane_u16(&w1[b].d, dh4, 1);
            float32x4_t dw4 = vcvt_f32_f16(vreinterpret_f16_u16(dh4));
            fs = vmlaq_n_f32(fs, vmulq_f32(dw4, vcvtq_f32_s32(isum)), x[b].d);
        }
        y[r] = vgetq_lane_f32(fs, 0);
        y[r + 1] = vgetq_lane_f32(fs, 1);
    }
    for (; r < r1; r++) {
        const block_q8_0_t *w0 = w + (size_t)r * nb;
        float s0 = 0.0f;
        for (int b = 0; b < nb; b++) {
            const int8x16_t xl = vld1q_s8(x[b].qs), xh = vld1q_s8(x[b].qs + 16);
            const int8x16_t w0l = vld1q_s8(w0[b].qs), w0h = vld1q_s8(w0[b].qs + 16);
            int16x8_t p0a = vmlal_s8(vmull_s8(vget_low_s8(w0l),  vget_low_s8(xl)),  vget_low_s8(w0h),  vget_low_s8(xh));
            int16x8_t p0b = vmlal_s8(vmull_s8(vget_high_s8(w0l), vget_high_s8(xl)), vget_high_s8(w0h), vget_high_s8(xh));
            int32x4_t a0  = vpadalq_s16(vpaddlq_s16(p0a), p0b);
            uint16x4_t dh = vld1_lane_u16(&w0[b].d, vdup_n_u16(0), 0);
            float dw = vgetq_lane_f32(vcvt_f32_f16(vreinterpret_f16_u16(dh)), 0);
            s0 += dw * x[b].d * (float)vaddvq_s32(a0);
        }
        y[r] = s0;
    }
}

#else /* Portable scalar fallback for non-ARM64 hosts */

static void gemv_q4_scalar(const uint8_t *w, const act_q8_0_t *x, float *y, int r0, int r1, int K) {
    const int nb = K / 32;
    for (int r = r0; r < r1; r++) {
        uint32_t rt = (uint32_t)r / 16u;
        uint32_t r_in = (uint32_t)r & 15u;
        uint32_t j = r_in & 7u;
        int is_hi = (r_in >= 8u);
        const uint8_t *row_tiles = w + (size_t)rt * nb * Q4_TILE_B;
        float acc = 0.0f;
        for (int b = 0; b < nb; b++) {
            const uint8_t *tp = row_tiles + (size_t)b * Q4_TILE_B;
            uint16_t dh;
            memcpy(&dh, tp + r_in * 2u, 2);
            float dw = bsct_f16_to_f32(dh);
            const uint8_t *bp = tp + 32;
            int32_t isum = 0;
            for (int g = 0; g < 8; g++) {
                uint8_t q[4] = {0, 0, 0, 0};
                for (int p = 0; p < 4; p++) {
                    uint8_t byte = bp[g * 32 + p * 8 + (int)j];
                    uint8_t nib = is_hi ? (uint8_t)(byte >> 4) : (uint8_t)(byte & 0x0Fu);
                    for (int c = 0; c < 4; c++) q[c] |= (uint8_t)(((nib >> c) & 1u) << p);
                }
                for (int c = 0; c < 4; c++) isum += ((int)q[c] - 8) * (int)x[b].qs[g * 4 + c];
            }
            acc += dw * x[b].d * (float)isum;
        }
        y[r] = acc;
    }
}

static void gemv_i2_scalar(const uint8_t *w, const act_q8_0_t *x, float *y, int r0, int r1, int K) {
    const int nb128 = K / 128;
    for (int r = r0; r < r1; r++) {
        uint32_t rt = (uint32_t)r / 16u;
        uint32_t r_in = (uint32_t)r & 15u;
        uint32_t j = r_in & 7u;
        int is_hi = (r_in >= 8u);
        const uint8_t *row_tiles = w + (size_t)rt * nb128 * I2_TILE_B;
        float acc = 0.0f;
        for (int b = 0; b < nb128; b++) {
            const uint8_t *tp = row_tiles + (size_t)b * I2_TILE_B;
            uint16_t dh;
            memcpy(&dh, tp + r_in * 2u, 2);
            float dw = bsct_f16_to_f32(dh);
            const uint8_t *bp = tp + 32;
            for (int sb = 0; sb < 4; sb++) {
                int32_t isum = 0;
                for (int g = 0; g < 8; g++) {
                    const uint8_t *grp = bp + (sb * 8 + g) * 16;
                    uint8_t pn = is_hi ? (uint8_t)(grp[j] >> 4) : (uint8_t)(grp[j] & 0x0Fu);
                    uint8_t nn = is_hi ? (uint8_t)(grp[8 + j] >> 4) : (uint8_t)(grp[8 + j] & 0x0Fu);
                    for (int c = 0; c < 4; c++) {
                        int t = (int)((pn >> c) & 1u) - (int)((nn >> c) & 1u);
                        isum += t * (int)x[b * 4 + sb].qs[g * 4 + c];
                    }
                }
                acc += dw * x[b * 4 + sb].d * (float)isum;
            }
        }
        y[r] = acc;
    }
}

void gemv_q4_tbl_nvz(const uint8_t *w, const act_q8_0_t *x, const lut16_t *luts, const int32_t *bsum, float *y, int r0, int r1, int K) {
    (void)luts; (void)bsum;
    gemv_q4_scalar(w, x, y, r0, r1, K);
}
void gemv_q4_tbl_s8(const uint8_t *w, const act_q8_0_t *q5, const lut8_t *l8, const int32_t *bsum5, float *y, int r0, int r1, int K) {
    (void)l8; (void)bsum5;
    gemv_q4_scalar(w, q5, y, r0, r1, K);
}
void gemm_q4_tbl_s8_b4(const uint8_t *w, const act_q8_0_t *xq_b, const lut8_t *l8_b, const int32_t *bsum_b, float *y, int r0, int r1, int N, int K, int B) {
    if (B <= 0) return;
    if (B > BISCUIT_TMAC_B) B = BISCUIT_TMAC_B;
    int nb = K / 32;
    for (int t = 0; t < B; t++) {
        gemv_q4_tbl_s8(
            w,
            xq_b + (size_t)t * (size_t)nb,
            l8_b + (size_t)t * (size_t)nb * 8u,
            bsum_b + (size_t)t * (size_t)nb,
            y + (size_t)t * (size_t)N,
            r0, r1, K
        );
    }
}
void gemm_q4_tile(const uint8_t *w, const int8_t *xt_buf, const float *xd_buf, float *y, int r0, int r1, int N, int K, int B) {
    if (B <= 0) return;
    if (B > BISCUIT_PREFILL_BATCH) B = BISCUIT_PREFILL_BATCH;
    const int nb = K / 32;
    const int ng = (B + 7) / 8;
    for (int r = r0; r < r1; r += 16) {
        const uint8_t *tbase = w + (size_t)(r / 16) * (size_t)nb * Q4_TILE_B;
        float fs[BISCUIT_PREFILL_BATCH][16];
        memset(fs, 0, (size_t)B * 16u * sizeof(float));
        for (int b = 0; b < nb; b++) {
            const uint8_t *tp = tbase + (size_t)b * Q4_TILE_B;
            float dw[16];
            for (int ri = 0; ri < 16; ri++) {
                uint16_t dh;
                memcpy(&dh, tp + (size_t)ri * 2u, 2);
                dw[ri] = bsct_f16_to_f32(dh);
            }
            const uint8_t *bp = tp + 32;
            int32_t isum[BISCUIT_PREFILL_BATCH][16];
            memset(isum, 0, (size_t)B * 16u * sizeof(int32_t));
            for (int g = 0; g < 8; g++) {
                uint8_t q[16][4];
                memset(q, 0, sizeof(q));
                for (int p = 0; p < 4; p++) {
                    for (int j = 0; j < 8; j++) {
                        uint8_t byte = bp[g * 32 + p * 8 + j];
                        uint8_t nlo = byte & 0x0Fu;
                        uint8_t nhi = (uint8_t)(byte >> 4);
                        for (int c = 0; c < 4; c++) {
                            q[j][c]     |= (uint8_t)(((nlo >> c) & 1u) << p);
                            q[j + 8][c] |= (uint8_t)(((nhi >> c) & 1u) << p);
                        }
                    }
                }
                for (int tg = 0; tg < ng; tg++) {
                    int t0 = tg * 8;
                    int tn = B - t0;
                    if (tn > 8) tn = 8;
                    const int8_t *xtp = xt_buf + ((size_t)b * (size_t)ng + (size_t)tg) * 256u + (size_t)(g * 4) * 8u;
                    for (int c = 0; c < 4; c++) {
                        for (int ri = 0; ri < 16; ri++) {
                            int32_t wv = (int32_t)q[ri][c] - 8;
                            for (int i = 0; i < tn; i++) {
                                isum[t0 + i][ri] += wv * (int32_t)xtp[c * 8 + i];
                            }
                        }
                    }
                }
            }
            for (int t = 0; t < B; t++) {
                float dx = xd_buf[(size_t)t * (size_t)nb + (size_t)b];
                for (int ri = 0; ri < 16; ri++) {
                    fs[t][ri] += dw[ri] * dx * (float)isum[t][ri];
                }
            }
        }
        for (int t = 0; t < B; t++) {
            memcpy(y + (size_t)t * (size_t)N + (size_t)r, fs[t], 16u * sizeof(float));
        }
    }
}
void gemv_i2_tbl_nvz(const uint8_t *w, const act_q8_0_t *x, const lut16_t *luts, float *y, int r0, int r1, int K) {
    (void)luts;
    gemv_i2_scalar(w, x, y, r0, r1, K);
}
void gemv_i2_tbl_s8(const uint8_t *w, const act_q8_0_t *q5, const lut8_t *l8, float *y, int r0, int r1, int K) {
    (void)l8;
    gemv_i2_scalar(w, q5, y, r0, r1, K);
}
void gemv_q8_smull(const block_q8_0_t *w, const act_q8_0_t *x, float *y, int r0, int r1, int K) {
    const int nb = K / 32;
    for (int r = r0; r < r1; r++) {
        const block_q8_0_t *wr = w + (size_t)r * nb;
        float acc = 0.0f;
        for (int b = 0; b < nb; b++) {
            int32_t isum = 0;
            for (int j = 0; j < 32; j++) isum += (int)wr[b].qs[j] * (int)x[b].qs[j];
            acc += bsct_f16_to_f32(wr[b].d) * x[b].d * (float)isum;
        }
        y[r] = acc;
    }
}
#endif /* __aarch64__ */

/* Vectorized helpers */
void vec_rms_norm(float *out, const float *x, const float *weight, int n, float eps) {
    float ss = 0.0f;
    int i = 0;
#if defined(__aarch64__)
    float32x4_t vss = vdupq_n_f32(0.0f);
    for (; i + 4 <= n; i += 4) {
        float32x4_t vx = vld1q_f32(x + i);
        vss = vmlaq_f32(vss, vx, vx);
    }
    ss = vaddvq_f32(vss);
#endif
    for (; i < n; i++) ss += x[i] * x[i];
    float scale = 1.0f / sqrtf(ss / (float)n + eps);
    i = 0;
#if defined(__aarch64__)
    float32x4_t vs = vdupq_n_f32(scale);
    for (; i + 4 <= n; i += 4) {
        float32x4_t vx = vld1q_f32(x + i);
        float32x4_t vw = vld1q_f32(weight + i);
        vst1q_f32(out + i, vmulq_f32(vmulq_f32(vx, vs), vw));
    }
#endif
    for (; i < n; i++) out[i] = x[i] * scale * weight[i];
}

void vec_add(float *dst, const float *src, int n) {
    int i = 0;
#if defined(__aarch64__)
    for (; i + 4 <= n; i += 4) {
        vst1q_f32(dst + i, vaddq_f32(vld1q_f32(dst + i), vld1q_f32(src + i)));
    }
#endif
    for (; i < n; i++) dst[i] += src[i];
}

void vec_scale(float *dst, float s, int n) {
    int i = 0;
#if defined(__aarch64__)
    float32x4_t vs = vdupq_n_f32(s);
    for (; i + 4 <= n; i += 4) {
        vst1q_f32(dst + i, vmulq_f32(vld1q_f32(dst + i), vs));
    }
#endif
    for (; i < n; i++) dst[i] *= s;
}

void vec_rope_precompute(const float *inv_freq, int half_dim, int pos, float *cos_out, float *sin_out) {
    float p = (float)pos;
    for (int i = 0; i < half_dim; i++) {
        float ang = p * inv_freq[i];
        cos_out[i] = cosf(ang);
        sin_out[i] = sinf(ang);
    }
}

void vec_rope_apply(float *v, int n_heads, int head_dim, const float *cos_t, const float *sin_t) {
    vec_rope_apply_partial(v, n_heads, head_dim, head_dim, cos_t, sin_t);
}

void vec_rope_apply_partial(float *v, int n_heads, int head_dim, int rotary_dim, const float *cos_t, const float *sin_t) {
    int half = rotary_dim / 2;
    for (int h = 0; h < n_heads; h++) {
        float *vh = v + (size_t)h * head_dim;
        int i = 0;
#if defined(__aarch64__)
        for (; i + 4 <= half; i += 4) {
            float32x4_t v0 = vld1q_f32(vh + i);
            float32x4_t v1 = vld1q_f32(vh + i + half);
            float32x4_t vc = vld1q_f32(cos_t + i);
            float32x4_t vs = vld1q_f32(sin_t + i);
            vst1q_f32(vh + i,        vsubq_f32(vmulq_f32(v0, vc), vmulq_f32(v1, vs)));
            vst1q_f32(vh + i + half, vaddq_f32(vmulq_f32(v1, vc), vmulq_f32(v0, vs)));
        }
#endif
        for (; i < half; i++) {
            float x0 = vh[i];
            float x1 = vh[i + half];
            float c = cos_t[i];
            float s = sin_t[i];
            vh[i]        = x0 * c - x1 * s;
            vh[i + half] = x1 * c + x0 * s;
        }
    }
}

void vec_gelu_tanh_mul(float *out, const float *gate, const float *up, int n) {
    int i = 0;
#if defined(__aarch64__)
    for (; i + 8 <= n; i += 8) {
        float32x4_t g0 = neon_gelu_sig2_f32(vld1q_f32(gate + i));
        float32x4_t g1 = neon_gelu_sig2_f32(vld1q_f32(gate + i + 4));
        vst1q_f32(out + i,     vmulq_f32(g0, vld1q_f32(up + i)));
        vst1q_f32(out + i + 4, vmulq_f32(g1, vld1q_f32(up + i + 4)));
    }
    for (; i + 4 <= n; i += 4) {
        float32x4_t g0 = neon_gelu_sig2_f32(vld1q_f32(gate + i));
        vst1q_f32(out + i, vmulq_f32(g0, vld1q_f32(up + i)));
    }
#endif
    const float kSqrt2OverPi = 0.7978845608028654f;
    const float kCoeff = 0.044715f;
    for (; i < n; i++) {
        float z = gate[i];
        float inner = kSqrt2OverPi * (z + kCoeff * z * z * z);
        float g = 0.5f * z * (1.0f + tanhf(inner));
        out[i] = g * up[i];
    }
}

void vec_silu_mul(float *out, const float *gate, const float *up, int n) {
    int i = 0;
#if defined(__aarch64__)
    for (; i + 8 <= n; i += 8) {
        float32x4_t g0 = neon_silu_f32(vld1q_f32(gate + i));
        float32x4_t g1 = neon_silu_f32(vld1q_f32(gate + i + 4));
        vst1q_f32(out + i,     vmulq_f32(g0, vld1q_f32(up + i)));
        vst1q_f32(out + i + 4, vmulq_f32(g1, vld1q_f32(up + i + 4)));
    }
    for (; i + 4 <= n; i += 4) {
        float32x4_t g0 = neon_silu_f32(vld1q_f32(gate + i));
        vst1q_f32(out + i, vmulq_f32(g0, vld1q_f32(up + i)));
    }
#endif
    for (; i < n; i++) {
        float z = gate[i];
        float s;
        if (z < -87.0f) s = 0.0f;
        else if (z > 87.0f) s = z;
        else s = z / (1.0f + expf(-z));
        out[i] = s * up[i];
    }
}

void vec_sigmoid_mul(float *out, const float *x, const float *gate, int n) {
    int i = 0;
#if defined(__aarch64__)
    for (; i + 8 <= n; i += 8) {
        float32x4_t s0 = neon_sigmoid_f32(vld1q_f32(gate + i));
        float32x4_t s1 = neon_sigmoid_f32(vld1q_f32(gate + i + 4));
        vst1q_f32(out + i,     vmulq_f32(vld1q_f32(x + i),     s0));
        vst1q_f32(out + i + 4, vmulq_f32(vld1q_f32(x + i + 4), s1));
    }
    for (; i + 4 <= n; i += 4) {
        float32x4_t s0 = neon_sigmoid_f32(vld1q_f32(gate + i));
        vst1q_f32(out + i, vmulq_f32(vld1q_f32(x + i), s0));
    }
#endif
    for (; i < n; i++) {
        float z = gate[i];
        float s;
        if (z < -87.0f) s = 0.0f;
        else if (z > 87.0f) s = 1.0f;
        else s = 1.0f / (1.0f + expf(-z));
        out[i] = x[i] * s;
    }
}

void vec_store_kv_f16(uint16_t *dst_f16, const float *src, int n) {
    int i = 0;
#if defined(__aarch64__)
    for (; i + 4 <= n; i += 4) {
        float16x4_t h = vcvt_f16_f32(vld1q_f32(src + i));
        vst1_u16(dst_f16 + i, vreinterpret_u16_f16(h));
    }
#endif
    for (; i < n; i++) dst_f16[i] = bsct_f32_to_f16(src[i]);
}

void vec_load_f16_to_f32(float *dst, const uint16_t *src_f16, int n) {
    int i = 0;
#if defined(__aarch64__)
    for (; i + 8 <= n; i += 8) {
        float32x4_t v0 = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(src_f16 + i)));
        float32x4_t v1 = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(src_f16 + i + 4)));
        vst1q_f32(dst + i, v0);
        vst1q_f32(dst + i + 4, v1);
    }
    for (; i + 4 <= n; i += 4) {
        float32x4_t v0 = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(src_f16 + i)));
        vst1q_f32(dst + i, v0);
    }
#endif
    for (; i < n; i++) dst[i] = bsct_f16_to_f32(src_f16[i]);
}

/* Qwen3.5 Gated DeltaNet kernels (pure ARMv8.0 NEON, zero FP16 ALU / LSE / DOT). */
void gemm_f16_matvec(const uint16_t *w, const float *x_in, int in_stride, float *y_out, int out_stride, int N, int K, int B) {
    for (int r = 0; r < N; r++) {
        const uint16_t *wr = w + (size_t)r * (size_t)K;
        for (int t = 0; t < B; t++) {
            const float *xt = x_in + (size_t)t * (size_t)in_stride;
            float sum = 0.0f;
            int i = 0;
#if defined(__aarch64__)
            float32x4_t a0 = vdupq_n_f32(0.0f);
            float32x4_t a1 = vdupq_n_f32(0.0f);
            for (; i + 8 <= K; i += 8) {
                float32x4_t w0 = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(wr + i)));
                float32x4_t w1 = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(wr + i + 4)));
                a0 = vmlaq_f32(a0, w0, vld1q_f32(xt + i));
                a1 = vmlaq_f32(a1, w1, vld1q_f32(xt + i + 4));
            }
            for (; i + 4 <= K; i += 4) {
                float32x4_t w0 = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(wr + i)));
                a0 = vmlaq_f32(a0, w0, vld1q_f32(xt + i));
            }
            sum = vaddvq_f32(vaddq_f32(a0, a1));
#endif
            for (; i < K; i++) sum += bsct_f16_to_f32(wr[i]) * xt[i];
            y_out[(size_t)t * (size_t)out_stride + (size_t)r] = sum;
        }
    }
}

void vec_causal_conv1d_step(float *out_silu, const float *x_in, float *conv_state, const float *weight, int conv_dim, int conv_k) {
    int st_len = conv_k - 1;
    if (conv_k == 4) {
        int c = 0;
#if defined(__aarch64__)
        for (; c + 4 <= conv_dim; c += 4) {
            float buf[4];
            for (int lane = 0; lane < 4; lane++) {
                int ch = c + lane;
                float *st = conv_state + (size_t)ch * 3u;
                const float *wc = weight + (size_t)ch * 4u;
                float x0 = st[0], x1 = st[1], x2 = st[2], x3 = x_in[ch];
                buf[lane] = wc[0] * x0 + wc[1] * x1 + wc[2] * x2 + wc[3] * x3;
                st[0] = x1; st[1] = x2; st[2] = x3;
            }
            vst1q_f32(out_silu + c, neon_silu_f32(vld1q_f32(buf)));
        }
#endif
        for (; c < conv_dim; c++) {
            float *st = conv_state + (size_t)c * 3u;
            const float *wc = weight + (size_t)c * 4u;
            float x0 = st[0], x1 = st[1], x2 = st[2], x3 = x_in[c];
            float acc = wc[0] * x0 + wc[1] * x1 + wc[2] * x2 + wc[3] * x3;
            st[0] = x1; st[1] = x2; st[2] = x3;
            if (acc < -87.0f) out_silu[c] = 0.0f;
            else if (acc > 87.0f) out_silu[c] = acc;
            else out_silu[c] = acc / (1.0f + expf(-acc));
        }
        return;
    }
    for (int c = 0; c < conv_dim; c++) {
        float *st = conv_state + (size_t)c * (size_t)st_len;
        const float *wc = weight + (size_t)c * (size_t)conv_k;
        float acc = 0.0f;
        for (int j = 0; j < st_len; j++) acc += wc[j] * st[j];
        float xn = x_in[c];
        acc += wc[st_len] * xn;
        for (int j = 0; j + 1 < st_len; j++) st[j] = st[j + 1];
        if (st_len > 0) st[st_len - 1] = xn;
        if (acc < -87.0f) out_silu[c] = 0.0f;
        else if (acc > 87.0f) out_silu[c] = acc;
        else out_silu[c] = acc / (1.0f + expf(-acc));
    }
}

void vec_dn_gated_rms_norm(float *out, const float *o, const float *z, const float *weight, int n_heads, int v_head_dim, float eps) {
    for (int h = 0; h < n_heads; h++) {
        const float *oh = o + (size_t)h * (size_t)v_head_dim;
        const float *zh = z + (size_t)h * (size_t)v_head_dim;
        float *yh = out + (size_t)h * (size_t)v_head_dim;
        float ss = 0.0f;
        int i = 0;
#if defined(__aarch64__)
        float32x4_t vss = vdupq_n_f32(0.0f);
        for (; i + 4 <= v_head_dim; i += 4) {
            float32x4_t vx = vld1q_f32(oh + i);
            vss = vmlaq_f32(vss, vx, vx);
        }
        ss = vaddvq_f32(vss);
#endif
        for (; i < v_head_dim; i++) ss += oh[i] * oh[i];
        float scale = 1.0f / sqrtf(ss / (float)v_head_dim + eps);
        i = 0;
#if defined(__aarch64__)
        float32x4_t vs = vdupq_n_f32(scale);
        for (; i + 4 <= v_head_dim; i += 4) {
            float32x4_t vo = vld1q_f32(oh + i);
            float32x4_t vw = vld1q_f32(weight + i);
            float32x4_t vz = vld1q_f32(zh + i);
            float32x4_t normed = vmulq_f32(vmulq_f32(vo, vs), vw);
            vst1q_f32(yh + i, vmulq_f32(normed, neon_silu_f32(vz)));
        }
#endif
        for (; i < v_head_dim; i++) {
            float gv = zh[i];
            float sz;
            if (gv < -87.0f) sz = 0.0f;
            else if (gv > 87.0f) sz = gv;
            else sz = gv / (1.0f + expf(-gv));
            yh[i] = oh[i] * scale * weight[i] * sz;
        }
    }
}

static inline void delta_l2norm_qk(
    const float *q_h,
    const float *k_h,
    float *qn,
    float *kn,
    int k_dim
) {
    /* L2 normalize q_h (with k_dim^-0.5 scaling) and k_h in FP32 (eps = 1e-6). */
    float qss = 0.0f, kss = 0.0f;
    int i = 0;
#if defined(__aarch64__)
    float32x4_t vqss = vdupq_n_f32(0.0f);
    float32x4_t vkss = vdupq_n_f32(0.0f);
    for (; i + 4 <= k_dim; i += 4) {
        float32x4_t vq = vld1q_f32(q_h + i);
        float32x4_t vk = vld1q_f32(k_h + i);
        vqss = vmlaq_f32(vqss, vq, vq);
        vkss = vmlaq_f32(vkss, vk, vk);
    }
    qss = vaddvq_f32(vqss);
    kss = vaddvq_f32(vkss);
#endif
    for (; i < k_dim; i++) {
        qss += q_h[i] * q_h[i];
        kss += k_h[i] * k_h[i];
    }
    float q_scale = (1.0f / sqrtf(qss + 1e-6f)) * (1.0f / sqrtf((float)k_dim));
    float k_scale = 1.0f / sqrtf(kss + 1e-6f);
    i = 0;
#if defined(__aarch64__)
    float32x4_t vqs = vdupq_n_f32(q_scale);
    float32x4_t vks = vdupq_n_f32(k_scale);
    for (; i + 4 <= k_dim; i += 4) {
        vst1q_f32(qn + i, vmulq_f32(vld1q_f32(q_h + i), vqs));
        vst1q_f32(kn + i, vmulq_f32(vld1q_f32(k_h + i), vks));
    }
#endif
    for (; i < k_dim; i++) {
        qn[i] = q_h[i] * q_scale;
        kn[i] = k_h[i] * k_scale;
    }
}

/* Column-blocked per-head state layout: [v_dim/8][k_dim][8] (tail [k_dim][v_dim%8] if needed).
 * Each 8-column strip is 128*8*2B = 2 KiB (FP16) or 4 KiB (FP32), staying 100% resident
 * in Cortex-A53's 32 KiB L1d across Pass 1, Pass 2, and all B tokens in chunked prefill. */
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
) {
    float qn[256];
    float kn[256];
    delta_l2norm_qk(q_h, k_h, qn, kn, k_dim);

    int j = 0;
    if (!state_is_fp16) {
        float *S = (float *)state_h;
        for (; j + 8 <= v_dim; j += 8) {
            float *strip = S + (size_t)j * (size_t)k_dim;
#if defined(__aarch64__)
            float32x4_t kv0 = vdupq_n_f32(0.0f);
            float32x4_t kv1 = vdupq_n_f32(0.0f);
            for (int ki = 0; ki < k_dim; ki++) {
                const float *sp = strip + (size_t)ki * 8u;
                float32x4_t vk = vdupq_n_f32(kn[ki]);
                kv0 = vmlaq_f32(kv0, vld1q_f32(sp),     vk);
                kv1 = vmlaq_f32(kv1, vld1q_f32(sp + 4), vk);
            }
            float32x4_t vd = vdupq_n_f32(decay);
            float32x4_t vb = vdupq_n_f32(beta);
            float32x4_t d0 = vmulq_f32(vsubq_f32(vld1q_f32(v_h + j),     vmulq_f32(kv0, vd)), vb);
            float32x4_t d1 = vmulq_f32(vsubq_f32(vld1q_f32(v_h + j + 4), vmulq_f32(kv1, vd)), vb);
            float32x4_t o0 = vdupq_n_f32(0.0f);
            float32x4_t o1 = vdupq_n_f32(0.0f);
            for (int ki = 0; ki < k_dim; ki++) {
                float *sp = strip + (size_t)ki * 8u;
                float32x4_t vk = vdupq_n_f32(kn[ki]);
                float32x4_t vq = vdupq_n_f32(qn[ki]);
                float32x4_t s0 = vmlaq_f32(vmulq_f32(vld1q_f32(sp),     vd), vk, d0);
                float32x4_t s1 = vmlaq_f32(vmulq_f32(vld1q_f32(sp + 4), vd), vk, d1);
                vst1q_f32(sp,     s0);
                vst1q_f32(sp + 4, s1);
                o0 = vmlaq_f32(o0, s0, vq);
                o1 = vmlaq_f32(o1, s1, vq);
            }
            vst1q_f32(o_h + j,     o0);
            vst1q_f32(o_h + j + 4, o1);
#else
            float kv[8] = {0}, dlt[8], oo[8] = {0};
            for (int ki = 0; ki < k_dim; ki++) {
                const float *sp = strip + (size_t)ki * 8u;
                float k_v = kn[ki];
                for (int c = 0; c < 8; c++) kv[c] += sp[c] * k_v;
            }
            for (int c = 0; c < 8; c++) dlt[c] = (v_h[j + c] - kv[c] * decay) * beta;
            for (int ki = 0; ki < k_dim; ki++) {
                float *sp = strip + (size_t)ki * 8u;
                float k_v = kn[ki], q_v = qn[ki];
                for (int c = 0; c < 8; c++) {
                    float sn = sp[c] * decay + k_v * dlt[c];
                    sp[c] = sn;
                    oo[c] += sn * q_v;
                }
            }
            memcpy(o_h + j, oo, 8u * sizeof(float));
#endif
        }
        if (j < v_dim) {
            int rem = v_dim - j;
            float *strip = S + (size_t)j * (size_t)k_dim;
            float kv[8] = {0}, dlt[8], oo[8] = {0};
            for (int ki = 0; ki < k_dim; ki++) {
                const float *sp = strip + (size_t)ki * (size_t)rem;
                float k_v = kn[ki];
                for (int c = 0; c < rem; c++) kv[c] += sp[c] * k_v;
            }
            for (int c = 0; c < rem; c++) dlt[c] = (v_h[j + c] - kv[c] * decay) * beta;
            for (int ki = 0; ki < k_dim; ki++) {
                float *sp = strip + (size_t)ki * (size_t)rem;
                float k_v = kn[ki], q_v = qn[ki];
                for (int c = 0; c < rem; c++) {
                    float sn = sp[c] * decay + k_v * dlt[c];
                    sp[c] = sn;
                    oo[c] += sn * q_v;
                }
            }
            memcpy(o_h + j, oo, (size_t)rem * sizeof(float));
        }
    } else {
        uint16_t *S16 = (uint16_t *)state_h;
        for (; j + 8 <= v_dim; j += 8) {
            uint16_t *strip = S16 + (size_t)j * (size_t)k_dim;
#if defined(__aarch64__)
            float32x4_t kv0 = vdupq_n_f32(0.0f);
            float32x4_t kv1 = vdupq_n_f32(0.0f);
            for (int ki = 0; ki < k_dim; ki++) {
                const uint16_t *sp = strip + (size_t)ki * 8u;
                float16x8_t sh = vreinterpretq_f16_u16(vld1q_u16(sp));
                float32x4_t vk = vdupq_n_f32(kn[ki]);
                kv0 = vmlaq_f32(kv0, vcvt_f32_f16(vget_low_f16(sh)), vk);
                kv1 = vmlaq_f32(kv1, vcvt_high_f32_f16(sh),          vk);
            }
            float32x4_t vd = vdupq_n_f32(decay);
            float32x4_t vb = vdupq_n_f32(beta);
            float32x4_t d0 = vmulq_f32(vsubq_f32(vld1q_f32(v_h + j),     vmulq_f32(kv0, vd)), vb);
            float32x4_t d1 = vmulq_f32(vsubq_f32(vld1q_f32(v_h + j + 4), vmulq_f32(kv1, vd)), vb);
            float32x4_t o0 = vdupq_n_f32(0.0f);
            float32x4_t o1 = vdupq_n_f32(0.0f);
            for (int ki = 0; ki < k_dim; ki++) {
                uint16_t *sp = strip + (size_t)ki * 8u;
                float16x8_t sh = vreinterpretq_f16_u16(vld1q_u16(sp));
                float32x4_t s0 = vcvt_f32_f16(vget_low_f16(sh));
                float32x4_t s1 = vcvt_high_f32_f16(sh);
                float32x4_t vk = vdupq_n_f32(kn[ki]);
                float32x4_t vq = vdupq_n_f32(qn[ki]);
                s0 = vmlaq_f32(vmulq_f32(s0, vd), vk, d0);
                s1 = vmlaq_f32(vmulq_f32(s1, vd), vk, d1);
                vst1q_u16(sp, vreinterpretq_u16_f16(vcvt_high_f16_f32(vcvt_f16_f32(s0), s1)));
                o0 = vmlaq_f32(o0, s0, vq);
                o1 = vmlaq_f32(o1, s1, vq);
            }
            vst1q_f32(o_h + j,     o0);
            vst1q_f32(o_h + j + 4, o1);
#else
            float kv[8] = {0}, dlt[8], oo[8] = {0};
            for (int ki = 0; ki < k_dim; ki++) {
                const uint16_t *sp = strip + (size_t)ki * 8u;
                float k_v = kn[ki];
                for (int c = 0; c < 8; c++) kv[c] += bsct_f16_to_f32(sp[c]) * k_v;
            }
            for (int c = 0; c < 8; c++) dlt[c] = (v_h[j + c] - kv[c] * decay) * beta;
            for (int ki = 0; ki < k_dim; ki++) {
                uint16_t *sp = strip + (size_t)ki * 8u;
                float k_v = kn[ki], q_v = qn[ki];
                for (int c = 0; c < 8; c++) {
                    float sn = bsct_f16_to_f32(sp[c]) * decay + k_v * dlt[c];
                    sp[c] = bsct_f32_to_f16(sn);
                    oo[c] += sn * q_v;
                }
            }
            memcpy(o_h + j, oo, 8u * sizeof(float));
#endif
        }
        if (j < v_dim) {
            int rem = v_dim - j;
            uint16_t *strip = S16 + (size_t)j * (size_t)k_dim;
            float kv[8] = {0}, dlt[8], oo[8] = {0};
            for (int ki = 0; ki < k_dim; ki++) {
                const uint16_t *sp = strip + (size_t)ki * (size_t)rem;
                float k_v = kn[ki];
                for (int c = 0; c < rem; c++) kv[c] += bsct_f16_to_f32(sp[c]) * k_v;
            }
            for (int c = 0; c < rem; c++) dlt[c] = (v_h[j + c] - kv[c] * decay) * beta;
            for (int ki = 0; ki < k_dim; ki++) {
                uint16_t *sp = strip + (size_t)ki * (size_t)rem;
                float k_v = kn[ki], q_v = qn[ki];
                for (int c = 0; c < rem; c++) {
                    float sn = bsct_f16_to_f32(sp[c]) * decay + k_v * dlt[c];
                    sp[c] = bsct_f32_to_f16(sn);
                    oo[c] += sn * q_v;
                }
            }
            memcpy(o_h + j, oo, (size_t)rem * sizeof(float));
        }
    }
}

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
) {
    if (B <= 0) return;
    if (B == 1 || k_dim > 256) {
        for (int t = 0; t < B; t++) {
            gated_delta_step_head(
                o_h + (size_t)t * (size_t)out_stride,
                state_h, state_is_fp16,
                q_h + (size_t)t * (size_t)q_stride,
                k_h + (size_t)t * (size_t)k_stride,
                v_h + (size_t)t * (size_t)v_stride,
                decay[(size_t)t * (size_t)decay_stride],
                beta[(size_t)t * (size_t)beta_stride],
                k_dim, v_dim
            );
        }
        return;
    }

    for (int off = 0; off < B; off += BISCUIT_DELTA_CHUNK) {
        int bc = B - off;
        if (bc > BISCUIT_DELTA_CHUNK) bc = BISCUIT_DELTA_CHUNK;

        float qn_all[BISCUIT_DELTA_CHUNK * 256];
        float kn_all[BISCUIT_DELTA_CHUNK * 256];
        float decay_t[BISCUIT_DELTA_CHUNK];
        float beta_t[BISCUIT_DELTA_CHUNK];

        for (int t = 0; t < bc; t++) {
            int ti = off + t;
            delta_l2norm_qk(
                q_h + (size_t)ti * (size_t)q_stride,
                k_h + (size_t)ti * (size_t)k_stride,
                qn_all + (size_t)t * (size_t)k_dim,
                kn_all + (size_t)t * (size_t)k_dim,
                k_dim
            );
            decay_t[t] = decay[(size_t)ti * (size_t)decay_stride];
            beta_t[t]  = beta[(size_t)ti * (size_t)beta_stride];
        }

        int j = 0;
        if (!state_is_fp16) {
            float *S = (float *)state_h;
            for (; j + 8 <= v_dim; j += 8) {
                float *strip = S + (size_t)j * (size_t)k_dim;
#if defined(__aarch64__)
                /* Pass 1 once for t=0 brings the 4 KiB strip into L1d; subsequent tokens
                 * fuse next-token kv_mem directly into Pass 2 with bit-exact order! */
                float32x4_t kv0 = vdupq_n_f32(0.0f);
                float32x4_t kv1 = vdupq_n_f32(0.0f);
                const float *kn0 = kn_all;
                for (int ki = 0; ki < k_dim; ki++) {
                    const float *sp = strip + (size_t)ki * 8u;
                    float32x4_t vk = vdupq_n_f32(kn0[ki]);
                    kv0 = vmlaq_f32(kv0, vld1q_f32(sp),     vk);
                    kv1 = vmlaq_f32(kv1, vld1q_f32(sp + 4), vk);
                }
                for (int t = 0; t < bc; t++) {
                    const float *vt = v_h + (size_t)(off + t) * (size_t)v_stride + (size_t)j;
                    float32x4_t vd = vdupq_n_f32(decay_t[t]);
                    float32x4_t vb = vdupq_n_f32(beta_t[t]);
                    float32x4_t d0 = vmulq_f32(vsubq_f32(vld1q_f32(vt),     vmulq_f32(kv0, vd)), vb);
                    float32x4_t d1 = vmulq_f32(vsubq_f32(vld1q_f32(vt + 4), vmulq_f32(kv1, vd)), vb);
                    const float *knc = kn_all + (size_t)t * (size_t)k_dim;
                    const float *qnc = qn_all + (size_t)t * (size_t)k_dim;
                    float32x4_t o0 = vdupq_n_f32(0.0f);
                    float32x4_t o1 = vdupq_n_f32(0.0f);
                    if (t + 1 < bc) {
                        const float *knn = kn_all + (size_t)(t + 1) * (size_t)k_dim;
                        float32x4_t nkv0 = vdupq_n_f32(0.0f);
                        float32x4_t nkv1 = vdupq_n_f32(0.0f);
                        for (int ki = 0; ki < k_dim; ki++) {
                            float *sp = strip + (size_t)ki * 8u;
                            float32x4_t vk = vdupq_n_f32(knc[ki]);
                            float32x4_t vq = vdupq_n_f32(qnc[ki]);
                            float32x4_t vkn = vdupq_n_f32(knn[ki]);
                            float32x4_t s0 = vmlaq_f32(vmulq_f32(vld1q_f32(sp),     vd), vk, d0);
                            float32x4_t s1 = vmlaq_f32(vmulq_f32(vld1q_f32(sp + 4), vd), vk, d1);
                            vst1q_f32(sp,     s0);
                            vst1q_f32(sp + 4, s1);
                            o0 = vmlaq_f32(o0, s0, vq);
                            o1 = vmlaq_f32(o1, s1, vq);
                            nkv0 = vmlaq_f32(nkv0, s0, vkn);
                            nkv1 = vmlaq_f32(nkv1, s1, vkn);
                        }
                        kv0 = nkv0;
                        kv1 = nkv1;
                    } else {
                        for (int ki = 0; ki < k_dim; ki++) {
                            float *sp = strip + (size_t)ki * 8u;
                            float32x4_t vk = vdupq_n_f32(knc[ki]);
                            float32x4_t vq = vdupq_n_f32(qnc[ki]);
                            float32x4_t s0 = vmlaq_f32(vmulq_f32(vld1q_f32(sp),     vd), vk, d0);
                            float32x4_t s1 = vmlaq_f32(vmulq_f32(vld1q_f32(sp + 4), vd), vk, d1);
                            vst1q_f32(sp,     s0);
                            vst1q_f32(sp + 4, s1);
                            o0 = vmlaq_f32(o0, s0, vq);
                            o1 = vmlaq_f32(o1, s1, vq);
                        }
                    }
                    float *ot = o_h + (size_t)(off + t) * (size_t)out_stride + (size_t)j;
                    vst1q_f32(ot,     o0);
                    vst1q_f32(ot + 4, o1);
                }
#else
                float kv[8] = {0};
                const float *kn0 = kn_all;
                for (int ki = 0; ki < k_dim; ki++) {
                    const float *sp = strip + (size_t)ki * 8u;
                    float k_v = kn0[ki];
                    for (int c = 0; c < 8; c++) kv[c] += sp[c] * k_v;
                }
                for (int t = 0; t < bc; t++) {
                    const float *vt = v_h + (size_t)(off + t) * (size_t)v_stride + (size_t)j;
                    float dc = decay_t[t], bt = beta_t[t];
                    float dlt[8], oo[8] = {0}, nkv[8] = {0};
                    for (int c = 0; c < 8; c++) dlt[c] = (vt[c] - kv[c] * dc) * bt;
                    const float *knc = kn_all + (size_t)t * (size_t)k_dim;
                    const float *qnc = qn_all + (size_t)t * (size_t)k_dim;
                    const float *knn = (t + 1 < bc) ? (kn_all + (size_t)(t + 1) * (size_t)k_dim) : NULL;
                    for (int ki = 0; ki < k_dim; ki++) {
                        float *sp = strip + (size_t)ki * 8u;
                        float k_v = knc[ki], q_v = qnc[ki];
                        float kn_v = knn ? knn[ki] : 0.0f;
                        for (int c = 0; c < 8; c++) {
                            float sn = sp[c] * dc + k_v * dlt[c];
                            sp[c] = sn;
                            oo[c] += sn * q_v;
                            if (knn) nkv[c] += sn * kn_v;
                        }
                    }
                    memcpy(kv, nkv, sizeof(kv));
                    memcpy(o_h + (size_t)(off + t) * (size_t)out_stride + (size_t)j, oo, 8u * sizeof(float));
                }
#endif
            }
            if (j < v_dim) {
                int rem = v_dim - j;
                float *strip = S + (size_t)j * (size_t)k_dim;
                for (int t = 0; t < bc; t++) {
                    const float *vt = v_h + (size_t)(off + t) * (size_t)v_stride + (size_t)j;
                    const float *knc = kn_all + (size_t)t * (size_t)k_dim;
                    const float *qnc = qn_all + (size_t)t * (size_t)k_dim;
                    float dc = decay_t[t], bt = beta_t[t];
                    float kv[8] = {0}, dlt[8], oo[8] = {0};
                    for (int ki = 0; ki < k_dim; ki++) {
                        const float *sp = strip + (size_t)ki * (size_t)rem;
                        float k_v = knc[ki];
                        for (int c = 0; c < rem; c++) kv[c] += sp[c] * k_v;
                    }
                    for (int c = 0; c < rem; c++) dlt[c] = (vt[c] - kv[c] * dc) * bt;
                    for (int ki = 0; ki < k_dim; ki++) {
                        float *sp = strip + (size_t)ki * (size_t)rem;
                        float k_v = knc[ki], q_v = qnc[ki];
                        for (int c = 0; c < rem; c++) {
                            float sn = sp[c] * dc + k_v * dlt[c];
                            sp[c] = sn;
                            oo[c] += sn * q_v;
                        }
                    }
                    memcpy(o_h + (size_t)(off + t) * (size_t)out_stride + (size_t)j, oo, (size_t)rem * sizeof(float));
                }
            }
        } else {
            uint16_t *S16 = (uint16_t *)state_h;
            for (; j + 8 <= v_dim; j += 8) {
                uint16_t *strip = S16 + (size_t)j * (size_t)k_dim;
#if defined(__aarch64__)
                /* Pass 1 once for t=0 brings the 2 KiB FP16 strip into L1d; subsequent tokens
                 * round to FP16 in-place and fuse next-token kv_mem directly from the rounded
                 * FP16 lanes (bit-exact with sequential B=1 decode!). */
                float32x4_t kv0 = vdupq_n_f32(0.0f);
                float32x4_t kv1 = vdupq_n_f32(0.0f);
                const float *kn0 = kn_all;
                for (int ki = 0; ki < k_dim; ki++) {
                    const uint16_t *sp = strip + (size_t)ki * 8u;
                    float16x8_t sh = vreinterpretq_f16_u16(vld1q_u16(sp));
                    float32x4_t vk = vdupq_n_f32(kn0[ki]);
                    kv0 = vmlaq_f32(kv0, vcvt_f32_f16(vget_low_f16(sh)), vk);
                    kv1 = vmlaq_f32(kv1, vcvt_high_f32_f16(sh),          vk);
                }
                for (int t = 0; t < bc; t++) {
                    const float *vt = v_h + (size_t)(off + t) * (size_t)v_stride + (size_t)j;
                    float32x4_t vd = vdupq_n_f32(decay_t[t]);
                    float32x4_t vb = vdupq_n_f32(beta_t[t]);
                    float32x4_t d0 = vmulq_f32(vsubq_f32(vld1q_f32(vt),     vmulq_f32(kv0, vd)), vb);
                    float32x4_t d1 = vmulq_f32(vsubq_f32(vld1q_f32(vt + 4), vmulq_f32(kv1, vd)), vb);
                    const float *knc = kn_all + (size_t)t * (size_t)k_dim;
                    const float *qnc = qn_all + (size_t)t * (size_t)k_dim;
                    float32x4_t o0 = vdupq_n_f32(0.0f);
                    float32x4_t o1 = vdupq_n_f32(0.0f);
                    if (t + 1 < bc) {
                        const float *knn = kn_all + (size_t)(t + 1) * (size_t)k_dim;
                        float32x4_t nkv0 = vdupq_n_f32(0.0f);
                        float32x4_t nkv1 = vdupq_n_f32(0.0f);
                        for (int ki = 0; ki < k_dim; ki++) {
                            uint16_t *sp = strip + (size_t)ki * 8u;
                            float16x8_t sh = vreinterpretq_f16_u16(vld1q_u16(sp));
                            float32x4_t s0 = vcvt_f32_f16(vget_low_f16(sh));
                            float32x4_t s1 = vcvt_high_f32_f16(sh);
                            float32x4_t vk = vdupq_n_f32(knc[ki]);
                            float32x4_t vq = vdupq_n_f32(qnc[ki]);
                            float32x4_t vkn = vdupq_n_f32(knn[ki]);
                            s0 = vmlaq_f32(vmulq_f32(s0, vd), vk, d0);
                            s1 = vmlaq_f32(vmulq_f32(s1, vd), vk, d1);
                            o0 = vmlaq_f32(o0, s0, vq);
                            o1 = vmlaq_f32(o1, s1, vq);
                            float16x4_t h0 = vcvt_f16_f32(s0);
                            float16x4_t h1 = vcvt_f16_f32(s1);
                            vst1q_u16(sp, vreinterpretq_u16_f16(vcombine_f16(h0, h1)));
                            nkv0 = vmlaq_f32(nkv0, vcvt_f32_f16(h0), vkn);
                            nkv1 = vmlaq_f32(nkv1, vcvt_f32_f16(h1), vkn);
                        }
                        kv0 = nkv0;
                        kv1 = nkv1;
                    } else {
                        for (int ki = 0; ki < k_dim; ki++) {
                            uint16_t *sp = strip + (size_t)ki * 8u;
                            float16x8_t sh = vreinterpretq_f16_u16(vld1q_u16(sp));
                            float32x4_t s0 = vcvt_f32_f16(vget_low_f16(sh));
                            float32x4_t s1 = vcvt_high_f32_f16(sh);
                            float32x4_t vk = vdupq_n_f32(knc[ki]);
                            float32x4_t vq = vdupq_n_f32(qnc[ki]);
                            s0 = vmlaq_f32(vmulq_f32(s0, vd), vk, d0);
                            s1 = vmlaq_f32(vmulq_f32(s1, vd), vk, d1);
                            vst1q_u16(sp, vreinterpretq_u16_f16(vcvt_high_f16_f32(vcvt_f16_f32(s0), s1)));
                            o0 = vmlaq_f32(o0, s0, vq);
                            o1 = vmlaq_f32(o1, s1, vq);
                        }
                    }
                    float *ot = o_h + (size_t)(off + t) * (size_t)out_stride + (size_t)j;
                    vst1q_f32(ot,     o0);
                    vst1q_f32(ot + 4, o1);
                }
#else
                float kv[8] = {0};
                const float *kn0 = kn_all;
                for (int ki = 0; ki < k_dim; ki++) {
                    const uint16_t *sp = strip + (size_t)ki * 8u;
                    float k_v = kn0[ki];
                    for (int c = 0; c < 8; c++) kv[c] += bsct_f16_to_f32(sp[c]) * k_v;
                }
                for (int t = 0; t < bc; t++) {
                    const float *vt = v_h + (size_t)(off + t) * (size_t)v_stride + (size_t)j;
                    float dc = decay_t[t], bt = beta_t[t];
                    float dlt[8], oo[8] = {0}, nkv[8] = {0};
                    for (int c = 0; c < 8; c++) dlt[c] = (vt[c] - kv[c] * dc) * bt;
                    const float *knc = kn_all + (size_t)t * (size_t)k_dim;
                    const float *qnc = qn_all + (size_t)t * (size_t)k_dim;
                    const float *knn = (t + 1 < bc) ? (kn_all + (size_t)(t + 1) * (size_t)k_dim) : NULL;
                    for (int ki = 0; ki < k_dim; ki++) {
                        uint16_t *sp = strip + (size_t)ki * 8u;
                        float k_v = knc[ki], q_v = qnc[ki];
                        float kn_v = knn ? knn[ki] : 0.0f;
                        for (int c = 0; c < 8; c++) {
                            float sn = bsct_f16_to_f32(sp[c]) * dc + k_v * dlt[c];
                            uint16_t h16 = bsct_f32_to_f16(sn);
                            sp[c] = h16;
                            oo[c] += sn * q_v;
                            if (knn) nkv[c] += bsct_f16_to_f32(h16) * kn_v;
                        }
                    }
                    memcpy(kv, nkv, sizeof(kv));
                    memcpy(o_h + (size_t)(off + t) * (size_t)out_stride + (size_t)j, oo, 8u * sizeof(float));
                }
#endif
            }
            if (j < v_dim) {
                int rem = v_dim - j;
                uint16_t *strip = S16 + (size_t)j * (size_t)k_dim;
                for (int t = 0; t < bc; t++) {
                    const float *vt = v_h + (size_t)(off + t) * (size_t)v_stride + (size_t)j;
                    const float *knc = kn_all + (size_t)t * (size_t)k_dim;
                    const float *qnc = qn_all + (size_t)t * (size_t)k_dim;
                    float dc = decay_t[t], bt = beta_t[t];
                    float kv[8] = {0}, dlt[8], oo[8] = {0};
                    for (int ki = 0; ki < k_dim; ki++) {
                        const uint16_t *sp = strip + (size_t)ki * (size_t)rem;
                        float k_v = knc[ki];
                        for (int c = 0; c < rem; c++) kv[c] += bsct_f16_to_f32(sp[c]) * k_v;
                    }
                    for (int c = 0; c < rem; c++) dlt[c] = (vt[c] - kv[c] * dc) * bt;
                    for (int ki = 0; ki < k_dim; ki++) {
                        uint16_t *sp = strip + (size_t)ki * (size_t)rem;
                        float k_v = knc[ki], q_v = qnc[ki];
                        for (int c = 0; c < rem; c++) {
                            float sn = bsct_f16_to_f32(sp[c]) * dc + k_v * dlt[c];
                            sp[c] = bsct_f32_to_f16(sn);
                            oo[c] += sn * q_v;
                        }
                    }
                    memcpy(o_h + (size_t)(off + t) * (size_t)out_stride + (size_t)j, oo, (size_t)rem * sizeof(float));
                }
            }
        }
    }
}

void kv_quantize_q8_0(block_q8_0_t *dst, const float *src, int n) {
    int nb = n / 32;
    for (int b = 0; b < nb; b++) {
        const float *xb = src + (size_t)b * 32u;
#if defined(__aarch64__)
        float32x4_t x0 = vld1q_f32(xb + 0);
        float32x4_t x1 = vld1q_f32(xb + 4);
        float32x4_t x2 = vld1q_f32(xb + 8);
        float32x4_t x3 = vld1q_f32(xb + 12);
        float32x4_t x4 = vld1q_f32(xb + 16);
        float32x4_t x5 = vld1q_f32(xb + 20);
        float32x4_t x6 = vld1q_f32(xb + 24);
        float32x4_t x7 = vld1q_f32(xb + 28);
        float32x4_t m01 = vmaxq_f32(vabsq_f32(x0), vabsq_f32(x1));
        float32x4_t m23 = vmaxq_f32(vabsq_f32(x2), vabsq_f32(x3));
        float32x4_t m45 = vmaxq_f32(vabsq_f32(x4), vabsq_f32(x5));
        float32x4_t m67 = vmaxq_f32(vabsq_f32(x6), vabsq_f32(x7));
        float amax = vmaxvq_f32(vmaxq_f32(vmaxq_f32(m01, m23), vmaxq_f32(m45, m67)));
        float d = amax > 0.0f ? amax / 127.0f : 0.0f;
        uint16_t dh = bsct_f32_to_f16(d);
        float dq = bsct_f16_to_f32(dh);
        float id = dq > 0.0f ? 1.0f / dq : 0.0f;
        dst[b].d = dh;
        int16x8_t q01 = vcombine_s16(vqmovn_s32(vcvtnq_s32_f32(vmulq_n_f32(x0, id))),
                                     vqmovn_s32(vcvtnq_s32_f32(vmulq_n_f32(x1, id))));
        int16x8_t q23 = vcombine_s16(vqmovn_s32(vcvtnq_s32_f32(vmulq_n_f32(x2, id))),
                                     vqmovn_s32(vcvtnq_s32_f32(vmulq_n_f32(x3, id))));
        int16x8_t q45 = vcombine_s16(vqmovn_s32(vcvtnq_s32_f32(vmulq_n_f32(x4, id))),
                                     vqmovn_s32(vcvtnq_s32_f32(vmulq_n_f32(x5, id))));
        int16x8_t q67 = vcombine_s16(vqmovn_s32(vcvtnq_s32_f32(vmulq_n_f32(x6, id))),
                                     vqmovn_s32(vcvtnq_s32_f32(vmulq_n_f32(x7, id))));
        int8x16_t vmin_v = vdupq_n_s8(-127);
        int8x16_t lo = vmaxq_s8(vcombine_s8(vqmovn_s16(q01), vqmovn_s16(q23)), vmin_v);
        int8x16_t hi = vmaxq_s8(vcombine_s8(vqmovn_s16(q45), vqmovn_s16(q67)), vmin_v);
        vst1q_s8(dst[b].qs, lo);
        vst1q_s8(dst[b].qs + 16, hi);
#else
        float amax = 0.0f;
        for (int j = 0; j < 32; j++) {
            float a = fabsf(xb[j]);
            if (a > amax) amax = a;
        }
        float d = amax > 0.0f ? amax / 127.0f : 0.0f;
        uint16_t dh = bsct_f32_to_f16(d);
        float dq = bsct_f16_to_f32(dh);
        float id = dq > 0.0f ? 1.0f / dq : 0.0f;
        dst[b].d = dh;
        for (int j = 0; j < 32; j++) {
            int v = (int)lrintf(xb[j] * id);
            if (v > 127) v = 127;
            if (v < -127) v = -127;
            dst[b].qs[j] = (int8_t)v;
        }
#endif
    }
}

static inline float dot_f32_f16(const float *q, const uint16_t *k_f16, int n) {
    int i = 0;
    float sum = 0.0f;
#if defined(__aarch64__)
    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);
    for (; i + 8 <= n; i += 8) {
        float32x4_t k0 = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(k_f16 + i)));
        float32x4_t k1 = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(k_f16 + i + 4)));
        acc0 = vmlaq_f32(acc0, vld1q_f32(q + i), k0);
        acc1 = vmlaq_f32(acc1, vld1q_f32(q + i + 4), k1);
    }
    sum = vaddvq_f32(vaddq_f32(acc0, acc1));
#endif
    for (; i < n; i++) sum += q[i] * bsct_f16_to_f32(k_f16[i]);
    return sum;
}

static inline void dot4_f32_f16(
    const float *q0, const float *q1, const float *q2, const float *q3,
    const uint16_t *k_f16, int n,
    float *d0, float *d1, float *d2, float *d3
) {
    int i = 0;
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
#if defined(__aarch64__)
    float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
    float32x4_t a2 = vdupq_n_f32(0.0f), a3 = vdupq_n_f32(0.0f);
    for (; i + 8 <= n; i += 8) {
        float32x4_t k0 = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(k_f16 + i)));
        float32x4_t k1 = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(k_f16 + i + 4)));
        a0 = vmlaq_f32(a0, vld1q_f32(q0 + i), k0);
        a1 = vmlaq_f32(a1, vld1q_f32(q1 + i), k0);
        a2 = vmlaq_f32(a2, vld1q_f32(q2 + i), k0);
        a3 = vmlaq_f32(a3, vld1q_f32(q3 + i), k0);
        a0 = vmlaq_f32(a0, vld1q_f32(q0 + i + 4), k1);
        a1 = vmlaq_f32(a1, vld1q_f32(q1 + i + 4), k1);
        a2 = vmlaq_f32(a2, vld1q_f32(q2 + i + 4), k1);
        a3 = vmlaq_f32(a3, vld1q_f32(q3 + i + 4), k1);
    }
    for (; i + 4 <= n; i += 4) {
        float32x4_t k0 = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(k_f16 + i)));
        a0 = vmlaq_f32(a0, vld1q_f32(q0 + i), k0);
        a1 = vmlaq_f32(a1, vld1q_f32(q1 + i), k0);
        a2 = vmlaq_f32(a2, vld1q_f32(q2 + i), k0);
        a3 = vmlaq_f32(a3, vld1q_f32(q3 + i), k0);
    }
    s0 = vaddvq_f32(a0);
    s1 = vaddvq_f32(a1);
    s2 = vaddvq_f32(a2);
    s3 = vaddvq_f32(a3);
#endif
    for (; i < n; i++) {
        float kv = bsct_f16_to_f32(k_f16[i]);
        s0 += q0[i] * kv;
        s1 += q1[i] * kv;
        s2 += q2[i] * kv;
        s3 += q3[i] * kv;
    }
    *d0 = s0; *d1 = s1; *d2 = s2; *d3 = s3;
}

static inline void axpy_f16_to_f32(float *out, const uint16_t *v_f16, float a, int n) {
    int i = 0;
#if defined(__aarch64__)
    float32x4_t va = vdupq_n_f32(a);
    for (; i + 8 <= n; i += 8) {
        float32x4_t v0 = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(v_f16 + i)));
        float32x4_t v1 = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(v_f16 + i + 4)));
        vst1q_f32(out + i,     vmlaq_f32(vld1q_f32(out + i),     v0, va));
        vst1q_f32(out + i + 4, vmlaq_f32(vld1q_f32(out + i + 4), v1, va));
    }
    for (; i + 4 <= n; i += 4) {
        float32x4_t vv = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(v_f16 + i)));
        vst1q_f32(out + i, vmlaq_f32(vld1q_f32(out + i), vv, va));
    }
#endif
    for (; i < n; i++) out[i] += a * bsct_f16_to_f32(v_f16[i]);
}

static inline void axpy4_f16_to_f32(
    float *o0, float *o1, float *o2, float *o3,
    const uint16_t *v_f16, float a0, float a1, float a2, float a3, int n
) {
    int i = 0;
#if defined(__aarch64__)
    float32x4_t va0 = vdupq_n_f32(a0), va1 = vdupq_n_f32(a1);
    float32x4_t va2 = vdupq_n_f32(a2), va3 = vdupq_n_f32(a3);
    for (; i + 4 <= n; i += 4) {
        float32x4_t vv = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(v_f16 + i)));
        vst1q_f32(o0 + i, vmlaq_f32(vld1q_f32(o0 + i), vv, va0));
        vst1q_f32(o1 + i, vmlaq_f32(vld1q_f32(o1 + i), vv, va1));
        vst1q_f32(o2 + i, vmlaq_f32(vld1q_f32(o2 + i), vv, va2));
        vst1q_f32(o3 + i, vmlaq_f32(vld1q_f32(o3 + i), vv, va3));
    }
#endif
    for (; i < n; i++) {
        float vv = bsct_f16_to_f32(v_f16[i]);
        o0[i] += a0 * vv;
        o1[i] += a1 * vv;
        o2[i] += a2 * vv;
        o3[i] += a3 * vv;
    }
}

static inline float vec_exp_sub_sum(float *s, int n, float max_s) {
    int i = 0;
    float sum_e = 0.0f;
#if defined(__aarch64__)
    float32x4_t vmax = vdupq_n_f32(max_s);
    float32x4_t vsum = vdupq_n_f32(0.0f);
    for (; i + 4 <= n; i += 4) {
        float32x4_t e = neon_exp_f32(vsubq_f32(vld1q_f32(s + i), vmax));
        vst1q_f32(s + i, e);
        vsum = vaddq_f32(vsum, e);
    }
    sum_e = vaddvq_f32(vsum);
#endif
    for (; i < n; i++) {
        float e = expf(s[i] - max_s);
        s[i] = e;
        sum_e += e;
    }
    return sum_e;
}

static inline void dot2_f32_f16(
    const float *q0, const float *q1,
    const uint16_t *k_f16, int n,
    float *d0, float *d1
) {
    int i = 0;
    float s0 = 0.0f, s1 = 0.0f;
#if defined(__aarch64__)
    float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
    for (; i + 8 <= n; i += 8) {
        float32x4_t k0 = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(k_f16 + i)));
        float32x4_t k1 = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(k_f16 + i + 4)));
        a0 = vmlaq_f32(a0, vld1q_f32(q0 + i), k0);
        a1 = vmlaq_f32(a1, vld1q_f32(q1 + i), k0);
        a0 = vmlaq_f32(a0, vld1q_f32(q0 + i + 4), k1);
        a1 = vmlaq_f32(a1, vld1q_f32(q1 + i + 4), k1);
    }
    for (; i + 4 <= n; i += 4) {
        float32x4_t k0 = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(k_f16 + i)));
        a0 = vmlaq_f32(a0, vld1q_f32(q0 + i), k0);
        a1 = vmlaq_f32(a1, vld1q_f32(q1 + i), k0);
    }
    s0 = vaddvq_f32(a0);
    s1 = vaddvq_f32(a1);
#endif
    for (; i < n; i++) {
        float kv = bsct_f16_to_f32(k_f16[i]);
        s0 += q0[i] * kv;
        s1 += q1[i] * kv;
    }
    *d0 = s0; *d1 = s1;
}

static inline void axpy2_f16_to_f32(
    float *o0, float *o1,
    const uint16_t *v_f16, float a0, float a1, int n
) {
    int i = 0;
#if defined(__aarch64__)
    float32x4_t va0 = vdupq_n_f32(a0), va1 = vdupq_n_f32(a1);
    for (; i + 4 <= n; i += 4) {
        float32x4_t vv = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(v_f16 + i)));
        vst1q_f32(o0 + i, vmlaq_f32(vld1q_f32(o0 + i), vv, va0));
        vst1q_f32(o1 + i, vmlaq_f32(vld1q_f32(o1 + i), vv, va1));
    }
#endif
    for (; i < n; i++) {
        float vv = bsct_f16_to_f32(v_f16[i]);
        o0[i] += a0 * vv;
        o1[i] += a1 * vv;
    }
}

static inline float dot_f32_q8(const float *q, const block_q8_0_t *k, int n_blocks) {
    float sum = 0.0f;
#if defined(__aarch64__)
    for (int b = 0; b < n_blocks; b++) {
        uint16x4_t dh = vld1_lane_u16(&k[b].d, vdup_n_u16(0), 0);
        float d = vgetq_lane_f32(vcvt_f32_f16(vreinterpret_f16_u16(dh)), 0);
        int8x16_t lo = vld1q_s8(k[b].qs);
        int8x16_t hi = vld1q_s8(k[b].qs + 16);
        int16x8_t lo0 = vmovl_s8(vget_low_s8(lo)), lo1 = vmovl_s8(vget_high_s8(lo));
        int16x8_t hi0 = vmovl_s8(vget_low_s8(hi)), hi1 = vmovl_s8(vget_high_s8(hi));
        const float *qb = q + (size_t)b * 32u;
        float32x4_t acc = vdupq_n_f32(0.0f);
        acc = vmlaq_f32(acc, vld1q_f32(qb + 0),  vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo0))));
        acc = vmlaq_f32(acc, vld1q_f32(qb + 4),  vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo0))));
        acc = vmlaq_f32(acc, vld1q_f32(qb + 8),  vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo1))));
        acc = vmlaq_f32(acc, vld1q_f32(qb + 12), vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo1))));
        acc = vmlaq_f32(acc, vld1q_f32(qb + 16), vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi0))));
        acc = vmlaq_f32(acc, vld1q_f32(qb + 20), vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi0))));
        acc = vmlaq_f32(acc, vld1q_f32(qb + 24), vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi1))));
        acc = vmlaq_f32(acc, vld1q_f32(qb + 28), vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi1))));
        sum += d * vaddvq_f32(acc);
    }
#else
    for (int b = 0; b < n_blocks; b++) {
        float d = bsct_f16_to_f32(k[b].d);
        const float *qb = q + (size_t)b * 32u;
        float bs = 0.0f;
        for (int j = 0; j < 32; j++) bs += qb[j] * (float)k[b].qs[j];
        sum += d * bs;
    }
#endif
    return sum;
}

static inline void dot2_f32_q8(
    const float *q0, const float *q1,
    const block_q8_0_t *k, int n_blocks,
    float *d0, float *d1
) {
    float s0 = 0.0f, s1 = 0.0f;
#if defined(__aarch64__)
    for (int b = 0; b < n_blocks; b++) {
        uint16x4_t dh = vld1_lane_u16(&k[b].d, vdup_n_u16(0), 0);
        float d = vgetq_lane_f32(vcvt_f32_f16(vreinterpret_f16_u16(dh)), 0);
        int8x16_t lo = vld1q_s8(k[b].qs);
        int8x16_t hi = vld1q_s8(k[b].qs + 16);
        int16x8_t lo0 = vmovl_s8(vget_low_s8(lo)), lo1 = vmovl_s8(vget_high_s8(lo));
        int16x8_t hi0 = vmovl_s8(vget_low_s8(hi)), hi1 = vmovl_s8(vget_high_s8(hi));
        float32x4_t kv[8] = {
            vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo0))),
            vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo0))),
            vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo1))),
            vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo1))),
            vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi0))),
            vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi0))),
            vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi1))),
            vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi1)))
        };
        const float *qb0 = q0 + (size_t)b * 32u;
        const float *qb1 = q1 + (size_t)b * 32u;
        float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
        for (int j = 0; j < 8; j++) {
            a0 = vmlaq_f32(a0, vld1q_f32(qb0 + j * 4), kv[j]);
            a1 = vmlaq_f32(a1, vld1q_f32(qb1 + j * 4), kv[j]);
        }
        s0 += d * vaddvq_f32(a0);
        s1 += d * vaddvq_f32(a1);
    }
#else
    for (int b = 0; b < n_blocks; b++) {
        float d = bsct_f16_to_f32(k[b].d);
        const float *qb0 = q0 + (size_t)b * 32u;
        const float *qb1 = q1 + (size_t)b * 32u;
        float b0 = 0.0f, b1 = 0.0f;
        for (int j = 0; j < 32; j++) {
            float kv = (float)k[b].qs[j];
            b0 += qb0[j] * kv;
            b1 += qb1[j] * kv;
        }
        s0 += d * b0;
        s1 += d * b1;
    }
#endif
    *d0 = s0; *d1 = s1;
}

static inline float dot_q8_q8(const act_q8_0_t *q, const block_q8_0_t *k, int n_blocks) {
    float sum = 0.0f;
#if defined(__aarch64__)
    for (int b = 0; b < n_blocks; b++) {
        uint16x4_t dh = vld1_lane_u16(&k[b].d, vdup_n_u16(0), 0);
        float kd = vgetq_lane_f32(vcvt_f32_f16(vreinterpret_f16_u16(dh)), 0);
        const int8x16_t kl = vld1q_s8(k[b].qs);
        const int8x16_t kh = vld1q_s8(k[b].qs + 16);
        const int8x16_t ql = vld1q_s8(q[b].qs);
        const int8x16_t qh = vld1q_s8(q[b].qs + 16);
        int16x8_t pa = vmlal_s8(vmull_s8(vget_low_s8(kl),  vget_low_s8(ql)),
                                vget_low_s8(kh),  vget_low_s8(qh));
        int16x8_t pb = vmlal_s8(vmull_s8(vget_high_s8(kl), vget_high_s8(ql)),
                                vget_high_s8(kh), vget_high_s8(qh));
        int32x4_t a0 = vpadalq_s16(vpaddlq_s16(pa), pb);
        sum += (q[b].d * kd) * (float)vaddvq_s32(a0);
    }
#else
    for (int b = 0; b < n_blocks; b++) {
        float kd = bsct_f16_to_f32(k[b].d);
        int32_t isum = 0;
        for (int j = 0; j < 32; j++) isum += (int)q[b].qs[j] * (int)k[b].qs[j];
        sum += (q[b].d * kd) * (float)isum;
    }
#endif
    return sum;
}

static inline void dot2_q8_q8(
    const act_q8_0_t *q0, const act_q8_0_t *q1,
    const block_q8_0_t *k, int n_blocks,
    float *d0, float *d1
) {
    float s0 = 0.0f, s1 = 0.0f;
#if defined(__aarch64__)
    for (int b = 0; b < n_blocks; b++) {
        uint16x4_t dh = vld1_lane_u16(&k[b].d, vdup_n_u16(0), 0);
        float kd = vgetq_lane_f32(vcvt_f32_f16(vreinterpret_f16_u16(dh)), 0);
        const int8x16_t kl = vld1q_s8(k[b].qs);
        const int8x16_t kh = vld1q_s8(k[b].qs + 16);
        const int8x8_t kll = vget_low_s8(kl), klh = vget_high_s8(kl);
        const int8x8_t khl = vget_low_s8(kh), khh = vget_high_s8(kh);

        const int8x16_t q0l = vld1q_s8(q0[b].qs), q0h = vld1q_s8(q0[b].qs + 16);
        int16x8_t p0a = vmlal_s8(vmull_s8(kll, vget_low_s8(q0l)),  khl, vget_low_s8(q0h));
        int16x8_t p0b = vmlal_s8(vmull_s8(klh, vget_high_s8(q0l)), khh, vget_high_s8(q0h));
        int32x4_t a0  = vpadalq_s16(vpaddlq_s16(p0a), p0b);

        const int8x16_t q1l = vld1q_s8(q1[b].qs), q1h = vld1q_s8(q1[b].qs + 16);
        int16x8_t p1a = vmlal_s8(vmull_s8(kll, vget_low_s8(q1l)),  khl, vget_low_s8(q1h));
        int16x8_t p1b = vmlal_s8(vmull_s8(klh, vget_high_s8(q1l)), khh, vget_high_s8(q1h));
        int32x4_t a1  = vpadalq_s16(vpaddlq_s16(p1a), p1b);

        int32x4_t pair = vpaddq_s32(vpaddq_s32(a0, a1), vdupq_n_s32(0));
        s0 += (q0[b].d * kd) * (float)vgetq_lane_s32(pair, 0);
        s1 += (q1[b].d * kd) * (float)vgetq_lane_s32(pair, 1);
    }
#else
    for (int b = 0; b < n_blocks; b++) {
        float kd = bsct_f16_to_f32(k[b].d);
        int32_t i0 = 0, i1 = 0;
        for (int j = 0; j < 32; j++) {
            int kv = (int)k[b].qs[j];
            i0 += (int)q0[b].qs[j] * kv;
            i1 += (int)q1[b].qs[j] * kv;
        }
        s0 += (q0[b].d * kd) * (float)i0;
        s1 += (q1[b].d * kd) * (float)i1;
    }
#endif
    *d0 = s0; *d1 = s1;
}

static inline void axpy_q8_to_f32(float *out, const block_q8_0_t *v, float a, int n_blocks) {
#if defined(__aarch64__)
    for (int b = 0; b < n_blocks; b++) {
        uint16x4_t dh = vld1_lane_u16(&v[b].d, vdup_n_u16(0), 0);
        float sc = a * vgetq_lane_f32(vcvt_f32_f16(vreinterpret_f16_u16(dh)), 0);
        float32x4_t va = vdupq_n_f32(sc);
        int8x16_t lo = vld1q_s8(v[b].qs);
        int8x16_t hi = vld1q_s8(v[b].qs + 16);
        int16x8_t lo0 = vmovl_s8(vget_low_s8(lo)), lo1 = vmovl_s8(vget_high_s8(lo));
        int16x8_t hi0 = vmovl_s8(vget_low_s8(hi)), hi1 = vmovl_s8(vget_high_s8(hi));
        float *ob = out + (size_t)b * 32u;
        vst1q_f32(ob + 0,  vmlaq_f32(vld1q_f32(ob + 0),  vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo0))),  va));
        vst1q_f32(ob + 4,  vmlaq_f32(vld1q_f32(ob + 4),  vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo0))), va));
        vst1q_f32(ob + 8,  vmlaq_f32(vld1q_f32(ob + 8),  vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo1))),  va));
        vst1q_f32(ob + 12, vmlaq_f32(vld1q_f32(ob + 12), vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo1))), va));
        vst1q_f32(ob + 16, vmlaq_f32(vld1q_f32(ob + 16), vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi0))),  va));
        vst1q_f32(ob + 20, vmlaq_f32(vld1q_f32(ob + 20), vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi0))), va));
        vst1q_f32(ob + 24, vmlaq_f32(vld1q_f32(ob + 24), vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi1))),  va));
        vst1q_f32(ob + 28, vmlaq_f32(vld1q_f32(ob + 28), vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi1))), va));
    }
#else
    for (int b = 0; b < n_blocks; b++) {
        float sc = a * bsct_f16_to_f32(v[b].d);
        float *ob = out + (size_t)b * 32u;
        for (int j = 0; j < 32; j++) ob[j] += sc * (float)v[b].qs[j];
    }
#endif
}

static inline void axpy2_q8_to_f32(
    float *o0, float *o1,
    const block_q8_0_t *v, float a0, float a1, int n_blocks
) {
#if defined(__aarch64__)
    for (int b = 0; b < n_blocks; b++) {
        uint16x4_t dh = vld1_lane_u16(&v[b].d, vdup_n_u16(0), 0);
        float d = vgetq_lane_f32(vcvt_f32_f16(vreinterpret_f16_u16(dh)), 0);
        float32x4_t va0 = vdupq_n_f32(a0 * d);
        float32x4_t va1 = vdupq_n_f32(a1 * d);
        int8x16_t lo = vld1q_s8(v[b].qs);
        int8x16_t hi = vld1q_s8(v[b].qs + 16);
        float *ob0 = o0 + (size_t)b * 32u;
        float *ob1 = o1 + (size_t)b * 32u;
        int16x8_t w0 = vmovl_s8(vget_low_s8(lo));
        float32x4_t f0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(w0)));
        float32x4_t f1 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(w0)));
        vst1q_f32(ob0 + 0,  vmlaq_f32(vld1q_f32(ob0 + 0),  f0, va0));
        vst1q_f32(ob1 + 0,  vmlaq_f32(vld1q_f32(ob1 + 0),  f0, va1));
        vst1q_f32(ob0 + 4,  vmlaq_f32(vld1q_f32(ob0 + 4),  f1, va0));
        vst1q_f32(ob1 + 4,  vmlaq_f32(vld1q_f32(ob1 + 4),  f1, va1));

        int16x8_t w1 = vmovl_s8(vget_high_s8(lo));
        f0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(w1)));
        f1 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(w1)));
        vst1q_f32(ob0 + 8,  vmlaq_f32(vld1q_f32(ob0 + 8),  f0, va0));
        vst1q_f32(ob1 + 8,  vmlaq_f32(vld1q_f32(ob1 + 8),  f0, va1));
        vst1q_f32(ob0 + 12, vmlaq_f32(vld1q_f32(ob0 + 12), f1, va0));
        vst1q_f32(ob1 + 12, vmlaq_f32(vld1q_f32(ob1 + 12), f1, va1));

        int16x8_t w2 = vmovl_s8(vget_low_s8(hi));
        f0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(w2)));
        f1 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(w2)));
        vst1q_f32(ob0 + 16, vmlaq_f32(vld1q_f32(ob0 + 16), f0, va0));
        vst1q_f32(ob1 + 16, vmlaq_f32(vld1q_f32(ob1 + 16), f0, va1));
        vst1q_f32(ob0 + 20, vmlaq_f32(vld1q_f32(ob0 + 20), f1, va0));
        vst1q_f32(ob1 + 20, vmlaq_f32(vld1q_f32(ob1 + 20), f1, va1));

        int16x8_t w3 = vmovl_s8(vget_high_s8(hi));
        f0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(w3)));
        f1 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(w3)));
        vst1q_f32(ob0 + 24, vmlaq_f32(vld1q_f32(ob0 + 24), f0, va0));
        vst1q_f32(ob1 + 24, vmlaq_f32(vld1q_f32(ob1 + 24), f0, va1));
        vst1q_f32(ob0 + 28, vmlaq_f32(vld1q_f32(ob0 + 28), f1, va0));
        vst1q_f32(ob1 + 28, vmlaq_f32(vld1q_f32(ob1 + 28), f1, va1));
    }
#else
    for (int b = 0; b < n_blocks; b++) {
        float d = bsct_f16_to_f32(v[b].d);
        float sc0 = a0 * d, sc1 = a1 * d;
        float *ob0 = o0 + (size_t)b * 32u;
        float *ob1 = o1 + (size_t)b * 32u;
        for (int j = 0; j < 32; j++) {
            float vv = (float)v[b].qs[j];
            ob0[j] += sc0 * vv;
            ob1[j] += sc1 * vv;
        }
    }
#endif
}

static void attn_gqa_f16_group(
    float *attn_out,
    const float *q,
    const uint16_t *k_cache,
    const uint16_t *v_cache,
    int kv_stride,
    int kv_head_off,
    int h_start,
    int h_count,
    int head_dim,
    const int seg_slots[2],
    const int seg_lens[2],
    int n_segs,
    float attn_scale
) {
    int h = 0;
    for (; h + 4 <= h_count; h += 4) {
        const float *q0 = q + (size_t)(h_start + h + 0) * head_dim;
        const float *q1 = q0 + head_dim;
        const float *q2 = q1 + head_dim;
        const float *q3 = q2 + head_dim;
        float *o0 = attn_out + (size_t)(h_start + h + 0) * head_dim;
        float *o1 = o0 + head_dim;
        float *o2 = o1 + head_dim;
        float *o3 = o2 + head_dim;
        memset(o0, 0, (size_t)4 * head_dim * sizeof(float));
        float m[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
        float l[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float s0[64], s1[64], s2[64], s3[64];
        for (int sg = 0; sg < n_segs; sg++) {
            int sbase = seg_slots[sg], slen = seg_lens[sg];
            for (int off = 0; off < slen; off += 64) {
                int cn = slen - off; if (cn > 64) cn = 64;
                float tm0 = -INFINITY, tm1 = -INFINITY, tm2 = -INFINITY, tm3 = -INFINITY;
                for (int j = 0; j < cn; j++) {
                    const uint16_t *kt = k_cache + (size_t)(sbase + off + j) * kv_stride + kv_head_off;
                    if (j + 2 < cn) __builtin_prefetch(kt + (size_t)kv_stride * 2, 0, 0);
                    float d0, d1, d2, d3;
                    dot4_f32_f16(q0, q1, q2, q3, kt, head_dim, &d0, &d1, &d2, &d3);
                    d0 *= attn_scale; d1 *= attn_scale; d2 *= attn_scale; d3 *= attn_scale;
                    s0[j] = d0; if (d0 > tm0) tm0 = d0;
                    s1[j] = d1; if (d1 > tm1) tm1 = d1;
                    s2[j] = d2; if (d2 > tm2) tm2 = d2;
                    s3[j] = d3; if (d3 > tm3) tm3 = d3;
                }
                float *os[4] = {o0, o1, o2, o3};
                float *ss[4] = {s0, s1, s2, s3};
                float tms[4] = {tm0, tm1, tm2, tm3};
                for (int k = 0; k < 4; k++) {
                    float nm = (tms[k] > m[k]) ? tms[k] : m[k];
                    if (m[k] != -INFINITY) {
                        float alpha = expf(m[k] - nm);
                        if (alpha != 1.0f) { vec_scale(os[k], alpha, head_dim); l[k] *= alpha; }
                    }
                    m[k] = nm;
                    l[k] += vec_exp_sub_sum(ss[k], cn, nm);
                }
                for (int j = 0; j < cn; j++) {
                    const uint16_t *vt = v_cache + (size_t)(sbase + off + j) * kv_stride + kv_head_off;
                    if (j + 2 < cn) __builtin_prefetch(vt + (size_t)kv_stride * 2, 0, 0);
                    axpy4_f16_to_f32(o0, o1, o2, o3, vt, s0[j], s1[j], s2[j], s3[j], head_dim);
                }
            }
        }
        for (int k = 0; k < 4; k++) {
            float *ok = attn_out + (size_t)(h_start + h + k) * head_dim;
            vec_scale(ok, l[k] > 0.0f ? 1.0f / l[k] : 0.0f, head_dim);
        }
    }
    for (; h + 2 <= h_count; h += 2) {
        const float *q0 = q + (size_t)(h_start + h + 0) * head_dim;
        const float *q1 = q0 + head_dim;
        float *o0 = attn_out + (size_t)(h_start + h + 0) * head_dim;
        float *o1 = o0 + head_dim;
        memset(o0, 0, (size_t)2 * head_dim * sizeof(float));
        float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.0f, l1 = 0.0f;
        float s0[64], s1[64];
        for (int sg = 0; sg < n_segs; sg++) {
            int sbase = seg_slots[sg], slen = seg_lens[sg];
            for (int off = 0; off < slen; off += 64) {
                int cn = slen - off; if (cn > 64) cn = 64;
                float tm0 = -INFINITY, tm1 = -INFINITY;
                for (int j = 0; j < cn; j++) {
                    const uint16_t *kt = k_cache + (size_t)(sbase + off + j) * kv_stride + kv_head_off;
                    if (j + 2 < cn) __builtin_prefetch(kt + (size_t)kv_stride * 2, 0, 0);
                    float d0, d1;
                    dot2_f32_f16(q0, q1, kt, head_dim, &d0, &d1);
                    d0 *= attn_scale; d1 *= attn_scale;
                    s0[j] = d0; if (d0 > tm0) tm0 = d0;
                    s1[j] = d1; if (d1 > tm1) tm1 = d1;
                }
                float nm0 = tm0 > m0 ? tm0 : m0;
                if (m0 != -INFINITY) { float a = expf(m0 - nm0); if (a != 1.0f) { vec_scale(o0, a, head_dim); l0 *= a; } }
                m0 = nm0; l0 += vec_exp_sub_sum(s0, cn, nm0);
                float nm1 = tm1 > m1 ? tm1 : m1;
                if (m1 != -INFINITY) { float a = expf(m1 - nm1); if (a != 1.0f) { vec_scale(o1, a, head_dim); l1 *= a; } }
                m1 = nm1; l1 += vec_exp_sub_sum(s1, cn, nm1);
                for (int j = 0; j < cn; j++) {
                    const uint16_t *vt = v_cache + (size_t)(sbase + off + j) * kv_stride + kv_head_off;
                    if (j + 2 < cn) __builtin_prefetch(vt + (size_t)kv_stride * 2, 0, 0);
                    axpy2_f16_to_f32(o0, o1, vt, s0[j], s1[j], head_dim);
                }
            }
        }
        vec_scale(o0, l0 > 0.0f ? 1.0f / l0 : 0.0f, head_dim);
        vec_scale(o1, l1 > 0.0f ? 1.0f / l1 : 0.0f, head_dim);
    }
    for (; h < h_count; h++) {
        const float *qh = q + (size_t)(h_start + h) * head_dim;
        float *oh = attn_out + (size_t)(h_start + h) * head_dim;
        memset(oh, 0, (size_t)head_dim * sizeof(float));
        float m0 = -INFINITY, l0 = 0.0f, s0[64];
        for (int sg = 0; sg < n_segs; sg++) {
            int sbase = seg_slots[sg], slen = seg_lens[sg];
            for (int off = 0; off < slen; off += 64) {
                int cn = slen - off; if (cn > 64) cn = 64;
                float tm = -INFINITY;
                for (int j = 0; j < cn; j++) {
                    const uint16_t *kt = k_cache + (size_t)(sbase + off + j) * kv_stride + kv_head_off;
                    if (j + 2 < cn) __builtin_prefetch(kt + (size_t)kv_stride * 2, 0, 0);
                    float d = dot_f32_f16(qh, kt, head_dim) * attn_scale;
                    s0[j] = d; if (d > tm) tm = d;
                }
                float nm = tm > m0 ? tm : m0;
                if (m0 != -INFINITY) { float a = expf(m0 - nm); if (a != 1.0f) { vec_scale(oh, a, head_dim); l0 *= a; } }
                m0 = nm; l0 += vec_exp_sub_sum(s0, cn, nm);
                for (int j = 0; j < cn; j++) {
                    const uint16_t *vt = v_cache + (size_t)(sbase + off + j) * kv_stride + kv_head_off;
                    if (j + 2 < cn) __builtin_prefetch(vt + (size_t)kv_stride * 2, 0, 0);
                    axpy_f16_to_f32(oh, vt, s0[j], head_dim);
                }
            }
        }
        vec_scale(oh, l0 > 0.0f ? 1.0f / l0 : 0.0f, head_dim);
    }
}

static void attn_gqa_q8_group(
    float *attn_out,
    const float *q,
    const block_q8_0_t *k_cache,
    const block_q8_0_t *v_cache,
    int kv_blocks_stride,
    int kv_head_blk_off,
    int h_start,
    int h_count,
    int head_dim,
    const int seg_slots[2],
    const int seg_lens[2],
    int n_segs,
    float attn_scale
) {
    int n_blocks = head_dim / 32;
    int use_q8_q = (n_blocks <= 16);
    int h = 0;
    for (; h + 2 <= h_count; h += 2) {
        const float *q0 = q + (size_t)(h_start + h + 0) * head_dim;
        const float *q1 = q0 + head_dim;
        act_q8_0_t q0_q8[16], q1_q8[16];
        if (use_q8_q) {
            quant_act_q8(q0, q0_q8, head_dim);
            quant_act_q8(q1, q1_q8, head_dim);
            for (int b = 0; b < n_blocks; b++) {
                q0_q8[b].d *= attn_scale;
                q1_q8[b].d *= attn_scale;
            }
        }
        float *o0 = attn_out + (size_t)(h_start + h + 0) * head_dim;
        float *o1 = o0 + head_dim;
        memset(o0, 0, (size_t)2 * head_dim * sizeof(float));
        float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.0f, l1 = 0.0f;
        float s0[64], s1[64];
        for (int sg = 0; sg < n_segs; sg++) {
            int sbase = seg_slots[sg], slen = seg_lens[sg];
            for (int off = 0; off < slen; off += 64) {
                int cn = slen - off; if (cn > 64) cn = 64;
                float tm0 = -INFINITY, tm1 = -INFINITY;
                for (int j = 0; j < cn; j++) {
                    const block_q8_0_t *kt = k_cache + (size_t)(sbase + off + j) * kv_blocks_stride + kv_head_blk_off;
                    if (j + 2 < cn) __builtin_prefetch(kt + (size_t)kv_blocks_stride * 2, 0, 0);
                    float d0, d1;
                    if (use_q8_q) {
                        dot2_q8_q8(q0_q8, q1_q8, kt, n_blocks, &d0, &d1);
                    } else {
                        dot2_f32_q8(q0, q1, kt, n_blocks, &d0, &d1);
                        d0 *= attn_scale; d1 *= attn_scale;
                    }
                    s0[j] = d0; if (d0 > tm0) tm0 = d0;
                    s1[j] = d1; if (d1 > tm1) tm1 = d1;
                }
                float nm0 = tm0 > m0 ? tm0 : m0;
                if (m0 != -INFINITY) { float a = expf(m0 - nm0); if (a != 1.0f) { vec_scale(o0, a, head_dim); l0 *= a; } }
                m0 = nm0; l0 += vec_exp_sub_sum(s0, cn, nm0);
                float nm1 = tm1 > m1 ? tm1 : m1;
                if (m1 != -INFINITY) { float a = expf(m1 - nm1); if (a != 1.0f) { vec_scale(o1, a, head_dim); l1 *= a; } }
                m1 = nm1; l1 += vec_exp_sub_sum(s1, cn, nm1);
                for (int j = 0; j < cn; j++) {
                    const block_q8_0_t *vt = v_cache + (size_t)(sbase + off + j) * kv_blocks_stride + kv_head_blk_off;
                    if (j + 2 < cn) __builtin_prefetch(vt + (size_t)kv_blocks_stride * 2, 0, 0);
                    axpy2_q8_to_f32(o0, o1, vt, s0[j], s1[j], n_blocks);
                }
            }
        }
        vec_scale(o0, l0 > 0.0f ? 1.0f / l0 : 0.0f, head_dim);
        vec_scale(o1, l1 > 0.0f ? 1.0f / l1 : 0.0f, head_dim);
    }
    for (; h < h_count; h++) {
        const float *qh = q + (size_t)(h_start + h) * head_dim;
        act_q8_0_t qh_q8[16];
        if (use_q8_q) {
            quant_act_q8(qh, qh_q8, head_dim);
            for (int b = 0; b < n_blocks; b++) qh_q8[b].d *= attn_scale;
        }
        float *oh = attn_out + (size_t)(h_start + h) * head_dim;
        memset(oh, 0, (size_t)head_dim * sizeof(float));
        float m0 = -INFINITY, l0 = 0.0f, s0[64];
        for (int sg = 0; sg < n_segs; sg++) {
            int sbase = seg_slots[sg], slen = seg_lens[sg];
            for (int off = 0; off < slen; off += 64) {
                int cn = slen - off; if (cn > 64) cn = 64;
                float tm = -INFINITY;
                for (int j = 0; j < cn; j++) {
                    const block_q8_0_t *kt = k_cache + (size_t)(sbase + off + j) * kv_blocks_stride + kv_head_blk_off;
                    if (j + 2 < cn) __builtin_prefetch(kt + (size_t)kv_blocks_stride * 2, 0, 0);
                    float d = use_q8_q ? dot_q8_q8(qh_q8, kt, n_blocks) : (dot_f32_q8(qh, kt, n_blocks) * attn_scale);
                    s0[j] = d; if (d > tm) tm = d;
                }
                float nm = tm > m0 ? tm : m0;
                if (m0 != -INFINITY) { float a = expf(m0 - nm); if (a != 1.0f) { vec_scale(oh, a, head_dim); l0 *= a; } }
                m0 = nm; l0 += vec_exp_sub_sum(s0, cn, nm);
                for (int j = 0; j < cn; j++) {
                    const block_q8_0_t *vt = v_cache + (size_t)(sbase + off + j) * kv_blocks_stride + kv_head_blk_off;
                    if (j + 2 < cn) __builtin_prefetch(vt + (size_t)kv_blocks_stride * 2, 0, 0);
                    axpy_q8_to_f32(oh, vt, s0[j], n_blocks);
                }
            }
        }
        vec_scale(oh, l0 > 0.0f ? 1.0f / l0 : 0.0f, head_dim);
    }
}

static void attn_compute_segs(int pos, int window, int cache_cap, int seg_slots[2], int seg_lens[2], int *n_segs) {
    int start = pos - window + 1;
    if (start < 0) start = 0;
    int len = pos - start + 1;
    int first_slot = start % cache_cap;
    seg_slots[0] = first_slot;
    seg_slots[1] = 0;
    seg_lens[0] = len <= cache_cap - first_slot ? len : cache_cap - first_slot;
    seg_lens[1] = len - seg_lens[0];
    *n_segs = seg_lens[1] > 0 ? 2 : 1;
}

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
) {
    int seg_slots[2], seg_lens[2], n_segs = 1;
    attn_compute_segs(pos, window, cache_cap, seg_slots, seg_lens, &n_segs);
    int heads_per_kv = num_heads / num_kv_heads;
    int kv_stride = num_kv_heads * head_dim;
    for (int kh = 0; kh < num_kv_heads; kh++) {
        attn_gqa_f16_group(attn_out, q, k_cache, v_cache, kv_stride, kh * head_dim,
                           kh * heads_per_kv, heads_per_kv, head_dim, seg_slots, seg_lens, n_segs, attn_scale);
    }
}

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
) {
    int seg_slots[2], seg_lens[2], n_segs = 1;
    attn_compute_segs(pos, window, cache_cap, seg_slots, seg_lens, &n_segs);
    int heads_per_kv = num_heads / num_kv_heads;
    int hd_blocks = head_dim / 32;
    int kv_blocks_stride = num_kv_heads * hd_blocks;
    for (int kh = 0; kh < num_kv_heads; kh++) {
        attn_gqa_q8_group(attn_out, q, k_cache, v_cache, kv_blocks_stride, kh * hd_blocks,
                          kh * heads_per_kv, heads_per_kv, head_dim, seg_slots, seg_lens, n_segs, attn_scale);
    }
}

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
    float *scores
) {
    (void)scores;
    vec_attn_gqa_layer_f16(attn_out, q, k_cache, v_cache, num_heads, 1, head_dim, pos, window, cache_cap, attn_scale);
}

/* 3-Thread spin-then-park worker pool (pure ARMv8.0 acquire/release, ZERO LSE!) */
static inline void exec_attn_slice(biscuit_pool_t *p, int tid) {
    int nh = p->attn_num_heads;
    int nkv = p->attn_num_kv_heads;
    int hd = p->attn_head_dim;
    int heads_per_kv = nh / nkv;
    int seg_slots[2], seg_lens[2], n_segs = 1;
    attn_compute_segs(p->attn_pos, p->attn_window, p->attn_cache_cap, seg_slots, seg_lens, &n_segs);

    if (nkv >= p->num_threads) {
        int k0 = (nkv * tid) / p->num_threads;
        int k1 = (nkv * (tid + 1)) / p->num_threads;
        if (k0 >= k1) return;
        if (p->job_kind == POOL_JOB_ATTN_F16) {
            int kv_stride = nkv * hd;
            for (int kh = k0; kh < k1; kh++) {
                attn_gqa_f16_group(p->attn_out, p->attn_q,
                                   (const uint16_t *)p->attn_k, (const uint16_t *)p->attn_v,
                                   kv_stride, kh * hd, kh * heads_per_kv, heads_per_kv,
                                   hd, seg_slots, seg_lens, n_segs, p->attn_scale);
            }
        } else {
            int hd_blocks = hd / 32;
            int kv_blocks_stride = nkv * hd_blocks;
            for (int kh = k0; kh < k1; kh++) {
                attn_gqa_q8_group(p->attn_out, p->attn_q,
                                  (const block_q8_0_t *)p->attn_k, (const block_q8_0_t *)p->attn_v,
                                  kv_blocks_stride, kh * hd_blocks, kh * heads_per_kv, heads_per_kv,
                                  hd, seg_slots, seg_lens, n_segs, p->attn_scale);
            }
        }
    } else {
        int h0 = (nh * tid) / p->num_threads;
        int h1 = (nh * (tid + 1)) / p->num_threads;
        if (h0 >= h1) return;
        int hcur = h0;
        while (hcur < h1) {
            int kh = hcur / heads_per_kv;
            int grp_end = (kh + 1) * heads_per_kv;
            int hend = (h1 < grp_end) ? h1 : grp_end;
            if (p->job_kind == POOL_JOB_ATTN_F16) {
                attn_gqa_f16_group(p->attn_out, p->attn_q,
                                   (const uint16_t *)p->attn_k, (const uint16_t *)p->attn_v,
                                   nkv * hd, kh * hd, hcur, hend - hcur,
                                   hd, seg_slots, seg_lens, n_segs, p->attn_scale);
            } else {
                int hd_blocks = hd / 32;
                attn_gqa_q8_group(p->attn_out, p->attn_q,
                                  (const block_q8_0_t *)p->attn_k, (const block_q8_0_t *)p->attn_v,
                                  nkv * hd_blocks, kh * hd_blocks, hcur, hend - hcur,
                                  hd, seg_slots, seg_lens, n_segs, p->attn_scale);
            }
            hcur = hend;
        }
    }
}

static inline void exec_delta_slice(biscuit_pool_t *p, int tid) {
    int nvh = p->dn_nv_heads;
    int nkh = p->dn_nk_heads;
    int kd = p->dn_k_dim;
    int vd = p->dn_v_dim;
    int group = nvh / nkh;
    int h0 = (nvh * tid) / p->num_threads;
    int h1 = (nvh * (tid + 1)) / p->num_threads;
    size_t elem_b = p->dn_state_fp16 ? 2u : 4u;
    size_t head_bytes = (size_t)kd * (size_t)vd * elem_b;
    uint8_t *sbase = (uint8_t *)p->dn_state;
    for (int vh = h0; vh < h1; vh++) {
        int kh = vh / group;
        gated_delta_step_head(
            p->dn_out + (size_t)vh * (size_t)vd,
            sbase + (size_t)vh * head_bytes,
            p->dn_state_fp16,
            p->dn_q + (size_t)kh * (size_t)kd,
            p->dn_k + (size_t)kh * (size_t)kd,
            p->dn_v + (size_t)vh * (size_t)vd,
            p->dn_decay[vh],
            p->dn_beta[vh],
            kd,
            vd
        );
    }
}

static inline void exec_delta_chunk_slice(biscuit_pool_t *p, int tid) {
    int nvh = p->dn_nv_heads;
    int nkh = p->dn_nk_heads;
    int kd = p->dn_k_dim;
    int vd = p->dn_v_dim;
    int B = p->dn_batch;
    int group = nvh / nkh;
    int h0 = (nvh * tid) / p->num_threads;
    int h1 = (nvh * (tid + 1)) / p->num_threads;
    int out_stride = nvh * vd;
    size_t elem_b = p->dn_state_fp16 ? 2u : 4u;
    size_t head_bytes = (size_t)kd * (size_t)vd * elem_b;
    uint8_t *sbase = (uint8_t *)p->dn_state;
    for (int vh = h0; vh < h1; vh++) {
        int kh = vh / group;
        gated_delta_chunk_head(
            p->dn_out + (size_t)vh * (size_t)vd,
            out_stride,
            sbase + (size_t)vh * head_bytes,
            p->dn_state_fp16,
            p->dn_q + (size_t)kh * (size_t)kd,
            p->dn_q_stride,
            p->dn_k + (size_t)kh * (size_t)kd,
            p->dn_k_stride,
            p->dn_v + (size_t)vh * (size_t)vd,
            p->dn_v_stride,
            p->dn_decay + vh,
            nvh,
            p->dn_beta + vh,
            nvh,
            kd,
            vd,
            B
        );
    }
}

static inline void exec_conv1d_batch_slice(biscuit_pool_t *p, int tid) {
    int cd = p->conv_dim;
    int B = p->conv_batch;
    int c0 = (cd * tid) / p->num_threads;
    int c1 = (cd * (tid + 1)) / p->num_threads;
    c0 &= ~3;
    if (tid + 1 < p->num_threads) c1 &= ~3;
    if (c0 >= c1) return;

    const float *in_b = p->conv_in;
    const float *weight = p->conv_w;
    float *out_b = p->conv_out;
    float *conv_state = p->conv_state;
    int ck = p->conv_k;

    if (ck == 4) {
        for (int c = c0; c < c1; c++) {
            float *st = conv_state + (size_t)c * 3u;
            const float *wc = weight + (size_t)c * 4u;
            float w0 = wc[0], w1 = wc[1], w2 = wc[2], w3 = wc[3];
            float x0 = st[0], x1 = st[1], x2 = st[2];
            for (int t = 0; t < B; t++) {
                float x3 = in_b[(size_t)t * (size_t)cd + (size_t)c];
                out_b[(size_t)t * (size_t)cd + (size_t)c] = w0 * x0 + w1 * x1 + w2 * x2 + w3 * x3;
                x0 = x1; x1 = x2; x2 = x3;
            }
            st[0] = x0; st[1] = x1; st[2] = x2;
        }
        for (int t = 0; t < B; t++) {
            float *row = out_b + (size_t)t * (size_t)cd;
            int c = c0;
#if defined(__aarch64__)
            for (; c + 8 <= c1; c += 8) {
                vst1q_f32(row + c,     neon_silu_f32(vld1q_f32(row + c)));
                vst1q_f32(row + c + 4, neon_silu_f32(vld1q_f32(row + c + 4)));
            }
            for (; c + 4 <= c1; c += 4) {
                vst1q_f32(row + c, neon_silu_f32(vld1q_f32(row + c)));
            }
#endif
            for (; c < c1; c++) {
                float z = row[c];
                if (z < -87.0f) row[c] = 0.0f;
                else if (z > 87.0f) row[c] = z;
                else row[c] = z / (1.0f + expf(-z));
            }
        }
        return;
    }

    int st_len = ck - 1;
    for (int c = c0; c < c1; c++) {
        float *st = conv_state + (size_t)c * (size_t)st_len;
        const float *wc = weight + (size_t)c * (size_t)ck;
        for (int t = 0; t < B; t++) {
            float acc = 0.0f;
            for (int j = 0; j < st_len; j++) acc += wc[j] * st[j];
            float xn = in_b[(size_t)t * (size_t)cd + (size_t)c];
            acc += wc[st_len] * xn;
            for (int j = 0; j + 1 < st_len; j++) st[j] = st[j + 1];
            if (st_len > 0) st[st_len - 1] = xn;
            float *dst = out_b + (size_t)t * (size_t)cd + (size_t)c;
            if (acc < -87.0f) *dst = 0.0f;
            else if (acc > 87.0f) *dst = acc;
            else *dst = acc / (1.0f + expf(-acc));
        }
    }
}

static inline void exec_slice(biscuit_pool_t *p, int tid) {
    if (p->job_kind == POOL_JOB_CONV1D_BATCH) {
        exec_conv1d_batch_slice(p, tid);
        return;
    }
    if (p->job_kind == POOL_JOB_DELTA_STEP) {
        exec_delta_slice(p, tid);
        return;
    }
    if (p->job_kind == POOL_JOB_DELTA_CHUNK) {
        exec_delta_chunk_slice(p, tid);
        return;
    }
    if (p->job_kind == POOL_JOB_GEMM_Q4_TBL_S8) {
        int tiles = p->N / 16;
        int r0 = ((tiles * tid) / p->num_threads) * 16;
        int r1 = ((tiles * (tid + 1)) / p->num_threads) * 16;
        if (r0 >= r1) return;
        gemm_q4_tbl_s8_b4((const uint8_t *)p->w, p->xq_b, p->l8_b, p->bsum_b, p->y, r0, r1, p->N, p->K, p->B);
        return;
    }
    if (p->job_kind == POOL_JOB_GEMM_Q4) {
        int tiles = p->N / 16;
        int r0 = ((tiles * tid) / p->num_threads) * 16;
        int r1 = ((tiles * (tid + 1)) / p->num_threads) * 16;
        if (r0 >= r1) return;
        gemm_q4_tile((const uint8_t *)p->w, p->xt_buf, p->xd_buf, p->y, r0, r1, p->N, p->K, p->B);
        return;
    }
    if (p->job_kind != POOL_JOB_GEMV) {
        exec_attn_slice(p, tid);
        return;
    }
    int al = (p->kernel == KERNEL_Q8_SMULL) ? (((p->N & 3) == 0) ? 4 : 2) : 16;
    int tiles = p->N / al;
    int r0 = ((tiles * tid) / p->num_threads) * al;
    int r1 = ((tiles * (tid + 1)) / p->num_threads) * al;
    if (r0 >= r1) return;
    switch (p->kernel) {
        case KERNEL_Q4_TBL_NVZ:
            gemv_q4_tbl_nvz((const uint8_t *)p->w, p->x, p->l16, p->bsum, p->y, r0, r1, p->K);
            break;
        case KERNEL_Q4_TBL_S8:
            gemv_q4_tbl_s8((const uint8_t *)p->w, p->x, p->l8, p->bsum, p->y, r0, r1, p->K);
            break;
        case KERNEL_I2_TBL_NVZ:
            gemv_i2_tbl_nvz((const uint8_t *)p->w, p->x, p->l16, p->y, r0, r1, p->K);
            break;
        case KERNEL_I2_TBL_S8:
            gemv_i2_tbl_s8((const uint8_t *)p->w, p->x, p->l8, p->y, r0, r1, p->K);
            break;
        case KERNEL_Q8_SMULL:
            gemv_q8_smull((const block_q8_0_t *)p->w, p->x, p->y, r0, r1, p->K);
            break;
    }
}

static void *worker_entry(void *arg) {
    biscuit_warg_t *wa = (biscuit_warg_t *)arg;
    biscuit_pool_t *p = wa->pool;
    int tid = wa->tid;
    if (wa->cpu >= 0) biscuit_pin_cpu(wa->cpu);

    int last_ep = 0;
    for (;;) {
        int ep;
        while ((ep = atomic_load_explicit(&p->epoch, memory_order_acquire)) == last_ep) {
            int st = atomic_load_explicit(&p->state, memory_order_acquire);
            if (st != POOL_ACTIVE) {
                pthread_mutex_lock(&p->mu);
                while (atomic_load_explicit(&p->epoch, memory_order_acquire) == last_ep &&
                       atomic_load_explicit(&p->state, memory_order_acquire) == POOL_IDLE) {
                    pthread_cond_wait(&p->cv, &p->mu);
                }
                st = atomic_load_explicit(&p->state, memory_order_acquire);
                ep = atomic_load_explicit(&p->epoch, memory_order_acquire);
                pthread_mutex_unlock(&p->mu);
                if (st == POOL_STOP) return NULL;
                if (ep != last_ep) break;
                continue;
            }
            cpu_relax();
        }
        if (atomic_load_explicit(&p->state, memory_order_acquire) == POOL_STOP) return NULL;
        last_ep = ep;
        exec_slice(p, tid);
        atomic_store_explicit(&p->done[tid].done_epoch, last_ep, memory_order_release);
    }
}

int pool_init(biscuit_pool_t *p, int num_threads) {
    memset(p, 0, sizeof(*p));
    if (num_threads < 1) num_threads = 1;
    if (num_threads > BISCUIT_MAX_THREADS) num_threads = BISCUIT_MAX_THREADS;
    p->num_threads = num_threads;
    p->local_epoch = 0;
    atomic_init(&p->state, POOL_IDLE);
    atomic_init(&p->epoch, 0);
    for (int i = 0; i < BISCUIT_MAX_THREADS; i++) {
        atomic_init(&p->done[i].done_epoch, 0);
    }
    if (pthread_mutex_init(&p->mu, NULL) != 0) return -1;
    if (pthread_cond_init(&p->cv, NULL) != 0) {
        pthread_mutex_destroy(&p->mu);
        return -1;
    }
    /* Pinning plan on 4-core Echo Dot:
     *   nt == 3 -> main on core 1, workers on cores 2, 3 (leaving core 0 for IRQs/Blood)
     *   nt == 2 -> main on core 1, worker on core 2
     *   nt == 4 -> main on core 0, workers on cores 1, 2, 3 */
    int base_cpu = (num_threads == 4) ? 0 : 1;
    for (int t = 1; t < num_threads; t++) {
        p->wargs[t].pool = p;
        p->wargs[t].tid = t;
        p->wargs[t].cpu = base_cpu + t;
        if (pthread_create(&p->threads[t], NULL, worker_entry, &p->wargs[t]) != 0) {
            p->num_threads = t;
            pool_destroy(p);
            return -1;
        }
    }
    p->started = 1;
    return 0;
}

void pool_destroy(biscuit_pool_t *p) {
    if (!p || !p->started) return;
    pthread_mutex_lock(&p->mu);
    atomic_store_explicit(&p->state, POOL_STOP, memory_order_release);
    pthread_cond_broadcast(&p->cv);
    pthread_mutex_unlock(&p->mu);
    for (int t = 1; t < p->num_threads; t++) {
        pthread_join(p->threads[t], NULL);
    }
    pthread_cond_destroy(&p->cv);
    pthread_mutex_destroy(&p->mu);
    p->started = 0;
}

void pool_begin_burst(biscuit_pool_t *p) {
    if (!p || p->num_threads <= 1) return;
    if (atomic_load_explicit(&p->state, memory_order_acquire) == POOL_ACTIVE) return;
    pthread_mutex_lock(&p->mu);
    atomic_store_explicit(&p->state, POOL_ACTIVE, memory_order_release);
    pthread_cond_broadcast(&p->cv);
    pthread_mutex_unlock(&p->mu);
}

void pool_end_burst(biscuit_pool_t *p) {
    if (!p || p->num_threads <= 1) return;
    pthread_mutex_lock(&p->mu);
    if (atomic_load_explicit(&p->state, memory_order_acquire) == POOL_ACTIVE) {
        atomic_store_explicit(&p->state, POOL_IDLE, memory_order_release);
        pthread_cond_broadcast(&p->cv);
    }
    pthread_mutex_unlock(&p->mu);
}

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
) {
    p->job_kind = POOL_JOB_GEMV;
    p->kernel = kernel;
    p->w = w;
    p->x = x;
    p->l16 = l16;
    p->l8 = l8;
    p->bsum = bsum;
    p->y = y;
    p->N = N;
    p->K = K;

    if (p->num_threads <= 1) {
        exec_slice(p, 0);
        return;
    }

    if (atomic_load_explicit(&p->state, memory_order_acquire) != POOL_ACTIVE) {
        pool_begin_burst(p);
    }

    int ep = ++p->local_epoch;
    atomic_store_explicit(&p->epoch, ep, memory_order_release);
    exec_slice(p, 0);

    for (int t = 1; t < p->num_threads; t++) {
        while (atomic_load_explicit(&p->done[t].done_epoch, memory_order_acquire) != ep) {
            cpu_relax();
        }
    }
}

void pool_dispatch_gemm_q4(
    biscuit_pool_t *p,
    const uint8_t *w,
    const int8_t *xt_buf,
    const float *xd_buf,
    float *y,
    int N,
    int K,
    int B
) {
    p->job_kind = POOL_JOB_GEMM_Q4;
    p->w = w;
    p->xt_buf = xt_buf;
    p->xd_buf = xd_buf;
    p->y = y;
    p->N = N;
    p->K = K;
    p->B = B;

    if (p->num_threads <= 1) {
        exec_slice(p, 0);
        return;
    }
    if (atomic_load_explicit(&p->state, memory_order_acquire) != POOL_ACTIVE) {
        pool_begin_burst(p);
    }
    int ep = ++p->local_epoch;
    atomic_store_explicit(&p->epoch, ep, memory_order_release);
    exec_slice(p, 0);
    for (int t = 1; t < p->num_threads; t++) {
        while (atomic_load_explicit(&p->done[t].done_epoch, memory_order_acquire) != ep) {
            cpu_relax();
        }
    }
}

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
) {
    if (B <= 0) return;
    p->job_kind = POOL_JOB_GEMM_Q4_TBL_S8;
    p->w = w;
    p->xq_b = xq_b;
    p->l8_b = l8_b;
    p->bsum_b = bsum_b;
    p->y = y;
    p->N = N;
    p->K = K;
    p->B = B;

    if (p->num_threads <= 1) {
        exec_slice(p, 0);
        return;
    }
    if (atomic_load_explicit(&p->state, memory_order_acquire) != POOL_ACTIVE) {
        pool_begin_burst(p);
    }
    int ep = ++p->local_epoch;
    atomic_store_explicit(&p->epoch, ep, memory_order_release);
    exec_slice(p, 0);
    for (int t = 1; t < p->num_threads; t++) {
        while (atomic_load_explicit(&p->done[t].done_epoch, memory_order_acquire) != ep) {
            cpu_relax();
        }
    }
}

static void pool_dispatch_attn_common(
    biscuit_pool_t *p,
    int job_kind,
    float *attn_out,
    const float *q,
    const void *k_cache,
    const void *v_cache,
    int num_heads,
    int num_kv_heads,
    int head_dim,
    int pos,
    int window,
    int cache_cap,
    float attn_scale
) {
    p->job_kind = job_kind;
    p->attn_out = attn_out;
    p->attn_q = q;
    p->attn_k = k_cache;
    p->attn_v = v_cache;
    p->attn_num_heads = num_heads;
    p->attn_num_kv_heads = num_kv_heads;
    p->attn_head_dim = head_dim;
    p->attn_pos = pos;
    p->attn_window = window;
    p->attn_cache_cap = cache_cap;
    p->attn_scale = attn_scale;

    if (p->num_threads <= 1) {
        exec_attn_slice(p, 0);
        return;
    }
    if (atomic_load_explicit(&p->state, memory_order_acquire) != POOL_ACTIVE) {
        pool_begin_burst(p);
    }
    int ep = ++p->local_epoch;
    atomic_store_explicit(&p->epoch, ep, memory_order_release);
    exec_attn_slice(p, 0);
    for (int t = 1; t < p->num_threads; t++) {
        while (atomic_load_explicit(&p->done[t].done_epoch, memory_order_acquire) != ep) {
            cpu_relax();
        }
    }
}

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
) {
    pool_dispatch_attn_common(p, POOL_JOB_ATTN_F16, attn_out, q, k_cache, v_cache,
                              num_heads, num_kv_heads, head_dim, pos, window, cache_cap, attn_scale);
}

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
) {
    pool_dispatch_attn_common(p, POOL_JOB_ATTN_Q8, attn_out, q, k_cache, v_cache,
                              num_heads, num_kv_heads, head_dim, pos, window, cache_cap, attn_scale);
}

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
) {
    p->job_kind = POOL_JOB_DELTA_STEP;
    p->dn_out = dn_out;
    p->dn_state = dn_state;
    p->dn_state_fp16 = state_is_fp16;
    p->dn_q = q;
    p->dn_k = k;
    p->dn_v = v;
    p->dn_decay = decay;
    p->dn_beta = beta;
    p->dn_nk_heads = nk_heads;
    p->dn_nv_heads = nv_heads;
    p->dn_k_dim = k_dim;
    p->dn_v_dim = v_dim;

    if (p->num_threads <= 1) {
        exec_delta_slice(p, 0);
        return;
    }
    if (atomic_load_explicit(&p->state, memory_order_acquire) != POOL_ACTIVE) {
        pool_begin_burst(p);
    }
    int ep = ++p->local_epoch;
    atomic_store_explicit(&p->epoch, ep, memory_order_release);
    exec_delta_slice(p, 0);
    for (int t = 1; t < p->num_threads; t++) {
        while (atomic_load_explicit(&p->done[t].done_epoch, memory_order_acquire) != ep) {
            cpu_relax();
        }
    }
}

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
) {
    if (B <= 0) return;
    p->job_kind = POOL_JOB_DELTA_CHUNK;
    p->dn_out = dn_out;
    p->dn_state = dn_state;
    p->dn_state_fp16 = state_is_fp16;
    p->dn_q = q;
    p->dn_k = k;
    p->dn_v = v;
    p->dn_q_stride = q_stride;
    p->dn_k_stride = k_stride;
    p->dn_v_stride = v_stride;
    p->dn_decay = decay;
    p->dn_beta = beta;
    p->dn_nk_heads = nk_heads;
    p->dn_nv_heads = nv_heads;
    p->dn_k_dim = k_dim;
    p->dn_v_dim = v_dim;
    p->dn_batch = B;

    if (p->num_threads <= 1) {
        exec_delta_chunk_slice(p, 0);
        return;
    }
    if (atomic_load_explicit(&p->state, memory_order_acquire) != POOL_ACTIVE) {
        pool_begin_burst(p);
    }
    int ep = ++p->local_epoch;
    atomic_store_explicit(&p->epoch, ep, memory_order_release);
    exec_delta_chunk_slice(p, 0);
    for (int t = 1; t < p->num_threads; t++) {
        while (atomic_load_explicit(&p->done[t].done_epoch, memory_order_acquire) != ep) {
            cpu_relax();
        }
    }
}

void pool_dispatch_conv1d_batch(
    biscuit_pool_t *p,
    float *out_b,
    const float *in_b,
    float *conv_state,
    const float *weight,
    int conv_dim,
    int conv_k,
    int B
) {
    if (B <= 0 || conv_dim <= 0) return;
    if (B == 1) {
        vec_causal_conv1d_step(out_b, in_b, conv_state, weight, conv_dim, conv_k);
        return;
    }
    p->job_kind = POOL_JOB_CONV1D_BATCH;
    p->conv_out = out_b;
    p->conv_in = in_b;
    p->conv_state = conv_state;
    p->conv_w = weight;
    p->conv_dim = conv_dim;
    p->conv_k = conv_k;
    p->conv_batch = B;

    if (p->num_threads <= 1) {
        exec_conv1d_batch_slice(p, 0);
        return;
    }
    if (atomic_load_explicit(&p->state, memory_order_acquire) != POOL_ACTIVE) {
        pool_begin_burst(p);
    }
    int ep = ++p->local_epoch;
    atomic_store_explicit(&p->epoch, ep, memory_order_release);
    exec_conv1d_batch_slice(p, 0);
    for (int t = 1; t < p->num_threads; t++) {
        while (atomic_load_explicit(&p->done[t].done_epoch, memory_order_acquire) != ep) {
            cpu_relax();
        }
    }
}
