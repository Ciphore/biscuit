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

void quant_act_q8(const float *x, act_q8_0_t *q8, int K) {
    int nb = K / 32;
    for (int b = 0; b < nb; b++) {
        const float *xb = x + b * 32;
        float amax = 0.0f;
#if defined(__aarch64__)
        float32x4_t vmax = vdupq_n_f32(0.0f);
        for (int j = 0; j < 32; j += 4) {
            vmax = vmaxq_f32(vmax, vabsq_f32(vld1q_f32(xb + j)));
        }
        amax = vmaxvq_f32(vmax);
#else
        for (int j = 0; j < 32; j++) {
            float a = fabsf(xb[j]);
            if (a > amax) amax = a;
        }
#endif
        float d = amax > 0.0f ? amax / 127.0f : 0.0f;
        float id = d > 0.0f ? 1.0f / d : 0.0f;
        q8[b].d = d;
        for (int j = 0; j < 32; j++) {
            int v = (int)lrintf(xb[j] * id);
            if (v > 127) v = 127;
            if (v < -127) v = -127;
            q8[b].qs[j] = (int8_t)v;
        }
    }
}

void quant_act_q5(const float *x, act_q8_0_t *q5, int K) {
    int nb = K / 32;
    for (int b = 0; b < nb; b++) {
        const float *xb = x + b * 32;
        float amax = 0.0f;
#if defined(__aarch64__)
        float32x4_t vmax = vdupq_n_f32(0.0f);
        for (int j = 0; j < 32; j += 4) {
            vmax = vmaxq_f32(vmax, vabsq_f32(vld1q_f32(xb + j)));
        }
        amax = vmaxvq_f32(vmax);
#else
        for (int j = 0; j < 32; j++) {
            float a = fabsf(xb[j]);
            if (a > amax) amax = a;
        }
#endif
        float d = amax > 0.0f ? amax / 31.0f : 0.0f;
        float id = d > 0.0f ? 1.0f / d : 0.0f;
        q5[b].d = d;
        for (int j = 0; j < 32; j++) {
            int v = (int)lrintf(xb[j] * id);
            if (v > 31) v = 31;
            if (v < -31) v = -31;
            q5[b].qs[j] = (int8_t)v;
        }
    }
}

void build_lut16(const act_q8_0_t *q8, lut16_t *l16, int32_t *bsum, int nb) {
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
}

void build_lut8(const act_q8_0_t *q5, lut8_t *l8, int32_t *bsum5, int nb) {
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
            int32x4_t i0 = vsubq_s32(vaddq_s32(vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(sl_u))),  vshlq_n_s32(vmovl_s16(vget_low_s16(sl_s)),  8)), bias);
            int32x4_t i1 = vsubq_s32(vaddq_s32(vreinterpretq_s32_u32(vmovl_u16(vget_high_u16(sl_u))), vshlq_n_s32(vmovl_s16(vget_high_s16(sl_s)), 8)), bias);
            int32x4_t i2 = vsubq_s32(vaddq_s32(vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(sh_u))),  vshlq_n_s32(vmovl_s16(vget_low_s16(sh_s)),  8)), bias);
            int32x4_t i3 = vsubq_s32(vaddq_s32(vreinterpretq_s32_u32(vmovl_u16(vget_high_u16(sh_u))), vshlq_n_s32(vmovl_s16(vget_high_s16(sh_s)), 8)), bias);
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
                int32x4_t i0 = vaddq_s32(vmovl_s16(vget_low_s16(al_u)),  vshlq_n_s32(vmovl_s16(vget_low_s16(al_s)),  8));
                int32x4_t i1 = vaddq_s32(vmovl_s16(vget_high_s16(al_u)), vshlq_n_s32(vmovl_s16(vget_high_s16(al_s)), 8));
                int32x4_t i2 = vaddq_s32(vmovl_s16(vget_low_s16(ah_u)),  vshlq_n_s32(vmovl_s16(vget_low_s16(ah_s)),  8));
                int32x4_t i3 = vaddq_s32(vmovl_s16(vget_high_s16(ah_u)), vshlq_n_s32(vmovl_s16(vget_high_s16(ah_s)), 8));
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

/* 4: Q8_0_SMULL (2-row unrolled) */
void gemv_q8_smull(const block_q8_0_t *w, const act_q8_0_t *x, float *y, int r0, int r1, int K) {
    const int nb = K / 32;
    for (int r = r0; r < r1; r += 2) {
        const block_q8_0_t *w0 = w + (size_t)r * nb;
        const block_q8_0_t *w1 = w0 + nb;
        float s0 = 0.0f, s1 = 0.0f;
        for (int b = 0; b < nb; b++) {
            const int8x16_t xl  = vld1q_s8(x[b].qs);
            const int8x16_t xh  = vld1q_s8(x[b].qs + 16);
            const int8x16_t w0l = vld1q_s8(w0[b].qs);
            const int8x16_t w0h = vld1q_s8(w0[b].qs + 16);
            int16x8_t p0a = vmlal_s8(vmull_s8(vget_low_s8(w0l),  vget_low_s8(xl)),  vget_low_s8(w0h),  vget_low_s8(xh));
            int16x8_t p0b = vmlal_s8(vmull_s8(vget_high_s8(w0l), vget_high_s8(xl)), vget_high_s8(w0h), vget_high_s8(xh));
            int32x4_t a0  = vpadalq_s16(vpaddlq_s16(p0a), p0b);

            const int8x16_t w1l = vld1q_s8(w1[b].qs);
            const int8x16_t w1h = vld1q_s8(w1[b].qs + 16);
            int16x8_t p1a = vmlal_s8(vmull_s8(vget_low_s8(w1l),  vget_low_s8(xl)),  vget_low_s8(w1h),  vget_low_s8(xh));
            int16x8_t p1b = vmlal_s8(vmull_s8(vget_high_s8(w1l), vget_high_s8(xl)), vget_high_s8(w1h), vget_high_s8(xh));
            int32x4_t a1  = vpadalq_s16(vpaddlq_s16(p1a), p1b);

            float dx = x[b].d;
            s0 += bsct_f16_to_f32(w0[b].d) * dx * (float)vaddvq_s32(a0);
            s1 += bsct_f16_to_f32(w1[b].d) * dx * (float)vaddvq_s32(a1);
        }
        y[r] = s0;
        y[r + 1] = s1;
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
    int half = head_dim / 2;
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
    const float kSqrt2OverPi = 0.7978845608028654f;
    const float kCoeff = 0.044715f;
    for (int i = 0; i < n; i++) {
        float z = gate[i];
        float inner = kSqrt2OverPi * (z + kCoeff * z * z * z);
        float g = 0.5f * z * (1.0f + tanhf(inner));
        out[i] = g * up[i];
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

static inline void axpy_f16_to_f32(float *out, const uint16_t *v_f16, float a, int n) {
    int i = 0;
#if defined(__aarch64__)
    float32x4_t va = vdupq_n_f32(a);
    for (; i + 4 <= n; i += 4) {
        float32x4_t vv = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(v_f16 + i)));
        float32x4_t vo = vld1q_f32(out + i);
        vst1q_f32(out + i, vmlaq_f32(vo, vv, va));
    }
#endif
    for (; i < n; i++) out[i] += a * bsct_f16_to_f32(v_f16[i]);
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
    int start = pos - window + 1;
    if (start < 0) start = 0;
    int len = pos - start + 1;

    for (int h = 0; h < num_heads; h++) {
        const float *qh = q + (size_t)h * head_dim;
        float max_s = -INFINITY;
        for (int idx = 0; idx < len; idx++) {
            int t = start + idx;
            int slot = t % cache_cap;
            const uint16_t *kt = k_cache + (size_t)slot * head_dim;
            float s = dot_f32_f16(qh, kt, head_dim) * attn_scale;
            scores[idx] = s;
            if (s > max_s) max_s = s;
        }
        float sum_e = 0.0f;
        for (int idx = 0; idx < len; idx++) {
            float e = expf(scores[idx] - max_s);
            scores[idx] = e;
            sum_e += e;
        }
        float inv_s = sum_e > 0.0f ? 1.0f / sum_e : 0.0f;
        float *oh = attn_out + (size_t)h * head_dim;
        memset(oh, 0, (size_t)head_dim * sizeof(float));
        for (int idx = 0; idx < len; idx++) {
            int t = start + idx;
            int slot = t % cache_cap;
            const uint16_t *vt = v_cache + (size_t)slot * head_dim;
            axpy_f16_to_f32(oh, vt, scores[idx] * inv_s, head_dim);
        }
    }
}

/* 3-Thread spin-then-park worker pool (pure ARMv8.0 acquire/release, ZERO LSE!) */
static inline void exec_slice(biscuit_pool_t *p, int tid) {
    int al = (p->kernel == KERNEL_Q8_SMULL) ? 2 : 16;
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
