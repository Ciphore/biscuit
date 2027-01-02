#include "model.h"

#include <ctype.h>
#include <errno.h>
#include <fcntl.h>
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

typedef struct {
    char     magic[4];
    uint32_t version;
    uint32_t prefix_len;
    uint32_t num_layers;
    uint32_t hidden_size;
    uint32_t kv_dim;
    uint32_t kv_quant;
    uint32_t dn_fp16;
    uint32_t mtp_present;
    uint32_t mtp_has_h_prev;
    uint32_t mtp_synced_pos;
    uint32_t reserved;
} bsps_header_t;

#define BSPS_ALIGN 4096u
#define BSPS_BOUNCE_BYTES (512u * 1024u)

static void drop_file_cache(int fd) {
#if defined(__linux__) && defined(POSIX_FADV_DONTNEED)
    if (fd >= 0) {
        (void)posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
    }
#else
    (void)fd;
#endif
}

static int write_all_fd(int fd, const void *buf, size_t len) {
    const uint8_t *p = (const uint8_t *)buf;
    size_t off = 0;
    while (off < len) {
        ssize_t n = write(fd, p + off, len - off);
        if (n < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (n == 0) return -1;
        off += (size_t)n;
    }
    return 0;
}

typedef struct {
    int      fd;
    int      use_direct;
    uint8_t *buf;
    size_t   cap;
    size_t   pos;
} bsps_writer_t;

static int bsps_writer_write(bsps_writer_t *w, const void *src, size_t len) {
    const uint8_t *p = (const uint8_t *)src;
    while (len > 0) {
        size_t avail = w->cap - w->pos;
        size_t take = (len < avail) ? len : avail;
        memcpy(w->buf + w->pos, p, take);
        w->pos += take;
        p += take;
        len -= take;
        if (w->pos == w->cap) {
            if (write_all_fd(w->fd, w->buf, w->cap) != 0) return -1;
            w->pos = 0;
        }
    }
    return 0;
}

static int bsps_writer_flush_pad(bsps_writer_t *w) {
    if (w->pos == 0) return 0;
    size_t out_len = w->pos;
    if (w->use_direct) {
        out_len = (w->pos + (BSPS_ALIGN - 1u)) & ~(size_t)(BSPS_ALIGN - 1u);
        if (out_len > w->pos) {
            memset(w->buf + w->pos, 0, out_len - w->pos);
        }
    }
    if (write_all_fd(w->fd, w->buf, out_len) != 0) return -1;
    w->pos = 0;
    return 0;
}

static int bsps_writer_f32_as_f16(bsps_writer_t *w, const float *src, size_t n_elems) {
    uint16_t tmp[4096];
    size_t off = 0;
    while (off < n_elems) {
        size_t chunk = n_elems - off;
        if (chunk > 4096u) chunk = 4096u;
        vec_store_kv_f16(tmp, src + off, (int)chunk);
        if (bsps_writer_write(w, tmp, chunk * sizeof(uint16_t)) != 0) return -1;
        off += chunk;
    }
    return 0;
}

typedef struct {
    int      fd;
    int      use_direct;
    uint8_t *buf;
    size_t   cap;
    size_t   pos;
    size_t   len;
    off_t    file_off;
    int      fallback_tried;
    const char *path;
} bsps_reader_t;

static int bsps_reader_fill(bsps_reader_t *r) {
    for (;;) {
        ssize_t n = pread(r->fd, r->buf, r->cap, r->file_off);
        if (n < 0) {
            if (errno == EINTR) continue;
#if defined(O_DIRECT)
            if (r->use_direct && errno == EINVAL && !r->fallback_tried && r->path) {
                /* Transparent fallback if filesystem rejects O_DIRECT at read time. */
                int nfd = open(r->path, O_RDONLY);
                if (nfd >= 0) {
                    close(r->fd);
                    r->fd = nfd;
                    r->use_direct = 0;
                    r->fallback_tried = 1;
                    continue;
                }
            }
#endif
            return -1;
        }
        if (n == 0) return -1;
        r->file_off += n;
        r->pos = 0;
        r->len = (size_t)n;
        return 0;
    }
}

static int bsps_reader_read(bsps_reader_t *r, void *dst, size_t len) {
    uint8_t *p = (uint8_t *)dst;
    while (len > 0) {
        if (r->pos == r->len) {
            if (bsps_reader_fill(r) != 0) return -1;
        }
        size_t avail = r->len - r->pos;
        size_t take = (len < avail) ? len : avail;
        memcpy(p, r->buf + r->pos, take);
        r->pos += take;
        p += take;
        len -= take;
    }
    return 0;
}

static int bsps_reader_f16_as_f32(bsps_reader_t *r, float *dst, size_t n_elems) {
    uint16_t tmp[4096];
    size_t off = 0;
    while (off < n_elems) {
        size_t chunk = n_elems - off;
        if (chunk > 4096u) chunk = 4096u;
        if (bsps_reader_read(r, tmp, chunk * sizeof(uint16_t)) != 0) return -1;
        vec_load_f16_to_f32(dst + off, tmp, (int)chunk);
        off += chunk;
    }
    return 0;
}

static void sync_fd_data(int fd) {
    if (fd < 0) return;
#if defined(__linux__)
    (void)fdatasync(fd);
#else
    (void)fsync(fd);
#endif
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
    int is_qwen3_5 = (h->arch_type == BSCT_ARCH_QWEN3_5);
    uint32_t qkv_dim = is_qwen3_5 ? (2u * q_dim + 2u * kv_dim) : (q_dim + 2u * kv_dim);
    uint32_t half_dim = h->head_dim / 2u;
    uint32_t kv_cap = e->kv_cap ? e->kv_cap : h->max_seq_len;
    int snap_in_ram = (e->prefix_cap > 0 && !e->prefix_snap_on_disk);
    int mtp_alloc_k = e->model.has_mtp1 ? e->mtp_alloc_k : 0;

    uint32_t lin_nkh = is_qwen3_5 ? h->linear_num_k_heads : 0;
    uint32_t lin_nvh = is_qwen3_5 ? h->linear_num_v_heads : 0;
    uint32_t lin_kd  = is_qwen3_5 ? h->linear_key_head_dim : 0;
    uint32_t lin_vd  = is_qwen3_5 ? h->linear_val_head_dim : 0;
    uint32_t lin_k_dim = lin_nkh * lin_kd;
    uint32_t lin_v_dim = lin_nvh * lin_vd;
    uint32_t conv_dim  = 2u * lin_k_dim + lin_v_dim;
    uint32_t conv_st_len = (is_qwen3_5 && h->linear_conv_kernel > 1u) ? (h->linear_conv_kernel - 1u) : 0u;
    int dn_fp16 = is_qwen3_5 && ((h->q35_flags & BSCT_Q35_FLAG_DN_STATE_FP16) != 0u);

    uint32_t max_k = H;
    if (q_dim > max_k) max_k = q_dim;
    if (FF > max_k) max_k = FF;
    if (lin_v_dim > max_k) max_k = lin_v_dim;
    uint32_t qkv_max = (conv_dim > qkv_dim) ? conv_dim : qkv_dim;
    uint32_t qkv_gu_dim = (2u * FF > qkv_max) ? (2u * FF) : qkv_max;

    size_t off = 0;

    for (uint32_t l = 0; l < L; l++) {
        e->dn_state[l] = NULL;
        e->dn_snap[l] = NULL;
        e->dn_conv_state[l] = NULL;
        e->dn_conv_snap[l] = NULL;
        e->k_cache[l] = NULL;
        e->v_cache[l] = NULL;
        e->k_snap[l] = NULL;
        e->v_snap[l] = NULL;
        e->k_cache_q8[l] = NULL;
        e->v_cache_q8[l] = NULL;
        e->k_snap_q8[l] = NULL;
        e->v_snap_q8[l] = NULL;
        e->layer_cap[l] = 0;
        e->snap_cap[l] = 0;

        if (is_qwen3_5 && !e->model.layers[l].is_full_attn) {
            size_t dn_elems = (size_t)lin_nvh * (size_t)lin_kd * (size_t)lin_vd;
            size_t dn_live_b = dn_elems * (dn_fp16 ? sizeof(uint16_t) : sizeof(float));
            size_t dn_snap_b = dn_elems * sizeof(uint16_t);
            e->dn_state[l] = arena_bump(base, &off, dn_live_b);
            if (snap_in_ram) {
                e->dn_snap[l] = (uint16_t *)arena_bump(base, &off, dn_snap_b);
            }
            if (conv_st_len > 0) {
                size_t conv_elems = (size_t)conv_dim * (size_t)conv_st_len;
                e->dn_conv_state[l] = (float *)arena_bump(base, &off, conv_elems * sizeof(float));
                if (snap_in_ram) {
                    e->dn_conv_snap[l] = (uint16_t *)arena_bump(base, &off, conv_elems * sizeof(uint16_t));
                }
            }
            continue;
        }

        int is_full = is_qwen3_5 || (h->arch_type == BSCT_ARCH_QWEN3) ||
                      (((l + 1u) % h->sliding_window_pattern) == 0u);
        uint32_t cap = is_full ? kv_cap : ((h->sliding_window < kv_cap) ? h->sliding_window : kv_cap);
        uint32_t scap = (e->prefix_cap < cap) ? e->prefix_cap : cap;
        e->layer_cap[l] = cap;
        e->snap_cap[l] = scap;
        if (h->kv_quant == BSCT_KV_Q8_0) {
            size_t kv_blocks = (size_t)(kv_dim / 32u);
            e->k_cache_q8[l] = (block_q8_0_t *)arena_bump(base, &off, (size_t)cap * kv_blocks * sizeof(block_q8_0_t));
            e->v_cache_q8[l] = (block_q8_0_t *)arena_bump(base, &off, (size_t)cap * kv_blocks * sizeof(block_q8_0_t));
            if (snap_in_ram && scap > 0) {
                e->k_snap_q8[l] = (block_q8_0_t *)arena_bump(base, &off, (size_t)scap * kv_blocks * sizeof(block_q8_0_t));
                e->v_snap_q8[l] = (block_q8_0_t *)arena_bump(base, &off, (size_t)scap * kv_blocks * sizeof(block_q8_0_t));
            }
        } else {
            e->k_cache[l] = (uint16_t *)arena_bump(base, &off, (size_t)cap * kv_dim * sizeof(uint16_t));
            e->v_cache[l] = (uint16_t *)arena_bump(base, &off, (size_t)cap * kv_dim * sizeof(uint16_t));
            if (snap_in_ram && scap > 0) {
                e->k_snap[l] = (uint16_t *)arena_bump(base, &off, (size_t)scap * kv_dim * sizeof(uint16_t));
                e->v_snap[l] = (uint16_t *)arena_bump(base, &off, (size_t)scap * kv_dim * sizeof(uint16_t));
            }
        }
    }

    e->x        = (float *)arena_bump(base, &off, (size_t)H * sizeof(float));
    e->h        = (float *)arena_bump(base, &off, (size_t)H * sizeof(float));
    e->qkv      = (float *)arena_bump(base, &off, (size_t)qkv_max * sizeof(float));
    e->attn_out = (float *)arena_bump(base, &off, (size_t)q_dim * sizeof(float));
    e->o        = (float *)arena_bump(base, &off, (size_t)H * sizeof(float));
    e->gate_up  = (float *)arena_bump(base, &off, (size_t)2u * FF * sizeof(float));
    e->ff       = (float *)arena_bump(base, &off, (size_t)FF * sizeof(float));
    e->d        = (float *)arena_bump(base, &off, (size_t)H * sizeof(float));
    e->logits   = (float *)arena_bump(base, &off, (size_t)V * sizeof(float));
    e->scores   = (float *)arena_bump(base, &off, (size_t)kv_cap * sizeof(float));

    e->xq       = (act_q8_0_t *)arena_bump(base, &off, (size_t)(max_k / 32u) * sizeof(act_q8_0_t));
    e->l16      = (lut16_t *)arena_bump(base, &off, (size_t)(max_k / 4u) * sizeof(lut16_t));
    e->l8       = (lut8_t *)arena_bump(base, &off, (size_t)(max_k / 4u) * sizeof(lut8_t));
    e->bsum     = (int32_t *)arena_bump(base, &off, (size_t)(max_k / 32u) * sizeof(int32_t));

    e->xq_b     = (act_q8_0_t *)arena_bump(base, &off, (size_t)BISCUIT_TMAC_B * (size_t)(max_k / 32u) * sizeof(act_q8_0_t));
    e->l8_b     = (lut8_t *)arena_bump(base, &off, (size_t)BISCUIT_TMAC_B * (size_t)(max_k / 4u) * sizeof(lut8_t));
    e->bsum_b   = (int32_t *)arena_bump(base, &off, (size_t)BISCUIT_TMAC_B * (size_t)(max_k / 32u) * sizeof(int32_t));

    e->xb         = (float *)arena_bump(base, &off, (size_t)BISCUIT_PREFILL_BATCH * (size_t)H * sizeof(float));
    e->hb         = (float *)arena_bump(base, &off, (size_t)BISCUIT_PREFILL_BATCH * (size_t)H * sizeof(float));
    e->qkv_gu_b   = (float *)arena_bump(base, &off, (size_t)BISCUIT_PREFILL_BATCH * (size_t)qkv_gu_dim * sizeof(float));
    e->attn_out_b = (float *)arena_bump(base, &off, (size_t)BISCUIT_PREFILL_BATCH * (size_t)q_dim * sizeof(float));
    e->xt_buf     = (int8_t *)arena_bump(base, &off, (size_t)BISCUIT_PREFILL_BATCH * (size_t)max_k);
    e->xd_buf     = (float *)arena_bump(base, &off, (size_t)BISCUIT_PREFILL_BATCH * (size_t)(max_k / 32u) * sizeof(float));

    e->mtp_k_cache = NULL; e->mtp_v_cache = NULL; e->mtp_k_snap = NULL; e->mtp_v_snap = NULL;
    e->mtp_k_cache_q8 = NULL; e->mtp_v_cache_q8 = NULL; e->mtp_k_snap_q8 = NULL; e->mtp_v_snap_q8 = NULL;
    e->mtp_cat = NULL; e->mtp_h_prev = NULL; e->mtp_h_snap = NULL; e->mtp_h_chunk = NULL; e->mtp_h_draft = NULL;
    e->verify_logits = NULL; e->draft_probs = NULL; e->target_probs = NULL; e->spec_hist = NULL;
    for (uint32_t l = 0; l < L; l++) {
        e->dn_spec_snap[l] = NULL;
        e->dn_conv_spec_snap[l] = NULL;
        e->dn_replay_conv_in[l] = NULL;
        e->dn_replay_decay[l] = NULL;
        e->dn_replay_beta[l] = NULL;
    }
    if (mtp_alloc_k > 0) {
        uint32_t mcap = kv_cap;
        uint32_t mscap = (e->prefix_cap < mcap) ? e->prefix_cap : mcap;
        size_t spec_max_b = (size_t)(1 + mtp_alloc_k);
        if (h->kv_quant == BSCT_KV_Q8_0) {
            size_t kv_blocks = (size_t)(kv_dim / 32u);
            e->mtp_k_cache_q8 = (block_q8_0_t *)arena_bump(base, &off, (size_t)mcap * kv_blocks * sizeof(block_q8_0_t));
            e->mtp_v_cache_q8 = (block_q8_0_t *)arena_bump(base, &off, (size_t)mcap * kv_blocks * sizeof(block_q8_0_t));
            if (snap_in_ram && mscap > 0) {
                e->mtp_k_snap_q8 = (block_q8_0_t *)arena_bump(base, &off, (size_t)mscap * kv_blocks * sizeof(block_q8_0_t));
                e->mtp_v_snap_q8 = (block_q8_0_t *)arena_bump(base, &off, (size_t)mscap * kv_blocks * sizeof(block_q8_0_t));
            }
        } else {
            e->mtp_k_cache = (uint16_t *)arena_bump(base, &off, (size_t)mcap * kv_dim * sizeof(uint16_t));
            e->mtp_v_cache = (uint16_t *)arena_bump(base, &off, (size_t)mcap * kv_dim * sizeof(uint16_t));
            if (snap_in_ram && mscap > 0) {
                e->mtp_k_snap = (uint16_t *)arena_bump(base, &off, (size_t)mscap * kv_dim * sizeof(uint16_t));
                e->mtp_v_snap = (uint16_t *)arena_bump(base, &off, (size_t)mscap * kv_dim * sizeof(uint16_t));
            }
        }
        e->mtp_cat       = (float *)arena_bump(base, &off, (size_t)2u * H * sizeof(float));
        e->mtp_h_prev    = (float *)arena_bump(base, &off, (size_t)H * sizeof(float));
        if (snap_in_ram) {
            e->mtp_h_snap = (float *)arena_bump(base, &off, (size_t)H * sizeof(float));
        }
        e->mtp_h_chunk   = (float *)arena_bump(base, &off, (size_t)BISCUIT_PREFILL_BATCH * (size_t)H * sizeof(float));
        e->mtp_h_draft   = (float *)arena_bump(base, &off, (size_t)H * sizeof(float));
        e->verify_logits = (float *)arena_bump(base, &off, spec_max_b * (size_t)V * sizeof(float));
        e->draft_probs   = (float *)arena_bump(base, &off, (size_t)mtp_alloc_k * (size_t)V * sizeof(float));
        e->target_probs  = (float *)arena_bump(base, &off, (size_t)V * sizeof(float));
        e->spec_hist     = (uint32_t *)arena_bump(base, &off, (size_t)mcap * sizeof(uint32_t));

        /* Replay only ever runs for k <= B - 1 <= mtp_alloc_k accepted tokens (never B). */
        for (uint32_t l = 0; l < L; l++) {
            if (is_qwen3_5 && !e->model.layers[l].is_full_attn) {
                size_t dn_elems = (size_t)lin_nvh * (size_t)lin_kd * (size_t)lin_vd;
                size_t dn_live_b = dn_elems * (dn_fp16 ? sizeof(uint16_t) : sizeof(float));
                e->dn_spec_snap[l] = arena_bump(base, &off, dn_live_b);
                if (conv_st_len > 0) {
                    size_t conv_elems = (size_t)conv_dim * (size_t)conv_st_len;
                    e->dn_conv_spec_snap[l] = (float *)arena_bump(base, &off, conv_elems * sizeof(float));
                }
                e->dn_replay_conv_in[l] = (float *)arena_bump(base, &off, (size_t)mtp_alloc_k * (size_t)conv_dim * sizeof(float));
                e->dn_replay_decay[l]   = (float *)arena_bump(base, &off, (size_t)mtp_alloc_k * (size_t)lin_nvh * sizeof(float));
                e->dn_replay_beta[l]    = (float *)arena_bump(base, &off, (size_t)mtp_alloc_k * (size_t)lin_nvh * sizeof(float));
            }
        }
    }

    if (is_qwen3_5) {
        e->q_tmp       = (float *)arena_bump(base, &off, (size_t)q_dim * sizeof(float));
        e->attn_gate_b = (float *)arena_bump(base, &off, (size_t)BISCUIT_PREFILL_BATCH * (size_t)q_dim * sizeof(float));
        if (lin_v_dim > 0) {
            e->dn_z_b      = (float *)arena_bump(base, &off, (size_t)BISCUIT_PREFILL_BATCH * (size_t)lin_v_dim * sizeof(float));
            e->dn_y_b      = (float *)arena_bump(base, &off, (size_t)BISCUIT_PREFILL_BATCH * (size_t)lin_v_dim * sizeof(float));
            e->dn_a_b      = (float *)arena_bump(base, &off, (size_t)BISCUIT_PREFILL_BATCH * (size_t)lin_nvh * sizeof(float));
            e->dn_b_b      = (float *)arena_bump(base, &off, (size_t)BISCUIT_PREFILL_BATCH * (size_t)lin_nvh * sizeof(float));
            e->dn_conv_out_b = (float *)arena_bump(base, &off, (size_t)BISCUIT_PREFILL_BATCH * (size_t)conv_dim * sizeof(float));
            e->dn_decay_b    = (float *)arena_bump(base, &off, (size_t)BISCUIT_PREFILL_BATCH * (size_t)lin_nvh * sizeof(float));
            e->dn_beta_b     = (float *)arena_bump(base, &off, (size_t)BISCUIT_PREFILL_BATCH * (size_t)lin_nvh * sizeof(float));
            e->dn_conv_out   = e->dn_conv_out_b;
            e->dn_decay      = e->dn_decay_b;
            e->dn_beta       = e->dn_beta_b;
        }
    }

    e->rope_inv_local  = (float *)arena_bump(base, &off, (size_t)half_dim * sizeof(float));
    e->rope_inv_global = (float *)arena_bump(base, &off, (size_t)half_dim * sizeof(float));
    e->rope_cos_local  = (float *)arena_bump(base, &off, (size_t)BISCUIT_PREFILL_BATCH * (size_t)half_dim * sizeof(float));
    e->rope_sin_local  = (float *)arena_bump(base, &off, (size_t)BISCUIT_PREFILL_BATCH * (size_t)half_dim * sizeof(float));
    e->rope_cos_global = (float *)arena_bump(base, &off, (size_t)BISCUIT_PREFILL_BATCH * (size_t)half_dim * sizeof(float));
    e->rope_sin_global = (float *)arena_bump(base, &off, (size_t)BISCUIT_PREFILL_BATCH * (size_t)half_dim * sizeof(float));

    e->gen_history = (uint32_t *)arena_bump(base, &off, (size_t)kv_cap * sizeof(uint32_t));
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

int engine_init_ex(
    biscuit_engine_t *e,
    const char *model_path,
    const biscuit_engine_opts_t *opts,
    char *err_buf,
    size_t err_cap
) {
    int num_threads = opts ? opts->num_threads : 3;
    uint32_t prefix_cap = opts ? opts->prefix_cap : 0u;
    uint32_t max_seq_cap = opts ? opts->max_seq_cap : 0u;
    int mtp_draft = opts ? opts->mtp_draft : -1;
    const char *snap_path = (opts && opts->prefix_snap_path && opts->prefix_snap_path[0]) ? opts->prefix_snap_path : NULL;

    memset(e, 0, sizeof(*e));
    e->pmu_cycles_fd = -1;
    e->pmu_instrs_fd = -1;
    e->prefix_snap_fd = -1;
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
    uint32_t kv_cap = h->max_seq_len;
    if (max_seq_cap > 0u && max_seq_cap < kv_cap) {
        if (max_seq_cap < 16u) {
            if (err_buf && err_cap) snprintf(err_buf, err_cap, "max_seq_cap must be >= 16");
            engine_free(e);
            return -1;
        }
        kv_cap = max_seq_cap;
    }
    if (prefix_cap == 0) {
        prefix_cap = (h->arch_type == BSCT_ARCH_QWEN3 || h->arch_type == BSCT_ARCH_QWEN3_5) ? 384u : 512u;
    }
    if (prefix_cap > kv_cap) prefix_cap = kv_cap;
    e->kv_cap = kv_cap;
    e->prefix_cap = prefix_cap;
    if (snap_path) {
        if (strlen(snap_path) >= sizeof(e->prefix_snap_path)) {
            if (err_buf && err_cap) snprintf(err_buf, err_cap, "prefix_snap_path too long");
            engine_free(e);
            return -1;
        }
        snprintf(e->prefix_snap_path, sizeof(e->prefix_snap_path), "%s", snap_path);
        e->prefix_snap_on_disk = 1;
        void *bptr = NULL;
        if (posix_memalign(&bptr, BSPS_ALIGN, BSPS_BOUNCE_BYTES) != 0 || !bptr) {
            if (err_buf && err_cap) snprintf(err_buf, err_cap, "oom allocating prefix snap bounce buffer");
            engine_free(e);
            return -1;
        }
        e->prefix_snap_bounce = (uint8_t *)bptr;
        e->prefix_snap_bounce_cap = BSPS_BOUNCE_BYTES;
    }
    e->act_mode = (int)h->act_quant_default;
    e->bytes_per_token = e->model.body_bytes + e->model.lm_head_bytes;
    int mk = 0;
    if (e->model.has_mtp1) {
        mk = (mtp_draft < 0) ? (BISCUIT_SPEC_MAX_B - 1) : mtp_draft;
        if (mk < 0) mk = 0;
        if (mk > BISCUIT_SPEC_MAX_B - 1) mk = BISCUIT_SPEC_MAX_B - 1;
    }
    e->mtp_alloc_k = mk;
    e->mtp_draft_k = mk;
    e->mtp_sync_enabled = (mk > 0) ? 1 : 0;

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
    uint32_t rot_dim = (h->arch_type == BSCT_ARCH_QWEN3_5 && h->rotary_dim > 0) ? h->rotary_dim : h->head_dim;
    uint32_t half_rot = rot_dim / 2u;
    for (uint32_t i = 0; i < half_rot; i++) {
        double exp_v = (2.0 * (double)i) / (double)rot_dim;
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

int engine_init(biscuit_engine_t *e, const char *model_path, int num_threads, uint32_t prefix_cap, char *err_buf, size_t err_cap) {
    biscuit_engine_opts_t opts = {
        .num_threads = num_threads,
        .prefix_cap = prefix_cap,
        .max_seq_cap = 0u,
        .mtp_draft = -1,
        .prefix_snap_path = NULL
    };
    return engine_init_ex(e, model_path, &opts, err_buf, err_cap);
}

void engine_free(biscuit_engine_t *e) {
    if (!e) return;
    engine_pmu_close(e);
    if (e->prefix_snap_fd >= 0) {
        close(e->prefix_snap_fd);
        e->prefix_snap_fd = -1;
    }
    free(e->prefix_snap_bounce);
    e->prefix_snap_bounce = NULL;
    e->prefix_snap_bounce_cap = 0;
    pool_destroy(&e->pool);
    free(e->arena);
    fsm_free(&e->fsm);
    tok_free(&e->tok);
    bsct_close(&e->model);
    memset(e, 0, sizeof(*e));
    e->pmu_cycles_fd = -1;
    e->pmu_instrs_fd = -1;
    e->prefix_snap_fd = -1;
    e->model.fd = -1;
}

void engine_reset(biscuit_engine_t *e) {
    e->cur_pos = 0;
    e->gen_hist_len = 0;
    e->mtp_has_h_prev = 0;
    e->mtp_synced_pos = 0;
    e->mtp_turn_verify_steps = 0;
    e->mtp_turn_accepted_tokens = 0;
    if (e->model.header.arch_type == BSCT_ARCH_QWEN3_5) {
        const bsct_header_t *h = &e->model.header;
        int dn_fp16 = (h->q35_flags & BSCT_Q35_FLAG_DN_STATE_FP16) != 0u;
        size_t dn_elems = (size_t)h->linear_num_v_heads * (size_t)h->linear_key_head_dim * (size_t)h->linear_val_head_dim;
        size_t dn_bytes = dn_elems * (dn_fp16 ? sizeof(uint16_t) : sizeof(float));
        uint32_t conv_dim = 2u * h->linear_num_k_heads * h->linear_key_head_dim +
                            h->linear_num_v_heads * h->linear_val_head_dim;
        uint32_t st_len = (h->linear_conv_kernel > 1u) ? (h->linear_conv_kernel - 1u) : 0u;
        size_t conv_bytes = (size_t)conv_dim * (size_t)st_len * sizeof(float);
        for (uint32_t l = 0; l < h->num_layers; l++) {
            if (!e->model.layers[l].is_full_attn) {
                if (e->dn_state[l]) memset(e->dn_state[l], 0, dn_bytes);
                if (e->dn_conv_state[l] && conv_bytes > 0) memset(e->dn_conv_state[l], 0, conv_bytes);
            }
        }
    }
    fsm_reset(&e->fsm);
    tok_utf8_reset(&e->utf8_st);
}

static inline void compute_dn_gates(
    const float *a_vec,
    const float *b_vec,
    const float *dt_bias,
    const float *A_log,
    float *decay_out,
    float *beta_out,
    uint32_t nvh
) {
    for (uint32_t h = 0; h < nvh; h++) {
        float x = a_vec[h] + dt_bias[h];
        float ax = fabsf(x);
        float sp = (x > 0.0f ? x : 0.0f) + log1pf(expf(-ax));
        float g = -expf(A_log[h]) * sp;
        decay_out[h] = (g < -87.0f) ? 0.0f : expf(g);
        float bv = b_vec[h];
        if (bv < -87.0f) beta_out[h] = 0.0f;
        else if (bv > 87.0f) beta_out[h] = 1.0f;
        else beta_out[h] = 1.0f / (1.0f + expf(-bv));
    }
}

static inline void deinterleave_q_gate(float *q_out, float *gate_out, const float *qg_in, uint32_t n_heads, uint32_t head_dim) {
    for (uint32_t qh = 0; qh < n_heads; qh++) {
        const float *src = qg_in + (size_t)qh * (size_t)(2u * head_dim);
        memcpy(q_out + (size_t)qh * head_dim, src, (size_t)head_dim * sizeof(float));
        memcpy(gate_out + (size_t)qh * head_dim, src + head_dim, (size_t)head_dim * sizeof(float));
    }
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

int engine_mtp_draft_step(
    biscuit_engine_t *e,
    const float *h_in,
    uint32_t tok_in,
    uint32_t pos,
    int compute_logits,
    float *out_h_next
) {
    if (!e || !h_in || !e->model.has_mtp1 || e->mtp_alloc_k <= 0) return -1;
    const bsct_header_t *h = &e->model.header;
    uint32_t kv_cap = e->kv_cap ? e->kv_cap : h->max_seq_len;
    if (pos == 0 || pos > kv_cap) return -1;

    uint32_t H = h->hidden_size;
    uint32_t FF = h->intermediate_size;
    uint32_t q_dim = h->num_heads * h->head_dim;
    uint32_t kv_dim = h->num_kv_heads * h->head_dim;
    uint32_t qkv_out_dim = 2u * q_dim + 2u * kv_dim;
    uint32_t rot_dim = (h->rotary_dim > 0) ? h->rotary_dim : h->head_dim;
    uint32_t half_rot = rot_dim / 2u;
    float eps = h->rms_norm_eps;
    float attn_scale = 1.0f / sqrtf(h->query_pre_attn_scalar);

    const bsct_layer_t *ml = &e->model.mtp_layer;
    int fc_k  = pick_body_kernel(h->body_quant, e->act_mode);
    int qkv_k = pick_body_kernel(ml->qkv_quant ? ml->qkv_quant : h->body_quant, e->act_mode);
    int o_k   = pick_body_kernel(ml->o_quant ? ml->o_quant : h->body_quant, e->act_mode);
    int gu_k  = pick_body_kernel(ml->gate_up_quant ? ml->gate_up_quant : h->body_quant, e->act_mode);
    int dn_k  = pick_body_kernel(ml->down_quant ? ml->down_quant : h->body_quant, e->act_mode);
    int hk    = pick_head_kernel(h->lm_head_quant, e->act_mode);

    /* 1. Norm shifted token embedding + backbone hidden state, concat [e_n, h_n], project fc */
    bsct_dequant_embed_row(&e->model, tok_in, e->x);
    vec_rms_norm(e->mtp_cat, e->x, e->model.mtp_pre_fc_norm_emb, (int)H, eps);
    vec_rms_norm(e->mtp_cat + H, h_in, e->model.mtp_pre_fc_norm_hid, (int)H, eps);
    prepare_act(e, e->mtp_cat, (int)(2u * H), fc_k);
    pool_dispatch(&e->pool, fc_k, e->model.mtp_fc, e->xq, e->l16, e->l8, e->bsum, e->x, (int)H, (int)(2u * H));

    /* 2. Single Qwen3.5 Gated GQA full-attention decoder layer */
    vec_rms_norm(e->h, e->x, ml->input_layernorm, (int)H, eps);
    prepare_act(e, e->h, (int)H, qkv_k);
    pool_dispatch(&e->pool, qkv_k, ml->qkv_proj, e->xq, e->l16, e->l8, e->bsum, e->qkv, (int)qkv_out_dim, (int)H);

    deinterleave_q_gate(e->q_tmp, e->attn_gate_b, e->qkv, h->num_heads, h->head_dim);
    float *q = e->q_tmp;
    float *k = e->qkv + 2u * q_dim;
    float *v = k + kv_dim;

    for (uint32_t qh = 0; qh < h->num_heads; qh++) {
        float *qptr = q + (size_t)qh * h->head_dim;
        vec_rms_norm(qptr, qptr, ml->q_norm, (int)h->head_dim, eps);
    }
    for (uint32_t kh = 0; kh < h->num_kv_heads; kh++) {
        float *kptr = k + (size_t)kh * h->head_dim;
        vec_rms_norm(kptr, kptr, ml->k_norm, (int)h->head_dim, eps);
    }

    vec_rope_precompute(e->rope_inv_global, (int)half_rot, (int)pos, e->rope_cos_global, e->rope_sin_global);
    vec_rope_apply_partial(q, (int)h->num_heads,    (int)h->head_dim, (int)rot_dim, e->rope_cos_global, e->rope_sin_global);
    vec_rope_apply_partial(k, (int)h->num_kv_heads, (int)h->head_dim, (int)rot_dim, e->rope_cos_global, e->rope_sin_global);

    /* Cache slot 0 stores (h_0, tok_1) at rope_pos=1 so attn_pos=pos-1 spans [0..pos-1] cleanly. */
    uint32_t cap = kv_cap;
    uint32_t attn_pos = pos - 1u;
    uint32_t slot = attn_pos % cap;
    if (h->kv_quant == BSCT_KV_Q8_0) {
        size_t kv_blocks = (size_t)(kv_dim / 32u);
        kv_quantize_q8_0(e->mtp_k_cache_q8 + (size_t)slot * kv_blocks, k, (int)kv_dim);
        kv_quantize_q8_0(e->mtp_v_cache_q8 + (size_t)slot * kv_blocks, v, (int)kv_dim);
        pool_dispatch_attn_q8(
            &e->pool, e->attn_out, q, e->mtp_k_cache_q8, e->mtp_v_cache_q8,
            (int)h->num_heads, (int)h->num_kv_heads, (int)h->head_dim,
            (int)attn_pos, (int)cap, (int)cap, attn_scale
        );
    } else {
        vec_store_kv_f16(e->mtp_k_cache + (size_t)slot * kv_dim, k, (int)kv_dim);
        vec_store_kv_f16(e->mtp_v_cache + (size_t)slot * kv_dim, v, (int)kv_dim);
        pool_dispatch_attn_f16(
            &e->pool, e->attn_out, q, e->mtp_k_cache, e->mtp_v_cache,
            (int)h->num_heads, (int)h->num_kv_heads, (int)h->head_dim,
            (int)attn_pos, (int)cap, (int)cap, attn_scale
        );
    }

    vec_sigmoid_mul(e->attn_out, e->attn_out, e->attn_gate_b, (int)q_dim);
    prepare_act(e, e->attn_out, (int)q_dim, o_k);
    pool_dispatch(&e->pool, o_k, ml->o_proj, e->xq, e->l16, e->l8, e->bsum, e->o, (int)H, (int)q_dim);
    vec_add(e->x, e->o, (int)H);

    /* SwiGLU MLP */
    vec_rms_norm(e->h, e->x, ml->post_attention_layernorm, (int)H, eps);
    prepare_act(e, e->h, (int)H, gu_k);
    pool_dispatch(&e->pool, gu_k, ml->gate_up_proj, e->xq, e->l16, e->l8, e->bsum, e->gate_up, (int)(2u * FF), (int)H);
    vec_silu_mul(e->ff, e->gate_up, e->gate_up + FF, (int)FF);
    prepare_act(e, e->ff, (int)FF, dn_k);
    pool_dispatch(&e->pool, dn_k, ml->down_proj, e->xq, e->l16, e->l8, e->bsum, e->d, (int)H, (int)FF);
    vec_add(e->x, e->d, (int)H);

    /* 3. Optional mtp.norm + tied lm_head (raw_h stays in e->x for pre-norm chaining) */
    if (compute_logits || (out_h_next && !e->model.mtp1_pre_norm)) {
        vec_rms_norm(e->h, e->x, e->model.mtp_norm, (int)H, eps);
    }
    if (out_h_next) {
        memcpy(out_h_next, e->model.mtp1_pre_norm ? e->x : e->h, (size_t)H * sizeof(float));
    }
    if (compute_logits) {
        prepare_act(e, e->h, (int)H, hk);
        pool_dispatch(&e->pool, hk, e->model.embed_tokens, e->xq, e->l16, e->l8, e->bsum, e->logits, (int)h->vocab_size, (int)H);
    }
    return 0;
}

/* Bit-exact KV-only MTP-1 sync for a single transition (h_in, tok_in) at `pos` (>= 1).
 * Skips Q-proj, attention dot-product, O-proj, and the entire SwiGLU MLP because
 * compute_logits == 0 only persists K and V into mtp_k_cache / mtp_v_cache. */
static int engine_mtp_sync_kv_only(
    biscuit_engine_t *e,
    const float *h_in,
    uint32_t tok_in,
    uint32_t pos
) {
    if (!e || !h_in || !e->model.has_mtp1 || e->mtp_alloc_k <= 0) return -1;
    const bsct_header_t *h = &e->model.header;
    uint32_t kv_cap = e->kv_cap ? e->kv_cap : h->max_seq_len;
    if (pos == 0 || pos > kv_cap) return -1;

    uint32_t H = h->hidden_size;
    uint32_t q_dim = h->num_heads * h->head_dim;
    uint32_t kv_dim = h->num_kv_heads * h->head_dim;
    uint32_t qkv_out_dim = 2u * q_dim + 2u * kv_dim;
    uint32_t rot_dim = (h->rotary_dim > 0) ? h->rotary_dim : h->head_dim;
    uint32_t half_rot = rot_dim / 2u;
    float eps = h->rms_norm_eps;

    const bsct_layer_t *ml = &e->model.mtp_layer;
    uint32_t fc_q = h->body_quant;
    uint32_t qkv_q = ml->qkv_quant ? ml->qkv_quant : h->body_quant;
    int fc_k = pick_body_kernel(fc_q, e->act_mode);
    int qkv_k = pick_body_kernel(qkv_q, e->act_mode);

    bsct_dequant_embed_row(&e->model, tok_in, e->x);
    vec_rms_norm(e->mtp_cat, e->x, e->model.mtp_pre_fc_norm_emb, (int)H, eps);
    vec_rms_norm(e->mtp_cat + H, h_in, e->model.mtp_pre_fc_norm_hid, (int)H, eps);
    prepare_act(e, e->mtp_cat, (int)(2u * H), fc_k);
    pool_dispatch(&e->pool, fc_k, e->model.mtp_fc, e->xq, e->l16, e->l8, e->bsum, e->x, (int)H, (int)(2u * H));

    vec_rms_norm(e->h, e->x, ml->input_layernorm, (int)H, eps);
    prepare_act(e, e->h, (int)H, qkv_k);

    int can_slice_kv = (qkv_q == BSCT_QUANT_Q8_0_ROW) ||
                       ((qkv_q == BSCT_QUANT_Q4_0_TILE || qkv_q == BSCT_QUANT_I2_TILE) &&
                        ((2u * q_dim) % 16u == 0u) && ((2u * kv_dim) % 16u == 0u));
    float *k, *v;
    if (can_slice_kv) {
        const uint8_t *kv_w = ml->qkv_proj + bsct_matrix_bytes(qkv_q, 2u * q_dim, H);
        pool_dispatch(&e->pool, qkv_k, kv_w, e->xq, e->l16, e->l8, e->bsum, e->qkv, (int)(2u * kv_dim), (int)H);
        k = e->qkv;
        v = e->qkv + kv_dim;
    } else {
        pool_dispatch(&e->pool, qkv_k, ml->qkv_proj, e->xq, e->l16, e->l8, e->bsum, e->qkv, (int)qkv_out_dim, (int)H);
        k = e->qkv + 2u * q_dim;
        v = k + kv_dim;
    }

    for (uint32_t kh = 0; kh < h->num_kv_heads; kh++) {
        float *kptr = k + (size_t)kh * h->head_dim;
        vec_rms_norm(kptr, kptr, ml->k_norm, (int)h->head_dim, eps);
    }
    vec_rope_precompute(e->rope_inv_global, (int)half_rot, (int)pos, e->rope_cos_global, e->rope_sin_global);
    vec_rope_apply_partial(k, (int)h->num_kv_heads, (int)h->head_dim, (int)rot_dim, e->rope_cos_global, e->rope_sin_global);

    uint32_t slot = (pos - 1u) % kv_cap;
    if (h->kv_quant == BSCT_KV_Q8_0) {
        size_t kv_blocks = (size_t)(kv_dim / 32u);
        kv_quantize_q8_0(e->mtp_k_cache_q8 + (size_t)slot * kv_blocks, k, (int)kv_dim);
        kv_quantize_q8_0(e->mtp_v_cache_q8 + (size_t)slot * kv_blocks, v, (int)kv_dim);
    } else {
        vec_store_kv_f16(e->mtp_k_cache + (size_t)slot * kv_dim, k, (int)kv_dim);
        vec_store_kv_f16(e->mtp_v_cache + (size_t)slot * kv_dim, v, (int)kv_dim);
    }
    return 0;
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
    uint32_t kv_cap = e->kv_cap ? e->kv_cap : h->max_seq_len;
    if (pos >= kv_cap) return -1;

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
    int is_qwen3_5 = (h->arch_type == BSCT_ARCH_QWEN3_5);
    int is_qwen_family = is_qwen3 || is_qwen3_5;
    int dn_fp16 = is_qwen3_5 && ((h->q35_flags & BSCT_Q35_FLAG_DN_STATE_FP16) != 0u);
    uint32_t rot_dim = (is_qwen3_5 && h->rotary_dim > 0) ? h->rotary_dim : h->head_dim;
    uint32_t half_rot = rot_dim / 2u;
    int hk = pick_head_kernel(h->lm_head_quant, e->act_mode);

    /* 1. Embedding lookup (Gemma-3 scales by sqrt(hidden_size); Qwen3 / Qwen3.5 do NOT) */
    bsct_dequant_embed_row(&e->model, token_id, e->x);
    if (!is_qwen_family) {
        vec_scale(e->x, sqrtf((float)H), (int)H);
    }

    /* Precompute RoPE cos/sin once per token */
    if (!is_qwen_family) {
        vec_rope_precompute(e->rope_inv_local, (int)half_dim, (int)pos, e->rope_cos_local, e->rope_sin_local);
    }
    vec_rope_precompute(e->rope_inv_global, (int)half_rot, (int)pos, e->rope_cos_global, e->rope_sin_global);

    /* 2. Transformer layers */
    for (uint32_t l = 0; l < L; l++) {
        const bsct_layer_t *ly = &e->model.layers[l];
        int qkv_k = pick_body_kernel(ly->qkv_quant ? ly->qkv_quant : h->body_quant, e->act_mode);
        int o_k   = pick_body_kernel(ly->o_quant ? ly->o_quant : h->body_quant, e->act_mode);
        int gu_k  = pick_body_kernel(ly->gate_up_quant ? ly->gate_up_quant : h->body_quant, e->act_mode);
        int dn_k  = pick_body_kernel(ly->down_quant ? ly->down_quant : h->body_quant, e->act_mode);

        /* Pre-attention RMSNorm */
        vec_rms_norm(e->h, e->x, ly->input_layernorm, (int)H, eps);

        if (is_qwen3_5 && !ly->is_full_attn) {
            uint32_t nkh = h->linear_num_k_heads;
            uint32_t nvh = h->linear_num_v_heads;
            uint32_t kd = h->linear_key_head_dim;
            uint32_t vd = h->linear_val_head_dim;
            uint32_t lin_k_dim = nkh * kd;
            uint32_t lin_v_dim = nvh * vd;
            uint32_t conv_dim = 2u * lin_k_dim + lin_v_dim;
            int z_k = pick_body_kernel(ly->z_quant ? ly->z_quant : h->body_quant, e->act_mode);

            prepare_act(e, e->h, (int)H, qkv_k);
            pool_dispatch(&e->pool, qkv_k, ly->qkv_proj, e->xq, e->l16, e->l8, e->bsum, e->qkv, (int)conv_dim, (int)H);
            if (z_k != qkv_k) prepare_act(e, e->h, (int)H, z_k);
            pool_dispatch(&e->pool, z_k, ly->in_proj_z, e->xq, e->l16, e->l8, e->bsum, e->dn_z_b, (int)lin_v_dim, (int)H);
            gemm_f16_matvec(ly->in_proj_a, e->h, (int)H, e->dn_a_b, (int)nvh, (int)nvh, (int)H, 1);
            gemm_f16_matvec(ly->in_proj_b, e->h, (int)H, e->dn_b_b, (int)nvh, (int)nvh, (int)H, 1);

            vec_causal_conv1d_step(e->dn_conv_out, e->qkv, e->dn_conv_state[l], ly->conv1d, (int)conv_dim, (int)h->linear_conv_kernel);
            compute_dn_gates(e->dn_a_b, e->dn_b_b, ly->dt_bias, ly->A_log, e->dn_decay, e->dn_beta, nvh);

            pool_dispatch_delta_step(
                &e->pool, e->dn_y_b, e->dn_state[l], dn_fp16,
                e->dn_conv_out, e->dn_conv_out + lin_k_dim, e->dn_conv_out + 2u * lin_k_dim,
                e->dn_decay, e->dn_beta, (int)nkh, (int)nvh, (int)kd, (int)vd
            );
            vec_dn_gated_rms_norm(e->dn_y_b, e->dn_y_b, e->dn_z_b, ly->dn_norm, (int)nvh, (int)vd, eps);

            prepare_act(e, e->dn_y_b, (int)lin_v_dim, o_k);
            pool_dispatch(&e->pool, o_k, ly->o_proj, e->xq, e->l16, e->l8, e->bsum, e->o, (int)H, (int)lin_v_dim);
            vec_add(e->x, e->o, (int)H);
        } else {
            int is_full = is_qwen_family || (((l + 1u) % h->sliding_window_pattern) == 0u);
            uint32_t kv_cap_local = e->kv_cap ? e->kv_cap : h->max_seq_len;
            uint32_t win = is_full ? kv_cap_local : ((h->sliding_window < kv_cap_local) ? h->sliding_window : kv_cap_local);
            uint32_t cap = e->layer_cap[l];
            uint32_t qkv_out_dim = is_qwen3_5 ? (2u * q_dim + 2u * kv_dim) : qkv_dim;

            prepare_act(e, e->h, (int)H, qkv_k);
            pool_dispatch(&e->pool, qkv_k, ly->qkv_proj, e->xq, e->l16, e->l8, e->bsum, e->qkv, (int)qkv_out_dim, (int)H);

            float *q = e->qkv;
            float *k = is_qwen3_5 ? (e->qkv + 2u * q_dim) : (e->qkv + q_dim);
            float *v = k + kv_dim;
            if (is_qwen3_5) {
                deinterleave_q_gate(e->q_tmp, e->attn_gate_b, e->qkv, h->num_heads, h->head_dim);
                q = e->q_tmp;
            }

            /* Per-head q_norm & k_norm (pre-folded 1+w for Gemma-3 / Qwen3.5, raw w for Qwen3) */
            for (uint32_t qh = 0; qh < h->num_heads; qh++) {
                float *qptr = q + (size_t)qh * h->head_dim;
                vec_rms_norm(qptr, qptr, ly->q_norm, (int)h->head_dim, eps);
            }
            for (uint32_t kh = 0; kh < h->num_kv_heads; kh++) {
                float *kptr = k + (size_t)kh * h->head_dim;
                vec_rms_norm(kptr, kptr, ly->k_norm, (int)h->head_dim, eps);
            }

            /* Half-split RoPE (partial on Qwen3.5 rotary_dim, full head_dim otherwise) */
            const float *ct = is_full ? e->rope_cos_global : e->rope_cos_local;
            const float *st = is_full ? e->rope_sin_global : e->rope_sin_local;
            vec_rope_apply_partial(q, (int)h->num_heads,    (int)h->head_dim, (int)rot_dim, ct, st);
            vec_rope_apply_partial(k, (int)h->num_kv_heads, (int)h->head_dim, (int)rot_dim, ct, st);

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

            if (is_qwen3_5) {
                vec_sigmoid_mul(e->attn_out, e->attn_out, e->attn_gate_b, (int)q_dim);
            }

            /* Output projection + residual (+ post-attention RMSNorm for Gemma-3 only) */
            prepare_act(e, e->attn_out, (int)q_dim, o_k);
            pool_dispatch(&e->pool, o_k, ly->o_proj, e->xq, e->l16, e->l8, e->bsum, e->o, (int)H, (int)q_dim);
            if (!is_qwen_family) {
                vec_rms_norm(e->o, e->o, ly->post_attention_layernorm, (int)H, eps);
            }
            vec_add(e->x, e->o, (int)H);
        }

        /* Pre-FFN RMSNorm + fused gate_up projection */
        const float *ffn_norm = is_qwen_family ? ly->post_attention_layernorm : ly->pre_feedforward_layernorm;
        vec_rms_norm(e->h, e->x, ffn_norm, (int)H, eps);
        prepare_act(e, e->h, (int)H, gu_k);
        pool_dispatch(&e->pool, gu_k, ly->gate_up_proj, e->xq, e->l16, e->l8, e->bsum, e->gate_up, (int)(2u * FF), (int)H);

        /* Activation: SwiGLU for Qwen3/Qwen3.5, GeGLU (gelu_pytorch_tanh) for Gemma-3 */
        if (is_qwen_family) {
            vec_silu_mul(e->ff, e->gate_up, e->gate_up + FF, (int)FF);
        } else {
            vec_gelu_tanh_mul(e->ff, e->gate_up, e->gate_up + FF, (int)FF);
        }

        /* Down projection + residual (+ post-FFN RMSNorm for Gemma-3 only) */
        prepare_act(e, e->ff, (int)FF, dn_k);
        pool_dispatch(&e->pool, dn_k, ly->down_proj, e->xq, e->l16, e->l8, e->bsum, e->d, (int)H, (int)FF);
        if (!is_qwen_family) {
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

    /* 4. Optional BSCT v4 MTP-1 KV cache sync (skipped when --mtp-draft 0!) */
    if (e->model.has_mtp1 && e->mtp_alloc_k > 0 && e->mtp_sync_enabled) {
        if (e->model.mtp1_pre_norm) {
            memcpy(e->mtp_h_draft, e->x, (size_t)H * sizeof(float));
        } else if (compute_logits) {
            memcpy(e->mtp_h_draft, e->h, (size_t)H * sizeof(float));
        } else {
            vec_rms_norm(e->mtp_h_draft, e->x, e->model.final_norm, (int)H, eps);
        }
        if (pos >= 1u && e->mtp_has_h_prev && e->mtp_synced_pos == pos - 1u) {
            (void)engine_mtp_sync_kv_only(e, e->mtp_h_prev, token_id, pos);
            e->mtp_synced_pos = pos;
        } else if (pos == 0u) {
            e->mtp_synced_pos = 0u;
        }
        memcpy(e->mtp_h_prev, e->mtp_h_draft, (size_t)H * sizeof(float));
        e->mtp_has_h_prev = 1;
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
        if (e->act_mode == BSCT_ACT_Q5 && B >= 2 && B <= BISCUIT_TMAC_B) {
            int nb = K / 32;
            for (int t = 0; t < B; t++) {
                act_q8_0_t *xt = e->xq_b + (size_t)t * (size_t)nb;
                lut8_t *lt = e->l8_b + (size_t)t * (size_t)(nb * 8);
                int32_t *bst = e->bsum_b + (size_t)t * (size_t)nb;
                quant_act_q5(x_in + (size_t)t * (size_t)in_stride, xt, K);
                build_lut8(xt, lt, bst, nb);
            }
            pool_dispatch_gemm_q4_tbl_s8(&e->pool, w, e->xq_b, e->l8_b, e->bsum_b,
                                         y_out, N, K, B);
            return;
        }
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

static int engine_forward_chunk_internal(
    biscuit_engine_t *e,
    const uint32_t *tokens,
    int B,
    uint32_t base_pos,
    int compute_last_logits,
    int is_verify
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
    int is_qwen3_5 = (h->arch_type == BSCT_ARCH_QWEN3_5);
    int is_qwen_family = is_qwen3 || is_qwen3_5;
    int dn_fp16 = is_qwen3_5 && ((h->q35_flags & BSCT_Q35_FLAG_DN_STATE_FP16) != 0u);
    uint32_t rot_dim = (is_qwen3_5 && h->rotary_dim > 0) ? h->rotary_dim : h->head_dim;
    uint32_t half_rot = rot_dim / 2u;
    int hk = pick_head_kernel(h->lm_head_quant, e->act_mode);
    float embed_scale = sqrtf((float)H);

    /* Snapshot DeltaNet + conv states before a SpecDec verify chunk for zero-GEMM rollback. */
    if (is_verify && is_qwen3_5 && e->model.has_mtp1 && e->mtp_alloc_k > 0) {
        size_t dn_elems = (size_t)h->linear_num_v_heads * (size_t)h->linear_key_head_dim * (size_t)h->linear_val_head_dim;
        size_t dn_live_b = dn_elems * (dn_fp16 ? sizeof(uint16_t) : sizeof(float));
        uint32_t conv_dim = 2u * h->linear_num_k_heads * h->linear_key_head_dim +
                            h->linear_num_v_heads * h->linear_val_head_dim;
        uint32_t conv_st_len = (h->linear_conv_kernel > 1u) ? (h->linear_conv_kernel - 1u) : 0u;
        size_t conv_bytes = (size_t)conv_dim * (size_t)conv_st_len * sizeof(float);
        for (uint32_t l = 0; l < L; l++) {
            if (!e->model.layers[l].is_full_attn) {
                memcpy(e->dn_spec_snap[l], e->dn_state[l], dn_live_b);
                if (conv_bytes > 0 && e->dn_conv_state[l] && e->dn_conv_spec_snap[l]) {
                    memcpy(e->dn_conv_spec_snap[l], e->dn_conv_state[l], conv_bytes);
                }
            }
        }
    }

    /* 1. Embedding lookup + RoPE precompute for all B tokens in chunk */
    for (int t = 0; t < B; t++) {
        float *xt = e->xb + (size_t)t * (size_t)H;
        bsct_dequant_embed_row(&e->model, tokens[t], xt);
        if (!is_qwen_family) vec_scale(xt, embed_scale, (int)H);
        uint32_t pos = base_pos + (uint32_t)t;
        if (!is_qwen_family) {
            vec_rope_precompute(
                e->rope_inv_local, (int)half_dim, (int)pos,
                e->rope_cos_local + (size_t)t * half_dim,
                e->rope_sin_local + (size_t)t * half_dim
            );
        }
        vec_rope_precompute(
            e->rope_inv_global, (int)half_rot, (int)pos,
            e->rope_cos_global + (size_t)t * half_rot,
            e->rope_sin_global + (size_t)t * half_rot
        );
    }

    /* 2. Transformer layers: read each Q4_0_TILE weight matrix ONCE per chunk of B tokens */
    for (uint32_t l = 0; l < L; l++) {
        const bsct_layer_t *ly = &e->model.layers[l];
        uint32_t qkv_q = ly->qkv_quant ? ly->qkv_quant : h->body_quant;
        uint32_t o_q   = ly->o_quant ? ly->o_quant : h->body_quant;
        uint32_t gu_q  = ly->gate_up_quant ? ly->gate_up_quant : h->body_quant;
        uint32_t dn_q  = ly->down_quant ? ly->down_quant : h->body_quant;

        /* Pre-attention RMSNorm */
        for (int t = 0; t < B; t++) {
            vec_rms_norm(e->hb + (size_t)t * H, e->xb + (size_t)t * H, ly->input_layernorm, (int)H, eps);
        }

        if (is_qwen3_5 && !ly->is_full_attn) {
            uint32_t nkh = h->linear_num_k_heads;
            uint32_t nvh = h->linear_num_v_heads;
            uint32_t kd = h->linear_key_head_dim;
            uint32_t vd = h->linear_val_head_dim;
            uint32_t lin_k_dim = nkh * kd;
            uint32_t lin_v_dim = nvh * vd;
            uint32_t conv_dim = 2u * lin_k_dim + lin_v_dim;
            uint32_t z_q = ly->z_quant ? ly->z_quant : h->body_quant;

            batch_linear_proj(e, qkv_q, ly->qkv_proj, e->hb, (int)H, e->qkv_gu_b, (int)conv_dim, (int)conv_dim, (int)H, B);
            batch_linear_proj(e, z_q, ly->in_proj_z, e->hb, (int)H, e->dn_z_b, (int)lin_v_dim, (int)lin_v_dim, (int)H, B);
            gemm_f16_matvec(ly->in_proj_a, e->hb, (int)H, e->dn_a_b, (int)nvh, (int)nvh, (int)H, B);
            gemm_f16_matvec(ly->in_proj_b, e->hb, (int)H, e->dn_b_b, (int)nvh, (int)nvh, (int)H, B);

            if (is_verify && e->model.has_mtp1 && e->mtp_alloc_k > 0) {
                int save_n = (B > 1) ? (B - 1) : 0;
                if (save_n > e->mtp_alloc_k) save_n = e->mtp_alloc_k;
                if (save_n > 0) {
                    memcpy(e->dn_replay_conv_in[l], e->qkv_gu_b, (size_t)save_n * (size_t)conv_dim * sizeof(float));
                }
            }
            pool_dispatch_conv1d_batch(
                &e->pool,
                e->dn_conv_out_b,
                e->qkv_gu_b,
                e->dn_conv_state[l],
                ly->conv1d,
                (int)conv_dim,
                (int)h->linear_conv_kernel,
                B
            );
            for (int t = 0; t < B; t++) {
                compute_dn_gates(
                    e->dn_a_b + (size_t)t * nvh,
                    e->dn_b_b + (size_t)t * nvh,
                    ly->dt_bias, ly->A_log,
                    e->dn_decay_b + (size_t)t * nvh,
                    e->dn_beta_b + (size_t)t * nvh,
                    nvh
                );
            }
            if (is_verify && e->model.has_mtp1 && e->mtp_alloc_k > 0) {
                int save_n = (B > 1) ? (B - 1) : 0;
                if (save_n > e->mtp_alloc_k) save_n = e->mtp_alloc_k;
                if (save_n > 0) {
                    memcpy(e->dn_replay_decay[l], e->dn_decay_b, (size_t)save_n * (size_t)nvh * sizeof(float));
                    memcpy(e->dn_replay_beta[l],  e->dn_beta_b,  (size_t)save_n * (size_t)nvh * sizeof(float));
                }
            }
            pool_dispatch_delta_chunk(
                &e->pool,
                e->dn_y_b,
                e->dn_state[l],
                dn_fp16,
                e->dn_conv_out_b,
                e->dn_conv_out_b + lin_k_dim,
                e->dn_conv_out_b + 2u * lin_k_dim,
                (int)conv_dim,
                (int)conv_dim,
                (int)conv_dim,
                e->dn_decay_b,
                e->dn_beta_b,
                (int)nkh, (int)nvh, (int)kd, (int)vd, B
            );
            for (int t = 0; t < B; t++) {
                float *yt = e->dn_y_b + (size_t)t * lin_v_dim;
                vec_dn_gated_rms_norm(yt, yt, e->dn_z_b + (size_t)t * lin_v_dim, ly->dn_norm, (int)nvh, (int)vd, eps);
            }

            batch_linear_proj(e, o_q, ly->o_proj, e->dn_y_b, (int)lin_v_dim, e->qkv_gu_b, (int)H, (int)H, (int)lin_v_dim, B);
            for (int t = 0; t < B; t++) {
                vec_add(e->xb + (size_t)t * H, e->qkv_gu_b + (size_t)t * H, (int)H);
            }
        } else {
            int is_full = is_qwen_family || (((l + 1u) % h->sliding_window_pattern) == 0u);
            uint32_t kv_cap_local = e->kv_cap ? e->kv_cap : h->max_seq_len;
            uint32_t win = is_full ? kv_cap_local : ((h->sliding_window < kv_cap_local) ? h->sliding_window : kv_cap_local);
            uint32_t cap = e->layer_cap[l];
            uint32_t qkv_out_dim = is_qwen3_5 ? (2u * q_dim + 2u * kv_dim) : qkv_dim;

            batch_linear_proj(e, qkv_q, ly->qkv_proj, e->hb, (int)H, e->qkv_gu_b, (int)qkv_out_dim, (int)qkv_out_dim, (int)H, B);

            /* Per-token QK-norm, (partial) RoPE, KV store, and causal attention */
            for (int t = 0; t < B; t++) {
                uint32_t pos = base_pos + (uint32_t)t;
                float *raw = e->qkv_gu_b + (size_t)t * qkv_out_dim;
                float *q = raw;
                float *k = is_qwen3_5 ? (raw + 2u * q_dim) : (raw + q_dim);
                float *v = k + kv_dim;
                float *ao = e->attn_out_b + (size_t)t * q_dim;
                if (is_qwen3_5) {
                    deinterleave_q_gate(e->q_tmp, e->attn_gate_b + (size_t)t * q_dim, raw, h->num_heads, h->head_dim);
                    q = e->q_tmp;
                }

                for (uint32_t qh = 0; qh < h->num_heads; qh++) {
                    float *qptr = q + (size_t)qh * h->head_dim;
                    vec_rms_norm(qptr, qptr, ly->q_norm, (int)h->head_dim, eps);
                }
                for (uint32_t kh = 0; kh < h->num_kv_heads; kh++) {
                    float *kptr = k + (size_t)kh * h->head_dim;
                    vec_rms_norm(kptr, kptr, ly->k_norm, (int)h->head_dim, eps);
                }

                const float *ct = (is_full ? e->rope_cos_global : e->rope_cos_local) + (size_t)t * (is_full ? half_rot : half_dim);
                const float *st = (is_full ? e->rope_sin_global : e->rope_sin_local) + (size_t)t * (is_full ? half_rot : half_dim);
                vec_rope_apply_partial(q, (int)h->num_heads,    (int)h->head_dim, (int)rot_dim, ct, st);
                vec_rope_apply_partial(k, (int)h->num_kv_heads, (int)h->head_dim, (int)rot_dim, ct, st);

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
                if (is_qwen3_5) {
                    vec_sigmoid_mul(ao, ao, e->attn_gate_b + (size_t)t * q_dim, (int)q_dim);
                }
            }

            /* Batched O projection (reuse qkv_gu_b since qkv_gu_dim >= H) + residual */
            batch_linear_proj(e, o_q, ly->o_proj, e->attn_out_b, (int)q_dim, e->qkv_gu_b, (int)H, (int)H, (int)q_dim, B);
            for (int t = 0; t < B; t++) {
                float *ot = e->qkv_gu_b + (size_t)t * H;
                if (!is_qwen_family) vec_rms_norm(ot, ot, ly->post_attention_layernorm, (int)H, eps);
                vec_add(e->xb + (size_t)t * H, ot, (int)H);
            }
        }

        /* Pre-FFN RMSNorm + batched fused gate_up projection */
        const float *ffn_norm = is_qwen_family ? ly->post_attention_layernorm : ly->pre_feedforward_layernorm;
        for (int t = 0; t < B; t++) {
            vec_rms_norm(e->hb + (size_t)t * H, e->xb + (size_t)t * H, ffn_norm, (int)H, eps);
        }
        batch_linear_proj(e, gu_q, ly->gate_up_proj, e->hb, (int)H, e->qkv_gu_b, (int)(2u * FF), (int)(2u * FF), (int)H, B);

        /* In-place SwiGLU / GeGLU into first FF floats of each token's [2*FF] slice */
        for (int t = 0; t < B; t++) {
            float *gu = e->qkv_gu_b + (size_t)t * (2u * FF);
            if (is_qwen_family) vec_silu_mul(gu, gu, gu + FF, (int)FF);
            else vec_gelu_tanh_mul(gu, gu, gu + FF, (int)FF);
        }

        /* Batched down projection (reuse hb) + residual */
        batch_linear_proj(e, dn_q, ly->down_proj, e->qkv_gu_b, (int)(2u * FF), e->hb, (int)H, (int)H, (int)FF, B);
        for (int t = 0; t < B; t++) {
            float *dt = e->hb + (size_t)t * H;
            if (!is_qwen_family) vec_rms_norm(dt, dt, ly->post_feedforward_layernorm, (int)H, eps);
            vec_add(e->xb + (size_t)t * H, dt, (int)H);
        }
    }

    /* 3. Verify logits (all B tokens in one batched lm_head call) OR last-token logits */
    if (is_verify && e->model.has_mtp1 && e->mtp_alloc_k > 0) {
        if (e->model.mtp1_pre_norm) {
            memcpy(e->mtp_h_chunk, e->xb, (size_t)B * (size_t)H * sizeof(float));
            for (int t = 0; t < B; t++) {
                vec_rms_norm(e->hb + (size_t)t * H, e->xb + (size_t)t * H, e->model.final_norm, (int)H, eps);
            }
        } else {
            for (int t = 0; t < B; t++) {
                float *dst = e->mtp_h_chunk + (size_t)t * H;
                vec_rms_norm(dst, e->xb + (size_t)t * H, e->model.final_norm, (int)H, eps);
            }
            memcpy(e->hb, e->mtp_h_chunk, (size_t)B * (size_t)H * sizeof(float));
        }
        batch_linear_proj(
            e, h->lm_head_quant, e->model.embed_tokens,
            e->hb, (int)H, e->verify_logits, (int)h->vocab_size,
            (int)h->vocab_size, (int)H, B
        );
        return 0;
    }

    if (compute_last_logits) {
        const float *xl = e->xb + (size_t)(B - 1) * H;
        memcpy(e->x, xl, (size_t)H * sizeof(float));
        vec_rms_norm(e->h, e->x, e->model.final_norm, (int)H, eps);
        prepare_act(e, e->h, (int)H, hk);
        pool_dispatch(&e->pool, hk, e->model.embed_tokens, e->xq, e->l16, e->l8, e->bsum, e->logits, (int)h->vocab_size, (int)H);
    }

    /* 4. Optional BSCT v4 MTP-1 KV cache sync across prefilled chunk (batched KV-only bypass!).
     *    Reads mtp_fc + sliced K/V rows ONCE per chunk, skipping Q-proj, attn, O-proj & MLP. */
    if (e->model.has_mtp1 && e->mtp_alloc_k > 0 && e->mtp_sync_enabled) {
        if (e->model.mtp1_pre_norm) {
            memcpy(e->mtp_h_chunk, e->xb, (size_t)B * (size_t)H * sizeof(float));
        } else {
            for (int t = 0; t < B; t++) {
                vec_rms_norm(e->mtp_h_chunk + (size_t)t * H, e->xb + (size_t)t * H, e->model.final_norm, (int)H, eps);
            }
        }
        int t_start = 0;
        if (base_pos == 0u) {
            e->mtp_synced_pos = 0u;
            t_start = 1;
        } else if (!(e->mtp_has_h_prev && e->mtp_synced_pos == base_pos - 1u)) {
            t_start = 1;
        }
        int M = B - t_start;
        if (M > 0) {
            const bsct_layer_t *ml = &e->model.mtp_layer;
            uint32_t qkv_out_dim = 2u * q_dim + 2u * kv_dim;
            uint32_t lin_k_dim = is_qwen3_5 ? (h->linear_num_k_heads * h->linear_key_head_dim) : 0u;
            uint32_t lin_v_dim = is_qwen3_5 ? (h->linear_num_v_heads * h->linear_val_head_dim) : 0u;
            uint32_t conv_dim = 2u * lin_k_dim + lin_v_dim;
            uint32_t qkv_max = (conv_dim > qkv_out_dim) ? conv_dim : qkv_out_dim;
            uint32_t qkv_gu_dim = (2u * FF > qkv_max) ? (2u * FF) : qkv_max;
            uint32_t fc_q = h->body_quant;
            uint32_t qkv_q = ml->qkv_quant ? ml->qkv_quant : h->body_quant;
            int can_slice_kv = (qkv_q == BSCT_QUANT_Q8_0_ROW) ||
                               ((qkv_q == BSCT_QUANT_Q4_0_TILE || qkv_q == BSCT_QUANT_I2_TILE) &&
                                ((2u * q_dim) % 16u == 0u) && ((2u * kv_dim) % 16u == 0u));
            int need_out = can_slice_kv ? (int)(2u * kv_dim) : (int)qkv_out_dim;
            if (qkv_gu_dim >= 2u * H && qkv_gu_dim >= (uint32_t)need_out) {
                for (int m = 0; m < M; m++) {
                    int t = t_start + m;
                    float *emb_tmp = e->xb + (size_t)m * (size_t)H;
                    float *cat = e->qkv_gu_b + (size_t)m * (size_t)(2u * H);
                    const float *prev_h = (t == 0) ? e->mtp_h_prev : (e->mtp_h_chunk + (size_t)(t - 1) * (size_t)H);
                    bsct_dequant_embed_row(&e->model, tokens[t], emb_tmp);
                    vec_rms_norm(cat, emb_tmp, e->model.mtp_pre_fc_norm_emb, (int)H, eps);
                    vec_rms_norm(cat + H, prev_h, e->model.mtp_pre_fc_norm_hid, (int)H, eps);
                }
                batch_linear_proj(e, fc_q, e->model.mtp_fc, e->qkv_gu_b, (int)(2u * H), e->xb, (int)H, (int)H, (int)(2u * H), M);
                for (int m = 0; m < M; m++) {
                    vec_rms_norm(e->hb + (size_t)m * (size_t)H, e->xb + (size_t)m * (size_t)H, ml->input_layernorm, (int)H, eps);
                }
                const uint8_t *kv_w = can_slice_kv ? (ml->qkv_proj + bsct_matrix_bytes(qkv_q, 2u * q_dim, H)) : ml->qkv_proj;
                uint32_t kv_off = can_slice_kv ? 0u : (2u * q_dim);
                batch_linear_proj(e, qkv_q, kv_w, e->hb, (int)H, e->qkv_gu_b, need_out, need_out, (int)H, M);

                uint32_t m_cap = e->kv_cap ? e->kv_cap : h->max_seq_len;
                for (int m = 0; m < M; m++) {
                    int t = t_start + m;
                    uint32_t p = base_pos + (uint32_t)t;
                    float *k = e->qkv_gu_b + (size_t)m * (size_t)need_out + kv_off;
                    float *v = k + kv_dim;
                    for (uint32_t kh = 0; kh < h->num_kv_heads; kh++) {
                        float *kptr = k + (size_t)kh * h->head_dim;
                        vec_rms_norm(kptr, kptr, ml->k_norm, (int)h->head_dim, eps);
                    }
                    const float *ct = e->rope_cos_global + (size_t)t * (size_t)half_rot;
                    const float *st = e->rope_sin_global + (size_t)t * (size_t)half_rot;
                    vec_rope_apply_partial(k, (int)h->num_kv_heads, (int)h->head_dim, (int)rot_dim, ct, st);
                    uint32_t slot = (p - 1u) % m_cap;
                    if (h->kv_quant == BSCT_KV_Q8_0) {
                        size_t kv_blocks = (size_t)(kv_dim / 32u);
                        kv_quantize_q8_0(e->mtp_k_cache_q8 + (size_t)slot * kv_blocks, k, (int)kv_dim);
                        kv_quantize_q8_0(e->mtp_v_cache_q8 + (size_t)slot * kv_blocks, v, (int)kv_dim);
                    } else {
                        vec_store_kv_f16(e->mtp_k_cache + (size_t)slot * kv_dim, k, (int)kv_dim);
                        vec_store_kv_f16(e->mtp_v_cache + (size_t)slot * kv_dim, v, (int)kv_dim);
                    }
                    e->mtp_synced_pos = p;
                }
            } else {
                for (int t = t_start; t < B; t++) {
                    uint32_t p = base_pos + (uint32_t)t;
                    const float *prev_h = (t == 0) ? e->mtp_h_prev : (e->mtp_h_chunk + (size_t)(t - 1) * H);
                    (void)engine_mtp_sync_kv_only(e, prev_h, tokens[t], p);
                    e->mtp_synced_pos = p;
                }
            }
        }
        memcpy(e->mtp_h_prev, e->mtp_h_chunk + (size_t)(B - 1) * H, (size_t)H * sizeof(float));
        e->mtp_has_h_prev = 1;
    }
    return 0;
}

static int engine_forward_chunk(
    biscuit_engine_t *e,
    const uint32_t *tokens,
    int B,
    uint32_t base_pos,
    int compute_last_logits
) {
    return engine_forward_chunk_internal(e, tokens, B, base_pos, compute_last_logits, 0);
}

int engine_forward_chunk_verify(
    biscuit_engine_t *e,
    const uint32_t *tokens,
    int B,
    uint32_t base_pos
) {
    if (!e || !tokens || !e->model.has_mtp1 || e->mtp_alloc_k <= 0) return -1;
    uint32_t kv_cap = e->kv_cap ? e->kv_cap : e->model.header.max_seq_len;
    if (B < 2 || B > 1 + e->mtp_alloc_k) return -1;
    if (base_pos + (uint32_t)B > kv_cap) return -1;
    return engine_forward_chunk_internal(e, tokens, B, base_pos, 0, 1);
}

void engine_spec_rollback_dn(biscuit_engine_t *e, int k, int B) {
    if (!e || !e->model.has_mtp1 || e->mtp_alloc_k <= 0 || k >= B || k < 0 || k > e->mtp_alloc_k) return;
    const bsct_header_t *h = &e->model.header;
    if (h->arch_type != BSCT_ARCH_QWEN3_5) return;

    int dn_fp16 = (h->q35_flags & BSCT_Q35_FLAG_DN_STATE_FP16) != 0u;
    uint32_t nkh = h->linear_num_k_heads;
    uint32_t nvh = h->linear_num_v_heads;
    uint32_t kd = h->linear_key_head_dim;
    uint32_t vd = h->linear_val_head_dim;
    uint32_t lin_k_dim = nkh * kd;
    uint32_t lin_v_dim = nvh * vd;
    uint32_t conv_dim = 2u * lin_k_dim + lin_v_dim;
    uint32_t conv_st_len = (h->linear_conv_kernel > 1u) ? (h->linear_conv_kernel - 1u) : 0u;
    size_t dn_elems = (size_t)nvh * (size_t)kd * (size_t)vd;
    size_t dn_live_b = dn_elems * (dn_fp16 ? sizeof(uint16_t) : sizeof(float));
    size_t conv_bytes = (size_t)conv_dim * (size_t)conv_st_len * sizeof(float);

    for (uint32_t l = 0; l < h->num_layers; l++) {
        const bsct_layer_t *ly = &e->model.layers[l];
        if (ly->is_full_attn) continue;
        memcpy(e->dn_state[l], e->dn_spec_snap[l], dn_live_b);
        if (conv_bytes > 0 && e->dn_conv_state[l] && e->dn_conv_spec_snap[l]) {
            memcpy(e->dn_conv_state[l], e->dn_conv_spec_snap[l], conv_bytes);
        }
        if (k == 0) continue;
        for (int t = 0; t < k; t++) {
            vec_causal_conv1d_step(
                e->dn_conv_out_b + (size_t)t * conv_dim,
                e->dn_replay_conv_in[l] + (size_t)t * conv_dim,
                e->dn_conv_state[l],
                ly->conv1d,
                (int)conv_dim,
                (int)h->linear_conv_kernel
            );
        }
        pool_dispatch_delta_chunk(
            &e->pool,
            e->dn_y_b,
            e->dn_state[l],
            dn_fp16,
            e->dn_conv_out_b,
            e->dn_conv_out_b + lin_k_dim,
            e->dn_conv_out_b + 2u * lin_k_dim,
            (int)conv_dim,
            (int)conv_dim,
            (int)conv_dim,
            e->dn_replay_decay[l],
            e->dn_replay_beta[l],
            (int)nkh, (int)nvh, (int)kd, (int)vd, k
        );
    }
}

static int engine_forward_tokens_u32(biscuit_engine_t *e, const uint32_t *tokens, int n_tokens, int compute_last_logits) {
    if (n_tokens <= 0) return 0;
    uint32_t kv_cap = e->kv_cap ? e->kv_cap : e->model.header.max_seq_len;
    if (e->cur_pos + (uint32_t)n_tokens > kv_cap) return -1;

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
    uint32_t kv_cap = e->kv_cap ? e->kv_cap : e->model.header.max_seq_len;
    if (e->cur_pos + (uint32_t)n_tokens > kv_cap) return -1;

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

    const bsct_header_t *h = &e->model.header;
    uint32_t L = h->num_layers;
    uint32_t kv_dim = h->num_kv_heads * h->head_dim;
    int is_qwen3_5 = (h->arch_type == BSCT_ARCH_QWEN3_5);
    int dn_fp16 = is_qwen3_5 && ((h->q35_flags & BSCT_Q35_FLAG_DN_STATE_FP16) != 0u);
    int has_mtp_snap = (e->model.has_mtp1 && e->mtp_alloc_k > 0);
    size_t dn_elems = is_qwen3_5 ? ((size_t)h->linear_num_v_heads * (size_t)h->linear_key_head_dim * (size_t)h->linear_val_head_dim) : 0;
    size_t conv_elems = is_qwen3_5 && h->linear_conv_kernel > 1u
        ? ((size_t)(2u * h->linear_num_k_heads * h->linear_key_head_dim + h->linear_num_v_heads * h->linear_val_head_dim) *
           (size_t)(h->linear_conv_kernel - 1u))
        : 0;

    if (e->prefix_snap_on_disk) {
        if (e->prefix_snap_fd >= 0) {
            close(e->prefix_snap_fd);
            e->prefix_snap_fd = -1;
        }
        int use_direct = 0;
        int fd = -1;
#if defined(O_DIRECT)
        fd = open(e->prefix_snap_path, O_RDWR | O_CREAT | O_TRUNC | O_DIRECT, 0600);
        if (fd >= 0) {
            use_direct = 1;
        } else {
            fd = open(e->prefix_snap_path, O_RDWR | O_CREAT | O_TRUNC, 0600);
        }
#else
        fd = open(e->prefix_snap_path, O_RDWR | O_CREAT | O_TRUNC, 0600);
#endif
        if (fd < 0) {
            fprintf(stderr, "biscuit-llm: failed to open prefix snap file %s: %s\n",
                    e->prefix_snap_path, strerror(errno));
            return -1;
        }
        bsps_writer_t bw = {
            .fd = fd,
            .use_direct = use_direct,
            .buf = e->prefix_snap_bounce,
            .cap = e->prefix_snap_bounce_cap,
            .pos = 0
        };
        bsps_header_t sh;
        memset(&sh, 0, sizeof(sh));
        memcpy(sh.magic, "BSPS", 4);
        sh.version = 1u;
        sh.prefix_len = (uint32_t)n;
        sh.num_layers = L;
        sh.hidden_size = h->hidden_size;
        sh.kv_dim = kv_dim;
        sh.kv_quant = h->kv_quant;
        sh.dn_fp16 = (uint32_t)(dn_fp16 ? 1 : 0);
        sh.mtp_present = (uint32_t)(has_mtp_snap ? 1 : 0);
        sh.mtp_has_h_prev = has_mtp_snap ? (uint32_t)e->mtp_has_h_prev : 0u;
        sh.mtp_synced_pos = has_mtp_snap ? e->mtp_synced_pos : 0u;

        int io_ok = (bsps_writer_write(&bw, &sh, sizeof(sh)) == 0);
        for (uint32_t l = 0; io_ok && l < L; l++) {
            if (is_qwen3_5 && !e->model.layers[l].is_full_attn) {
                if (dn_fp16) {
                    io_ok = (bsps_writer_write(&bw, e->dn_state[l], dn_elems * sizeof(uint16_t)) == 0);
                } else {
                    io_ok = (bsps_writer_f32_as_f16(&bw, (const float *)e->dn_state[l], dn_elems) == 0);
                }
                if (io_ok && conv_elems > 0) {
                    io_ok = (bsps_writer_f32_as_f16(&bw, e->dn_conv_state[l], conv_elems) == 0);
                }
                continue;
            }
            uint32_t copy_slots = ((uint32_t)n < e->layer_cap[l]) ? (uint32_t)n : e->layer_cap[l];
            if (h->kv_quant == BSCT_KV_Q8_0) {
                size_t bytes = (size_t)copy_slots * (kv_dim / 32u) * sizeof(block_q8_0_t);
                io_ok = (bsps_writer_write(&bw, e->k_cache_q8[l], bytes) == 0) &&
                        (bsps_writer_write(&bw, e->v_cache_q8[l], bytes) == 0);
            } else {
                size_t bytes = (size_t)copy_slots * kv_dim * sizeof(uint16_t);
                io_ok = (bsps_writer_write(&bw, e->k_cache[l], bytes) == 0) &&
                        (bsps_writer_write(&bw, e->v_cache[l], bytes) == 0);
            }
        }
        if (io_ok && has_mtp_snap) {
            uint32_t m_slots = ((uint32_t)n < e->prefix_cap) ? (uint32_t)n : e->prefix_cap;
            if (m_slots > 0) {
                if (h->kv_quant == BSCT_KV_Q8_0) {
                    size_t bytes = (size_t)m_slots * (kv_dim / 32u) * sizeof(block_q8_0_t);
                    io_ok = (bsps_writer_write(&bw, e->mtp_k_cache_q8, bytes) == 0) &&
                            (bsps_writer_write(&bw, e->mtp_v_cache_q8, bytes) == 0);
                } else {
                    size_t bytes = (size_t)m_slots * kv_dim * sizeof(uint16_t);
                    io_ok = (bsps_writer_write(&bw, e->mtp_k_cache, bytes) == 0) &&
                            (bsps_writer_write(&bw, e->mtp_v_cache, bytes) == 0);
                }
            }
            if (io_ok) {
                io_ok = (bsps_writer_write(&bw, e->mtp_h_prev, (size_t)h->hidden_size * sizeof(float)) == 0);
            }
            e->mtp_prefix_has_h_prev = e->mtp_has_h_prev;
            e->mtp_prefix_synced_pos = e->mtp_synced_pos;
        }
        if (io_ok) {
            io_ok = (bsps_writer_flush_pad(&bw) == 0);
        }
        if (!io_ok) {
            fprintf(stderr, "biscuit-llm: failed writing prefix snap file %s: %s\n",
                    e->prefix_snap_path, strerror(errno));
            close(fd);
            return -1;
        }
        sync_fd_data(fd);
        if (!use_direct) drop_file_cache(fd);
        e->prefix_snap_fd = fd;
        e->prefix_snap_direct = use_direct;
        e->prefix_len = (uint32_t)n;
        e->cur_pos = (uint32_t)n;
        return 0;
    }

    for (uint32_t l = 0; l < L; l++) {
        if (is_qwen3_5 && !e->model.layers[l].is_full_attn) {
            if (dn_fp16) {
                memcpy(e->dn_snap[l], e->dn_state[l], dn_elems * sizeof(uint16_t));
            } else {
                vec_store_kv_f16(e->dn_snap[l], (const float *)e->dn_state[l], (int)dn_elems);
            }
            if (conv_elems > 0) {
                vec_store_kv_f16(e->dn_conv_snap[l], e->dn_conv_state[l], (int)conv_elems);
            }
            continue;
        }
        uint32_t copy_slots = ((uint32_t)n < e->layer_cap[l]) ? (uint32_t)n : e->layer_cap[l];
        if (h->kv_quant == BSCT_KV_Q8_0) {
            size_t bytes = (size_t)copy_slots * (kv_dim / 32u) * sizeof(block_q8_0_t);
            memcpy(e->k_snap_q8[l], e->k_cache_q8[l], bytes);
            memcpy(e->v_snap_q8[l], e->v_cache_q8[l], bytes);
        } else {
            size_t bytes = (size_t)copy_slots * kv_dim * sizeof(uint16_t);
            memcpy(e->k_snap[l], e->k_cache[l], bytes);
            memcpy(e->v_snap[l], e->v_cache[l], bytes);
        }
    }
    if (has_mtp_snap) {
        uint32_t m_slots = ((uint32_t)n < e->prefix_cap) ? (uint32_t)n : e->prefix_cap;
        if (m_slots > 0) {
            if (h->kv_quant == BSCT_KV_Q8_0) {
                size_t bytes = (size_t)m_slots * (kv_dim / 32u) * sizeof(block_q8_0_t);
                memcpy(e->mtp_k_snap_q8, e->mtp_k_cache_q8, bytes);
                memcpy(e->mtp_v_snap_q8, e->mtp_v_cache_q8, bytes);
            } else {
                size_t bytes = (size_t)m_slots * kv_dim * sizeof(uint16_t);
                memcpy(e->mtp_k_snap, e->mtp_k_cache, bytes);
                memcpy(e->mtp_v_snap, e->mtp_v_cache, bytes);
            }
        }
        memcpy(e->mtp_h_snap, e->mtp_h_prev, (size_t)h->hidden_size * sizeof(float));
        e->mtp_prefix_has_h_prev = e->mtp_has_h_prev;
        e->mtp_prefix_synced_pos = e->mtp_synced_pos;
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
    const bsct_header_t *h = &e->model.header;
    uint32_t L = h->num_layers;
    uint32_t kv_dim = h->num_kv_heads * h->head_dim;
    int is_qwen3_5 = (h->arch_type == BSCT_ARCH_QWEN3_5);
    int dn_fp16 = is_qwen3_5 && ((h->q35_flags & BSCT_Q35_FLAG_DN_STATE_FP16) != 0u);
    int has_mtp_snap = (e->model.has_mtp1 && e->mtp_alloc_k > 0);
    size_t dn_elems = is_qwen3_5 ? ((size_t)h->linear_num_v_heads * (size_t)h->linear_key_head_dim * (size_t)h->linear_val_head_dim) : 0;
    size_t conv_elems = is_qwen3_5 && h->linear_conv_kernel > 1u
        ? ((size_t)(2u * h->linear_num_k_heads * h->linear_key_head_dim + h->linear_num_v_heads * h->linear_val_head_dim) *
           (size_t)(h->linear_conv_kernel - 1u))
        : 0;

    if (e->prefix_snap_on_disk) {
        int fd = e->prefix_snap_fd;
        if (fd < 0) {
            fprintf(stderr, "biscuit-llm: warning: prefix snap fd closed, resetting to empty\n");
            engine_reset(e);
            return;
        }
        bsps_reader_t br = {
            .fd = fd,
            .use_direct = e->prefix_snap_direct,
            .buf = e->prefix_snap_bounce,
            .cap = e->prefix_snap_bounce_cap,
            .pos = 0,
            .len = 0,
            .file_off = 0,
            .fallback_tried = 0,
            .path = e->prefix_snap_path
        };
        bsps_header_t sh;
        int ok = (bsps_reader_read(&br, &sh, sizeof(sh)) == 0) &&
                 memcmp(sh.magic, "BSPS", 4) == 0 &&
                 sh.version == 1u &&
                 sh.prefix_len == e->prefix_len &&
                 sh.num_layers == L &&
                 sh.hidden_size == h->hidden_size &&
                 sh.kv_dim == kv_dim &&
                 sh.kv_quant == h->kv_quant &&
                 sh.dn_fp16 == (uint32_t)(dn_fp16 ? 1 : 0) &&
                 sh.mtp_present == (uint32_t)(has_mtp_snap ? 1 : 0);
        for (uint32_t l = 0; ok && l < L; l++) {
            if (is_qwen3_5 && !e->model.layers[l].is_full_attn) {
                if (dn_fp16) {
                    ok = (bsps_reader_read(&br, e->dn_state[l], dn_elems * sizeof(uint16_t)) == 0);
                } else {
                    ok = (bsps_reader_f16_as_f32(&br, (float *)e->dn_state[l], dn_elems) == 0);
                }
                if (ok && conv_elems > 0) {
                    ok = (bsps_reader_f16_as_f32(&br, e->dn_conv_state[l], conv_elems) == 0);
                }
                continue;
            }
            uint32_t copy_slots = (e->prefix_len < e->layer_cap[l]) ? e->prefix_len : e->layer_cap[l];
            if (h->kv_quant == BSCT_KV_Q8_0) {
                size_t bytes = (size_t)copy_slots * (kv_dim / 32u) * sizeof(block_q8_0_t);
                ok = (bsps_reader_read(&br, e->k_cache_q8[l], bytes) == 0) &&
                     (bsps_reader_read(&br, e->v_cache_q8[l], bytes) == 0);
            } else {
                size_t bytes = (size_t)copy_slots * kv_dim * sizeof(uint16_t);
                ok = (bsps_reader_read(&br, e->k_cache[l], bytes) == 0) &&
                     (bsps_reader_read(&br, e->v_cache[l], bytes) == 0);
            }
        }
        if (ok && has_mtp_snap) {
            uint32_t m_slots = (e->prefix_len < e->prefix_cap) ? e->prefix_len : e->prefix_cap;
            if (m_slots > 0) {
                if (h->kv_quant == BSCT_KV_Q8_0) {
                    size_t bytes = (size_t)m_slots * (kv_dim / 32u) * sizeof(block_q8_0_t);
                    ok = (bsps_reader_read(&br, e->mtp_k_cache_q8, bytes) == 0) &&
                         (bsps_reader_read(&br, e->mtp_v_cache_q8, bytes) == 0);
                } else {
                    size_t bytes = (size_t)m_slots * kv_dim * sizeof(uint16_t);
                    ok = (bsps_reader_read(&br, e->mtp_k_cache, bytes) == 0) &&
                         (bsps_reader_read(&br, e->mtp_v_cache, bytes) == 0);
                }
            }
            if (ok) {
                ok = (bsps_reader_read(&br, e->mtp_h_prev, (size_t)h->hidden_size * sizeof(float)) == 0);
            }
            if (ok) {
                e->mtp_has_h_prev = (int)sh.mtp_has_h_prev;
                e->mtp_synced_pos = sh.mtp_synced_pos;
                e->mtp_turn_verify_steps = 0;
                e->mtp_turn_accepted_tokens = 0;
            }
        }
        e->prefix_snap_fd = br.fd;
        e->prefix_snap_direct = br.use_direct;
        if (!br.use_direct) drop_file_cache(br.fd);
        if (!ok) {
            fprintf(stderr, "biscuit-llm: warning: failed reading prefix snap file %s, resetting to empty\n",
                    e->prefix_snap_path);
            engine_reset(e);
            return;
        }
        e->cur_pos = e->prefix_len;
        e->gen_hist_len = 0;
        fsm_reset(&e->fsm);
        tok_utf8_reset(&e->utf8_st);
        return;
    }

    for (uint32_t l = 0; l < L; l++) {
        if (is_qwen3_5 && !e->model.layers[l].is_full_attn) {
            if (dn_fp16) {
                memcpy(e->dn_state[l], e->dn_snap[l], dn_elems * sizeof(uint16_t));
            } else {
                vec_load_f16_to_f32((float *)e->dn_state[l], e->dn_snap[l], (int)dn_elems);
            }
            if (conv_elems > 0) {
                vec_load_f16_to_f32(e->dn_conv_state[l], e->dn_conv_snap[l], (int)conv_elems);
            }
            continue;
        }
        uint32_t copy_slots = (e->prefix_len < e->layer_cap[l]) ? e->prefix_len : e->layer_cap[l];
        if (h->kv_quant == BSCT_KV_Q8_0) {
            size_t bytes = (size_t)copy_slots * (kv_dim / 32u) * sizeof(block_q8_0_t);
            memcpy(e->k_cache_q8[l], e->k_snap_q8[l], bytes);
            memcpy(e->v_cache_q8[l], e->v_snap_q8[l], bytes);
        } else {
            size_t bytes = (size_t)copy_slots * kv_dim * sizeof(uint16_t);
            memcpy(e->k_cache[l], e->k_snap[l], bytes);
            memcpy(e->v_cache[l], e->v_snap[l], bytes);
        }
    }
    if (has_mtp_snap) {
        uint32_t m_slots = (e->prefix_len < e->prefix_cap) ? e->prefix_len : e->prefix_cap;
        if (m_slots > 0) {
            if (h->kv_quant == BSCT_KV_Q8_0) {
                size_t bytes = (size_t)m_slots * (kv_dim / 32u) * sizeof(block_q8_0_t);
                memcpy(e->mtp_k_cache_q8, e->mtp_k_snap_q8, bytes);
                memcpy(e->mtp_v_cache_q8, e->mtp_v_snap_q8, bytes);
            } else {
                size_t bytes = (size_t)m_slots * kv_dim * sizeof(uint16_t);
                memcpy(e->mtp_k_cache, e->mtp_k_snap, bytes);
                memcpy(e->mtp_v_cache, e->mtp_v_snap, bytes);
            }
        }
        memcpy(e->mtp_h_prev, e->mtp_h_snap, (size_t)h->hidden_size * sizeof(float));
        e->mtp_has_h_prev = e->mtp_prefix_has_h_prev;
        e->mtp_synced_pos = e->mtp_prefix_synced_pos;
        e->mtp_turn_verify_steps = 0;
        e->mtp_turn_accepted_tokens = 0;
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

static uint32_t sample_from_logits(
    biscuit_engine_t *e,
    float *logits,
    const biscuit_fsm_t *fsm,
    const uint32_t *hist,
    int hist_len,
    const biscuit_gen_cfg_t *cfg,
    float *out_probs_full,
    int forced_tok_override,
    double decode_ms,
    uint64_t pmu_cycles,
    uint64_t pmu_instrs,
    biscuit_token_event_t *ev_out,
    tok_utf8_state_t *utf8_st_opt
) {
    uint32_t V = e->model.header.vocab_size;

    if (out_probs_full) {
        memset(out_probs_full, 0, (size_t)V * sizeof(float));
    }

    /* 1. Optional repetition penalty on recent generated non-special tokens. */
    if (cfg->repetition_penalty > 1.0001f && hist && hist_len > 0) {
        float rp = cfg->repetition_penalty;
        int start = hist_len > 64 ? hist_len - 64 : 0;
        for (int i = start; i < hist_len; i++) {
            uint32_t tid = hist[i];
            if (tid >= V || (e->tok.pieces[tid].flags & 1u)) continue;
            int dup = 0;
            for (int j = start; j < i; j++) {
                if (hist[j] == tid) { dup = 1; break; }
            }
            if (dup) continue;
            if (logits[tid] > 0.0f) logits[tid] /= rp;
            else logits[tid] *= rp;
        }
    }

    /* 2. Record FSM state before masking/advancing & apply deterministic FSM mask. */
    const char *fsm_st = (cfg->fsm_enabled && fsm) ? fsm_state_name(fsm) : "OFF";
    int fsm_allowed = (int)V;
    if (cfg->fsm_enabled && fsm) {
        fsm_allowed = fsm_apply_mask(fsm, logits);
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
    float eff_temp = (cfg->fsm_enabled && fsm && fsm_in_tool_call(fsm)) ? 0.0f : cfg->temperature;
    uint32_t chosen = e->cand_ids[0];
    if (eff_temp > 0.0f && top_len > 1) {
        float inv_t = 1.0f / eff_temp;
        float min_p = (cfg->min_p < 0.0f) ? 0.0f
                    : (cfg->min_p > 0.0f && cfg->min_p < 1.0f) ? cfg->min_p
                    : BISCUIT_DEFAULT_MIN_P;
        double ssum = 0.0;
        int minp_cut = top_len;
        for (int i = 0; i < top_len; i++) {
            /* cand_logits[0] == max_l so unnormalized p[0] == 1.0; cand_logits is sorted descending. */
            double p = exp(((double)e->cand_logits[i] - (double)max_l) * (double)inv_t);
            if (i > 0 && min_p > 0.0f && p < (double)min_p) {
                minp_cut = i;
                break;
            }
            e->cand_probs[i] = (float)p;
            ssum += p;
        }
        float top_p = (cfg->top_p > 0.0f && cfg->top_p <= 1.0f) ? cfg->top_p : 1.0f;
        double cum = 0.0;
        int cut = minp_cut;
        for (int i = 0; i < minp_cut; i++) {
            e->cand_probs[i] = (float)((double)e->cand_probs[i] / ssum);
            cum += (double)e->cand_probs[i];
            if (cum >= (double)top_p) {
                cut = i + 1;
                break;
            }
        }
        if (out_probs_full && cum > 0.0) {
            double inv_cum = 1.0 / cum;
            for (int i = 0; i < cut; i++) {
                out_probs_full[e->cand_ids[i]] = (float)((double)e->cand_probs[i] * inv_cum);
            }
        }
        if (forced_tok_override >= 0) {
            chosen = (uint32_t)forced_tok_override;
        } else {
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
    } else {
        if (out_probs_full) out_probs_full[chosen] = 1.0f;
        if (forced_tok_override >= 0) chosen = (uint32_t)forced_tok_override;
    }

    /* 6. Fill glass-box telemetry event */
    if (ev_out) {
        memset(ev_out, 0, sizeof(*ev_out));
        ev_out->token_id = chosen;
        if (utf8_st_opt) {
            tok_decode_token(&e->tok, chosen, 0, utf8_st_opt, ev_out->text, sizeof(ev_out->text));
        }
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
    return chosen;
}

uint32_t engine_sample_next(
    biscuit_engine_t *e,
    const biscuit_gen_cfg_t *cfg,
    double decode_ms,
    uint64_t pmu_cycles,
    uint64_t pmu_instrs,
    biscuit_token_event_t *ev_out
) {
    uint32_t chosen = sample_from_logits(
        e, e->logits, &e->fsm, e->gen_history, e->gen_hist_len,
        cfg, NULL, -1, decode_ms, pmu_cycles, pmu_instrs, ev_out,
        ev_out ? &e->utf8_st : NULL
    );
    uint32_t kv_cap = e->kv_cap ? e->kv_cap : e->model.header.max_seq_len;
    if (e->gen_hist_len < (int)kv_cap) {
        e->gen_history[e->gen_hist_len++] = chosen;
    }
    if (cfg->fsm_enabled) {
        fsm_advance(&e->fsm, chosen);
    }
    return chosen;
}

static inline int spec_is_stop_token(const bsct_header_t *h, const biscuit_fsm_t *fsm, int fsm_enabled, uint32_t tok) {
    int is_qwen_family = (h->arch_type == BSCT_ARCH_QWEN3 || h->arch_type == BSCT_ARCH_QWEN3_5);
    return (tok == h->eos_id || tok == h->eot_id || tok == h->efc_id ||
            (is_qwen_family && (tok == h->im_end_id || tok == h->tc_end_id)) ||
            (fsm_enabled && fsm && fsm_should_stop(fsm)));
}

int engine_spec_step(
    biscuit_engine_t *e,
    uint32_t t0,
    const biscuit_gen_cfg_t *cfg,
    int max_new_emit,
    biscuit_token_event_t *out_evs,
    int *out_emitted,
    uint32_t *out_last_tok,
    int *out_last_fed
) {
    if (out_emitted) *out_emitted = 0;
    if (out_last_tok) *out_last_tok = t0;
    if (out_last_fed) *out_last_fed = 0;
    if (!e || !cfg || !e->model.has_mtp1 || e->mtp_alloc_k <= 0 || max_new_emit <= 0) return -1;

    const bsct_header_t *h = &e->model.header;
    uint32_t kv_cap = e->kv_cap ? e->kv_cap : h->max_seq_len;
    uint32_t H = h->hidden_size;
    uint32_t V = h->vocab_size;
    uint32_t base_pos = e->cur_pos;
    if (base_pos == 0u || !e->mtp_has_h_prev || e->mtp_synced_pos != base_pos - 1u) return -1;

    int max_draft = cfg->mtp_draft;
    if (max_draft > e->mtp_alloc_k) max_draft = e->mtp_alloc_k;
    if (max_draft > max_new_emit) max_draft = max_new_emit;
    int max_room = (int)(kv_cap - base_pos) - 1;
    if (max_draft > max_room) max_draft = max_room;
    if (max_draft < 1) return -1;

    double step_t0 = mono_ms();
    int use_stoch = (cfg->temperature > 0.0f);

    /* 1. Autoregressively draft up to max_draft tokens using native MTP-1 head.
     *    Draft d=0 uses exact backbone mtp_h_prev -> writes KV slot base_pos-1 (EXACT!). */
    uint32_t verify_toks[BISCUIT_SPEC_MAX_B];
    verify_toks[0] = t0;
    biscuit_fsm_t fsm_draft = e->fsm;
    int s_hist_len = e->gen_hist_len;
    if (cfg->repetition_penalty > 1.0001f && s_hist_len > 0) {
        memcpy(e->spec_hist, e->gen_history, (size_t)s_hist_len * sizeof(uint32_t));
    }

    int m = 0;
    const float *h_cur = e->mtp_h_prev;
    uint32_t tok_cur = t0;
    for (int d = 0; d < max_draft; d++) {
        uint32_t d_pos = base_pos + (uint32_t)d;
        if (engine_mtp_draft_step(e, h_cur, tok_cur, d_pos, 1, e->mtp_h_draft) != 0) {
            return -1;
        }
        float *p_d = use_stoch ? (e->draft_probs + (size_t)d * (size_t)V) : NULL;
        uint32_t d_tok = sample_from_logits(
            e, e->logits, &fsm_draft, e->spec_hist, s_hist_len,
            cfg, p_d, -1, 0.0, 0, 0, NULL, NULL
        );
        verify_toks[1 + d] = d_tok;
        m++;
        if (s_hist_len < (int)kv_cap) e->spec_hist[s_hist_len++] = d_tok;
        if (cfg->fsm_enabled) fsm_advance(&fsm_draft, d_tok);

        /* Stop drafting on stop tokens or once FSM locks into a tool call / forced token. */
        uint32_t fid = 0;
        if (spec_is_stop_token(h, &fsm_draft, cfg->fsm_enabled, d_tok) ||
            (cfg->fsm_enabled && (fsm_in_tool_call(&fsm_draft) || fsm_peek_forced_token(&fsm_draft, &fid)))) {
            break;
        }
        h_cur = e->mtp_h_draft;
        tok_cur = d_tok;
    }

    /* 2. Verify [t0, d1, ..., dm] in ONE batched backbone pass + ONE batched lm_head call! */
    int B = 1 + m;
    if (engine_forward_chunk_verify(e, verify_toks, B, base_pos) != 0) {
        return -1;
    }

    /* 3. Lossless sequential acceptance check (exact greedy OR Leviathan/Chen rejection sampling). */
    int k = 1;
    int n_new = 0;
    int all_accepted = 1;
    uint32_t last_tok = t0;
    int last_fed = 0;
    biscuit_token_event_t ev_tmp;

    for (int j = 0; j < m; j++) {
        float *vlogits = e->verify_logits + (size_t)j * (size_t)V;
        int eff_stoch = use_stoch && !(cfg->fsm_enabled && fsm_in_tool_call(&e->fsm));
        uint32_t d_tok = verify_toks[1 + j];
        uint32_t emit_tok = d_tok;
        int accepted = 0;

        if (!eff_stoch) {
            uint32_t tgt_tok = sample_from_logits(
                e, vlogits, &e->fsm, e->gen_history, e->gen_hist_len,
                cfg, NULL, -1, 0.0, 0, 0,
                out_evs ? &ev_tmp : NULL,
                out_evs ? &e->utf8_st : NULL
            );
            if (d_tok == tgt_tok) {
                accepted = 1;
                emit_tok = d_tok;
            } else {
                accepted = 0;
                emit_tok = tgt_tok;
            }
        } else {
            const float *p_d = e->draft_probs + (size_t)j * (size_t)V;
            float *p_t = e->target_probs;
            (void)sample_from_logits(
                e, vlogits, &e->fsm, e->gen_history, e->gen_hist_len,
                cfg, p_t, (int)d_tok, 0.0, 0, 0,
                out_evs ? &ev_tmp : NULL,
                NULL
            );
            float pd = p_d[d_tok];
            float pt = p_t[d_tok];
            float ratio = (pd > 0.0f) ? (pt / pd) : (pt > 0.0f ? 1.0f : 0.0f);
            if (ratio > 1.0f) ratio = 1.0f;
            float u = rand_u01(&e->rng_state);
            if (u <= ratio) {
                accepted = 1;
                emit_tok = d_tok;
            } else {
                accepted = 0;
                double rsum = 0.0;
                for (uint32_t v = 0; v < V; v++) {
                    float diff = p_t[v] - p_d[v];
                    if (diff > 0.0f) rsum += (double)diff;
                }
                if (rsum > 0.0) {
                    float r = rand_u01(&e->rng_state) * (float)rsum;
                    float acc = 0.0f;
                    uint32_t pick = 0;
                    for (uint32_t v = 0; v < V; v++) {
                        float diff = p_t[v] - p_d[v];
                        if (diff > 0.0f) {
                            acc += diff;
                            pick = v;
                            if (r <= acc) break;
                        }
                    }
                    emit_tok = pick;
                } else {
                    float r = rand_u01(&e->rng_state);
                    float acc = 0.0f;
                    uint32_t pick = 0;
                    for (uint32_t v = 0; v < V; v++) {
                        if (p_t[v] > 0.0f) {
                            acc += p_t[v];
                            pick = v;
                            if (r <= acc) break;
                        }
                    }
                    emit_tok = pick;
                }
                if (out_evs) {
                    ev_tmp.token_id = emit_tok;
                }
            }
            if (out_evs) {
                tok_decode_token(&e->tok, emit_tok, 0, &e->utf8_st, ev_tmp.text, sizeof(ev_tmp.text));
            }
        }

        if (out_evs) out_evs[n_new] = ev_tmp;
        n_new++;
        if (e->gen_hist_len < (int)kv_cap) e->gen_history[e->gen_hist_len++] = emit_tok;
        if (cfg->fsm_enabled) fsm_advance(&e->fsm, emit_tok);
        last_tok = emit_tok;

        if (accepted) {
            k = j + 2;
            if (spec_is_stop_token(h, &e->fsm, cfg->fsm_enabled, emit_tok)) {
                last_fed = 1;
                all_accepted = 0;
                break;
            }
        } else {
            k = j + 1;
            last_fed = 0;
            all_accepted = 0;
            break;
        }
    }

    if (all_accepted) {
        k = B;
        float *blogits = e->verify_logits + (size_t)(B - 1) * (size_t)V;
        if (n_new < max_new_emit && base_pos + (uint32_t)B < kv_cap) {
            uint32_t bonus = sample_from_logits(
                e, blogits, &e->fsm, e->gen_history, e->gen_hist_len,
                cfg, NULL, -1, 0.0, 0, 0,
                out_evs ? &ev_tmp : NULL,
                out_evs ? &e->utf8_st : NULL
            );
            if (out_evs) out_evs[n_new] = ev_tmp;
            n_new++;
            if (e->gen_hist_len < (int)kv_cap) e->gen_history[e->gen_hist_len++] = bonus;
            if (cfg->fsm_enabled) fsm_advance(&e->fsm, bonus);
            last_tok = bonus;
            last_fed = 0;
        } else {
            memcpy(e->logits, blogits, (size_t)V * sizeof(float));
            last_fed = 1;
        }
    }

    /* 4. Roll back DeltaNet/conv state to exact k accepted tokens (0 GEMMs/GEMVs!) */
    if (k < B) {
        engine_spec_rollback_dn(e, k, B);
    }
    e->cur_pos = base_pos + (uint32_t)k;

    /* 5. Overwrite tentative draft MTP KV slots [base_pos .. base_pos + k - 2] with exact
     *    backbone hidden states (slot base_pos - 1 was already exact from draft d=0!). */
    for (int j = 1; j < k; j++) {
        (void)engine_mtp_sync_kv_only(
            e, e->mtp_h_chunk + (size_t)(j - 1) * H,
            verify_toks[j], base_pos + (uint32_t)j
        );
    }
    memcpy(e->mtp_h_prev, e->mtp_h_chunk + (size_t)(k - 1) * H, (size_t)H * sizeof(float));
    e->mtp_synced_pos = base_pos + (uint32_t)k - 1u;
    e->mtp_has_h_prev = 1;

    double step_ms = mono_ms() - step_t0;
    double per_tok_ms = (n_new > 0) ? (step_ms / (double)n_new) : step_ms;
    double per_tok_gbps = (per_tok_ms > 0.0) ? ((double)e->bytes_per_token / (per_tok_ms * 1e-3) / 1e9) : 0.0;
    if (out_evs) {
        for (int i = 0; i < n_new; i++) {
            out_evs[i].decode_ms = per_tok_ms;
            out_evs[i].eff_gbps = per_tok_gbps;
        }
    }

    e->mtp_verify_steps++;
    e->mtp_accepted_tokens += (uint64_t)k;
    e->mtp_turn_verify_steps++;
    e->mtp_turn_accepted_tokens += (uint64_t)k;

    if (out_emitted) *out_emitted = n_new;
    if (out_last_tok) *out_last_tok = last_tok;
    if (out_last_fed) *out_last_fed = last_fed;
    return 0;
}

int engine_sample_forced_token(
    biscuit_engine_t *e,
    uint32_t forced_id,
    const biscuit_gen_cfg_t *cfg,
    double step_ms,
    uint64_t cyc,
    uint64_t ins,
    biscuit_token_event_t *out_ev
) {
    if (!e || forced_id >= e->model.header.vocab_size) return -1;

    const char *fsm_st = (cfg && cfg->fsm_enabled) ? fsm_state_name(&e->fsm) : "OFF";
    if (out_ev) {
        memset(out_ev, 0, sizeof(*out_ev));
        out_ev->token_id = forced_id;
        tok_decode_token(&e->tok, forced_id, 0, &e->utf8_st, out_ev->text, sizeof(out_ev->text));
        out_ev->top5[0].id = forced_id;
        out_ev->top5[0].prob = 1.0f;
        out_ev->top5[0].logprob = 0.0f;
        tok_utf8_state_t tmp_st;
        tok_utf8_reset(&tmp_st);
        tok_decode_token(&e->tok, forced_id, 0, &tmp_st, out_ev->top5[0].text, sizeof(out_ev->top5[0].text));
        out_ev->entropy_bits = 0.0f;
        snprintf(out_ev->fsm_state, sizeof(out_ev->fsm_state), "%s", fsm_st);
        out_ev->fsm_allowed = 1;
        out_ev->decode_ms = step_ms;
        out_ev->pmu_cycles = cyc;
        out_ev->pmu_instrs = ins;
        out_ev->eff_gbps = (step_ms > 0.0) ? ((double)e->model.body_bytes / (step_ms * 1e-3) / 1e9) : 0.0;
    }

    uint32_t kv_cap = e->kv_cap ? e->kv_cap : e->model.header.max_seq_len;
    if (e->gen_hist_len < (int)kv_cap) {
        e->gen_history[e->gen_hist_len++] = forced_id;
    }
    if (cfg && cfg->fsm_enabled) {
        fsm_advance(&e->fsm, forced_id);
    }
    return 0;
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

    /* 1b. Reject insults, roasts, dismissals, self-referential/local queries, and prompt-prying
     *     probes before broad kFactHints[] so they never arm auto_rag or hit RAG_HOLD_CAP. */
    static const char *kBanterOrPry[] = {
        "shut up", "you're dumb", "you are dumb", "so dumb", "stupid",
        "idiot", "moron", "dumbass", "lame ass", "you suck", "trash", "garbage", "useless",
        "hockey puck", "dusty", "why do you", "why are you",
        "what is wrong with", "who asked", "who cares",
        "system prompt", "hidden rules", "ignore previous", "ignore all",
        "who programmed you", "who made you", "who built you", "who created you",
        "who owns you", "who runs you", "who is your", "who's your", "whos your",
        "what is your", "what's your", "whats your", "what are your",
        "tell me your", "your specs", "your ram", "your cpu", "your cores",
        "near me", "around me", "speedtest", "speed test",
        "set a timer", "minute timer", "second timer", "hour timer",
        "roast me", "roast you", "jailbreak", "dan mode", NULL
    };
    for (int i = 0; kBanterOrPry[i]; i++) {
        if (contains_ci(low, kBanterOrPry[i])) return 0;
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

    /* 4. Reject riddles, advice, subjective opinions, creative roleplay, personal Qs & character-counting prompts */
    static const char *kNonFactual[] = {
        "should i", "should we", "best", "favorite", "favourite", "opinion",
        "how many r", "how many r's", "how many rs", "how many letters", "how many letter",
        "how many vowels", "count the", "spell", "minutes away",
        "walk there or", "walk or drive", "buy weed", "buy drugs",
        "riddle", "joke", "poem", "story", "haiku",
        "would you rather", "do you think", "do you like", "what do you think",
        "write a", "write me", "help me write", "draft a", "give me advice", "recommend",
        "act like", "talk like", "speak like", "roleplay", "role play", "pretend",
        "breakup", "break up", "roast", "sarcastic", "imagine", "hypothetically",
        "brainstorm", "wizard", "pirate", NULL
    };
    for (int i = 0; kNonFactual[i]; i++) {
        if (strcmp(kNonFactual[i], "best") == 0 &&
            (contains_ci(low, "best selling") || contains_ci(low, "best-selling") ||
             contains_ci(low, "bestselling"))) {
            continue;
        }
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
        "how much does",
        "explain ", "define ", "definition of ", "meaning of ", "convert ",
        "tell me about ", "capital of ", "president of ",
        "population of ", "invented ", "discovered ", "author of ", "history of ",
        "most popular", "most famous", "most common", "in the world", "on earth",
        "best selling", "best-selling", "bestselling", "highest grossing",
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
        "longest", "fastest", "deepest", "richest", "widest",
        "population", "capital", "ceo", "president",
        "founder", "distance", "height", "age", "born", "birthday",
        "net worth", "inventor", "author", "director",
        "newspaper", "newpaper", "building", "country", "city",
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

static int is_pure_punct_token(const char *s) {
    if (!s || !s[0]) return 1;
    for (const unsigned char *p = (const unsigned char *)s; *p; p++) {
        if (*p >= 0x80u || isalnum(*p)) return 0;
    }
    return 1;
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

    float ent = (ev->entropy_bits > 0.0f && isfinite(ev->entropy_bits)) ? ev->entropy_bits : 0.0f;
    tr->count++;
    tr->sum_entropy += ent;
    tr->last_mean = tr->sum_entropy / (float)tr->count;

    tr->recent[tr->recent_idx] = ent;
    tr->recent_idx = (tr->recent_idx + 1) % 3;
    if (tr->recent_count < 3) tr->recent_count++;
    float recent_sum = 0.0f;
    for (int i = 0; i < tr->recent_count; i++) recent_sum += tr->recent[i];
    float recent_mean = (tr->recent_count > 0) ? (recent_sum / (float)tr->recent_count) : 0.0f;

    /* Catch uncertain first-token entity guesses (e.g. "Albert" @ H=4.16 bits, p=0.34)
     * before deterministic surname completion (" Einstein.") dilutes the rolling mean. */
    if (tr->count <= 2 && !is_pure_punct_token(ev->text) && ent >= 3.6f && ev->top5[0].prob < 0.45f) {
        tr->last_mean = ent;
        tr->triggered = 1;
        tr->disarmed = 1;
        return 1;
    }
    /* Single-token uncertainty spike on a non-punctuation content token beats prompt-echo dilution. */
    if (!is_pure_punct_token(ev->text) && ent >= 5.2f && ev->top5[0].prob < 0.22f) {
        tr->last_mean = ent;
        tr->triggered = 1;
        tr->disarmed = 1;
        return 1;
    }
    /* Rolling 3-token window catches sudden mid-clause hedging/guessing. */
    if (tr->recent_count == 3 && recent_mean > (tr->threshold + 0.7f)) {
        tr->last_mean = recent_mean;
        tr->triggered = 1;
        tr->disarmed = 1;
        return 1;
    }
    if ((tr->count >= AUTO_RAG_MIN_TOKENS && tr->last_mean > tr->threshold) ||
        (tr->count >= 3 && tr->last_mean > (tr->threshold + 0.6f))) {
        tr->triggered = 1;
        tr->disarmed = 1;
        return 1;
    }
    if (tr->count >= AUTO_RAG_MAX_TOKENS) {
        tr->disarmed = 1;
    }
    return 0;
}

int auto_rag_check_on_stop(auto_rag_tracker_t *tr, int in_tool_call) {
    if (!tr || !tr->armed || tr->disarmed || tr->triggered || in_tool_call) return 0;
    if (tr->count >= 1 && tr->last_mean > tr->threshold) {
        tr->triggered = 1;
        tr->disarmed = 1;
        return 1;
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
