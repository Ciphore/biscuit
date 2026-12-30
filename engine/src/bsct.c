#include "bsct.h"

#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <stdio.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

static void set_err(char *buf, size_t cap, const char *msg) {
    if (buf && cap > 0) {
        snprintf(buf, cap, "%s", msg);
    }
}

float bsct_f16_to_f32(uint16_t h) {
#if defined(__aarch64__)
    __fp16 f;
    memcpy(&f, &h, 2);
    return (float)f;
#else
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t bits;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            exp = 1;
            while ((mant & 0x0400u) == 0) {
                mant <<= 1;
                exp--;
            }
            mant &= 0x03FFu;
            bits = sign | ((exp + 112u) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out;
    memcpy(&out, &bits, 4);
    return out;
#endif
}

uint16_t bsct_f32_to_f16(float x) {
#if defined(__aarch64__)
    __fp16 f = (__fp16)x;
    uint16_t h;
    memcpy(&h, &f, 2);
    return h;
#else
    uint32_t bits;
    memcpy(&bits, &x, 4);
    uint32_t sign = (bits >> 16) & 0x8000u;
    int32_t  exp  = (int32_t)((bits >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = bits & 0x007FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return (uint16_t)sign;
        mant |= 0x00800000u;
        uint32_t shift = (uint32_t)(14 - exp);
        uint32_t half_mant = mant >> shift;
        uint32_t rem = mant & ((1u << shift) - 1u);
        uint32_t mid = 1u << (shift - 1u);
        if (rem > mid || (rem == mid && (half_mant & 1u))) half_mant++;
        return (uint16_t)(sign | half_mant);
    } else if (exp >= 31) {
        if (((bits >> 23) & 0xFFu) == 0xFFu && mant != 0) {
            return (uint16_t)(sign | 0x7E00u);
        }
        return (uint16_t)(sign | 0x7C00u);
    } else {
        uint32_t half_mant = mant >> 13;
        uint32_t rem = mant & 0x1FFFu;
        if (rem > 0x1000u || (rem == 0x1000u && (half_mant & 1u))) {
            half_mant++;
            if (half_mant == 0x0400u) {
                half_mant = 0;
                exp++;
                if (exp >= 31) return (uint16_t)(sign | 0x7C00u);
            }
        }
        return (uint16_t)(sign | ((uint32_t)exp << 10) | half_mant);
    }
#endif
}

const char *bsct_quant_name(uint32_t quant) {
    switch (quant) {
        case BSCT_QUANT_Q4_0_TILE: return "Q4_0_TILE";
        case BSCT_QUANT_I2_TILE:   return "I2_TILE";
        case BSCT_QUANT_Q8_0_ROW:  return "Q8_0_ROW";
        default:                   return "UNKNOWN";
    }
}

const char *bsct_arch_name(uint32_t arch) {
    switch (arch) {
        case BSCT_ARCH_GEMMA3:  return "gemma3";
        case BSCT_ARCH_QWEN3:   return "qwen3";
        case BSCT_ARCH_QWEN3_5: return "qwen3_5";
        default:                return "unknown";
    }
}

const char *bsct_kv_quant_name(uint32_t kv_quant) {
    switch (kv_quant) {
        case BSCT_KV_FP16: return "fp16";
        case BSCT_KV_Q8_0: return "q8_0";
        default:           return "unknown";
    }
}

size_t bsct_matrix_bytes(uint32_t quant, uint32_t N, uint32_t K) {
    switch (quant) {
        case BSCT_QUANT_Q4_0_TILE:
            return (size_t)(N / 16u) * (size_t)(K / 32u) * BSCT_Q4_TILE_BYTES;
        case BSCT_QUANT_I2_TILE:
            return (size_t)(N / 16u) * (size_t)(K / 128u) * BSCT_I2_TILE_BYTES;
        case BSCT_QUANT_Q8_0_ROW:
            return (size_t)N * (size_t)(K / 32u) * BSCT_Q8_BLOCK_BYTES;
        default:
            return 0;
    }
}

static int valid_matrix_dims(uint32_t quant, uint32_t N, uint32_t K) {
    if (N == 0 || K == 0) return 0;
    switch (quant) {
        case BSCT_QUANT_Q4_0_TILE:
            return (N % 16u == 0) && (K % 32u == 0);
        case BSCT_QUANT_I2_TILE:
            return (N % 16u == 0) && (K % 128u == 0);
        case BSCT_QUANT_Q8_0_ROW:
            return (N % 2u == 0) && (K % 32u == 0);
        default:
            return 0;
    }
}

static const uint8_t *take_tensor(
    const uint8_t *base,
    uint64_t total_bytes,
    uint64_t *cursor,
    uint64_t nbytes
) {
    uint64_t off = bsct_align64(*cursor);
    if (off > total_bytes || nbytes > total_bytes - off) {
        return NULL;
    }
    *cursor = bsct_align64(off + nbytes);
    return base + off;
}

int bsct_load(bsct_model_t *m, const char *path, char *err_buf, size_t err_cap) {
    memset(m, 0, sizeof(*m));
    m->fd = -1;

    int fd = open(path, O_RDONLY);
    if (fd < 0) {
        if (err_buf && err_cap) snprintf(err_buf, err_cap, "open failed: %s", strerror(errno));
        return -1;
    }
    struct stat st;
    if (fstat(fd, &st) != 0) {
        close(fd);
        set_err(err_buf, err_cap, "fstat failed");
        return -1;
    }
    if (st.st_size < (off_t)BSCT_HEADER_SIZE) {
        close(fd);
        set_err(err_buf, err_cap, "file smaller than BSCT header");
        return -1;
    }
    size_t fsz = (size_t)st.st_size;
    void *mapped = mmap(NULL, fsz, PROT_READ, MAP_PRIVATE, fd, 0);
    if (mapped == MAP_FAILED) {
        close(fd);
        if (err_buf && err_cap) snprintf(err_buf, err_cap, "mmap failed: %s", strerror(errno));
        return -1;
    }

    m->fd = fd;
    m->map_base = (const uint8_t *)mapped;
    m->map_size = fsz;

    memcpy(&m->header, m->map_base, sizeof(bsct_header_t));
    bsct_header_t *h = &m->header;

    if (memcmp(h->magic, BSCT_MAGIC, 4) != 0) {
        bsct_close(m);
        set_err(err_buf, err_cap, "bad BSCT magic");
        return -1;
    }
    if (h->version != BSCT_VERSION && h->version != BSCT_VERSION_V2 &&
        h->version != BSCT_VERSION_V3 && h->version != BSCT_VERSION_V4) {
        bsct_close(m);
        set_err(err_buf, err_cap, "unsupported BSCT version");
        return -1;
    }
    if (h->version == BSCT_VERSION) {
        h->arch_type = BSCT_ARCH_GEMMA3;
        h->kv_quant = BSCT_KV_FP16;
        h->tok_type = BSCT_TOK_GEMMA_SP;
        h->im_start_id = 0;
        h->im_end_id = 0;
        h->think_start_id = 0;
        h->think_end_id = 0;
        h->tc_start_id = 0;
        h->tc_end_id = 0;
        h->tr_start_id = 0;
        h->tr_end_id = 0;
        h->tensor_quant_flags = 0;
        h->q8_qkv_mask = 0;
        h->q8_o_mask = 0;
        h->q8_gate_up_mask = 0;
        h->q8_down_mask = 0;
    }
    if (h->version != BSCT_VERSION_V3 && h->version != BSCT_VERSION_V4) {
        h->q35_flags = 0;
        h->full_attn_interval = 0;
        h->full_attn_mask = 0;
        h->linear_num_k_heads = 0;
        h->linear_num_v_heads = 0;
        h->linear_key_head_dim = 0;
        h->linear_val_head_dim = 0;
        h->linear_conv_kernel = 0;
        h->rotary_dim = 0;
    }
    if ((h->tensor_quant_flags & ~BSCT_TQF_PER_TENSOR_Q8) != 0u) {
        bsct_close(m);
        set_err(err_buf, err_cap, "unsupported tensor_quant_flags");
        return -1;
    }
    if (h->arch_type != BSCT_ARCH_GEMMA3 && h->arch_type != BSCT_ARCH_QWEN3 && h->arch_type != BSCT_ARCH_QWEN3_5) {
        bsct_close(m);
        set_err(err_buf, err_cap, "unsupported BSCT arch_type");
        return -1;
    }
    if (h->arch_type == BSCT_ARCH_QWEN3_5) {
        uint32_t valid_q35 = BSCT_Q35_FLAG_DN_STATE_FP16 | BSCT_Q35_FLAG_HAS_MTP1 | BSCT_Q35_FLAG_MTP1_PRE_NORM;
        if ((h->q35_flags & ~valid_q35) != 0u) {
            bsct_close(m);
            set_err(err_buf, err_cap, "unsupported BSCT q35_flags");
            return -1;
        }
        if ((h->q35_flags & BSCT_Q35_FLAG_HAS_MTP1) != 0u && h->version != BSCT_VERSION_V4) {
            bsct_close(m);
            set_err(err_buf, err_cap, "BSCT_Q35_FLAG_HAS_MTP1 requires version 4");
            return -1;
        }
    } else if ((h->q35_flags & (BSCT_Q35_FLAG_HAS_MTP1 | BSCT_Q35_FLAG_MTP1_PRE_NORM)) != 0u) {
        bsct_close(m);
        set_err(err_buf, err_cap, "MTP-1 flags require BSCT_ARCH_QWEN3_5");
        return -1;
    }
    if (h->kv_quant != BSCT_KV_FP16 && h->kv_quant != BSCT_KV_Q8_0) {
        bsct_close(m);
        set_err(err_buf, err_cap, "unsupported BSCT kv_quant");
        return -1;
    }
    if (h->tok_type != BSCT_TOK_GEMMA_SP && h->tok_type != BSCT_TOK_GPT2_BPE) {
        bsct_close(m);
        set_err(err_buf, err_cap, "unsupported BSCT tok_type");
        return -1;
    }
    if (h->total_bytes != (uint64_t)fsz) {
        bsct_close(m);
        set_err(err_buf, err_cap, "BSCT total_bytes mismatch");
        return -1;
    }
    if (h->num_layers == 0 || h->num_layers > BSCT_MAX_LAYERS) {
        bsct_close(m);
        set_err(err_buf, err_cap, "invalid num_layers");
        return -1;
    }
    if (h->vocab_size == 0 || (h->vocab_size % 16u) != 0) {
        bsct_close(m);
        set_err(err_buf, err_cap, "vocab_size must be a positive multiple of 16");
        return -1;
    }
    if (h->num_heads == 0 || h->num_kv_heads == 0 || (h->num_heads % h->num_kv_heads) != 0) {
        bsct_close(m);
        set_err(err_buf, err_cap, "invalid head counts");
        return -1;
    }
    if (h->head_dim == 0 || (h->head_dim % 2u) != 0) {
        bsct_close(m);
        set_err(err_buf, err_cap, "head_dim must be positive even");
        return -1;
    }
    if (h->kv_quant == BSCT_KV_Q8_0 && (h->head_dim % 32u) != 0) {
        bsct_close(m);
        set_err(err_buf, err_cap, "head_dim must be a multiple of 32 for Q8_0 KV cache");
        return -1;
    }
    if (h->arch_type == BSCT_ARCH_GEMMA3) {
        if (h->sliding_window == 0 || h->sliding_window_pattern == 0 || h->max_seq_len < h->sliding_window) {
            bsct_close(m);
            set_err(err_buf, err_cap, "invalid sliding window or max_seq_len");
            return -1;
        }
    } else {
        if (h->max_seq_len == 0) {
            bsct_close(m);
            set_err(err_buf, err_cap, "invalid max_seq_len");
            return -1;
        }
    }
    if (h->body_quant != BSCT_QUANT_Q4_0_TILE && h->body_quant != BSCT_QUANT_I2_TILE) {
        bsct_close(m);
        set_err(err_buf, err_cap, "unsupported body_quant");
        return -1;
    }
    if (h->lm_head_quant != BSCT_QUANT_Q4_0_TILE && h->lm_head_quant != BSCT_QUANT_Q8_0_ROW) {
        bsct_close(m);
        set_err(err_buf, err_cap, "unsupported lm_head_quant");
        return -1;
    }
    if (h->act_quant_default > BSCT_ACT_Q5) {
        bsct_close(m);
        set_err(err_buf, err_cap, "unsupported act_quant_default");
        return -1;
    }
    if ((h->arch_type == BSCT_ARCH_QWEN3 || h->arch_type == BSCT_ARCH_QWEN3_5) &&
        (!isfinite(h->rope_local_theta) || h->rope_local_theta <= 0.0f)) {
        h->rope_local_theta = h->rope_global_theta;
    }
    if (!isfinite(h->rope_local_theta) || h->rope_local_theta <= 0.0f ||
        !isfinite(h->rope_global_theta) || h->rope_global_theta <= 0.0f ||
        !isfinite(h->rms_norm_eps) || h->rms_norm_eps <= 0.0f ||
        !isfinite(h->query_pre_attn_scalar) || h->query_pre_attn_scalar <= 0.0f) {
        bsct_close(m);
        set_err(err_buf, err_cap, "invalid float hyperparameters");
        return -1;
    }

    uint32_t q_dim = h->num_heads * h->head_dim;
    uint32_t kv_dim = h->num_kv_heads * h->head_dim;
    uint32_t qkv_dim = (h->arch_type == BSCT_ARCH_QWEN3_5)
        ? (2u * q_dim + 2u * kv_dim)
        : (q_dim + 2u * kv_dim);
    uint32_t gu_dim = 2u * h->intermediate_size;

    uint32_t lin_k_dim = 0, lin_v_dim = 0, conv_dim = 0;
    uint32_t has_full = 0, has_lin = 0;
    if (h->arch_type == BSCT_ARCH_QWEN3_5) {
        if (h->full_attn_mask == 0 && h->full_attn_interval > 0) {
            for (uint32_t l = 0; l < h->num_layers; l++) {
                if (((l + 1u) % h->full_attn_interval) == 0u) {
                    h->full_attn_mask |= (1ULL << l);
                }
            }
        }
        if (h->rotary_dim == 0) h->rotary_dim = h->head_dim;
        if (h->rotary_dim > h->head_dim || (h->rotary_dim % 2u) != 0) {
            bsct_close(m);
            set_err(err_buf, err_cap, "invalid Qwen3.5 rotary_dim");
            return -1;
        }
        for (uint32_t l = 0; l < h->num_layers; l++) {
            if (h->full_attn_mask & (1ULL << l)) has_full = 1;
            else has_lin = 1;
        }
        if (has_lin) {
            if (h->linear_num_k_heads == 0 || h->linear_num_v_heads == 0 ||
                (h->linear_num_v_heads % h->linear_num_k_heads) != 0 ||
                h->linear_key_head_dim == 0 || h->linear_val_head_dim == 0 ||
                (h->linear_key_head_dim % 4u) != 0 || (h->linear_val_head_dim % 4u) != 0 ||
                h->linear_key_head_dim > 256u || h->linear_val_head_dim > 256u ||
                h->linear_conv_kernel < 1u || h->linear_conv_kernel > 16u) {
                bsct_close(m);
                set_err(err_buf, err_cap, "invalid Qwen3.5 linear_attn hyperparameters");
                return -1;
            }
            lin_k_dim = h->linear_num_k_heads * h->linear_key_head_dim;
            lin_v_dim = h->linear_num_v_heads * h->linear_val_head_dim;
            conv_dim = 2u * lin_k_dim + lin_v_dim;
        }
        int need_full_dims = (has_full != 0u) || ((h->q35_flags & BSCT_Q35_FLAG_HAS_MTP1) != 0u);
        int need_mtp_fc_dims = ((h->q35_flags & BSCT_Q35_FLAG_HAS_MTP1) != 0u);
        if (!valid_matrix_dims(h->lm_head_quant, h->vocab_size, h->hidden_size) ||
            (need_full_dims && (!valid_matrix_dims(h->body_quant, qkv_dim, h->hidden_size) ||
                                !valid_matrix_dims(h->body_quant, h->hidden_size, q_dim))) ||
            (need_mtp_fc_dims && !valid_matrix_dims(h->body_quant, h->hidden_size, 2u * h->hidden_size)) ||
            (has_lin && (!valid_matrix_dims(h->body_quant, conv_dim, h->hidden_size) ||
                         !valid_matrix_dims(h->body_quant, lin_v_dim, h->hidden_size) ||
                         !valid_matrix_dims(h->body_quant, h->hidden_size, lin_v_dim))) ||
            !valid_matrix_dims(h->body_quant, gu_dim, h->hidden_size) ||
            !valid_matrix_dims(h->body_quant, h->hidden_size, h->intermediate_size)) {
            bsct_close(m);
            set_err(err_buf, err_cap, "Qwen3.5 matrix dimensions incompatible with quantization tile alignment");
            return -1;
        }
    } else {
        if (!valid_matrix_dims(h->lm_head_quant, h->vocab_size, h->hidden_size) ||
            !valid_matrix_dims(h->body_quant, qkv_dim, h->hidden_size) ||
            !valid_matrix_dims(h->body_quant, h->hidden_size, q_dim) ||
            !valid_matrix_dims(h->body_quant, gu_dim, h->hidden_size) ||
            !valid_matrix_dims(h->body_quant, h->hidden_size, h->intermediate_size)) {
            bsct_close(m);
            set_err(err_buf, err_cap, "matrix dimensions incompatible with quantization tile alignment");
            return -1;
        }
    }

    if ((h->vocab_table_offset & 63ULL) != 0 ||
        h->vocab_table_offset < BSCT_HEADER_SIZE ||
        h->vocab_table_offset > h->total_bytes ||
        h->vocab_table_bytes > h->total_bytes - h->vocab_table_offset ||
        h->vocab_table_bytes < 16ULL) {
        bsct_close(m);
        set_err(err_buf, err_cap, "invalid vocab table section bounds");
        return -1;
    }
    if ((h->weights_offset & 63ULL) != 0 ||
        h->weights_offset < bsct_align64(h->vocab_table_offset + h->vocab_table_bytes) ||
        h->weights_offset > h->total_bytes) {
        bsct_close(m);
        set_err(err_buf, err_cap, "invalid weights_offset");
        return -1;
    }

    m->vocab_table = m->map_base + h->vocab_table_offset;
    m->vocab_table_bytes = (size_t)h->vocab_table_bytes;

    uint64_t cursor = h->weights_offset;
    size_t embed_b = bsct_matrix_bytes(h->lm_head_quant, h->vocab_size, h->hidden_size);
    m->embed_tokens = take_tensor(m->map_base, h->total_bytes, &cursor, embed_b);
    if (!m->embed_tokens) {
        bsct_close(m);
        set_err(err_buf, err_cap, "truncated embed_tokens");
        return -1;
    }
    m->lm_head_bytes = embed_b;

    size_t qkv_b  = bsct_matrix_bytes(h->body_quant, qkv_dim, h->hidden_size);
    size_t o_b    = bsct_matrix_bytes(h->body_quant, h->hidden_size, q_dim);
    size_t gu_b   = bsct_matrix_bytes(h->body_quant, gu_dim, h->hidden_size);
    size_t down_b = bsct_matrix_bytes(h->body_quant, h->hidden_size, h->intermediate_size);

    int use_pt_q8 = (h->tensor_quant_flags & BSCT_TQF_PER_TENSOR_Q8) != 0u;
    if (use_pt_q8 && h->arch_type != BSCT_ARCH_QWEN3_5) {
        if ((h->q8_qkv_mask && !valid_matrix_dims(BSCT_QUANT_Q8_0_ROW, qkv_dim, h->hidden_size)) ||
            (h->q8_o_mask && !valid_matrix_dims(BSCT_QUANT_Q8_0_ROW, h->hidden_size, q_dim)) ||
            (h->q8_gate_up_mask && !valid_matrix_dims(BSCT_QUANT_Q8_0_ROW, gu_dim, h->hidden_size)) ||
            (h->q8_down_mask && !valid_matrix_dims(BSCT_QUANT_Q8_0_ROW, h->hidden_size, h->intermediate_size))) {
            bsct_close(m);
            set_err(err_buf, err_cap, "per-tensor Q8_0 dimensions incompatible with block alignment");
            return -1;
        }
    }

    if (h->arch_type == BSCT_ARCH_QWEN3_5) {
        size_t lin_qkv_b = has_lin ? bsct_matrix_bytes(h->body_quant, conv_dim, h->hidden_size) : 0;
        size_t lin_z_b   = has_lin ? bsct_matrix_bytes(h->body_quant, lin_v_dim, h->hidden_size) : 0;
        size_t lin_o_b   = has_lin ? bsct_matrix_bytes(h->body_quant, h->hidden_size, lin_v_dim) : 0;
        size_t lin_ab_b  = has_lin ? ((size_t)h->linear_num_v_heads * h->hidden_size * 2u) : 0;
        size_t conv_b    = has_lin ? ((size_t)conv_dim * h->linear_conv_kernel * 4u) : 0;
        size_t nv_f32_b  = (size_t)h->linear_num_v_heads * 4u;
        size_t dn_norm_b = (size_t)h->linear_val_head_dim * 4u;

        for (uint32_t l = 0; l < h->num_layers; l++) {
            bsct_layer_t *ly = &m->layers[l];
            uint64_t bit = 1ULL << l;
            int is_full = (h->full_attn_mask & bit) != 0ULL;
            ly->is_full_attn = (uint8_t)(is_full ? 1 : 0);
            uint32_t qq = (use_pt_q8 && (h->q8_qkv_mask & bit)) ? BSCT_QUANT_Q8_0_ROW : h->body_quant;
            uint32_t oq = (use_pt_q8 && (h->q8_o_mask & bit)) ? BSCT_QUANT_Q8_0_ROW : h->body_quant;
            uint32_t gq = (use_pt_q8 && (h->q8_gate_up_mask & bit)) ? BSCT_QUANT_Q8_0_ROW : h->body_quant;
            uint32_t dq = (use_pt_q8 && (h->q8_down_mask & bit)) ? BSCT_QUANT_Q8_0_ROW : h->body_quant;
            ly->qkv_quant = (uint8_t)qq;
            ly->o_quant = (uint8_t)oq;
            ly->z_quant = (uint8_t)h->body_quant;
            ly->gate_up_quant = (uint8_t)gq;
            ly->down_quant = (uint8_t)dq;

            ly->input_layernorm = (const float *)take_tensor(m->map_base, h->total_bytes, &cursor, (uint64_t)h->hidden_size * 4ULL);
            if (!ly->input_layernorm) {
                bsct_close(m);
                set_err(err_buf, err_cap, "truncated Qwen3.5 input_layernorm");
                return -1;
            }
            if (is_full) {
                if ((qq == BSCT_QUANT_Q8_0_ROW && !valid_matrix_dims(qq, qkv_dim, h->hidden_size)) ||
                    (oq == BSCT_QUANT_Q8_0_ROW && !valid_matrix_dims(oq, h->hidden_size, q_dim))) {
                    bsct_close(m);
                    set_err(err_buf, err_cap, "Qwen3.5 full_attn Q8_0 dims invalid");
                    return -1;
                }
                size_t l_qkv_b = (qq == h->body_quant) ? qkv_b : bsct_matrix_bytes(qq, qkv_dim, h->hidden_size);
                size_t l_o_b   = (oq == h->body_quant) ? o_b   : bsct_matrix_bytes(oq, h->hidden_size, q_dim);
                ly->q_norm   = (const float *)take_tensor(m->map_base, h->total_bytes, &cursor, (uint64_t)h->head_dim * 4ULL);
                ly->k_norm   = (const float *)take_tensor(m->map_base, h->total_bytes, &cursor, (uint64_t)h->head_dim * 4ULL);
                ly->qkv_proj = take_tensor(m->map_base, h->total_bytes, &cursor, l_qkv_b);
                ly->o_proj   = take_tensor(m->map_base, h->total_bytes, &cursor, l_o_b);
                if (!ly->q_norm || !ly->k_norm || !ly->qkv_proj || !ly->o_proj) {
                    bsct_close(m);
                    set_err(err_buf, err_cap, "truncated Qwen3.5 full_attn tensors");
                    return -1;
                }
                m->body_bytes += l_qkv_b + l_o_b;
            } else {
                if ((qq == BSCT_QUANT_Q8_0_ROW && !valid_matrix_dims(qq, conv_dim, h->hidden_size)) ||
                    (oq == BSCT_QUANT_Q8_0_ROW && !valid_matrix_dims(oq, h->hidden_size, lin_v_dim))) {
                    bsct_close(m);
                    set_err(err_buf, err_cap, "Qwen3.5 linear_attn Q8_0 dims invalid");
                    return -1;
                }
                size_t l_qkv_b = (qq == h->body_quant) ? lin_qkv_b : bsct_matrix_bytes(qq, conv_dim, h->hidden_size);
                size_t l_o_b   = (oq == h->body_quant) ? lin_o_b   : bsct_matrix_bytes(oq, h->hidden_size, lin_v_dim);
                ly->qkv_proj  = take_tensor(m->map_base, h->total_bytes, &cursor, l_qkv_b);
                ly->in_proj_z = take_tensor(m->map_base, h->total_bytes, &cursor, lin_z_b);
                ly->in_proj_a = (const uint16_t *)take_tensor(m->map_base, h->total_bytes, &cursor, lin_ab_b);
                ly->in_proj_b = (const uint16_t *)take_tensor(m->map_base, h->total_bytes, &cursor, lin_ab_b);
                ly->conv1d    = (const float *)take_tensor(m->map_base, h->total_bytes, &cursor, conv_b);
                ly->dt_bias   = (const float *)take_tensor(m->map_base, h->total_bytes, &cursor, nv_f32_b);
                ly->A_log     = (const float *)take_tensor(m->map_base, h->total_bytes, &cursor, nv_f32_b);
                ly->dn_norm   = (const float *)take_tensor(m->map_base, h->total_bytes, &cursor, dn_norm_b);
                ly->o_proj    = take_tensor(m->map_base, h->total_bytes, &cursor, l_o_b);
                if (!ly->qkv_proj || !ly->in_proj_z || !ly->in_proj_a || !ly->in_proj_b ||
                    !ly->conv1d || !ly->dt_bias || !ly->A_log || !ly->dn_norm || !ly->o_proj) {
                    bsct_close(m);
                    set_err(err_buf, err_cap, "truncated Qwen3.5 linear_attn tensors");
                    return -1;
                }
                m->body_bytes += l_qkv_b + lin_z_b + 2u * lin_ab_b + conv_b + l_o_b;
            }
            if ((gq == BSCT_QUANT_Q8_0_ROW && !valid_matrix_dims(gq, gu_dim, h->hidden_size)) ||
                (dq == BSCT_QUANT_Q8_0_ROW && !valid_matrix_dims(dq, h->hidden_size, h->intermediate_size))) {
                bsct_close(m);
                set_err(err_buf, err_cap, "Qwen3.5 MLP Q8_0 dims invalid");
                return -1;
            }
            size_t l_gu_b   = (gq == h->body_quant) ? gu_b   : bsct_matrix_bytes(gq, gu_dim, h->hidden_size);
            size_t l_down_b = (dq == h->body_quant) ? down_b : bsct_matrix_bytes(dq, h->hidden_size, h->intermediate_size);
            ly->post_attention_layernorm = (const float *)take_tensor(m->map_base, h->total_bytes, &cursor, (uint64_t)h->hidden_size * 4ULL);
            ly->gate_up_proj = take_tensor(m->map_base, h->total_bytes, &cursor, l_gu_b);
            ly->down_proj    = take_tensor(m->map_base, h->total_bytes, &cursor, l_down_b);
            if (!ly->post_attention_layernorm || !ly->gate_up_proj || !ly->down_proj) {
                bsct_close(m);
                set_err(err_buf, err_cap, "truncated Qwen3.5 MLP tensors");
                return -1;
            }
            m->body_bytes += l_gu_b + l_down_b;
        }
        m->final_norm = (const float *)take_tensor(m->map_base, h->total_bytes, &cursor, (uint64_t)h->hidden_size * 4ULL);
        if (!m->final_norm) {
            bsct_close(m);
            set_err(err_buf, err_cap, "truncated Qwen3.5 final_norm");
            return -1;
        }
        if ((h->q35_flags & BSCT_Q35_FLAG_HAS_MTP1) != 0u) {
            uint64_t mtp_start = cursor;
            size_t fc_b = bsct_matrix_bytes(h->body_quant, h->hidden_size, 2u * h->hidden_size);
            m->mtp_pre_fc_norm_emb = (const float *)take_tensor(m->map_base, h->total_bytes, &cursor, (uint64_t)h->hidden_size * 4ULL);
            m->mtp_pre_fc_norm_hid = (const float *)take_tensor(m->map_base, h->total_bytes, &cursor, (uint64_t)h->hidden_size * 4ULL);
            m->mtp_fc              = take_tensor(m->map_base, h->total_bytes, &cursor, fc_b);

            bsct_layer_t *ml = &m->mtp_layer;
            memset(ml, 0, sizeof(*ml));
            ml->is_full_attn  = 1;
            ml->qkv_quant     = (uint8_t)h->body_quant;
            ml->o_quant       = (uint8_t)h->body_quant;
            ml->gate_up_quant = (uint8_t)h->body_quant;
            ml->down_quant    = (uint8_t)h->body_quant;
            ml->input_layernorm          = (const float *)take_tensor(m->map_base, h->total_bytes, &cursor, (uint64_t)h->hidden_size * 4ULL);
            ml->q_norm                   = (const float *)take_tensor(m->map_base, h->total_bytes, &cursor, (uint64_t)h->head_dim * 4ULL);
            ml->k_norm                   = (const float *)take_tensor(m->map_base, h->total_bytes, &cursor, (uint64_t)h->head_dim * 4ULL);
            ml->qkv_proj                 = take_tensor(m->map_base, h->total_bytes, &cursor, qkv_b);
            ml->o_proj                   = take_tensor(m->map_base, h->total_bytes, &cursor, o_b);
            ml->post_attention_layernorm = (const float *)take_tensor(m->map_base, h->total_bytes, &cursor, (uint64_t)h->hidden_size * 4ULL);
            ml->gate_up_proj             = take_tensor(m->map_base, h->total_bytes, &cursor, gu_b);
            ml->down_proj                = take_tensor(m->map_base, h->total_bytes, &cursor, down_b);
            m->mtp_norm                  = (const float *)take_tensor(m->map_base, h->total_bytes, &cursor, (uint64_t)h->hidden_size * 4ULL);

            if (!m->mtp_pre_fc_norm_emb || !m->mtp_pre_fc_norm_hid || !m->mtp_fc ||
                !ml->input_layernorm || !ml->q_norm || !ml->k_norm ||
                !ml->qkv_proj || !ml->o_proj || !ml->post_attention_layernorm ||
                !ml->gate_up_proj || !ml->down_proj || !m->mtp_norm) {
                bsct_close(m);
                set_err(err_buf, err_cap, "truncated BSCT v4 MTP-1 tensors");
                return -1;
            }
            m->has_mtp1 = 1u;
            m->mtp1_pre_norm = ((h->q35_flags & BSCT_Q35_FLAG_MTP1_PRE_NORM) != 0u) ? 1u : 0u;
            m->mtp_bytes = (size_t)(cursor - mtp_start);
        }
        if (h->version == BSCT_VERSION_V4 && cursor != h->total_bytes) {
            bsct_close(m);
            set_err(err_buf, err_cap, "BSCT v4 unconsumed trailing bytes");
            return -1;
        }
    } else if (h->arch_type == BSCT_ARCH_QWEN3) {
        for (uint32_t l = 0; l < h->num_layers; l++) {
            bsct_layer_t *ly = &m->layers[l];
            uint64_t bit = 1ULL << l;
            uint32_t qq = (use_pt_q8 && (h->q8_qkv_mask & bit)) ? BSCT_QUANT_Q8_0_ROW : h->body_quant;
            uint32_t oq = (use_pt_q8 && (h->q8_o_mask & bit)) ? BSCT_QUANT_Q8_0_ROW : h->body_quant;
            uint32_t gq = (use_pt_q8 && (h->q8_gate_up_mask & bit)) ? BSCT_QUANT_Q8_0_ROW : h->body_quant;
            uint32_t dq = (use_pt_q8 && (h->q8_down_mask & bit)) ? BSCT_QUANT_Q8_0_ROW : h->body_quant;
            size_t l_qkv_b  = (qq == h->body_quant) ? qkv_b  : bsct_matrix_bytes(qq, qkv_dim, h->hidden_size);
            size_t l_o_b    = (oq == h->body_quant) ? o_b    : bsct_matrix_bytes(oq, h->hidden_size, q_dim);
            size_t l_gu_b   = (gq == h->body_quant) ? gu_b   : bsct_matrix_bytes(gq, gu_dim, h->hidden_size);
            size_t l_down_b = (dq == h->body_quant) ? down_b : bsct_matrix_bytes(dq, h->hidden_size, h->intermediate_size);
            ly->qkv_quant = (uint8_t)qq;
            ly->o_quant = (uint8_t)oq;
            ly->gate_up_quant = (uint8_t)gq;
            ly->down_quant = (uint8_t)dq;
            ly->input_layernorm            = (const float *)take_tensor(m->map_base, h->total_bytes, &cursor, (uint64_t)h->hidden_size * 4ULL);
            ly->q_norm                     = (const float *)take_tensor(m->map_base, h->total_bytes, &cursor, (uint64_t)h->head_dim * 4ULL);
            ly->k_norm                     = (const float *)take_tensor(m->map_base, h->total_bytes, &cursor, (uint64_t)h->head_dim * 4ULL);
            ly->qkv_proj                   = take_tensor(m->map_base, h->total_bytes, &cursor, l_qkv_b);
            ly->o_proj                     = take_tensor(m->map_base, h->total_bytes, &cursor, l_o_b);
            ly->post_attention_layernorm   = (const float *)take_tensor(m->map_base, h->total_bytes, &cursor, (uint64_t)h->hidden_size * 4ULL);
            ly->pre_feedforward_layernorm  = NULL;
            ly->post_feedforward_layernorm = NULL;
            ly->gate_up_proj               = take_tensor(m->map_base, h->total_bytes, &cursor, l_gu_b);
            ly->down_proj                  = take_tensor(m->map_base, h->total_bytes, &cursor, l_down_b);
            if (!ly->input_layernorm || !ly->q_norm || !ly->k_norm ||
                !ly->qkv_proj || !ly->o_proj || !ly->post_attention_layernorm ||
                !ly->gate_up_proj || !ly->down_proj) {
                bsct_close(m);
                set_err(err_buf, err_cap, "truncated Qwen3 layer tensors");
                return -1;
            }
            m->body_bytes += l_qkv_b + l_o_b + l_gu_b + l_down_b;
        }
        m->final_norm = (const float *)take_tensor(m->map_base, h->total_bytes, &cursor, (uint64_t)h->hidden_size * 4ULL);
        if (!m->final_norm) {
            bsct_close(m);
            set_err(err_buf, err_cap, "truncated Qwen3 final_norm");
            return -1;
        }
    } else {
        m->final_norm = (const float *)take_tensor(m->map_base, h->total_bytes, &cursor, (uint64_t)h->hidden_size * 4ULL);
        if (!m->final_norm) {
            bsct_close(m);
            set_err(err_buf, err_cap, "truncated final_norm");
            return -1;
        }
        for (uint32_t l = 0; l < h->num_layers; l++) {
            bsct_layer_t *ly = &m->layers[l];
            uint64_t bit = 1ULL << l;
            uint32_t qq = (use_pt_q8 && (h->q8_qkv_mask & bit)) ? BSCT_QUANT_Q8_0_ROW : h->body_quant;
            uint32_t oq = (use_pt_q8 && (h->q8_o_mask & bit)) ? BSCT_QUANT_Q8_0_ROW : h->body_quant;
            uint32_t gq = (use_pt_q8 && (h->q8_gate_up_mask & bit)) ? BSCT_QUANT_Q8_0_ROW : h->body_quant;
            uint32_t dq = (use_pt_q8 && (h->q8_down_mask & bit)) ? BSCT_QUANT_Q8_0_ROW : h->body_quant;
            size_t l_qkv_b  = (qq == h->body_quant) ? qkv_b  : bsct_matrix_bytes(qq, qkv_dim, h->hidden_size);
            size_t l_o_b    = (oq == h->body_quant) ? o_b    : bsct_matrix_bytes(oq, h->hidden_size, q_dim);
            size_t l_gu_b   = (gq == h->body_quant) ? gu_b   : bsct_matrix_bytes(gq, gu_dim, h->hidden_size);
            size_t l_down_b = (dq == h->body_quant) ? down_b : bsct_matrix_bytes(dq, h->hidden_size, h->intermediate_size);
            ly->qkv_quant = (uint8_t)qq;
            ly->o_quant = (uint8_t)oq;
            ly->gate_up_quant = (uint8_t)gq;
            ly->down_quant = (uint8_t)dq;
            ly->input_layernorm           = (const float *)take_tensor(m->map_base, h->total_bytes, &cursor, (uint64_t)h->hidden_size * 4ULL);
            ly->q_norm                    = (const float *)take_tensor(m->map_base, h->total_bytes, &cursor, (uint64_t)h->head_dim * 4ULL);
            ly->k_norm                    = (const float *)take_tensor(m->map_base, h->total_bytes, &cursor, (uint64_t)h->head_dim * 4ULL);
            ly->post_attention_layernorm  = (const float *)take_tensor(m->map_base, h->total_bytes, &cursor, (uint64_t)h->hidden_size * 4ULL);
            ly->pre_feedforward_layernorm = (const float *)take_tensor(m->map_base, h->total_bytes, &cursor, (uint64_t)h->hidden_size * 4ULL);
            ly->post_feedforward_layernorm= (const float *)take_tensor(m->map_base, h->total_bytes, &cursor, (uint64_t)h->hidden_size * 4ULL);
            ly->qkv_proj                  = take_tensor(m->map_base, h->total_bytes, &cursor, l_qkv_b);
            ly->o_proj                    = take_tensor(m->map_base, h->total_bytes, &cursor, l_o_b);
            ly->gate_up_proj              = take_tensor(m->map_base, h->total_bytes, &cursor, l_gu_b);
            ly->down_proj                 = take_tensor(m->map_base, h->total_bytes, &cursor, l_down_b);
            if (!ly->input_layernorm || !ly->q_norm || !ly->k_norm ||
                !ly->post_attention_layernorm || !ly->pre_feedforward_layernorm ||
                !ly->post_feedforward_layernorm || !ly->qkv_proj || !ly->o_proj ||
                !ly->gate_up_proj || !ly->down_proj) {
                bsct_close(m);
                set_err(err_buf, err_cap, "truncated layer tensors");
                return -1;
            }
            m->body_bytes += l_qkv_b + l_o_b + l_gu_b + l_down_b;
        }
    }

    return 0;
}

void bsct_close(bsct_model_t *m) {
    if (!m) return;
    if (m->map_base && m->map_size > 0) {
        munmap((void *)m->map_base, m->map_size);
    }
    if (m->fd >= 0) {
        close(m->fd);
    }
    memset(m, 0, sizeof(*m));
    m->fd = -1;
}

void bsct_dequant_q4_tile_row(const uint8_t *w, uint32_t row, uint32_t K, float *out) {
    uint32_t nb = K / 32u;
    uint32_t rt = row / 16u;
    uint32_t r_in = row & 15u;
    uint32_t j = r_in & 7u;
    int is_hi = (r_in >= 8u);
    const uint8_t *row_tiles = w + (size_t)rt * nb * BSCT_Q4_TILE_BYTES;

    for (uint32_t b = 0; b < nb; b++) {
        const uint8_t *tp = row_tiles + (size_t)b * BSCT_Q4_TILE_BYTES;
        uint16_t dh;
        memcpy(&dh, tp + r_in * 2u, 2);
        float d = bsct_f16_to_f32(dh);
        const uint8_t *bp = tp + 32u;
        float *dst = out + b * 32u;
        for (uint32_t g = 0; g < 8u; g++) {
            uint8_t q[4] = {0, 0, 0, 0};
            for (uint32_t p = 0; p < 4u; p++) {
                uint8_t byte = bp[g * 32u + p * 8u + j];
                uint8_t nib = is_hi ? (uint8_t)(byte >> 4) : (uint8_t)(byte & 0x0Fu);
                q[0] |= (uint8_t)(((nib >> 0) & 1u) << p);
                q[1] |= (uint8_t)(((nib >> 1) & 1u) << p);
                q[2] |= (uint8_t)(((nib >> 2) & 1u) << p);
                q[3] |= (uint8_t)(((nib >> 3) & 1u) << p);
            }
            dst[g * 4u + 0u] = d * (float)((int)q[0] - 8);
            dst[g * 4u + 1u] = d * (float)((int)q[1] - 8);
            dst[g * 4u + 2u] = d * (float)((int)q[2] - 8);
            dst[g * 4u + 3u] = d * (float)((int)q[3] - 8);
        }
    }
}

void bsct_dequant_i2_tile_row(const uint8_t *w, uint32_t row, uint32_t K, float *out) {
    uint32_t nb128 = K / 128u;
    uint32_t rt = row / 16u;
    uint32_t r_in = row & 15u;
    uint32_t j = r_in & 7u;
    int is_hi = (r_in >= 8u);
    const uint8_t *row_tiles = w + (size_t)rt * nb128 * BSCT_I2_TILE_BYTES;

    for (uint32_t b = 0; b < nb128; b++) {
        const uint8_t *tp = row_tiles + (size_t)b * BSCT_I2_TILE_BYTES;
        uint16_t dh;
        memcpy(&dh, tp + r_in * 2u, 2);
        float d = bsct_f16_to_f32(dh);
        const uint8_t *bp = tp + 32u;
        for (uint32_t sb = 0; sb < 4u; sb++) {
            for (uint32_t g = 0; g < 8u; g++) {
                const uint8_t *grp = bp + ((sb * 8u + g) * 16u);
                uint8_t pb = grp[j];
                uint8_t nb = grp[8u + j];
                uint8_t pn = is_hi ? (uint8_t)(pb >> 4) : (uint8_t)(pb & 0x0Fu);
                uint8_t nn = is_hi ? (uint8_t)(nb >> 4) : (uint8_t)(nb & 0x0Fu);
                float *dst = out + b * 128u + sb * 32u + g * 4u;
                for (uint32_t c = 0; c < 4u; c++) {
                    int t = (int)((pn >> c) & 1u) - (int)((nn >> c) & 1u);
                    dst[c] = d * (float)t;
                }
            }
        }
    }
}

void bsct_dequant_q8_row(const uint8_t *w, uint32_t row, uint32_t K, float *out) {
    uint32_t nb = K / 32u;
    const uint8_t *rp = w + (size_t)row * nb * BSCT_Q8_BLOCK_BYTES;
    for (uint32_t b = 0; b < nb; b++) {
        const uint8_t *bp = rp + (size_t)b * BSCT_Q8_BLOCK_BYTES;
        uint16_t dh;
        memcpy(&dh, bp, 2);
        float d = bsct_f16_to_f32(dh);
        const int8_t *qs = (const int8_t *)(bp + 2);
        float *dst = out + b * 32u;
        for (uint32_t j = 0; j < 32u; j++) {
            dst[j] = d * (float)qs[j];
        }
    }
}

void bsct_dequant_embed_row(const bsct_model_t *m, uint32_t tok, float *out) {
    uint32_t row = (tok < m->header.vocab_size) ? tok : m->header.bos_id;
    if (m->header.lm_head_quant == BSCT_QUANT_Q4_0_TILE) {
        bsct_dequant_q4_tile_row(m->embed_tokens, row, m->header.hidden_size, out);
    } else {
        bsct_dequant_q8_row(m->embed_tokens, row, m->header.hidden_size, out);
    }
}
