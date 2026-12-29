#include "tokenizer.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define TOK_NORM_CAP 16384u
#define TOK_NODE_CAP 8192u
#define TOK_HEAP_CAP 16384u

static inline uint32_t read_u32_le(const uint8_t *p) {
    uint32_t v;
    memcpy(&v, p, 4);
    return v;
}

static inline uint16_t read_u16_le(const uint8_t *p) {
    uint16_t v;
    memcpy(&v, p, 2);
    return v;
}

static inline uint64_t fnv1a_bytes(const uint8_t *p, size_t len) {
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < len; i++) {
        h ^= (uint64_t)p[i];
        h *= 1099511628211ULL;
    }
    return h ? h : 1ULL;
}

static inline uint64_t mix64(uint64_t x) {
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebULL;
    x ^= x >> 31;
    return x;
}

static uint32_t next_pow2(uint32_t v) {
    uint32_t p = 16u;
    while (p < v && p < (1u << 30)) p <<= 1;
    return p;
}

static void set_tok_err(char *buf, size_t cap, const char *msg) {
    if (buf && cap > 0) snprintf(buf, cap, "%s", msg);
}

static void piece_map_insert(tokenizer_t *t, uint32_t id) {
    const tok_piece_t *pc = &t->pieces[id];
    uint64_t h = fnv1a_bytes(pc->bytes, pc->len);
    uint32_t idx = (uint32_t)h & t->piece_map_mask;
    for (;;) {
        tok_str_entry_t *e = &t->piece_map[idx];
        if (e->id == UINT32_MAX) {
            e->hash = h;
            e->id = id;
            return;
        }
        if (e->hash == h &&
            t->pieces[e->id].len == pc->len &&
            memcmp(t->pieces[e->id].bytes, pc->bytes, pc->len) == 0) {
            /* Keep lowest non-atomic ID if duplicated */
            return;
        }
        idx = (idx + 1u) & t->piece_map_mask;
    }
}

int tok_find_piece(const tokenizer_t *t, const uint8_t *bytes, size_t len, uint32_t *out_id) {
    if (!t->piece_map || len > 65535u) return 0;
    uint64_t h = fnv1a_bytes(bytes, len);
    uint32_t idx = (uint32_t)h & t->piece_map_mask;
    for (;;) {
        const tok_str_entry_t *e = &t->piece_map[idx];
        if (e->id == UINT32_MAX) return 0;
        if (e->hash == h &&
            t->pieces[e->id].len == len &&
            memcmp(t->pieces[e->id].bytes, bytes, len) == 0) {
            if (out_id) *out_id = e->id;
            return 1;
        }
        idx = (idx + 1u) & t->piece_map_mask;
    }
}

static void merge_map_insert(tokenizer_t *t, uint32_t l, uint32_t r, uint32_t rank, uint32_t merged) {
    uint64_t key = ((uint64_t)l << 32) | (uint64_t)r;
    uint32_t idx = (uint32_t)mix64(key) & t->merge_map_mask;
    for (;;) {
        tok_merge_entry_t *e = &t->merge_map[idx];
        if (e->key == UINT64_MAX) {
            e->key = key;
            e->rank = rank;
            e->merged_id = merged;
            return;
        }
        if (e->key == key) {
            /* Earliest (lowest) rank wins */
            return;
        }
        idx = (idx + 1u) & t->merge_map_mask;
    }
}

static int merge_map_find(const tokenizer_t *t, uint32_t l, uint32_t r, uint32_t *rank, uint32_t *merged) {
    if (!t->merge_map) return 0;
    uint64_t key = ((uint64_t)l << 32) | (uint64_t)r;
    uint32_t idx = (uint32_t)mix64(key) & t->merge_map_mask;
    for (;;) {
        const tok_merge_entry_t *e = &t->merge_map[idx];
        if (e->key == UINT64_MAX) return 0;
        if (e->key == key) {
            *rank = e->rank;
            *merged = e->merged_id;
            return 1;
        }
        idx = (idx + 1u) & t->merge_map_mask;
    }
}

static void sort_atomic_desc(tokenizer_t *t) {
    /* Simple insertion sort: num_atomic is tiny (~13 tokens). */
    for (uint32_t i = 1; i < t->num_atomic; i++) {
        uint32_t key = t->atomic_ids[i];
        uint16_t klen = t->pieces[key].len;
        int j = (int)i - 1;
        while (j >= 0 && t->pieces[t->atomic_ids[j]].len < klen) {
            t->atomic_ids[j + 1] = t->atomic_ids[j];
            j--;
        }
        t->atomic_ids[j + 1] = key;
    }
}

int tok_init(tokenizer_t *t, const bsct_model_t *m, char *err_buf, size_t err_cap) {
    memset(t, 0, sizeof(*t));
    if (!m->vocab_table || m->vocab_table_bytes < 16) {
        set_tok_err(err_buf, err_cap, "missing vocab table");
        return -1;
    }
    const uint8_t *p = m->vocab_table;
    const uint8_t *end = p + m->vocab_table_bytes;

    t->num_tokens = read_u32_le(p + 0);
    t->num_merges = read_u32_le(p + 4);
    t->byte_fallback_start = read_u32_le(p + 8);
    t->flags = read_u32_le(p + 12);
    p += 16;

    if (t->num_tokens != m->header.vocab_size) {
        set_tok_err(err_buf, err_cap, "vocab num_tokens != header.vocab_size");
        return -1;
    }
    if (t->byte_fallback_start + 256u > t->num_tokens) {
        set_tok_err(err_buf, err_cap, "byte_fallback_start out of vocab bounds");
        return -1;
    }

    t->pieces = (tok_piece_t *)calloc(t->num_tokens, sizeof(tok_piece_t));
    if (!t->pieces) {
        set_tok_err(err_buf, err_cap, "oom allocating pieces");
        return -1;
    }

    uint32_t atomic_count = 0;
    for (uint32_t i = 0; i < t->num_tokens; i++) {
        if ((size_t)(end - p) < 3) {
            tok_free(t);
            set_tok_err(err_buf, err_cap, "truncated token record");
            return -1;
        }
        uint16_t len = read_u16_le(p);
        uint8_t flags = p[2];
        p += 3;
        if ((size_t)(end - p) < len) {
            tok_free(t);
            set_tok_err(err_buf, err_cap, "truncated token bytes");
            return -1;
        }
        t->pieces[i].bytes = p;
        t->pieces[i].len = len;
        t->pieces[i].flags = flags;
        if ((flags & 1u) && len > 0) {
            atomic_count++;
        }
        p += len;
    }

    uint32_t pmap_cap = next_pow2(t->num_tokens * 2u + 16u);
    t->piece_map = (tok_str_entry_t *)malloc((size_t)pmap_cap * sizeof(tok_str_entry_t));
    if (!t->piece_map) {
        tok_free(t);
        set_tok_err(err_buf, err_cap, "oom allocating piece_map");
        return -1;
    }
    for (uint32_t i = 0; i < pmap_cap; i++) t->piece_map[i].id = UINT32_MAX;
    t->piece_map_mask = pmap_cap - 1u;

    if (atomic_count > 0) {
        t->atomic_ids = (uint32_t *)malloc((size_t)atomic_count * sizeof(uint32_t));
        if (!t->atomic_ids) {
            tok_free(t);
            set_tok_err(err_buf, err_cap, "oom allocating atomic_ids");
            return -1;
        }
    }

    for (uint32_t i = 0; i < t->num_tokens; i++) {
        if ((t->pieces[i].flags & 1u) && t->pieces[i].len > 0) {
            t->atomic_ids[t->num_atomic++] = i;
            uint8_t fb = t->pieces[i].bytes[0];
            t->atomic_first_byte[fb >> 3] |= (uint8_t)(1u << (fb & 7u));
        } else if (t->pieces[i].len > 0) {
            /* Exclude raw <0xXX> fallback tokens from normal piece lookup so
             * literal text "<0x41>" encodes normally instead of single byte! */
            if (!(i >= t->byte_fallback_start && i < t->byte_fallback_start + 256u)) {
                piece_map_insert(t, i);
            }
        }
    }
    sort_atomic_desc(t);

    if ((size_t)(end - p) < (size_t)t->num_merges * 12u) {
        tok_free(t);
        set_tok_err(err_buf, err_cap, "truncated merge table");
        return -1;
    }
    uint32_t mmap_cap = next_pow2(t->num_merges * 2u + 16u);
    t->merge_map = (tok_merge_entry_t *)malloc((size_t)mmap_cap * sizeof(tok_merge_entry_t));
    if (!t->merge_map) {
        tok_free(t);
        set_tok_err(err_buf, err_cap, "oom allocating merge_map");
        return -1;
    }
    for (uint32_t i = 0; i < mmap_cap; i++) t->merge_map[i].key = UINT64_MAX;
    t->merge_map_mask = mmap_cap - 1u;

    for (uint32_t r = 0; r < t->num_merges; r++) {
        uint32_t left = read_u32_le(p + 0);
        uint32_t right = read_u32_le(p + 4);
        uint32_t merged = read_u32_le(p + 8);
        p += 12;
        if (left >= t->num_tokens || right >= t->num_tokens || merged >= t->num_tokens) {
            tok_free(t);
            set_tok_err(err_buf, err_cap, "merge table ID out of bounds");
            return -1;
        }
        merge_map_insert(t, left, right, r, merged);
    }

    /* Pre-allocate encode scratch once so tok_encode() performs ZERO allocations. */
    t->scratch.norm_cap = TOK_NORM_CAP;
    t->scratch.node_cap = TOK_NODE_CAP;
    t->scratch.heap_cap = TOK_HEAP_CAP;
    t->scratch.norm_buf = (uint8_t *)malloc(TOK_NORM_CAP);
    t->scratch.ids      = (uint32_t *)malloc(TOK_NODE_CAP * sizeof(uint32_t));
    t->scratch.prev     = (int32_t *)malloc(TOK_NODE_CAP * sizeof(int32_t));
    t->scratch.next     = (int32_t *)malloc(TOK_NODE_CAP * sizeof(int32_t));
    t->scratch.ver      = (uint32_t *)malloc(TOK_NODE_CAP * sizeof(uint32_t));
    t->scratch.alive    = (uint8_t *)malloc(TOK_NODE_CAP);
    t->scratch.heap     = (tok_heap_item_t *)malloc(TOK_HEAP_CAP * sizeof(tok_heap_item_t));
    if (!t->scratch.norm_buf || !t->scratch.ids || !t->scratch.prev ||
        !t->scratch.next || !t->scratch.ver || !t->scratch.alive || !t->scratch.heap) {
        tok_free(t);
        set_tok_err(err_buf, err_cap, "oom allocating tokenizer scratch");
        return -1;
    }
    return 0;
}

void tok_free(tokenizer_t *t) {
    if (!t) return;
    free(t->pieces);
    free(t->piece_map);
    free(t->merge_map);
    free(t->atomic_ids);
    free(t->scratch.norm_buf);
    free(t->scratch.ids);
    free(t->scratch.prev);
    free(t->scratch.next);
    free(t->scratch.ver);
    free(t->scratch.alive);
    free(t->scratch.heap);
    memset(t, 0, sizeof(*t));
}

static inline int heap_less(const tok_heap_item_t *a, const tok_heap_item_t *b) {
    if (a->rank != b->rank) return a->rank < b->rank;
    return a->left < b->left;
}

static inline void heap_push(tok_heap_item_t *heap, size_t *sz, size_t cap, tok_heap_item_t item) {
    if (*sz >= cap) return;
    size_t i = (*sz)++;
    while (i > 0) {
        size_t p = (i - 1u) >> 1;
        if (!heap_less(&item, &heap[p])) break;
        heap[i] = heap[p];
        i = p;
    }
    heap[i] = item;
}

static inline tok_heap_item_t heap_pop(tok_heap_item_t *heap, size_t *sz) {
    tok_heap_item_t top = heap[0];
    tok_heap_item_t last = heap[--(*sz)];
    size_t i = 0;
    for (;;) {
        size_t l = i * 2u + 1u;
        size_t r = l + 1u;
        if (l >= *sz) break;
        size_t best = l;
        if (r < *sz && heap_less(&heap[r], &heap[l])) best = r;
        if (!heap_less(&heap[best], &last)) break;
        heap[i] = heap[best];
        i = best;
    }
    if (*sz > 0) heap[i] = last;
    return top;
}

static size_t utf8_char_len(const uint8_t *s, size_t avail) {
    uint8_t c = s[0];
    if (c < 0x80u) return 1;
    if ((c & 0xE0u) == 0xC0u && avail >= 2 && (s[1] & 0xC0u) == 0x80u) return 2;
    if ((c & 0xF0u) == 0xE0u && avail >= 3 && (s[1] & 0xC0u) == 0x80u && (s[2] & 0xC0u) == 0x80u) return 3;
    if ((c & 0xF8u) == 0xF0u && avail >= 4 && (s[1] & 0xC0u) == 0x80u && (s[2] & 0xC0u) == 0x80u && (s[3] & 0xC0u) == 0x80u) return 4;
    return 1; /* malformed byte handled via byte fallback */
}

static int encode_segment(tokenizer_t *t, const uint8_t *seg, size_t seg_len, uint32_t *out_ids, int out_cap, int out_pos) {
    if (seg_len == 0) return out_pos;
    tok_scratch_t *sc = &t->scratch;

    /* 1. Replace ASCII ' ' (0x20) with SentencePiece '▁' (E2 96 81). */
    size_t nlen = 0;
    for (size_t i = 0; i < seg_len; i++) {
        if (seg[i] == 0x20u) {
            if (nlen + 3u > sc->norm_cap) return -1;
            sc->norm_buf[nlen++] = 0xE2u;
            sc->norm_buf[nlen++] = 0x96u;
            sc->norm_buf[nlen++] = 0x81u;
        } else {
            if (nlen + 1u > sc->norm_cap) return -1;
            sc->norm_buf[nlen++] = seg[i];
        }
    }

    /* 2. Map UTF-8 codepoints to initial vocab IDs (or byte fallback). */
    size_t n = 0;
    size_t i = 0;
    while (i < nlen) {
        size_t cl = utf8_char_len(sc->norm_buf + i, nlen - i);
        uint32_t id = 0;
        if (tok_find_piece(t, sc->norm_buf + i, cl, &id)) {
            if (n >= sc->node_cap) return -1;
            sc->ids[n++] = id;
        } else {
            for (size_t b = 0; b < cl; b++) {
                if (n >= sc->node_cap) return -1;
                sc->ids[n++] = t->byte_fallback_start + (uint32_t)sc->norm_buf[i + b];
            }
        }
        i += cl;
    }
    if (n == 0) return out_pos;

    /* 3. Init doubly-linked list + min-heap for O(n log n) greedy lowest-rank BPE. */
    for (size_t k = 0; k < n; k++) {
        sc->prev[k] = (k == 0) ? -1 : (int32_t)(k - 1u);
        sc->next[k] = (k + 1u == n) ? -1 : (int32_t)(k + 1u);
        sc->ver[k] = 0;
        sc->alive[k] = 1;
    }

    size_t hsz = 0;
    for (size_t k = 0; k + 1u < n; k++) {
        uint32_t rank = 0, merged = 0;
        if (merge_map_find(t, sc->ids[k], sc->ids[k + 1u], &rank, &merged)) {
            tok_heap_item_t it = {(uint32_t)k, (uint32_t)(k + 1u), rank, merged, 0, 0};
            heap_push(sc->heap, &hsz, sc->heap_cap, it);
        }
    }

    while (hsz > 0) {
        tok_heap_item_t it = heap_pop(sc->heap, &hsz);
        uint32_t l = it.left;
        uint32_t r = it.right;
        if (!sc->alive[l] || !sc->alive[r]) continue;
        if (sc->next[l] != (int32_t)r) continue;
        if (sc->ver[l] != it.l_ver || sc->ver[r] != it.r_ver) continue;

        /* Apply merge */
        sc->ids[l] = it.merged_id;
        sc->ver[l]++;
        sc->alive[r] = 0;
        int32_t rn = sc->next[r];
        sc->next[l] = rn;
        if (rn >= 0) sc->prev[rn] = (int32_t)l;

        /* Push newly formed adjacent candidate pairs */
        int32_t lp = sc->prev[l];
        if (lp >= 0) {
            uint32_t rank = 0, merged = 0;
            if (merge_map_find(t, sc->ids[lp], sc->ids[l], &rank, &merged)) {
                tok_heap_item_t nit = {(uint32_t)lp, l, rank, merged, sc->ver[lp], sc->ver[l]};
                heap_push(sc->heap, &hsz, sc->heap_cap, nit);
            }
        }
        if (rn >= 0) {
            uint32_t rank = 0, merged = 0;
            if (merge_map_find(t, sc->ids[l], sc->ids[rn], &rank, &merged)) {
                tok_heap_item_t nit = {l, (uint32_t)rn, rank, merged, sc->ver[l], sc->ver[rn]};
                heap_push(sc->heap, &hsz, sc->heap_cap, nit);
            }
        }
    }

    /* 4. Emit surviving linked list nodes in order. */
    int32_t cur = 0;
    while (cur >= 0) {
        if (out_pos >= out_cap) return -1;
        out_ids[out_pos++] = sc->ids[cur];
        cur = sc->next[cur];
    }
    return out_pos;
}

int tok_encode(tokenizer_t *t, const char *text, size_t text_len, uint32_t *out_ids, int out_cap) {
    if (!t || !out_ids || out_cap < 0) return -1;
    const uint8_t *s = (const uint8_t *)text;
    size_t pos = 0;
    size_t seg_start = 0;
    int out_pos = 0;

    while (pos < text_len) {
        uint8_t b = s[pos];
        if (t->atomic_first_byte[b >> 3] & (1u << (b & 7u))) {
            uint32_t matched_id = 0;
            uint16_t matched_len = 0;
            for (uint32_t a = 0; a < t->num_atomic; a++) {
                uint32_t aid = t->atomic_ids[a];
                const tok_piece_t *pc = &t->pieces[aid];
                if (pc->len <= text_len - pos && memcmp(s + pos, pc->bytes, pc->len) == 0) {
                    matched_id = aid;
                    matched_len = pc->len;
                    break; /* sorted longest first */
                }
            }
            if (matched_len > 0) {
                out_pos = encode_segment(t, s + seg_start, pos - seg_start, out_ids, out_cap, out_pos);
                if (out_pos < 0 || out_pos >= out_cap) return -1;
                out_ids[out_pos++] = matched_id;
                pos += matched_len;
                seg_start = pos;
                continue;
            }
        }
        pos++;
    }
    out_pos = encode_segment(t, s + seg_start, text_len - seg_start, out_ids, out_cap, out_pos);
    return out_pos;
}

void tok_utf8_reset(tok_utf8_state_t *st) {
    memset(st, 0, sizeof(*st));
}

static size_t emit_byte(uint8_t b, tok_utf8_state_t *st, char *out, size_t pos, size_t cap) {
    if (!st) {
        if (pos + 1 < cap) out[pos] = (char)b;
        return pos + 1;
    }
    if (st->len == 0) {
        if (b < 0x80u) {
            if (pos + 1 < cap) out[pos] = (char)b;
            return pos + 1;
        } else if ((b & 0xE0u) == 0xC0u) {
            st->buf[0] = b; st->len = 1; st->expected = 2;
            return pos;
        } else if ((b & 0xF0u) == 0xE0u) {
            st->buf[0] = b; st->len = 1; st->expected = 3;
            return pos;
        } else if ((b & 0xF8u) == 0xF0u) {
            st->buf[0] = b; st->len = 1; st->expected = 4;
            return pos;
        } else {
            /* Invalid lead byte -> U+FFFD */
            const uint8_t rep[3] = {0xEFu, 0xBFu, 0xBDu};
            for (int i = 0; i < 3; i++) if (pos + i + 1 < cap) out[pos + i] = (char)rep[i];
            return pos + 3;
        }
    } else {
        if ((b & 0xC0u) != 0x80u) {
            /* Flush malformed prefix as U+FFFD, then reprocess b */
            const uint8_t rep[3] = {0xEFu, 0xBFu, 0xBDu};
            for (int i = 0; i < 3; i++) if (pos + i + 1 < cap) out[pos + i] = (char)rep[i];
            pos += 3;
            st->len = 0; st->expected = 0;
            return emit_byte(b, st, out, pos, cap);
        }
        st->buf[st->len++] = b;
        if (st->len == st->expected) {
            for (int i = 0; i < st->len; i++) {
                if (pos + i + 1 < cap) out[pos + i] = (char)st->buf[i];
            }
            pos += (size_t)st->len;
            st->len = 0; st->expected = 0;
        }
        return pos;
    }
}

size_t tok_utf8_flush(tok_utf8_state_t *st, char *out, size_t out_cap) {
    if (!st || st->len == 0) {
        if (out && out_cap > 0) out[0] = '\0';
        return 0;
    }
    size_t pos = 0;
    const uint8_t rep[3] = {0xEFu, 0xBFu, 0xBDu};
    for (int i = 0; i < 3; i++) if (pos + i + 1 < out_cap) out[pos + i] = (char)rep[i];
    pos += 3;
    st->len = 0; st->expected = 0;
    if (out && out_cap > 0) out[pos < out_cap ? pos : out_cap - 1] = '\0';
    return pos < out_cap ? pos : (out_cap ? out_cap - 1 : 0);
}

size_t tok_decode_token(
    const tokenizer_t *t,
    uint32_t id,
    int skip_special,
    tok_utf8_state_t *st,
    char *out,
    size_t out_cap
) {
    if (out && out_cap > 0) out[0] = '\0';
    if (!t || id >= t->num_tokens || !out || out_cap == 0) return 0;

    size_t pos = 0;
    const tok_piece_t *pc = &t->pieces[id];

    if (pc->flags & 1u) {
        if (skip_special) return 0;
        if (st && st->len > 0) {
            pos += tok_utf8_flush(st, out, out_cap);
        }
        for (uint16_t i = 0; i < pc->len; i++) {
            if (pos + 1 < out_cap) out[pos] = (char)pc->bytes[i];
            pos++;
        }
        out[pos < out_cap ? pos : out_cap - 1] = '\0';
        return pos < out_cap ? pos : out_cap - 1;
    }

    if (id >= t->byte_fallback_start && id < t->byte_fallback_start + 256u) {
        uint8_t raw_b = (uint8_t)(id - t->byte_fallback_start);
        pos = emit_byte(raw_b, st, out, pos, out_cap);
        out[pos < out_cap ? pos : out_cap - 1] = '\0';
        return pos < out_cap ? pos : out_cap - 1;
    }

    if (st && st->len > 0) {
        pos += tok_utf8_flush(st, out, out_cap);
    }

    for (uint16_t i = 0; i < pc->len; i++) {
        if (i + 2u < pc->len && pc->bytes[i] == 0xE2u && pc->bytes[i + 1u] == 0x96u && pc->bytes[i + 2u] == 0x81u) {
            if (pos + 1 < out_cap) out[pos] = ' ';
            pos++;
            i += 2u;
        } else {
            if (pos + 1 < out_cap) out[pos] = (char)pc->bytes[i];
            pos++;
        }
    }
    out[pos < out_cap ? pos : out_cap - 1] = '\0';
    return pos < out_cap ? pos : out_cap - 1;
}

size_t tok_decode_ids(
    const tokenizer_t *t,
    const uint32_t *ids,
    int n,
    int skip_special,
    char *out,
    size_t out_cap
) {
    if (!out || out_cap == 0) return 0;
    tok_utf8_state_t st;
    tok_utf8_reset(&st);
    size_t pos = 0;
    out[0] = '\0';
    for (int i = 0; i < n; i++) {
        if (pos + 1 >= out_cap) break;
        size_t w = tok_decode_token(t, ids[i], skip_special, &st, out + pos, out_cap - pos);
        pos += w;
    }
    if (st.len > 0 && pos + 1 < out_cap) {
        pos += tok_utf8_flush(&st, out + pos, out_cap - pos);
    }
    out[pos < out_cap ? pos : out_cap - 1] = '\0';
    return pos;
}

int tok_piece_to_ascii_bytes(const tokenizer_t *t, uint32_t id, uint8_t *out, int out_cap) {
    if (!t || id >= t->num_tokens || !out || out_cap <= 0) return -1;
    if (id >= t->byte_fallback_start && id < t->byte_fallback_start + 256u) {
        out[0] = (uint8_t)(id - t->byte_fallback_start);
        return 1;
    }
    const tok_piece_t *pc = &t->pieces[id];
    int pos = 0;
    for (uint16_t i = 0; i < pc->len; i++) {
        if (i + 2u < pc->len && pc->bytes[i] == 0xE2u && pc->bytes[i + 1u] == 0x96u && pc->bytes[i + 2u] == 0x81u) {
            if (pos >= out_cap) return -1;
            out[pos++] = ' ';
            i += 2u;
        } else {
            if (pos >= out_cap) return -1;
            out[pos++] = pc->bytes[i];
        }
    }
    return pos;
}
