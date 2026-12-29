#ifndef BISCUIT_TOKENIZER_H
#define BISCUIT_TOKENIZER_H

#include "bsct.h"
#include <stddef.h>
#include <stdint.h>

typedef struct {
    const uint8_t *bytes;
    uint16_t       len;
    uint8_t        flags; /* bit 0 = atomic special/control token */
} tok_piece_t;

typedef struct {
    uint64_t key;      /* ((uint64_t)left_id << 32) | right_id; UINT64_MAX = empty */
    uint32_t rank;
    uint32_t merged_id;
} tok_merge_entry_t;

typedef struct {
    uint64_t hash;
    uint32_t id;       /* UINT32_MAX = empty */
} tok_str_entry_t;

typedef struct {
    uint32_t left;
    uint32_t right;
    uint32_t rank;
    uint32_t merged_id;
    uint32_t l_ver;
    uint32_t r_ver;
} tok_heap_item_t;

/* Pre-allocated scratch buffers for zero-malloc BPE encoding. */
typedef struct {
    uint8_t         *norm_buf;
    size_t           norm_cap;
    uint32_t        *ids;
    int32_t         *prev;
    int32_t         *next;
    uint32_t        *ver;
    uint8_t         *alive;
    size_t           node_cap;
    tok_heap_item_t *heap;
    size_t           heap_cap;
} tok_scratch_t;

typedef struct {
    uint32_t tok_type; /* BSCT_TOK_GEMMA_SP or BSCT_TOK_GPT2_BPE */
    uint32_t num_tokens;
    uint32_t num_merges;
    uint32_t byte_fallback_start;
    uint32_t flags;

    tok_piece_t       *pieces;
    tok_str_entry_t   *piece_map;
    uint32_t           piece_map_mask;
    tok_merge_entry_t *merge_map;
    uint32_t           merge_map_mask;

    uint32_t *atomic_ids;
    uint32_t  num_atomic;
    uint8_t   atomic_first_byte[32]; /* 256-bit bitmap */

    /* GPT-2 byte-level BPE bijective lookup tables */
    uint16_t b2u[256];
    uint8_t  b2u_utf8[256][2];
    uint8_t  b2u_utf8_len[256];
    uint8_t  u2b[0x144];
    uint8_t  u2b_valid[0x144];

    tok_scratch_t scratch;
} tokenizer_t;

/* Initialize tokenizer from BSCT Section 2. All allocations happen here once. */
int  tok_init(tokenizer_t *t, const bsct_model_t *m, char *err_buf, size_t err_cap);
void tok_free(tokenizer_t *t);

/* Zero-malloc encode. Returns number of output tokens, or -1 on error/overflow. */
int tok_encode(tokenizer_t *t, const char *text, size_t text_len, uint32_t *out_ids, int out_cap);

/* Lookup exact piece string (raw SentencePiece bytes, using U+2581 for space). */
int tok_find_piece(const tokenizer_t *t, const uint8_t *bytes, size_t len, uint32_t *out_id);

/* Streaming UTF-8 decoder state for byte-fallback sequences. */
typedef struct {
    uint8_t buf[4];
    int     len;
    int     expected;
} tok_utf8_state_t;

void tok_utf8_reset(tok_utf8_state_t *st);

/* Decode one token into UTF-8 output (with '▁' -> ' ', byte-fallback buffered).
 * Returns number of bytes written (excluding NUL; NUL-terminated if out_cap > 0). */
size_t tok_decode_token(
    const tokenizer_t *t,
    uint32_t id,
    int skip_special,
    tok_utf8_state_t *st,
    char *out,
    size_t out_cap
);

/* Flush any incomplete trailing UTF-8 bytes as U+FFFD replacement bytes. */
size_t tok_utf8_flush(tok_utf8_state_t *st, char *out, size_t out_cap);

/* Decode a full sequence of token IDs into a NUL-terminated buffer. */
size_t tok_decode_ids(
    const tokenizer_t *t,
    const uint32_t *ids,
    int n,
    int skip_special,
    char *out,
    size_t out_cap
);

/* Copy raw rendered piece bytes (mapping '▁' -> ' ' and byte fallback -> 1 raw byte)
 * for FSM classification. Returns byte length written (or -1 if truncated). */
int tok_piece_to_ascii_bytes(const tokenizer_t *t, uint32_t id, uint8_t *out, int out_cap);

#endif /* BISCUIT_TOKENIZER_H */
