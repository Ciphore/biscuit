#ifndef BISCUIT_FSM_H
#define BISCUIT_FSM_H

#include "tokenizer.h"
#include <stdint.h>

#define FSM_CALL_BUF_CAP 512

typedef enum {
    FSM_FREE = 0,
    FSM_CALL_PREFIX,
    FSM_TOOL_NAME,
    FSM_ARG_KEY,
    FSM_ARG_VAL,
    FSM_ESCAPE_STR,
    FSM_CALL_CLOSE,
    FSM_DONE
} fsm_state_t;

typedef struct {
    const tokenizer_t *tok;
    uint32_t arch_type; /* BSCT_ARCH_GEMMA3 or BSCT_ARCH_QWEN3 */
    uint32_t vocab_size;
    uint32_t sfc_id;    /* <start_function_call> (48) */
    uint32_t efc_id;    /* <end_function_call> (49) */
    uint32_t sfr_id;    /* <start_function_response> (50) */
    uint32_t efr_id;    /* <end_function_response> (51) */
    uint32_t sfd_id;    /* <start_function_declaration> (46) */
    uint32_t efd_id;    /* <end_function_declaration> (47) */
    uint32_t escape_id; /* <escape> (52) */
    uint32_t im_start_id;
    uint32_t im_end_id;
    uint32_t think_start_id;
    uint32_t think_end_id;
    uint32_t tc_start_id;
    uint32_t tc_end_id;
    uint32_t tr_start_id;
    uint32_t tr_end_id;
    uint32_t bos_id;
    uint32_t eos_id;
    uint32_t eot_id;
    uint32_t pad_id;
    uint32_t unk_id;

    /* Precomputed bitsets over vocab_size (32 tokens per uint32_t) */
    uint32_t  num_words;
    uint32_t *bs_free_allowed;
    uint32_t *bs_esc_general;
    uint32_t *bs_esc_color;
    uint32_t *bs_esc_expr;
    uint32_t *bs_esc_tz;

    /* Compact precomputed candidate list of tokens that can legally appear inside
     * structured grammar regions (call:, tool names, keys, enums, punctuation, digits). */
    uint32_t *cand_syntax_ids;
    uint32_t  num_cand_syntax;

    /* Cached decoded ASCII piece lengths & offsets for cand_syntax_ids (zero alloc!) */
    uint32_t *cand_off;
    uint16_t *cand_len;
    uint8_t  *cand_bytes;
    size_t    cand_bytes_len;

    /* Compact sorted list of Qwen3 non-atomic tokens containing '"' (for closing JSON strings). */
    uint32_t *quote_ids;
    uint32_t  num_quote_ids;

    /* Active generation FSM state */
    fsm_state_t state;
    uint8_t     q3_phase;
    uint8_t     q3_ws;
    char        call_buf[FSM_CALL_BUF_CAP];
    int         call_len;
    int         tool_idx;     /* 0..5 or -1 */
    int         key_idx;      /* active key index or -1 */
    uint32_t    used_keys;    /* bitmask */
    int         in_escape;    /* 1 while between <escape> ... <escape> or "..." */
    int         esc_len;      /* bytes emitted inside current string/buffer */
    int         num_started;  /* numeric value digits emitted */
    int         num_has_dot;  /* decimal point emitted in float value */
    int         num_after_dot;
    char        num_buf[16];
    int         num_len;
    char        esc_buf[128];
    int         after_comma;
    int         after_val;
} biscuit_fsm_t;

int  fsm_init(biscuit_fsm_t *f, const tokenizer_t *tok, const bsct_header_t *hdr);
void fsm_free(biscuit_fsm_t *f);
void fsm_reset(biscuit_fsm_t *f);

/* Apply deterministic grammar mask in-place to logits[0..vocab_size-1].
 * Invalid logits are set to -INFINITY. Returns number of allowed tokens. */
int  fsm_apply_mask(const biscuit_fsm_t *f, float *logits);

/* Advance FSM state after a token is sampled/emitted. */
void fsm_advance(biscuit_fsm_t *f, uint32_t token_id);

/* Returns 1 once <end_function_call> / </tool_call> has been emitted. */
int  fsm_should_stop(const biscuit_fsm_t *f);

/* Returns 1 whenever the FSM is inside an active tool call (both Gemma-3 and Qwen3). */
int  fsm_in_tool_call(const biscuit_fsm_t *f);

/* Human-readable FSM state name. */
const char *fsm_state_name(const biscuit_fsm_t *f);

#endif /* BISCUIT_FSM_H */
