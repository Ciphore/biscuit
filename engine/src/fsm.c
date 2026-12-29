#include "fsm.h"

#include <ctype.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

#define TOOL_COUNT 5
#define MAX_TOOL_KEYS 5

typedef enum {
    ARG_STR_FREE = 0,
    ARG_STR_COLOR,
    ARG_STR_EXPR,
    ARG_STR_TZ,
    ARG_STR_ENUM,
    ARG_INT_BRIGHT,
    ARG_FLT_SPEED
} arg_kind_t;

typedef struct {
    const char *name;
    arg_kind_t  kind;
    int         required;
    int         num_enum;
    const char *enums[9];
} tool_arg_spec_t;

typedef struct {
    const char     *name;
    int             num_args;
    tool_arg_spec_t args[MAX_TOOL_KEYS];
} tool_grammar_t;

static const tool_grammar_t kTools[TOOL_COUNT] = {
    {
        "set_ring_light", 5,
        {
            { "brightness", ARG_INT_BRIGHT, 0, 0, {0} },
            { "color",      ARG_STR_COLOR,  0, 0, {0} },
            { "direction",  ARG_STR_ENUM,   0, 2, {"clockwise", "counterclockwise"} },
            { "pattern",    ARG_STR_ENUM,   0, 9, {"solid", "spin", "comet", "chase", "breathe", "pulse", "wave", "aurora", "rainbow"} },
            { "speed",      ARG_FLT_SPEED,  0, 0, {0} }
        }
    },
    {
        "get_device_telemetry", 0, { {0} }
    },
    {
        "get_weather", 2,
        {
            { "location", ARG_STR_FREE, 1, 0, {0} },
            { "units",    ARG_STR_ENUM, 0, 2, {"celsius", "fahrenheit"} }
        }
    },
    {
        "calculate", 1,
        {
            { "expression", ARG_STR_EXPR, 1, 0, {0} }
        }
    },
    {
        "get_time", 1,
        {
            { "timezone", ARG_STR_TZ, 1, 0, {0} }
        }
    }
};

static inline void bs_set(uint32_t *bs, uint32_t id) {
    bs[id >> 5] |= (1u << (id & 31u));
}

static inline int bs_get(const uint32_t *bs, uint32_t id) {
    return (int)((bs[id >> 5] >> (id & 31u)) & 1u);
}

static int required_satisfied(int tool_idx, uint32_t used_keys) {
    if (tool_idx < 0 || tool_idx >= TOOL_COUNT) return 0;
    const tool_grammar_t *tg = &kTools[tool_idx];
    for (int i = 0; i < tg->num_args; i++) {
        if (tg->args[i].required && !(used_keys & (1u << i))) return 0;
    }
    return 1;
}

static int is_valid_esc_char(arg_kind_t kind, uint8_t c) {
    if (c < 0x20u || c == 0x7Fu) return 0;
    if (c == '<' || c == '>' || c == '{' || c == '}') return 0;
    switch (kind) {
        case ARG_STR_COLOR:
            return isalnum(c) || c == '#' || c == '_' || c == ' ';
        case ARG_STR_EXPR:
            return isalnum(c) || c == '+' || c == '-' || c == '*' || c == '/' ||
                   c == '^' || c == '(' || c == ')' || c == '%' || c == '.' ||
                   c == ',' || c == ' ';
        case ARG_STR_TZ:
            return isalnum(c) || c == '_' || c == '/' || c == '-' || c == '+' || c == ' ';
        case ARG_STR_FREE:
        default:
            /* Allow UTF-8 non-ASCII bytes (>= 0x80) and safe printable ASCII */
            return c >= 0x20u;
    }
}

static int str_contains_substr(const char *hay, const uint8_t *needle, int nlen) {
    if (nlen <= 0) return 0;
    int hlen = (int)strlen(hay);
    if (nlen > hlen) return 0;
    for (int i = 0; i <= hlen - nlen; i++) {
        if (memcmp(hay + i, needle, (size_t)nlen) == 0) return 1;
    }
    return 0;
}

static int is_syntax_candidate(const uint8_t *b, int len) {
    if (len <= 0 || len > 40) return 0;
    /* All bytes must belong to the structured grammar alphabet. */
    for (int i = 0; i < len; i++) {
        uint8_t c = b[i];
        if (!(isalnum(c) || c == '_' || c == ':' || c == '{' || c == '}' || c == ',' || c == '.')) {
            return 0;
        }
    }
    /* Fast accept for short punctuation/digits/single chars */
    if (len == 1) return 1;
    int all_digits_or_dot = 1;
    for (int i = 0; i < len; i++) {
        if (!(isdigit(b[i]) || b[i] == '.')) { all_digits_or_dot = 0; break; }
    }
    if (all_digits_or_dot && len <= 5) return 1;

    /* Check if piece is a substring of "call:", any tool name + "{", any key + ":",
     * any enum value, or combinations across "{", ":", ",". */
    static const char *kTerminals[] = {
        "call:set_ring_light{brightness:",
        "call:set_ring_light{color:",
        "call:set_ring_light{direction:",
        "call:set_ring_light{pattern:",
        "call:set_ring_light{speed:",
        "call:get_device_telemetry{}",
        "call:get_weather{location:",
        "call:get_weather{units:",
        "call:calculate{expression:",
        "call:get_time{timezone:",
        ",brightness:", ",color:", ",direction:", ",pattern:", ",speed:", ",units:", ",location:",
        "{}", "},", "}:",
        "clockwise", "counterclockwise",
        "solid", "spin", "comet", "chase", "breathe", "pulse", "wave", "aurora", "rainbow",
        "celsius", "fahrenheit",
        NULL
    };
    for (int k = 0; kTerminals[k]; k++) {
        if (str_contains_substr(kTerminals[k], b, len)) return 1;
    }
    /* Also allow pure punctuation combos like ",}", "{,", etc. */
    int all_punct = 1;
    for (int i = 0; i < len; i++) {
        if (!(b[i] == '{' || b[i] == '}' || b[i] == ':' || b[i] == ',')) { all_punct = 0; break; }
    }
    if (all_punct) return 1;
    return 0;
}

/* Pure simulation state copy (no allocations). */
typedef struct {
    fsm_state_t state;
    char        call_buf[FSM_CALL_BUF_CAP];
    int         call_len;
    int         tool_idx;
    int         key_idx;
    uint32_t    used_keys;
    int         in_escape;
    int         esc_len;
    int         num_started;
    int         num_has_dot;
    int         num_after_dot;
    char        num_buf[16];
    int         num_len;
    char        esc_buf[128];
    int         after_comma;
    int         after_val;
} fsm_sim_t;

static void sim_from_fsm(fsm_sim_t *s, const biscuit_fsm_t *f) {
    s->state = f->state;
    memcpy(s->call_buf, f->call_buf, (size_t)f->call_len);
    s->call_len = f->call_len;
    s->tool_idx = f->tool_idx;
    s->key_idx = f->key_idx;
    s->used_keys = f->used_keys;
    s->in_escape = f->in_escape;
    s->esc_len = f->esc_len;
    s->num_started = f->num_started;
    s->num_has_dot = f->num_has_dot;
    s->num_after_dot = f->num_after_dot;
    memcpy(s->num_buf, f->num_buf, (size_t)f->num_len);
    s->num_len = f->num_len;
    memcpy(s->esc_buf, f->esc_buf, (size_t)f->esc_len);
    s->after_comma = f->after_comma;
    s->after_val = f->after_val;
}

static void sim_to_fsm(biscuit_fsm_t *f, const fsm_sim_t *s) {
    f->state = s->state;
    memcpy(f->call_buf, s->call_buf, (size_t)s->call_len);
    f->call_len = s->call_len;
    if (f->call_len < FSM_CALL_BUF_CAP) f->call_buf[f->call_len] = '\0';
    f->tool_idx = s->tool_idx;
    f->key_idx = s->key_idx;
    f->used_keys = s->used_keys;
    f->in_escape = s->in_escape;
    f->esc_len = s->esc_len;
    f->num_started = s->num_started;
    f->num_has_dot = s->num_has_dot;
    f->num_after_dot = s->num_after_dot;
    memcpy(f->num_buf, s->num_buf, (size_t)s->num_len);
    f->num_len = s->num_len;
    if (f->num_len < 16) f->num_buf[f->num_len] = '\0';
    memcpy(f->esc_buf, s->esc_buf, (size_t)s->esc_len);
    if (f->esc_len < 128) f->esc_buf[f->esc_len] = '\0';
    f->after_comma = s->after_comma;
    f->after_val = s->after_val;
}

static int num_is_complete_valid(arg_kind_t kind, const char *buf, int len) {
    if (len <= 0 || len >= 16) return 0;
    if (buf[len - 1] == '.') return 0;
    char tmp[16];
    memcpy(tmp, buf, (size_t)len);
    tmp[len] = '\0';
    if (kind == ARG_INT_BRIGHT) {
        char *end = NULL;
        long v = strtol(tmp, &end, 10);
        return end && *end == '\0' && v >= 15 && v <= 100;
    } else if (kind == ARG_FLT_SPEED) {
        char *end = NULL;
        double v = strtod(tmp, &end);
        return end && *end == '\0' && isfinite(v) && v >= 0.35 && v <= 3.0;
    }
    return 0;
}

static int num_prefix_possible(arg_kind_t kind, const char *buf, int len) {
    if (len <= 0 || len >= 8) return 0;
    if (kind == ARG_INT_BRIGHT) {
        if (len > 3) return 0;
        if (buf[0] == '0') return 0;
        int val = 0;
        for (int i = 0; i < len; i++) {
            if (!isdigit((unsigned char)buf[i])) return 0;
            val = val * 10 + (buf[i] - '0');
        }
        if (len == 1) return val >= 1 && val <= 9;
        if (len == 2) return val == 10 || (val >= 15 && val <= 99);
        return val == 100;
    } else if (kind == ARG_FLT_SPEED) {
        int dots = 0, int_digits = 0, frac_digits = 0;
        for (int i = 0; i < len; i++) {
            if (buf[i] == '.') {
                if (dots || i == 0) return 0;
                dots = 1;
            } else if (isdigit((unsigned char)buf[i])) {
                if (dots) frac_digits++;
                else int_digits++;
            } else {
                return 0;
            }
        }
        if (int_digits > 1 || frac_digits > 2) return 0;
        if (buf[0] > '3') return 0;
        if (buf[0] == '3' && dots && frac_digits > 0) {
            for (int i = 2; i < len; i++) if (buf[i] != '0') return 0;
        }
        if (buf[0] == '0' && dots && frac_digits == 1 && buf[2] < '3') return 0;
        if (buf[0] == '0' && dots && frac_digits == 2 && buf[2] == '3' && buf[3] < '5') return 0;
        return 1;
    }
    return 0;
}

static int has_unused_keys(int tool_idx, uint32_t used_keys) {
    const tool_grammar_t *tg = &kTools[tool_idx];
    for (int i = 0; i < tg->num_args; i++) {
        if (!(used_keys & (1u << i))) return 1;
    }
    return 0;
}

static int sim_step_char(fsm_sim_t *s, uint8_t ch) {
    if (s->call_len + 1 >= FSM_CALL_BUF_CAP) return 0;

    switch (s->state) {
        case FSM_CALL_PREFIX: {
            static const char kPref[] = "call:";
            if (s->call_len < 5 && ch == (uint8_t)kPref[s->call_len]) {
                s->call_buf[s->call_len++] = (char)ch;
                if (s->call_len == 5) {
                    s->state = FSM_TOOL_NAME;
                    s->esc_len = 0; /* reuse esc_buf as partial name/key scratch */
                }
                return 1;
            }
            return 0;
        }
        case FSM_TOOL_NAME: {
            if (s->esc_len + 1 >= 64) return 0;
            if (ch == '{') {
                for (int t = 0; t < TOOL_COUNT; t++) {
                    if ((int)strlen(kTools[t].name) == s->esc_len &&
                        memcmp(kTools[t].name, s->esc_buf, (size_t)s->esc_len) == 0) {
                        s->tool_idx = t;
                        s->used_keys = 0;
                        s->key_idx = -1;
                        s->after_comma = 0;
                        s->after_val = 0;
                        s->esc_len = 0;
                        s->call_buf[s->call_len++] = (char)ch;
                        s->state = FSM_ARG_KEY;
                        return 1;
                    }
                }
                return 0;
            }
            s->esc_buf[s->esc_len++] = (char)ch;
            int any = 0;
            for (int t = 0; t < TOOL_COUNT; t++) {
                if (s->esc_len <= (int)strlen(kTools[t].name) &&
                    memcmp(kTools[t].name, s->esc_buf, (size_t)s->esc_len) == 0) {
                    any = 1;
                    break;
                }
            }
            if (!any) return 0;
            s->call_buf[s->call_len++] = (char)ch;
            return 1;
        }
        case FSM_ARG_KEY: {
            const tool_grammar_t *tg = &kTools[s->tool_idx];
            if (s->esc_len == 0 && ch == '}') {
                if (s->after_comma) return 0;
                if (!required_satisfied(s->tool_idx, s->used_keys)) return 0;
                s->call_buf[s->call_len++] = (char)ch;
                s->state = FSM_CALL_CLOSE;
                return 1;
            }
            if (s->esc_len == 0 && s->after_val && ch == ',') {
                if (!has_unused_keys(s->tool_idx, s->used_keys)) return 0;
                s->after_val = 0;
                s->after_comma = 1;
                s->call_buf[s->call_len++] = (char)ch;
                return 1;
            }
            if (s->after_val) return 0; /* after value only ',' or '}' allowed */
            if (ch == ':') {
                for (int k = 0; k < tg->num_args; k++) {
                    if (s->used_keys & (1u << k)) continue;
                    if ((int)strlen(tg->args[k].name) == s->esc_len &&
                        memcmp(tg->args[k].name, s->esc_buf, (size_t)s->esc_len) == 0) {
                        s->key_idx = k;
                        s->used_keys |= (1u << k);
                        s->after_comma = 0;
                        s->esc_len = 0;
                        s->in_escape = 0;
                        s->num_started = 0;
                        s->num_has_dot = 0;
                        s->num_after_dot = 0;
                        s->num_len = 0;
                        s->call_buf[s->call_len++] = (char)ch;
                        s->state = FSM_ARG_VAL;
                        return 1;
                    }
                }
                return 0;
            }
            if (s->esc_len + 1 >= 32) return 0;
            s->esc_buf[s->esc_len++] = (char)ch;
            int any = 0;
            for (int k = 0; k < tg->num_args; k++) {
                if (s->used_keys & (1u << k)) continue;
                if (s->esc_len <= (int)strlen(tg->args[k].name) &&
                    memcmp(tg->args[k].name, s->esc_buf, (size_t)s->esc_len) == 0) {
                    any = 1;
                    break;
                }
            }
            if (!any) return 0;
            s->call_buf[s->call_len++] = (char)ch;
            return 1;
        }
        case FSM_ARG_VAL: {
            const tool_arg_spec_t *as = &kTools[s->tool_idx].args[s->key_idx];
            if (as->kind == ARG_INT_BRIGHT || as->kind == ARG_FLT_SPEED) {
                if (isdigit(ch) || (as->kind == ARG_FLT_SPEED && ch == '.')) {
                    if (s->num_len + 1 >= 16) return 0;
                    s->num_buf[s->num_len++] = (char)ch;
                    if (!num_prefix_possible(as->kind, s->num_buf, s->num_len)) return 0;
                    s->num_started = 1;
                    if (ch == '.') s->num_has_dot = 1;
                    else if (s->num_has_dot) s->num_after_dot = 1;
                    s->call_buf[s->call_len++] = (char)ch;
                    return 1;
                }
                if ((ch == ',' || ch == '}') && num_is_complete_valid(as->kind, s->num_buf, s->num_len)) {
                    s->key_idx = -1;
                    s->esc_len = 0;
                    s->call_buf[s->call_len++] = (char)ch;
                    if (ch == ',') {
                        if (!has_unused_keys(s->tool_idx, s->used_keys)) return 0;
                        s->after_comma = 1;
                        s->after_val = 0;
                        s->state = FSM_ARG_KEY;
                        return 1;
                    } else {
                        if (!required_satisfied(s->tool_idx, s->used_keys)) return 0;
                        s->state = FSM_CALL_CLOSE;
                        return 1;
                    }
                }
                return 0;
            }
            /* String arguments require atomic <escape> token! */
            return 0;
        }
        case FSM_ESCAPE_STR: {
            const tool_arg_spec_t *as = &kTools[s->tool_idx].args[s->key_idx];
            if (as->kind == ARG_STR_ENUM) {
                if (s->esc_len + 1 >= 64) return 0;
                s->esc_buf[s->esc_len++] = (char)ch;
                int any = 0;
                for (int e = 0; e < as->num_enum; e++) {
                    if (s->esc_len <= (int)strlen(as->enums[e]) &&
                        memcmp(as->enums[e], s->esc_buf, (size_t)s->esc_len) == 0) {
                        any = 1;
                        break;
                    }
                }
                if (!any) return 0;
                s->call_buf[s->call_len++] = (char)ch;
                return 1;
            } else {
                int max_len = (as->kind == ARG_STR_EXPR) ? 120 : (as->kind == ARG_STR_TZ ? 64 : 80);
                if (s->esc_len >= max_len) return 0;
                if (!is_valid_esc_char(as->kind, ch)) return 0;
                s->esc_buf[s->esc_len++] = (char)ch;
                s->call_buf[s->call_len++] = (char)ch;
                return 1;
            }
        }
        case FSM_FREE:
        case FSM_CALL_CLOSE:
        case FSM_DONE:
        default:
            return 0;
    }
}

static int sim_can_close_escape(const fsm_sim_t *s) {
    if (s->state != FSM_ESCAPE_STR || !s->in_escape) return 0;
    const tool_arg_spec_t *as = &kTools[s->tool_idx].args[s->key_idx];
    if (as->kind == ARG_STR_ENUM) {
        for (int e = 0; e < as->num_enum; e++) {
            if ((int)strlen(as->enums[e]) == s->esc_len &&
                memcmp(as->enums[e], s->esc_buf, (size_t)s->esc_len) == 0) {
                return 1;
            }
        }
        return 0;
    }
    return s->esc_len > 0;
}

static int sim_step_token(fsm_sim_t *s, const biscuit_fsm_t *f, uint32_t id, const uint8_t *bytes, int blen) {
    if (s->state == FSM_FREE) {
        if (id == f->sfc_id) {
            s->state = FSM_CALL_PREFIX;
            s->call_len = 0;
            s->tool_idx = -1;
            s->key_idx = -1;
            s->used_keys = 0;
            s->in_escape = 0;
            s->esc_len = 0;
            s->after_comma = 0;
            s->after_val = 0;
            return 1;
        }
        return bs_get(f->bs_free_allowed, id);
    }
    if (s->state == FSM_CALL_CLOSE) {
        if (id == f->efc_id) {
            s->state = FSM_DONE;
            return 1;
        }
        return 0;
    }
    if (s->state == FSM_DONE) {
        return id == f->sfr_id || id == f->eot_id || id == f->eos_id;
    }
    if (id == f->escape_id) {
        if (s->state == FSM_ARG_VAL && !s->in_escape) {
            const tool_arg_spec_t *as = &kTools[s->tool_idx].args[s->key_idx];
            if (as->kind != ARG_INT_BRIGHT && as->kind != ARG_FLT_SPEED) {
                s->state = FSM_ESCAPE_STR;
                s->in_escape = 1;
                s->esc_len = 0;
                return 1;
            }
            return 0;
        }
        if (s->state == FSM_ESCAPE_STR && sim_can_close_escape(s)) {
            s->in_escape = 0;
            s->esc_len = 0;
            s->key_idx = -1;
            s->after_val = 1;
            s->after_comma = 0;
            s->state = FSM_ARG_KEY;
            return 1;
        }
        return 0;
    }
    /* Reject all other atomic special tokens inside active call */
    if (f->tok->pieces[id].flags & 1u) return 0;
    if (blen <= 0) return 0;
    for (int i = 0; i < blen; i++) {
        if (!sim_step_char(s, bytes[i])) return 0;
    }
    return 1;
}

int fsm_init(biscuit_fsm_t *f, const tokenizer_t *tok, const bsct_header_t *hdr) {
    memset(f, 0, sizeof(*f));
    f->tok = tok;
    f->vocab_size = hdr->vocab_size;
    f->sfc_id = hdr->sfc_id;
    f->efc_id = hdr->efc_id;
    f->sfr_id = hdr->sfr_id;
    f->efr_id = hdr->efr_id;
    f->sfd_id = hdr->sfd_id;
    f->efd_id = hdr->efd_id;
    f->escape_id = hdr->escape_id;
    f->bos_id = hdr->bos_id;
    f->eos_id = hdr->eos_id;
    f->eot_id = hdr->eot_id;
    f->pad_id = 0;
    f->unk_id = 3;

    f->num_words = (f->vocab_size + 31u) / 32u;
    f->bs_free_allowed = (uint32_t *)calloc(f->num_words, sizeof(uint32_t));
    f->bs_esc_general  = (uint32_t *)calloc(f->num_words, sizeof(uint32_t));
    f->bs_esc_color    = (uint32_t *)calloc(f->num_words, sizeof(uint32_t));
    f->bs_esc_expr     = (uint32_t *)calloc(f->num_words, sizeof(uint32_t));
    f->bs_esc_tz       = (uint32_t *)calloc(f->num_words, sizeof(uint32_t));
    if (!f->bs_free_allowed || !f->bs_esc_general || !f->bs_esc_color ||
        !f->bs_esc_expr || !f->bs_esc_tz) {
        fsm_free(f);
        return -1;
    }

    uint32_t syn_cap = 1024;
    size_t   bytes_cap = 16384;
    f->cand_syntax_ids = (uint32_t *)malloc(syn_cap * sizeof(uint32_t));
    f->cand_off        = (uint32_t *)malloc(syn_cap * sizeof(uint32_t));
    f->cand_len        = (uint16_t *)malloc(syn_cap * sizeof(uint16_t));
    f->cand_bytes      = (uint8_t *)malloc(bytes_cap);
    if (!f->cand_syntax_ids || !f->cand_off || !f->cand_len || !f->cand_bytes) {
        fsm_free(f);
        return -1;
    }

    uint8_t buf[128];
    for (uint32_t id = 0; id < f->vocab_size; id++) {
        const tok_piece_t *pc = &tok->pieces[id];
        int is_atomic = (pc->flags & 1u) != 0;

        /* FREE mode: allow normal tokens + <start_function_call> + <eos> + <end_of_turn>.
         * Disallow stray closing/response/declaration/pad/bos/unk tokens. */
        if (id == f->sfc_id || id == f->eos_id || id == f->eot_id) {
            bs_set(f->bs_free_allowed, id);
        } else if (!is_atomic && id != f->pad_id && id != f->bos_id && id != f->unk_id) {
            bs_set(f->bs_free_allowed, id);
        }

        if (is_atomic) continue;

        int blen = tok_piece_to_ascii_bytes(tok, id, buf, (int)sizeof(buf));
        if (blen <= 0) continue;

        int ok_gen = 1, ok_col = 1, ok_expr = 1, ok_tz = 1;
        for (int i = 0; i < blen; i++) {
            uint8_t c = buf[i];
            if (!is_valid_esc_char(ARG_STR_FREE, c))  ok_gen = 0;
            if (!is_valid_esc_char(ARG_STR_COLOR, c)) ok_col = 0;
            if (!is_valid_esc_char(ARG_STR_EXPR, c))  ok_expr = 0;
            if (!is_valid_esc_char(ARG_STR_TZ, c))    ok_tz = 0;
        }
        if (ok_gen)  bs_set(f->bs_esc_general, id);
        if (ok_col)  bs_set(f->bs_esc_color, id);
        if (ok_expr) bs_set(f->bs_esc_expr, id);
        if (ok_tz)   bs_set(f->bs_esc_tz, id);

        if (is_syntax_candidate(buf, blen)) {
            if (f->num_cand_syntax >= syn_cap) {
                syn_cap *= 2u;
                f->cand_syntax_ids = (uint32_t *)realloc(f->cand_syntax_ids, syn_cap * sizeof(uint32_t));
                f->cand_off        = (uint32_t *)realloc(f->cand_off, syn_cap * sizeof(uint32_t));
                f->cand_len        = (uint16_t *)realloc(f->cand_len, syn_cap * sizeof(uint16_t));
            }
            if (f->cand_bytes_len + (size_t)blen > bytes_cap) {
                bytes_cap *= 2u;
                f->cand_bytes = (uint8_t *)realloc(f->cand_bytes, bytes_cap);
            }
            if (!f->cand_syntax_ids || !f->cand_off || !f->cand_len || !f->cand_bytes) {
                fsm_free(f);
                return -1;
            }
            uint32_t ci = f->num_cand_syntax++;
            f->cand_syntax_ids[ci] = id;
            f->cand_off[ci] = (uint32_t)f->cand_bytes_len;
            f->cand_len[ci] = (uint16_t)blen;
            memcpy(f->cand_bytes + f->cand_bytes_len, buf, (size_t)blen);
            f->cand_bytes_len += (size_t)blen;
        }
    }

    fsm_reset(f);
    return 0;
}

void fsm_free(biscuit_fsm_t *f) {
    if (!f) return;
    free(f->bs_free_allowed);
    free(f->bs_esc_general);
    free(f->bs_esc_color);
    free(f->bs_esc_expr);
    free(f->bs_esc_tz);
    free(f->cand_syntax_ids);
    free(f->cand_off);
    free(f->cand_len);
    free(f->cand_bytes);
    memset(f, 0, sizeof(*f));
}

void fsm_reset(biscuit_fsm_t *f) {
    f->state = FSM_FREE;
    f->call_len = 0;
    f->call_buf[0] = '\0';
    f->tool_idx = -1;
    f->key_idx = -1;
    f->used_keys = 0;
    f->in_escape = 0;
    f->esc_len = 0;
    f->esc_buf[0] = '\0';
    f->num_started = 0;
    f->num_has_dot = 0;
    f->num_after_dot = 0;
    f->num_len = 0;
    f->num_buf[0] = '\0';
    f->after_comma = 0;
    f->after_val = 0;
}

int fsm_apply_mask(const biscuit_fsm_t *f, float *logits) {
    int allowed = 0;

    if (f->state == FSM_FREE) {
        for (uint32_t id = 0; id < f->vocab_size; id++) {
            if (bs_get(f->bs_free_allowed, id)) allowed++;
            else logits[id] = -INFINITY;
        }
        return allowed;
    }

    if (f->state == FSM_CALL_CLOSE) {
        for (uint32_t id = 0; id < f->vocab_size; id++) {
            if (id == f->efc_id) allowed++;
            else logits[id] = -INFINITY;
        }
        return allowed;
    }

    if (f->state == FSM_DONE) {
        for (uint32_t id = 0; id < f->vocab_size; id++) {
            if (id == f->sfr_id || id == f->eot_id || id == f->eos_id) allowed++;
            else logits[id] = -INFINITY;
        }
        return allowed;
    }

    /* Free-text string inside <escape>...<escape> */
    if (f->state == FSM_ESCAPE_STR) {
        const tool_arg_spec_t *as = &kTools[f->tool_idx].args[f->key_idx];
        if (as->kind != ARG_STR_ENUM) {
            const uint32_t *bs = f->bs_esc_general;
            int max_len = 80;
            if (as->kind == ARG_STR_COLOR) { bs = f->bs_esc_color; max_len = 80; }
            else if (as->kind == ARG_STR_EXPR) { bs = f->bs_esc_expr; max_len = 120; }
            else if (as->kind == ARG_STR_TZ) { bs = f->bs_esc_tz; max_len = 64; }
            int remain = max_len - f->esc_len;
            int can_close = (f->esc_len > 0);
            for (uint32_t id = 0; id < f->vocab_size; id++) {
                if (id == f->escape_id) {
                    if (can_close) allowed++;
                    else logits[id] = -INFINITY;
                } else if (remain > 0 && bs_get(bs, id)) {
                    /* Ensure multi-byte piece does not overflow max_len */
                    const tok_piece_t *pc = &f->tok->pieces[id];
                    int plen = (id >= f->tok->byte_fallback_start && id < f->tok->byte_fallback_start + 256u) ? 1 : pc->len;
                    if (plen <= remain) allowed++;
                    else logits[id] = -INFINITY;
                } else {
                    logits[id] = -INFINITY;
                }
            }
            if (allowed == 0 && f->escape_id < f->vocab_size) {
                logits[f->escape_id] = 0.0f;
                allowed = 1;
            }
            return allowed;
        }
    }

    /* Structured states: CALL_PREFIX, TOOL_NAME, ARG_KEY, ARG_VAL, ESCAPE_STR(enum).
     * Save logits for only the small precomputed candidate list + <escape>, mask all, restore valid. */
    uint32_t keep_esc = 0;
    float esc_logit = -INFINITY;
    fsm_sim_t base_sim;
    sim_from_fsm(&base_sim, f);

    if (f->escape_id < f->vocab_size) {
        fsm_sim_t ts = base_sim;
        if (sim_step_token(&ts, f, f->escape_id, NULL, 0)) {
            keep_esc = 1;
            esc_logit = logits[f->escape_id];
        }
    }

    /* Temporarily mark allowed syntax candidates using a compact local stack/mask?
     * Even cleaner and zero-alloc: test cand_syntax_ids and flip surviving IDs in a
     * single linear pass! Since cand_syntax_ids is sorted by ascending ID, we can
     * mask every gap [prev_id .. next_valid_id - 1] in O(vocab_size + num_cand)! */
    uint32_t cursor = 0;
    for (uint32_t ci = 0; ci < f->num_cand_syntax; ci++) {
        uint32_t id = f->cand_syntax_ids[ci];
        if (keep_esc && f->escape_id >= cursor && f->escape_id < id) {
            for (uint32_t j = cursor; j < f->escape_id; j++) logits[j] = -INFINITY;
            logits[f->escape_id] = esc_logit;
            allowed++;
            cursor = f->escape_id + 1u;
            keep_esc = 0;
        }
        for (uint32_t j = cursor; j < id; j++) logits[j] = -INFINITY;

        fsm_sim_t ts = base_sim;
        if (sim_step_token(&ts, f, id, f->cand_bytes + f->cand_off[ci], (int)f->cand_len[ci])) {
            allowed++;
        } else {
            logits[id] = -INFINITY;
        }
        cursor = id + 1u;
    }
    if (keep_esc && f->escape_id >= cursor) {
        for (uint32_t j = cursor; j < f->escape_id; j++) logits[j] = -INFINITY;
        logits[f->escape_id] = esc_logit;
        allowed++;
        cursor = f->escape_id + 1u;
    }
    for (uint32_t j = cursor; j < f->vocab_size; j++) logits[j] = -INFINITY;

    /* Dead-state safety net (should never happen on a normal vocab) */
    if (allowed == 0) {
        uint32_t fb = (f->state == FSM_ESCAPE_STR) ? f->escape_id :
                      (f->state == FSM_CALL_CLOSE) ? f->efc_id : f->eos_id;
        if (fb < f->vocab_size) {
            logits[fb] = 0.0f;
            allowed = 1;
        }
    }
    return allowed;
}

void fsm_advance(biscuit_fsm_t *f, uint32_t token_id) {
    if (token_id >= f->vocab_size) return;
    uint8_t buf[128];
    int blen = 0;
    if (!(f->tok->pieces[token_id].flags & 1u)) {
        blen = tok_piece_to_ascii_bytes(f->tok, token_id, buf, (int)sizeof(buf));
        if (blen < 0) blen = 0;
    }
    fsm_sim_t s;
    sim_from_fsm(&s, f);
    if (sim_step_token(&s, f, token_id, buf, blen)) {
        sim_to_fsm(f, &s);
    }
}

int fsm_should_stop(const biscuit_fsm_t *f) {
    return f->state == FSM_DONE;
}

const char *fsm_state_name(const biscuit_fsm_t *f) {
    switch (f->state) {
        case FSM_FREE:        return "FREE";
        case FSM_CALL_PREFIX: return "CALL_PREFIX";
        case FSM_TOOL_NAME:   return "TOOL_NAME";
        case FSM_ARG_KEY:     return "ARG_KEY";
        case FSM_ARG_VAL:     return "ARG_VAL";
        case FSM_ESCAPE_STR:  return "ESCAPE_STR";
        case FSM_CALL_CLOSE:  return "CALL_CLOSE";
        case FSM_DONE:        return "DONE";
        default:              return "FREE";
    }
}
