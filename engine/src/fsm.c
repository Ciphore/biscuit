#include "fsm.h"

#include <ctype.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

#define LEGACY_TOOL_COUNT 6
#define TOOL_COUNT 7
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
    },
    {
        "web_search", 1,
        {
            { "query", ARG_STR_FREE, 1, 0, {0} }
        }
    },
    {
        "translate", 3,
        {
            { "text",        ARG_STR_FREE, 1, 0, {0} },
            { "target_lang", ARG_STR_TZ,   1, 0, {0} },
            { "source_lang", ARG_STR_TZ,   0, 0, {0} }
        }
    }
};

static uint32_t default_tool_format_for_arch(uint32_t arch_type) {
    if (arch_type == BSCT_ARCH_GEMMA3) return FSM_FMT_GEMMA_FG;
    if (arch_type == BSCT_ARCH_QWEN3)  return FSM_FMT_QWEN3_JSON;
#if defined(BSCT_ARCH_QWEN3_5)
    if (arch_type == BSCT_ARCH_QWEN3_5) return FSM_FMT_QWEN3_5_XML;
#elif defined(BSCT_ARCH_QWEN35)
    if (arch_type == BSCT_ARCH_QWEN35) return FSM_FMT_QWEN3_5_XML;
#else
    if (arch_type == 2u) return FSM_FMT_QWEN3_5_XML;
#endif
    return FSM_FMT_QWEN3_JSON;
}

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

enum {
    Q3_NONE = 0,
    Q3_OPEN_BRACE,
    Q3_NAME_KEY,
    Q3_NAME_COLON,
    Q3_NAME_QUOTE,
    Q3_AFTER_NAME,
    Q3_ARGS_KEY,
    Q3_ARGS_COLON,
    Q3_ARGS_BRACE,
    Q3_ARG_COLON,
    Q3_VAL_START,
    Q3_OUTER_CLOSE,
    Q3_BEFORE_TC_END
};

enum {
    X_NONE = 0,
    X_OPEN_FUNC,
    X_AFTER_FUNC_GT,
    X_TAG_OPEN,
    X_PARAM_TAG,
    X_PARAM_NAME,
    X_FUNC_CLOSE_TAG,
    X_VAL_NL,
    X_VAL_NUM,
    X_VAL_BODY,
    X_PARAM_CLOSE,
    X_BEFORE_TC_END
};

static int is_valid_esc_char_fmt(arg_kind_t kind, uint8_t c, uint32_t tool_format) {
    if (c < 0x20u || c == 0x7Fu) return 0;
    if (c == '<' || c == '>' || c == '{' || c == '}') return 0;
    if (tool_format == FSM_FMT_QWEN3_JSON && (c == '"' || c == '\\')) return 0;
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

static int is_valid_esc_char(arg_kind_t kind, uint8_t c) {
    return is_valid_esc_char_fmt(kind, c, FSM_FMT_GEMMA_FG);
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

static int is_syntax_candidate_fmt(const uint8_t *b, int len, uint32_t tool_format) {
    if (len <= 0 || len > 40) return 0;
    if (tool_format == FSM_FMT_QWEN3_5_XML) {
        for (int i = 0; i < len; i++) {
            uint8_t c = b[i];
            if (!(isalnum(c) || c == '_' || c == '<' || c == '>' ||
                  c == '/' || c == '=' || c == '.' || c == '\n')) {
                return 0;
            }
        }
        if (len == 1) return 1;
        int all_digits_or_dot = 1;
        for (int i = 0; i < len; i++) {
            if (!(isdigit(b[i]) || b[i] == '.')) { all_digits_or_dot = 0; break; }
        }
        if (all_digits_or_dot && len <= 5) return 1;
        int all_punct_ws = 1;
        for (int i = 0; i < len; i++) {
            uint8_t c = b[i];
            if (!(c == '<' || c == '>' || c == '/' || c == '=' || c == '\n')) {
                all_punct_ws = 0; break;
            }
        }
        if (all_punct_ws && len <= 8) return 1;
        static const char *kXmlTerminals[] = {
            "\n<function=", "<function=",
            "set_ring_light>\n", "get_device_telemetry>\n", "get_weather>\n",
            "calculate>\n", "get_time>\n", "web_search>\n", "translate>\n",
            "<parameter=brightness>\n", "<parameter=color>\n",
            "<parameter=direction>\n", "<parameter=pattern>\n",
            "<parameter=speed>\n", "<parameter=location>\n",
            "<parameter=units>\n", "<parameter=expression>\n",
            "<parameter=timezone>\n", "<parameter=query>\n",
            "<parameter=text>\n", "<parameter=target_lang>\n",
            "<parameter=source_lang>\n",
            "\n</parameter>\n", "</parameter>\n",
            ">\n</function>\n", "></function>\n", "></parameter>\n",
            "</function>\n",
            "clockwise", "counterclockwise",
            "solid", "spin", "comet", "chase", "breathe", "pulse", "wave", "aurora", "rainbow",
            "celsius", "fahrenheit",
            NULL
        };
        for (int k = 0; kXmlTerminals[k]; k++) {
            if (str_contains_substr(kXmlTerminals[k], b, len)) return 1;
        }
        return 0;
    }
    if (tool_format == FSM_FMT_QWEN3_JSON) {
        for (int i = 0; i < len; i++) {
            uint8_t c = b[i];
            if (!(isalnum(c) || c == '_' || c == ':' || c == '{' || c == '}' ||
                  c == ',' || c == '.' || c == '"' || c == ' ' || c == '\n')) {
                return 0;
            }
        }
        if (len == 1) return 1;
        int all_digits_or_dot = 1;
        for (int i = 0; i < len; i++) {
            if (!(isdigit(b[i]) || b[i] == '.')) { all_digits_or_dot = 0; break; }
        }
        if (all_digits_or_dot && len <= 5) return 1;
        int all_punct_ws = 1;
        for (int i = 0; i < len; i++) {
            uint8_t c = b[i];
            if (!(c == '{' || c == '}' || c == '"' || c == ':' || c == ',' || c == ' ' || c == '\n')) {
                all_punct_ws = 0; break;
            }
        }
        if (all_punct_ws && len <= 8) return 1;
        static const char *kQ3Terminals[] = {
            "\n{\"name\": \"set_ring_light\", \"arguments\": {",
            "\n{\"name\": \"get_device_telemetry\", \"arguments\": {}}",
            "\n{\"name\": \"get_weather\", \"arguments\": {",
            "\n{\"name\": \"calculate\", \"arguments\": {",
            "\n{\"name\": \"get_time\", \"arguments\": {",
            "\n{\"name\": \"web_search\", \"arguments\": {",
            "{\"name\":\"set_ring_light\",\"arguments\":{",
            "{\"name\":\"get_device_telemetry\",\"arguments\":{}}",
            "{\"name\":\"get_weather\",\"arguments\":{",
            "{\"name\":\"calculate\",\"arguments\":{",
            "{\"name\":\"get_time\",\"arguments\":{",
            "{\"name\":\"web_search\",\"arguments\":{",
            ", \"brightness\": ", ", \"color\": \"", ", \"direction\": \"",
            ", \"pattern\": \"", ", \"speed\": ", ", \"location\": \"",
            ", \"units\": \"", ", \"expression\": \"", ", \"timezone\": \"",
            ", \"query\": \"",
            ",\"brightness\":", ",\"color\":\"", ",\"direction\":\"",
            ",\"pattern\":\"", ",\"speed\":", ",\"location\":\"",
            ",\"units\":\"", ",\"expression\":\"", ",\"timezone\":\"",
            ",\"query\":\"",
            "\"brightness\": ", "\"color\": \"", "\"direction\": \"",
            "\"pattern\": \"", "\"speed\": ", "\"location\": \"",
            "\"units\": \"", "\"expression\": \"", "\"timezone\": \"",
            "\"query\": \"",
            "clockwise", "counterclockwise",
            "solid", "spin", "comet", "chase", "breathe", "pulse", "wave", "aurora", "rainbow",
            "celsius", "fahrenheit",
            NULL
        };
        for (int k = 0; kQ3Terminals[k]; k++) {
            if (str_contains_substr(kQ3Terminals[k], b, len)) return 1;
        }
        return 0;
    }

    /* All bytes must belong to the structured Gemma grammar alphabet. */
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
        "call:web_search{query:",
        ",brightness:", ",color:", ",direction:", ",pattern:", ",speed:", ",units:", ",location:", ",query:",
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
    uint8_t     q3_phase;
    uint8_t     q3_ws;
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
    s->q3_phase = f->q3_phase;
    s->q3_ws = f->q3_ws;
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
    f->q3_phase = s->q3_phase;
    f->q3_ws = s->q3_ws;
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
                for (int t = 0; t < LEGACY_TOOL_COUNT; t++) {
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
            for (int t = 0; t < LEGACY_TOOL_COUNT; t++) {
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
    if (s->esc_len <= 0) return 0;
    for (int i = 0; i < s->esc_len; i++) {
        if (s->esc_buf[i] != ' ') return 1;
    }
    return 0;
}

static int sim_step_char_q3(fsm_sim_t *s, uint8_t ch) {
    if (s->call_len + 1 >= FSM_CALL_BUF_CAP) return 0;

    switch (s->state) {
        case FSM_CALL_PREFIX: {
            switch (s->q3_phase) {
                case Q3_OPEN_BRACE:
                    if ((ch == '\n' || ch == ' ') && !s->q3_ws) { s->q3_ws = 1; s->call_buf[s->call_len++] = (char)ch; return 1; }
                    if (ch == '{') { s->q3_phase = Q3_NAME_KEY; s->q3_ws = 0; s->esc_len = 0; s->call_buf[s->call_len++] = (char)ch; return 1; }
                    return 0;
                case Q3_NAME_KEY: {
                    static const char kNameKey[] = "\"name\"";
                    if (s->esc_len == 0 && ch == ' ' && !s->q3_ws) { s->q3_ws = 1; s->call_buf[s->call_len++] = (char)ch; return 1; }
                    if (s->esc_len < 6 && ch == (uint8_t)kNameKey[s->esc_len]) {
                        s->esc_len++;
                        s->call_buf[s->call_len++] = (char)ch;
                        if (s->esc_len == 6) { s->q3_phase = Q3_NAME_COLON; s->q3_ws = 0; s->esc_len = 0; }
                        return 1;
                    }
                    return 0;
                }
                case Q3_NAME_COLON:
                    if (ch == ' ' && !s->q3_ws) { s->q3_ws = 1; s->call_buf[s->call_len++] = (char)ch; return 1; }
                    if (ch == ':') { s->q3_phase = Q3_NAME_QUOTE; s->q3_ws = 0; s->call_buf[s->call_len++] = (char)ch; return 1; }
                    return 0;
                case Q3_NAME_QUOTE:
                    if (ch == ' ' && !s->q3_ws) { s->q3_ws = 1; s->call_buf[s->call_len++] = (char)ch; return 1; }
                    if (ch == '"') { s->state = FSM_TOOL_NAME; s->q3_phase = Q3_NONE; s->q3_ws = 0; s->esc_len = 0; s->call_buf[s->call_len++] = (char)ch; return 1; }
                    return 0;
                case Q3_AFTER_NAME:
                    if (ch == ' ' && !s->q3_ws) { s->q3_ws = 1; s->call_buf[s->call_len++] = (char)ch; return 1; }
                    if (ch == ',') { s->q3_phase = Q3_ARGS_KEY; s->q3_ws = 0; s->esc_len = 0; s->call_buf[s->call_len++] = (char)ch; return 1; }
                    return 0;
                case Q3_ARGS_KEY: {
                    static const char kArgsKey[] = "\"arguments\"";
                    if (s->esc_len == 0 && ch == ' ' && !s->q3_ws) { s->q3_ws = 1; s->call_buf[s->call_len++] = (char)ch; return 1; }
                    if (s->esc_len < 11 && ch == (uint8_t)kArgsKey[s->esc_len]) {
                        s->esc_len++;
                        s->call_buf[s->call_len++] = (char)ch;
                        if (s->esc_len == 11) { s->q3_phase = Q3_ARGS_COLON; s->q3_ws = 0; s->esc_len = 0; }
                        return 1;
                    }
                    return 0;
                }
                case Q3_ARGS_COLON:
                    if (ch == ' ' && !s->q3_ws) { s->q3_ws = 1; s->call_buf[s->call_len++] = (char)ch; return 1; }
                    if (ch == ':') { s->q3_phase = Q3_ARGS_BRACE; s->q3_ws = 0; s->call_buf[s->call_len++] = (char)ch; return 1; }
                    return 0;
                case Q3_ARGS_BRACE:
                    if (ch == ' ' && !s->q3_ws) { s->q3_ws = 1; s->call_buf[s->call_len++] = (char)ch; return 1; }
                    if (ch == '{') {
                        s->state = FSM_ARG_KEY;
                        s->q3_phase = Q3_NONE;
                        s->q3_ws = 0;
                        s->used_keys = 0;
                        s->key_idx = -1;
                        s->after_comma = 0;
                        s->after_val = 0;
                        s->esc_len = 0;
                        s->call_buf[s->call_len++] = (char)ch;
                        return 1;
                    }
                    return 0;
                case Q3_OUTER_CLOSE:
                    if (ch == ' ' && !s->q3_ws) { s->q3_ws = 1; s->call_buf[s->call_len++] = (char)ch; return 1; }
                    if (ch == '}') {
                        s->state = FSM_CALL_CLOSE;
                        s->q3_phase = Q3_BEFORE_TC_END;
                        s->q3_ws = 0;
                        s->call_buf[s->call_len++] = (char)ch;
                        return 1;
                    }
                    return 0;
                default:
                    return 0;
            }
        }
        case FSM_TOOL_NAME: {
            if (s->esc_len + 1 >= 64) return 0;
            if (ch == '"') {
                for (int t = 0; t < LEGACY_TOOL_COUNT; t++) {
                    if ((int)strlen(kTools[t].name) == s->esc_len &&
                        memcmp(kTools[t].name, s->esc_buf, (size_t)s->esc_len) == 0) {
                        s->tool_idx = t;
                        s->state = FSM_CALL_PREFIX;
                        s->q3_phase = Q3_AFTER_NAME;
                        s->q3_ws = 0;
                        s->esc_len = 0;
                        s->call_buf[s->call_len++] = (char)ch;
                        return 1;
                    }
                }
                return 0;
            }
            s->esc_buf[s->esc_len++] = (char)ch;
            int any = 0;
            for (int t = 0; t < LEGACY_TOOL_COUNT; t++) {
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
            if (s->q3_phase == Q3_ARG_COLON) {
                if (ch == ' ' && !s->q3_ws) { s->q3_ws = 1; s->call_buf[s->call_len++] = (char)ch; return 1; }
                if (ch == ':') {
                    s->state = FSM_ARG_VAL;
                    s->q3_phase = Q3_VAL_START;
                    s->q3_ws = 0;
                    s->esc_len = 0;
                    s->in_escape = 0;
                    s->num_started = 0;
                    s->num_has_dot = 0;
                    s->num_after_dot = 0;
                    s->num_len = 0;
                    s->call_buf[s->call_len++] = (char)ch;
                    return 1;
                }
                return 0;
            }
            if (s->esc_len == 0) {
                if (ch == ' ' && !s->q3_ws) { s->q3_ws = 1; s->call_buf[s->call_len++] = (char)ch; return 1; }
                if (ch == '}') {
                    if (s->after_comma) return 0;
                    if (!required_satisfied(s->tool_idx, s->used_keys)) return 0;
                    s->call_buf[s->call_len++] = (char)ch;
                    s->state = FSM_CALL_PREFIX;
                    s->q3_phase = Q3_OUTER_CLOSE;
                    s->q3_ws = 0;
                    return 1;
                }
                if (ch == ',' && s->after_val) {
                    if (!has_unused_keys(s->tool_idx, s->used_keys)) return 0;
                    s->after_val = 0;
                    s->after_comma = 1;
                    s->q3_ws = 0;
                    s->call_buf[s->call_len++] = (char)ch;
                    return 1;
                }
                if (ch == '"' && !s->after_val) {
                    s->esc_buf[0] = '"';
                    s->esc_len = 1;
                    s->q3_ws = 0;
                    s->call_buf[s->call_len++] = (char)ch;
                    return 1;
                }
                return 0;
            }
            /* Inside quoted key name: esc_buf[0] == '"' */
            if (ch == '"') {
                int klen = s->esc_len - 1;
                for (int k = 0; k < tg->num_args; k++) {
                    if (s->used_keys & (1u << k)) continue;
                    if ((int)strlen(tg->args[k].name) == klen &&
                        memcmp(tg->args[k].name, s->esc_buf + 1, (size_t)klen) == 0) {
                        s->key_idx = k;
                        s->used_keys |= (1u << k);
                        s->after_comma = 0;
                        s->esc_len = 0;
                        s->q3_ws = 0;
                        s->q3_phase = Q3_ARG_COLON;
                        s->call_buf[s->call_len++] = (char)ch;
                        return 1;
                    }
                }
                return 0;
            }
            if (s->esc_len + 1 >= 32) return 0;
            s->esc_buf[s->esc_len++] = (char)ch;
            int klen = s->esc_len - 1;
            int any = 0;
            for (int k = 0; k < tg->num_args; k++) {
                if (s->used_keys & (1u << k)) continue;
                if (klen <= (int)strlen(tg->args[k].name) &&
                    memcmp(tg->args[k].name, s->esc_buf + 1, (size_t)klen) == 0) {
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
            if (s->q3_phase == Q3_VAL_START) {
                if (ch == ' ' && !s->q3_ws) { s->q3_ws = 1; s->call_buf[s->call_len++] = (char)ch; return 1; }
                if (as->kind == ARG_INT_BRIGHT || as->kind == ARG_FLT_SPEED) {
                    if (isdigit(ch)) {
                        s->num_buf[0] = (char)ch;
                        s->num_len = 1;
                        if (!num_prefix_possible(as->kind, s->num_buf, s->num_len)) return 0;
                        s->num_started = 1;
                        s->q3_phase = Q3_NONE;
                        s->q3_ws = 0;
                        s->call_buf[s->call_len++] = (char)ch;
                        return 1;
                    }
                    return 0;
                }
                if (ch == '"') {
                    s->state = FSM_ESCAPE_STR;
                    s->in_escape = 1;
                    s->esc_len = 0;
                    s->q3_phase = Q3_NONE;
                    s->q3_ws = 0;
                    s->call_buf[s->call_len++] = (char)ch;
                    return 1;
                }
                return 0;
            }
            /* Inside numeric value */
            if (!s->q3_ws && (isdigit(ch) || (as->kind == ARG_FLT_SPEED && ch == '.'))) {
                if (s->num_len + 1 >= 16) return 0;
                s->num_buf[s->num_len++] = (char)ch;
                if (!num_prefix_possible(as->kind, s->num_buf, s->num_len)) return 0;
                s->num_started = 1;
                if (ch == '.') s->num_has_dot = 1;
                else if (s->num_has_dot) s->num_after_dot = 1;
                s->call_buf[s->call_len++] = (char)ch;
                return 1;
            }
            if (ch == ' ' && !s->q3_ws && num_is_complete_valid(as->kind, s->num_buf, s->num_len)) {
                s->q3_ws = 1;
                s->call_buf[s->call_len++] = (char)ch;
                return 1;
            }
            if ((ch == ',' || ch == '}') && num_is_complete_valid(as->kind, s->num_buf, s->num_len)) {
                s->key_idx = -1;
                s->esc_len = 0;
                s->q3_ws = 0;
                s->call_buf[s->call_len++] = (char)ch;
                if (ch == ',') {
                    if (!has_unused_keys(s->tool_idx, s->used_keys)) return 0;
                    s->state = FSM_ARG_KEY;
                    s->q3_phase = Q3_NONE;
                    s->after_comma = 1;
                    s->after_val = 0;
                    return 1;
                } else {
                    if (!required_satisfied(s->tool_idx, s->used_keys)) return 0;
                    s->state = FSM_CALL_PREFIX;
                    s->q3_phase = Q3_OUTER_CLOSE;
                    return 1;
                }
            }
            return 0;
        }
        case FSM_ESCAPE_STR: {
            const tool_arg_spec_t *as = &kTools[s->tool_idx].args[s->key_idx];
            if (ch == '"') {
                if (!sim_can_close_escape(s)) return 0;
                s->in_escape = 0;
                s->esc_len = 0;
                s->key_idx = -1;
                s->after_val = 1;
                s->after_comma = 0;
                s->q3_ws = 0;
                s->q3_phase = Q3_NONE;
                s->state = FSM_ARG_KEY;
                s->call_buf[s->call_len++] = (char)ch;
                return 1;
            }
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
                if (!is_valid_esc_char_fmt(as->kind, ch, FSM_FMT_QWEN3_JSON)) return 0;
                s->esc_buf[s->esc_len++] = (char)ch;
                s->call_buf[s->call_len++] = (char)ch;
                return 1;
            }
        }
        case FSM_CALL_CLOSE:
            if (s->q3_phase == Q3_BEFORE_TC_END && ch == '\n' && !s->q3_ws) {
                s->q3_ws = 1;
                s->call_buf[s->call_len++] = (char)ch;
                return 1;
            }
            return 0;
        case FSM_FREE:
        case FSM_DONE:
        default:
            return 0;
    }
}

static int sim_step_char_xml(fsm_sim_t *s, uint8_t ch) {
    if (s->call_len + 1 >= FSM_CALL_BUF_CAP) return 0;

    static const char kOpenFunc[]   = "<function=";
    static const char kParamOpen[]  = "<parameter=";
    static const char kFuncClose[]  = "</function>";
    static const char kParamClose[] = "</parameter>\n";

    switch (s->state) {
        case FSM_CALL_PREFIX: {
            if (s->q3_phase != X_OPEN_FUNC) return 0;
            if (s->esc_len == 0 && ch == '\n' && !s->q3_ws) {
                s->q3_ws = 1;
                s->call_buf[s->call_len++] = (char)ch;
                return 1;
            }
            if (s->esc_len < 10 && ch == (uint8_t)kOpenFunc[s->esc_len]) {
                s->esc_len++;
                s->call_buf[s->call_len++] = (char)ch;
                if (s->esc_len == 10) {
                    s->state = FSM_TOOL_NAME;
                    s->q3_phase = X_NONE;
                    s->q3_ws = 0;
                    s->esc_len = 0;
                }
                return 1;
            }
            return 0;
        }
        case FSM_TOOL_NAME: {
            if (s->esc_len + 1 >= 64) return 0;
            if (ch == '>') {
                for (int t = 0; t < TOOL_COUNT; t++) {
                    if ((int)strlen(kTools[t].name) == s->esc_len &&
                        memcmp(kTools[t].name, s->esc_buf, (size_t)s->esc_len) == 0) {
                        s->tool_idx = t;
                        s->used_keys = 0;
                        s->key_idx = -1;
                        s->after_comma = 0;
                        s->after_val = 0;
                        s->esc_len = 0;
                        s->q3_ws = 0;
                        s->q3_phase = X_AFTER_FUNC_GT;
                        s->state = FSM_ARG_KEY;
                        s->call_buf[s->call_len++] = (char)ch;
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
            switch (s->q3_phase) {
                case X_AFTER_FUNC_GT:
                    if (ch == '\n') {
                        s->q3_phase = X_TAG_OPEN;
                        s->esc_len = 0;
                        s->q3_ws = 0;
                        s->call_buf[s->call_len++] = (char)ch;
                        return 1;
                    }
                    return 0;
                case X_TAG_OPEN:
                    if (s->esc_len == 0 && ch == '<') {
                        if (!has_unused_keys(s->tool_idx, s->used_keys) &&
                            !required_satisfied(s->tool_idx, s->used_keys)) {
                            return 0;
                        }
                        s->esc_buf[0] = '<';
                        s->esc_len = 1;
                        s->call_buf[s->call_len++] = (char)ch;
                        return 1;
                    }
                    if (s->esc_len == 1 && ch == 'p') {
                        if (!has_unused_keys(s->tool_idx, s->used_keys)) return 0;
                        s->esc_buf[1] = 'p';
                        s->esc_len = 2;
                        s->q3_phase = X_PARAM_TAG;
                        s->call_buf[s->call_len++] = (char)ch;
                        return 1;
                    }
                    if (s->esc_len == 1 && ch == '/') {
                        if (!required_satisfied(s->tool_idx, s->used_keys)) return 0;
                        s->esc_buf[1] = '/';
                        s->esc_len = 2;
                        s->q3_phase = X_FUNC_CLOSE_TAG;
                        s->call_buf[s->call_len++] = (char)ch;
                        return 1;
                    }
                    return 0;
                case X_PARAM_TAG:
                    if (s->esc_len < 11 && ch == (uint8_t)kParamOpen[s->esc_len]) {
                        s->esc_buf[s->esc_len++] = (char)ch;
                        s->call_buf[s->call_len++] = (char)ch;
                        if (s->esc_len == 11) {
                            s->q3_phase = X_PARAM_NAME;
                            s->esc_len = 0;
                        }
                        return 1;
                    }
                    return 0;
                case X_PARAM_NAME:
                    if (ch == '>') {
                        for (int k = 0; k < tg->num_args; k++) {
                            if (s->used_keys & (1u << k)) continue;
                            if ((int)strlen(tg->args[k].name) == s->esc_len &&
                                memcmp(tg->args[k].name, s->esc_buf, (size_t)s->esc_len) == 0) {
                                s->key_idx = k;
                                s->used_keys |= (1u << k);
                                s->esc_len = 0;
                                s->in_escape = 0;
                                s->num_started = 0;
                                s->num_has_dot = 0;
                                s->num_after_dot = 0;
                                s->num_len = 0;
                                s->q3_ws = 0;
                                s->q3_phase = X_VAL_NL;
                                s->state = FSM_ARG_VAL;
                                s->call_buf[s->call_len++] = (char)ch;
                                return 1;
                            }
                        }
                        return 0;
                    }
                    if (s->esc_len + 1 >= 32) return 0;
                    s->esc_buf[s->esc_len++] = (char)ch;
                    {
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
                    }
                    s->call_buf[s->call_len++] = (char)ch;
                    return 1;
                case X_PARAM_CLOSE:
                    if (s->esc_len < 13 && ch == (uint8_t)kParamClose[s->esc_len]) {
                        s->esc_buf[s->esc_len++] = (char)ch;
                        s->call_buf[s->call_len++] = (char)ch;
                        if (s->esc_len == 13) {
                            s->esc_len = 0;
                            s->q3_ws = 0;
                            s->q3_phase = X_TAG_OPEN;
                        }
                        return 1;
                    }
                    return 0;
                case X_FUNC_CLOSE_TAG:
                    if (s->esc_len < 11 && ch == (uint8_t)kFuncClose[s->esc_len]) {
                        s->esc_buf[s->esc_len++] = (char)ch;
                        s->call_buf[s->call_len++] = (char)ch;
                        if (s->esc_len == 11) {
                            s->esc_len = 0;
                            s->q3_ws = 0;
                            s->q3_phase = X_BEFORE_TC_END;
                            s->state = FSM_CALL_CLOSE;
                        }
                        return 1;
                    }
                    return 0;
                default:
                    return 0;
            }
        }
        case FSM_ARG_VAL: {
            const tool_arg_spec_t *as = &kTools[s->tool_idx].args[s->key_idx];
            if (s->q3_phase == X_VAL_NL) {
                if (ch != '\n') return 0;
                s->call_buf[s->call_len++] = (char)ch;
                s->q3_ws = 0;
                if (as->kind == ARG_INT_BRIGHT || as->kind == ARG_FLT_SPEED) {
                    s->q3_phase = X_VAL_NUM;
                    s->num_started = 0;
                    s->num_has_dot = 0;
                    s->num_after_dot = 0;
                    s->num_len = 0;
                } else {
                    s->state = FSM_ESCAPE_STR;
                    s->in_escape = 1;
                    s->esc_len = 0;
                    s->q3_phase = X_VAL_BODY;
                }
                return 1;
            }
            if (s->q3_phase == X_VAL_NUM) {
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
                if (ch == '\n' && num_is_complete_valid(as->kind, s->num_buf, s->num_len)) {
                    s->key_idx = -1;
                    s->esc_len = 0;
                    s->after_val = 1;
                    s->after_comma = 0;
                    s->q3_ws = 0;
                    s->q3_phase = X_PARAM_CLOSE;
                    s->state = FSM_ARG_KEY;
                    s->call_buf[s->call_len++] = (char)ch;
                    return 1;
                }
            }
            return 0;
        }
        case FSM_ESCAPE_STR: {
            const tool_arg_spec_t *as = &kTools[s->tool_idx].args[s->key_idx];
            if (ch == '\n') {
                if (!sim_can_close_escape(s)) return 0;
                s->in_escape = 0;
                s->esc_len = 0;
                s->key_idx = -1;
                s->after_val = 1;
                s->after_comma = 0;
                s->q3_ws = 0;
                s->q3_phase = X_PARAM_CLOSE;
                s->state = FSM_ARG_KEY;
                s->call_buf[s->call_len++] = (char)ch;
                return 1;
            }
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
                int max_len = (as->kind == ARG_STR_TZ) ? 64 : 120;
                if (s->esc_len >= max_len) return 0;
                if (!is_valid_esc_char_fmt(as->kind, ch, FSM_FMT_QWEN3_5_XML)) return 0;
                s->esc_buf[s->esc_len++] = (char)ch;
                s->call_buf[s->call_len++] = (char)ch;
                return 1;
            }
        }
        case FSM_CALL_CLOSE:
            if (s->q3_phase == X_BEFORE_TC_END && ch == '\n' && !s->q3_ws) {
                s->q3_ws = 1;
                s->call_buf[s->call_len++] = (char)ch;
                return 1;
            }
            return 0;
        case FSM_FREE:
        case FSM_DONE:
        default:
            return 0;
    }
}

static int sim_step_token(fsm_sim_t *s, const biscuit_fsm_t *f, uint32_t id, const uint8_t *bytes, int blen) {
    if (f->tool_format == FSM_FMT_QWEN3_5_XML) {
        if (s->state == FSM_FREE) {
            if (f->allow_think && f->in_think) {
                if (id == f->think_end_id) return 1;
                if (id == f->think_start_id || id == f->tc_start_id) return 0;
                return bs_get(f->bs_free_allowed, id);
            }
            if (f->allow_think && id == f->think_start_id) return 1;
            if (id == f->tc_start_id) {
                s->state = FSM_CALL_PREFIX;
                s->q3_phase = X_OPEN_FUNC;
                s->q3_ws = 0;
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
            if (id == f->tc_end_id) {
                s->state = FSM_DONE;
                s->q3_phase = X_NONE;
                s->q3_ws = 0;
                return 1;
            }
            if (f->tok->pieces[id].flags & 1u) return 0;
            if (blen <= 0) return 0;
            for (int i = 0; i < blen; i++) {
                if (!sim_step_char_xml(s, bytes[i])) return 0;
            }
            return 1;
        }
        if (s->state == FSM_DONE) {
            return id == f->im_end_id || id == f->eos_id || id == f->tr_start_id;
        }
        if (f->tok->pieces[id].flags & 1u) return 0;
        if (blen <= 0) return 0;
        for (int i = 0; i < blen; i++) {
            if (!sim_step_char_xml(s, bytes[i])) return 0;
        }
        return 1;
    }

    if (f->tool_format == FSM_FMT_QWEN3_JSON) {
        if (s->state == FSM_FREE) {
            if (f->allow_think && f->in_think) {
                if (id == f->think_end_id) return 1;
                if (id == f->think_start_id || id == f->tc_start_id) return 0;
                return bs_get(f->bs_free_allowed, id);
            }
            if (f->allow_think && id == f->think_start_id) return 1;
            if (id == f->tc_start_id) {
                s->state = FSM_CALL_PREFIX;
                s->q3_phase = Q3_OPEN_BRACE;
                s->q3_ws = 0;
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
            if (id == f->tc_end_id) {
                s->state = FSM_DONE;
                s->q3_phase = Q3_NONE;
                s->q3_ws = 0;
                return 1;
            }
            if (f->tok->pieces[id].flags & 1u) return 0;
            if (blen <= 0) return 0;
            for (int i = 0; i < blen; i++) {
                if (!sim_step_char_q3(s, bytes[i])) return 0;
            }
            return 1;
        }
        if (s->state == FSM_DONE) {
            return id == f->im_end_id || id == f->eos_id || id == f->tr_start_id;
        }
        if (f->tok->pieces[id].flags & 1u) return 0;
        if (blen <= 0) return 0;
        for (int i = 0; i < blen; i++) {
            if (!sim_step_char_q3(s, bytes[i])) return 0;
        }
        return 1;
    }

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

int fsm_init_fmt(
    biscuit_fsm_t *f,
    const tokenizer_t *tok,
    const bsct_header_t *hdr,
    uint32_t tool_format,
    int allow_think
) {
    memset(f, 0, sizeof(*f));
    f->tok = tok;
    f->arch_type = hdr->arch_type;
    f->tool_format = (tool_format <= FSM_FMT_QWEN3_5_XML)
        ? tool_format
        : default_tool_format_for_arch(hdr->arch_type);
    f->allow_think = (allow_think && f->tool_format != FSM_FMT_GEMMA_FG) ? 1 : 0;
    f->max_call_tokens = FSM_DEFAULT_MAX_CALL_TOKENS;
    f->vocab_size = hdr->vocab_size;
    f->sfc_id = hdr->sfc_id;
    f->efc_id = hdr->efc_id;
    f->sfr_id = hdr->sfr_id;
    f->efr_id = hdr->efr_id;
    f->sfd_id = hdr->sfd_id;
    f->efd_id = hdr->efd_id;
    f->escape_id = hdr->escape_id;
    f->im_start_id = hdr->im_start_id;
    f->im_end_id = hdr->im_end_id;
    f->think_start_id = hdr->think_start_id;
    f->think_end_id = hdr->think_end_id;
    f->tc_start_id = hdr->tc_start_id;
    f->tc_end_id = hdr->tc_end_id;
    f->tr_start_id = hdr->tr_start_id;
    f->tr_end_id = hdr->tr_end_id;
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
    uint32_t qcap = 256;
    size_t   bytes_cap = 16384;
    f->cand_syntax_ids = (uint32_t *)malloc(syn_cap * sizeof(uint32_t));
    f->cand_off        = (uint32_t *)malloc(syn_cap * sizeof(uint32_t));
    f->cand_len        = (uint16_t *)malloc(syn_cap * sizeof(uint16_t));
    f->cand_bytes      = (uint8_t *)malloc(bytes_cap);
    int is_qwen = (f->tool_format != FSM_FMT_GEMMA_FG);
    uint8_t close_ch = (f->tool_format == FSM_FMT_QWEN3_5_XML) ? (uint8_t)'\n' : (uint8_t)'"';
    if (is_qwen) {
        f->quote_ids = (uint32_t *)malloc(qcap * sizeof(uint32_t));
        if (!f->quote_ids) { fsm_free(f); return -1; }
    }
    if (!f->cand_syntax_ids || !f->cand_off || !f->cand_len || !f->cand_bytes) {
        fsm_free(f);
        return -1;
    }

    uint8_t buf[128];
    for (uint32_t id = 0; id < f->vocab_size; id++) {
        const tok_piece_t *pc = &tok->pieces[id];
        int is_atomic = (pc->flags & 1u) != 0;

        if (is_qwen) {
            /* FREE mode: allow normal tokens + <tool_call> + <|im_end|> + eos.
             * Explicitly mask <think>, </think>, </tool_call>, <tool_response>, <|im_start|>, etc.
             * When allow_think is enabled, fsm_apply_mask dynamically opens <think>/<\/think>. */
            if (id == f->tc_start_id || id == f->im_end_id || id == f->eos_id) {
                bs_set(f->bs_free_allowed, id);
            } else if (!is_atomic && id != f->think_start_id && id != f->think_end_id &&
                       id != f->tc_end_id && id != f->tr_start_id && id != f->tr_end_id &&
                       id != f->im_start_id) {
                bs_set(f->bs_free_allowed, id);
            }
        } else {
            /* Gemma-3 FREE mode: allow normal tokens + <start_function_call> + <eos> + <end_of_turn>. */
            if (id == f->sfc_id || id == f->eos_id || id == f->eot_id) {
                bs_set(f->bs_free_allowed, id);
            } else if (!is_atomic && id != f->pad_id && id != f->bos_id && id != f->unk_id) {
                bs_set(f->bs_free_allowed, id);
            }
        }

        if (is_atomic) continue;

        int blen = tok_piece_to_ascii_bytes(tok, id, buf, (int)sizeof(buf));
        if (blen <= 0) continue;

        if (is_qwen && memchr(buf, close_ch, (size_t)blen) != NULL) {
            if (f->num_quote_ids >= qcap) {
                qcap *= 2u;
                f->quote_ids = (uint32_t *)realloc(f->quote_ids, qcap * sizeof(uint32_t));
                if (!f->quote_ids) { fsm_free(f); return -1; }
            }
            f->quote_ids[f->num_quote_ids++] = id;
        }

        int ok_gen = 1, ok_col = 1, ok_expr = 1, ok_tz = 1;
        for (int i = 0; i < blen; i++) {
            uint8_t c = buf[i];
            if (!is_valid_esc_char_fmt(ARG_STR_FREE, c, f->tool_format))  ok_gen = 0;
            if (!is_valid_esc_char_fmt(ARG_STR_COLOR, c, f->tool_format)) ok_col = 0;
            if (!is_valid_esc_char_fmt(ARG_STR_EXPR, c, f->tool_format))  ok_expr = 0;
            if (!is_valid_esc_char_fmt(ARG_STR_TZ, c, f->tool_format))    ok_tz = 0;
        }
        if (ok_gen)  bs_set(f->bs_esc_general, id);
        if (ok_col)  bs_set(f->bs_esc_color, id);
        if (ok_expr) bs_set(f->bs_esc_expr, id);
        if (ok_tz)   bs_set(f->bs_esc_tz, id);

        if (is_syntax_candidate_fmt(buf, blen, f->tool_format)) {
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

int fsm_init(biscuit_fsm_t *f, const tokenizer_t *tok, const bsct_header_t *hdr) {
    return fsm_init_fmt(f, tok, hdr, default_tool_format_for_arch(hdr->arch_type), 0);
}

void fsm_set_allow_think(biscuit_fsm_t *f, int allow_think) {
    if (!f) return;
    f->allow_think = (allow_think && f->tool_format != FSM_FMT_GEMMA_FG) ? 1 : 0;
    if (!f->allow_think) f->in_think = 0;
}

void fsm_set_max_call_tokens(biscuit_fsm_t *f, int max_call_tokens) {
    if (!f) return;
    f->max_call_tokens = (max_call_tokens > 0) ? max_call_tokens : FSM_DEFAULT_MAX_CALL_TOKENS;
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
    free(f->quote_ids);
    memset(f, 0, sizeof(*f));
}

void fsm_reset(biscuit_fsm_t *f) {
    f->state = FSM_FREE;
    f->in_think = 0;
    f->call_tokens = 0;
    f->q3_phase = Q3_NONE;
    f->q3_ws = 0;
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

static uint32_t fsm_cap_close_token(const biscuit_fsm_t *f) {
    int is_qwen = (f->tool_format != FSM_FMT_GEMMA_FG);
    uint32_t fb = is_qwen
        ? ((f->tc_end_id < f->vocab_size) ? f->tc_end_id : f->im_end_id)
        : ((f->efc_id < f->vocab_size) ? f->efc_id : f->eos_id);
    if (fb >= f->vocab_size) fb = f->eos_id;
    return fb;
}

static uint32_t fsm_dead_fallback_token(const biscuit_fsm_t *f) {
    int is_qwen = (f->tool_format != FSM_FMT_GEMMA_FG);
    return is_qwen
        ? ((f->state == FSM_CALL_CLOSE) ? f->tc_end_id : f->im_end_id)
        : ((f->state == FSM_ESCAPE_STR) ? f->escape_id :
           (f->state == FSM_CALL_CLOSE) ? f->efc_id : f->eos_id);
}

int fsm_peek_forced_token(const biscuit_fsm_t *fsm, uint32_t *out_tok) {
    if (!fsm || !out_tok || fsm->vocab_size == 0) return 0;
    if (fsm->state == FSM_FREE) return 0;

    int is_qwen = (fsm->tool_format != FSM_FMT_GEMMA_FG);

    if (fsm->max_call_tokens > 0 && fsm->call_tokens >= fsm->max_call_tokens && fsm_in_tool_call(fsm)) {
        uint32_t fb = fsm_cap_close_token(fsm);
        if (fb < fsm->vocab_size) {
            *out_tok = fb;
            return 1;
        }
        return 0;
    }

    if (fsm->state == FSM_CALL_CLOSE && !is_qwen) {
        if (fsm->efc_id < fsm->vocab_size) {
            *out_tok = fsm->efc_id;
            return 1;
        }
        return 0;
    }

    if (fsm->state == FSM_DONE) {
        uint32_t cands[3];
        if (is_qwen) {
            cands[0] = fsm->im_end_id;
            cands[1] = fsm->eos_id;
            cands[2] = fsm->tr_start_id;
        } else {
            cands[0] = fsm->sfr_id;
            cands[1] = fsm->eot_id;
            cands[2] = fsm->eos_id;
        }
        int found = 0;
        uint32_t only_id = 0;
        for (int i = 0; i < 3; i++) {
            if (cands[i] >= fsm->vocab_size) continue;
            if (found == 0) { only_id = cands[i]; found = 1; }
            else if (only_id != cands[i]) return 0;
        }
        if (found == 1) { *out_tok = only_id; return 1; }
        return 0;
    }

    if (fsm->state == FSM_ESCAPE_STR) {
        const tool_arg_spec_t *as = &kTools[fsm->tool_idx].args[fsm->key_idx];
        if (as->kind != ARG_STR_ENUM) {
            int max_len = (fsm->tool_format == FSM_FMT_QWEN3_5_XML) ? 120 : 80;
            if (as->kind == ARG_STR_COLOR) max_len = 80;
            else if (as->kind == ARG_STR_EXPR) max_len = 120;
            else if (as->kind == ARG_STR_TZ) max_len = 64;
            int remain = max_len - fsm->esc_len;
            if (remain > 0) return 0;

            if (!is_qwen) {
                if (fsm->escape_id < fsm->vocab_size) {
                    *out_tok = fsm->escape_id;
                    return 1;
                }
                return 0;
            }
            fsm_sim_t base_sim;
            sim_from_fsm(&base_sim, fsm);
            uint8_t qbuf[128];
            int found = 0;
            uint32_t only_id = 0;
            for (uint32_t qi = 0; qi < fsm->num_quote_ids; qi++) {
                uint32_t id = fsm->quote_ids[qi];
                int blen = tok_piece_to_ascii_bytes(fsm->tok, id, qbuf, (int)sizeof(qbuf));
                fsm_sim_t ts = base_sim;
                if (blen > 0 && sim_step_token(&ts, fsm, id, qbuf, blen)) {
                    if (found == 0) { only_id = id; found = 1; }
                    else if (only_id != id) return 0;
                }
            }
            if (found == 1) { *out_tok = only_id; return 1; }
            uint32_t fb = fsm_cap_close_token(fsm);
            if (fb < fsm->vocab_size) { *out_tok = fb; return 1; }
            return 0;
        }
    }

    int found = 0;
    uint32_t only_id = 0;
    fsm_sim_t base_sim;
    sim_from_fsm(&base_sim, fsm);

    uint32_t special_id = is_qwen ? fsm->tc_end_id : fsm->escape_id;
    if (special_id < fsm->vocab_size) {
        fsm_sim_t ts = base_sim;
        if (sim_step_token(&ts, fsm, special_id, NULL, 0)) {
            only_id = special_id;
            found = 1;
        }
    }

    uint32_t ci = 0;
    uint32_t qi = 0;
    uint32_t use_quotes = (is_qwen && fsm->state != FSM_CALL_CLOSE) ? fsm->num_quote_ids : 0u;
    uint8_t qbuf[128];
    while (ci < fsm->num_cand_syntax || qi < use_quotes) {
        uint32_t cid = (ci < fsm->num_cand_syntax) ? fsm->cand_syntax_ids[ci] : UINT32_MAX;
        uint32_t qid = (qi < use_quotes) ? fsm->quote_ids[qi] : UINT32_MAX;
        uint32_t id = (cid <= qid) ? cid : qid;
        int from_cand = (cid <= qid);
        int from_quote = (qid <= cid);
        if (from_cand) ci++;
        if (from_quote) qi++;

        fsm_sim_t ts = base_sim;
        int ok = 0;
        if (from_cand) {
            ok = sim_step_token(&ts, fsm, id, fsm->cand_bytes + fsm->cand_off[ci - 1u], (int)fsm->cand_len[ci - 1u]);
        } else {
            int blen = tok_piece_to_ascii_bytes(fsm->tok, id, qbuf, (int)sizeof(qbuf));
            if (blen > 0) ok = sim_step_token(&ts, fsm, id, qbuf, blen);
        }
        if (ok) {
            if (found == 0) { only_id = id; found = 1; }
            else if (only_id != id) return 0;
        }
    }

    if (found == 1) {
        *out_tok = only_id;
        return 1;
    }
    uint32_t fb = fsm_dead_fallback_token(fsm);
    if (fb < fsm->vocab_size) {
        *out_tok = fb;
        return 1;
    }
    return 0;
}

int fsm_apply_mask(const biscuit_fsm_t *f, float *logits) {
    int allowed = 0;
    int is_qwen = (f->tool_format != FSM_FMT_GEMMA_FG);

    if (f->state == FSM_FREE) {
        for (uint32_t id = 0; id < f->vocab_size; id++) {
            int ok = bs_get(f->bs_free_allowed, id);
            if (is_qwen && f->allow_think) {
                if (f->in_think) {
                    if (id == f->think_end_id) ok = 1;
                    else if (id == f->think_start_id || id == f->tc_start_id) ok = 0;
                } else {
                    if (id == f->think_start_id) ok = 1;
                    else if (id == f->think_end_id) ok = 0;
                }
            }
            if (ok) allowed++;
            else logits[id] = -INFINITY;
        }
        return allowed;
    }

    if (f->max_call_tokens > 0 && f->call_tokens >= f->max_call_tokens && fsm_in_tool_call(f)) {
        uint32_t fb = fsm_cap_close_token(f);
        for (uint32_t id = 0; id < f->vocab_size; id++) {
            if (id == fb) allowed++;
            else logits[id] = -INFINITY;
        }
        return allowed;
    }

    if (f->state == FSM_CALL_CLOSE && !is_qwen) {
        for (uint32_t id = 0; id < f->vocab_size; id++) {
            if (id == f->efc_id) allowed++;
            else logits[id] = -INFINITY;
        }
        return allowed;
    }

    if (f->state == FSM_DONE) {
        for (uint32_t id = 0; id < f->vocab_size; id++) {
            int ok = is_qwen
                ? (id == f->im_end_id || id == f->eos_id || id == f->tr_start_id)
                : (id == f->sfr_id || id == f->eot_id || id == f->eos_id);
            if (ok) allowed++;
            else logits[id] = -INFINITY;
        }
        return allowed;
    }

    /* Free-text string inside <escape>...<escape> (Gemma-3), "..." (Qwen3 JSON), or \n...\n (Qwen3.5 XML) */
    if (f->state == FSM_ESCAPE_STR) {
        const tool_arg_spec_t *as = &kTools[f->tool_idx].args[f->key_idx];
        if (as->kind != ARG_STR_ENUM) {
            const uint32_t *bs = f->bs_esc_general;
            int max_len = (f->tool_format == FSM_FMT_QWEN3_5_XML) ? 120 : 80;
            if (as->kind == ARG_STR_COLOR) { bs = f->bs_esc_color; max_len = 80; }
            else if (as->kind == ARG_STR_EXPR) { bs = f->bs_esc_expr; max_len = 120; }
            else if (as->kind == ARG_STR_TZ) { bs = f->bs_esc_tz; max_len = 64; }
            int remain = max_len - f->esc_len;
            int can_close = (f->esc_len > 0);
            if (is_qwen) {
                fsm_sim_t base_sim;
                sim_from_fsm(&base_sim, f);
                uint32_t qi = 0;
                uint8_t qbuf[128];
                for (uint32_t id = 0; id < f->vocab_size; id++) {
                    while (qi < f->num_quote_ids && f->quote_ids[qi] < id) qi++;
                    if (remain > 0 && bs_get(bs, id)) {
                        int plen = f->tok->pieces[id].len;
                        if (plen <= remain) allowed++;
                        else logits[id] = -INFINITY;
                    } else if (qi < f->num_quote_ids && f->quote_ids[qi] == id) {
                        int blen = tok_piece_to_ascii_bytes(f->tok, id, qbuf, (int)sizeof(qbuf));
                        fsm_sim_t ts = base_sim;
                        if (blen > 0 && sim_step_token(&ts, f, id, qbuf, blen)) allowed++;
                        else logits[id] = -INFINITY;
                    } else {
                        logits[id] = -INFINITY;
                    }
                }
                if (allowed == 0) {
                    uint32_t fb = fsm_cap_close_token(f);
                    if (fb < f->vocab_size) { logits[fb] = 0.0f; allowed = 1; }
                }
                return allowed;
            }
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

    /* Structured states: CALL_PREFIX, TOOL_NAME, ARG_KEY, ARG_VAL, ESCAPE_STR(enum), Q3 CALL_CLOSE.
     * Save logits for only the small precomputed candidate list (+ Qwen3 quote_ids for merged
     * opening/closing-quote tokens like ' "#', ' "(', '"(', ' "-', 'aurora"', etc.) + special closer. */
    uint32_t special_id = is_qwen ? f->tc_end_id : f->escape_id;
    uint32_t keep_special = 0;
    float special_logit = -INFINITY;
    fsm_sim_t base_sim;
    sim_from_fsm(&base_sim, f);

    if (special_id < f->vocab_size) {
        fsm_sim_t ts = base_sim;
        if (sim_step_token(&ts, f, special_id, NULL, 0)) {
            keep_special = 1;
            special_logit = logits[special_id];
        }
    }

    uint32_t cursor = 0;
    uint32_t ci = 0;
    uint32_t qi = 0;
    uint32_t use_quotes = (is_qwen && f->state != FSM_CALL_CLOSE)
        ? f->num_quote_ids : 0u;
    uint8_t qbuf[128];
    while (ci < f->num_cand_syntax || qi < use_quotes) {
        uint32_t cid = (ci < f->num_cand_syntax) ? f->cand_syntax_ids[ci] : UINT32_MAX;
        uint32_t qid = (qi < use_quotes) ? f->quote_ids[qi] : UINT32_MAX;
        uint32_t id = (cid <= qid) ? cid : qid;
        int from_cand = (cid <= qid);
        int from_quote = (qid <= cid);
        if (from_cand) ci++;
        if (from_quote) qi++;

        if (keep_special && special_id >= cursor && special_id < id) {
            for (uint32_t j = cursor; j < special_id; j++) logits[j] = -INFINITY;
            logits[special_id] = special_logit;
            allowed++;
            cursor = special_id + 1u;
            keep_special = 0;
        }
        for (uint32_t j = cursor; j < id; j++) logits[j] = -INFINITY;

        fsm_sim_t ts = base_sim;
        int ok = 0;
        if (from_cand) {
            ok = sim_step_token(&ts, f, id, f->cand_bytes + f->cand_off[ci - 1u], (int)f->cand_len[ci - 1u]);
        } else {
            int blen = tok_piece_to_ascii_bytes(f->tok, id, qbuf, (int)sizeof(qbuf));
            if (blen > 0) ok = sim_step_token(&ts, f, id, qbuf, blen);
        }
        if (ok) {
            allowed++;
        } else {
            logits[id] = -INFINITY;
        }
        cursor = id + 1u;
    }
    if (keep_special && special_id >= cursor) {
        for (uint32_t j = cursor; j < special_id; j++) logits[j] = -INFINITY;
        logits[special_id] = special_logit;
        allowed++;
        cursor = special_id + 1u;
    }
    for (uint32_t j = cursor; j < f->vocab_size; j++) logits[j] = -INFINITY;

    /* Dead-state safety net (should never happen on a normal vocab) */
    if (allowed == 0) {
        uint32_t fb = fsm_dead_fallback_token(f);
        if (fb < f->vocab_size) {
            logits[fb] = 0.0f;
            allowed = 1;
        }
    }
    return allowed;
}

void fsm_advance(biscuit_fsm_t *f, uint32_t token_id) {
    if (token_id >= f->vocab_size) return;
    int is_qwen = (f->tool_format != FSM_FMT_GEMMA_FG);
    if (f->state == FSM_FREE && is_qwen && f->allow_think) {
        if (!f->in_think && token_id == f->think_start_id) {
            f->in_think = 1;
            return;
        }
        if (f->in_think) {
            if (token_id == f->think_end_id) f->in_think = 0;
            return;
        }
    }
    if (f->max_call_tokens > 0 && f->call_tokens >= f->max_call_tokens && fsm_in_tool_call(f)) {
        if ((is_qwen && (token_id == f->tc_end_id || token_id == f->im_end_id)) ||
            (!is_qwen && token_id == f->efc_id) ||
            token_id == f->eos_id) {
            f->state = FSM_DONE;
        }
        return;
    }
    fsm_state_t prev_state = f->state;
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
        if (prev_state == FSM_FREE && f->state == FSM_CALL_PREFIX) {
            f->call_tokens = 0;
        } else if (f->state != FSM_FREE && f->state != FSM_DONE) {
            f->call_tokens++;
        }
    } else if (fsm_in_tool_call(f)) {
        f->call_tokens++;
    }
}

int fsm_should_stop(const biscuit_fsm_t *f) {
    return f->state == FSM_DONE;
}

int fsm_in_tool_call(const biscuit_fsm_t *f) {
    return f->state != FSM_FREE && f->state != FSM_DONE;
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
