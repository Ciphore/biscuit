#include "tools.h"
#include "model.h"

#include <arpa/inet.h>
#include <ctype.h>
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <netdb.h>
#include <poll.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

#define TOK_SFC "<start_function_call>"
#define TOK_EFC "<end_function_call>"
#define TOK_SFR "<start_function_response>"
#define TOK_EFR "<end_function_response>"
#define TOK_ESC "<escape>"

#define TOK_TC_START "<tool_call>"
#define TOK_TC_END   "</tool_call>"

/* -------------------------------------------------------------------------
 * Minimal JSON escaping & lookup helpers (zero heap allocation!)
 * ------------------------------------------------------------------------- */

size_t biscuit_json_escape(const char *src, char *dst, size_t dst_cap) {
    if (!dst || dst_cap == 0) return 0;
    size_t w = 0;
    for (const unsigned char *p = (const unsigned char *)src; p && *p; p++) {
        unsigned char c = *p;
        const char *esc = NULL;
        char ubuf[8];
        if (c == '"')       esc = "\\\"";
        else if (c == '\\') esc = "\\\\";
        else if (c == '\b') esc = "\\b";
        else if (c == '\f') esc = "\\f";
        else if (c == '\n') esc = "\\n";
        else if (c == '\r') esc = "\\r";
        else if (c == '\t') esc = "\\t";
        else if (c < 0x20u) {
            snprintf(ubuf, sizeof(ubuf), "\\u%04x", c);
            esc = ubuf;
        }
        if (esc) {
            size_t el = strlen(esc);
            if (w + el + 1 >= dst_cap) break;
            memcpy(dst + w, esc, el);
            w += el;
        } else {
            if (w + 2 >= dst_cap) break;
            dst[w++] = (char)c;
        }
    }
    dst[w] = '\0';
    return w;
}

static const char *json_find_value(const char *json, const char *key) {
    if (!json || !key) return NULL;
    char pat[80];
    int plen = snprintf(pat, sizeof(pat), "\"%s\"", key);
    if (plen <= 2 || plen >= (int)sizeof(pat)) return NULL;
    const char *p = json;
    while ((p = strstr(p, pat)) != NULL) {
        const char *q = p + plen;
        while (*q == ' ' || *q == '\t' || *q == '\r' || *q == '\n') q++;
        if (*q == ':') {
            q++;
            while (*q == ' ' || *q == '\t' || *q == '\r' || *q == '\n') q++;
            return q;
        }
        p += plen;
    }
    return NULL;
}

int biscuit_json_get_str(const char *json, const char *key, char *out, size_t out_cap) {
    if (!out || out_cap == 0) return -1;
    out[0] = '\0';
    const char *v = json_find_value(json, key);
    if (!v || *v != '"') return -1;
    v++;
    size_t w = 0;
    while (*v && *v != '"') {
        if (*v == '\\' && v[1]) {
            v++;
            char c = *v;
            if (c == 'n') c = '\n';
            else if (c == 'r') c = '\r';
            else if (c == 't') c = '\t';
            else if (c == 'u' && isxdigit((unsigned char)v[1]) && isxdigit((unsigned char)v[2]) &&
                     isxdigit((unsigned char)v[3]) && isxdigit((unsigned char)v[4])) {
                char hex[5] = {v[1], v[2], v[3], v[4], 0};
                unsigned long cp = strtoul(hex, NULL, 16);
                v += 4;
                if (cp < 0x80u && w + 1 < out_cap) out[w++] = (char)cp;
                else if (cp < 0x800u && w + 2 < out_cap) {
                    out[w++] = (char)(0xC0u | (cp >> 6));
                    out[w++] = (char)(0x80u | (cp & 0x3Fu));
                } else if (w + 3 < out_cap) {
                    out[w++] = (char)(0xE0u | (cp >> 12));
                    out[w++] = (char)(0x80u | ((cp >> 6) & 0x3Fu));
                    out[w++] = (char)(0x80u | (cp & 0x3Fu));
                }
                v++;
                continue;
            }
            if (w + 1 < out_cap) out[w++] = c;
            v++;
        } else {
            if (w + 1 < out_cap) out[w++] = *v;
            v++;
        }
    }
    out[w] = '\0';
    return (*v == '"') ? 0 : -1;
}

int biscuit_json_get_num(const char *json, const char *key, double *out) {
    const char *v = json_find_value(json, key);
    if (!v) return -1;
    char *end = NULL;
    double d = strtod(v, &end);
    if (end == v || !isfinite(d)) return -1;
    if (out) *out = d;
    return 0;
}

int biscuit_json_get_bool(const char *json, const char *key, int *out) {
    const char *v = json_find_value(json, key);
    if (!v) return -1;
    if (strncmp(v, "true", 4) == 0) { if (out) *out = 1; return 0; }
    if (strncmp(v, "false", 5) == 0) { if (out) *out = 0; return 0; }
    return -1;
}

/* -------------------------------------------------------------------------
 * Strict FunctionGemma call parser
 * ------------------------------------------------------------------------- */

static void skip_ws(const char **p) {
    while (**p == ' ' || **p == '\t' || **p == '\r' || **p == '\n') (*p)++;
}

static int json_parse_string_adv(const char **pp, char *out, size_t out_cap) {
    const char *p = *pp;
    if (*p != '"') return -1;
    p++;
    size_t w = 0;
    while (*p && *p != '"') {
        if ((unsigned char)*p < 0x20u) return -1;
        if (*p == '\\') {
            p++;
            if (!*p) return -1;
            char c = *p;
            if (c == 'n') c = '\n';
            else if (c == 'r') c = '\r';
            else if (c == 't') c = '\t';
            else if (c == 'b') c = '\b';
            else if (c == 'f') c = '\f';
            else if (c == '"' || c == '\\' || c == '/') { /* keep literal */ }
            else if (c == 'u' && isxdigit((unsigned char)p[1]) && isxdigit((unsigned char)p[2]) &&
                     isxdigit((unsigned char)p[3]) && isxdigit((unsigned char)p[4])) {
                char hex[5] = {p[1], p[2], p[3], p[4], 0};
                unsigned long cp = strtoul(hex, NULL, 16);
                p += 5;
                if (cp < 0x80u) {
                    if (w + 1 < out_cap) out[w++] = (char)cp;
                } else if (cp < 0x800u) {
                    if (w + 2 < out_cap) {
                        out[w++] = (char)(0xC0u | (cp >> 6));
                        out[w++] = (char)(0x80u | (cp & 0x3Fu));
                    }
                } else {
                    if (w + 3 < out_cap) {
                        out[w++] = (char)(0xE0u | (cp >> 12));
                        out[w++] = (char)(0x80u | ((cp >> 6) & 0x3Fu));
                        out[w++] = (char)(0x80u | (cp & 0x3Fu));
                    }
                }
                continue;
            } else {
                return -1;
            }
            if (w + 1 < out_cap) out[w++] = c;
            p++;
        } else {
            if (w + 1 < out_cap) out[w++] = *p;
            p++;
        }
    }
    if (*p != '"') return -1;
    out[w] = '\0';
    *pp = p + 1;
    return 0;
}

static int tool_parse_qwen3_call(const char *s, parsed_tool_call_t *out) {
    s += strlen(TOK_TC_START);
    const char *e = strstr(s, TOK_TC_END);
    if (!e) {
        snprintf(out->error, sizeof(out->error), "unclosed <tool_call>");
        return -1;
    }
    const char *nested = strstr(s, TOK_TC_START);
    if (nested && nested < e) {
        snprintf(out->error, sizeof(out->error), "nested <tool_call>");
        return -1;
    }
    size_t inner_len = (size_t)(e - s);
    char inner[1024];
    if (inner_len >= sizeof(inner)) {
        snprintf(out->error, sizeof(out->error), "tool_call block too large");
        return -1;
    }
    memcpy(inner, s, inner_len);
    inner[inner_len] = '\0';

    const char *p = inner;
    skip_ws(&p);
    if (*p != '{') {
        snprintf(out->error, sizeof(out->error), "expected '{' inside <tool_call>");
        return -1;
    }
    p++;
    int saw_name = 0, saw_args = 0;
    skip_ws(&p);
    if (*p == '}') {
        snprintf(out->error, sizeof(out->error), "missing name/arguments in <tool_call>");
        return -1;
    }
    for (;;) {
        skip_ws(&p);
        char topk[32];
        if (json_parse_string_adv(&p, topk, sizeof(topk)) != 0) {
            snprintf(out->error, sizeof(out->error), "expected top-level JSON key");
            return -1;
        }
        skip_ws(&p);
        if (*p != ':') {
            snprintf(out->error, sizeof(out->error), "expected ':' after top-level key");
            return -1;
        }
        p++;
        skip_ws(&p);
        if (strcmp(topk, "name") == 0) {
            if (saw_name) {
                snprintf(out->error, sizeof(out->error), "duplicate 'name' key");
                return -1;
            }
            if (json_parse_string_adv(&p, out->name, sizeof(out->name)) != 0 || !out->name[0]) {
                snprintf(out->error, sizeof(out->error), "invalid tool name string");
                return -1;
            }
            saw_name = 1;
        } else if (strcmp(topk, "arguments") == 0) {
            if (saw_args) {
                snprintf(out->error, sizeof(out->error), "duplicate 'arguments' key");
                return -1;
            }
            if (*p != '{') {
                snprintf(out->error, sizeof(out->error), "expected '{' for arguments");
                return -1;
            }
            p++;
            skip_ws(&p);
            if (*p == '}') {
                p++;
            } else {
                for (;;) {
                    skip_ws(&p);
                    if (out->num_args >= TOOL_MAX_ARGS) {
                        snprintf(out->error, sizeof(out->error), "too many arguments");
                        return -1;
                    }
                    tool_arg_t *arg = &out->args[out->num_args];
                    memset(arg, 0, sizeof(*arg));
                    if (json_parse_string_adv(&p, arg->key, sizeof(arg->key)) != 0 || !arg->key[0]) {
                        snprintf(out->error, sizeof(out->error), "invalid argument key");
                        return -1;
                    }
                    for (int i = 0; i < out->num_args; i++) {
                        if (strcmp(out->args[i].key, arg->key) == 0) {
                            snprintf(out->error, sizeof(out->error), "duplicate key '%s'", arg->key);
                            return -1;
                        }
                    }
                    skip_ws(&p);
                    if (*p != ':') {
                        snprintf(out->error, sizeof(out->error), "expected ':' after argument key");
                        return -1;
                    }
                    p++;
                    skip_ws(&p);
                    if (*p == '"') {
                        if (json_parse_string_adv(&p, arg->str_val, sizeof(arg->str_val)) != 0) {
                            snprintf(out->error, sizeof(out->error), "unterminated string value");
                            return -1;
                        }
                        arg->type = TVAL_STR;
                    } else if (strncmp(p, "true", 4) == 0 && (p[4] == ',' || p[4] == '}' || isspace((unsigned char)p[4]))) {
                        arg->type = TVAL_BOOL; arg->bool_val = 1; p += 4;
                    } else if (strncmp(p, "false", 5) == 0 && (p[5] == ',' || p[5] == '}' || isspace((unsigned char)p[5]))) {
                        arg->type = TVAL_BOOL; arg->bool_val = 0; p += 5;
                    } else if (strncmp(p, "null", 4) == 0 && (p[4] == ',' || p[4] == '}' || isspace((unsigned char)p[4]))) {
                        arg->type = TVAL_NULL; p += 4;
                    } else {
                        char *end = NULL;
                        const char *start = p;
                        double d = strtod(p, &end);
                        if (end == start || !isfinite(d)) {
                            snprintf(out->error, sizeof(out->error), "invalid value for '%s'", arg->key);
                            return -1;
                        }
                        int is_flt = 0;
                        for (const char *c = start; c < end; c++) {
                            if (*c == '.' || *c == 'e' || *c == 'E') { is_flt = 1; break; }
                        }
                        if (*end != ',' && *end != '}' && !isspace((unsigned char)*end)) {
                            snprintf(out->error, sizeof(out->error), "trailing chars in numeric value");
                            return -1;
                        }
                        if (is_flt) { arg->type = TVAL_FLOAT; arg->float_val = d; }
                        else { arg->type = TVAL_INT; arg->int_val = strtoll(start, NULL, 10); arg->float_val = (double)arg->int_val; }
                        p = end;
                    }
                    out->num_args++;
                    skip_ws(&p);
                    if (*p == ',') {
                        p++;
                        skip_ws(&p);
                        if (*p == '}') {
                            snprintf(out->error, sizeof(out->error), "trailing comma in arguments");
                            return -1;
                        }
                        continue;
                    }
                    if (*p == '}') { p++; break; }
                    snprintf(out->error, sizeof(out->error), "expected ',' or '}' in arguments");
                    return -1;
                }
            }
            saw_args = 1;
        } else {
            snprintf(out->error, sizeof(out->error), "unexpected top-level key '%s'", topk);
            return -1;
        }
        skip_ws(&p);
        if (*p == ',') {
            p++;
            skip_ws(&p);
            if (*p == '}') {
                snprintf(out->error, sizeof(out->error), "trailing comma in <tool_call>");
                return -1;
            }
            continue;
        }
        if (*p == '}') {
            p++;
            skip_ws(&p);
            if (*p != '\0') {
                snprintf(out->error, sizeof(out->error), "trailing chars after '}' in <tool_call>");
                return -1;
            }
            break;
        }
        snprintf(out->error, sizeof(out->error), "expected ',' or '}' in <tool_call>");
        return -1;
    }
    if (!saw_name || !saw_args) {
        snprintf(out->error, sizeof(out->error), "missing required name/arguments");
        return -1;
    }
    return 0;
}

int tool_parse_call(const char *text, parsed_tool_call_t *out) {
    memset(out, 0, sizeof(*out));
    if (!text) {
        snprintf(out->error, sizeof(out->error), "null input");
        return -1;
    }
    const char *s = strstr(text, TOK_SFC);
    if (!s) {
        const char *q = strstr(text, TOK_TC_START);
        if (q) return tool_parse_qwen3_call(q, out);
        snprintf(out->error, sizeof(out->error), "missing <start_function_call> or <tool_call>");
        return -1;
    }
    s += strlen(TOK_SFC);
    const char *e = strstr(s, TOK_EFC);
    if (!e) {
        snprintf(out->error, sizeof(out->error), "unclosed <start_function_call>");
        return -1;
    }
    if (strstr(s, TOK_SFC) && strstr(s, TOK_SFC) < e) {
        snprintf(out->error, sizeof(out->error), "nested <start_function_call>");
        return -1;
    }

    size_t inner_len = (size_t)(e - s);
    char inner[1024];
    if (inner_len >= sizeof(inner)) {
        snprintf(out->error, sizeof(out->error), "call block too large");
        return -1;
    }
    memcpy(inner, s, inner_len);
    inner[inner_len] = '\0';

    const char *p = inner;
    skip_ws(&p);
    if (strncmp(p, "call:", 5) != 0) {
        snprintf(out->error, sizeof(out->error), "missing call: prefix");
        return -1;
    }
    p += 5;

    size_t nlen = 0;
    while (isalnum((unsigned char)*p) || *p == '_') {
        if (nlen + 1 >= sizeof(out->name)) {
            snprintf(out->error, sizeof(out->error), "tool name too long");
            return -1;
        }
        out->name[nlen++] = *p++;
    }
    out->name[nlen] = '\0';
    if (nlen == 0) {
        snprintf(out->error, sizeof(out->error), "empty tool name");
        return -1;
    }

    skip_ws(&p);
    if (*p != '{') {
        snprintf(out->error, sizeof(out->error), "expected '{'");
        return -1;
    }
    p++;
    skip_ws(&p);
    if (*p == '}') {
        p++;
        skip_ws(&p);
        if (*p != '\0') {
            snprintf(out->error, sizeof(out->error), "trailing chars after '}'");
            return -1;
        }
        return 0;
    }

    for (;;) {
        skip_ws(&p);
        if (out->num_args >= TOOL_MAX_ARGS) {
            snprintf(out->error, sizeof(out->error), "too many arguments");
            return -1;
        }
        tool_arg_t *arg = &out->args[out->num_args];
        memset(arg, 0, sizeof(*arg));

        if (strncmp(p, TOK_ESC, strlen(TOK_ESC)) == 0) {
            p += strlen(TOK_ESC);
            const char *ke = strstr(p, TOK_ESC);
            if (!ke || (size_t)(ke - p) >= sizeof(arg->key)) {
                snprintf(out->error, sizeof(out->error), "invalid escaped key");
                return -1;
            }
            memcpy(arg->key, p, (size_t)(ke - p));
            arg->key[ke - p] = '\0';
            p = ke + strlen(TOK_ESC);
        } else {
            size_t klen = 0;
            while (isalnum((unsigned char)*p) || *p == '_' || *p == '-') {
                if (klen + 1 >= sizeof(arg->key)) {
                    snprintf(out->error, sizeof(out->error), "key too long");
                    return -1;
                }
                arg->key[klen++] = *p++;
            }
            arg->key[klen] = '\0';
            if (klen == 0) {
                snprintf(out->error, sizeof(out->error), "expected argument key");
                return -1;
            }
        }
        for (int i = 0; i < out->num_args; i++) {
            if (strcmp(out->args[i].key, arg->key) == 0) {
                snprintf(out->error, sizeof(out->error), "duplicate key '%s'", arg->key);
                return -1;
            }
        }

        skip_ws(&p);
        if (*p != ':') {
            snprintf(out->error, sizeof(out->error), "expected ':'");
            return -1;
        }
        p++;
        skip_ws(&p);

        if (strncmp(p, TOK_ESC, strlen(TOK_ESC)) == 0) {
            p += strlen(TOK_ESC);
            const char *ve = strstr(p, TOK_ESC);
            if (!ve) {
                snprintf(out->error, sizeof(out->error), "unterminated <escape>");
                return -1;
            }
            size_t vlen = (size_t)(ve - p);
            if (vlen >= sizeof(arg->str_val)) vlen = sizeof(arg->str_val) - 1;
            memcpy(arg->str_val, p, vlen);
            arg->str_val[vlen] = '\0';
            arg->type = TVAL_STR;
            p = ve + strlen(TOK_ESC);
        } else if (strncmp(p, "true", 4) == 0 && (p[4] == ',' || p[4] == '}' || isspace((unsigned char)p[4]))) {
            arg->type = TVAL_BOOL; arg->bool_val = 1; p += 4;
        } else if (strncmp(p, "false", 5) == 0 && (p[5] == ',' || p[5] == '}' || isspace((unsigned char)p[5]))) {
            arg->type = TVAL_BOOL; arg->bool_val = 0; p += 5;
        } else if (strncmp(p, "null", 4) == 0 && (p[4] == ',' || p[4] == '}' || isspace((unsigned char)p[4]))) {
            arg->type = TVAL_NULL; p += 4;
        } else {
            char *end = NULL;
            const char *start = p;
            double d = strtod(p, &end);
            if (end == start || !isfinite(d)) {
                snprintf(out->error, sizeof(out->error), "invalid value for '%s'", arg->key);
                return -1;
            }
            int is_flt = 0;
            for (const char *c = start; c < end; c++) {
                if (*c == '.' || *c == 'e' || *c == 'E') { is_flt = 1; break; }
            }
            if (*end != ',' && *end != '}' && !isspace((unsigned char)*end)) {
                snprintf(out->error, sizeof(out->error), "trailing chars in numeric value");
                return -1;
            }
            if (is_flt) {
                arg->type = TVAL_FLOAT;
                arg->float_val = d;
            } else {
                arg->type = TVAL_INT;
                arg->int_val = strtoll(start, NULL, 10);
                arg->float_val = (double)arg->int_val;
            }
            p = end;
        }
        out->num_args++;
        skip_ws(&p);
        if (*p == ',') {
            p++;
            skip_ws(&p);
            if (*p == '}') {
                snprintf(out->error, sizeof(out->error), "trailing comma");
                return -1;
            }
            continue;
        }
        if (*p == '}') {
            p++;
            skip_ws(&p);
            if (*p != '\0') {
                snprintf(out->error, sizeof(out->error), "trailing chars after '}'");
                return -1;
            }
            return 0;
        }
        snprintf(out->error, sizeof(out->error), "expected ',' or '}'");
        return -1;
    }
}

static const tool_arg_t *find_arg(const parsed_tool_call_t *call, const char *key) {
    for (int i = 0; i < call->num_args; i++) {
        if (strcmp(call->args[i].key, key) == 0) return &call->args[i];
    }
    return NULL;
}

/* -------------------------------------------------------------------------
 * Color normalization (exact match with training/tools_spec.py)
 * ------------------------------------------------------------------------- */

int tool_normalize_color(const char *in, char out_hex[8]) {
    if (!in || !out_hex) return -1;
    char low[64];
    size_t j = 0;
    while (*in == ' ' || *in == '\t') in++;
    while (in[j] && j < sizeof(low) - 1) {
        low[j] = (char)tolower((unsigned char)in[j]);
        j++;
    }
    while (j > 0 && (low[j - 1] == ' ' || low[j - 1] == '\t')) j--;
    low[j] = '\0';

    static const struct { const char *name; const char *hex; } kColors[] = {
        {"red", "#ff2a2a"}, {"crimson", "#dc143c"}, {"coral", "#ff6b57"},
        {"orange", "#ff7a00"}, {"amber", "#ffb000"}, {"gold", "#ffd000"},
        {"yellow", "#ffe600"}, {"lime", "#84ff00"}, {"green", "#18d65f"},
        {"emerald", "#00c875"}, {"mint", "#4dffb8"}, {"teal", "#00bfa6"},
        {"cyan", "#00e5ff"}, {"aqua", "#00ffff"}, {"sky", "#38bdf8"},
        {"blue", "#2563eb"}, {"royal", "#3b5bdb"}, {"indigo", "#4f46e5"},
        {"purple", "#9333ea"}, {"violet", "#7c3aed"}, {"magenta", "#ff00aa"},
        {"pink", "#ff4da6"}, {"rose", "#ff3366"}, {"white", "#ffffff"},
        {"warm_white", "#ffdfb0"}, {"warm white", "#ffdfb0"},
        {"cool_white", "#dceeff"}, {"cool white", "#dceeff"},
        {"ice", "#bfefff"}, {"black", "#000000"}, {"off", "#000000"},
        {NULL, NULL}
    };
    for (int i = 0; kColors[i].name; i++) {
        if (strcmp(low, kColors[i].name) == 0) {
            strcpy(out_hex, kColors[i].hex);
            return 0;
        }
    }
    if (j == 4 && low[0] == '#' && isxdigit((unsigned char)low[1]) &&
        isxdigit((unsigned char)low[2]) && isxdigit((unsigned char)low[3])) {
        out_hex[0] = '#';
        out_hex[1] = out_hex[2] = low[1];
        out_hex[3] = out_hex[4] = low[2];
        out_hex[5] = out_hex[6] = low[3];
        out_hex[7] = '\0';
        return 0;
    }
    const char *hx = (low[0] == '#') ? low + 1 : low;
    if (strlen(hx) == 6) {
        for (int i = 0; i < 6; i++) {
            if (!isxdigit((unsigned char)hx[i])) return -1;
        }
        out_hex[0] = '#';
        memcpy(out_hex + 1, hx, 6);
        out_hex[7] = '\0';
        return 0;
    }
    return -1;
}

/* -------------------------------------------------------------------------
 * Safe recursive-descent math evaluator
 * ------------------------------------------------------------------------- */

typedef struct {
    const char *p;
    int         depth;
    int         err;
    char        err_msg[128];
} calc_ctx_t;

static void calc_fail(calc_ctx_t *c, const char *msg) {
    if (!c->err) {
        c->err = 1;
        snprintf(c->err_msg, sizeof(c->err_msg), "%s", msg);
    }
}

static void calc_ws(calc_ctx_t *c) {
    while (*c->p == ' ' || *c->p == '\t' || *c->p == '\r' || *c->p == '\n') c->p++;
}

static double calc_expr(calc_ctx_t *c);

static double calc_primary(calc_ctx_t *c) {
    if (c->err) return 0.0;
    if (++c->depth > 32) { calc_fail(c, "expression too deeply nested"); return 0.0; }
    calc_ws(c);

    double val = 0.0;
    if (*c->p == '(') {
        c->p++;
        val = calc_expr(c);
        calc_ws(c);
        if (*c->p != ')') calc_fail(c, "missing ')'");
        else c->p++;
    } else if (isdigit((unsigned char)*c->p) || *c->p == '.') {
        char *end = NULL;
        val = strtod(c->p, &end);
        if (end == c->p || !isfinite(val)) calc_fail(c, "invalid number");
        c->p = end;
    } else if (isalpha((unsigned char)*c->p) || *c->p == '_') {
        char ident[32];
        size_t len = 0;
        while (isalnum((unsigned char)*c->p) || *c->p == '_') {
            if (len + 1 < sizeof(ident)) ident[len++] = (char)tolower((unsigned char)*c->p);
            c->p++;
        }
        ident[len] = '\0';
        calc_ws(c);
        if (*c->p == '(') {
            c->p++;
            double a1 = calc_expr(c);
            double a2 = 0.0;
            int nargs = 1;
            calc_ws(c);
            if (*c->p == ',') {
                c->p++;
                a2 = calc_expr(c);
                nargs = 2;
                calc_ws(c);
            }
            if (*c->p != ')') { calc_fail(c, "missing ')' after function arg"); return 0.0; }
            c->p++;
            if (strcmp(ident, "sqrt") == 0 && nargs == 1) {
                if (a1 < 0.0) { calc_fail(c, "sqrt of negative"); return 0.0; }
                val = sqrt(a1);
            } else if (strcmp(ident, "sin") == 0 && nargs == 1) val = sin(a1);
            else if (strcmp(ident, "cos") == 0 && nargs == 1) val = cos(a1);
            else if (strcmp(ident, "tan") == 0 && nargs == 1) val = tan(a1);
            else if (strcmp(ident, "log") == 0 && nargs == 1) {
                if (a1 <= 0.0) { calc_fail(c, "log domain error"); return 0.0; }
                val = log(a1);
            } else if (strcmp(ident, "log10") == 0 && nargs == 1) {
                if (a1 <= 0.0) { calc_fail(c, "log10 domain error"); return 0.0; }
                val = log10(a1);
            } else if (strcmp(ident, "exp") == 0 && nargs == 1) val = exp(a1);
            else if (strcmp(ident, "abs") == 0 && nargs == 1) val = fabs(a1);
            else if (strcmp(ident, "floor") == 0 && nargs == 1) val = floor(a1);
            else if (strcmp(ident, "ceil") == 0 && nargs == 1) val = ceil(a1);
            else if (strcmp(ident, "round") == 0 && nargs == 1) val = round(a1);
            else if (strcmp(ident, "round") == 0 && nargs == 2) {
                double sc = pow(10.0, round(a2));
                if (!isfinite(sc) || sc == 0.0) { calc_fail(c, "round scale error"); return 0.0; }
                val = round(a1 * sc) / sc;
            } else {
                calc_fail(c, "unsupported function");
                return 0.0;
            }
        } else if (strcmp(ident, "pi") == 0) {
            val = 3.14159265358979323846;
        } else if (strcmp(ident, "e") == 0) {
            val = 2.71828182845904523536;
        } else {
            calc_fail(c, "unknown identifier");
            return 0.0;
        }
    } else {
        calc_fail(c, "unexpected token");
    }
    if (!isfinite(val)) calc_fail(c, "non-finite result");
    c->depth--;
    return val;
}

static double calc_unary(calc_ctx_t *c);

static double calc_power(calc_ctx_t *c) {
    double base = calc_primary(c);
    calc_ws(c);
    if (c->p[0] == '^' || (c->p[0] == '*' && c->p[1] == '*')) {
        c->p += (c->p[0] == '^') ? 1 : 2;
        double ex = calc_unary(c);
        if (fabs(ex) > 1000.0) { calc_fail(c, "exponent out of bounds"); return 0.0; }
        double r = pow(base, ex);
        if (!isfinite(r)) { calc_fail(c, "power overflow/domain error"); return 0.0; }
        return r;
    }
    return base;
}

static double calc_unary(calc_ctx_t *c) {
    calc_ws(c);
    if (*c->p == '+') { c->p++; return calc_unary(c); }
    if (*c->p == '-') { c->p++; return -calc_unary(c); }
    return calc_power(c);
}

static double calc_term(calc_ctx_t *c) {
    double left = calc_unary(c);
    for (;;) {
        calc_ws(c);
        if (*c->p == '*' && c->p[1] != '*') {
            c->p++;
            left *= calc_unary(c);
        } else if (*c->p == '/') {
            c->p++;
            double r = calc_unary(c);
            if (r == 0.0) { calc_fail(c, "division by zero"); return 0.0; }
            left /= r;
        } else if (*c->p == '%') {
            c->p++;
            double r = calc_unary(c);
            if (r == 0.0) { calc_fail(c, "modulo by zero"); return 0.0; }
            left = fmod(left, r);
        } else {
            break;
        }
        if (!isfinite(left)) { calc_fail(c, "non-finite result"); return 0.0; }
    }
    return left;
}

static double calc_expr(calc_ctx_t *c) {
    double left = calc_term(c);
    for (;;) {
        calc_ws(c);
        if (*c->p == '+') { c->p++; left += calc_term(c); }
        else if (*c->p == '-') { c->p++; left -= calc_term(c); }
        else break;
        if (!isfinite(left)) { calc_fail(c, "non-finite result"); return 0.0; }
    }
    return left;
}

int tool_safe_calculate(const char *expr, double *out_val, char *err_buf, size_t err_cap) {
    if (!expr || !expr[0]) {
        if (err_buf && err_cap) snprintf(err_buf, err_cap, "empty expression");
        return -1;
    }
    if (strlen(expr) > 256) {
        if (err_buf && err_cap) snprintf(err_buf, err_cap, "expression too long");
        return -1;
    }
    /* Normalize common UTF-8 math symbols × (C3 97), ÷ (C3 B7), − (E2 88 92). */
    char clean[320];
    size_t w = 0;
    for (const unsigned char *s = (const unsigned char *)expr; *s && w + 2 < sizeof(clean); ) {
        if (s[0] == 0xC3u && s[1] == 0x97u) { clean[w++] = '*'; s += 2; }
        else if (s[0] == 0xC3u && s[1] == 0xB7u) { clean[w++] = '/'; s += 2; }
        else if (s[0] == 0xE2u && s[1] == 0x88u && s[2] == 0x92u) { clean[w++] = '-'; s += 3; }
        else clean[w++] = (char)*s++;
    }
    clean[w] = '\0';

    calc_ctx_t ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.p = clean;
    double res = calc_expr(&ctx);
    calc_ws(&ctx);
    if (!ctx.err && *ctx.p != '\0') calc_fail(&ctx, "unexpected trailing characters");
    if (ctx.err || !isfinite(res)) {
        if (err_buf && err_cap) snprintf(err_buf, err_cap, "%s", ctx.err_msg[0] ? ctx.err_msg : "invalid expression");
        return -1;
    }
    if (out_val) *out_val = (fabs(res) < 1e-12) ? 0.0 : res;
    return 0;
}

/* -------------------------------------------------------------------------
 * Built-in IANA Timezone & World City Table + Accurate US/EU/AU DST Rules
 * ------------------------------------------------------------------------- */

enum { TDST_NONE = 0, TDST_US = 1, TDST_EU = 2, TDST_AU = 3, TDST_NZ = 4 };

typedef struct {
    const char *key;
    const char *iana;
    int16_t     std_offset_min;
    int8_t      dst_rule;
} tz_entry_t;

static const tz_entry_t kTzTable[] = {
    {"utc", "UTC", 0, TDST_NONE}, {"gmt", "UTC", 0, TDST_NONE}, {"zulu", "UTC", 0, TDST_NONE},
    {"pst", "America/Los_Angeles", -480, TDST_US}, {"pdt", "America/Los_Angeles", -480, TDST_US},
    {"pt", "America/Los_Angeles", -480, TDST_US}, {"pacific", "America/Los_Angeles", -480, TDST_US},
    {"america/los_angeles", "America/Los_Angeles", -480, TDST_US},
    {"los angeles", "America/Los_Angeles", -480, TDST_US}, {"la", "America/Los_Angeles", -480, TDST_US},
    {"san francisco", "America/Los_Angeles", -480, TDST_US}, {"sf", "America/Los_Angeles", -480, TDST_US},
    {"seattle", "America/Los_Angeles", -480, TDST_US}, {"portland", "America/Los_Angeles", -480, TDST_US},
    {"san diego", "America/Los_Angeles", -480, TDST_US}, {"las vegas", "America/Los_Angeles", -480, TDST_US},
    {"vancouver", "America/Vancouver", -480, TDST_US}, {"america/vancouver", "America/Vancouver", -480, TDST_US},
    {"anchorage", "America/Anchorage", -540, TDST_US}, {"america/anchorage", "America/Anchorage", -540, TDST_US},
    {"honolulu", "Pacific/Honolulu", -600, TDST_NONE}, {"hawaii", "Pacific/Honolulu", -600, TDST_NONE},
    {"pacific/honolulu", "Pacific/Honolulu", -600, TDST_NONE},
    {"mst", "America/Denver", -420, TDST_US}, {"mdt", "America/Denver", -420, TDST_US},
    {"mt", "America/Denver", -420, TDST_US}, {"denver", "America/Denver", -420, TDST_US},
    {"america/denver", "America/Denver", -420, TDST_US}, {"salt lake city", "America/Denver", -420, TDST_US},
    {"phoenix", "America/Phoenix", -420, TDST_NONE}, {"america/phoenix", "America/Phoenix", -420, TDST_NONE},
    {"cst", "America/Chicago", -360, TDST_US}, {"cdt", "America/Chicago", -360, TDST_US},
    {"ct", "America/Chicago", -360, TDST_US}, {"chicago", "America/Chicago", -360, TDST_US},
    {"america/chicago", "America/Chicago", -360, TDST_US}, {"austin", "America/Chicago", -360, TDST_US},
    {"dallas", "America/Chicago", -360, TDST_US}, {"houston", "America/Chicago", -360, TDST_US},
    {"mexico city", "America/Mexico_City", -360, TDST_NONE}, {"america/mexico_city", "America/Mexico_City", -360, TDST_NONE},
    {"est", "America/New_York", -300, TDST_US}, {"edt", "America/New_York", -300, TDST_US},
    {"et", "America/New_York", -300, TDST_US}, {"new york", "America/New_York", -300, TDST_US},
    {"america/new_york", "America/New_York", -300, TDST_US}, {"nyc", "America/New_York", -300, TDST_US},
    {"boston", "America/New_York", -300, TDST_US}, {"miami", "America/New_York", -300, TDST_US},
    {"atlanta", "America/New_York", -300, TDST_US}, {"washington", "America/New_York", -300, TDST_US},
    {"philadelphia", "America/New_York", -300, TDST_US}, {"detroit", "America/New_York", -300, TDST_US},
    {"toronto", "America/Toronto", -300, TDST_US}, {"america/toronto", "America/Toronto", -300, TDST_US},
    {"montreal", "America/Toronto", -300, TDST_US},
    {"sao paulo", "America/Sao_Paulo", -180, TDST_NONE}, {"america/sao_paulo", "America/Sao_Paulo", -180, TDST_NONE},
    {"rio", "America/Sao_Paulo", -180, TDST_NONE}, {"buenos aires", "America/Argentina/Buenos_Aires", -180, TDST_NONE},
    {"bogota", "America/Bogota", -300, TDST_NONE}, {"lima", "America/Lima", -300, TDST_NONE},
    {"london", "Europe/London", 0, TDST_EU}, {"uk", "Europe/London", 0, TDST_EU},
    {"europe/london", "Europe/London", 0, TDST_EU}, {"bst", "Europe/London", 0, TDST_EU},
    {"dublin", "Europe/Dublin", 0, TDST_EU}, {"europe/dublin", "Europe/Dublin", 0, TDST_EU},
    {"lisbon", "Europe/Lisbon", 0, TDST_EU}, {"europe/lisbon", "Europe/Lisbon", 0, TDST_EU},
    {"reykjavik", "Atlantic/Reykjavik", 0, TDST_NONE},
    {"paris", "Europe/Paris", 60, TDST_EU}, {"europe/paris", "Europe/Paris", 60, TDST_EU},
    {"berlin", "Europe/Berlin", 60, TDST_EU}, {"europe/berlin", "Europe/Berlin", 60, TDST_EU},
    {"munich", "Europe/Berlin", 60, TDST_EU}, {"amsterdam", "Europe/Amsterdam", 60, TDST_EU},
    {"europe/amsterdam", "Europe/Amsterdam", 60, TDST_EU}, {"brussels", "Europe/Brussels", 60, TDST_EU},
    {"madrid", "Europe/Madrid", 60, TDST_EU}, {"europe/madrid", "Europe/Madrid", 60, TDST_EU},
    {"barcelona", "Europe/Madrid", 60, TDST_EU}, {"rome", "Europe/Rome", 60, TDST_EU},
    {"europe/rome", "Europe/Rome", 60, TDST_EU}, {"milan", "Europe/Rome", 60, TDST_EU},
    {"zurich", "Europe/Zurich", 60, TDST_EU}, {"europe/zurich", "Europe/Zurich", 60, TDST_EU},
    {"vienna", "Europe/Vienna", 60, TDST_EU}, {"prague", "Europe/Prague", 60, TDST_EU},
    {"warsaw", "Europe/Warsaw", 60, TDST_EU}, {"stockholm", "Europe/Stockholm", 60, TDST_EU},
    {"europe/stockholm", "Europe/Stockholm", 60, TDST_EU}, {"oslo", "Europe/Oslo", 60, TDST_EU},
    {"copenhagen", "Europe/Copenhagen", 60, TDST_EU},
    {"athens", "Europe/Athens", 120, TDST_EU}, {"helsinki", "Europe/Helsinki", 120, TDST_EU},
    {"istanbul", "Europe/Istanbul", 180, TDST_NONE}, {"europe/istanbul", "Europe/Istanbul", 180, TDST_NONE},
    {"moscow", "Europe/Moscow", 180, TDST_NONE}, {"europe/moscow", "Europe/Moscow", 180, TDST_NONE},
    {"cairo", "Africa/Cairo", 120, TDST_NONE}, {"africa/cairo", "Africa/Cairo", 120, TDST_NONE},
    {"johannesburg", "Africa/Johannesburg", 120, TDST_NONE}, {"lagos", "Africa/Lagos", 60, TDST_NONE},
    {"nairobi", "Africa/Nairobi", 180, TDST_NONE}, {"tel aviv", "Asia/Jerusalem", 120, TDST_EU},
    {"dubai", "Asia/Dubai", 240, TDST_NONE}, {"asia/dubai", "Asia/Dubai", 240, TDST_NONE},
    {"mumbai", "Asia/Kolkata", 330, TDST_NONE}, {"delhi", "Asia/Kolkata", 330, TDST_NONE},
    {"bangalore", "Asia/Kolkata", 330, TDST_NONE}, {"bengaluru", "Asia/Kolkata", 330, TDST_NONE},
    {"india", "Asia/Kolkata", 330, TDST_NONE}, {"asia/kolkata", "Asia/Kolkata", 330, TDST_NONE},
    {"ist", "Asia/Kolkata", 330, TDST_NONE}, {"kathmandu", "Asia/Kathmandu", 345, TDST_NONE},
    {"bangkok", "Asia/Bangkok", 420, TDST_NONE}, {"asia/bangkok", "Asia/Bangkok", 420, TDST_NONE},
    {"jakarta", "Asia/Jakarta", 420, TDST_NONE}, {"hanoi", "Asia/Ho_Chi_Minh", 420, TDST_NONE},
    {"singapore", "Asia/Singapore", 480, TDST_NONE}, {"asia/singapore", "Asia/Singapore", 480, TDST_NONE},
    {"kuala lumpur", "Asia/Kuala_Lumpur", 480, TDST_NONE}, {"manila", "Asia/Manila", 480, TDST_NONE},
    {"hong kong", "Asia/Hong_Kong", 480, TDST_NONE}, {"asia/hong_kong", "Asia/Hong_Kong", 480, TDST_NONE},
    {"shanghai", "Asia/Shanghai", 480, TDST_NONE}, {"beijing", "Asia/Shanghai", 480, TDST_NONE},
    {"shenzhen", "Asia/Shanghai", 480, TDST_NONE}, {"china", "Asia/Shanghai", 480, TDST_NONE},
    {"asia/shanghai", "Asia/Shanghai", 480, TDST_NONE}, {"taipei", "Asia/Taipei", 480, TDST_NONE},
    {"asia/taipei", "Asia/Taipei", 480, TDST_NONE},
    {"seoul", "Asia/Seoul", 540, TDST_NONE}, {"korea", "Asia/Seoul", 540, TDST_NONE},
    {"asia/seoul", "Asia/Seoul", 540, TDST_NONE},
    {"tokyo", "Asia/Tokyo", 540, TDST_NONE}, {"osaka", "Asia/Tokyo", 540, TDST_NONE},
    {"kyoto", "Asia/Tokyo", 540, TDST_NONE}, {"japan", "Asia/Tokyo", 540, TDST_NONE},
    {"jst", "Asia/Tokyo", 540, TDST_NONE}, {"asia/tokyo", "Asia/Tokyo", 540, TDST_NONE},
    {"perth", "Australia/Perth", 480, TDST_NONE},
    {"sydney", "Australia/Sydney", 600, TDST_AU}, {"australia/sydney", "Australia/Sydney", 600, TDST_AU},
    {"melbourne", "Australia/Melbourne", 600, TDST_AU}, {"australia/melbourne", "Australia/Melbourne", 600, TDST_AU},
    {"brisbane", "Australia/Brisbane", 600, TDST_NONE},
    {"auckland", "Pacific/Auckland", 720, TDST_NZ}, {"pacific/auckland", "Pacific/Auckland", 720, TDST_NZ},
    {NULL, NULL, 0, TDST_NONE}
};

/* Day of week for Gregorian date: 0=Sunday .. 6=Saturday (Sakamoto's algorithm). */
static int dow_sakamoto(int y, int m, int d) {
    static const int t[] = {0, 3, 2, 5, 0, 3, 5, 1, 4, 6, 2, 4};
    if (m < 3) y -= 1;
    return (y + y / 4 - y / 100 + y / 400 + t[m - 1] + d) % 7;
}

static int nth_sunday(int y, int m, int n) {
    int w1 = dow_sakamoto(y, m, 1);
    int first_sun = (w1 == 0) ? 1 : (8 - w1);
    return first_sun + (n - 1) * 7;
}

static int last_sunday(int y, int m) {
    static const int mdays[12] = {31,28,31,30,31,30,31,31,30,31,30,31};
    int days = mdays[m - 1];
    if (m == 2 && ((y % 4 == 0 && y % 100 != 0) || y % 400 == 0)) days = 29;
    int wl = dow_sakamoto(y, m, days);
    return days - wl;
}

static int dst_offset_minutes(const tz_entry_t *tz, time_t utc_sec) {
    if (tz->dst_rule == TDST_NONE) return 0;
    struct tm u;
    gmtime_r(&utc_sec, &u);
    int y = u.tm_year + 1900;
    int m = u.tm_mon + 1;
    int d = u.tm_mday;
    int hm = u.tm_hour * 60 + u.tm_min;

    if (tz->dst_rule == TDST_US) {
        /* 2nd Sun Mar 02:00 local std -> 1st Sun Nov 02:00 local DST */
        int local_std_min = hm + tz->std_offset_min;
        int start_d = nth_sunday(y, 3, 2);
        int end_d   = nth_sunday(y, 11, 1);
        int start_key = (3 * 100 + start_d) * 1440 + 120;
        int end_key   = (11 * 100 + end_d) * 1440 + 60; /* 02:00 DST == 01:00 std */
        int cur_key   = (m * 100 + d) * 1440 + local_std_min;
        return (cur_key >= start_key && cur_key < end_key) ? 60 : 0;
    }
    if (tz->dst_rule == TDST_EU) {
        /* Last Sun Mar 01:00 UTC -> Last Sun Oct 01:00 UTC */
        int start_d = last_sunday(y, 3);
        int end_d   = last_sunday(y, 10);
        int start_key = (3 * 100 + start_d) * 1440 + 60;
        int end_key   = (10 * 100 + end_d) * 1440 + 60;
        int cur_key   = (m * 100 + d) * 1440 + hm;
        return (cur_key >= start_key && cur_key < end_key) ? 60 : 0;
    }
    if (tz->dst_rule == TDST_AU) {
        /* 1st Sun Oct -> 1st Sun Apr */
        int start_d = nth_sunday(y, 10, 1);
        int end_d   = nth_sunday(y, 4, 1);
        int start_key = (10 * 100 + start_d) * 1440 + 120;
        int end_key   = (4 * 100 + end_d) * 1440 + 120;
        int cur_key   = (m * 100 + d) * 1440 + hm + tz->std_offset_min;
        return (cur_key >= start_key || cur_key < end_key) ? 60 : 0;
    }
    if (tz->dst_rule == TDST_NZ) {
        /* Last Sun Sep -> 1st Sun Apr */
        int start_d = last_sunday(y, 9);
        int end_d   = nth_sunday(y, 4, 1);
        int start_key = (9 * 100 + start_d) * 1440 + 120;
        int end_key   = (4 * 100 + end_d) * 1440 + 120;
        int cur_key   = (m * 100 + d) * 1440 + hm + tz->std_offset_min;
        return (cur_key >= start_key || cur_key < end_key) ? 60 : 0;
    }
    return 0;
}

static int tool_get_time_impl(
    const char *tz_or_city,
    int64_t now_utc,
    char *out_fg_kv,
    size_t out_cap,
    char *out_json,
    size_t out_json_cap,
    char *err_buf,
    size_t err_cap
) {
    if (!tz_or_city || !tz_or_city[0]) {
        if (err_buf && err_cap) snprintf(err_buf, err_cap, "empty timezone");
        return -1;
    }
    char low[96];
    size_t j = 0;
    while (*tz_or_city == ' ' || *tz_or_city == '\t') tz_or_city++;
    while (tz_or_city[j] && j + 1 < sizeof(low)) {
        char c = tz_or_city[j];
        if (c == '_') c = ' ';
        low[j] = (char)tolower((unsigned char)c);
        j++;
    }
    while (j > 0 && (low[j - 1] == ' ' || low[j - 1] == '\t')) j--;
    low[j] = '\0';

    const tz_entry_t *found = NULL;
    for (int i = 0; kTzTable[i].key; i++) {
        char klow[64];
        size_t kl = 0;
        for (const char *kp = kTzTable[i].key; *kp && kl + 1 < sizeof(klow); kp++) {
            klow[kl++] = (*kp == '_') ? ' ' : *kp;
        }
        klow[kl] = '\0';
        if (strcmp(low, klow) == 0) {
            found = &kTzTable[i];
            break;
        }
    }
    if (!found) {
        if (err_buf && err_cap) snprintf(err_buf, err_cap, "unrecognized timezone '%s'", tz_or_city);
        return -1;
    }

    time_t utc_sec = (now_utc > 0) ? (time_t)now_utc : time(NULL);
    int total_off_min = found->std_offset_min + dst_offset_minutes(found, utc_sec);
    time_t local_sec = utc_sec + (time_t)total_off_min * 60;
    struct tm lt;
    gmtime_r(&local_sec, &lt);

    static const char *kDays[7] = {"Sunday", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday"};
    int sign = total_off_min < 0 ? -1 : 1;
    int abs_m = total_off_min < 0 ? -total_off_min : total_off_min;
    char off_str[16];
    snprintf(off_str, sizeof(off_str), "%c%02d%02d", sign < 0 ? '-' : '+', abs_m / 60, abs_m % 60);

    char date_str[16], time_str[16];
    snprintf(date_str, sizeof(date_str), "%04d-%02d-%02d", lt.tm_year + 1900, lt.tm_mon + 1, lt.tm_mday);
    snprintf(time_str, sizeof(time_str), "%02d:%02d", lt.tm_hour, lt.tm_min);

    if (out_fg_kv && out_cap > 0) {
        snprintf(
            out_fg_kv, out_cap,
            "date:" TOK_ESC "%s" TOK_ESC ",local_time:" TOK_ESC "%s" TOK_ESC
            ",timezone:" TOK_ESC "%s" TOK_ESC ",utc_offset:" TOK_ESC "%s" TOK_ESC
            ",weekday:" TOK_ESC "%s" TOK_ESC,
            date_str, time_str, found->iana, off_str, kDays[lt.tm_wday % 7]
        );
    }
    if (out_json && out_json_cap > 0) {
        snprintf(
            out_json, out_json_cap,
            "{\"ok\":true,\"date\":\"%s\",\"local_time\":\"%s\",\"timezone\":\"%s\","
            "\"utc_offset\":\"%s\",\"weekday\":\"%s\"}",
            date_str, time_str, found->iana, off_str, kDays[lt.tm_wday % 7]
        );
    }
    return 0;
}

int tool_get_time(
    const char *tz_or_city,
    int64_t now_utc,
    char *out_fg_kv,
    size_t out_cap,
    char *err_buf,
    size_t err_cap
) {
    return tool_get_time_impl(tz_or_city, now_utc, out_fg_kv, out_cap, NULL, 0, err_buf, err_cap);
}

/* -------------------------------------------------------------------------
 * Zero-dependency plain HTTP/1.1 client with strict connect + I/O timeouts
 * ------------------------------------------------------------------------- */

static int decode_chunked(char *buf, size_t len, size_t *out_len) {
    char *r = buf;
    char *end = buf + len;
    char *w = buf;
    for (;;) {
        char *crlf = strstr(r, "\r\n");
        if (!crlf || crlf >= end) break;
        char *hex_end = NULL;
        unsigned long chunk_sz = strtoul(r, &hex_end, 16);
        if (hex_end == r) break;
        r = crlf + 2;
        if (chunk_sz == 0) break;
        if (r + chunk_sz > end) chunk_sz = (unsigned long)(end - r);
        memmove(w, r, chunk_sz);
        w += chunk_sz;
        r += chunk_sz;
        if (r + 2 <= end && r[0] == '\r' && r[1] == '\n') r += 2;
    }
    *w = '\0';
    *out_len = (size_t)(w - buf);
    return 0;
}

static const char *ci_strstr(const char *hay, const char *needle) {
    size_t nl = strlen(needle);
    if (nl == 0) return hay;
    for (const char *p = hay; *p; p++) {
        if (strncasecmp(p, needle, nl) == 0) return p;
    }
    return NULL;
}

int biscuit_http_request(
    const char *host,
    const char *port,
    const char *method,
    const char *path,
    const char *extra_headers,
    const char *body,
    int timeout_ms,
    int *out_status,
    char *out_body,
    size_t out_body_cap
) {
    if (out_status) *out_status = 0;
    if (out_body && out_body_cap > 0) out_body[0] = '\0';

    struct addrinfo hints, *res = NULL;
    memset(&hints, 0, sizeof(hints));
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    if (getaddrinfo(host, port, &hints, &res) != 0 || !res) return -1;

    int fd = -1;
    for (struct addrinfo *ai = res; ai; ai = ai->ai_next) {
        fd = socket(ai->ai_family, ai->ai_socktype, ai->ai_protocol);
        if (fd < 0) continue;

        int flags = fcntl(fd, F_GETFL, 0);
        if (flags >= 0) fcntl(fd, F_SETFL, flags | O_NONBLOCK);

        int rc = connect(fd, ai->ai_addr, ai->ai_addrlen);
        if (rc < 0 && errno == EINPROGRESS) {
            struct pollfd pfd = { fd, POLLOUT, 0 };
            int pr = poll(&pfd, 1, timeout_ms);
            if (pr <= 0) { close(fd); fd = -1; continue; }
            int so_err = 0;
            socklen_t sl = sizeof(so_err);
            if (getsockopt(fd, SOL_SOCKET, SO_ERROR, &so_err, &sl) != 0 || so_err != 0) {
                close(fd); fd = -1; continue;
            }
        } else if (rc < 0) {
            close(fd); fd = -1; continue;
        }
        if (flags >= 0) fcntl(fd, F_SETFL, flags); /* restore blocking with timeouts */
        break;
    }
    freeaddrinfo(res);
    if (fd < 0) return -1;

    struct timeval tv;
    tv.tv_sec = timeout_ms / 1000;
    tv.tv_usec = (timeout_ms % 1000) * 1000;
    setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));

    size_t blen = body ? strlen(body) : 0;
    char req[2048];
    int rlen;
    if (blen > 0) {
        rlen = snprintf(
            req, sizeof(req),
            "%s %s HTTP/1.1\r\nHost: %s\r\nConnection: close\r\n"
            "Content-Type: application/json\r\nContent-Length: %zu\r\n%s\r\n%s",
            method, path, host, blen, extra_headers ? extra_headers : "", body
        );
    } else {
        rlen = snprintf(
            req, sizeof(req),
            "%s %s HTTP/1.1\r\nHost: %s\r\nConnection: close\r\n%s\r\n",
            method, path, host, extra_headers ? extra_headers : ""
        );
    }
    if (rlen <= 0 || rlen >= (int)sizeof(req)) {
        close(fd);
        return -1;
    }

    size_t sent = 0;
    while (sent < (size_t)rlen) {
        ssize_t n = send(fd, req + sent, (size_t)rlen - sent, 0);
        if (n <= 0) { close(fd); return -1; }
        sent += (size_t)n;
    }

    char raw[16384];
    size_t rcv = 0;
    while (rcv + 1 < sizeof(raw)) {
        ssize_t n = recv(fd, raw + rcv, sizeof(raw) - 1 - rcv, 0);
        if (n <= 0) break;
        rcv += (size_t)n;
    }
    raw[rcv] = '\0';
    close(fd);

    if (rcv == 0) return -1;
    int status = 0;
    if (sscanf(raw, "HTTP/%*d.%*d %d", &status) != 1) return -1;
    if (out_status) *out_status = status;

    char *hdr_end = strstr(raw, "\r\n\r\n");
    if (!hdr_end) return 0;
    char *payload = hdr_end + 4;
    size_t plen = rcv - (size_t)(payload - raw);

    /* Case-insensitive check for Transfer-Encoding: chunked */
    int is_chunked = 0;
    *hdr_end = '\0';
    for (char *p = raw; *p; p++) {
        if (strncasecmp(p, "transfer-encoding:", 18) == 0 && ci_strstr(p, "chunked")) {
            is_chunked = 1;
            break;
        }
    }
    if (out_body && out_body_cap > 0) {
        size_t copy = plen < out_body_cap - 1 ? plen : out_body_cap - 1;
        memcpy(out_body, payload, copy);
        out_body[copy] = '\0';
        if (is_chunked) {
            size_t dlen = copy;
            decode_chunked(out_body, copy, &dlen);
        }
    }
    return 0;
}

void tool_url_encode(const char *src, char *dst, size_t cap) {
    if (!dst || cap == 0) return;
    static const char hex[] = "0123456789ABCDEF";
    size_t w = 0;
    for (const unsigned char *p = (const unsigned char *)src; p && *p && w + 4 < cap; p++) {
        unsigned char c = *p;
        if (isalnum(c) || c == '-' || c == '_' || c == '.' || c == '~') {
            dst[w++] = (char)c;
        } else {
            dst[w++] = '%';
            dst[w++] = hex[c >> 4];
            dst[w++] = hex[c & 0x0Fu];
        }
    }
    dst[w] = '\0';
}

static void url_encode(const char *src, char *dst, size_t cap) {
    tool_url_encode(src, dst, cap);
}

void tool_wiki_slug_encode(const char *src, char *dst, size_t cap) {
    if (!dst || cap == 0) return;
    static const char hex[] = "0123456789ABCDEF";
    size_t w = 0;
    for (const unsigned char *p = (const unsigned char *)src; p && *p && w + 4 < cap; p++) {
        unsigned char c = *p;
        if (c == ' ') {
            dst[w++] = '_';
        } else if (isalnum(c) || c == '-' || c == '_' || c == '.' || c == '~') {
            dst[w++] = (char)c;
        } else {
            dst[w++] = '%';
            dst[w++] = hex[c >> 4];
            dst[w++] = hex[c & 0x0Fu];
        }
    }
    dst[w] = '\0';
}

int tool_sanitize_search_query(const char *in, char *out, size_t out_cap) {
    if (!in || !out || out_cap < 2) return -1;
    out[0] = '\0';
    size_t w = 0;
    int prev_sp = 1;
    for (const unsigned char *p = (const unsigned char *)in; *p && w + 1 < out_cap && w < 128u; p++) {
        unsigned char c = *p;
        if (c < 0x20u || c == 0x7Fu || isspace(c)) {
            if (!prev_sp && w + 1 < out_cap && w < 128u) {
                out[w++] = ' ';
                prev_sp = 1;
            }
            continue;
        }
        out[w++] = (char)c;
        prev_sp = 0;
    }
    while (w > 0 && out[w - 1] == ' ') w--;
    out[w] = '\0';
    return (w > 0) ? 0 : -1;
}

void tool_format_today_utc(char out[16]) {
    if (!out) return;
    time_t now_t = time(NULL);
    struct tm now_tm;
    gmtime_r(&now_t, &now_tm);
    snprintf(out, 16, "%04d-%02d-%02d",
             now_tm.tm_year + 1900, now_tm.tm_mon + 1, now_tm.tm_mday);
}

static int ci_word_match_at(const char *hay, size_t hlen, size_t pos, const char *word, size_t wlen, int allow_suffix) {
    if (pos > 0 && isalnum((unsigned char)hay[pos - 1])) return 0;
    if (pos + wlen > hlen) return 0;
    if (strncasecmp(hay + pos, word, wlen) != 0) return 0;
    size_t end = pos + wlen;
    if (end == hlen || !isalnum((unsigned char)hay[end])) return 1;
    if (allow_suffix && wlen >= 5) {
        const char *tail = hay + end;
        size_t rem = hlen - end;
        static const char *kSuf[] = {"s", "es", "ed", "er", "ers", "ing", "est", NULL};
        for (int i = 0; kSuf[i]; i++) {
            size_t sl = strlen(kSuf[i]);
            if (rem >= sl && strncasecmp(tail, kSuf[i], sl) == 0 &&
                (end + sl == hlen || !isalnum((unsigned char)tail[sl]))) {
                return 1;
            }
        }
    }
    return 0;
}

static const char *ci_find_word(const char *hay, const char *word, int allow_suffix) {
    if (!hay || !word || !word[0]) return NULL;
    size_t hlen = strlen(hay);
    size_t wlen = strlen(word);
    if (wlen > hlen) return NULL;
    for (size_t i = 0; i + wlen <= hlen; i++) {
        if (ci_word_match_at(hay, hlen, i, word, wlen, allow_suffix)) return hay + i;
    }
    return NULL;
}

static int is_entity_minor_word(const char *w) {
    static const char *kMinor[] = {"of", "the", "and", "in", "on", "at", "for", "de", "la", "von", "van", NULL};
    for (int i = 0; kMinor[i]; i++) {
        if (strcasecmp(w, kMinor[i]) == 0) return 1;
    }
    return 0;
}

static int is_known_acronym(const char *w) {
    static const char *kAcr[] = {
        "us", "uk", "eu", "un", "la", "sf", "ny", "ai", "go", "usa", "nyc",
        "ibm", "amd", "mit", "bbc", "cnn", "fbi", "cia", "fda", "sec", "nfl",
        "nba", "mlb", "nhl", "ufc", "aws", "gcp", "api", "cpu", "gpu", "ram",
        "usb", "led", "ios", "php", "sql", "css", "ceo", "cfo", "cto", NULL
    };
    for (int i = 0; kAcr[i]; i++) {
        if (strcasecmp(w, kAcr[i]) == 0) return 1;
    }
    return 0;
}

static void normalize_entity_case(char *s) {
    if (!s || !s[0]) return;
    int word_count = 0;
    int all_alpha_upper = 1;
    for (char *p = s; *p; ) {
        while (*p == ' ') p++;
        if (!*p) break;
        word_count++;
        while (*p && *p != ' ') {
            unsigned char c = (unsigned char)*p;
            if (isalpha(c) && !isupper(c)) all_alpha_upper = 0;
            p++;
        }
    }
    int wi = 0;
    for (char *p = s; *p; ) {
        while (*p == ' ') p++;
        if (!*p) break;
        char *ws = p;
        while (*p && *p != ' ') p++;
        size_t wl = (size_t)(p - ws);
        char wbuf[96];
        if (wl >= sizeof(wbuf)) wl = sizeof(wbuf) - 1;
        memcpy(wbuf, ws, wl);
        wbuf[wl] = '\0';

        int has_alpha = 0, has_upper = 0, has_lower = 0, has_digit = 0;
        for (size_t i = 0; i < wl; i++) {
            unsigned char c = (unsigned char)wbuf[i];
            if (isdigit(c)) has_digit = 1;
            else if (isalpha(c)) {
                has_alpha = 1;
                if (isupper(c)) has_upper = 1;
                if (islower(c)) has_lower = 1;
            }
        }
        if (has_alpha && !has_digit) {
            if (!has_upper && has_lower) {
                if (wi == 0 || !is_entity_minor_word(wbuf)) {
                    ws[0] = (char)toupper((unsigned char)ws[0]);
                }
            } else if (has_upper && !has_lower && all_alpha_upper && word_count >= 2 &&
                       wl >= 3 && !is_known_acronym(wbuf)) {
                ws[0] = (char)toupper((unsigned char)ws[0]);
                for (size_t i = 1; i < wl; i++) {
                    ws[i] = (char)tolower((unsigned char)ws[i]);
                }
            }
        }
        wi++;
    }
}

int tool_extract_search_query(const char *prompt, char *out, size_t out_cap) {
    char clean[160];
    if (tool_sanitize_search_query(prompt, clean, sizeof(clean)) != 0) return -1;
    const char *p = clean;
    static const char *kPrefixes[] = {
        "can you please search the web for ", "please search the web for ",
        "can you search the web for ", "search the web for ",
        "search the internet for ", "search online for ",
        "search google for ", "search wikipedia for ",
        "can you please tell me ", "could you please tell me ",
        "can you tell me ", "could you tell me ", "please tell me ",
        "can you search for ", "please search for ", "please look up ",
        "tell me about ", "what is the ", "what are the ",
        "what is ", "what was ", "what were ", "what are ",
        "who is the ", "who is ", "who was ", "who were ",
        "where is the ", "where is ", "where was ",
        "when did ", "when was ", "when is ",
        "why is ", "why do ", "why did ",
        "explain ", "define ", "search for ", "look up ",
        "find out ",
        NULL
    };
    for (int pass = 0; pass < 3; pass++) {
        int matched = 0;
        for (int i = 0; kPrefixes[i]; i++) {
            size_t pl = strlen(kPrefixes[i]);
            if (strncasecmp(p, kPrefixes[i], pl) == 0 && p[pl] != '\0') {
                p += pl;
                matched = 1;
                break;
            }
        }
        if (!matched) break;
    }
    size_t len = strlen(p);
    while (len > 0 && (p[len - 1] == '?' || p[len - 1] == '!' || p[len - 1] == '.' || p[len - 1] == ' ')) {
        len--;
    }
    if (len == 0) {
        return tool_sanitize_search_query(clean, out, out_cap);
    }
    if (len >= out_cap) len = out_cap - 1;
    memcpy(out, p, len);
    out[len] = '\0';
    return 0;
}

static int is_search_stopword(const char *tok);

int tool_extract_entity_candidate(const char *query, char *out, size_t out_cap) {
    if (!out || out_cap < 2) return -1;
    out[0] = '\0';
    char clean[160];
    if (tool_sanitize_search_query(query, clean, sizeof(clean)) != 0) return -1;
    size_t clen = strlen(clean);
    while (clen > 0 && (clean[clen - 1] == '?' || clean[clen - 1] == '!' || clean[clen - 1] == '.' || clean[clen - 1] == ' ')) {
        clean[--clen] = '\0';
    }
    if (clen < 2) return -1;

    /* Reject list, superlative, distance, and comparison queries (use list=search instead). */
    static const char *kRejectWords[] = {
        "tallest", "largest", "biggest", "highest", "smallest", "lowest",
        "longest", "shortest", "fastest", "slowest", "oldest", "youngest",
        "richest", "poorest", "deepest", "widest", "heaviest", "lightest",
        "most", "least", "best", "worst", "top", "list", "buildings",
        "cities", "countries", "mountains", "rivers", "distance", "far",
        "from", "between", "versus", "vs", "compare", "difference",
        "closer", "further", "farther", "miles", "km", "kilometers", NULL
    };
    for (int i = 0; kRejectWords[i]; i++) {
        if (ci_find_word(clean, kRejectWords[i], 0) != NULL) return -1;
    }

    char buf[160];
    snprintf(buf, sizeof(buf), "%s", clean);
    char *p = buf;
    static const char *kLead[] = {
        "can you please search the web for ", "please search the web for ",
        "can you search the web for ", "search the web for ",
        "search the internet for ", "search online for ",
        "search google for ", "search wikipedia for ",
        "can you please tell me ", "could you please tell me ",
        "can you tell me ", "could you tell me ", "please tell me ",
        "can you search for ", "please search for ", "please look up ",
        "search for ", "look up ", "find out ", "tell me about ", "tell me ",
        "how old is ", "how old was ", "how old are ", "how old ",
        "what is the current ceo of ", "what is the ceo of ",
        "what's the current ceo of ", "what's the ceo of ",
        "who is the current ceo of ", "who is the ceo of ",
        "who's the current ceo of ", "who's the ceo of ",
        "current ceo of ", "ceo of ",
        "who is the current founder of ", "who is the founder of ",
        "who's the founder of ", "founder of ", "founders of ",
        "who is the current president of ", "who is the president of ",
        "president of ",
        "who is the current prime minister of ", "who is the prime minister of ",
        "prime minister of ",
        "what is the age of ", "what's the age of ",
        "what is the birthday of ", "what's the birthday of ",
        "what is the net worth of ", "what's the net worth of ",
        "what is the population of ", "what's the population of ",
        "what is the capital of ", "what's the capital of ",
        "what is the height of ", "what's the height of ",
        "when was ", "when is ", "when did ", "where was ", "where is ",
        "what is the ", "what are the ", "what is ", "what was ", "what were ", "what are ",
        "who is the ", "who is ", "who was ", "who were ",
        "explain ", "define ", NULL
    };
    for (int pass = 0; pass < 3; pass++) {
        int matched = 0;
        for (int i = 0; kLead[i]; i++) {
            size_t pl = strlen(kLead[i]);
            if (strncasecmp(p, kLead[i], pl) == 0 && p[pl] != '\0') {
                p += pl;
                while (*p == ' ') p++;
                matched = 1;
                break;
            }
        }
        if (!matched) break;
    }

    static const char *kTrail[] = {
        " right now", " currently", " now", " today",
        " latest stable release version", " latest version", " release",
        " date of birth", " birth date", " birthdate", " birthday",
        " net worth", " current ceo", " current president", " current founder",
        " population", " capital", " height", " biography", " wikipedia",
        " age", " old", " born", " dob", " ceo", " president",
        " founder", " founders", " bio", " wiki",
        " is", " was", " are", " were", NULL
    };
    size_t len = strlen(p);
    for (int pass = 0; pass < 4; pass++) {
        int matched = 0;
        while (len > 0 && (p[len - 1] == ' ' || p[len - 1] == '?' || p[len - 1] == '!' || p[len - 1] == '.')) {
            p[--len] = '\0';
        }
        for (int i = 0; kTrail[i]; i++) {
            size_t tl = strlen(kTrail[i]);
            if (len > tl && strcasecmp(p + len - tl, kTrail[i]) == 0) {
                len -= tl;
                p[len] = '\0';
                matched = 1;
                break;
            }
        }
        /* Strip trailing possessive ('s or curly ’s) left behind by e.g. "Elon Musk's age" */
        if (len > 2 && p[len - 2] == '\'' && (p[len - 1] == 's' || p[len - 1] == 'S')) {
            len -= 2;
            p[len] = '\0';
            matched = 1;
        } else if (len > 4 && (unsigned char)p[len - 4] == 0xE2u &&
                   (unsigned char)p[len - 3] == 0x80u &&
                   (unsigned char)p[len - 2] == 0x99u &&
                   (p[len - 1] == 's' || p[len - 1] == 'S')) {
            len -= 4;
            p[len] = '\0';
            matched = 1;
        }
        if (!matched) break;
    }
    while (*p == ' ') p++;
    len = strlen(p);
    while (len > 0 && p[len - 1] == ' ') p[--len] = '\0';
    if (len < 2 || len > 80) return -1;

    /* Validate 1..5 words and at least one non-stopword content token */
    int words = 0, content_words = 0;
    for (const char *q = p; *q; ) {
        while (*q == ' ') q++;
        if (!*q) break;
        words++;
        const char *ws = q;
        while (*q && *q != ' ') q++;
        char tok[64];
        size_t tl = (size_t)(q - ws);
        if (tl >= sizeof(tok)) tl = sizeof(tok) - 1;
        memcpy(tok, ws, tl);
        tok[tl] = '\0';
        size_t a = 0, b = tl;
        while (a < b && !isalnum((unsigned char)tok[a])) a++;
        while (b > a && !isalnum((unsigned char)tok[b - 1])) b--;
        tok[b] = '\0';
        if (b - a >= 2 && !is_search_stopword(tok + a)) content_words++;
    }
    if (words == 0 || words > 5 || content_words == 0) return -1;

    if (len >= out_cap) len = out_cap - 1;
    memcpy(out, p, len);
    out[len] = '\0';
    normalize_entity_case(out);
    return 0;
}

/* Strip residual HTML tags/entities, collapse whitespace, and cleanly truncate on sentence/word/UTF-8 boundary. */
size_t tool_clean_and_truncate_snippet(const char *src, char *dst, size_t dst_cap, size_t max_bytes) {
    if (!dst || dst_cap == 0) return 0;
    dst[0] = '\0';
    if (!src || !src[0]) return 0;
    size_t limit = max_bytes;
    if (limit == 0 || limit >= dst_cap) limit = dst_cap - 1;

    size_t w = 0;
    int in_tag = 0;
    int prev_sp = 1;
    int was_truncated = 0;
    for (const unsigned char *p = (const unsigned char *)src; *p; ) {
        unsigned char c = *p;
        if (in_tag) {
            if (c == '>') in_tag = 0;
            p++;
            continue;
        }
        if (c == '<') {
            in_tag = 1;
            p++;
            continue;
        }
        if (c == '&') {
            const char *semi = strchr((const char *)p, ';');
            if (semi && (size_t)(semi - (const char *)p) <= 10) {
                char ent[12];
                size_t el = (size_t)(semi - (const char *)p) + 1;
                memcpy(ent, p, el);
                ent[el] = '\0';
                char rep = 0;
                if (strcmp(ent, "&amp;") == 0) rep = '&';
                else if (strcmp(ent, "&lt;") == 0) rep = '<';
                else if (strcmp(ent, "&gt;") == 0) rep = '>';
                else if (strcmp(ent, "&quot;") == 0) rep = '"';
                else if (strcmp(ent, "&#39;") == 0 || strcmp(ent, "&apos;") == 0) rep = '\'';
                else if (strcmp(ent, "&nbsp;") == 0) rep = ' ';
                if (rep != 0) {
                    if (rep == ' ') {
                        if (!prev_sp) {
                            if (w >= limit) { was_truncated = 1; break; }
                            dst[w++] = ' '; prev_sp = 1;
                        }
                    } else {
                        if (w >= limit) { was_truncated = 1; break; }
                        dst[w++] = rep; prev_sp = 0;
                    }
                    p += el;
                    continue;
                }
            }
        }
        if (c < 0x20u || c == 0x7Fu || c == '\n' || c == '\r' || c == '\t' || c == ' ') {
            if (!prev_sp) {
                if (w >= limit) { was_truncated = 1; break; }
                dst[w++] = ' ';
                prev_sp = 1;
            }
            p++;
            continue;
        }
        /* Copy complete UTF-8 sequence without splitting multibyte chars */
        size_t ulen = 1;
        if ((c & 0xE0u) == 0xC0u) ulen = 2;
        else if ((c & 0xF0u) == 0xE0u) ulen = 3;
        else if ((c & 0xF8u) == 0xF0u) ulen = 4;
        for (size_t k = 1; k < ulen; k++) {
            if (!p[k]) { ulen = k; break; }
        }
        if (w + ulen > limit) { was_truncated = 1; break; }
        memcpy(dst + w, p, ulen);
        w += ulen;
        p += ulen;
        prev_sp = 0;
    }
    while (w > 0 && dst[w - 1] == ' ') w--;

    /* If we truncated before the end of src, snap cleanly to sentence end or word end. */
    if (was_truncated) {
        size_t min_sent = (limit > 400) ? 280 : (limit / 6);
        if (min_sent < 48 && limit >= 96) min_sent = 48;
        size_t sent_cut = 0;
        for (size_t i = min_sent; i < w; i++) {
            if ((dst[i] == '.' || dst[i] == '!' || dst[i] == '?') &&
                (i + 1 == w || dst[i + 1] == ' ')) {
                sent_cut = i + 1;
            }
        }
        if (sent_cut > 0) {
            w = sent_cut;
        } else {
            size_t sp = w;
            while (sp > limit / 2 && dst[sp - 1] != ' ') sp--;
            if (sp > limit / 2) {
                w = sp - 1;
                while (w > 0 && (dst[w - 1] == ',' || dst[w - 1] == ';' || dst[w - 1] == ' ')) w--;
            }
        }
    }
    dst[w] = '\0';
    return w;
}

int tool_parse_wikipedia_summary(
    const char *json,
    char *out_title,
    size_t title_cap,
    char *out_snippet,
    size_t snip_cap
) {
    if (out_title && title_cap > 0) out_title[0] = '\0';
    if (out_snippet && snip_cap > 0) out_snippet[0] = '\0';
    if (!json || !json[0]) return -1;

    char type[96];
    if (biscuit_json_get_str(json, "type", type, sizeof(type)) == 0) {
        if (strcmp(type, "disambiguation") == 0 ||
            strcmp(type, "no-extract") == 0 ||
            strstr(type, "not_found") != NULL) {
            return -1;
        }
    }
    char raw_title[160];
    raw_title[0] = '\0';
    biscuit_json_get_str(json, "title", raw_title, sizeof(raw_title));

    char raw_ext[4096];
    if (biscuit_json_get_str(json, "extract", raw_ext, sizeof(raw_ext)) != 0 || !raw_ext[0]) {
        return -1;
    }
    char cleaned[1024];
    size_t clen = tool_clean_and_truncate_snippet(raw_ext, cleaned, sizeof(cleaned), WEB_SEARCH_SNIPPET_MAX);
    if (clen < 16) return -1;

    if (out_title && title_cap > 0) {
        tool_clean_and_truncate_snippet(raw_title, out_title, title_cap, title_cap - 1);
    }
    if (out_snippet && snip_cap > 0) {
        size_t copy = clen < snip_cap - 1 ? clen : snip_cap - 1;
        memcpy(out_snippet, cleaned, copy);
        out_snippet[copy] = '\0';
    }
    return 0;
}

static int is_disambiguation_extract(const char *txt) {
    if (!txt || !txt[0]) return 0;
    if (ci_strstr(txt, "may refer to:") != NULL) return 1;
    if (ci_strstr(txt, "most commonly refers to:") != NULL) return 1;
    if (ci_strstr(txt, "can refer to:") != NULL) return 1;
    if (ci_strstr(txt, "usually refers to:") != NULL) return 1;
    return 0;
}

int tool_parse_wikipedia_extract(
    const char *json,
    char *out_title,
    size_t title_cap,
    char *out_snippet,
    size_t snip_cap
) {
    if (out_title && title_cap > 0) out_title[0] = '\0';
    if (out_snippet && snip_cap > 0) out_snippet[0] = '\0';
    if (!json || !json[0]) return -1;

    const char *pages = strstr(json, "\"pages\"");
    if (!pages) return -1;
    pages = strchr(pages, '[');
    if (!pages) return -1;
    const char *p = pages + 1;
    while (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n') p++;
    if (*p != '{') return -1;

    int missing = 0;
    if (biscuit_json_get_bool(p, "missing", &missing) == 0 && missing) {
        return -1;
    }
    char raw_title[160];
    raw_title[0] = '\0';
    biscuit_json_get_str(p, "title", raw_title, sizeof(raw_title));

    char raw_ext[4096];
    if (biscuit_json_get_str(p, "extract", raw_ext, sizeof(raw_ext)) != 0 || !raw_ext[0]) {
        return -1;
    }
    if (is_disambiguation_extract(raw_ext)) return -1;

    char cleaned[1024];
    size_t clen = tool_clean_and_truncate_snippet(raw_ext, cleaned, sizeof(cleaned), WEB_SEARCH_SNIPPET_MAX);
    if (clen < 16) return -1;

    if (out_title && title_cap > 0) {
        tool_clean_and_truncate_snippet(raw_title, out_title, title_cap, title_cap - 1);
    }
    if (out_snippet && snip_cap > 0) {
        size_t copy = clen < snip_cap - 1 ? clen : snip_cap - 1;
        memcpy(out_snippet, cleaned, copy);
        out_snippet[copy] = '\0';
    }
    return 0;
}

int tool_should_keep_search_snippet(const char *query, const char *search_snip, const char *hyd_snip) {
    if (!query || !search_snip || !search_snip[0]) return 0;
    if (!hyd_snip || !hyd_snip[0]) return 1;

    if ((ci_find_word(query, "age", 0) != NULL ||
         ci_find_word(query, "old", 0) != NULL ||
         ci_find_word(query, "birthday", 0) != NULL) &&
        ci_find_word(search_snip, "born", 0) != NULL &&
        ci_find_word(hyd_snip, "born", 0) == NULL) {
        return 1;
    }

    static const char *kAttrs[] = {
        "ceo", "tallest", "largest", "biggest", "highest", "oldest", "youngest",
        "longest", "fastest", "distance", "height", "population", "capital",
        "president", "founder", "age", "born", "birthday", "worth", "inventor",
        "author", "director", "elevation", "altitude", NULL
    };
    for (int i = 0; kAttrs[i]; i++) {
        if (ci_find_word(query, kAttrs[i], 0) != NULL &&
            ci_find_word(search_snip, kAttrs[i], 1) != NULL &&
            ci_find_word(hyd_snip, kAttrs[i], 1) == NULL) {
            return 1;
        }
    }
    return 0;
}

int tool_parse_ddg_instant_answer(
    const char *json,
    char *out_title,
    size_t title_cap,
    char *out_snippet,
    size_t snip_cap
) {
    if (out_title && title_cap > 0) out_title[0] = '\0';
    if (out_snippet && snip_cap > 0) out_snippet[0] = '\0';
    if (!json || !json[0]) return -1;

    char raw_title[160];
    raw_title[0] = '\0';
    biscuit_json_get_str(json, "Heading", raw_title, sizeof(raw_title));

    char raw_txt[4096];
    raw_txt[0] = '\0';
    if (biscuit_json_get_str(json, "AbstractText", raw_txt, sizeof(raw_txt)) != 0 || !raw_txt[0]) {
        if (biscuit_json_get_str(json, "Answer", raw_txt, sizeof(raw_txt)) != 0 || !raw_txt[0]) {
            if (biscuit_json_get_str(json, "Definition", raw_txt, sizeof(raw_txt)) != 0 || !raw_txt[0]) {
                const char *rt = strstr(json, "\"RelatedTopics\"");
                if (rt) {
                    biscuit_json_get_str(rt, "Text", raw_txt, sizeof(raw_txt));
                }
            }
        }
    }
    if (!raw_txt[0]) return -1;

    char cleaned[1024];
    size_t clen = tool_clean_and_truncate_snippet(raw_txt, cleaned, sizeof(cleaned), WEB_SEARCH_SNIPPET_MAX);
    if (clen < 8) return -1;

    if (out_title && title_cap > 0) {
        tool_clean_and_truncate_snippet(raw_title, out_title, title_cap, title_cap - 1);
    }
    if (out_snippet && snip_cap > 0) {
        size_t copy = clen < snip_cap - 1 ? clen : snip_cap - 1;
        memcpy(out_snippet, cleaned, copy);
        out_snippet[copy] = '\0';
    }
    return 0;
}

static int is_search_stopword(const char *tok) {
    static const char *kStop[] = {
        "age", "old", "born", "birthday", "how", "far", "from", "much", "many",
        "best", "should", "would", "could", "can", "do", "does", "did", "go",
        "buy", "take", "walk", "there", "where", "when", "what", "who", "why",
        "which", "is", "are", "was", "were", "the", "a", "an", "in", "on", "of",
        "to", "for", "with", "about", "your", "my", "me", "i", "you", "it",
        "this", "that", "or", "and", "not", "no", "yes", "current", "currently",
        "now", "today", "latest", "tell", "search", "web", "look", "up", "find",
        "ceo", "distance", "height", "population", "net", "worth", "founder",
        NULL
    };
    for (int i = 0; kStop[i]; i++) {
        if (strcasecmp(tok, kStop[i]) == 0) return 1;
    }
    return 0;
}

static int is_bibliography_snippet(const char *snip) {
    if (!snip || !snip[0]) return 0;
    if (ci_strstr(snip, "Archived from the original") != NULL) return 1;
    if (ci_strstr(snip, "Retrieved ") != NULL) return 1;
    if (ci_find_word(snip, "ISBN", 0) != NULL) return 1;
    for (const char *p = snip; *p; p++) {
        if ((p[0] == 'p' || p[0] == 'P') && (p == snip || !isalnum((unsigned char)p[-1]))) {
            const char *q = p + 1;
            if (*q == 'p' || *q == 'P') q++;
            if (q[0] == '.' && q[1] == ' ' && isdigit((unsigned char)q[2])) return 1;
        }
    }
    return 0;
}

static int score_wiki_search_hit(const char *query, const char *title, const char *snippet) {
    if (!query || !query[0]) return -1;
    char qbuf[160];
    snprintf(qbuf, sizeof(qbuf), "%s", query);

    /* Deduplicate up to 16 content keywords from query */
    char kws[16][40];
    int nkw = 0;
    char *p = qbuf;
    while (*p && nkw < 16) {
        while (*p && !isalnum((unsigned char)*p)) p++;
        if (!*p) break;
        char *start = p;
        while (*p && isalnum((unsigned char)*p)) p++;
        char saved = *p;
        *p = '\0';
        if (strlen(start) >= 2 && !is_search_stopword(start)) {
            int dup = 0;
            for (int j = 0; j < nkw; j++) {
                if (strcasecmp(kws[j], start) == 0) { dup = 1; break; }
            }
            if (!dup) {
                snprintf(kws[nkw], sizeof(kws[nkw]), "%s", start);
                nkw++;
            }
        }
        *p = saved;
    }
    if (nkw == 0) return -1;

    int title_hits = 0, snip_hits = 0, any_hits = 0;
    for (int i = 0; i < nkw; i++) {
        int in_t = (title && ci_find_word(title, kws[i], 1) != NULL);
        int in_s = (snippet && ci_find_word(snippet, kws[i], 1) != NULL);
        if (in_t) title_hits++;
        if (in_s) snip_hits++;
        if (in_t || in_s) any_hits++;
    }

    int score = title_hits * 5 + snip_hits * 1;
    int exact_entity = 0;
    char entity[96];
    if (title && tool_extract_entity_candidate(query, entity, sizeof(entity)) == 0 &&
        strcasecmp(title, entity) == 0) {
        score += 8;
        exact_entity = 1;
    }

    /* Penalize controversy/feud/scandal titles unless the query explicitly asks for them */
    static const char *kDrama[] = {
        "feud", "scandal", "controversy", "criticism", "dispute", "allegations", "allegation", NULL
    };
    if (title) {
        for (int i = 0; kDrama[i]; i++) {
            if (ci_find_word(title, kDrama[i], 0) != NULL &&
                ci_find_word(query, kDrama[i], 0) == NULL) {
                score -= 10;
            }
        }
    }

    /* Reject or penalize bibliography / citation fragments without a strong title match */
    if (is_bibliography_snippet(snippet)) {
        int strong_title = exact_entity || title_hits >= 2 || (nkw == 1 && title_hits == 1);
        if (!strong_title) return -100;
        score -= 4;
    }

    /* Enforce strict minimum relevance threshold */
    if (score <= 0) return -1;
    if (title_hits == 0 && snip_hits < 2) return -1;
    if (nkw >= 2 && nkw <= 4 && any_hits * 2 < nkw) return -1;
    if (nkw > 4 && any_hits < 2) return -1;
    return score;
}

int tool_parse_wikipedia_search(
    const char *json,
    const char *query,
    char *out_title,
    size_t title_cap,
    char *out_snippet,
    size_t snip_cap
) {
    if (out_title && title_cap > 0) out_title[0] = '\0';
    if (out_snippet && snip_cap > 0) out_snippet[0] = '\0';
    if (!json || !json[0]) return -1;

    const char *arr = strstr(json, "\"search\"");
    if (!arr) return -1;
    arr = strchr(arr, '[');
    if (!arr) return -1;
    const char *p = arr + 1;

    int best_score = 0;
    char best_title[160];
    char best_snip[1024];
    best_title[0] = best_snip[0] = '\0';

    for (int idx = 0; idx < 5; idx++) {
        while (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n' || *p == ',') p++;
        if (*p != '{') break;
        const char *obj_start = p;
        int depth = 0, in_str = 0, esc = 0;
        while (*p) {
            char c = *p++;
            if (in_str) {
                if (esc) esc = 0;
                else if (c == '\\') esc = 1;
                else if (c == '"') in_str = 0;
            } else {
                if (c == '"') in_str = 1;
                else if (c == '{') depth++;
                else if (c == '}') {
                    depth--;
                    if (depth == 0) break;
                }
            }
        }
        size_t obj_len = (size_t)(p - obj_start);
        if (depth != 0 || obj_len == 0 || obj_len >= 4096) break;
        char obj[4096];
        memcpy(obj, obj_start, obj_len);
        obj[obj_len] = '\0';

        char raw_title[160], raw_snip[2048];
        raw_title[0] = raw_snip[0] = '\0';
        biscuit_json_get_str(obj, "title", raw_title, sizeof(raw_title));
        if (biscuit_json_get_str(obj, "snippet", raw_snip, sizeof(raw_snip)) != 0 || !raw_snip[0]) {
            continue;
        }
        char ctitle[160], csnip[1024];
        tool_clean_and_truncate_snippet(raw_title, ctitle, sizeof(ctitle), sizeof(ctitle) - 1);
        size_t clen = tool_clean_and_truncate_snippet(raw_snip, csnip, sizeof(csnip), WEB_SEARCH_SNIPPET_MAX);
        if (clen < 16) continue;

        int sc = score_wiki_search_hit(query, ctitle, csnip);
        if (sc > best_score) {
            best_score = sc;
            snprintf(best_title, sizeof(best_title), "%s", ctitle);
            snprintf(best_snip, sizeof(best_snip), "%s", csnip);
        }
    }

    if (best_score <= 0 || !best_snip[0]) return -1;
    if (out_title && title_cap > 0) snprintf(out_title, title_cap, "%s", best_title);
    if (out_snippet && snip_cap > 0) snprintf(out_snippet, snip_cap, "%s", best_snip);
    return 0;
}

static int64_t tools_now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (int64_t)ts.tv_sec * 1000LL + (int64_t)(ts.tv_nsec / 1000000LL);
}

static const char *find_curl_bin(void) {
    const char *env_bin = getenv("BISCUIT_CURL_BIN");
    if (env_bin && env_bin[0]) {
        return (access(env_bin, X_OK) == 0) ? env_bin : NULL;
    }
    static const char *kBins[] = {
        "/data/local/ai/curl",
        "/data/local/curl",
        "/usr/bin/curl",
        "/opt/homebrew/bin/curl",
        NULL
    };
    for (int i = 0; kBins[i]; i++) {
        if (access(kBins[i], X_OK) == 0) return kBins[i];
    }
    return NULL;
}

static const char *find_ca_bundle(void) {
    const char *env_ca = getenv("BISCUIT_CA_BUNDLE");
    if (env_ca && env_ca[0] && access(env_ca, R_OK) == 0) return env_ca;
    static const char *kCas[] = {
        "/data/local/ai/cacert.pem",
        "/etc/ssl/certs/ca-certificates.crt",
        "/etc/ssl/cert.pem",
        NULL
    };
    for (int i = 0; kCas[i]; i++) {
        if (access(kCas[i], R_OK) == 0) return kCas[i];
    }
    return NULL;
}

/* Safe fork/execv HTTPS GET via curl (NEVER system() or popen(), strict timeout, no shell). */
static int https_get_curl(
    const char *url,
    int timeout_ms,
    int *out_status,
    char *out_body,
    size_t out_body_cap
) {
    if (out_status) *out_status = 0;
    if (out_body && out_body_cap > 0) out_body[0] = '\0';
    if (!url || strncmp(url, "https://", 8) != 0) return -1;
    for (const unsigned char *p = (const unsigned char *)url; *p; p++) {
        if (*p <= 0x20u || *p == 0x7Fu) return -1;
    }

    const char *curl_bin = find_curl_bin();
    if (!curl_bin) return -2; /* curl missing on device */

    if (timeout_ms <= 0 || timeout_ms > 3000) timeout_ms = 3000;
    int max_sec = (timeout_ms + 999) / 1000;
    if (max_sec < 1) max_sec = 1;
    if (max_sec > 3) max_sec = 3;
    int conn_sec = (max_sec < 2) ? max_sec : 2;
    char max_s[16], conn_s[16];
    snprintf(max_s, sizeof(max_s), "%d", max_sec);
    snprintf(conn_s, sizeof(conn_s), "%d", conn_sec);

    int pipefd[2];
    if (pipe(pipefd) != 0) return -1;

    pid_t pid = fork();
    if (pid < 0) {
        close(pipefd[0]);
        close(pipefd[1]);
        return -1;
    }
    if (pid == 0) {
        int devnull = open("/dev/null", O_RDWR);
        if (devnull >= 0) {
            dup2(devnull, STDIN_FILENO);
            dup2(devnull, STDERR_FILENO);
            if (devnull > 2) close(devnull);
        }
        dup2(pipefd[1], STDOUT_FILENO);
        close(pipefd[0]);
        close(pipefd[1]);

        const char *ca = find_ca_bundle();
        char *argv[28];
        int ai = 0;
        argv[ai++] = (char *)curl_bin;
        argv[ai++] = (char *)"-sS";
        argv[ai++] = (char *)"-L";
        argv[ai++] = (char *)"--proto";
        argv[ai++] = (char *)"=https";
        argv[ai++] = (char *)"--proto-redir";
        argv[ai++] = (char *)"=https";
        argv[ai++] = (char *)"--connect-timeout";
        argv[ai++] = conn_s;
        argv[ai++] = (char *)"--max-time";
        argv[ai++] = max_s;
        argv[ai++] = (char *)"--max-redirs";
        argv[ai++] = (char *)"2";
        argv[ai++] = (char *)"--max-filesize";
        argv[ai++] = (char *)"32768";
        argv[ai++] = (char *)"-w";
        argv[ai++] = (char *)"\n%{http_code}";
        argv[ai++] = (char *)"-A";
        argv[ai++] = (char *)"ProjectBiscuit/2.1 (https://github.com/Ciphore/biscuit)";
        if (ca) {
            argv[ai++] = (char *)"--cacert";
            argv[ai++] = (char *)ca;
        }
        argv[ai++] = (char *)"--";
        argv[ai++] = (char *)url;
        argv[ai] = NULL;
        execv(curl_bin, argv);
        _exit(127);
    }

    close(pipefd[1]);
    int fl = fcntl(pipefd[0], F_GETFL, 0);
    if (fl >= 0) fcntl(pipefd[0], F_SETFL, fl | O_NONBLOCK);

    int64_t deadline = tools_now_ms() + timeout_ms;
    size_t rcv = 0;
    int killed = 0;
    for (;;) {
        int64_t rem = deadline - tools_now_ms();
        if (rem <= 0) {
            kill(pid, SIGKILL);
            killed = 1;
            break;
        }
        struct pollfd pfd = { pipefd[0], POLLIN, 0 };
        int pr = poll(&pfd, 1, (int)rem);
        if (pr < 0) {
            if (errno == EINTR) continue;
            kill(pid, SIGKILL);
            killed = 1;
            break;
        }
        if (pr == 0) {
            kill(pid, SIGKILL);
            killed = 1;
            break;
        }
        if (rcv + 1 >= out_body_cap) {
            kill(pid, SIGKILL);
            killed = 1;
            break;
        }
        ssize_t n = read(pipefd[0], out_body + rcv, out_body_cap - 1 - rcv);
        if (n > 0) {
            rcv += (size_t)n;
        } else if (n == 0) {
            break;
        } else if (errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR) {
            break;
        }
    }
    close(pipefd[0]);
    out_body[rcv] = '\0';

    int st = 0;
    while (waitpid(pid, &st, 0) < 0 && errno == EINTR) {}
    if (killed || !WIFEXITED(st) || WEXITSTATUS(st) != 0) return -1;

    char *last_nl = strrchr(out_body, '\n');
    if (last_nl) {
        int code = atoi(last_nl + 1);
        if (code >= 100 && code <= 599) {
            if (out_status) *out_status = code;
            *last_nl = '\0';
        }
    }
    return 0;
}

int tool_web_search(
    const char *query,
    int timeout_ms,
    char *out_source,
    size_t src_cap,
    char *out_title,
    size_t title_cap,
    char *out_snippet,
    size_t snip_cap,
    char *err_buf,
    size_t err_cap
) {
    if (out_source && src_cap > 0) out_source[0] = '\0';
    if (out_title && title_cap > 0) out_title[0] = '\0';
    if (out_snippet && snip_cap > 0) out_snippet[0] = '\0';

    char qclean[160];
    if (tool_sanitize_search_query(query, qclean, sizeof(qclean)) != 0) {
        if (err_buf && err_cap) snprintf(err_buf, err_cap, "empty query");
        return -1;
    }
    if (timeout_ms <= 0 || timeout_ms > 3000) timeout_ms = 3000;
    int64_t deadline = tools_now_ms() + timeout_ms;

    /* Optional loopback HTTP proxy (e.g. BISCUIT_SEARCH_PROXY=127.0.0.1:8081) for Blood TLS offload or tests */
    const char *proxy = getenv("BISCUIT_SEARCH_PROXY");
    if (proxy && proxy[0]) {
        char phost[64], pport[16];
        const char *colon = strrchr(proxy, ':');
        if (colon) {
            size_t hl = (size_t)(colon - proxy);
            if (hl >= sizeof(phost)) hl = sizeof(phost) - 1;
            memcpy(phost, proxy, hl);
            phost[hl] = '\0';
            snprintf(pport, sizeof(pport), "%s", colon + 1);
        } else {
            snprintf(phost, sizeof(phost), "%s", proxy);
            snprintf(pport, sizeof(pport), "8081");
        }
        char qenc[384], ppath[448], body[8192];
        tool_url_encode(qclean, qenc, sizeof(qenc));
        snprintf(ppath, sizeof(ppath), "/search?q=%s", qenc);
        int status = 0;
        if (biscuit_http_request(phost, pport, "GET", ppath, NULL, NULL, timeout_ms, &status, body, sizeof(body)) == 0 &&
            status == 200) {
            char raw_src[32], raw_title[160], raw_snip[2048];
            raw_src[0] = raw_title[0] = raw_snip[0] = '\0';
            biscuit_json_get_str(body, "source", raw_src, sizeof(raw_src));
            biscuit_json_get_str(body, "title", raw_title, sizeof(raw_title));
            if (biscuit_json_get_str(body, "snippet", raw_snip, sizeof(raw_snip)) == 0 && raw_snip[0]) {
                if (out_source && src_cap) snprintf(out_source, src_cap, "%s", raw_src[0] ? raw_src : "proxy");
                if (out_title && title_cap) tool_clean_and_truncate_snippet(raw_title, out_title, title_cap, title_cap - 1);
                if (out_snippet && snip_cap) tool_clean_and_truncate_snippet(raw_snip, out_snippet, snip_cap, WEB_SEARCH_SNIPPET_MAX);
                return 0;
            }
            if (tool_parse_wikipedia_summary(body, out_title, title_cap, out_snippet, snip_cap) == 0) {
                if (out_source && src_cap) snprintf(out_source, src_cap, "wikipedia");
                return 0;
            }
            if (tool_parse_ddg_instant_answer(body, out_title, title_cap, out_snippet, snip_cap) == 0) {
                if (out_source && src_cap) snprintf(out_source, src_cap, "duckduckgo");
                return 0;
            }
        }
        if (err_buf && err_cap) snprintf(err_buf, err_cap, "no summary found");
        return -1;
    }

    char entity[160];
    char resp[16384];
    char slug[384], url[640];
    int status = 0;
    int rc = 0;

    if (tool_extract_entity_candidate(qclean, entity, sizeof(entity)) == 0) {
        int step_ms = timeout_ms < 1500 ? timeout_ms : 1500;
        tool_wiki_slug_encode(entity, slug, sizeof(slug));
        snprintf(
            url, sizeof(url),
            "https://en.wikipedia.org/w/api.php?action=query&prop=extracts&exintro=1&explaintext=1&exsentences=3&redirects=1&format=json&formatversion=2&titles=%s",
            slug
        );
        rc = https_get_curl(url, step_ms, &status, resp, sizeof(resp));
        if (rc == -2) {
            if (err_buf && err_cap) snprintf(err_buf, err_cap, "https client unavailable");
            return -1;
        }
        if (rc == 0 && status == 200 &&
            tool_parse_wikipedia_extract(resp, out_title, title_cap, out_snippet, snip_cap) == 0) {
            if (out_source && src_cap) snprintf(out_source, src_cap, "wikipedia");
            return 0;
        }
    }

    int64_t rem = deadline - tools_now_ms();
    if (rem >= 400) {
        int step_ms = (int)(rem < 1500 ? rem : 1500);
        char qsearch[160];
        if (tool_extract_search_query(qclean, qsearch, sizeof(qsearch)) != 0) {
            snprintf(qsearch, sizeof(qsearch), "%s", qclean);
        }
        char qenc[384];
        tool_url_encode(qsearch, qenc, sizeof(qenc));
        snprintf(url, sizeof(url), "https://en.wikipedia.org/w/api.php?action=query&list=search&srsearch=%s&srlimit=5&srprop=snippet&format=json", qenc);
        status = 0;
        rc = https_get_curl(url, step_ms, &status, resp, sizeof(resp));
        if (rc == -2) {
            if (err_buf && err_cap) snprintf(err_buf, err_cap, "https client unavailable");
            return -1;
        }
        if (rc == 0 && status == 200 &&
            tool_parse_wikipedia_search(resp, qsearch, out_title, title_cap, out_snippet, snip_cap) == 0) {
            /* Hydrate the winning article title via MediaWiki exintro, preserving rich list=search snippets. */
            int64_t hrem = deadline - tools_now_ms();
            if (hrem >= 350 && out_title && out_title[0]) {
                int hms = (int)(hrem < 1200 ? hrem : 1200);
                char htitle[160], hsnip[768];
                tool_wiki_slug_encode(out_title, slug, sizeof(slug));
                snprintf(
                    url, sizeof(url),
                    "https://en.wikipedia.org/w/api.php?action=query&prop=extracts&exintro=1&explaintext=1&exsentences=3&redirects=1&format=json&formatversion=2&titles=%s",
                    slug
                );
                int hstatus = 0;
                if (https_get_curl(url, hms, &hstatus, resp, sizeof(resp)) == 0 &&
                    hstatus == 200 &&
                    tool_parse_wikipedia_extract(resp, htitle, sizeof(htitle), hsnip, sizeof(hsnip)) == 0 &&
                    !tool_should_keep_search_snippet(qsearch, out_snippet, hsnip)) {
                    if (title_cap > 0) snprintf(out_title, title_cap, "%s", htitle);
                    if (out_snippet && snip_cap > 0) snprintf(out_snippet, snip_cap, "%s", hsnip);
                }
            }
            if (out_source && src_cap) snprintf(out_source, src_cap, "wikipedia");
            return 0;
        }
    }

    rem = deadline - tools_now_ms();
    if (rem >= 400) {
        char qenc[384];
        tool_url_encode(qclean, qenc, sizeof(qenc));
        snprintf(url, sizeof(url), "https://api.duckduckgo.com/?q=%s&format=json&no_html=1&skip_disambig=1", qenc);
        status = 0;
        rc = https_get_curl(url, (int)rem, &status, resp, sizeof(resp));
        if (rc == 0 && status == 200 &&
            tool_parse_ddg_instant_answer(resp, out_title, title_cap, out_snippet, snip_cap) == 0) {
            if (out_source && src_cap) snprintf(out_source, src_cap, "duckduckgo");
            return 0;
        }
    }

    if (err_buf && err_cap) snprintf(err_buf, err_cap, "no summary found");
    return -1;
}

static const char *wmo_condition(int code) {
    if (code == 0) return "clear sky";
    if (code <= 2) return "partly cloudy";
    if (code == 3) return "overcast";
    if (code == 45 || code == 48) return "foggy";
    if (code >= 51 && code <= 57) return "drizzle";
    if (code >= 61 && code <= 65) return "rain";
    if (code == 66 || code == 67) return "freezing rain";
    if (code >= 71 && code <= 77) return "snow";
    if (code >= 80 && code <= 82) return "rain showers";
    if (code == 85 || code == 86) return "snow showers";
    if (code >= 95) return "thunderstorm";
    return "mixed conditions";
}

static void split_host_port(const char *hp, char *host, size_t hcap, char *port, size_t pcap) {
    if (!hp || !hp[0]) {
        snprintf(host, hcap, "127.0.0.1");
        snprintf(port, pcap, "8081");
        return;
    }
    const char *colon = strrchr(hp, ':');
    if (colon) {
        size_t hl = (size_t)(colon - hp);
        if (hl >= hcap) hl = hcap - 1;
        memcpy(host, hp, hl);
        host[hl] = '\0';
        snprintf(port, pcap, "%s", colon + 1);
    } else {
        snprintf(host, hcap, "%s", hp);
        snprintf(port, pcap, "8081");
    }
}

static double read_meminfo_kb(const char *field) {
#if defined(__linux__)
    FILE *f = fopen("/proc/meminfo", "r");
    if (!f) return 0.0;
    char line[128];
    size_t fl = strlen(field);
    double val = 0.0;
    while (fgets(line, sizeof(line), f)) {
        if (strncmp(line, field, fl) == 0 && line[fl] == ':') {
            val = strtod(line + fl + 1, NULL);
            break;
        }
    }
    fclose(f);
    return val;
#else
    (void)field;
    return 0.0;
#endif
}

static double read_uptime_hours(void) {
#if defined(__linux__)
    FILE *f = fopen("/proc/uptime", "r");
    if (!f) return 0.0;
    double sec = 0.0;
    if (fscanf(f, "%lf", &sec) != 1) sec = 0.0;
    fclose(f);
    return sec / 3600.0;
#else
    return 0.0;
#endif
}

static void fmt_num_trim(double v, char *buf, size_t cap) {
    if (fabs(v - round(v)) < 1e-6 && fabs(v) < 1e14) {
        snprintf(buf, cap, "%.0f", round(v));
    } else {
        snprintf(buf, cap, "%.2f", v);
        char *dot = strchr(buf, '.');
        if (dot) {
            size_t l = strlen(buf);
            while (l > 0 && buf[l - 1] == '0') buf[--l] = '\0';
            if (l > 0 && buf[l - 1] == '.') buf[--l] = '\0';
        }
    }
}

/* -------------------------------------------------------------------------
 * Tool execution dispatcher
 * ------------------------------------------------------------------------- */

static int tool_execute_core(
    const parsed_tool_call_t *call,
    const char *blood_host_port,
    char *out_fg,
    size_t out_fg_cap,
    char *out_json,
    size_t out_json_cap
) {
    char bhost[64], bport[16];
    split_host_port(blood_host_port, bhost, sizeof(bhost), bport, sizeof(bport));
    const char *name = call->name;

    if (strcmp(name, "set_ring_light") == 0) {
        char color[8] = "#00e5ff";
        char pattern[24] = "solid";
        char direction[24] = "clockwise";
        int brightness = 80;
        double speed = 1.0;

        const tool_arg_t *a;
        if ((a = find_arg(call, "color")) && a->type == TVAL_STR) {
            if (tool_normalize_color(a->str_val, color) != 0) {
                snprintf(out_fg, out_fg_cap, TOK_SFR "response:set_ring_light{error:" TOK_ESC "invalid color" TOK_ESC ",ok:false}" TOK_EFR);
                if (out_json && out_json_cap) snprintf(out_json, out_json_cap, "{\"ok\":false,\"error\":\"invalid color\"}");
                return -1;
            }
        }
        if ((a = find_arg(call, "pattern")) && a->type == TVAL_STR) {
            static const char *kPats[] = {"solid","spin","comet","chase","breathe","pulse","wave","aurora","rainbow",NULL};
            int ok = 0;
            for (int i = 0; kPats[i]; i++) {
                if (strcasecmp(a->str_val, kPats[i]) == 0) { strcpy(pattern, kPats[i]); ok = 1; break; }
            }
            if (!ok) {
                snprintf(out_fg, out_fg_cap, TOK_SFR "response:set_ring_light{error:" TOK_ESC "invalid pattern" TOK_ESC ",ok:false}" TOK_EFR);
                if (out_json && out_json_cap) snprintf(out_json, out_json_cap, "{\"ok\":false,\"error\":\"invalid pattern\"}");
                return -1;
            }
        }
        if ((a = find_arg(call, "direction")) && a->type == TVAL_STR) {
            if (strcasecmp(a->str_val, "clockwise") == 0 || strcasecmp(a->str_val, "cw") == 0) strcpy(direction, "clockwise");
            else if (strcasecmp(a->str_val, "counterclockwise") == 0 || strcasecmp(a->str_val, "ccw") == 0) strcpy(direction, "counterclockwise");
            else {
                snprintf(out_fg, out_fg_cap, TOK_SFR "response:set_ring_light{error:" TOK_ESC "invalid direction" TOK_ESC ",ok:false}" TOK_EFR);
                if (out_json && out_json_cap) snprintf(out_json, out_json_cap, "{\"ok\":false,\"error\":\"invalid direction\"}");
                return -1;
            }
        }
        if ((a = find_arg(call, "brightness")) && (a->type == TVAL_INT || a->type == TVAL_FLOAT)) {
            int b = (int)llround(a->float_val);
            if (b < 15) b = 15;
            if (b > 100) b = 100;
            brightness = b;
        }
        if ((a = find_arg(call, "speed")) && (a->type == TVAL_INT || a->type == TVAL_FLOAT)) {
            double s = a->float_val;
            if (s < 0.35) s = 0.35;
            if (s > 3.0) s = 3.0;
            speed = s;
        }

        char body[256];
        snprintf(
            body, sizeof(body),
            "{\"color\":\"%s\",\"pattern\":\"%s\",\"brightness\":%d,\"speed\":%.2f,\"direction\":\"%s\"}",
            color, pattern, brightness, speed, direction
        );
        int status = 0;
        char resp[1024];
        int rc = biscuit_http_request(bhost, bport, "POST", "/api/ring", "X-Biscuit-AI: 1\r\n", body, 1000, &status, resp, sizeof(resp));
        int ok = (rc == 0 && status >= 200 && status < 300);
        char spbuf[24];
        fmt_num_trim(speed, spbuf, sizeof(spbuf));

        if (ok) {
            snprintf(
                out_fg, out_fg_cap,
                TOK_SFR "response:set_ring_light{brightness:%d,color:" TOK_ESC "%s" TOK_ESC
                ",direction:" TOK_ESC "%s" TOK_ESC ",ok:true,pattern:" TOK_ESC "%s" TOK_ESC
                ",speed:%s}" TOK_EFR,
                brightness, color, direction, pattern, spbuf
            );
            if (out_json && out_json_cap) {
                snprintf(out_json, out_json_cap,
                         "{\"ok\":true,\"color\":\"%s\",\"pattern\":\"%s\",\"brightness\":%d,\"speed\":%s,\"direction\":\"%s\"}",
                         color, pattern, brightness, spbuf, direction);
            }
            return 0;
        }
        snprintf(out_fg, out_fg_cap, TOK_SFR "response:set_ring_light{error:" TOK_ESC "ring controller unreachable" TOK_ESC ",ok:false}" TOK_EFR);
        if (out_json && out_json_cap) snprintf(out_json, out_json_cap, "{\"ok\":false,\"error\":\"ring controller unreachable\"}");
        return -1;
    }

    if (strcmp(name, "get_device_telemetry") == 0) {
        double cpu_c = -1.0, soc_c = -1.0;
        engine_read_thermals(&cpu_c, &soc_c);
        double ram_free = read_meminfo_kb("MemAvailable") / 1024.0;
        double ram_total = read_meminfo_kb("MemTotal") / 1024.0;
        double uptime_h = read_uptime_hours();
        double cpu_pct = 0.0, rps = 0.0, active_v = 0.0;
        char ring_color[32] = "#00e5ff";
        char ring_pattern[32] = "solid";
        const char *eng = "blood-biscuit";

        int status = 0;
        char resp[4096];
        if (biscuit_http_request(bhost, bport, "GET", "/api/pulse", NULL, NULL, 1000, &status, resp, sizeof(resp)) == 0 &&
            status >= 200 && status < 300) {
            biscuit_json_get_num(resp, "overallPercent", &cpu_pct);
            biscuit_json_get_num(resp, "requestsPerSecond", &rps);
            biscuit_json_get_num(resp, "activeVisitors", &active_v);
            double avail_kb = 0.0, total_kb = 0.0;
            if (biscuit_json_get_num(resp, "availableKB", &avail_kb) == 0 && avail_kb > 0) ram_free = avail_kb / 1024.0;
            if (biscuit_json_get_num(resp, "totalKB", &total_kb) == 0 && total_kb > 0) ram_total = total_kb / 1024.0;
            biscuit_json_get_str(resp, "color", ring_color, sizeof(ring_color));
            biscuit_json_get_str(resp, "pattern", ring_pattern, sizeof(ring_pattern));
            if (cpu_c < 0.0) {
                double tc = -1.0;
                if (biscuit_json_get_num(resp, "celsius", &tc) == 0) cpu_c = tc;
            }
        }
        double temp = (soc_c > 0.0) ? soc_c : ((cpu_c > 0.0) ? cpu_c : 0.0);
        int rf = (int)llround(ram_free > 0 ? ram_free : 0);
        int rt = (int)llround(ram_total > 0 ? ram_total : 512);
        snprintf(
            out_fg, out_fg_cap,
            TOK_SFR "response:get_device_telemetry{active_visitors:%d,cpu_pct:%.1f,engine:" TOK_ESC "%s" TOK_ESC
            ",ram_free_mib:%d,ram_total_mib:%d,req_per_sec:%.1f,ring_color:" TOK_ESC "%s" TOK_ESC
            ",ring_pattern:" TOK_ESC "%s" TOK_ESC ",temp_c:%.1f,uptime_hours:%.1f}" TOK_EFR,
            (int)llround(active_v), cpu_pct, eng, rf, rt, rps, ring_color, ring_pattern, temp, uptime_h
        );
        if (out_json && out_json_cap) {
            snprintf(out_json, out_json_cap,
                     "{\"temp_c\":%.1f,\"cpu_pct\":%.1f,\"ram_free_mib\":%d,\"ram_total_mib\":%d,"
                     "\"active_visitors\":%d,\"req_per_sec\":%.1f,\"uptime_hours\":%.1f,"
                     "\"engine\":\"%s\",\"ring_color\":\"%s\",\"ring_pattern\":\"%s\"}",
                     temp, cpu_pct, rf, rt, (int)llround(active_v), rps, uptime_h, eng, ring_color, ring_pattern);
        }
        return 0;
    }

    if (strcmp(name, "get_weather") == 0) {
        const tool_arg_t *aloc = find_arg(call, "location");
        if (!aloc || aloc->type != TVAL_STR || !aloc->str_val[0]) {
            snprintf(out_fg, out_fg_cap, TOK_SFR "response:get_weather{error:" TOK_ESC "missing location" TOK_ESC ",ok:false}" TOK_EFR);
            if (out_json && out_json_cap) snprintf(out_json, out_json_cap, "{\"ok\":false,\"error\":\"missing location\"}");
            return -1;
        }
        int use_c = 0;
        const tool_arg_t *au = find_arg(call, "units");
        if (au && au->type == TVAL_STR &&
            (strcasecmp(au->str_val, "celsius") == 0 || strcasecmp(au->str_val, "c") == 0 || strcasecmp(au->str_val, "metric") == 0)) {
            use_c = 1;
        }

        char enc[256];
        url_encode(aloc->str_val, enc, sizeof(enc));
        char path[384];
        snprintf(path, sizeof(path), "/v1/search?name=%s&count=1&format=json", enc);

        int status = 0;
        char body[8192];
        if (biscuit_http_request("geocoding-api.open-meteo.com", "80", "GET", path, NULL, NULL, 3000, &status, body, sizeof(body)) != 0 ||
            status != 200) {
            snprintf(out_fg, out_fg_cap, TOK_SFR "response:get_weather{error:" TOK_ESC "geocoding unavailable" TOK_ESC ",ok:false}" TOK_EFR);
            if (out_json && out_json_cap) snprintf(out_json, out_json_cap, "{\"ok\":false,\"error\":\"geocoding unavailable\"}");
            return -1;
        }
        double lat = 0.0, lon = 0.0;
        if (biscuit_json_get_num(body, "latitude", &lat) != 0 || biscuit_json_get_num(body, "longitude", &lon) != 0) {
            snprintf(out_fg, out_fg_cap, TOK_SFR "response:get_weather{error:" TOK_ESC "city not found" TOK_ESC ",ok:false}" TOK_EFR);
            if (out_json && out_json_cap) snprintf(out_json, out_json_cap, "{\"ok\":false,\"error\":\"city not found\"}");
            return -1;
        }
        char resolved_city[96];
        if (biscuit_json_get_str(body, "name", resolved_city, sizeof(resolved_city)) != 0 || !resolved_city[0]) {
            snprintf(resolved_city, sizeof(resolved_city), "%s", aloc->str_val);
        }

        snprintf(
            path, sizeof(path),
            "/v1/forecast?latitude=%.4f&longitude=%.4f&current=temperature_2m,relative_humidity_2m,precipitation_probability,weather_code,wind_speed_10m",
            lat, lon
        );
        if (biscuit_http_request("api.open-meteo.com", "80", "GET", path, NULL, NULL, 3000, &status, body, sizeof(body)) != 0 ||
            status != 200) {
            snprintf(out_fg, out_fg_cap, TOK_SFR "response:get_weather{error:" TOK_ESC "forecast unavailable" TOK_ESC ",ok:false}" TOK_EFR);
            if (out_json && out_json_cap) snprintf(out_json, out_json_cap, "{\"ok\":false,\"error\":\"forecast unavailable\"}");
            return -1;
        }
        /* Find "current":{...} object so we don't accidentally match "current_units" keys! */
        const char *cur = strstr(body, "\"current\"");
        if (cur) cur = strchr(cur, '{');
        if (!cur) cur = body;

        double temp_c = 0.0, hum = 0.0, precip = 0.0, wcode = 0.0, wind_kph = 0.0;
        if (biscuit_json_get_num(cur, "temperature_2m", &temp_c) != 0) {
            snprintf(out_fg, out_fg_cap, TOK_SFR "response:get_weather{error:" TOK_ESC "invalid weather payload" TOK_ESC ",ok:false}" TOK_EFR);
            if (out_json && out_json_cap) snprintf(out_json, out_json_cap, "{\"ok\":false,\"error\":\"invalid weather payload\"}");
            return -1;
        }
        biscuit_json_get_num(cur, "relative_humidity_2m", &hum);
        biscuit_json_get_num(cur, "precipitation_probability", &precip);
        biscuit_json_get_num(cur, "weather_code", &wcode);
        biscuit_json_get_num(cur, "wind_speed_10m", &wind_kph);

        const char *cond = wmo_condition((int)llround(wcode));
        char esc_city[192];
        biscuit_json_escape(resolved_city, esc_city, sizeof(esc_city));

        if (use_c) {
            snprintf(
                out_fg, out_fg_cap,
                TOK_SFR "response:get_weather{condition:" TOK_ESC "%s" TOK_ESC
                ",humidity_pct:%d,location:" TOK_ESC "%s" TOK_ESC
                ",precip_chance_pct:%d,temp:%.1f,units:" TOK_ESC "celsius" TOK_ESC
                ",wind_kph:%.1f}" TOK_EFR,
                cond, (int)llround(hum), resolved_city, (int)llround(precip), temp_c, wind_kph
            );
            if (out_json && out_json_cap) {
                snprintf(out_json, out_json_cap,
                         "{\"ok\":true,\"location\":\"%s\",\"condition\":\"%s\",\"temp\":%.1f,\"units\":\"celsius\","
                         "\"humidity_pct\":%d,\"wind_kph\":%.1f,\"precip_chance_pct\":%d}",
                         esc_city, cond, temp_c, (int)llround(hum), wind_kph, (int)llround(precip));
            }
        } else {
            double temp_f = temp_c * 9.0 / 5.0 + 32.0;
            double wind_mph = wind_kph * 0.621371;
            snprintf(
                out_fg, out_fg_cap,
                TOK_SFR "response:get_weather{condition:" TOK_ESC "%s" TOK_ESC
                ",humidity_pct:%d,location:" TOK_ESC "%s" TOK_ESC
                ",precip_chance_pct:%d,temp:%.1f,units:" TOK_ESC "fahrenheit" TOK_ESC
                ",wind_mph:%.1f}" TOK_EFR,
                cond, (int)llround(hum), resolved_city, (int)llround(precip), temp_f, wind_mph
            );
            if (out_json && out_json_cap) {
                snprintf(out_json, out_json_cap,
                         "{\"ok\":true,\"location\":\"%s\",\"condition\":\"%s\",\"temp\":%.1f,\"units\":\"fahrenheit\","
                         "\"humidity_pct\":%d,\"wind_mph\":%.1f,\"precip_chance_pct\":%d}",
                         esc_city, cond, temp_f, (int)llround(hum), wind_mph, (int)llround(precip));
            }
        }
        return 0;
    }

    if (strcmp(name, "calculate") == 0) {
        const tool_arg_t *ae = find_arg(call, "expression");
        if (!ae || ae->type != TVAL_STR) {
            snprintf(out_fg, out_fg_cap, TOK_SFR "response:calculate{error:" TOK_ESC "missing expression" TOK_ESC ",ok:false}" TOK_EFR);
            if (out_json && out_json_cap) snprintf(out_json, out_json_cap, "{\"ok\":false,\"error\":\"missing expression\"}");
            return -1;
        }
        double val = 0.0;
        char err[128];
        if (tool_safe_calculate(ae->str_val, &val, err, sizeof(err)) != 0) {
            snprintf(out_fg, out_fg_cap, TOK_SFR "response:calculate{error:" TOK_ESC "%s" TOK_ESC ",ok:false}" TOK_EFR, err);
            if (out_json && out_json_cap) snprintf(out_json, out_json_cap, "{\"ok\":false,\"error\":\"%s\"}", err);
            return -1;
        }
        char rbuf[32];
        fmt_num_trim(val, rbuf, sizeof(rbuf));
        char esc_expr[320];
        biscuit_json_escape(ae->str_val, esc_expr, sizeof(esc_expr));
        snprintf(
            out_fg, out_fg_cap,
            TOK_SFR "response:calculate{expression:" TOK_ESC "%s" TOK_ESC ",result:%s}" TOK_EFR,
            ae->str_val, rbuf
        );
        if (out_json && out_json_cap) {
            snprintf(out_json, out_json_cap, "{\"ok\":true,\"expression\":\"%s\",\"result\":%s}", esc_expr, rbuf);
        }
        return 0;
    }

    if (strcmp(name, "get_time") == 0) {
        const tool_arg_t *at = find_arg(call, "timezone");
        if (!at || at->type != TVAL_STR) {
            snprintf(out_fg, out_fg_cap, TOK_SFR "response:get_time{error:" TOK_ESC "missing timezone" TOK_ESC ",ok:false}" TOK_EFR);
            if (out_json && out_json_cap) snprintf(out_json, out_json_cap, "{\"ok\":false,\"error\":\"missing timezone\"}");
            return -1;
        }
        char kv[384], err[128];
        if (tool_get_time_impl(at->str_val, 0, kv, sizeof(kv), out_json, out_json_cap, err, sizeof(err)) != 0) {
            snprintf(out_fg, out_fg_cap, TOK_SFR "response:get_time{error:" TOK_ESC "%s" TOK_ESC ",ok:false}" TOK_EFR, err);
            if (out_json && out_json_cap) {
                char esc_err[200];
                biscuit_json_escape(err, esc_err, sizeof(esc_err));
                snprintf(out_json, out_json_cap, "{\"ok\":false,\"error\":\"%s\"}", esc_err);
            }
            return -1;
        }
        snprintf(out_fg, out_fg_cap, TOK_SFR "response:get_time{%s}" TOK_EFR, kv);
        return 0;
    }

    if (strcmp(name, "web_search") == 0) {
        const tool_arg_t *aq = find_arg(call, "query");
        if (!aq || aq->type != TVAL_STR || !aq->str_val[0]) {
            snprintf(out_fg, out_fg_cap, TOK_SFR "response:web_search{error:" TOK_ESC "missing query" TOK_ESC ",ok:false}" TOK_EFR);
            if (out_json && out_json_cap) snprintf(out_json, out_json_cap, "{\"ok\":false,\"error\":\"missing query\"}");
            return -1;
        }
        char source[32], title[160], snippet[768], err[128], today[16];
        tool_format_today_utc(today);
        if (tool_web_search(aq->str_val, 3000, source, sizeof(source), title, sizeof(title), snippet, sizeof(snippet), err, sizeof(err)) != 0) {
            char esc_q[256], esc_err[192];
            biscuit_json_escape(aq->str_val, esc_q, sizeof(esc_q));
            biscuit_json_escape(err[0] ? err : "no summary found", esc_err, sizeof(esc_err));
            snprintf(out_fg, out_fg_cap, TOK_SFR "response:web_search{error:" TOK_ESC "%s" TOK_ESC ",ok:false}" TOK_EFR, err[0] ? err : "no summary found");
            if (out_json && out_json_cap) {
                snprintf(out_json, out_json_cap, "{\"ok\":false,\"today\":\"%s\",\"query\":\"%s\",\"error\":\"%s\"}", today, esc_q, esc_err);
            }
            return -1;
        }
        char esc_q[256], esc_src[48], esc_title[256], esc_snip[960];
        biscuit_json_escape(aq->str_val, esc_q, sizeof(esc_q));
        biscuit_json_escape(source, esc_src, sizeof(esc_src));
        biscuit_json_escape(title, esc_title, sizeof(esc_title));
        biscuit_json_escape(snippet, esc_snip, sizeof(esc_snip));
        snprintf(
            out_fg, out_fg_cap,
            TOK_SFR "response:web_search{ok:true,snippet:" TOK_ESC "%s" TOK_ESC
            ",source:" TOK_ESC "%s" TOK_ESC ",title:" TOK_ESC "%s" TOK_ESC ",today:" TOK_ESC "%s" TOK_ESC "}" TOK_EFR,
            snippet, source, title, today
        );
        if (out_json && out_json_cap) {
            snprintf(
                out_json, out_json_cap,
                "{\"ok\":true,\"today\":\"%s\",\"query\":\"%s\",\"source\":\"%s\",\"title\":\"%s\",\"snippet\":\"%s\"}",
                today, esc_q, esc_src, esc_title, esc_snip
            );
        }
        return 0;
    }

    snprintf(out_fg, out_fg_cap, TOK_SFR "response:%s{error:" TOK_ESC "unknown tool" TOK_ESC ",ok:false}" TOK_EFR, name);
    if (out_json && out_json_cap) snprintf(out_json, out_json_cap, "{\"ok\":false,\"error\":\"unknown tool\"}");
    return -1;
}

int tool_execute_for_arch(
    const parsed_tool_call_t *call,
    const char *blood_host_port,
    uint32_t arch_type,
    char *out_resp,
    size_t out_resp_cap,
    char *out_json,
    size_t out_json_cap
) {
    char fg_buf[1536];
    char json_buf[1280];
    json_buf[0] = '\0';
    int rc = tool_execute_core(call, blood_host_port, fg_buf, sizeof(fg_buf), json_buf, sizeof(json_buf));
    if (out_json && out_json_cap > 0) {
        snprintf(out_json, out_json_cap, "%s", json_buf[0] ? json_buf : "{}");
    }
    if (out_resp && out_resp_cap > 0) {
        if (arch_type == BSCT_ARCH_QWEN3) {
            snprintf(
                out_resp, out_resp_cap,
                "<|im_start|>user\n<tool_response>\n%s\n</tool_response><|im_end|>\n"
                "<|im_start|>assistant\n<think>\n\n</think>\n\n",
                json_buf[0] ? json_buf : "{}"
            );
        } else {
            snprintf(out_resp, out_resp_cap, "%s", fg_buf);
        }
    }
    return rc;
}

int tool_execute(
    const parsed_tool_call_t *call,
    const char *blood_host_port,
    char *out_fg,
    size_t out_fg_cap,
    char *out_json,
    size_t out_json_cap
) {
    return tool_execute_for_arch(call, blood_host_port, BSCT_ARCH_GEMMA3, out_fg, out_fg_cap, out_json, out_json_cap);
}
