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
                if (cp >= 0xD800u && cp <= 0xDBFFu &&
                    p[0] == '\\' && p[1] == 'u' &&
                    isxdigit((unsigned char)p[2]) && isxdigit((unsigned char)p[3]) &&
                    isxdigit((unsigned char)p[4]) && isxdigit((unsigned char)p[5])) {
                    char hex2[5] = {p[2], p[3], p[4], p[5], 0};
                    unsigned long lo = strtoul(hex2, NULL, 16);
                    if (lo >= 0xDC00u && lo <= 0xDFFFu) {
                        cp = 0x10000u + (((cp - 0xD800u) << 10) | (lo - 0xDC00u));
                        p += 6;
                    }
                }
                if (cp < 0x80u) {
                    if (w + 1 < out_cap) out[w++] = (char)cp;
                } else if (cp < 0x800u) {
                    if (w + 2 < out_cap) {
                        out[w++] = (char)(0xC0u | (cp >> 6));
                        out[w++] = (char)(0x80u | (cp & 0x3Fu));
                    }
                } else if (cp < 0x10000u) {
                    if (w + 3 < out_cap) {
                        out[w++] = (char)(0xE0u | (cp >> 12));
                        out[w++] = (char)(0x80u | ((cp >> 6) & 0x3Fu));
                        out[w++] = (char)(0x80u | (cp & 0x3Fu));
                    }
                } else if (cp <= 0x10FFFFu) {
                    if (w + 4 < out_cap) {
                        out[w++] = (char)(0xF0u | (cp >> 18));
                        out[w++] = (char)(0x80u | ((cp >> 12) & 0x3Fu));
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

int tool_parse_qwen35_xml(const char *text, parsed_tool_call_t *out) {
    memset(out, 0, sizeof(*out));
    if (!text) {
        snprintf(out->error, sizeof(out->error), "null input");
        return -1;
    }
    const char *s = strstr(text, TOK_TC_START);
    if (!s) {
        snprintf(out->error, sizeof(out->error), "missing <tool_call>");
        return -1;
    }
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
    char inner[2048];
    if (inner_len >= sizeof(inner)) {
        snprintf(out->error, sizeof(out->error), "tool_call block too large");
        return -1;
    }
    memcpy(inner, s, inner_len);
    inner[inner_len] = '\0';

    const char *p = inner;
    skip_ws(&p);
    if (strncmp(p, "<function=", 10) != 0) {
        snprintf(out->error, sizeof(out->error), "expected '<function=' inside <tool_call>");
        return -1;
    }
    p += 10;
    size_t nlen = 0;
    while (isalnum((unsigned char)*p) || *p == '_') {
        if (nlen + 1 >= sizeof(out->name)) {
            snprintf(out->error, sizeof(out->error), "tool name too long");
            return -1;
        }
        out->name[nlen++] = *p++;
    }
    out->name[nlen] = '\0';
    if (nlen == 0 || *p != '>') {
        snprintf(out->error, sizeof(out->error), "invalid <function=...> tag");
        return -1;
    }
    p++;

    for (;;) {
        skip_ws(&p);
        if (strncmp(p, "</function>", 11) == 0) {
            p += 11;
            skip_ws(&p);
            if (*p != '\0') {
                snprintf(out->error, sizeof(out->error), "trailing chars after </function>");
                return -1;
            }
            return 0;
        }
        if (strncmp(p, "<parameter=", 11) != 0) {
            snprintf(out->error, sizeof(out->error), "expected '<parameter=' or '</function>'");
            return -1;
        }
        if (out->num_args >= TOOL_MAX_ARGS) {
            snprintf(out->error, sizeof(out->error), "too many arguments");
            return -1;
        }
        p += 11;
        tool_arg_t *arg = &out->args[out->num_args];
        memset(arg, 0, sizeof(*arg));
        size_t klen = 0;
        while (isalnum((unsigned char)*p) || *p == '_' || *p == '-') {
            if (klen + 1 >= sizeof(arg->key)) {
                snprintf(out->error, sizeof(out->error), "parameter name too long");
                return -1;
            }
            arg->key[klen++] = *p++;
        }
        arg->key[klen] = '\0';
        if (klen == 0 || *p != '>') {
            snprintf(out->error, sizeof(out->error), "invalid <parameter=...> tag");
            return -1;
        }
        for (int i = 0; i < out->num_args; i++) {
            if (strcmp(out->args[i].key, arg->key) == 0) {
                snprintf(out->error, sizeof(out->error), "duplicate key '%s'", arg->key);
                return -1;
            }
        }
        p++;
        const char *ve = strstr(p, "</parameter>");
        if (!ve) {
            snprintf(out->error, sizeof(out->error), "unclosed <parameter=%s>", arg->key);
            return -1;
        }
        const char *nested_fn = strstr(p, "<function=");
        if (nested_fn && nested_fn < ve) {
            snprintf(out->error, sizeof(out->error), "nested <function=> inside parameter");
            return -1;
        }
        const char *nested_param = strstr(p, "<parameter=");
        if (nested_param && nested_param < ve) {
            snprintf(out->error, sizeof(out->error), "nested <parameter=> inside parameter");
            return -1;
        }
        const char *vs = p;
        const char *vend = ve;
        /* Strip one optional leading newline and one optional trailing newline, then trim spaces/tabs. */
        if (vs < vend && vs[0] == '\r' && vs + 1 < vend && vs[1] == '\n') vs += 2;
        else if (vs < vend && vs[0] == '\n') vs += 1;
        if (vend > vs && vend[-1] == '\n') {
            vend--;
            if (vend > vs && vend[-1] == '\r') vend--;
        }
        while (vs < vend && (*vs == ' ' || *vs == '\t')) vs++;
        while (vend > vs && (vend[-1] == ' ' || vend[-1] == '\t')) vend--;

        size_t vlen = (size_t)(vend - vs);
        if (vlen >= sizeof(arg->str_val)) vlen = sizeof(arg->str_val) - 1;
        memcpy(arg->str_val, vs, vlen);
        arg->str_val[vlen] = '\0';

        /* Type numeric arguments only for set_ring_light's brightness/speed so string params
         * (e.g. calculate expression "42" or web_search query "2026") remain TVAL_STR. */
        if (strcmp(out->name, "set_ring_light") == 0 && strcmp(arg->key, "brightness") == 0) {
            char *endp = NULL;
            long long iv = strtoll(arg->str_val, &endp, 10);
            if (endp && endp != arg->str_val && *endp == '\0') {
                arg->type = TVAL_INT;
                arg->int_val = iv;
                arg->float_val = (double)iv;
            } else {
                arg->type = TVAL_STR;
            }
        } else if (strcmp(out->name, "set_ring_light") == 0 && strcmp(arg->key, "speed") == 0) {
            char *endp = NULL;
            double dv = strtod(arg->str_val, &endp);
            if (endp && endp != arg->str_val && *endp == '\0' && isfinite(dv)) {
                int is_flt = (strchr(arg->str_val, '.') != NULL ||
                              strchr(arg->str_val, 'e') != NULL ||
                              strchr(arg->str_val, 'E') != NULL);
                if (is_flt) {
                    arg->type = TVAL_FLOAT;
                    arg->float_val = dv;
                } else {
                    arg->type = TVAL_INT;
                    arg->int_val = strtoll(arg->str_val, NULL, 10);
                    arg->float_val = (double)arg->int_val;
                }
            } else {
                arg->type = TVAL_STR;
            }
        } else {
            arg->type = TVAL_STR;
        }
        out->num_args++;
        p = ve + 12;
    }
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
        if (q) {
            const char *after = q + strlen(TOK_TC_START);
            skip_ws(&after);
            if (strncmp(after, "<function=", 10) == 0) {
                return tool_parse_qwen35_xml(q, out);
            }
            return tool_parse_qwen3_call(q, out);
        }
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
    if (strncasecmp(out, "what does ", 10) == 0 && out[10] != '\0' &&
        (ci_strstr(out + 10, " mean") != NULL || ci_strstr(out + 10, " in slang") != NULL)) {
        char tmp[160];
        snprintf(tmp, sizeof(tmp), "%s", out + 10);
        static const char *kTrail[] = { " mean in slang", " mean", " in slang", NULL };
        for (int pass = 0; pass < 2; pass++) {
            size_t tl = strlen(tmp);
            for (int i = 0; kTrail[i]; i++) {
                size_t kl = strlen(kTrail[i]);
                if (tl > kl && strcasecmp(tmp + tl - kl, kTrail[i]) == 0) {
                    size_t nl = tl - kl;
                    while (nl > 0 && (tmp[nl - 1] == ' ' || tmp[nl - 1] == '\t')) nl--;
                    tmp[nl] = '\0';
                    break;
                }
            }
        }
        char *s = tmp;
        while (*s == ' ' || *s == '\t' || *s == '"' || *s == '\'') s++;
        size_t sl = strlen(s);
        while (sl > 0 && (s[sl - 1] == ' ' || s[sl - 1] == '\t' || s[sl - 1] == '"' || s[sl - 1] == '\'')) {
            s[--sl] = '\0';
        }
        if (*s) snprintf(out, out_cap, "%s", s);
    }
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
        "population of ",
        "what is the capital of ", "what's the capital of ",
        "the capital of ", "capital city of ", "capital of ",
        "what is the height of ", "what's the height of ",
        "what is the headquarters of ", "what's the headquarters of ",
        "headquarters of ",
        "what is the market cap of ", "what's the market cap of ",
        "market cap of ",
        "what is the stock price of ", "what's the stock price of ",
        "stock price of ",
        "who founded ",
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
        " chief executive officer", " chief executive",
        " population", " capital", " height", " biography", " wikipedia",
        " headquarters", " market cap", " stock price", " stock",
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

static int is_leap_year(int y) {
    return (y % 4 == 0 && y % 100 != 0) || (y % 400 == 0);
}

static int days_in_month(int y, int m) {
    static const int mdays[12] = {31,28,31,30,31,30,31,31,30,31,30,31};
    if (m < 1 || m > 12) return 0;
    if (m == 2 && is_leap_year(y)) return 29;
    return mdays[m - 1];
}

int tool_parse_iso_date(const char *s, int *out_y, int *out_m, int *out_d) {
    if (!s) return -1;
    if (*s == '+') s++;
    if (!isdigit((unsigned char)s[0]) || !isdigit((unsigned char)s[1]) ||
        !isdigit((unsigned char)s[2]) || !isdigit((unsigned char)s[3]) ||
        s[4] != '-' ||
        !isdigit((unsigned char)s[5]) || !isdigit((unsigned char)s[6]) ||
        s[7] != '-' ||
        !isdigit((unsigned char)s[8]) || !isdigit((unsigned char)s[9])) {
        return -1;
    }
    int y = (s[0] - '0') * 1000 + (s[1] - '0') * 100 + (s[2] - '0') * 10 + (s[3] - '0');
    int m = (s[5] - '0') * 10 + (s[6] - '0');
    int d = (s[8] - '0') * 10 + (s[9] - '0');
    if (y < 1000 || y > 2199 || m < 1 || m > 12 || d < 1 || d > days_in_month(y, m)) return -1;
    if (out_y) *out_y = y;
    if (out_m) *out_m = m;
    if (out_d) *out_d = d;
    return 0;
}

static int extract_query_years(const char *query, int years[4]) {
    if (!query || !years) return 0;
    int n = 0;
    for (const char *p = query; *p && n < 4; ) {
        if (isdigit((unsigned char)*p) && (p == query || !isdigit((unsigned char)p[-1]))) {
            const char *s = p;
            while (isdigit((unsigned char)*p)) p++;
            if ((size_t)(p - s) == 4) {
                int y = (s[0] - '0') * 1000 + (s[1] - '0') * 100 + (s[2] - '0') * 10 + (s[3] - '0');
                if (y >= 1000 && y <= 2199) {
                    int dup = 0;
                    for (int i = 0; i < n; i++) {
                        if (years[i] == y) { dup = 1; break; }
                    }
                    if (!dup) years[n++] = y;
                }
            }
        } else {
            p++;
        }
    }
    return n;
}

static int contains_year_token(const char *text, int year) {
    if (!text || !text[0] || year < 1000 || year > 2199) return 0;
    char ybuf[8];
    snprintf(ybuf, sizeof(ybuf), "%04d", year);
    for (const char *p = strstr(text, ybuf); p; p = strstr(p + 1, ybuf)) {
        int left_ok = (p == text || !isdigit((unsigned char)p[-1]));
        int right_ok = !isdigit((unsigned char)p[4]);
        if (left_ok && right_ok) return 1;
    }
    return 0;
}

int tool_detect_future_year_query(const char *query, int today_y) {
    if (!query || !query[0] || today_y < 1900) return 0;
    int years[4];
    int n = extract_query_years(query, years);
    if (n == 0) return 0;

    int future_year = 0;
    for (int i = 0; i < n; i++) {
        if (years[i] > today_y) {
            if (future_year == 0 || years[i] < future_year) future_year = years[i];
        }
    }
    if (future_year == 0) return 0;

    static const char *kOutcomeWords[] = {
        "winner", "winners", "won", "champion", "champions",
        "result", "results", "score", "scores", "outcome",
        "mvp", "loser", "lost", "beat", "defeated",
        "medal", "medalist", "medalists", "awarded", NULL
    };
    for (int i = 0; kOutcomeWords[i]; i++) {
        if (ci_find_word(query, kOutcomeWords[i], 0) != NULL) return future_year;
    }
    return 0;
}

static int parse_month_name(const char **pp) {
    static const struct { const char *full; const char *abbr; int num; } kMonths[] = {
        {"january", "jan", 1}, {"february", "feb", 2}, {"march", "mar", 3},
        {"april", "apr", 4}, {"may", "may", 5}, {"june", "jun", 6},
        {"july", "jul", 7}, {"august", "aug", 8}, {"september", "sept", 9},
        {"october", "oct", 10}, {"november", "nov", 11}, {"december", "dec", 12},
        {NULL, NULL, 0}
    };
    const char *p = *pp;
    for (int i = 0; kMonths[i].full; i++) {
        size_t fl = strlen(kMonths[i].full);
        if (strncasecmp(p, kMonths[i].full, fl) == 0 && !isalpha((unsigned char)p[fl])) {
            *pp = p + fl;
            return kMonths[i].num;
        }
        size_t al = strlen(kMonths[i].abbr);
        if (strncasecmp(p, kMonths[i].abbr, al) == 0 &&
            (p[al] == '.' || !isalpha((unsigned char)p[al]))) {
            *pp = p + al + (p[al] == '.' ? 1 : 0);
            return kMonths[i].num;
        }
        if (kMonths[i].num == 9 && strncasecmp(p, "sep", 3) == 0 &&
            (p[3] == '.' || !isalpha((unsigned char)p[3]))) {
            *pp = p + 3 + (p[3] == '.' ? 1 : 0);
            return 9;
        }
    }
    return 0;
}

int tool_compute_age_from_text(
    const char *snippet,
    int today_y,
    int today_m,
    int today_d,
    int *out_age,
    char *out_dob,
    size_t out_dob_cap
) {
    static const char *kMonthNames[13] = {
        "", "January", "February", "March", "April", "May", "June",
        "July", "August", "September", "October", "November", "December"
    };
    if (out_dob && out_dob_cap > 0) out_dob[0] = '\0';
    if (!snippet || !snippet[0] || today_y < 1900 || today_m < 1 || today_m > 12 || today_d < 1 || today_d > 31) {
        return -1;
    }

    int y = 0, m = 0, d = 0, found = 0;

    /* 1. Look for "born <Month D, YYYY>", "born <D Month YYYY>", or "born <YYYY-MM-DD>". */
    const char *p = snippet;
    while (!found && (p = ci_find_word(p, "born", 0)) != NULL) {
        const char *q = p + 4;
        while (*q == ' ' || *q == '\t' || *q == ':' || *q == ',') q++;

        /* Try ISO right after "born " */
        if (tool_parse_iso_date(q, &y, &m, &d) == 0) {
            found = 1;
            break;
        }

        /* Try "Month D, YYYY" */
        const char *mq = q;
        int mm = parse_month_name(&mq);
        if (mm > 0) {
            while (*mq == ' ' || *mq == '\t') mq++;
            if (isdigit((unsigned char)*mq)) {
                char *end = NULL;
                long dv = strtol(mq, &end, 10);
                if (end > mq && dv >= 1 && dv <= 31) {
                    mq = end;
                    while (*mq == ' ' || *mq == '\t' || *mq == ',') mq++;
                    if (isdigit((unsigned char)mq[0]) && isdigit((unsigned char)mq[1]) &&
                        isdigit((unsigned char)mq[2]) && isdigit((unsigned char)mq[3]) &&
                        !isdigit((unsigned char)mq[4])) {
                        int yv = (mq[0] - '0') * 1000 + (mq[1] - '0') * 100 + (mq[2] - '0') * 10 + (mq[3] - '0');
                        if (dv <= days_in_month(yv, mm)) {
                            y = yv; m = mm; d = (int)dv;
                            found = 1;
                            break;
                        }
                    }
                }
            }
        }

        /* Try "D Month YYYY" */
        if (isdigit((unsigned char)*q)) {
            char *end = NULL;
            long dv = strtol(q, &end, 10);
            if (end > q && dv >= 1 && dv <= 31) {
                const char *dq = end;
                while (*dq == ' ' || *dq == '\t') dq++;
                int m2 = parse_month_name(&dq);
                if (m2 > 0) {
                    while (*dq == ' ' || *dq == '\t' || *dq == ',') dq++;
                    if (isdigit((unsigned char)dq[0]) && isdigit((unsigned char)dq[1]) &&
                        isdigit((unsigned char)dq[2]) && isdigit((unsigned char)dq[3]) &&
                        !isdigit((unsigned char)dq[4])) {
                        int yv = (dq[0] - '0') * 1000 + (dq[1] - '0') * 100 + (dq[2] - '0') * 10 + (dq[3] - '0');
                        if (dv <= days_in_month(yv, m2)) {
                            y = yv; m = m2; d = (int)dv;
                            found = 1;
                            break;
                        }
                    }
                }
            }
        }
        p += 4;
    }

    /* 2. Fallback: Wikidata "+YYYY-MM-DD" or standalone ISO date string "YYYY-MM-DD". */
    if (!found) {
        const char *plus = strchr(snippet, '+');
        while (plus) {
            if (tool_parse_iso_date(plus + 1, &y, &m, &d) == 0) {
                found = 1;
                break;
            }
            plus = strchr(plus + 1, '+');
        }
    }
    if (!found) {
        const char *s = snippet;
        while (*s == ' ' || *s == '\t') s++;
        if (tool_parse_iso_date(s, &y, &m, &d) == 0 && (s[10] == '\0' || s[10] == 'T' || s[10] == ' ')) {
            found = 1;
        }
    }

    if (!found || y < 1800 || y > today_y) return -1;
    if (y == today_y && (m > today_m || (m == today_m && d > today_d))) return -1;

    int age = today_y - y - ((today_m < m || (today_m == m && today_d < d)) ? 1 : 0);
    if (age < 0 || age > 150) return -1;
    if (out_age) *out_age = age;
    if (out_dob && out_dob_cap > 0) {
        snprintf(out_dob, out_dob_cap, "%s %d, %04d", kMonthNames[m], d, y);
    }
    return 0;
}

static int is_age_query(const char *query) {
    if (!query || !query[0]) return 0;
    return (ci_find_word(query, "age", 0) != NULL ||
            ci_strstr(query, "how old") != NULL ||
            ci_find_word(query, "born", 0) != NULL ||
            ci_find_word(query, "birthday", 0) != NULL ||
            ci_find_word(query, "birthdate", 0) != NULL ||
            ci_strstr(query, "date of birth") != NULL ||
            ci_find_word(query, "dob", 0) != NULL);
}

static int has_corporate_intent(const char *query) {
    if (!query || !query[0]) return 0;
    static const char *kCorp[] = {
        "ceo", "founder", "company", "corporation", "corp", "inc",
        "stock", "headquarters", "hq", "ticker", "shares", "revenue",
        "earnings", "subsidiary", NULL
    };
    for (int i = 0; kCorp[i]; i++) {
        if (ci_find_word(query, kCorp[i], (i == 1)) != NULL) return 1;
    }
    return (ci_strstr(query, "chief executive") != NULL ||
            ci_strstr(query, "market cap") != NULL ||
            ci_strstr(query, "parent company") != NULL ||
            ci_strstr(query, "owned by") != NULL);
}

static wd_query_kind_t classify_wikidata_query(const char *query) {
    if (!query || !query[0]) return WD_KIND_NONE;
    if (is_age_query(query)) return WD_KIND_DOB;
    if (ci_find_word(query, "ceo", 0) != NULL || ci_strstr(query, "chief executive") != NULL) {
        return WD_KIND_CEO;
    }
    if (ci_find_word(query, "founder", 1) != NULL || ci_strstr(query, "who founded") != NULL) {
        return WD_KIND_FOUNDER;
    }
    if (ci_find_word(query, "population", 0) != NULL || ci_strstr(query, "how many people live") != NULL) {
        return WD_KIND_POPULATION;
    }
    if (ci_find_word(query, "capital", 0) != NULL) {
        return WD_KIND_CAPITAL;
    }
    return WD_KIND_NONE;
}

static int looks_non_company_extract(const char *extract) {
    if (!extract || !extract[0]) return 0;
    static const char *kCorpHints[] = {
        "company", "corporation", "conglomerate", "multinational", "technology",
        "business", "software", "manufacturer", "headquartered", "subsidiary",
        "retailer", "e-commerce", "airline", "bank", "developer", "publicly traded",
        "chief executive", "ceo", "founded in", "founded by", "inc.", "corp.", NULL
    };
    for (int i = 0; kCorpHints[i]; i++) {
        if (ci_strstr(extract, kCorpHints[i]) != NULL) return 0;
    }
    static const char *kNonCorp[] = {
        "edible fruit", "apple tree", "river in", "south america", "set of letters",
        "writing system", "written language", "greek prefix", "prefix", "given name",
        "department of colombia", "comune", "genus of", "arachnid", "video game", NULL
    };
    for (int i = 0; kNonCorp[i]; i++) {
        if (ci_strstr(extract, kNonCorp[i]) != NULL) return 1;
    }
    return 1;
}

/* -------------------------------------------------------------------------
 * City-to-City Haversine Distance helpers
 * ------------------------------------------------------------------------- */

static void trim_place_inplace(char *s) {
    if (!s) return;
    size_t l = strlen(s);
    while (l > 0 && (s[l - 1] == ' ' || s[l - 1] == '\t' || s[l - 1] == '?' ||
                     s[l - 1] == '!' || s[l - 1] == '.' || s[l - 1] == ',')) {
        s[--l] = '\0';
    }
    static const char *kStripTail[] = {
        " in miles", " in km", " in kilometers", " in kilometres",
        " straight line", " straight-line", " as the crow flies",
        " apart", " away", " driving", " flying", " distance", NULL
    };
    for (int pass = 0; pass < 3; pass++) {
        int changed = 0;
        l = strlen(s);
        for (int i = 0; kStripTail[i]; i++) {
            size_t tl = strlen(kStripTail[i]);
            if (l > tl && strcasecmp(s + l - tl, kStripTail[i]) == 0) {
                s[l - tl] = '\0';
                changed = 1;
                break;
            }
        }
        if (!changed) break;
    }
    char *p = s;
    while (*p == ' ' || *p == '\t') p++;
    if (strncasecmp(p, "the ", 4) == 0 && p[4] != '\0') p += 4;
    if (p != s) memmove(s, p, strlen(p) + 1);
    l = strlen(s);
    while (l > 0 && (s[l - 1] == ' ' || s[l - 1] == '\t' || s[l - 1] == '?')) s[--l] = '\0';
}

static void normalize_place_abbrev(const char *in, char *out, size_t cap) {
    if (!out || cap == 0) return;
    out[0] = '\0';
    if (!in || !in[0]) return;
    char tmp[96];
    snprintf(tmp, sizeof(tmp), "%s", in);
    trim_place_inplace(tmp);

    static const struct { const char *abbr; const char *full; } kMap[] = {
        {"la", "Los Angeles"}, {"l.a.", "Los Angeles"}, {"l.a", "Los Angeles"},
        {"sf", "San Francisco"}, {"s.f.", "San Francisco"}, {"s.f", "San Francisco"},
        {"nyc", "New York"}, {"n.y.c.", "New York"}, {"n.y.c", "New York"},
        {"dc", "Washington"}, {"d.c.", "Washington"}, {"d.c", "Washington"},
        {"washington dc", "Washington"}, {"washington d.c", "Washington"},
        {"washington, dc", "Washington"}, {"washington, d.c", "Washington"},
        {"chi", "Chicago"}, {"atl", "Atlanta"}, {"bos", "Boston"},
        {"sea", "Seattle"}, {"mia", "Miami"}, {"dal", "Dallas"},
        {"hou", "Houston"}, {"phx", "Phoenix"}, {"ldn", "London"},
        {NULL, NULL}
    };
    for (int i = 0; kMap[i].abbr; i++) {
        if (strcasecmp(tmp, kMap[i].abbr) == 0) {
            snprintf(out, cap, "%s", kMap[i].full);
            return;
        }
    }
    snprintf(out, cap, "%s", tmp);
    normalize_entity_case(out);
}

int tool_parse_distance_query(const char *query, char *out_a, size_t a_cap, char *out_b, size_t b_cap) {
    if (out_a && a_cap > 0) out_a[0] = '\0';
    if (out_b && b_cap > 0) out_b[0] = '\0';
    if (!query || !out_a || !out_b || a_cap < 2 || b_cap < 2) return -1;

    char clean[160];
    if (tool_sanitize_search_query(query, clean, sizeof(clean)) != 0) return -1;
    size_t clen = strlen(clean);
    while (clen > 0 && (clean[clen - 1] == '?' || clean[clen - 1] == '!' || clean[clen - 1] == '.' || clean[clen - 1] == ' ')) {
        clean[--clen] = '\0';
    }
    if (clen < 5) return -1;

    /* Must have distance intent */
    int has_intent = (ci_strstr(clean, "how far") != NULL ||
                      ci_find_word(clean, "distance", 0) != NULL ||
                      ci_strstr(clean, "miles from") != NULL ||
                      ci_strstr(clean, "miles between") != NULL ||
                      ci_strstr(clean, "km from") != NULL ||
                      ci_strstr(clean, "km between") != NULL ||
                      ci_strstr(clean, "kilometers from") != NULL ||
                      ci_strstr(clean, "kilometers between") != NULL ||
                      ci_strstr(clean, "kilometres from") != NULL ||
                      ci_strstr(clean, "kilometres between") != NULL);
    if (!has_intent) return -1;

    const char *p = clean;
    static const char *kLeadDist[] = {
        "what is the straight-line distance ", "what is the straight line distance ",
        "what is the driving distance ", "what is the distance ",
        "what's the distance ", "how many miles is it ",
        "how many miles is ", "how many miles ",
        "how many kilometers is it ", "how many kilometers is ", "how many kilometers ",
        "how many kilometres is it ", "how many kilometres is ", "how many kilometres ",
        "how many km is it ", "how many km is ", "how many km ",
        "how far is it ", "how far is ", "how far ",
        "straight-line distance ", "straight line distance ", "driving distance ",
        "distance ", "miles ", "kilometers ", "kilometres ", "km ", NULL
    };
    int stripped = 0;
    for (int i = 0; kLeadDist[i]; i++) {
        size_t pl = strlen(kLeadDist[i]);
        if (strncasecmp(p, kLeadDist[i], pl) == 0 && p[pl] != '\0') {
            p += pl;
            stripped = 1;
            break;
        }
    }

    char raw_a[96], raw_b[96];
    raw_a[0] = raw_b[0] = '\0';

    if (strncasecmp(p, "between ", 8) == 0) {
        p += 8;
        const char *sep = ci_strstr(p, " and ");
        if (!sep) return -1;
        size_t al = (size_t)(sep - p);
        if (al == 0 || al >= sizeof(raw_a)) return -1;
        memcpy(raw_a, p, al); raw_a[al] = '\0';
        snprintf(raw_b, sizeof(raw_b), "%s", sep + 5);
    } else if (strncasecmp(p, "from ", 5) == 0) {
        p += 5;
        const char *sep = ci_strstr(p, " to ");
        if (!sep) return -1;
        size_t al = (size_t)(sep - p);
        if (al == 0 || al >= sizeof(raw_a)) return -1;
        memcpy(raw_a, p, al); raw_a[al] = '\0';
        snprintf(raw_b, sizeof(raw_b), "%s", sep + 4);
    } else if (stripped) {
        const char *sep = ci_strstr(p, " from ");
        size_t slen = 6;
        if (!sep) { sep = ci_strstr(p, " to "); slen = 4; }
        if (!sep) return -1;
        size_t al = (size_t)(sep - p);
        if (al == 0 || al >= sizeof(raw_a)) return -1;
        memcpy(raw_a, p, al); raw_a[al] = '\0';
        snprintf(raw_b, sizeof(raw_b), "%s", sep + slen);
    } else {
        /* Handle "<A> distance from <B>" / "<A> distance to <B>" */
        const char *mid = ci_strstr(clean, " distance from ");
        size_t mlen = 15;
        if (!mid) { mid = ci_strstr(clean, " distance to "); mlen = 13; }
        if (!mid) return -1;
        size_t al = (size_t)(mid - clean);
        if (al == 0 || al >= sizeof(raw_a)) return -1;
        memcpy(raw_a, clean, al); raw_a[al] = '\0';
        snprintf(raw_b, sizeof(raw_b), "%s", mid + mlen);
    }

    trim_place_inplace(raw_a);
    trim_place_inplace(raw_b);
    if (strlen(raw_a) < 2 || strlen(raw_b) < 2 || strlen(raw_a) > 64 || strlen(raw_b) > 64) {
        return -1;
    }
    normalize_place_abbrev(raw_a, out_a, a_cap);
    normalize_place_abbrev(raw_b, out_b, b_cap);
    return (out_a[0] && out_b[0]) ? 0 : -1;
}

double tool_haversine_km(double lat1, double lon1, double lat2, double lon2) {
    static const double kPi = 3.14159265358979323846;
    static const double kEarthKm = 6371.0088;
    double dlat = (lat2 - lat1) * (kPi / 180.0);
    double dlon = (lon2 - lon1) * (kPi / 180.0);
    double r1 = lat1 * (kPi / 180.0);
    double r2 = lat2 * (kPi / 180.0);
    double s1 = sin(dlat * 0.5);
    double s2 = sin(dlon * 0.5);
    double a = s1 * s1 + cos(r1) * cos(r2) * s2 * s2;
    if (a < 0.0) a = 0.0;
    if (a > 1.0) a = 1.0;
    double c = 2.0 * atan2(sqrt(a), sqrt(1.0 - a));
    return kEarthKm * c;
}

/* -------------------------------------------------------------------------
 * Bounded JSON navigation helpers for Wikidata structured claims
 * ------------------------------------------------------------------------- */

static void skip_ws_end(const char **pp, const char *end) {
    while (*pp < end && (**pp == ' ' || **pp == '\t' || **pp == '\r' || **pp == '\n')) (*pp)++;
}

static const char *json_skip_value(const char *p, const char *end) {
    skip_ws_end(&p, end);
    if (p >= end) return NULL;
    if (*p == '"') {
        p++;
        while (p < end) {
            if (*p == '\\') {
                p += (p + 1 < end) ? 2 : 1;
            } else if (*p == '"') {
                return p + 1;
            } else {
                p++;
            }
        }
        return NULL;
    }
    if (*p == '{' || *p == '[') {
        char open = *p, close = (*p == '{') ? '}' : ']';
        int depth = 0, in_str = 0, esc = 0;
        while (p < end) {
            char c = *p++;
            if (in_str) {
                if (esc) esc = 0;
                else if (c == '\\') esc = 1;
                else if (c == '"') in_str = 0;
            } else {
                if (c == '"') in_str = 1;
                else if (c == open) depth++;
                else if (c == close) {
                    depth--;
                    if (depth == 0) return p;
                }
            }
        }
        return NULL;
    }
    while (p < end && *p != ',' && *p != '}' && *p != ']' &&
           *p != ' ' && *p != '\t' && *p != '\r' && *p != '\n') {
        p++;
    }
    return p;
}

/* Find value slice [val_start, val_end) for a direct top-level key of object [obj, obj_end). */
static int json_obj_find_member(
    const char *obj,
    const char *obj_end,
    const char *key,
    const char **out_start,
    const char **out_end
) {
    if (!obj || !obj_end || obj >= obj_end || !key) return -1;
    const char *p = obj;
    skip_ws_end(&p, obj_end);
    if (p >= obj_end || *p != '{') return -1;
    p++;
    for (;;) {
        skip_ws_end(&p, obj_end);
        if (p >= obj_end || *p == '}') return -1;
        if (*p != '"') return -1;
        char kbuf[96];
        const char *ks = p;
        if (json_parse_string_adv(&ks, kbuf, sizeof(kbuf)) != 0 || ks > obj_end) return -1;
        p = ks;
        skip_ws_end(&p, obj_end);
        if (p >= obj_end || *p != ':') return -1;
        p++;
        skip_ws_end(&p, obj_end);
        const char *vs = p;
        const char *ve = json_skip_value(vs, obj_end);
        if (!ve) return -1;
        if (strcmp(kbuf, key) == 0) {
            if (out_start) *out_start = vs;
            if (out_end) *out_end = ve;
            return 0;
        }
        p = ve;
        skip_ws_end(&p, obj_end);
        if (p < obj_end && *p == ',') { p++; continue; }
        return -1;
    }
}

static int json_obj_get_str(const char *obj, const char *obj_end, const char *key, char *out, size_t out_cap) {
    if (out && out_cap > 0) out[0] = '\0';
    const char *vs = NULL, *ve = NULL;
    if (json_obj_find_member(obj, obj_end, key, &vs, &ve) != 0) return -1;
    if (*vs != '"') return -1;
    const char *tmp = vs;
    return json_parse_string_adv(&tmp, out, out_cap);
}

static int is_valid_qid(const char *s) {
    if (!s || s[0] != 'Q' || !isdigit((unsigned char)s[1])) return 0;
    for (const char *p = s + 1; *p; p++) {
        if (!isdigit((unsigned char)*p)) return 0;
    }
    return 1;
}

static int wd_score_search_item(const char *entity, const char *label, const char *desc, wd_query_kind_t kind, int idx) {
    int score = (idx < 5) ? (5 - idx) : 0;
    if (entity && entity[0] && label && label[0]) {
        if (strcasecmp(label, entity) == 0) score += 12;
        else if (strncasecmp(label, entity, strlen(entity)) == 0 &&
                 (label[strlen(entity)] == ' ' || label[strlen(entity)] == '.' || label[strlen(entity)] == ',')) {
            score += 8;
        } else if (ci_find_word(label, entity, 0) != NULL) {
            score += 4;
        }
    }
    if (!desc || !desc[0]) {
        return (kind == WD_KIND_CEO || kind == WD_KIND_FOUNDER ||
                kind == WD_KIND_POPULATION || kind == WD_KIND_CAPITAL) ? -10 : score;
    }

    if (kind == WD_KIND_CEO || kind == WD_KIND_FOUNDER) {
        static const char *kPos[] = {
            "company", "corporation", "conglomerate", "multinational", "technology",
            "business", "enterprise", "software", "manufacturer", "firm",
            "platform", "organization", "organisation", "startup", "airline",
            "bank", "retailer", "automaker", "developer", "studio",
            "foundry", "holding", "service", "search engine", "social media",
            "e-commerce", "research", "artificial intelligence", "nonprofit",
            "non-profit", "laboratory", "semiconductor", "chipmaker", NULL
        };
        static const char *kNeg[] = {
            "fruit", "river", "tree", "plant", "genus", "species", "arachnid",
            "given name", "surname", "disambiguation", "video game", "album",
            "song", "film", "movie", "episode", "television", "tv series",
            "department of", "comune", "municipality", "written language",
            "set of letters", "record label", "asteroid", "crater", "mountain",
            "island", "fictional", "wikimedia", NULL
        };
        int pos = 0;
        for (int i = 0; kPos[i]; i++) {
            if (ci_strstr(desc, kPos[i]) != NULL) {
                score += (pos == 0) ? 20 : 4;
                pos++;
                if (pos >= 3) break;
            }
        }
        for (int i = 0; kNeg[i]; i++) {
            if (ci_strstr(desc, kNeg[i]) != NULL) { score -= 25; break; }
        }
        return (score >= 12) ? score : -1;
    }

    if (kind == WD_KIND_DOB) {
        static const char *kPos[] = {
            "born ", "singer", "actor", "actress", "entrepreneur", "businessman",
            "businesswoman", "engineer", "scientist", "politician", "author",
            "writer", "athlete", "player", "musician", "rapper", "songwriter",
            "director", "producer", "billionaire", "executive", "president",
            "investor", "ceo", "founder", "composer", "painter", "journalist",
            "youtuber", "model", "comedian", "physician", "professor",
            "philosopher", "mathematician", "economist", "architect", "human", NULL
        };
        static const char *kNeg[] = {
            "album", "song", "single", "episode", "film", "movie", "discography",
            "wikimedia", "perfume", "brand", "book", "novel", "magazine",
            "list of", "category", "disambiguation", "television series",
            "tv series", "video game", "soundtrack", NULL
        };
        int pos = 0;
        for (int i = 0; kPos[i]; i++) {
            if (ci_strstr(desc, kPos[i]) != NULL) {
                score += (pos == 0) ? 20 : 4;
                pos++;
                if (pos >= 2) break;
            }
        }
        for (int i = 0; kNeg[i]; i++) {
            if (ci_strstr(desc, kNeg[i]) != NULL) { score -= 25; break; }
        }
        return (score >= 10) ? score : -1;
    }

    if (kind == WD_KIND_POPULATION) {
        static const char *kPos[] = {
            "city", "capital", "country", "metropolis", "municipality", "town",
            "village", "prefecture", "state", "province", "region", "borough",
            "county", "commune", "comune", "island", "nation", "republic",
            "kingdom", "federation", "territory", "district", "megacity",
            "sovereign", NULL
        };
        static const char *kNeg[] = {
            "album", "song", "film", "movie", "episode", "video game", "novel",
            "company", "corporation", "band", "singer", "actor", "surname",
            "given name", "disambiguation", "wikimedia", "station", "airport",
            "university", "river", NULL
        };
        int pos = 0;
        for (int i = 0; kPos[i]; i++) {
            if (ci_strstr(desc, kPos[i]) != NULL) {
                score += (pos == 0) ? 20 : 4;
                pos++;
                if (pos >= 2) break;
            }
        }
        for (int i = 0; kNeg[i]; i++) {
            if (ci_strstr(desc, kNeg[i]) != NULL) { score -= 25; break; }
        }
        return (score >= 10) ? score : -1;
    }

    if (kind == WD_KIND_CAPITAL) {
        static const char *kPos[] = {
            "sovereign", "country", "state", "region", "republic", "kingdom",
            "federation", "commonwealth", "nation", "province", "territory",
            "principality", "emirate", "prefecture", "canton", "autonomous",
            "constituent country", "city-state", "administrative", "union", NULL
        };
        static const char *kNeg[] = {
            "album", "song", "film", "movie", "episode", "video game", "novel",
            "book", "company", "corporation", "band", "singer", "actor",
            "surname", "given name", "disambiguation", "wikimedia", "station",
            "airport", "university", "river", "murder", "television", "tv series",
            "currency", "language", "football", "club", "team", "newspaper", NULL
        };
        int pos = 0;
        for (int i = 0; kPos[i]; i++) {
            if (ci_strstr(desc, kPos[i]) != NULL) {
                score += (pos == 0) ? 20 : 4;
                pos++;
                if (pos >= 3) break;
            }
        }
        for (int i = 0; kNeg[i]; i++) {
            if (ci_strstr(desc, kNeg[i]) != NULL) { score -= 25; break; }
        }
        return (score >= 10) ? score : -1;
    }

    return score;
}

int tool_parse_wikidata_search(
    const char *json,
    const char *query,
    int kind,
    char *out_qid,
    size_t qid_cap,
    char *out_label,
    size_t label_cap
) {
    if (out_qid && qid_cap > 0) out_qid[0] = '\0';
    if (out_label && label_cap > 0) out_label[0] = '\0';
    if (!json || !json[0]) return -1;

    const char *end = json + strlen(json);
    const char *arr = NULL, *arr_end = NULL;
    if (json_obj_find_member(json, end, "search", &arr, &arr_end) != 0 || *arr != '[') return -1;

    char entity[96];
    if (!query || tool_extract_entity_candidate(query, entity, sizeof(entity)) != 0) {
        snprintf(entity, sizeof(entity), "%s", query ? query : "");
    }

    const char *p = arr + 1;
    int best_score = 0;
    char best_qid[24], best_label[128];
    best_qid[0] = best_label[0] = '\0';

    for (int idx = 0; idx < 8; idx++) {
        skip_ws_end(&p, arr_end);
        if (p < arr_end && *p == ',') { p++; skip_ws_end(&p, arr_end); }
        if (p >= arr_end || *p != '{') break;
        const char *oe = json_skip_value(p, arr_end);
        if (!oe) break;

        char qid[24], label[128], desc[256];
        qid[0] = label[0] = desc[0] = '\0';
        json_obj_get_str(p, oe, "id", qid, sizeof(qid));
        json_obj_get_str(p, oe, "label", label, sizeof(label));
        json_obj_get_str(p, oe, "description", desc, sizeof(desc));

        if (is_valid_qid(qid)) {
            int sc = wd_score_search_item(entity, label, desc, (wd_query_kind_t)kind, idx);
            if (sc > best_score) {
                best_score = sc;
                snprintf(best_qid, sizeof(best_qid), "%s", qid);
                snprintf(best_label, sizeof(best_label), "%s", label[0] ? label : entity);
            }
        }
        p = oe;
    }

    if (best_score <= 0 || !best_qid[0]) return -1;
    if (out_qid && qid_cap > 0) snprintf(out_qid, qid_cap, "%s", best_qid);
    if (out_label && label_cap > 0) snprintf(out_label, label_cap, "%s", best_label);
    return 0;
}

static int claim_has_qualifier(const char *claim, const char *claim_end, const char *qual_prop) {
    const char *qs = NULL, *qe = NULL;
    if (json_obj_find_member(claim, claim_end, "qualifiers", &qs, &qe) != 0 || *qs != '{') return 0;
    const char *ps = NULL, *pe = NULL;
    return (json_obj_find_member(qs, qe, qual_prop, &ps, &pe) == 0 && *ps == '[' && pe > ps + 2);
}

static int claim_qualifier_year(const char *claim, const char *claim_end, const char *qual_prop) {
    const char *qs = NULL, *qe = NULL;
    if (json_obj_find_member(claim, claim_end, "qualifiers", &qs, &qe) != 0 || *qs != '{') return 0;
    const char *arr = NULL, *arr_end = NULL;
    if (json_obj_find_member(qs, qe, qual_prop, &arr, &arr_end) != 0 || *arr != '[') return 0;
    const char *p = arr + 1;
    skip_ws_end(&p, arr_end);
    if (p >= arr_end || *p != '{') return 0;
    const char *oe = json_skip_value(p, arr_end);
    if (!oe) return 0;
    const char *dv = NULL, *dve = NULL, *val = NULL, *vale = NULL;
    if (json_obj_find_member(p, oe, "datavalue", &dv, &dve) != 0) return 0;
    if (json_obj_find_member(dv, dve, "value", &val, &vale) != 0) return 0;
    char tbuf[48];
    if (json_obj_get_str(val, vale, "time", tbuf, sizeof(tbuf)) != 0) return 0;
    const char *tp = (tbuf[0] == '+') ? tbuf + 1 : tbuf;
    if (isdigit((unsigned char)tp[0]) && isdigit((unsigned char)tp[1]) &&
        isdigit((unsigned char)tp[2]) && isdigit((unsigned char)tp[3])) {
        return (tp[0] - '0') * 1000 + (tp[1] - '0') * 100 + (tp[2] - '0') * 10 + (tp[3] - '0');
    }
    return 0;
}

int tool_parse_wikidata_claims_qids(
    const char *json,
    const char *prop,
    int max_qids,
    char out_qids[][24],
    int *out_count
) {
    if (out_count) *out_count = 0;
    if (!json || !prop || !out_qids || max_qids <= 0) return -1;

    const char *end = json + strlen(json);
    const char *claims = NULL, *claims_end = NULL;
    if (json_obj_find_member(json, end, "claims", &claims, &claims_end) != 0 || *claims != '{') return -1;
    const char *arr = NULL, *arr_end = NULL;
    if (json_obj_find_member(claims, claims_end, prop, &arr, &arr_end) != 0 || *arr != '[') return -1;

    char bucket[3][4][24];
    int bcnt[3] = {0, 0, 0};

    const char *p = arr + 1;
    for (;;) {
        skip_ws_end(&p, arr_end);
        if (p < arr_end && *p == ',') { p++; skip_ws_end(&p, arr_end); }
        if (p >= arr_end || *p != '{') break;
        const char *oe = json_skip_value(p, arr_end);
        if (!oe) break;

        char rank[24];
        rank[0] = '\0';
        json_obj_get_str(p, oe, "rank", rank, sizeof(rank));
        if (strcmp(rank, "deprecated") == 0) { p = oe; continue; }

        int has_end = claim_has_qualifier(p, oe, "P582");
        int b = -1;
        if (strcmp(rank, "preferred") == 0 && !has_end) b = 0;
        else if (strcmp(rank, "preferred") == 0) b = 1;
        else if (!has_end) b = 2;

        if (b >= 0 && bcnt[b] < 4) {
            const char *ms = NULL, *mse = NULL, *dv = NULL, *dve = NULL, *val = NULL, *vale = NULL;
            if (json_obj_find_member(p, oe, "mainsnak", &ms, &mse) == 0) {
                char snak[24];
                snak[0] = '\0';
                json_obj_get_str(ms, mse, "snaktype", snak, sizeof(snak));
                if ((!snak[0] || strcmp(snak, "value") == 0) &&
                    json_obj_find_member(ms, mse, "datavalue", &dv, &dve) == 0 &&
                    json_obj_find_member(dv, dve, "value", &val, &vale) == 0) {
                    char qid[24];
                    if (json_obj_get_str(val, vale, "id", qid, sizeof(qid)) == 0 && is_valid_qid(qid)) {
                        int dup = 0;
                        for (int k = 0; k < bcnt[b]; k++) {
                            if (strcmp(bucket[b][k], qid) == 0) { dup = 1; break; }
                        }
                        if (!dup) snprintf(bucket[b][bcnt[b]++], 24, "%s", qid);
                    }
                }
            }
        }
        p = oe;
    }

    int chosen = (bcnt[0] > 0) ? 0 : ((bcnt[1] > 0) ? 1 : ((bcnt[2] > 0) ? 2 : -1));
    if (chosen < 0) return -1;
    int n = bcnt[chosen] < max_qids ? bcnt[chosen] : max_qids;
    for (int i = 0; i < n; i++) {
        snprintf(out_qids[i], 24, "%s", bucket[chosen][i]);
    }
    if (out_count) *out_count = n;
    return 0;
}

int tool_parse_wikidata_label(const char *json, const char *qid, char *out_label, size_t label_cap) {
    if (out_label && label_cap > 0) out_label[0] = '\0';
    if (!json || !qid || !out_label || label_cap < 2) return -1;

    const char *end = json + strlen(json);
    const char *ents = NULL, *ents_end = NULL;
    if (json_obj_find_member(json, end, "entities", &ents, &ents_end) != 0 || *ents != '{') return -1;
    const char *ent = NULL, *ent_end = NULL;
    if (json_obj_find_member(ents, ents_end, qid, &ent, &ent_end) != 0 || *ent != '{') return -1;
    const char *lbls = NULL, *lbls_end = NULL;
    if (json_obj_find_member(ent, ent_end, "labels", &lbls, &lbls_end) != 0 || *lbls != '{') return -1;

    static const char *kLangs[] = {"en", "mul", NULL};
    for (int i = 0; kLangs[i]; i++) {
        const char *lo = NULL, *loe = NULL;
        if (json_obj_find_member(lbls, lbls_end, kLangs[i], &lo, &loe) == 0 && *lo == '{') {
            if (json_obj_get_str(lo, loe, "value", out_label, label_cap) == 0 && out_label[0]) {
                return 0;
            }
        }
    }
    return -1;
}

int tool_parse_wikidata_dob(const char *json, char *out_iso_dob, size_t out_cap) {
    if (out_iso_dob && out_cap > 0) out_iso_dob[0] = '\0';
    if (!json || !out_iso_dob || out_cap < 11) return -1;

    const char *end = json + strlen(json);
    const char *claims = NULL, *claims_end = NULL;
    if (json_obj_find_member(json, end, "claims", &claims, &claims_end) != 0 || *claims != '{') return -1;
    const char *arr = NULL, *arr_end = NULL;
    if (json_obj_find_member(claims, claims_end, "P569", &arr, &arr_end) != 0 || *arr != '[') return -1;

    int best_pref = -1;
    int best_y = 0, best_m = 0, best_d = 0;
    const char *p = arr + 1;
    for (;;) {
        skip_ws_end(&p, arr_end);
        if (p < arr_end && *p == ',') { p++; skip_ws_end(&p, arr_end); }
        if (p >= arr_end || *p != '{') break;
        const char *oe = json_skip_value(p, arr_end);
        if (!oe) break;

        char rank[24];
        rank[0] = '\0';
        json_obj_get_str(p, oe, "rank", rank, sizeof(rank));
        if (strcmp(rank, "deprecated") == 0) { p = oe; continue; }
        int pref = (strcmp(rank, "preferred") == 0) ? 1 : 0;

        const char *ms = NULL, *mse = NULL, *dv = NULL, *dve = NULL, *val = NULL, *vale = NULL;
        if (json_obj_find_member(p, oe, "mainsnak", &ms, &mse) == 0 &&
            json_obj_find_member(ms, mse, "datavalue", &dv, &dve) == 0 &&
            json_obj_find_member(dv, dve, "value", &val, &vale) == 0) {
            char tbuf[48];
            int y = 0, m = 0, d = 0;
            if (json_obj_get_str(val, vale, "time", tbuf, sizeof(tbuf)) == 0 &&
                tool_parse_iso_date(tbuf, &y, &m, &d) == 0) {
                if (pref > best_pref) {
                    best_pref = pref;
                    best_y = y; best_m = m; best_d = d;
                }
            }
        }
        p = oe;
    }
    if (best_pref < 0) return -1;
    snprintf(out_iso_dob, out_cap, "%04d-%02d-%02d", best_y, best_m, best_d);
    return 0;
}

int tool_parse_wikidata_population(const char *json, int64_t *out_pop, int *out_year) {
    if (out_pop) *out_pop = 0;
    if (out_year) *out_year = 0;
    if (!json || !out_pop) return -1;

    const char *end = json + strlen(json);
    const char *claims = NULL, *claims_end = NULL;
    if (json_obj_find_member(json, end, "claims", &claims, &claims_end) != 0 || *claims != '{') return -1;
    const char *arr = NULL, *arr_end = NULL;
    if (json_obj_find_member(claims, claims_end, "P1082", &arr, &arr_end) != 0 || *arr != '[') return -1;

    int best_pref = -1, best_yr = -1;
    int64_t best_val = 0;
    const char *p = arr + 1;
    for (;;) {
        skip_ws_end(&p, arr_end);
        if (p < arr_end && *p == ',') { p++; skip_ws_end(&p, arr_end); }
        if (p >= arr_end || *p != '{') break;
        const char *oe = json_skip_value(p, arr_end);
        if (!oe) break;

        char rank[24];
        rank[0] = '\0';
        json_obj_get_str(p, oe, "rank", rank, sizeof(rank));
        if (strcmp(rank, "deprecated") == 0) { p = oe; continue; }
        int pref = (strcmp(rank, "preferred") == 0) ? 1 : 0;
        int yr = claim_qualifier_year(p, oe, "P585");

        const char *ms = NULL, *mse = NULL, *dv = NULL, *dve = NULL, *val = NULL, *vale = NULL;
        if (json_obj_find_member(p, oe, "mainsnak", &ms, &mse) == 0 &&
            json_obj_find_member(ms, mse, "datavalue", &dv, &dve) == 0 &&
            json_obj_find_member(dv, dve, "value", &val, &vale) == 0) {
            char abuf[40];
            if (json_obj_get_str(val, vale, "amount", abuf, sizeof(abuf)) == 0) {
                char *ae = NULL;
                long long pv = strtoll(abuf, &ae, 10);
                if (ae > abuf && pv > 0) {
                    if (pref > best_pref || (pref == best_pref && yr > best_yr)) {
                        best_pref = pref;
                        best_yr = yr;
                        best_val = (int64_t)pv;
                    }
                }
            }
        }
        p = oe;
    }
    if (best_pref < 0 || best_val <= 0) return -1;
    *out_pop = best_val;
    if (out_year) *out_year = (best_yr > 0) ? best_yr : 0;
    return 0;
}

static void fmt_int_commas(int64_t v, char *out, size_t cap) {
    char raw[32];
    int len = snprintf(raw, sizeof(raw), "%lld", (long long)v);
    if (len <= 0 || !out || cap == 0) return;
    int start = (raw[0] == '-') ? 1 : 0;
    int digits = len - start;
    size_t w = 0;
    if (start && w + 1 < cap) out[w++] = '-';
    for (int i = 0; i < digits && w + 1 < cap; i++) {
        if (i > 0 && (digits - i) % 3 == 0 && w + 1 < cap) out[w++] = ',';
        out[w++] = raw[start + i];
    }
    out[w] = '\0';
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

    /* Penalize unclimbed-peak articles when asking for the tallest/highest mountain generically */
    if ((ci_strstr(query, "tallest mountain") != NULL || ci_strstr(query, "highest mountain") != NULL) &&
        ci_find_word(query, "unclimbed", 0) == NULL) {
        if ((title && ci_find_word(title, "unclimbed", 0) != NULL) ||
            (snippet && ci_find_word(snippet, "unclimbed", 0) != NULL)) {
            score -= 10;
        }
    }

    /* Reject or penalize bibliography / citation fragments without a strong title match */
    if (is_bibliography_snippet(snippet)) {
        int strong_title = exact_entity || title_hits >= 2 || (nkw == 1 && title_hits == 1);
        if (!strong_title) return -100;
        score -= 4;
    }

    /* Enforce exact year match: if query specifies a 4-digit year, hit title+snippet must contain it. */
    int qyears[4];
    int nyears = extract_query_years(query, qyears);
    for (int i = 0; i < nyears; i++) {
        int has_y = (title && contains_year_token(title, qyears[i])) ||
                    (snippet && contains_year_token(snippet, qyears[i]));
        if (!has_y) return -1;
    }

    /* Enforce strict minimum relevance threshold */
    if (score <= 0) return -1;
    if (title_hits == 0 && snip_hits < 2) return -1;
    if (nkw == 2 && any_hits < 2) return -1;
    if (nkw >= 3 && any_hits * 10 < nkw * 7) return -1;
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
        if (sc > 0 && ctitle[0]) {
            if (strncasecmp(ctitle, "List of ", 8) == 0 &&
                (!query || (ci_strstr(query, "list of") == NULL && ci_find_word(query, "list", 0) == NULL))) {
                sc -= 12;
            }
            static const char *kLowValue[] = {"murder", "book", "novel", NULL};
            for (int i = 0; kLowValue[i]; i++) {
                if (ci_find_word(ctitle, kLowValue[i], 1) != NULL &&
                    (!query || ci_find_word(query, kLowValue[i], 1) == NULL)) {
                    sc -= 12;
                }
            }
        }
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
static int https_get_curl_cap(
    const char *url,
    int timeout_ms,
    size_t max_filesize,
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
    char max_s[16], conn_s[16], fsize_s[24];
    snprintf(max_s, sizeof(max_s), "%d", max_sec);
    snprintf(conn_s, sizeof(conn_s), "%d", conn_sec);
    snprintf(fsize_s, sizeof(fsize_s), "%zu", max_filesize > 0 ? max_filesize : 32768u);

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
        argv[ai++] = fsize_s;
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

static int https_get_curl(
    const char *url,
    int timeout_ms,
    int *out_status,
    char *out_body,
    size_t out_body_cap
) {
    return https_get_curl_cap(url, timeout_ms, 32768u, out_status, out_body, out_body_cap);
}

/* -------------------------------------------------------------------------
 * Zero-key live knowledge & utility router providers
 * ------------------------------------------------------------------------- */

static int json_obj_get_num(const char *obj, const char *obj_end, const char *key, double *out) {
    const char *vs = NULL, *ve = NULL;
    if (json_obj_find_member(obj, obj_end, key, &vs, &ve) != 0) return -1;
    char *end = NULL;
    double d = strtod(vs, &end);
    if (end == vs || end > ve || !isfinite(d)) return -1;
    if (out) *out = d;
    return 0;
}

static void fmt_dec_trimmed(double v, int max_dec, char *buf, size_t cap) {
    if (!buf || cap == 0) return;
    if (fabs(v) < 1e-12) v = 0.0;
    char fmt[16];
    snprintf(fmt, sizeof(fmt), "%%.%df", max_dec);
    snprintf(buf, cap, fmt, v);
    char *dot = strchr(buf, '.');
    if (dot) {
        size_t l = strlen(buf);
        while (l > 0 && buf[l - 1] == '0') buf[--l] = '\0';
        if (l > 0 && buf[l - 1] == '.') buf[--l] = '\0';
    }
}

static void fmt_money_commas(double v, int decimals, char *out, size_t cap) {
    if (!out || cap == 0) return;
    char raw[64], fmt[16];
    snprintf(fmt, sizeof(fmt), "%%.%df", decimals);
    snprintf(raw, sizeof(raw), fmt, v);
    int neg = (raw[0] == '-') ? 1 : 0;
    const char *num = neg ? raw + 1 : raw;
    const char *dot = strchr(num, '.');
    size_t int_len = dot ? (size_t)(dot - num) : strlen(num);
    size_t w = 0;
    if (neg && w + 1 < cap) out[w++] = '-';
    for (size_t i = 0; i < int_len && w + 1 < cap; i++) {
        if (i > 0 && (int_len - i) % 3 == 0 && w + 1 < cap) out[w++] = ',';
        out[w++] = num[i];
    }
    if (dot) {
        for (const char *p = dot; *p && w + 1 < cap; p++) out[w++] = *p;
    }
    out[w] = '\0';
}

/* 1. Local Deterministic Unit Converter (0 ms, no network) */
enum { UFAM_NONE = 0, UFAM_TEMP, UFAM_LEN, UFAM_MASS, UFAM_VOL };

typedef struct {
    const char *alias;
    int         family;
    double      to_base;  /* base: m, kg, L (unused for temp) */
    int         temp_id;  /* 0=C, 1=F, 2=K */
    const char *label;
} unit_def_t;

static const unit_def_t kUnitDefs[] = {
    /* Temperature */
    {"f", UFAM_TEMP, 1.0, 1, "\xC2\xB0""F"},
    {"fahrenheit", UFAM_TEMP, 1.0, 1, "\xC2\xB0""F"},
    {"c", UFAM_TEMP, 1.0, 0, "\xC2\xB0""C"},
    {"celsius", UFAM_TEMP, 1.0, 0, "\xC2\xB0""C"},
    {"centigrade", UFAM_TEMP, 1.0, 0, "\xC2\xB0""C"},
    {"k", UFAM_TEMP, 1.0, 2, "K"},
    {"kelvin", UFAM_TEMP, 1.0, 2, "K"},
    /* Length (base = meter) */
    {"m", UFAM_LEN, 1.0, 0, "m"},
    {"meter", UFAM_LEN, 1.0, 0, "m"},
    {"meters", UFAM_LEN, 1.0, 0, "m"},
    {"metre", UFAM_LEN, 1.0, 0, "m"},
    {"metres", UFAM_LEN, 1.0, 0, "m"},
    {"km", UFAM_LEN, 1000.0, 0, "km"},
    {"kilometer", UFAM_LEN, 1000.0, 0, "km"},
    {"kilometers", UFAM_LEN, 1000.0, 0, "km"},
    {"kilometre", UFAM_LEN, 1000.0, 0, "km"},
    {"kilometres", UFAM_LEN, 1000.0, 0, "km"},
    {"cm", UFAM_LEN, 0.01, 0, "cm"},
    {"centimeter", UFAM_LEN, 0.01, 0, "cm"},
    {"centimeters", UFAM_LEN, 0.01, 0, "cm"},
    {"centimetre", UFAM_LEN, 0.01, 0, "cm"},
    {"centimetres", UFAM_LEN, 0.01, 0, "cm"},
    {"mm", UFAM_LEN, 0.001, 0, "mm"},
    {"millimeter", UFAM_LEN, 0.001, 0, "mm"},
    {"millimeters", UFAM_LEN, 0.001, 0, "mm"},
    {"mi", UFAM_LEN, 1609.344, 0, "miles"},
    {"mile", UFAM_LEN, 1609.344, 0, "miles"},
    {"miles", UFAM_LEN, 1609.344, 0, "miles"},
    {"ft", UFAM_LEN, 0.3048, 0, "ft"},
    {"foot", UFAM_LEN, 0.3048, 0, "ft"},
    {"feet", UFAM_LEN, 0.3048, 0, "ft"},
    {"in", UFAM_LEN, 0.0254, 0, "in"},
    {"inch", UFAM_LEN, 0.0254, 0, "in"},
    {"inches", UFAM_LEN, 0.0254, 0, "in"},
    {"yd", UFAM_LEN, 0.9144, 0, "yd"},
    {"yard", UFAM_LEN, 0.9144, 0, "yd"},
    {"yards", UFAM_LEN, 0.9144, 0, "yd"},
    /* Mass (base = kg) */
    {"kg", UFAM_MASS, 1.0, 0, "kg"},
    {"kilogram", UFAM_MASS, 1.0, 0, "kg"},
    {"kilograms", UFAM_MASS, 1.0, 0, "kg"},
    {"g", UFAM_MASS, 0.001, 0, "g"},
    {"gram", UFAM_MASS, 0.001, 0, "g"},
    {"grams", UFAM_MASS, 0.001, 0, "g"},
    {"lb", UFAM_MASS, 0.45359237, 0, "lbs"},
    {"lbs", UFAM_MASS, 0.45359237, 0, "lbs"},
    {"pound", UFAM_MASS, 0.45359237, 0, "lbs"},
    {"pounds", UFAM_MASS, 0.45359237, 0, "lbs"},
    {"oz", UFAM_MASS, 0.028349523125, 0, "oz"},
    {"ounce", UFAM_MASS, 0.028349523125, 0, "oz"},
    {"ounces", UFAM_MASS, 0.028349523125, 0, "oz"},
    /* Volume (base = liter) */
    {"l", UFAM_VOL, 1.0, 0, "L"},
    {"liter", UFAM_VOL, 1.0, 0, "L"},
    {"liters", UFAM_VOL, 1.0, 0, "L"},
    {"litre", UFAM_VOL, 1.0, 0, "L"},
    {"litres", UFAM_VOL, 1.0, 0, "L"},
    {"ml", UFAM_VOL, 0.001, 0, "mL"},
    {"milliliter", UFAM_VOL, 0.001, 0, "mL"},
    {"milliliters", UFAM_VOL, 0.001, 0, "mL"},
    {"gal", UFAM_VOL, 3.785411784, 0, "gal"},
    {"gallon", UFAM_VOL, 3.785411784, 0, "gal"},
    {"gallons", UFAM_VOL, 3.785411784, 0, "gal"},
    {NULL, UFAM_NONE, 0.0, 0, NULL}
};

static const unit_def_t *lookup_unit_def(const char *raw) {
    char tok[40];
    size_t w = 0;
    const unsigned char *p = (const unsigned char *)raw;
    while (*p == ' ' || *p == '\t') p++;
    /* Skip degree symbol UTF-8 (C2 B0) or "deg " / "degrees " / "degree " */
    if (p[0] == 0xC2u && p[1] == 0xB0u) p += 2;
    else if (strncasecmp((const char *)p, "degrees ", 8) == 0) p += 8;
    else if (strncasecmp((const char *)p, "degree ", 7) == 0) p += 7;
    else if (strncasecmp((const char *)p, "deg ", 4) == 0) p += 4;
    else if (strncasecmp((const char *)p, "deg.", 4) == 0) { p += 4; while (*p == ' ') p++; }
    while (*p && w + 1 < sizeof(tok)) {
        if (*p == ' ' || *p == '\t' || *p == '.' || *p == '?' || *p == '!') break;
        tok[w++] = (char)tolower(*p++);
    }
    tok[w] = '\0';
    while (*p == ' ' || *p == '\t' || *p == '.' || *p == '?' || *p == '!') p++;
    if (*p != '\0' || w == 0) return NULL;
    for (int i = 0; kUnitDefs[i].alias; i++) {
        if (strcmp(tok, kUnitDefs[i].alias) == 0) return &kUnitDefs[i];
    }
    return NULL;
}

int tool_try_unit_convert(
    const char *query,
    char *out_title,
    size_t title_cap,
    char *out_snippet,
    size_t snip_cap
) {
    if (!query || !query[0]) return 0;
    char buf[160];
    if (tool_sanitize_search_query(query, buf, sizeof(buf)) != 0) return 0;
    size_t len = strlen(buf);
    while (len > 0 && (buf[len - 1] == '?' || buf[len - 1] == '!' || buf[len - 1] == '.' || buf[len - 1] == ' ')) {
        buf[--len] = '\0';
    }
    const char *p = buf;
    static const char *kLead[] = {
        "please convert ", "convert ", "what is ", "what's ",
        "how many ", "change ", NULL
    };
    for (int i = 0; kLead[i]; i++) {
        size_t pl = strlen(kLead[i]);
        if (strncasecmp(p, kLead[i], pl) == 0 && p[pl] != '\0') {
            p += pl;
            break;
        }
    }
    while (*p == ' ') p++;

    char *end = NULL;
    double val = strtod(p, &end);
    if (end == p || !isfinite(val)) return 0;
    p = end;
    while (*p == ' ') p++;
    if (!*p) return 0;

    /* Find separator (" to ", " into ", or " in "), preferring " to " so "6 ft to in" parses cleanly. */
    const char *sep = ci_strstr(p, " into ");
    size_t slen = 6;
    if (!sep) { sep = ci_strstr(p, " to "); slen = 4; }
    if (!sep) { sep = ci_strstr(p, " in "); slen = 4; }
    if (!sep || sep == p) return 0;

    char u1_raw[40], u2_raw[40];
    size_t l1 = (size_t)(sep - p);
    if (l1 >= sizeof(u1_raw)) return 0;
    memcpy(u1_raw, p, l1);
    u1_raw[l1] = '\0';
    while (l1 > 0 && u1_raw[l1 - 1] == ' ') u1_raw[--l1] = '\0';
    snprintf(u2_raw, sizeof(u2_raw), "%s", sep + slen);

    const unit_def_t *u1 = lookup_unit_def(u1_raw);
    const unit_def_t *u2 = lookup_unit_def(u2_raw);
    if (!u1 || !u2 || u1->family != u2->family) return 0;

    double res = 0.0;
    if (u1->family == UFAM_TEMP) {
        double c = val;
        if (u1->temp_id == 1) c = (val - 32.0) * (5.0 / 9.0);
        else if (u1->temp_id == 2) c = val - 273.15;
        if (u2->temp_id == 0) res = c;
        else if (u2->temp_id == 1) res = c * (9.0 / 5.0) + 32.0;
        else res = c + 273.15;
    } else {
        if (u1->family == UFAM_LEN && u1 == u2) return 0;
        res = val * u1->to_base / u2->to_base;
    }
    if (!isfinite(res)) return 0;

    char vbuf[32], rbuf[32];
    fmt_dec_trimmed(val, 4, vbuf, sizeof(vbuf));
    int rdec = (fabs(res) > 0.0 && fabs(res) < 1.0) ? 3 : 2;
    if (fabs(res) > 0.0 && fabs(res) < 0.005) rdec = 4;
    fmt_dec_trimmed(res, rdec, rbuf, sizeof(rbuf));

    const char *sp1 = (u1->family == UFAM_TEMP && u1->temp_id != 2) ? "" : " ";
    const char *sp2 = (u2->family == UFAM_TEMP && u2->temp_id != 2) ? "" : " ";
    if (out_title && title_cap > 0) snprintf(out_title, title_cap, "Unit Conversion");
    if (out_snippet && snip_cap > 0) {
        snprintf(out_snippet, snip_cap, "%s%s%s = %s%s%s.", vbuf, sp1, u1->label, rbuf, sp2, u2->label);
    }
    return 1;
}

/* 2. Live Crypto Spot Price — Coinbase */
int tool_match_crypto_query(const char *query, char out_sym[8], char out_name[24]) {
    if (out_sym) out_sym[0] = '\0';
    if (out_name) out_name[0] = '\0';
    if (!query || !query[0]) return 0;

    int has_price_intent = (
        ci_find_word(query, "price", 0) != NULL ||
        ci_find_word(query, "spot", 0) != NULL ||
        ci_find_word(query, "worth", 0) != NULL ||
        ci_find_word(query, "cost", 0) != NULL ||
        ci_find_word(query, "value", 0) != NULL ||
        ci_strstr(query, "trading at") != NULL ||
        ci_strstr(query, "how much is") != NULL ||
        ci_strstr(query, "how much does") != NULL
    );
    if (!has_price_intent) return 0;

    static const struct { const char *kw; const char *sym; const char *name; } kCryptos[] = {
        {"bitcoin", "BTC", "Bitcoin"}, {"btc", "BTC", "Bitcoin"},
        {"ethereum", "ETH", "Ethereum"}, {"ether", "ETH", "Ethereum"}, {"eth", "ETH", "Ethereum"},
        {"solana", "SOL", "Solana"}, {"sol", "SOL", "Solana"},
        {"dogecoin", "DOGE", "Dogecoin"}, {"doge", "DOGE", "Dogecoin"},
        {"xrp", "XRP", "XRP"}, {"ripple", "XRP", "XRP"},
        {"cardano", "ADA", "Cardano"}, {"ada", "ADA", "Cardano"},
        {"litecoin", "LTC", "Litecoin"}, {"ltc", "LTC", "Litecoin"},
        {NULL, NULL, NULL}
    };
    for (int i = 0; kCryptos[i].kw; i++) {
        if (ci_find_word(query, kCryptos[i].kw, 0) != NULL) {
            if (out_sym) snprintf(out_sym, 8, "%s", kCryptos[i].sym);
            if (out_name) snprintf(out_name, 24, "%s", kCryptos[i].name);
            return 1;
        }
    }
    return 0;
}

int tool_parse_coinbase_spot(
    const char *json,
    const char *sym,
    const char *name,
    const char *today,
    char *out_title,
    size_t title_cap,
    char *out_snippet,
    size_t snip_cap
) {
    if (!json || !json[0] || !sym || !name) return -1;
    const char *end = json + strlen(json);
    const char *data = NULL, *data_end = NULL;
    if (json_obj_find_member(json, end, "data", &data, &data_end) != 0 || *data != '{') return -1;
    char amt_s[40];
    if (json_obj_get_str(data, data_end, "amount", amt_s, sizeof(amt_s)) != 0 || !amt_s[0]) return -1;
    char *ae = NULL;
    double price = strtod(amt_s, &ae);
    if (ae == amt_s || !isfinite(price) || price <= 0.0) return -1;

    char pbuf[48];
    if (price >= 1.0) fmt_money_commas(price, 2, pbuf, sizeof(pbuf));
    else snprintf(pbuf, sizeof(pbuf), "%.4f", price);

    if (out_title && title_cap > 0) snprintf(out_title, title_cap, "%s (%s) Price", name, sym);
    if (out_snippet && snip_cap > 0) {
        if (today && today[0]) {
            snprintf(out_snippet, snip_cap, "%s (%s) live spot price: $%s USD (as of %s).", name, sym, pbuf, today);
        } else {
            snprintf(out_snippet, snip_cap, "%s (%s) live spot price: $%s USD.", name, sym, pbuf);
        }
    }
    return 0;
}

/* 3. Live Currency / FX Conversion — Open ER-API */
static int lookup_fx_code(const char *tok, char out[4]) {
    static const struct { const char *alias; const char *code; } kFx[] = {
        {"usd", "USD"}, {"dollar", "USD"}, {"dollars", "USD"},
        {"eur", "EUR"}, {"euro", "EUR"}, {"euros", "EUR"},
        {"gbp", "GBP"}, {"pound", "GBP"}, {"pounds", "GBP"},
        {"jpy", "JPY"}, {"yen", "JPY"},
        {"cad", "CAD"}, {"aud", "AUD"}, {"chf", "CHF"},
        {"cny", "CNY"}, {"rmb", "CNY"}, {"yuan", "CNY"},
        {"inr", "INR"}, {"rupee", "INR"}, {"rupees", "INR"},
        {"mxn", "MXN"}, {"peso", "MXN"}, {"pesos", "MXN"},
        {"krw", "KRW"}, {"won", "KRW"},
        {"brl", "BRL"},
        {NULL, NULL}
    };
    for (int i = 0; kFx[i].alias; i++) {
        if (strcasecmp(tok, kFx[i].alias) == 0) {
            memcpy(out, kFx[i].code, 4);
            return 1;
        }
    }
    return 0;
}

int tool_parse_fx_query(const char *query, double *out_amount, char out_base[4], char out_target[4]) {
    if (out_amount) *out_amount = 1.0;
    if (out_base) out_base[0] = '\0';
    if (out_target) out_target[0] = '\0';
    if (!query || !query[0]) return 0;

    char buf[160];
    if (tool_sanitize_search_query(query, buf, sizeof(buf)) != 0) return 0;
    size_t len = strlen(buf);
    while (len > 0 && (buf[len - 1] == '?' || buf[len - 1] == '!' || buf[len - 1] == '.' || buf[len - 1] == ' ')) {
        buf[--len] = '\0';
    }
    const char *p = buf;
    static const char *kLead[] = {
        "exchange rate for ", "exchange rate ", "convert ",
        "what is the exchange rate for ", "what is ", "what's ",
        "how much is ", "how many ", NULL
    };
    for (int pass = 0; pass < 2; pass++) {
        for (int i = 0; kLead[i]; i++) {
            size_t pl = strlen(kLead[i]);
            if (strncasecmp(p, kLead[i], pl) == 0 && p[pl] != '\0') {
                p += pl;
                while (*p == ' ') p++;
                break;
            }
        }
    }

    double amt = 1.0;
    if (isdigit((unsigned char)*p) || *p == '.') {
        char *end = NULL;
        double v = strtod(p, &end);
        if (end > p && isfinite(v) && v > 0.0) {
            amt = v;
            p = end;
            while (*p == ' ') p++;
        }
    }

    char base_tok[24], tgt_tok[24];
    size_t bl = 0;
    while (*p && isalpha((unsigned char)*p) && bl + 1 < sizeof(base_tok)) {
        base_tok[bl++] = *p++;
    }
    base_tok[bl] = '\0';
    char base[4];
    if (!lookup_fx_code(base_tok, base)) return 0;

    while (*p == ' ') p++;
    if (strncasecmp(p, "to ", 3) == 0) p += 3;
    else if (strncasecmp(p, "in ", 3) == 0) p += 3;
    else if (strncasecmp(p, "into ", 5) == 0) p += 5;
    else return 0;
    while (*p == ' ') p++;

    size_t tl = 0;
    while (*p && isalpha((unsigned char)*p) && tl + 1 < sizeof(tgt_tok)) {
        tgt_tok[tl++] = *p++;
    }
    tgt_tok[tl] = '\0';
    char target[4];
    if (!lookup_fx_code(tgt_tok, target)) return 0;
    if (strcmp(base, target) == 0) return 0;

    if (out_amount) *out_amount = amt;
    if (out_base) memcpy(out_base, base, 4);
    if (out_target) memcpy(out_target, target, 4);
    return 1;
}

int tool_parse_erapi_rate(
    const char *json,
    const char *base,
    const char *target,
    double amount,
    char *out_title,
    size_t title_cap,
    char *out_snippet,
    size_t snip_cap
) {
    if (!json || !json[0] || !base || !target || !isfinite(amount) || amount <= 0.0) return -1;
    const char *end = json + strlen(json);
    char res_s[24];
    if (json_obj_get_str(json, end, "result", res_s, sizeof(res_s)) == 0 && strcmp(res_s, "success") != 0) {
        return -1;
    }
    const char *rates = NULL, *rates_end = NULL;
    if (json_obj_find_member(json, end, "rates", &rates, &rates_end) != 0 || *rates != '{') return -1;
    double rate = 0.0;
    if (json_obj_get_num(rates, rates_end, target, &rate) != 0 || rate <= 0.0) return -1;

    double conv = amount * rate;
    int cdec = (strcmp(target, "JPY") == 0 || strcmp(target, "KRW") == 0) ? 0 : 2;
    if (conv < 1.0 && conv > 0.0) cdec = 4;
    char abuf[40], cbuf[48], rbuf[32];
    fmt_dec_trimmed(amount, 2, abuf, sizeof(abuf));
    fmt_money_commas(conv, cdec, cbuf, sizeof(cbuf));
    snprintf(rbuf, sizeof(rbuf), (rate >= 10.0) ? "%.2f" : "%.4f", rate);

    if (out_title && title_cap > 0) snprintf(out_title, title_cap, "%s to %s Exchange Rate", base, target);
    if (out_snippet && snip_cap > 0) {
        snprintf(out_snippet, snip_cap, "%s %s = %s %s (rate: 1 %s = %s %s).",
                 abuf, base, cbuf, target, base, rbuf, target);
    }
    return 0;
}

/* 4. Live Sports Scores — ESPN Public Scoreboard */
int tool_match_sports_query(const char *query, char out_sport[24], char out_league[16], char out_team[32]) {
    if (out_sport) out_sport[0] = '\0';
    if (out_league) out_league[0] = '\0';
    if (out_team) out_team[0] = '\0';
    if (!query || !query[0]) return 0;

    int has_intent = (
        ci_find_word(query, "score", 0) != NULL ||
        ci_find_word(query, "scores", 0) != NULL ||
        ci_find_word(query, "scoreboard", 0) != NULL ||
        ci_find_word(query, "game", 0) != NULL ||
        ci_find_word(query, "games", 0) != NULL ||
        ci_find_word(query, "won", 0) != NULL ||
        ci_find_word(query, "beat", 0) != NULL ||
        ci_find_word(query, "playing", 0) != NULL ||
        ci_find_word(query, "win", 0) != NULL
    );
    if (!has_intent) return 0;

    const char *sport = NULL, *league = NULL;
    if (ci_find_word(query, "nba", 0) != NULL) { sport = "basketball"; league = "nba"; }
    else if (ci_find_word(query, "nfl", 0) != NULL) { sport = "football"; league = "nfl"; }
    else if (ci_find_word(query, "mlb", 0) != NULL) { sport = "baseball"; league = "mlb"; }
    else if (ci_find_word(query, "nhl", 0) != NULL) { sport = "hockey"; league = "nhl"; }

    static const struct { const char *kw; const char *sport; const char *league; const char *match; } kTeams[] = {
        /* NBA */
        {"lakers", "basketball", "nba", "Lakers"},
        {"warriors", "basketball", "nba", "Warriors"},
        {"celtics", "basketball", "nba", "Celtics"},
        {"knicks", "basketball", "nba", "Knicks"},
        {"heat", "basketball", "nba", "Heat"},
        {"bulls", "basketball", "nba", "Bulls"},
        {"bucks", "basketball", "nba", "Bucks"},
        {"nuggets", "basketball", "nba", "Nuggets"},
        {"suns", "basketball", "nba", "Suns"},
        {"mavericks", "basketball", "nba", "Mavericks"},
        {"mavs", "basketball", "nba", "Mavericks"},
        {"76ers", "basketball", "nba", "76ers"},
        {"sixers", "basketball", "nba", "76ers"},
        {"nets", "basketball", "nba", "Nets"},
        {"clippers", "basketball", "nba", "Clippers"},
        {"rockets", "basketball", "nba", "Rockets"},
        {"spurs", "basketball", "nba", "Spurs"},
        {"thunder", "basketball", "nba", "Thunder"},
        {"grizzlies", "basketball", "nba", "Grizzlies"},
        {"timberwolves", "basketball", "nba", "Timberwolves"},
        {"cavaliers", "basketball", "nba", "Cavaliers"},
        {"cavs", "basketball", "nba", "Cavaliers"},
        {"pacers", "basketball", "nba", "Pacers"},
        {"hawks", "basketball", "nba", "Hawks"},
        {"magic", "basketball", "nba", "Magic"},
        {"hornets", "basketball", "nba", "Hornets"},
        {"pistons", "basketball", "nba", "Pistons"},
        {"raptors", "basketball", "nba", "Raptors"},
        {"blazers", "basketball", "nba", "Trail Blazers"},
        {"pelicans", "basketball", "nba", "Pelicans"},
        {"kings", "basketball", "nba", "Kings"},
        {"jazz", "basketball", "nba", "Jazz"},
        {"wizards", "basketball", "nba", "Wizards"},
        /* NFL */
        {"chiefs", "football", "nfl", "Chiefs"},
        {"49ers", "football", "nfl", "49ers"},
        {"niners", "football", "nfl", "49ers"},
        {"cowboys", "football", "nfl", "Cowboys"},
        {"eagles", "football", "nfl", "Eagles"},
        {"bills", "football", "nfl", "Bills"},
        {"ravens", "football", "nfl", "Ravens"},
        {"packers", "football", "nfl", "Packers"},
        {"lions", "football", "nfl", "Lions"},
        {"bears", "football", "nfl", "Bears"},
        {"bengals", "football", "nfl", "Bengals"},
        {"dolphins", "football", "nfl", "Dolphins"},
        {"patriots", "football", "nfl", "Patriots"},
        {"steelers", "football", "nfl", "Steelers"},
        {"texans", "football", "nfl", "Texans"},
        {"seahawks", "football", "nfl", "Seahawks"},
        {"rams", "football", "nfl", "Rams"},
        {"vikings", "football", "nfl", "Vikings"},
        {"broncos", "football", "nfl", "Broncos"},
        {"chargers", "football", "nfl", "Chargers"},
        {"raiders", "football", "nfl", "Raiders"},
        {"falcons", "football", "nfl", "Falcons"},
        {"saints", "football", "nfl", "Saints"},
        {"buccaneers", "football", "nfl", "Buccaneers"},
        {"bucs", "football", "nfl", "Buccaneers"},
        {"colts", "football", "nfl", "Colts"},
        {"jaguars", "football", "nfl", "Jaguars"},
        {"titans", "football", "nfl", "Titans"},
        {"browns", "football", "nfl", "Browns"},
        {"commanders", "football", "nfl", "Commanders"},
        {"giants", "football", "nfl", "Giants"},
        {"jets", "football", "nfl", "Jets"},
        {"panthers", "football", "nfl", "Panthers"},
        {"cardinals", "football", "nfl", "Cardinals"},
        /* MLB */
        {"dodgers", "baseball", "mlb", "Dodgers"},
        {"yankees", "baseball", "mlb", "Yankees"},
        {"mets", "baseball", "mlb", "Mets"},
        {"red sox", "baseball", "mlb", "Red Sox"},
        {"cubs", "baseball", "mlb", "Cubs"},
        {"braves", "baseball", "mlb", "Braves"},
        {"astros", "baseball", "mlb", "Astros"},
        {"phillies", "baseball", "mlb", "Phillies"},
        {"padres", "baseball", "mlb", "Padres"},
        {"orioles", "baseball", "mlb", "Orioles"},
        {"mariners", "baseball", "mlb", "Mariners"},
        {"blue jays", "baseball", "mlb", "Blue Jays"},
        {"guardians", "baseball", "mlb", "Guardians"},
        {"brewers", "baseball", "mlb", "Brewers"},
        {"pirates", "baseball", "mlb", "Pirates"},
        {"reds", "baseball", "mlb", "Reds"},
        {"tigers", "baseball", "mlb", "Tigers"},
        {"royals", "baseball", "mlb", "Royals"},
        {"rays", "baseball", "mlb", "Rays"},
        {"angels", "baseball", "mlb", "Angels"},
        {"marlins", "baseball", "mlb", "Marlins"},
        {"rockies", "baseball", "mlb", "Rockies"},
        {"nationals", "baseball", "mlb", "Nationals"},
        {"white sox", "baseball", "mlb", "White Sox"},
        {"twins", "baseball", "mlb", "Twins"},
        {"diamondbacks", "baseball", "mlb", "Diamondbacks"},
        /* NHL */
        {"bruins", "hockey", "nhl", "Bruins"},
        {"maple leafs", "hockey", "nhl", "Maple Leafs"},
        {"leafs", "hockey", "nhl", "Maple Leafs"},
        {"oilers", "hockey", "nhl", "Oilers"},
        {"avalanche", "hockey", "nhl", "Avalanche"},
        {"golden knights", "hockey", "nhl", "Golden Knights"},
        {"hurricanes", "hockey", "nhl", "Hurricanes"},
        {"stars", "hockey", "nhl", "Stars"},
        {"lightning", "hockey", "nhl", "Lightning"},
        {"penguins", "hockey", "nhl", "Penguins"},
        {"capitals", "hockey", "nhl", "Capitals"},
        {"blackhawks", "hockey", "nhl", "Blackhawks"},
        {"red wings", "hockey", "nhl", "Red Wings"},
        {"canadiens", "hockey", "nhl", "Canadiens"},
        {"canucks", "hockey", "nhl", "Canucks"},
        {"flames", "hockey", "nhl", "Flames"},
        {"kraken", "hockey", "nhl", "Kraken"},
        {"flyers", "hockey", "nhl", "Flyers"},
        {"devils", "hockey", "nhl", "Devils"},
        {"islanders", "hockey", "nhl", "Islanders"},
        {"senators", "hockey", "nhl", "Senators"},
        {"sabres", "hockey", "nhl", "Sabres"},
        {"predators", "hockey", "nhl", "Predators"},
        {"sharks", "hockey", "nhl", "Sharks"},
        {"ducks", "hockey", "nhl", "Ducks"},
        {"blue jackets", "hockey", "nhl", "Blue Jackets"},
        {"rangers", "hockey", "nhl", "Rangers"},
        {NULL, NULL, NULL, NULL}
    };

    const char *team = NULL;
    for (int i = 0; kTeams[i].kw; i++) {
        if (league && strcmp(kTeams[i].league, league) != 0) continue;
        if (ci_find_word(query, kTeams[i].kw, 0) != NULL) {
            if (!sport) { sport = kTeams[i].sport; league = kTeams[i].league; }
            team = kTeams[i].match;
            break;
        }
    }
    /* Handle ambiguous teams when explicit league matches a different entry */
    if (league && !team) {
        if (strcmp(league, "mlb") == 0) {
            if (ci_find_word(query, "giants", 0)) team = "Giants";
            else if (ci_find_word(query, "cardinals", 0)) team = "Cardinals";
            else if (ci_find_word(query, "rangers", 0)) team = "Rangers";
        } else if (strcmp(league, "nhl") == 0) {
            if (ci_find_word(query, "jets", 0)) team = "Jets";
            else if (ci_find_word(query, "panthers", 0)) team = "Panthers";
            else if (ci_find_word(query, "kings", 0)) team = "Kings";
        }
    }
    if (!sport || !league) return 0;
    if (out_sport) snprintf(out_sport, 24, "%s", sport);
    if (out_league) snprintf(out_league, 16, "%s", league);
    if (out_team) snprintf(out_team, 32, "%s", team ? team : "");
    return 1;
}

int tool_parse_espn_scoreboard(
    const char *json,
    const char *league_label,
    const char *team_filter,
    char *out_title,
    size_t title_cap,
    char *out_snippet,
    size_t snip_cap
) {
    if (out_title && title_cap > 0) out_title[0] = '\0';
    if (out_snippet && snip_cap > 0) out_snippet[0] = '\0';
    if (!json || !json[0]) return -1;

    const char *end = json + strlen(json);
    const char *evs = NULL, *evs_end = NULL;
    if (json_obj_find_member(json, end, "events", &evs, &evs_end) != 0 || *evs != '[') return -1;

    int max_games = (team_filter && team_filter[0]) ? 1 : 3;
    int matched = 0;
    char lines[3][160];
    char first_title[128] = "";

    const char *p = evs + 1;
    for (;;) {
        skip_ws_end(&p, evs_end);
        if (p < evs_end && *p == ',') { p++; skip_ws_end(&p, evs_end); }
        if (p >= evs_end || *p != '{') break;
        const char *oe = json_skip_value(p, evs_end);
        if (!oe) break;

        char ev_name[128], ev_short[64];
        ev_name[0] = ev_short[0] = '\0';
        json_obj_get_str(p, oe, "name", ev_name, sizeof(ev_name));
        json_obj_get_str(p, oe, "shortName", ev_short, sizeof(ev_short));

        const char *comps = NULL, *comps_end = NULL;
        if (json_obj_find_member(p, oe, "competitions", &comps, &comps_end) == 0 && *comps == '[') {
            const char *c0 = comps + 1;
            skip_ws_end(&c0, comps_end);
            if (c0 < comps_end && *c0 == '{') {
                const char *c0e = json_skip_value(c0, comps_end);
                if (c0e) {
                    char state[16] = "", short_detail[64] = "";
                    const char *st = NULL, *ste = NULL, *stt = NULL, *stte = NULL;
                    if (json_obj_find_member(c0, c0e, "status", &st, &ste) == 0 &&
                        json_obj_find_member(st, ste, "type", &stt, &stte) == 0) {
                        json_obj_get_str(stt, stte, "state", state, sizeof(state));
                        json_obj_get_str(stt, stte, "shortDetail", short_detail, sizeof(short_detail));
                    }

                    char away_name[48] = "", home_name[48] = "";
                    char away_disp[64] = "", home_disp[64] = "";
                    char away_abbr[16] = "", home_abbr[16] = "";
                    char away_score[16] = "0", home_score[16] = "0";
                    const char *tarr = NULL, *tarr_end = NULL;
                    if (json_obj_find_member(c0, c0e, "competitors", &tarr, &tarr_end) == 0 && *tarr == '[') {
                        const char *tp = tarr + 1;
                        for (int ti = 0; ti < 2; ti++) {
                            skip_ws_end(&tp, tarr_end);
                            if (tp < tarr_end && *tp == ',') { tp++; skip_ws_end(&tp, tarr_end); }
                            if (tp >= tarr_end || *tp != '{') break;
                            const char *tpe = json_skip_value(tp, tarr_end);
                            if (!tpe) break;
                            char ha[16] = "", sc[16] = "0", sname[48] = "", dname[64] = "", abbr[16] = "";
                            json_obj_get_str(tp, tpe, "homeAway", ha, sizeof(ha));
                            json_obj_get_str(tp, tpe, "score", sc, sizeof(sc));
                            const char *tm = NULL, *tme = NULL;
                            if (json_obj_find_member(tp, tpe, "team", &tm, &tme) == 0 && *tm == '{') {
                                json_obj_get_str(tm, tme, "shortDisplayName", sname, sizeof(sname));
                                json_obj_get_str(tm, tme, "displayName", dname, sizeof(dname));
                                json_obj_get_str(tm, tme, "abbreviation", abbr, sizeof(abbr));
                                if (!sname[0]) snprintf(sname, sizeof(sname), "%s", dname[0] ? dname : abbr);
                            }
                            if (strcmp(ha, "away") == 0) {
                                snprintf(away_name, sizeof(away_name), "%s", sname);
                                snprintf(away_disp, sizeof(away_disp), "%s", dname);
                                snprintf(away_abbr, sizeof(away_abbr), "%s", abbr);
                                snprintf(away_score, sizeof(away_score), "%s", sc[0] ? sc : "0");
                            } else {
                                snprintf(home_name, sizeof(home_name), "%s", sname);
                                snprintf(home_disp, sizeof(home_disp), "%s", dname);
                                snprintf(home_abbr, sizeof(home_abbr), "%s", abbr);
                                snprintf(home_score, sizeof(home_score), "%s", sc[0] ? sc : "0");
                            }
                            tp = tpe;
                        }
                    }

                    int hit = 1;
                    if (team_filter && team_filter[0]) {
                        hit = (ci_strstr(away_disp, team_filter) != NULL ||
                               ci_strstr(home_disp, team_filter) != NULL ||
                               ci_strstr(away_name, team_filter) != NULL ||
                               ci_strstr(home_name, team_filter) != NULL ||
                               strcasecmp(away_abbr, team_filter) == 0 ||
                               strcasecmp(home_abbr, team_filter) == 0 ||
                               ci_strstr(ev_name, team_filter) != NULL);
                    }
                    if (hit && away_name[0] && home_name[0] && matched < max_games) {
                        if (strcmp(state, "pre") == 0) {
                            snprintf(lines[matched], sizeof(lines[matched]), "%s at %s (%s)",
                                     away_name, home_name, short_detail[0] ? short_detail : "Scheduled");
                        } else {
                            snprintf(lines[matched], sizeof(lines[matched]), "%s %s, %s %s (%s)",
                                     away_name, away_score, home_name, home_score,
                                     short_detail[0] ? short_detail : state);
                        }
                        if (matched == 0 && team_filter && team_filter[0]) {
                            snprintf(first_title, sizeof(first_title), "%s",
                                     ev_name[0] ? ev_name : (ev_short[0] ? ev_short : "ESPN Scoreboard"));
                        }
                        matched++;
                        if (matched >= max_games) break;
                    }
                }
            }
        }
        p = oe;
    }

    if (matched == 0) return -1;
    char joined[768];
    size_t jw = 0;
    for (int i = 0; i < matched; i++) {
        size_t need = (i > 0 ? 2 : 0) + strlen(lines[i]) + 2;
        if (jw + need >= WEB_SEARCH_SNIPPET_MAX && i > 0) break;
        int n = snprintf(joined + jw, sizeof(joined) - jw, "%s%s", i > 0 ? "; " : "", lines[i]);
        if (n <= 0 || (size_t)n >= sizeof(joined) - jw) break;
        jw += (size_t)n;
    }
    if (jw + 2 < sizeof(joined)) { joined[jw++] = '.'; joined[jw] = '\0'; }

    if (out_title && title_cap > 0) {
        if (first_title[0]) snprintf(out_title, title_cap, "%s", first_title);
        else snprintf(out_title, title_cap, "%s Scoreboard", league_label && league_label[0] ? league_label : "ESPN");
    }
    if (out_snippet && snip_cap > 0) {
        tool_clean_and_truncate_snippet(joined, out_snippet, snip_cap, WEB_SEARCH_SNIPPET_MAX);
    }
    return 0;
}

/* 5. Live Tech News — Hacker News Algolia */
int tool_is_hn_query(const char *query) {
    if (!query || !query[0]) return 0;
    return (ci_strstr(query, "hacker news") != NULL ||
            ci_strstr(query, "hackernews") != NULL ||
            ci_strstr(query, "hn front page") != NULL ||
            ci_strstr(query, "trending on hn") != NULL ||
            ci_strstr(query, "top tech news") != NULL ||
            ci_strstr(query, "hn news") != NULL);
}

int tool_parse_hn_frontpage(
    const char *json,
    char *out_title,
    size_t title_cap,
    char *out_snippet,
    size_t snip_cap
) {
    if (out_title && title_cap > 0) out_title[0] = '\0';
    if (out_snippet && snip_cap > 0) out_snippet[0] = '\0';
    if (!json || !json[0]) return -1;

    const char *end = json + strlen(json);
    const char *hits = NULL, *hits_end = NULL;
    if (json_obj_find_member(json, end, "hits", &hits, &hits_end) != 0 || *hits != '[') return -1;

    char joined[768];
    size_t jw = 0;
    int count = 0;
    const char *p = hits + 1;
    for (int idx = 0; idx < 6 && count < 4; idx++) {
        skip_ws_end(&p, hits_end);
        if (p < hits_end && *p == ',') { p++; skip_ws_end(&p, hits_end); }
        if (p >= hits_end || *p != '{') break;
        const char *oe = json_skip_value(p, hits_end);
        if (!oe) break;

        char raw_t[160], clean_t[160];
        raw_t[0] = '\0';
        double pts = 0.0;
        if (json_obj_get_str(p, oe, "title", raw_t, sizeof(raw_t)) == 0 && raw_t[0]) {
            json_obj_get_num(p, oe, "points", &pts);
            tool_clean_and_truncate_snippet(raw_t, clean_t, sizeof(clean_t), 120);
            char item[192];
            int ilen = snprintf(item, sizeof(item), "%s%d. %s (%.0f pts)",
                                count > 0 ? "; " : "", count + 1, clean_t, pts > 0 ? pts : 0.0);
            if (ilen > 0) {
                if (count > 0 && jw + (size_t)ilen >= WEB_SEARCH_SNIPPET_MAX - 1) break;
                if (jw + (size_t)ilen < sizeof(joined) - 2) {
                    memcpy(joined + jw, item, (size_t)ilen);
                    jw += (size_t)ilen;
                    joined[jw] = '\0';
                    count++;
                }
            }
        }
        p = oe;
    }
    if (count == 0) return -1;
    if (jw + 2 < sizeof(joined)) { joined[jw++] = '.'; joined[jw] = '\0'; }
    if (out_title && title_cap > 0) snprintf(out_title, title_cap, "Hacker News Front Page");
    if (out_snippet && snip_cap > 0) {
        tool_clean_and_truncate_snippet(joined, out_snippet, snip_cap, WEB_SEARCH_SNIPPET_MAX);
    }
    return 0;
}

int tool_preserve_search_intent(const char *prompt, const char *query, char *out, size_t out_cap) {
    if (!prompt || !prompt[0] || !query || !query[0] || !out || out_cap < 2) return 0;
    const char *p = query;
    while (*p == ' ' || *p == '\t') p++;
    if (!*p) return 0;

    if (strncasecmp(p, "define ", 7) == 0 ||
        strncasecmp(p, "slang ", 6) == 0 ||
        strncasecmp(p, "definition of ", 14) == 0 ||
        strncasecmp(p, "meaning of ", 11) == 0 ||
        strncasecmp(p, "urban dictionary ", 17) == 0) {
        return 0;
    }

    int has_def_intent = (
        ci_strstr(prompt, "define ") != NULL ||
        ci_strstr(prompt, "definition of ") != NULL ||
        ci_strstr(prompt, "meaning of ") != NULL ||
        (ci_find_word(prompt, "mean", 0) != NULL && ci_strstr(prompt, "mean of ") == NULL)
    );
    if (!has_def_intent) return 0;

    int is_slang = (
        ci_find_word(prompt, "slang", 0) != NULL ||
        ci_find_word(prompt, "urban", 0) != NULL
    );
    const char *prefix = is_slang ? "slang" : "define";
    char term[160];
    snprintf(term, sizeof(term), "%s", p);
    size_t tl = strlen(term);
    while (tl > 0 && (term[tl - 1] == '?' || term[tl - 1] == '!' || term[tl - 1] == '.' || term[tl - 1] == ' ' || term[tl - 1] == '\t')) {
        term[--tl] = '\0';
    }
    const char *t = term;
    if (strncasecmp(t, "what does ", 10) == 0 && t[10] != '\0') {
        t += 10;
    }
    char cleaned[160];
    snprintf(cleaned, sizeof(cleaned), "%s", t);
    static const char *kTrail[] = { " mean in slang", " mean", " in slang", NULL };
    for (int pass = 0; pass < 2; pass++) {
        size_t cl = strlen(cleaned);
        for (int i = 0; kTrail[i]; i++) {
            size_t kl = strlen(kTrail[i]);
            if (cl > kl && strcasecmp(cleaned + cl - kl, kTrail[i]) == 0) {
                size_t nl = cl - kl;
                while (nl > 0 && (cleaned[nl - 1] == ' ' || cleaned[nl - 1] == '\t')) nl--;
                cleaned[nl] = '\0';
                break;
            }
        }
    }
    char *s = cleaned;
    while (*s == ' ' || *s == '\t' || *s == '"' || *s == '\'') s++;
    size_t sl = strlen(s);
    while (sl > 0 && (s[sl - 1] == ' ' || s[sl - 1] == '\t' || s[sl - 1] == '"' || s[sl - 1] == '\'')) {
        s[--sl] = '\0';
    }
    const char *final_term = (*s != '\0') ? s : p;
    int n = snprintf(out, out_cap, "%s %s", prefix, final_term);
    if (n <= 0 || (size_t)n >= out_cap) return 0;
    return 1;
}

/* 6. Word Definitions & Slang — Free Dictionary + Urban Dictionary */
int tool_parse_dict_query(const char *query, char *out_term, size_t term_cap, int *out_slang_only) {
    if (out_term && term_cap > 0) out_term[0] = '\0';
    if (out_slang_only) *out_slang_only = 0;
    if (!query || !query[0] || !out_term || term_cap < 2) return 0;

    char buf[160];
    if (tool_sanitize_search_query(query, buf, sizeof(buf)) != 0) return 0;
    size_t len = strlen(buf);
    while (len > 0 && (buf[len - 1] == '?' || buf[len - 1] == '!' || buf[len - 1] == '.' || buf[len - 1] == ' ')) {
        buf[--len] = '\0';
    }

    int slang = (ci_find_word(buf, "slang", 0) != NULL || ci_find_word(buf, "urban", 0) != NULL);
    const char *p = buf;
    int matched = 0;

    static const char *kLead[] = {
        "urban dictionary ", "what is the definition of ", "what's the definition of ",
        "what is the meaning of ", "what's the meaning of ",
        "definition of ", "meaning of ", "define ", "what does ", "slang for ", "slang ", NULL
    };
    for (int i = 0; kLead[i]; i++) {
        size_t pl = strlen(kLead[i]);
        if (strncasecmp(p, kLead[i], pl) == 0 && p[pl] != '\0') {
            if (strcmp(kLead[i], "what does ") == 0) {
                if (ci_strstr(p + pl, " mean") == NULL) return 0;
            }
            p += pl;
            matched = 1;
            break;
        }
    }
    if (!matched) return 0;

    /* Strip filler leading words */
    static const char *kFiller[] = {"the slang term ", "the slang word ", "the word ", "the term ", "slang ", NULL};
    for (int i = 0; kFiller[i]; i++) {
        size_t fl = strlen(kFiller[i]);
        if (strncasecmp(p, kFiller[i], fl) == 0 && p[fl] != '\0') {
            p += fl;
            break;
        }
    }

    char term[64];
    snprintf(term, sizeof(term), "%s", p);
    static const char *kTrail[] = {
        " mean in slang", " in slang", " mean today", " mean", " slang", " definition", NULL
    };
    for (int pass = 0; pass < 2; pass++) {
        size_t tl = strlen(term);
        for (int i = 0; kTrail[i]; i++) {
            size_t kl = strlen(kTrail[i]);
            if (tl > kl && strcasecmp(term + tl - kl, kTrail[i]) == 0) {
                term[tl - kl] = '\0';
                break;
            }
        }
    }
    /* Trim surrounding whitespace and quotes */
    char *s = term;
    while (*s == ' ' || *s == '"' || *s == '\'') s++;
    size_t tl = strlen(s);
    while (tl > 0 && (s[tl - 1] == ' ' || s[tl - 1] == '"' || s[tl - 1] == '\'' || s[tl - 1] == '?')) {
        s[--tl] = '\0';
    }
    if (tl < 1 || tl > 40) return 0;

    int words = 0;
    for (const char *q = s; *q; ) {
        while (*q == ' ') q++;
        if (!*q) break;
        words++;
        while (*q && *q != ' ') q++;
    }
    if (words == 0 || words > 3) return 0;

    snprintf(out_term, term_cap, "%s", s);
    if (out_slang_only) *out_slang_only = slang;
    return 1;
}

int tool_parse_free_dictionary(
    const char *json,
    char *out_title,
    size_t title_cap,
    char *out_snippet,
    size_t snip_cap
) {
    if (out_title && title_cap > 0) out_title[0] = '\0';
    if (out_snippet && snip_cap > 0) out_snippet[0] = '\0';
    if (!json || !json[0]) return -1;

    const char *end = json + strlen(json);
    const char *p = json;
    skip_ws_end(&p, end);
    if (p >= end || *p != '[') return -1;
    p++;
    skip_ws_end(&p, end);
    if (p >= end || *p != '{') return -1;
    const char *oe = json_skip_value(p, end);
    if (!oe) return -1;

    char word[64] = "";
    json_obj_get_str(p, oe, "word", word, sizeof(word));
    const char *ms = NULL, *me = NULL;
    if (json_obj_find_member(p, oe, "meanings", &ms, &me) != 0 || *ms != '[') return -1;

    const char *mp = ms + 1;
    skip_ws_end(&mp, me);
    if (mp >= me || *mp != '{') return -1;
    const char *mpe = json_skip_value(mp, me);
    if (!mpe) return -1;

    char pos[32] = "";
    json_obj_get_str(mp, mpe, "partOfSpeech", pos, sizeof(pos));
    const char *ds = NULL, *de = NULL;
    if (json_obj_find_member(mp, mpe, "definitions", &ds, &de) != 0 || *ds != '[') return -1;
    const char *dp = ds + 1;
    skip_ws_end(&dp, de);
    if (dp >= de || *dp != '{') return -1;
    const char *dpe = json_skip_value(dp, de);
    if (!dpe) return -1;

    char def[512] = "";
    if (json_obj_get_str(dp, dpe, "definition", def, sizeof(def)) != 0 || !def[0]) return -1;

    char combined[640];
    if (word[0] && pos[0]) snprintf(combined, sizeof(combined), "%s (%s): %s", word, pos, def);
    else if (word[0]) snprintf(combined, sizeof(combined), "%s: %s", word, def);
    else snprintf(combined, sizeof(combined), "%s", def);

    if (out_title && title_cap > 0) snprintf(out_title, title_cap, "%s", word[0] ? word : "Definition");
    if (out_snippet && snip_cap > 0) {
        size_t n = tool_clean_and_truncate_snippet(combined, out_snippet, snip_cap, WEB_SEARCH_SNIPPET_MAX);
        if (n < 8) return -1;
    }
    return 0;
}

int tool_parse_urban_dictionary(
    const char *json,
    char *out_title,
    size_t title_cap,
    char *out_snippet,
    size_t snip_cap
) {
    if (out_title && title_cap > 0) out_title[0] = '\0';
    if (out_snippet && snip_cap > 0) out_snippet[0] = '\0';
    if (!json || !json[0]) return -1;

    const char *end = json + strlen(json);
    const char *list = NULL, *list_end = NULL;
    if (json_obj_find_member(json, end, "list", &list, &list_end) != 0 || *list != '[') return -1;

    const char *p = list + 1;
    skip_ws_end(&p, list_end);
    if (p >= list_end || *p != '{') return -1;
    const char *oe = json_skip_value(p, list_end);
    if (!oe) return -1;

    char word[64] = "", raw_def[1024] = "";
    json_obj_get_str(p, oe, "word", word, sizeof(word));
    if (json_obj_get_str(p, oe, "definition", raw_def, sizeof(raw_def)) != 0 || !raw_def[0]) return -1;

    /* Strip Urban Dictionary [brackets] around cross-linked terms */
    char nobrack[1024];
    size_t w = 0;
    for (const char *q = raw_def; *q && w + 1 < sizeof(nobrack); q++) {
        if (*q == '[' || *q == ']') continue;
        nobrack[w++] = *q;
    }
    nobrack[w] = '\0';

    char combined[1152];
    if (word[0]) snprintf(combined, sizeof(combined), "%s (slang): %s", word, nobrack);
    else snprintf(combined, sizeof(combined), "%s", nobrack);

    if (out_title && title_cap > 0) snprintf(out_title, title_cap, "%s", word[0] ? word : "Slang Definition");
    if (out_snippet && snip_cap > 0) {
        size_t n = tool_clean_and_truncate_snippet(combined, out_snippet, snip_cap, WEB_SEARCH_SNIPPET_MAX);
        if (n < 8) return -1;
    }
    return 0;
}

/* 7. Grokipedia — Markdown link stripping & full-text-search parser */
size_t tool_strip_markdown_links(const char *src, char *dst, size_t dst_cap) {
    if (!dst || dst_cap == 0) return 0;
    dst[0] = '\0';
    if (!src || !src[0]) return 0;

    /* Drop truncated leading markdown URL / image-caption fragment ending in unmatched ')' within 140 bytes. */
    const char *start = src;
    const char *close_p = strchr(src, ')');
    if (close_p && (size_t)(close_p - src) < 140u) {
        int has_open = 0;
        for (const char *q = src; q < close_p; q++) {
            if (*q == '(') { has_open = 1; break; }
        }
        if (!has_open) {
            start = close_p + 1;
        }
    }

    size_t w = 0;
    for (const char *p = start; *p && w + 1 < dst_cap; ) {
        if (*p == '[') {
            const char *rb = strchr(p + 1, ']');
            if (rb && rb[1] == '(') {
                const char *rp = strchr(rb + 2, ')');
                size_t tlen = (size_t)(rb - (p + 1));
                for (size_t i = 0; i < tlen && w + 1 < dst_cap; i++) {
                    dst[w++] = p[1 + i];
                }
                if (rp) {
                    p = rp + 1;
                    continue;
                }
                /* Unclosed trailing markdown URL like "[text](https://..." */
                break;
            }
        }
        dst[w++] = *p++;
    }
    dst[w] = '\0';

    /* Trim stray leading punctuation/spaces left behind by highlight slicing (e.g. ", by Elon Musk...") */
    char *s = dst;
    while (*s == ' ' || *s == '\t' || *s == ',' || *s == ';' || *s == ':' || *s == '!' || *s == '.') s++;
    if (s != dst) {
        size_t nl = strlen(s);
        memmove(dst, s, nl + 1);
        w = nl;
    }
    return w;
}

int tool_parse_grokipedia_search(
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

    const char *end = json + strlen(json);
    const char *arr = NULL, *arr_end = NULL;
    if (json_obj_find_member(json, end, "results", &arr, &arr_end) != 0 || *arr != '[') return -1;

    int best_score = 0;
    char best_title[160] = "", best_snip[1024] = "";

    const char *p = arr + 1;
    for (int idx = 0; idx < 3; idx++) {
        skip_ws_end(&p, arr_end);
        if (p < arr_end && *p == ',') { p++; skip_ws_end(&p, arr_end); }
        if (p >= arr_end || *p != '{') break;
        const char *oe = json_skip_value(p, arr_end);
        if (!oe) break;

        char raw_title[160] = "", raw_snip[2048] = "";
        json_obj_get_str(p, oe, "title", raw_title, sizeof(raw_title));
        if (json_obj_get_str(p, oe, "snippet", raw_snip, sizeof(raw_snip)) != 0 || !raw_snip[0]) {
            p = oe;
            continue;
        }
        /* Reject raw markdown table snippets (e.g. "Track | 3:21 | | 4. |") */
        int pipes = 0;
        for (const char *q = raw_snip; *q; q++) {
            if (*q == '|') pipes++;
        }
        if (pipes >= 3) { p = oe; continue; }

        char stripped[2048], ctitle[160], csnip[1024];
        tool_strip_markdown_links(raw_snip, stripped, sizeof(stripped));
        tool_clean_and_truncate_snippet(raw_title, ctitle, sizeof(ctitle), sizeof(ctitle) - 1);
        size_t clen = tool_clean_and_truncate_snippet(stripped, csnip, sizeof(csnip), WEB_SEARCH_SNIPPET_MAX);
        if (clen < 24) { p = oe; continue; }

        int sc = score_wiki_search_hit(query, ctitle, csnip);
        if (sc > 0 && ctitle[0]) {
            if (strncasecmp(ctitle, "List of ", 8) == 0 &&
                (!query || (ci_strstr(query, "list of") == NULL && ci_find_word(query, "list", 0) == NULL))) {
                sc -= 12;
            }
            static const char *kLowValue[] = {"murder", "book", "novel", NULL};
            for (int i = 0; kLowValue[i]; i++) {
                if (ci_find_word(ctitle, kLowValue[i], 1) != NULL &&
                    (!query || ci_find_word(query, kLowValue[i], 1) == NULL)) {
                    sc -= 12;
                }
            }
        }
        if (sc > best_score) {
            best_score = sc;
            snprintf(best_title, sizeof(best_title), "%s", ctitle);
            snprintf(best_snip, sizeof(best_snip), "%s", csnip);
        }
        p = oe;
    }

    if (best_score <= 0 || !best_snip[0]) return -1;
    if (out_title && title_cap > 0) snprintf(out_title, title_cap, "%s", best_title);
    if (out_snippet && snip_cap > 0) snprintf(out_snippet, snip_cap, "%s", best_snip);
    return 0;
}

static int try_espn_scoreboard(
    const char *sport,
    const char *league,
    const char *team_filter,
    int timeout_ms,
    char *out_source,
    size_t src_cap,
    char *out_title,
    size_t title_cap,
    char *out_snippet,
    size_t snip_cap
) {
    /* ESPN scoreboard JSON is ~83-230 KiB; allocate a transient buffer and free immediately. */
    const size_t espn_cap = 524288u;
    char *ebuf = (char *)malloc(espn_cap);
    if (!ebuf) return -1;

    char url[256];
    snprintf(url, sizeof(url), "https://site.api.espn.com/apis/site/v2/sports/%s/%s/scoreboard", sport, league);
    int status = 0;
    int rc = https_get_curl_cap(url, timeout_ms, espn_cap - 64u, &status, ebuf, espn_cap);
    int ret = -1;
    if (rc == -2) {
        ret = -2;
    } else if (rc == 0 && status == 200) {
        char lbl[16];
        size_t i = 0;
        for (; league[i] && i + 1 < sizeof(lbl); i++) lbl[i] = (char)toupper((unsigned char)league[i]);
        lbl[i] = '\0';
        if (tool_parse_espn_scoreboard(ebuf, lbl, team_filter, out_title, title_cap, out_snippet, snip_cap) == 0) {
            if (out_source && src_cap > 0) snprintf(out_source, src_cap, "espn");
            ret = 0;
        }
    }
    free(ebuf);
    return ret;
}

static void maybe_prepend_computed_age(
    const char *query,
    const char *today,
    char *snippet,
    size_t snip_cap
) {
    if (!query || !today || !snippet || !snippet[0] || snip_cap < 64) return;
    if (!is_age_query(query)) return;
    if (strncmp(snippet, "Age: ", 5) == 0) return;
    int ty = 0, tm = 0, td = 0;
    if (tool_parse_iso_date(today, &ty, &tm, &td) != 0) return;
    int age = 0;
    char dob[48];
    if (tool_compute_age_from_text(snippet, ty, tm, td, &age, dob, sizeof(dob)) != 0) return;

    char prefix[128];
    int plen = snprintf(prefix, sizeof(prefix), "Age: %d (born %s, as of %s). ", age, dob, today);
    if (plen <= 0 || (size_t)plen >= sizeof(prefix) || (size_t)plen + 16 >= snip_cap) return;

    char orig[768];
    snprintf(orig, sizeof(orig), "%s", snippet);
    size_t avail = WEB_SEARCH_SNIPPET_MAX;
    if (avail >= snip_cap) avail = snip_cap - 1;
    if ((size_t)plen >= avail) return;
    size_t body_budget = avail - (size_t)plen;
    char trimmed[768];
    tool_clean_and_truncate_snippet(orig, trimmed, sizeof(trimmed), body_budget);
    snprintf(snippet, snip_cap, "%s%s", prefix, trimmed);
}

static int fetch_geocode_city(
    const char *place,
    int timeout_ms,
    char *resp,
    size_t resp_cap,
    double *out_lat,
    double *out_lon,
    char *out_name,
    size_t name_cap,
    char *out_country,
    size_t country_cap
) {
    if (out_name && name_cap > 0) out_name[0] = '\0';
    if (out_country && country_cap > 0) out_country[0] = '\0';
    char enc[256], path[384];
    tool_url_encode(place, enc, sizeof(enc));
    snprintf(path, sizeof(path), "/v1/search?name=%s&count=1&format=json", enc);
    int status = 0;
    if (biscuit_http_request("geocoding-api.open-meteo.com", "80", "GET", path, NULL, NULL,
                             timeout_ms, &status, resp, resp_cap) != 0 || status != 200) {
        return -1;
    }
    if (biscuit_json_get_num(resp, "latitude", out_lat) != 0 ||
        biscuit_json_get_num(resp, "longitude", out_lon) != 0) {
        return -1;
    }
    if (biscuit_json_get_str(resp, "name", out_name, name_cap) != 0 || !out_name[0]) {
        snprintf(out_name, name_cap, "%s", place);
    }
    biscuit_json_get_str(resp, "country", out_country, country_cap);
    return 0;
}

static int try_distance_haversine(
    const char *qclean,
    int64_t deadline,
    char *resp,
    size_t resp_cap,
    char *out_source,
    size_t src_cap,
    char *out_title,
    size_t title_cap,
    char *out_snippet,
    size_t snip_cap
) {
    char place_a[96], place_b[96];
    if (tool_parse_distance_query(qclean, place_a, sizeof(place_a), place_b, sizeof(place_b)) != 0) {
        return 0; /* not a distance query */
    }
    int64_t rem = deadline - tools_now_ms();
    if (rem < 300) return -1;
    int step_ms = (int)(rem < 1400 ? rem : 1400);

    double lat1 = 0.0, lon1 = 0.0, lat2 = 0.0, lon2 = 0.0;
    char name1[96], ctry1[96], name2[96], ctry2[96];
    if (fetch_geocode_city(place_a, step_ms, resp, resp_cap, &lat1, &lon1,
                           name1, sizeof(name1), ctry1, sizeof(ctry1)) != 0) {
        return -1;
    }
    rem = deadline - tools_now_ms();
    if (rem < 300) return -1;
    step_ms = (int)(rem < 1400 ? rem : 1400);
    if (fetch_geocode_city(place_b, step_ms, resp, resp_cap, &lat2, &lon2,
                           name2, sizeof(name2), ctry2, sizeof(ctry2)) != 0) {
        return -1;
    }

    double km = tool_haversine_km(lat1, lon1, lat2, lon2);
    double miles = km * 0.6213711922;
    char full1[160], full2[160];
    if (ctry1[0]) snprintf(full1, sizeof(full1), "%s, %s", name1, ctry1);
    else snprintf(full1, sizeof(full1), "%s", name1);
    if (ctry2[0]) snprintf(full2, sizeof(full2), "%s, %s", name2, ctry2);
    else snprintf(full2, sizeof(full2), "%s", name2);

    if (out_source && src_cap > 0) snprintf(out_source, src_cap, "geocode-haversine");
    if (out_title && title_cap > 0) snprintf(out_title, title_cap, "%s to %s", name1, name2);
    if (out_snippet && snip_cap > 0) {
        snprintf(out_snippet, snip_cap,
                 "Straight-line distance from %s to %s is approximately %.0f miles (%.0f km).",
                 full1, full2, round(miles), round(km));
    }
    return 1;
}

static int try_wikidata_lookup(
    const char *qclean,
    wd_query_kind_t kind,
    const char *today,
    int64_t deadline,
    char *resp,
    size_t resp_cap,
    char *out_source,
    size_t src_cap,
    char *out_title,
    size_t title_cap,
    char *out_snippet,
    size_t snip_cap
) {
    if (kind == WD_KIND_NONE) return 0;
    char entity[96];
    if (tool_extract_entity_candidate(qclean, entity, sizeof(entity)) != 0) return 0;

    int64_t rem = deadline - tools_now_ms();
    if (rem < 400) return 0;
    int step_ms = (int)(rem < 1100 ? rem : 1100);

    char enc[256], url[640];
    tool_url_encode(entity, enc, sizeof(enc));
    snprintf(url, sizeof(url),
             "https://www.wikidata.org/w/api.php?action=wbsearchentities&search=%s&language=en&limit=5&format=json",
             enc);
    int status = 0;
    int rc = https_get_curl(url, step_ms, &status, resp, resp_cap);
    if (rc == -2) return -2;
    if (rc != 0 || status != 200) return 0;

    char qid[24], label[128];
    if (tool_parse_wikidata_search(resp, qclean, (int)kind, qid, sizeof(qid), label, sizeof(label)) != 0) {
        return 0;
    }

    const char *prop = (kind == WD_KIND_CEO) ? "P169" :
                       (kind == WD_KIND_FOUNDER) ? "P112" :
                       (kind == WD_KIND_POPULATION) ? "P1082" :
                       (kind == WD_KIND_CAPITAL) ? "P36" : "P569";
    rem = deadline - tools_now_ms();
    if (rem < 350) return 0;
    step_ms = (int)(rem < 1100 ? rem : 1100);

    snprintf(url, sizeof(url),
             "https://www.wikidata.org/w/api.php?action=wbgetclaims&entity=%s&property=%s&format=json",
             qid, prop);
    status = 0;
    rc = https_get_curl(url, step_ms, &status, resp, resp_cap);
    if (rc == -2) return -2;
    if (rc != 0 || status != 200) return 0;

    if (kind == WD_KIND_DOB) {
        char iso_dob[24];
        if (tool_parse_wikidata_dob(resp, iso_dob, sizeof(iso_dob)) != 0) return 0;
        int ty = 0, tm = 0, td = 0, age = 0;
        char dob_pretty[48];
        if (tool_parse_iso_date(today, &ty, &tm, &td) != 0 ||
            tool_compute_age_from_text(iso_dob, ty, tm, td, &age, dob_pretty, sizeof(dob_pretty)) != 0) {
            return 0;
        }
        if (out_source && src_cap > 0) snprintf(out_source, src_cap, "wikidata");
        if (out_title && title_cap > 0) snprintf(out_title, title_cap, "%s", label);
        if (out_snippet && snip_cap > 0) {
            snprintf(out_snippet, snip_cap,
                     "Age: %d (born %s, as of %s). %s (%s) was born on %s.",
                     age, dob_pretty, today, label, qid, dob_pretty);
        }
        return 1;
    }

    if (kind == WD_KIND_POPULATION) {
        int64_t pop = 0;
        int yr = 0;
        if (tool_parse_wikidata_population(resp, &pop, &yr) != 0) return 0;
        char pbuf[40];
        fmt_int_commas(pop, pbuf, sizeof(pbuf));
        if (out_source && src_cap > 0) snprintf(out_source, src_cap, "wikidata");
        if (out_title && title_cap > 0) snprintf(out_title, title_cap, "%s", label);
        if (out_snippet && snip_cap > 0) {
            if (yr > 0) {
                snprintf(out_snippet, snip_cap, "%s (%s): Population is %s (as of %d).", label, qid, pbuf, yr);
            } else {
                snprintf(out_snippet, snip_cap, "%s (%s): Population is %s.", label, qid, pbuf);
            }
        }
        return 1;
    }

    /* CEO (P169), Founder (P112), or Capital (P36): resolve target Q-ID label(s) via one batched wbgetentities call. */
    int max_q = (kind == WD_KIND_CEO || kind == WD_KIND_CAPITAL) ? 1 : 4;
    char tqids[4][24];
    int tcnt = 0;
    if (tool_parse_wikidata_claims_qids(resp, prop, max_q, tqids, &tcnt) != 0 || tcnt <= 0) {
        return 0;
    }

    char ids_param[128];
    size_t iw = 0;
    for (int i = 0; i < tcnt; i++) {
        int n = snprintf(ids_param + iw, sizeof(ids_param) - iw, "%s%s", (i > 0) ? "%7C" : "", tqids[i]);
        if (n <= 0 || (size_t)n >= sizeof(ids_param) - iw) break;
        iw += (size_t)n;
    }

    rem = deadline - tools_now_ms();
    if (rem < 350) return 0;
    step_ms = (int)(rem < 1100 ? rem : 1100);
    snprintf(url, sizeof(url),
             "https://www.wikidata.org/w/api.php?action=wbgetentities&ids=%s&props=labels&languages=en%%7Cmul&format=json",
             ids_param);
    status = 0;
    rc = https_get_curl(url, step_ms, &status, resp, resp_cap);
    if (rc == -2) return -2;
    if (rc != 0 || status != 200) return 0;

    char names[4][96];
    int ncnt = 0;
    for (int i = 0; i < tcnt; i++) {
        if (tool_parse_wikidata_label(resp, tqids[i], names[ncnt], sizeof(names[ncnt])) == 0 && names[ncnt][0]) {
            ncnt++;
        }
    }
    if (ncnt == 0) return 0;

    if (out_source && src_cap > 0) snprintf(out_source, src_cap, "wikidata");
    if (out_title && title_cap > 0) snprintf(out_title, title_cap, "%s", label);
    if (out_snippet && snip_cap > 0) {
        if (kind == WD_KIND_CEO) {
            snprintf(out_snippet, snip_cap, "%s (%s): Current CEO is %s.", label, qid, names[0]);
        } else if (kind == WD_KIND_CAPITAL) {
            snprintf(out_snippet, snip_cap, "%s (%s): Capital is %s.", label, qid, names[0]);
        } else {
            char listbuf[320];
            size_t lw = 0;
            for (int i = 0; i < ncnt; i++) {
                const char *sep = (i == 0) ? "" : (ncnt == 2 ? " and " : (i == ncnt - 1 ? ", and " : ", "));
                int n = snprintf(listbuf + lw, sizeof(listbuf) - lw, "%s%s", sep, names[i]);
                if (n <= 0 || (size_t)n >= sizeof(listbuf) - lw) break;
                lw += (size_t)n;
            }
            snprintf(out_snippet, snip_cap, "%s (%s): Founded by %s.", label, qid, listbuf);
        }
    }
    return 1;
}

static int ddg_hit_passes_guard(const char *query, const char *raw_json, const char *title, const char *snippet) {
    int qyears[4];
    int nyears = extract_query_years(query, qyears);
    for (int i = 0; i < nyears; i++) {
        if (!contains_year_token(title, qyears[i]) && !contains_year_token(snippet, qyears[i])) {
            return 0;
        }
    }
    /* If DDG fell back to RelatedTopics (AbstractText/Answer/Definition empty), apply keyword floor. */
    char abs_t[16], ans[16], def[16];
    abs_t[0] = ans[0] = def[0] = '\0';
    biscuit_json_get_str(raw_json, "AbstractText", abs_t, sizeof(abs_t));
    biscuit_json_get_str(raw_json, "Answer", ans, sizeof(ans));
    biscuit_json_get_str(raw_json, "Definition", def, sizeof(def));
    if (!abs_t[0] && !ans[0] && !def[0]) {
        return (score_wiki_search_hit(query, title, snippet) > 0);
    }
    return 1;
}

/* -------------------------------------------------------------------------
 * MyMemory zero-key live translation & fast-path helpers
 * ------------------------------------------------------------------------- */

typedef struct {
    const char *alias;
    const char *code;
    const char *label;
    uint8_t     is_short;
} lang_def_t;

static const lang_def_t kLangTable[] = {
    {"english", "en", "English", 0}, {"en", "en", "English", 1},
    {"spanish", "es", "Spanish", 0}, {"espanol", "es", "Spanish", 0},
    {"espa\xc3\xb1ol", "es", "Spanish", 0}, {"castilian", "es", "Spanish", 0}, {"es", "es", "Spanish", 1},
    {"french", "fr", "French", 0}, {"francais", "fr", "French", 0},
    {"fran\xc3\xa7" "ais", "fr", "French", 0}, {"fr", "fr", "French", 1},
    {"german", "de", "German", 0}, {"deutsch", "de", "German", 0}, {"de", "de", "German", 1},
    {"italian", "it", "Italian", 0}, {"italiano", "it", "Italian", 0}, {"it", "it", "Italian", 1},
    {"portuguese", "pt", "Portuguese", 0}, {"pt-br", "pt", "Portuguese", 1},
    {"pt-pt", "pt", "Portuguese", 1}, {"pt", "pt", "Portuguese", 1},
    {"japanese", "ja", "Japanese", 0}, {"nihongo", "ja", "Japanese", 0},
    {"ja", "ja", "Japanese", 1}, {"jp", "ja", "Japanese", 1},
    {"chinese", "zh-CN", "Chinese", 0}, {"mandarin", "zh-CN", "Chinese", 0},
    {"simplified chinese", "zh-CN", "Chinese", 0}, {"traditional chinese", "zh-TW", "Chinese", 0},
    {"zh-cn", "zh-CN", "Chinese", 1}, {"zh-tw", "zh-TW", "Chinese", 1}, {"zh", "zh-CN", "Chinese", 1},
    {"korean", "ko", "Korean", 0}, {"ko", "ko", "Korean", 1}, {"kr", "ko", "Korean", 1},
    {"arabic", "ar", "Arabic", 0}, {"ar", "ar", "Arabic", 1},
    {"farsi", "fa", "Farsi", 0}, {"persian", "fa", "Persian", 0}, {"fa", "fa", "Persian", 1},
    {"russian", "ru", "Russian", 0}, {"ru", "ru", "Russian", 1},
    {"hindi", "hi", "Hindi", 0}, {"hi", "hi", "Hindi", 1},
    {"turkish", "tr", "Turkish", 0}, {"tr", "tr", "Turkish", 1},
    {"dutch", "nl", "Dutch", 0}, {"nl", "nl", "Dutch", 1},
    {"polish", "pl", "Polish", 0}, {"pl", "pl", "Polish", 1},
    {"vietnamese", "vi", "Vietnamese", 0}, {"vi", "vi", "Vietnamese", 1},
    {"thai", "th", "Thai", 0}, {"th", "th", "Thai", 1},
    {"greek", "el", "Greek", 0}, {"el", "el", "Greek", 1},
    {"hebrew", "he", "Hebrew", 0}, {"he", "he", "Hebrew", 1}, {"iw", "he", "Hebrew", 1},
    {"swedish", "sv", "Swedish", 0}, {"sv", "sv", "Swedish", 1},
    {"ukrainian", "uk", "Ukrainian", 0}, {"uk", "uk", "Ukrainian", 1},
    {NULL, NULL, NULL, 0}
};

static void trim_quotes_and_ws(char *s) {
    if (!s) return;
    for (int pass = 0; pass < 3; pass++) {
        size_t l = strlen(s);
        while (l > 0 && isspace((unsigned char)s[l - 1])) s[--l] = '\0';
        char *p = s;
        while (*p && isspace((unsigned char)*p)) p++;
        if (p != s) memmove(s, p, strlen(p) + 1);
        l = strlen(s);
        if (l >= 2 && ((s[0] == '"' && s[l - 1] == '"') || (s[0] == '\'' && s[l - 1] == '\''))) {
            s[l - 1] = '\0';
            memmove(s, s + 1, l - 1);
            continue;
        }
        /* Curly UTF-8 quotes: U+2018/U+2019 (E2 80 98/99) and U+201C/U+201D (E2 80 9C/9D) */
        if (l >= 6 && (unsigned char)s[0] == 0xE2u && (unsigned char)s[1] == 0x80u &&
            ((unsigned char)s[2] == 0x98u || (unsigned char)s[2] == 0x9Cu) &&
            (unsigned char)s[l - 3] == 0xE2u && (unsigned char)s[l - 2] == 0x80u &&
            ((unsigned char)s[l - 1] == 0x99u || (unsigned char)s[l - 1] == 0x9Du)) {
            s[l - 3] = '\0';
            memmove(s, s + 3, l - 5);
            continue;
        }
        break;
    }
}

int tool_resolve_lang_code(const char *name_or_code, int allow_short_code, char out_code[12], char out_label[24]) {
    if (out_code) out_code[0] = '\0';
    if (out_label) out_label[0] = '\0';
    if (!name_or_code || !name_or_code[0]) return 0;

    char buf[48];
    snprintf(buf, sizeof(buf), "%s", name_or_code);
    size_t l = strlen(buf);
    while (l > 0 && (isspace((unsigned char)buf[l - 1]) || buf[l - 1] == '?' ||
                     buf[l - 1] == '!' || buf[l - 1] == '.' || buf[l - 1] == ',')) {
        buf[--l] = '\0';
    }
    char *p = buf;
    while (*p && isspace((unsigned char)*p)) p++;
    if (!*p) return 0;

    for (int i = 0; kLangTable[i].alias; i++) {
        if (kLangTable[i].is_short && !allow_short_code) continue;
        if (strcasecmp(p, kLangTable[i].alias) == 0) {
            if (out_code) snprintf(out_code, 12, "%s", kLangTable[i].code);
            if (out_label) snprintf(out_label, 24, "%s", kLangTable[i].label);
            return 1;
        }
    }
    return 0;
}

static const char *ci_rfind_str(const char *hay, const char *needle) {
    size_t nl = strlen(needle);
    size_t hl = strlen(hay);
    if (nl == 0 || nl > hl) return NULL;
    for (size_t i = hl - nl + 1; i-- > 0; ) {
        if (strncasecmp(hay + i, needle, nl) == 0) return hay + i;
    }
    return NULL;
}

static int has_non_translate_intent(const char *text) {
    static const char *kDeny[] = {
        "weather", "temperature", "forecast", "humidity", "rain",
        "capital", "population", "ceo", "founder", "president",
        "price", "spot", "score", "scores", "news", "distance",
        "exchange rate", "current time", "local time", "time is it",
        "timezone", "time zone", NULL
    };
    for (int i = 0; kDeny[i]; i++) {
        if (ci_find_word(text, kDeny[i], 0) != NULL || ci_strstr(text, kDeny[i]) != NULL) {
            if (strchr(kDeny[i], ' ') != NULL) {
                if (ci_strstr(text, kDeny[i]) != NULL) return 1;
            } else if (ci_find_word(text, kDeny[i], 0) != NULL) {
                return 1;
            }
        }
    }
    return 0;
}

int tool_try_parse_translate_prompt(
    const char *prompt,
    char *out_text,
    size_t text_cap,
    char *out_src,
    size_t src_cap,
    char *out_tgt,
    size_t tgt_cap
) {
    if (out_text && text_cap > 0) out_text[0] = '\0';
    if (out_src && src_cap > 0) out_src[0] = '\0';
    if (out_tgt && tgt_cap > 0) out_tgt[0] = '\0';
    if (!prompt || !prompt[0]) return 0;

    char clean[220];
    if (tool_sanitize_search_query(prompt, clean, sizeof(clean)) != 0) return 0;
    size_t clen = strlen(clean);
    while (clen > 0 && (clean[clen - 1] == '?' || clean[clen - 1] == '!' ||
                        clean[clen - 1] == '.' || clean[clen - 1] == ' ')) {
        clean[--clen] = '\0';
    }
    if (clen < 8) return 0;

    const char *body = NULL;
    int mode = 0; /* 1 = explicit translate, 2 = how do you say / word for, 3 = what is ... in LANG / say ... in LANG */

    static const char *kTransLeads[] = {
        "can you please translate ", "could you please translate ",
        "can you translate ", "could you translate ", "please translate ",
        "translate ", NULL
    };
    static const char *kSayLeads[] = {
        "can you tell me how to say ", "can you tell me how do you say ",
        "how do you say ", "how would you say ", "how can i say ",
        "how can you say ", "how to say ", "what is the word for ",
        "what's the word for ", "how do i say ", NULL
    };
    static const char *kWhatLeads[] = {
        "what is ", "what's ", "say ", NULL
    };

    for (int i = 0; kTransLeads[i]; i++) {
        size_t pl = strlen(kTransLeads[i]);
        if (strncasecmp(clean, kTransLeads[i], pl) == 0 && clean[pl] != '\0') {
            body = clean + pl;
            mode = 1;
            break;
        }
    }
    if (!mode) {
        for (int i = 0; kSayLeads[i]; i++) {
            size_t pl = strlen(kSayLeads[i]);
            if (strncasecmp(clean, kSayLeads[i], pl) == 0 && clean[pl] != '\0') {
                body = clean + pl;
                mode = 2;
                break;
            }
        }
    }
    if (!mode) {
        for (int i = 0; kWhatLeads[i]; i++) {
            size_t pl = strlen(kWhatLeads[i]);
            if (strncasecmp(clean, kWhatLeads[i], pl) == 0 && clean[pl] != '\0') {
                body = clean + pl;
                mode = 3;
                break;
            }
        }
    }
    if (!mode || !body || !body[0]) return 0;

    while (*body == ' ') body++;
    const char *sep = NULL;
    size_t slen = 0;
    int allow_short = (mode == 1) ? 1 : 0;

    if (mode == 1) {
        const char *s_into = ci_rfind_str(body, " into ");
        const char *s_to   = ci_rfind_str(body, " to ");
        const char *s_in   = ci_rfind_str(body, " in ");
        if (s_into && (!sep || s_into > sep)) { sep = s_into; slen = 6; }
        if (s_to   && (!sep || s_to > sep))   { sep = s_to;   slen = 4; }
        if (s_in   && (!sep || s_in > sep))   { sep = s_in;   slen = 4; allow_short = 0; }
    } else {
        sep = ci_rfind_str(body, " in ");
        slen = 4;
    }
    if (!sep || sep == body) return 0;

    char tgt_raw[48];
    snprintf(tgt_raw, sizeof(tgt_raw), "%s", sep + slen);
    char tgt_code[12], tgt_label[24];
    if (!tool_resolve_lang_code(tgt_raw, allow_short, tgt_code, tgt_label)) return 0;

    char text_buf[200];
    size_t tlen = (size_t)(sep - body);
    if (tlen == 0 || tlen >= sizeof(text_buf)) return 0;
    memcpy(text_buf, body, tlen);
    text_buf[tlen] = '\0';

    char src_code[12] = "";
    if (mode == 1) {
        /* Support "translate <text> from <src> to <tgt>" */
        const char *fsep = ci_rfind_str(text_buf, " from ");
        if (fsep && fsep > text_buf) {
            char cand_src[48], sc[12], sl[24];
            snprintf(cand_src, sizeof(cand_src), "%s", fsep + 6);
            if (tool_resolve_lang_code(cand_src, 1, sc, sl)) {
                snprintf(src_code, sizeof(src_code), "%s", sc);
                text_buf[fsep - text_buf] = '\0';
            }
        }
    }

    int had_quotes = 0;
    size_t bl = strlen(text_buf);
    while (bl > 0 && isspace((unsigned char)text_buf[bl - 1])) text_buf[--bl] = '\0';
    char *tp = text_buf;
    while (*tp && isspace((unsigned char)*tp)) tp++;
    if ((*tp == '"' || *tp == '\'' ||
         ((unsigned char)tp[0] == 0xE2u && (unsigned char)tp[1] == 0x80u &&
          ((unsigned char)tp[2] == 0x98u || (unsigned char)tp[2] == 0x9Cu)))) {
        had_quotes = 1;
    }
    trim_quotes_and_ws(text_buf);
    if (!text_buf[0]) return 0;

    if (mode == 3 && !had_quotes) {
        if (has_non_translate_intent(text_buf)) return 0;
        if (strncasecmp(text_buf, "the weather", 11) == 0 ||
            strncasecmp(text_buf, "the time", 8) == 0 ||
            strncasecmp(text_buf, "the date", 8) == 0) {
            return 0;
        }
    }

    if (!src_code[0]) {
        snprintf(src_code, sizeof(src_code), "%s",
                 (strcasecmp(tgt_code, "en") == 0) ? "autodetect" : "en");
    }
    if (strcasecmp(src_code, tgt_code) == 0) return 0;

    if (out_text && text_cap > 0) snprintf(out_text, text_cap, "%s", text_buf);
    if (out_src && src_cap > 0) snprintf(out_src, src_cap, "%s", src_code);
    if (out_tgt && tgt_cap > 0) snprintf(out_tgt, tgt_cap, "%s", tgt_code);
    return 1;
}

static int is_bad_mymemory_text(const char *s) {
    if (!s || !s[0]) return 1;
    static const char *kBad[] = {
        "MYMEMORY WARNING",
        "INVALID LANGUAGE PAIR",
        "INVALID TARGET LANGUAGE",
        "INVALID SOURCE LANGUAGE",
        "PLEASE SELECT TWO DISTINCT LANGUAGES",
        "PLEASE, SPECIFY TWO DIFFERENT LANGUAGES",
        "SPECIFY TWO DIFFERENT LANGUAGES",
        "QUERY LENGTH LIMIT EXCEEDED",
        "NO QUERY SPECIFIED",
        NULL
    };
    for (int i = 0; kBad[i]; i++) {
        if (ci_strstr(s, kBad[i]) != NULL) return 1;
    }
    return 0;
}

static void trim_inplace_utf8(char *s) {
    size_t l = strlen(s);
    while (l > 0 && isspace((unsigned char)s[l - 1])) s[--l] = '\0';
    char *p = s;
    while (*p && isspace((unsigned char)*p)) p++;
    if (p != s) memmove(s, p, strlen(p) + 1);
}

int tool_parse_mymemory(
    const char *json,
    const char *orig_text,
    const char *target_label,
    char *out_title,
    size_t title_cap,
    char *out_translation,
    size_t trans_cap,
    char *out_snippet,
    size_t snip_cap
) {
    if (out_title && title_cap > 0) out_title[0] = '\0';
    if (out_translation && trans_cap > 0) out_translation[0] = '\0';
    if (out_snippet && snip_cap > 0) out_snippet[0] = '\0';
    if (!json || !json[0]) return -1;

    const char *end = json + strlen(json);
    double rstatus = 200.0;
    if (json_obj_get_num(json, end, "responseStatus", &rstatus) == 0 && (int)llround(rstatus) != 200) {
        return -1;
    }
    int quota_done = 0;
    if (biscuit_json_get_bool(json, "quotaFinished", &quota_done) == 0 && quota_done) {
        return -1;
    }

    const char *rd = NULL, *rd_end = NULL;
    if (json_obj_find_member(json, end, "responseData", &rd, &rd_end) != 0 || *rd != '{') {
        return -1;
    }
    char translated[512];
    if (json_obj_get_str(rd, rd_end, "translatedText", translated, sizeof(translated)) != 0) {
        return -1;
    }
    trim_inplace_utf8(translated);

    /* Guard against error/quota strings AND poisoned crowdsourced TM entries
     * (e.g. "created-by":"demo" returning "Please, specify two different languages"). */
    if (is_bad_mymemory_text(translated)) {
        translated[0] = '\0';
        const char *matches = NULL, *matches_end = NULL;
        if (json_obj_find_member(json, end, "matches", &matches, &matches_end) == 0 && *matches == '[') {
            const char *p = matches + 1;
            double best_score = 0.0;
            while (p < matches_end) {
                while (p < matches_end && *p != '{' && *p != ']') p++;
                if (p >= matches_end || *p == ']') break;
                const char *obj_s = p;
                const char *obj_e = NULL;
                int depth = 0, in_str = 0, esc = 0;
                for (; p < matches_end; p++) {
                    char ch = *p;
                    if (in_str) {
                        if (esc) esc = 0;
                        else if (ch == '\\') esc = 1;
                        else if (ch == '"') in_str = 0;
                    } else {
                        if (ch == '"') in_str = 1;
                        else if (ch == '{') depth++;
                        else if (ch == '}') {
                            depth--;
                            if (depth == 0) { obj_e = p + 1; p++; break; }
                        }
                    }
                }
                if (!obj_e) break;
                char cand[512], created_by[64];
                double mscore = 0.0;
                if (json_obj_get_str(obj_s, obj_e, "translation", cand, sizeof(cand)) != 0) continue;
                trim_inplace_utf8(cand);
                if (is_bad_mymemory_text(cand)) continue;
                created_by[0] = '\0';
                json_obj_get_str(obj_s, obj_e, "created-by", created_by, sizeof(created_by));
                if (strcasecmp(created_by, "demo") == 0) continue;
                json_obj_get_num(obj_s, obj_e, "match", &mscore);
                if (mscore >= 0.7 && mscore > best_score) {
                    best_score = mscore;
                    snprintf(translated, sizeof(translated), "%s", cand);
                }
            }
        }
        if (!translated[0]) return -1;
    }

    const char *lbl = (target_label && target_label[0]) ? target_label : "Target";
    if (out_translation && trans_cap > 0) snprintf(out_translation, trans_cap, "%s", translated);
    if (out_title && title_cap > 0) snprintf(out_title, title_cap, "Translation (%s)", lbl);
    if (out_snippet && snip_cap > 0) {
        if (orig_text && orig_text[0]) {
            snprintf(out_snippet, snip_cap, "%s translation of \"%s\": %s", lbl, orig_text, translated);
        } else {
            snprintf(out_snippet, snip_cap, "%s translation: %s", lbl, translated);
        }
    }
    return 0;
}

int tool_translate(
    const char *text,
    const char *src_lang,
    const char *tgt_lang,
    int timeout_ms,
    char *out_source,
    size_t src_cap,
    char *out_title,
    size_t title_cap,
    char *out_translation,
    size_t trans_cap,
    char *out_snippet,
    size_t snip_cap,
    char *err_buf,
    size_t err_cap
) {
    if (out_source && src_cap > 0) out_source[0] = '\0';
    if (out_title && title_cap > 0) out_title[0] = '\0';
    if (out_translation && trans_cap > 0) out_translation[0] = '\0';
    if (out_snippet && snip_cap > 0) out_snippet[0] = '\0';

    char tclean[200];
    if (tool_sanitize_search_query(text, tclean, sizeof(tclean)) != 0) {
        if (err_buf && err_cap) snprintf(err_buf, err_cap, "empty text");
        return -1;
    }
    trim_quotes_and_ws(tclean);
    if (!tclean[0]) {
        if (err_buf && err_cap) snprintf(err_buf, err_cap, "empty text");
        return -1;
    }

    char tgt_code[12], tgt_label[24];
    if (!tool_resolve_lang_code(tgt_lang, 1, tgt_code, tgt_label)) {
        if (err_buf && err_cap) snprintf(err_buf, err_cap, "unsupported target language");
        return -1;
    }

    char src_code[12], src_label[24];
    if (!src_lang || !src_lang[0] || strcasecmp(src_lang, "auto") == 0 || strcasecmp(src_lang, "autodetect") == 0) {
        snprintf(src_code, sizeof(src_code), "%s",
                 (src_lang && (strcasecmp(src_lang, "auto") == 0 || strcasecmp(src_lang, "autodetect") == 0))
                     ? "autodetect"
                     : ((strcasecmp(tgt_code, "en") == 0) ? "autodetect" : "en"));
    } else if (!tool_resolve_lang_code(src_lang, 1, src_code, src_label)) {
        if (err_buf && err_cap) snprintf(err_buf, err_cap, "unsupported source language");
        return -1;
    }
    if (strcasecmp(src_code, tgt_code) == 0) {
        if (err_buf && err_cap) snprintf(err_buf, err_cap, "source and target languages match");
        return -1;
    }

    if (timeout_ms <= 0 || timeout_ms > 3000) timeout_ms = 2500;
    const size_t resp_cap = 16384;
    char *resp = (char *)malloc(resp_cap);
    if (!resp) {
        if (err_buf && err_cap) snprintf(err_buf, err_cap, "out of memory");
        return -1;
    }

    char qenc[512], url[768];
    tool_url_encode(tclean, qenc, sizeof(qenc));
    snprintf(url, sizeof(url),
             "https://api.mymemory.translated.net/get?q=%s&langpair=%s%%7C%s",
             qenc, src_code, tgt_code);
    int status = 0;
    int rc = https_get_curl(url, timeout_ms, &status, resp, resp_cap);
    int ret = -1;
    if (rc == -2) {
        if (err_buf && err_cap) snprintf(err_buf, err_cap, "https client unavailable");
    } else if (rc == 0 && status == 200 &&
               tool_parse_mymemory(resp, tclean, tgt_label, out_title, title_cap,
                                   out_translation, trans_cap, out_snippet, snip_cap) == 0) {
        if (out_source && src_cap > 0) snprintf(out_source, src_cap, "mymemory");
        ret = 0;
    } else {
        if (err_buf && err_cap) snprintf(err_buf, err_cap, "translation unavailable");
    }
    free(resp);
    return ret;
}

int tool_try_fast_path(
    const char *prompt,
    char *out_tool_name,
    size_t name_cap,
    char *out_query,
    size_t q_cap,
    char *out_source,
    size_t src_cap,
    char *out_title,
    size_t title_cap,
    char *out_snippet,
    size_t snip_cap
) {
    if (out_tool_name && name_cap > 0) out_tool_name[0] = '\0';
    if (out_query && q_cap > 0) out_query[0] = '\0';
    if (out_source && src_cap > 0) out_source[0] = '\0';
    if (out_title && title_cap > 0) out_title[0] = '\0';
    if (out_snippet && snip_cap > 0) out_snippet[0] = '\0';

    char qclean[220];
    if (tool_sanitize_search_query(prompt, qclean, sizeof(qclean)) != 0) return 0;

    /* 1. Deterministic unit conversion (0 ms, no network). */
    if (tool_try_unit_convert(qclean, out_title, title_cap, out_snippet, snip_cap)) {
        if (out_tool_name && name_cap > 0) snprintf(out_tool_name, name_cap, "web_search");
        if (out_query && q_cap > 0) snprintf(out_query, q_cap, "%s", qclean);
        if (out_source && src_cap > 0) snprintf(out_source, src_cap, "unit-convert");
        return 1;
    }

    /* 2. Explicit translation prompt -> MyMemory zero-key live translation. */
    char tx_text[200], tx_src[12], tx_tgt[12];
    if (tool_try_parse_translate_prompt(qclean, tx_text, sizeof(tx_text),
                                        tx_src, sizeof(tx_src), tx_tgt, sizeof(tx_tgt))) {
        char trans_only[512], err[96];
        if (tool_translate(tx_text, tx_src, tx_tgt, 2500, out_source, src_cap,
                           out_title, title_cap, trans_only, sizeof(trans_only),
                           out_snippet, snip_cap, err, sizeof(err)) == 0) {
            if (out_tool_name && name_cap > 0) snprintf(out_tool_name, name_cap, "translate");
            if (out_query && q_cap > 0) snprintf(out_query, q_cap, "%s", qclean);
            return 1;
        }
        return 0;
    }

    /* 3. Live crypto spot price -> Coinbase. */
    char crypto_sym[8], crypto_name[24];
    double fx_amt = 1.0;
    char fx_base[4], fx_target[4];
    int is_crypto = tool_match_crypto_query(qclean, crypto_sym, crypto_name);
    int is_fx = !is_crypto && tool_parse_fx_query(qclean, &fx_amt, fx_base, fx_target);
    if (!is_crypto && !is_fx) return 0;

    const size_t resp_cap = 16384;
    char *resp = (char *)malloc(resp_cap);
    if (!resp) return 0;

    char url[384], today[16];
    int status = 0, ok = 0;
    if (is_crypto) {
        tool_format_today_utc(today);
        snprintf(url, sizeof(url), "https://api.coinbase.com/v2/prices/%s-USD/spot", crypto_sym);
        if (https_get_curl(url, 2000, &status, resp, resp_cap) == 0 && status == 200 &&
            tool_parse_coinbase_spot(resp, crypto_sym, crypto_name, today,
                                     out_title, title_cap, out_snippet, snip_cap) == 0) {
            if (out_tool_name && name_cap > 0) snprintf(out_tool_name, name_cap, "web_search");
            if (out_query && q_cap > 0) snprintf(out_query, q_cap, "%s", qclean);
            if (out_source && src_cap > 0) snprintf(out_source, src_cap, "coinbase");
            ok = 1;
        }
    } else if (is_fx) {
        snprintf(url, sizeof(url), "https://open.er-api.com/v6/latest/%s", fx_base);
        if (https_get_curl(url, 2000, &status, resp, resp_cap) == 0 && status == 200 &&
            tool_parse_erapi_rate(resp, fx_base, fx_target, fx_amt,
                                  out_title, title_cap, out_snippet, snip_cap) == 0) {
            if (out_tool_name && name_cap > 0) snprintf(out_tool_name, name_cap, "web_search");
            if (out_query && q_cap > 0) snprintf(out_query, q_cap, "%s", qclean);
            if (out_source && src_cap > 0) snprintf(out_source, src_cap, "exchange-rate");
            ok = 1;
        }
    }
    free(resp);
    return ok;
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

    char today[16];
    tool_format_today_utc(today);
    int today_y = 0, today_m = 0, today_d = 0;
    tool_parse_iso_date(today, &today_y, &today_m, &today_d);

    /* 1. Future-year guard: reject winner/result/outcome queries for years strictly after today_y. */
    int future_yr = tool_detect_future_year_query(qclean, today_y);
    if (future_yr > 0) {
        if (err_buf && err_cap) {
            snprintf(err_buf, err_cap, "future event (%d has not occurred yet as of %s)", future_yr, today);
        }
        return -1;
    }

    if (timeout_ms <= 0 || timeout_ms > 3000) timeout_ms = 3000;
    int64_t deadline = tools_now_ms() + timeout_ms;

    /* Heap-allocate reusable 32 KiB HTTP buffer to stay well inside musl's 128 KiB thread stack. */
    const size_t resp_cap = 32768;
    char *resp = (char *)malloc(resp_cap);
    if (!resp) {
        if (err_buf && err_cap) snprintf(err_buf, err_cap, "out of memory");
        return -1;
    }
    int ret = -1;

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
        char qenc[384], ppath[448];
        tool_url_encode(qclean, qenc, sizeof(qenc));
        snprintf(ppath, sizeof(ppath), "/search?q=%s", qenc);
        int status = 0;
        if (biscuit_http_request(phost, pport, "GET", ppath, NULL, NULL, timeout_ms, &status, resp, resp_cap) == 0 &&
            status == 200) {
            char raw_src[32], raw_title[160], raw_snip[2048];
            raw_src[0] = raw_title[0] = raw_snip[0] = '\0';
            biscuit_json_get_str(resp, "source", raw_src, sizeof(raw_src));
            biscuit_json_get_str(resp, "title", raw_title, sizeof(raw_title));
            if (biscuit_json_get_str(resp, "snippet", raw_snip, sizeof(raw_snip)) == 0 && raw_snip[0]) {
                if (out_source && src_cap) snprintf(out_source, src_cap, "%s", raw_src[0] ? raw_src : "proxy");
                if (out_title && title_cap) tool_clean_and_truncate_snippet(raw_title, out_title, title_cap, title_cap - 1);
                if (out_snippet && snip_cap) tool_clean_and_truncate_snippet(raw_snip, out_snippet, snip_cap, WEB_SEARCH_SNIPPET_MAX);
                maybe_prepend_computed_age(qclean, today, out_snippet, snip_cap);
                ret = 0;
                goto done;
            }
            if (tool_parse_wikipedia_summary(resp, out_title, title_cap, out_snippet, snip_cap) == 0) {
                if (out_source && src_cap) snprintf(out_source, src_cap, "wikipedia");
                maybe_prepend_computed_age(qclean, today, out_snippet, snip_cap);
                ret = 0;
                goto done;
            }
            if (tool_parse_ddg_instant_answer(resp, out_title, title_cap, out_snippet, snip_cap) == 0) {
                if (out_source && src_cap) snprintf(out_source, src_cap, "duckduckgo");
                maybe_prepend_computed_age(qclean, today, out_snippet, snip_cap);
                ret = 0;
                goto done;
            }
        }
        if (err_buf && err_cap) snprintf(err_buf, err_cap, "no summary found");
        goto done;
    }

    /* 2. Local deterministic unit converter (0 ms, no network). */
    if (tool_try_unit_convert(qclean, out_title, title_cap, out_snippet, snip_cap)) {
        if (out_source && src_cap) snprintf(out_source, src_cap, "unit-convert");
        ret = 0;
        goto done;
    }

    /* 2b. Zero-key live translation (MyMemory) so both Qwen3 (6 tools) and Qwen3.5 (7 tools) can translate. */
    {
        char tx_text[200], tx_src[12], tx_tgt[12], trans_only[512], tx_err[96];
        if (tool_try_parse_translate_prompt(qclean, tx_text, sizeof(tx_text),
                                            tx_src, sizeof(tx_src), tx_tgt, sizeof(tx_tgt))) {
            int64_t trem = deadline - tools_now_ms();
            if (trem >= 350 &&
                tool_translate(tx_text, tx_src, tx_tgt, (int)(trem < 2500 ? trem : 2500),
                               out_source, src_cap, out_title, title_cap,
                               trans_only, sizeof(trans_only), out_snippet, snip_cap,
                               tx_err, sizeof(tx_err)) == 0) {
                ret = 0;
                goto done;
            }
            if (err_buf && err_cap) snprintf(err_buf, err_cap, "%s", tx_err[0] ? tx_err : "translation unavailable");
            goto done;
        }
    }

    char url[640];
    int status = 0;
    int rc = 0;

    /* 3. Live crypto spot price — Coinbase. */
    char crypto_sym[8], crypto_name[24];
    if (tool_match_crypto_query(qclean, crypto_sym, crypto_name)) {
        int64_t crem = deadline - tools_now_ms();
        if (crem >= 300) {
            snprintf(url, sizeof(url), "https://api.coinbase.com/v2/prices/%s-USD/spot", crypto_sym);
            rc = https_get_curl(url, (int)(crem < 1800 ? crem : 1800), &status, resp, resp_cap);
            if (rc == -2) {
                if (err_buf && err_cap) snprintf(err_buf, err_cap, "https client unavailable");
                goto done;
            }
            if (rc == 0 && status == 200 &&
                tool_parse_coinbase_spot(resp, crypto_sym, crypto_name, today,
                                         out_title, title_cap, out_snippet, snip_cap) == 0) {
                if (out_source && src_cap) snprintf(out_source, src_cap, "coinbase");
                ret = 0;
                goto done;
            }
        }
        if (err_buf && err_cap) snprintf(err_buf, err_cap, "live crypto price unavailable");
        goto done;
    }

    /* 4. Live currency / FX conversion — Open ER-API. */
    double fx_amt = 1.0;
    char fx_base[4], fx_target[4];
    if (tool_parse_fx_query(qclean, &fx_amt, fx_base, fx_target)) {
        int64_t frem = deadline - tools_now_ms();
        if (frem >= 300) {
            snprintf(url, sizeof(url), "https://open.er-api.com/v6/latest/%s", fx_base);
            rc = https_get_curl(url, (int)(frem < 1800 ? frem : 1800), &status, resp, resp_cap);
            if (rc == -2) {
                if (err_buf && err_cap) snprintf(err_buf, err_cap, "https client unavailable");
                goto done;
            }
            if (rc == 0 && status == 200 &&
                tool_parse_erapi_rate(resp, fx_base, fx_target, fx_amt,
                                      out_title, title_cap, out_snippet, snip_cap) == 0) {
                if (out_source && src_cap) snprintf(out_source, src_cap, "exchange-rate");
                ret = 0;
                goto done;
            }
        }
        if (err_buf && err_cap) snprintf(err_buf, err_cap, "live exchange rate unavailable");
        goto done;
    }

    /* 5. Live sports scores — ESPN public scoreboard. */
    char sp_sport[24], sp_league[16], sp_team[32];
    if (tool_match_sports_query(qclean, sp_sport, sp_league, sp_team)) {
        int64_t srem = deadline - tools_now_ms();
        if (srem >= 350) {
            int erc = try_espn_scoreboard(sp_sport, sp_league, sp_team,
                                          (int)(srem < 2200 ? srem : 2200),
                                          out_source, src_cap, out_title, title_cap,
                                          out_snippet, snip_cap);
            if (erc == 0) { ret = 0; goto done; }
            if (erc == -2) {
                if (err_buf && err_cap) snprintf(err_buf, err_cap, "https client unavailable");
                goto done;
            }
        }
        if (err_buf && err_cap) snprintf(err_buf, err_cap, "no matching live score found");
        goto done;
    }

    /* 6. Live tech news — Hacker News Algolia front page. */
    if (tool_is_hn_query(qclean)) {
        int64_t hrem = deadline - tools_now_ms();
        if (hrem >= 300) {
            rc = https_get_curl("https://hn.algolia.com/api/v1/search?tags=front_page&hitsPerPage=4",
                                (int)(hrem < 1800 ? hrem : 1800), &status, resp, resp_cap);
            if (rc == -2) {
                if (err_buf && err_cap) snprintf(err_buf, err_cap, "https client unavailable");
                goto done;
            }
            if (rc == 0 && status == 200 &&
                tool_parse_hn_frontpage(resp, out_title, title_cap, out_snippet, snip_cap) == 0) {
                if (out_source && src_cap) snprintf(out_source, src_cap, "hackernews");
                ret = 0;
                goto done;
            }
        }
        if (err_buf && err_cap) snprintf(err_buf, err_cap, "hacker news unavailable");
        goto done;
    }

    /* 7. Word definitions & slang — Free Dictionary with Urban Dictionary fallback (slang goes direct). */
    char dict_term[64];
    int slang_only = 0;
    if (tool_parse_dict_query(qclean, dict_term, sizeof(dict_term), &slang_only)) {
        char denc[160];
        tool_url_encode(dict_term, denc, sizeof(denc));
        if (!slang_only) {
            int64_t drem = deadline - tools_now_ms();
            if (drem >= 300) {
                snprintf(url, sizeof(url), "https://api.dictionaryapi.dev/api/v2/entries/en/%s", denc);
                rc = https_get_curl(url, (int)(drem < 1200 ? drem : 1200), &status, resp, resp_cap);
                if (rc == -2) {
                    if (err_buf && err_cap) snprintf(err_buf, err_cap, "https client unavailable");
                    goto done;
                }
                if (rc == 0 && status == 200 &&
                    tool_parse_free_dictionary(resp, out_title, title_cap, out_snippet, snip_cap) == 0) {
                    if (out_source && src_cap) snprintf(out_source, src_cap, "dictionary");
                    ret = 0;
                    goto done;
                }
            }
        }
        int64_t urem = deadline - tools_now_ms();
        if (urem >= 300) {
            snprintf(url, sizeof(url), "https://api.urbandictionary.com/v0/define?term=%s", denc);
            rc = https_get_curl(url, (int)(urem < 1200 ? urem : 1200), &status, resp, resp_cap);
            if (rc == -2) {
                if (err_buf && err_cap) snprintf(err_buf, err_cap, "https client unavailable");
                goto done;
            }
            if (rc == 0 && status == 200 &&
                tool_parse_urban_dictionary(resp, out_title, title_cap, out_snippet, snip_cap) == 0) {
                if (out_source && src_cap) snprintf(out_source, src_cap, "urbandictionary");
                ret = 0;
                goto done;
            }
        }
    }

    /* 8. City-to-city Haversine distance via Open-Meteo geocoding (HTTP/80, fast). */
    int drc = try_distance_haversine(qclean, deadline, resp, resp_cap,
                                     out_source, src_cap, out_title, title_cap, out_snippet, snip_cap);
    if (drc == 1) { ret = 0; goto done; }
    if (drc == -1) {
        if (err_buf && err_cap) snprintf(err_buf, err_cap, "could not geocode locations for distance");
        goto done;
    }

    /* 9. Structured Wikidata lookup first for CEO, Founder, Population, and Capital. */
    wd_query_kind_t wd_kind = classify_wikidata_query(qclean);
    if (wd_kind == WD_KIND_CEO || wd_kind == WD_KIND_FOUNDER ||
        wd_kind == WD_KIND_POPULATION || wd_kind == WD_KIND_CAPITAL) {
        int wrc = try_wikidata_lookup(qclean, wd_kind, today, deadline, resp, resp_cap,
                                      out_source, src_cap, out_title, title_cap, out_snippet, snip_cap);
        if (wrc == 1) { ret = 0; goto done; }
        if (wrc == -2) {
            if (err_buf && err_cap) snprintf(err_buf, err_cap, "https client unavailable");
            goto done;
        }
    }

    char entity[160];
    char slug[384];
    int corp_intent = has_corporate_intent(qclean);
    int qyears[4];
    int nyears = extract_query_years(qclean, qyears);

    /* 10. Grokipedia full-text-search — primary general encyclopedia (Wikipedia fallback on miss/fail). */
    {
        int64_t grem = deadline - tools_now_ms();
        if (grem >= 400) {
            char gquery[192], genc[384];
            if (tool_extract_search_query(qclean, gquery, sizeof(gquery)) != 0) {
                snprintf(gquery, sizeof(gquery), "%s", qclean);
            }
            tool_url_encode(gquery, genc, sizeof(genc));
            snprintf(url, sizeof(url), "https://grokipedia.com/api/full-text-search?query=%s&limit=3", genc);
            status = 0;
            rc = https_get_curl(url, (int)(grem < 1100 ? grem : 1100), &status, resp, resp_cap);
            if (rc == -2) {
                if (err_buf && err_cap) snprintf(err_buf, err_cap, "https client unavailable");
                goto done;
            }
            if (rc == 0 && status == 200 &&
                tool_parse_grokipedia_search(resp, gquery, out_title, title_cap, out_snippet, snip_cap) == 0) {
                int reject_g = (corp_intent && looks_non_company_extract(out_snippet));
                if (!reject_g && wd_kind == WD_KIND_DOB) {
                    maybe_prepend_computed_age(qclean, today, out_snippet, snip_cap);
                    if (!out_snippet || strncmp(out_snippet, "Age: ", 5) != 0) reject_g = 1;
                }
                if (!reject_g) {
                    if (out_source && src_cap) snprintf(out_source, src_cap, "grokipedia");
                    ret = 0;
                    goto done;
                }
            }
        }
    }

    /* 11. Direct Wikipedia exintro fallback (fast 1-call path for people/ages & entities, with company disambiguation). */
    if (tool_extract_entity_candidate(qclean, entity, sizeof(entity)) == 0) {
        int64_t rem = deadline - tools_now_ms();
        if (rem >= 350) {
            int step_ms = (int)(rem < 1500 ? rem : 1500);
            tool_wiki_slug_encode(entity, slug, sizeof(slug));
            snprintf(
                url, sizeof(url),
                "https://en.wikipedia.org/w/api.php?action=query&prop=extracts&exintro=1&explaintext=1&exsentences=3&redirects=1&format=json&formatversion=2&titles=%s",
                slug
            );
            rc = https_get_curl(url, step_ms, &status, resp, resp_cap);
            if (rc == -2) {
                if (err_buf && err_cap) snprintf(err_buf, err_cap, "https client unavailable");
                goto done;
            }
            if (rc == 0 && status == 200 &&
                tool_parse_wikipedia_extract(resp, out_title, title_cap, out_snippet, snip_cap) == 0) {
                int reject_extract = 0;
                for (int i = 0; i < nyears; i++) {
                    if (!contains_year_token(out_title, qyears[i]) &&
                        !contains_year_token(out_snippet, qyears[i])) {
                        reject_extract = 1;
                        break;
                    }
                }
                if (!reject_extract && corp_intent && looks_non_company_extract(out_snippet)) {
                    reject_extract = 1;
                    /* Retry "<Entity> Inc." once when corporate intent hits a fruit/river/prefix article. */
                    int64_t crem = deadline - tools_now_ms();
                    if (crem >= 350 && ci_find_word(entity, "inc", 0) == NULL) {
                        char inc_ent[192];
                        snprintf(inc_ent, sizeof(inc_ent), "%s Inc.", entity);
                        tool_wiki_slug_encode(inc_ent, slug, sizeof(slug));
                        snprintf(
                            url, sizeof(url),
                            "https://en.wikipedia.org/w/api.php?action=query&prop=extracts&exintro=1&explaintext=1&exsentences=3&redirects=1&format=json&formatversion=2&titles=%s",
                            slug
                        );
                        int cstatus = 0;
                        if (https_get_curl(url, (int)(crem < 1200 ? crem : 1200), &cstatus, resp, resp_cap) == 0 &&
                            cstatus == 200 &&
                            tool_parse_wikipedia_extract(resp, out_title, title_cap, out_snippet, snip_cap) == 0 &&
                            !looks_non_company_extract(out_snippet)) {
                            reject_extract = 0;
                        }
                    }
                }
                if (!reject_extract) {
                    if (wd_kind == WD_KIND_DOB) {
                        maybe_prepend_computed_age(qclean, today, out_snippet, snip_cap);
                        /* If Wikipedia extract lacked a parseable DOB, try Wikidata P569 if budget permits. */
                        if (out_snippet && strncmp(out_snippet, "Age: ", 5) != 0) {
                            char wsrc[32], wtitle[160], wsnip[768];
                            if (try_wikidata_lookup(qclean, WD_KIND_DOB, today, deadline, resp, resp_cap,
                                                    wsrc, sizeof(wsrc), wtitle, sizeof(wtitle),
                                                    wsnip, sizeof(wsnip)) == 1) {
                                if (out_source && src_cap) snprintf(out_source, src_cap, "%s", wsrc);
                                if (out_title && title_cap) snprintf(out_title, title_cap, "%s", wtitle);
                                if (out_snippet && snip_cap) snprintf(out_snippet, snip_cap, "%s", wsnip);
                                ret = 0;
                                goto done;
                            }
                        }
                    }
                    if (out_source && src_cap) snprintf(out_source, src_cap, "wikipedia");
                    ret = 0;
                    goto done;
                }
            }
        }
    }

    /* 5. If this is an age/DOB query and Wikipedia direct lookup missed, try Wikidata P569 before search. */
    if (wd_kind == WD_KIND_DOB) {
        int wrc = try_wikidata_lookup(qclean, WD_KIND_DOB, today, deadline, resp, resp_cap,
                                      out_source, src_cap, out_title, title_cap, out_snippet, snip_cap);
        if (wrc == 1) { ret = 0; goto done; }
        if (wrc == -2) {
            if (err_buf && err_cap) snprintf(err_buf, err_cap, "https client unavailable");
            goto done;
        }
    }

    /* 6. Wikipedia MediaWiki list=search fallback with exact year + strict keyword coverage floor. */
    int64_t rem = deadline - tools_now_ms();
    if (rem >= 400) {
        int step_ms = (int)(rem < 1500 ? rem : 1500);
        char qsearch[192];
        if (corp_intent && tool_extract_entity_candidate(qclean, entity, sizeof(entity)) == 0 &&
            ci_find_word(entity, "company", 0) == NULL && ci_find_word(entity, "inc", 0) == NULL) {
            snprintf(qsearch, sizeof(qsearch), "%s company", entity);
        } else if (tool_extract_search_query(qclean, qsearch, sizeof(qsearch)) != 0) {
            snprintf(qsearch, sizeof(qsearch), "%s", qclean);
        }
        char qenc[384];
        tool_url_encode(qsearch, qenc, sizeof(qenc));
        snprintf(url, sizeof(url), "https://en.wikipedia.org/w/api.php?action=query&list=search&srsearch=%s&srlimit=5&srprop=snippet&format=json", qenc);
        status = 0;
        rc = https_get_curl(url, step_ms, &status, resp, resp_cap);
        if (rc == -2) {
            if (err_buf && err_cap) snprintf(err_buf, err_cap, "https client unavailable");
            goto done;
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
                if (https_get_curl(url, hms, &hstatus, resp, resp_cap) == 0 &&
                    hstatus == 200 &&
                    tool_parse_wikipedia_extract(resp, htitle, sizeof(htitle), hsnip, sizeof(hsnip)) == 0 &&
                    !tool_should_keep_search_snippet(qsearch, out_snippet, hsnip)) {
                    if (title_cap > 0) snprintf(out_title, title_cap, "%s", htitle);
                    if (out_snippet && snip_cap > 0) snprintf(out_snippet, snip_cap, "%s", hsnip);
                }
            }
            maybe_prepend_computed_age(qclean, today, out_snippet, snip_cap);
            if (out_source && src_cap) snprintf(out_source, src_cap, "wikipedia");
            ret = 0;
            goto done;
        }
    }

    rem = deadline - tools_now_ms();
    if (rem >= 400) {
        char qenc[384];
        tool_url_encode(qclean, qenc, sizeof(qenc));
        snprintf(url, sizeof(url), "https://api.duckduckgo.com/?q=%s&format=json&no_html=1&skip_disambig=1", qenc);
        status = 0;
        rc = https_get_curl(url, (int)rem, &status, resp, resp_cap);
        if (rc == 0 && status == 200 &&
            tool_parse_ddg_instant_answer(resp, out_title, title_cap, out_snippet, snip_cap) == 0 &&
            ddg_hit_passes_guard(qclean, resp, out_title, out_snippet)) {
            maybe_prepend_computed_age(qclean, today, out_snippet, snip_cap);
            if (out_source && src_cap) snprintf(out_source, src_cap, "duckduckgo");
            ret = 0;
            goto done;
        }
    }

    if (err_buf && err_cap) snprintf(err_buf, err_cap, "no summary found");

done:
    free(resp);
    return ret;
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

static double read_load_1m(void) {
#if defined(__linux__)
    FILE *f = fopen("/proc/loadavg", "r");
    if (!f) return -1.0;
    double l1 = -1.0;
    if (fscanf(f, "%lf", &l1) != 1) l1 = -1.0;
    fclose(f);
    return l1;
#else
    return -1.0;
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
        double load_1m = read_load_1m();

        int status = 0;
        char resp[4096];
        if (biscuit_http_request(bhost, bport, "GET", "/api/pulse", NULL, NULL, 1000, &status, resp, sizeof(resp)) == 0 &&
            status >= 200 && status < 300) {
            double avail_kb = 0.0, total_kb = 0.0;
            if (biscuit_json_get_num(resp, "availableKB", &avail_kb) == 0 && avail_kb > 0) ram_free = avail_kb / 1024.0;
            if (biscuit_json_get_num(resp, "totalKB", &total_kb) == 0 && total_kb > 0) ram_total = total_kb / 1024.0;
            if (cpu_c < 0.0) {
                double tc = -1.0;
                if (biscuit_json_get_num(resp, "celsius", &tc) == 0) cpu_c = tc;
            }
        }
        double cpu_out = (cpu_c > 0.0) ? cpu_c : 0.0;
        int rf = (int)llround(ram_free > 0 ? ram_free : 0);
        int rt = (int)llround(ram_total > 0 ? ram_total : 512);
        char load_fg[32] = "", soc_fg[32] = "";
        char load_js[32] = "", soc_js[32] = "";
        if (load_1m >= 0.0) {
            snprintf(load_fg, sizeof(load_fg), ",load_1m:%.2f", load_1m);
            snprintf(load_js, sizeof(load_js), ",\"load_1m\":%.2f", load_1m);
        }
        if (soc_c > 0.0) {
            snprintf(soc_fg, sizeof(soc_fg), ",soc_temp_c:%.1f", soc_c);
            snprintf(soc_js, sizeof(soc_js), ",\"soc_temp_c\":%.1f", soc_c);
        }
        snprintf(
            out_fg, out_fg_cap,
            TOK_SFR "response:get_device_telemetry{cpu_temp_c:%.1f%s,ok:true,ram_free_mb:%d,ram_total_mb:%d%s,uptime_h:%.1f}" TOK_EFR,
            cpu_out, load_fg, rf, rt, soc_fg, uptime_h
        );
        if (out_json && out_json_cap) {
            snprintf(out_json, out_json_cap,
                     "{\"ok\":true,\"cpu_temp_c\":%.1f%s,\"ram_free_mb\":%d,\"ram_total_mb\":%d,\"uptime_h\":%.1f%s}",
                     cpu_out, soc_js, rf, rt, uptime_h, load_js);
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

    if (strcmp(name, "translate") == 0) {
        const tool_arg_t *atext = find_arg(call, "text");
        const tool_arg_t *atgt  = find_arg(call, "target_lang");
        const tool_arg_t *asrc  = find_arg(call, "source_lang");
        if (!atext || atext->type != TVAL_STR || !atext->str_val[0]) {
            snprintf(out_fg, out_fg_cap, TOK_SFR "response:translate{error:" TOK_ESC "missing text" TOK_ESC ",ok:false}" TOK_EFR);
            if (out_json && out_json_cap) snprintf(out_json, out_json_cap, "{\"ok\":false,\"error\":\"missing text\"}");
            return -1;
        }
        if (!atgt || atgt->type != TVAL_STR || !atgt->str_val[0]) {
            snprintf(out_fg, out_fg_cap, TOK_SFR "response:translate{error:" TOK_ESC "missing target_lang" TOK_ESC ",ok:false}" TOK_EFR);
            if (out_json && out_json_cap) snprintf(out_json, out_json_cap, "{\"ok\":false,\"error\":\"missing target_lang\"}");
            return -1;
        }
        const char *src_arg = (asrc && asrc->type == TVAL_STR) ? asrc->str_val : NULL;
        char source[32], title[128], trans[512], snippet[768], err[128];
        if (tool_translate(atext->str_val, src_arg, atgt->str_val, 3000,
                           source, sizeof(source), title, sizeof(title),
                           trans, sizeof(trans), snippet, sizeof(snippet),
                           err, sizeof(err)) != 0) {
            char esc_err[192];
            biscuit_json_escape(err[0] ? err : "translation unavailable", esc_err, sizeof(esc_err));
            snprintf(out_fg, out_fg_cap, TOK_SFR "response:translate{error:" TOK_ESC "%s" TOK_ESC ",ok:false}" TOK_EFR,
                     err[0] ? err : "translation unavailable");
            if (out_json && out_json_cap) snprintf(out_json, out_json_cap, "{\"ok\":false,\"error\":\"%s\"}", esc_err);
            return -1;
        }
        char tgt_code[12] = "", tgt_label[24] = "";
        tool_resolve_lang_code(atgt->str_val, 1, tgt_code, tgt_label);
        char src_code[12] = "en", src_label[24] = "English";
        if (src_arg && src_arg[0]) {
            if (!tool_resolve_lang_code(src_arg, 1, src_code, src_label)) {
                snprintf(src_code, sizeof(src_code), "%s", "autodetect");
            }
        } else if (strcasecmp(tgt_code, "en") == 0) {
            snprintf(src_code, sizeof(src_code), "autodetect");
        }
        char esc_text[320], esc_trans[640], esc_title[192], esc_snip[960];
        biscuit_json_escape(atext->str_val, esc_text, sizeof(esc_text));
        biscuit_json_escape(trans, esc_trans, sizeof(esc_trans));
        biscuit_json_escape(title, esc_title, sizeof(esc_title));
        biscuit_json_escape(snippet, esc_snip, sizeof(esc_snip));
        snprintf(
            out_fg, out_fg_cap,
            TOK_SFR "response:translate{ok:true,snippet:" TOK_ESC "%s" TOK_ESC
            ",source:" TOK_ESC "%s" TOK_ESC ",source_lang:" TOK_ESC "%s" TOK_ESC
            ",target_lang:" TOK_ESC "%s" TOK_ESC ",translation:" TOK_ESC "%s" TOK_ESC "}" TOK_EFR,
            snippet, source, src_code, tgt_code, trans
        );
        if (out_json && out_json_cap) {
            snprintf(
                out_json, out_json_cap,
                "{\"ok\":true,\"source\":\"%s\",\"source_lang\":\"%s\",\"target_lang\":\"%s\","
                "\"text\":\"%s\",\"translation\":\"%s\",\"title\":\"%s\",\"snippet\":\"%s\"}",
                source, src_code, tgt_code, esc_text, esc_trans, esc_title, esc_snip
            );
        }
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
            char esc_err[192];
            biscuit_json_escape(err[0] ? err : "no summary found", esc_err, sizeof(esc_err));
            snprintf(out_fg, out_fg_cap, TOK_SFR "response:web_search{error:" TOK_ESC "%s" TOK_ESC ",ok:false}" TOK_EFR, err[0] ? err : "no summary found");
            if (out_json && out_json_cap) {
                snprintf(out_json, out_json_cap, "{\"ok\":false,\"today\":\"%s\",\"error\":\"%s\"}", today, esc_err);
            }
            return -1;
        }
        int computed_age = -1;
        if (is_age_query(aq->str_val)) {
            int ty = 0, tm = 0, td = 0, age = 0;
            char dob[48];
            if (tool_parse_iso_date(today, &ty, &tm, &td) == 0 &&
                tool_compute_age_from_text(snippet, ty, tm, td, &age, dob, sizeof(dob)) == 0) {
                computed_age = age;
            }
        }
        char esc_src[48], esc_title[256], esc_snip[960];
        biscuit_json_escape(source, esc_src, sizeof(esc_src));
        biscuit_json_escape(title, esc_title, sizeof(esc_title));
        biscuit_json_escape(snippet, esc_snip, sizeof(esc_snip));
        if (computed_age >= 0) {
            snprintf(
                out_fg, out_fg_cap,
                TOK_SFR "response:web_search{computed_age:%d,ok:true,snippet:" TOK_ESC "%s" TOK_ESC
                ",source:" TOK_ESC "%s" TOK_ESC ",title:" TOK_ESC "%s" TOK_ESC ",today:" TOK_ESC "%s" TOK_ESC "}" TOK_EFR,
                computed_age, snippet, source, title, today
            );
            if (out_json && out_json_cap) {
                snprintf(
                    out_json, out_json_cap,
                    "{\"ok\":true,\"today\":\"%s\",\"source\":\"%s\",\"title\":\"%s\",\"computed_age\":%d,\"snippet\":\"%s\"}",
                    today, esc_src, esc_title, computed_age, esc_snip
                );
            }
        } else {
            snprintf(
                out_fg, out_fg_cap,
                TOK_SFR "response:web_search{ok:true,snippet:" TOK_ESC "%s" TOK_ESC
                ",source:" TOK_ESC "%s" TOK_ESC ",title:" TOK_ESC "%s" TOK_ESC ",today:" TOK_ESC "%s" TOK_ESC "}" TOK_EFR,
                snippet, source, title, today
            );
            if (out_json && out_json_cap) {
                snprintf(
                    out_json, out_json_cap,
                    "{\"ok\":true,\"today\":\"%s\",\"source\":\"%s\",\"title\":\"%s\",\"snippet\":\"%s\"}",
                    today, esc_src, esc_title, esc_snip
                );
            }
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
        if (arch_type != BSCT_ARCH_GEMMA3) {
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
