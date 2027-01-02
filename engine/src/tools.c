#include "tools.h"
#include "flash_index.h"
#include "model.h"

#include <arpa/inet.h>
#include <ctype.h>
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <netdb.h>
#include <poll.h>
#include <pthread.h>
#include <signal.h>
#include <stdarg.h>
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

static const char *ci_strstr(const char *hay, const char *needle);

int tool_try_get_time_prompt(
    const char *prompt,
    char *out_tz,
    size_t tz_cap,
    char *out_title,
    size_t title_cap,
    char *out_snippet,
    size_t snip_cap,
    char *out_direct,
    size_t direct_cap
) {
    if (out_tz && tz_cap > 0) out_tz[0] = '\0';
    if (out_title && title_cap > 0) out_title[0] = '\0';
    if (out_snippet && snip_cap > 0) out_snippet[0] = '\0';
    if (out_direct && direct_cap > 0) out_direct[0] = '\0';
    if (!prompt || !prompt[0]) return 0;

    char clean[192];
    if (tool_sanitize_search_query(prompt, clean, sizeof(clean)) != 0) return 0;
    size_t cl = strlen(clean);
    while (cl > 0 && (clean[cl - 1] == '?' || clean[cl - 1] == '!' || clean[cl - 1] == '.' || clean[cl - 1] == ' ')) {
        clean[--cl] = '\0';
    }
    if (cl < 6 || cl > 120) return 0;

    /* Never hijack weather, timer, ring, travel duration, or trivia queries containing "time". */
    if (tool_has_hardware_ring_intent(clean)) return 0;
    static const char *kReject[] = {
        "weather", "forecast", "timer", "alarm", "flight", "drive", "distance",
        "how long", "all time", "first time", "last time", "any time", "good time",
        "time zone difference", "difference between", "travel time", "wait time",
        "screen time", "prime time", "part time", "full time", "bed time", NULL
    };
    for (int i = 0; kReject[i]; i++) {
        if (ci_strstr(clean, kReject[i]) != NULL) return 0;
    }

    char cand[96];
    cand[0] = '\0';
    static const char *kLead[] = {
        "what is the current local time in ", "what's the current local time in ",
        "what is the current time in ", "what's the current time in ", "whats the current time in ",
        "what is the local time in ", "what's the local time in ", "whats the local time in ",
        "what time is it right now in ", "what time is it in ", "what's the time in ",
        "whats the time in ", "what is the time in ", "tell me the time in ",
        "current local time in ", "current time in ", "local time in ",
        "time right now in ", "time in ", "what time in ",
        "what time is it in ", NULL
    };
    for (int i = 0; kLead[i]; i++) {
        size_t pl = strlen(kLead[i]);
        if (strncasecmp(clean, kLead[i], pl) == 0 && clean[pl] != '\0') {
            snprintf(cand, sizeof(cand), "%s", clean + pl);
            break;
        }
    }
    if (!cand[0]) {
        static const char *kTrail[] = { " current time", " local time", " time now", " time", NULL };
        for (int i = 0; kTrail[i]; i++) {
            size_t kl = strlen(kTrail[i]);
            if (cl > kl && strcasecmp(clean + cl - kl, kTrail[i]) == 0) {
                size_t nl = cl - kl;
                if (nl >= sizeof(cand)) nl = sizeof(cand) - 1;
                memcpy(cand, clean, nl);
                cand[nl] = '\0';
                break;
            }
        }
    }
    if (!cand[0]) return 0;

    static const char *kStripEnd[] = { " right now", " currently", " today", " now", NULL };
    for (int i = 0; kStripEnd[i]; i++) {
        size_t clen = strlen(cand), kl = strlen(kStripEnd[i]);
        if (clen > kl && strcasecmp(cand + clen - kl, kStripEnd[i]) == 0) {
            cand[clen - kl] = '\0';
        }
    }
    char *s = cand;
    while (*s == ' ' || *s == '\t') s++;
    size_t sl = strlen(s);
    while (sl > 0 && (s[sl - 1] == ' ' || s[sl - 1] == '\t' || s[sl - 1] == '?')) s[--sl] = '\0';
    if (!s[0]) return 0;

    char jbuf[256], err[96];
    jbuf[0] = err[0] = '\0';
    if (tool_get_time_impl(s, 0, NULL, 0, jbuf, sizeof(jbuf), err, sizeof(err)) != 0) {
        return 0;
    }

    char date_s[24], time_s[24], tz_s[64], off_s[16], day_s[24];
    date_s[0] = time_s[0] = tz_s[0] = off_s[0] = day_s[0] = '\0';
    (void)biscuit_json_get_str(jbuf, "date", date_s, sizeof(date_s));
    (void)biscuit_json_get_str(jbuf, "local_time", time_s, sizeof(time_s));
    (void)biscuit_json_get_str(jbuf, "timezone", tz_s, sizeof(tz_s));
    (void)biscuit_json_get_str(jbuf, "utc_offset", off_s, sizeof(off_s));
    (void)biscuit_json_get_str(jbuf, "weekday", day_s, sizeof(day_s));
    if (!time_s[0] || !tz_s[0]) return 0;

    if (out_tz && tz_cap > 0) snprintf(out_tz, tz_cap, "%s", tz_s);
    if (out_title && title_cap > 0) snprintf(out_title, title_cap, "Local Time — %s", tz_s);
    if (out_snippet && snip_cap > 0) {
        snprintf(out_snippet, snip_cap,
                 "Current local time in %s: %s (UTC%s, %s, %s).",
                 tz_s, time_s, off_s, day_s, date_s);
    }
    if (out_direct && direct_cap > 0) {
        snprintf(out_direct, direct_cap,
                 "It's %s in %s (UTC%s, %s, %s).",
                 time_s, tz_s, off_s, day_s, date_s);
    }
    return 1;
}

static uint32_t tool_rng_u32(void) {
    uint32_t v = 0;
    int fd = open("/dev/urandom", O_RDONLY);
    if (fd >= 0) {
        ssize_t n = read(fd, &v, sizeof(v));
        close(fd);
        if (n == (ssize_t)sizeof(v)) return v;
    }
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    v = (uint32_t)(ts.tv_nsec ^ (ts.tv_sec * 2654435761u) ^ (uintptr_t)&ts);
    v ^= v >> 16; v *= 0x7feb352du; v ^= v >> 15; v *= 0x846ca68bu; v ^= v >> 16;
    return v;
}

int tool_try_rng_prompt(
    const char *prompt,
    char *out_title,
    size_t title_cap,
    char *out_snippet,
    size_t snip_cap,
    char *out_direct,
    size_t direct_cap
) {
    if (out_title && title_cap > 0) out_title[0] = '\0';
    if (out_snippet && snip_cap > 0) out_snippet[0] = '\0';
    if (out_direct && direct_cap > 0) out_direct[0] = '\0';
    if (!prompt || !prompt[0]) return 0;

    char clean[180];
    if (tool_sanitize_search_query(prompt, clean, sizeof(clean)) != 0) return 0;
    if (tool_has_hardware_ring_intent(clean)) return 0;

    /* Coin flip */
    if (ci_strstr(clean, "flip a coin") != NULL ||
        ci_strstr(clean, "toss a coin") != NULL ||
        ci_strstr(clean, "coin flip") != NULL ||
        ci_strstr(clean, "coin toss") != NULL ||
        strcasecmp(clean, "flip coin") == 0 ||
        strcasecmp(clean, "heads or tails") == 0) {
        const char *side = (tool_rng_u32() & 1u) ? "Heads" : "Tails";
        if (out_title && title_cap > 0) snprintf(out_title, title_cap, "Coin Flip");
        if (out_snippet && snip_cap > 0) snprintf(out_snippet, snip_cap, "Coin flip result: %s.", side);
        if (out_direct && direct_cap > 0) snprintf(out_direct, direct_cap, "%s.", side);
        return 1;
    }

    /* Dice roll: "roll a die", "roll a dice", "roll a d20", "roll 2d6", "roll d100" */
    const char *rp = ci_strstr(clean, "roll ");
    if (rp) {
        const char *q = rp + 5;
        while (*q == ' ') q++;
        if (strncasecmp(q, "a ", 2) == 0) q += 2;
        else if (strncasecmp(q, "the ", 4) == 0) q += 4;
        else if (strncasecmp(q, "one ", 4) == 0) q += 4;
        int count = 0, sides = 0;
        if (strncasecmp(q, "die", 3) == 0 && !isalnum((unsigned char)q[3])) {
            count = 1; sides = 6;
        } else if (strncasecmp(q, "dice", 4) == 0 && !isalnum((unsigned char)q[4])) {
            count = 1; sides = 6;
        } else if (strncasecmp(q, "two dice", 8) == 0 || strncasecmp(q, "2 dice", 6) == 0) {
            count = 2; sides = 6;
        } else {
            const char *dp = q;
            int n = 1;
            if (isdigit((unsigned char)*dp)) {
                n = 0;
                while (isdigit((unsigned char)*dp) && n < 100) { n = n * 10 + (*dp - '0'); dp++; }
            }
            if ((*dp == 'd' || *dp == 'D') && isdigit((unsigned char)dp[1])) {
                dp++;
                int s = 0;
                while (isdigit((unsigned char)*dp) && s < 100000) { s = s * 10 + (*dp - '0'); dp++; }
                if (!isalnum((unsigned char)*dp) && n >= 1 && n <= 10 && s >= 2 && s <= 1000) {
                    count = n; sides = s;
                }
            }
        }
        if (count >= 1 && sides >= 2) {
            int total = 0;
            char rolls[160];
            size_t rw = 0;
            rolls[0] = '\0';
            for (int i = 0; i < count; i++) {
                int r = (int)(tool_rng_u32() % (uint32_t)sides) + 1;
                total += r;
                int wn = snprintf(rolls + rw, sizeof(rolls) - rw, "%s%d", i > 0 ? ", " : "", r);
                if (wn > 0 && rw + (size_t)wn < sizeof(rolls)) rw += (size_t)wn;
            }
            if (out_title && title_cap > 0) snprintf(out_title, title_cap, "Dice Roll (%dd%d)", count, sides);
            if (count == 1) {
                if (out_snippet && snip_cap > 0) snprintf(out_snippet, snip_cap, "Rolled 1d%d: %d.", sides, total);
                if (out_direct && direct_cap > 0) snprintf(out_direct, direct_cap, "Rolled a %d (d%d).", total, sides);
            } else {
                if (out_snippet && snip_cap > 0) snprintf(out_snippet, snip_cap, "Rolled %dd%d: %s (total %d).", count, sides, rolls, total);
                if (out_direct && direct_cap > 0) snprintf(out_direct, direct_cap, "Rolled %dd%d: %s (total %d).", count, sides, rolls, total);
            }
            return 1;
        }
    }

    return 0;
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
        /* Allow "-d" for words ending in 'e' (e.g. "release" -> "released", "announce" -> "announced"). */
        if (tolower((unsigned char)word[wlen - 1]) == 'e' &&
            rem >= 1 && tolower((unsigned char)tail[0]) == 'd' &&
            (end + 1 == hlen || !isalnum((unsigned char)tail[1]))) {
            return 1;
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

        /* Canonicalize mixed-case brand tokens (Wikipedia titles are case-sensitive after char 0). */
        static const struct { const char *lo; const char *canon; } kMixedBrand[] = {
            {"iphone", "iPhone"}, {"ipad", "iPad"}, {"ipod", "iPod"}, {"imac", "iMac"},
            {"ios", "iOS"}, {"macos", "macOS"}, {"airpods", "AirPods"},
            {"youtube", "YouTube"}, {"github", "GitHub"}, {"openai", "OpenAI"},
            {"deepseek", "DeepSeek"}, {"playstation", "PlayStation"}, {"xbox", "Xbox"},
            {"ebay", "eBay"}, {NULL, NULL}
        };
        int brand_hit = 0;
        for (int bi = 0; kMixedBrand[bi].lo; bi++) {
            if (strcasecmp(wbuf, kMixedBrand[bi].lo) == 0 && strlen(kMixedBrand[bi].canon) == wl) {
                memcpy(ws, kMixedBrand[bi].canon, wl);
                brand_hit = 1;
                break;
            }
        }
        if (brand_hit) {
            wi++;
            continue;
        }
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
    if (strncasecmp(p, "the ", 4) == 0 && p[4] != '\0') {
        p += 4;
        while (*p == ' ') p++;
    }

    static const char *kTrail[] = {
        " right now", " currently", " now", " today",
        " latest stable release version", " latest version",
        " announcement date", " release date", " launch date",
        " date of birth", " birth date", " birthdate", " birthday",
        " come out", " came out",
        " announced", " launched", " released", " release", " date",
        " specs", " price",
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

/* Shared sovereign country/demonym table for both intent detection & Wikidata QID routing. */
typedef struct {
    const char *alias;
    const char *name;
    const char *qid;
} polity_alias_t;

static const polity_alias_t kPolityAliases[] = {
    {"united states of america", "United States", "Q30"},
    {"united states", "United States", "Q30"},
    {"great britain", "United Kingdom", "Q145"},
    {"united kingdom", "United Kingdom", "Q145"},
    {"south korean", "South Korea", "Q884"},
    {"south korea", "South Korea", "Q884"},
    {"new zealand", "New Zealand", "Q664"},
    {"australian", "Australia", "Q408"},
    {"australia", "Australia", "Q408"},
    {"brazilian", "Brazil", "Q155"},
    {"ukrainian", "Ukraine", "Q212"},
    {"canadian", "Canada", "Q16"},
    {"japanese", "Japan", "Q17"},
    {"american", "United States", "Q30"},
    {"british", "United Kingdom", "Q145"},
    {"britain", "United Kingdom", "Q145"},
    {"england", "United Kingdom", "Q145"},
    {"america", "United States", "Q30"},
    {"chinese", "China", "Q148"},
    {"russian", "Russia", "Q159"},
    {"mexican", "Mexico", "Q96"},
    {"italian", "Italy", "Q38"},
    {"spanish", "Spain", "Q29"},
    {"israeli", "Israel", "Q801"},
    {"turkish", "Turkey", "Q43"},
    {"iranian", "Iran", "Q794"},
    {"netherlands", "Netherlands", "Q55"},
    {"argentina", "Argentina", "Q414"},
    {"ukraine", "Ukraine", "Q212"},
    {"germany", "Germany", "Q183"},
    {"german", "Germany", "Q183"},
    {"french", "France", "Q142"},
    {"france", "France", "Q142"},
    {"canada", "Canada", "Q16"},
    {"indian", "India", "Q668"},
    {"india", "India", "Q668"},
    {"japan", "Japan", "Q17"},
    {"china", "China", "Q148"},
    {"russia", "Russia", "Q159"},
    {"mexico", "Mexico", "Q96"},
    {"brazil", "Brazil", "Q155"},
    {"italy", "Italy", "Q38"},
    {"spain", "Spain", "Q29"},
    {"israel", "Israel", "Q801"},
    {"turkey", "Turkey", "Q43"},
    {"iran", "Iran", "Q794"},
    {"poland", "Poland", "Q36"},
    {"sweden", "Sweden", "Q34"},
    {"norway", "Norway", "Q20"},
    {"ireland", "Ireland", "Q27"},
    {"u.s.a.", "United States", "Q30"},
    {"u.s.", "United States", "Q30"},
    {"u.k.", "United Kingdom", "Q145"},
    {"usa", "United States", "Q30"},
    {"u.s", "United States", "Q30"},
    {"us", "United States", "Q30"},
    {"uk", "United Kingdom", "Q145"},
    {NULL, NULL, NULL}
};

static const polity_alias_t *match_polity_before_pos(const char *query, const char *office_pos) {
    if (!query || !office_pos || office_pos <= query) return NULL;
    const char *end = office_pos;
    while (end > query && (*end == ' ' || *end == '\t' || *(end - 1) == ' ' || *(end - 1) == '\t')) {
        if (end > query && (*(end - 1) == ' ' || *(end - 1) == '\t')) end--;
        else break;
    }
    if (end <= query) return NULL;
    size_t avail = (size_t)(end - query);
    for (int i = 0; kPolityAliases[i].alias; i++) {
        size_t al = strlen(kPolityAliases[i].alias);
        if (avail < al) continue;
        const char *st = end - al;
        if (st > query && isalnum((unsigned char)st[-1])) continue;
        if (strncasecmp(st, kPolityAliases[i].alias, al) == 0) {
            return &kPolityAliases[i];
        }
    }
    return NULL;
}

static int find_office_phrase(
    const char *query,
    const char **out_pos,
    size_t *out_len,
    const char **out_prop,
    const char **out_role
) {
    static const struct { const char *phrase; const char *prop; const char *role; } kOffices[] = {
        {"prime minister", "P6", "Prime Minister"},
        {"head of government", "P6", "Head of government"},
        {"head of state", "P35", "Head of state"},
        {"chancellor", "P6", "Chancellor"},
        {"premier", "P6", "Premier"},
        {"president", "P35", "President"},
        {"monarch", "P35", "Monarch"},
        {"king", "P35", "Monarch"},
        {"queen", "P35", "Monarch"},
        {NULL, NULL, NULL}
    };
    for (int i = 0; kOffices[i].phrase; i++) {
        const char *p = ci_strstr(query, kOffices[i].phrase);
        while (p) {
            size_t len = strlen(kOffices[i].phrase);
            int left_ok = (p == query || !isalnum((unsigned char)p[-1]));
            int right_ok = (!isalnum((unsigned char)p[len]));
            if (left_ok && right_ok) {
                if (out_pos) *out_pos = p;
                if (out_len) *out_len = len;
                if (out_prop) *out_prop = kOffices[i].prop;
                if (out_role) *out_role = kOffices[i].role;
                return 1;
            }
            p = ci_strstr(p + 1, kOffices[i].phrase);
        }
    }
    return 0;
}

static int has_polity_office_intent(const char *query, const char **out_prop, const char **out_role) {
    if (out_prop) *out_prop = "P35";
    if (out_role) *out_role = "President";
    if (!query || !query[0]) return 0;
    /* Reject obvious corporate/non-country/metaphor/pop-culture office titles */
    static const char *kOfficeDeny[] = {
        "company", "corp", "corporation", "inc", "university", "college",
        "club", "band", "chess", "lion",
        "pop", "rock", "rap", "jazz", "swing", "soul", "blues",
        "jungle", "beasts", "comedy", "hill", "castle", "rings", "thrones",
        "hearts", "clubs", "spades", "diamonds",
        "former", "previous", "past", "first", "was", NULL
    };
    for (int i = 0; kOfficeDeny[i]; i++) {
        if (ci_find_word(query, kOfficeDeny[i], 0) != NULL) return 0;
    }
    /* Reject standalone directional metaphors ("king of the north", "queen of the south")
     * while preserving real countries ("South Korea", "North Macedonia", "South Africa"). */
    const char *of_dir = ci_strstr(query, " of ");
    if (of_dir) {
        const char *t = of_dir + 4;
        while (*t == ' ' || *t == '\t') t++;
        if (strncasecmp(t, "the ", 4) == 0) t += 4;
        while (*t == ' ' || *t == '\t') t++;
        if (strncasecmp(t, "north", 5) == 0 || strncasecmp(t, "south", 5) == 0) {
            const char *e = t + 5;
            while (*e == ' ' || *e == '\t') e++;
            if (*e == '\0' || *e == '?' || *e == '!' || *e == '.') return 0;
        }
    }
    const char *opos = NULL;
    size_t olen = 0;
    const char *prop = "P35", *role = "President";
    if (!find_office_phrase(query, &opos, &olen, &prop, &role)) return 0;

    /* 1. "<office> of/for/in <country>" */
    const char *after = opos + olen;
    while (*after == ' ' || *after == '\t') after++;
    if (strncasecmp(after, "of ", 3) == 0 ||
        strncasecmp(after, "for ", 4) == 0 ||
        strncasecmp(after, "in ", 3) == 0) {
        const char *rest = strchr(after, ' ');
        if (rest) {
            while (*rest == ' ' || *rest == '\t') rest++;
            if (strncasecmp(rest, "the ", 4) == 0) rest += 4;
            while (*rest == ' ' || *rest == '\t') rest++;
            /* Reject bare year after "in " (e.g. "president in 2020"). */
            if (*rest && !isdigit((unsigned char)*rest)) {
                if (out_prop) *out_prop = prop;
                if (out_role) *out_role = role;
                return 1;
            }
        }
    }
    /* 2. Adjectival/prefix "<country/demonym> <office>" (e.g. "US President", "French president"). */
    if (match_polity_before_pos(query, opos) != NULL) {
        if (out_prop) *out_prop = prop;
        if (out_role) *out_role = role;
        return 1;
    }
    return 0;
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
    if (has_polity_office_intent(query, NULL, NULL)) {
        return WD_KIND_OFFICEHOLDER;
    }
    if (ci_find_word(query, "population", 0) != NULL || ci_strstr(query, "how many people live") != NULL) {
        return WD_KIND_POPULATION;
    }
    if (ci_find_word(query, "capital", 0) != NULL &&
        ci_strstr(query, "capital punishment") == NULL &&
        ci_strstr(query, "venture capital") == NULL &&
        ci_strstr(query, "capital gain") == NULL &&
        ci_strstr(query, "capital letter") == NULL &&
        ci_strstr(query, "working capital") == NULL &&
        ci_strstr(query, "seed capital") == NULL) {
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
                kind == WD_KIND_POPULATION || kind == WD_KIND_CAPITAL ||
                kind == WD_KIND_OFFICEHOLDER) ? -10 : score;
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

    if (kind == WD_KIND_CAPITAL || kind == WD_KIND_OFFICEHOLDER) {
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
            "currency", "language", "football", "club", "team", "newspaper",
            "constituency", "under-21", "association", NULL
        };
        int pos = 0;
        for (int i = 0; kPos[i]; i++) {
            if (ci_strstr(desc, kPos[i]) != NULL) {
                score += (pos == 0) ? 20 : 4;
                pos++;
                if (pos >= 3) break;
            }
        }
        /* Prefer sovereign states over territories, historical polities, and sub-national units. */
        if (ci_strstr(desc, "sovereign") != NULL ||
            ci_strstr(desc, "country in ") != NULL ||
            ci_strstr(desc, "country located") != NULL ||
            ci_strstr(desc, "island country") != NULL ||
            ci_strstr(desc, "federal republic") != NULL ||
            ci_strstr(desc, "nation in ") != NULL) {
            score += 8;
        }
        if (ci_strstr(desc, "unincorporated territory") != NULL ||
            ci_strstr(desc, "overseas territory") != NULL ||
            ci_strstr(desc, "dependent territory") != NULL ||
            ci_strstr(desc, "territory of the ") != NULL ||
            ci_strstr(desc, "member state of the ") != NULL ||
            ci_strstr(desc, "historical ") != NULL) {
            score -= 10;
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

static void claim_qualifier_time_str(const char *claim, const char *claim_end, const char *qual_prop, char out[32]) {
    out[0] = '\0';
    const char *qs = NULL, *qe = NULL;
    if (json_obj_find_member(claim, claim_end, "qualifiers", &qs, &qe) != 0 || *qs != '{') return;
    const char *arr = NULL, *arr_end = NULL;
    if (json_obj_find_member(qs, qe, qual_prop, &arr, &arr_end) != 0 || *arr != '[') return;
    const char *p = arr + 1;
    skip_ws_end(&p, arr_end);
    if (p >= arr_end || *p != '{') return;
    const char *oe = json_skip_value(p, arr_end);
    if (!oe) return;
    const char *dv = NULL, *dve = NULL, *val = NULL, *vale = NULL;
    if (json_obj_find_member(p, oe, "datavalue", &dv, &dve) != 0) return;
    if (json_obj_find_member(dv, dve, "value", &val, &vale) != 0) return;
    char tbuf[48];
    if (json_obj_get_str(val, vale, "time", tbuf, sizeof(tbuf)) == 0) {
        const char *tp = (tbuf[0] == '+') ? tbuf + 1 : tbuf;
        snprintf(out, 32, "%s", tp);
    }
}

/* Strict active-incumbent selector for P35/P6:
 * - Drops deprecated claims AND any claim carrying qualifier P582 (end time),
 *   even if a stale claim still has rank "preferred".
 * - Among active claims, prefers rank "preferred", then latest P580 start time. */
int tool_parse_wikidata_active_officeholder(const char *json, const char *prop, char *out_qid, size_t qid_cap) {
    if (out_qid && qid_cap > 0) out_qid[0] = '\0';
    if (!json || !prop || !out_qid || qid_cap < 3) return -1;

    const char *end = json + strlen(json);
    const char *claims = NULL, *claims_end = NULL;
    if (json_obj_find_member(json, end, "claims", &claims, &claims_end) != 0 || *claims != '{') return -1;
    const char *arr = NULL, *arr_end = NULL;
    if (json_obj_find_member(claims, claims_end, prop, &arr, &arr_end) != 0 || *arr != '[') return -1;

    int best_pref = -1;
    char best_start[32];
    char best_qid[24];
    best_start[0] = '\0';
    best_qid[0] = '\0';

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
        /* Hard filter: never return a former officeholder who has a P582 end time. */
        if (claim_has_qualifier(p, oe, "P582")) { p = oe; continue; }

        int pref = (strcmp(rank, "preferred") == 0) ? 1 : 0;
        char start_ts[32];
        claim_qualifier_time_str(p, oe, "P580", start_ts);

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
                    int take = 0;
                    if (best_pref < 0) take = 1;
                    else if (pref > best_pref) take = 1;
                    else if (pref == best_pref && start_ts[0] &&
                             (!best_start[0] || strcmp(start_ts, best_start) > 0)) {
                        take = 1;
                    }
                    if (take) {
                        best_pref = pref;
                        snprintf(best_start, sizeof(best_start), "%s", start_ts);
                        snprintf(best_qid, sizeof(best_qid), "%s", qid);
                    }
                }
            }
        }
        p = oe;
    }

    if (!best_qid[0]) return -1;
    snprintf(out_qid, qid_cap, "%s", best_qid);
    return 0;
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

static int is_superlative_query(const char *query) {
    if (!query || !query[0]) return 0;
    static const char *kSupWords[] = {
        "tallest", "highest", "largest", "biggest", "longest",
        "oldest", "deepest", "fastest", "richest", "youngest",
        "widest", "smallest", "heaviest", "lowest", NULL
    };
    for (int i = 0; kSupWords[i]; i++) {
        if (ci_find_word(query, kSupWords[i], 0) != NULL) return 1;
    }
    return (ci_strstr(query, "most popular") != NULL ||
            ci_strstr(query, "most famous") != NULL ||
            ci_strstr(query, "most common") != NULL ||
            ci_strstr(query, "best selling") != NULL ||
            ci_strstr(query, "best-selling") != NULL ||
            ci_strstr(query, "bestselling") != NULL ||
            ci_strstr(query, "highest grossing") != NULL);
}

static int match_query_qualifier(const char *query, const char *title, const char *snippet, int *out_has_qual) {
    if (out_has_qual) *out_has_qual = 0;
    if (!query || !query[0]) return 0;
    static const char *kQualifiers[] = {
        "tallest", "highest", "largest", "biggest", "longest", "oldest",
        "deepest", "fastest", "richest", "smallest", "popular", "famous",
        "capital", "population", "ceo", "founder", "president", "winner",
        NULL
    };
    int q_has_qual = 0, matched = 0;
    for (int i = 0; kQualifiers[i]; i++) {
        if (ci_find_word(query, kQualifiers[i], 0) != NULL) {
            q_has_qual = 1;
            if ((title && ci_find_word(title, kQualifiers[i], 0) != NULL) ||
                (snippet && ci_find_word(snippet, kQualifiers[i], 0) != NULL)) {
                matched = 1;
                break;
            }
        }
    }
    if (out_has_qual) *out_has_qual = q_has_qual;
    return matched;
}

/* For superlative/ranking Wikipedia extracts (e.g. "List of tallest buildings in Los Angeles"),
 * select the highest-scoring sentence(s) containing the superlative/measurement facts instead of
 * blindly truncating after the generic intro sentence. */
static int extract_relevant_superlative_excerpt(
    const char *raw_ext,
    const char *query,
    char *out_buf,
    size_t out_cap
) {
    if (!raw_ext || !raw_ext[0] || !query || !out_buf || out_cap < 32) return 0;
    const size_t MAX_SENTS = 16;
    char sents[16][512];
    int scores[16];
    size_t ns = 0;

    const char *p = raw_ext;
    while (*p && ns < MAX_SENTS) {
        while (*p && isspace((unsigned char)*p)) p++;
        if (!*p) break;
        const char *start = p;
        const char *end = p;
        while (*p) {
            char c = *p++;
            end = p;
            if (c == '\n') { end = p - 1; break; }
            if ((c == '.' || c == '!' || c == '?') &&
                (*p == '\0' || isspace((unsigned char)*p))) {
                /* Avoid splitting on abbreviations like "U.S." or "St." or single initials. */
                size_t cur_len = (size_t)(p - start);
                if (c == '.' && cur_len >= 2 && isupper((unsigned char)p[-2]) &&
                    (cur_len == 2 || p[-3] == ' ' || p[-3] == '.')) {
                    continue;
                }
                break;
            }
        }
        size_t slen = (size_t)(end - start);
        while (slen > 0 && isspace((unsigned char)start[slen - 1])) slen--;
        if (slen >= 20) {
            if (slen >= sizeof(sents[0])) slen = sizeof(sents[0]) - 1;
            memcpy(sents[ns], start, slen);
            sents[ns][slen] = '\0';
            ns++;
        }
    }
    if (ns < 2) return 0;

    static const char *kSupTerms[] = {
        "tallest", "highest", "largest", "biggest", "longest", "oldest",
        "deepest", "fastest", "richest", "smallest", "supertall", "feet",
        "meter", "meters", "population", "circulation", "copies",
        "height", "tall", "roof", "deep", "depth", "length", "width",
        "weight", "released", "release", "launched", "announced",
        "unveiled", "price", NULL
    };
    int best = -1, best_sc = 0;
    for (size_t i = 0; i < ns; i++) {
        int sc = 0;
        for (int k = 0; kSupTerms[k]; k++) {
            if (ci_find_word(sents[i], kSupTerms[k], 0) != NULL) {
                sc += (ci_find_word(query, kSupTerms[k], 0) != NULL) ? 10 : 3;
            }
        }
        int digits = 0;
        for (const char *q = sents[i]; *q; q++) {
            if (isdigit((unsigned char)*q)) digits++;
        }
        if (digits >= 3) sc += 5;
        if (ci_strstr(sents[i], " m)") != NULL || ci_strstr(sents[i], " ft") != NULL ||
            ci_find_word(sents[i], "feet", 0) != NULL || ci_find_word(sents[i], "meters", 0) != NULL) {
            sc += 6;
        }
        scores[i] = sc;
        if (sc > best_sc) { best_sc = sc; best = (int)i; }
    }
    if (best <= 0 || best_sc < 12) return 0;

    char combined[1024];
    combined[0] = '\0';
    size_t max_lim = (out_cap - 1 < WEB_SEARCH_SNIPPET_MAX) ? (out_cap - 1) : WEB_SEARCH_SNIPPET_MAX;
    size_t blen = strlen(sents[best]);
    if (best > 0 && scores[best - 1] >= 3 && strlen(sents[best - 1]) + 1 + blen <= max_lim) {
        snprintf(combined, sizeof(combined), "%s %s", sents[best - 1], sents[best]);
    } else if (best + 1 < (int)ns && blen + 1 + strlen(sents[best + 1]) <= max_lim) {
        snprintf(combined, sizeof(combined), "%s %s", sents[best], sents[best + 1]);
    } else {
        snprintf(combined, sizeof(combined), "%s", sents[best]);
    }
    return (tool_clean_and_truncate_snippet(combined, out_buf, out_cap, WEB_SEARCH_SNIPPET_MAX) >= 24);
}

static int is_search_metadata_word(const char *tok) {
    static const char *kMeta[] = {
        "release", "released", "date", "launch", "launched", "announced",
        "specs", "come", "came", "out", "height", "tall", NULL
    };
    for (int i = 0; kMeta[i]; i++) {
        if (strcasecmp(tok, kMeta[i]) == 0) return 1;
    }
    return 0;
}

static int wiki_stem_match(const char *text, const char *kw) {
    if (!text || !kw || !kw[0]) return 0;
    if (ci_find_word(text, kw, 1) != NULL) return 1;
    size_t len = strlen(kw);
    char stem[48];
    if (len >= sizeof(stem)) return 0;

    if (len >= 6 && strcasecmp(kw + len - 3, "ing") == 0) {
        memcpy(stem, kw, len - 3);
        stem[len - 3] = '\0';
        if (ci_find_word(text, stem, 1) != NULL) return 1;
        if (len - 3 + 1 < sizeof(stem)) {
            stem[len - 3] = 'e';
            stem[len - 2] = '\0';
            if (ci_find_word(text, stem, 1) != NULL) return 1;
        }
    } else if (len >= 5 && strcasecmp(kw + len - 2, "ed") == 0) {
        memcpy(stem, kw, len - 2);
        stem[len - 2] = '\0';
        if (ci_find_word(text, stem, 1) != NULL) return 1;
        if (len - 2 + 1 < sizeof(stem)) {
            stem[len - 2] = 'e';
            stem[len - 1] = '\0';
            if (ci_find_word(text, stem, 1) != NULL) return 1;
        }
    } else if (len >= 5 && tolower((unsigned char)kw[len - 1]) == 'd') {
        memcpy(stem, kw, len - 1);
        stem[len - 1] = '\0';
        if (ci_find_word(text, stem, 1) != NULL) return 1;
    } else if (len >= 5 && tolower((unsigned char)kw[len - 1]) == 'e') {
        /* Allow "release" -> "releasing" */
        if (len + 2 < sizeof(stem)) {
            memcpy(stem, kw, len - 1);
            memcpy(stem + len - 1, "ing", 4);
            if (ci_find_word(text, stem, 0) != NULL) return 1;
        }
    }
    return 0;
}

static int score_wiki_search_hit(const char *query, const char *title, const char *snippet) {
    if (!query || !query[0]) return -1;
    char qbuf[160];
    snprintf(qbuf, sizeof(qbuf), "%s", query);

    /* Deduplicate up to 16 content keywords, separating core entity tokens from optional metadata words. */
    char core_kws[16][40];
    char meta_kws[16][40];
    int ncore = 0, nmeta = 0;
    char *p = qbuf;
    while (*p && (ncore + nmeta) < 16) {
        while (*p && !isalnum((unsigned char)*p)) p++;
        if (!*p) break;
        char *start = p;
        while (*p && isalnum((unsigned char)*p)) p++;
        char saved = *p;
        *p = '\0';
        if (strlen(start) >= 2 && !is_search_stopword(start)) {
            if (is_search_metadata_word(start)) {
                int dup = 0;
                for (int j = 0; j < nmeta; j++) {
                    if (strcasecmp(meta_kws[j], start) == 0) { dup = 1; break; }
                }
                if (!dup && nmeta < 16) {
                    snprintf(meta_kws[nmeta], sizeof(meta_kws[nmeta]), "%s", start);
                    nmeta++;
                }
            } else {
                int dup = 0;
                for (int j = 0; j < ncore; j++) {
                    if (strcasecmp(core_kws[j], start) == 0) { dup = 1; break; }
                }
                if (!dup && ncore < 16) {
                    snprintf(core_kws[ncore], sizeof(core_kws[ncore]), "%s", start);
                    ncore++;
                }
            }
        }
        *p = saved;
    }
    if (ncore == 0 && nmeta == 0) return -1;

    char (*kws)[40] = (ncore > 0) ? core_kws : meta_kws;
    int nkw = (ncore > 0) ? ncore : nmeta;

    int title_hits = 0, snip_hits = 0, any_hits = 0;
    for (int i = 0; i < nkw; i++) {
        int in_t = (title && wiki_stem_match(title, kws[i]));
        int in_s = (snippet && wiki_stem_match(snippet, kws[i]));
        if (in_t) title_hits++;
        if (in_s) snip_hits++;
        if (in_t || in_s) any_hits++;
    }

    int score = title_hits * 5 + snip_hits * 1;
    if (ncore > 0) {
        /* Metadata/temporal words act purely as bonus terms rather than inflating coverage denominator. */
        for (int i = 0; i < nmeta; i++) {
            if (title && wiki_stem_match(title, meta_kws[i])) score += 2;
            if (snippet && wiki_stem_match(snippet, meta_kws[i])) score += 1;
        }
    }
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

    /* Enforce exact superlative/qualifier match: reject hits lacking ALL queried qualifier words. */
    int q_has_qual = 0;
    int q_matched_qual = match_query_qualifier(query, title, snippet, &q_has_qual);
    if (q_has_qual && !q_matched_qual) return -1;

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
    if (title_hits == 0 && snip_hits < 2 && !(q_matched_qual && any_hits >= 1)) return -1;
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
            if (strncasecmp(ctitle, "List of ", 8) == 0 && query) {
                if (is_superlative_query(query)) {
                    /* Require a non-superlative subject noun from the query in the "List of ..." title
                     * (keeps "List of tallest buildings in Los Angeles", rejects "List of awards ..."). */
                    char qtmp[160];
                    snprintf(qtmp, sizeof(qtmp), "%s", query);
                    int subj_hit = 0;
                    for (char *qp = qtmp; *qp; ) {
                        while (*qp && !isalnum((unsigned char)*qp)) qp++;
                        if (!*qp) break;
                        char *qs = qp;
                        while (*qp && isalnum((unsigned char)*qp)) qp++;
                        char sv = *qp;
                        *qp = '\0';
                        if (strlen(qs) >= 3 && !is_search_stopword(qs) &&
                            strcasecmp(qs, "most") != 0 && strcasecmp(qs, "popular") != 0 &&
                            strcasecmp(qs, "famous") != 0 && strcasecmp(qs, "common") != 0 &&
                            strcasecmp(qs, "world") != 0 && strcasecmp(qs, "earth") != 0 &&
                            strcasecmp(qs, "tallest") != 0 && strcasecmp(qs, "highest") != 0 &&
                            strcasecmp(qs, "largest") != 0 && strcasecmp(qs, "biggest") != 0 &&
                            strcasecmp(qs, "longest") != 0 && strcasecmp(qs, "oldest") != 0 &&
                            strcasecmp(qs, "deepest") != 0 && strcasecmp(qs, "fastest") != 0 &&
                            strcasecmp(qs, "richest") != 0 && strcasecmp(qs, "smallest") != 0 &&
                            ci_find_word(ctitle, qs, 1) != NULL) {
                            subj_hit = 1;
                            *qp = sv;
                            break;
                        }
                        *qp = sv;
                    }
                    if (!subj_hit) sc = -1;
                } else if (ci_strstr(query, "list of") == NULL &&
                           ci_find_word(query, "list", 0) == NULL) {
                    sc -= 12;
                }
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

/* -------------------------------------------------------------------------
 * Blood loopback pooled TLS 1.3 egress fetch gateway client
 * ------------------------------------------------------------------------- */

static char g_fetch_addr[128] = "";
static int g_fetch_addr_explicit = 0;

static const char *kDefaultBloodUA =
    "ProjectBiscuit/2.1 (https://github.com/Ciphore/biscuit)";
static const char *kYouTubeChromeUA =
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36";

static int fetch_addr_is_disabled(const char *s) {
    if (!s || !s[0]) return 1;
    return (strcmp(s, "0") == 0 || strcasecmp(s, "off") == 0);
}

void tool_set_fetch_addr(const char *host_port) {
    if (!host_port) {
        g_fetch_addr[0] = '\0';
        g_fetch_addr_explicit = 0;
        return;
    }
    g_fetch_addr_explicit = 1;
    if (fetch_addr_is_disabled(host_port)) {
        g_fetch_addr[0] = '\0';
        return;
    }
    snprintf(g_fetch_addr, sizeof(g_fetch_addr), "%s", host_port);
}

const char *tool_get_fetch_addr(void) {
    if (g_fetch_addr_explicit) {
        return g_fetch_addr[0] ? g_fetch_addr : NULL;
    }
    const char *env_addr = getenv("BISCUIT_FETCH_ADDR");
    if (env_addr != NULL) {
        return fetch_addr_is_disabled(env_addr) ? NULL : env_addr;
    }
    const char *env_curl = getenv("BISCUIT_CURL_BIN");
    if (env_curl != NULL && env_curl[0] != '\0') {
        return NULL;
    }
    return "127.0.0.1:8083";
}

static int has_header_ctl(const char *s) {
    for (const unsigned char *p = (const unsigned char *)s; p && *p; p++) {
        if ((*p < 0x20u && *p != '\t') || *p == 0x7Fu) return 1;
    }
    return 0;
}

static int parse_host_port_loopback(
    const char *hp,
    char *host,
    size_t hcap,
    char *port,
    size_t pcap,
    uint16_t *out_port_num
) {
    if (!hp || !hp[0] || !host || hcap < 2 || !port || pcap < 2) return -1;
    for (const unsigned char *p = (const unsigned char *)hp; *p; p++) {
        if (*p <= 0x20u || *p == 0x7Fu) return -1;
    }

    const char *hstart = hp;
    const char *hend = NULL;
    const char *pstart = NULL;
    if (hp[0] == '[') {
        const char *rb = strchr(hp + 1, ']');
        if (!rb || rb == hp + 1 || rb[1] != ':') return -1;
        hstart = hp + 1;
        hend = rb;
        pstart = rb + 2;
    } else {
        const char *colon = strrchr(hp, ':');
        if (!colon || colon == hp || strchr(hp, ':') != colon) return -1;
        hend = colon;
        pstart = colon + 1;
    }
    if (!pstart || !pstart[0]) return -1;

    size_t hl = (size_t)(hend - hstart);
    if (hl == 0 || hl >= hcap) return -1;
    memcpy(host, hstart, hl);
    host[hl] = '\0';

    unsigned long pnum = 0;
    for (const char *q = pstart; *q; q++) {
        if (*q < '0' || *q > '9') return -1;
        pnum = pnum * 10ul + (unsigned long)(*q - '0');
        if (pnum > 65535ul) return -1;
    }
    if (pnum == 0ul) return -1;
    if (snprintf(port, pcap, "%lu", pnum) >= (int)pcap) return -1;
    if (out_port_num) *out_port_num = (uint16_t)pnum;

    /* Restrict gateway dial strictly to loopback addresses. */
    if (strcasecmp(host, "localhost") == 0) return 0;
    struct in_addr in4;
    if (inet_pton(AF_INET, host, &in4) == 1) {
        return ((ntohl(in4.s_addr) >> 24) == 127u) ? 0 : -1;
    }
    struct in6_addr in6;
    if (inet_pton(AF_INET6, host, &in6) == 1) {
        return IN6_IS_ADDR_LOOPBACK(&in6) ? 0 : -1;
    }
    return -1;
}

static int connect_nonblock_addr(
    const struct sockaddr *sa,
    socklen_t salen,
    int family,
    int socktype,
    int protocol,
    int connect_timeout_ms
) {
    int fd = socket(family, socktype, protocol);
    if (fd < 0) return -1;

#ifdef SO_NOSIGPIPE
    int one = 1;
    setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));
#endif
    int fl = fcntl(fd, F_GETFL, 0);
    if (fl < 0 || fcntl(fd, F_SETFL, fl | O_NONBLOCK) != 0) {
        close(fd);
        return -1;
    }

    int rc = connect(fd, sa, salen);
    if (rc == 0) return fd;
    if (errno != EINPROGRESS) {
        close(fd);
        return -1;
    }

    int64_t deadline = tools_now_ms() + connect_timeout_ms;
    for (;;) {
        int64_t rem = deadline - tools_now_ms();
        if (rem <= 0) {
            close(fd);
            return -1;
        }
        struct pollfd pfd = { fd, POLLOUT, 0 };
        int pr = poll(&pfd, 1, (int)rem);
        if (pr < 0) {
            if (errno == EINTR) continue;
            close(fd);
            return -1;
        }
        if (pr == 0) {
            close(fd);
            return -1;
        }
        int so_err = 0;
        socklen_t sl = sizeof(so_err);
        if (getsockopt(fd, SOL_SOCKET, SO_ERROR, &so_err, &sl) != 0 || so_err != 0) {
            close(fd);
            return -1;
        }
        return fd;
    }
}

static int blood_fetch_dial(const char *fetch_addr, int connect_timeout_ms) {
    char host[96], port[16];
    uint16_t port_num = 0;
    if (parse_host_port_loopback(fetch_addr, host, sizeof(host), port, sizeof(port), &port_num) != 0) {
        return -2;
    }
    if (connect_timeout_ms < 10) connect_timeout_ms = 10;

    /* Fast path: numeric IPv4/IPv6 loopback without getaddrinfo/nsswitch overhead. */
    struct in_addr in4;
    if (inet_pton(AF_INET, host, &in4) == 1) {
        struct sockaddr_in sa4;
        memset(&sa4, 0, sizeof(sa4));
        sa4.sin_family = AF_INET;
        sa4.sin_addr = in4;
        sa4.sin_port = htons(port_num);
        int fd = connect_nonblock_addr((const struct sockaddr *)&sa4, sizeof(sa4),
                                       AF_INET, SOCK_STREAM, 0, connect_timeout_ms);
        return (fd >= 0) ? fd : -2;
    }
    struct in6_addr in6;
    if (inet_pton(AF_INET6, host, &in6) == 1) {
        struct sockaddr_in6 sa6;
        memset(&sa6, 0, sizeof(sa6));
        sa6.sin6_family = AF_INET6;
        sa6.sin6_addr = in6;
        sa6.sin6_port = htons(port_num);
        int fd = connect_nonblock_addr((const struct sockaddr *)&sa6, sizeof(sa6),
                                       AF_INET6, SOCK_STREAM, 0, connect_timeout_ms);
        return (fd >= 0) ? fd : -2;
    }

    struct addrinfo hints, *res = NULL;
    memset(&hints, 0, sizeof(hints));
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    if (getaddrinfo(host, port, &hints, &res) != 0 || !res) return -2;

    int fd = -1;
    for (struct addrinfo *ai = res; ai; ai = ai->ai_next) {
        fd = connect_nonblock_addr(ai->ai_addr, ai->ai_addrlen,
                                   ai->ai_family, ai->ai_socktype, ai->ai_protocol,
                                   connect_timeout_ms);
        if (fd >= 0) break;
    }
    freeaddrinfo(res);
    return (fd >= 0) ? fd : -2;
}

static int blood_fetch_send_all(int fd, const char *buf, size_t len, int64_t deadline) {
    int flags = 0;
#ifdef MSG_NOSIGNAL
    flags |= MSG_NOSIGNAL;
#endif
    size_t sent = 0;
    while (sent < len) {
        int64_t rem = deadline - tools_now_ms();
        if (rem <= 0) return -1;
        ssize_t n = send(fd, buf + sent, len - sent, flags);
        if (n > 0) {
            sent += (size_t)n;
            continue;
        }
        if (n < 0 && errno == EINTR) continue;
        if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) {
            struct pollfd pfd = { fd, POLLOUT, 0 };
            int pr = poll(&pfd, 1, (int)rem);
            if (pr < 0 && errno == EINTR) continue;
            if (pr <= 0) return -1;
            continue;
        }
        return -1;
    }
    return 0;
}

static int blood_fetch_read_headers(
    int fd,
    int64_t deadline,
    char *hbuf,
    size_t hcap,
    size_t *out_hdr_len,
    size_t *out_total_read
) {
    size_t rcv = 0;
    hbuf[0] = '\0';
    for (;;) {
        int64_t rem = deadline - tools_now_ms();
        if (rem <= 0) return -1;
        if (rcv + 1 >= hcap) return -1;
        struct pollfd pfd = { fd, POLLIN, 0 };
        int pr = poll(&pfd, 1, (int)rem);
        if (pr < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (pr == 0) return -1;
        ssize_t n = read(fd, hbuf + rcv, hcap - 1 - rcv);
        if (n > 0) {
            rcv += (size_t)n;
            hbuf[rcv] = '\0';
            char *hdr_end = strstr(hbuf, "\r\n\r\n");
            if (hdr_end) {
                if (out_hdr_len) *out_hdr_len = (size_t)(hdr_end - hbuf) + 4u;
                if (out_total_read) *out_total_read = rcv;
                return 0;
            }
        } else if (n == 0) {
            return -1;
        } else if (errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR) {
            return -1;
        }
    }
}

static int http_header_get(
    const char *hdr,
    size_t hdr_len,
    const char *name,
    char *out,
    size_t out_cap
) {
    if (!hdr || !name || !out || out_cap == 0) return -1;
    out[0] = '\0';
    size_t nlen = strlen(name);
    const char *end = hdr + hdr_len;
    const char *line = memchr(hdr, '\n', hdr_len);
    if (!line) return -1;
    line++;
    while (line < end) {
        const char *nl = memchr(line, '\n', (size_t)(end - line));
        const char *lend = nl ? nl : end;
        const char *vrend = lend;
        if (vrend > line && vrend[-1] == '\r') vrend--;
        if (vrend == line) break;
        if ((size_t)(vrend - line) > nlen &&
            strncasecmp(line, name, nlen) == 0 &&
            line[nlen] == ':') {
            const char *v = line + nlen + 1;
            while (v < vrend && (*v == ' ' || *v == '\t')) v++;
            while (vrend > v && (vrend[-1] == ' ' || vrend[-1] == '\t')) vrend--;
            size_t vl = (size_t)(vrend - v);
            if (vl >= out_cap) vl = out_cap - 1;
            memcpy(out, v, vl);
            out[vl] = '\0';
            return 0;
        }
        if (!nl) break;
        line = nl + 1;
    }
    return -1;
}

static int parse_strict_int(const char *s, int *out_val) {
    if (!s || !s[0]) return -1;
    char *end = NULL;
    long v = strtol(s, &end, 10);
    if (end == s || *end != '\0' || v < 0 || v > 999999) return -1;
    if (out_val) *out_val = (int)v;
    return 0;
}

static int parse_strict_size(const char *s, size_t *out_val) {
    if (!s || !s[0] || s[0] == '-') return -1;
    errno = 0;
    char *end = NULL;
    unsigned long long v = strtoull(s, &end, 10);
    if (errno != 0 || end == s || *end != '\0') return -1;
    if (out_val) *out_val = (size_t)v;
    return 0;
}

static int blood_fetch_build_and_send(
    int fd,
    int64_t deadline,
    const char *fetch_addr,
    const char *endpoint,
    const char *url,
    const char *method,
    int timeout_ms,
    size_t max_bytes,
    const char *user_agent,
    const char *extra_hdr1,
    const char *extra_hdr2,
    const char *post_body
) {
    if (has_header_ctl(url) || has_header_ctl(fetch_addr) ||
        (extra_hdr1 && extra_hdr1[0] && has_header_ctl(extra_hdr1)) ||
        (extra_hdr2 && extra_hdr2[0] && has_header_ctl(extra_hdr2))) {
        return -1;
    }
    const char *meth = (method && method[0]) ? method : "GET";
    const char *ua = (user_agent && user_agent[0]) ? user_agent : kDefaultBloodUA;
    size_t post_len = (post_body && post_body[0]) ? strlen(post_body) : 0;

    char h1_buf[640], h2_buf[640], cl_buf[64];
    h1_buf[0] = h2_buf[0] = cl_buf[0] = '\0';
    if (extra_hdr1 && extra_hdr1[0]) {
        int n = snprintf(h1_buf, sizeof(h1_buf), "X-Fetch-Header-1: %s\r\n", extra_hdr1);
        if (n < 0 || (size_t)n >= sizeof(h1_buf)) return -1;
    }
    if (extra_hdr2 && extra_hdr2[0]) {
        int n = snprintf(h2_buf, sizeof(h2_buf), "X-Fetch-Header-2: %s\r\n", extra_hdr2);
        if (n < 0 || (size_t)n >= sizeof(h2_buf)) return -1;
    }
    if (post_len > 0) {
        snprintf(cl_buf, sizeof(cl_buf), "Content-Length: %zu\r\n", post_len);
    }

    char stack_req[4096];
    int hdr_len = snprintf(
        stack_req, sizeof(stack_req),
        "POST %s HTTP/1.1\r\n"
        "Host: %s\r\n"
        "Connection: close\r\n"
        "X-Fetch-URL: %s\r\n"
        "X-Fetch-Method: %s\r\n"
        "X-Fetch-Timeout-Ms: %d\r\n"
        "X-Fetch-Max-Bytes: %zu\r\n"
        "X-Fetch-User-Agent: %s\r\n"
        "%s%s%s\r\n",
        endpoint, fetch_addr, url, meth, timeout_ms, max_bytes, ua,
        h1_buf, h2_buf, cl_buf
    );
    if (hdr_len <= 0) return -1;

    size_t hsz = (size_t)hdr_len;
    size_t total = hsz + post_len;
    if (hsz < sizeof(stack_req) && total < sizeof(stack_req)) {
        if (post_len > 0) memcpy(stack_req + hsz, post_body, post_len);
        return blood_fetch_send_all(fd, stack_req, total, deadline);
    }

    char *heap_req = (char *)malloc(total + 1u);
    if (!heap_req) return -1;
    int hlen2 = snprintf(
        heap_req, hsz + 1u,
        "POST %s HTTP/1.1\r\n"
        "Host: %s\r\n"
        "Connection: close\r\n"
        "X-Fetch-URL: %s\r\n"
        "X-Fetch-Method: %s\r\n"
        "X-Fetch-Timeout-Ms: %d\r\n"
        "X-Fetch-Max-Bytes: %zu\r\n"
        "X-Fetch-User-Agent: %s\r\n"
        "%s%s%s\r\n",
        endpoint, fetch_addr, url, meth, timeout_ms, max_bytes, ua,
        h1_buf, h2_buf, cl_buf
    );
    if (hlen2 != hdr_len) {
        free(heap_req);
        return -1;
    }
    if (post_len > 0) memcpy(heap_req + hsz, post_body, post_len);
    int rc = blood_fetch_send_all(fd, heap_req, total, deadline);
    free(heap_req);
    return rc;
}

/* Buffered HTTPS fetch via loopback Blood TLS 1.3 egress gateway.
 * Returns:
 *   0  = gateway responded 200 OK with valid X-Upstream-Status (100..599).
 *  -1  = gateway WAS reachable and returned non-200 / error / timeout (do NOT fallback).
 *  -2  = gateway disabled or unreachable (ECONNREFUSED / connect failed; may fallback). */
static int https_request_blood_ex(
    const char *url,
    const char *method,
    const char *extra_hdr1,
    const char *extra_hdr2,
    const char *post_body,
    int timeout_ms,
    size_t max_filesize,
    int *out_status,
    char *out_body,
    size_t out_body_cap
) {
    const char *fetch_addr = tool_get_fetch_addr();
    if (!fetch_addr) return -2;

    int conn_ms = (timeout_ms < 200) ? timeout_ms : 200;
    if (conn_ms < 10) conn_ms = 10;
    int fd = blood_fetch_dial(fetch_addr, conn_ms);
    if (fd < 0) return -2;

    int64_t deadline = tools_now_ms() + timeout_ms + 250;
    size_t max_bytes = max_filesize > 0 ? max_filesize : 32768u;
    if (out_body && out_body_cap > 1 && max_bytes > out_body_cap - 1) {
        max_bytes = out_body_cap - 1;
    }
    if (blood_fetch_build_and_send(fd, deadline, fetch_addr, "/internal/fetch",
                                   url, method, timeout_ms, max_bytes,
                                   kDefaultBloodUA, extra_hdr1, extra_hdr2,
                                   post_body) != 0) {
        close(fd);
        return -1;
    }

    char hbuf[8192];
    size_t hdr_len = 0, total_read = 0;
    if (blood_fetch_read_headers(fd, deadline, hbuf, sizeof(hbuf), &hdr_len, &total_read) != 0) {
        close(fd);
        return -1;
    }

    int gw_status = 0;
    if (sscanf(hbuf, "HTTP/%*d.%*d %d", &gw_status) != 1 || gw_status != 200) {
        close(fd);
        return -1;
    }

    char up_s[32];
    int up_status = 0;
    if (http_header_get(hbuf, hdr_len, "X-Upstream-Status", up_s, sizeof(up_s)) != 0 ||
        parse_strict_int(up_s, &up_status) != 0 ||
        up_status < 100 || up_status > 599) {
        close(fd);
        return -1;
    }

    char cl_s[32];
    int has_cl = 0;
    size_t content_len = 0;
    if (http_header_get(hbuf, hdr_len, "Content-Length", cl_s, sizeof(cl_s)) == 0) {
        if (parse_strict_size(cl_s, &content_len) != 0) {
            close(fd);
            return -1;
        }
        has_cl = 1;
    }

    size_t leftover = total_read - hdr_len;
    size_t rcv = 0;
    if (out_body && out_body_cap > 0) {
        int allow_trunc = (out_body_cap <= 1024u);
        if (has_cl && content_len >= out_body_cap && !allow_trunc) {
            close(fd);
            return -1;
        }
        if (leftover >= out_body_cap && !allow_trunc) {
            close(fd);
            return -1;
        }
        if (leftover > 0) {
            size_t copy = leftover < out_body_cap - 1 ? leftover : out_body_cap - 1;
            memcpy(out_body, hbuf + hdr_len, copy);
            rcv = copy;
        }
        int eof = 0;
        while (!eof && !(has_cl && rcv >= content_len) && rcv + 1 < out_body_cap) {
            int64_t rem = deadline - tools_now_ms();
            if (rem <= 0) {
                close(fd);
                out_body[0] = '\0';
                return -1;
            }
            struct pollfd pfd = { fd, POLLIN, 0 };
            int pr = poll(&pfd, 1, (int)rem);
            if (pr < 0) {
                if (errno == EINTR) continue;
                close(fd);
                out_body[0] = '\0';
                return -1;
            }
            if (pr == 0) {
                close(fd);
                out_body[0] = '\0';
                return -1;
            }
            size_t want = out_body_cap - 1 - rcv;
            if (has_cl && content_len - rcv < want) want = content_len - rcv;
            ssize_t n = read(fd, out_body + rcv, want);
            if (n > 0) {
                rcv += (size_t)n;
            } else if (n == 0) {
                eof = 1;
            } else if (errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR) {
                close(fd);
                out_body[0] = '\0';
                return -1;
            }
        }
        if (has_cl && rcv < content_len && !(allow_trunc && rcv + 1 >= out_body_cap)) {
            close(fd);
            out_body[0] = '\0';
            return -1;
        }
        out_body[rcv] = '\0';
    }
    close(fd);
    if (out_status) *out_status = up_status;
    return 0;
}

/* Open a streaming YouTube HTML fetch via loopback Blood TLS 1.3 egress gateway.
 * Returns non-blocking socket fd (>= 0) on success, -1 on gateway error/non-200
 * (do NOT fall back to curl), or -2 if disabled/unreachable (may fall back). */
static int open_youtube_stream_blood(
    const char *url,
    int timeout_ms,
    int64_t deadline,
    char *seed_buf,
    size_t seed_cap,
    size_t *out_seed_len
) {
    if (out_seed_len) *out_seed_len = 0;
    const char *fetch_addr = tool_get_fetch_addr();
    if (!fetch_addr) return -2;

    int conn_ms = (timeout_ms < 200) ? timeout_ms : 200;
    if (conn_ms < 10) conn_ms = 10;
    int fd = blood_fetch_dial(fetch_addr, conn_ms);
    if (fd < 0) return -2;

    if (blood_fetch_build_and_send(fd, deadline, fetch_addr, "/internal/fetch-stream",
                                   url, "GET", timeout_ms, 3145728u,
                                   kYouTubeChromeUA,
                                   "Accept-Language: en-US,en;q=0.9",
                                   NULL, NULL) != 0) {
        close(fd);
        return -1;
    }

    char hbuf[8192];
    size_t hdr_len = 0, total_read = 0;
    if (blood_fetch_read_headers(fd, deadline, hbuf, sizeof(hbuf), &hdr_len, &total_read) != 0) {
        close(fd);
        return -1;
    }

    int gw_status = 0;
    if (sscanf(hbuf, "HTTP/%*d.%*d %d", &gw_status) != 1 || gw_status != 200) {
        close(fd);
        return -1;
    }
    char up_s[32];
    int up_status = 0;
    if (http_header_get(hbuf, hdr_len, "X-Upstream-Status", up_s, sizeof(up_s)) != 0 ||
        parse_strict_int(up_s, &up_status) != 0 ||
        up_status != 200) {
        close(fd);
        return -1;
    }

    size_t leftover = total_read - hdr_len;
    if (leftover > 0 && seed_buf && seed_cap > 1) {
        size_t copy = (leftover < seed_cap - 1) ? leftover : (seed_cap - 1);
        memcpy(seed_buf, hbuf + hdr_len, copy);
        seed_buf[copy] = '\0';
        if (out_seed_len) *out_seed_len = copy;
    }
    return fd;
}

/* Safe HTTPS GET/POST: prefers loopback Blood TLS 1.3 egress gateway, falling back
 * to fork/execv curl only when the gateway is disabled or unreachable. */
static int https_request_curl_ex(
    const char *url,
    const char *method,
    const char *extra_hdr1,
    const char *extra_hdr2,
    const char *post_body,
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

    if (timeout_ms <= 0 || timeout_ms > 4500) timeout_ms = 4500;

    int brc = https_request_blood_ex(url, method, extra_hdr1, extra_hdr2, post_body,
                                     timeout_ms, max_filesize, out_status,
                                     out_body, out_body_cap);
    if (brc == 0) return 0;
    if (brc == -1) return -1;

    const char *curl_bin = find_curl_bin();
    if (!curl_bin) return -2; /* curl missing on device */

    int max_sec = (timeout_ms + 999) / 1000;
    if (max_sec < 1) max_sec = 1;
    if (max_sec > 5) max_sec = 5;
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
        char *argv[40];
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
        if (method && strcmp(method, "POST") == 0) {
            argv[ai++] = (char *)"-X";
            argv[ai++] = (char *)"POST";
        }
        if (extra_hdr1 && extra_hdr1[0]) {
            argv[ai++] = (char *)"-H";
            argv[ai++] = (char *)extra_hdr1;
        }
        if (extra_hdr2 && extra_hdr2[0]) {
            argv[ai++] = (char *)"-H";
            argv[ai++] = (char *)extra_hdr2;
        }
        if (post_body && post_body[0]) {
            argv[ai++] = (char *)"-d";
            argv[ai++] = (char *)post_body;
        }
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

static int https_get_curl_cap(
    const char *url,
    int timeout_ms,
    size_t max_filesize,
    int *out_status,
    char *out_body,
    size_t out_body_cap
) {
    return https_request_curl_ex(url, "GET", NULL, NULL, NULL, timeout_ms, max_filesize, out_status, out_body, out_body_cap);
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

/* -------------------------------------------------------------------------
 * Safe bounded JSON widget builder & compact text helpers
 * ------------------------------------------------------------------------- */

typedef struct {
    char  *buf;
    size_t cap;
    size_t len;
    int    overflow;
} wbuf_t;

static void wbuf_init(wbuf_t *wb, char *buf, size_t cap) {
    wb->buf = buf;
    wb->cap = cap;
    wb->len = 0;
    wb->overflow = (buf == NULL || cap == 0);
    if (!wb->overflow) wb->buf[0] = '\0';
}

static void wbuf_append_raw(wbuf_t *wb, const char *s) {
    if (wb->overflow || !s) return;
    size_t sl = strlen(s);
    if (wb->len + sl + 1 >= wb->cap) { wb->overflow = 1; return; }
    memcpy(wb->buf + wb->len, s, sl);
    wb->len += sl;
    wb->buf[wb->len] = '\0';
}

static void wbuf_appendf(wbuf_t *wb, const char *fmt, ...) {
    if (wb->overflow) return;
    va_list ap;
    va_start(ap, fmt);
    int n = vsnprintf(wb->buf + wb->len, wb->cap - wb->len, fmt, ap);
    va_end(ap);
    if (n < 0 || (size_t)n >= wb->cap - wb->len) {
        wb->overflow = 1;
        return;
    }
    wb->len += (size_t)n;
}

static void wbuf_append_json_str(wbuf_t *wb, const char *s) {
    if (wb->overflow) return;
    wbuf_append_raw(wb, "\"");
    if (wb->overflow) return;
    if (s && s[0]) {
        size_t avail = wb->cap - wb->len;
        if (avail <= 10) { wb->overflow = 1; return; }
        size_t n = biscuit_json_escape(s, wb->buf + wb->len, avail);
        size_t raw_len = strlen(s);
        if (n < raw_len || n + 8 >= avail) {
            wb->overflow = 1;
            return;
        }
        wb->len += n;
    }
    wbuf_append_raw(wb, "\"");
}

static int is_safe_http_url(const char *u) {
    if (!u || !u[0]) return 0;
    if (strncmp(u, "https://", 8) != 0 && strncmp(u, "http://", 7) != 0) return 0;
    for (const unsigned char *p = (const unsigned char *)u; *p; p++) {
        if (*p <= 0x20u || *p == 0x7Fu) return 0;
    }
    return 1;
}

static void compact_copy_chars(const char *src, char *dst, size_t dst_cap, size_t max_bytes) {
    if (!dst || dst_cap == 0) return;
    dst[0] = '\0';
    if (!src || !src[0]) return;
    size_t lim = max_bytes;
    if (lim == 0 || lim >= dst_cap) lim = dst_cap - 1;
    size_t sl = strlen(src);
    if (sl <= lim) {
        memcpy(dst, src, sl + 1);
        return;
    }
    size_t cut = lim;
    if (cut > 3) cut -= 3;
    while (cut > 0 && ((unsigned char)src[cut] & 0xC0u) == 0x80u) cut--;
    size_t sp = cut;
    while (sp > lim / 2 && src[sp - 1] != ' ') sp--;
    if (sp > lim / 2) cut = sp - 1;
    while (cut > 0 && (src[cut - 1] == ' ' || src[cut - 1] == ',' || src[cut - 1] == ';')) cut--;
    memcpy(dst, src, cut);
    memcpy(dst + cut, "...", 4);
}

static const char *wmo_condition(int code);

int tool_parse_coinbase_spot_ex(
    const char *json,
    const char *sym,
    const char *name,
    const char *today,
    char *out_title,
    size_t title_cap,
    char *out_snippet,
    size_t snip_cap,
    char *out_widget,
    size_t widget_cap
) {
    if (out_widget && widget_cap > 0) out_widget[0] = '\0';
    if (!json || !json[0] || !sym || !name) return -1;
    const char *end = json + strlen(json);
    const char *data = NULL, *data_end = NULL;
    if (json_obj_find_member(json, end, "data", &data, &data_end) != 0 || *data != '{') return -1;
    char amt_s[40];
    if (json_obj_get_str(data, data_end, "amount", amt_s, sizeof(amt_s)) != 0 || !amt_s[0]) return -1;
    char *ae = NULL;
    double price = strtod(amt_s, &ae);
    if (ae == amt_s || !isfinite(price) || price <= 0.0) return -1;

    char pbuf[48], price_disp[52];
    if (price >= 1.0) fmt_money_commas(price, 2, pbuf, sizeof(pbuf));
    else snprintf(pbuf, sizeof(pbuf), "%.4f", price);
    snprintf(price_disp, sizeof(price_disp), "$%s", pbuf);

    if (out_title && title_cap > 0) snprintf(out_title, title_cap, "%s (%s) Price", name, sym);
    if (out_snippet && snip_cap > 0) {
        if (today && today[0]) {
            snprintf(out_snippet, snip_cap, "%s (%s) live spot price: %s USD (as of %s).", name, sym, price_disp, today);
        } else {
            snprintf(out_snippet, snip_cap, "%s (%s) live spot price: %s USD.", name, sym, price_disp);
        }
    }
    if (out_widget && widget_cap > 0) {
        wbuf_t wb;
        wbuf_init(&wb, out_widget, widget_cap);
        wbuf_append_raw(&wb, "{\"type\":\"ticker\",\"symbol\":");
        wbuf_append_json_str(&wb, sym);
        wbuf_append_raw(&wb, ",\"name\":");
        wbuf_append_json_str(&wb, name);
        wbuf_append_raw(&wb, ",\"price\":");
        wbuf_append_json_str(&wb, price_disp);
        wbuf_append_raw(&wb, ",\"change\":\"\",\"change_pct\":\"\",\"prev_close\":\"\",\"source\":\"coinbase\",\"is_crypto\":true}");
        if (wb.overflow) out_widget[0] = '\0';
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
    return tool_parse_coinbase_spot_ex(json, sym, name, today, out_title, title_cap, out_snippet, snip_cap, NULL, 0);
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

static int is_bleed_ignored_word(const char *tok) {
    if (is_search_stopword(tok) || is_search_metadata_word(tok)) return 1;
    static const char *kRel[] = {
        "sure", "really", "true", "right", "verify", "check", "double", "source",
        "mean", "meaning", "definition", "define", "explain", "slang", "urban",
        "actually", "please", "again", "certain", "confirm", "stand",
        "capital", "president", "prime", "minister", "chancellor", "premier",
        "king", "queen", "monarch", "invent", "invented", "inventor",
        "discover", "discovered", "author", "wrote", "director",
        "tallest", "highest", "largest", "biggest", "longest", "oldest",
        "deepest", "fastest", "richest", "smallest", "youngest", "widest",
        "building", "mountain", "city", "river", "lake", "university",
        "country", "world", "earth", "most", "popular", "famous", "common",
        "play", "playing", "song", "songs", "track", "music", "album",
        "video", "videos", "youtube", "watch", "set", "start", "timer", "alarm",
        "minute", "minutes", "second", "seconds", "hour", "hours",
        "best", "top", "good", "great", "near", "nearby", "around", "local",
        "latest", "newest", "recent", "new", "current", "today", "now",
        "show", "find", "search", "lookup", "look", "tell", "give", "get",
        "make", "help", "me", "my", "your", "here",
        NULL
    };
    for (int i = 0; kRel[i]; i++) {
        if (strcasecmp(tok, kRel[i]) == 0) return 1;
    }
    return 0;
}

static int token_has_digit(const char *tok) {
    for (const char *p = tok; p && *p; p++) {
        if (isdigit((unsigned char)*p)) return 1;
    }
    return 0;
}

static void normalize_compound_tech_terms(char *q, size_t cap);

static int query_matches_entity_tok(const char *query, const char *tok) {
    if (wiki_stem_match(query, tok)) return 1;
    if ((strcasecmp(tok, "won") == 0 || strcasecmp(tok, "win") == 0) &&
        (ci_find_word(query, "winner", 0) != NULL || ci_find_word(query, "champion", 0) != NULL ||
         ci_find_word(query, "champions", 0) != NULL || ci_find_word(query, "won", 0) != NULL)) return 1;
    if (strcasecmp(tok, "winner") == 0 &&
        (ci_find_word(query, "won", 0) != NULL || ci_find_word(query, "champion", 0) != NULL)) return 1;
    if (strcasecmp(tok, "los") == 0 || strcasecmp(tok, "angeles") == 0) {
        if (ci_find_word(query, "la", 0) != NULL) return 1;
    }
    if (strcasecmp(tok, "la") == 0 && ci_strstr(query, "los angeles") != NULL) return 1;
    if (strcasecmp(tok, "new") == 0 || strcasecmp(tok, "york") == 0) {
        if (ci_find_word(query, "nyc", 0) != NULL || ci_find_word(query, "ny", 0) != NULL) return 1;
    }
    if ((strcasecmp(tok, "nyc") == 0 || strcasecmp(tok, "ny") == 0) &&
        ci_strstr(query, "new york") != NULL) return 1;
    if (strcasecmp(tok, "san") == 0 || strcasecmp(tok, "francisco") == 0) {
        if (ci_find_word(query, "sf", 0) != NULL) return 1;
    }
    if (strcasecmp(tok, "sf") == 0 && ci_strstr(query, "san francisco") != NULL) return 1;
    if ((strcasecmp(tok, "us") == 0 || strcasecmp(tok, "usa") == 0 || strcasecmp(tok, "american") == 0) &&
        ci_strstr(query, "united states") != NULL) return 1;
    if ((strcasecmp(tok, "united") == 0 || strcasecmp(tok, "states") == 0) &&
        (ci_find_word(query, "us", 0) != NULL || ci_find_word(query, "usa", 0) != NULL)) return 1;
    if ((strcasecmp(tok, "uk") == 0 || strcasecmp(tok, "british") == 0) &&
        ci_strstr(query, "united kingdom") != NULL) return 1;
    if ((strcasecmp(tok, "united") == 0 || strcasecmp(tok, "kingdom") == 0) &&
        ci_find_word(query, "uk", 0) != NULL) return 1;
    return 0;
}

static int guard_cross_turn_entity_bleed(const char *prompt, const char *query, char *out, size_t out_cap) {
    char yt_term[160];
    int yt_matched = tool_match_youtube_query(prompt, yt_term, sizeof(yt_term));
    char target[192];
    if (yt_matched && yt_term[0]) {
        /* If the LLM itself passed the raw verbose YouTube request, strip it down to yt_term. */
        char q_yt[160];
        if (tool_match_youtube_query(query, q_yt, sizeof(q_yt)) && q_yt[0]) {
            int n = snprintf(out, out_cap, "%s", q_yt);
            return (n > 0 && (size_t)n < out_cap) ? 1 : 0;
        }
        snprintf(target, sizeof(target), "%s", yt_term);
    } else {
        snprintf(target, sizeof(target), "%s", prompt);
    }

    char pbuf[192];
    if (tool_sanitize_search_query(target, pbuf, sizeof(pbuf)) != 0) return 0;
    normalize_compound_tech_terms(pbuf, sizeof(pbuf));

    char ptoks[12][40];
    int ntok = 0, has_num = 0;
    for (char *s = pbuf; *s && ntok < 12; ) {
        while (*s && !isalnum((unsigned char)*s)) s++;
        if (!*s) break;
        char *ws = s;
        while (*s && isalnum((unsigned char)*s)) s++;
        char sv = *s;
        *s = '\0';
        size_t wl = strlen(ws);
        int is_num = token_has_digit(ws);
        if ((wl >= 2 || is_num) && !is_bleed_ignored_word(ws)) {
            int dup = 0;
            for (int j = 0; j < ntok; j++) {
                if (strcasecmp(ptoks[j], ws) == 0) { dup = 1; break; }
            }
            if (!dup) {
                snprintf(ptoks[ntok], sizeof(ptoks[ntok]), "%s", ws);
                ntok++;
                if (is_num) has_num = 1;
            }
        }
        *s = sv;
    }

    /* Only enforce on standalone factual/entity queries (not tiny follow-ups like "are you sure?").
     * When prompt is a matched YouTube search request, yt_term is already the extracted topic (so even 1 token counts). */
    if (ntok == 0 || (!yt_matched && ntok < 2 && !(ntok == 1 && has_num))) return 0;

    int dropped = 0;
    for (int i = 0; i < ntok; i++) {
        if (!query_matches_entity_tok(query, ptoks[i])) {
            dropped = 1;
            break;
        }
    }
    if (!dropped) return 0;

    char clean_q[160];
    if (yt_matched && yt_term[0]) {
        snprintf(clean_q, sizeof(clean_q), "%s", yt_term);
    } else if (tool_extract_search_query(prompt, clean_q, sizeof(clean_q)) != 0 || !clean_q[0]) {
        if (tool_sanitize_search_query(prompt, clean_q, sizeof(clean_q)) != 0) return 0;
    }
    int n = snprintf(out, out_cap, "%s", clean_q);
    return (n > 0 && (size_t)n < out_cap) ? 1 : 0;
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
    if (!has_def_intent) {
        return guard_cross_turn_entity_bleed(prompt, p, out, out_cap);
    }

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

static int is_generic_meta_title(const char *title) {
    if (!title || !title[0]) return 0;
    static const char *kMetaTitles[] = {
        "release date", "launch date", "price", "height", "population",
        "birth date", "birthdate", "date of birth", "specs", "specifications", NULL
    };
    for (int i = 0; kMetaTitles[i]; i++) {
        if (strcasecmp(title, kMetaTitles[i]) == 0) return 1;
    }
    return 0;
}

static int query_has_entity_or_model(const char *query) {
    if (!query || !query[0]) return 0;
    char qbuf[160];
    snprintf(qbuf, sizeof(qbuf), "%s", query);
    for (char *p = qbuf; *p; ) {
        while (*p && !isalnum((unsigned char)*p)) p++;
        if (!*p) break;
        char *ws = p;
        while (*p && isalnum((unsigned char)*p)) p++;
        char sv = *p;
        *p = '\0';
        if (token_has_digit(ws) || (strlen(ws) >= 2 && !is_search_stopword(ws) && !is_search_metadata_word(ws) && strcasecmp(ws, "price") != 0)) {
            *p = sv;
            return 1;
        }
        *p = sv;
    }
    return 0;
}

static int is_numeric_fact_query(const char *query) {
    if (!query || !query[0]) return 0;
    static const char *kNumWords[] = {
        "height", "deep", "long", "wide", "weight", "price",
        "release", "released", "when", "born", "population", "distance", NULL
    };
    for (int i = 0; kNumWords[i]; i++) {
        if (ci_find_word(query, kNumWords[i], 0) != NULL) return 1;
    }
    return (ci_strstr(query, "how tall") != NULL ||
            ci_strstr(query, "how old") != NULL ||
            ci_strstr(query, "how far") != NULL ||
            ci_strstr(query, "how many") != NULL ||
            ci_strstr(query, "come out") != NULL ||
            ci_strstr(query, "came out") != NULL);
}

static int is_release_date_query(const char *query) {
    if (!query || !query[0]) return 0;
    return (ci_find_word(query, "release", 1) != NULL ||
            ci_find_word(query, "released", 0) != NULL ||
            ci_find_word(query, "launch", 1) != NULL ||
            ci_find_word(query, "launched", 0) != NULL ||
            ci_find_word(query, "when", 0) != NULL ||
            ci_strstr(query, "come out") != NULL ||
            ci_strstr(query, "came out") != NULL);
}

static int snippet_has_digit(const char *snip) {
    for (const char *p = snip; p && *p; p++) {
        if (isdigit((unsigned char)*p)) return 1;
    }
    return 0;
}

static int snippet_has_year(const char *snip) {
    for (const char *p = snip; p && *p; ) {
        if (isdigit((unsigned char)*p)) {
            int left_ok = (p == snip || !isalnum((unsigned char)p[-1]));
            int len = 0;
            while (isdigit((unsigned char)p[len])) len++;
            int right_ok = !isalnum((unsigned char)p[len]);
            if (left_ok && right_ok && len == 4) {
                int y = (p[0] - '0') * 1000 + (p[1] - '0') * 100 + (p[2] - '0') * 10 + (p[3] - '0');
                if (y >= 1800 && y <= 2199) return 1;
            }
            p += len;
        } else {
            p++;
        }
    }
    return 0;
}

static int is_truncated_grokipedia_snippet(const char *snip) {
    if (!snip || !snip[0]) return 1;
    size_t len = strlen(snip);
    while (len > 0 && isspace((unsigned char)snip[len - 1])) len--;
    if (len == 0) return 1;

    /* Reject ellipses indicating cut-off fragments. */
    if (len >= 3 && strncmp(snip + len - 3, "...", 3) == 0) return 1;
    if (len >= 3 && (unsigned char)snip[len - 3] == 0xE2u &&
        (unsigned char)snip[len - 2] == 0x80u && (unsigned char)snip[len - 1] == 0xA6u) {
        return 1;
    }

    char last = snip[len - 1];
    int ends_term = (last == '.' || last == '!' || last == '?' || last == ')' || last == '"' || last == '\'');
    if (!ends_term && len >= 3 && (unsigned char)snip[len - 3] == 0xE2u &&
        (unsigned char)snip[len - 2] == 0x80u &&
        ((unsigned char)snip[len - 1] == 0x99u || (unsigned char)snip[len - 1] == 0x9Du)) {
        ends_term = 1;
    }
    if (!ends_term) return 1;

    /* Check the final word (ignoring trailing punctuation) for dangling clauses. */
    size_t wend = len;
    while (wend > 0 && !isalnum((unsigned char)snip[wend - 1])) wend--;
    size_t wstart = wend;
    while (wstart > 0 && isalpha((unsigned char)snip[wstart - 1])) wstart--;
    if (wstart < wend && (wend - wstart) < 24) {
        char last_w[24];
        size_t wl = wend - wstart;
        memcpy(last_w, snip + wstart, wl);
        last_w[wl] = '\0';
        static const char *kDangling[] = {
            "incorporating", "including", "comprising", "featuring",
            "and", "or", "of", "the", "in", "to", "with", "for",
            "by", "as", "is", "was", "are", NULL
        };
        for (int i = 0; kDangling[i]; i++) {
            if (strcasecmp(last_w, kDangling[i]) == 0) return 1;
        }
    }
    return 0;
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
    int q_has_entity = query_has_entity_or_model(query);
    int q_is_numeric = is_numeric_fact_query(query);
    int q_is_release = is_release_date_query(query);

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

        /* Reject truncated mid-clause fragments and generic meta-articles for named entities. */
        if (is_truncated_grokipedia_snippet(csnip)) { p = oe; continue; }
        if (q_has_entity && is_generic_meta_title(ctitle)) { p = oe; continue; }
        if (q_is_numeric && !snippet_has_digit(csnip)) { p = oe; continue; }
        if (q_is_release && !snippet_has_year(csnip)) { p = oe; continue; }

        int sc = score_wiki_search_hit(query, ctitle, csnip);
        if (sc > 0 && ctitle[0]) {
            if (strncasecmp(ctitle, "List of ", 8) == 0 && query) {
                if (is_superlative_query(query)) {
                    /* Require a non-superlative subject noun from the query in the "List of ..." title
                     * (keeps "List of tallest buildings in Los Angeles", rejects "List of awards ..."). */
                    char qtmp[160];
                    snprintf(qtmp, sizeof(qtmp), "%s", query);
                    int subj_hit = 0;
                    for (char *qp = qtmp; *qp; ) {
                        while (*qp && !isalnum((unsigned char)*qp)) qp++;
                        if (!*qp) break;
                        char *qs = qp;
                        while (*qp && isalnum((unsigned char)*qp)) qp++;
                        char sv = *qp;
                        *qp = '\0';
                        if (strlen(qs) >= 3 && !is_search_stopword(qs) &&
                            strcasecmp(qs, "most") != 0 && strcasecmp(qs, "popular") != 0 &&
                            strcasecmp(qs, "famous") != 0 && strcasecmp(qs, "common") != 0 &&
                            strcasecmp(qs, "world") != 0 && strcasecmp(qs, "earth") != 0 &&
                            strcasecmp(qs, "tallest") != 0 && strcasecmp(qs, "highest") != 0 &&
                            strcasecmp(qs, "largest") != 0 && strcasecmp(qs, "biggest") != 0 &&
                            strcasecmp(qs, "longest") != 0 && strcasecmp(qs, "oldest") != 0 &&
                            strcasecmp(qs, "deepest") != 0 && strcasecmp(qs, "fastest") != 0 &&
                            strcasecmp(qs, "richest") != 0 && strcasecmp(qs, "smallest") != 0 &&
                            ci_find_word(ctitle, qs, 1) != NULL) {
                            subj_hit = 1;
                            *qp = sv;
                            break;
                        }
                        *qp = sv;
                    }
                    if (!subj_hit) sc = -1;
                } else if (ci_strstr(query, "list of") == NULL &&
                           ci_find_word(query, "list", 0) == NULL) {
                    sc -= 12;
                }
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
    char enc[256], url[448];
    tool_url_encode(place, enc, sizeof(enc));
    snprintf(url, sizeof(url), "https://geocoding-api.open-meteo.com/v1/search?name=%s&count=1&format=json", enc);
    int status = 0;
    if (https_get_curl_cap(url, timeout_ms, resp_cap > 64u ? resp_cap - 64u : resp_cap,
                           &status, resp, resp_cap) != 0 || status != 200) {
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

    char qid[24], label[128];
    qid[0] = label[0] = '\0';
    const char *prop = NULL;
    const char *office_role = "Leader";

    char url[640];
    int status = 0;
    int rc = 0;
    int64_t rem = 0;
    int step_ms = 0;

    if (kind == WD_KIND_OFFICEHOLDER) {
        char country[96];
        if (tool_match_officeholder_query(qclean, country, sizeof(country), qid, sizeof(qid),
                                          &prop, &office_role) != 1) {
            return 0;
        }
        snprintf(label, sizeof(label), "%s", country);
        if (!qid[0]) {
            rem = deadline - tools_now_ms();
            if (rem < 400) return 0;
            step_ms = (int)(rem < 1100 ? rem : 1100);
            char enc[256];
            tool_url_encode(country, enc, sizeof(enc));
            snprintf(url, sizeof(url),
                     "https://www.wikidata.org/w/api.php?action=wbsearchentities&search=%s&language=en&limit=5&format=json",
                     enc);
            rc = https_get_curl(url, step_ms, &status, resp, resp_cap);
            if (rc == -2) return -2;
            if (rc != 0 || status != 200) return 0;
            if (tool_parse_wikidata_search(resp, country, (int)WD_KIND_OFFICEHOLDER,
                                           qid, sizeof(qid), label, sizeof(label)) != 0) {
                return 0;
            }
        }
    } else {
        char entity[96];
        if (tool_extract_entity_candidate(qclean, entity, sizeof(entity)) != 0) return 0;

        rem = deadline - tools_now_ms();
        if (rem < 400) return 0;
        step_ms = (int)(rem < 1100 ? rem : 1100);

        char enc[256];
        tool_url_encode(entity, enc, sizeof(enc));
        snprintf(url, sizeof(url),
                 "https://www.wikidata.org/w/api.php?action=wbsearchentities&search=%s&language=en&limit=5&format=json",
                 enc);
        status = 0;
        rc = https_get_curl(url, step_ms, &status, resp, resp_cap);
        if (rc == -2) return -2;
        if (rc != 0 || status != 200) return 0;

        if (tool_parse_wikidata_search(resp, qclean, (int)kind, qid, sizeof(qid), label, sizeof(label)) != 0) {
            return 0;
        }
        prop = (kind == WD_KIND_CEO) ? "P169" :
               (kind == WD_KIND_FOUNDER) ? "P112" :
               (kind == WD_KIND_POPULATION) ? "P1082" :
               (kind == WD_KIND_CAPITAL) ? "P36" : "P569";
    }

    rem = deadline - tools_now_ms();
    if (rem < 350) return 0;
    step_ms = (int)(rem < 1700 ? rem : 1700);

    snprintf(url, sizeof(url),
             "https://www.wikidata.org/w/api.php?action=wbgetclaims&entity=%s&property=%s&format=json",
             qid, prop);
    status = 0;
    rc = https_get_curl_cap(url, step_ms, resp_cap - 64u, &status, resp, resp_cap);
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

    /* Officeholder (P35/P6): strictly exclude any claim with P582 end time. */
    char tqids[4][24];
    int tcnt = 0;
    if (kind == WD_KIND_OFFICEHOLDER) {
        if (tool_parse_wikidata_active_officeholder(resp, prop, tqids[0], sizeof(tqids[0])) != 0) {
            return 0;
        }
        tcnt = 1;
    } else {
        /* CEO (P169), Founder (P112), or Capital (P36): resolve target Q-ID label(s). */
        int max_q = (kind == WD_KIND_CEO || kind == WD_KIND_CAPITAL) ? 1 : 4;
        if (tool_parse_wikidata_claims_qids(resp, prop, max_q, tqids, &tcnt) != 0 || tcnt <= 0) {
            return 0;
        }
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
            size_t nl = strlen(names[0]);
            const char *endp = (nl > 0 && names[0][nl - 1] == '.') ? "" : ".";
            snprintf(out_snippet, snip_cap, "%s (%s): Capital is %s%s", label, qid, names[0], endp);
        } else if (kind == WD_KIND_OFFICEHOLDER) {
            snprintf(out_snippet, snip_cap, "%s (%s): Current %s is %s (as of %s).",
                     label, qid, office_role, names[0], today);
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

/* -------------------------------------------------------------------------
 * Phase A Zero-Key Live Capabilities & Deterministic Grounding
 * ------------------------------------------------------------------------- */

/* Hardware/ring multi-intent guard so fast-paths never steal chained turns
 * like "set the ring green if BTC is up". */
int tool_has_hardware_ring_intent(const char *query) {
    if (!query || !query[0]) return 0;
    static const char *kDirect[] = {
        "set the ring", "set ring", "turn the ring", "turn ring",
        "change the ring", "change ring", "make the ring", "make ring",
        "flash the ring", "flash ring", "pulse the ring", "pulse ring",
        "blink the ring", "blink ring", "ring light", "light ring",
        "set the led", "set led", "turn the led", "turn led",
        "set the light", "turn the light", "flash the light",
        "device status", "cpu temp", "led ring",
        NULL
    };
    for (int i = 0; kDirect[i]; i++) {
        if (ci_strstr(query, kDirect[i]) != NULL) return 1;
    }
    int has_act = (ci_find_word(query, "set", 0) != NULL ||
                   ci_find_word(query, "turn", 0) != NULL ||
                   ci_find_word(query, "change", 0) != NULL ||
                   ci_find_word(query, "flash", 0) != NULL ||
                   ci_find_word(query, "blink", 0) != NULL ||
                   ci_find_word(query, "pulse", 0) != NULL ||
                   ci_find_word(query, "make", 0) != NULL);
    if (has_act && (ci_find_word(query, "ring", 0) != NULL ||
                    ci_find_word(query, "led", 0) != NULL ||
                    ci_find_word(query, "leds", 0) != NULL ||
                    ci_find_word(query, "light", 0) != NULL ||
                    ci_find_word(query, "lights", 0) != NULL)) {
        return 1;
    }
    return 0;
}

/* --- A1. Live Stocks / ETFs / Indices (Yahoo Finance Chart API) --- */

static int is_stock_stopword(const char *w) {
    static const char *kStop[] = {
        "a", "an", "the", "is", "are", "my", "our", "your", "this", "that",
        "what", "whats", "how", "why", "who", "when", "where", "buy", "sell",
        "best", "top", "good", "bad", "new", "old", "big", "hot", "tech",
        "ai", "us", "uk", "eu", "api", "for", "and", "or", "in", "on", "of",
        "to", "at", "by", "from", "with", "today", "now", "live", "price",
        "stock", "stocks", "share", "shares", "etf", "index", "fund",
        "btc", "eth", "sol", "doge", "xrp", "ada", "ltc", "crypto", "market",
        NULL
    };
    for (int i = 0; kStop[i]; i++) {
        if (strcasecmp(w, kStop[i]) == 0) return 1;
    }
    return 0;
}

int tool_match_stock_query(const char *query, char out_sym[16], char out_name[32]) {
    if (out_sym) out_sym[0] = '\0';
    if (out_name) out_name[0] = '\0';
    if (!query || !query[0]) return 0;

    /* 1. Explicit $TICKER (e.g. "$NVDA", "$BRK.B") — ignore dollar amounts like "$100". */
    for (const char *p = query; *p; p++) {
        if (*p == '$' && isalpha((unsigned char)p[1])) {
            char sym[16];
            size_t len = 0;
            const char *q = p + 1;
            while (*q && (isalpha((unsigned char)*q) || *q == '.' || *q == '-') && len < 8) {
                char c = (*q == '.') ? '-' : (char)toupper((unsigned char)*q);
                sym[len++] = c;
                q++;
            }
            sym[len] = '\0';
            int end_ok = (!*q || !isalnum((unsigned char)*q));
            if (end_ok && len >= 1 && len <= 6 &&
                strcmp(sym, "BTC") != 0 && strcmp(sym, "ETH") != 0 &&
                strcmp(sym, "SOL") != 0 && strcmp(sym, "DOGE") != 0 &&
                strcmp(sym, "XRP") != 0 && strcmp(sym, "ADA") != 0 &&
                strcmp(sym, "LTC") != 0 && strcmp(sym, "USD") != 0 &&
                strcmp(sym, "EUR") != 0 && strcmp(sym, "GBP") != 0 &&
                strcmp(sym, "JPY") != 0) {
                if (out_sym) snprintf(out_sym, 16, "%s", sym);
                if (out_name) snprintf(out_name, 32, "%s", sym);
                return 1;
            }
        }
    }

    int share_non_stock = (
        ci_strstr(query, "market share") != NULL ||
        ci_strstr(query, "share photos") != NULL ||
        ci_strstr(query, "share files") != NULL ||
        ci_strstr(query, "share a ") != NULL ||
        ci_strstr(query, "share my ") != NULL ||
        ci_strstr(query, "share with ") != NULL ||
        ci_strstr(query, "how to share") != NULL ||
        ci_strstr(query, "how do i share") != NULL
    );
    int has_share_fin = (ci_find_word(query, "share", 1) != NULL) && !share_non_stock &&
                        (ci_find_word(query, "price", 0) != NULL ||
                         ci_find_word(query, "stock", 1) != NULL ||
                         ci_find_word(query, "ticker", 0) != NULL ||
                         ci_find_word(query, "quote", 0) != NULL ||
                         ci_find_word(query, "trading", 0) != NULL ||
                         ci_find_word(query, "worth", 0) != NULL ||
                         ci_strstr(query, "per share") != NULL ||
                         ci_find_word(query, "shares", 0) != NULL);
    int has_fin = (
        ci_find_word(query, "stock", 1) != NULL ||
        has_share_fin ||
        ci_find_word(query, "price", 0) != NULL ||
        ci_find_word(query, "ticker", 0) != NULL ||
        ci_find_word(query, "quote", 0) != NULL ||
        ci_find_word(query, "etf", 0) != NULL ||
        ci_find_word(query, "index", 0) != NULL ||
        ci_find_word(query, "trading", 0) != NULL ||
        ci_find_word(query, "worth", 0) != NULL ||
        ci_strstr(query, "market cap") != NULL ||
        ci_strstr(query, "how is") != NULL ||
        ci_strstr(query, "closed at") != NULL ||
        ci_strstr(query, "up today") != NULL ||
        ci_strstr(query, "down today") != NULL
    );
    int strong_fin = (
        ci_find_word(query, "stock", 1) != NULL ||
        has_share_fin ||
        ci_find_word(query, "price", 0) != NULL ||
        ci_find_word(query, "ticker", 0) != NULL ||
        ci_find_word(query, "quote", 0) != NULL ||
        ci_find_word(query, "etf", 0) != NULL ||
        ci_find_word(query, "trading", 0) != NULL ||
        ci_strstr(query, "closed at") != NULL ||
        ci_strstr(query, "up today") != NULL ||
        ci_strstr(query, "down today") != NULL
    );

    static const struct {
        const char *kw;
        const char *sym;
        const char *name;
        int         require_strong; /* 1 for ambiguous English words (apple, meta, gold, visa) */
        int         phrase;         /* 1 for multi-word / punctuation match */
    } kStocks[] = {
        {"s&p 500", "^GSPC", "S&P 500", 0, 1},
        {"s&p500", "^GSPC", "S&P 500", 0, 1},
        {"sp500", "^GSPC", "S&P 500", 0, 0},
        {"dow jones", "^DJI", "Dow Jones", 0, 1},
        {"russell 2000", "^RUT", "Russell 2000", 0, 1},
        {"nasdaq", "^IXIC", "Nasdaq Composite", 0, 0},
        {"vix", "^VIX", "CBOE VIX", 0, 0},
        {"spy", "SPY", "SPDR S&P 500 ETF", 0, 0},
        {"qqq", "QQQ", "Invesco QQQ ETF", 0, 0},
        {"dia", "DIA", "SPDR Dow Jones ETF", 0, 0},
        {"iwm", "IWM", "iShares Russell 2000 ETF", 0, 0},
        {"gld", "GLD", "SPDR Gold Shares", 0, 0},
        {"nvda", "NVDA", "Nvidia", 0, 0},
        {"nvidia", "NVDA", "Nvidia", 1, 0},
        {"aapl", "AAPL", "Apple", 0, 0},
        {"apple", "AAPL", "Apple", 1, 0},
        {"msft", "MSFT", "Microsoft", 0, 0},
        {"microsoft", "MSFT", "Microsoft", 1, 0},
        {"googl", "GOOGL", "Alphabet", 0, 0},
        {"goog", "GOOG", "Alphabet", 0, 0},
        {"alphabet", "GOOGL", "Alphabet", 1, 0},
        {"google", "GOOGL", "Alphabet", 1, 0},
        {"amzn", "AMZN", "Amazon", 0, 0},
        {"amazon", "AMZN", "Amazon", 1, 0},
        {"meta", "META", "Meta Platforms", 1, 0},
        {"tsla", "TSLA", "Tesla", 0, 0},
        {"tesla", "TSLA", "Tesla", 1, 0},
        {"amd", "AMD", "AMD", 1, 0},
        {"nflx", "NFLX", "Netflix", 0, 0},
        {"netflix", "NFLX", "Netflix", 1, 0},
        {"intc", "INTC", "Intel", 0, 0},
        {"intel", "INTC", "Intel", 1, 0},
        {"avgo", "AVGO", "Broadcom", 0, 0},
        {"broadcom", "AVGO", "Broadcom", 1, 0},
        {"tsmc", "TSM", "TSMC", 1, 0},
        {"tsm", "TSM", "TSMC", 0, 0},
        {"pltr", "PLTR", "Palantir", 0, 0},
        {"palantir", "PLTR", "Palantir", 1, 0},
        {"coinbase", "COIN", "Coinbase", 1, 0},
        {"coin", "COIN", "Coinbase", 1, 0},
        {"jpmorgan", "JPM", "JPMorgan Chase", 1, 0},
        {"jpm", "JPM", "JPMorgan Chase", 0, 0},
        {"berkshire", "BRK-B", "Berkshire Hathaway", 1, 0},
        {"disney", "DIS", "Disney", 1, 0},
        {"visa", "V", "Visa", 1, 0},
        {"gold", "GLD", "SPDR Gold Shares", 1, 0},
        {"dow", "^DJI", "Dow Jones", 1, 0},
        {NULL, NULL, NULL, 0, 0}
    };

    if (has_fin || ci_strstr(query, "today") != NULL) {
        for (int i = 0; kStocks[i].kw; i++) {
            int matched = kStocks[i].phrase
                ? (ci_strstr(query, kStocks[i].kw) != NULL)
                : (ci_find_word(query, kStocks[i].kw, 0) != NULL);
            if (!matched) continue;
            if (kStocks[i].require_strong && !strong_fin) continue;
            if (!kStocks[i].require_strong && !has_fin && !kStocks[i].phrase &&
                strcmp(kStocks[i].kw, "spy") != 0 && strcmp(kStocks[i].kw, "qqq") != 0 &&
                strcmp(kStocks[i].kw, "nasdaq") != 0 && strcmp(kStocks[i].kw, "nvda") != 0 &&
                strcmp(kStocks[i].kw, "tsla") != 0 && strcmp(kStocks[i].kw, "aapl") != 0 &&
                strcmp(kStocks[i].kw, "msft") != 0) {
                continue;
            }
            /* Do not hijack "gold price" if user asks "how much is gold" with unit? Still GLD is ok for price. */
            if (out_sym) snprintf(out_sym, 16, "%s", kStocks[i].sym);
            if (out_name) snprintf(out_name, 32, "%s", kStocks[i].name);
            return 1;
        }
    }

    /* 2. Generic "<TICKER> stock [price]" / "<TICKER> share price" / "<TICKER> etf". */
    const char *markers[] = {"stock", "share", "shares", "etf", NULL};
    for (int m = 0; markers[m]; m++) {
        if ((strcmp(markers[m], "share") == 0 || strcmp(markers[m], "shares") == 0) &&
            !has_share_fin) {
            continue;
        }
        const char *hit = ci_find_word(query, markers[m], 0);
        if (!hit) continue;
        /* Look at the token immediately before the marker. */
        const char *end = hit;
        while (end > query && isspace((unsigned char)end[-1])) end--;
        const char *start = end;
        while (start > query && (isalpha((unsigned char)start[-1]) || start[-1] == '.' || start[-1] == '-')) {
            start--;
        }
        size_t len = (size_t)(end - start);
        if (len >= 1 && len <= 6) {
            char tok[16];
            for (size_t k = 0; k < len; k++) {
                tok[k] = (start[k] == '.') ? '-' : (char)toupper((unsigned char)start[k]);
            }
            tok[len] = '\0';
            if (!is_stock_stopword(tok)) {
                if (out_sym) snprintf(out_sym, 16, "%s", tok);
                if (out_name) snprintf(out_name, 32, "%s", tok);
                return 1;
            }
        }
    }
    return 0;
}

int tool_parse_yahoo_chart_ex(
    const char *json,
    const char *fallback_sym,
    const char *fallback_name,
    const char *today,
    char *out_title,
    size_t title_cap,
    char *out_snippet,
    size_t snip_cap,
    char *out_widget,
    size_t widget_cap
) {
    if (out_title && title_cap > 0) out_title[0] = '\0';
    if (out_snippet && snip_cap > 0) out_snippet[0] = '\0';
    if (out_widget && widget_cap > 0) out_widget[0] = '\0';
    if (!json || !json[0]) return -1;

    const char *end = json + strlen(json);
    const char *chart = NULL, *chart_end = NULL;
    if (json_obj_find_member(json, end, "chart", &chart, &chart_end) != 0 || *chart != '{') return -1;
    const char *res = NULL, *res_end = NULL;
    if (json_obj_find_member(chart, chart_end, "result", &res, &res_end) != 0 || *res != '[') return -1;
    const char *p = res + 1;
    skip_ws_end(&p, res_end);
    if (p >= res_end || *p != '{') return -1;
    const char *r0_end = json_skip_value(p, res_end);
    if (!r0_end) return -1;
    const char *meta = NULL, *meta_end = NULL;
    if (json_obj_find_member(p, r0_end, "meta", &meta, &meta_end) != 0 || *meta != '{') return -1;

    double price = 0.0, prev = 0.0, pct = 0.0;
    if (json_obj_get_num(meta, meta_end, "regularMarketPrice", &price) != 0 || price <= 0.0) return -1;
    int has_prev = (json_obj_get_num(meta, meta_end, "chartPreviousClose", &prev) == 0 && prev > 0.0);
    if (!has_prev) has_prev = (json_obj_get_num(meta, meta_end, "previousClose", &prev) == 0 && prev > 0.0);
    int has_pct = (json_obj_get_num(meta, meta_end, "regularMarketChangePercent", &pct) == 0);

    char sym[24], name[96], ccy[12], mstate[24];
    sym[0] = name[0] = ccy[0] = mstate[0] = '\0';
    json_obj_get_str(meta, meta_end, "symbol", sym, sizeof(sym));
    if (json_obj_get_str(meta, meta_end, "shortName", name, sizeof(name)) != 0 || !name[0]) {
        json_obj_get_str(meta, meta_end, "longName", name, sizeof(name));
    }
    json_obj_get_str(meta, meta_end, "currency", ccy, sizeof(ccy));
    json_obj_get_str(meta, meta_end, "marketState", mstate, sizeof(mstate));

    if (!sym[0] && fallback_sym) snprintf(sym, sizeof(sym), "%s", fallback_sym);
    if (!name[0] && fallback_name) snprintf(name, sizeof(name), "%s", fallback_name);
    if (!ccy[0]) snprintf(ccy, sizeof(ccy), "USD");

    /* 1. For INDEX (e.g. ^GSPC, ^IXIC, ^DJI), omit '$' and currency suffix. */
    char itype[24];
    itype[0] = '\0';
    json_obj_get_str(meta, meta_end, "instrumentType", itype, sizeof(itype));
    int is_index = (strcasecmp(itype, "INDEX") == 0 || sym[0] == '^');

    const char *csign = (!is_index && strcmp(ccy, "USD") == 0) ? "$" : "";
    const char *ccy_sfx = is_index ? "" : ccy;
    const char *ccy_sp = is_index ? "" : " ";
    char pbuf[32], prevbuf[32], dbuf[32];
    char w_price[40], w_chg[40], w_pct[24], w_prev[40];
    w_chg[0] = w_pct[0] = w_prev[0] = '\0';
    fmt_money_commas(price, 2, pbuf, sizeof(pbuf));
    snprintf(w_price, sizeof(w_price), "%s%s", csign, pbuf);

    char chg[96];
    chg[0] = '\0';
    if (has_prev) {
        double diff = price - prev;
        if (!has_pct) pct = (diff / prev) * 100.0;
        fmt_money_commas(fabs(diff), 2, dbuf, sizeof(dbuf));
        fmt_money_commas(prev, 2, prevbuf, sizeof(prevbuf));
        snprintf(w_chg, sizeof(w_chg), "%s%s%s", (diff >= 0.0) ? "+" : "-", csign, dbuf);
        snprintf(w_pct, sizeof(w_pct), "%+.2f%%", pct);
        snprintf(w_prev, sizeof(w_prev), "%s%s", csign, prevbuf);
        snprintf(chg, sizeof(chg), ", %s (%s) vs prev close %s", w_chg, w_pct, w_prev);
    } else if (has_pct) {
        snprintf(w_pct, sizeof(w_pct), "%+.2f%%", pct);
        snprintf(chg, sizeof(chg), " (%s)", w_pct);
    }

    char state_s[40];
    state_s[0] = '\0';
    if (mstate[0]) snprintf(state_s, sizeof(state_s), " [%s]", mstate);

    if (out_title && title_cap > 0) {
        if (name[0] && strcasecmp(name, sym) != 0) snprintf(out_title, title_cap, "%s (%s)", name, sym);
        else snprintf(out_title, title_cap, "%s", sym);
    }
    if (out_snippet && snip_cap > 0) {
        if (name[0] && strcasecmp(name, sym) != 0) {
            snprintf(out_snippet, snip_cap, "%s (%s): %s%s%s%s%s%s%s%s.",
                     sym, name, csign, pbuf, ccy_sp, ccy_sfx, chg,
                     (today && today[0]) ? " as of " : "",
                     (today && today[0]) ? today : "",
                     state_s);
        } else {
            snprintf(out_snippet, snip_cap, "%s: %s%s%s%s%s%s%s%s.",
                     sym, csign, pbuf, ccy_sp, ccy_sfx, chg,
                     (today && today[0]) ? " as of " : "",
                     (today && today[0]) ? today : "",
                     state_s);
        }
    }
    if (out_widget && widget_cap > 0) {
        wbuf_t wb;
        wbuf_init(&wb, out_widget, widget_cap);
        wbuf_append_raw(&wb, "{\"type\":\"ticker\",\"symbol\":");
        wbuf_append_json_str(&wb, sym);
        wbuf_append_raw(&wb, ",\"name\":");
        wbuf_append_json_str(&wb, name[0] ? name : sym);
        wbuf_append_raw(&wb, ",\"price\":");
        wbuf_append_json_str(&wb, w_price);
        wbuf_append_raw(&wb, ",\"change\":");
        wbuf_append_json_str(&wb, w_chg);
        wbuf_append_raw(&wb, ",\"change_pct\":");
        wbuf_append_json_str(&wb, w_pct);
        wbuf_append_raw(&wb, ",\"prev_close\":");
        wbuf_append_json_str(&wb, w_prev);
        wbuf_append_raw(&wb, ",\"source\":\"yahoo_finance\",\"is_crypto\":false}");
        if (wb.overflow) out_widget[0] = '\0';
    }
    return 0;
}

int tool_parse_yahoo_chart(
    const char *json,
    const char *fallback_sym,
    const char *fallback_name,
    const char *today,
    char *out_title,
    size_t title_cap,
    char *out_snippet,
    size_t snip_cap
) {
    return tool_parse_yahoo_chart_ex(json, fallback_sym, fallback_name, today,
                                     out_title, title_cap, out_snippet, snip_cap, NULL, 0);
}

static int try_yahoo_stock(
    const char *sym,
    const char *name,
    const char *today,
    int timeout_ms,
    char *resp,
    size_t resp_cap,
    char *out_source,
    size_t src_cap,
    char *out_title,
    size_t title_cap,
    char *out_snippet,
    size_t snip_cap,
    char *out_widget,
    size_t widget_cap
) {
    char senc[48], url[256];
    tool_url_encode(sym, senc, sizeof(senc));
    snprintf(url, sizeof(url), "https://query1.finance.yahoo.com/v8/finance/chart/%s?range=1d&interval=1d", senc);
    int status = 0;
    int rc = https_get_curl(url, timeout_ms, &status, resp, resp_cap);
    if (rc == -2) return -2;
    if (rc == 0 && status == 200 &&
        tool_parse_yahoo_chart_ex(resp, sym, name, today, out_title, title_cap, out_snippet, snip_cap,
                                  out_widget, widget_cap) == 0) {
        if (out_source && src_cap > 0) snprintf(out_source, src_cap, "yahoo_finance");
        return 0;
    }
    return -1;
}

/* --- A2. Live World & Tech News Headlines (Zero-Key RSS/Atom) --- */

static int news_query_has_specific_topic(const char *query) {
    if (!query || !query[0]) return 0;
    static const char *kTopicPrep[] = {
        " about ", " regarding ", " involving ", " around ", " concerning ", NULL
    };
    for (int i = 0; kTopicPrep[i]; i++) {
        if (ci_strstr(query, kTopicPrep[i]) != NULL) return 1;
    }
    const char *onp = ci_strstr(query, " on ");
    if (onp && ci_strstr(onp, "hn") == NULL && ci_strstr(onp, "hacker news") == NULL &&
        ci_strstr(onp, "ars technica") == NULL) {
        return 1;
    }
    static const char *kGenericNewsWords[] = {
        "what", "whats", "what's", "happened", "happening", "is", "are", "was", "the", "a", "an",
        "in", "of", "for", "to", "me", "give", "show", "tell", "get", "fetch", "check", "any",
        "latest", "world", "top", "breaking", "current", "daily", "morning", "today", "todays",
        "today's", "recent", "global", "general", "news", "headline", "headlines", "stories",
        "story", "update", "updates", "tech", "technology", "hacker", "hackernews", "hn",
        "front", "page", "trending", "ars", "technica", "please", "can", "you", "right", "now",
        NULL
    };
    const char *p = query;
    while (*p) {
        while (*p && !isalnum((unsigned char)*p) && *p != '\'') p++;
        if (!*p) break;
        const char *s = p;
        while (*p && (isalnum((unsigned char)*p) || *p == '\'')) p++;
        size_t len = (size_t)(p - s);
        if (len == 0 || len >= 32) continue;
        char w[32];
        memcpy(w, s, len);
        w[len] = '\0';
        int generic = 0;
        for (int i = 0; kGenericNewsWords[i]; i++) {
            if (strcasecmp(w, kGenericNewsWords[i]) == 0) { generic = 1; break; }
        }
        if (!generic) return 1;
    }
    return 0;
}

int tool_classify_news_query(const char *query) {
    if (!query || !query[0]) return 0;
    if (news_query_has_specific_topic(query)) return 0;
    if (ci_strstr(query, "tech news") != NULL ||
        ci_strstr(query, "technology news") != NULL ||
        ci_strstr(query, "ars technica") != NULL ||
        tool_is_hn_query(query)) {
        return 2;
    }
    static const char *kGeneral[] = {
        "in the news", "latest news", "world news", "top news",
        "breaking news", "news today", "today's news", "todays news",
        "current news", "top headlines", "headlines today", "latest headlines",
        "world headlines", "news headlines", "daily news",
        "what is the news", "whats the news", "what's the news",
        "today's headlines", "todays headlines", "morning news",
        NULL
    };
    for (int i = 0; kGeneral[i]; i++) {
        if (ci_strstr(query, kGeneral[i]) != NULL) return 1;
    }
    if (strcasecmp(query, "news") == 0 || strcasecmp(query, "headlines") == 0) return 1;
    return 0;
}

static size_t decode_xml_entities_and_clean(const char *src, size_t len, char *dst, size_t dst_cap) {
    if (!dst || dst_cap == 0) return 0;
    size_t w = 0;
    int last_sp = 1;
    for (size_t i = 0; i < len && w + 1 < dst_cap; ) {
        char ch = src[i];
        if (ch == '&') {
            const char *semi = (const char *)memchr(src + i, ';', (len - i < 12) ? (len - i) : 12);
            if (semi) {
                size_t elen = (size_t)(semi - (src + i) - 1);
                const char *ent = src + i + 1;
                char rep = 0;
                if (elen == 3 && strncasecmp(ent, "amp", 3) == 0) rep = '&';
                else if (elen == 4 && strncasecmp(ent, "quot", 4) == 0) rep = '"';
                else if (elen == 4 && strncasecmp(ent, "apos", 4) == 0) rep = '\'';
                else if (elen == 2 && strncasecmp(ent, "lt", 2) == 0) rep = '<';
                else if (elen == 2 && strncasecmp(ent, "gt", 2) == 0) rep = '>';
                else if (elen == 4 && strncasecmp(ent, "nbsp", 4) == 0) rep = ' ';
                else if (elen >= 2 && ent[0] == '#') {
                    unsigned long cp = 0;
                    if (ent[1] == 'x' || ent[1] == 'X') cp = strtoul(ent + 2, NULL, 16);
                    else cp = strtoul(ent + 1, NULL, 10);
                    if (cp >= 0x20u && cp <= 0x7Eu) rep = (char)cp;
                    else if (cp == 0x2018u || cp == 0x2019u) rep = '\'';
                    else if (cp == 0x201Cu || cp == 0x201Du) rep = '"';
                    else if (cp == 0x2013u || cp == 0x2014u) rep = '-';
                    else if (cp == 0x00A0u) rep = ' ';
                    else if (cp == 0x2026u) {
                        if (w + 4 < dst_cap) {
                            dst[w++] = '.'; dst[w++] = '.'; dst[w++] = '.';
                            last_sp = 0;
                        }
                        i = (size_t)(semi - src) + 1;
                        continue;
                    }
                }
                if (rep) {
                    if (isspace((unsigned char)rep)) {
                        if (!last_sp) { dst[w++] = ' '; last_sp = 1; }
                    } else {
                        dst[w++] = rep; last_sp = 0;
                    }
                    i = (size_t)(semi - src) + 1;
                    continue;
                }
            }
        }
        if (ch == '\r' || ch == '\n' || ch == '\t' || ch == ' ') {
            if (!last_sp) { dst[w++] = ' '; last_sp = 1; }
            i++;
            continue;
        }
        dst[w++] = ch;
        last_sp = 0;
        i++;
    }
    while (w > 0 && dst[w - 1] == ' ') w--;
    dst[w] = '\0';
    return w;
}

static const char *find_tag_open(const char *s, const char *end, const char *tag) {
    size_t tl = strlen(tag);
    const char *p = s;
    while (p < end && (p = strchr(p, '<')) != NULL && p < end) {
        if ((size_t)(end - p) > tl + 1 && strncasecmp(p + 1, tag, tl) == 0) {
            char next = p[1 + tl];
            if (next == '>' || next == ' ' || next == '\t' || next == '\r' || next == '\n') {
                return p;
            }
        }
        p++;
    }
    return NULL;
}

int tool_parse_rss_headlines(
    const char *xml,
    int max_items,
    char *out_title,
    size_t title_cap,
    char *out_snippet,
    size_t snip_cap
) {
    if (out_title && title_cap > 0) out_title[0] = '\0';
    if (out_snippet && snip_cap > 0) out_snippet[0] = '\0';
    if (!xml || !xml[0]) return -1;
    if (max_items <= 0 || max_items > 4) max_items = 4;

    size_t xlen = strlen(xml);
    const char *end = xml + xlen;
    const char *cur = xml;
    char buf[512];
    size_t w = 0;
    int count = 0;

    while (count < max_items && cur < end) {
        const char *item = find_tag_open(cur, end, "item");
        const char *close_tag = "</item>";
        if (!item) {
            item = find_tag_open(cur, end, "entry");
            close_tag = "</entry>";
        }
        if (!item) break;
        const char *item_gt = strchr(item, '>');
        if (!item_gt || item_gt >= end) break;
        const char *item_end = ci_strstr(item_gt + 1, close_tag);
        if (!item_end || item_end > end) item_end = end;

        const char *t_open = find_tag_open(item_gt + 1, item_end, "title");
        if (t_open) {
            const char *t_gt = strchr(t_open, '>');
            if (t_gt && t_gt < item_end) {
                const char *t_close = ci_strstr(t_gt + 1, "</title>");
                if (t_close && t_close <= item_end) {
                    const char *vs = t_gt + 1;
                    const char *ve = t_close;
                    while (vs < ve && isspace((unsigned char)*vs)) vs++;
                    if ((size_t)(ve - vs) >= 9 && strncmp(vs, "<![CDATA[", 9) == 0) {
                        vs += 9;
                        const char *ce = strstr(vs, "]]>");
                        if (ce && ce < ve) ve = ce;
                    }
                    char h[180];
                    if (decode_xml_entities_and_clean(vs, (size_t)(ve - vs), h, sizeof(h)) > 0) {
                        int n = snprintf(buf + w, sizeof(buf) - w, "%s%d. %s",
                                         (count > 0) ? "; " : "", count + 1, h);
                        if (n > 0 && (size_t)n < sizeof(buf) - w) {
                            w += (size_t)n;
                            count++;
                        }
                    }
                }
            }
        }
        cur = (item_end < end) ? item_end + strlen(close_tag) : end;
    }

    if (count == 0) return -1;
    if (out_title && title_cap > 0) snprintf(out_title, title_cap, "Top News Headlines");
    if (out_snippet && snip_cap > 0) {
        size_t lim = WEB_SEARCH_SNIPPET_MAX;
        if (lim >= snip_cap) lim = snip_cap - 1;
        size_t blen = strlen(buf);
        if (blen <= lim) {
            memcpy(out_snippet, buf, blen + 1);
        } else {
            size_t cut = lim;
            while (cut > 0 && ((unsigned char)buf[cut] & 0xC0u) == 0x80u) cut--;
            size_t sp = cut;
            while (sp > lim / 2 && buf[sp] != ' ') sp--;
            if (sp > lim / 2) cut = sp;
            memcpy(out_snippet, buf, cut);
            out_snippet[cut] = '\0';
        }
    }
    return 0;
}

static int try_rss_news(
    int kind,
    int timeout_ms,
    char *out_source,
    size_t src_cap,
    char *out_title,
    size_t title_cap,
    char *out_snippet,
    size_t snip_cap
) {
    const size_t rss_cap = 131072u;
    char *rbuf = (char *)malloc(rss_cap);
    if (!rbuf) return -1;

    static const char *kGeneralFeeds[] = {
        "https://feeds.npr.org/1001/rss.xml",
        "https://feeds.bbci.co.uk/news/world/rss.xml",
        NULL
    };
    static const char *kTechFeeds[] = {
        "https://feeds.arstechnica.com/arstechnica/technology-lab",
        NULL
    };
    const char **feeds = (kind == 2) ? kTechFeeds : kGeneralFeeds;
    int ret = -1;
    int64_t dl = tools_now_ms() + timeout_ms;
    for (int i = 0; feeds[i]; i++) {
        int64_t rem = dl - tools_now_ms();
        if (rem < 300) break;
        int status = 0;
        int rc = https_get_curl_cap(feeds[i], (int)(rem < 1800 ? rem : 1800),
                                    rss_cap - 64u, &status, rbuf, rss_cap);
        if (rc == -2) { ret = -2; break; }
        if (rc == 0 && status == 200 &&
            tool_parse_rss_headlines(rbuf, 4, out_title, title_cap, out_snippet, snip_cap) == 0) {
            if (out_source && src_cap > 0) snprintf(out_source, src_cap, "news_rss");
            ret = 0;
            break;
        }
    }
    free(rbuf);
    return ret;
}

/* --- A3. Open-Meteo 5-Day Forecast + Air Quality / UV / Sunrise/Sunset --- */

static int json_array_get_num_at(const char *obj, const char *obj_end, const char *key, int idx, double *out) {
    const char *arr = NULL, *arr_end = NULL;
    if (json_obj_find_member(obj, obj_end, key, &arr, &arr_end) != 0 || *arr != '[') return -1;
    const char *p = arr + 1;
    for (int i = 0; i <= idx; i++) {
        skip_ws_end(&p, arr_end);
        if (i > 0) {
            if (p >= arr_end || *p != ',') return -1;
            p++;
            skip_ws_end(&p, arr_end);
        }
        if (p >= arr_end || *p == ']') return -1;
        if (i == idx) {
            char *ep = NULL;
            double v = strtod(p, &ep);
            if (ep == p || ep > arr_end || !isfinite(v)) return -1;
            if (out) *out = v;
            return 0;
        }
        p = json_skip_value(p, arr_end);
        if (!p) return -1;
    }
    return -1;
}

static int json_array_get_str_at(const char *obj, const char *obj_end, const char *key, int idx, char *out, size_t out_cap) {
    if (out && out_cap > 0) out[0] = '\0';
    const char *arr = NULL, *arr_end = NULL;
    if (json_obj_find_member(obj, obj_end, key, &arr, &arr_end) != 0 || *arr != '[') return -1;
    const char *p = arr + 1;
    for (int i = 0; i <= idx; i++) {
        skip_ws_end(&p, arr_end);
        if (i > 0) {
            if (p >= arr_end || *p != ',') return -1;
            p++;
            skip_ws_end(&p, arr_end);
        }
        if (p >= arr_end || *p == ']') return -1;
        if (i == idx) {
            return json_parse_string_adv(&p, out, out_cap);
        }
        p = json_skip_value(p, arr_end);
        if (!p) return -1;
    }
    return -1;
}

static const char *aqi_category(int aqi) {
    if (aqi <= 50) return "Good";
    if (aqi <= 100) return "Moderate";
    if (aqi <= 150) return "Unhealthy for Sensitive Groups";
    if (aqi <= 200) return "Unhealthy";
    if (aqi <= 300) return "Very Unhealthy";
    return "Hazardous";
}

int tool_match_weather_query(const char *query, char *out_location, size_t loc_cap, int *out_want_aqi) {
    if (out_location && loc_cap > 0) out_location[0] = '\0';
    if (out_want_aqi) *out_want_aqi = 0;
    if (!query || !query[0]) return 0;

    int is_aqi = (ci_strstr(query, "air quality") != NULL ||
                  ci_find_word(query, "aqi", 0) != NULL ||
                  ci_strstr(query, "pm2.5") != NULL ||
                  ci_find_word(query, "pm25", 0) != NULL ||
                  ci_find_word(query, "pm10", 0) != NULL);
    int has_wkw = (ci_find_word(query, "weather", 0) != NULL ||
                   ci_find_word(query, "temperature", 0) != NULL ||
                   ci_find_word(query, "temp", 0) != NULL ||
                   ci_find_word(query, "rain", 0) != NULL ||
                   ci_find_word(query, "snow", 0) != NULL ||
                   ci_find_word(query, "wind", 0) != NULL ||
                   ci_find_word(query, "humid", 0) != NULL ||
                   ci_find_word(query, "humidity", 0) != NULL ||
                   ci_find_word(query, "uv", 0) != NULL ||
                   ci_find_word(query, "sunny", 0) != NULL ||
                   ci_find_word(query, "cloudy", 0) != NULL ||
                   ci_find_word(query, "storm", 0) != NULL ||
                   ci_find_word(query, "aqi", 0) != NULL ||
                   ci_strstr(query, "air quality") != NULL ||
                   ci_strstr(query, "5 day") != NULL ||
                   ci_strstr(query, "5-day") != NULL ||
                   ci_strstr(query, "five day") != NULL ||
                   ci_strstr(query, "7 day") != NULL ||
                   ci_strstr(query, "7-day") != NULL ||
                   ci_strstr(query, "seven day") != NULL ||
                   ci_find_word(query, "weekly", 0) != NULL ||
                   ci_find_word(query, "tomorrow", 0) != NULL ||
                   ci_find_word(query, "degrees", 0) != NULL);
    int is_ext = (ci_strstr(query, "5 day") != NULL ||
                  ci_strstr(query, "5-day") != NULL ||
                  ci_strstr(query, "five day") != NULL ||
                  ci_strstr(query, "7 day") != NULL ||
                  ci_strstr(query, "7-day") != NULL ||
                  ci_strstr(query, "seven day") != NULL ||
                  ci_find_word(query, "sunrise", 0) != NULL ||
                  ci_find_word(query, "sunset", 0) != NULL ||
                  ci_strstr(query, "uv index") != NULL ||
                  ci_strstr(query, "uv rating") != NULL ||
                  ci_strstr(query, "uv in ") != NULL ||
                  (ci_find_word(query, "forecast", 0) != NULL && has_wkw) ||
                  (ci_find_word(query, "weather", 0) != NULL &&
                   (ci_find_word(query, "tomorrow", 0) != NULL ||
                    ci_find_word(query, "weekly", 0) != NULL ||
                    ci_strstr(query, "this week") != NULL ||
                    ci_strstr(query, "next week") != NULL)));
    if (!is_aqi && !is_ext) return 0;

    const char *loc = NULL;
    static const char *kPreps[] = {" in ", " for ", " at ", NULL};
    for (int i = 0; kPreps[i]; i++) {
        const char *hit = ci_strstr(query, kPreps[i]);
        if (hit) { loc = hit + strlen(kPreps[i]); break; }
    }
    if (!loc || !loc[0]) return 0;

    char tmp[128];
    snprintf(tmp, sizeof(tmp), "%s", loc);
    /* Trim trailing time/noise clauses. */
    static const char *kNoise[] = {
        " tomorrow", " today", " tonight", " this week", " next week",
        " right now", " please", " celsius", " fahrenheit", NULL
    };
    for (int i = 0; kNoise[i]; i++) {
        const char *np = ci_strstr(tmp, kNoise[i]);
        if (np) tmp[np - tmp] = '\0';
    }
    trim_place_inplace(tmp);
    if (!tmp[0]) return 0;

    static const char *kBadLoc[] = {
        "economy", "market", "sales", "revenue", "rain", "snow", "weather",
        "2024", "2025", "2026", "2027", "2028",
        "stock", "crypto", "election", "inflation", NULL
    };
    for (int i = 0; kBadLoc[i]; i++) {
        if (ci_find_word(tmp, kBadLoc[i], 0) != NULL) return 0;
    }

    char norm[128];
    normalize_place_abbrev(tmp, norm, sizeof(norm));
    if (out_location && loc_cap > 0) snprintf(out_location, loc_cap, "%s", norm);
    if (out_want_aqi) *out_want_aqi = is_aqi;
    return 1;
}

int tool_parse_open_meteo_aqi_ex(
    const char *json,
    const char *location,
    char *out_title,
    size_t title_cap,
    char *out_snippet,
    size_t snip_cap,
    char *out_widget,
    size_t widget_cap
) {
    if (out_title && title_cap > 0) out_title[0] = '\0';
    if (out_snippet && snip_cap > 0) out_snippet[0] = '\0';
    if (out_widget && widget_cap > 0) out_widget[0] = '\0';
    if (!json || !json[0]) return -1;

    const char *end = json + strlen(json);
    const char *cur = NULL, *cur_end = NULL;
    if (json_obj_find_member(json, end, "current", &cur, &cur_end) != 0 || *cur != '{') return -1;

    double aqi = 0.0, pm25 = -1.0, pm10 = -1.0;
    if (json_obj_get_num(cur, cur_end, "us_aqi", &aqi) != 0) return -1;
    json_obj_get_num(cur, cur_end, "pm2_5", &pm25);
    json_obj_get_num(cur, cur_end, "pm10", &pm10);

    int iaqi = (int)llround(aqi);
    const char *cat = aqi_category(iaqi);
    const char *loc = (location && location[0]) ? location : "Location";

    if (out_title && title_cap > 0) snprintf(out_title, title_cap, "%s Air Quality", loc);
    if (out_snippet && snip_cap > 0) {
        if (pm25 >= 0.0 && pm10 >= 0.0) {
            snprintf(out_snippet, snip_cap,
                     "%s air quality: US AQI %d (%s), PM2.5 %.1f ug/m3, PM10 %.1f ug/m3.",
                     loc, iaqi, cat, pm25, pm10);
        } else {
            snprintf(out_snippet, snip_cap, "%s air quality: US AQI %d (%s).", loc, iaqi, cat);
        }
    }
    if (out_widget && widget_cap > 0) {
        wbuf_t wb;
        wbuf_init(&wb, out_widget, widget_cap);
        wbuf_append_raw(&wb, "{\"type\":\"weather\",\"location\":");
        wbuf_append_json_str(&wb, loc);
        wbuf_append_raw(&wb, ",\"condition\":");
        wbuf_append_json_str(&wb, cat);
        wbuf_appendf(&wb, ",\"aqi\":%d", iaqi);
        if (pm25 >= 0.0) wbuf_appendf(&wb, ",\"pm2_5\":%.1f", pm25);
        if (pm10 >= 0.0) wbuf_appendf(&wb, ",\"pm10\":%.1f", pm10);
        wbuf_append_raw(&wb, "}");
        if (wb.overflow) out_widget[0] = '\0';
    }
    return 0;
}

int tool_parse_open_meteo_aqi(
    const char *json,
    const char *location,
    char *out_title,
    size_t title_cap,
    char *out_snippet,
    size_t snip_cap
) {
    return tool_parse_open_meteo_aqi_ex(json, location, out_title, title_cap, out_snippet, snip_cap, NULL, 0);
}

static void build_open_meteo_weather_widget(
    const char *json,
    const char *end,
    const char *daily,
    const char *daily_end,
    const char *loc,
    int use_c,
    char *out_widget,
    size_t widget_cap
) {
    if (!out_widget || widget_cap == 0) return;
    out_widget[0] = '\0';

    const char *cur = NULL, *cur_end = NULL;
    int has_cur = (json_obj_find_member(json, end, "current", &cur, &cur_end) == 0 && *cur == '{');
    double cur_c = 0.0, wind_kph = 0.0, wcode = -1.0;
    int has_temp = (has_cur && json_obj_get_num(cur, cur_end, "temperature_2m", &cur_c) == 0);
    int has_wind = (has_cur && json_obj_get_num(cur, cur_end, "wind_speed_10m", &wind_kph) == 0);
    int has_code = (has_cur && json_obj_get_num(cur, cur_end, "weather_code", &wcode) == 0);

    double hi_c = 0.0, lo_c = 0.0;
    int has_hi = (json_array_get_num_at(daily, daily_end, "temperature_2m_max", 0, &hi_c) == 0);
    int has_lo = (json_array_get_num_at(daily, daily_end, "temperature_2m_min", 0, &lo_c) == 0);

    char wind_s[32] = "";
    if (has_wind) {
        if (use_c) snprintf(wind_s, sizeof(wind_s), "%.1f km/h", wind_kph);
        else snprintf(wind_s, sizeof(wind_s), "%.1f mph", wind_kph * 0.621371);
    }

    wbuf_t wb;
    wbuf_init(&wb, out_widget, widget_cap);
    wbuf_append_raw(&wb, "{\"type\":\"weather\",\"location\":");
    wbuf_append_json_str(&wb, loc);
    if (has_temp) {
        double cur_f = cur_c * 9.0 / 5.0 + 32.0;
        wbuf_appendf(&wb, ",\"temp_f\":%.1f,\"temp_c\":%.1f", cur_f, cur_c);
    }
    if (has_code) {
        wbuf_append_raw(&wb, ",\"condition\":");
        wbuf_append_json_str(&wb, wmo_condition((int)llround(wcode)));
    }
    if (wind_s[0]) {
        wbuf_append_raw(&wb, ",\"wind\":");
        wbuf_append_json_str(&wb, wind_s);
    }
    if (has_hi) wbuf_appendf(&wb, ",\"high_f\":%.1f", hi_c * 9.0 / 5.0 + 32.0);
    if (has_lo) wbuf_appendf(&wb, ",\"low_f\":%.1f", lo_c * 9.0 / 5.0 + 32.0);
    wbuf_append_raw(&wb, "}");
    if (wb.overflow) out_widget[0] = '\0';
}

int tool_parse_open_meteo_forecast_summary_ex(
    const char *json,
    const char *location,
    int use_c,
    const char *query,
    char *out_title,
    size_t title_cap,
    char *out_snippet,
    size_t snip_cap,
    char *out_widget,
    size_t widget_cap
) {
    if (out_title && title_cap > 0) out_title[0] = '\0';
    if (out_snippet && snip_cap > 0) out_snippet[0] = '\0';
    if (out_widget && widget_cap > 0) out_widget[0] = '\0';
    if (!json || !json[0]) return -1;

    const char *end = json + strlen(json);
    const char *daily = NULL, *daily_end = NULL;
    if (json_obj_find_member(json, end, "daily", &daily, &daily_end) != 0 || *daily != '{') return -1;

    const char *loc = (location && location[0]) ? location : "Location";
    const char *u = use_c ? "C" : "F";
    char sr0[32], ss0[32];
    sr0[0] = ss0[0] = '\0';
    json_array_get_str_at(daily, daily_end, "sunrise", 0, sr0, sizeof(sr0));
    json_array_get_str_at(daily, daily_end, "sunset", 0, ss0, sizeof(ss0));
    const char *sr_hhmm = strchr(sr0, 'T');
    sr_hhmm = sr_hhmm ? sr_hhmm + 1 : sr0;
    const char *ss_hhmm = strchr(ss0, 'T');
    ss_hhmm = ss_hhmm ? ss_hhmm + 1 : ss0;

    double uv0 = -1.0;
    json_array_get_num_at(daily, daily_end, "uv_index_max", 0, &uv0);

    int want_sun = (query && (ci_find_word(query, "sunrise", 0) || ci_find_word(query, "sunset", 0)));
    int want_uv = (query && (ci_strstr(query, "uv") != NULL));
    int want_tom = (query && ci_find_word(query, "tomorrow", 0) != NULL);

    if (out_title && title_cap > 0) snprintf(out_title, title_cap, "%s Forecast", loc);

    if (want_sun && (sr_hhmm[0] || ss_hhmm[0])) {
        if (out_snippet && snip_cap > 0) {
            char d0[16] = "";
            json_array_get_str_at(daily, daily_end, "time", 0, d0, sizeof(d0));
            snprintf(out_snippet, snip_cap, "%s (%s local time): Sunrise %s, Sunset %s.",
                     loc, d0[0] ? d0 : "today", sr_hhmm[0] ? sr_hhmm : "n/a", ss_hhmm[0] ? ss_hhmm : "n/a");
        }
        build_open_meteo_weather_widget(json, end, daily, daily_end, loc, use_c, out_widget, widget_cap);
        return 0;
    }

    if (want_uv && uv0 >= 0.0) {
        const char *lvl = (uv0 < 3.0) ? "Low" : (uv0 < 6.0) ? "Moderate" : (uv0 < 8.0) ? "High" : (uv0 < 11.0) ? "Very High" : "Extreme";
        if (out_snippet && snip_cap > 0) {
            snprintf(out_snippet, snip_cap, "%s max UV index today: %.1f (%s).", loc, uv0, lvl);
        }
        build_open_meteo_weather_widget(json, end, daily, daily_end, loc, use_c, out_widget, widget_cap);
        return 0;
    }

    char out[448];
    size_t w = 0;
    if (want_tom) {
        char dt[16] = "";
        double hi = 0.0, lo = 0.0, pp = 0.0, uv = -1.0;
        if (json_array_get_str_at(daily, daily_end, "time", 1, dt, sizeof(dt)) == 0 &&
            json_array_get_num_at(daily, daily_end, "temperature_2m_max", 1, &hi) == 0 &&
            json_array_get_num_at(daily, daily_end, "temperature_2m_min", 1, &lo) == 0) {
            json_array_get_num_at(daily, daily_end, "precipitation_probability_max", 1, &pp);
            json_array_get_num_at(daily, daily_end, "uv_index_max", 1, &uv);
            double hi_v = use_c ? hi : (hi * 9.0 / 5.0 + 32.0);
            double lo_v = use_c ? lo : (lo * 9.0 / 5.0 + 32.0);
            snprintf(out, sizeof(out), "%s tomorrow (%s): High %.0f%s, Low %.0f%s, precip %.0f%%%s",
                     loc, dt, hi_v, u, lo_v, u, pp, uv >= 0.0 ? "" : ".");
            if (uv >= 0.0) {
                size_t l = strlen(out);
                snprintf(out + l, sizeof(out) - l, ", max UV %.1f.", uv);
            }
            if (out_snippet && snip_cap > 0) tool_clean_and_truncate_snippet(out, out_snippet, snip_cap, snip_cap - 1);
            build_open_meteo_weather_widget(json, end, daily, daily_end, loc, use_c, out_widget, widget_cap);
            return 0;
        }
    }

    int count = 0;
    for (int i = 0; i < 5; i++) {
        char dt[16] = "";
        double hi = 0.0, lo = 0.0, pp = 0.0;
        if (json_array_get_str_at(daily, daily_end, "time", i, dt, sizeof(dt)) != 0 ||
            json_array_get_num_at(daily, daily_end, "temperature_2m_max", i, &hi) != 0 ||
            json_array_get_num_at(daily, daily_end, "temperature_2m_min", i, &lo) != 0) {
            break;
        }
        json_array_get_num_at(daily, daily_end, "precipitation_probability_max", i, &pp);
        double hi_v = use_c ? hi : (hi * 9.0 / 5.0 + 32.0);
        double lo_v = use_c ? lo : (lo * 9.0 / 5.0 + 32.0);
        const char *md = (strlen(dt) >= 10) ? dt + 5 : dt;
        int n = snprintf(out + w, sizeof(out) - w, "%s%s: %.0f-%.0f%s %.0f%%",
                         (count > 0) ? "; " : "", md, lo_v, hi_v, u, pp);
        if (n <= 0 || (size_t)n >= sizeof(out) - w) break;
        w += (size_t)n;
        count++;
    }
    if (count == 0) return -1;
    if (sr_hhmm[0] && ss_hhmm[0]) {
        snprintf(out + w, sizeof(out) - w, " | Sun %s-%s", sr_hhmm, ss_hhmm);
        w = strlen(out);
    }
    if (uv0 >= 0.0) {
        snprintf(out + w, sizeof(out) - w, " | UV %.1f", uv0);
    }
    if (out_snippet && snip_cap > 0) {
        size_t lim = WEB_SEARCH_SNIPPET_MAX;
        if (lim >= snip_cap) lim = snip_cap - 1;
        tool_clean_and_truncate_snippet(out, out_snippet, snip_cap, lim);
    }
    build_open_meteo_weather_widget(json, end, daily, daily_end, loc, use_c, out_widget, widget_cap);
    return 0;
}

int tool_parse_open_meteo_forecast_summary(
    const char *json,
    const char *location,
    int use_c,
    const char *query,
    char *out_title,
    size_t title_cap,
    char *out_snippet,
    size_t snip_cap
) {
    return tool_parse_open_meteo_forecast_summary_ex(json, location, use_c, query,
                                                     out_title, title_cap, out_snippet, snip_cap, NULL, 0);
}

static int try_open_meteo_extended(
    const char *qclean,
    const char *location,
    int want_aqi,
    int64_t deadline,
    char *resp,
    size_t resp_cap,
    char *out_source,
    size_t src_cap,
    char *out_title,
    size_t title_cap,
    char *out_snippet,
    size_t snip_cap,
    char *out_widget,
    size_t widget_cap
) {
    int64_t rem = deadline - tools_now_ms();
    if (rem < 350) return -1;
    int step_ms = (int)(rem < 1500 ? rem : 1500);

    double lat = 0.0, lon = 0.0;
    char name[96], ctry[96];
    if (fetch_geocode_city(location, step_ms, resp, resp_cap, &lat, &lon,
                           name, sizeof(name), ctry, sizeof(ctry)) != 0) {
        return -1;
    }

    rem = deadline - tools_now_ms();
    if (rem < 350) return -1;
    step_ms = (int)(rem < 1500 ? rem : 1500);
    char url[480];
    int status = 0;

    if (want_aqi) {
        snprintf(url, sizeof(url),
                 "https://air-quality-api.open-meteo.com/v1/air-quality?latitude=%.4f&longitude=%.4f&current=us_aqi,pm2_5,pm10",
                 lat, lon);
        if (https_get_curl_cap(url, step_ms, resp_cap > 64u ? resp_cap - 64u : resp_cap,
                               &status, resp, resp_cap) == 0 &&
            status == 200 &&
            tool_parse_open_meteo_aqi_ex(resp, name, out_title, title_cap, out_snippet, snip_cap,
                                         out_widget, widget_cap) == 0) {
            if (out_source && src_cap > 0) snprintf(out_source, src_cap, "open-meteo-aqi");
            return 0;
        }
        return -1;
    }

    int use_c = (ci_find_word(qclean, "celsius", 0) != NULL ||
                 ci_find_word(qclean, "metric", 0) != NULL);
    snprintf(url, sizeof(url),
             "https://api.open-meteo.com/v1/forecast?latitude=%.4f&longitude=%.4f"
             "&current=temperature_2m,weather_code,wind_speed_10m"
             "&daily=temperature_2m_max,temperature_2m_min,precipitation_probability_max,uv_index_max,sunrise,sunset"
             "&forecast_days=5&timezone=auto",
             lat, lon);
    if (https_get_curl_cap(url, step_ms, resp_cap > 64u ? resp_cap - 64u : resp_cap,
                           &status, resp, resp_cap) == 0 &&
        status == 200 &&
        tool_parse_open_meteo_forecast_summary_ex(resp, name, use_c, qclean,
                                                  out_title, title_cap, out_snippet, snip_cap,
                                                  out_widget, widget_cap) == 0) {
        if (out_source && src_cap > 0) snprintf(out_source, src_cap, "open-meteo");
        return 0;
    }
    return -1;
}

/* --- A4. Public Holidays + Deterministic C Calendar & Date Math --- */

/* Exact Gregorian civil date -> days since 1970-01-01 (Howard Hinnant's formula). */
static int64_t days_from_civil(int y, int m, int d) {
    y -= (m <= 2) ? 1 : 0;
    int64_t era = (y >= 0 ? y : y - 399) / 400;
    int64_t yoe = (int64_t)y - era * 400;
    int64_t doy = (153 * (m + (m > 2 ? -3 : 9)) + 2) / 5 + d - 1;
    int64_t doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    return era * 146097 + doe - 719468;
}

static int nth_weekday_of_month(int y, int m, int target_dow, int n) {
    int w1 = dow_sakamoto(y, m, 1);
    int first = 1 + ((target_dow - w1 + 7) % 7);
    return first + (n - 1) * 7;
}

static int last_weekday_of_month(int y, int m, int target_dow) {
    int dm = days_in_month(y, m);
    int wl = dow_sakamoto(y, m, dm);
    return dm - ((wl - target_dow + 7) % 7);
}

/* Anonymous Gregorian Computus for Western Easter Sunday. */
static void compute_easter(int y, int *out_m, int *out_d) {
    int a = y % 19;
    int b = y / 100;
    int c = y % 100;
    int d = b / 4;
    int e = b % 4;
    int f = (b + 8) / 25;
    int g = (b - f + 1) / 3;
    int h = (19 * a + b - d - g + 15) % 30;
    int i = c / 4;
    int k = c % 4;
    int l = (32 + 2 * e + 2 * i - h - k) % 7;
    int m = (a + 11 * h + 22 * l) / 451;
    *out_m = (h + l - 7 * m + 114) / 31;
    *out_d = ((h + l - 7 * m + 114) % 31) + 1;
}

static const char *weekday_name(int dow) {
    static const char *kW[7] = {"Sunday","Monday","Tuesday","Wednesday","Thursday","Friday","Saturday"};
    return kW[(dow >= 0 && dow < 7) ? dow : 0];
}

static const char *month_name_full(int m) {
    static const char *kM[12] = {
        "January","February","March","April","May","June",
        "July","August","September","October","November","December"
    };
    return (m >= 1 && m <= 12) ? kM[m - 1] : "Unknown";
}

/* Resolve deterministic US/common holiday date for a given year. */
static int resolve_known_holiday_date(const char *query, int y, int *out_m, int *out_d, const char **out_label) {
    if (ci_strstr(query, "christmas eve") != NULL) { *out_m = 12; *out_d = 24; *out_label = "Christmas Eve"; return 1; }
    if (ci_strstr(query, "christmas") != NULL || ci_strstr(query, "xmas") != NULL) { *out_m = 12; *out_d = 25; *out_label = "Christmas Day"; return 1; }
    if (ci_strstr(query, "new year's eve") != NULL || ci_strstr(query, "new years eve") != NULL) { *out_m = 12; *out_d = 31; *out_label = "New Year's Eve"; return 1; }
    if (ci_strstr(query, "new year") != NULL) { *out_m = 1; *out_d = 1; *out_label = "New Year's Day"; return 1; }
    if (ci_strstr(query, "halloween") != NULL) { *out_m = 10; *out_d = 31; *out_label = "Halloween"; return 1; }
    if (ci_strstr(query, "valentine") != NULL) { *out_m = 2; *out_d = 14; *out_label = "Valentine's Day"; return 1; }
    if (ci_strstr(query, "thanksgiving") != NULL) { *out_m = 11; *out_d = nth_weekday_of_month(y, 11, 4, 4); *out_label = "Thanksgiving"; return 1; }
    if (ci_strstr(query, "memorial day") != NULL) { *out_m = 5; *out_d = last_weekday_of_month(y, 5, 1); *out_label = "Memorial Day"; return 1; }
    if (ci_strstr(query, "labor day") != NULL || ci_strstr(query, "labour day") != NULL) { *out_m = 9; *out_d = nth_weekday_of_month(y, 9, 1, 1); *out_label = "Labor Day"; return 1; }
    if (ci_strstr(query, "mlk") != NULL || ci_strstr(query, "martin luther king") != NULL) { *out_m = 1; *out_d = nth_weekday_of_month(y, 1, 1, 3); *out_label = "Martin Luther King, Jr. Day"; return 1; }
    if (ci_strstr(query, "presidents day") != NULL || ci_strstr(query, "president's day") != NULL || ci_strstr(query, "washington's birthday") != NULL) {
        *out_m = 2; *out_d = nth_weekday_of_month(y, 2, 1, 3); *out_label = "Presidents' Day"; return 1;
    }
    if (ci_strstr(query, "juneteenth") != NULL) { *out_m = 6; *out_d = 19; *out_label = "Juneteenth"; return 1; }
    if (ci_strstr(query, "independence day") != NULL || ci_strstr(query, "fourth of july") != NULL ||
        ci_strstr(query, "4th of july") != NULL || ci_strstr(query, "july 4") != NULL || ci_strstr(query, "july 4th") != NULL) {
        *out_m = 7; *out_d = 4; *out_label = "Independence Day"; return 1;
    }
    if (ci_strstr(query, "veterans day") != NULL || ci_strstr(query, "veteran's day") != NULL) { *out_m = 11; *out_d = 11; *out_label = "Veterans Day"; return 1; }
    if (ci_strstr(query, "columbus day") != NULL || ci_strstr(query, "indigenous peoples") != NULL) { *out_m = 10; *out_d = nth_weekday_of_month(y, 10, 1, 2); *out_label = "Columbus Day"; return 1; }
    if (ci_strstr(query, "easter") != NULL) { compute_easter(y, out_m, out_d); *out_label = "Easter Sunday"; return 1; }
    if (ci_strstr(query, "good friday") != NULL) {
        int em = 0, ed = 0; compute_easter(y, &em, &ed);
        int64_t gf = days_from_civil(y, em, ed) - 2;
        int64_t jan1 = days_from_civil(y, 1, 1);
        int doy = (int)(gf - jan1) + 1;
        for (int mm = 1; mm <= 12; mm++) {
            int dm = days_in_month(y, mm);
            if (doy <= dm) { *out_m = mm; *out_d = doy; *out_label = "Good Friday"; return 1; }
            doy -= dm;
        }
    }
    return 0;
}

static int parse_calendar_date_in_text(const char *text, int *out_y, int *out_m, int *out_d, int *out_has_year) {
    if (out_has_year) *out_has_year = 0;
    /* 1. Try ISO YYYY-MM-DD */
    for (const char *p = text; *p; p++) {
        if (isdigit((unsigned char)p[0]) && tool_parse_iso_date(p, out_y, out_m, out_d) == 0) {
            if (out_has_year) *out_has_year = 1;
            return 0;
        }
    }
    /* 2. Try "Month Day[, Year]" */
    for (const char *p = text; *p; p++) {
        if (!isalpha((unsigned char)*p)) continue;
        if (p > text && isalpha((unsigned char)p[-1])) continue;
        const char *q = p;
        int m = parse_month_name(&q);
        if (m <= 0) continue;
        while (*q == ' ' || *q == '\t') q++;
        if (!isdigit((unsigned char)*q)) continue;
        char *ep = NULL;
        long d = strtol(q, &ep, 10);
        if (d < 1 || d > 31) continue;
        q = ep;
        if (strncasecmp(q, "st", 2) == 0 || strncasecmp(q, "nd", 2) == 0 ||
            strncasecmp(q, "rd", 2) == 0 || strncasecmp(q, "th", 2) == 0) q += 2;
        int y = 0, hy = 0;
        while (*q == ' ' || *q == ',' || *q == '\t') q++;
        if (isdigit((unsigned char)q[0]) && isdigit((unsigned char)q[1]) &&
            isdigit((unsigned char)q[2]) && isdigit((unsigned char)q[3]) &&
            !isdigit((unsigned char)q[4])) {
            y = (q[0]-'0')*1000 + (q[1]-'0')*100 + (q[2]-'0')*10 + (q[3]-'0');
            hy = 1;
        }
        if (hy && d > days_in_month(y, m)) continue;
        if (!hy && d > days_in_month(2024, m)) continue;
        *out_m = m; *out_d = (int)d; *out_y = y;
        if (out_has_year) *out_has_year = hy;
        return 0;
    }
    return -1;
}

int tool_try_calendar_query(
    const char *query,
    int today_y,
    int today_m,
    int today_d,
    char *out_title,
    size_t title_cap,
    char *out_snippet,
    size_t snip_cap
) {
    if (out_title && title_cap > 0) out_title[0] = '\0';
    if (out_snippet && snip_cap > 0) out_snippet[0] = '\0';
    if (!query || !query[0] || today_y < 1970) return 0;

    int is_countdown = (ci_strstr(query, "days until") != NULL ||
                        ci_strstr(query, "days till") != NULL ||
                        ci_strstr(query, "days to ") != NULL ||
                        ci_strstr(query, "days left until") != NULL);
    int is_dow = (ci_strstr(query, "day of the week") != NULL ||
                  ci_strstr(query, "what day was") != NULL ||
                  ci_strstr(query, "what day is") != NULL ||
                  ci_strstr(query, "what day will") != NULL);
    if (!is_countdown && !is_dow) return 0;

    int y = 0, m = 0, d = 0, has_year = 0;
    const char *hol_lbl = NULL;

    if (is_countdown) {
        int qyears[4];
        int ny = extract_query_years(query, qyears);
        int target_y = (ny > 0) ? qyears[0] : today_y;
        int got = 0;
        if (resolve_known_holiday_date(query, target_y, &m, &d, &hol_lbl)) {
            y = target_y;
            got = 1;
            if (ny == 0 && days_from_civil(y, m, d) < days_from_civil(today_y, today_m, today_d)) {
                y = today_y + 1;
                resolve_known_holiday_date(query, y, &m, &d, &hol_lbl);
            }
        } else if (parse_calendar_date_in_text(query, &y, &m, &d, &has_year) == 0) {
            if (!has_year) {
                y = today_y;
                if (days_from_civil(y, m, d) < days_from_civil(today_y, today_m, today_d)) {
                    y = today_y + 1;
                }
            }
            got = 1;
        }
        if (!got) return 0;
        int64_t diff = days_from_civil(y, m, d) - days_from_civil(today_y, today_m, today_d);
        int dw = dow_sakamoto(y, m, d);
        const char *label = hol_lbl ? hol_lbl : month_name_full(m);
        if (out_title && title_cap > 0) {
            if (hol_lbl) snprintf(out_title, title_cap, "Countdown to %s", hol_lbl);
            else snprintf(out_title, title_cap, "Countdown to %s %d, %d", month_name_full(m), d, y);
        }
        if (out_snippet && snip_cap > 0) {
            if (diff == 0) {
                snprintf(out_snippet, snip_cap, "%s is today (%s, %s %d, %d).",
                         label, weekday_name(dw), month_name_full(m), d, y);
            } else if (diff > 0) {
                snprintf(out_snippet, snip_cap, "%lld %s until %s%s (%s, %s %d, %d; from %04d-%02d-%02d).",
                         (long long)diff, (diff == 1) ? "day" : "days",
                         hol_lbl ? hol_lbl : "", hol_lbl ? "" : "target date",
                         weekday_name(dw), month_name_full(m), d, y,
                         today_y, today_m, today_d);
            } else {
                snprintf(out_snippet, snip_cap, "%s %d, %d (%s) was %lld %s ago (as of %04d-%02d-%02d).",
                         month_name_full(m), d, y, weekday_name(dw),
                         (long long)(-diff), (-diff == 1) ? "day" : "days",
                         today_y, today_m, today_d);
            }
        }
        return 1;
    }

    /* Day of week lookup */
    if (parse_calendar_date_in_text(query, &y, &m, &d, &has_year) == 0) {
        if (!has_year) y = today_y;
        int dw = dow_sakamoto(y, m, d);
        if (out_title && title_cap > 0) snprintf(out_title, title_cap, "%s %d, %d", month_name_full(m), d, y);
        if (out_snippet && snip_cap > 0) {
            snprintf(out_snippet, snip_cap, "%s %d, %d (%04d-%02d-%02d) %s a %s.",
                     month_name_full(m), d, y, y, m, d,
                     (days_from_civil(y, m, d) < days_from_civil(today_y, today_m, today_d)) ? "was" : "is",
                     weekday_name(dw));
        }
        return 1;
    }
    return 0;
}

int tool_match_holiday_query(
    const char *query,
    int today_y,
    int today_m,
    int today_d,
    char *out_name,
    size_t name_cap,
    int *out_year,
    char out_cc[4]
) {
    if (out_name && name_cap > 0) out_name[0] = '\0';
    if (out_year) *out_year = today_y;
    if (out_cc) snprintf(out_cc, 4, "US");
    if (!query || !query[0]) return 0;

    int has_when = (ci_strstr(query, "when is") != NULL ||
                    ci_strstr(query, "what date is") != NULL ||
                    ci_strstr(query, "date of") != NULL);
    if (!has_when) return 0;

    static const struct { const char *kw; const char *canon; const char *cc; } kHols[] = {
        {"thanksgiving", "Thanksgiving", "US"},
        {"memorial day", "Memorial Day", "US"},
        {"labor day", "Labor Day", "US"},
        {"labour day", "Labour Day", "GB"},
        {"martin luther king", "Martin Luther King", "US"},
        {"mlk day", "Martin Luther King", "US"},
        {"presidents day", "Presidents Day", "US"},
        {"president's day", "Presidents Day", "US"},
        {"juneteenth", "Juneteenth", "US"},
        {"independence day", "Independence Day", "US"},
        {"veterans day", "Veterans Day", "US"},
        {"columbus day", "Columbus Day", "US"},
        {"easter", "Easter", "US"},
        {"good friday", "Good Friday", "US"},
        {"christmas", "Christmas", "US"},
        {"new year's eve", "New Year's Eve", "US"},
        {"new years eve", "New Year's Eve", "US"},
        {"new year", "New Year", "US"},
        {"boxing day", "Boxing Day", "GB"},
        {"canada day", "Canada Day", "CA"},
        {"bastille day", "Bastille Day", "FR"},
        {"anzac day", "Anzac Day", "AU"},
        {NULL, NULL, NULL}
    };

    const char *canon = NULL;
    const char *cc = "US";
    for (int i = 0; kHols[i].kw; i++) {
        if (ci_strstr(query, kHols[i].kw) != NULL) {
            canon = kHols[i].canon;
            cc = kHols[i].cc;
            break;
        }
    }
    if (!canon) return 0;

    if (ci_strstr(query, "in canada") != NULL) cc = "CA";
    else if (ci_strstr(query, "in the uk") != NULL || ci_strstr(query, "in uk") != NULL ||
             ci_strstr(query, "in britain") != NULL) cc = "GB";
    else if (ci_strstr(query, "in australia") != NULL) cc = "AU";
    else if (ci_strstr(query, "in france") != NULL) cc = "FR";
    else if (ci_strstr(query, "in germany") != NULL) cc = "DE";

    int qyears[4];
    int ny = extract_query_years(query, qyears);
    int yr = (ny > 0) ? qyears[0] : today_y;
    if (ny == 0) {
        int m = 0, d = 0;
        const char *lbl = NULL;
        if (resolve_known_holiday_date(query, today_y, &m, &d, &lbl) &&
            days_from_civil(today_y, m, d) < days_from_civil(today_y, today_m, today_d)) {
            yr = today_y + 1;
        }
    }
    if (out_name && name_cap > 0) snprintf(out_name, name_cap, "%s", canon);
    if (out_year) *out_year = yr;
    if (out_cc) snprintf(out_cc, 4, "%s", cc);
    return 1;
}

int tool_parse_nager_holidays(
    const char *json,
    const char *holiday_query,
    int year,
    const char *cc,
    int today_y,
    int today_m,
    int today_d,
    char *out_title,
    size_t title_cap,
    char *out_snippet,
    size_t snip_cap
) {
    if (out_title && title_cap > 0) out_title[0] = '\0';
    if (out_snippet && snip_cap > 0) out_snippet[0] = '\0';
    if (!json || !holiday_query || !holiday_query[0]) return -1;

    const char *p = json;
    const char *end = json + strlen(json);
    skip_ws_end(&p, end);
    if (p >= end || *p != '[') return -1;
    p++;

    for (;;) {
        skip_ws_end(&p, end);
        if (p < end && *p == ',') { p++; skip_ws_end(&p, end); }
        if (p >= end || *p != '{') break;
        const char *oe = json_skip_value(p, end);
        if (!oe) break;

        char dstr[24], name[96], lname[96];
        dstr[0] = name[0] = lname[0] = '\0';
        json_obj_get_str(p, oe, "date", dstr, sizeof(dstr));
        json_obj_get_str(p, oe, "name", name, sizeof(name));
        json_obj_get_str(p, oe, "localName", lname, sizeof(lname));

        if (dstr[0] && (ci_strstr(name, holiday_query) != NULL ||
                        ci_strstr(lname, holiday_query) != NULL)) {
            int hy = 0, hm = 0, hd = 0;
            if (tool_parse_iso_date(dstr, &hy, &hm, &hd) == 0) {
                int dw = dow_sakamoto(hy, hm, hd);
                int64_t diff = days_from_civil(hy, hm, hd) - days_from_civil(today_y, today_m, today_d);
                const char *disp = name[0] ? name : lname;
                if (out_title && title_cap > 0) snprintf(out_title, title_cap, "%s %d", disp, hy ? hy : year);
                if (out_snippet && snip_cap > 0) {
                    if (diff >= 0 && today_y >= 1970) {
                        snprintf(out_snippet, snip_cap,
                                 "%s (%s) is on %s, %s %d, %d (%s; %lld %s away).",
                                 disp, cc ? cc : "US", weekday_name(dw),
                                 month_name_full(hm), hd, hy, dstr,
                                 (long long)diff, (diff == 1) ? "day" : "days");
                    } else {
                        snprintf(out_snippet, snip_cap,
                                 "%s (%s) is on %s, %s %d, %d (%s).",
                                 disp, cc ? cc : "US", weekday_name(dw),
                                 month_name_full(hm), hd, hy, dstr);
                    }
                }
                return 0;
            }
        }
        p = oe;
    }
    return -1;
}

static int try_holiday_lookup(
    const char *qclean,
    int today_y,
    int today_m,
    int today_d,
    int timeout_ms,
    char *resp,
    size_t resp_cap,
    char *out_source,
    size_t src_cap,
    char *out_title,
    size_t title_cap,
    char *out_snippet,
    size_t snip_cap
) {
    char hname[64], cc[4];
    int yr = today_y;
    if (!tool_match_holiday_query(qclean, today_y, today_m, today_d, hname, sizeof(hname), &yr, cc)) {
        return 0;
    }
    char url[160];
    snprintf(url, sizeof(url), "https://date.nager.at/api/v3/PublicHolidays/%d/%s", yr, cc);
    int status = 0;
    if (https_get_curl(url, timeout_ms, &status, resp, resp_cap) == 0 && status == 200 &&
        tool_parse_nager_holidays(resp, hname, yr, cc, today_y, today_m, today_d,
                                  out_title, title_cap, out_snippet, snip_cap) == 0) {
        if (out_source && src_cap > 0) snprintf(out_source, src_cap, "nager_date");
        return 1;
    }
    /* Deterministic local fallback for US holidays & Easter. */
    int m = 0, d = 0;
    const char *lbl = NULL;
    if (resolve_known_holiday_date(qclean, yr, &m, &d, &lbl)) {
        int dw = dow_sakamoto(yr, m, d);
        int64_t diff = days_from_civil(yr, m, d) - days_from_civil(today_y, today_m, today_d);
        if (out_source && src_cap > 0) snprintf(out_source, src_cap, "calendar");
        if (out_title && title_cap > 0) snprintf(out_title, title_cap, "%s %d", lbl, yr);
        if (out_snippet && snip_cap > 0) {
            if (diff >= 0 && today_y >= 1970) {
                snprintf(out_snippet, snip_cap,
                         "%s is on %s, %s %d, %d (%04d-%02d-%02d; %lld %s away).",
                         lbl, weekday_name(dw), month_name_full(m), d, yr, yr, m, d,
                         (long long)diff, (diff == 1) ? "day" : "days");
            } else {
                snprintf(out_snippet, snip_cap,
                         "%s is on %s, %s %d, %d (%04d-%02d-%02d).",
                         lbl, weekday_name(dw), month_name_full(m), d, yr, yr, m, d);
            }
        }
        return 1;
    }
    return 0;
}

/* --- A5a. Officeholder Country/QID Matcher (Wikidata P35/P6) --- */

int tool_match_officeholder_query(
    const char *query,
    char *out_country,
    size_t country_cap,
    char *out_qid,
    size_t qid_cap,
    const char **out_prop,
    const char **out_role
) {
    if (out_country && country_cap > 0) out_country[0] = '\0';
    if (out_qid && qid_cap > 0) out_qid[0] = '\0';
    const char *prop = "P35";
    const char *role = "President";
    if (!has_polity_office_intent(query, &prop, &role)) return 0;

    const char *opos = NULL;
    size_t olen = 0;
    if (!find_office_phrase(query, &opos, &olen, &prop, &role)) return 0;

    const char *matched_name = NULL;
    const char *matched_qid = "";
    char ctry[96];
    ctry[0] = '\0';

    /* 1. Try "<office> of/for/in <country>" right after the office title. */
    const char *after = opos + olen;
    while (*after == ' ' || *after == '\t') after++;
    const char *raw = NULL;
    if (strncasecmp(after, "of ", 3) == 0) raw = after + 3;
    else if (strncasecmp(after, "for ", 4) == 0) raw = after + 4;
    else if (strncasecmp(after, "in ", 3) == 0) raw = after + 3;

    if (raw) {
        while (*raw == ' ' || *raw == '\t') raw++;
        if (strncasecmp(raw, "the ", 4) == 0) raw += 4;
        while (*raw == ' ' || *raw == '\t') raw++;
        snprintf(ctry, sizeof(ctry), "%s", raw);
        static const char *kTrail[] = {
            " right now", " today", " currently", " at the moment", " now", NULL
        };
        for (int i = 0; kTrail[i]; i++) {
            const char *tp = ci_strstr(ctry, kTrail[i]);
            if (tp) ctry[tp - ctry] = '\0';
        }
        trim_place_inplace(ctry);
        if (!ctry[0]) return 0;
        for (int i = 0; kPolityAliases[i].alias; i++) {
            if (strcasecmp(ctry, kPolityAliases[i].alias) == 0) {
                matched_name = kPolityAliases[i].name;
                matched_qid = kPolityAliases[i].qid;
                break;
            }
        }
    } else {
        /* 2. Adjectival/prefix "<country/demonym> <office>" (e.g. "US President", "French president"). */
        const polity_alias_t *pa = match_polity_before_pos(query, opos);
        if (!pa) return 0;
        matched_name = pa->name;
        matched_qid = pa->qid;
        snprintf(ctry, sizeof(ctry), "%s", pa->name);
    }

    if (out_country && country_cap > 0) snprintf(out_country, country_cap, "%s", matched_name ? matched_name : ctry);
    if (out_qid && qid_cap > 0) snprintf(out_qid, qid_cap, "%s", matched_qid);
    if (out_prop) *out_prop = prop;
    if (out_role) *out_role = role;
    return 1;
}

/* --- A5b. Deterministic Bill-Split & Tip Calculator Fast-Path --- */

static int parse_number_after_opt_dollar(const char *s, double *out_val, const char **out_end) {
    while (*s && isspace((unsigned char)*s)) s++;
    if (*s == '$') s++;
    while (*s && isspace((unsigned char)*s)) s++;
    if (!isdigit((unsigned char)*s) && *s != '.') return -1;
    char *ep = NULL;
    double v = strtod(s, &ep);
    if (ep == s || !isfinite(v) || v < 0.0) return -1;
    if (out_val) *out_val = v;
    if (out_end) *out_end = ep;
    return 0;
}

static int parse_english_number_word(const char *word, size_t len) {
    if (!word || len == 0 || len > 16) return -1;
    char low[20];
    for (size_t i = 0; i < len; i++) low[i] = (char)tolower((unsigned char)word[i]);
    low[len] = '\0';
    static const struct { const char *w; int v; } kWords[] = {
        {"one", 1}, {"two", 2}, {"three", 3}, {"four", 4}, {"five", 5},
        {"six", 6}, {"seven", 7}, {"eight", 8}, {"nine", 9}, {"ten", 10},
        {"eleven", 11}, {"twelve", 12}, {"thirteen", 13}, {"fourteen", 14},
        {"fifteen", 15}, {"sixteen", 16}, {"seventeen", 17}, {"eighteen", 18},
        {"nineteen", 19}, {"twenty", 20},
        {NULL, 0}
    };
    for (int i = 0; kWords[i].w; i++) {
        if (strcmp(low, kWords[i].w) == 0) return kWords[i].v;
    }
    return -1;
}

static int parse_int_or_word_forward(const char *s, int *out_val) {
    while (*s && (isspace((unsigned char)*s) || *s == ',')) s++;
    if (isdigit((unsigned char)*s)) {
        char *ep = NULL;
        long n = strtol(s, &ep, 10);
        if (ep > s && n >= 1 && n <= 1000) {
            *out_val = (int)n;
            return 1;
        }
    }
    const char *ws = s;
    while (isalpha((unsigned char)*s)) s++;
    if (s > ws) {
        int v = parse_english_number_word(ws, (size_t)(s - ws));
        if (v >= 1 && v <= 20) {
            *out_val = v;
            return 1;
        }
    }
    return 0;
}

static int parse_int_or_word_before(const char *start, const char *pos, int *out_val) {
    const char *e = pos;
    while (e > start && isspace((unsigned char)e[-1])) e--;
    const char *s = e;
    if (s > start && isdigit((unsigned char)s[-1])) {
        while (s > start && isdigit((unsigned char)s[-1])) s--;
        int n = atoi(s);
        if (n >= 1 && n <= 1000) {
            *out_val = n;
            return 1;
        }
        return 0;
    }
    while (s > start && isalpha((unsigned char)s[-1])) s--;
    if (s < e) {
        int v = parse_english_number_word(s, (size_t)(e - s));
        if (v >= 1 && v <= 20) {
            *out_val = v;
            return 1;
        }
    }
    return 0;
}

int tool_try_bill_split_ex(
    const char *query,
    char *out_title,
    size_t title_cap,
    char *out_snippet,
    size_t snip_cap,
    char *out_direct,
    size_t direct_cap,
    char *out_widget,
    size_t widget_cap
) {
    if (out_title && title_cap > 0) out_title[0] = '\0';
    if (out_snippet && snip_cap > 0) out_snippet[0] = '\0';
    if (out_direct && direct_cap > 0) out_direct[0] = '\0';
    if (out_widget && widget_cap > 0) out_widget[0] = '\0';
    if (!query || !query[0]) return 0;

    int is_split = (ci_find_word(query, "split", 0) != NULL);
    int is_tip = (ci_find_word(query, "tip", 0) != NULL);
    if (!is_split && !is_tip) return 0;

    /* Require explicit currency/bill context so "split 4 people into teams" never triggers. */
    int has_bill_ctx = (strchr(query, '$') != NULL ||
                        strstr(query, "\xE2\x82\xAC") != NULL || /* € */
                        strstr(query, "\xC2\xA3") != NULL ||     /* £ */
                        ci_find_word(query, "tip", 0) != NULL ||
                        ci_find_word(query, "gratuity", 0) != NULL ||
                        ci_find_word(query, "bill", 0) != NULL ||
                        ci_find_word(query, "tab", 0) != NULL ||
                        ci_find_word(query, "check", 0) != NULL ||
                        ci_find_word(query, "dinner", 0) != NULL ||
                        ci_find_word(query, "meal", 0) != NULL ||
                        ci_find_word(query, "lunch", 0) != NULL ||
                        ci_find_word(query, "restaurant", 0) != NULL ||
                        ci_find_word(query, "subtotal", 0) != NULL ||
                        ci_find_word(query, "dollars", 0) != NULL ||
                        ci_find_word(query, "usd", 0) != NULL);
    if (!has_bill_ctx) return 0;

    double subtotal = 0.0, tip_pct = 0.0;
    int people = 1;
    int got_amt = 0, got_tip = 0, got_people = 0;

    /* 1. Extract bill amount: prefer "$X", else number after "on " / "split " / before "dollars". */
    const char *dlr = strchr(query, '$');
    if (dlr && parse_number_after_opt_dollar(dlr, &subtotal, NULL) == 0 && subtotal > 0.0) {
        got_amt = 1;
    } else if (is_tip && ci_strstr(query, "on ") != NULL) {
        const char *op = ci_strstr(query, "on ") + 3;
        if (parse_number_after_opt_dollar(op, &subtotal, NULL) == 0 && subtotal > 0.0) got_amt = 1;
    } else if (is_split) {
        const char *sp = ci_find_word(query, "split", 0) + 5;
        while (*sp && !isdigit((unsigned char)*sp) && *sp != '$') sp++;
        if (parse_number_after_opt_dollar(sp, &subtotal, NULL) == 0 && subtotal > 0.0) got_amt = 1;
    }
    if (!got_amt || subtotal <= 0.0 || subtotal > 1e7) return 0;

    /* 2. Extract tip percentage: "<num>%" or "<num> percent". */
    for (const char *p = query; *p; p++) {
        if (!isdigit((unsigned char)*p)) continue;
        char *ep = NULL;
        double v = strtod(p, &ep);
        if (ep == p || !isfinite(v) || v < 0.0 || v > 200.0) continue;
        const char *q = ep;
        while (*q == ' ' || *q == '\t') q++;
        if (*q == '%' || strncasecmp(q, "percent", 7) == 0) {
            tip_pct = v;
            got_tip = 1;
            break;
        }
        p = ep - 1;
    }

    /* 3. Extract people count: "<N|word> ways|people|friends|guests" or "between/among <N|word>". */
    if (is_split) {
        const char *bet = ci_find_word(query, "between", 0);
        if (!bet) bet = ci_find_word(query, "among", 0);
        if (bet) {
            const char *q = bet + (ci_find_word(query, "between", 0) == bet ? 7 : 5);
            if (parse_int_or_word_forward(q, &people)) got_people = 1;
        }
        if (!got_people) {
            const char *units[] = {"ways", "way", "people", "persons", "friends", "guests", "diners", NULL};
            for (int u = 0; units[u] && !got_people; u++) {
                const char *hp = ci_find_word(query, units[u], 0);
                if (!hp) continue;
                if (parse_int_or_word_before(query, hp, &people)) got_people = 1;
            }
        }
        if (!got_people) return 0;
    } else if (!got_tip) {
        return 0;
    }

    double tip_amt = subtotal * (tip_pct / 100.0);
    double total = subtotal + tip_amt;
    double per_person = total / (double)people;
    char sb[32], tb[32], totb[32], ppb[32], pctb[24];
    fmt_money_commas(subtotal, 2, sb, sizeof(sb));
    fmt_money_commas(tip_amt, 2, tb, sizeof(tb));
    fmt_money_commas(total, 2, totb, sizeof(totb));
    fmt_money_commas(per_person, 2, ppb, sizeof(ppb));
    fmt_dec_trimmed(tip_pct, 2, pctb, sizeof(pctb));

    if (is_split) {
        if (out_title && title_cap > 0) snprintf(out_title, title_cap, "Bill Split (%d ways)", people);
        if (out_snippet && snip_cap > 0) {
            snprintf(out_snippet, snip_cap,
                     "Subtotal: $%s, Tip (%s%%): $%s, Total: $%s, Per person (%d): $%s.",
                     sb, pctb, tb, totb, people, ppb);
        }
        if (out_direct && direct_cap > 0) {
            if (tip_pct > 0.0) {
                snprintf(out_direct, direct_cap,
                         "$%s + %s%% tip ($%s) = $%s total, or $%s each (%d ways).",
                         sb, pctb, tb, totb, ppb, people);
            } else {
                snprintf(out_direct, direct_cap, "$%s split %d ways is $%s each.", sb, people, ppb);
            }
        }
    } else {
        if (out_title && title_cap > 0) snprintf(out_title, title_cap, "Tip Calculator (%s%%)", pctb);
        if (out_snippet && snip_cap > 0) {
            snprintf(out_snippet, snip_cap, "Subtotal: $%s, Tip (%s%%): $%s, Total: $%s.",
                     sb, pctb, tb, totb);
        }
        if (out_direct && direct_cap > 0) {
            snprintf(out_direct, direct_cap, "A %s%% tip on $%s is $%s, for a total of $%s.",
                     pctb, sb, tb, totb);
        }
    }
    if (out_widget && widget_cap > 0) {
        wbuf_t wb;
        wbuf_init(&wb, out_widget, widget_cap);
        wbuf_appendf(&wb,
                     "{\"type\":\"bill\",\"amount\":%.2f,\"tip_pct\":%s,\"ways\":%d,"
                     "\"tip_amount\":%.2f,\"total\":%.2f,\"per_person\":%.2f}",
                     subtotal, pctb, people, tip_amt, total, per_person);
        if (wb.overflow) out_widget[0] = '\0';
    }
    return 1;
}

int tool_try_bill_split(
    const char *query,
    char *out_title,
    size_t title_cap,
    char *out_snippet,
    size_t snip_cap
) {
    return tool_try_bill_split_ex(query, out_title, title_cap, out_snippet, snip_cap, NULL, 0, NULL, 0);
}

/* --- A5b2. Deterministic Character/Letter Counter Fast-Path (0 ms) --- */

static int parse_single_target_letter(const char *p, char *out_ch, const char **out_after) {
    while (*p == ' ' || *p == '\t') p++;
    int quoted = 0;
    char qchar = 0;
    if (*p == '\'' || *p == '"') {
        quoted = 1;
        qchar = *p++;
    }
    if (!isalpha((unsigned char)*p)) return 0;
    char ch = (char)tolower((unsigned char)*p++);
    if (quoted) {
        if (*p != qchar) return 0;
        p++;
    }
    /* Optional plural suffix: "'s", "’s", or "s" (when followed by whitespace). */
    if (*p == '\'' && (p[1] == 's' || p[1] == 'S') && (p[2] == ' ' || p[2] == '\t' || p[2] == '\0')) {
        p += 2;
    } else if ((unsigned char)p[0] == 0xE2u && (unsigned char)p[1] == 0x80u &&
               (unsigned char)p[2] == 0x99u && (p[3] == 's' || p[3] == 'S') &&
               (p[4] == ' ' || p[4] == '\t' || p[4] == '\0')) {
        p += 4;
    } else if (!quoted && (*p == 's' || *p == 'S') && (p[1] == ' ' || p[1] == '\t')) {
        p++;
    }
    if (*p != ' ' && *p != '\t') return 0;
    *out_ch = ch;
    *out_after = p;
    return 1;
}

int tool_try_letter_count(
    const char *query,
    char *out_title,
    size_t title_cap,
    char *out_snippet,
    size_t snip_cap,
    char *out_direct,
    size_t direct_cap,
    char *out_widget,
    size_t widget_cap
) {
    if (out_title && title_cap > 0) out_title[0] = '\0';
    if (out_snippet && snip_cap > 0) out_snippet[0] = '\0';
    if (out_direct && direct_cap > 0) out_direct[0] = '\0';
    if (out_widget && widget_cap > 0) out_widget[0] = '\0';
    if (!query || !query[0]) return 0;

    char clean[220];
    if (tool_sanitize_search_query(query, clean, sizeof(clean)) != 0) return 0;
    size_t clen = strlen(clean);
    while (clen > 0 && (clean[clen - 1] == '?' || clean[clen - 1] == '!' ||
                        clean[clen - 1] == '.' || clean[clen - 1] == ' ')) {
        clean[--clen] = '\0';
    }

    const char *p = clean;
    int mode = 0; /* 1=how many, 2=count, 3=how many times */
    if (strncasecmp(p, "how many times does ", 20) == 0) { p += 20; mode = 3; }
    else if (strncasecmp(p, "how many times do ", 18) == 0) { p += 18; mode = 3; }
    else if (strncasecmp(p, "how many times is ", 18) == 0) { p += 18; mode = 3; }
    else if (strncasecmp(p, "how many ", 9) == 0) { p += 9; mode = 1; }
    else if (strncasecmp(p, "count ", 6) == 0) { p += 6; mode = 2; }
    else return 0;

    static const char *kOptLead[] = {
        "occurrences of the letter ", "occurrences of ", "instances of ",
        "times the letter ", "the letters ", "the letter ", "letter ", NULL
    };
    for (int i = 0; kOptLead[i]; i++) {
        size_t pl = strlen(kOptLead[i]);
        if (strncasecmp(p, kOptLead[i], pl) == 0) {
            p += pl;
            break;
        }
    }

    char target_ch = 0;
    const char *after = NULL;
    if (!parse_single_target_letter(p, &target_ch, &after)) return 0;
    while (*after == ' ' || *after == '\t') after++;

    const char *word_p = NULL;
    if (mode == 3) {
        if (strncasecmp(after, "appear in ", 10) == 0) word_p = after + 10;
        else if (strncasecmp(after, "appears in ", 11) == 0) word_p = after + 11;
        else if (strncasecmp(after, "occur in ", 9) == 0) word_p = after + 9;
        else if (strncasecmp(after, "show up in ", 11) == 0) word_p = after + 11;
        else if (strncasecmp(after, "in ", 3) == 0) word_p = after + 3;
        else return 0;
    } else {
        if (strncasecmp(after, "are in ", 7) == 0) word_p = after + 7;
        else if (strncasecmp(after, "are there in ", 13) == 0) word_p = after + 13;
        else if (strncasecmp(after, "is in ", 6) == 0) word_p = after + 6;
        else if (strncasecmp(after, "appear in ", 10) == 0) word_p = after + 10;
        else if (strncasecmp(after, "in ", 3) == 0) word_p = after + 3;
        else return 0;
    }

    while (*word_p == ' ' || *word_p == '\t') word_p++;
    if (strncasecmp(word_p, "the word ", 9) == 0) word_p += 9;
    else if (strncasecmp(word_p, "word ", 5) == 0) word_p += 5;

    char target[128];
    snprintf(target, sizeof(target), "%s", word_p);
    trim_quotes_and_ws(target);
    size_t tlen = strlen(target);
    if (tlen == 0 || tlen > 80) return 0;

    if (strncasecmp(target, "a ", 2) == 0 || strncasecmp(target, "an ", 3) == 0 ||
        strncasecmp(target, "the ", 4) == 0) {
        return 0;
    }
    int words = 0;
    for (const char *s = target; *s; ) {
        while (*s == ' ') s++;
        if (!*s) break;
        words++;
        while (*s && *s != ' ') s++;
    }
    if (words == 0 || words > 4) return 0;

    int count = 0;
    for (const unsigned char *s = (const unsigned char *)target; *s; s++) {
        if ((char)tolower(*s) == target_ch) count++;
    }

    char expr[160], res_s[24];
    snprintf(expr, sizeof(expr), "count('%c', '%s')", target_ch, target);
    snprintf(res_s, sizeof(res_s), "%d", count);

    if (out_title && title_cap > 0) snprintf(out_title, title_cap, "Letter Count");
    if (out_snippet && snip_cap > 0) {
        if (count == 1) snprintf(out_snippet, snip_cap, "There is 1 '%c' in \"%s\".", target_ch, target);
        else snprintf(out_snippet, snip_cap, "There are %d '%c's in \"%s\".", count, target_ch, target);
    }
    if (out_direct && direct_cap > 0) {
        if (count == 1) snprintf(out_direct, direct_cap, "There is 1 '%c' in \"%s\".", target_ch, target);
        else snprintf(out_direct, direct_cap, "There are %d '%c's in \"%s\".", count, target_ch, target);
    }
    if (out_widget && widget_cap > 0) {
        wbuf_t wb;
        wbuf_init(&wb, out_widget, widget_cap);
        wbuf_append_raw(&wb, "{\"type\":\"calc\",\"expression\":");
        wbuf_append_json_str(&wb, expr);
        wbuf_append_raw(&wb, ",\"result\":");
        wbuf_append_json_str(&wb, res_s);
        wbuf_append_raw(&wb, "}");
        if (wb.overflow) out_widget[0] = '\0';
    }
    return 1;
}

/* --- A5c. 0ms Local Dev Utilities (Base Convert, Base64, SHA-256) --- */

static const char kB64[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

static int b64_val(unsigned char c) {
    if (c >= 'A' && c <= 'Z') return c - 'A';
    if (c >= 'a' && c <= 'z') return c - 'a' + 26;
    if (c >= '0' && c <= '9') return c - '0' + 52;
    if (c == '+') return 62;
    if (c == '/') return 63;
    return -1;
}

static size_t base64_encode(const unsigned char *in, size_t len, char *out, size_t cap) {
    size_t w = 0;
    for (size_t i = 0; i < len && w + 5 < cap; i += 3) {
        uint32_t n = ((uint32_t)in[i] << 16) |
                     ((i + 1 < len) ? ((uint32_t)in[i + 1] << 8) : 0u) |
                     ((i + 2 < len) ? (uint32_t)in[i + 2] : 0u);
        out[w++] = kB64[(n >> 18) & 63u];
        out[w++] = kB64[(n >> 12) & 63u];
        out[w++] = (i + 1 < len) ? kB64[(n >> 6) & 63u] : '=';
        out[w++] = (i + 2 < len) ? kB64[n & 63u] : '=';
    }
    out[w] = '\0';
    return w;
}

static int base64_decode(const char *in, unsigned char *out, size_t cap, size_t *out_len) {
    size_t ilen = strlen(in);
    if (ilen == 0 || (ilen % 4) != 0) return -1;
    size_t w = 0;
    for (size_t i = 0; i < ilen; i += 4) {
        int a = b64_val((unsigned char)in[i]);
        int b = b64_val((unsigned char)in[i + 1]);
        int c = (in[i + 2] == '=') ? -2 : b64_val((unsigned char)in[i + 2]);
        int d = (in[i + 3] == '=') ? -2 : b64_val((unsigned char)in[i + 3]);
        if (a < 0 || b < 0 || c == -1 || d == -1) return -1;
        if (c == -2 && d != -2) return -1;
        uint32_t n = ((uint32_t)a << 18) | ((uint32_t)b << 12) |
                     ((c >= 0 ? (uint32_t)c : 0u) << 6) |
                     (d >= 0 ? (uint32_t)d : 0u);
        if (w + 1 >= cap) return -1;
        out[w++] = (unsigned char)((n >> 16) & 0xFFu);
        if (c >= 0) {
            if (w + 1 >= cap) return -1;
            out[w++] = (unsigned char)((n >> 8) & 0xFFu);
        }
        if (d >= 0) {
            if (w + 1 >= cap) return -1;
            out[w++] = (unsigned char)(n & 0xFFu);
        }
    }
    out[w] = '\0';
    if (out_len) *out_len = w;
    return 0;
}

static uint32_t rotr32(uint32_t x, uint32_t n) { return (x >> n) | (x << (32u - n)); }

static void sha256_hex(const unsigned char *data, size_t len, char out_hex[65]) {
    static const uint32_t K[64] = {
        0x428a2f98u,0x71374491u,0xb5c0fbcfu,0xe9b5dba5u,0x3956c25bu,0x59f111f1u,0x923f82a4u,0xab1c5ed5u,
        0xd807aa98u,0x12835b01u,0x243185beu,0x550c7dc3u,0x72be5d74u,0x80deb1feu,0x9bdc06a7u,0xc19bf174u,
        0xe49b69c1u,0xefbe4786u,0x0fc19dc6u,0x240ca1ccu,0x2de92c6fu,0x4a7484aau,0x5cb0a9dcu,0x76f988dau,
        0x983e5152u,0xa831c66du,0xb00327c8u,0xbf597fc7u,0xc6e00bf3u,0xd5a79147u,0x06ca6351u,0x14292967u,
        0x27b70a85u,0x2e1b2138u,0x4d2c6dfcu,0x53380d13u,0x650a7354u,0x766a0abbu,0x81c2c92eu,0x92722c85u,
        0xa2bfe8a1u,0xa81a664bu,0xc24b8b70u,0xc76c51a3u,0xd192e819u,0xd6990624u,0xf40e3585u,0x106aa070u,
        0x19a4c116u,0x1e376c08u,0x2748774cu,0x34b0bcb5u,0x391c0cb3u,0x4ed8aa4au,0x5b9cca4fu,0x682e6ff3u,
        0x748f82eeu,0x78a5636fu,0x84c87814u,0x8cc70208u,0x90befffau,0xa4506cebu,0xbef9a3f7u,0xc67178f2u
    };
    uint32_t H[8] = {
        0x6a09e667u,0xbb67ae85u,0x3c6ef372u,0xa54ff53au,
        0x510e527fu,0x9b05688cu,0x1f83d9abu,0x5be0cd19u
    };
    size_t padded_len = ((len + 9u + 63u) / 64u) * 64u;
    unsigned char block[64];
    uint32_t W[64];
    for (size_t off = 0; off < padded_len; off += 64u) {
        for (size_t i = 0; i < 64u; i++) {
            size_t idx = off + i;
            if (idx < len) block[i] = data[idx];
            else if (idx == len) block[i] = 0x80u;
            else if (idx >= padded_len - 8u) {
                uint64_t bitlen = (uint64_t)len * 8u;
                size_t shift = (padded_len - 1u - idx) * 8u;
                block[i] = (unsigned char)((bitlen >> shift) & 0xFFu);
            } else {
                block[i] = 0;
            }
        }
        for (int i = 0; i < 16; i++) {
            W[i] = ((uint32_t)block[i*4] << 24) | ((uint32_t)block[i*4+1] << 16) |
                   ((uint32_t)block[i*4+2] << 8) | (uint32_t)block[i*4+3];
        }
        for (int i = 16; i < 64; i++) {
            uint32_t s0 = rotr32(W[i-15], 7) ^ rotr32(W[i-15], 18) ^ (W[i-15] >> 3);
            uint32_t s1 = rotr32(W[i-2], 17) ^ rotr32(W[i-2], 19) ^ (W[i-2] >> 10);
            W[i] = W[i-16] + s0 + W[i-7] + s1;
        }
        uint32_t a=H[0], b=H[1], c=H[2], d=H[3], e=H[4], f=H[5], g=H[6], h=H[7];
        for (int i = 0; i < 64; i++) {
            uint32_t S1 = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25);
            uint32_t ch = (e & f) ^ ((~e) & g);
            uint32_t t1 = h + S1 + ch + K[i] + W[i];
            uint32_t S0 = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22);
            uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            uint32_t t2 = S0 + maj;
            h=g; g=f; f=e; e=d+t1; d=c; c=b; b=a; a=t1+t2;
        }
        H[0]+=a; H[1]+=b; H[2]+=c; H[3]+=d; H[4]+=e; H[5]+=f; H[6]+=g; H[7]+=h;
    }
    for (int i = 0; i < 8; i++) snprintf(out_hex + i * 8, 9, "%08x", H[i]);
    out_hex[64] = '\0';
}

int tool_try_dev_util(
    const char *query,
    char *out_title,
    size_t title_cap,
    char *out_snippet,
    size_t snip_cap
) {
    if (out_title && title_cap > 0) out_title[0] = '\0';
    if (out_snippet && snip_cap > 0) out_snippet[0] = '\0';
    if (!query || !query[0]) return 0;

    const char *trim_q = query;
    while (*trim_q && isspace((unsigned char)*trim_q)) trim_q++;
    int has_quote = (strchr(trim_q, '"') != NULL || strchr(trim_q, '\'') != NULL);
    int has_explicit_pattern = (ci_strstr(trim_q, "hash of ") != NULL ||
                                strncasecmp(trim_q, "encode ", 7) == 0 ||
                                strncasecmp(trim_q, "base64 encode ", 14) == 0 ||
                                strncasecmp(trim_q, "b64 encode ", 11) == 0 ||
                                strncasecmp(trim_q, "base64 decode ", 14) == 0 ||
                                strncasecmp(trim_q, "b64 decode ", 11) == 0);
    if (!has_quote && !has_explicit_pattern &&
        (ci_strstr(trim_q, "used for") != NULL ||
         ci_find_word(trim_q, "explain", 0) != NULL ||
         ci_strstr(trim_q, "how does") != NULL ||
         ci_strstr(trim_q, "what does") != NULL ||
         ci_strstr(trim_q, "why ") != NULL ||
         ci_strstr(trim_q, "difference between") != NULL ||
         ci_find_word(trim_q, "vs", 0) != NULL)) {
        return 0;
    }

    /* 1. Base64 encode/decode */
    if (ci_strstr(query, "base64 encode ") != NULL || ci_strstr(query, "b64 encode ") != NULL) {
        const char *p = ci_strstr(query, "encode ") + 7;
        char payload[200];
        snprintf(payload, sizeof(payload), "%s", p);
        trim_quotes_and_ws(payload);
        if (!payload[0]) return 0;
        char enc[320];
        base64_encode((const unsigned char *)payload, strlen(payload), enc, sizeof(enc));
        if (out_title && title_cap > 0) snprintf(out_title, title_cap, "Base64 Encode");
        if (out_snippet && snip_cap > 0) snprintf(out_snippet, snip_cap, "base64(\"%s\") = %s", payload, enc);
        return 1;
    }
    if (ci_strstr(query, "base64 decode ") != NULL || ci_strstr(query, "b64 decode ") != NULL) {
        const char *p = ci_strstr(query, "decode ") + 7;
        char payload[256];
        snprintf(payload, sizeof(payload), "%s", p);
        trim_quotes_and_ws(payload);
        unsigned char dec[200];
        size_t dlen = 0;
        if (!payload[0] || base64_decode(payload, dec, sizeof(dec), &dlen) != 0) return 0;
        for (size_t i = 0; i < dlen; i++) {
            if (dec[i] < 0x20u && dec[i] != '\t' && dec[i] != '\n') return 0;
        }
        if (out_title && title_cap > 0) snprintf(out_title, title_cap, "Base64 Decode");
        if (out_snippet && snip_cap > 0) snprintf(out_snippet, snip_cap, "base64_decode(\"%s\") = %s", payload, (char *)dec);
        return 1;
    }

    /* 2. SHA-256 */
    if (ci_strstr(query, "sha256") != NULL || ci_strstr(query, "sha-256") != NULL) {
        const char *p = ci_strstr(query, " of ");
        if (p) p += 4;
        else {
            p = ci_strstr(query, "sha256");
            if (p) p += 6;
            else { p = ci_strstr(query, "sha-256"); if (p) p += 7; }
        }
        if (!p) return 0;
        while (*p == ' ' || *p == '\t' || *p == ':') p++;
        if (strncasecmp(p, "hash ", 5) == 0) p += 5;
        char payload[200];
        snprintf(payload, sizeof(payload), "%s", p);
        trim_quotes_and_ws(payload);
        if (!payload[0]) return 0;
        char hex[65];
        sha256_hex((const unsigned char *)payload, strlen(payload), hex);
        if (out_title && title_cap > 0) snprintf(out_title, title_cap, "SHA-256");
        if (out_snippet && snip_cap > 0) snprintf(out_snippet, snip_cap, "SHA-256(\"%s\") = %s", payload, hex);
        return 1;
    }

    /* 3. Strict integer base conversions: "[convert] <num> to|in hex|binary|octal|decimal" */
    const char *s = query;
    while (*s && isspace((unsigned char)*s)) s++;
    if (strncasecmp(s, "convert ", 8) == 0) s += 8;
    while (*s && isspace((unsigned char)*s)) s++;
    int src_base = 10;
    const char *num_s = s;
    if (s[0] == '0' && (s[1] == 'x' || s[1] == 'X')) { src_base = 16; num_s = s + 2; }
    else if (s[0] == '0' && (s[1] == 'b' || s[1] == 'B')) { src_base = 2; num_s = s + 2; }
    else if (s[0] == '0' && (s[1] == 'o' || s[1] == 'O')) { src_base = 8; num_s = s + 2; }

    char *ep = NULL;
    errno = 0;
    unsigned long long val = strtoull(num_s, &ep, src_base);
    if (ep == num_s || errno == ERANGE) return 0;
    const char *p = ep;
    while (*p == ' ' || *p == '\t') p++;
    if (strncasecmp(p, "to ", 3) == 0) p += 3;
    else if (strncasecmp(p, "in ", 3) == 0) p += 3;
    else return 0;
    while (*p == ' ' || *p == '\t') p++;

    char target[24];
    size_t tl = 0;
    while (*p && isalpha((unsigned char)*p) && tl + 1 < sizeof(target)) target[tl++] = (char)tolower((unsigned char)*p++);
    target[tl] = '\0';
    while (*p == ' ' || *p == '\t' || *p == '?') p++;
    if (*p != '\0') return 0;

    char in_tok[64];
    size_t inl = (size_t)(ep - s);
    if (inl >= sizeof(in_tok)) inl = sizeof(in_tok) - 1;
    memcpy(in_tok, s, inl);
    in_tok[inl] = '\0';

    char res[80];
    if (strcmp(target, "hex") == 0 || strcmp(target, "hexadecimal") == 0) {
        snprintf(res, sizeof(res), "0x%llX", val);
    } else if (strcmp(target, "bin") == 0 || strcmp(target, "binary") == 0) {
        if (val == 0) snprintf(res, sizeof(res), "0b0");
        else {
            char bits[68];
            int bi = 0;
            unsigned long long tmp = val;
            while (tmp > 0 && bi < 64) { bits[bi++] = (tmp & 1ULL) ? '1' : '0'; tmp >>= 1; }
            res[0] = '0'; res[1] = 'b';
            for (int i = 0; i < bi; i++) res[2 + i] = bits[bi - 1 - i];
            res[2 + bi] = '\0';
        }
    } else if (strcmp(target, "oct") == 0 || strcmp(target, "octal") == 0) {
        snprintf(res, sizeof(res), "0o%llo", val);
    } else if (strcmp(target, "dec") == 0 || strcmp(target, "decimal") == 0) {
        if (src_base == 10) return 0;
        snprintf(res, sizeof(res), "%llu", val);
    } else {
        return 0;
    }

    if (out_title && title_cap > 0) snprintf(out_title, title_cap, "Base Conversion");
    if (out_snippet && snip_cap > 0) snprintf(out_snippet, snip_cap, "%s in %s is %s.", in_tok, target, res);
    return 1;
}

/* --- A5d. Place Abbreviation Expansion + Superlative Location Matcher --- */

int tool_expand_place_abbrevs(const char *query, char *out, size_t out_cap) {
    if (!out || out_cap == 0) return 0;
    out[0] = '\0';
    if (!query || !query[0]) return 0;

    static const struct {
        const char *abbr;
        const char *full;
        int         require_upper_or_prep;
    } kAbbr[] = {
        {"washington, d.c.", "Washington, D.C.", 0},
        {"washington d.c.", "Washington, D.C.", 0},
        {"washington, dc", "Washington, D.C.", 0},
        {"washington dc", "Washington, D.C.", 0},
        {"l.a.", "Los Angeles", 0},
        {"n.y.c.", "New York City", 0},
        {"s.f.", "San Francisco", 0},
        {"d.c.", "Washington, D.C.", 0},
        {"u.k.", "United Kingdom", 0},
        {"u.s.a.", "United States", 0},
        {"u.s.", "United States", 0},
        {"u.a.e.", "United Arab Emirates", 0},
        {"nyc", "New York City", 0},
        {"uae", "United Arab Emirates", 0},
        {"usa", "United States", 0},
        {"la", "Los Angeles", 0},
        {"sf", "San Francisco", 0},
        {"dc", "Washington, D.C.", 0},
        {"uk", "United Kingdom", 0},
        {"us", "United States", 1},
        {NULL, NULL, 0}
    };

    size_t w = 0;
    int changed = 0;
    const char *p = query;
    while (*p && w + 1 < out_cap) {
        int matched = 0;
        int at_wb = (p == query || !isalnum((unsigned char)p[-1]));
        if (at_wb) {
            for (int i = 0; kAbbr[i].abbr; i++) {
                size_t al = strlen(kAbbr[i].abbr);
                if (strncasecmp(p, kAbbr[i].abbr, al) != 0) continue;
                char after = p[al];
                if (isalnum((unsigned char)after)) continue;
                if (kAbbr[i].require_upper_or_prep) {
                    int is_upper = (isupper((unsigned char)p[0]) && isupper((unsigned char)p[1]));
                    int after_prep = 0;
                    if (p - query >= 3 && strncasecmp(p - 3, "in ", 3) == 0) after_prep = 1;
                    else if (p - query >= 4 && strncasecmp(p - 4, "the ", 4) == 0) after_prep = 1;
                    else if (p - query >= 3 && strncasecmp(p - 3, "of ", 3) == 0) after_prep = 1;
                    if (!is_upper && !after_prep) continue;
                }
                size_t fl = strlen(kAbbr[i].full);
                if (w + fl + 1 >= out_cap) break;
                memcpy(out + w, kAbbr[i].full, fl);
                w += fl;
                p += al;
                changed = 1;
                matched = 1;
                break;
            }
        }
        if (!matched) out[w++] = *p++;
    }
    out[w] = '\0';
    return changed;
}

int tool_match_superlative_location_query(const char *query, char *out_expanded, size_t out_cap) {
    if (out_expanded && out_cap > 0) out_expanded[0] = '\0';
    if (!query || !query[0]) return 0;
    static const char *kSupLoc[] = {
        "tallest building in ",
        "highest mountain in ",
        "largest city in ",
        "longest river in ",
        "deepest lake in ",
        "oldest university in ",
        NULL
    };
    for (int i = 0; kSupLoc[i]; i++) {
        const char *p = ci_strstr(query, kSupLoc[i]);
        if (p) {
            const char *rest = p + strlen(kSupLoc[i]);
            while (*rest == ' ' || *rest == '\t') rest++;
            size_t rl = strlen(rest);
            while (rl > 0 && (rest[rl - 1] == '?' || rest[rl - 1] == '!' || rest[rl - 1] == '.' || rest[rl - 1] == ' ')) rl--;
            if (rl >= 2) {
                if (out_expanded && out_cap > 0) tool_expand_place_abbrevs(query, out_expanded, out_cap);
                return 1;
            }
        }
    }
    /* Also ground explicit height/measurement queries (e.g. "Empire State Building height")
     * via the overlapped prefill fast-path so falsely-confident hallucinations cannot slip through. */
    if (ci_find_word(query, "height", 0) != NULL ||
        ci_strstr(query, "how tall ") != NULL) {
        char ent[96];
        if (tool_extract_entity_candidate(query, ent, sizeof(ent)) == 0) {
            if (out_expanded && out_cap > 0) tool_expand_place_abbrevs(query, out_expanded, out_cap);
            return 1;
        }
    }
    return 0;
}

/* --- A5e. Rich Tools: Apple iTunes Music, YouTube Search, TheMealDB Recipes --- */

static void strip_trailing_punct_ws(char *s) {
    size_t l = strlen(s);
    while (l > 0 && (s[l - 1] == ' ' || s[l - 1] == '\t' || s[l - 1] == '?' ||
                     s[l - 1] == '!' || s[l - 1] == '.' || s[l - 1] == ',')) {
        s[--l] = '\0';
    }
}

int tool_match_music_query(const char *query, char *out_term, size_t term_cap) {
    if (out_term && term_cap > 0) out_term[0] = '\0';
    if (!query || !query[0] || !out_term || term_cap < 2) return 0;
    if (tool_has_hardware_ring_intent(query)) return 0;

    char clean[220];
    if (tool_sanitize_search_query(query, clean, sizeof(clean)) != 0) return 0;
    strip_trailing_punct_ws(clean);
    if (strlen(clean) < 4) return 0;

    /* Never hijack YouTube video asks, hardware/trivia/stock/recipe prompts. */
    if (ci_find_word(clean, "youtube", 0) != NULL ||
        ci_find_word(clean, "recipe", 0) != NULL ||
        ci_find_word(clean, "stock", 0) != NULL ||
        ci_strstr(clean, "who won") != NULL ||
        ci_strstr(clean, "sound of ") != NULL ||
        ci_strstr(clean, "what does a ") != NULL ||
        ci_strstr(clean, "bird song") != NULL ||
        ci_strstr(clean, "whale song") != NULL ||
        ci_strstr(clean, "swan song") != NULL ||
        ci_strstr(clean, "role play") != NULL ||
        ci_strstr(clean, "roleplay") != NULL ||
        ci_strstr(clean, "photo album") != NULL ||
        ci_strstr(clean, "wedding album") != NULL ||
        ci_strstr(clean, "sticker album") != NULL ||
        ci_strstr(clean, "movie preview") != NULL ||
        ci_strstr(clean, "sneak preview") != NULL ||
        ci_strstr(clean, "print preview") != NULL ||
        ci_strstr(clean, "file preview") != NULL ||
        ci_strstr(clean, "code preview") != NULL ||
        ci_strstr(clean, "how to write a song") != NULL ||
        ci_strstr(clean, "what is an album") != NULL) {
        return 0;
    }

    const char *p = clean;
    if (strncasecmp(p, "can you ", 8) == 0) p += 8;
    else if (strncasecmp(p, "could you ", 10) == 0) p += 10;
    else if (strncasecmp(p, "please ", 7) == 0) p += 7;
    while (*p == ' ') p++;

    int matched = 0, is_play = 0;
    static const char *kMusicLeads[] = {
        "recommend a song about ", "recommend a song like ", "recommend a song by ",
        "recommend a song ", "recommend songs by ", "recommend songs ",
        "recommend music by ", "recommend music ",
        "find the song ", "find a song ", "find song ",
        "search for the song ", "search music for ", "search music ",
        "songs by ", "music by ", "tracks by ", "track by ",
        "who sings ", "who sang ",
        "listen to the song ", "listen to ",
        "preview the song ", "preview song ", "preview ",
        "the song ", "song ", "the album ", "album ",
        "play the song ", "play music by ", "play ",
        NULL
    };
    for (int i = 0; kMusicLeads[i]; i++) {
        size_t pl = strlen(kMusicLeads[i]);
        if (strncasecmp(p, kMusicLeads[i], pl) == 0 && p[pl] != '\0') {
            if (strcmp(kMusicLeads[i], "play ") == 0) is_play = 1;
            p += pl;
            matched = 1;
            break;
        }
    }
    if (!matched) return 0;

    if (is_play) {
        static const char *kNonMusicPlay[] = {
            "chess", "checkers", "poker", "blackjack", "cards", "a game", "games",
            "video game", "video games", "minecraft", "fortnite", "roblox", "tetris",
            "soccer", "football", "basketball", "tennis", "golf", "baseball", "hockey",
            "piano", "guitar", "drums", "violin", "flute", "trumpet", "saxophone",
            "dead", "fair", "along", "nice", "safe", "dumb", "hard", "pretend",
            "with ", "against ", "around", "on words", "it ", "this ", "that ",
            "a joke", "a trick", "a prank", "a video", "music", NULL
        };
        for (int i = 0; kNonMusicPlay[i]; i++) {
            size_t nl = strlen(kNonMusicPlay[i]);
            if (strncasecmp(p, kNonMusicPlay[i], nl) == 0 &&
                (kNonMusicPlay[i][nl - 1] == ' ' || p[nl] == '\0' || p[nl] == ' ')) {
                if (strcmp(kNonMusicPlay[i], "music") == 0 && strncasecmp(p, "music by ", 9) == 0) {
                    p += 9;
                    break;
                }
                return 0;
            }
        }
    }

    char term[160];
    snprintf(term, sizeof(term), "%s", p);
    trim_quotes_and_ws(term);
    strip_trailing_punct_ws(term);
    static const char *kMusicTrail[] = {
        " on spotify", " on apple music", " song", " please", NULL
    };
    for (int i = 0; kMusicTrail[i]; i++) {
        size_t tl = strlen(term), kl = strlen(kMusicTrail[i]);
        if (tl > kl && strcasecmp(term + tl - kl, kMusicTrail[i]) == 0) {
            term[tl - kl] = '\0';
            strip_trailing_punct_ws(term);
        }
    }
    if (strlen(term) < 2) return 0;
    snprintf(out_term, term_cap, "%s", term);
    return 1;
}

typedef struct {
    char    title[160];
    char    base_title[160];
    char    artist[128];
    char    artist_norm[128];
    char    album[160];
    char    year[8];
    char    release_date[12];
    char    genre[48];
    int64_t duration_ms;
    char    artwork[320];
    char    preview_url[384];
    char    apple_url[384];
    char    youtube_url[384];
    int     orig_idx;
    int     is_exact;
    int     is_sub;
    int     is_demoted;
    int     is_single;
    int     artist_match;
} itunes_track_t;

static void music_normalize_text(const char *src, int strip_feat, char *dst, size_t dst_cap) {
    if (!dst || dst_cap == 0) return;
    dst[0] = '\0';
    if (!src) return;
    char tmp[160];
    size_t w = 0;
    int prev_sp = 1;
    for (const unsigned char *p = (const unsigned char *)src; *p && w + 1 < sizeof(tmp); p++) {
        unsigned char c = *p;
        if (c == ' ' || c == '\t' || c == '\r' || c == '\n') {
            if (!prev_sp) { tmp[w++] = ' '; prev_sp = 1; }
        } else {
            tmp[w++] = (char)tolower(c);
            prev_sp = 0;
        }
    }
    while (w > 0 && tmp[w - 1] == ' ') w--;
    tmp[w] = '\0';

    if (strip_feat) {
        /* Strip trailing "(feat. ...)", "[feat. ...]", "(ft. ...)", "[ft. ...]". */
        for (;;) {
            size_t tl = strlen(tmp);
            if (tl < 6 || (tmp[tl - 1] != ')' && tmp[tl - 1] != ']')) break;
            char open = (tmp[tl - 1] == ')') ? '(' : '[';
            char *op = strrchr(tmp, open);
            if (!op || op == tmp) break;
            const char *in = op + 1;
            while (*in == ' ') in++;
            if (strncmp(in, "feat.", 5) == 0 || strncmp(in, "feat ", 5) == 0 ||
                strncmp(in, "ft.", 3) == 0 || strncmp(in, "ft ", 3) == 0 ||
                strncmp(in, "with ", 5) == 0) {
                while (op > tmp && op[-1] == ' ') op--;
                *op = '\0';
                continue;
            }
            break;
        }
    }
    snprintf(dst, dst_cap, "%s", tmp);
}

static int itunes_is_valid_date(const char *d) {
    if (!d || strlen(d) < 10) return 0;
    return isdigit((unsigned char)d[0]) && isdigit((unsigned char)d[1]) &&
           isdigit((unsigned char)d[2]) && isdigit((unsigned char)d[3]) &&
           d[4] == '-' && isdigit((unsigned char)d[5]) && isdigit((unsigned char)d[6]) &&
           d[7] == '-' && isdigit((unsigned char)d[8]) && isdigit((unsigned char)d[9]);
}

static int itunes_track_better(const itunes_track_t *a, const itunes_track_t *b, int is_artist_query) {
    if (is_artist_query) {
        if (a->artist_match != b->artist_match) return a->artist_match > b->artist_match;
        if (a->is_demoted != b->is_demoted) return a->is_demoted < b->is_demoted;
        return a->orig_idx < b->orig_idx;
    }
    if (a->is_demoted != b->is_demoted) return a->is_demoted < b->is_demoted;
    if (a->is_exact != b->is_exact) return a->is_exact > b->is_exact;
    if (a->is_exact && b->is_exact && !a->is_demoted) {
        int da = itunes_is_valid_date(a->release_date);
        int db = itunes_is_valid_date(b->release_date);
        if (da && db) {
            int cmp = strcmp(a->release_date, b->release_date);
            if (cmp != 0) return cmp < 0;
        } else if (da != db) {
            return da > db;
        } else if (a->year[0] && b->year[0]) {
            int cmp = strcmp(a->year, b->year);
            if (cmp != 0) return cmp < 0;
        } else if (a->year[0] != b->year[0]) {
            return a->year[0] != '\0';
        }
        if (a->is_single != b->is_single) return a->is_single < b->is_single;
        return a->orig_idx < b->orig_idx;
    }
    if (a->is_sub != b->is_sub) return a->is_sub > b->is_sub;
    if (a->artist_match != b->artist_match) return a->artist_match > b->artist_match;
    if (a->is_single != b->is_single) return a->is_single < b->is_single;
    return a->orig_idx < b->orig_idx;
}

int tool_parse_itunes_music(
    const char *json,
    const char *query,
    char *out_title,
    size_t title_cap,
    char *out_snippet,
    size_t snip_cap,
    char *out_widget,
    size_t widget_cap
) {
    if (out_title && title_cap > 0) out_title[0] = '\0';
    if (out_snippet && snip_cap > 0) out_snippet[0] = '\0';
    if (out_widget && widget_cap > 0) out_widget[0] = '\0';
    if (!json || !json[0]) return -1;

    const char *end = json + strlen(json);
    const char *arr = NULL, *arr_end = NULL;
    if (json_obj_find_member(json, end, "results", &arr, &arr_end) != 0 || *arr != '[') return -1;

    enum { ITUNES_MAX_TRACKS = 15 };
    itunes_track_t *tracks = (itunes_track_t *)calloc(ITUNES_MAX_TRACKS, sizeof(itunes_track_t));
    if (!tracks) return -1;
    int ntracks = 0;
    int artist_hits = 0;

    char qnorm[160] = "";
    if (query && query[0]) music_normalize_text(query, 1, qnorm, sizeof(qnorm));

    int want_remix = (qnorm[0] && (ci_find_word(qnorm, "remix", 0) != NULL ||
                                    ci_find_word(qnorm, "live", 0) != NULL));
    int want_cover = (qnorm[0] && (ci_strstr(qnorm, "kidz") != NULL || ci_find_word(qnorm, "cover", 0) != NULL ||
                                    ci_strstr(qnorm, "karaoke") != NULL || ci_strstr(qnorm, "lullaby") != NULL ||
                                    ci_strstr(qnorm, "acoustic") != NULL || ci_find_word(qnorm, "piano", 0) != NULL ||
                                    ci_strstr(qnorm, "8-bit") != NULL || ci_strstr(qnorm, "instrumental") != NULL ||
                                    ci_strstr(qnorm, "tribute") != NULL || ci_strstr(qnorm, "workout") != NULL));
    const char *p = arr + 1;
    while (ntracks < ITUNES_MAX_TRACKS) {
        skip_ws_end(&p, arr_end);
        if (p < arr_end && *p == ',') { p++; skip_ws_end(&p, arr_end); }
        if (p >= arr_end || *p != '{') break;
        const char *oe = json_skip_value(p, arr_end);
        if (!oe) break;

        char kind[24] = "";
        json_obj_get_str(p, oe, "kind", kind, sizeof(kind));
        if (kind[0] && strcasecmp(kind, "song") != 0) { p = oe; continue; }

        itunes_track_t *t = &tracks[ntracks];
        memset(t, 0, sizeof(*t));
        if (json_obj_get_str(p, oe, "trackName", t->title, sizeof(t->title)) != 0 || !t->title[0] ||
            json_obj_get_str(p, oe, "artistName", t->artist, sizeof(t->artist)) != 0 || !t->artist[0]) {
            p = oe;
            continue;
        }
        json_obj_get_str(p, oe, "collectionName", t->album, sizeof(t->album));
        json_obj_get_str(p, oe, "primaryGenreName", t->genre, sizeof(t->genre));
        char rel[40] = "";
        if (json_obj_get_str(p, oe, "releaseDate", rel, sizeof(rel)) == 0) {
            if (strlen(rel) >= 4) {
                memcpy(t->year, rel, 4);
                t->year[4] = '\0';
            }
            if (itunes_is_valid_date(rel)) {
                memcpy(t->release_date, rel, 10);
                t->release_date[10] = '\0';
            }
        }
        double dms = 0.0;
        if (json_obj_get_num(p, oe, "trackTimeMillis", &dms) == 0 && dms > 0.0) {
            t->duration_ms = (int64_t)llround(dms);
        }
        char art[320] = "", prv[384] = "", view[384] = "";
        json_obj_get_str(p, oe, "artworkUrl100", art, sizeof(art));
        json_obj_get_str(p, oe, "previewUrl", prv, sizeof(prv));
        json_obj_get_str(p, oe, "trackViewUrl", view, sizeof(view));
        if (is_safe_http_url(art)) snprintf(t->artwork, sizeof(t->artwork), "%s", art);
        if (is_safe_http_url(prv)) snprintf(t->preview_url, sizeof(t->preview_url), "%s", prv);
        if (is_safe_http_url(view)) snprintf(t->apple_url, sizeof(t->apple_url), "%s", view);

        char ytq[200], ytenc[320];
        snprintf(ytq, sizeof(ytq), "%.96s %.96s", t->title, t->artist);
        tool_url_encode(ytq, ytenc, sizeof(ytenc));
        snprintf(t->youtube_url, sizeof(t->youtube_url), "https://www.youtube.com/results?search_query=%s", ytenc);

        music_normalize_text(t->title, 1, t->base_title, sizeof(t->base_title));
        music_normalize_text(t->artist, 0, t->artist_norm, sizeof(t->artist_norm));
        t->orig_idx = ntracks;
        t->is_single = (!t->album[0] || ci_strstr(t->album, "Single") != NULL) ? 1 : 0;

        if (qnorm[0]) {
            t->is_exact = (strcmp(t->base_title, qnorm) == 0) ? 1 : 0;
            t->is_sub = (!t->is_exact && ci_strstr(t->base_title, qnorm) != NULL) ? 1 : 0;
            t->artist_match = (ci_strstr(t->artist_norm, qnorm) != NULL) ? 1 : 0;
            if (t->artist_match) artist_hits++;

            int dem = 0;
            if (!want_remix && (ci_find_word(t->title, "remix", 0) != NULL ||
                                ci_find_word(t->title, "live", 0) != NULL ||
                                ci_strstr(t->title, "country version") != NULL ||
                                ci_strstr(t->title, "apple music sessions") != NULL ||
                                ci_strstr(t->title, "muppets") != NULL)) {
                dem = 1;
            }
            if (!want_cover && (ci_strstr(t->title, "karaoke") != NULL || ci_strstr(t->artist, "karaoke") != NULL ||
                                ci_strstr(t->artist, "tribute") != NULL || ci_strstr(t->artist, "kidz bop") != NULL ||
                                ci_strstr(t->album, "kidz bop") != NULL || ci_strstr(t->title, "lullaby") != NULL ||
                                ci_strstr(t->album, "lullaby") != NULL || ci_strstr(t->artist, "lullapop") != NULL ||
                                ci_strstr(t->artist, "rockabye") != NULL || ci_strstr(t->artist, "vitamin string") != NULL ||
                                ci_strstr(t->artist, "piano") != NULL || ci_find_word(t->title, "piano", 0) != NULL ||
                                ci_strstr(t->artist, "power music") != NULL || ci_strstr(t->title, "workout mix") != NULL ||
                                ci_strstr(t->title, "8-bit") != NULL || ci_strstr(t->title, "acoustic") != NULL ||
                                ci_strstr(t->title, "instrumental") != NULL || ci_strstr(t->title, "string quartet") != NULL ||
                                ci_strstr(t->title, "music box") != NULL || ci_strstr(t->title, "rendition") != NULL ||
                                ci_find_word(t->title, "cover", 0) != NULL || ci_strstr(t->genre, "children") != NULL)) {
                dem = 1;
            }
            t->is_demoted = dem;
        }
        ntracks++;
        p = oe;
    }
    if (ntracks == 0) {
        free(tracks);
        return -1;
    }

    int is_artist_query = (artist_hits >= 2 && artist_hits * 3 >= ntracks);
    for (int i = 1; i < ntracks; i++) {
        itunes_track_t key = tracks[i];
        int j = i - 1;
        while (j >= 0 && itunes_track_better(&key, &tracks[j], is_artist_query)) {
            tracks[j + 1] = tracks[j];
            j--;
        }
        tracks[j + 1] = key;
    }

    /* Deduplicate by (normalized base_title, normalized artist) when emitting top 3. */
    int emit_idx[3];
    int emit_n = 0;
    for (int i = 0; i < ntracks && emit_n < 3; i++) {
        int dup = 0;
        for (int k = 0; k < emit_n; k++) {
            const itunes_track_t *prev = &tracks[emit_idx[k]];
            if (strcmp(prev->base_title, tracks[i].base_title) == 0 &&
                strcmp(prev->artist_norm, tracks[i].artist_norm) == 0) {
                dup = 1;
                break;
            }
        }
        if (!dup) emit_idx[emit_n++] = i;
    }
    const itunes_track_t *t0 = &tracks[emit_idx[0]];

    if (out_title && title_cap > 0) {
        snprintf(out_title, title_cap, "%s - %s", t0->title, t0->artist);
    }
    if (out_snippet && snip_cap > 0) {
        char buf[320];
        size_t w = 0;
        int n = 0;
        if (t0->album[0] && t0->year[0]) {
            n = snprintf(buf, sizeof(buf), "%s by %s (%s, %s)",
                         t0->title, t0->artist, t0->album, t0->year);
        } else {
            n = snprintf(buf, sizeof(buf), "%s by %s", t0->title, t0->artist);
        }
        if (n > 0) w = ((size_t)n < sizeof(buf)) ? (size_t)n : sizeof(buf) - 1;
        if (emit_n >= 2 && w < 140) {
            const itunes_track_t *t1 = &tracks[emit_idx[1]];
            int n2 = snprintf(buf + w, sizeof(buf) - w, "; also %s by %s%s%s%s",
                              t1->title, t1->artist,
                              t1->year[0] ? " (" : "",
                              t1->year[0] ? t1->year : "",
                              t1->year[0] ? ")" : "");
            if (n2 > 0 && w + (size_t)n2 <= 178) w += (size_t)n2;
        }
        if (w + 2 < sizeof(buf) && w < 179) { buf[w++] = '.'; buf[w] = '\0'; }
        compact_copy_chars(buf, out_snippet, snip_cap, 180);
    }
    if (out_widget && widget_cap > 0) {
        wbuf_t wb;
        wbuf_init(&wb, out_widget, widget_cap);
        wbuf_append_raw(&wb, "{\"type\":\"music\",\"query\":");
        wbuf_append_json_str(&wb, query ? query : t0->title);
        wbuf_append_raw(&wb, ",\"tracks\":[");
        for (int i = 0; i < emit_n; i++) {
            const itunes_track_t *t = &tracks[emit_idx[i]];
            if (i > 0) wbuf_append_raw(&wb, ",");
            wbuf_append_raw(&wb, "{\"title\":");
            wbuf_append_json_str(&wb, t->title);
            wbuf_append_raw(&wb, ",\"artist\":");
            wbuf_append_json_str(&wb, t->artist);
            wbuf_append_raw(&wb, ",\"album\":");
            wbuf_append_json_str(&wb, t->album);
            wbuf_append_raw(&wb, ",\"year\":");
            wbuf_append_json_str(&wb, t->year);
            wbuf_append_raw(&wb, ",\"genre\":");
            wbuf_append_json_str(&wb, t->genre);
            wbuf_appendf(&wb, ",\"duration_ms\":%lld", (long long)t->duration_ms);
            wbuf_append_raw(&wb, ",\"artwork\":");
            wbuf_append_json_str(&wb, t->artwork);
            wbuf_append_raw(&wb, ",\"preview_url\":");
            wbuf_append_json_str(&wb, t->preview_url);
            wbuf_append_raw(&wb, ",\"apple_url\":");
            wbuf_append_json_str(&wb, t->apple_url);
            wbuf_append_raw(&wb, ",\"youtube_url\":");
            wbuf_append_json_str(&wb, t->youtube_url);
            wbuf_append_raw(&wb, "}");
        }
        wbuf_append_raw(&wb, "]}");
        if (wb.overflow) out_widget[0] = '\0';
    }
    free(tracks);
    return 0;
}

static int try_itunes_music(
    const char *term,
    int timeout_ms,
    char *out_source,
    size_t src_cap,
    char *out_title,
    size_t title_cap,
    char *out_snippet,
    size_t snip_cap,
    char *out_widget,
    size_t widget_cap
) {
    const size_t cap = 49152u;
    char *buf = (char *)malloc(cap);
    if (!buf) return -1;
    char enc[256], url[420];
    tool_url_encode(term, enc, sizeof(enc));
    snprintf(url, sizeof(url),
             "https://itunes.apple.com/search?term=%s&media=music&entity=song&limit=15", enc);
    int status = 0, ret = -1;
    if (https_get_curl_cap(url, timeout_ms, cap - 64u, &status, buf, cap) == 0 && status == 200 &&
        tool_parse_itunes_music(buf, term, out_title, title_cap, out_snippet, snip_cap,
                                out_widget, widget_cap) == 0) {
        if (out_source && src_cap > 0) snprintf(out_source, src_cap, "itunes_music");
        ret = 0;
    }
    free(buf);
    return ret;
}

/* --- YouTube Public Search --- */

int tool_match_youtube_query(const char *query, char *out_term, size_t term_cap) {
    if (out_term && term_cap > 0) out_term[0] = '\0';
    if (!query || !query[0] || !out_term || term_cap < 2) return 0;
    if (tool_has_hardware_ring_intent(query)) return 0;

    char clean[220];
    if (tool_sanitize_search_query(query, clean, sizeof(clean)) != 0) return 0;
    strip_trailing_punct_ws(clean);
    if (strlen(clean) < 6) return 0;

    /* Reject factual questions about YouTube the company. */
    static const char *kRejectYt[] = {
        "what is youtube", "who owns youtube", "who founded youtube", "who created youtube",
        "youtube ceo", "ceo of youtube", "youtube stock", "youtube revenue",
        "when was youtube", "how much is youtube", "define youtube", "youtube worth",
        NULL
    };
    for (int i = 0; kRejectYt[i]; i++) {
        if (ci_strstr(clean, kRejectYt[i]) != NULL) return 0;
    }

    const char *p = clean;
    int matched = 0;
    int strip_watch_tail = 0;

    static const char *kYtLeads[] = {
        "send me a link to youtube videos that show ",
        "send me a link to youtube videos that ",
        "send me a link to youtube videos about ",
        "send me a link to youtube videos on ",
        "send me a link to a youtube video that shows ",
        "send me a link to a youtube video about ",
        "send me a link to a youtube video on ",
        "send me a link to a youtube video of ",
        "send me a link to youtube video about ",
        "send me a link to youtube video on ",
        "send me a link to youtube ",
        "link to youtube videos that show ",
        "link to youtube videos that ",
        "link to youtube videos about ",
        "link to youtube videos on ",
        "link to a youtube video about ",
        "link to a youtube video on ",
        "link to a youtube video ",
        "link to youtube ",
        "link to a video showing ",
        "link to a video about ",
        "link to a video on ",
        "link to a video of ",
        "find me a youtube video about ",
        "find me a youtube video on ",
        "find me youtube videos about ",
        "find me youtube videos on ",
        "find a youtube video about ",
        "find a youtube video on ",
        "find youtube videos about ",
        "find youtube videos on ",
        "find youtube video about ",
        "find youtube video on ",
        "find me a video about ",
        "find me a video on ",
        "find a video about ",
        "find a video on ",
        "show me a video about ",
        "show me a video on ",
        "show me videos about ",
        "show me videos on ",
        "show me a youtube video about ",
        "show me a youtube video on ",
        "search youtube for ",
        "search youtube ",
        "youtube videos that show ",
        "youtube videos that ",
        "youtube videos about ",
        "youtube videos on ",
        "youtube videos for ",
        "youtube videos of ",
        "youtube video about ",
        "youtube video on ",
        "youtube video for ",
        "youtube video of ",
        "youtube video ",
        "youtube videos ",
        "video tutorial about ",
        "video tutorial on ",
        "video tutorial for ",
        "video tutorial ",
        "youtube ",
        NULL
    };
    for (int i = 0; kYtLeads[i]; i++) {
        size_t pl = strlen(kYtLeads[i]);
        if (strncasecmp(p, kYtLeads[i], pl) == 0 && p[pl] != '\0') {
            p += pl;
            matched = 1;
            break;
        }
    }
    if (!matched && strncasecmp(p, "watch ", 6) == 0 && ci_strstr(p, " on youtube") != NULL) {
        p += 6;
        matched = 1;
        strip_watch_tail = 1;
    } else if (!matched && ci_strstr(p, " on youtube") != NULL &&
               (strncasecmp(p, "play ", 5) == 0 || strncasecmp(p, "show ", 5) == 0 ||
                strncasecmp(p, "find ", 5) == 0 || strncasecmp(p, "search ", 7) == 0)) {
        if (strncasecmp(p, "search ", 7) == 0) p += 7;
        else p += 5;
        matched = 1;
        strip_watch_tail = 1;
    }
    if (!matched) return 0;

    char term[160];
    snprintf(term, sizeof(term), "%s", p);
    trim_quotes_and_ws(term);
    strip_trailing_punct_ws(term);
    if (strip_watch_tail || ci_strstr(term, " on youtube") != NULL) {
        size_t tl = strlen(term);
        if (tl > 11 && strcasecmp(term + tl - 11, " on youtube") == 0) {
            term[tl - 11] = '\0';
            strip_trailing_punct_ws(term);
        }
    }
    static const char *kFillLead[] = {
        "me ", "show me ", "shows me ", "shows ", "show ", "explain ", "explains ",
        "teach me ", "teaches ", "a ", "some ", NULL
    };
    for (int i = 0; kFillLead[i]; i++) {
        size_t fl = strlen(kFillLead[i]);
        if (strncasecmp(term, kFillLead[i], fl) == 0 && term[fl] != '\0') {
            if (strcmp(kFillLead[i], "a ") == 0 && strncasecmp(term, "a tie", 5) == 0) continue;
            memmove(term, term + fl, strlen(term + fl) + 1);
            break;
        }
    }
    strip_trailing_punct_ws(term);
    if (strlen(term) < 2) return 0;
    snprintf(out_term, term_cap, "%s", term);
    return 1;
}

typedef struct {
    char id[16];
    char title[180];
    char channel[96];
    char duration[24];
    char views[48];
} yt_video_t;

static int is_valid_yt_id(const char *s) {
    if (!s || strlen(s) != 11) return 0;
    for (int i = 0; i < 11; i++) {
        unsigned char c = (unsigned char)s[i];
        if (!isalnum(c) && c != '_' && c != '-') return 0;
    }
    return 1;
}

static int yt_extract_text_obj(const char *obj, const char *obj_end, const char *key, char *out, size_t out_cap) {
    if (!out || out_cap == 0) return -1;
    out[0] = '\0';
    const char *m = NULL, *me = NULL;
    if (json_obj_find_member(obj, obj_end, key, &m, &me) != 0 || *m != '{') return -1;
    if (json_obj_get_str(m, me, "simpleText", out, out_cap) == 0 && out[0]) return 0;
    const char *runs = NULL, *runs_end = NULL;
    if (json_obj_find_member(m, me, "runs", &runs, &runs_end) != 0 || *runs != '[') return -1;
    size_t w = 0;
    const char *p = runs + 1;
    while (p < runs_end) {
        skip_ws_end(&p, runs_end);
        if (p < runs_end && *p == ',') { p++; skip_ws_end(&p, runs_end); }
        if (p >= runs_end || *p != '{') break;
        const char *oe = json_skip_value(p, runs_end);
        if (!oe) break;
        char seg[160];
        if (json_obj_get_str(p, oe, "text", seg, sizeof(seg)) == 0 && seg[0]) {
            size_t sl = strlen(seg);
            if (w + sl + 1 >= out_cap) sl = out_cap - 1 - w;
            if (sl > 0) { memcpy(out + w, seg, sl); w += sl; out[w] = '\0'; }
        }
        p = oe;
    }
    return (w > 0) ? 0 : -1;
}

static int parse_yt_video_renderer(const char *obj, const char *obj_end, yt_video_t *out) {
    memset(out, 0, sizeof(*out));
    if (!obj || !obj_end || obj >= obj_end || *obj != '{') return -1;

    /* Skip ads / promoted / Shorts overlays inside videoRenderer. */
    size_t olen = (size_t)(obj_end - obj);
    if (olen <= 65536u) {
        char *tmp = (char *)malloc(olen + 1);
        if (tmp) {
            memcpy(tmp, obj, olen);
            tmp[olen] = '\0';
            int skip = (strstr(tmp, "/shorts/") != NULL ||
                        strstr(tmp, "\"overlayStyle\":\"SHORTS\"") != NULL ||
                        strstr(tmp, "\"adBadge\"") != NULL ||
                        strstr(tmp, "promotedSparkles") != NULL ||
                        strstr(tmp, "\"isAd\":true") != NULL);
            free(tmp);
            if (skip) return -1;
        }
    }

    if (json_obj_get_str(obj, obj_end, "videoId", out->id, sizeof(out->id)) != 0 ||
        !is_valid_yt_id(out->id)) {
        return -1;
    }
    if (yt_extract_text_obj(obj, obj_end, "title", out->title, sizeof(out->title)) != 0 ||
        !out->title[0]) {
        return -1;
    }
    if (yt_extract_text_obj(obj, obj_end, "ownerText", out->channel, sizeof(out->channel)) != 0) {
        if (yt_extract_text_obj(obj, obj_end, "longBylineText", out->channel, sizeof(out->channel)) != 0) {
            yt_extract_text_obj(obj, obj_end, "shortBylineText", out->channel, sizeof(out->channel));
        }
    }
    yt_extract_text_obj(obj, obj_end, "lengthText", out->duration, sizeof(out->duration));
    if (yt_extract_text_obj(obj, obj_end, "shortViewCountText", out->views, sizeof(out->views)) != 0) {
        yt_extract_text_obj(obj, obj_end, "viewCountText", out->views, sizeof(out->views));
    }
    const char *upc = NULL, *upce = NULL;
    if (json_obj_find_member(obj, obj_end, "upcomingEventData", &upc, &upce) == 0) return -1;
    return 0;
}

static int format_youtube_results(
    const yt_video_t *vids,
    int nvid,
    const char *query,
    char *out_title,
    size_t title_cap,
    char *out_snippet,
    size_t snip_cap,
    char *out_widget,
    size_t widget_cap
) {
    if (nvid <= 0) return -1;
    if (out_title && title_cap > 0) {
        snprintf(out_title, title_cap, "YouTube: %s", (query && query[0]) ? query : vids[0].title);
    }
    if (out_snippet && snip_cap > 0) {
        char buf[320];
        size_t w = 0;
        buf[0] = '\0';
        for (int i = 0; i < nvid; i++) {
            char stitle[64], sch[32], item[140];
            compact_copy_chars(vids[i].title, stitle, sizeof(stitle), 42);
            compact_copy_chars(vids[i].channel, sch, sizeof(sch), 20);
            int n = 0;
            if (sch[0]) {
                n = snprintf(item, sizeof(item), "%s%d. %s (%s) https://youtu.be/%s",
                             i > 0 ? "; " : "", i + 1, stitle, sch, vids[i].id);
            } else {
                n = snprintf(item, sizeof(item), "%s%d. %s https://youtu.be/%s",
                             i > 0 ? "; " : "", i + 1, stitle, vids[i].id);
            }
            if (n <= 0 || (size_t)n >= sizeof(item)) continue;
            if (w + (size_t)n > 220u && i > 0) break;
            if (w + (size_t)n < snip_cap && w + (size_t)n < sizeof(buf)) {
                memcpy(buf + w, item, (size_t)n);
                w += (size_t)n;
                buf[w] = '\0';
            }
        }
        snprintf(out_snippet, snip_cap, "%s", buf);
    }
    if (out_widget && widget_cap > 0) {
        wbuf_t wb;
        wbuf_init(&wb, out_widget, widget_cap);
        wbuf_append_raw(&wb, "{\"type\":\"youtube\",\"query\":");
        wbuf_append_json_str(&wb, query ? query : "");
        wbuf_append_raw(&wb, ",\"videos\":[");
        for (int i = 0; i < nvid; i++) {
            char url[96], thumb[96];
            snprintf(url, sizeof(url), "https://www.youtube.com/watch?v=%s", vids[i].id);
            snprintf(thumb, sizeof(thumb), "https://i.ytimg.com/vi/%s/mqdefault.jpg", vids[i].id);
            if (i > 0) wbuf_append_raw(&wb, ",");
            wbuf_append_raw(&wb, "{\"id\":");
            wbuf_append_json_str(&wb, vids[i].id);
            wbuf_append_raw(&wb, ",\"title\":");
            wbuf_append_json_str(&wb, vids[i].title);
            wbuf_append_raw(&wb, ",\"channel\":");
            wbuf_append_json_str(&wb, vids[i].channel);
            wbuf_append_raw(&wb, ",\"duration\":");
            wbuf_append_json_str(&wb, vids[i].duration);
            wbuf_append_raw(&wb, ",\"views\":");
            wbuf_append_json_str(&wb, vids[i].views);
            wbuf_append_raw(&wb, ",\"url\":");
            wbuf_append_json_str(&wb, url);
            wbuf_append_raw(&wb, ",\"thumb\":");
            wbuf_append_json_str(&wb, thumb);
            wbuf_append_raw(&wb, "}");
        }
        wbuf_append_raw(&wb, "]}");
        if (wb.overflow) out_widget[0] = '\0';
    }
    return 0;
}

static int yt_has_dup_id(const yt_video_t *vids, int nvid, const char *id) {
    for (int i = 0; i < nvid; i++) {
        if (strcmp(vids[i].id, id) == 0) return 1;
    }
    return 0;
}

int tool_parse_youtube_html(
    const char *html,
    const char *query,
    char *out_title,
    size_t title_cap,
    char *out_snippet,
    size_t snip_cap,
    char *out_widget,
    size_t widget_cap
) {
    if (out_title && title_cap > 0) out_title[0] = '\0';
    if (out_snippet && snip_cap > 0) out_snippet[0] = '\0';
    if (out_widget && widget_cap > 0) out_widget[0] = '\0';
    if (!html || !html[0]) return -1;

    /* Support both classic `var ytInitialData = {...}` and lazy `<script id="yt-initial-data" type="application/json">`. */
    const char *init_a = strstr(html, "ytInitialData");
    const char *init_b = strstr(html, "yt-initial-data");
    const char *start = NULL;
    if (init_a && init_b) start = (init_a < init_b) ? init_a : init_b;
    else start = init_a ? init_a : init_b;
    const char *end = html + strlen(html);

    yt_video_t vids[3];
    int nvid = 0;
    const char *key = "\"videoRenderer\":";
    size_t klen = strlen(key);
    for (int pass = 0; pass < 2 && nvid == 0; pass++) {
        const char *p = (pass == 0 && start) ? start : html;
        if (pass == 1 && !start) break;
        while (nvid < 3 && p < end) {
            const char *hit = strstr(p, key);
            if (!hit) break;
            const char *brace = hit + klen;
            while (brace < end && (*brace == ' ' || *brace == '\t' || *brace == '\r' || *brace == '\n')) brace++;
            if (brace >= end || *brace != '{') { p = hit + klen; continue; }
            const char *obj_end = json_skip_value(brace, end);
            if (!obj_end) break;
            yt_video_t v;
            if (parse_yt_video_renderer(brace, obj_end, &v) == 0 && !yt_has_dup_id(vids, nvid, v.id)) {
                vids[nvid++] = v;
            }
            p = obj_end;
        }
    }
    return format_youtube_results(vids, nvid, query, out_title, title_cap, out_snippet, snip_cap,
                                  out_widget, widget_cap);
}

static int fetch_youtube_search_streaming(
    const char *query,
    int timeout_ms,
    char *out_source,
    size_t src_cap,
    char *out_title,
    size_t title_cap,
    char *out_snippet,
    size_t snip_cap,
    char *out_widget,
    size_t widget_cap
) {
    if (timeout_ms <= 0 || timeout_ms > 6000) timeout_ms = 5000;
    int max_sec = (timeout_ms + 999) / 1000;
    if (max_sec < 2) max_sec = 2;
    if (max_sec > 6) max_sec = 6;
    char max_s[16];
    snprintf(max_s, sizeof(max_s), "%d", max_sec);

    char enc[256], url[448];
    tool_url_encode(query, enc, sizeof(enc));
    snprintf(url, sizeof(url), "https://www.youtube.com/results?search_query=%s", enc);

    const size_t buf_cap = 98304u;
    char *buf = (char *)malloc(buf_cap);
    if (!buf) return -1;
    buf[0] = '\0';

    int64_t deadline = tools_now_ms() + timeout_ms;
    int stream_fd = -1;
    int using_blood = 0;
    pid_t pid = -1;
    size_t len = 0, total = 0, seed_len = 0;

    int bfd = open_youtube_stream_blood(url, timeout_ms, deadline, buf, buf_cap, &seed_len);
    if (bfd >= 0) {
        stream_fd = bfd;
        using_blood = 1;
        len = seed_len;
        total = seed_len;
    } else if (bfd == -1) {
        free(buf);
        return -1;
    } else {
        const char *curl_bin = find_curl_bin();
        if (!curl_bin) {
            free(buf);
            return -2;
        }
        int pipefd[2];
        if (pipe(pipefd) != 0) { free(buf); return -1; }

        pid = fork();
        if (pid < 0) {
            close(pipefd[0]);
            close(pipefd[1]);
            free(buf);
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
            argv[ai++] = (char *)"--compressed";
            argv[ai++] = (char *)"--proto";
            argv[ai++] = (char *)"=https";
            argv[ai++] = (char *)"--proto-redir";
            argv[ai++] = (char *)"=https";
            argv[ai++] = (char *)"--connect-timeout";
            argv[ai++] = (char *)"2";
            argv[ai++] = (char *)"--max-time";
            argv[ai++] = max_s;
            argv[ai++] = (char *)"--max-redirs";
            argv[ai++] = (char *)"2";
            argv[ai++] = (char *)"--max-filesize";
            argv[ai++] = (char *)"3145728";
            argv[ai++] = (char *)"-A";
            argv[ai++] = (char *)kYouTubeChromeUA;
            argv[ai++] = (char *)"-H";
            argv[ai++] = (char *)"Accept-Language: en-US,en;q=0.9";
            if (ca) {
                argv[ai++] = (char *)"--cacert";
                argv[ai++] = (char *)ca;
            }
            argv[ai++] = (char *)"--";
            argv[ai++] = url;
            argv[ai] = NULL;
            execv(curl_bin, argv);
            _exit(127);
        }

        close(pipefd[1]);
        int fl = fcntl(pipefd[0], F_GETFL, 0);
        if (fl >= 0) fcntl(pipefd[0], F_SETFL, fl | O_NONBLOCK);
        stream_fd = pipefd[0];
    }

    const size_t hard_cap = 3145728u;
    int seen_init = 0, done_early = 0, eof = 0;
    int skip_first_read = (len > 0);
    yt_video_t vids[3];
    int nvid = 0;
    const char *vr_key = "\"videoRenderer\":";
    size_t vr_klen = strlen(vr_key);

    while (!eof && !done_early && total < hard_cap) {
        if (skip_first_read) {
            skip_first_read = 0;
        } else {
            int64_t rem = deadline - tools_now_ms();
            if (rem <= 0) break;
            if (len + 1 < buf_cap) {
                struct pollfd pfd = { stream_fd, POLLIN, 0 };
                int pr = poll(&pfd, 1, (int)rem);
                if (pr < 0) {
                    if (errno == EINTR) continue;
                    break;
                }
                if (pr == 0) break;
                ssize_t n = read(stream_fd, buf + len, buf_cap - 1 - len);
                if (n > 0) {
                    len += (size_t)n;
                    total += (size_t)n;
                    buf[len] = '\0';
                } else if (n == 0) {
                    eof = 1;
                } else if (errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR) {
                    continue;
                } else {
                    break;
                }
            }
        }

        if (!seen_init) {
            /* Stop cleanly if YouTube served a sorry/consent page; never attempt bypass. */
            if (strstr(buf, "/sorry/index") != NULL ||
                strstr(buf, "Our systems have detected unusual traffic") != NULL ||
                strstr(buf, "Before you continue to YouTube") != NULL) {
                break;
            }
            /* Match classic `var ytInitialData`, lazy `<script id="yt-initial-data">`, or `"videoRenderer":` directly. */
            const char *init_a = strstr(buf, "ytInitialData");
            const char *init_b = strstr(buf, "yt-initial-data");
            const char *init_c = strstr(buf, vr_key);
            const char *init = NULL;
            if (init_a) init = init_a;
            if (init_b && (!init || init_b < init)) init = init_b;
            if (init_c && (!init || init_c < init)) init = init_c;
            if (init) {
                seen_init = 1;
                size_t drop = (size_t)(init - buf);
                if (drop > 0) {
                    memmove(buf, init, len - drop);
                    len -= drop;
                    buf[len] = '\0';
                }
            } else {
                size_t keep = (len > 64u) ? 64u : len;
                if (keep < len) {
                    memmove(buf, buf + (len - keep), keep);
                    len = keep;
                    buf[len] = '\0';
                }
                continue;
            }
        }

        size_t pos = 0;
        while (nvid < 3 && pos < len) {
            const char *hit = strstr(buf + pos, vr_key);
            if (!hit) {
                size_t rem_bytes = len - pos;
                size_t keep = (rem_bytes > 64u) ? 64u : rem_bytes;
                pos = len - keep;
                break;
            }
            size_t h_off = (size_t)(hit - buf);
            const char *brace = hit + vr_klen;
            while (brace < buf + len && (*brace == ' ' || *brace == '\t' || *brace == '\r' || *brace == '\n')) brace++;
            if (brace >= buf + len) {
                pos = h_off;
                break;
            }
            if (*brace != '{') {
                pos = h_off + vr_klen;
                continue;
            }
            const char *obj_end = json_skip_value(brace, buf + len);
            if (!obj_end) {
                if (h_off > 0) {
                    pos = h_off;
                    break;
                }
                if (len >= buf_cap - 1) {
                    pos = vr_klen;
                    continue;
                }
                pos = 0;
                break;
            }
            yt_video_t v;
            if (parse_yt_video_renderer(brace, obj_end, &v) == 0 && !yt_has_dup_id(vids, nvid, v.id)) {
                vids[nvid++] = v;
                if (nvid >= 3) { done_early = 1; break; }
            }
            pos = (size_t)(obj_end - buf);
        }
        if (pos > 0 && !done_early) {
            memmove(buf, buf + pos, len - pos);
            len -= pos;
            buf[len] = '\0';
        }
    }

    if (using_blood) {
        close(stream_fd);
    } else {
        if (!eof) kill(pid, SIGKILL);
        close(stream_fd);
        int st = 0;
        while (waitpid(pid, &st, 0) < 0 && errno == EINTR) {}
    }
    free(buf);

    if (nvid > 0 && format_youtube_results(vids, nvid, query, out_title, title_cap,
                                           out_snippet, snip_cap, out_widget, widget_cap) == 0) {
        if (out_source && src_cap > 0) snprintf(out_source, src_cap, "youtube");
        return 0;
    }
    return -1;
}

/* --- TheMealDB Recipe Search --- */

int tool_match_recipe_query(const char *query, char *out_dish, size_t dish_cap) {
    if (out_dish && dish_cap > 0) out_dish[0] = '\0';
    if (!query || !query[0] || !out_dish || dish_cap < 2) return 0;
    if (tool_has_hardware_ring_intent(query)) return 0;

    char clean[220];
    if (tool_sanitize_search_query(query, clean, sizeof(clean)) != 0) return 0;
    strip_trailing_punct_ws(clean);
    if (strlen(clean) < 6) return 0;

    const char *p = clean;
    int matched = 0, strict_food_guard = 0;
    static const char *kRecLeads[] = {
        "give me a quick recipe for ", "give me an easy recipe for ", "give me a recipe for ",
        "quick recipe for ", "easy recipe for ", "simple recipe for ", "best recipe for ",
        "quick recipe ", "easy recipe ", "simple recipe ",
        "a recipe for ", "recipe for ", "recipes for ",
        "ingredients for ",
        "how do i cook ", "how do i bake ", "how to cook ", "how to bake ",
        "how do i make ", "how to make ",
        NULL
    };
    for (int i = 0; kRecLeads[i]; i++) {
        size_t pl = strlen(kRecLeads[i]);
        if (strncasecmp(p, kRecLeads[i], pl) == 0 && p[pl] != '\0') {
            if (strcmp(kRecLeads[i], "how do i make ") == 0 ||
                strcmp(kRecLeads[i], "how to make ") == 0) {
                strict_food_guard = 1;
            }
            p += pl;
            matched = 1;
            break;
        }
    }

    char dish[160];
    if (matched) {
        snprintf(dish, sizeof(dish), "%s", p);
    } else {
        size_t cl = strlen(clean);
        if (cl > 7 && strcasecmp(clean + cl - 7, " recipe") == 0) {
            snprintf(dish, sizeof(dish), "%.*s", (int)(cl - 7), clean);
            matched = 1;
        } else if (cl > 8 && strcasecmp(clean + cl - 8, " recipes") == 0) {
            snprintf(dish, sizeof(dish), "%.*s", (int)(cl - 8), clean);
            matched = 1;
        }
    }
    if (!matched) return 0;

    trim_quotes_and_ws(dish);
    strip_trailing_punct_ws(dish);

    static const char *kTrail[] = {
        " from scratch", " step by step", " at home", " recipe", " recipes", " please", NULL
    };
    for (int i = 0; kTrail[i]; i++) {
        size_t tl = strlen(dish), kl = strlen(kTrail[i]);
        if (tl > kl && strcasecmp(dish + tl - kl, kTrail[i]) == 0) {
            dish[tl - kl] = '\0';
            strip_trailing_punct_ws(dish);
        }
    }

    if (strict_food_guard) {
        static const char *kNonFood[] = {
            "money", "cash", "friends", "friend", "website", "site", "app", "game",
            "python", "code", "program", "script", "javascript", "html", "css",
            "video", "youtube", "music", "song", "beat", "beats", "podcast",
            "resume", "cv", "pdf", "gif", "meme", "bot", "ai", "llm", "model",
            "server", "account", "email", "password", "decision", "choice", "sense",
            "difference", "living", "profit", "investment", "startup", "business",
            "company", "plan", "schedule", "budget", "chart", "graph", "map",
            "folder", "file", "zip", "backup", "love", "peace", "war", "fun",
            "time", "room", "space", "progress", "mistakes", "it work", "this work",
            "people", "someone", "knot", "tie", "paper airplane", "origami",
            "slime", "playdough", "soap", "candle", "candles", "bed", "complaint",
            "reservation", "appointment", "payment", "refund", "fire", "bomb", "explosive",
            NULL
        };
        for (int i = 0; kNonFood[i]; i++) {
            if (ci_find_word(dish, kNonFood[i], 0) != NULL ||
                (strchr(kNonFood[i], ' ') != NULL && ci_strstr(dish, kNonFood[i]) != NULL)) {
                return 0;
            }
        }
    }

    static const char *kAdj[] = {
        "a ", "an ", "the ", "some ", "my ", "quick ", "easy ", "simple ", "best ",
        "fast ", "homemade ", "classic ", "healthy ", "delicious ", "authentic ",
        "traditional ", "good ", "great ", NULL
    };
    for (int pass = 0; pass < 4; pass++) {
        int stripped = 0;
        for (int i = 0; kAdj[i]; i++) {
            size_t al = strlen(kAdj[i]);
            if (strncasecmp(dish, kAdj[i], al) == 0 && dish[al] != '\0') {
                memmove(dish, dish + al, strlen(dish + al) + 1);
                stripped = 1;
                break;
            }
        }
        if (!stripped) break;
    }
    strip_trailing_punct_ws(dish);
    if (strlen(dish) < 3) return 0;
    snprintf(out_dish, dish_cap, "%s", dish);
    return 1;
}

static int extract_recipe_steps(const char *instr, char steps[][220], int max_steps) {
    if (!instr || !instr[0] || max_steps <= 0) return 0;
    char norm[2048];
    size_t nw = 0;
    int prev_sp = 1;
    for (const char *p = instr; *p && nw + 2 < sizeof(norm); p++) {
        char c = *p;
        if (c == '\r' || c == '\n' || c == '\t' || c == ' ') {
            if (c == '\n') {
                if (nw > 0 && norm[nw - 1] != '.' && norm[nw - 1] != '!' && norm[nw - 1] != '?' &&
                    norm[nw - 1] != ' ' && nw + 3 < sizeof(norm)) {
                    norm[nw++] = '.';
                }
            }
            if (!prev_sp) { norm[nw++] = ' '; prev_sp = 1; }
            continue;
        }
        if (prev_sp && strncasecmp(p, "STEP ", 5) == 0 && isdigit((unsigned char)p[5])) {
            const char *q = p + 5;
            while (isdigit((unsigned char)*q)) q++;
            while (*q == '.' || *q == ':' || *q == '-' || *q == ' ' || *q == '\r' || *q == '\n') q++;
            p = q - 1;
            continue;
        }
        norm[nw++] = c;
        prev_sp = 0;
    }
    while (nw > 0 && norm[nw - 1] == ' ') nw--;
    norm[nw] = '\0';

    int ns = 0;
    const char *s = norm;
    while (*s && ns < max_steps) {
        while (*s == ' ') s++;
        if (!*s) break;
        const char *e = s;
        while (*e) {
            if ((*e == '.' || *e == '!' || *e == '?') &&
                (e[1] == '\0' || e[1] == ' ') &&
                (size_t)(e - s) >= 14u) {
                e++;
                break;
            }
            e++;
        }
        size_t slen = (size_t)(e - s);
        while (slen > 0 && s[slen - 1] == ' ') slen--;
        if (slen >= 10u) {
            char tmp[512];
            size_t cl = (slen >= sizeof(tmp)) ? sizeof(tmp) - 1 : slen;
            memcpy(tmp, s, cl);
            tmp[cl] = '\0';
            compact_copy_chars(tmp, steps[ns], 220, 210);
            ns++;
        }
        s = e;
    }
    return ns;
}

int tool_parse_mealdb_recipe(
    const char *json,
    char *out_title,
    size_t title_cap,
    char *out_snippet,
    size_t snip_cap,
    char *out_widget,
    size_t widget_cap
) {
    if (out_title && title_cap > 0) out_title[0] = '\0';
    if (out_snippet && snip_cap > 0) out_snippet[0] = '\0';
    if (out_widget && widget_cap > 0) out_widget[0] = '\0';
    if (!json || !json[0]) return -1;

    const char *end = json + strlen(json);
    const char *meals = NULL, *meals_end = NULL;
    if (json_obj_find_member(json, end, "meals", &meals, &meals_end) != 0 || *meals != '[') return -1;
    const char *m0 = meals + 1;
    skip_ws_end(&m0, meals_end);
    if (m0 >= meals_end || *m0 != '{') return -1;
    const char *m0_end = json_skip_value(m0, meals_end);
    if (!m0_end) return -1;

    char meal[160] = "", cat[64] = "", area[64] = "";
    char thumb[320] = "", yt[320] = "", src[320] = "";
    if (json_obj_get_str(m0, m0_end, "strMeal", meal, sizeof(meal)) != 0 || !meal[0]) return -1;
    json_obj_get_str(m0, m0_end, "strCategory", cat, sizeof(cat));
    json_obj_get_str(m0, m0_end, "strArea", area, sizeof(area));
    json_obj_get_str(m0, m0_end, "strMealThumb", thumb, sizeof(thumb));
    json_obj_get_str(m0, m0_end, "strYoutube", yt, sizeof(yt));
    json_obj_get_str(m0, m0_end, "strSource", src, sizeof(src));
    if (!is_safe_http_url(thumb)) thumb[0] = '\0';
    if (!is_safe_http_url(yt)) yt[0] = '\0';
    if (!is_safe_http_url(src)) src[0] = '\0';

    char ing_items[12][64];
    char ing_meas[12][64];
    int ning = 0;
    for (int i = 1; i <= 20 && ning < 12; i++) {
        char ik[24], mk[24], iv[64] = "", mv[64] = "";
        snprintf(ik, sizeof(ik), "strIngredient%d", i);
        snprintf(mk, sizeof(mk), "strMeasure%d", i);
        if (json_obj_get_str(m0, m0_end, ik, iv, sizeof(iv)) != 0) continue;
        trim_place_inplace(iv);
        if (!iv[0] || strcasecmp(iv, "null") == 0) continue;
        if (json_obj_get_str(m0, m0_end, mk, mv, sizeof(mv)) == 0) {
            trim_place_inplace(mv);
            if (strcasecmp(mv, "null") == 0) mv[0] = '\0';
        }
        snprintf(ing_items[ning], sizeof(ing_items[0]), "%s", iv);
        snprintf(ing_meas[ning], sizeof(ing_meas[0]), "%s", mv);
        ning++;
    }

    char instr[2048] = "";
    json_obj_get_str(m0, m0_end, "strInstructions", instr, sizeof(instr));
    char steps[5][220];
    int nsteps = extract_recipe_steps(instr, steps, 5);

    if (out_title && title_cap > 0) snprintf(out_title, title_cap, "%s", meal);
    if (out_snippet && snip_cap > 0) {
        char buf[384];
        size_t w = 0;
        int n = 0;
        if (area[0] && cat[0]) n = snprintf(buf, sizeof(buf), "%s (%s, %s).", meal, area, cat);
        else if (area[0]) n = snprintf(buf, sizeof(buf), "%s (%s).", meal, area);
        else n = snprintf(buf, sizeof(buf), "%s.", meal);
        if (n > 0) w = ((size_t)n < sizeof(buf)) ? (size_t)n : sizeof(buf) - 1;

        if (ning > 0 && w < 140) {
            int n2 = snprintf(buf + w, sizeof(buf) - w, " Ingredients:");
            if (n2 > 0) w += (size_t)n2;
            for (int i = 0; i < ning && i < 6; i++) {
                char seg[140];
                if (ing_meas[i][0]) snprintf(seg, sizeof(seg), "%s %s (%s)", i > 0 ? "," : "", ing_items[i], ing_meas[i]);
                else snprintf(seg, sizeof(seg), "%s %s", i > 0 ? "," : "", ing_items[i]);
                size_t sl = strlen(seg);
                if (w + sl > 165u && i > 0) break;
                if (w + sl + 2 < sizeof(buf)) { memcpy(buf + w, seg, sl); w += sl; buf[w] = '\0'; }
            }
            if (w + 2 < sizeof(buf)) { buf[w++] = '.'; buf[w] = '\0'; }
        }
        if (nsteps > 0 && w < 195) {
            snprintf(buf + w, sizeof(buf) - w, " %s", steps[0]);
        }
        compact_copy_chars(buf, out_snippet, snip_cap, 220);
    }

    if (out_widget && widget_cap > 0) {
        int emit_steps = nsteps;
        int emit_ings = ning;
        for (;;) {
            wbuf_t wb;
            wbuf_init(&wb, out_widget, widget_cap < 3500u ? widget_cap : 3500u);
            wbuf_append_raw(&wb, "{\"type\":\"recipe\",\"title\":");
            wbuf_append_json_str(&wb, meal);
            wbuf_append_raw(&wb, ",\"category\":");
            wbuf_append_json_str(&wb, cat);
            wbuf_append_raw(&wb, ",\"area\":");
            wbuf_append_json_str(&wb, area);
            wbuf_append_raw(&wb, ",\"thumb\":");
            wbuf_append_json_str(&wb, thumb);
            wbuf_append_raw(&wb, ",\"ingredients\":[");
            for (int i = 0; i < emit_ings; i++) {
                if (i > 0) wbuf_append_raw(&wb, ",");
                wbuf_append_raw(&wb, "{\"item\":");
                wbuf_append_json_str(&wb, ing_items[i]);
                wbuf_append_raw(&wb, ",\"measure\":");
                wbuf_append_json_str(&wb, ing_meas[i]);
                wbuf_append_raw(&wb, "}");
            }
            wbuf_append_raw(&wb, "],\"steps\":[");
            for (int i = 0; i < emit_steps; i++) {
                if (i > 0) wbuf_append_raw(&wb, ",");
                wbuf_append_json_str(&wb, steps[i]);
            }
            wbuf_append_raw(&wb, "],\"youtube_url\":");
            wbuf_append_json_str(&wb, yt);
            wbuf_append_raw(&wb, ",\"source_url\":");
            wbuf_append_json_str(&wb, src);
            wbuf_append_raw(&wb, "}");
            if (!wb.overflow) break;
            if (emit_steps > 1) emit_steps--;
            else if (emit_ings > 4) emit_ings--;
            else { out_widget[0] = '\0'; break; }
        }
    }
    return 0;
}

static int try_mealdb_recipe(
    const char *dish,
    int64_t deadline,
    char *out_source,
    size_t src_cap,
    char *out_title,
    size_t title_cap,
    char *out_snippet,
    size_t snip_cap,
    char *out_widget,
    size_t widget_cap
) {
    const size_t cap = 131072u; /* "chicken" is ~60 KiB */
    char *buf = (char *)malloc(cap);
    if (!buf) return -1;

    char cand[160];
    snprintf(cand, sizeof(cand), "%s", dish);
    int ret = -1;
    for (int attempt = 0; attempt < 3 && cand[0]; attempt++) {
        int64_t rem = deadline - tools_now_ms();
        if (rem < 350) break;
        int step_ms = (int)(rem < 2200 ? rem : 2200);
        char enc[256], url[420];
        tool_url_encode(cand, enc, sizeof(enc));
        snprintf(url, sizeof(url), "https://www.themealdb.com/api/json/v1/1/search.php?s=%s", enc);
        int status = 0;
        if (https_get_curl_cap(url, step_ms, cap - 64u, &status, buf, cap) == 0 && status == 200 &&
            tool_parse_mealdb_recipe(buf, out_title, title_cap, out_snippet, snip_cap,
                                     out_widget, widget_cap) == 0) {
            if (out_source && src_cap > 0) snprintf(out_source, src_cap, "themealdb");
            ret = 0;
            break;
        }
        char *sp = strchr(cand, ' ');
        if (!sp) break;
        while (*sp == ' ') sp++;
        if (strlen(sp) < 3) break;
        memmove(cand, sp, strlen(sp) + 1);
    }
    free(buf);
    return ret;
}

/* --- Wikimedia Commons + Wikipedia PageImages Search (zero-key) --- */

typedef struct {
    int  index;
    int  score;
    char title[72];
    char thumb[512];
    char full[512];
    char source_url[256];
    char credit[20];
} wm_image_t;

static int is_safe_https_url(const char *u) {
    if (!u || strncmp(u, "https://", 8) != 0) return 0;
    for (const unsigned char *p = (const unsigned char *)u; *p; p++) {
        if (*p <= 0x20u || *p == 0x7Fu) return 0;
    }
    return 1;
}

static int has_disallowed_img_ext(const char *s) {
    if (!s || !s[0]) return 1;
    const char *end = s + strlen(s);
    const char *q = strchr(s, '?');
    const char *h = strchr(s, '#');
    if (q && q < end) end = q;
    if (h && h < end) end = h;
    static const char *kBadExts[] = {
        ".svg", ".pdf", ".djvu", ".tif", ".tiff", ".gif",
        ".ogv", ".ogg", ".oga", ".webm", ".mp4", ".mp3", ".wav", ".flac", NULL
    };
    size_t n = (size_t)(end - s);
    for (int i = 0; kBadExts[i]; i++) {
        size_t el = strlen(kBadExts[i]);
        if (n >= el && strncasecmp(end - el, kBadExts[i], el) == 0) return 1;
    }
    return 0;
}

static int is_allowed_img_mime(const char *mime) {
    if (!mime || !mime[0]) return 1; /* Wikipedia PageImages omits mime */
    return (strcasecmp(mime, "image/jpeg") == 0 ||
            strcasecmp(mime, "image/jpg") == 0 ||
            strcasecmp(mime, "image/png") == 0 ||
            strcasecmp(mime, "image/webp") == 0);
}

static int wm_has_token(const char *low, const char *tok) {
    size_t tl = strlen(tok);
    const char *p = low;
    while ((p = strstr(p, tok)) != NULL) {
        int left_ok = (p == low || !isalpha((unsigned char)p[-1]));
        int right_ok = (!isalpha((unsigned char)p[tl]));
        if (left_ok && right_ok) return 1;
        p += tl;
    }
    return 0;
}

static void clean_wikimedia_file_title(const char *raw, char *out, size_t out_cap) {
    if (!out || out_cap == 0) return;
    out[0] = '\0';
    if (!raw || !raw[0]) return;

    const char *p = raw;
    if (strncasecmp(p, "File:", 5) == 0) p += 5;
    while (*p == ' ' || *p == '_' || *p == '\t') p++;

    char tmp[256];
    size_t w = 0;
    int prev_sp = 0;
    for (; *p && w + 1 < sizeof(tmp); p++) {
        char c = (*p == '_' || *p == '\t' || *p == '\r' || *p == '\n') ? ' ' : *p;
        if (c == ' ') {
            if (prev_sp || w == 0) continue;
            prev_sp = 1;
        } else {
            prev_sp = 0;
        }
        tmp[w++] = c;
    }
    while (w > 0 && tmp[w - 1] == ' ') w--;
    tmp[w] = '\0';

    static const char *kStripExts[] = {
        ".jpeg", ".jpg", ".png", ".webp", ".gif", ".bmp",
        ".svg", ".tiff", ".tif", ".pdf", ".djvu", NULL
    };
    for (int i = 0; kStripExts[i]; i++) {
        size_t el = strlen(kStripExts[i]);
        if (w > el && strcasecmp(tmp + w - el, kStripExts[i]) == 0) {
            w -= el;
            while (w > 0 && (tmp[w - 1] == ' ' || tmp[w - 1] == '_')) w--;
            tmp[w] = '\0';
            break;
        }
    }
    compact_copy_chars(tmp, out, out_cap, 60);
}

static int is_unwanted_wikimedia_title(const char *raw_title, const char *query, int is_wiki_page) {
    if (!raw_title || !raw_title[0]) return 1;
    if (!is_wiki_page && has_disallowed_img_ext(raw_title)) return 1;

    char low[256];
    size_t w = 0;
    for (const char *p = raw_title; *p && w + 1 < sizeof(low); p++) {
        low[w++] = (char)tolower((unsigned char)*p);
    }
    low[w] = '\0';

    static const char *kAlwaysBad[] = {
        "(disambiguation)", "disambiguation", "commons-logo", "wikidata-logo",
        "wikimedia-logo", "wikipedia-logo", "oojs_ui", "oojs ui",
        "semi-protection", "symbol_support", "symbol support", "cscr-featured",
        "question_book", "ambox", "padlock", "nuvola", "crystal_clear",
        "crystal clear", "edit-clear", "white background", "distribution.png",
        NULL
    };
    for (int i = 0; kAlwaysBad[i]; i++) {
        if (strstr(low, kAlwaysBad[i]) != NULL) return 1;
    }

    int want_flag = (query && (ci_find_word(query, "flag", 0) != NULL || ci_find_word(query, "flags", 0) != NULL));
    int want_logo = (query && (ci_find_word(query, "logo", 0) != NULL || ci_find_word(query, "logos", 0) != NULL));
    int want_icon = (query && (ci_find_word(query, "icon", 0) != NULL || ci_find_word(query, "icons", 0) != NULL));
    int want_map  = (query && (ci_find_word(query, "map", 0) != NULL || ci_find_word(query, "maps", 0) != NULL));
    int want_coa  = (query && (ci_strstr(query, "coat of arms") != NULL ||
                               ci_find_word(query, "crest", 0) != NULL ||
                               ci_find_word(query, "seal", 0) != NULL));
    int want_diag = (query && (ci_find_word(query, "diagram", 0) != NULL ||
                               ci_find_word(query, "chart", 0) != NULL ||
                               ci_find_word(query, "schematic", 0) != NULL));

    if (!want_flag && (strstr(low, "flag_of_") != NULL || strstr(low, "flag of ") != NULL)) return 1;
    if (!want_logo && wm_has_token(low, "logo")) return 1;
    if (!want_icon && wm_has_token(low, "icon")) return 1;
    if (!want_map && (strstr(low, "map_of_") != NULL || strstr(low, "map of ") != NULL ||
                      strstr(low, "locator_map") != NULL || strstr(low, "locator map") != NULL ||
                      strstr(low, "location_map") != NULL || strstr(low, "location map") != NULL ||
                      strstr(low, "kp_map") != NULL || strstr(low, "kp map") != NULL ||
                      strstr(low, "_map.") != NULL || strstr(low, " map.") != NULL)) return 1;
    if (!want_coa && (strstr(low, "coat_of_arms") != NULL || strstr(low, "coat of arms") != NULL)) return 1;
    if (!want_diag && (wm_has_token(low, "diagram") || wm_has_token(low, "schematic"))) return 1;

    if (is_wiki_page) {
        static const char *kPageQualifiers[] = {
            "film", "band", "album", "song", "ep", "tv series", "video game",
            "novel", "comic", "comics", "magazine", "podcast", "acrobat",
            "musician", "cup", NULL
        };
        for (int i = 0; kPageQualifiers[i]; i++) {
            char pat[40];
            snprintf(pat, sizeof(pat), "(%s)", kPageQualifiers[i]);
            if (strstr(low, pat) != NULL && (!query || ci_strstr(query, kPageQualifiers[i]) == NULL)) {
                return 1;
            }
        }
    }
    return 0;
}

static int wm_img_is_dup(const wm_image_t *cand, const wm_image_t *arr, int count) {
    for (int i = 0; i < count; i++) {
        if (cand->full[0] && strcmp(cand->full, arr[i].full) == 0) return 1;
        if (cand->thumb[0] && strcmp(cand->thumb, arr[i].thumb) == 0) return 1;
        if (cand->title[0] && strcasecmp(cand->title, arr[i].title) == 0) return 1;
    }
    return 0;
}

static int wm_score_wiki_page(const char *title, const char *query, int idx) {
    int sc = (idx > 0 && idx < 20) ? (20 - idx) : 0;
    if (!query || !query[0] || !title || !title[0]) return sc;
    if (strcasecmp(title, query) == 0) sc += 50;
    else if (ci_strstr(title, query) != NULL) sc += 20;

    char qcopy[220];
    snprintf(qcopy, sizeof(qcopy), "%s", query);
    int matched = 0, checked = 0;
    char *p = qcopy;
    while (*p) {
        while (*p && !isalnum((unsigned char)*p)) p++;
        if (!*p) break;
        char *ws = p;
        while (*p && isalnum((unsigned char)*p)) p++;
        char saved = *p;
        *p = '\0';
        size_t wl = strlen(ws);
        if (wl >= 3 && strcasecmp(ws, "the") != 0 && strcasecmp(ws, "and") != 0 &&
            strcasecmp(ws, "for") != 0 && strcasecmp(ws, "with") != 0 && strcasecmp(ws, "from") != 0) {
            checked++;
            if (ci_strstr(title, ws) != NULL) matched++;
        }
        *p = saved;
    }
    if (checked > 0) {
        sc += matched * 8;
        if (matched == 0 && idx != 1) sc -= 15;
    }
    return sc;
}

static int wm_collect_commons_images(
    const char *json,
    const char *query,
    wm_image_t *out_imgs,
    int *io_count,
    int max_imgs
) {
    if (!json || !json[0] || !out_imgs || !io_count || max_imgs <= 0) return -1;
    const char *end = json + strlen(json);
    const char *qobj = NULL, *qend = NULL;
    if (json_obj_find_member(json, end, "query", &qobj, &qend) != 0 || *qobj != '{') return -1;
    const char *pobj = NULL, *pend = NULL;
    if (json_obj_find_member(qobj, qend, "pages", &pobj, &pend) != 0 || *pobj != '{') return -1;

    int start_n = *io_count;
    int n = start_n;
    const char *p = pobj + 1;
    while (p < pend && n < max_imgs) {
        skip_ws_end(&p, pend);
        if (p >= pend || *p == '}') break;
        if (*p == ',') { p++; skip_ws_end(&p, pend); }
        if (p >= pend || *p != '"') break;
        char pageid[32];
        if (json_parse_string_adv(&p, pageid, sizeof(pageid)) != 0 || p >= pend) break;
        skip_ws_end(&p, pend);
        if (p >= pend || *p != ':') break;
        p++;
        skip_ws_end(&p, pend);
        const char *oe = json_skip_value(p, pend);
        if (!oe || *p != '{') break;

        char raw_title[256] = "";
        json_obj_get_str(p, oe, "title", raw_title, sizeof(raw_title));
        double didx = 99.0;
        json_obj_get_num(p, oe, "index", &didx);

        if (is_unwanted_wikimedia_title(raw_title, query, 0)) { p = oe; continue; }

        const char *ii_arr = NULL, *ii_end = NULL;
        if (json_obj_find_member(p, oe, "imageinfo", &ii_arr, &ii_end) != 0 || *ii_arr != '[') {
            p = oe;
            continue;
        }
        const char *ip = ii_arr + 1;
        skip_ws_end(&ip, ii_end);
        const char *ioe = (ip < ii_end && *ip == '{') ? json_skip_value(ip, ii_end) : NULL;
        if (!ioe) { p = oe; continue; }

        char mime[48] = "";
        json_obj_get_str(ip, ioe, "mime", mime, sizeof(mime));
        if (!is_allowed_img_mime(mime)) { p = oe; continue; }

        double dw = 0.0, dh = 0.0;
        json_obj_get_num(ip, ioe, "width", &dw);
        json_obj_get_num(ip, ioe, "height", &dh);
        if ((dw > 0.0 && dw < 160.0) || (dh > 0.0 && dh < 100.0)) { p = oe; continue; }

        char full[512] = "", thumb[512] = "", desc[256] = "";
        json_obj_get_str(ip, ioe, "url", full, sizeof(full));
        json_obj_get_str(ip, ioe, "thumburl", thumb, sizeof(thumb));
        json_obj_get_str(ip, ioe, "descriptionurl", desc, sizeof(desc));

        if (!is_safe_https_url(full) || has_disallowed_img_ext(full)) full[0] = '\0';
        if (!is_safe_https_url(thumb) || has_disallowed_img_ext(thumb)) thumb[0] = '\0';
        if (!thumb[0] && full[0]) snprintf(thumb, sizeof(thumb), "%s", full);
        if (!full[0] && thumb[0]) snprintf(full, sizeof(full), "%s", thumb);
        if (!thumb[0] || !full[0]) { p = oe; continue; }
        if (!is_safe_https_url(desc)) desc[0] = '\0';

        wm_image_t cand;
        memset(&cand, 0, sizeof(cand));
        cand.index = (int)didx;
        cand.score = 100 - ((cand.index > 0 && cand.index < 90) ? cand.index : 90);
        clean_wikimedia_file_title(raw_title, cand.title, sizeof(cand.title));
        if (!cand.title[0]) snprintf(cand.title, sizeof(cand.title), "%s", query && query[0] ? query : "Wikimedia photo");
        snprintf(cand.thumb, sizeof(cand.thumb), "%s", thumb);
        snprintf(cand.full, sizeof(cand.full), "%s", full);
        snprintf(cand.source_url, sizeof(cand.source_url), "%s", desc);
        snprintf(cand.credit, sizeof(cand.credit), "Wikimedia");

        if (!wm_img_is_dup(&cand, out_imgs, n)) {
            out_imgs[n++] = cand;
        }
        p = oe;
    }

    /* Sort newly added Commons entries by MediaWiki relevance index ascending. */
    for (int i = start_n + 1; i < n; i++) {
        wm_image_t key = out_imgs[i];
        int j = i - 1;
        while (j >= start_n && out_imgs[j].index > key.index) {
            out_imgs[j + 1] = out_imgs[j];
            j--;
        }
        out_imgs[j + 1] = key;
    }
    *io_count = n;
    return (n > start_n) ? 0 : -1;
}

static int wm_collect_wikipedia_images(
    const char *json,
    const char *query,
    wm_image_t *out_imgs,
    int *io_count,
    int max_imgs
) {
    if (!json || !json[0] || !out_imgs || !io_count || max_imgs <= 0) return -1;
    const char *end = json + strlen(json);
    const char *qobj = NULL, *qend = NULL;
    if (json_obj_find_member(json, end, "query", &qobj, &qend) != 0 || *qobj != '{') return -1;
    const char *pobj = NULL, *pend = NULL;
    if (json_obj_find_member(qobj, qend, "pages", &pobj, &pend) != 0 || *pobj != '{') return -1;

    int start_n = *io_count;
    int n = start_n;
    const char *p = pobj + 1;
    while (p < pend && n < max_imgs) {
        skip_ws_end(&p, pend);
        if (p >= pend || *p == '}') break;
        if (*p == ',') { p++; skip_ws_end(&p, pend); }
        if (p >= pend || *p != '"') break;
        char pageid[32];
        if (json_parse_string_adv(&p, pageid, sizeof(pageid)) != 0 || p >= pend) break;
        skip_ws_end(&p, pend);
        if (p >= pend || *p != ':') break;
        p++;
        skip_ws_end(&p, pend);
        const char *oe = json_skip_value(p, pend);
        if (!oe || *p != '{') break;

        char raw_title[256] = "";
        json_obj_get_str(p, oe, "title", raw_title, sizeof(raw_title));
        double didx = 99.0;
        json_obj_get_num(p, oe, "index", &didx);

        if (is_unwanted_wikimedia_title(raw_title, query, 1)) { p = oe; continue; }

        char thumb[512] = "", full[512] = "", page_url[256] = "";
        double tw = 0.0, th = 0.0;
        const char *tobj = NULL, *tend = NULL;
        if (json_obj_find_member(p, oe, "thumbnail", &tobj, &tend) == 0 && *tobj == '{') {
            json_obj_get_str(tobj, tend, "source", thumb, sizeof(thumb));
            json_obj_get_num(tobj, tend, "width", &tw);
            json_obj_get_num(tobj, tend, "height", &th);
        }
        const char *oobj = NULL, *oend = NULL;
        if (json_obj_find_member(p, oe, "original", &oobj, &oend) == 0 && *oobj == '{') {
            json_obj_get_str(oobj, oend, "source", full, sizeof(full));
        }
        if ((tw > 0.0 && tw < 120.0) || (th > 0.0 && th < 80.0)) { p = oe; continue; }

        if (!is_safe_https_url(thumb) || has_disallowed_img_ext(thumb) ||
            is_unwanted_wikimedia_title(thumb, query, 0)) thumb[0] = '\0';
        if (!is_safe_https_url(full) || has_disallowed_img_ext(full) ||
            is_unwanted_wikimedia_title(full, query, 0)) full[0] = '\0';
        if (!thumb[0] && full[0]) snprintf(thumb, sizeof(thumb), "%s", full);
        if (!full[0] && thumb[0]) snprintf(full, sizeof(full), "%s", thumb);
        if (!thumb[0] || !full[0]) { p = oe; continue; }

        if (json_obj_get_str(p, oe, "fullurl", page_url, sizeof(page_url)) != 0 || !is_safe_https_url(page_url)) {
            if (json_obj_get_str(p, oe, "canonicalurl", page_url, sizeof(page_url)) != 0 || !is_safe_https_url(page_url)) {
                page_url[0] = '\0';
            }
        }

        wm_image_t cand;
        memset(&cand, 0, sizeof(cand));
        cand.index = (int)didx;
        cand.score = wm_score_wiki_page(raw_title, query, cand.index);
        compact_copy_chars(raw_title, cand.title, sizeof(cand.title), 60);
        snprintf(cand.thumb, sizeof(cand.thumb), "%s", thumb);
        snprintf(cand.full, sizeof(cand.full), "%s", full);
        snprintf(cand.source_url, sizeof(cand.source_url), "%s", page_url);
        snprintf(cand.credit, sizeof(cand.credit), "Wikimedia");

        if (!wm_img_is_dup(&cand, out_imgs, n)) {
            out_imgs[n++] = cand;
        }
        p = oe;
    }

    /* Sort newly added Wikipedia PageImages by relevance score descending, then index ascending. */
    for (int i = start_n + 1; i < n; i++) {
        wm_image_t key = out_imgs[i];
        int j = i - 1;
        while (j >= start_n &&
               (out_imgs[j].score < key.score ||
                (out_imgs[j].score == key.score && out_imgs[j].index > key.index))) {
            out_imgs[j + 1] = out_imgs[j];
            j--;
        }
        out_imgs[j + 1] = key;
    }
    *io_count = n;
    return (n > start_n) ? 0 : -1;
}

static int wm_emit_gallery(
    const wm_image_t *imgs,
    int count,
    const char *query,
    char *out_title,
    size_t title_cap,
    char *out_snippet,
    size_t snip_cap,
    char *out_widget,
    size_t widget_cap
) {
    if (!imgs || count <= 0) return -1;
    int emit_max = (count > 4) ? 4 : count;
    int actual_emit = emit_max;
    const char *qdisp = (query && query[0]) ? query : imgs[0].title;

    if (out_widget && widget_cap > 0) {
        size_t safe_cap = (widget_cap < 3500u) ? widget_cap : 3500u;
        out_widget[0] = '\0';
        for (int en = emit_max; en >= 1; en--) {
            wbuf_t wb;
            wbuf_init(&wb, out_widget, safe_cap);
            wbuf_append_raw(&wb, "{\"type\":\"images\",\"query\":");
            wbuf_append_json_str(&wb, qdisp);
            wbuf_append_raw(&wb, ",\"images\":[");
            for (int i = 0; i < en; i++) {
                if (i > 0) wbuf_append_raw(&wb, ",");
                wbuf_append_raw(&wb, "{\"title\":");
                wbuf_append_json_str(&wb, imgs[i].title);
                wbuf_append_raw(&wb, ",\"thumb\":");
                wbuf_append_json_str(&wb, imgs[i].thumb);
                wbuf_append_raw(&wb, ",\"full\":");
                wbuf_append_json_str(&wb, imgs[i].full);
                wbuf_append_raw(&wb, ",\"source_url\":");
                wbuf_append_json_str(&wb, imgs[i].source_url);
                wbuf_append_raw(&wb, ",\"credit\":");
                wbuf_append_json_str(&wb, imgs[i].credit[0] ? imgs[i].credit : "Wikimedia");
                wbuf_append_raw(&wb, "}");
            }
            wbuf_append_raw(&wb, "]}");
            if (!wb.overflow) {
                actual_emit = en;
                break;
            }
            out_widget[0] = '\0';
        }
        if (!out_widget[0]) return -1;
    }

    if (out_title && title_cap > 0) {
        snprintf(out_title, title_cap, "Photos of %s", qdisp);
    }
    if (out_snippet && snip_cap > 0) {
        char buf[320];
        int n = snprintf(buf, sizeof(buf), "Pulled %d Wikimedia photo%s for %s: ",
                         actual_emit, actual_emit == 1 ? "" : "s", qdisp);
        size_t w = (n > 0) ? (((size_t)n < sizeof(buf)) ? (size_t)n : sizeof(buf) - 1) : 0;
        for (int i = 0; i < actual_emit && w + 8 < sizeof(buf); i++) {
            int n2 = snprintf(buf + w, sizeof(buf) - w, "%s%s", i > 0 ? ", " : "", imgs[i].title);
            if (n2 <= 0) break;
            if (w + (size_t)n2 >= sizeof(buf)) break;
            if (w + (size_t)n2 > 177 && i > 0) break;
            w += (size_t)n2;
        }
        if (w + 2 < sizeof(buf) && w < 179) { buf[w++] = '.'; buf[w] = '\0'; }
        compact_copy_chars(buf, out_snippet, snip_cap, 180);
    }
    return 0;
}

int tool_match_image_query(const char *query, char *out_term, size_t term_cap) {
    if (out_term && term_cap > 0) out_term[0] = '\0';
    if (!query || !query[0] || !out_term || term_cap < 2) return 0;
    if (tool_has_hardware_ring_intent(query)) return 0;

    char clean[220];
    if (tool_sanitize_search_query(query, clean, sizeof(clean)) != 0) return 0;
    strip_trailing_punct_ws(clean);
    if (strlen(clean) < 6) return 0;

    /* Guard against non-photo intents, tech/OS image terms, and AI image generation requests. */
    if (ci_find_word(clean, "youtube", 0) != NULL ||
        ci_find_word(clean, "recipe", 0) != NULL ||
        ci_strstr(clean, "profile picture") != NULL ||
        ci_strstr(clean, "profile pic") != NULL ||
        ci_strstr(clean, "image format") != NULL ||
        ci_strstr(clean, "image size") != NULL ||
        ci_strstr(clean, "docker image") != NULL ||
        ci_strstr(clean, "iso image") != NULL ||
        ci_strstr(clean, "boot image") != NULL ||
        ci_strstr(clean, "kernel image") != NULL ||
        ci_strstr(clean, "disk image") != NULL ||
        ci_strstr(clean, "container image") != NULL ||
        ci_strstr(clean, "system image") != NULL ||
        ci_strstr(clean, "firmware image") != NULL ||
        ci_strstr(clean, "vm image") != NULL) {
        return 0;
    }

    static const char *kGenGuard[] = {
        "generate an image", "generate image", "generate a picture", "generate a pic", "generate a photo",
        "draw an image", "draw image", "draw a picture", "draw a pic", "draw a photo",
        "create an image", "create image", "create a picture", "create a pic", "create a photo",
        "make an image", "make image", "make a picture", "make a pic", "make a photo",
        "render an image", "render image", "paint a picture", "paint an image",
        "ai image", "ai picture", "ai photo", NULL
    };
    for (int i = 0; kGenGuard[i]; i++) {
        if (ci_strstr(clean, kGenGuard[i]) != NULL) return 0;
    }

    const char *p = clean;
    if (strncasecmp(p, "can you ", 8) == 0) p += 8;
    else if (strncasecmp(p, "could you ", 10) == 0) p += 10;
    else if (strncasecmp(p, "please ", 7) == 0) p += 7;
    while (*p == ' ') p++;

    char term[160];
    term[0] = '\0';
    int matched = 0;

    /* Pattern 1: "what does (a|an|the )?<q> look like" / "what do <q> look like" */
    if (strncasecmp(p, "what does ", 10) == 0 || strncasecmp(p, "what do ", 8) == 0) {
        const char *q = (strncasecmp(p, "what does ", 10) == 0) ? (p + 10) : (p + 8);
        size_t ql = strlen(q);
        if (ql > 10 && strcasecmp(q + ql - 10, " look like") == 0) {
            size_t len = ql - 10;
            if (len < sizeof(term)) {
                memcpy(term, q, len);
                term[len] = '\0';
                matched = 1;
            }
        }
    }

    /* Pattern 2: "(show me|pull up|find)? (a )?(pic|pics|picture|pictures|photo|photos|image|images) of <q>" */
    if (!matched) {
        static const char *kVerbs[] = {
            "show me an ", "show me a ", "show me ",
            "pull up an ", "pull up a ", "pull up ",
            "find me an ", "find me a ", "find me ",
            "find an ", "find a ", "find ",
            "an ", "a ", "", NULL
        };
        static const char *kNouns[] = {
            "pictures of ", "picture of ",
            "photos of ", "photo of ",
            "images of ", "image of ",
            "pics of ", "pic of ", NULL
        };
        for (int vi = 0; kVerbs[vi] && !matched; vi++) {
            size_t vl = strlen(kVerbs[vi]);
            if (vl > 0 && strncasecmp(p, kVerbs[vi], vl) != 0) continue;
            const char *after_v = p + vl;
            for (int ni = 0; kNouns[ni]; ni++) {
                size_t nl = strlen(kNouns[ni]);
                if (strncasecmp(after_v, kNouns[ni], nl) == 0 && after_v[nl] != '\0') {
                    snprintf(term, sizeof(term), "%s", after_v + nl);
                    matched = 1;
                    break;
                }
            }
        }
    }

    if (!matched) return 0;

    trim_quotes_and_ws(term);
    strip_trailing_punct_ws(term);
    static const char *kImgTrail[] = {
        " please", " on google", " on wikimedia", " on wikipedia", " online", NULL
    };
    for (int i = 0; kImgTrail[i]; i++) {
        size_t tl = strlen(term), kl = strlen(kImgTrail[i]);
        if (tl > kl && strcasecmp(term + tl - kl, kImgTrail[i]) == 0) {
            term[tl - kl] = '\0';
            strip_trailing_punct_ws(term);
        }
    }
    char *tp = term;
    if (strncasecmp(tp, "the ", 4) == 0 && tp[4] != '\0') tp += 4;
    else if (strncasecmp(tp, "an ", 3) == 0 && tp[3] != '\0') tp += 3;
    else if (strncasecmp(tp, "a ", 2) == 0 && tp[2] != '\0') tp += 2;
    trim_quotes_and_ws(tp);
    if (strlen(tp) < 2) return 0;
    snprintf(out_term, term_cap, "%s", tp);
    return 1;
}

int tool_parse_wikimedia_images(
    const char *json,
    const char *query,
    char *out_title,
    size_t title_cap,
    char *out_snippet,
    size_t snip_cap,
    char *out_widget,
    size_t widget_cap
) {
    if (out_title && title_cap > 0) out_title[0] = '\0';
    if (out_snippet && snip_cap > 0) out_snippet[0] = '\0';
    if (out_widget && widget_cap > 0) out_widget[0] = '\0';

    wm_image_t *imgs = (wm_image_t *)calloc(8, sizeof(*imgs));
    if (!imgs) return -1;
    int count = 0;
    int ret = -1;
    if (wm_collect_commons_images(json, query, imgs, &count, 8) == 0 && count > 0) {
        ret = wm_emit_gallery(imgs, count, query, out_title, title_cap,
                              out_snippet, snip_cap, out_widget, widget_cap);
    }
    free(imgs);
    return ret;
}

int tool_parse_wikipedia_pageimages(
    const char *json,
    const char *query,
    char *out_title,
    size_t title_cap,
    char *out_snippet,
    size_t snip_cap,
    char *out_widget,
    size_t widget_cap
) {
    if (out_title && title_cap > 0) out_title[0] = '\0';
    if (out_snippet && snip_cap > 0) out_snippet[0] = '\0';
    if (out_widget && widget_cap > 0) out_widget[0] = '\0';

    wm_image_t *imgs = (wm_image_t *)calloc(8, sizeof(*imgs));
    if (!imgs) return -1;
    int count = 0;
    int ret = -1;
    if (wm_collect_wikipedia_images(json, query, imgs, &count, 8) == 0 && count > 0) {
        ret = wm_emit_gallery(imgs, count, query, out_title, title_cap,
                              out_snippet, snip_cap, out_widget, widget_cap);
    }
    free(imgs);
    return ret;
}

static int try_wikimedia_images(
    const char *term,
    int64_t deadline,
    char *out_source,
    size_t src_cap,
    char *out_title,
    size_t title_cap,
    char *out_snippet,
    size_t snip_cap,
    char *out_widget,
    size_t widget_cap
) {
    const size_t cap = 65536u;
    char *buf = (char *)malloc(cap);
    wm_image_t *imgs = (wm_image_t *)calloc(8, sizeof(*imgs));
    if (!buf || !imgs) { free(buf); free(imgs); return -1; }

    char enc[256], url[512];
    tool_url_encode(term, enc, sizeof(enc));

    int count = 0;
    int64_t rem = deadline - tools_now_ms();
    if (rem >= 350) {
        int step_ms = (int)(rem < 2200 ? rem : 2200);
        snprintf(url, sizeof(url),
                 "https://commons.wikimedia.org/w/api.php?action=query&generator=search"
                 "&gsrnamespace=6&gsrsearch=%s+filetype:bitmap&gsrlimit=8"
                 "&prop=imageinfo&iiprop=url%%7Cmime%%7Csize&iiurlwidth=480&format=json",
                 enc);
        int status = 0;
        if (https_get_curl_cap(url, step_ms, cap - 64u, &status, buf, cap) == 0 && status == 200) {
            wm_collect_commons_images(buf, term, imgs, &count, 8);
        }
    }

    /* Fast path: 1 HTTP request if Commons already gave >= 2 clean photos.
     * Fallback to Wikipedia PageImages only on cirrussearch-too-busy-error or < 2 photos. */
    if (count < 2) {
        rem = deadline - tools_now_ms();
        if (rem >= 350) {
            int step_ms = (int)(rem < 2200 ? rem : 2200);
            snprintf(url, sizeof(url),
                     "https://en.wikipedia.org/w/api.php?action=query&generator=search"
                     "&gsrsearch=%s&gsrlimit=8&prop=pageimages%%7Cinfo"
                     "&piprop=thumbnail%%7Coriginal&pithumbsize=480&inprop=url&format=json",
                     enc);
            int status = 0;
            if (https_get_curl_cap(url, step_ms, cap - 64u, &status, buf, cap) == 0 && status == 200) {
                wm_collect_wikipedia_images(buf, term, imgs, &count, 8);
            }
        }
    }

    int ret = -1;
    if (count > 0 &&
        wm_emit_gallery(imgs, count, term, out_title, title_cap,
                        out_snippet, snip_cap, out_widget, widget_cap) == 0) {
        if (out_source && src_cap > 0) snprintf(out_source, src_cap, "wikimedia_images");
        ret = 0;
    }
    free(buf);
    free(imgs);
    return ret;
}

int tool_is_release_date_fast_path(const char *query, int today_y) {
    if (!query || !query[0]) return 0;
    if (tool_has_hardware_ring_intent(query)) return 0;
    if (today_y > 0 && tool_detect_future_year_query(query, today_y)) return 0;
    if (!is_release_date_query(query)) return 0;

    /* Require explicit release/launch/come-out phrasing so bare "when" never hijacks
     * unrelated personal/historical/subjective prompts. */
    int explicit_rel = (ci_strstr(query, "release date") != NULL ||
                        ci_strstr(query, "launch date") != NULL ||
                        ci_strstr(query, "announcement date") != NULL ||
                        ci_strstr(query, "come out") != NULL ||
                        ci_strstr(query, "came out") != NULL ||
                        ci_strstr(query, "release of") != NULL ||
                        ci_strstr(query, "launch of") != NULL ||
                        ci_find_word(query, "released", 0) != NULL ||
                        ci_find_word(query, "launched", 0) != NULL);
    if (!explicit_rel) return 0;

    /* Reject definitional, meta, and personal phrasing. */
    static const char *kReject[] = {
        "press release", "release notes", "tax release", "press launch",
        "should i", "should we", "what is a ", "what are ", "define ",
        "meaning of ", " my ", " your ", " i ", " you ", "we ",
        "stress", "anger", "tension", NULL
    };
    if (strncasecmp(query, "my ", 3) == 0 || strncasecmp(query, "when should i", 13) == 0 ||
        strncasecmp(query, "when did i", 10) == 0 || strncasecmp(query, "when do i", 9) == 0 ||
        strncasecmp(query, "when can i", 10) == 0) {
        return 0;
    }
    for (int i = 0; kReject[i]; i++) {
        if (ci_strstr(query, kReject[i]) != NULL) return 0;
    }

    char ent[160];
    if (tool_extract_entity_candidate(query, ent, sizeof(ent)) != 0 || strlen(ent) < 2) {
        return 0;
    }
    return 1;
}

static int try_flash_index_lookup(
    const char *qclean,
    char *out_source,
    size_t src_cap,
    char *out_title,
    size_t title_cap,
    char *out_snippet,
    size_t snip_cap
);

static int tool_is_static_flash_fast_path(const char *qclean) {
    if (!qclean || !qclean[0]) return 0;
    if (!flash_index_query_is_static(qclean)) return 0;

    /* Exclude creative, coding, and open explanatory prompts where direct generation is preferred. */
    if (strncasecmp(qclean, "write ", 6) == 0 ||
        strncasecmp(qclean, "explain ", 8) == 0 ||
        strncasecmp(qclean, "describe ", 9) == 0 ||
        strncasecmp(qclean, "tell me a ", 10) == 0 ||
        ci_find_word(qclean, "essay", 0) != NULL ||
        ci_find_word(qclean, "poem", 0) != NULL ||
        ci_find_word(qclean, "story", 0) != NULL ||
        ci_find_word(qclean, "python", 0) != NULL ||
        ci_find_word(qclean, "javascript", 0) != NULL ||
        ci_find_word(qclean, "function", 0) != NULL) {
        return 0;
    }

    static const char *kExactPhrases[] = {
        "atomic number of ",
        "atomic mass of ",
        "atomic weight of ",
        "chemical symbol for ",
        "chemical symbol of ",
        "element symbol for ",
        "symbol for ",
        "boiling point of ",
        "melting point of ",
        "speed of light",
        "speed of sound",
        "gravitational constant",
        "avogadro",
        "planck's constant",
        "absolute zero",
        "who invented ",
        "who discovered ",
        "height of mount ",
        "how tall is mount ",
        NULL
    };
    for (int i = 0; kExactPhrases[i]; i++) {
        const char *hit = ci_strstr(qclean, kExactPhrases[i]);
        if (hit && (hit == qclean || !isalnum((unsigned char)hit[-1]))) {
            return 1;
        }
    }
    return 0;
}

int tool_try_fast_path_ex(const char *prompt, BiscuitFastPathResult *out) {
    if (!out) return 0;
    memset(out, 0, sizeof(*out));

    char qclean[220];
    if (tool_sanitize_search_query(prompt, qclean, sizeof(qclean)) != 0) return 0;

    /* 0. Multi-intent hardware/ring guard: never short-circuit chained ring/LED prompts. */
    if (tool_has_hardware_ring_intent(qclean)) return 0;

    /* 1. Deterministic 0ms local utilities (world clock, coin/dice RNG, unit convert, bill split/tip, letter count, dev utils, calendar math). */
    {
        char tz_s[64];
        if (tool_try_get_time_prompt(qclean, tz_s, sizeof(tz_s),
                                     out->title, sizeof(out->title),
                                     out->snippet, sizeof(out->snippet),
                                     out->direct_answer, sizeof(out->direct_answer))) {
            snprintf(out->tool, sizeof(out->tool), "get_time");
            snprintf(out->query, sizeof(out->query), "%s", tz_s);
            snprintf(out->source, sizeof(out->source), "clock");
            out->is_direct_deterministic = 1;
            out->matched = 1;
            return 1;
        }
    }
    if (tool_try_rng_prompt(qclean, out->title, sizeof(out->title),
                            out->snippet, sizeof(out->snippet),
                            out->direct_answer, sizeof(out->direct_answer))) {
        snprintf(out->tool, sizeof(out->tool), "calculate");
        snprintf(out->query, sizeof(out->query), "%s", qclean);
        snprintf(out->source, sizeof(out->source), "rng");
        out->is_direct_deterministic = 1;
        out->matched = 1;
        return 1;
    }
    if (tool_try_unit_convert(qclean, out->title, sizeof(out->title), out->snippet, sizeof(out->snippet))) {
        snprintf(out->tool, sizeof(out->tool), "web_search");
        snprintf(out->query, sizeof(out->query), "%s", qclean);
        snprintf(out->source, sizeof(out->source), "unit-convert");
        out->matched = 1;
        return 1;
    }
    if (tool_try_bill_split_ex(qclean, out->title, sizeof(out->title), out->snippet, sizeof(out->snippet),
                               out->direct_answer, sizeof(out->direct_answer),
                               out->widget_json, sizeof(out->widget_json))) {
        snprintf(out->tool, sizeof(out->tool), "calculate");
        snprintf(out->query, sizeof(out->query), "%s", qclean);
        snprintf(out->source, sizeof(out->source), "bill-split");
        out->has_widget = (out->widget_json[0] != '\0');
        out->is_direct_deterministic = 1;
        out->matched = 1;
        return 1;
    }
    if (tool_try_letter_count(qclean, out->title, sizeof(out->title), out->snippet, sizeof(out->snippet),
                              out->direct_answer, sizeof(out->direct_answer),
                              out->widget_json, sizeof(out->widget_json))) {
        snprintf(out->tool, sizeof(out->tool), "calculate");
        snprintf(out->query, sizeof(out->query), "%s", qclean);
        snprintf(out->source, sizeof(out->source), "letter_count");
        out->has_widget = (out->widget_json[0] != '\0');
        out->is_direct_deterministic = 1;
        out->matched = 1;
        return 1;
    }
    if (tool_try_dev_util(qclean, out->title, sizeof(out->title), out->snippet, sizeof(out->snippet))) {
        snprintf(out->tool, sizeof(out->tool), "calculate");
        snprintf(out->query, sizeof(out->query), "%s", qclean);
        snprintf(out->source, sizeof(out->source), "dev-util");
        out->is_direct_deterministic = 1;
        snprintf(out->direct_answer, sizeof(out->direct_answer), "%s", out->snippet);
        out->matched = 1;
        return 1;
    }

    char today[16];
    tool_format_today_utc(today);
    int ty = 0, tm = 0, td = 0;
    tool_parse_iso_date(today, &ty, &tm, &td);

    if (tool_try_calendar_query(qclean, ty, tm, td, out->title, sizeof(out->title), out->snippet, sizeof(out->snippet))) {
        snprintf(out->tool, sizeof(out->tool), "web_search");
        snprintf(out->query, sizeof(out->query), "%s", qclean);
        snprintf(out->source, sizeof(out->source), "calendar");
        out->matched = 1;
        return 1;
    }

    /* 2. Explicit translation prompt -> MyMemory zero-key live translation. */
    char tx_text[200], tx_src[12], tx_tgt[12];
    if (tool_try_parse_translate_prompt(qclean, tx_text, sizeof(tx_text),
                                        tx_src, sizeof(tx_src), tx_tgt, sizeof(tx_tgt))) {
        char trans_only[512], err[96];
        if (tool_translate(tx_text, tx_src, tx_tgt, 2500, out->source, sizeof(out->source),
                           out->title, sizeof(out->title), trans_only, sizeof(trans_only),
                           out->snippet, sizeof(out->snippet), err, sizeof(err)) == 0) {
            snprintf(out->tool, sizeof(out->tool), "translate");
            snprintf(out->query, sizeof(out->query), "%s", qclean);
            out->matched = 1;
            return 1;
        }
        return 0;
    }

    /* 3. Live news headlines -> NPR/BBC RSS or HN Algolia. */
    int news_kind = tool_classify_news_query(qclean);
    if (news_kind > 0) {
        if (news_kind == 2 && !ci_strstr(qclean, "ars technica")) {
            const size_t hn_cap = 16384;
            char *hbuf = (char *)malloc(hn_cap);
            if (hbuf) {
                int status = 0;
                if (https_get_curl("https://hn.algolia.com/api/v1/search?tags=front_page&hitsPerPage=4",
                                   2000, &status, hbuf, hn_cap) == 0 && status == 200 &&
                    tool_parse_hn_frontpage(hbuf, out->title, sizeof(out->title), out->snippet, sizeof(out->snippet)) == 0) {
                    free(hbuf);
                    snprintf(out->tool, sizeof(out->tool), "web_search");
                    snprintf(out->query, sizeof(out->query), "%s", qclean);
                    snprintf(out->source, sizeof(out->source), "hackernews");
                    out->matched = 1;
                    return 1;
                }
                free(hbuf);
            }
        }
        if (try_rss_news(news_kind, 2400, out->source, sizeof(out->source),
                         out->title, sizeof(out->title), out->snippet, sizeof(out->snippet)) == 0) {
            snprintf(out->tool, sizeof(out->tool), "web_search");
            snprintf(out->query, sizeof(out->query), "%s", qclean);
            out->matched = 1;
            return 1;
        }
        return 0;
    }

    /* 4. Live crypto (Coinbase), FX (ER-API), Stocks/ETFs/Indices (Yahoo),
     *    Extended Weather/AQI (Open-Meteo), Public Holidays (Nager.Date),
     *    Current Officeholders (Wikidata P35/P6), Rich Media (YouTube, iTunes),
     *    Recipes (TheMealDB), Superlative Locations (with place alias expansion). */
    char crypto_sym[8], crypto_name[24];
    double fx_amt = 1.0;
    char fx_base[4], fx_target[4];
    char stock_sym[16], stock_name[32];
    char w_loc[96];
    int w_aqi = 0;
    char hol_name[64], hol_cc[4];
    int hol_yr = ty;
    char oh_ctry[96], oh_qid[24];
    const char *oh_prop = NULL, *oh_role = NULL;
    char yt_term[160], music_term[160], recipe_dish[160], img_term[160], sup_expanded[256];

    int is_crypto = tool_match_crypto_query(qclean, crypto_sym, crypto_name);
    int is_fx = !is_crypto && tool_parse_fx_query(qclean, &fx_amt, fx_base, fx_target);
    int is_stock = !is_crypto && !is_fx && tool_match_stock_query(qclean, stock_sym, stock_name);
    int is_wext = !is_crypto && !is_fx && !is_stock && tool_match_weather_query(qclean, w_loc, sizeof(w_loc), &w_aqi);
    int is_hol = !is_crypto && !is_fx && !is_stock && !is_wext &&
                 tool_match_holiday_query(qclean, ty, tm, td, hol_name, sizeof(hol_name), &hol_yr, hol_cc);
    int is_oh = !is_crypto && !is_fx && !is_stock && !is_wext && !is_hol &&
                tool_match_officeholder_query(qclean, oh_ctry, sizeof(oh_ctry), oh_qid, sizeof(oh_qid), &oh_prop, &oh_role);
    wd_query_kind_t fp_wd_kind = (!is_crypto && !is_fx && !is_stock && !is_wext && !is_hol && !is_oh)
        ? classify_wikidata_query(qclean) : WD_KIND_NONE;
    int is_wd = (fp_wd_kind == WD_KIND_CAPITAL || fp_wd_kind == WD_KIND_POPULATION ||
                 fp_wd_kind == WD_KIND_CEO || fp_wd_kind == WD_KIND_FOUNDER);
    if (is_wd) {
        char wd_ent[96];
        if (tool_extract_entity_candidate(qclean, wd_ent, sizeof(wd_ent)) != 0) is_wd = 0;
    }
    int is_yt = (!is_crypto && !is_fx && !is_stock && !is_wext && !is_hol && !is_oh && !is_wd &&
                 tool_match_youtube_query(qclean, yt_term, sizeof(yt_term)));
    int is_music = (!is_crypto && !is_fx && !is_stock && !is_wext && !is_hol && !is_oh && !is_wd && !is_yt &&
                    tool_match_music_query(qclean, music_term, sizeof(music_term)));
    int is_recipe = (!is_crypto && !is_fx && !is_stock && !is_wext && !is_hol && !is_oh && !is_wd && !is_yt && !is_music &&
                     tool_match_recipe_query(qclean, recipe_dish, sizeof(recipe_dish)));
    int is_image = (!is_crypto && !is_fx && !is_stock && !is_wext && !is_hol && !is_oh && !is_wd && !is_yt && !is_music && !is_recipe &&
                    tool_match_image_query(qclean, img_term, sizeof(img_term)));
    int is_sup_loc = (!is_crypto && !is_fx && !is_stock && !is_wext && !is_hol && !is_oh && !is_wd && !is_yt && !is_music && !is_recipe && !is_image &&
                      tool_match_superlative_location_query(qclean, sup_expanded, sizeof(sup_expanded)));
    int is_rel = (!is_crypto && !is_fx && !is_stock && !is_wext && !is_hol && !is_oh && !is_wd && !is_yt && !is_music && !is_recipe && !is_image && !is_sup_loc &&
                  tool_is_release_date_fast_path(qclean, ty));
    char explicit_ws_q[220];
    explicit_ws_q[0] = '\0';
    int is_explicit_web = (!is_crypto && !is_fx && !is_stock && !is_wext && !is_hol && !is_oh && !is_wd &&
                           !is_yt && !is_music && !is_recipe && !is_image && !is_sup_loc && !is_rel &&
                           tool_match_explicit_web_search(qclean, explicit_ws_q, sizeof(explicit_ws_q)));
    int is_dyn_web = (!is_crypto && !is_fx && !is_stock && !is_wext && !is_hol && !is_oh && !is_wd &&
                      !is_yt && !is_music && !is_recipe && !is_image && !is_sup_loc && !is_rel && !is_explicit_web &&
                      tool_has_configured_web_search() && tool_is_dynamic_web_fast_path(qclean));

    if (!is_crypto && !is_fx && !is_stock && !is_wext && !is_hol && !is_oh && !is_wd &&
        !is_yt && !is_music && !is_recipe && !is_image && !is_sup_loc && !is_rel && !is_explicit_web && !is_dyn_web) {
        /* 5. High-precision static reference facts -> zero-RAM BFIX v1 eMMC Flash Encyclopedia (<3 ms). */
        if (tool_has_flash_index() && tool_is_static_flash_fast_path(qclean) &&
            try_flash_index_lookup(qclean, out->source, sizeof(out->source),
                                   out->title, sizeof(out->title),
                                   out->snippet, sizeof(out->snippet))) {
            snprintf(out->tool, sizeof(out->tool), "web_search");
            snprintf(out->query, sizeof(out->query), "%s", qclean);
            out->matched = 1;
            return 1;
        }
        return 0;
    }

    if (is_explicit_web || is_dyn_web) {
        const char *ws_target = (is_explicit_web && explicit_ws_q[0]) ? explicit_ws_q : qclean;
        char ws_err[128];
        ws_err[0] = '\0';
        if (tool_web_search_ex(ws_target, 4200, 1,
                               out->source, sizeof(out->source),
                               out->title, sizeof(out->title),
                               out->snippet, sizeof(out->snippet),
                               out->widget_json, sizeof(out->widget_json),
                               ws_err, sizeof(ws_err)) == 0 &&
            out->snippet[0] != '\0') {
            snprintf(out->tool, sizeof(out->tool), "web_search");
            snprintf(out->query, sizeof(out->query), "%s", ws_target);
            out->has_widget = (out->widget_json[0] != '\0');
            out->matched = 1;
            return 1;
        }
        return 0;
    }

    if (is_yt) {
        if (fetch_youtube_search_streaming(yt_term, 5000, out->source, sizeof(out->source),
                                           out->title, sizeof(out->title),
                                           out->snippet, sizeof(out->snippet),
                                           out->widget_json, sizeof(out->widget_json)) == 0) {
            snprintf(out->tool, sizeof(out->tool), "youtube_search");
            snprintf(out->query, sizeof(out->query), "%s", yt_term);
            out->has_widget = (out->widget_json[0] != '\0');
            out->matched = 1;
            return 1;
        }
        return 0;
    }
    if (is_music) {
        if (try_itunes_music(music_term, 2500, out->source, sizeof(out->source),
                             out->title, sizeof(out->title),
                             out->snippet, sizeof(out->snippet),
                             out->widget_json, sizeof(out->widget_json)) == 0) {
            snprintf(out->tool, sizeof(out->tool), "music_search");
            snprintf(out->query, sizeof(out->query), "%s", music_term);
            out->has_widget = (out->widget_json[0] != '\0');
            out->matched = 1;
            return 1;
        }
        return 0;
    }
    if (is_recipe) {
        if (try_mealdb_recipe(recipe_dish, tools_now_ms() + 3400, out->source, sizeof(out->source),
                              out->title, sizeof(out->title),
                              out->snippet, sizeof(out->snippet),
                              out->widget_json, sizeof(out->widget_json)) == 0) {
            snprintf(out->tool, sizeof(out->tool), "recipe_search");
            snprintf(out->query, sizeof(out->query), "%s", recipe_dish);
            out->has_widget = (out->widget_json[0] != '\0');
            out->matched = 1;
            return 1;
        }
        return 0;
    }
    if (is_image) {
        if (try_wikimedia_images(img_term, tools_now_ms() + 3600, out->source, sizeof(out->source),
                                 out->title, sizeof(out->title),
                                 out->snippet, sizeof(out->snippet),
                                 out->widget_json, sizeof(out->widget_json)) == 0) {
            snprintf(out->tool, sizeof(out->tool), "image_search");
            snprintf(out->query, sizeof(out->query), "%s", img_term);
            out->has_widget = (out->widget_json[0] != '\0');
            out->matched = 1;
            return 1;
        }
        return 0;
    }

    if (is_sup_loc || is_rel) {
        const char *ws_q = (is_sup_loc && sup_expanded[0]) ? sup_expanded : qclean;
        char sup_err[128];
        sup_err[0] = '\0';
        if (tool_web_search_ex(ws_q, 3800, 0,
                               out->source, sizeof(out->source),
                               out->title, sizeof(out->title),
                               out->snippet, sizeof(out->snippet),
                               out->widget_json, sizeof(out->widget_json),
                               sup_err, sizeof(sup_err)) == 0 &&
            out->snippet[0] != '\0') {
            snprintf(out->tool, sizeof(out->tool), "web_search");
            snprintf(out->query, sizeof(out->query), "%s", ws_q);
            out->has_widget = (out->widget_json[0] != '\0');
            out->matched = 1;
            return 1;
        }
        return 0;
    }

    /* Heap-allocate reusable 64 KiB HTTP buffer so large Wikidata P6/P35 claim sets (e.g. Q16=30KB) fit safely. */
    const size_t resp_cap = 65536;
    char *resp = (char *)malloc(resp_cap);
    if (!resp) return 0;

    char url[384];
    int status = 0, ok = 0;
    int64_t dl = tools_now_ms() + 3400;

    if (is_crypto) {
        snprintf(url, sizeof(url), "https://api.coinbase.com/v2/prices/%s-USD/spot", crypto_sym);
        if (https_get_curl(url, 2000, &status, resp, resp_cap) == 0 && status == 200 &&
            tool_parse_coinbase_spot_ex(resp, crypto_sym, crypto_name, today,
                                        out->title, sizeof(out->title),
                                        out->snippet, sizeof(out->snippet),
                                        out->widget_json, sizeof(out->widget_json)) == 0) {
            snprintf(out->tool, sizeof(out->tool), "web_search");
            snprintf(out->query, sizeof(out->query), "%s", qclean);
            snprintf(out->source, sizeof(out->source), "coinbase");
            out->has_widget = (out->widget_json[0] != '\0');
            out->matched = 1;
            ok = 1;
        }
    } else if (is_fx) {
        snprintf(url, sizeof(url), "https://open.er-api.com/v6/latest/%s", fx_base);
        if (https_get_curl(url, 2000, &status, resp, resp_cap) == 0 && status == 200 &&
            tool_parse_erapi_rate(resp, fx_base, fx_target, fx_amt,
                                  out->title, sizeof(out->title),
                                  out->snippet, sizeof(out->snippet)) == 0) {
            snprintf(out->tool, sizeof(out->tool), "web_search");
            snprintf(out->query, sizeof(out->query), "%s", qclean);
            snprintf(out->source, sizeof(out->source), "exchange-rate");
            out->matched = 1;
            ok = 1;
        }
    } else if (is_stock) {
        if (try_yahoo_stock(stock_sym, stock_name, today, 2200, resp, resp_cap,
                            out->source, sizeof(out->source),
                            out->title, sizeof(out->title),
                            out->snippet, sizeof(out->snippet),
                            out->widget_json, sizeof(out->widget_json)) == 0) {
            snprintf(out->tool, sizeof(out->tool), "web_search");
            snprintf(out->query, sizeof(out->query), "%s", qclean);
            out->has_widget = (out->widget_json[0] != '\0');
            out->matched = 1;
            ok = 1;
        }
    } else if (is_wext) {
        if (try_open_meteo_extended(qclean, w_loc, w_aqi, dl, resp, resp_cap,
                                    out->source, sizeof(out->source),
                                    out->title, sizeof(out->title),
                                    out->snippet, sizeof(out->snippet),
                                    out->widget_json, sizeof(out->widget_json)) == 0) {
            snprintf(out->tool, sizeof(out->tool), "web_search");
            snprintf(out->query, sizeof(out->query), "%s", qclean);
            out->has_widget = (out->widget_json[0] != '\0');
            out->matched = 1;
            ok = 1;
        }
    } else if (is_hol) {
        if (try_holiday_lookup(qclean, ty, tm, td, 2000, resp, resp_cap,
                               out->source, sizeof(out->source),
                               out->title, sizeof(out->title),
                               out->snippet, sizeof(out->snippet)) == 1) {
            snprintf(out->tool, sizeof(out->tool), "web_search");
            snprintf(out->query, sizeof(out->query), "%s", qclean);
            out->matched = 1;
            ok = 1;
        }
    } else if (is_oh) {
        if (try_wikidata_lookup(qclean, WD_KIND_OFFICEHOLDER, today, dl, resp, resp_cap,
                                out->source, sizeof(out->source),
                                out->title, sizeof(out->title),
                                out->snippet, sizeof(out->snippet)) == 1) {
            snprintf(out->tool, sizeof(out->tool), "web_search");
            snprintf(out->query, sizeof(out->query), "%s", qclean);
            out->matched = 1;
            ok = 1;
        }
    } else if (is_wd) {
        if (try_wikidata_lookup(qclean, fp_wd_kind, today, dl, resp, resp_cap,
                                out->source, sizeof(out->source),
                                out->title, sizeof(out->title),
                                out->snippet, sizeof(out->snippet)) == 1) {
            snprintf(out->tool, sizeof(out->tool), "web_search");
            snprintf(out->query, sizeof(out->query), "%s", qclean);
            out->matched = 1;
            ok = 1;
        }
    }
    free(resp);
    return ok;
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

    BiscuitFastPathResult *res = (BiscuitFastPathResult *)calloc(1, sizeof(*res));
    if (!res) return 0;
    int ok = tool_try_fast_path_ex(prompt, res);
    if (ok) {
        if (out_tool_name && name_cap > 0) snprintf(out_tool_name, name_cap, "%s", res->tool);
        if (out_query && q_cap > 0) snprintf(out_query, q_cap, "%s", res->query);
        if (out_source && src_cap > 0) snprintf(out_source, src_cap, "%s", res->source);
        if (out_title && title_cap > 0) snprintf(out_title, title_cap, "%s", res->title);
        if (out_snippet && snip_cap > 0) snprintf(out_snippet, snip_cap, "%s", res->snippet);
    }
    free(res);
    return ok;
}

static pthread_rwlock_t g_flash_lock = PTHREAD_RWLOCK_INITIALIZER;
static flash_index_t    g_flash_idx = { .fd = -1 };
static int              g_flash_open = 0;

int tool_set_flash_index(const char *path) {
    pthread_rwlock_wrlock(&g_flash_lock);
    if (g_flash_open) {
        flash_index_close(&g_flash_idx);
        g_flash_open = 0;
    }
    int rc = -1;
    if (path && path[0]) {
        if (flash_index_open(&g_flash_idx, path) == 0) {
            g_flash_open = 1;
            rc = 0;
        }
    }
    pthread_rwlock_unlock(&g_flash_lock);
    return rc;
}

void tool_close_flash_index(void) {
    pthread_rwlock_wrlock(&g_flash_lock);
    if (g_flash_open) {
        flash_index_close(&g_flash_idx);
        g_flash_open = 0;
    }
    pthread_rwlock_unlock(&g_flash_lock);
}

int tool_has_flash_index(void) {
    pthread_rwlock_rdlock(&g_flash_lock);
    int has = g_flash_open;
    pthread_rwlock_unlock(&g_flash_lock);
    return has;
}

uint32_t tool_flash_index_entries(void) {
    pthread_rwlock_rdlock(&g_flash_lock);
    uint32_t n = g_flash_open ? g_flash_idx.num_entries : 0u;
    pthread_rwlock_unlock(&g_flash_lock);
    return n;
}

static int flash_has_ci_substr(const char *hay, const char *needle) {
    return (hay && needle && ci_strstr(hay, needle) != NULL);
}

static int flash_hit_satisfies_query(const char *qclean, const char *title, const char *snip) {
    if (!qclean || !snip || !snip[0]) return 0;

    /* Exact year tokens in query must appear in title or snippet. */
    int qyears[4];
    int nyears = extract_query_years(qclean, qyears);
    for (int i = 0; i < nyears; i++) {
        if (!contains_year_token(title, qyears[i]) && !contains_year_token(snip, qyears[i])) {
            return 0;
        }
    }

    if (is_numeric_fact_query(qclean) && !snippet_has_digit(snip)) return 0;
    if (is_release_date_query(qclean) && !snippet_has_year(snip)) return 0;
    if ((ci_strstr(qclean, "when was ") != NULL || ci_strstr(qclean, "when did ") != NULL ||
         ci_strstr(qclean, "what year ") != NULL || ci_strstr(qclean, "what date ") != NULL) &&
        !snippet_has_year(snip)) {
        return 0;
    }

    if (ci_find_word(qclean, "height", 0) || ci_strstr(qclean, "how tall")) {
        if (!snippet_has_digit(snip)) return 0;
        if (!flash_has_ci_substr(snip, "height") && !flash_has_ci_substr(snip, "tall") &&
            !flash_has_ci_substr(snip, "high") && !flash_has_ci_substr(snip, "meter") &&
            !flash_has_ci_substr(snip, "metre") && !flash_has_ci_substr(snip, "feet") &&
            !flash_has_ci_substr(snip, " ft")) {
            return 0;
        }
    }
    if (ci_strstr(qclean, "boiling point") || ci_find_word(qclean, "boil", 1)) {
        if (!snippet_has_digit(snip) || !flash_has_ci_substr(snip, "boil")) return 0;
    }
    if (ci_strstr(qclean, "melting point") || ci_find_word(qclean, "melt", 1)) {
        if (!snippet_has_digit(snip) || !flash_has_ci_substr(snip, "melt")) return 0;
    }
    if (ci_strstr(qclean, "atomic number")) {
        if (!snippet_has_digit(snip) || !flash_has_ci_substr(snip, "atomic")) return 0;
    }
    if (ci_strstr(qclean, "atomic mass") || ci_strstr(qclean, "atomic weight")) {
        if (!snippet_has_digit(snip) ||
            (!flash_has_ci_substr(snip, "mass") && !flash_has_ci_substr(snip, "weight"))) {
            return 0;
        }
    }
    if (ci_strstr(qclean, "chemical symbol") || ci_find_word(qclean, "symbol", 0)) {
        if (!flash_has_ci_substr(snip, "symbol")) return 0;
    }
    if (ci_strstr(qclean, "speed of")) {
        if (!snippet_has_digit(snip)) return 0;
    }
    if (ci_find_word(qclean, "invented", 0) || ci_find_word(qclean, "inventor", 0)) {
        if (!flash_has_ci_substr(snip, "invent") && !flash_has_ci_substr(snip, "patent")) return 0;
    }
    if (ci_find_word(qclean, "discovered", 0) || ci_find_word(qclean, "discoverer", 0)) {
        if (!flash_has_ci_substr(snip, "discover")) return 0;
    }
    if (ci_find_word(qclean, "wrote", 0) || ci_find_word(qclean, "author", 0) ||
        ci_find_word(qclean, "written", 0)) {
        if (!flash_has_ci_substr(snip, "wrote") && !flash_has_ci_substr(snip, "written") &&
            !flash_has_ci_substr(snip, "author") && !flash_has_ci_substr(snip, "by ")) {
            return 0;
        }
    }
    if (ci_find_word(qclean, "painted", 0)) {
        if (!flash_has_ci_substr(snip, "paint")) return 0;
    }
    if (ci_find_word(qclean, "composed", 0)) {
        if (!flash_has_ci_substr(snip, "compos")) return 0;
    }
    if (ci_find_word(qclean, "causes", 0) || ci_find_word(qclean, "cause", 0)) {
        if (!flash_has_ci_substr(snip, "caus") && !flash_has_ci_substr(snip, "because") &&
            !flash_has_ci_substr(snip, "due to") && !flash_has_ci_substr(snip, "result")) {
            return 0;
        }
    }
    if (ci_find_word(qclean, "when", 0) || ci_find_word(qclean, "year", 0)) {
        if (!snippet_has_year(snip) && !flash_has_ci_substr(snip, "century") &&
            !flash_has_ci_substr(snip, "bc") && !flash_has_ci_substr(snip, "bce")) {
            return 0;
        }
    }
    if (ci_find_word(qclean, "where", 0)) {
        if (!flash_has_ci_substr(snip, " in ") && !flash_has_ci_substr(snip, "located") &&
            !flash_has_ci_substr(snip, "border") && !flash_has_ci_substr(snip, "continent") &&
            !flash_has_ci_substr(snip, "country") && !flash_has_ci_substr(snip, "ocean") &&
            !flash_has_ci_substr(snip, "mountain") && !flash_has_ci_substr(snip, "river") &&
            !flash_has_ci_substr(snip, "sea")) {
            return 0;
        }
    }
    return 1;
}

static int flash_extract_key_candidate(const char *qclean, char *out, size_t out_cap) {
    if (!qclean || !out || out_cap < 2) return -1;
    out[0] = '\0';
    char buf[160];
    snprintf(buf, sizeof(buf), "%s", qclean);
    size_t len = strlen(buf);
    while (len > 0 && (buf[len - 1] == '?' || buf[len - 1] == '!' ||
                       buf[len - 1] == '.' || buf[len - 1] == ' ')) {
        buf[--len] = '\0';
    }
    if (len < 1) return -1;

    const char *p = buf;
    static const char *kPrefixes[] = {
        "what is the chemical symbol for ", "what's the chemical symbol for ",
        "what is the chemical symbol of ", "chemical symbol for ", "chemical symbol of ",
        "what is the element symbol for ", "what's the element symbol for ",
        "what is the element symbol of ", "element symbol for ", "element symbol of ",
        "what is the symbol for ", "symbol for ", "symbol of ",
        "what is the atomic number of ", "what's the atomic number of ", "atomic number of ",
        "what is the atomic mass of ", "what's the atomic mass of ", "atomic mass of ",
        "what is the atomic weight of ", "atomic weight of ",
        "what is the boiling point of ", "what's the boiling point of ", "boiling point of ",
        "what is the melting point of ", "what's the melting point of ", "melting point of ",
        "what is the height of ", "what's the height of ", "height of ",
        "how tall is ", "how high is ", "how deep is ",
        "who invented ", "who wrote ", "who discovered ", "who painted ",
        "who composed ", "who created ", "who designed ", "who built ",
        "what causes ", "what caused ", "what is the meaning of ", "meaning of ",
        "explain ", "define ", "tell me about ",
        "when was ", "when did ", "where is ", "where was ",
        "what is ", "what was ", "what were ", "what are ",
        "who is ", "who was ", "who were ",
        NULL
    };
    int matched = 0;
    for (int pass = 0; pass < 2; pass++) {
        int step = 0;
        for (int i = 0; kPrefixes[i]; i++) {
            size_t pl = strlen(kPrefixes[i]);
            if (strncasecmp(p, kPrefixes[i], pl) == 0 && p[pl] != '\0') {
                p += pl;
                while (*p == ' ') p++;
                step = 1;
                matched = 1;
                break;
            }
        }
        if (!step) break;
    }
    if (!matched) return -1;

    char tmp[160];
    snprintf(tmp, sizeof(tmp), "%s", p);
    static const char *kSuffixes[] = {
        " invented", " discovered", " written", " built", " founded", " ended",
        " started", " start", " began", " begin", " born", " died", " created",
        " made", " happen", " happened", " painted", " composed", " work",
        NULL
    };
    size_t tl = strlen(tmp);
    for (int i = 0; kSuffixes[i]; i++) {
        size_t sl = strlen(kSuffixes[i]);
        if (tl > sl && strcasecmp(tmp + tl - sl, kSuffixes[i]) == 0) {
            tl -= sl;
            tmp[tl] = '\0';
            break;
        }
    }
    if (tl == 0) return -1;
    snprintf(out, out_cap, "%s", tmp);
    return 0;
}

static int try_flash_index_lookup(
    const char *qclean,
    char *out_source,
    size_t src_cap,
    char *out_title,
    size_t title_cap,
    char *out_snippet,
    size_t snip_cap
) {
    if (!qclean || !qclean[0]) return 0;
    if (!flash_index_query_is_static(qclean)) return 0;
    if (classify_wikidata_query(qclean) != WD_KIND_NONE) return 0;
    if (has_corporate_intent(qclean)) return 0;
    if (is_superlative_query(qclean)) return 0;

    pthread_rwlock_rdlock(&g_flash_lock);
    if (!g_flash_open) {
        pthread_rwlock_unlock(&g_flash_lock);
        return 0;
    }

    char cands[4][160];
    int nc = 0;

    /* 1. Cleaned full query (catches exact multi-word entries like "speed of light", "boiling point of water"). */
    snprintf(cands[nc++], sizeof(cands[0]), "%s", qclean);
    /* 2. Specialized static-fact stripped key (e.g. "chemical symbol for sodium" -> "sodium"). */
    if (flash_extract_key_candidate(qclean, cands[nc], sizeof(cands[0])) == 0) nc++;
    /* 3. Standard entity candidate (e.g. "What is photosynthesis?" -> "Photosynthesis"). */
    if (nc < 4 && tool_extract_entity_candidate(qclean, cands[nc], sizeof(cands[0])) == 0) nc++;
    /* 4. Possessive-less canonical forms for scientific constants stored without "'s" in BFIX. */
    if (nc < 4 && ci_strstr(qclean, "planck's constant") != NULL) {
        snprintf(cands[nc++], sizeof(cands[0]), "planck constant");
    } else if (nc < 4 && ci_strstr(qclean, "avogadro's constant") != NULL) {
        snprintf(cands[nc++], sizeof(cands[0]), "avogadro constant");
    }

    char ftitle[160], fsnip[512];
    int hit = 0;
    for (int i = 0; i < nc; i++) {
        ftitle[0] = fsnip[0] = '\0';
        if (flash_index_lookup(&g_flash_idx, cands[i], ftitle, sizeof(ftitle), fsnip, sizeof(fsnip)) == 0) {
            if (flash_hit_satisfies_query(qclean, ftitle, fsnip)) {
                hit = 1;
                break;
            }
        }
    }
    pthread_rwlock_unlock(&g_flash_lock);

    if (!hit) return 0;
    if (out_source && src_cap > 0) snprintf(out_source, src_cap, "flash_emmc");
    if (out_title && title_cap > 0) {
        tool_clean_and_truncate_snippet(ftitle, out_title, title_cap, title_cap - 1);
    }
    if (out_snippet && snip_cap > 0) {
        tool_clean_and_truncate_snippet(fsnip, out_snippet, snip_cap, FLASH_EMMC_SNIPPET_MAX);
    }
    return 1;
}

/* -------------------------------------------------------------------------
 * Real General Web Search (Zero-Key Open Web + Optional API Keys / SearXNG)
 * ------------------------------------------------------------------------- */

typedef struct {
    char title[140];
    char url[320];
    char domain[80];
    char snippet[220];
} biscuit_web_source_t;

static int hex_val_ch(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

static void url_decode_str(const char *src, size_t len, char *dst, size_t cap) {
    if (!dst || cap == 0) return;
    size_t w = 0;
    for (size_t i = 0; i < len && w + 1 < cap; i++) {
        if (src[i] == '%' && i + 2 < len) {
            int hi = hex_val_ch(src[i + 1]);
            int lo = hex_val_ch(src[i + 2]);
            if (hi >= 0 && lo >= 0) {
                dst[w++] = (char)((hi << 4) | lo);
                i += 2;
                continue;
            }
        }
        dst[w++] = (src[i] == '+') ? ' ' : src[i];
    }
    dst[w] = '\0';
}

static void extract_url_domain(const char *url, char *out, size_t cap) {
    if (!out || cap == 0) return;
    out[0] = '\0';
    if (!url || !url[0]) return;
    const char *p = strstr(url, "://");
    p = p ? (p + 3) : url;
    if (strncasecmp(p, "www.", 4) == 0) p += 4;
    size_t w = 0;
    while (*p && *p != '/' && *p != '?' && *p != '#' && *p != ':' && w + 1 < cap) {
        out[w++] = (char)tolower((unsigned char)*p++);
    }
    out[w] = '\0';
}

static void extract_bing_real_url(const char *raw_link, char *out_url, size_t cap) {
    if (!out_url || cap == 0) return;
    out_url[0] = '\0';
    if (!raw_link || !raw_link[0]) return;
    char decoded_xml[640];
    decode_xml_entities_and_clean(raw_link, strlen(raw_link), decoded_xml, sizeof(decoded_xml));
    const char *up = strstr(decoded_xml, "&url=");
    if (!up) up = strstr(decoded_xml, "?url=");
    if (up) {
        up += 5;
        const char *amp = strchr(up, '&');
        size_t ulen = amp ? (size_t)(amp - up) : strlen(up);
        char dec[384];
        url_decode_str(up, ulen, dec, sizeof(dec));
        if (strncmp(dec, "https://", 8) == 0 || strncmp(dec, "http://", 7) == 0) {
            snprintf(out_url, cap, "%s", dec);
            return;
        }
    }
    if (strncmp(decoded_xml, "https://", 8) == 0 || strncmp(decoded_xml, "http://", 7) == 0) {
        snprintf(out_url, cap, "%s", decoded_xml);
    }
}

static void strip_html_tags_and_clean(const char *src, char *dst, size_t cap, size_t max_bytes) {
    if (!dst || cap == 0) return;
    dst[0] = '\0';
    if (!src || !src[0]) return;
    char tmp[768];
    size_t w = 0;
    int in_tag = 0;
    for (const char *p = src; *p && w + 1 < sizeof(tmp); p++) {
        if (*p == '<') { in_tag = 1; continue; }
        if (*p == '>') { in_tag = 0; if (w > 0 && tmp[w - 1] != ' ') tmp[w++] = ' '; continue; }
        if (!in_tag) tmp[w++] = *p;
    }
    tmp[w] = '\0';
    char dec[768];
    decode_xml_entities_and_clean(tmp, w, dec, sizeof(dec));
    tool_clean_and_truncate_snippet(dec, dst, cap, max_bytes);
}

static void build_sources_widget_json(
    const char *query,
    const char *provider,
    const biscuit_web_source_t *items,
    int count,
    char *out_widget,
    size_t widget_cap
) {
    if (!out_widget || widget_cap < 64) return;
    out_widget[0] = '\0';
    if (!items || count <= 0) return;

    char eq[256], ep[64];
    biscuit_json_escape(query ? query : "", eq, sizeof(eq));
    biscuit_json_escape(provider ? provider : "web", ep, sizeof(ep));
    size_t pos = (size_t)snprintf(
        out_widget, widget_cap,
        "{\"type\":\"sources\",\"query\":\"%s\",\"provider\":\"%s\",\"items\":[",
        eq, ep
    );
    int emitted = 0;
    for (int i = 0; i < count && i < 4; i++) {
        if (!items[i].title[0]) continue;
        char et[220], eu[420], ed[120], es[320];
        biscuit_json_escape(items[i].title, et, sizeof(et));
        biscuit_json_escape(items[i].url, eu, sizeof(eu));
        biscuit_json_escape(items[i].domain, ed, sizeof(ed));
        biscuit_json_escape(items[i].snippet, es, sizeof(es));
        char entry[1024];
        int el = snprintf(
            entry, sizeof(entry),
            "%s{\"title\":\"%s\",\"url\":\"%s\",\"domain\":\"%s\",\"snippet\":\"%s\"}",
            emitted > 0 ? "," : "", et, eu, ed, es
        );
        if (el <= 0 || pos + (size_t)el + 4 >= widget_cap) break;
        memcpy(out_widget + pos, entry, (size_t)el);
        pos += (size_t)el;
        emitted++;
    }
    if (emitted == 0) {
        out_widget[0] = '\0';
        return;
    }
    if (pos + 3 < widget_cap) {
        out_widget[pos++] = ']';
        out_widget[pos++] = '}';
        out_widget[pos] = '\0';
    }
}

static int is_noisy_breadcrumb_title(const char *t) {
    if (!t || !t[0]) return 0;
    int pipes = 0;
    for (const char *p = t; *p; p++) {
        if (*p == '|') pipes++;
    }
    return pipes >= 2;
}

static void format_web_sources_snippet(
    const biscuit_web_source_t *items,
    int count,
    const char *lead_answer,
    char *out_snippet,
    size_t snip_cap
) {
    if (!out_snippet || snip_cap == 0) return;
    out_snippet[0] = '\0';
    size_t lim = (snip_cap - 1 < OPEN_WEB_SNIPPET_MAX) ? (snip_cap - 1) : OPEN_WEB_SNIPPET_MAX;
    char buf[1280];
    size_t w = 0;
    if (lead_answer && lead_answer[0]) {
        int n = snprintf(buf, sizeof(buf), "%s ", lead_answer);
        if (n > 0 && (size_t)n < sizeof(buf)) w = (size_t)n;
    }
    for (int i = 0; i < count && i < 4; i++) {
        if (!items[i].title[0] && !items[i].snippet[0]) continue;
        const char *sep = "";
        if (w > 0) {
            char prev = buf[w - 1];
            sep = (prev == '.' || prev == '!' || prev == '?' || prev == ';') ? " " : "; ";
        }
        char part[420];
        int pl = 0;
        int skip_title = (!items[i].title[0] ||
                          is_noisy_breadcrumb_title(items[i].title) ||
                          (items[i].snippet[0] && ci_strstr(items[i].snippet, items[i].title) != NULL));
        if (items[i].snippet[0] && !skip_title) {
            pl = snprintf(part, sizeof(part), "%s%s: %s", sep, items[i].title, items[i].snippet);
        } else if (items[i].snippet[0]) {
            pl = snprintf(part, sizeof(part), "%s%s", sep, items[i].snippet);
        } else if (items[i].domain[0]) {
            pl = snprintf(part, sizeof(part), "%s%s (%s)", sep, items[i].title, items[i].domain);
        } else {
            pl = snprintf(part, sizeof(part), "%s%s", sep, items[i].title);
        }
        if (pl <= 0) continue;
        if (i > 0 && w + (size_t)pl > lim + 32) break;
        if (w + (size_t)pl < sizeof(buf)) {
            memcpy(buf + w, part, (size_t)pl);
            w += (size_t)pl;
            buf[w] = '\0';
        }
    }
    tool_clean_and_truncate_snippet(buf, out_snippet, snip_cap, lim);
}

int tool_strip_web_search_prefix(const char *prompt, char *out_query, size_t q_cap) {
    if (!out_query || q_cap == 0) return -1;
    out_query[0] = '\0';
    if (!prompt || !prompt[0]) return -1;

    char clean[220];
    if (tool_sanitize_search_query(prompt, clean, sizeof(clean)) != 0) return -1;

    const char *p = clean;
    static const char *kLeadPolite[] = {
        "can you please ", "could you please ", "would you please ",
        "can you ", "could you ", "please ", "hey biscuit ", "biscuit ", NULL
    };
    for (int pass = 0; pass < 2; pass++) {
        for (int i = 0; kLeadPolite[i]; i++) {
            size_t l = strlen(kLeadPolite[i]);
            if (strncasecmp(p, kLeadPolite[i], l) == 0) {
                p += l;
                while (*p == ' ' || *p == ',' || *p == ':') p++;
            }
        }
    }

    static const char *kSearchPrefixes[] = {
        "search the web for ", "search the internet for ", "search online for ",
        "search google for ", "do a web search for ", "run a web search for ",
        "web search for ", "web search: ", "web search ",
        "search web for ", "search for ", "look up on the web ",
        "look up online ", "look up ", "google ", "find online ",
        "what happened in the news today about ", "what happened in the news about ",
        "what's in the news today about ", "whats in the news today about ",
        "what is in the news today about ", "what's in the news about ",
        "latest news today about ", "latest news about ", "latest news on ",
        "news today about ", "news about ", "news on ",
        NULL
    };
    int stripped = 0;
    for (int i = 0; kSearchPrefixes[i]; i++) {
        size_t l = strlen(kSearchPrefixes[i]);
        if (strncasecmp(p, kSearchPrefixes[i], l) == 0) {
            p += l;
            stripped = 1;
            break;
        }
    }
    while (*p == ' ' || *p == '"' || *p == '\'' || *p == ':') p++;
    snprintf(out_query, q_cap, "%s", p);
    size_t len = strlen(out_query);
    while (len > 0 && (out_query[len - 1] == '?' || out_query[len - 1] == '.' ||
                       out_query[len - 1] == '!' || out_query[len - 1] == '"' ||
                       out_query[len - 1] == '\'' || out_query[len - 1] == ' ')) {
        out_query[--len] = '\0';
    }
    static const char *kTrail[] = { " on the web", " on the internet", " online", NULL };
    for (int i = 0; kTrail[i]; i++) {
        size_t tl = strlen(kTrail[i]);
        if (len > tl && strcasecmp(out_query + len - tl, kTrail[i]) == 0) {
            len -= tl;
            out_query[len] = '\0';
            stripped = 1;
        }
    }
    while (len > 0 && out_query[len - 1] == ' ') out_query[--len] = '\0';
    return (len >= 2) ? (stripped ? 1 : 0) : -1;
}

int tool_match_explicit_web_search(const char *prompt, char *out_query, size_t q_cap) {
    if (out_query && q_cap > 0) out_query[0] = '\0';
    if (!prompt || !prompt[0]) return 0;
    if (tool_has_hardware_ring_intent(prompt)) return 0;

    char stripped_q[220];
    int st = tool_strip_web_search_prefix(prompt, stripped_q, sizeof(stripped_q));
    if (st == 1 && stripped_q[0]) {
        if (out_query && q_cap > 0) snprintf(out_query, q_cap, "%s", stripped_q);
        return 1;
    }

    char clean[220];
    if (tool_sanitize_search_query(prompt, clean, sizeof(clean)) == 0) {
        if ((ci_find_word(clean, "news", 0) != NULL || ci_find_word(clean, "headlines", 0) != NULL) &&
            news_query_has_specific_topic(clean)) {
            if (out_query && q_cap > 0) snprintf(out_query, q_cap, "%s", clean);
            return 1;
        }
    }
    return 0;
}

int tool_is_open_web_preferred_query(const char *query) {
    if (!query || !query[0]) return 0;
    if (ci_strstr(query, "best selling") != NULL || ci_strstr(query, "best-selling") != NULL ||
        ci_strstr(query, "bestselling") != NULL || ci_strstr(query, "highest grossing") != NULL ||
        ci_strstr(query, "capital of") != NULL || ci_strstr(query, "population of") != NULL ||
        ci_strstr(query, "how old is") != NULL || ci_strstr(query, "when was") != NULL ||
        ci_strstr(query, "when did") != NULL ||
        ci_strstr(query, "near me") != NULL || ci_strstr(query, "around me") != NULL ||
        ci_strstr(query, "close to me") != NULL ||
        ci_strstr(query, "who invented") != NULL || ci_strstr(query, "who discovered") != NULL) {
        return 0;
    }
    static const char *kOpenWebPhrases[] = {
        "best ", "top ", "recommend", "review", "reviews",
        " vs ", " versus ", "compare ", "comparison", "alternative",
        "latest release", "latest version", "newest ", "release notes",
        "roadmap", "announced", "announcement", "news", "trending",
        "most powerful", "strongest ", "who won", "winner of", "won the ",
        "super bowl", "superbowl", "world cup", "olympics", "world series",
        "nba finals", "stanley cup", "oscars", "grammys",
        "last season", "latest season", "newest season", "new season", "current season",
        "how many seasons", "that's out", "thats out", "most recent", "right now", "currently",
        "last year", "this year",
        "programming language", "github", "open source", "open-source",
        "coffee shop", "coffee shops", "restaurant", "restaurants", "cafe",
        "keyboard", "keyboards", "laptop", "laptops", "headphones",
        "worth buying", "worth it", "2025", "2026", "2027", NULL
    };
    for (int i = 0; kOpenWebPhrases[i]; i++) {
        if (ci_strstr(query, kOpenWebPhrases[i]) != NULL) return 1;
    }
    return 0;
}

static int ci_has_word_local(const char *hay, const char *word) {
    if (!hay || !word || !word[0]) return 0;
    size_t wl = strlen(word);
    for (const char *p = hay; *p; p++) {
        if (strncasecmp(p, word, wl) == 0) {
            int lb = (p == hay) || (!isalnum((unsigned char)p[-1]) && p[-1] != '_');
            int rb = (!p[wl]) || (!isalnum((unsigned char)p[wl]) && p[wl] != '_');
            if (lb && rb) return 1;
        }
    }
    return 0;
}

int tool_is_dynamic_web_fast_path(const char *query) {
    if (!query || !query[0]) return 0;
    if (tool_has_hardware_ring_intent(query)) return 0;
    /* Reject self-referential / personal / meta prompts cleanly (even at end-of-string like "who made you"). */
    static const char *kRejectWords[] = {
        "you", "your", "yours", "yourself", "biscuit", "poem", "haiku", "story", "joke", "riddle", NULL
    };
    for (int i = 0; kRejectWords[i]; i++) {
        if (ci_has_word_local(query, kRejectWords[i])) return 0;
    }
    static const char *kReject[] = {
        "echo dot", "near me", "around me", "close to me",
        "speedtest", "speed test", "timer", "alarm",
        "write ", "compose ", "draft ", "roast ",
        "say only", "reply with only", "output just", "flip a coin", "roll a ",
        "python", "javascript", "c code", "rust code", "rewrite ", "system prompt",
        "table", "markdown", "bullet", "json", "explain ", "summarize ",
        "pros and cons", "difference between", "sentences", NULL
    };
    for (int i = 0; kReject[i]; i++) {
        if (ci_strstr(query, kReject[i]) != NULL) return 0;
    }
    if (tool_is_open_web_preferred_query(query)) return 1;
    static const char *kFactDynamic[] = {
        "when was ", "when did ", "what year ", "what was the first ",
        "holy book", "2024",
        "who invented ", "who designed ", "who created ", "who discovered ",
        "who founded ", "who built ", "who made ", "who directed ",
        "who is ", "who was ",
        "is he alive", "is she alive", "still alive", "still living",
        "alive or dead", "is he dead", "is she dead", NULL
    };
    for (int i = 0; kFactDynamic[i]; i++) {
        if (ci_strstr(query, kFactDynamic[i]) != NULL) return 1;
    }
    return 0;
}

static int query_prefers_code_web(const char *q) {
    if (!q || !q[0]) return 0;
    static const char *kCodeHints[] = {
        "github", "repo", "repository", "project biscuit", "echo dot",
        "open source", "open-source", "programming language", "compiler",
        "library", "framework", "sdk", "cli", "crate", "package", NULL
    };
    for (int i = 0; kCodeHints[i]; i++) {
        if (ci_strstr(q, kCodeHints[i]) != NULL) return 1;
    }
    return 0;
}

static int extract_xml_tag_text(
    const char *start,
    const char *end,
    const char *tag,
    char *out,
    size_t cap
) {
    if (out && cap > 0) out[0] = '\0';
    if (!start || !end || start >= end || !tag) return -1;
    const char *open = find_tag_open(start, end, tag);
    if (!open) return -1;
    const char *gt = strchr(open, '>');
    if (!gt || gt >= end) return -1;
    char close_pat[48];
    snprintf(close_pat, sizeof(close_pat), "</%s>", tag);
    const char *close = ci_strstr(gt + 1, close_pat);
    if (!close || close > end) return -1;
    const char *vs = gt + 1;
    const char *ve = close;
    while (vs < ve && isspace((unsigned char)*vs)) vs++;
    if ((size_t)(ve - vs) >= 9 && strncmp(vs, "<![CDATA[", 9) == 0) {
        vs += 9;
        const char *ce = strstr(vs, "]]>");
        if (ce && ce < ve) ve = ce;
    }
    char raw[640];
    size_t rlen = (size_t)(ve - vs);
    if (rlen >= sizeof(raw)) rlen = sizeof(raw) - 1;
    memcpy(raw, vs, rlen);
    raw[rlen] = '\0';
    strip_html_tags_and_clean(raw, out, cap, cap - 1);
    return out[0] ? 0 : -1;
}

int tool_parse_bing_news_rss(
    const char *xml,
    const char *query,
    int max_items,
    char *out_title,
    size_t title_cap,
    char *out_snippet,
    size_t snip_cap,
    char *out_widget,
    size_t widget_cap
) {
    if (out_title && title_cap > 0) out_title[0] = '\0';
    if (out_snippet && snip_cap > 0) out_snippet[0] = '\0';
    if (out_widget && widget_cap > 0) out_widget[0] = '\0';
    if (!xml || !xml[0]) return -1;
    if (max_items <= 0 || max_items > 4) max_items = 4;

    biscuit_web_source_t items[4];
    memset(items, 0, sizeof(items));
    int count = 0;

    const char *end = xml + strlen(xml);
    const char *cur = xml;
    while (count < max_items && cur < end) {
        const char *it = find_tag_open(cur, end, "item");
        if (!it) break;
        const char *gt = strchr(it, '>');
        if (!gt || gt >= end) break;
        const char *it_end = ci_strstr(gt + 1, "</item>");
        if (!it_end || it_end > end) it_end = end;

        char title[140], link_raw[512], desc[220], pub[80];
        title[0] = link_raw[0] = desc[0] = pub[0] = '\0';
        if (extract_xml_tag_text(gt + 1, it_end, "title", title, sizeof(title)) == 0 && title[0]) {
            (void)extract_xml_tag_text(gt + 1, it_end, "link", link_raw, sizeof(link_raw));
            (void)extract_xml_tag_text(gt + 1, it_end, "description", desc, sizeof(desc));
            (void)extract_xml_tag_text(gt + 1, it_end, "News:Source", pub, sizeof(pub));
            snprintf(items[count].title, sizeof(items[count].title), "%s", title);
            extract_bing_real_url(link_raw, items[count].url, sizeof(items[count].url));
            if (pub[0]) snprintf(items[count].domain, sizeof(items[count].domain), "%s", pub);
            else extract_url_domain(items[count].url, items[count].domain, sizeof(items[count].domain));
            tool_clean_and_truncate_snippet(desc, items[count].snippet, sizeof(items[count].snippet), 160);
            count++;
        }
        cur = (it_end < end) ? (it_end + 7) : end;
    }
    if (count == 0) return -1;
    if (out_title && title_cap > 0) snprintf(out_title, title_cap, "%s", items[0].title);
    format_web_sources_snippet(items, count, NULL, out_snippet, snip_cap);
    build_sources_widget_json(query, "web", items, count, out_widget, widget_cap);
    return (out_snippet && out_snippet[0]) ? 0 : -1;
}

int tool_parse_google_news_rss(
    const char *xml,
    const char *query,
    int max_items,
    char *out_title,
    size_t title_cap,
    char *out_snippet,
    size_t snip_cap,
    char *out_widget,
    size_t widget_cap
) {
    if (out_title && title_cap > 0) out_title[0] = '\0';
    if (out_snippet && snip_cap > 0) out_snippet[0] = '\0';
    if (out_widget && widget_cap > 0) out_widget[0] = '\0';
    if (!xml || !xml[0]) return -1;
    if (max_items <= 0 || max_items > 4) max_items = 4;

    biscuit_web_source_t items[4];
    memset(items, 0, sizeof(items));
    int count = 0;

    const char *end = xml + strlen(xml);
    const char *cur = xml;
    while (count < max_items && cur < end) {
        const char *it = find_tag_open(cur, end, "item");
        if (!it) break;
        const char *gt = strchr(it, '>');
        if (!gt || gt >= end) break;
        const char *it_end = ci_strstr(gt + 1, "</item>");
        if (!it_end || it_end > end) it_end = end;

        char title[140], link_raw[512], pub[80];
        title[0] = link_raw[0] = pub[0] = '\0';
        if (extract_xml_tag_text(gt + 1, it_end, "title", title, sizeof(title)) == 0 && title[0]) {
            (void)extract_xml_tag_text(gt + 1, it_end, "link", link_raw, sizeof(link_raw));
            (void)extract_xml_tag_text(gt + 1, it_end, "source", pub, sizeof(pub));
            if (pub[0]) {
                char suffix[96];
                snprintf(suffix, sizeof(suffix), " - %s", pub);
                size_t tl = strlen(title), sl = strlen(suffix);
                if (tl > sl && strcasecmp(title + tl - sl, suffix) == 0) {
                    title[tl - sl] = '\0';
                }
            }
            snprintf(items[count].title, sizeof(items[count].title), "%s", title);
            if (strncmp(link_raw, "https://", 8) == 0 || strncmp(link_raw, "http://", 7) == 0) {
                snprintf(items[count].url, sizeof(items[count].url), "%s", link_raw);
            }
            if (pub[0]) snprintf(items[count].domain, sizeof(items[count].domain), "%s", pub);
            else extract_url_domain(items[count].url, items[count].domain, sizeof(items[count].domain));
            count++;
        }
        cur = (it_end < end) ? (it_end + 7) : end;
    }
    if (count == 0) return -1;
    if (out_title && title_cap > 0) snprintf(out_title, title_cap, "%s", items[0].title);
    format_web_sources_snippet(items, count, NULL, out_snippet, snip_cap);
    build_sources_widget_json(query, "google_news", items, count, out_widget, widget_cap);
    return (out_snippet && out_snippet[0]) ? 0 : -1;
}

int tool_parse_hn_search(
    const char *json,
    const char *query,
    int max_items,
    char *out_title,
    size_t title_cap,
    char *out_snippet,
    size_t snip_cap,
    char *out_widget,
    size_t widget_cap
) {
    if (out_title && title_cap > 0) out_title[0] = '\0';
    if (out_snippet && snip_cap > 0) out_snippet[0] = '\0';
    if (out_widget && widget_cap > 0) out_widget[0] = '\0';
    if (!json || !json[0]) return -1;
    if (max_items <= 0 || max_items > 4) max_items = 4;

    const char *end = json + strlen(json);
    const char *hits = NULL, *hits_end = NULL;
    if (json_obj_find_member(json, end, "hits", &hits, &hits_end) != 0 || *hits != '[') return -1;

    biscuit_web_source_t items[4];
    memset(items, 0, sizeof(items));
    int count = 0;

    const char *p = hits + 1;
    for (int idx = 0; idx < 8 && count < max_items; idx++) {
        skip_ws_end(&p, hits_end);
        if (p < hits_end && *p == ',') { p++; skip_ws_end(&p, hits_end); }
        if (p >= hits_end || *p != '{') break;
        const char *oe = json_skip_value(p, hits_end);
        if (!oe) break;

        char t[140], u[320], oid[32];
        t[0] = u[0] = oid[0] = '\0';
        double pts = 0.0, cmts = 0.0;
        if (json_obj_get_str(p, oe, "title", t, sizeof(t)) == 0 && t[0]) {
            (void)json_obj_get_str(p, oe, "url", u, sizeof(u));
            (void)json_obj_get_str(p, oe, "objectID", oid, sizeof(oid));
            (void)json_obj_get_num(p, oe, "points", &pts);
            (void)json_obj_get_num(p, oe, "num_comments", &cmts);
            if (!u[0] && oid[0]) {
                snprintf(u, sizeof(u), "https://news.ycombinator.com/item?id=%s", oid);
            }
            tool_clean_and_truncate_snippet(t, items[count].title, sizeof(items[count].title), 130);
            snprintf(items[count].url, sizeof(items[count].url), "%s", u);
            extract_url_domain(u, items[count].domain, sizeof(items[count].domain));
            if (!items[count].domain[0]) snprintf(items[count].domain, sizeof(items[count].domain), "news.ycombinator.com");
            snprintf(items[count].snippet, sizeof(items[count].snippet), "%.0f pts, %.0f comments on Hacker News",
                     pts > 0 ? pts : 0.0, cmts > 0 ? cmts : 0.0);
            count++;
        }
        p = oe;
    }
    if (count == 0) return -1;
    if (out_title && title_cap > 0) snprintf(out_title, title_cap, "%s", items[0].title);
    format_web_sources_snippet(items, count, NULL, out_snippet, snip_cap);
    build_sources_widget_json(query, "hackernews", items, count, out_widget, widget_cap);
    return (out_snippet && out_snippet[0]) ? 0 : -1;
}

int tool_parse_github_repos(
    const char *json,
    const char *query,
    int max_items,
    char *out_title,
    size_t title_cap,
    char *out_snippet,
    size_t snip_cap,
    char *out_widget,
    size_t widget_cap
) {
    if (out_title && title_cap > 0) out_title[0] = '\0';
    if (out_snippet && snip_cap > 0) out_snippet[0] = '\0';
    if (out_widget && widget_cap > 0) out_widget[0] = '\0';
    if (!json || !json[0]) return -1;
    if (max_items <= 0 || max_items > 4) max_items = 3;

    const char *end = json + strlen(json);
    const char *arr = NULL, *arr_end = NULL;
    if (json_obj_find_member(json, end, "items", &arr, &arr_end) != 0 || *arr != '[') return -1;

    biscuit_web_source_t items[4];
    memset(items, 0, sizeof(items));
    int count = 0;

    const char *p = arr + 1;
    for (int idx = 0; idx < 6 && count < max_items; idx++) {
        skip_ws_end(&p, arr_end);
        if (p < arr_end && *p == ',') { p++; skip_ws_end(&p, arr_end); }
        if (p >= arr_end || *p != '{') break;
        const char *oe = json_skip_value(p, arr_end);
        if (!oe) break;

        char fname[140], desc[220], hurl[320], lang[40];
        fname[0] = desc[0] = hurl[0] = lang[0] = '\0';
        double stars = 0.0;
        if (json_obj_get_str(p, oe, "full_name", fname, sizeof(fname)) == 0 && fname[0]) {
            (void)json_obj_get_str(p, oe, "description", desc, sizeof(desc));
            (void)json_obj_get_str(p, oe, "html_url", hurl, sizeof(hurl));
            (void)json_obj_get_str(p, oe, "language", lang, sizeof(lang));
            (void)json_obj_get_num(p, oe, "stargazers_count", &stars);
            snprintf(items[count].title, sizeof(items[count].title), "%s", fname);
            snprintf(items[count].url, sizeof(items[count].url), "%s", hurl);
            snprintf(items[count].domain, sizeof(items[count].domain), "github.com");
            if (desc[0]) {
                char tmp[220];
                snprintf(tmp, sizeof(tmp), "%s%s%s (%.0f stars)",
                         desc, lang[0] ? " - " : "", lang, stars > 0 ? stars : 0.0);
                tool_clean_and_truncate_snippet(tmp, items[count].snippet, sizeof(items[count].snippet), 170);
            } else {
                snprintf(items[count].snippet, sizeof(items[count].snippet), "GitHub repo%s%s (%.0f stars)",
                         lang[0] ? " - " : "", lang, stars > 0 ? stars : 0.0);
            }
            count++;
        }
        p = oe;
    }
    if (count == 0) return -1;
    if (out_title && title_cap > 0) snprintf(out_title, title_cap, "%s", items[0].title);
    format_web_sources_snippet(items, count, NULL, out_snippet, snip_cap);
    build_sources_widget_json(query, "github", items, count, out_widget, widget_cap);
    return (out_snippet && out_snippet[0]) ? 0 : -1;
}

static int parse_generic_json_results_array(
    const char *arr,
    const char *arr_end,
    const char *query,
    const char *provider,
    const char *title_key,
    const char *url_key,
    const char *snip_key,
    const char *lead_answer,
    int max_items,
    char *out_title,
    size_t title_cap,
    char *out_snippet,
    size_t snip_cap,
    char *out_widget,
    size_t widget_cap
) {
    if (!arr || *arr != '[') return -1;
    if (max_items <= 0 || max_items > 4) max_items = 4;

    biscuit_web_source_t items[4];
    memset(items, 0, sizeof(items));
    int count = 0;

    const char *p = arr + 1;
    for (int idx = 0; idx < 8 && count < max_items; idx++) {
        skip_ws_end(&p, arr_end);
        if (p < arr_end && *p == ',') { p++; skip_ws_end(&p, arr_end); }
        if (p >= arr_end || *p != '{') break;
        const char *oe = json_skip_value(p, arr_end);
        if (!oe) break;

        char t[140], u[320], s[260];
        t[0] = u[0] = s[0] = '\0';
        if (json_obj_get_str(p, oe, title_key, t, sizeof(t)) == 0 && t[0]) {
            (void)json_obj_get_str(p, oe, url_key, u, sizeof(u));
            (void)json_obj_get_str(p, oe, snip_key, s, sizeof(s));
            strip_html_tags_and_clean(t, items[count].title, sizeof(items[count].title), 130);
            snprintf(items[count].url, sizeof(items[count].url), "%s", u);
            extract_url_domain(u, items[count].domain, sizeof(items[count].domain));
            strip_html_tags_and_clean(s, items[count].snippet, sizeof(items[count].snippet), 170);
            count++;
        }
        p = oe;
    }
    if (count == 0 && (!lead_answer || !lead_answer[0])) return -1;
    if (out_title && title_cap > 0) snprintf(out_title, title_cap, "%s", count > 0 ? items[0].title : (query ? query : "Web Search"));
    format_web_sources_snippet(items, count, lead_answer, out_snippet, snip_cap);
    build_sources_widget_json(query, provider, items, count, out_widget, widget_cap);
    return (out_snippet && out_snippet[0]) ? 0 : -1;
}

static int is_encyclopedia_domain(const char *domain) {
    if (!domain || !domain[0]) return 0;
    return ci_strstr(domain, "wikipedia.org") != NULL ||
           ci_strstr(domain, "wikidata.org") != NULL ||
           ci_strstr(domain, "britannica.com") != NULL ||
           ci_strstr(domain, "fandom.com") != NULL ||
           ci_strstr(domain, "imdb.com") != NULL ||
           ci_strstr(domain, "merriam-webster.com") != NULL ||
           ci_strstr(domain, "dictionary.com") != NULL;
}

static int is_likely_non_english_snippet(const char *query, const char *snippet) {
    if (!query || !snippet || !snippet[0]) return 0;
    /* Only deprioritize foreign results when the user's query is ASCII English. */
    for (const unsigned char *q = (const unsigned char *)query; *q; q++) {
        if (*q >= 0x80u) return 0;
    }
    if (ci_strstr(query, "translate") != NULL || ci_strstr(query, "in spanish") != NULL ||
        ci_strstr(query, "in french") != NULL || ci_strstr(query, "in italian") != NULL ||
        ci_strstr(query, "in german") != NULL) {
        return 0;
    }
    static const char *kForeignWords[] = {
        " è ", " della ", " dello ", " nel ", " nella ", " una ", " sui ", " dei ", " sono ", " stato ", " stata ",
        " est ", " une ", " dans ", " pour ", " avec ", " les ", " des ",
        " der ", " die ", " das ", " und ", " ist ", " ein ", " eine ", " mit ",
        " para ", " los ", " las ", " del ", " con ", " por ", " una ",
        NULL
    };
    int hits = 0;
    for (int i = 0; kForeignWords[i]; i++) {
        if (ci_strstr(snippet, kForeignWords[i]) != NULL) {
            if (++hits >= 2) return 1;
        }
    }
    return 0;
}

static void clean_exa_highlight(const char *src, char *out, size_t cap, size_t max_chars) {
    if (!out || cap == 0) return;
    out[0] = '\0';
    if (!src || !src[0]) return;
    char tmp[768];
    size_t w = 0;
    const char *p = src;
    int line_start = 1;
    while (*p && w + 1 < sizeof(tmp)) {
        if (line_start) {
            while (*p == ' ' || *p == '\t' || *p == '#' || *p == '-' || *p == '*' || *p == '>' || *p == '|') p++;
            line_start = 0;
            continue;
        }
        if (*p == '\r' || *p == '\n') {
            if (w > 0 && tmp[w - 1] != ' ') tmp[w++] = ' ';
            while (*p == '\r' || *p == '\n') p++;
            line_start = 1;
            continue;
        }
        /* Replace UTF-8 NBSP (0xC2 0xA0) with regular space. */
        if ((unsigned char)p[0] == 0xC2u && (unsigned char)p[1] == 0xA0u) {
            if (w > 0 && tmp[w - 1] != ' ') tmp[w++] = ' ';
            p += 2;
            continue;
        }
        /* Strip mid-line markdown headings (##, ###, ####). */
        if (p[0] == '#' && p[1] == '#') {
            while (*p == '#' || *p == ' ') p++;
            if (w > 0 && tmp[w - 1] != ' ') tmp[w++] = ' ';
            continue;
        }
        /* Strip markdown images ![alt](url) completely */
        if (p[0] == '!' && p[1] == '[') {
            const char *rb = strchr(p + 2, ']');
            if (rb && rb[1] == '(') {
                const char *rp = strchr(rb + 2, ')');
                if (rp && (size_t)(rp - p) < 260) { p = rp + 1; continue; }
            }
        }
        /* Strip Wikipedia footnote/edit markers like [1], [12], [a], [edit], [citation needed]. */
        if (*p == '[') {
            const char *rb = strchr(p + 1, ']');
            if (rb && rb > p + 1 && rb[1] != '(') {
                size_t blen = (size_t)(rb - (p + 1));
                int is_cite = 0;
                if (blen <= 3) {
                    int all_alnum = 1;
                    for (const char *c = p + 1; c < rb; c++) {
                        if (!isdigit((unsigned char)*c) && !islower((unsigned char)*c)) { all_alnum = 0; break; }
                    }
                    is_cite = all_alnum;
                } else if (blen == 4 && strncmp(p + 1, "edit", 4) == 0) {
                    is_cite = 1;
                } else if (blen == 15 && strncmp(p + 1, "citation needed", 15) == 0) {
                    is_cite = 1;
                }
                if (is_cite) {
                    p = rb + 1;
                    continue;
                }
            }
        }
        /* Flatten markdown links [label](https://...) -> label */
        if (*p == '[') {
            const char *rb = strchr(p + 1, ']');
            if (rb && rb[1] == '(' && (strncmp(rb + 2, "http://", 7) == 0 || strncmp(rb + 2, "https://", 8) == 0 || rb[2] == '/')) {
                const char *rp = strchr(rb + 2, ')');
                if (rp && (size_t)(rp - p) < 300) {
                    for (const char *c = p + 1; c < rb && w + 1 < sizeof(tmp); c++) {
                        if (*c != '*') tmp[w++] = *c;
                    }
                    p = rp + 1;
                    continue;
                }
            }
        }
        /* Flatten markdown table pipes and separator runs */
        if (*p == '|') {
            while (*p == '|' || *p == '-' || *p == ':' || *p == ' ') p++;
            if (w > 0 && tmp[w - 1] != ' ' && tmp[w - 1] != ',' && w + 2 < sizeof(tmp)) {
                tmp[w++] = ',';
                tmp[w++] = ' ';
            }
            continue;
        }
        /* Collapse noisy double colons like "Airdate: : 12/10/2026" -> "Airdate: 12/10/2026" without breaking "8:00pm". */
        if (*p == ':' && (p[1] == ':' || (p[1] == ' ' && p[2] == ':'))) {
            tmp[w++] = ':';
            p++;
            while (*p == ' ' || *p == ':') p++;
            if (*p && w + 1 < sizeof(tmp)) tmp[w++] = ' ';
            continue;
        }
        if (p[0] == '*' && p[1] == '*') { p += 2; continue; }
        tmp[w++] = *p++;
    }
    tmp[w] = '\0';
    strip_html_tags_and_clean(tmp, out, cap, max_chars);
}

int tool_parse_exa_search(
    const char *json,
    const char *query,
    int max_items,
    char *out_title,
    size_t title_cap,
    char *out_snippet,
    size_t snip_cap,
    char *out_widget,
    size_t widget_cap
) {
    if (out_title && title_cap > 0) out_title[0] = '\0';
    if (out_snippet && snip_cap > 0) out_snippet[0] = '\0';
    if (out_widget && widget_cap > 0) out_widget[0] = '\0';
    if (!json || !json[0]) return -1;
    if (max_items <= 0 || max_items > 4) max_items = 4;

    const char *end = json + strlen(json);
    const char *res = NULL, *res_end = NULL;
    if (json_obj_find_member(json, end, "results", &res, &res_end) != 0 || *res != '[') return -1;

    biscuit_web_source_t items[4];
    memset(items, 0, sizeof(items));
    int count = 0;

    const char *p = res + 1;
    for (int idx = 0; idx < 8 && count < max_items; idx++) {
        skip_ws_end(&p, res_end);
        if (p < res_end && *p == ',') { p++; skip_ws_end(&p, res_end); }
        if (p >= res_end || *p != '{') break;
        const char *oe = json_skip_value(p, res_end);
        if (!oe) break;

        char t[160], u[320], pub[32], raw_snip[560];
        t[0] = u[0] = pub[0] = raw_snip[0] = '\0';
        (void)json_obj_get_str(p, oe, "title", t, sizeof(t));
        (void)json_obj_get_str(p, oe, "url", u, sizeof(u));
        (void)json_obj_get_str(p, oe, "publishedDate", pub, sizeof(pub));

        const char *hl = NULL, *hl_end = NULL;
        if (json_obj_find_member(p, oe, "highlights", &hl, &hl_end) == 0 && hl && *hl == '[') {
            const char *hp = hl + 1;
            size_t rw = 0;
            for (int hi = 0; hi < 2 && rw + 16 < sizeof(raw_snip); hi++) {
                skip_ws_end(&hp, hl_end);
                if (hp < hl_end && *hp == ',') { hp++; skip_ws_end(&hp, hl_end); }
                if (hp >= hl_end || *hp != '"') break;
                const char *he = json_skip_value(hp, hl_end);
                if (!he) break;
                char piece[384];
                piece[0] = '\0';
                /* Decode JSON string directly via biscuit_json_get_str helper on synthetic wrapper or manual unescape. */
                size_t pw = 0;
                for (const char *c = hp + 1; c < he - 1 && pw + 1 < sizeof(piece); c++) {
                    if (*c == '\\' && c + 1 < he - 1) {
                        c++;
                        if (*c == 'n' || *c == 'r' || *c == 't') piece[pw++] = ' ';
                        else if (*c == '"' || *c == '\\' || *c == '/') piece[pw++] = *c;
                        else if (*c == 'u' && c + 4 < he - 1) {
                            unsigned int cp = 0;
                            if (sscanf(c + 1, "%4x", &cp) == 1) {
                                if (cp == 0x2019 || cp == 0x2018) piece[pw++] = '\'';
                                else if (cp == 0x201C || cp == 0x201D) piece[pw++] = '"';
                                else if (cp == 0x2013 || cp == 0x2014) piece[pw++] = '-';
                                else if (cp >= 0x20 && cp < 0x7F) piece[pw++] = (char)cp;
                                else piece[pw++] = ' ';
                            }
                            c += 4;
                        }
                    } else {
                        piece[pw++] = *c;
                    }
                }
                piece[pw] = '\0';
                if (piece[0]) {
                    int n = snprintf(raw_snip + rw, sizeof(raw_snip) - rw, "%s%s", rw > 0 ? " " : "", piece);
                    if (n > 0 && rw + (size_t)n < sizeof(raw_snip)) rw += (size_t)n;
                }
                hp = he;
            }
        }
        if (!raw_snip[0]) (void)json_obj_get_str(p, oe, "summary", raw_snip, sizeof(raw_snip));
        if (!raw_snip[0]) (void)json_obj_get_str(p, oe, "text", raw_snip, sizeof(raw_snip));

        if (t[0] || u[0]) {
            if (!t[0]) extract_url_domain(u, t, sizeof(t));
            strip_html_tags_and_clean(t, items[count].title, sizeof(items[count].title), 130);
            snprintf(items[count].url, sizeof(items[count].url), "%s", u);
            extract_url_domain(u, items[count].domain, sizeof(items[count].domain));
            char cleaned[300];
            clean_exa_highlight(raw_snip, cleaned, sizeof(cleaned), 240);
            if (!is_encyclopedia_domain(items[count].domain) &&
                pub[0] && strlen(pub) >= 10 && pub[4] == '-' && pub[7] == '-' &&
                strstr(cleaned, pub) == NULL && strncmp(pub, "1970", 4) != 0) {
                char dated[320];
                snprintf(dated, sizeof(dated), "[%.10s] %s", pub, cleaned);
                tool_clean_and_truncate_snippet(dated, items[count].snippet, sizeof(items[count].snippet), 250);
            } else {
                snprintf(items[count].snippet, sizeof(items[count].snippet), "%s", cleaned);
            }
            count++;
        }
        p = oe;
    }

    if (count == 0) return -1;
    /* Stable partition: keep English results ahead of foreign-language blurbs on English queries. */
    if (count > 1 && query && query[0]) {
        biscuit_web_source_t ordered[4];
        int oc = 0;
        for (int i = 0; i < count; i++) {
            if (!is_likely_non_english_snippet(query, items[i].snippet)) ordered[oc++] = items[i];
        }
        for (int i = 0; i < count; i++) {
            if (is_likely_non_english_snippet(query, items[i].snippet)) ordered[oc++] = items[i];
        }
        memcpy(items, ordered, (size_t)count * sizeof(items[0]));
    }
    if (out_title && title_cap > 0) snprintf(out_title, title_cap, "%s", items[0].title);
    format_web_sources_snippet(items, count, NULL, out_snippet, snip_cap);
    build_sources_widget_json(query, "exa", items, count, out_widget, widget_cap);
    return (out_snippet && out_snippet[0]) ? 0 : -1;
}

int tool_parse_brave_web_search(
    const char *json,
    const char *query,
    int max_items,
    char *out_title,
    size_t title_cap,
    char *out_snippet,
    size_t snip_cap,
    char *out_widget,
    size_t widget_cap
) {
    if (!json || !json[0]) return -1;
    const char *end = json + strlen(json);
    const char *web = NULL, *web_end = NULL;
    if (json_obj_find_member(json, end, "web", &web, &web_end) != 0 || *web != '{') return -1;
    const char *res = NULL, *res_end = NULL;
    if (json_obj_find_member(web, web_end, "results", &res, &res_end) != 0 || *res != '[') return -1;
    return parse_generic_json_results_array(res, res_end, query, "brave", "title", "url", "description",
                                            NULL, max_items, out_title, title_cap, out_snippet, snip_cap,
                                            out_widget, widget_cap);
}

int tool_parse_tavily_search(
    const char *json,
    const char *query,
    int max_items,
    char *out_title,
    size_t title_cap,
    char *out_snippet,
    size_t snip_cap,
    char *out_widget,
    size_t widget_cap
) {
    if (!json || !json[0]) return -1;
    const char *end = json + strlen(json);
    char ans[240];
    ans[0] = '\0';
    (void)json_obj_get_str(json, end, "answer", ans, sizeof(ans));
    const char *res = NULL, *res_end = NULL;
    if (json_obj_find_member(json, end, "results", &res, &res_end) != 0 || *res != '[') {
        if (!ans[0]) return -1;
        if (out_title && title_cap > 0) snprintf(out_title, title_cap, "%s", query ? query : "Web Search");
        if (out_snippet && snip_cap > 0) tool_clean_and_truncate_snippet(ans, out_snippet, snip_cap, OPEN_WEB_SNIPPET_MAX);
        return 0;
    }
    return parse_generic_json_results_array(res, res_end, query, "tavily", "title", "url", "content",
                                            ans[0] ? ans : NULL, max_items, out_title, title_cap,
                                            out_snippet, snip_cap, out_widget, widget_cap);
}

int tool_parse_serper_search(
    const char *json,
    const char *query,
    int max_items,
    char *out_title,
    size_t title_cap,
    char *out_snippet,
    size_t snip_cap,
    char *out_widget,
    size_t widget_cap
) {
    if (!json || !json[0]) return -1;
    const char *end = json + strlen(json);
    const char *res = NULL, *res_end = NULL;
    if (json_obj_find_member(json, end, "organic", &res, &res_end) != 0 || *res != '[') return -1;
    return parse_generic_json_results_array(res, res_end, query, "serper", "title", "link", "snippet",
                                            NULL, max_items, out_title, title_cap, out_snippet, snip_cap,
                                            out_widget, widget_cap);
}

int tool_parse_searxng_search(
    const char *json,
    const char *query,
    int max_items,
    char *out_title,
    size_t title_cap,
    char *out_snippet,
    size_t snip_cap,
    char *out_widget,
    size_t widget_cap
) {
    if (!json || !json[0]) return -1;
    const char *end = json + strlen(json);
    const char *res = NULL, *res_end = NULL;
    if (json_obj_find_member(json, end, "results", &res, &res_end) != 0 || *res != '[') return -1;
    return parse_generic_json_results_array(res, res_end, query, "searxng", "title", "url", "content",
                                            NULL, max_items, out_title, title_cap, out_snippet, snip_cap,
                                            out_widget, widget_cap);
}

static int tool_get_search_env(const char *key, char *out, size_t cap) {
    if (!out || cap == 0) return -1;
    out[0] = '\0';
    if (!key || !key[0]) return -1;
    const char *ev = getenv(key);
    if (ev && ev[0]) {
        snprintf(out, cap, "%s", ev);
        return 0;
    }
    static const char *kPaths[] = { "/data/local/ai/search.env", NULL };
    for (int pi = 0; kPaths[pi]; pi++) {
        FILE *f = fopen(kPaths[pi], "r");
        if (!f) continue;
        char line[512];
        size_t kl = strlen(key);
        while (fgets(line, sizeof(line), f)) {
            char *p = line;
            while (*p == ' ' || *p == '\t') p++;
            if (*p == '#' || *p == '\0' || *p == '\n') continue;
            if (strncmp(p, "export ", 7) == 0) { p += 7; while (*p == ' ') p++; }
            if (strncmp(p, key, kl) == 0 && p[kl] == '=') {
                char *v = p + kl + 1;
                size_t vl = strlen(v);
                while (vl > 0 && (v[vl - 1] == '\n' || v[vl - 1] == '\r' || v[vl - 1] == ' ' || v[vl - 1] == '\t')) vl--;
                if (vl >= 2 && ((v[0] == '"' && v[vl - 1] == '"') || (v[0] == '\'' && v[vl - 1] == '\''))) {
                    v++; vl -= 2;
                }
                if (vl > 0) {
                    if (vl >= cap) vl = cap - 1;
                    memcpy(out, v, vl);
                    out[vl] = '\0';
                    fclose(f);
                    return 0;
                }
            }
        }
        fclose(f);
    }
    return -1;
}

int tool_has_configured_web_search(void) {
    char key[256];
    if (tool_get_search_env("EXA_API_KEY", key, sizeof(key)) == 0 && key[0]) return 1;
    if (tool_get_search_env("BRAVE_SEARCH_API_KEY", key, sizeof(key)) == 0 && key[0]) return 1;
    if (tool_get_search_env("TAVILY_API_KEY", key, sizeof(key)) == 0 && key[0]) return 1;
    if (tool_get_search_env("SERPER_API_KEY", key, sizeof(key)) == 0 && key[0]) return 1;
    if (tool_get_search_env("SEARXNG_URL", key, sizeof(key)) == 0 && key[0]) return 1;
    return 0;
}

static int try_configured_web_search(
    const char *qsearch,
    int64_t deadline,
    char *resp,
    size_t resp_cap,
    char *out_source,
    size_t src_cap,
    char *out_title,
    size_t title_cap,
    char *out_snippet,
    size_t snip_cap,
    char *out_widget,
    size_t widget_cap
) {
    char key[256], url[640], hdr1[320], body[512], qenc[384], qesc[320];
    int status = 0;

    if (tool_get_search_env("EXA_API_KEY", key, sizeof(key)) == 0 && key[0]) {
        int64_t rem = deadline - tools_now_ms();
        if (rem >= 400) {
            biscuit_json_escape(qsearch, qesc, sizeof(qesc));
            snprintf(hdr1, sizeof(hdr1), "x-api-key: %s", key);
            snprintf(body, sizeof(body),
                     "{\"query\":\"%s\",\"type\":\"auto\",\"numResults\":4,\"contents\":{\"highlights\":{\"query\":\"%s\",\"maxCharacters\":520}}}",
                     qesc, qesc);
            int rc = https_request_curl_ex("https://api.exa.ai/search", "POST",
                                           hdr1, "Content-Type: application/json", body,
                                           (int)(rem < 3400 ? rem : 3400), resp_cap - 64u, &status, resp, resp_cap);
            if (rc == 0 && status == 200 &&
                tool_parse_exa_search(resp, qsearch, 4, out_title, title_cap,
                                      out_snippet, snip_cap, out_widget, widget_cap) == 0) {
                if (out_source && src_cap) snprintf(out_source, src_cap, "exa");
                return 0;
            }
        }
    }

    if (tool_get_search_env("BRAVE_SEARCH_API_KEY", key, sizeof(key)) == 0 && key[0]) {
        int64_t rem = deadline - tools_now_ms();
        if (rem >= 400) {
            tool_url_encode(qsearch, qenc, sizeof(qenc));
            snprintf(url, sizeof(url), "https://api.search.brave.com/res/v1/web/search?q=%s&count=4", qenc);
            snprintf(hdr1, sizeof(hdr1), "X-Subscription-Token: %s", key);
            int rc = https_request_curl_ex(url, "GET", hdr1, "Accept: application/json", NULL,
                                           (int)(rem < 2800 ? rem : 2800), resp_cap - 64u, &status, resp, resp_cap);
            if (rc == 0 && status == 200 &&
                tool_parse_brave_web_search(resp, qsearch, 4, out_title, title_cap,
                                            out_snippet, snip_cap, out_widget, widget_cap) == 0) {
                if (out_source && src_cap) snprintf(out_source, src_cap, "brave");
                return 0;
            }
        }
    }

    if (tool_get_search_env("TAVILY_API_KEY", key, sizeof(key)) == 0 && key[0]) {
        int64_t rem = deadline - tools_now_ms();
        if (rem >= 400) {
            char kesc[300];
            biscuit_json_escape(key, kesc, sizeof(kesc));
            biscuit_json_escape(qsearch, qesc, sizeof(qesc));
            snprintf(body, sizeof(body),
                     "{\"api_key\":\"%s\",\"query\":\"%s\",\"max_results\":4,\"include_answer\":true}",
                     kesc, qesc);
            int rc = https_request_curl_ex("https://api.tavily.com/search", "POST",
                                           "Content-Type: application/json", NULL, body,
                                           (int)(rem < 3000 ? rem : 3000), resp_cap - 64u, &status, resp, resp_cap);
            if (rc == 0 && status == 200 &&
                tool_parse_tavily_search(resp, qsearch, 4, out_title, title_cap,
                                         out_snippet, snip_cap, out_widget, widget_cap) == 0) {
                if (out_source && src_cap) snprintf(out_source, src_cap, "tavily");
                return 0;
            }
        }
    }

    if (tool_get_search_env("SERPER_API_KEY", key, sizeof(key)) == 0 && key[0]) {
        int64_t rem = deadline - tools_now_ms();
        if (rem >= 400) {
            biscuit_json_escape(qsearch, qesc, sizeof(qesc));
            snprintf(hdr1, sizeof(hdr1), "X-API-KEY: %s", key);
            snprintf(body, sizeof(body), "{\"q\":\"%s\",\"num\":4}", qesc);
            int rc = https_request_curl_ex("https://google.serper.dev/search", "POST",
                                           hdr1, "Content-Type: application/json", body,
                                           (int)(rem < 2800 ? rem : 2800), resp_cap - 64u, &status, resp, resp_cap);
            if (rc == 0 && status == 200 &&
                tool_parse_serper_search(resp, qsearch, 4, out_title, title_cap,
                                         out_snippet, snip_cap, out_widget, widget_cap) == 0) {
                if (out_source && src_cap) snprintf(out_source, src_cap, "serper");
                return 0;
            }
        }
    }

    if (tool_get_search_env("SEARXNG_URL", key, sizeof(key)) == 0 && key[0]) {
        int64_t rem = deadline - tools_now_ms();
        if (rem >= 400) {
            size_t kl = strlen(key);
            while (kl > 0 && key[kl - 1] == '/') key[--kl] = '\0';
            tool_url_encode(qsearch, qenc, sizeof(qenc));
            if (strncmp(key, "https://", 8) == 0) {
                snprintf(url, sizeof(url), "%s/search?q=%s&format=json", key, qenc);
                int rc = https_request_curl_ex(url, "GET", "Accept: application/json", NULL, NULL,
                                               (int)(rem < 2800 ? rem : 2800), resp_cap - 64u, &status, resp, resp_cap);
                if (rc == 0 && status == 200 &&
                    tool_parse_searxng_search(resp, qsearch, 4, out_title, title_cap,
                                              out_snippet, snip_cap, out_widget, widget_cap) == 0) {
                    if (out_source && src_cap) snprintf(out_source, src_cap, "searxng");
                    return 0;
                }
            } else if (strncmp(key, "http://", 7) == 0) {
                char host[96], port[16], path[448];
                const char *hp = key + 7;
                const char *slash = strchr(hp, '/');
                size_t hplen = slash ? (size_t)(slash - hp) : strlen(hp);
                char hpbuf[112];
                if (hplen >= sizeof(hpbuf)) hplen = sizeof(hpbuf) - 1;
                memcpy(hpbuf, hp, hplen);
                hpbuf[hplen] = '\0';
                const char *col = strrchr(hpbuf, ':');
                if (col) {
                    size_t hl = (size_t)(col - hpbuf);
                    if (hl >= sizeof(host)) hl = sizeof(host) - 1;
                    memcpy(host, hpbuf, hl);
                    host[hl] = '\0';
                    snprintf(port, sizeof(port), "%s", col + 1);
                } else {
                    snprintf(host, sizeof(host), "%s", hpbuf);
                    snprintf(port, sizeof(port), "80");
                }
                snprintf(path, sizeof(path), "%s/search?q=%s&format=json", slash ? slash : "", qenc);
                if (biscuit_http_request(host, port, "GET", path, "Accept: application/json\r\n", NULL,
                                         (int)(rem < 2800 ? rem : 2800), &status, resp, resp_cap) == 0 &&
                    status == 200 &&
                    tool_parse_searxng_search(resp, qsearch, 4, out_title, title_cap,
                                              out_snippet, snip_cap, out_widget, widget_cap) == 0) {
                    if (out_source && src_cap) snprintf(out_source, src_cap, "searxng");
                    return 0;
                }
            }
        }
    }
    return -1;
}

static void normalize_compound_tech_terms(char *q, size_t cap) {
    if (!q || !q[0] || cap < 8) return;
    static const struct { const char *from; const char *to; } kMap[] = {
        {"faceid", "Face ID"}, {"touchid", "Touch ID"}, {"applewatch", "Apple Watch"},
        {"appstore", "App Store"}, {"visionpro", "Vision Pro"}, {"airpods", "AirPods"},
        {"imessage", "iMessage"}, {"homepod", "HomePod"}, {"macbook", "MacBook"},
        {"iphone", "iPhone"}, {"ipad", "iPad"},
        {"superbowl", "Super Bowl"}, {"worldcup", "World Cup"},
        {"chatgpt", "ChatGPT"}, {"openai", "OpenAI"}, {"deepseek", "DeepSeek"},
        {"spacex", "SpaceX"}, {"playstation", "PlayStation"}, {NULL, NULL}
    };
    char out[220];
    size_t w = 0;
    const char *p = q;
    while (*p && w + 1 < sizeof(out) && w + 1 < cap) {
        int replaced = 0;
        if (isalnum((unsigned char)*p) && (p == q || !isalnum((unsigned char)p[-1]))) {
            for (int i = 0; kMap[i].from; i++) {
                size_t fl = strlen(kMap[i].from);
                if (strncasecmp(p, kMap[i].from, fl) == 0 && !isalnum((unsigned char)p[fl])) {
                    size_t tl = strlen(kMap[i].to);
                    if (w + tl + 1 < sizeof(out) && w + tl + 1 < cap) {
                        memcpy(out + w, kMap[i].to, tl);
                        w += tl;
                        p += fl;
                        replaced = 1;
                    }
                    break;
                }
            }
        }
        if (!replaced) out[w++] = *p++;
    }
    out[w] = '\0';
    snprintf(q, cap, "%s", out);
}

static int query_blocks_news_rss_fallback(const char *q) {
    if (!q || !q[0]) return 1;
    if (ci_strstr(q, "near me") != NULL || ci_strstr(q, "around me") != NULL ||
        ci_strstr(q, "close to me") != NULL ||
        ci_strstr(q, "when did ") != NULL || ci_strstr(q, "when was ") != NULL ||
        ci_strstr(q, "what year ") != NULL || ci_strstr(q, "who invented") != NULL ||
        ci_strstr(q, "who discovered") != NULL || ci_strstr(q, "how old is") != NULL) {
        return 1;
    }
    return 0;
}

static int try_open_web_search(
    const char *qclean,
    int64_t deadline,
    int allow_news_fallback,
    char *resp,
    size_t resp_cap,
    char *out_source,
    size_t src_cap,
    char *out_title,
    size_t title_cap,
    char *out_snippet,
    size_t snip_cap,
    char *out_widget,
    size_t widget_cap
) {
    char qsearch[200], qenc[384], url[640];
    if (tool_strip_web_search_prefix(qclean, qsearch, sizeof(qsearch)) < 0 || !qsearch[0]) {
        snprintf(qsearch, sizeof(qsearch), "%s", qclean);
    }

    if (try_configured_web_search(qsearch, deadline, resp, resp_cap,
                                  out_source, src_cap, out_title, title_cap,
                                  out_snippet, snip_cap, out_widget, widget_cap) == 0) {
        return 0;
    }

    tool_url_encode(qsearch, qenc, sizeof(qenc));
    int status = 0;
    int rc = 0;
    int code_first = query_prefers_code_web(qsearch);

    if (code_first && (ci_strstr(qsearch, "github") != NULL || ci_strstr(qsearch, "project biscuit") != NULL ||
                       ci_strstr(qsearch, "repo") != NULL)) {
        int64_t rem = deadline - tools_now_ms();
        if (rem >= 400) {
            snprintf(url, sizeof(url), "https://api.github.com/search/repositories?q=%s&per_page=3", qenc);
            rc = https_request_curl_ex(url, "GET", "Accept: application/vnd.github+json", NULL, NULL,
                                       (int)(rem < 1800 ? rem : 1800), resp_cap - 64u, &status, resp, resp_cap);
            if (rc == -2) return -2;
            if (rc == 0 && status == 200 &&
                tool_parse_github_repos(resp, qsearch, 3, out_title, title_cap,
                                        out_snippet, snip_cap, out_widget, widget_cap) == 0) {
                if (out_source && src_cap) snprintf(out_source, src_cap, "github");
                return 0;
            }
        }
    }

    if (allow_news_fallback && !query_blocks_news_rss_fallback(qclean)) {
        int64_t rem = deadline - tools_now_ms();
        if (rem >= 400) {
            snprintf(url, sizeof(url), "https://www.bing.com/news/search?q=%s&format=rss", qenc);
            rc = https_get_curl_cap(url, (int)(rem < 2000 ? rem : 2000), resp_cap - 64u, &status, resp, resp_cap);
            if (rc == -2) return -2;
            if (rc == 0 && status == 200 &&
                tool_parse_bing_news_rss(resp, qsearch, 4, out_title, title_cap,
                                         out_snippet, snip_cap, out_widget, widget_cap) == 0) {
                if (out_source && src_cap) snprintf(out_source, src_cap, "web_search");
                return 0;
            }
        }
    }

    if (allow_news_fallback && !query_blocks_news_rss_fallback(qclean)) {
        int64_t rem = deadline - tools_now_ms();
        if (rem >= 400) {
            snprintf(url, sizeof(url), "https://news.google.com/rss/search?q=%s&hl=en-US&gl=US&ceid=US:en", qenc);
            rc = https_get_curl_cap(url, (int)(rem < 1800 ? rem : 1800), resp_cap - 64u, &status, resp, resp_cap);
            if (rc == -2) return -2;
            if (rc == 0 && status == 200 &&
                tool_parse_google_news_rss(resp, qsearch, 4, out_title, title_cap,
                                           out_snippet, snip_cap, out_widget, widget_cap) == 0) {
                if (out_source && src_cap) snprintf(out_source, src_cap, "google_news");
                return 0;
            }
        }
    }

    if (allow_news_fallback || code_first) {
        int64_t rem = deadline - tools_now_ms();
        if (rem >= 350) {
            snprintf(url, sizeof(url), "https://hn.algolia.com/api/v1/search?query=%s&tags=story&hitsPerPage=4", qenc);
            rc = https_get_curl_cap(url, (int)(rem < 1400 ? rem : 1400), resp_cap - 64u, &status, resp, resp_cap);
            if (rc == -2) return -2;
            if (rc == 0 && status == 200 &&
                tool_parse_hn_search(resp, qsearch, 4, out_title, title_cap,
                                     out_snippet, snip_cap, out_widget, widget_cap) == 0) {
                if (out_source && src_cap) snprintf(out_source, src_cap, "hackernews");
                return 0;
            }
        }
    }

    if (code_first) {
        int64_t rem = deadline - tools_now_ms();
        if (rem >= 350) {
            snprintf(url, sizeof(url), "https://api.github.com/search/repositories?q=%s&per_page=3", qenc);
            rc = https_request_curl_ex(url, "GET", "Accept: application/vnd.github+json", NULL, NULL,
                                       (int)(rem < 1400 ? rem : 1400), resp_cap - 64u, &status, resp, resp_cap);
            if (rc == -2) return -2;
            if (rc == 0 && status == 200 &&
                tool_parse_github_repos(resp, qsearch, 3, out_title, title_cap,
                                        out_snippet, snip_cap, out_widget, widget_cap) == 0) {
                if (out_source && src_cap) snprintf(out_source, src_cap, "github");
                return 0;
            }
        }
    }

    return -1;
}

static void maybe_emit_wiki_source_widget(
    const char *query,
    const char *source,
    const char *title,
    const char *snippet,
    char *out_widget,
    size_t widget_cap
) {
    if (!out_widget || widget_cap < 64 || out_widget[0] != '\0' || !title || !title[0]) return;
    biscuit_web_source_t item;
    memset(&item, 0, sizeof(item));
    snprintf(item.title, sizeof(item.title), "%s", title);
    tool_clean_and_truncate_snippet(snippet ? snippet : "", item.snippet, sizeof(item.snippet), 160);
    char slug[256];
    tool_wiki_slug_encode(title, slug, sizeof(slug));
    if (source && strcmp(source, "grokipedia") == 0) {
        snprintf(item.url, sizeof(item.url), "https://grokipedia.com/page/%s", slug);
        snprintf(item.domain, sizeof(item.domain), "grokipedia.com");
    } else {
        snprintf(item.url, sizeof(item.url), "https://en.wikipedia.org/wiki/%s", slug);
        snprintf(item.domain, sizeof(item.domain), "en.wikipedia.org");
    }
    build_sources_widget_json(query, source ? source : "wikipedia", &item, 1, out_widget, widget_cap);
}

int tool_web_search_ex(
    const char *query,
    int timeout_ms,
    int force_general_web,
    char *out_source,
    size_t src_cap,
    char *out_title,
    size_t title_cap,
    char *out_snippet,
    size_t snip_cap,
    char *out_widget,
    size_t widget_cap,
    char *err_buf,
    size_t err_cap
) {
    if (out_source && src_cap > 0) out_source[0] = '\0';
    if (out_title && title_cap > 0) out_title[0] = '\0';
    if (out_snippet && snip_cap > 0) out_snippet[0] = '\0';
    if (out_widget && widget_cap > 0) out_widget[0] = '\0';

    char qclean[160];
    if (tool_sanitize_search_query(query, qclean, sizeof(qclean)) != 0) {
        if (err_buf && err_cap) snprintf(err_buf, err_cap, "empty query");
        return -1;
    }
    normalize_compound_tech_terms(qclean, sizeof(qclean));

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

    if (timeout_ms <= 0 || timeout_ms > 4500) timeout_ms = 4200;
    int64_t deadline = tools_now_ms() + timeout_ms;

    /* Heap-allocate reusable 64 KiB HTTP buffer to stay well inside musl's 128 KiB thread stack
     * and fit full Wikidata officeholder claim arrays (e.g. Canada P6 ~30 KiB). */
    const size_t resp_cap = 65536;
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

    int tried_open_web = 0;
    if (force_general_web) {
        int owrc = try_open_web_search(qclean, deadline, 1, resp, resp_cap,
                                       out_source, src_cap, out_title, title_cap,
                                       out_snippet, snip_cap, out_widget, widget_cap);
        tried_open_web = 1;
        if (owrc == 0) { ret = 0; goto done; }
        if (owrc == -2) {
            if (err_buf && err_cap) snprintf(err_buf, err_cap, "https client unavailable");
            goto done;
        }
    }

    /* 2. Local deterministic utilities (0 ms, no network). */
    if (!force_general_web) {
        if (tool_try_unit_convert(qclean, out_title, title_cap, out_snippet, snip_cap)) {
            if (out_source && src_cap) snprintf(out_source, src_cap, "unit-convert");
            ret = 0;
            goto done;
        }
        if (tool_try_bill_split(qclean, out_title, title_cap, out_snippet, snip_cap)) {
            if (out_source && src_cap) snprintf(out_source, src_cap, "bill-split");
            ret = 0;
            goto done;
        }
        if (tool_try_dev_util(qclean, out_title, title_cap, out_snippet, snip_cap)) {
            if (out_source && src_cap) snprintf(out_source, src_cap, "dev-util");
            ret = 0;
            goto done;
        }
        if (tool_try_calendar_query(qclean, today_y, today_m, today_d, out_title, title_cap, out_snippet, snip_cap)) {
            if (out_source && src_cap) snprintf(out_source, src_cap, "calendar");
            ret = 0;
            goto done;
        }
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

    /* 4b. Live stocks / ETFs / indices — Yahoo Finance Chart API. */
    char stock_sym[16], stock_name[32];
    if (tool_match_stock_query(qclean, stock_sym, stock_name)) {
        int64_t srem = deadline - tools_now_ms();
        if (srem >= 300) {
            int yrc = try_yahoo_stock(stock_sym, stock_name, today,
                                      (int)(srem < 2000 ? srem : 2000),
                                      resp, resp_cap,
                                      out_source, src_cap, out_title, title_cap,
                                      out_snippet, snip_cap, NULL, 0);
            if (yrc == 0) { ret = 0; goto done; }
            if (yrc == -2) {
                if (err_buf && err_cap) snprintf(err_buf, err_cap, "https client unavailable");
                goto done;
            }
        }
        if (err_buf && err_cap) snprintf(err_buf, err_cap, "live stock quote unavailable");
        goto done;
    }

    /* 4c. Public holidays — Nager.Date with deterministic US/Easter fallback. */
    {
        int64_t hrem = deadline - tools_now_ms();
        if (hrem >= 300) {
            int hrc = try_holiday_lookup(qclean, today_y, today_m, today_d,
                                         (int)(hrem < 1800 ? hrem : 1800),
                                         resp, resp_cap,
                                         out_source, src_cap, out_title, title_cap,
                                         out_snippet, snip_cap);
            if (hrc == 1) { ret = 0; goto done; }
        }
    }

    /* 4d. Extended weather (5-day forecast, tomorrow, UV, sunrise/sunset) & AQI — Open-Meteo. */
    {
        char w_loc[96];
        int w_aqi = 0;
        if (tool_match_weather_query(qclean, w_loc, sizeof(w_loc), &w_aqi)) {
            if (try_open_meteo_extended(qclean, w_loc, w_aqi, deadline, resp, resp_cap,
                                        out_source, src_cap, out_title, title_cap,
                                        out_snippet, snip_cap, NULL, 0) == 0) {
                ret = 0;
                goto done;
            }
            if (err_buf && err_cap) snprintf(err_buf, err_cap, "weather/aqi data unavailable");
            goto done;
        }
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

    /* 6. Live world & tech news — HN Algolia + NPR/BBC/Ars RSS. */
    int news_kind = tool_classify_news_query(qclean);
    if (news_kind == 2) {
        int64_t hrem = deadline - tools_now_ms();
        if (hrem >= 300 && !ci_strstr(qclean, "ars technica")) {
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
        int64_t rrem = deadline - tools_now_ms();
        if (rrem >= 300) {
            int rrc = try_rss_news(2, (int)(rrem < 1800 ? rrem : 1800),
                                   out_source, src_cap, out_title, title_cap, out_snippet, snip_cap);
            if (rrc == 0) { ret = 0; goto done; }
            if (rrc == -2) {
                if (err_buf && err_cap) snprintf(err_buf, err_cap, "https client unavailable");
                goto done;
            }
        }
        if (err_buf && err_cap) snprintf(err_buf, err_cap, "tech news unavailable");
        goto done;
    }
    if (news_kind == 1) {
        int64_t rrem = deadline - tools_now_ms();
        if (rrem >= 300) {
            int rrc = try_rss_news(1, (int)(rrem < 2200 ? rrem : 2200),
                                   out_source, src_cap, out_title, title_cap, out_snippet, snip_cap);
            if (rrc == 0) { ret = 0; goto done; }
            if (rrc == -2) {
                if (err_buf && err_cap) snprintf(err_buf, err_cap, "https client unavailable");
                goto done;
            }
        }
        if (err_buf && err_cap) snprintf(err_buf, err_cap, "news headlines unavailable");
        goto done;
    }

    /* 6b. Zero-RAM eMMC offline encyclopedia index (BFIX v1, < 2 ms, timeless static facts only). */
    if (!tool_is_open_web_preferred_query(qclean) &&
        try_flash_index_lookup(qclean, out_source, src_cap, out_title, title_cap, out_snippet, snip_cap)) {
        ret = 0;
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

    /* 9. Structured Wikidata lookup first for CEO, Founder, Population, Capital, and Officeholders. */
    wd_query_kind_t wd_kind = classify_wikidata_query(qclean);
    if (wd_kind == WD_KIND_CEO || wd_kind == WD_KIND_FOUNDER ||
        wd_kind == WD_KIND_POPULATION || wd_kind == WD_KIND_CAPITAL ||
        wd_kind == WD_KIND_OFFICEHOLDER) {
        int wrc = try_wikidata_lookup(qclean, wd_kind, today, deadline, resp, resp_cap,
                                      out_source, src_cap, out_title, title_cap, out_snippet, snip_cap);
        if (wrc == 1) { ret = 0; goto done; }
        if (wrc == -2) {
            if (err_buf && err_cap) snprintf(err_buf, err_cap, "https client unavailable");
            goto done;
        }
    }

    /* 9b. Open-web-preferred queries ("best ...", "who won ...", "most powerful ...", "2026", etc.)
     *     OR any general web_search when a real configured search API (Exa/Brave/Tavily/Serper/SearXNG)
     *     is active route straight to open-web search BEFORE encyclopedia stubs so unrelated Wikipedia
     *     articles never hijack modern or natural-language questions. */
    {
        int open_pref = tool_is_open_web_preferred_query(qclean);
        int has_cfg_api = tool_has_configured_web_search();
        if (!tried_open_web && (open_pref || has_cfg_api)) {
            int owrc = try_open_web_search(qclean, deadline, open_pref ? 1 : 0, resp, resp_cap,
                                           out_source, src_cap, out_title, title_cap,
                                           out_snippet, snip_cap, out_widget, widget_cap);
            tried_open_web = 1;
            if (owrc == 0) {
                if (wd_kind == WD_KIND_DOB) maybe_prepend_computed_age(qclean, today, out_snippet, snip_cap);
                ret = 0;
                goto done;
            }
            if (owrc == -2) {
                if (err_buf && err_cap) snprintf(err_buf, err_cap, "https client unavailable");
                goto done;
            }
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
                /* Re-check truncation, numeric, and release-date constraints against full qclean
                 * (gquery strips leading "when did " / "when was "). */
                if (!reject_g && is_truncated_grokipedia_snippet(out_snippet)) reject_g = 1;
                if (!reject_g && is_numeric_fact_query(qclean) && !snippet_has_digit(out_snippet)) reject_g = 1;
                if (!reject_g && is_release_date_query(qclean) && !snippet_has_year(out_snippet)) reject_g = 1;
                /* Reject non-answering "List of ..." stubs on superlative queries so Wikipedia
                 * search + lead excerpt extraction can pull the actual winning item & figure. */
                if (!reject_g && is_superlative_query(gquery) &&
                    strncasecmp(out_title, "List of ", 8) == 0) {
                    int has_num = 0;
                    for (const char *sp = out_snippet; sp && *sp; sp++) {
                        if (isdigit((unsigned char)*sp)) { has_num = 1; break; }
                    }
                    if (!has_num) reject_g = 1;
                }
                if (!reject_g && wd_kind == WD_KIND_DOB) {
                    maybe_prepend_computed_age(qclean, today, out_snippet, snip_cap);
                    if (!out_snippet || strncmp(out_snippet, "Age: ", 5) != 0) reject_g = 1;
                }
                if (!reject_g) {
                    if (out_source && src_cap) snprintf(out_source, src_cap, "grokipedia");
                    maybe_emit_wiki_source_widget(qclean, "grokipedia", out_title, out_snippet, out_widget, widget_cap);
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
            int q_num = is_numeric_fact_query(qclean);
            tool_wiki_slug_encode(entity, slug, sizeof(slug));
            snprintf(
                url, sizeof(url),
                "https://en.wikipedia.org/w/api.php?action=query&prop=extracts&exintro=1&explaintext=1&exsentences=%d&redirects=1&format=json&formatversion=2&titles=%s",
                q_num ? 8 : 3, slug
            );
            rc = https_get_curl(url, step_ms, &status, resp, resp_cap);
            if (rc == -2) {
                if (err_buf && err_cap) snprintf(err_buf, err_cap, "https client unavailable");
                goto done;
            }
            if (rc == 0 && status == 200 &&
                tool_parse_wikipedia_extract(resp, out_title, title_cap, out_snippet, snip_cap) == 0) {
                if (q_num && out_snippet && snip_cap > 32) {
                    /* For numeric/measurement queries, pick the lead sentence carrying the actual figure
                     * when Wikipedia puts it after sentence 3 (e.g. Empire State Building 1,250 / 1,454 ft). */
                    const char *pg = strstr(resp, "\"pages\"");
                    if (pg) pg = strchr(pg, '{');
                    char raw_ext[4096], best_snip[1024];
                    if (pg && biscuit_json_get_str(pg, "extract", raw_ext, sizeof(raw_ext)) == 0 &&
                        extract_relevant_superlative_excerpt(raw_ext, qclean, best_snip, sizeof(best_snip))) {
                        snprintf(out_snippet, snip_cap, "%s", best_snip);
                    }
                }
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
                    maybe_emit_wiki_source_widget(qclean, "wikipedia", out_title, out_snippet, out_widget, widget_cap);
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
        if (is_superlative_query(qsearch)) {
            char qexp[220];
            if (tool_expand_place_abbrevs(qsearch, qexp, sizeof(qexp))) {
                snprintf(qsearch, sizeof(qsearch), "%s", qexp);
            }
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
                int is_sup_q = is_superlative_query(qsearch);
                snprintf(
                    url, sizeof(url),
                    "https://en.wikipedia.org/w/api.php?action=query&prop=extracts&exintro=1&explaintext=1&exsentences=%d&redirects=1&format=json&formatversion=2&titles=%s",
                    is_sup_q ? 6 : 3, slug
                );
                int hstatus = 0;
                if (https_get_curl(url, hms, &hstatus, resp, resp_cap) == 0 &&
                    hstatus == 200) {
                    char raw_ext[4096];
                    raw_ext[0] = '\0';
                    int got_sup = 0;
                    if (is_sup_q && biscuit_json_get_str(resp, "extract", raw_ext, sizeof(raw_ext)) == 0 &&
                        !is_disambiguation_extract(raw_ext) &&
                        extract_relevant_superlative_excerpt(raw_ext, qsearch, hsnip, sizeof(hsnip))) {
                        htitle[0] = '\0';
                        biscuit_json_get_str(resp, "title", htitle, sizeof(htitle));
                        if (!htitle[0]) snprintf(htitle, sizeof(htitle), "%s", out_title);
                        got_sup = 1;
                    }
                    if (got_sup) {
                        if (title_cap > 0) snprintf(out_title, title_cap, "%s", htitle);
                        if (out_snippet && snip_cap > 0) snprintf(out_snippet, snip_cap, "%s", hsnip);
                    } else if (tool_parse_wikipedia_extract(resp, htitle, sizeof(htitle), hsnip, sizeof(hsnip)) == 0 &&
                               !tool_should_keep_search_snippet(qsearch, out_snippet, hsnip)) {
                        if (title_cap > 0) snprintf(out_title, title_cap, "%s", htitle);
                        if (out_snippet && snip_cap > 0) snprintf(out_snippet, snip_cap, "%s", hsnip);
                    }
                }
            }
            maybe_prepend_computed_age(qclean, today, out_snippet, snip_cap);
            if (out_source && src_cap) snprintf(out_source, src_cap, "wikipedia");
            maybe_emit_wiki_source_widget(qclean, "wikipedia", out_title, out_snippet, out_widget, widget_cap);
            ret = 0;
            goto done;
        }
    }

    /* 12. Real Open-Web fallback before DuckDuckGo Instant Answer whenever encyclopedia misses.
     *     Only allows configured search APIs or code search here (never random Google News RSS
     *     headlines for evergreen factual misses!). */
    if (!tried_open_web) {
        int owrc = try_open_web_search(qclean, deadline, 0, resp, resp_cap,
                                       out_source, src_cap, out_title, title_cap,
                                       out_snippet, snip_cap, out_widget, widget_cap);
        tried_open_web = 1;
        if (owrc == 0) { ret = 0; goto done; }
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
    return tool_web_search_ex(query, timeout_ms, 0,
                              out_source, src_cap, out_title, title_cap,
                              out_snippet, snip_cap, NULL, 0, err_buf, err_cap);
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
    size_t out_json_cap,
    char *out_widget,
    size_t widget_cap
) {
    if (out_widget && widget_cap > 0) out_widget[0] = '\0';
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

        const size_t body_cap = 16384;
        char *body = (char *)malloc(body_cap);
        if (!body) {
            snprintf(out_fg, out_fg_cap, TOK_SFR "response:get_weather{error:" TOK_ESC "out of memory" TOK_ESC ",ok:false}" TOK_EFR);
            if (out_json && out_json_cap) snprintf(out_json, out_json_cap, "{\"ok\":false,\"error\":\"out of memory\"}");
            return -1;
        }

        char enc[256];
        url_encode(aloc->str_val, enc, sizeof(enc));
        char url[512];
        snprintf(url, sizeof(url), "https://geocoding-api.open-meteo.com/v1/search?name=%s&count=1&format=json", enc);

        int status = 0;
        if (https_get_curl_cap(url, 3000, body_cap > 64u ? body_cap - 64u : body_cap,
                               &status, body, body_cap) != 0 ||
            status != 200) {
            free(body);
            snprintf(out_fg, out_fg_cap, TOK_SFR "response:get_weather{error:" TOK_ESC "geocoding unavailable" TOK_ESC ",ok:false}" TOK_EFR);
            if (out_json && out_json_cap) snprintf(out_json, out_json_cap, "{\"ok\":false,\"error\":\"geocoding unavailable\"}");
            return -1;
        }
        double lat = 0.0, lon = 0.0;
        if (biscuit_json_get_num(body, "latitude", &lat) != 0 || biscuit_json_get_num(body, "longitude", &lon) != 0) {
            free(body);
            snprintf(out_fg, out_fg_cap, TOK_SFR "response:get_weather{error:" TOK_ESC "city not found" TOK_ESC ",ok:false}" TOK_EFR);
            if (out_json && out_json_cap) snprintf(out_json, out_json_cap, "{\"ok\":false,\"error\":\"city not found\"}");
            return -1;
        }
        char resolved_city[96];
        if (biscuit_json_get_str(body, "name", resolved_city, sizeof(resolved_city)) != 0 || !resolved_city[0]) {
            snprintf(resolved_city, sizeof(resolved_city), "%s", aloc->str_val);
        }

        snprintf(
            url, sizeof(url),
            "https://api.open-meteo.com/v1/forecast?latitude=%.4f&longitude=%.4f"
            "&current=temperature_2m,relative_humidity_2m,precipitation_probability,weather_code,wind_speed_10m"
            "&daily=temperature_2m_max,temperature_2m_min,precipitation_probability_max,uv_index_max,sunrise,sunset"
            "&forecast_days=5&timezone=auto",
            lat, lon
        );
        if (https_get_curl_cap(url, 3000, body_cap > 64u ? body_cap - 64u : body_cap,
                               &status, body, body_cap) != 0 ||
            status != 200) {
            free(body);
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
            free(body);
            snprintf(out_fg, out_fg_cap, TOK_SFR "response:get_weather{error:" TOK_ESC "invalid weather payload" TOK_ESC ",ok:false}" TOK_EFR);
            if (out_json && out_json_cap) snprintf(out_json, out_json_cap, "{\"ok\":false,\"error\":\"invalid weather payload\"}");
            return -1;
        }
        biscuit_json_get_num(cur, "relative_humidity_2m", &hum);
        biscuit_json_get_num(cur, "precipitation_probability", &precip);
        biscuit_json_get_num(cur, "weather_code", &wcode);
        biscuit_json_get_num(cur, "wind_speed_10m", &wind_kph);

        char fc_title[96], fc_snip[320];
        fc_title[0] = fc_snip[0] = '\0';
        int has_fc = (tool_parse_open_meteo_forecast_summary(body, resolved_city, use_c, "",
                                                             fc_title, sizeof(fc_title),
                                                             fc_snip, sizeof(fc_snip)) == 0);
        free(body);

        const char *cond = wmo_condition((int)llround(wcode));
        char esc_city[192], esc_fc[420];
        biscuit_json_escape(resolved_city, esc_city, sizeof(esc_city));
        biscuit_json_escape(fc_snip, esc_fc, sizeof(esc_fc));

        if (use_c) {
            snprintf(
                out_fg, out_fg_cap,
                TOK_SFR "response:get_weather{condition:" TOK_ESC "%s" TOK_ESC
                ",humidity_pct:%d,location:" TOK_ESC "%s" TOK_ESC
                ",precip_chance_pct:%d,temp:%.1f,units:" TOK_ESC "celsius" TOK_ESC
                ",wind_kph:%.1f%s%s%s}" TOK_EFR,
                cond, (int)llround(hum), resolved_city, (int)llround(precip), temp_c, wind_kph,
                has_fc ? ",forecast:" TOK_ESC : "", has_fc ? fc_snip : "", has_fc ? TOK_ESC : ""
            );
            if (out_json && out_json_cap) {
                snprintf(out_json, out_json_cap,
                         "{\"ok\":true,\"location\":\"%s\",\"condition\":\"%s\",\"temp\":%.1f,\"units\":\"celsius\","
                         "\"humidity_pct\":%d,\"wind_kph\":%.1f,\"precip_chance_pct\":%d%s%s%s}",
                         esc_city, cond, temp_c, (int)llround(hum), wind_kph, (int)llround(precip),
                         has_fc ? ",\"forecast\":\"" : "", has_fc ? esc_fc : "", has_fc ? "\"" : "");
            }
        } else {
            double temp_f = temp_c * 9.0 / 5.0 + 32.0;
            double wind_mph = wind_kph * 0.621371;
            snprintf(
                out_fg, out_fg_cap,
                TOK_SFR "response:get_weather{condition:" TOK_ESC "%s" TOK_ESC
                ",humidity_pct:%d,location:" TOK_ESC "%s" TOK_ESC
                ",precip_chance_pct:%d,temp:%.1f,units:" TOK_ESC "fahrenheit" TOK_ESC
                ",wind_mph:%.1f%s%s%s}" TOK_EFR,
                cond, (int)llround(hum), resolved_city, (int)llround(precip), temp_f, wind_mph,
                has_fc ? ",forecast:" TOK_ESC : "", has_fc ? fc_snip : "", has_fc ? TOK_ESC : ""
            );
            if (out_json && out_json_cap) {
                snprintf(out_json, out_json_cap,
                         "{\"ok\":true,\"location\":\"%s\",\"condition\":\"%s\",\"temp\":%.1f,\"units\":\"fahrenheit\","
                         "\"humidity_pct\":%d,\"wind_mph\":%.1f,\"precip_chance_pct\":%d%s%s%s}",
                         esc_city, cond, temp_f, (int)llround(hum), wind_mph, (int)llround(precip),
                         has_fc ? ",\"forecast\":\"" : "", has_fc ? esc_fc : "", has_fc ? "\"" : "");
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
        if (tool_web_search_ex(aq->str_val, 4000, 0, source, sizeof(source), title, sizeof(title),
                               snippet, sizeof(snippet), out_widget, widget_cap, err, sizeof(err)) != 0) {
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

int tool_execute_for_arch_ex(
    const parsed_tool_call_t *call,
    const char *blood_host_port,
    uint32_t arch_type,
    char *out_resp,
    size_t out_resp_cap,
    char *out_json,
    size_t out_json_cap,
    char *out_widget,
    size_t widget_cap
) {
    char fg_buf[1536];
    char json_buf[1280];
    json_buf[0] = '\0';
    int rc = tool_execute_core(call, blood_host_port, fg_buf, sizeof(fg_buf), json_buf, sizeof(json_buf),
                               out_widget, widget_cap);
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

int tool_execute_for_arch(
    const parsed_tool_call_t *call,
    const char *blood_host_port,
    uint32_t arch_type,
    char *out_resp,
    size_t out_resp_cap,
    char *out_json,
    size_t out_json_cap
) {
    return tool_execute_for_arch_ex(call, blood_host_port, arch_type,
                                    out_resp, out_resp_cap, out_json, out_json_cap, NULL, 0);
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
