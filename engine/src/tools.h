#ifndef BISCUIT_TOOLS_H
#define BISCUIT_TOOLS_H

#include <stddef.h>
#include <stdint.h>

#define TOOL_MAX_ARGS 8

typedef enum {
    TVAL_NULL = 0,
    TVAL_BOOL,
    TVAL_INT,
    TVAL_FLOAT,
    TVAL_STR
} tool_val_type_t;

typedef struct {
    char            key[32];
    tool_val_type_t type;
    int             bool_val;
    int64_t         int_val;
    double          float_val;
    char            str_val[256];
} tool_arg_t;

typedef struct {
    char       name[40];
    tool_arg_t args[TOOL_MAX_ARGS];
    int        num_args;
    char       error[160];
} parsed_tool_call_t;

/* Strict FunctionGemma or Qwen3 JSON call parser.
 * Accepts:
 *   FunctionGemma: "<start_function_call>call:NAME{...}<end_function_call>"
 *   Qwen3 JSON:    "<tool_call>\n{\"name\": \"NAME\", \"arguments\": {...}}\n</tool_call>"
 * Returns 0 on success, -1 on syntax error (message in out->error). */
int tool_parse_call(const char *text, parsed_tool_call_t *out);

/* Color normalization helper (returns 0 on valid color, -1 otherwise). */
int tool_normalize_color(const char *in, char out_hex[8]);

/* Safe recursive-descent math evaluator matching training/tools_spec.py.
 * Returns 0 on success, -1 on error (message in err_buf). */
int tool_safe_calculate(const char *expr, double *out_val, char *err_buf, size_t err_cap);

/* Real timezone & city lookup with US/EU/AU DST rules.
 * `now_utc` == 0 uses current wall-clock time(NULL). */
int tool_get_time(
    const char *tz_or_city,
    int64_t now_utc,
    char *out_json_kv,
    size_t out_cap,
    char *err_buf,
    size_t err_cap
);

/* Execute a parsed tool call against the live Echo Dot / Blood / Open-Meteo.
 * `blood_host_port` defaults to "127.0.0.1:8081" if NULL.
 * Writes exact FunctionGemma response:
 *   <start_function_response>response:NAME{...}<end_function_response>
 * into `out_fg`, and a concise JSON summary into `out_json` (optional). */
int tool_execute(
    const parsed_tool_call_t *call,
    const char *blood_host_port,
    char *out_fg,
    size_t out_fg_cap,
    char *out_json,
    size_t out_json_cap
);

/* Architecture-aware tool execution:
 *   BSCT_ARCH_GEMMA3 -> "<start_function_response>response:NAME{...}<end_function_response>"
 *   BSCT_ARCH_QWEN3  -> "<|im_start|>user\n<tool_response>\n{json}\n</tool_response><|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n" */
int tool_execute_for_arch(
    const parsed_tool_call_t *call,
    const char *blood_host_port,
    uint32_t arch_type,
    char *out_resp,
    size_t out_resp_cap,
    char *out_json,
    size_t out_json_cap
);

/* Safe web_search helpers (exported for unit tests & Active RAG). */
void tool_format_today_utc(char out[16]);
int tool_sanitize_search_query(const char *in, char *out, size_t out_cap);
int tool_extract_search_query(const char *prompt, char *out, size_t out_cap);
int tool_extract_entity_candidate(const char *query, char *out, size_t out_cap);
void tool_url_encode(const char *src, char *dst, size_t cap);
void tool_wiki_slug_encode(const char *src, char *dst, size_t cap);
size_t tool_clean_and_truncate_snippet(const char *src, char *dst, size_t dst_cap, size_t max_bytes);
#define WEB_SEARCH_SNIPPET_MAX 360

int tool_parse_wikipedia_summary(const char *json, char *out_title, size_t title_cap, char *out_snippet, size_t snip_cap);
int tool_parse_wikipedia_extract(const char *json, char *out_title, size_t title_cap, char *out_snippet, size_t snip_cap);
int tool_should_keep_search_snippet(const char *query, const char *search_snip, const char *hyd_snip);
int tool_parse_wikipedia_search(const char *json, const char *query, char *out_title, size_t title_cap, char *out_snippet, size_t snip_cap);
int tool_parse_ddg_instant_answer(const char *json, char *out_title, size_t title_cap, char *out_snippet, size_t snip_cap);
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
);

/* Minimal HTTP/1.1 client helper (exported for unit tests with mock servers). */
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
);

/* Minimal JSON helpers exported for daemon & tests. */
size_t biscuit_json_escape(const char *src, char *dst, size_t dst_cap);
int biscuit_json_get_str(const char *json, const char *key, char *out, size_t out_cap);
int biscuit_json_get_num(const char *json, const char *key, double *out);
int biscuit_json_get_bool(const char *json, const char *key, int *out);

#endif /* BISCUIT_TOOLS_H */
