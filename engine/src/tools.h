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

/* Strict FunctionGemma, Qwen3 JSON, or Qwen3.5 XML call parser.
 * Accepts:
 *   FunctionGemma: "<start_function_call>call:NAME{...}<end_function_call>"
 *   Qwen3 JSON:    "<tool_call>\n{\"name\": \"NAME\", \"arguments\": {...}}\n</tool_call>"
 *   Qwen3.5 XML:   "<tool_call>\n<function=NAME>\n<parameter=K>\nV\n</parameter>\n</function>\n</tool_call>"
 * Returns 0 on success, -1 on syntax error (message in out->error). */
int tool_parse_call(const char *text, parsed_tool_call_t *out);
int tool_parse_qwen35_xml(const char *text, parsed_tool_call_t *out);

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

/* Deterministic 0-network world-clock prompt matcher ("what time is it in Tokyo", "London time").
 * Returns 1 on exact timezone/city match with DST-aware local time in out_direct & out_snippet. */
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
);

/* Safe web_search helpers (exported for unit tests & Active RAG). */
void tool_format_today_utc(char out[16]);
int tool_sanitize_search_query(const char *in, char *out, size_t out_cap);
int tool_extract_search_query(const char *prompt, char *out, size_t out_cap);
int tool_extract_entity_candidate(const char *query, char *out, size_t out_cap);
void tool_url_encode(const char *src, char *dst, size_t cap);
void tool_wiki_slug_encode(const char *src, char *dst, size_t cap);
size_t tool_clean_and_truncate_snippet(const char *src, char *dst, size_t dst_cap, size_t max_bytes);
#define WEB_SEARCH_SNIPPET_MAX 240
#define OPEN_WEB_SNIPPET_MAX 640
#define FLASH_EMMC_SNIPPET_MAX 200
#define BISCUIT_WIDGET_JSON_MAX 4096

typedef struct {
    int  matched;
    char tool[32];
    char query[220];
    char source[32];
    char title[160];
    char snippet[768];
    int  has_widget;
    char widget_json[BISCUIT_WIDGET_JSON_MAX];
    int  is_direct_deterministic;
    char direct_answer[512];
} BiscuitFastPathResult;

int tool_parse_wikipedia_summary(const char *json, char *out_title, size_t title_cap, char *out_snippet, size_t snip_cap);
int tool_parse_wikipedia_extract(const char *json, char *out_title, size_t title_cap, char *out_snippet, size_t snip_cap);
int tool_should_keep_search_snippet(const char *query, const char *search_snip, const char *hyd_snip);
int tool_parse_wikipedia_search(const char *json, const char *query, char *out_title, size_t title_cap, char *out_snippet, size_t snip_cap);
int tool_parse_ddg_instant_answer(const char *json, char *out_title, size_t title_cap, char *out_snippet, size_t snip_cap);

/* Anti-hallucination, deterministic age, distance, and Wikidata structured-fact helpers. */
typedef enum {
    WD_KIND_NONE = 0,
    WD_KIND_CEO,
    WD_KIND_FOUNDER,
    WD_KIND_POPULATION,
    WD_KIND_DOB,
    WD_KIND_CAPITAL,
    WD_KIND_OFFICEHOLDER
} wd_query_kind_t;

int tool_parse_iso_date(const char *s, int *out_y, int *out_m, int *out_d);
int tool_detect_future_year_query(const char *query, int today_y);
int tool_compute_age_from_text(
    const char *snippet,
    int today_y,
    int today_m,
    int today_d,
    int *out_age,
    char *out_dob,
    size_t out_dob_cap
);
int tool_parse_distance_query(const char *query, char *out_a, size_t a_cap, char *out_b, size_t b_cap);
double tool_haversine_km(double lat1, double lon1, double lat2, double lon2);
int tool_parse_wikidata_search(
    const char *json,
    const char *query,
    int kind,
    char *out_qid,
    size_t qid_cap,
    char *out_label,
    size_t label_cap
);
int tool_parse_wikidata_claims_qids(
    const char *json,
    const char *prop,
    int max_qids,
    char out_qids[][24],
    int *out_count
);
int tool_parse_wikidata_label(const char *json, const char *qid, char *out_label, size_t label_cap);
int tool_parse_wikidata_active_officeholder(const char *json, const char *prop, char *out_qid, size_t qid_cap);
int tool_parse_wikidata_dob(const char *json, char *out_iso_dob, size_t out_cap);
int tool_parse_wikidata_population(const char *json, int64_t *out_pop, int *out_year);

/* Phase A zero-key live capabilities & deterministic grounding helpers. */
int tool_has_hardware_ring_intent(const char *query);
int tool_match_stock_query(const char *query, char out_sym[16], char out_name[32]);
int tool_parse_yahoo_chart(
    const char *json,
    const char *fallback_sym,
    const char *fallback_name,
    const char *today,
    char *out_title,
    size_t title_cap,
    char *out_snippet,
    size_t snip_cap
);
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
);
int tool_classify_news_query(const char *query);
int tool_parse_rss_headlines(
    const char *xml,
    int max_items,
    char *out_title,
    size_t title_cap,
    char *out_snippet,
    size_t snip_cap
);
int tool_match_weather_query(const char *query, char *out_location, size_t loc_cap, int *out_want_aqi);
int tool_parse_open_meteo_aqi(
    const char *json,
    const char *location,
    char *out_title,
    size_t title_cap,
    char *out_snippet,
    size_t snip_cap
);
int tool_parse_open_meteo_aqi_ex(
    const char *json,
    const char *location,
    char *out_title,
    size_t title_cap,
    char *out_snippet,
    size_t snip_cap,
    char *out_widget,
    size_t widget_cap
);
int tool_parse_open_meteo_forecast_summary(
    const char *json,
    const char *location,
    int use_c,
    const char *query,
    char *out_title,
    size_t title_cap,
    char *out_snippet,
    size_t snip_cap
);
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
);
int tool_try_calendar_query(
    const char *query,
    int today_y,
    int today_m,
    int today_d,
    char *out_title,
    size_t title_cap,
    char *out_snippet,
    size_t snip_cap
);
int tool_match_holiday_query(
    const char *query,
    int today_y,
    int today_m,
    int today_d,
    char *out_name,
    size_t name_cap,
    int *out_year,
    char out_cc[4]
);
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
);
int tool_try_bill_split(
    const char *query,
    char *out_title,
    size_t title_cap,
    char *out_snippet,
    size_t snip_cap
);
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
);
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
);
int tool_expand_place_abbrevs(const char *query, char *out, size_t out_cap);
int tool_match_superlative_location_query(const char *query, char *out_expanded, size_t out_cap);
int tool_try_dev_util(
    const char *query,
    char *out_title,
    size_t title_cap,
    char *out_snippet,
    size_t snip_cap
);
int tool_match_officeholder_query(
    const char *query,
    char *out_country,
    size_t country_cap,
    char *out_qid,
    size_t qid_cap,
    const char **out_prop,
    const char **out_role
);

/* Zero-key live knowledge & utility router helpers (exported for unit tests). */
int tool_try_unit_convert(const char *query, char *out_title, size_t title_cap, char *out_snippet, size_t snip_cap);
int tool_preserve_search_intent(const char *prompt, const char *query, char *out, size_t out_cap);
int tool_match_crypto_query(const char *query, char out_sym[8], char out_name[24]);
int tool_parse_coinbase_spot(
    const char *json,
    const char *sym,
    const char *name,
    const char *today,
    char *out_title,
    size_t title_cap,
    char *out_snippet,
    size_t snip_cap
);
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
);
int tool_parse_fx_query(const char *query, double *out_amount, char out_base[4], char out_target[4]);
int tool_parse_erapi_rate(
    const char *json,
    const char *base,
    const char *target,
    double amount,
    char *out_title,
    size_t title_cap,
    char *out_snippet,
    size_t snip_cap
);
int tool_match_sports_query(const char *query, char out_sport[24], char out_league[16], char out_team[32]);
int tool_parse_espn_scoreboard(
    const char *json,
    const char *league_label,
    const char *team_filter,
    char *out_title,
    size_t title_cap,
    char *out_snippet,
    size_t snip_cap
);
int tool_is_hn_query(const char *query);
int tool_parse_hn_frontpage(const char *json, char *out_title, size_t title_cap, char *out_snippet, size_t snip_cap);
int tool_parse_dict_query(const char *query, char *out_term, size_t term_cap, int *out_slang_only);
int tool_parse_free_dictionary(const char *json, char *out_title, size_t title_cap, char *out_snippet, size_t snip_cap);
int tool_parse_urban_dictionary(const char *json, char *out_title, size_t title_cap, char *out_snippet, size_t snip_cap);
size_t tool_strip_markdown_links(const char *src, char *dst, size_t dst_cap);
int tool_parse_grokipedia_search(
    const char *json,
    const char *query,
    char *out_title,
    size_t title_cap,
    char *out_snippet,
    size_t snip_cap
);

/* MyMemory zero-key live translation helpers & prompt router. */
int tool_resolve_lang_code(const char *name_or_code, int allow_short_code, char out_code[12], char out_label[24]);
int tool_try_parse_translate_prompt(
    const char *prompt,
    char *out_text,
    size_t text_cap,
    char *out_src,
    size_t src_cap,
    char *out_tgt,
    size_t tgt_cap
);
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
);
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
);

/* Rich media & recipe fast-path matchers & parsers (zero-key APIs). */
int tool_match_music_query(const char *query, char *out_term, size_t term_cap);
int tool_parse_itunes_music(
    const char *json,
    const char *query,
    char *out_title,
    size_t title_cap,
    char *out_snippet,
    size_t snip_cap,
    char *out_widget,
    size_t widget_cap
);
int tool_match_youtube_query(const char *query, char *out_term, size_t term_cap);
int tool_parse_youtube_html(
    const char *html,
    const char *query,
    char *out_title,
    size_t title_cap,
    char *out_snippet,
    size_t snip_cap,
    char *out_widget,
    size_t widget_cap
);
int tool_match_recipe_query(const char *query, char *out_dish, size_t dish_cap);
int tool_parse_mealdb_recipe(
    const char *json,
    char *out_title,
    size_t title_cap,
    char *out_snippet,
    size_t snip_cap,
    char *out_widget,
    size_t widget_cap
);
int tool_match_image_query(const char *query, char *out_term, size_t term_cap);
int tool_parse_wikimedia_images(
    const char *json,
    const char *query,
    char *out_title,
    size_t title_cap,
    char *out_snippet,
    size_t snip_cap,
    char *out_widget,
    size_t widget_cap
);
int tool_parse_wikipedia_pageimages(
    const char *json,
    const char *query,
    char *out_title,
    size_t title_cap,
    char *out_snippet,
    size_t snip_cap,
    char *out_widget,
    size_t widget_cap
);

/* Fast-path utility/API router for daemon.c (Stage 2C).
 * Handles unit conversions, bill split, letter count, dev utils, calendar,
 * translation, live news/crypto/FX/stocks/weather/holidays/officeholders,
 * superlative location expansion, music (iTunes), YouTube, recipes (TheMealDB),
 * images (Wikimedia), and flash_emmc static reference facts.
 * Returns 1 on match with outputs filled, 0 otherwise. */
int tool_is_release_date_fast_path(const char *query, int today_y);
int tool_try_fast_path_ex(const char *prompt, BiscuitFastPathResult *out);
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
);

/* Optional zero-RAM eMMC offline encyclopedia index (BFIX v1). */
int tool_set_flash_index(const char *path);
void tool_close_flash_index(void);
int tool_has_flash_index(void);
uint32_t tool_flash_index_entries(void);

/* Real general web search helpers & parsers (zero-key open web + optional API keys). */
int tool_strip_web_search_prefix(const char *prompt, char *out_query, size_t q_cap);
int tool_match_explicit_web_search(const char *prompt, char *out_query, size_t q_cap);
int tool_is_open_web_preferred_query(const char *query);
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
);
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
);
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
);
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
);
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
);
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
);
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
);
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
);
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
);
int tool_has_configured_web_search(void);
int tool_is_dynamic_web_fast_path(const char *query);
int tool_try_rng_prompt(
    const char *prompt,
    char *out_title,
    size_t title_cap,
    char *out_snippet,
    size_t snip_cap,
    char *out_direct,
    size_t direct_cap
);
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
);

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

/* Blood loopback pooled TLS 1.3 egress fetch gateway configuration.
 * Passing NULL clears explicit override (falling back to BISCUIT_FETCH_ADDR
 * env var or default "127.0.0.1:8083"). Empty string, "off", or "0" disables. */
void tool_set_fetch_addr(const char *host_port);
const char *tool_get_fetch_addr(void);

/* Minimal JSON helpers exported for daemon & tests. */
size_t biscuit_json_escape(const char *src, char *dst, size_t dst_cap);
int biscuit_json_get_str(const char *json, const char *key, char *out, size_t out_cap);
int biscuit_json_get_num(const char *json, const char *key, double *out);
int biscuit_json_get_bool(const char *json, const char *key, int *out);

#endif /* BISCUIT_TOOLS_H */
