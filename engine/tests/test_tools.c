/* Standalone unit & optional live smoke test suite for Phase A tool capabilities.
 * Compile & run:
 *   cc -O2 -std=c11 -Wall -Wextra -Werror -pthread -Iengine/src \
 *     engine/src/tools.c engine/tests/test_tools.c -o /tmp/test_tools -pthread -lm
 *   /tmp/test_tools          # deterministic unit tests
 *   /tmp/test_tools --live   # unit tests + live zero-key API verification
 */
#include "tools.h"
#include "flash_index.h"

#include <arpa/inet.h>
#include <assert.h>
#include <errno.h>
#include <math.h>
#include <netinet/in.h>
#include <pthread.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <unistd.h>

/* Stub for engine_read_thermals (normally in model.c) so test_tools links standalone. */
void engine_read_thermals(double *out_cpu_c, double *out_soc_c) {
    if (out_cpu_c) *out_cpu_c = 42.5;
    if (out_soc_c) *out_soc_c = 41.0;
}

static void test_hardware_ring_guard(void) {
    assert(tool_has_hardware_ring_intent("set the ring green if BTC is up") == 1);
    assert(tool_has_hardware_ring_intent("turn the ring red if NVDA drops") == 1);
    assert(tool_has_hardware_ring_intent("flash the led blue when rain") == 1);
    assert(tool_has_hardware_ring_intent("change ring color to purple") == 1);
    assert(tool_has_hardware_ring_intent("make the light warm white") == 1);
    assert(tool_has_hardware_ring_intent("check device status and weather") == 1);

    assert(tool_has_hardware_ring_intent("BTC price today") == 0);
    assert(tool_has_hardware_ring_intent("NVDA stock price") == 0);
    assert(tool_has_hardware_ring_intent("Lord of the Rings") == 0);
    assert(tool_has_hardware_ring_intent("boxing ring size") == 0);
    assert(tool_has_hardware_ring_intent("what is in the news") == 0);

    /* Ensure tool_try_fast_path obeys the guard even for BTC/NVDA/bill-split/convert. */
    char t[32], q[160], s[32], ti[160], sn[512];
    assert(tool_try_fast_path("set the ring green if BTC is up",
                              t, sizeof(t), q, sizeof(q), s, sizeof(s), ti, sizeof(ti), sn, sizeof(sn)) == 0);
    assert(tool_try_fast_path("turn the ring red and split $100 4 ways with 20% tip",
                              t, sizeof(t), q, sizeof(q), s, sizeof(s), ti, sizeof(ti), sn, sizeof(sn)) == 0);
    assert(tool_try_fast_path("set the LED yellow if 255 to hex is 0xFF",
                              t, sizeof(t), q, sizeof(q), s, sizeof(s), ti, sizeof(ti), sn, sizeof(sn)) == 0);
    assert(tool_try_fast_path("tallest building in los angeles and set the ring blue",
                              t, sizeof(t), q, sizeof(q), s, sizeof(s), ti, sizeof(ti), sn, sizeof(sn)) == 0);
    printf("PASS: test_hardware_ring_guard\n");
}

static void test_stocks_and_yahoo_parser(void) {
    char sym[16], name[32];

    assert(tool_match_stock_query("NVDA stock price", sym, name) == 1 && strcmp(sym, "NVDA") == 0);
    assert(tool_match_stock_query("Nvidia stock price", sym, name) == 1 && strcmp(sym, "NVDA") == 0);
    assert(tool_match_stock_query("Apple share price", sym, name) == 1 && strcmp(sym, "AAPL") == 0);
    assert(tool_match_stock_query("what is $MSFT trading at", sym, name) == 1 && strcmp(sym, "MSFT") == 0);
    assert(tool_match_stock_query("$BRK.B", sym, name) == 1 && strcmp(sym, "BRK-B") == 0);
    assert(tool_match_stock_query("S&P 500 today", sym, name) == 1 && strcmp(sym, "^GSPC") == 0);
    assert(tool_match_stock_query("SPY ETF price", sym, name) == 1 && strcmp(sym, "SPY") == 0);
    assert(tool_match_stock_query("Nasdaq today", sym, name) == 1 && strcmp(sym, "^IXIC") == 0);
    assert(tool_match_stock_query("QQQ price", sym, name) == 1 && strcmp(sym, "QQQ") == 0);
    assert(tool_match_stock_query("Dow Jones today", sym, name) == 1 && strcmp(sym, "^DJI") == 0);
    assert(tool_match_stock_query("GLD etf price", sym, name) == 1 && strcmp(sym, "GLD") == 0);
    assert(tool_match_stock_query("SOFI stock price", sym, name) == 1 && strcmp(sym, "SOFI") == 0);
    assert(tool_match_stock_query("how is Tesla trading", sym, name) == 1 && strcmp(sym, "TSLA") == 0);

    /* Negative cases: no hijacking of everyday English, crypto, FX, or dollar amounts. */
    assert(tool_match_stock_query("what is an apple", sym, name) == 0);
    assert(tool_match_stock_query("founder of Apple", sym, name) == 0);
    assert(tool_match_stock_query("split $100 4 ways with 20% tip", sym, name) == 0);
    assert(tool_match_stock_query("Bitcoin price", sym, name) == 0);
    assert(tool_match_stock_query("BTC price", sym, name) == 0);
    assert(tool_match_stock_query("$BTC price", sym, name) == 0);
    assert(tool_match_stock_query("100 USD to EUR", sym, name) == 0);
    assert(tool_match_stock_query("price of milk", sym, name) == 0);

    char title[128], snip[512];
    const char *yahoo_neg =
        "{\"chart\":{\"result\":[{\"meta\":{\"currency\":\"USD\",\"symbol\":\"NVDA\","
        "\"regularMarketPrice\":140.11,\"regularMarketChangePercent\":-1.227,"
        "\"chartPreviousClose\":141.85,\"shortName\":\"NVIDIA Corporation\","
        "\"marketState\":\"POST\"}}],\"error\":null}}";
    assert(tool_parse_yahoo_chart(yahoo_neg, "NVDA", "Nvidia", "2026-12-30",
                                  title, sizeof(title), snip, sizeof(snip)) == 0);
    assert(strcmp(title, "NVIDIA Corporation (NVDA)") == 0);
    assert(strstr(snip, "$140.11 USD") != NULL);
    assert(strstr(snip, "-$1.74") != NULL);
    assert(strstr(snip, "-1.23%") != NULL);
    assert(strstr(snip, "[POST]") != NULL);

    /* Fallback pct calculation when regularMarketChangePercent is omitted. */
    const char *yahoo_pos =
        "{\"chart\":{\"result\":[{\"meta\":{\"currency\":\"USD\",\"symbol\":\"SPY\","
        "\"regularMarketPrice\":605.00,\"chartPreviousClose\":600.00,"
        "\"longName\":\"SPDR S&P 500 ETF Trust\"}}],\"error\":null}}";
    assert(tool_parse_yahoo_chart(yahoo_pos, "SPY", "SPY", "2026-12-30",
                                  title, sizeof(title), snip, sizeof(snip)) == 0);
    assert(strstr(snip, "+$5.00") != NULL);
    assert(strstr(snip, "+0.83%") != NULL);

    /* Invalid payload rejected. */
    assert(tool_parse_yahoo_chart("{\"chart\":{\"result\":null}}", "X", "X", "2026-12-30",
                                  title, sizeof(title), snip, sizeof(snip)) != 0);

    /* Index omits '$' and 'USD'. */
    const char *yahoo_idx =
        "{\"chart\":{\"result\":[{\"meta\":{\"currency\":\"USD\",\"symbol\":\"^GSPC\","
        "\"instrumentType\":\"INDEX\",\"regularMarketPrice\":7393.40,"
        "\"regularMarketChangePercent\":-0.345,\"chartPreviousClose\":7418.97,"
        "\"shortName\":\"S&P 500\"}}],\"error\":null}}";
    assert(tool_parse_yahoo_chart(yahoo_idx, "^GSPC", "S&P 500", "2026-12-30",
                                  title, sizeof(title), snip, sizeof(snip)) == 0);
    assert(strstr(snip, "7,393.40") != NULL && strstr(snip, "$") == NULL && strstr(snip, "USD") == NULL);
    printf("PASS: test_stocks_and_yahoo_parser\n");
}

static void test_news_rss_parser(void) {
    assert(tool_classify_news_query("what's in the news") == 1);
    assert(tool_classify_news_query("latest news") == 1);
    assert(tool_classify_news_query("world news") == 1);
    assert(tool_classify_news_query("headlines today") == 1);
    assert(tool_classify_news_query("tech news") == 2);
    assert(tool_classify_news_query("hacker news") == 2);
    assert(tool_classify_news_query("ars technica headlines") == 2);
    assert(tool_classify_news_query("weather in Seattle") == 0);

    const char *xml =
        "<?xml version=\"1.0\"?><rss><channel>"
        "<title><![CDATA[BBC News]]></title>"
        "<image><title>Should Be Skipped</title></image>"
        "<item><title><![CDATA[Headline One &amp; More]]></title></item>"
        "<item><title>Second &#39;Quoted&#39; &quot;Title&quot; &lt;Test&gt;</title></item>"
        "<item><title>Third&apos;s &#8217;Dash&#8212;Test</title></item>"
        "<item><title>Fourth Item</title></item>"
        "<item><title>Fifth Should Not Appear</title></item>"
        "</channel></rss>";
    char title[128], snip[512];
    assert(tool_parse_rss_headlines(xml, 4, title, sizeof(title), snip, sizeof(snip)) == 0);
    assert(strstr(snip, "Should Be Skipped") == NULL);
    assert(strstr(snip, "1. Headline One & More") != NULL);
    assert(strstr(snip, "2. Second 'Quoted' \"Title\" <Test>") != NULL);
    assert(strstr(snip, "3. Third's 'Dash-Test") != NULL);
    assert(strstr(snip, "4. Fourth Item") != NULL);
    assert(strstr(snip, "Fifth Should Not Appear") == NULL);

    /* Atom <entry> fallback */
    const char *atom = "<feed><title>Feed</title><entry><title>Atom Story One</title></entry></feed>";
    assert(tool_parse_rss_headlines(atom, 4, title, sizeof(title), snip, sizeof(snip)) == 0);
    assert(strstr(snip, "1. Atom Story One") != NULL);

    assert(tool_parse_rss_headlines("<rss><channel><title>Empty</title></channel></rss>",
                                    4, title, sizeof(title), snip, sizeof(snip)) != 0);
    printf("PASS: test_news_rss_parser\n");
}

static void test_open_meteo_forecast_and_aqi(void) {
    char loc[96];
    int aqi = 0;

    assert(tool_match_weather_query("air quality in LA", loc, sizeof(loc), &aqi) == 1 &&
           aqi == 1 && strcasecmp(loc, "Los Angeles") == 0);
    assert(tool_match_weather_query("AQI in Delhi", loc, sizeof(loc), &aqi) == 1 &&
           aqi == 1 && strcasecmp(loc, "Delhi") == 0);
    assert(tool_match_weather_query("5 day forecast in Seattle", loc, sizeof(loc), &aqi) == 1 &&
           aqi == 0 && strcasecmp(loc, "Seattle") == 0);
    assert(tool_match_weather_query("weather in Tokyo tomorrow", loc, sizeof(loc), &aqi) == 1 &&
           aqi == 0 && strcasecmp(loc, "Tokyo") == 0);
    assert(tool_match_weather_query("when is sunset in NYC", loc, sizeof(loc), &aqi) == 1 &&
           aqi == 0 && strcasecmp(loc, "New York") == 0);
    assert(tool_match_weather_query("UV index in Miami", loc, sizeof(loc), &aqi) == 1 &&
           aqi == 0 && strcasecmp(loc, "Miami") == 0);

    /* Plain current weather must NOT be hijacked (keeps LLM native get_weather path intact). */
    assert(tool_match_weather_query("weather in Tokyo", loc, sizeof(loc), &aqi) == 0);

    char title[128], snip[512];
    const char *aqi_json = "{\"current\":{\"us_aqi\":67,\"pm2_5\":18.5,\"pm10\":25.2}}";
    assert(tool_parse_open_meteo_aqi(aqi_json, "Los Angeles", title, sizeof(title), snip, sizeof(snip)) == 0);
    assert(strstr(snip, "US AQI 67 (Moderate)") != NULL);
    assert(strstr(snip, "PM2.5 18.5") != NULL);

    const char *fc_json =
        "{\"daily\":{"
        "\"time\":[\"2026-12-29\",\"2026-12-30\",\"2026-12-31\",\"2027-01-01\",\"2027-01-02\"],"
        "\"temperature_2m_max\":[10.0,8.2,6.4,7.0,5.6],"
        "\"temperature_2m_min\":[5.3,3.1,2.6,1.8,1.3],"
        "\"precipitation_probability_max\":[85,42,31,9,53],"
        "\"uv_index_max\":[1.4,2.1,2.5,3.2,1.8],"
        "\"sunrise\":[\"2026-12-29T07:57\",\"2026-12-30T07:57\",\"2026-12-31T07:57\",\"2027-01-01T07:57\",\"2027-01-02T07:57\"],"
        "\"sunset\":[\"2026-12-29T16:26\",\"2026-12-30T16:27\",\"2026-12-31T16:28\",\"2027-01-01T16:29\",\"2027-01-02T16:30\"]"
        "}}";
    assert(tool_parse_open_meteo_forecast_summary(fc_json, "Seattle", 0, "5 day forecast",
                                                  title, sizeof(title), snip, sizeof(snip)) == 0);
    assert(strstr(snip, "12-29:") != NULL && strstr(snip, "01-02:") != NULL && strstr(snip, "F") != NULL);
    assert(strstr(snip, "Sun 07:57-16:26") != NULL);

    assert(tool_parse_open_meteo_forecast_summary(fc_json, "Seattle", 1, "weather tomorrow",
                                                  title, sizeof(title), snip, sizeof(snip)) == 0);
    assert(strstr(snip, "2026-12-30") != NULL && strstr(snip, "High 8C") != NULL && strstr(snip, "Low 3C") != NULL);

    assert(tool_parse_open_meteo_forecast_summary(fc_json, "Seattle", 0, "when is sunset",
                                                  title, sizeof(title), snip, sizeof(snip)) == 0);
    assert(strstr(snip, "Sunrise 07:57, Sunset 16:26") != NULL);

    assert(tool_parse_open_meteo_forecast_summary(fc_json, "Seattle", 0, "UV index",
                                                  title, sizeof(title), snip, sizeof(snip)) == 0);
    assert(strstr(snip, "1.4 (Low)") != NULL);
    printf("PASS: test_open_meteo_forecast_and_aqi\n");
}

static void test_calendar_and_holidays(void) {
    char title[128], snip[512];

    assert(tool_try_calendar_query("what day of the week is July 4 2027", 2026, 12, 30,
                                   title, sizeof(title), snip, sizeof(snip)) == 1);
    assert(strstr(snip, "Sunday") != NULL);

    assert(tool_try_calendar_query("what day was Jan 1 2000", 2026, 12, 30,
                                   title, sizeof(title), snip, sizeof(snip)) == 1);
    assert(strstr(snip, "Saturday") != NULL);

    assert(tool_try_calendar_query("what day is 2026-12-30", 2026, 12, 30,
                                   title, sizeof(title), snip, sizeof(snip)) == 1);
    assert(strstr(snip, "Wednesday") != NULL);

    assert(tool_try_calendar_query("how many days until New Year", 2026, 12, 30,
                                   title, sizeof(title), snip, sizeof(snip)) == 1);
    assert(strstr(snip, "2 days until New Year") != NULL);

    assert(tool_try_calendar_query("how many days until Christmas", 2026, 12, 30,
                                   title, sizeof(title), snip, sizeof(snip)) == 1);
    assert(strstr(snip, "360 days until Christmas") != NULL);

    assert(tool_try_calendar_query("how many days until Halloween", 2026, 12, 30,
                                   title, sizeof(title), snip, sizeof(snip)) == 1);
    assert(strstr(snip, "305 days until Halloween") != NULL);

    assert(tool_try_calendar_query("days until July 4 2027", 2026, 12, 30,
                                   title, sizeof(title), snip, sizeof(snip)) == 1);
    assert(strstr(snip, "186 days") != NULL);

    assert(tool_try_calendar_query("days until Thanksgiving 2027", 2026, 12, 30,
                                   title, sizeof(title), snip, sizeof(snip)) == 1);
    assert(strstr(snip, "November 25, 2027") != NULL);

    /* Holiday matcher + Nager.Date JSON parser */
    char hname[64], cc[4];
    int yr = 0;
    assert(tool_match_holiday_query("when is Thanksgiving 2026", 2026, 1, 1,
                                    hname, sizeof(hname), &yr, cc) == 1);
    assert(yr == 2026 && strcmp(cc, "US") == 0 && strcmp(hname, "Thanksgiving") == 0);
    assert(tool_match_holiday_query("when is Boxing Day in UK", 2026, 1, 1,
                                    hname, sizeof(hname), &yr, cc) == 1);
    assert(strcmp(cc, "GB") == 0 && strcmp(hname, "Boxing Day") == 0);

    const char *nager =
        "[{\"date\":\"2026-11-26\",\"localName\":\"Thanksgiving Day\",\"name\":\"Thanksgiving Day\",\"countryCode\":\"US\"},"
        "{\"date\":\"2026-12-25\",\"localName\":\"Christmas Day\",\"name\":\"Christmas Day\",\"countryCode\":\"US\"}]";
    assert(tool_parse_nager_holidays(nager, "Thanksgiving", 2026, "US", 2026, 11, 20,
                                     title, sizeof(title), snip, sizeof(snip)) == 0);
    assert(strstr(snip, "Thursday, November 26, 2026") != NULL);
    assert(strstr(snip, "6 days away") != NULL);
    printf("PASS: test_calendar_and_holidays\n");
}

static void test_wikidata_officeholder_filtering(void) {
    /* CRITICAL: stale 'preferred' claim WITH P582 end time MUST lose to active 'normal' claim! */
    const char *claims_json =
        "{\"claims\":{\"P35\":["
        "{\"rank\":\"preferred\",\"mainsnak\":{\"snaktype\":\"value\",\"datavalue\":{\"value\":{\"id\":\"Q6279\"}}},"
        "\"qualifiers\":{\"P580\":[{\"datavalue\":{\"value\":{\"time\":\"+2021-01-20T00:00:00Z\"}}}],"
        "\"P582\":[{\"datavalue\":{\"value\":{\"time\":\"+2025-01-20T00:00:00Z\"}}}]}},"
        "{\"rank\":\"deprecated\",\"mainsnak\":{\"snaktype\":\"value\",\"datavalue\":{\"value\":{\"id\":\"Q76\"}}}},"
        "{\"rank\":\"normal\",\"mainsnak\":{\"snaktype\":\"value\",\"datavalue\":{\"value\":{\"id\":\"Q22686\"}}},"
        "\"qualifiers\":{\"P580\":[{\"datavalue\":{\"value\":{\"time\":\"+2025-01-20T00:00:00Z\"}}}]}}"
        "]}}";
    char qid[24];
    assert(tool_parse_wikidata_active_officeholder(claims_json, "P35", qid, sizeof(qid)) == 0);
    assert(strcmp(qid, "Q22686") == 0);

    /* Multiple active claims: pick latest P580 start time. */
    const char *multi_active =
        "{\"claims\":{\"P6\":["
        "{\"rank\":\"normal\",\"mainsnak\":{\"snaktype\":\"value\",\"datavalue\":{\"value\":{\"id\":\"Q111\"}}},"
        "\"qualifiers\":{\"P580\":[{\"datavalue\":{\"value\":{\"time\":\"+2020-01-01T00:00:00Z\"}}}]}},"
        "{\"rank\":\"normal\",\"mainsnak\":{\"snaktype\":\"value\",\"datavalue\":{\"value\":{\"id\":\"Q222\"}}},"
        "\"qualifiers\":{\"P580\":[{\"datavalue\":{\"value\":{\"time\":\"+2025-03-14T00:00:00Z\"}}}]}}"
        "]}}";
    assert(tool_parse_wikidata_active_officeholder(multi_active, "P6", qid, sizeof(qid)) == 0);
    assert(strcmp(qid, "Q222") == 0);

    /* Officeholder query matcher */
    char ctry[96];
    const char *prop = NULL, *role = NULL;
    assert(tool_match_officeholder_query("who is the current president of the US",
                                         ctry, sizeof(ctry), qid, sizeof(qid), &prop, &role) == 1);
    assert(strcmp(ctry, "United States") == 0 && strcmp(qid, "Q30") == 0 && strcmp(prop, "P35") == 0);
    assert(tool_match_officeholder_query("who is the prime minister of the UK?",
                                         ctry, sizeof(ctry), qid, sizeof(qid), &prop, &role) == 1);
    assert(strcmp(ctry, "United Kingdom") == 0 && strcmp(qid, "Q145") == 0 && strcmp(prop, "P6") == 0);
    assert(tool_match_officeholder_query("who is the prime minister of Canada",
                                         ctry, sizeof(ctry), qid, sizeof(qid), &prop, &role) == 1);
    assert(strcmp(qid, "Q16") == 0 && strcmp(prop, "P6") == 0);
    assert(tool_match_officeholder_query("who is the president of Thailand",
                                         ctry, sizeof(ctry), qid, sizeof(qid), &prop, &role) == 1);
    assert(strcmp(ctry, "Thailand") == 0 && qid[0] == '\0');
    assert(tool_match_officeholder_query("president of Apple company",
                                         ctry, sizeof(ctry), qid, sizeof(qid), &prop, &role) == 0);
    assert(tool_match_officeholder_query("who is the king of pop",
                                         ctry, sizeof(ctry), qid, sizeof(qid), &prop, &role) == 0);
    assert(tool_match_officeholder_query("who is the king of the jungle",
                                         ctry, sizeof(ctry), qid, sizeof(qid), &prop, &role) == 0);
    assert(tool_match_officeholder_query("king of the north",
                                         ctry, sizeof(ctry), qid, sizeof(qid), &prop, &role) == 0);
    assert(tool_match_officeholder_query("queen of the south",
                                         ctry, sizeof(ctry), qid, sizeof(qid), &prop, &role) == 0);
    assert(tool_match_officeholder_query("who is the president of South Korea",
                                         ctry, sizeof(ctry), qid, sizeof(qid), &prop, &role) == 1);
    assert(strcmp(qid, "Q884") == 0);

    /* P0-3: Adjectival/prefix <country/demonym> <office> and for/in forms */
    assert(tool_match_officeholder_query("Who is the current US President?",
                                         ctry, sizeof(ctry), qid, sizeof(qid), &prop, &role) == 1);
    assert(strcmp(ctry, "United States") == 0 && strcmp(qid, "Q30") == 0 && strcmp(prop, "P35") == 0);
    assert(tool_match_officeholder_query("Who is the UK prime minister?",
                                         ctry, sizeof(ctry), qid, sizeof(qid), &prop, &role) == 1);
    assert(strcmp(qid, "Q145") == 0 && strcmp(prop, "P6") == 0);
    assert(tool_match_officeholder_query("current American president",
                                         ctry, sizeof(ctry), qid, sizeof(qid), &prop, &role) == 1);
    assert(strcmp(qid, "Q30") == 0 && strcmp(prop, "P35") == 0);
    assert(tool_match_officeholder_query("French president",
                                         ctry, sizeof(ctry), qid, sizeof(qid), &prop, &role) == 1);
    assert(strcmp(qid, "Q142") == 0 && strcmp(prop, "P35") == 0);
    assert(tool_match_officeholder_query("German chancellor",
                                         ctry, sizeof(ctry), qid, sizeof(qid), &prop, &role) == 1);
    assert(strcmp(qid, "Q183") == 0 && strcmp(prop, "P6") == 0);
    assert(tool_match_officeholder_query("Canadian prime minister",
                                         ctry, sizeof(ctry), qid, sizeof(qid), &prop, &role) == 1);
    assert(strcmp(qid, "Q16") == 0 && strcmp(prop, "P6") == 0);
    assert(tool_match_officeholder_query("Japanese prime minister",
                                         ctry, sizeof(ctry), qid, sizeof(qid), &prop, &role) == 1);
    assert(strcmp(qid, "Q17") == 0 && strcmp(prop, "P6") == 0);
    assert(tool_match_officeholder_query("Indian prime minister",
                                         ctry, sizeof(ctry), qid, sizeof(qid), &prop, &role) == 1);
    assert(strcmp(qid, "Q668") == 0 && strcmp(prop, "P6") == 0);
    assert(tool_match_officeholder_query("Chinese president",
                                         ctry, sizeof(ctry), qid, sizeof(qid), &prop, &role) == 1);
    assert(strcmp(qid, "Q148") == 0 && strcmp(prop, "P35") == 0);
    assert(tool_match_officeholder_query("Iranian president",
                                         ctry, sizeof(ctry), qid, sizeof(qid), &prop, &role) == 1);
    assert(strcmp(qid, "Q794") == 0 && strcmp(prop, "P35") == 0);
    assert(tool_match_officeholder_query("prime minister for Canada",
                                         ctry, sizeof(ctry), qid, sizeof(qid), &prop, &role) == 1);
    assert(strcmp(qid, "Q16") == 0 && strcmp(prop, "P6") == 0);
    assert(tool_match_officeholder_query("president in France",
                                         ctry, sizeof(ctry), qid, sizeof(qid), &prop, &role) == 1);
    assert(strcmp(qid, "Q142") == 0 && strcmp(prop, "P35") == 0);
    assert(tool_match_officeholder_query("Who was the first US president?",
                                         ctry, sizeof(ctry), qid, sizeof(qid), &prop, &role) == 0);
    assert(tool_match_officeholder_query("former US president",
                                         ctry, sizeof(ctry), qid, sizeof(qid), &prop, &role) == 0);

    /* Phase A regressions: entity 'the ' strip, sovereign scoring, stock share, weather, New Year's Eve */
    char ent[96];
    assert(tool_extract_entity_candidate("What is the capital of the United States?", ent, sizeof(ent)) == 0 &&
           strcasecmp(ent, "United States") == 0);
    assert(tool_extract_entity_candidate("What is the capital of the United Kingdom?", ent, sizeof(ent)) == 0 &&
           strcasecmp(ent, "United Kingdom") == 0);
    assert(tool_extract_entity_candidate("capital of the Czech Republic", ent, sizeof(ent)) == 0 &&
           strcasecmp(ent, "Czech Republic") == 0);
    assert(tool_extract_entity_candidate("capital of the Netherlands", ent, sizeof(ent)) == 0 &&
           strcasecmp(ent, "Netherlands") == 0);
    assert(tool_extract_entity_candidate("capital of the Philippines", ent, sizeof(ent)) == 0 &&
           strcasecmp(ent, "Philippines") == 0);

    const char *wd_us =
        "{\"search\":["
        "{\"id\":\"Q11703\",\"label\":\"United States Virgin Islands\",\"description\":\"unincorporated territory of the United States of America\"},"
        "{\"id\":\"Q30\",\"label\":\"United States\",\"description\":\"country located primarily in North America\"}"
        "]}";
    char wlabel[96];
    assert(tool_parse_wikidata_search(wd_us, "What is the capital of the United States?", 4,
                                      qid, sizeof(qid), wlabel, sizeof(wlabel)) == 0);
    assert(strcmp(qid, "Q30") == 0);

    char ssym[16], sname[32];
    assert(tool_match_stock_query("What is Apple's market share?", ssym, sname) == 0);
    assert(tool_match_stock_query("How do I share photos on iPhone?", ssym, sname) == 0);
    assert(tool_match_stock_query("How to share files with friends", ssym, sname) == 0);
    assert(tool_match_stock_query("market share of AMD", ssym, sname) == 0);
    assert(tool_match_stock_query("Apple share price", ssym, sname) == 1 && strcmp(ssym, "AAPL") == 0);

    char wloc[96];
    int waqi = 0;
    assert(tool_match_weather_query("forecast for the economy in 2026", wloc, sizeof(wloc), &waqi) == 0);
    assert(tool_match_weather_query("sales forecast for Q4", wloc, sizeof(wloc), &waqi) == 0);
    assert(tool_match_weather_query("weather forecast for rain", wloc, sizeof(wloc), &waqi) == 0);
    assert(tool_match_weather_query("air quality in 2026", wloc, sizeof(wloc), &waqi) == 0);
    assert(tool_match_weather_query("weather forecast in Seattle", wloc, sizeof(wloc), &waqi) == 1);

    char hn2[64], cc2[4];
    int yr2 = 0;
    assert(tool_match_holiday_query("When is New Year's Eve?", 2026, 12, 30, hn2, sizeof(hn2), &yr2, cc2) == 1);
    assert(strcmp(hn2, "New Year's Eve") == 0);
    assert(tool_match_holiday_query("When is New Years Eve?", 2026, 12, 30, hn2, sizeof(hn2), &yr2, cc2) == 1);
    assert(strcmp(hn2, "New Year's Eve") == 0);

    /* Grokipedia qualifier/superlative guard: Getty Building lacks 'tallest' and MUST NOT win. */
    const char *grok_la =
        "{\"results\":["
        "{\"title\":\"List of tallest buildings in Los Angeles\",\"snippet\":\"The list of tallest buildings in Los Angeles ranks the high-rise structures within the City of Los Angeles.\"},"
        "{\"title\":\"Getty Building (Los Angeles)\",\"snippet\":\"The Getty Building is a 22-story modernist office tower in Mid-Wilshire, Los Angeles.\"}"
        "]}";
    char gtitle[160], gsnip[512];
    assert(tool_parse_grokipedia_search(grok_la, "tallest building in los angeles",
                                        gtitle, sizeof(gtitle), gsnip, sizeof(gsnip)) == 0);
    assert(strcmp(gtitle, "List of tallest buildings in Los Angeles") == 0);
    const char *grok_getty_only =
        "{\"results\":["
        "{\"title\":\"Getty Building (Los Angeles)\",\"snippet\":\"The Getty Building is a 22-story modernist office tower in Mid-Wilshire, Los Angeles.\"}"
        "]}";
    assert(tool_parse_grokipedia_search(grok_getty_only, "tallest building in los angeles",
                                        gtitle, sizeof(gtitle), gsnip, sizeof(gsnip)) != 0);
    printf("PASS: test_wikidata_officeholder_filtering\n");
}

static void test_bill_split_and_dev_utils(void) {
    char title[128], snip[512];

    assert(tool_try_bill_split("split $100 4 ways with 20% tip", title, sizeof(title), snip, sizeof(snip)) == 1);
    assert(strstr(snip, "Subtotal: $100.00") != NULL);
    assert(strstr(snip, "Tip (20%): $20.00") != NULL);
    assert(strstr(snip, "Total: $120.00") != NULL);
    assert(strstr(snip, "Per person (4): $30.00") != NULL);

    assert(tool_try_bill_split("split a $84.50 bill between 5 people with 18% tip",
                               title, sizeof(title), snip, sizeof(snip)) == 1);
    assert(strstr(snip, "Total: $99.71") != NULL);
    assert(strstr(snip, "Per person (5): $19.94") != NULL);

    assert(tool_try_bill_split("split $90 between 3", title, sizeof(title), snip, sizeof(snip)) == 1);
    assert(strstr(snip, "Per person (3): $30.00") != NULL);

    assert(tool_try_bill_split("20% tip on $65", title, sizeof(title), snip, sizeof(snip)) == 1);
    assert(strstr(snip, "Tip (20%): $13.00") != NULL && strstr(snip, "Total: $78.00") != NULL);

    assert(tool_try_bill_split("split the firewood", title, sizeof(title), snip, sizeof(snip)) == 0);
    assert(tool_try_bill_split("tip of the iceberg", title, sizeof(title), snip, sizeof(snip)) == 0);
    assert(tool_try_bill_split("How do I split a group of 4 people into teams?", title, sizeof(title), snip, sizeof(snip)) == 0);
    assert(tool_try_bill_split("Split 2 chapters among 3 students", title, sizeof(title), snip, sizeof(snip)) == 0);
    assert(tool_try_bill_split("Split $185 4 ways with 18% tip", title, sizeof(title), snip, sizeof(snip)) == 1);
    assert(strstr(snip, "$54.58") != NULL);

    /* Dev utilities */
    assert(tool_try_dev_util("convert 255 to hex", title, sizeof(title), snip, sizeof(snip)) == 1);
    assert(strstr(snip, "0xFF") != NULL);
    assert(tool_try_dev_util("convert 255 to binary", title, sizeof(title), snip, sizeof(snip)) == 1);
    assert(strstr(snip, "0b11111111") != NULL);
    assert(tool_try_dev_util("255 in octal", title, sizeof(title), snip, sizeof(snip)) == 1);
    assert(strstr(snip, "0o377") != NULL);
    assert(tool_try_dev_util("0xFF to decimal", title, sizeof(title), snip, sizeof(snip)) == 1);
    assert(strstr(snip, "255") != NULL);
    assert(tool_try_dev_util("0b1010 to hex", title, sizeof(title), snip, sizeof(snip)) == 1);
    assert(strstr(snip, "0xA") != NULL);

    assert(tool_try_dev_util("base64 encode hello world", title, sizeof(title), snip, sizeof(snip)) == 1);
    assert(strstr(snip, "aGVsbG8gd29ybGQ=") != NULL);
    assert(tool_try_dev_util("base64 decode aGVsbG8gd29ybGQ=", title, sizeof(title), snip, sizeof(snip)) == 1);
    assert(strstr(snip, "hello world") != NULL);

    assert(tool_try_dev_util("sha256 of abc", title, sizeof(title), snip, sizeof(snip)) == 1);
    assert(strstr(snip, "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad") != NULL);

    assert(tool_try_dev_util("convert 5 miles to km", title, sizeof(title), snip, sizeof(snip)) == 0);
    assert(tool_try_dev_util("255 to decimal", title, sizeof(title), snip, sizeof(snip)) == 0);
    assert(tool_try_dev_util("how to decode json", title, sizeof(title), snip, sizeof(snip)) == 0);
    assert(tool_try_dev_util("what is sha256 used for?", title, sizeof(title), snip, sizeof(snip)) == 0);
    assert(tool_try_dev_util("explain sha256 hashing", title, sizeof(title), snip, sizeof(snip)) == 0);
    assert(tool_try_dev_util("what is base64 encode used for?", title, sizeof(title), snip, sizeof(snip)) == 0);
    assert(tool_try_dev_util("how does sha256 work?", title, sizeof(title), snip, sizeof(snip)) == 0);
    assert(tool_try_dev_util("explain sha256 of \"abc\"", title, sizeof(title), snip, sizeof(snip)) == 1);

    /* Fast-path integration for 0ms local tools */
    char tool_n[32], q[160], src[32];
    assert(tool_try_fast_path("split $100 4 ways with 20% tip",
                              tool_n, sizeof(tool_n), q, sizeof(q), src, sizeof(src),
                              title, sizeof(title), snip, sizeof(snip)) == 1);
    assert(strcmp(tool_n, "calculate") == 0 && strcmp(src, "bill-split") == 0);
    assert(tool_try_fast_path("convert 255 to hex",
                              tool_n, sizeof(tool_n), q, sizeof(q), src, sizeof(src),
                              title, sizeof(title), snip, sizeof(snip)) == 1);
    assert(strcmp(tool_n, "calculate") == 0 && strcmp(src, "dev-util") == 0);
    assert(tool_try_fast_path("weather in Tokyo",
                              tool_n, sizeof(tool_n), q, sizeof(q), src, sizeof(src),
                              title, sizeof(title), snip, sizeof(snip)) == 0);
    printf("PASS: test_bill_split_and_dev_utils\n");
}

static void test_audit_regressions_p0_p1(void) {
    /* P0-1: release date / come out entity extraction, metadata scoring, stemming, meta-article penalty */
    char ent[160];
    assert(tool_extract_entity_candidate("Nokia 3310 release date", ent, sizeof(ent)) == 0 &&
           strcmp(ent, "Nokia 3310") == 0);
    assert(tool_extract_entity_candidate("when did nokia 3310 come out?", ent, sizeof(ent)) == 0 &&
           strcmp(ent, "Nokia 3310") == 0);
    assert(tool_extract_entity_candidate("iPhone 18 Pro release date", ent, sizeof(ent)) == 0 &&
           strcmp(ent, "iPhone 18 Pro") == 0);
    assert(tool_extract_entity_candidate("iphone 18 pro release date", ent, sizeof(ent)) == 0 &&
           strcmp(ent, "iPhone 18 Pro") == 0);
    assert(tool_extract_entity_candidate("iPhone 18 Pro specs", ent, sizeof(ent)) == 0 &&
           strcmp(ent, "iPhone 18 Pro") == 0);
    assert(tool_extract_entity_candidate("iPhone 18 Pro price", ent, sizeof(ent)) == 0 &&
           strcmp(ent, "iPhone 18 Pro") == 0);
    assert(tool_extract_entity_candidate("when was Nokia 3310 launched?", ent, sizeof(ent)) == 0 &&
           strcmp(ent, "Nokia 3310") == 0);

    char title[160], snip[512];
    const char *wiki_nokia =
        "{\"query\":{\"search\":["
        "{\"title\":\"Nokia 3310\",\"snippet\":\"The Nokia 3310 is a GSM mobile phone announced on September 1, 2000.\"}"
        "]}}";
    assert(tool_parse_wikipedia_search(wiki_nokia, "Nokia 3310 release date",
                                       title, sizeof(title), snip, sizeof(snip)) == 0);
    assert(strcmp(title, "Nokia 3310") == 0);

    const char *wiki_stem =
        "{\"query\":{\"search\":["
        "{\"title\":\"iPhone 18 Pro\",\"snippet\":\"The iPhone 18 Pro was released on September 9, 2026.\"}"
        "]}}";
    assert(tool_parse_wikipedia_search(wiki_stem, "iPhone 18 Pro release date",
                                       title, sizeof(title), snip, sizeof(snip)) == 0);
    assert(strcmp(title, "iPhone 18 Pro") == 0);

    /* Generic meta-article title "Release Date" rejected for named entity query */
    const char *grok_meta =
        "{\"results\":["
        "{\"title\":\"Release Date\",\"snippet\":\"A release date is when an iPhone 18 Pro or product becomes available in 2026.\"}"
        "]}";
    assert(tool_parse_grokipedia_search(grok_meta, "iPhone 18 Pro release date",
                                        title, sizeof(title), snip, sizeof(snip)) != 0);

    /* P0-2: Reject truncated / dangling / digitless Grokipedia fragments */
    const char *grok_trunc =
        "{\"results\":["
        "{\"title\":\"Empire State Building\",\"snippet\":\"The Empire State Building is a 102-story Art Deco skyscraper in Midtown Manhattan, incorporating\"}"
        "]}";
    assert(tool_parse_grokipedia_search(grok_trunc, "Empire State Building height",
                                        title, sizeof(title), snip, sizeof(snip)) != 0);
    const char *grok_nodigit =
        "{\"results\":["
        "{\"title\":\"Empire State Building\",\"snippet\":\"The Empire State Building is a famous skyscraper located in Midtown Manhattan, New York City.\"}"
        "]}";
    assert(tool_parse_grokipedia_search(grok_nodigit, "Empire State Building height",
                                        title, sizeof(title), snip, sizeof(snip)) != 0);
    const char *grok_nokia_noyear =
        "{\"results\":["
        "{\"title\":\"Nokia 3310\",\"snippet\":\"The Nokia 3310 is a durable GSM mobile phone widely praised for its battery life.\"}"
        "]}";
    assert(tool_parse_grokipedia_search(grok_nokia_noyear, "Nokia 3310 release date",
                                        title, sizeof(title), snip, sizeof(snip)) != 0);
    const char *grok_good_esb =
        "{\"results\":["
        "{\"title\":\"Empire State Building\",\"snippet\":\"The Empire State Building is a 102-story skyscraper in Midtown Manhattan, New York City, standing 1,250 ft (381 m) tall.\"}"
        "]}";
    assert(tool_parse_grokipedia_search(grok_good_esb, "Empire State Building height",
                                        title, sizeof(title), snip, sizeof(snip)) == 0);

    /* P1-5: Cross-turn entity-bleed guard in tool_preserve_search_intent */
    char rew[160];
    assert(tool_preserve_search_intent("iphone 18 pro release date", "Nokia 18 Pro release date",
                                       rew, sizeof(rew)) == 1);
    assert(strcasecmp(rew, "iphone 18 pro release date") == 0);
    assert(tool_preserve_search_intent("when did nokia 3310 come out?", "Nokia 3310 release date",
                                       rew, sizeof(rew)) == 0);
    assert(tool_preserve_search_intent("Who is the current US President?", "US president",
                                       rew, sizeof(rew)) == 0);
    assert(tool_preserve_search_intent("are you sure?", "Nokia 3310 release date",
                                       rew, sizeof(rew)) == 0);
    assert(tool_preserve_search_intent("tallest building in los angeles", "Empire State Building",
                                       rew, sizeof(rew)) == 1);
    assert(strcasecmp(rew, "tallest building in los angeles") == 0);

    /* Release-date fast-path matcher & guards */
    assert(tool_is_release_date_fast_path("when did nokia 3310 come out?", 2026) == 1);
    assert(tool_is_release_date_fast_path("iphone 18 pro release date", 2026) == 1);
    assert(tool_is_release_date_fast_path("when was PS5 launched?", 2026) == 1);
    assert(tool_is_release_date_fast_path("Nintendo Switch 2 release date", 2026) == 1);
    assert(tool_is_release_date_fast_path("when should I release my stress?", 2026) == 0);
    assert(tool_is_release_date_fast_path("what is a press release?", 2026) == 0);
    assert(tool_is_release_date_fast_path("set the ring red when iphone 18 pro comes out", 2026) == 0);
    assert(tool_is_release_date_fast_path("iPhone 20 release date in 2030", 2026) == 0);
    assert(tool_is_release_date_fast_path("when did I eat breakfast?", 2026) == 0);
    assert(tool_is_release_date_fast_path("when is Thanksgiving 2026", 2026) == 0);
    assert(tool_is_release_date_fast_path("when was Albert Einstein born?", 2026) == 0);

    printf("PASS: test_audit_regressions_p0_p1\n");
}

static void test_live_endpoints(void) {
    static const char *kPrompts[] = {
        "NVDA stock price",
        "S&P 500 today",
        "what's in the news",
        "tech news",
        "5 day forecast in Seattle",
        "air quality in LA",
        "when is sunset in NYC",
        "UV index in Miami",
        "when is Thanksgiving 2026",
        "When is New Year's Eve?",
        "who is the current president of the United States",
        "Who is the current US President?",
        "who is the prime minister of the UK",
        "who is the prime minister of Canada",
        "capital of Iran",
        "capital of Chile",
        "What is the capital of the United States?",
        "What is the capital of the United Kingdom?",
        "What is the capital of Poland?",
        "What is the capital of the Czech Republic?",
        "What is the population of Tokyo?",
        "Who is the CEO of AMD?",
        "tallest building in los angeles",
        "tallest building in new york",
        "when did nokia 3310 come out?",
        "iphone 18 pro release date",
        NULL
    };
    for (int i = 0; kPrompts[i]; i++) {
        char tool_n[32], q[160], src[32], title[160], snip[512];
        int ok = tool_try_fast_path(kPrompts[i], tool_n, sizeof(tool_n), q, sizeof(q),
                                    src, sizeof(src), title, sizeof(title), snip, sizeof(snip));
        printf("  LIVE [%s] -> ok=%d src=%s title=%s | %s\n",
               kPrompts[i], ok, src, title, snip);
        assert(ok == 1);
        if (strcasecmp(kPrompts[i], "when did nokia 3310 come out?") == 0) assert(strstr(snip, "2000") != NULL);
        if (strcasecmp(kPrompts[i], "iphone 18 pro release date") == 0) assert(strstr(snip, "2026") != NULL);
        if (strcasecmp(kPrompts[i], "When is New Year's Eve?") == 0) assert(strstr(snip, "December 31") != NULL);
        if (strcasecmp(kPrompts[i], "Who is the current US President?") == 0) {
            assert(strcmp(src, "wikidata") == 0 && strstr(snip, "Donald Trump") != NULL);
        }
        if (strcasecmp(kPrompts[i], "tallest building in los angeles") == 0) {
            assert(strstr(snip, "Wilshire Grand Center") != NULL);
        }
        if (strcasecmp(kPrompts[i], "tallest building in new york") == 0) {
            assert(strstr(snip, "One World Trade Center") != NULL);
        }
        if (strcasecmp(kPrompts[i], "capital of Iran") == 0) assert(strstr(snip, "Tehran") != NULL);
        if (strcasecmp(kPrompts[i], "capital of Chile") == 0) assert(strstr(snip, "Santiago") != NULL);
        if (strcasecmp(kPrompts[i], "What is the capital of the United States?") == 0) assert(strstr(snip, "Washington") != NULL);
        if (strcasecmp(kPrompts[i], "What is the capital of the United Kingdom?") == 0) assert(strstr(snip, "London") != NULL);
        if (strcasecmp(kPrompts[i], "What is the capital of Poland?") == 0) assert(strstr(snip, "Warsaw") != NULL);
        if (strcasecmp(kPrompts[i], "What is the capital of the Czech Republic?") == 0) assert(strstr(snip, "Prague") != NULL);
    }
    /* Live web_search checks for P0-1, P0-2, superlative ranking & qualifier guard */
    {
        char src[32], title[160], snip[512], err[128];
        int wrc = tool_web_search("Nokia 3310 release date", 3500,
                                  src, sizeof(src), title, sizeof(title), snip, sizeof(snip), err, sizeof(err));
        printf("  LIVE_SEARCH [Nokia 3310 release date] -> rc=%d src=%s title=%s | %s\n",
               wrc, src, title, snip);
        assert(wrc == 0 && strstr(snip, "2000") != NULL);

        src[0] = title[0] = snip[0] = err[0] = '\0';
        wrc = tool_web_search("iPhone 18 Pro release date", 3500,
                              src, sizeof(src), title, sizeof(title), snip, sizeof(snip), err, sizeof(err));
        printf("  LIVE_SEARCH [iPhone 18 Pro release date] -> rc=%d src=%s title=%s | %s\n",
               wrc, src, title, snip);
        assert(wrc == 0 && strstr(snip, "2026") != NULL);

        src[0] = title[0] = snip[0] = err[0] = '\0';
        wrc = tool_web_search("Empire State Building height", 3500,
                              src, sizeof(src), title, sizeof(title), snip, sizeof(snip), err, sizeof(err));
        printf("  LIVE_SEARCH [Empire State Building height] -> rc=%d src=%s title=%s | %s\n",
               wrc, src, title, snip);
        assert(wrc == 0 && (strstr(snip, "1,250") != NULL || strstr(snip, "1,454") != NULL));

        src[0] = title[0] = snip[0] = err[0] = '\0';
        wrc = tool_web_search("tallest building in los angeles", 3500,
                              src, sizeof(src), title, sizeof(title), snip, sizeof(snip), err, sizeof(err));
        printf("  LIVE_SEARCH [tallest building in los angeles] -> rc=%d src=%s title=%s | %s\n",
               wrc, src, title, snip);
        assert(wrc == 0 && strstr(snip, "Wilshire Grand Center") != NULL);

        src[0] = title[0] = snip[0] = err[0] = '\0';
        wrc = tool_web_search("tallest building in new york", 3500,
                              src, sizeof(src), title, sizeof(title), snip, sizeof(snip), err, sizeof(err));
        printf("  LIVE_SEARCH [tallest building in new york] -> rc=%d src=%s title=%s | %s\n",
               wrc, src, title, snip);
        assert(wrc == 0 && strstr(snip, "One World Trade Center") != NULL);

        src[0] = title[0] = snip[0] = err[0] = '\0';
        wrc = tool_web_search("most popular newspaper in the world", 3500,
                              src, sizeof(src), title, sizeof(title), snip, sizeof(snip), err, sizeof(err));
        printf("  LIVE_SEARCH [most popular newspaper in the world] -> rc=%d src=%s title=%s | %s\n",
               wrc, src, title, snip);
        assert(strstr(title, "Newspaper Today") == NULL && strstr(snip, "Newspaper Today") == NULL);
        assert(strstr(title, "Siti Nurhaliza") == NULL && strstr(title, "most-visited museums") == NULL);
    }
    printf("PASS: test_live_endpoints\n");
}

static void write_u16le(uint8_t *p, uint16_t v) {
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
}

static void write_u32le(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
    p[2] = (uint8_t)((v >> 16) & 0xFFu);
    p[3] = (uint8_t)((v >> 24) & 0xFFu);
}

static void write_u64le(uint8_t *p, uint64_t v) {
    write_u32le(p, (uint32_t)(v & 0xFFFFFFFFu));
    write_u32le(p + 4, (uint32_t)(v >> 32));
}

static size_t append_bfix_entry(uint8_t *dst, const char *key, const char *title, const char *snip) {
    size_t kl = strlen(key), tl = strlen(title), sl = strlen(snip);
    dst[0] = (uint8_t)kl;
    memcpy(dst + 1, key, kl);
    dst[1 + kl] = (uint8_t)tl;
    memcpy(dst + 2 + kl, title, tl);
    write_u16le(dst + 2 + kl + tl, (uint16_t)sl);
    memcpy(dst + 4 + kl + tl, snip, sl);
    return 4 + kl + tl + sl;
}

static void test_flash_index_core(void) {
    /* 1. Normalization */
    char norm[220];
    assert(flash_index_normalize_key("  The   Eiffel-Tower! ", norm, sizeof(norm)) > 0 &&
           strcmp(norm, "eiffel tower") == 0);
    assert(flash_index_normalize_key("A Tale of Two Cities", norm, sizeof(norm)) > 0 &&
           strcmp(norm, "tale of two cities") == 0);
    assert(flash_index_normalize_key("An Atom?", norm, sizeof(norm)) > 0 &&
           strcmp(norm, "atom") == 0);
    assert(flash_index_normalize_key("A", norm, sizeof(norm)) == 1 && strcmp(norm, "a") == 0);
    assert(flash_index_normalize_key("DNS", norm, sizeof(norm)) == 3 && strcmp(norm, "dns") == 0);
    assert(flash_index_normalize_key("TCP/IP", norm, sizeof(norm)) == 6 && strcmp(norm, "tcp ip") == 0);
    assert(flash_index_normalize_key("   !!!  ", norm, sizeof(norm)) == 0);

    /* 2. LZ4-block decompression: literals, extended literals, RLE overlap, non-overlap, malformed */
    uint8_t out[512];
    {
        /* Pure literals: "hello" */
        const uint8_t src[] = { 0x50, 'h', 'e', 'l', 'l', 'o' };
        assert(flash_index_lz4_decompress(src, sizeof(src), out, sizeof(out)) == 5);
        assert(memcmp(out, "hello", 5) == 0);
    }
    {
        /* Extended literal length: 15 + 5 = 20 'X' bytes */
        uint8_t src[22];
        src[0] = 0xF0;
        src[1] = 5;
        memset(src + 2, 'X', 20);
        assert(flash_index_lz4_decompress(src, sizeof(src), out, sizeof(out)) == 20);
        for (int i = 0; i < 20; i++) assert(out[i] == 'X');
    }
    {
        /* Overlapping RLE match: literal "A", offset=1, match_len = 15 + 10 + 4 = 29 -> 30 'A's */
        const uint8_t src[] = { 0x1F, 'A', 0x01, 0x00, 10 };
        assert(flash_index_lz4_decompress(src, sizeof(src), out, sizeof(out)) == 30);
        for (int i = 0; i < 30; i++) assert(out[i] == 'A');
    }
    {
        /* Non-overlapping match + trailing literals: "abcd" + copy(off=4, len=4) + "!" -> "abcdabcd!" */
        const uint8_t src[] = { 0x40, 'a', 'b', 'c', 'd', 0x04, 0x00, 0x10, '!' };
        assert(flash_index_lz4_decompress(src, sizeof(src), out, sizeof(out)) == 9);
        assert(memcmp(out, "abcdabcd!", 9) == 0);
    }
    {
        /* Empty */
        const uint8_t empty[1] = { 0 };
        assert(flash_index_lz4_decompress(empty, 0, out, sizeof(out)) == 0);
        /* Malformed: offset = 0 */
        const uint8_t bad_off0[] = { 0x10, 'A', 0x00, 0x00 };
        assert(flash_index_lz4_decompress(bad_off0, sizeof(bad_off0), out, sizeof(out)) == -1);
        /* Malformed: offset > dst_pos */
        const uint8_t bad_off[] = { 0x10, 'A', 0x05, 0x00 };
        assert(flash_index_lz4_decompress(bad_off, sizeof(bad_off), out, sizeof(out)) == -1);
        /* Malformed: truncated match offset */
        const uint8_t bad_trunc[] = { 0x10, 'A', 0x01 };
        assert(flash_index_lz4_decompress(bad_trunc, sizeof(bad_trunc), out, sizeof(out)) == -1);
        /* Malformed: output overflow */
        const uint8_t src_ov[] = { 0x50, 'h', 'e', 'l', 'l', 'o' };
        assert(flash_index_lz4_decompress(src_ov, sizeof(src_ov), out, 4) == -1);
    }

    /* 3. Strict timeless-fact guard */
    static const char *kReject[] = {
        "Who is the current US President?",
        "US President",
        "NVDA stock",
        "iPhone 18 Pro release date",
        "Seattle weather",
        "New Year's Eve",
        "Tokyo population",
        "What is the BTC price today?",
        "ETH price now",
        "100 USD to EUR",
        "translate hello to Spanish",
        "set the ring blue",
        "turn off the LED",
        "split $80 with 20% tip",
        "sha256 hello",
        "base64 encode test",
        "Who is the CEO of Apple?",
        "How old is Taylor Swift?",
        "Who is the king of Spain?",
        "Who is the queen of Denmark?",
        "Who is the prime minister of Canada?",
        "Who is the chancellor of Germany?",
        "Who is the governor of Texas?",
        "Who is the mayor of New York?",
        "Seattle AQI",
        "latest news",
        "Lakers score",
        "weather forecast tomorrow",
        "recent events yesterday",
        "event in 2024", "event in 2025", "event in 2026", "event in 2027",
        "event in 2028", "event in 2029", "event in 2030",
        "what is the net worth of Elon Musk",
        "when does the next movie come out",
        "when did it came out",
        "holiday schedule",
        NULL
    };
    for (int i = 0; kReject[i]; i++) {
        if (flash_index_query_is_static(kReject[i]) != 0) {
            fprintf(stderr, "FAIL: expected static=0 for '%s'\n", kReject[i]);
            assert(0);
        }
    }

    static const char *kAllow[] = {
        "telephone",
        "photosynthesis",
        "mercury",
        "dns",
        "mount everest",
        "sodium",
        "What is photosynthesis?",
        "What is the chemical symbol for sodium?",
        "Who invented the telephone?",
        "What is DNS?",
        "What is the speed of light?",
        "Who wrote 1984?",
        "What is osmosis?",
        "What is language?",
        "What is snow?",
        "What is methane?",
        "What is a string?",
        "What is knowledge?",
        "Who were the Vikings?",
        "What is binary search?",
        NULL
    };
    for (int i = 0; kAllow[i]; i++) {
        if (flash_index_query_is_static(kAllow[i]) != 1) {
            fprintf(stderr, "FAIL: expected static=1 for '%s'\n", kAllow[i]);
            assert(0);
        }
    }

    /* 4. Synthetic BFIX v1 file: LZ4 block + uncompressed block + forced hash collision across blocks */
    const char *tmp_path = "/tmp/test_biscuit_flash.bfix";
    uint8_t blk0_raw[256], blk1_raw[256];
    size_t b0_off0 = 0;
    size_t b0_len0 = append_bfix_entry(blk0_raw + b0_off0, "alpha", "Alpha", "First colliding test key.");
    size_t b0_off1 = b0_off0 + b0_len0;
    size_t b0_len1 = append_bfix_entry(blk0_raw + b0_off1, "sodium", "Sodium",
                                       "Sodium (symbol Na) is an alkali metal with atomic number 11.");
    size_t b0_raw_sz = b0_off1 + b0_len1;

    size_t b1_off0 = 0;
    size_t b1_len0 = append_bfix_entry(blk1_raw + b1_off0, "beta", "Beta", "Second colliding test key.");
    size_t b1_raw_sz = b1_len0;

    /* LZ4-encode block 0 as a single literal run (comp_size > raw_size? Wait: use a repetitive match
     * by adding a padding entry so block 0 is genuinely smaller when LZ4-compressed!). */
    const char *pad_snip = "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA";
    size_t b0_off2 = b0_raw_sz;
    size_t b0_len2 = append_bfix_entry(blk0_raw + b0_off2, "telephone", "Telephone", pad_snip);
    b0_raw_sz = b0_off2 + b0_len2;

    /* Compress block 0 cleanly: literals up to the 'A' run, then RLE match of offset=1! */
    uint8_t blk0_comp[512];
    size_t lit_prefix = b0_raw_sz - strlen(pad_snip) + 1; /* include first 'A' */
    size_t rem_As = strlen(pad_snip) - 1;
    size_t cpos = 0;
    blk0_comp[cpos++] = (uint8_t)((15u << 4) | 15u);
    {
        size_t x = lit_prefix - 15u;
        while (x >= 255u) { blk0_comp[cpos++] = 255; x -= 255u; }
        blk0_comp[cpos++] = (uint8_t)x;
    }
    memcpy(blk0_comp + cpos, blk0_raw, lit_prefix);
    cpos += lit_prefix;
    blk0_comp[cpos++] = 0x01; /* offset = 1 */
    blk0_comp[cpos++] = 0x00;
    {
        size_t x = (rem_As - 4u) - 15u;
        while (x >= 255u) { blk0_comp[cpos++] = 255; x -= 255u; }
        blk0_comp[cpos++] = (uint8_t)x;
    }
    assert(cpos < b0_raw_sz);

    /* Index records: force "alpha" and "beta" to share hash 0x1111111111111111ULL! */
    const uint64_t forced_hash = 0x1111111111111111ULL;
    const uint64_t sod_hash = flash_index_fnv1a64("sodium", 6);
    const uint64_t tel_hash = flash_index_fnv1a64("telephone", 9);

    typedef struct { uint64_t h; uint32_t blk; uint16_t off; uint16_t len; } irec_t;
    irec_t irecs[4] = {
        { forced_hash, 0, (uint16_t)b0_off0, (uint16_t)b0_len0 },
        { forced_hash, 1, (uint16_t)b1_off0, (uint16_t)b1_len0 },
        { sod_hash,    0, (uint16_t)b0_off1, (uint16_t)b0_len1 },
        { tel_hash,    0, (uint16_t)b0_off2, (uint16_t)b0_len2 },
    };
    /* Bubble-sort ascending by hash */
    for (int i = 0; i < 4; i++) {
        for (int j = i + 1; j < 4; j++) {
            if (irecs[j].h < irecs[i].h) {
                irec_t t = irecs[i]; irecs[i] = irecs[j]; irecs[j] = t;
            }
        }
    }

    uint64_t idx_off = 64;
    uint64_t btbl_off = idx_off + 4 * 16;
    uint64_t data_off = btbl_off + 2 * 16;

    uint8_t hdr[64];
    memset(hdr, 0, sizeof(hdr));
    memcpy(hdr, "BFIX", 4);
    write_u32le(hdr + 4, 1);
    write_u32le(hdr + 8, 0);
    write_u32le(hdr + 12, 4);
    write_u32le(hdr + 16, 2);
    write_u64le(hdr + 20, idx_off);
    write_u64le(hdr + 28, btbl_off);
    write_u64le(hdr + 36, data_off);
    write_u32le(hdr + 44, 16384);
    write_u32le(hdr + 48, flash_index_crc32(hdr, 48));

    FILE *f = fopen(tmp_path, "wb");
    assert(f != NULL);
    assert(fwrite(hdr, 1, 64, f) == 64);
    for (int i = 0; i < 4; i++) {
        uint8_t rec[16];
        write_u64le(rec, irecs[i].h);
        write_u32le(rec + 8, irecs[i].blk);
        write_u16le(rec + 12, irecs[i].off);
        write_u16le(rec + 14, irecs[i].len);
        assert(fwrite(rec, 1, 16, f) == 16);
    }
    uint8_t brec[16];
    write_u64le(brec, data_off);
    write_u32le(brec + 8, (uint32_t)cpos);
    write_u32le(brec + 12, (uint32_t)b0_raw_sz);
    assert(fwrite(brec, 1, 16, f) == 16);
    write_u64le(brec, data_off + cpos);
    write_u32le(brec + 8, (uint32_t)b1_raw_sz); /* uncompressed fallback! */
    write_u32le(brec + 12, (uint32_t)b1_raw_sz);
    assert(fwrite(brec, 1, 16, f) == 16);
    assert(fwrite(blk0_comp, 1, cpos, f) == cpos);
    assert(fwrite(blk1_raw, 1, b1_raw_sz, f) == b1_raw_sz);
    fclose(f);

    flash_index_t fi;
    assert(flash_index_open(&fi, tmp_path) == 0);
    assert(fi.num_entries == 4 && fi.num_blocks == 2);

    char title[128], snip[512];
    assert(flash_index_lookup(&fi, "The Sodium!", title, sizeof(title), snip, sizeof(snip)) == 0);
    assert(strcmp(title, "Sodium") == 0 && strstr(snip, "atomic number 11") != NULL);
    assert(flash_index_lookup(&fi, "telephone", title, sizeof(title), snip, sizeof(snip)) == 0);
    assert(strcmp(title, "Telephone") == 0 && strcmp(snip, pad_snip) == 0);
    assert(flash_index_lookup(&fi, "missing-entity", title, sizeof(title), snip, sizeof(snip)) != 0);
    flash_index_close(&fi);

    /* Corrupt CRC32 must fail open cleanly */
    hdr[48] ^= 0xFFu;
    f = fopen(tmp_path, "r+b");
    assert(f != NULL);
    assert(fwrite(hdr, 1, 64, f) == 64);
    fclose(f);
    assert(flash_index_open(&fi, tmp_path) != 0);

    /* Rewrite valid CRC32 + real hashes for colliding key verification via normal lookup */
    /* Actually test direct collision by using two distinct keys with same real hash? Even better:
     * verify tools.c integration with valid sodium entry! */
    hdr[48] ^= 0xFFu;
    f = fopen(tmp_path, "r+b");
    assert(f != NULL);
    assert(fwrite(hdr, 1, 64, f) == 64);
    fclose(f);

    assert(tool_set_flash_index(tmp_path) == 0);
    assert(tool_has_flash_index() == 1);
    assert(tool_flash_index_entries() == 4);
    char src[32], err[128];
    assert(tool_web_search("What is the chemical symbol for sodium?", 1000,
                           src, sizeof(src), title, sizeof(title), snip, sizeof(snip),
                           err, sizeof(err)) == 0);
    assert(strcmp(src, "flash_emmc") == 0 && strcmp(title, "Sodium") == 0 &&
           strstr(snip, "symbol Na") != NULL);
    tool_close_flash_index();
    assert(tool_has_flash_index() == 0);

    /* Verify actual cross-block hash-collision scan using two real blocks with same hash bucket
     * on a clean temporary file whose index records match beta's REAL hash alongside a decoy key! */
    {
        uint64_t beta_h = flash_index_fnv1a64("beta", 4);
        uint8_t cblk0[128], cblk1[128];
        size_t cl0 = append_bfix_entry(cblk0, "decoy", "Decoy", "Wrong key sharing bucket.");
        size_t cl1 = append_bfix_entry(cblk1, "beta", "Beta", "Real colliding winner.");
        uint64_t ci = 64, cb = ci + 32, cd = cb + 32;
        memset(hdr, 0, sizeof(hdr));
        memcpy(hdr, "BFIX", 4);
        write_u32le(hdr + 4, 1);
        write_u32le(hdr + 12, 2);
        write_u32le(hdr + 16, 2);
        write_u64le(hdr + 20, ci);
        write_u64le(hdr + 28, cb);
        write_u64le(hdr + 36, cd);
        write_u32le(hdr + 44, 16384);
        write_u32le(hdr + 48, flash_index_crc32(hdr, 48));

        f = fopen(tmp_path, "wb");
        assert(f != NULL);
        assert(fwrite(hdr, 1, 64, f) == 64);
        uint8_t rec[16];
        write_u64le(rec, beta_h); write_u32le(rec + 8, 0); write_u16le(rec + 12, 0); write_u16le(rec + 14, (uint16_t)cl0);
        assert(fwrite(rec, 1, 16, f) == 16);
        write_u64le(rec, beta_h); write_u32le(rec + 8, 1); write_u16le(rec + 12, 0); write_u16le(rec + 14, (uint16_t)cl1);
        assert(fwrite(rec, 1, 16, f) == 16);
        write_u64le(brec, cd); write_u32le(brec + 8, (uint32_t)cl0); write_u32le(brec + 12, (uint32_t)cl0);
        assert(fwrite(brec, 1, 16, f) == 16);
        write_u64le(brec, cd + cl0); write_u32le(brec + 8, (uint32_t)cl1); write_u32le(brec + 12, (uint32_t)cl1);
        assert(fwrite(brec, 1, 16, f) == 16);
        assert(fwrite(cblk0, 1, cl0, f) == cl0);
        assert(fwrite(cblk1, 1, cl1, f) == cl1);
        fclose(f);

        assert(flash_index_open(&fi, tmp_path) == 0);
        /* Searching "beta" must skip decoy in block 0, decompress block 1, and return Beta! */
        assert(flash_index_lookup(&fi, "beta", title, sizeof(title), snip, sizeof(snip)) == 0);
        assert(strcmp(title, "Beta") == 0 && strcmp(snip, "Real colliding winner.") == 0);
        /* Searching "gamma" hashed? Even better: "fake" won't match decoy either. */
        assert(flash_index_lookup(&fi, "gamma", title, sizeof(title), snip, sizeof(snip)) != 0);
        flash_index_close(&fi);
    }

    unlink(tmp_path);
    printf("PASS: test_flash_index_core\n");
}

static void test_flash_fast_path(void) {
    static const struct {
        const char *key;
        const char *title;
        const char *snip;
    } kEntries[] = {
        { "tungsten", "Tungsten", "Tungsten (symbol W) is a transition metal with atomic number 74 and standard atomic mass 183.84 u." },
        { "sodium", "Sodium", "Sodium (symbol Na) is an alkali metal with atomic number 11 and standard atomic mass 22.990 u." },
        { "water", "Water", "Pure water freezes at 0 C (32 F) and boils at 100 C (212 F) at 1 atm." },
        { "speed of light", "Speed of light", "The exact speed of light in a vacuum (c) is 299,792,458 meters per second." },
        { "planck constant", "Planck constant", "The exact Planck constant (h) is 6.62607015 x 10^-34 J*s." },
        { "telephone", "Telephone", "Alexander Graham Bell invented the practical telephone in 1876." },
        { "mount everest", "Mount Everest", "Mount Everest is Earth's highest mountain above sea level at 8,848.86 meters (29,031.7 ft)." },
        { "dns", "DNS", "DNS translates human-readable domain names into IP addresses." },
    };
    const int nent = (int)(sizeof(kEntries) / sizeof(kEntries[0]));
    const char *tmp_path = "/tmp/test_biscuit_flash_fp.bfix";

    uint8_t blk[4096];
    size_t bsz = 0;
    typedef struct { uint64_t h; uint32_t blk; uint16_t off; uint16_t len; } fp_irec_t;
    fp_irec_t irecs[16];
    for (int i = 0; i < nent; i++) {
        size_t off = bsz;
        size_t ln = append_bfix_entry(blk + off, kEntries[i].key, kEntries[i].title, kEntries[i].snip);
        bsz += ln;
        irecs[i].h = flash_index_fnv1a64(kEntries[i].key, strlen(kEntries[i].key));
        irecs[i].blk = 0;
        irecs[i].off = (uint16_t)off;
        irecs[i].len = (uint16_t)ln;
    }
    for (int i = 0; i < nent; i++) {
        for (int j = i + 1; j < nent; j++) {
            if (irecs[j].h < irecs[i].h) {
                fp_irec_t t = irecs[i]; irecs[i] = irecs[j]; irecs[j] = t;
            }
        }
    }

    uint64_t idx_off = 64;
    uint64_t btbl_off = idx_off + (uint64_t)nent * 16;
    uint64_t data_off = btbl_off + 16;
    uint8_t hdr[64];
    memset(hdr, 0, sizeof(hdr));
    memcpy(hdr, "BFIX", 4);
    write_u32le(hdr + 4, 1);
    write_u32le(hdr + 12, (uint32_t)nent);
    write_u32le(hdr + 16, 1);
    write_u64le(hdr + 20, idx_off);
    write_u64le(hdr + 28, btbl_off);
    write_u64le(hdr + 36, data_off);
    write_u32le(hdr + 44, 16384);
    write_u32le(hdr + 48, flash_index_crc32(hdr, 48));

    FILE *f = fopen(tmp_path, "wb");
    assert(f != NULL);
    assert(fwrite(hdr, 1, 64, f) == 64);
    for (int i = 0; i < nent; i++) {
        uint8_t rec[16];
        write_u64le(rec, irecs[i].h);
        write_u32le(rec + 8, irecs[i].blk);
        write_u16le(rec + 12, irecs[i].off);
        write_u16le(rec + 14, irecs[i].len);
        assert(fwrite(rec, 1, 16, f) == 16);
    }
    uint8_t brec[16];
    write_u64le(brec, data_off);
    write_u32le(brec + 8, (uint32_t)bsz);
    write_u32le(brec + 12, (uint32_t)bsz);
    assert(fwrite(brec, 1, 16, f) == 16);
    assert(fwrite(blk, 1, bsz, f) == bsz);
    fclose(f);

    assert(tool_set_flash_index(tmp_path) == 0);

    char tool_n[32], q[160], src[32], title[160], snip[512];
    assert(tool_try_fast_path("What is the atomic number of tungsten?",
                              tool_n, sizeof(tool_n), q, sizeof(q), src, sizeof(src),
                              title, sizeof(title), snip, sizeof(snip)) == 1);
    assert(strcmp(tool_n, "web_search") == 0 && strcmp(src, "flash_emmc") == 0 &&
           strcmp(title, "Tungsten") == 0 && strstr(snip, "74") != NULL);

    assert(tool_try_fast_path("What is the chemical symbol for sodium?",
                              tool_n, sizeof(tool_n), q, sizeof(q), src, sizeof(src),
                              title, sizeof(title), snip, sizeof(snip)) == 1);
    assert(strcmp(tool_n, "web_search") == 0 && strcmp(src, "flash_emmc") == 0 &&
           strcmp(title, "Sodium") == 0 && strstr(snip, "Na") != NULL);

    assert(tool_try_fast_path("What is the element symbol for sodium?",
                              tool_n, sizeof(tool_n), q, sizeof(q), src, sizeof(src),
                              title, sizeof(title), snip, sizeof(snip)) == 1);
    assert(strcmp(src, "flash_emmc") == 0 && strstr(snip, "Na") != NULL);

    assert(tool_try_fast_path("What is the speed of light?",
                              tool_n, sizeof(tool_n), q, sizeof(q), src, sizeof(src),
                              title, sizeof(title), snip, sizeof(snip)) == 1);
    assert(strcmp(tool_n, "web_search") == 0 && strcmp(src, "flash_emmc") == 0 &&
           strstr(snip, "299,792,458") != NULL);

    assert(tool_try_fast_path("What is the boiling point of water?",
                              tool_n, sizeof(tool_n), q, sizeof(q), src, sizeof(src),
                              title, sizeof(title), snip, sizeof(snip)) == 1);
    assert(strcmp(src, "flash_emmc") == 0 && strstr(snip, "100") != NULL);

    assert(tool_try_fast_path("What is Planck's constant?",
                              tool_n, sizeof(tool_n), q, sizeof(q), src, sizeof(src),
                              title, sizeof(title), snip, sizeof(snip)) == 1);
    assert(strcmp(src, "flash_emmc") == 0 && strstr(snip, "6.626") != NULL);

    assert(tool_try_fast_path("Who invented the telephone?",
                              tool_n, sizeof(tool_n), q, sizeof(q), src, sizeof(src),
                              title, sizeof(title), snip, sizeof(snip)) == 1);
    assert(strcmp(src, "flash_emmc") == 0 && strstr(snip, "Bell") != NULL);

    assert(tool_try_fast_path("What is the height of Mount Everest?",
                              tool_n, sizeof(tool_n), q, sizeof(q), src, sizeof(src),
                              title, sizeof(title), snip, sizeof(snip)) == 1);
    assert(strcmp(src, "flash_emmc") == 0 && strstr(snip, "8,848.86") != NULL);

    /* Non-matching / live / open-ended / hardware-intent prompts must NOT hit flash_emmc. */
    assert(flash_index_query_is_static("Who is the current US President?") == 0);
    {
        char oh_ctry[96], oh_qid[24];
        const char *oh_prop = NULL, *oh_role = NULL;
        assert(tool_match_officeholder_query("Who is the current US President?",
                                             oh_ctry, sizeof(oh_ctry), oh_qid, sizeof(oh_qid),
                                             &oh_prop, &oh_role) == 1);
    }
    assert(tool_try_fast_path("Write a Python function",
                              tool_n, sizeof(tool_n), q, sizeof(q), src, sizeof(src),
                              title, sizeof(title), snip, sizeof(snip)) == 0);
    assert(tool_try_fast_path("Write a Python function for the boiling point of water",
                              tool_n, sizeof(tool_n), q, sizeof(q), src, sizeof(src),
                              title, sizeof(title), snip, sizeof(snip)) == 0);
    assert(tool_try_fast_path("Explain how DNS works",
                              tool_n, sizeof(tool_n), q, sizeof(q), src, sizeof(src),
                              title, sizeof(title), snip, sizeof(snip)) == 0);
    assert(tool_try_fast_path("Explain how DNS works on the internet in 3 sentences.",
                              tool_n, sizeof(tool_n), q, sizeof(q), src, sizeof(src),
                              title, sizeof(title), snip, sizeof(snip)) == 0);
    assert(tool_try_fast_path("What is DNS?",
                              tool_n, sizeof(tool_n), q, sizeof(q), src, sizeof(src),
                              title, sizeof(title), snip, sizeof(snip)) == 0);
    assert(tool_try_fast_path("Set the ring blue for the speed of light",
                              tool_n, sizeof(tool_n), q, sizeof(q), src, sizeof(src),
                              title, sizeof(title), snip, sizeof(snip)) == 0);

    tool_close_flash_index();
    assert(tool_try_fast_path("What is the atomic number of tungsten?",
                              tool_n, sizeof(tool_n), q, sizeof(q), src, sizeof(src),
                              title, sizeof(title), snip, sizeof(snip)) == 0);
    unlink(tmp_path);
    printf("PASS: test_flash_fast_path\n");
}

static void test_general_web_search_parsers_and_routing(void) {
    /* Topic-specific news must NOT collapse into generic NPR world headlines. */
    assert(tool_classify_news_query("what happened in the news today about AI?") == 0);
    assert(tool_classify_news_query("AI news today") == 0);
    assert(tool_classify_news_query("latest news on SpaceX") == 0);
    assert(tool_classify_news_query("what's in the news") == 1);
    assert(tool_classify_news_query("tech news") == 2);

    char q[220];
    assert(tool_match_explicit_web_search("Search the web for the best mechanical keyboards 2026", q, sizeof(q)) == 1);
    assert(strcasecmp(q, "the best mechanical keyboards 2026") == 0);
    assert(tool_match_explicit_web_search("can you search the web for Project Biscuit Echo Dot?", q, sizeof(q)) == 1);
    assert(strcasecmp(q, "Project Biscuit Echo Dot") == 0);
    assert(tool_match_explicit_web_search("what happened in the news today about AI?", q, sizeof(q)) == 1);
    assert(strcasecmp(q, "AI") == 0);
    assert(tool_match_explicit_web_search("AI news today", q, sizeof(q)) == 1);
    assert(tool_match_explicit_web_search("Turn the ring blue and search for cats", q, sizeof(q)) == 0);

    assert(tool_is_open_web_preferred_query("what's the best coffee shop in Tokyo") == 1);
    assert(tool_is_open_web_preferred_query("latest release of Blood programming language") == 1);
    assert(tool_is_open_web_preferred_query("SpaceX Starship 2027 roadmap") == 1);
    assert(tool_is_open_web_preferred_query("capital of France") == 0);
    assert(tool_is_open_web_preferred_query("population of Tokyo") == 0);
    assert(tool_is_open_web_preferred_query("restaurants near me") == 0);
    assert(tool_is_open_web_preferred_query("when did faceid come out?") == 0);

    /* Deterministic world clock fast-path matcher */
    char tz_s[64], t_title[160], t_snip[256], t_dir[256];
    assert(tool_try_get_time_prompt("what time is it in Tokyo?", tz_s, sizeof(tz_s),
                                    t_title, sizeof(t_title), t_snip, sizeof(t_snip),
                                    t_dir, sizeof(t_dir)) == 1);
    assert(strcmp(tz_s, "Asia/Tokyo") == 0);
    assert(strstr(t_dir, "Asia/Tokyo") != NULL);
    assert(tool_try_get_time_prompt("current time in London", tz_s, sizeof(tz_s),
                                    t_title, sizeof(t_title), t_snip, sizeof(t_snip),
                                    t_dir, sizeof(t_dir)) == 1);
    assert(strcmp(tz_s, "Europe/London") == 0);
    assert(tool_try_get_time_prompt("Tokyo time", tz_s, sizeof(tz_s),
                                    t_title, sizeof(t_title), t_snip, sizeof(t_snip),
                                    t_dir, sizeof(t_dir)) == 1);
    assert(tool_try_get_time_prompt("weather in Tokyo", tz_s, sizeof(tz_s),
                                    t_title, sizeof(t_title), t_snip, sizeof(t_snip),
                                    t_dir, sizeof(t_dir)) == 0);
    assert(tool_try_get_time_prompt("15 minute timer", tz_s, sizeof(tz_s),
                                    t_title, sizeof(t_title), t_snip, sizeof(t_snip),
                                    t_dir, sizeof(t_dir)) == 0);

    /* Command verbs must NOT trigger bogus entity-bleed rewrites */
    char rew_cmd[160];
    assert(tool_preserve_search_intent("play Rihannah's latest song", "Rihannah latest song", rew_cmd, sizeof(rew_cmd)) == 0);
    assert(tool_preserve_search_intent("best restaurants near me", "restaurants near me", rew_cmd, sizeof(rew_cmd)) == 0);
    assert(tool_preserve_search_intent("Set a timer for 15 minutes", "15 minute timer", rew_cmd, sizeof(rew_cmd)) == 0);

    char title[160], snip[512], widget[BISCUIT_WIDGET_JSON_MAX];

    /* Bing News RSS parser + direct publisher URL decoding + sources widget */
    const char *bing_xml =
        "<?xml version=\"1.0\"?><rss><channel>"
        "<item><title>Best Mechanical Keyboards 2026</title>"
        "<link>http://www.bing.com/news/apiclick.aspx?ref=FexRss&amp;url=https%3a%2f%2fwww.rtings.com%2fkeyboards%2f2026&amp;c=1</link>"
        "<description>Wooting 60HE v2 and Keychron C1 Pro 8K lead 2026 picks.</description>"
        "<News:Source>RTINGS</News:Source></item>"
        "</channel></rss>";
    assert(tool_parse_bing_news_rss(bing_xml, "best mechanical keyboards 2026", 4,
                                    title, sizeof(title), snip, sizeof(snip),
                                    widget, sizeof(widget)) == 0);
    assert(strstr(snip, "Wooting 60HE v2") != NULL);
    assert(strstr(widget, "\"type\":\"sources\"") != NULL);
    assert(strstr(widget, "https://www.rtings.com/keyboards/2026") != NULL);
    assert(strstr(widget, "\"domain\":\"RTINGS\"") != NULL);

    /* Google News RSS parser */
    const char *gnews_xml =
        "<?xml version=\"1.0\"?><rss><channel>"
        "<item><title>Meet Blood, a new systems language - The New Stack</title>"
        "<link>https://news.google.com/rss/articles/abc123</link>"
        "<source>The New Stack</source></item>"
        "</channel></rss>";
    assert(tool_parse_google_news_rss(gnews_xml, "Blood programming language", 4,
                                      title, sizeof(title), snip, sizeof(snip),
                                      widget, sizeof(widget)) == 0);
    assert(strstr(snip, "Meet Blood") != NULL);
    assert(strstr(widget, "\"domain\":\"The New Stack\"") != NULL);

    /* HN Algolia Search parser */
    const char *hn_json =
        "{\"hits\":[{\"title\":\"Project Biscuit on a 2016 Echo Dot\",\"url\":\"https://biscuit.ciphore.com\",\"points\":420,\"num_comments\":98,\"objectID\":\"12345\"}]}";
    assert(tool_parse_hn_search(hn_json, "Project Biscuit", 4,
                                title, sizeof(title), snip, sizeof(snip),
                                widget, sizeof(widget)) == 0);
    assert(strstr(snip, "Project Biscuit on a 2016 Echo Dot") != NULL);
    assert(strstr(widget, "biscuit.ciphore.com") != NULL);

    /* GitHub Repositories Search parser */
    const char *gh_json =
        "{\"items\":[{\"full_name\":\"Ciphore/biscuit\",\"description\":\"Local Qwen3.5 on a 2016 Echo Dot\",\"html_url\":\"https://github.com/Ciphore/biscuit\",\"stargazers_count\":123,\"language\":\"C\"}]}";
    assert(tool_parse_github_repos(gh_json, "Project Biscuit", 3,
                                   title, sizeof(title), snip, sizeof(snip),
                                   widget, sizeof(widget)) == 0);
    assert(strstr(snip, "Ciphore/biscuit") != NULL);
    assert(strstr(widget, "https://github.com/Ciphore/biscuit") != NULL);

    /* Brave / Tavily / Serper / SearXNG parsers */
    const char *brave_json = "{\"web\":{\"results\":[{\"title\":\"Tokyo Coffee Guide\",\"url\":\"https://example.com/coffee\",\"description\":\"Glitch Coffee and Koffee Mameya lead Tokyo.\"}]}}";
    assert(tool_parse_brave_web_search(brave_json, "best coffee Tokyo", 4, title, sizeof(title), snip, sizeof(snip), widget, sizeof(widget)) == 0);
    assert(strstr(snip, "Glitch Coffee") != NULL && strstr(widget, "\"provider\":\"brave\"") != NULL);

    const char *tavily_json = "{\"answer\":\"Glitch Coffee is top rated.\",\"results\":[{\"title\":\"Tokyo Cafes\",\"url\":\"https://example.org/cafe\",\"content\":\"Specialty pour-over in Jimbocho.\"}]}";
    assert(tool_parse_tavily_search(tavily_json, "best coffee Tokyo", 4, title, sizeof(title), snip, sizeof(snip), widget, sizeof(widget)) == 0);
    assert(strstr(snip, "Glitch Coffee") != NULL && strstr(widget, "\"provider\":\"tavily\"") != NULL);

    const char *serper_json = "{\"organic\":[{\"title\":\"Starship 2027\",\"link\":\"https://space.example/starship\",\"snippet\":\"Orbital refueling tests planned.\"}]}";
    assert(tool_parse_serper_search(serper_json, "Starship 2027", 4, title, sizeof(title), snip, sizeof(snip), widget, sizeof(widget)) == 0);
    assert(strstr(snip, "Orbital refueling") != NULL && strstr(widget, "\"provider\":\"serper\"") != NULL);

    const char *searx_json = "{\"results\":[{\"title\":\"SearX Hit\",\"url\":\"https://searx.example/hit\",\"content\":\"Clean self-hosted result.\"}]}";
    assert(tool_parse_searxng_search(searx_json, "test", 4, title, sizeof(title), snip, sizeof(snip), widget, sizeof(widget)) == 0);
    assert(strstr(snip, "Clean self-hosted result") != NULL && strstr(widget, "\"provider\":\"searxng\"") != NULL);

    printf("PASS: test_general_web_search_parsers_and_routing\n");
}

typedef struct {
    int            listen_fd;
    int            port;
    volatile int   stop;
    int            fetch_get_hits;
    int            fetch_post_hits;
    int            fetch_502_hits;
    int            stream_hits;
    int            stream_early_closed;
    int            saw_serper_hdr;
    int            saw_serper_body;
    int            saw_yt_ua;
    int            saw_yt_lang;
    int            saw_yt_maxbytes;
    int            saw_https_geocode;
    int            saw_https_forecast;
    size_t         hn_max_bytes;
    pthread_mutex_t mu;
} mock_blood_gw_t;

static int gw_send_all(int fd, const char *buf, size_t len) {
    int flags = 0;
#ifdef MSG_NOSIGNAL
    flags |= MSG_NOSIGNAL;
#endif
    size_t sent = 0;
    while (sent < len) {
        ssize_t n = send(fd, buf + sent, len - sent, flags);
        if (n <= 0) return -1;
        sent += (size_t)n;
    }
    return 0;
}

static void *mock_blood_gw_thread(void *arg) {
    mock_blood_gw_t *gw = (mock_blood_gw_t *)arg;
    while (!gw->stop) {
        int cfd = accept(gw->listen_fd, NULL, NULL);
        if (cfd < 0) {
            if (gw->stop) break;
            if (errno == EINTR) continue;
            break;
        }
#ifdef SO_NOSIGPIPE
        int one = 1;
        setsockopt(cfd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));
#endif
        struct timeval tv = { 2, 0 };
        setsockopt(cfd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
        setsockopt(cfd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));

        char req[16384];
        size_t rcv = 0;
        char *hdr_end = NULL;
        while (rcv + 1 < sizeof(req)) {
            ssize_t n = recv(cfd, req + rcv, sizeof(req) - 1 - rcv, 0);
            if (n <= 0) break;
            rcv += (size_t)n;
            req[rcv] = '\0';
            hdr_end = strstr(req, "\r\n\r\n");
            if (hdr_end) break;
        }
        if (!hdr_end) {
            close(cfd);
            continue;
        }
        size_t hdr_len = (size_t)(hdr_end - req) + 4u;
        size_t cl = 0;
        const char *clp = strstr(req, "\r\nContent-Length:");
        if (clp && clp < hdr_end) {
            cl = (size_t)strtoull(clp + 17, NULL, 10);
        }
        while (rcv - hdr_len < cl && rcv + 1 < sizeof(req)) {
            ssize_t n = recv(cfd, req + rcv, sizeof(req) - 1 - rcv, 0);
            if (n <= 0) break;
            rcv += (size_t)n;
            req[rcv] = '\0';
        }
        const char *body = req + hdr_len;

        if (strncmp(req, "POST /internal/fetch-stream HTTP/1.1\r\n", 38) == 0) {
            int ok_ua = (strstr(req, "Chrome/131.0.0.0") != NULL);
            int ok_lang = (strstr(req, "X-Fetch-Header-1: Accept-Language: en-US,en;q=0.9\r\n") != NULL);
            int ok_max = (strstr(req, "X-Fetch-Max-Bytes: 3145728\r\n") != NULL);
            const char *hdr =
                "HTTP/1.1 200 OK\r\n"
                "X-Upstream-Status: 200\r\n"
                "Connection: close\r\n\r\n";
            const char *yt_c1 =
                "<html><script>var ytInitialData={\"contents\":[";
            const char *yt_c2 =
                "{\"videoRenderer\":{\"videoId\":\"HXJx8j7JpKY\","
                "\"title\":{\"runs\":[{\"text\":\"Windsor Tie\"}]},"
                "\"ownerText\":{\"runs\":[{\"text\":\"defragmenteur\"}]},"
                "\"lengthText\":{\"simpleText\":\"3:01\"}}},"
                "{\"videoRenderer\":{\"videoId\":\"thGMPoX29Vs\","
                "\"title\":{\"runs\":[{\"text\":\"Easy Windsor\"}]},"
                "\"ownerText\":{\"runs\":[{\"text\":\"defragmenteur\"}]},"
                "\"lengthText\":{\"simpleText\":\"2:22\"}}},";
            const char *yt_c3 =
                "{\"videoRenderer\":{\"videoId\":\"9BMhFmNzw-o\","
                "\"title\":{\"runs\":[{\"text\":\"Quick Tie\"}]},"
                "\"ownerText\":{\"runs\":[{\"text\":\"Math Meeting\"}]},"
                "\"lengthText\":{\"simpleText\":\"1:50\"}}}]};</script>";
            pthread_mutex_lock(&gw->mu);
            gw->stream_hits++;
            gw->saw_yt_ua = ok_ua;
            gw->saw_yt_lang = ok_lang;
            gw->saw_yt_maxbytes = ok_max;
            pthread_mutex_unlock(&gw->mu);

            gw_send_all(cfd, hdr, strlen(hdr));
            gw_send_all(cfd, yt_c1, strlen(yt_c1));
            usleep(10000);
            gw_send_all(cfd, yt_c2, strlen(yt_c2));
            usleep(10000);
            gw_send_all(cfd, yt_c3, strlen(yt_c3));
            /* Wait briefly then attempt trailing writes to verify early client close. */
            int closed_early = 0;
            char pad[1024];
            memset(pad, 'Z', sizeof(pad));
            for (int k = 0; k < 20; k++) {
                usleep(10000);
                if (gw_send_all(cfd, pad, sizeof(pad)) != 0) {
                    closed_early = 1;
                    break;
                }
            }
            pthread_mutex_lock(&gw->mu);
            gw->stream_early_closed = closed_early;
            pthread_mutex_unlock(&gw->mu);
            close(cfd);
            continue;
        }

        if (strncmp(req, "POST /internal/fetch HTTP/1.1\r\n", 31) == 0) {
            if (strstr(req, "X-Fetch-URL: https://geocoding-api.open-meteo.com/v1/search?") != NULL &&
                strstr(req, "X-Fetch-Method: GET\r\n") != NULL &&
                strstr(req, "X-Fetch-User-Agent: ProjectBiscuit/2.1") != NULL) {
                const char *json =
                    "{\"results\":[{\"name\":\"Seattle\",\"latitude\":47.6062,\"longitude\":-122.3321,\"country\":\"United States\"}]}";
                char resp[512];
                int n = snprintf(resp, sizeof(resp),
                                 "HTTP/1.1 200 OK\r\nX-Upstream-Status: 200\r\n"
                                 "Content-Length: %zu\r\nConnection: close\r\n\r\n%s",
                                 strlen(json), json);
                gw_send_all(cfd, resp, (size_t)n);
                pthread_mutex_lock(&gw->mu);
                gw->fetch_get_hits++;
                gw->saw_https_geocode = 1;
                pthread_mutex_unlock(&gw->mu);
            } else if (strstr(req, "X-Fetch-URL: https://air-quality-api.open-meteo.com/v1/air-quality?") != NULL &&
                       strstr(req, "X-Fetch-Method: GET\r\n") != NULL) {
                const char *json =
                    "{\"current\":{\"us_aqi\":28,\"pm2_5\":6.2,\"pm10\":11.4}}";
                char resp[512];
                int n = snprintf(resp, sizeof(resp),
                                 "HTTP/1.1 200 OK\r\nX-Upstream-Status: 200\r\n"
                                 "Content-Length: %zu\r\nConnection: close\r\n\r\n%s",
                                 strlen(json), json);
                gw_send_all(cfd, resp, (size_t)n);
                pthread_mutex_lock(&gw->mu);
                gw->fetch_get_hits++;
                pthread_mutex_unlock(&gw->mu);
            } else if (strstr(req, "X-Fetch-URL: https://api.open-meteo.com/v1/forecast?") != NULL &&
                       strstr(req, "X-Fetch-Method: GET\r\n") != NULL) {
                const char *json =
                    "{\"current\":{\"temperature_2m\":15.0,\"relative_humidity_2m\":60,"
                    "\"precipitation_probability\":20,\"weather_code\":2,\"wind_speed_10m\":10.0},"
                    "\"daily\":{\"time\":[\"2026-12-31\",\"2027-01-01\"],\"temperature_2m_max\":[17.0,12.0],"
                    "\"temperature_2m_min\":[9.0,5.0],\"precipitation_probability_max\":[30,45],"
                    "\"uv_index_max\":[3.0,2.0],\"sunrise\":[\"2026-12-31T07:57\",\"2027-01-01T07:57\"],"
                    "\"sunset\":[\"2026-12-31T16:28\",\"2027-01-01T16:29\"]}}";
                char resp[1024];
                int n = snprintf(resp, sizeof(resp),
                                 "HTTP/1.1 200 OK\r\nX-Upstream-Status: 200\r\n"
                                 "Content-Length: %zu\r\nConnection: close\r\n\r\n%s",
                                 strlen(json), json);
                gw_send_all(cfd, resp, (size_t)n);
                pthread_mutex_lock(&gw->mu);
                gw->fetch_get_hits++;
                gw->saw_https_forecast = 1;
                pthread_mutex_unlock(&gw->mu);
            } else if (strstr(req, "X-Fetch-URL: https://hn.algolia.com/api/v1/search?tags=front_page") != NULL &&
                       strstr(req, "X-Fetch-Method: GET\r\n") != NULL) {
                size_t mb = 0;
                const char *mbp = strstr(req, "X-Fetch-Max-Bytes:");
                if (mbp) mb = (size_t)strtoull(mbp + 18, NULL, 10);
                const char *json =
                    "{\"hits\":[{\"title\":\"Blood Fetch Clamp Test\",\"points\":101,\"objectID\":\"1\"}]}";
                char resp[512];
                int n = snprintf(resp, sizeof(resp),
                                 "HTTP/1.1 200 OK\r\nX-Upstream-Status: 200\r\n"
                                 "Content-Length: %zu\r\nConnection: close\r\n\r\n%s",
                                 strlen(json), json);
                gw_send_all(cfd, resp, (size_t)n);
                pthread_mutex_lock(&gw->mu);
                gw->fetch_get_hits++;
                gw->hn_max_bytes = mb;
                pthread_mutex_unlock(&gw->mu);
            } else if (strstr(req, "X-Fetch-URL: https://google.serper.dev/search\r\n") != NULL &&
                       strstr(req, "X-Fetch-Method: POST\r\n") != NULL) {
                int ok_h = (strstr(req, "X-Fetch-Header-1: X-API-KEY: test-serper-key\r\n") != NULL &&
                            strstr(req, "X-Fetch-Header-2: Content-Type: application/json\r\n") != NULL);
                int ok_b = (cl > 0 && strstr(body, "\"q\":\"blood gateway test\"") != NULL);
                const char *json =
                    "{\"organic\":[{\"title\":\"Blood Gateway Result\","
                    "\"link\":\"https://example.com/blood\","
                    "\"snippet\":\"Pooled TLS 1.3 egress verified.\"}]}";
                char resp[512];
                int n = snprintf(resp, sizeof(resp),
                                 "HTTP/1.1 200 OK\r\nX-Upstream-Status: 200\r\n"
                                 "Content-Length: %zu\r\nConnection: close\r\n\r\n%s",
                                 strlen(json), json);
                gw_send_all(cfd, resp, (size_t)n);
                pthread_mutex_lock(&gw->mu);
                gw->fetch_post_hits++;
                gw->saw_serper_hdr = ok_h;
                gw->saw_serper_body = ok_b;
                pthread_mutex_unlock(&gw->mu);
            } else {
                const char *resp =
                    "HTTP/1.1 502 Bad Gateway\r\n"
                    "X-Fetch-Error: blocked_by_mock\r\n"
                    "Content-Length: 0\r\n"
                    "Connection: close\r\n\r\n";
                gw_send_all(cfd, resp, strlen(resp));
                pthread_mutex_lock(&gw->mu);
                gw->fetch_502_hits++;
                pthread_mutex_unlock(&gw->mu);
            }
            close(cfd);
            continue;
        }
        close(cfd);
    }
    return NULL;
}

static void test_blood_fetch_gateway_client(void) {
    /* 1. Verify configuration precedence rules. */
    const char *prev_fa = getenv("BISCUIT_FETCH_ADDR");
    const char *prev_cb = getenv("BISCUIT_CURL_BIN");
    const char *prev_serper = getenv("SERPER_API_KEY");
    char saved_fa[128] = "", saved_cb[256] = "", saved_serper[128] = "";
    int had_fa = (prev_fa != NULL), had_cb = (prev_cb != NULL), had_serper = (prev_serper != NULL);
    if (had_fa) snprintf(saved_fa, sizeof(saved_fa), "%s", prev_fa);
    if (had_cb) snprintf(saved_cb, sizeof(saved_cb), "%s", prev_cb);
    if (had_serper) snprintf(saved_serper, sizeof(saved_serper), "%s", prev_serper);

    tool_set_fetch_addr(NULL);
    unsetenv("BISCUIT_FETCH_ADDR");
    unsetenv("BISCUIT_CURL_BIN");
    assert(tool_get_fetch_addr() != NULL && strcmp(tool_get_fetch_addr(), "127.0.0.1:8083") == 0);

    /* Test compatibility: BISCUIT_CURL_BIN set without explicit fetch_addr skips Blood fetch. */
    setenv("BISCUIT_CURL_BIN", "/tmp/mock-curl", 1);
    assert(tool_get_fetch_addr() == NULL);

    /* Explicit BISCUIT_FETCH_ADDR overrides BISCUIT_CURL_BIN guard. */
    setenv("BISCUIT_FETCH_ADDR", "127.0.0.1:9999", 1);
    assert(tool_get_fetch_addr() != NULL && strcmp(tool_get_fetch_addr(), "127.0.0.1:9999") == 0);
    setenv("BISCUIT_FETCH_ADDR", "off", 1);
    assert(tool_get_fetch_addr() == NULL);
    setenv("BISCUIT_FETCH_ADDR", "0", 1);
    assert(tool_get_fetch_addr() == NULL);
    setenv("BISCUIT_FETCH_ADDR", "", 1);
    assert(tool_get_fetch_addr() == NULL);

    /* Explicit tool_set_fetch_addr overrides BISCUIT_FETCH_ADDR. */
    setenv("BISCUIT_FETCH_ADDR", "off", 1);
    tool_set_fetch_addr("127.0.0.1:8090");
    assert(tool_get_fetch_addr() != NULL && strcmp(tool_get_fetch_addr(), "127.0.0.1:8090") == 0);
    tool_set_fetch_addr("off");
    assert(tool_get_fetch_addr() == NULL);
    tool_set_fetch_addr(NULL);
    unsetenv("BISCUIT_FETCH_ADDR");

    /* 2. Start in-process loopback mock Blood fetch gateway. */
    mock_blood_gw_t gw;
    memset(&gw, 0, sizeof(gw));
    pthread_mutex_init(&gw.mu, NULL);
    gw.listen_fd = socket(AF_INET, SOCK_STREAM, 0);
    assert(gw.listen_fd >= 0);
    int reuse = 1;
    setsockopt(gw.listen_fd, SOL_SOCKET, SO_REUSEADDR, &reuse, sizeof(reuse));
    struct sockaddr_in sin;
    memset(&sin, 0, sizeof(sin));
    sin.sin_family = AF_INET;
    sin.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    sin.sin_port = 0;
    assert(bind(gw.listen_fd, (struct sockaddr *)&sin, sizeof(sin)) == 0);
    socklen_t sl = sizeof(sin);
    assert(getsockname(gw.listen_fd, (struct sockaddr *)&sin, &sl) == 0);
    gw.port = ntohs(sin.sin_port);
    assert(listen(gw.listen_fd, 8) == 0);

    pthread_t th;
    assert(pthread_create(&th, NULL, mock_blood_gw_thread, &gw) == 0);

    char addr[64];
    snprintf(addr, sizeof(addr), "127.0.0.1:%d", gw.port);
    tool_set_fetch_addr(addr);
    setenv("BISCUIT_CURL_BIN", "/nonexistent/biscuit-no-curl", 1);

    /* 2a. Open-Meteo HTTPS GETs (geocode + forecast + AQI + get_weather tool) via Blood gateway! */
    BiscuitFastPathResult *res = (BiscuitFastPathResult *)calloc(1, sizeof(*res));
    assert(res != NULL);
    assert(tool_try_fast_path_ex("weather in Seattle tomorrow", res) == 1);
    assert(strcmp(res->source, "open-meteo") == 0);
    assert(strstr(res->title, "Seattle") != NULL);
    assert(strstr(res->snippet, "2027-01-01") != NULL);
    assert(gw.saw_https_geocode == 1 && gw.saw_https_forecast == 1);
    assert(gw.fetch_get_hits == 2);

    memset(res, 0, sizeof(*res));
    assert(tool_try_fast_path_ex("air quality in Seattle", res) == 1);
    assert(strcmp(res->source, "open-meteo-aqi") == 0);
    assert(strstr(res->snippet, "28") != NULL);
    assert(gw.fetch_get_hits == 4);

    parsed_tool_call_t wcall;
    assert(tool_parse_call("<start_function_call>call:get_weather{location:<escape>Seattle<escape>}<end_function_call>", &wcall) == 0);
    char fg_out[1024], json_out[1024];
    assert(tool_execute(&wcall, "127.0.0.1:8081", fg_out, sizeof(fg_out), json_out, sizeof(json_out)) == 0);
    assert(strstr(json_out, "Seattle") != NULL);
    assert(gw.fetch_get_hits == 6);

    /* Verify X-Fetch-Max-Bytes is clamped to out_body_cap - 1 (16383, not 32768) for HN fast path! */
    memset(res, 0, sizeof(*res));
    assert(tool_try_fast_path_ex("top hacker news headlines", res) == 1);
    assert(strcmp(res->source, "hackernews") == 0);
    assert(gw.hn_max_bytes == 16383u);

    /* 2b. POST with body & custom headers via Serper API path! */
    setenv("SERPER_API_KEY", "test-serper-key", 1);
    char src[32], title[160], snip[512], widget[BISCUIT_WIDGET_JSON_MAX], err[160];
    assert(tool_web_search_ex("blood gateway test", 2000, 1,
                              src, sizeof(src), title, sizeof(title),
                              snip, sizeof(snip), widget, sizeof(widget),
                              err, sizeof(err)) == 0);
    assert(strcmp(src, "serper") == 0);
    assert(strstr(snip, "Pooled TLS 1.3 egress verified") != NULL);
    assert(gw.fetch_post_hits == 1 && gw.saw_serper_hdr == 1 && gw.saw_serper_body == 1);

    /* 2c. Streaming YouTube HTML fetch with early close after 3 videoRenderers & no curl! */
    memset(res, 0, sizeof(*res));
    assert(tool_try_fast_path_ex("Send me a link to YouTube videos that show how to tie a tie", res) == 1);
    assert(strcmp(res->source, "youtube") == 0);
    assert(res->has_widget == 1);
    assert(strstr(res->widget_json, "HXJx8j7JpKY") != NULL);
    assert(strstr(res->widget_json, "thGMPoX29Vs") != NULL);
    assert(strstr(res->widget_json, "9BMhFmNzw-o") != NULL);
    pthread_mutex_lock(&gw.mu);
    assert(gw.stream_hits == 1 && gw.saw_yt_ua == 1 && gw.saw_yt_lang == 1 && gw.saw_yt_maxbytes == 1);
    pthread_mutex_unlock(&gw.mu);

    /* 2d. Gateway 502 error MUST NOT fall back to curl! */
    unsetenv("SERPER_API_KEY");
    const char *sentinel = "/tmp/biscuit_curl_should_not_run";
    const char *mock_curl = "/tmp/biscuit_gw_sentinel_curl.sh";
    unlink(sentinel);
    FILE *mf = fopen(mock_curl, "wb");
    assert(mf != NULL);
    fprintf(mf, "#!/bin/sh\necho ran > %s\nexit 1\n", sentinel);
    fclose(mf);
    assert(chmod(mock_curl, 0755) == 0);
    setenv("BISCUIT_CURL_BIN", mock_curl, 1);

    /* This hits non-matching URL -> mock gateway returns 502 -> must NOT invoke curl sentinel. */
    assert(tool_web_search_ex("random nonmatching query", 1500, 1,
                              src, sizeof(src), title, sizeof(title),
                              snip, sizeof(snip), widget, sizeof(widget),
                              err, sizeof(err)) != 0);
    assert(gw.fetch_502_hits >= 1);
    assert(access(sentinel, F_OK) != 0);

    free(res);
    unlink(mock_curl);
    unlink(sentinel);

    gw.stop = 1;
    shutdown(gw.listen_fd, SHUT_RDWR);
    close(gw.listen_fd);
    pthread_join(th, NULL);
    assert(gw.stream_early_closed == 1);
    pthread_mutex_destroy(&gw.mu);

    /* Restore env & explicit state cleanly. */
    tool_set_fetch_addr(NULL);
    if (had_fa) setenv("BISCUIT_FETCH_ADDR", saved_fa, 1); else unsetenv("BISCUIT_FETCH_ADDR");
    if (had_cb) setenv("BISCUIT_CURL_BIN", saved_cb, 1); else unsetenv("BISCUIT_CURL_BIN");
    if (had_serper) setenv("SERPER_API_KEY", saved_serper, 1); else unsetenv("SERPER_API_KEY");

    printf("PASS: test_blood_fetch_gateway_client\n");
}

static void test_exa_search_rng_and_dynamic_routing(void) {
    char title[160], snip[768], widget[2048], direct[256], rw[256];

    /* 1. Exa JSON parser (highlights array + markdown heading stripping + publishedDate + sources widget). */
    const char *exa_json =
        "{\"requestId\":\"req-1\",\"results\":["
        "{\"title\":\"The Seahawks Are Super Bowl LX Champions\","
        "\"url\":\"https://www.seahawks.com/news/super-bowl-lx\","
        "\"publishedDate\":\"2026-02-09T03:23:08.000Z\","
        "\"highlights\":[\"## The Seahawks earned their second Super Bowl title with a 29-13 victory over the Patriots.\\n\\nFeb 08, 2026\"]},"
        "{\"title\":\"Super Bowl 2026: Seattle Seahawks beat New England Patriots - BBC Sport\","
        "\"url\":\"https://www.bbc.com/sport/american-football/articles/test\","
        "\"publishedDate\":\"2026-02-09T03:37:22.000Z\","
        "\"highlights\":[\"# Seahawks dominate Patriots to win 29-13 at Levi\\u2019s Stadium.\"]}"
        "]}";
    assert(tool_parse_exa_search(exa_json, "who won the 2026 super bowl", 4,
                                 title, sizeof(title), snip, sizeof(snip),
                                 widget, sizeof(widget)) == 0);
    assert(strstr(title, "Seahawks") != NULL);
    assert(strstr(snip, "29-13") != NULL);
    assert(strstr(snip, "2026-02-09") != NULL);
    assert(strstr(snip, "##") == NULL);
    assert(strstr(widget, "\"provider\":\"exa\"") != NULL);
    assert(strstr(widget, "seahawks.com") != NULL);
    assert(strstr(widget, "bbc.com") != NULL);

    /* 1b. Exa highlight that contains the article title MUST NOT be discarded (regression fix),
     *     and markdown links/table pipes must be cleaned into readable prose. */
    const char *exa_title_in_snip =
        "{\"results\":["
        "{\"title\":\"Georgie & Mandy's First Marriage\","
        "\"url\":\"https://en.wikipedia.org/wiki/Georgie_%26_Mandy%27s_First_Marriage\","
        "\"highlights\":[\"Georgie & Mandy's First Marriage was renewed for [Season 2](https://example.com/s2), which premiered in October 2025.\"]},"
        "{\"title\":\"AI Model Leaderboard\","
        "\"url\":\"https://example.com/ai\","
        "\"highlights\":[\"| Model | Score |\\n| --- | --- |\\n| Gemini 3 | 95 |\"]}"
        "]}";
    assert(tool_parse_exa_search(exa_title_in_snip, "latest season of georgie and mandy", 4,
                                 title, sizeof(title), snip, sizeof(snip),
                                 widget, sizeof(widget)) == 0);
    assert(strstr(snip, "Season 2") != NULL);
    assert(strstr(snip, "October 2025") != NULL);
    assert(strstr(snip, "https://example.com/s2") == NULL);
    assert(strstr(snip, "Gemini 3") != NULL);
    assert(strstr(snip, "1) ") == NULL);
    assert(strstr(snip, "2) ") == NULL);

    /* 1c. Exa cleanup strips mid-line ####, Wikipedia [1] citations, double colons, crawl dates on
     *     encyclopedia domains, breadcrumb site titles, and deprioritizes non-English blurbs. */
    const char *exa_noisy =
        "{\"results\":["
        "{\"title\":\"Orazio Satta Puliga\","
        "\"url\":\"https://en.wikipedia.org/wiki/Orazio_Satta_Puliga\","
        "\"publishedDate\":\"2026-08-03T00:00:00.000Z\","
        "\"highlights\":[\"Orazio Satta Puliga (1910-1974) [1] led Alfa Romeo design.\"]},"
        "{\"title\":\"110 Anniversary - Alfa Romeo\","
        "\"url\":\"https://example.it/giulia\","
        "\"highlights\":[\"La leggendaria Alfa Romeo Giulia \\u00e8 stata una rivoluzione nel campo automobilistico della storia.\"]},"
        "{\"title\":\"Paramount Press Express | CBS Entertainment | Episodes\","
        "\"url\":\"https://en.wikipedia.org/wiki/Alfa_Romeo_Giulia\","
        "\"publishedDate\":\"2026-12-31T00:00:00.000Z\","
        "\"highlights\":[\"Overview - #### Alfa Romeo Giulia (Type 105) Designer: : Giuseppe Scarnati.\"]}"
        "]}";
    assert(tool_parse_exa_search(exa_noisy, "Who invented the alfa romeo giulia", 4,
                                 title, sizeof(title), snip, sizeof(snip),
                                 widget, sizeof(widget)) == 0);
    assert(strstr(snip, "Orazio Satta Puliga") != NULL);
    assert(strstr(snip, "Giuseppe Scarnati") != NULL);
    assert(strstr(snip, "[1]") == NULL);
    assert(strstr(snip, "####") == NULL);
    assert(strstr(snip, ": :") == NULL);
    assert(strstr(snip, "2026-08-03") == NULL);
    assert(strstr(snip, "Paramount Press Express") == NULL);
    /* English Giuseppe Scarnati result must precede Italian marketing blurb. */
    const char *p_en = strstr(snip, "Giuseppe Scarnati");
    const char *p_it = strstr(snip, "rivoluzione");
    assert(p_en != NULL && (p_it == NULL || p_en < p_it));

    /* 2. tool_has_configured_web_search detects EXA_API_KEY cleanly. */
    const char *old_exa = getenv("EXA_API_KEY");
    char saved_exa[256];
    int had_exa = 0;
    if (old_exa && old_exa[0]) { snprintf(saved_exa, sizeof(saved_exa), "%s", old_exa); had_exa = 1; }
    setenv("EXA_API_KEY", "test-exa-placeholder", 1);
    assert(tool_has_configured_web_search() == 1);
    if (had_exa) setenv("EXA_API_KEY", saved_exa, 1); else unsetenv("EXA_API_KEY");

    /* 3. Dynamic open-web fast-path classifier catches time-sensitive & biographical world facts while rejecting casual/local/self prompts. */
    assert(tool_is_dynamic_web_fast_path("who won the 2026 superbowl") == 1);
    assert(tool_is_dynamic_web_fast_path("who won superbowl 2024") == 1);
    assert(tool_is_dynamic_web_fast_path("who won the last world cup?") == 1);
    assert(tool_is_dynamic_web_fast_path("what's the last season of georgie and mandy's first wedding that's out?") == 1);
    assert(tool_is_dynamic_web_fast_path("what's the most powerful AI model in the world?") == 1);
    assert(tool_is_dynamic_web_fast_path("when was brexit?") == 1);
    assert(tool_is_dynamic_web_fast_path("what's the holy book of muslims") == 1);
    assert(tool_is_dynamic_web_fast_path("what was the first religion") == 1);
    assert(tool_is_dynamic_web_fast_path("Who invented the alfa romeo giulia") == 1);
    assert(tool_is_dynamic_web_fast_path("Who is enzo ferrari and is he alive") == 1);

    assert(tool_is_dynamic_web_fast_path("say only the word banana") == 0);
    assert(tool_is_dynamic_web_fast_path("write a haiku about rain") == 0);
    assert(tool_is_dynamic_web_fast_path("best sushi near me") == 0);
    assert(tool_is_dynamic_web_fast_path("run a speedtest") == 0);
    assert(tool_is_dynamic_web_fast_path("who is your master") == 0);
    assert(tool_is_dynamic_web_fast_path("who made you") == 0);
    assert(tool_is_dynamic_web_fast_path("who built you?") == 0);
    assert(tool_is_dynamic_web_fast_path("who are you") == 0);
    assert(tool_is_dynamic_web_fast_path("What's your favorite day of the week?") == 0);
    assert(tool_is_dynamic_web_fast_path("Compare REST vs GraphQL in a compact table") == 0);
    assert(tool_is_dynamic_web_fast_path("Explain how Wi-Fi works in 2 sentences") == 0);
    assert(tool_is_dynamic_web_fast_path("flip a coin") == 0);

    /* 4. Super Bowl entity normalization prevents cross-turn bleed from degrading clean queries. */
    assert(tool_preserve_search_intent("who won superbowl 2024", "Super Bowl 2024 winner", rw, sizeof(rw)) == 0);

    /* 5. Deterministic 0ms coin flip & dice roll utility. */
    assert(tool_try_rng_prompt("flip a coin", title, sizeof(title), snip, sizeof(snip), direct, sizeof(direct)) == 1);
    assert(strcmp(direct, "Heads.") == 0 || strcmp(direct, "Tails.") == 0);
    assert(tool_try_rng_prompt("roll a d20", title, sizeof(title), snip, sizeof(snip), direct, sizeof(direct)) == 1);
    assert(strstr(direct, "(d20)") != NULL);
    assert(tool_try_rng_prompt("roll 2d6", title, sizeof(title), snip, sizeof(snip), direct, sizeof(direct)) == 1);
    assert(strstr(direct, "Rolled 2d6:") != NULL);
    assert(tool_try_rng_prompt("turn the ring blue", title, sizeof(title), snip, sizeof(snip), direct, sizeof(direct)) == 0);

    printf("PASS: test_exa_search_rng_and_dynamic_routing\n");
}

int main(int argc, char **argv) {
    test_hardware_ring_guard();
    test_stocks_and_yahoo_parser();
    test_news_rss_parser();
    test_open_meteo_forecast_and_aqi();
    test_calendar_and_holidays();
    test_wikidata_officeholder_filtering();
    test_bill_split_and_dev_utils();
    test_audit_regressions_p0_p1();
    test_flash_index_core();
    test_flash_fast_path();
    test_general_web_search_parsers_and_routing();
    test_blood_fetch_gateway_client();
    test_exa_search_rng_and_dynamic_routing();
    if (argc > 1 && strcmp(argv[1], "--live") == 0) {
        test_live_endpoints();
    }
    printf("ALL PHASE A TOOL TESTS PASSED!\n");
    return 0;
}
