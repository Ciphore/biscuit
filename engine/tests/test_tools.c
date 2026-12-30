/* Standalone unit & optional live smoke test suite for Phase A tool capabilities.
 * Compile & run:
 *   cc -O2 -std=c11 -Wall -Wextra -Werror -pthread -Iengine/src \
 *     engine/src/tools.c engine/tests/test_tools.c -o /tmp/test_tools -pthread -lm
 *   /tmp/test_tools          # deterministic unit tests
 *   /tmp/test_tools --live   # unit tests + live zero-key API verification
 */
#include "tools.h"

#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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
        NULL
    };
    for (int i = 0; kPrompts[i]; i++) {
        char tool_n[32], q[160], src[32], title[160], snip[512];
        int ok = tool_try_fast_path(kPrompts[i], tool_n, sizeof(tool_n), q, sizeof(q),
                                    src, sizeof(src), title, sizeof(title), snip, sizeof(snip));
        printf("  LIVE [%s] -> ok=%d src=%s title=%s | %s\n",
               kPrompts[i], ok, src, title, snip);
        assert(ok == 1);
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

int main(int argc, char **argv) {
    test_hardware_ring_guard();
    test_stocks_and_yahoo_parser();
    test_news_rss_parser();
    test_open_meteo_forecast_and_aqi();
    test_calendar_and_holidays();
    test_wikidata_officeholder_filtering();
    test_bill_split_and_dev_utils();
    test_audit_regressions_p0_p1();
    if (argc > 1 && strcmp(argv[1], "--live") == 0) {
        test_live_endpoints();
    }
    printf("ALL PHASE A TOOL TESTS PASSED!\n");
    return 0;
}
