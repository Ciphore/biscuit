/* Unit tests for rich fast-path tools (music, YouTube, recipes), widget_json,
 * JSON escaping validity, compact snippets, and live audit bug fixes.
 *
 * Compile & run:
 *   cc -O2 -std=c11 -Wall -Wextra -Werror -pthread -Iengine/src \
 *     engine/src/flash_index.c engine/src/tools.c engine/tests/test_tools_rich.c \
 *     -o /tmp/test_tools_rich -pthread -lm && /tmp/test_tools_rich
 */
#include "tools.h"

#include <assert.h>
#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

/* Stub for engine_read_thermals (normally in model.c). */
void engine_read_thermals(double *out_cpu_c, double *out_soc_c) {
    if (out_cpu_c) *out_cpu_c = 42.5;
    if (out_soc_c) *out_soc_c = 41.0;
}

/* Strict RFC 8259 JSON validator so every widget_json is mechanically checked. */
static void jv_ws(const char **p) {
    while (**p == ' ' || **p == '\t' || **p == '\r' || **p == '\n') (*p)++;
}
static int jv_val(const char **p, int depth);
static int jv_str(const char **p) {
    if (**p != '"') return 0;
    (*p)++;
    while (**p && **p != '"') {
        unsigned char c = (unsigned char)**p;
        if (c < 0x20u) return 0;
        if (c == '\\') {
            (*p)++;
            char e = **p;
            if (e == '"' || e == '\\' || e == '/' || e == 'b' || e == 'f' || e == 'n' || e == 'r' || e == 't') {
                (*p)++;
            } else if (e == 'u') {
                for (int i = 1; i <= 4; i++) {
                    if (!isxdigit((unsigned char)(*p)[i])) return 0;
                }
                (*p) += 5;
            } else {
                return 0;
            }
        } else {
            (*p)++;
        }
    }
    if (**p != '"') return 0;
    (*p)++;
    return 1;
}
static int jv_num(const char **p) {
    if (**p == '-') (*p)++;
    if (**p == '0') (*p)++;
    else if (isdigit((unsigned char)**p)) { while (isdigit((unsigned char)**p)) (*p)++; }
    else return 0;
    if (**p == '.') {
        (*p)++;
        if (!isdigit((unsigned char)**p)) return 0;
        while (isdigit((unsigned char)**p)) (*p)++;
    }
    if (**p == 'e' || **p == 'E') {
        (*p)++;
        if (**p == '+' || **p == '-') (*p)++;
        if (!isdigit((unsigned char)**p)) return 0;
        while (isdigit((unsigned char)**p)) (*p)++;
    }
    return 1;
}
static int jv_val(const char **p, int depth) {
    if (depth > 32) return 0;
    jv_ws(p);
    char c = **p;
    if (c == '"') return jv_str(p);
    if (c == '-' || isdigit((unsigned char)c)) return jv_num(p);
    if (strncmp(*p, "true", 4) == 0) { (*p) += 4; return 1; }
    if (strncmp(*p, "false", 5) == 0) { (*p) += 5; return 1; }
    if (strncmp(*p, "null", 4) == 0) { (*p) += 4; return 1; }
    if (c == '[') {
        (*p)++;
        jv_ws(p);
        if (**p == ']') { (*p)++; return 1; }
        for (;;) {
            if (!jv_val(p, depth + 1)) return 0;
            jv_ws(p);
            if (**p == ',') { (*p)++; continue; }
            if (**p == ']') { (*p)++; return 1; }
            return 0;
        }
    }
    if (c == '{') {
        (*p)++;
        jv_ws(p);
        if (**p == '}') { (*p)++; return 1; }
        for (;;) {
            jv_ws(p);
            if (!jv_str(p)) return 0;
            jv_ws(p);
            if (**p != ':') return 0;
            (*p)++;
            if (!jv_val(p, depth + 1)) return 0;
            jv_ws(p);
            if (**p == ',') { (*p)++; continue; }
            if (**p == '}') { (*p)++; return 1; }
            return 0;
        }
    }
    return 0;
}
static int assert_valid_json(const char *s) {
    if (!s || !s[0]) return 0;
    const char *p = s;
    if (!jv_val(&p, 0)) return 0;
    jv_ws(&p);
    return (*p == '\0');
}

static void test_bill_split_word_numbers_and_widget(void) {
    BiscuitFastPathResult *res = (BiscuitFastPathResult *)calloc(1, sizeof(*res));
    assert(res != NULL);

    assert(tool_try_fast_path_ex("Split $247 three ways with a 20% tip", res) == 1);
    assert(strcmp(res->tool, "calculate") == 0);
    assert(strcmp(res->source, "bill-split") == 0);
    assert(res->is_direct_deterministic == 1);
    assert(res->has_widget == 1);
    assert(strstr(res->snippet, "$98.80") != NULL);
    assert(strstr(res->direct_answer, "$98.80") != NULL);
    assert(assert_valid_json(res->widget_json));
    assert(strstr(res->widget_json, "\"type\":\"bill\"") != NULL);
    assert(strstr(res->widget_json, "\"amount\":247.00") != NULL);
    assert(strstr(res->widget_json, "\"tip_pct\":20") != NULL);
    assert(strstr(res->widget_json, "\"ways\":3") != NULL);
    assert(strstr(res->widget_json, "\"tip_amount\":49.40") != NULL);
    assert(strstr(res->widget_json, "\"total\":296.40") != NULL);
    assert(strstr(res->widget_json, "\"per_person\":98.80") != NULL);

    assert(tool_try_fast_path_ex("split $120 4 ways with 15% tip", res) == 1);
    assert(res->has_widget == 1 && assert_valid_json(res->widget_json));
    assert(strstr(res->widget_json, "\"per_person\":34.50") != NULL);

    assert(tool_try_fast_path_ex("split $90 between two people", res) == 1);
    assert(res->has_widget == 1 && assert_valid_json(res->widget_json));
    assert(strstr(res->widget_json, "\"ways\":2") != NULL);
    assert(strstr(res->widget_json, "\"per_person\":45.00") != NULL);

    assert(tool_try_fast_path_ex("split $100 among five friends with 10 percent tip", res) == 1);
    assert(res->has_widget == 1 && assert_valid_json(res->widget_json));
    assert(strstr(res->widget_json, "\"ways\":5") != NULL);
    assert(strstr(res->widget_json, "\"per_person\":22.00") != NULL);

    assert(tool_try_fast_path_ex("split 4 people into teams", res) == 0);
    assert(tool_try_fast_path_ex("split the firewood", res) == 0);

    free(res);
    printf("PASS: test_bill_split_word_numbers_and_widget\n");
}

static void test_letter_count_fast_path(void) {
    BiscuitFastPathResult *res = (BiscuitFastPathResult *)calloc(1, sizeof(*res));
    assert(res != NULL);

    assert(tool_try_fast_path_ex("How many r's in strawberry?", res) == 1);
    assert(strcmp(res->source, "letter_count") == 0);
    assert(res->is_direct_deterministic == 1);
    assert(res->has_widget == 1);
    assert(strstr(res->direct_answer, "3 'r's") != NULL);
    assert(assert_valid_json(res->widget_json));
    assert(strstr(res->widget_json, "\"type\":\"calc\"") != NULL);
    assert(strstr(res->widget_json, "\"expression\":\"count('r', 'strawberry')\"") != NULL);
    assert(strstr(res->widget_json, "\"result\":\"3\"") != NULL);

    assert(tool_try_fast_path_ex("how many s in Mississippi", res) == 1);
    assert(strstr(res->widget_json, "\"result\":\"4\"") != NULL);
    assert(assert_valid_json(res->widget_json));

    assert(tool_try_fast_path_ex("Count the letter e in elephant", res) == 1);
    assert(strstr(res->widget_json, "\"result\":\"2\"") != NULL);

    assert(tool_try_fast_path_ex("how many times does a appear in banana?", res) == 1);
    assert(strstr(res->widget_json, "\"result\":\"3\"") != NULL);

    assert(tool_try_fast_path_ex("how many r\xE2\x80\x99s in 'raspberry'?", res) == 1);
    assert(strstr(res->widget_json, "\"result\":\"3\"") != NULL);

    /* Non-matching prompts must return 0. */
    assert(tool_try_fast_path_ex("how many days in a week", res) == 0);
    assert(tool_try_fast_path_ex("how many feet in a mile", res) == 0);
    assert(tool_try_fast_path_ex("how many apples in a bag", res) == 0);
    assert(tool_try_fast_path_ex("how many states are in the US", res) == 0);

    free(res);
    printf("PASS: test_letter_count_fast_path\n");
}

static void test_place_abbrev_expansion(void) {
    char exp[256];

    assert(tool_match_superlative_location_query("What is the tallest building in LA?", exp, sizeof(exp)) == 1);
    assert(strcmp(exp, "What is the tallest building in Los Angeles?") == 0);

    assert(tool_match_superlative_location_query("What is the tallest building in L.A.?", exp, sizeof(exp)) == 1);
    assert(strcmp(exp, "What is the tallest building in Los Angeles?") == 0);

    assert(tool_match_superlative_location_query("tallest building in NYC", exp, sizeof(exp)) == 1);
    assert(strcmp(exp, "tallest building in New York City") == 0);

    assert(tool_match_superlative_location_query("tallest building in SF", exp, sizeof(exp)) == 1);
    assert(strcmp(exp, "tallest building in San Francisco") == 0);

    assert(tool_match_superlative_location_query("tallest building in Washington, D.C.", exp, sizeof(exp)) == 1);
    assert(strcmp(exp, "tallest building in Washington, D.C.") == 0);

    assert(tool_match_superlative_location_query("oldest university in UK", exp, sizeof(exp)) == 1);
    assert(strcmp(exp, "oldest university in United Kingdom") == 0);

    assert(tool_match_superlative_location_query("largest city in US", exp, sizeof(exp)) == 1);
    assert(strcmp(exp, "largest city in United States") == 0);

    assert(tool_match_superlative_location_query("tallest building in UAE", exp, sizeof(exp)) == 1);
    assert(strcmp(exp, "tallest building in United Arab Emirates") == 0);

    /* Guard against expanding lowercase pronoun "us". */
    assert(tool_expand_place_abbrevs("tell us about dogs", exp, sizeof(exp)) == 0);
    assert(strcmp(exp, "tell us about dogs") == 0);

    printf("PASS: test_place_abbrev_expansion\n");
}

static void test_rich_trigger_detection(void) {
    char term[160];

    /* Music positives */
    assert(tool_match_music_query("play blinding lights", term, sizeof(term)) == 1 && strcmp(term, "blinding lights") == 0);
    assert(tool_match_music_query("song yellow", term, sizeof(term)) == 1 && strcmp(term, "yellow") == 0);
    assert(tool_match_music_query("music by Coldplay", term, sizeof(term)) == 1 && strcmp(term, "Coldplay") == 0);
    assert(tool_match_music_query("songs by Radiohead", term, sizeof(term)) == 1 && strcmp(term, "Radiohead") == 0);
    assert(tool_match_music_query("who sings Bohemian Rhapsody?", term, sizeof(term)) == 1 && strcmp(term, "Bohemian Rhapsody") == 0);
    assert(tool_match_music_query("listen to Dreams", term, sizeof(term)) == 1 && strcmp(term, "Dreams") == 0);
    assert(tool_match_music_query("recommend a song by Daft Punk", term, sizeof(term)) == 1 && strcmp(term, "Daft Punk") == 0);
    assert(tool_match_music_query("find the song Billie Jean", term, sizeof(term)) == 1 && strcmp(term, "Billie Jean") == 0);
    assert(tool_match_music_query("preview Starboy", term, sizeof(term)) == 1 && strcmp(term, "Starboy") == 0);
    assert(tool_match_music_query("album Abbey Road", term, sizeof(term)) == 1 && strcmp(term, "Abbey Road") == 0);
    assert(tool_match_music_query("track by Adele", term, sizeof(term)) == 1 && strcmp(term, "Adele") == 0);
    assert(tool_match_music_query("play music by Muse", term, sizeof(term)) == 1 && strcmp(term, "Muse") == 0);

    /* Music negatives */
    assert(tool_match_music_query("play chess", term, sizeof(term)) == 0);
    assert(tool_match_music_query("role play", term, sizeof(term)) == 0);
    assert(tool_match_music_query("play a game", term, sizeof(term)) == 0);
    assert(tool_match_music_query("who won the Super Bowl?", term, sizeof(term)) == 0);
    assert(tool_match_music_query("sound of a cow", term, sizeof(term)) == 0);
    assert(tool_match_music_query("what does a cow say?", term, sizeof(term)) == 0);
    assert(tool_match_music_query("shut up you dusty hockey puck", term, sizeof(term)) == 0);
    assert(tool_match_music_query("play music", term, sizeof(term)) == 0);
    assert(tool_match_music_query("photo album", term, sizeof(term)) == 0);
    assert(tool_match_music_query("movie preview", term, sizeof(term)) == 0);
    assert(tool_match_music_query("play blinding lights on youtube", term, sizeof(term)) == 0);

    /* YouTube positives */
    assert(tool_match_youtube_query("send me a link to youtube videos that show how to tie a tie", term, sizeof(term)) == 1 &&
           strcmp(term, "how to tie a tie") == 0);
    assert(tool_match_youtube_query("youtube video about sourdough bread", term, sizeof(term)) == 1 &&
           strcmp(term, "sourdough bread") == 0);
    assert(tool_match_youtube_query("find a video on how to change a tire", term, sizeof(term)) == 1 &&
           strcmp(term, "how to change a tire") == 0);
    assert(tool_match_youtube_query("video tutorial on git rebase", term, sizeof(term)) == 1 &&
           strcmp(term, "git rebase") == 0);
    assert(tool_match_youtube_query("watch dune trailer on youtube", term, sizeof(term)) == 1 &&
           strcmp(term, "dune trailer") == 0);
    assert(tool_match_youtube_query("link to a video about rust async", term, sizeof(term)) == 1 &&
           strcmp(term, "rust async") == 0);
    assert(tool_match_youtube_query("youtube how to tie a tie", term, sizeof(term)) == 1 &&
           strcmp(term, "how to tie a tie") == 0);

    /* YouTube negatives */
    assert(tool_match_youtube_query("what is youtube?", term, sizeof(term)) == 0);
    assert(tool_match_youtube_query("who founded youtube?", term, sizeof(term)) == 0);
    assert(tool_match_youtube_query("youtube stock price", term, sizeof(term)) == 0);
    assert(tool_match_youtube_query("set the ring blue for youtube", term, sizeof(term)) == 0);
    assert(tool_match_youtube_query("shut up you dusty hockey puck", term, sizeof(term)) == 0);

    /* Recipe positives */
    assert(tool_match_recipe_query("recipe for carbonara", term, sizeof(term)) == 1 &&
           strcmp(term, "carbonara") == 0);
    assert(tool_match_recipe_query("quick pasta carbonara recipe", term, sizeof(term)) == 1 &&
           strcmp(term, "pasta carbonara") == 0);
    assert(tool_match_recipe_query("how do i make spaghetti carbonara?", term, sizeof(term)) == 1 &&
           strcmp(term, "spaghetti carbonara") == 0);
    assert(tool_match_recipe_query("how to cook spicy chicken curry", term, sizeof(term)) == 1 &&
           strcmp(term, "spicy chicken curry") == 0);
    assert(tool_match_recipe_query("ingredients for guacamole", term, sizeof(term)) == 1 &&
           strcmp(term, "guacamole") == 0);

    /* Recipe negatives */
    assert(tool_match_recipe_query("how to make friends", term, sizeof(term)) == 0);
    assert(tool_match_recipe_query("how to make money", term, sizeof(term)) == 0);
    assert(tool_match_recipe_query("how to make a website", term, sizeof(term)) == 0);
    assert(tool_match_recipe_query("how to make python", term, sizeof(term)) == 0);
    assert(tool_match_recipe_query("how to make a python script", term, sizeof(term)) == 0);
    assert(tool_match_recipe_query("how to make a knot", term, sizeof(term)) == 0);
    assert(tool_match_recipe_query("what does a cow say?", term, sizeof(term)) == 0);
    assert(tool_match_recipe_query("shut up you dusty hockey puck", term, sizeof(term)) == 0);

    /* Image positives */
    assert(tool_match_image_query("show me pictures of red panda", term, sizeof(term)) == 1 &&
           strcmp(term, "red panda") == 0);
    assert(tool_match_image_query("show me a photo of a Porsche 911", term, sizeof(term)) == 1 &&
           strcmp(term, "Porsche 911") == 0);
    assert(tool_match_image_query("show me an image of an owl", term, sizeof(term)) == 1 &&
           strcmp(term, "owl") == 0);
    assert(tool_match_image_query("pull up pics of golden retriever", term, sizeof(term)) == 1 &&
           strcmp(term, "golden retriever") == 0);
    assert(tool_match_image_query("find a picture of Mount Fuji please", term, sizeof(term)) == 1 &&
           strcmp(term, "Mount Fuji") == 0);
    assert(tool_match_image_query("photos of Aurora Borealis", term, sizeof(term)) == 1 &&
           strcmp(term, "Aurora Borealis") == 0);
    assert(tool_match_image_query("pic of a red fox", term, sizeof(term)) == 1 &&
           strcmp(term, "red fox") == 0);
    assert(tool_match_image_query("what does the Eiffel Tower look like?", term, sizeof(term)) == 1 &&
           strcmp(term, "Eiffel Tower") == 0);
    assert(tool_match_image_query("what does a red panda look like", term, sizeof(term)) == 1 &&
           strcmp(term, "red panda") == 0);
    assert(tool_match_image_query("what do northern lights look like?", term, sizeof(term)) == 1 &&
           strcmp(term, "northern lights") == 0);
    assert(tool_match_image_query("can you pull up a photo of a flag of Japan", term, sizeof(term)) == 1 &&
           strcmp(term, "flag of Japan") == 0);

    /* Image negatives / guards */
    assert(tool_match_image_query("generate an image of a cat", term, sizeof(term)) == 0);
    assert(tool_match_image_query("draw an image of a dragon", term, sizeof(term)) == 0);
    assert(tool_match_image_query("create an image of a sunset", term, sizeof(term)) == 0);
    assert(tool_match_image_query("make an image of a rocket", term, sizeof(term)) == 0);
    assert(tool_match_image_query("profile picture", term, sizeof(term)) == 0);
    assert(tool_match_image_query("show me a picture of a profile picture", term, sizeof(term)) == 0);
    assert(tool_match_image_query("image format", term, sizeof(term)) == 0);
    assert(tool_match_image_query("image size of 4k wallpaper", term, sizeof(term)) == 0);
    assert(tool_match_image_query("docker image of nginx", term, sizeof(term)) == 0);
    assert(tool_match_image_query("iso image of ubuntu", term, sizeof(term)) == 0);
    assert(tool_match_image_query("boot image of linux", term, sizeof(term)) == 0);
    assert(tool_match_image_query("kernel image of arm64", term, sizeof(term)) == 0);
    assert(tool_match_image_query("what does a docker image look like?", term, sizeof(term)) == 0);
    assert(tool_match_image_query("youtube video of red panda", term, sizeof(term)) == 0);
    assert(tool_match_image_query("recipe for carbonara", term, sizeof(term)) == 0);
    assert(tool_match_image_query("picture of a carbonara recipe", term, sizeof(term)) == 0);
    assert(tool_match_image_query("set ring light blue and show a photo of a dog", term, sizeof(term)) == 0);
    assert(tool_match_image_query("what does a cow say?", term, sizeof(term)) == 0);

    printf("PASS: test_rich_trigger_detection\n");
}

static void test_rich_parsers_and_widgets(void) {
    char title[160], snip[512], widget[4096];

    /* 1. iTunes Search JSON (remix first, exact title third -> exact title ranked #1 + quote escaping). */
    const char *itunes_json =
        "{\"resultCount\":3,\"results\":["
        "{\"kind\":\"song\",\"trackName\":\"Blinding Lights (Remix)\",\"artistName\":\"The Weeknd & ROSAL\\u00cdA\","
        "\"collectionName\":\"Blinding Lights (Remix) - Single\",\"releaseDate\":\"2020-12-04T12:00:00Z\","
        "\"primaryGenreName\":\"R&B/Soul\",\"trackTimeMillis\":216123,"
        "\"artworkUrl100\":\"https://is1-ssl.mzstatic.com/art1.jpg\","
        "\"previewUrl\":\"https://audio-ssl.itunes.apple.com/p1.m4a\","
        "\"trackViewUrl\":\"https://music.apple.com/us/album/1\"},"
        "{\"kind\":\"song\",\"trackName\":\"Blinding Lights \\\"Acoustic\\\"\",\"artistName\":\"Cover\\\\Artist\","
        "\"collectionName\":\"Covers - Single\",\"releaseDate\":\"2021-01-01T00:00:00Z\","
        "\"primaryGenreName\":\"Pop\",\"trackTimeMillis\":210000,"
        "\"artworkUrl100\":\"https://is1-ssl.mzstatic.com/art2.jpg\","
        "\"previewUrl\":\"https://audio-ssl.itunes.apple.com/p2.m4a\","
        "\"trackViewUrl\":\"https://music.apple.com/us/album/2\"},"
        "{\"kind\":\"song\",\"trackName\":\"Blinding Lights\",\"artistName\":\"The Weeknd\","
        "\"collectionName\":\"After Hours\",\"releaseDate\":\"2019-11-29T08:00:00Z\","
        "\"primaryGenreName\":\"R&B/Soul\",\"trackTimeMillis\":200046,"
        "\"artworkUrl100\":\"https://is1-ssl.mzstatic.com/art3.jpg\","
        "\"previewUrl\":\"https://audio-ssl.itunes.apple.com/p3.m4a\","
        "\"trackViewUrl\":\"https://music.apple.com/us/album/3\"}"
        "]}";
    assert(tool_parse_itunes_music(itunes_json, "Blinding Lights", title, sizeof(title),
                                   snip, sizeof(snip), widget, sizeof(widget)) == 0);
    assert(strcmp(title, "Blinding Lights - The Weeknd") == 0);
    assert(strlen(snip) <= 180u);
    assert(strstr(snip, "The Weeknd") != NULL && strstr(snip, "After Hours") != NULL && strstr(snip, "2019") != NULL);
    assert(assert_valid_json(widget));
    assert(strstr(widget, "\"type\":\"music\"") != NULL);
    assert(strstr(widget, "\"duration_ms\":200046") != NULL);
    assert(strstr(widget, "\\\"Acoustic\\\"") != NULL);
    assert(strstr(widget, "Cover\\\\Artist") != NULL);
    assert(strstr(widget, "\"youtube_url\":\"https://www.youtube.com/results?search_query=") != NULL);

    /* 2. YouTube ytInitialData HTML (skips shorts, ads, bad videoId, duplicate). */
    const char *yt_html =
        "<html><script>var ytInitialData = {\"contents\":["
        "{\"videoRenderer\":{\"videoId\":\"short123456\",\"title\":{\"runs\":[{\"text\":\"Skip Short\"}]},"
        "\"navigationEndpoint\":{\"commandMetadata\":{\"webCommandMetadata\":{\"url\":\"/shorts/short123456\"}}}}},"
        "{\"videoRenderer\":{\"videoId\":\"badid\",\"title\":{\"runs\":[{\"text\":\"Too Short Id\"}]}}},"
        "{\"videoRenderer\":{\"videoId\":\"adVid123456\",\"adBadge\":{},\"title\":{\"runs\":[{\"text\":\"Ad\"}]}}},"
        "{\"videoRenderer\":{\"videoId\":\"HXJx8j7JpKY\","
        "\"title\":{\"runs\":[{\"text\":\"How to Tie a \\\"Windsor\\\" Tie\"}]},"
        "\"longBylineText\":{\"runs\":[{\"text\":\"defragmenteur\"}]},"
        "\"lengthText\":{\"simpleText\":\"3:01\"},"
        "\"shortViewCountText\":{\"simpleText\":\"97M views\"}}},"
        "{\"videoRenderer\":{\"videoId\":\"HXJx8j7JpKY\","
        "\"title\":{\"runs\":[{\"text\":\"Duplicate Video\"}]},"
        "\"ownerText\":{\"runs\":[{\"text\":\"dup\"}]}}},"
        "{\"videoRenderer\":{\"videoId\":\"thGMPoX29Vs\","
        "\"title\":{\"runs\":[{\"text\":\"Easy Windsor Knot Guide\"}]},"
        "\"ownerText\":{\"runs\":[{\"text\":\"TiePro\"}]},"
        "\"lengthText\":{\"simpleText\":\"2:22\"},"
        "\"viewCountText\":{\"simpleText\":\"3,694,490 views\"}}}"
        "]};</script></html>";
    assert(tool_parse_youtube_html(yt_html, "how to tie a tie", title, sizeof(title),
                                   snip, sizeof(snip), widget, sizeof(widget)) == 0);
    assert(strlen(snip) <= 220u);
    assert(strstr(snip, "https://youtu.be/HXJx8j7JpKY") != NULL);
    assert(strstr(snip, "https://youtu.be/thGMPoX29Vs") != NULL);
    assert(strstr(snip, "short123456") == NULL && strstr(snip, "adVid123456") == NULL);
    assert(assert_valid_json(widget));
    assert(strstr(widget, "\"type\":\"youtube\"") != NULL);
    assert(strstr(widget, "https://i.ytimg.com/vi/HXJx8j7JpKY/mqdefault.jpg") != NULL);
    assert(strstr(widget, "Duplicate Video") == NULL);
    assert(strstr(widget, "\\\"Windsor\\\"") != NULL);

    /* 3. TheMealDB JSON (14 ingredients capped at 12, STEP headers stripped, <3500 bytes). */
    const char *meal_json =
        "{\"meals\":[{\"strMeal\":\"Spaghetti alla Carbonara\",\"strCategory\":\"Pasta\",\"strArea\":\"Italian\","
        "\"strMealThumb\":\"https://www.themealdb.com/images/media/meals/llcbn01574260722.jpg\","
        "\"strYoutube\":\"https://www.youtube.com/watch?v=_T6jkRvhlkk\","
        "\"strSource\":\"https://www.bbcgoodfood.com/recipes/carbonara\","
        "\"strInstructions\":\"STEP 1\\r\\nPut a large saucepan of water on to boil.\\r\\n\\r\\n"
        "STEP 2\\r\\nChop 100g pancetta and grate \\\"pecorino\\\" cheese.\\r\\n\\r\\n"
        "STEP 3\\r\\nBeat the eggs with black pepper in a bowl.\\r\\n\\r\\n"
        "STEP 4\\r\\nCook spaghetti until al dente.\\r\\n\\r\\n"
        "STEP 5\\r\\nToss off the heat with eggs and cheese.\\r\\n\\r\\n"
        "STEP 6\\r\\nSixth step should not exceed cap.\","
        "\"strIngredient1\":\"Spaghetti\",\"strMeasure1\":\"320g\","
        "\"strIngredient2\":\"Egg Yolks\",\"strMeasure2\":\"6\","
        "\"strIngredient3\":\"Salt\",\"strMeasure3\":\"To taste\","
        "\"strIngredient4\":\"Pancetta\",\"strMeasure4\":\"150g\","
        "\"strIngredient5\":\"Pecorino\",\"strMeasure5\":\"50g\","
        "\"strIngredient6\":\"Black Pepper\",\"strMeasure6\":\"Pinch\","
        "\"strIngredient7\":\"Garlic\",\"strMeasure7\":\"2 cloves\","
        "\"strIngredient8\":\"Butter\",\"strMeasure8\":\"20g\","
        "\"strIngredient9\":\"Parmesan\",\"strMeasure9\":\"50g\","
        "\"strIngredient10\":\"Olive Oil\",\"strMeasure10\":\"1 tbsp\","
        "\"strIngredient11\":\"Parsley\",\"strMeasure11\":\"1 tbsp\","
        "\"strIngredient12\":\"Chili Flakes\",\"strMeasure12\":\"Pinch\","
        "\"strIngredient13\":\"Overflow13\",\"strMeasure13\":\"1\","
        "\"strIngredient14\":\"Overflow14\",\"strMeasure14\":\"2\"}]}";
    assert(tool_parse_mealdb_recipe(meal_json, title, sizeof(title),
                                    snip, sizeof(snip), widget, sizeof(widget)) == 0);
    assert(strcmp(title, "Spaghetti alla Carbonara") == 0);
    assert(strlen(snip) <= 220u);
    assert(assert_valid_json(widget));
    assert(strlen(widget) < 3500u);
    assert(strstr(widget, "\"type\":\"recipe\"") != NULL);
    assert(strstr(widget, "Chili Flakes") != NULL);
    assert(strstr(widget, "Overflow13") == NULL);
    assert(strstr(widget, "STEP 1") == NULL);
    assert(strstr(widget, "\\\"pecorino\\\"") != NULL);
    assert(tool_parse_mealdb_recipe("{\"meals\":null}", title, sizeof(title),
                                    snip, sizeof(snip), widget, sizeof(widget)) == -1);

    /* 4. Weather widget (forecast with current + AQI). */
    const char *om_json =
        "{\"current\":{\"temperature_2m\":10.0,\"weather_code\":2,\"wind_speed_10m\":16.0934},"
        "\"daily\":{\"time\":[\"2026-12-30\"],\"temperature_2m_max\":[12.0],\"temperature_2m_min\":[4.0],"
        "\"precipitation_probability_max\":[30],\"uv_index_max\":[2.0],"
        "\"sunrise\":[\"2026-12-30T07:57\"],\"sunset\":[\"2026-12-30T16:27\"]}}";
    assert(tool_parse_open_meteo_forecast_summary_ex(om_json, "Seattle", 0, "5 day forecast",
                                                     title, sizeof(title), snip, sizeof(snip),
                                                     widget, sizeof(widget)) == 0);
    assert(assert_valid_json(widget));
    assert(strstr(widget, "\"type\":\"weather\"") != NULL);
    assert(strstr(widget, "\"temp_f\":50.0") != NULL);
    assert(strstr(widget, "\"temp_c\":10.0") != NULL);
    assert(strstr(widget, "\"condition\":\"partly cloudy\"") != NULL);
    assert(strstr(widget, "\"wind\":\"10.0 mph\"") != NULL);
    assert(strstr(widget, "\"high_f\":53.6") != NULL);
    assert(strstr(widget, "\"low_f\":39.2") != NULL);

    assert(tool_parse_open_meteo_aqi_ex("{\"current\":{\"us_aqi\":42,\"pm2_5\":9.1,\"pm10\":14.2}}",
                                        "Los Angeles", title, sizeof(title), snip, sizeof(snip),
                                        widget, sizeof(widget)) == 0);
    assert(assert_valid_json(widget));
    assert(strstr(widget, "\"type\":\"weather\"") != NULL && strstr(widget, "\"aqi\":42") != NULL);

    /* 5. Ticker widgets (Yahoo Finance + Coinbase). */
    const char *yahoo_json =
        "{\"chart\":{\"result\":[{\"meta\":{\"currency\":\"USD\",\"symbol\":\"NVDA\","
        "\"regularMarketPrice\":140.11,\"regularMarketChangePercent\":-1.227,"
        "\"chartPreviousClose\":141.85,\"shortName\":\"NVIDIA \\\"Corp\\\"\"}}]}}";
    assert(tool_parse_yahoo_chart_ex(yahoo_json, "NVDA", "Nvidia", "2026-12-30",
                                     title, sizeof(title), snip, sizeof(snip),
                                     widget, sizeof(widget)) == 0);
    assert(assert_valid_json(widget));
    assert(strstr(widget, "\"type\":\"ticker\"") != NULL);
    assert(strstr(widget, "\"is_crypto\":false") != NULL);
    assert(strstr(widget, "\"source\":\"yahoo_finance\"") != NULL);
    assert(strstr(widget, "\"price\":\"$140.11\"") != NULL);
    assert(strstr(widget, "\"prev_close\":\"$141.85\"") != NULL);
    assert(strstr(widget, "\\\"Corp\\\"") != NULL);

    const char *cb_json = "{\"data\":{\"amount\":\"94123.45\",\"base\":\"BTC\",\"currency\":\"USD\"}}";
    assert(tool_parse_coinbase_spot_ex(cb_json, "BTC", "Bitcoin", "2026-12-30",
                                       title, sizeof(title), snip, sizeof(snip),
                                       widget, sizeof(widget)) == 0);
    assert(assert_valid_json(widget));
    assert(strstr(widget, "\"type\":\"ticker\"") != NULL);
    assert(strstr(widget, "\"is_crypto\":true") != NULL);
    assert(strstr(widget, "\"source\":\"coinbase\"") != NULL);
    assert(strstr(widget, "\"price\":\"$94,123.45\"") != NULL);

    /* 6. Compact snippet constants & sentence-aware truncation. */
    assert(WEB_SEARCH_SNIPPET_MAX == 240);
    assert(FLASH_EMMC_SNIPPET_MAX == 200);
    const char *long_s =
        "Tungsten is a chemical element with symbol W and atomic number 74. "
        "It is a dense metal with the highest melting point of all pure metals. "
        "This third sentence pushes the total well past two hundred characters so truncation should snap cleanly at the second sentence ending. "
        "Fourth sentence should not appear anywhere at all.";
    size_t n = tool_clean_and_truncate_snippet(long_s, snip, sizeof(snip), FLASH_EMMC_SNIPPET_MAX);
    assert(n > 0 && n <= FLASH_EMMC_SNIPPET_MAX);
    assert(snip[n - 1] == '.');
    assert(strstr(snip, "atomic number 74") != NULL);
    assert(strstr(snip, "Third sentence") == NULL && strstr(snip, "Fourth sentence") == NULL);

    /* 7. Wikimedia Commons bitmap JSON parser (skips SVG/PDF/TIFF/GIF/flag/logo/icon/map/coat-of-arms/diagram/http, sorts by index, cleans titles). */
    const char *cm_json =
        "{\"query\":{\"pages\":{"
        "\"10\":{\"index\":6,\"title\":\"File:Red_panda_at_zoo.JPG\",\"imageinfo\":[{\"mime\":\"image/jpeg\",\"width\":1200,\"height\":800,\"thumburl\":\"https://thumb.wikimedia.org/wikipedia/commons/thumb/a/a1/rp6.jpg/500px-rp6.jpg\",\"url\":\"https://upload.wikimedia.org/wikipedia/commons/a/a1/rp6.jpg\",\"descriptionurl\":\"https://commons.wikimedia.org/wiki/File:Red_panda_at_zoo.JPG\"}]},"
        "\"11\":{\"index\":2,\"title\":\"File:Commons-logo.svg\",\"imageinfo\":[{\"mime\":\"image/svg+xml\",\"width\":1024,\"height\":1024,\"thumburl\":\"https://thumb.wikimedia.org/wikipedia/commons/thumb/l/l1/logo.svg/500px.png\",\"url\":\"https://upload.wikimedia.org/wikipedia/commons/l/l1/logo.svg\"}]},"
        "\"12\":{\"index\":3,\"title\":\"File:Flag_of_Red_Panda.png\",\"imageinfo\":[{\"mime\":\"image/png\",\"width\":800,\"height\":500,\"thumburl\":\"https://thumb.wikimedia.org/wikipedia/commons/thumb/f/f1/flag.png/500px-flag.png\",\"url\":\"https://upload.wikimedia.org/wikipedia/commons/f/f1/flag.png\"}]},"
        "\"13\":{\"index\":4,\"title\":\"File:Red_panda_logo_badge.png\",\"imageinfo\":[{\"mime\":\"image/png\",\"width\":800,\"height\":800,\"thumburl\":\"https://thumb.wikimedia.org/wikipedia/commons/thumb/b/b1/lg.png/500px-lg.png\",\"url\":\"https://upload.wikimedia.org/wikipedia/commons/b/b1/lg.png\"}]},"
        "\"14\":{\"index\":5,\"title\":\"File:Map_of_Red_Panda_habitat.png\",\"imageinfo\":[{\"mime\":\"image/png\",\"width\":1000,\"height\":700,\"thumburl\":\"https://thumb.wikimedia.org/wikipedia/commons/thumb/m/m1/map.png/500px-map.png\",\"url\":\"https://upload.wikimedia.org/wikipedia/commons/m/m1/map.png\"}]},"
        "\"15\":{\"index\":7,\"title\":\"File:Coat_of_arms_of_Pandas.png\",\"imageinfo\":[{\"mime\":\"image/png\",\"width\":800,\"height\":800,\"thumburl\":\"https://thumb.wikimedia.org/wikipedia/commons/thumb/c/c1/coa.png/500px-coa.png\",\"url\":\"https://upload.wikimedia.org/wikipedia/commons/c/c1/coa.png\"}]},"
        "\"16\":{\"index\":8,\"title\":\"File:Red_panda_diagram.png\",\"imageinfo\":[{\"mime\":\"image/png\",\"width\":800,\"height\":600,\"thumburl\":\"https://thumb.wikimedia.org/wikipedia/commons/thumb/d/d1/diag.png/500px-diag.png\",\"url\":\"https://upload.wikimedia.org/wikipedia/commons/d/d1/diag.png\"}]},"
        "\"17\":{\"index\":9,\"title\":\"File:Red_panda_icon_small.png\",\"imageinfo\":[{\"mime\":\"image/png\",\"width\":800,\"height\":800,\"thumburl\":\"https://thumb.wikimedia.org/wikipedia/commons/thumb/i/i1/ic.png/500px-ic.png\",\"url\":\"https://upload.wikimedia.org/wikipedia/commons/i/i1/ic.png\"}]},"
        "\"18\":{\"index\":10,\"title\":\"File:Red_panda_doc.pdf\",\"imageinfo\":[{\"mime\":\"application/pdf\",\"width\":800,\"height\":1000,\"thumburl\":\"https://thumb.wikimedia.org/wikipedia/commons/thumb/p/p1/doc.pdf/500px.jpg\",\"url\":\"https://upload.wikimedia.org/wikipedia/commons/p/p1/doc.pdf\"}]},"
        "\"19\":{\"index\":11,\"title\":\"File:Red_panda_anim.gif\",\"imageinfo\":[{\"mime\":\"image/gif\",\"width\":600,\"height\":400,\"thumburl\":\"https://thumb.wikimedia.org/wikipedia/commons/thumb/g/g1/a.gif/500px-a.gif\",\"url\":\"https://upload.wikimedia.org/wikipedia/commons/g/g1/a.gif\"}]},"
        "\"20\":{\"index\":12,\"title\":\"File:Red_panda_raw.tiff\",\"imageinfo\":[{\"mime\":\"image/tiff\",\"width\":1200,\"height\":800,\"thumburl\":\"https://thumb.wikimedia.org/wikipedia/commons/thumb/t/t1/r.tiff/500px.jpg\",\"url\":\"https://upload.wikimedia.org/wikipedia/commons/t/t1/r.tiff\"}]},"
        "\"21\":{\"index\":13,\"title\":\"File:Tiny_thumb.jpg\",\"imageinfo\":[{\"mime\":\"image/jpeg\",\"width\":80,\"height\":60,\"thumburl\":\"https://upload.wikimedia.org/wikipedia/commons/t/t2/tiny.jpg\",\"url\":\"https://upload.wikimedia.org/wikipedia/commons/t/t2/tiny.jpg\"}]},"
        "\"22\":{\"index\":1,\"title\":\"File:Red_Panda_\\\"Hero\\\"_24986761703_very_long_descriptive_filename_that_exceeds_sixty_characters.jpg\",\"imageinfo\":[{\"mime\":\"image/jpeg\",\"width\":3900,\"height\":2583,\"thumburl\":\"https://thumb.wikimedia.org/wikipedia/commons/thumb/e/e6/rp1.jpg/500px-rp1.jpg\",\"url\":\"https://upload.wikimedia.org/wikipedia/commons/e/e6/rp1.jpg\",\"descriptionurl\":\"https://commons.wikimedia.org/wiki/File:rp1.jpg\"}]},"
        "\"23\":{\"index\":14,\"title\":\"File:Insecure_http.jpg\",\"imageinfo\":[{\"mime\":\"image/jpeg\",\"width\":1000,\"height\":700,\"thumburl\":\"http://upload.wikimedia.org/rp_http.jpg\",\"url\":\"http://upload.wikimedia.org/rp_http.jpg\"}]},"
        "\"24\":{\"index\":15,\"title\":\"File:Red_Panda_Dup.jpg\",\"imageinfo\":[{\"mime\":\"image/jpeg\",\"width\":1000,\"height\":700,\"thumburl\":\"https://thumb.wikimedia.org/wikipedia/commons/thumb/e/e6/rp1.jpg/500px-rp1.jpg\",\"url\":\"https://upload.wikimedia.org/wikipedia/commons/e/e6/rp1.jpg\"}]},"
        "\"25\":{\"index\":16,\"title\":\"File:Curious_Red_Panda_in_Tree.png\",\"imageinfo\":[{\"mime\":\"image/png\",\"width\":2048,\"height\":1536,\"thumburl\":\"https://thumb.wikimedia.org/wikipedia/commons/thumb/c/c3/rp3.png/500px-rp3.png\",\"url\":\"https://upload.wikimedia.org/wikipedia/commons/c/c3/rp3.png\",\"descriptionurl\":\"https://commons.wikimedia.org/wiki/File:Curious_Red_Panda_in_Tree.png\"}]},"
        "\"26\":{\"index\":17,\"title\":\"File:Red_Panda_Cub.webp\",\"imageinfo\":[{\"mime\":\"image/webp\",\"width\":1600,\"height\":1200,\"thumburl\":\"https://thumb.wikimedia.org/wikipedia/commons/thumb/w/w4/rp4.webp/500px-rp4.webp\",\"url\":\"https://upload.wikimedia.org/wikipedia/commons/w/w4/rp4.webp\",\"descriptionurl\":\"https://commons.wikimedia.org/wiki/File:Red_Panda_Cub.webp\"}]},"
        "\"27\":{\"index\":18,\"title\":\"File:Extra_Fifth_Panda.jpg\",\"imageinfo\":[{\"mime\":\"image/jpeg\",\"width\":1600,\"height\":1200,\"thumburl\":\"https://thumb.wikimedia.org/wikipedia/commons/thumb/x/x5/rp5.jpg/500px-rp5.jpg\",\"url\":\"https://upload.wikimedia.org/wikipedia/commons/x/x5/rp5.jpg\"}]}"
        "}}}";
    assert(tool_parse_wikimedia_images(cm_json, "red panda", title, sizeof(title),
                                       snip, sizeof(snip), widget, sizeof(widget)) == 0);
    assert(strcmp(title, "Photos of red panda") == 0);
    assert(strlen(snip) > 0 && strlen(snip) <= 180u);
    assert(strstr(snip, "4 Wikimedia photos") != NULL);
    assert(assert_valid_json(widget));
    assert(strlen(widget) < 3500u);
    assert(strstr(widget, "\"type\":\"images\"") != NULL);
    assert(strstr(widget, "\"credit\":\"Wikimedia\"") != NULL);
    assert(strstr(widget, "\\\"Hero\\\"") != NULL);
    assert(strstr(widget, "\"title\":\"File:") == NULL);
    assert(strstr(widget, "logo.svg") == NULL && strstr(widget, "flag.png") == NULL &&
           strstr(widget, "lg.png") == NULL && strstr(widget, "map.png") == NULL &&
           strstr(widget, "coa.png") == NULL && strstr(widget, "diag.png") == NULL &&
           strstr(widget, "ic.png") == NULL && strstr(widget, "doc.pdf") == NULL &&
           strstr(widget, "a.gif") == NULL && strstr(widget, "r.tiff") == NULL &&
           strstr(widget, "tiny.jpg") == NULL && strstr(widget, "rp_http.jpg") == NULL &&
           strstr(widget, "Red_Panda_Dup") == NULL && strstr(widget, "Extra_Fifth_Panda") == NULL);
    /* Verify index=1 hero appears before index=6 photo. */
    const char *p_hero = strstr(widget, "rp1.jpg");
    const char *p_zoo  = strstr(widget, "rp6.jpg");
    assert(p_hero != NULL && p_zoo != NULL && p_hero < p_zoo);

    /* Explicit flag request allows Flag_of_* files. */
    const char *flag_json =
        "{\"query\":{\"pages\":{\"1\":{\"index\":1,\"title\":\"File:Flag_of_Japan.png\","
        "\"imageinfo\":[{\"mime\":\"image/png\",\"width\":1200,\"height\":800,"
        "\"thumburl\":\"https://thumb.wikimedia.org/wikipedia/commons/thumb/9/9e/Flag_of_Japan.png/500px-Flag_of_Japan.png\","
        "\"url\":\"https://upload.wikimedia.org/wikipedia/commons/9/9e/Flag_of_Japan.png\","
        "\"descriptionurl\":\"https://commons.wikimedia.org/wiki/File:Flag_of_Japan.png\"}]}}}}";
    assert(tool_parse_wikimedia_images(flag_json, "flag of Japan", title, sizeof(title),
                                       snip, sizeof(snip), widget, sizeof(widget)) == 0);
    assert(assert_valid_json(widget) && strstr(widget, "Flag of Japan") != NULL);

    /* cirrussearch-too-busy-error returns -1 cleanly. */
    assert(tool_parse_wikimedia_images("{\"error\":{\"code\":\"cirrussearch-too-busy-error\"}}",
                                       "red panda", title, sizeof(title),
                                       snip, sizeof(snip), widget, sizeof(widget)) == -1);

    /* Wikipedia PageImages fallback parser (skips disambig/acrobat/svg, ranks exact title first). */
    const char *wp_json =
        "{\"query\":{\"pages\":{"
        "\"1\":{\"index\":6,\"title\":\"Giant panda\",\"fullurl\":\"https://en.wikipedia.org/wiki/Giant_panda\","
        "\"thumbnail\":{\"source\":\"https://thumb.wikimedia.org/wikipedia/commons/thumb/0/0f/Grosser_Panda.JPG/500px-Grosser_Panda.JPG\",\"width\":480,\"height\":320},"
        "\"original\":{\"source\":\"https://upload.wikimedia.org/wikipedia/commons/0/0f/Grosser_Panda.JPG\"}},"
        "\"2\":{\"index\":3,\"title\":\"Red Panda (acrobat)\",\"fullurl\":\"https://en.wikipedia.org/wiki/Red_Panda_(acrobat)\","
        "\"thumbnail\":{\"source\":\"https://thumb.wikimedia.org/wikipedia/commons/thumb/5/5b/acrobat.jpg/500px-acrobat.jpg\",\"width\":480,\"height\":320}},"
        "\"3\":{\"index\":2,\"title\":\"Red panda (disambiguation)\",\"fullurl\":\"https://en.wikipedia.org/wiki/Red_panda_(disambiguation)\","
        "\"thumbnail\":{\"source\":\"https://thumb.wikimedia.org/wikipedia/commons/d/da/disamb.jpg\",\"width\":480,\"height\":320}},"
        "\"4\":{\"index\":1,\"title\":\"Red panda\",\"fullurl\":\"https://en.wikipedia.org/wiki/Red_panda\","
        "\"thumbnail\":{\"source\":\"https://thumb.wikimedia.org/wikipedia/commons/thumb/e/e6/Red_Panda.jpg/500px-Red_Panda.jpg\",\"width\":480,\"height\":318},"
        "\"original\":{\"source\":\"https://upload.wikimedia.org/wikipedia/commons/e/e6/Red_Panda.jpg\"}}"
        "}}}";
    assert(tool_parse_wikipedia_pageimages(wp_json, "red panda", title, sizeof(title),
                                           snip, sizeof(snip), widget, sizeof(widget)) == 0);
    assert(assert_valid_json(widget));
    assert(strstr(widget, "\"type\":\"images\"") != NULL);
    assert(strstr(widget, "acrobat.jpg") == NULL && strstr(widget, "disamb.jpg") == NULL);
    const char *p_rp = strstr(widget, "Red_Panda.jpg");
    const char *p_gp = strstr(widget, "Grosser_Panda.JPG");
    assert(p_rp != NULL && p_gp != NULL && p_rp < p_gp);

    printf("PASS: test_rich_parsers_and_widgets\n");
}

static void test_youtube_and_itunes_regressions(void) {
    char title[160], snip[512], widget[4096], rewritten[256];

    /* 1. YouTube Format B (<script id="yt-initial-data">) with >900 KB preamble and window['ytInitialData'] at EOF. */
    const size_t pad_len = 920000u;
    const char *yt_mid =
        "<script id=\"yt-initial-data\" type=\"application/json\">{\"contents\":["
        "{\"videoRenderer\":{\"videoId\":\"HXJx8j7JpKY\","
        "\"title\":{\"runs\":[{\"text\":\"How to Tie a Tie | Windsor\"}]},"
        "\"ownerText\":{\"runs\":[{\"text\":\"defragmenteur\"}]},"
        "\"lengthText\":{\"simpleText\":\"3:01\"},"
        "\"shortViewCountText\":{\"simpleText\":\"97M views\"}}},"
        "{\"videoRenderer\":{\"videoId\":\"thGMPoX29Vs\","
        "\"title\":{\"runs\":[{\"text\":\"Easy Windsor Knot\"}]},"
        "\"ownerText\":{\"runs\":[{\"text\":\"defragmenteur\"}]},"
        "\"lengthText\":{\"simpleText\":\"2:22\"},"
        "\"shortViewCountText\":{\"simpleText\":\"3.6M views\"}}},"
        "{\"videoRenderer\":{\"videoId\":\"9BMhFmNzw-o\","
        "\"title\":{\"runs\":[{\"text\":\"Quick Tie Guide\"}]},"
        "\"ownerText\":{\"runs\":[{\"text\":\"Math Meeting\"}]},"
        "\"lengthText\":{\"simpleText\":\"1:50\"},"
        "\"shortViewCountText\":{\"simpleText\":\"69M views\"}}}"
        "]}</script><script>window['ytInitialData'] = JSON.parse(el.textContent);</script></body></html>";
    size_t html_len = pad_len + strlen(yt_mid);
    char *big_html = (char *)malloc(html_len + 1);
    assert(big_html != NULL);
    memset(big_html, ' ', pad_len);
    memcpy(big_html, "<html><body>", 12);
    memcpy(big_html + pad_len, yt_mid, strlen(yt_mid) + 1);

    assert(tool_parse_youtube_html(big_html, "how to tie a tie", title, sizeof(title),
                                   snip, sizeof(snip), widget, sizeof(widget)) == 0);
    assert(assert_valid_json(widget));
    assert(strstr(widget, "HXJx8j7JpKY") != NULL);
    assert(strstr(widget, "thGMPoX29Vs") != NULL);
    assert(strstr(widget, "9BMhFmNzw-o") != NULL);

    /* 2. Streaming YouTube parser end-to-end via BISCUIT_CURL_BIN with chunk boundary splits & --compressed check. */
    const char *fx_path = "/tmp/biscuit_yt_fixture.html";
    const char *mock_path = "/tmp/biscuit_yt_mock_curl.sh";
    FILE *ff = fopen(fx_path, "wb");
    assert(ff != NULL);
    /* Write HTML with "ytInitialData" ONLY at EOF and videoRenderers split across 4096-byte chunks. */
    const char *yt_mid_no_id =
        "<script type=\"application/json\">{\"contents\":["
        "{\"videoRenderer\":{\"videoId\":\"HXJx8j7JpKY\","
        "\"title\":{\"runs\":[{\"text\":\"Windsor Tie\"}]},"
        "\"ownerText\":{\"runs\":[{\"text\":\"defragmenteur\"}]},"
        "\"lengthText\":{\"simpleText\":\"3:01\"}}},"
        "{\"videoRenderer\":{\"videoId\":\"thGMPoX29Vs\","
        "\"title\":{\"runs\":[{\"text\":\"Easy Windsor\"}]},"
        "\"ownerText\":{\"runs\":[{\"text\":\"defragmenteur\"}]},"
        "\"lengthText\":{\"simpleText\":\"2:22\"}}},"
        "{\"videoRenderer\":{\"videoId\":\"9BMhFmNzw-o\","
        "\"title\":{\"runs\":[{\"text\":\"Quick Tie\"}]},"
        "\"ownerText\":{\"runs\":[{\"text\":\"Math Meeting\"}]},"
        "\"lengthText\":{\"simpleText\":\"1:50\"}}}"
        "]}</script><script>window['ytInitialData']=1;</script>";
    /* Position `"videoRenderer":` right across a 4096-byte read boundary (4090 bytes before it). */
    size_t pre = 917504u - 24u;
    char *fx_buf = (char *)malloc(pre + strlen(yt_mid_no_id) + 1);
    assert(fx_buf != NULL);
    memset(fx_buf, 'x', pre);
    memcpy(fx_buf, "<html>", 6);
    memcpy(fx_buf + pre, yt_mid_no_id, strlen(yt_mid_no_id));
    fwrite(fx_buf, 1, pre + strlen(yt_mid_no_id), ff);
    fclose(ff);
    free(fx_buf);
    free(big_html);

    FILE *mf = fopen(mock_path, "wb");
    assert(mf != NULL);
    fprintf(mf,
            "#!/bin/sh\n"
            "has_comp=0\n"
            "for a in \"$@\"; do [ \"$a\" = \"--compressed\" ] && has_comp=1; done\n"
            "[ \"$has_comp\" = \"1\" ] || exit 42\n"
            "exec dd if=%s bs=4096 2>/dev/null\n",
            fx_path);
    fclose(mf);
    assert(chmod(mock_path, 0755) == 0);

    const char *prev_curl = getenv("BISCUIT_CURL_BIN");
    char saved_curl[256] = "";
    if (prev_curl) snprintf(saved_curl, sizeof(saved_curl), "%s", prev_curl);
    assert(setenv("BISCUIT_CURL_BIN", mock_path, 1) == 0);

    BiscuitFastPathResult *res = (BiscuitFastPathResult *)calloc(1, sizeof(*res));
    assert(res != NULL);
    assert(tool_try_fast_path_ex("Send me a link to YouTube videos that show how to tie a tie", res) == 1);
    assert(strcmp(res->source, "youtube") == 0);
    assert(res->has_widget == 1 && assert_valid_json(res->widget_json));
    assert(strstr(res->widget_json, "HXJx8j7JpKY") != NULL);
    assert(strstr(res->widget_json, "thGMPoX29Vs") != NULL);
    assert(strstr(res->widget_json, "9BMhFmNzw-o") != NULL);
    free(res);

    if (saved_curl[0]) setenv("BISCUIT_CURL_BIN", saved_curl, 1);
    else unsetenv("BISCUIT_CURL_BIN");
    unlink(mock_path);
    unlink(fx_path);

    /* 3. tool_preserve_search_intent must NOT mangle YouTube fallback queries into verbose prompt. */
    assert(tool_preserve_search_intent("Send me a link to YouTube videos that show how to tie a tie",
                                         "how to tie a tie", rewritten, sizeof(rewritten)) == 0);
    assert(tool_preserve_search_intent("Send me a link to YouTube videos that show how to tie a tie",
                                         "Send me a link to YouTube videos that show how to tie a tie",
                                         rewritten, sizeof(rewritten)) == 1);
    assert(strcmp(rewritten, "how to tie a tie") == 0);
    assert(tool_preserve_search_intent("Send me a link to YouTube videos that show how to tie a tie",
                                         "capital of France", rewritten, sizeof(rewritten)) == 1);
    assert(strcmp(rewritten, "how to tie a tie") == 0);

    /* 4. iTunes exact-title earliest original release preference + dedup + >8 item window
     *    (The Weeknd 2019 at idx 9 beats Teddy Swims 2020 at idx 1). */
    const char *blinding_json =
        "{\"resultCount\":11,\"results\":["
        "{\"kind\":\"song\",\"trackName\":\"Blinding Lights (Remix)\",\"artistName\":\"The Weeknd & ROSALÍA\","
        "\"collectionName\":\"Blinding Lights (Remix) - Single\",\"releaseDate\":\"2020-12-04T12:00:00Z\","
        "\"primaryGenreName\":\"R&B/Soul\",\"trackTimeMillis\":216123},"
        "{\"kind\":\"song\",\"trackName\":\"Blinding Lights\",\"artistName\":\"Teddy Swims\","
        "\"collectionName\":\"Blinding Lights - Single\",\"releaseDate\":\"2020-05-15T12:00:00Z\","
        "\"primaryGenreName\":\"Pop\",\"trackTimeMillis\":214875},"
        "{\"kind\":\"song\",\"trackName\":\"Blinding Lights\",\"artistName\":\"KIDZ BOP Kids\","
        "\"collectionName\":\"KIDZ BOP 2021\",\"releaseDate\":\"2020-04-17T12:00:00Z\","
        "\"primaryGenreName\":\"Children's Music\",\"trackTimeMillis\":179247},"
        "{\"kind\":\"song\",\"trackName\":\"Blinding Lights (Country Version)\",\"artistName\":\"Tebey\","
        "\"collectionName\":\"Blinding Lights - Single\",\"releaseDate\":\"2024-03-09T08:00:00Z\",\"trackTimeMillis\":186009},"
        "{\"kind\":\"song\",\"trackName\":\"Blinding Lights (Live)\",\"artistName\":\"Cover Band 1\","
        "\"collectionName\":\"Live\",\"releaseDate\":\"2022-01-01T00:00:00Z\",\"trackTimeMillis\":190000},"
        "{\"kind\":\"song\",\"trackName\":\"Blinding Lights (Acoustic)\",\"artistName\":\"Cover Band 2\","
        "\"collectionName\":\"Acoustic\",\"releaseDate\":\"2022-02-01T00:00:00Z\",\"trackTimeMillis\":190000},"
        "{\"kind\":\"song\",\"trackName\":\"Blinding Lights (Piano Version)\",\"artistName\":\"Piano Tribute Players\","
        "\"collectionName\":\"Piano\",\"releaseDate\":\"2020-04-17T12:00:00Z\",\"trackTimeMillis\":121000},"
        "{\"kind\":\"song\",\"trackName\":\"Blinding Lights\",\"artistName\":\"Rockabye Baby!\","
        "\"collectionName\":\"Lullaby Renditions of the Weeknd\",\"releaseDate\":\"2021-09-10T12:00:00Z\",\"trackTimeMillis\":186093},"
        "{\"kind\":\"song\",\"trackName\":\"Blinding Lights\",\"artistName\":\"All Time Low\","
        "\"collectionName\":\"Blinding Lights - Single\",\"releaseDate\":\"2021-07-30T12:00:00Z\","
        "\"primaryGenreName\":\"Rock\",\"trackTimeMillis\":193152},"
        "{\"kind\":\"song\",\"trackName\":\"Blinding Lights\",\"artistName\":\"The Weeknd\","
        "\"collectionName\":\"After Hours\",\"releaseDate\":\"2019-11-29T08:00:00Z\","
        "\"primaryGenreName\":\"R&B/Soul\",\"trackTimeMillis\":200046},"
        "{\"kind\":\"song\",\"trackName\":\"Blinding Lights\",\"artistName\":\"The Weeknd\","
        "\"collectionName\":\"After Hours (Deluxe)\",\"releaseDate\":\"2019-11-29T08:00:00Z\","
        "\"primaryGenreName\":\"R&B/Soul\",\"trackTimeMillis\":200046}"
        "]}";
    assert(tool_parse_itunes_music(blinding_json, "blinding lights", title, sizeof(title),
                                   snip, sizeof(snip), widget, sizeof(widget)) == 0);
    assert(strcmp(title, "Blinding Lights - The Weeknd") == 0);
    assert(assert_valid_json(widget));
    assert(strstr(widget, "\"album\":\"After Hours\"") != NULL);
    /* Duplicate After Hours (Deluxe) entry must be deduplicated out of top 3. */
    assert(strstr(widget, "After Hours (Deluxe)") == NULL);
    assert(strstr(widget, "Teddy Swims") != NULL);

    /* 5. Artist query guard ("Daft Punk") must keep Apple relevance order and NOT pick Pentatonix medley. */
    const char *daft_json =
        "{\"resultCount\":5,\"results\":["
        "{\"kind\":\"song\",\"trackName\":\"Get Lucky\",\"artistName\":\"Daft Punk, Pharrell Williams & Nile Rodgers\","
        "\"collectionName\":\"Random Access Memories\",\"releaseDate\":\"2013-04-19T07:00:00Z\",\"trackTimeMillis\":369629},"
        "{\"kind\":\"song\",\"trackName\":\"One More Time\",\"artistName\":\"Daft Punk\","
        "\"collectionName\":\"Discovery\",\"releaseDate\":\"2000-11-30T08:00:00Z\",\"trackTimeMillis\":320357},"
        "{\"kind\":\"song\",\"trackName\":\"Around the World\",\"artistName\":\"Daft Punk\","
        "\"collectionName\":\"Homework\",\"releaseDate\":\"1997-01-20T08:00:00Z\",\"trackTimeMillis\":429533},"
        "{\"kind\":\"song\",\"trackName\":\"Da Funk\",\"artistName\":\"Daft Punk\","
        "\"collectionName\":\"Homework\",\"releaseDate\":\"1995-05-08T07:00:00Z\",\"trackTimeMillis\":328680},"
        "{\"kind\":\"song\",\"trackName\":\"Daft Punk\",\"artistName\":\"Pentatonix\","
        "\"collectionName\":\"PTX, Vol. II - EP\",\"releaseDate\":\"2013-11-05T08:00:00Z\",\"trackTimeMillis\":248546}"
        "]}";
    assert(tool_parse_itunes_music(daft_json, "Daft Punk", title, sizeof(title),
                                   snip, sizeof(snip), widget, sizeof(widget)) == 0);
    assert(strstr(title, "Get Lucky") == title);
    assert(strstr(widget, "Pentatonix") == NULL);
    const char *p_gl = strstr(widget, "Get Lucky");
    const char *p_omt = strstr(widget, "One More Time");
    assert(p_gl != NULL && p_omt != NULL && p_gl < p_omt);

    /* 6. Starboy with "(feat. Daft Punk)" must beat Piano Dreamers cover. */
    const char *starboy_json =
        "{\"resultCount\":2,\"results\":["
        "{\"kind\":\"song\",\"trackName\":\"Starboy\",\"artistName\":\"Piano Dreamers\","
        "\"collectionName\":\"35 Piano Pop Hits of 2016\",\"releaseDate\":\"2016-11-04T12:00:00Z\",\"trackTimeMillis\":230000},"
        "{\"kind\":\"song\",\"trackName\":\"Starboy (feat. Daft Punk)\",\"artistName\":\"The Weeknd\","
        "\"collectionName\":\"Starboy\",\"releaseDate\":\"2016-09-21T12:00:00Z\",\"trackTimeMillis\":230453}"
        "]}";
    assert(tool_parse_itunes_music(starboy_json, "Starboy", title, sizeof(title),
                                   snip, sizeof(snip), widget, sizeof(widget)) == 0);
    assert(strcmp(title, "Starboy (feat. Daft Punk) - The Weeknd") == 0);

    printf("PASS: test_youtube_and_itunes_regressions\n");
}

int main(void) {
    test_bill_split_word_numbers_and_widget();
    test_letter_count_fast_path();
    test_place_abbrev_expansion();
    test_rich_trigger_detection();
    test_rich_parsers_and_widgets();
    test_youtube_and_itunes_regressions();
    printf("ALL RICH TOOL TESTS PASSED!\n");
    return 0;
}
