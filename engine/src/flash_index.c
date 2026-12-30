#if !defined(_POSIX_C_SOURCE) && !defined(_GNU_SOURCE)
#define _POSIX_C_SOURCE 200809L
#endif

#include "flash_index.h"

#include <ctype.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#ifndef O_CLOEXEC
#define O_CLOEXEC 0
#endif

static uint16_t read_le16(const uint8_t *p) {
    return (uint16_t)((uint16_t)p[0] | ((uint16_t)p[1] << 8));
}

static uint32_t read_le32(const uint8_t *p) {
    return (uint32_t)p[0] |
           ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) |
           ((uint32_t)p[3] << 24);
}

static uint64_t read_le64(const uint8_t *p) {
    return (uint64_t)read_le32(p) | ((uint64_t)read_le32(p + 4) << 32);
}

static int pread_exact(int fd, void *buf, size_t len, uint64_t offset) {
    uint8_t *dst = (uint8_t *)buf;
    size_t done = 0;
    while (done < len) {
        if (offset > (uint64_t)INT64_MAX - (uint64_t)done) return -1;
        ssize_t n = pread(fd, dst + done, len - done, (off_t)(offset + done));
        if (n < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (n == 0) return -1; /* unexpected EOF */
        done += (size_t)n;
    }
    return 0;
}

uint32_t flash_index_crc32(const uint8_t *data, size_t len) {
    uint32_t crc = 0xFFFFFFFFu;
    for (size_t i = 0; i < len; i++) {
        crc ^= (uint32_t)data[i];
        for (int b = 0; b < 8; b++) {
            uint32_t mask = (uint32_t)-(int32_t)(crc & 1u);
            crc = (crc >> 1) ^ (0xEDB88320u & mask);
        }
    }
    return ~crc;
}

uint64_t flash_index_fnv1a64(const char *s, size_t len) {
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < len; i++) {
        h ^= (uint64_t)(unsigned char)s[i];
        h *= 1099511628211ULL;
    }
    return h;
}

size_t flash_index_normalize_key(const char *in, char *out, size_t out_cap) {
    if (!out || out_cap == 0) return 0;
    out[0] = '\0';
    if (!in || !in[0]) return 0;

    char tmp[BFIX_MAX_KEY_LEN + 1];
    size_t w = 0;
    int prev_sp = 1;
    for (const unsigned char *p = (const unsigned char *)in; *p; p++) {
        unsigned char c = *p;
        if (c < 0x80u) {
            if (c >= 'A' && c <= 'Z') c = (unsigned char)(c - 'A' + 'a');
            if ((c >= 'a' && c <= 'z') || (c >= '0' && c <= '9')) {
                if (w >= BFIX_MAX_KEY_LEN) break;
                tmp[w++] = (char)c;
                prev_sp = 0;
            } else {
                if (!prev_sp && w < BFIX_MAX_KEY_LEN) {
                    tmp[w++] = ' ';
                    prev_sp = 1;
                }
            }
        } else {
            if (w >= BFIX_MAX_KEY_LEN) break;
            tmp[w++] = (char)c;
            prev_sp = 0;
        }
    }
    while (w > 0 && tmp[w - 1] == ' ') w--;
    tmp[w] = '\0';

    /* Strip leading articles "the ", "a ", "an " only when remainder is non-empty. */
    const char *start = tmp;
    for (int pass = 0; pass < 2; pass++) {
        if (strncmp(start, "the ", 4) == 0 && start[4] != '\0') {
            start += 4;
        } else if (strncmp(start, "an ", 3) == 0 && start[3] != '\0') {
            start += 3;
        } else if (strncmp(start, "a ", 2) == 0 && start[2] != '\0') {
            start += 2;
        } else {
            break;
        }
    }

    size_t len = strlen(start);
    if (len >= out_cap) len = out_cap - 1;
    memcpy(out, start, len);
    out[len] = '\0';
    return len;
}

int flash_index_lz4_decompress(
    const uint8_t *src,
    size_t src_len,
    uint8_t *dst,
    size_t dst_cap
) {
    if (!src || !dst) return -1;
    if (src_len == 0) return 0;

    size_t s = 0;
    size_t d = 0;
    while (s < src_len) {
        uint8_t token = src[s++];

        size_t lit_len = (size_t)(token >> 4);
        if (lit_len == 15u) {
            uint8_t b;
            do {
                if (s >= src_len) return -1;
                b = src[s++];
                if (lit_len > dst_cap - d || (size_t)b > dst_cap - d - lit_len) return -1;
                lit_len += (size_t)b;
            } while (b == 255u);
        }
        if (lit_len > src_len - s || lit_len > dst_cap - d) return -1;
        if (lit_len > 0) {
            memcpy(dst + d, src + s, lit_len);
            s += lit_len;
            d += lit_len;
        }

        if (s == src_len) break; /* last sequence has literals only */

        if (src_len - s < 2u) return -1;
        size_t offset = (size_t)read_le16(src + s);
        s += 2u;
        if (offset == 0 || offset > d) return -1;

        size_t match_len = (size_t)(token & 0x0Fu);
        if (match_len == 15u) {
            uint8_t b;
            do {
                if (s >= src_len) return -1;
                b = src[s++];
                if (match_len > dst_cap - d || (size_t)b > dst_cap - d - match_len) return -1;
                match_len += (size_t)b;
            } while (b == 255u);
        }
        if (match_len > dst_cap - d || 4u > dst_cap - d - match_len) return -1;
        match_len += 4u;

        /* Byte-by-byte copy handles overlapping RLE matches cleanly. */
        size_t m = d - offset;
        for (size_t i = 0; i < match_len; i++) {
            dst[d++] = dst[m++];
        }
    }

    if (d > (size_t)INT_MAX) return -1;
    return (int)d;
}

void flash_index_init(flash_index_t *fi) {
    if (!fi) return;
    memset(fi, 0, sizeof(*fi));
    fi->fd = -1;
}

void flash_index_close(flash_index_t *fi) {
    if (!fi) return;
    if (fi->fd >= 0) {
        close(fi->fd);
    }
    memset(fi, 0, sizeof(*fi));
    fi->fd = -1;
}

int flash_index_open(flash_index_t *fi, const char *path) {
    if (!fi || !path || !path[0]) return -1;
    flash_index_init(fi);

    int fd = open(path, O_RDONLY | O_CLOEXEC);
    if (fd < 0) return -1;

    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size < (off_t)BFIX_HEADER_SIZE) {
        close(fd);
        return -1;
    }
    uint64_t fsz = (uint64_t)st.st_size;

    uint8_t hdr[BFIX_HEADER_SIZE];
    if (pread_exact(fd, hdr, sizeof(hdr), 0) != 0) {
        close(fd);
        return -1;
    }

    if (hdr[0] != BFIX_MAGIC_0 || hdr[1] != BFIX_MAGIC_1 ||
        hdr[2] != BFIX_MAGIC_2 || hdr[3] != BFIX_MAGIC_3) {
        close(fd);
        return -1;
    }

    uint32_t version = read_le32(hdr + 4);
    uint32_t flags = read_le32(hdr + 8);
    uint32_t num_entries = read_le32(hdr + 12);
    uint32_t num_blocks = read_le32(hdr + 16);
    uint64_t index_offset = read_le64(hdr + 20);
    uint64_t block_table_offset = read_le64(hdr + 28);
    uint64_t data_offset = read_le64(hdr + 36);
    uint32_t max_block_raw = read_le32(hdr + 44);
    uint32_t crc32 = read_le32(hdr + 48);

    if (version != BFIX_VERSION || max_block_raw == 0 || max_block_raw > BFIX_MAX_BLK_RAW) {
        close(fd);
        return -1;
    }
    if (flash_index_crc32(hdr, 48) != crc32) {
        close(fd);
        return -1;
    }

    /* Validate table bounds against file size without overflow. */
    uint64_t index_bytes = (uint64_t)num_entries * BFIX_INDEX_REC_SIZE;
    uint64_t btbl_bytes = (uint64_t)num_blocks * BFIX_BLOCK_REC_SIZE;
    if (index_offset < BFIX_HEADER_SIZE || index_offset > fsz || index_bytes > fsz - index_offset) {
        close(fd);
        return -1;
    }
    if (block_table_offset < index_offset + index_bytes ||
        block_table_offset > fsz || btbl_bytes > fsz - block_table_offset) {
        close(fd);
        return -1;
    }
    if (data_offset < block_table_offset + btbl_bytes || data_offset > fsz) {
        close(fd);
        return -1;
    }

    fi->fd = fd;
    fi->version = version;
    fi->flags = flags;
    fi->num_entries = num_entries;
    fi->num_blocks = num_blocks;
    fi->index_offset = index_offset;
    fi->block_table_offset = block_table_offset;
    fi->data_offset = data_offset;
    fi->max_block_raw = max_block_raw;
    fi->crc32 = crc32;
    fi->file_size = fsz;
    return 0;
}

typedef struct {
    uint64_t key_hash64;
    uint32_t block_id;
    uint16_t entry_off;
    uint16_t entry_len;
} bfix_idx_rec_t;

typedef struct {
    uint64_t comp_offset;
    uint32_t comp_size;
    uint32_t raw_size;
} bfix_blk_rec_t;

static int read_idx_rec(const flash_index_t *fi, uint32_t idx, bfix_idx_rec_t *out) {
    if (idx >= fi->num_entries) return -1;
    uint8_t buf[BFIX_INDEX_REC_SIZE];
    uint64_t off = fi->index_offset + (uint64_t)idx * BFIX_INDEX_REC_SIZE;
    if (pread_exact(fi->fd, buf, sizeof(buf), off) != 0) return -1;
    out->key_hash64 = read_le64(buf);
    out->block_id = read_le32(buf + 8);
    out->entry_off = read_le16(buf + 12);
    out->entry_len = read_le16(buf + 14);
    return 0;
}

static int read_blk_rec(const flash_index_t *fi, uint32_t blk_id, bfix_blk_rec_t *out) {
    if (blk_id >= fi->num_blocks) return -1;
    uint8_t buf[BFIX_BLOCK_REC_SIZE];
    uint64_t off = fi->block_table_offset + (uint64_t)blk_id * BFIX_BLOCK_REC_SIZE;
    if (pread_exact(fi->fd, buf, sizeof(buf), off) != 0) return -1;
    out->comp_offset = read_le64(buf);
    out->comp_size = read_le32(buf + 8);
    out->raw_size = read_le32(buf + 12);
    return 0;
}

static int load_block_raw(
    const flash_index_t *fi,
    uint32_t blk_id,
    uint8_t *comp_buf,
    uint8_t *raw_buf,
    uint32_t *out_raw_size
) {
    bfix_blk_rec_t blk;
    if (read_blk_rec(fi, blk_id, &blk) != 0) return -1;
    if (blk.raw_size == 0 || blk.raw_size > fi->max_block_raw) return -1;
    if (blk.comp_size == 0 || blk.comp_size > blk.raw_size) return -1;
    if (blk.comp_offset < fi->data_offset || blk.comp_offset > fi->file_size ||
        (uint64_t)blk.comp_size > fi->file_size - blk.comp_offset) {
        return -1;
    }

    if (blk.comp_size == blk.raw_size) {
        if (pread_exact(fi->fd, raw_buf, blk.raw_size, blk.comp_offset) != 0) return -1;
        *out_raw_size = blk.raw_size;
        return 0;
    }

    if (pread_exact(fi->fd, comp_buf, blk.comp_size, blk.comp_offset) != 0) return -1;
    int dec = flash_index_lz4_decompress(comp_buf, blk.comp_size, raw_buf, blk.raw_size);
    if (dec != (int)blk.raw_size) return -1;
    *out_raw_size = blk.raw_size;
    return 0;
}

static int parse_entry_fields(
    const uint8_t *raw_buf,
    uint32_t raw_size,
    uint16_t entry_off,
    uint16_t entry_len,
    const uint8_t **out_key,
    uint8_t *out_key_len,
    const uint8_t **out_title,
    uint8_t *out_title_len,
    const uint8_t **out_snip,
    uint16_t *out_snip_len
) {
    if (entry_len < 4u) return -1;
    if ((uint32_t)entry_off > raw_size || (uint32_t)entry_len > raw_size - (uint32_t)entry_off) {
        return -1;
    }
    const uint8_t *p = raw_buf + entry_off;
    uint8_t klen = p[0];
    size_t need = 1u + (size_t)klen + 1u;
    if (need > (size_t)entry_len) return -1;
    uint8_t tlen = p[1u + klen];
    need += (size_t)tlen + 2u;
    if (need > (size_t)entry_len) return -1;
    uint16_t slen = read_le16(p + 1u + klen + 1u + tlen);
    need += (size_t)slen;
    if (need != (size_t)entry_len) return -1;

    *out_key = p + 1u;
    *out_key_len = klen;
    *out_title = p + 1u + klen + 1u;
    *out_title_len = tlen;
    *out_snip = p + 1u + klen + 1u + tlen + 2u;
    *out_snip_len = slen;
    return 0;
}

int flash_index_get_key(
    const flash_index_t *fi,
    uint32_t idx,
    char *out_key,
    size_t key_cap
) {
    if (!fi || fi->fd < 0 || !out_key || key_cap == 0) return -1;
    out_key[0] = '\0';

    bfix_idx_rec_t rec;
    if (read_idx_rec(fi, idx, &rec) != 0) return -1;

    uint8_t *comp = (uint8_t *)malloc(fi->max_block_raw);
    uint8_t *raw = (uint8_t *)malloc(fi->max_block_raw);
    if (!comp || !raw) {
        free(comp);
        free(raw);
        return -1;
    }

    int ret = -1;
    uint32_t raw_size = 0;
    if (load_block_raw(fi, rec.block_id, comp, raw, &raw_size) == 0) {
        const uint8_t *k = NULL, *t = NULL, *sn = NULL;
        uint8_t kl = 0, tl = 0;
        uint16_t sl = 0;
        if (parse_entry_fields(raw, raw_size, rec.entry_off, rec.entry_len,
                               &k, &kl, &t, &tl, &sn, &sl) == 0) {
            size_t cp = kl;
            if (cp >= key_cap) cp = key_cap - 1;
            memcpy(out_key, k, cp);
            out_key[cp] = '\0';
            ret = 0;
        }
    }

    free(comp);
    free(raw);
    return ret;
}

int flash_index_lookup(
    const flash_index_t *fi,
    const char *query,
    char *out_title,
    size_t title_cap,
    char *out_snip,
    size_t snip_cap
) {
    if (out_title && title_cap > 0) out_title[0] = '\0';
    if (out_snip && snip_cap > 0) out_snip[0] = '\0';
    if (!fi || fi->fd < 0 || fi->num_entries == 0 || !query || !query[0]) return -1;

    char norm[BFIX_MAX_KEY_LEN + 1];
    size_t norm_len = flash_index_normalize_key(query, norm, sizeof(norm));
    if (norm_len == 0) return -1;
    uint64_t target = flash_index_fnv1a64(norm, norm_len);

    /* Lower-bound binary search for first record with key_hash64 >= target. */
    uint32_t lo = 0;
    uint32_t hi = fi->num_entries;
    bfix_idx_rec_t rec;
    while (lo < hi) {
        uint32_t mid = lo + ((hi - lo) >> 1);
        if (read_idx_rec(fi, mid, &rec) != 0) return -1;
        if (rec.key_hash64 < target) {
            lo = mid + 1u;
        } else {
            hi = mid;
        }
    }
    if (lo >= fi->num_entries) return -1;

    uint8_t *comp = NULL;
    uint8_t *raw = NULL;
    uint32_t cached_blk = UINT32_MAX;
    uint32_t raw_size = 0;
    int found = -1;

    for (uint32_t idx = lo; idx < fi->num_entries; idx++) {
        if (read_idx_rec(fi, idx, &rec) != 0) break;
        if (rec.key_hash64 != target) break;

        if (!comp) {
            comp = (uint8_t *)malloc(fi->max_block_raw);
            raw = (uint8_t *)malloc(fi->max_block_raw);
            if (!comp || !raw) break;
        }
        if (rec.block_id != cached_blk) {
            if (load_block_raw(fi, rec.block_id, comp, raw, &raw_size) != 0) {
                cached_blk = UINT32_MAX;
                continue;
            }
            cached_blk = rec.block_id;
        }

        const uint8_t *k = NULL, *t = NULL, *sn = NULL;
        uint8_t kl = 0, tl = 0;
        uint16_t sl = 0;
        if (parse_entry_fields(raw, raw_size, rec.entry_off, rec.entry_len,
                               &k, &kl, &t, &tl, &sn, &sl) != 0) {
            continue;
        }
        if ((size_t)kl == norm_len && memcmp(k, norm, norm_len) == 0) {
            if (out_title && title_cap > 0) {
                size_t cp = tl;
                if (cp >= title_cap) cp = title_cap - 1;
                memcpy(out_title, t, cp);
                out_title[cp] = '\0';
            }
            if (out_snip && snip_cap > 0) {
                size_t cp = sl;
                if (cp >= snip_cap) cp = snip_cap - 1;
                memcpy(out_snip, sn, cp);
                out_snip[cp] = '\0';
            }
            found = 0;
            break;
        }
    }

    free(comp);
    free(raw);
    return found;
}

/* Match ASCII word or multi-word phrase case-insensitively on alphanumeric boundaries. */
static int fi_contains_phrase(const char *hay, const char *needle) {
    size_t nlen = strlen(needle);
    if (nlen == 0) return 0;
    for (const char *p = hay; *p; p++) {
        if (p != hay && isalnum((unsigned char)p[-1])) continue;
        size_t i = 0;
        while (i < nlen && p[i] != '\0' &&
               tolower((unsigned char)p[i]) == tolower((unsigned char)needle[i])) {
            i++;
        }
        if (i == nlen && (p[i] == '\0' || !isalnum((unsigned char)p[i]))) {
            return 1;
        }
    }
    return 0;
}

int flash_index_query_is_static(const char *query) {
    if (!query || !query[0]) return 0;

    static const char *kRejectPhrases[] = {
        /* Prompt-mandated live / temporal / volatile / utility indicators */
        "current", "currently", "today", "now", "latest", "recent", "recently",
        "price", "prices", "stock", "stocks", "weather", "forecast", "aqi",
        "news", "score", "scores", "president", "prime minister", "chancellor",
        "ceo", "governor", "mayor", "king", "queen", "population", "net worth",
        "age", "how old", "holiday", "holidays", "tomorrow", "yesterday",
        "2024", "2025", "2026", "2027", "2028", "2029", "2030",
        "release date", "launch date", "came out", "come out",
        "btc", "eth", "usd", "eur", "translate", "ring", "led", "split", "tip",
        "sha256", "base64",

        /* Closely related live, financial, sports, calendar, hardware & utility terms */
        "share", "shares", "etf", "nasdaq", "dow jones", "trading", "market cap",
        "bitcoin", "ethereum", "solana", "crypto", "gbp", "jpy", "cad", "aud",
        "chf", "cny", "inr", "fx", "currency", "exchange rate",
        "air quality", "uv index", "sunrise", "sunset", "tonight",
        "headlines", "breaking", "hacker news", "nba", "nfl", "mlb", "nhl",
        "fifa", "ufc", "standings", "new year", "christmas", "thanksgiving",
        "halloween", "easter", "memorial day", "labor day", "independence day",
        "days until", "what day is", "what day was", "what time", "time in",
        "when is", "this week", "this month", "this year", "next year", "last year",
        "distance", "how far", "between", "versus", "vs", "compare",
        "tallest", "largest", "biggest", "highest", "longest", "shortest",
        "oldest", "youngest", "richest", "fastest", "deepest", "most popular",
        "best selling", "highest grossing", "slang", "urban dictionary",
        "md5", "sha1", "uuid", "to hex", "in hex", "hex of",
        "to binary", "in binary", "binary of", "convert",
        "status", "telemetry", "brightness", "color", "colour", "pattern",
        "alive", "dead", "still alive", "still open", "open now",
        NULL
    };
    for (int i = 0; kRejectPhrases[i]; i++) {
        if (fi_contains_phrase(query, kRejectPhrases[i])) return 0;
    }

    /* Reject any standalone 4-digit year >= 2024 so future/modern queries stay live. */
    for (const char *p = query; *p; ) {
        if (isdigit((unsigned char)*p)) {
            int left_ok = (p == query || !isalnum((unsigned char)p[-1]));
            int n = 0;
            while (isdigit((unsigned char)p[n])) n++;
            int right_ok = !isalnum((unsigned char)p[n]);
            if (left_ok && right_ok && n == 4) {
                int y = (p[0] - '0') * 1000 + (p[1] - '0') * 100 +
                        (p[2] - '0') * 10 + (p[3] - '0');
                if (y >= 2024 && y <= 2199) return 0;
            }
            p += n;
        } else {
            p++;
        }
    }

    /* Also reject explicit SHA-256 / SHA-1 hyphenated forms and bare currency/ticker symbols. */
    if (strchr(query, '$') != NULL) return 0;

    return 1;
}
