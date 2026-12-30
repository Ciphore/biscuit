/* Benchmark & live verification harness for BFIX v1 (scratch/models/biscuit-facts.bfix).
 * Compile:
 *   cc -O3 -std=c11 -Wall -Wextra -Werror -pthread -Iengine/src \
 *     engine/src/flash_index.c engine/src/tools.c engine/tools/bench_flash_index.c \
 *     -o engine/build/bench_flash_index -pthread -lm
 */
#if !defined(_POSIX_C_SOURCE) && !defined(_GNU_SOURCE)
#define _POSIX_C_SOURCE 200809L
#endif

#include "flash_index.h"
#include "tools.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

void engine_read_thermals(double *out_cpu_c, double *out_soc_c) {
    if (out_cpu_c) *out_cpu_c = 42.0;
    if (out_soc_c) *out_soc_c = 40.0;
}

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

static int cmp_double(const void *a, const void *b) {
    double da = *(const double *)a;
    double db = *(const double *)b;
    return (da > db) - (da < db);
}

static uint64_t g_rng = 0x517cc1b727220a95ULL;
static uint64_t next_u64(void) {
    uint64_t x = g_rng;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    g_rng = x;
    return x * 0x2545f4914f6cdd1dULL;
}

int main(int argc, char **argv) {
    const char *path = (argc > 1) ? argv[1] : "scratch/models/biscuit-facts.bfix";
    int n_iters = (argc > 2) ? atoi(argv[2]) : 1000;
    if (n_iters < 10) n_iters = 10;
    if (n_iters > 10000) n_iters = 10000;

    flash_index_t fi;
    if (flash_index_open(&fi, path) != 0) {
        fprintf(stderr, "ERROR: failed to open %s\n", path);
        return 1;
    }

    printf("BFIX v1 opened: %s\n", path);
    printf("  file_size=%llu bytes (%.2f MiB)\n",
           (unsigned long long)fi.file_size,
           (double)fi.file_size / (1024.0 * 1024.0));
    printf("  num_entries=%u num_blocks=%u max_block_raw=%u crc32=0x%08x\n",
           fi.num_entries, fi.num_blocks, fi.max_block_raw, fi.crc32);
    printf("  handle_struct_bytes=%zu (zero permanent RAM index/data cache)\n", sizeof(fi));

    /* Collect n_iters random real keys outside the timed loop. */
    char (*keys)[BFIX_MAX_KEY_LEN + 1] = calloc((size_t)n_iters, sizeof(*keys));
    double *lat = calloc((size_t)n_iters, sizeof(double));
    if (!keys || !lat) {
        fprintf(stderr, "OOM\n");
        free(keys);
        free(lat);
        flash_index_close(&fi);
        return 1;
    }

    for (int i = 0; i < n_iters; i++) {
        uint32_t idx = (uint32_t)(next_u64() % (uint64_t)fi.num_entries);
        if (flash_index_get_key(&fi, idx, keys[i], sizeof(keys[i])) != 0) {
            fprintf(stderr, "ERROR: flash_index_get_key(%u) failed\n", idx);
            free(keys);
            free(lat);
            flash_index_close(&fi);
            return 1;
        }
    }

    char title[160], snip[512];
    int hits = 0;
    double sum = 0.0;
    for (int i = 0; i < n_iters; i++) {
        double t0 = now_ms();
        int rc = flash_index_lookup(&fi, keys[i], title, sizeof(title), snip, sizeof(snip));
        double dt = now_ms() - t0;
        lat[i] = dt;
        sum += dt;
        if (rc == 0) hits++;
        else fprintf(stderr, "MISS on real key '%s'!\n", keys[i]);
    }
    qsort(lat, (size_t)n_iters, sizeof(double), cmp_double);
    printf("Random hit benchmark (%d lookups): hits=%d/%d | min=%.4f ms p50=%.4f ms p95=%.4f ms p99=%.4f ms max=%.4f ms mean=%.4f ms\n",
           n_iters, hits, n_iters,
           lat[0],
           lat[n_iters / 2],
           lat[(int)(n_iters * 0.95)],
           lat[(int)(n_iters * 0.99)],
           lat[n_iters - 1],
           sum / (double)n_iters);

    /* Miss benchmark */
    int misses = 0;
    sum = 0.0;
    for (int i = 0; i < n_iters; i++) {
        char mkey[48];
        snprintf(mkey, sizeof(mkey), "zzzz_nonexistent_key_%06d", i);
        double t0 = now_ms();
        int rc = flash_index_lookup(&fi, mkey, title, sizeof(title), snip, sizeof(snip));
        double dt = now_ms() - t0;
        lat[i] = dt;
        sum += dt;
        if (rc != 0) misses++;
    }
    qsort(lat, (size_t)n_iters, sizeof(double), cmp_double);
    printf("Random miss benchmark (%d lookups): misses=%d/%d | p50=%.4f ms p95=%.4f ms max=%.4f ms\n",
           n_iters, misses, n_iters,
           lat[n_iters / 2],
           lat[(int)(n_iters * 0.95)],
           lat[n_iters - 1]);

    flash_index_close(&fi);
    free(keys);
    free(lat);

    /* End-to-end tool_web_search verification (only run full query list on large index). */
    if (tool_set_flash_index(path) != 0) {
        fprintf(stderr, "ERROR: tool_set_flash_index failed\n");
        return 1;
    }

    static const char *kQueries[] = {
        "What is photosynthesis?",
        "What is the chemical symbol for sodium?",
        "Who invented the telephone?",
        "What is DNS?",
        "What is the speed of light?",
        "Who wrote 1984?",
        "What is osmosis?",
        "What is the boiling point of water?",
        "What is the atomic number of gold?",
        "What is the height of Mount Everest?",
        NULL
    };
    printf("\nSample tool_web_search() lookups:\n");
    int sample_ok = 0, sample_total = 0;
    for (int i = 0; kQueries[i]; i++) {
        sample_total++;
        char src[32], err[128];
        src[0] = title[0] = snip[0] = err[0] = '\0';
        double t0 = now_ms();
        int rc = tool_web_search(kQueries[i], 1000, src, sizeof(src),
                                 title, sizeof(title), snip, sizeof(snip),
                                 err, sizeof(err));
        double dt = now_ms() - t0;
        printf("  [%s] %.3f ms | src=%s | %s => %s\n",
               (rc == 0 && strcmp(src, "flash_emmc") == 0) ? "OK" : "FALLBACK",
               dt, src, title, snip);
        if (rc == 0 && strcmp(src, "flash_emmc") == 0) sample_ok++;
    }
    tool_close_flash_index();
    printf("Sample flash_emmc hits: %d/%d\n", sample_ok, sample_total);

    return (hits == n_iters && misses == n_iters && sample_ok == sample_total) ? 0 : 2;
}
