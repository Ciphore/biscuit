#ifndef BISCUIT_FLASH_INDEX_H
#define BISCUIT_FLASH_INDEX_H

#include <stddef.h>
#include <stdint.h>

/*
 * BFIX v1 — Zero-RAM eMMC Offline World-Fact Flash Index
 *
 * All multi-byte integers are stored little-endian.
 *
 * Header (64 bytes):
 *   0..3   : magic[4] = "BFIX"
 *   4..7   : uint32_t version = 1
 *   8..11  : uint32_t flags = 0
 *   12..15 : uint32_t num_entries
 *   16..19 : uint32_t num_blocks
 *   20..27 : uint64_t index_offset
 *   28..35 : uint64_t block_table_offset
 *   36..43 : uint64_t data_offset
 *   44..47 : uint32_t max_block_raw (typically 16384)
 *   48..51 : uint32_t crc32 (IEEE CRC32 of header bytes 0..47)
 *   52..63 : reserved (zero)
 *
 * Sorted Index Table (num_entries * 16 bytes, ascending key_hash64):
 *   0..7   : uint64_t key_hash64 (FNV-1a 64-bit of normalized key)
 *   8..11  : uint32_t block_id
 *   12..13 : uint16_t entry_off (offset inside decompressed block)
 *   14..15 : uint16_t entry_len (byte length of serialized entry)
 *
 * Block Table (num_blocks * 16 bytes):
 *   0..7   : uint64_t comp_offset (absolute file offset)
 *   8..11  : uint32_t comp_size
 *   12..15 : uint32_t raw_size (if comp_size == raw_size, stored uncompressed)
 *
 * Serialized Entry inside decompressed block:
 *   [uint8_t key_len][key][uint8_t title_len][title][uint16_t snip_len][snippet]
 *
 * Zero permanent RAM footprint: flash_index_open() keeps only the fd and
 * 64-byte header metadata. Lookups perform pread() directly against the file
 * with temporary per-call scratch buffers (safe for musl 128 KiB stacks and
 * concurrent reader threads).
 */

#define BFIX_MAGIC_0          'B'
#define BFIX_MAGIC_1          'F'
#define BFIX_MAGIC_2          'I'
#define BFIX_MAGIC_3          'X'
#define BFIX_VERSION          1u
#define BFIX_HEADER_SIZE      64u
#define BFIX_INDEX_REC_SIZE   16u
#define BFIX_BLOCK_REC_SIZE   16u
#define BFIX_DEFAULT_BLK_RAW  16384u
#define BFIX_MAX_BLK_RAW      65536u
#define BFIX_MAX_KEY_LEN      200u

typedef struct {
    int      fd;
    uint32_t version;
    uint32_t flags;
    uint32_t num_entries;
    uint32_t num_blocks;
    uint64_t index_offset;
    uint64_t block_table_offset;
    uint64_t data_offset;
    uint32_t max_block_raw;
    uint32_t crc32;
    uint64_t file_size;
} flash_index_t;

/* Initialize handle to closed state (fd = -1). */
void flash_index_init(flash_index_t *fi);

/* Open and validate a BFIX v1 index file. Returns 0 on success, -1 on error. */
int flash_index_open(flash_index_t *fi, const char *path);

/* Close fd and reset handle. Safe to call on zeroed or already-closed handles. */
void flash_index_close(flash_index_t *fi);

/* Exact normalized-key lookup with hash-collision verification.
 * Returns 0 on hit (fills out_title / out_snip, NUL-terminated), -1 on miss/error. */
int flash_index_lookup(
    const flash_index_t *fi,
    const char *query,
    char *out_title,
    size_t title_cap,
    char *out_snip,
    size_t snip_cap
);

/* Raw index entry probe by index (for benchmarking / diagnostics).
 * Writes normalized key of entry `idx` into `out_key` (NUL-terminated).
 * Returns 0 on success, -1 on error. */
int flash_index_get_key(
    const flash_index_t *fi,
    uint32_t idx,
    char *out_key,
    size_t key_cap
);

/* Strict timeless-fact guard: returns 1 only for static encyclopedic queries,
 * 0 for live, temporal, volatile, numeric-live, financial, weather, holiday,
 * hardware-control, or utility queries. */
int flash_index_query_is_static(const char *query);

/* Key normalization (matches engine/tools/build_flash_index.py byte-for-byte):
 * lowercase ASCII, replace ASCII punctuation/whitespace with space, collapse
 * spaces, trim, strip leading "the " / "a " / "an " (if non-empty remainder).
 * Returns normalized length (excluding NUL). */
size_t flash_index_normalize_key(const char *in, char *out, size_t out_cap);

/* FNV-1a 64-bit hash. */
uint64_t flash_index_fnv1a64(const char *s, size_t len);

/* IEEE CRC32 (polynomial 0xEDB88320). */
uint32_t flash_index_crc32(const uint8_t *data, size_t len);

/* Bounds-checked raw LZ4-block decompressor (no frame/size header).
 * Returns decompressed byte count on success, or -1 on malformed input / overflow. */
int flash_index_lz4_decompress(
    const uint8_t *src,
    size_t src_len,
    uint8_t *dst,
    size_t dst_cap
);

#endif /* BISCUIT_FLASH_INDEX_H */
