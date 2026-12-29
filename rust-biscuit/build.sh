#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

export PATH="$HOME/.cargo/bin:$PATH"

TARGET="aarch64-unknown-linux-musl"
PGO_MODE="${PGO_MODE:-}"
PGO_USE_PATH="${PGO_USE_PATH:-}"
PGO_DATA_DIR="${PGO_DATA_DIR:-/data/local/pgo-rust}"

mkdir -p dist

RUSTFLAGS_BASE="-C linker-flavor=ld.lld -C target-cpu=cortex-a53 -C target-feature=+aes,+sha2,+crc,+neon,+crt-static"

# Configure cross C compiler / sysroot for `ring` if not already provided by caller.
DEFAULT_CC="${SCRIPT_DIR}/../scratch/blood-probe/aarch64-unknown-linux-musl-clang"
DEFAULT_SYSROOT="${SCRIPT_DIR}/../scratch/blood-probe/musl-sysroot"
if [[ -z "${CC_aarch64_unknown_linux_musl:-}" && -x "$DEFAULT_CC" ]]; then
    export CC_aarch64_unknown_linux_musl="$DEFAULT_CC"
fi
if [[ -z "${CFLAGS_aarch64_unknown_linux_musl:-}" && -d "$DEFAULT_SYSROOT" ]]; then
    export CFLAGS_aarch64_unknown_linux_musl="--target=aarch64-unknown-linux-musl --sysroot=${DEFAULT_SYSROOT} -mcpu=cortex-a53+crypto"
fi
if [[ -z "${AR_aarch64_unknown_linux_musl:-}" && -x "/opt/homebrew/opt/llvm/bin/llvm-ar" ]]; then
    export AR_aarch64_unknown_linux_musl="/opt/homebrew/opt/llvm/bin/llvm-ar"
fi

if [[ -n "$PGO_MODE" && -n "$PGO_USE_PATH" ]]; then
    echo "error: set either PGO_MODE=generate or PGO_USE_PATH=..., not both" >&2
    exit 1
fi

if [[ "$PGO_MODE" == "generate" ]]; then
    echo "build.sh: PGO generate build -> dist/biscuit-rust-arm64-pgo-gen (profdir=$PGO_DATA_DIR)"
    export RUSTFLAGS="${RUSTFLAGS_BASE} -Cprofile-generate=${PGO_DATA_DIR}"
    OUT_BIN="dist/biscuit-rust-arm64-pgo-gen"
elif [[ -n "$PGO_USE_PATH" ]]; then
    if [[ ! -f "$PGO_USE_PATH" ]]; then
        echo "error: PGO_USE_PATH does not exist: $PGO_USE_PATH" >&2
        exit 1
    fi
    echo "build.sh: PGO use build ($PGO_USE_PATH) -> dist/biscuit-rust-arm64"
    export RUSTFLAGS="${RUSTFLAGS_BASE} -Cprofile-use=${PGO_USE_PATH} -Cllvm-args=-pgo-warn-missing-function"
    OUT_BIN="dist/biscuit-rust-arm64"
elif [[ -n "$PGO_MODE" ]]; then
    echo "error: unsupported PGO_MODE='$PGO_MODE' (expected empty or 'generate')" >&2
    exit 1
else
    echo "build.sh: fat-LTO release build -> dist/biscuit-rust-arm64"
    export RUSTFLAGS="${RUSTFLAGS_BASE}"
    OUT_BIN="dist/biscuit-rust-arm64"
fi

cargo build --release --target "$TARGET"
cp "target/${TARGET}/release/rust-biscuit" "$OUT_BIN"
chmod 755 "$OUT_BIN"

BYTES="$(wc -c < "$OUT_BIN" | tr -d ' ')"
if command -v md5 >/dev/null 2>&1; then
    HASH="$(md5 -q "$OUT_BIN")"
else
    HASH="$(md5sum "$OUT_BIN" | awk '{print $1}')"
fi
echo "built: ${OUT_BIN} bytes=${BYTES} md5=${HASH}"

# Verify ARMv8.0-A Cortex-A53 safety (zero LSE atomics) and crypto instruction emission.
OBJDUMP=""
for cand in \
    "$(command -v llvm-objdump 2>/dev/null || true)" \
    "/opt/homebrew/opt/llvm/bin/llvm-objdump" \
    "/opt/homebrew/opt/llvm@20/bin/llvm-objdump"; do
    if [[ -n "$cand" && -x "$cand" ]]; then
        OBJDUMP="$cand"
        break
    fi
done

if [[ -n "$OBJDUMP" ]]; then
    # Disassemble once into a temp file for fast regex checks.
    TMP_DIS="$(mktemp)"
    trap 'rm -f "$TMP_DIS"' EXIT
    "$OBJDUMP" -d --mcpu=cortex-a53 --mattr=+aes,+sha2,+crc,+neon,+lse "$OUT_BIN" > "$TMP_DIS"

    # Audit ARMv8.2 LSE instructions: allow only compiler-rt guarded outline-atomics
    # (`cbz w16, ...` immediately preceding the LSE op). Fail on any unguarded LSE op.
    AUDIT="$(python3 - "$TMP_DIS" <<'PY'
import re, sys

lse_re = re.compile(
    r'^\s*[0-9a-f]+:\s+[0-9a-f]+\s+(cas|casp|swp|ldadd|ldclr|ldeor|ldset|ldsmax|ldsmin|ldumax|ldumin|stadd|stclr|steor|stset|stsmax|stsmin|stumax|stumin)(a|l|al|b|h|ab|ah|lb|lh|alb|alh)?\s',
    re.IGNORECASE,
)
guard_re = re.compile(r'cbz\s+w16,', re.IGNORECASE)
crypto_re = re.compile(
    r'^\s*[0-9a-f]+:\s+[0-9a-f]+\s+(aese|aesd|aesmc|aesimc|sha1[chmp]|sha1su[01]|sha256h2?|sha256su[01]|pmull2?|crc32[cbhxw]+)\s',
    re.IGNORECASE,
)

guarded = 0
unguarded = []
crypto = 0
prev = ""
with open(sys.argv[1], "r", encoding="utf-8", errors="replace") as f:
    for line in f:
        if crypto_re.search(line):
            crypto += 1
        if lse_re.search(line):
            if guard_re.search(prev):
                guarded += 1
            else:
                unguarded.append(line.strip())
        prev = line

print(f"objdump: unguarded_lse={len(unguarded)} guarded_outline_lse={guarded} crypto_crc_insns={crypto}")
if unguarded:
    for u in unguarded[:20]:
        print(f"UNGUARDED: {u}", file=sys.stderr)
    sys.exit(1)
PY
)"
    echo "$AUDIT"
else
    echo "objdump: llvm-objdump not found, skipping instruction audit"
fi
