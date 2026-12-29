#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
BLOOD_BIN="${BLOOD_BIN:-$ROOT/../scratch/blood-probe/blood}"
MUSL_SYSROOT="${MUSL_SYSROOT:-$ROOT/../scratch/blood-probe/musl-sysroot}"
MUSL_CC="${MUSL_CC:-$ROOT/../scratch/blood-probe/aarch64-unknown-linux-musl-clang}"
OUT_ARM64="${OUT_ARM64:-$ROOT/dist/biscuit-blood-arm64}"
SKIP_TESTS="${SKIP_TESTS:-0}"
BLOOD_OPT="${BLOOD_OPT:-3}"
BLOOD_LTO="${BLOOD_LTO:-full}"
PGO_MODE="${PGO_MODE:-off}"
PGO_GEN_DIR="${PGO_GEN_DIR:-/data/local/pgo-blood}"
PGO_USE_PATH="${PGO_USE_PATH:-}"

case "$PGO_MODE" in
  off)
    PGO_ARG="--pgo=off"
    ;;
  generate)
    PGO_ARG="--pgo=generate=$PGO_GEN_DIR"
    ;;
  use)
    if [[ -z "$PGO_USE_PATH" ]]; then
      echo "ERROR: PGO_MODE=use requires PGO_USE_PATH=/path/to/merged.profdata" >&2
      exit 1
    fi
    PGO_ARG="--pgo=use=$PGO_USE_PATH"
    ;;
  *)
    echo "ERROR: Unknown PGO_MODE='$PGO_MODE' (expected off|generate|use)" >&2
    exit 1
    ;;
esac

cd "$ROOT"
mkdir -p "$ROOT/dist"

echo "[1/4] Generating embedded static assets from ../server/static/..."
python3 "$ROOT/scripts/gen_assets.py"

if [[ "$SKIP_TESTS" != "1" ]]; then
  echo "[2/4] Running blood test..."
  "$BLOOD_BIN" test
else
  echo "[2/4] Skipping tests (SKIP_TESTS=1)"
fi

echo "[3/4] Cross-compiling static aarch64-unknown-linux-musl binary (opt=$BLOOD_OPT lto=$BLOOD_LTO $PGO_ARG)..."
BLOOD_CPU=cortex-a53+crypto \
BLOOD_MUSL_SYSROOT="$MUSL_SYSROOT" \
BLOOD_CC="$MUSL_CC" \
"$BLOOD_BIN" build --release --opt "$BLOOD_OPT" --lto "$BLOOD_LTO" "$PGO_ARG" --target aarch64-unknown-linux-musl -o "$OUT_ARM64"

if command -v /opt/homebrew/opt/llvm/bin/llvm-strip >/dev/null 2>&1; then
  /opt/homebrew/opt/llvm/bin/llvm-strip "$OUT_ARM64"
fi

echo "[4/4] Verifying zero ARMv8.2 LSE instructions and ARMv8 crypto presence..."
if command -v /opt/homebrew/opt/llvm/bin/llvm-objdump >/dev/null 2>&1; then
  LSE_COUNT=$( { /opt/homebrew/opt/llvm/bin/llvm-objdump -d "$OUT_ARM64" | grep -E '\b(ldadd|swp|cas|stadd|ldset|ldclr|ldeorn?)[a-z]*\b' || true; } | wc -l | tr -d ' ')
  CRYPTO_COUNT=$( { /opt/homebrew/opt/llvm/bin/llvm-objdump -d "$OUT_ARM64" | grep -E '\b(aese|aesmc|pmull2?)\b' || true; } | wc -l | tr -d ' ')
  echo "ARMv8.2 LSE instruction count: $LSE_COUNT"
  echo "ARMv8 crypto instruction count (aese/aesmc/pmull): $CRYPTO_COUNT"
  if [[ "$LSE_COUNT" != "0" ]]; then
    echo "ERROR: Found ARMv8.2 LSE instructions in Cortex-A53 binary!" >&2
    exit 1
  fi
fi

ls -lh "$OUT_ARM64"
md5 -r "$OUT_ARM64" 2>/dev/null || md5sum "$OUT_ARM64"
file "$OUT_ARM64"
