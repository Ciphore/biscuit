#!/bin/sh
# Build the experimental fused Echo connector from a cloudflared 2026.11.2 tree
# that already has cloudflared-2026.11.2-performance.patch applied. The input
# tree is copied before modification; the generated echosite package is derived
# from the canonical server/main.go rather than duplicated into the patch.
set -eu
if [ "$#" -ne 2 ]; then
	echo "usage: $0 /path/to/performance-patched-cloudflared /path/to/output-binary" >&2
	exit 2
fi
ROOT=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
SRC=$1
OUT=$2
OUTDIR=$(CDPATH= cd -- "$(dirname -- "$OUT")" && pwd)
OUT=$OUTDIR/$(basename -- "$OUT")
WORK=$(mktemp -d /tmp/biscuit-fused-build.XXXXXX)
trap 'rm -rf "$WORK"' EXIT
cp -R "$SRC"/. "$WORK/tree"
cd "$WORK/tree"
patch -p1 < "$ROOT/cloudflared-2026.11.2-echofusion.patch"
mkdir -p echosite
sed \
	-e '1s/^package main$/package echosite/' \
	-e 's/^func main() {$/func standaloneMain() {/' \
	-e 's/^	go s\.signalLoop()$/	\/\/ In-process connector builds disable the site-owned signal handler./' \
	"$ROOT/main.go" > echosite/site.go
cp -R "$ROOT/static" echosite/static
GO_BIN=${GO_BIN:-go}
CGO_ENABLED=0 GOOS=linux GOARCH=arm64 "$GO_BIN" build -trimpath -ldflags='-s -w' -o "$OUT" ./cmd/cloudflared
