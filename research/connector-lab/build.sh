#!/bin/sh
# First argument is a cloudflared checkout with the project's performance patch.
set -eu
test "$#" -ge 2 && test "$#" -le 3 || { echo "usage: build.sh PATCHED_CLOUDFLARED_DIR OUTPUT [CPU_PROFILE]" >&2; exit 2; }
here=$(cd "$(dirname "$0")" && pwd)
src=$(cd "$1" && pwd)
out=$(cd "$(dirname "$2")" && pwd)/$(basename "$2")
tmpdir=$(mktemp -d)
trap 'rm -rf "$tmpdir"' EXIT
sed 's/^func main() {/func standaloneMain() {/' "$here/../../server/main.go" > "$tmpdir/site.go"
cp -R "$here/../../server/static" "$tmpdir/static"
cp "$here/lab.go" "$tmpdir/lab.go"
profile=off
if [ "$#" -eq 3 ]; then profile=$(cd "$(dirname "$3")" && pwd)/$(basename "$3"); fi
# Reuse the same status counter in the direct handler as in the Unix proxy.
# A build overlay keeps the production connector and its checkout unchanged.
cp "$src/proxy/metrics.go" "$tmpdir/metrics.go"
cat >> "$tmpdir/metrics.go" <<'GO'

func CountBenchResponse(status int) {
	incrementResponseByCode(status)
}
GO
python3 -c 'import json,sys; print(json.dumps({"Replace": {sys.argv[1]:sys.argv[2]}}))' "$src/proxy/metrics.go" "$tmpdir/metrics.go" > "$tmpdir/overlay.json"
cd "$src"
CGO_ENABLED=0 GOOS=linux GOARCH=arm64 go build -overlay="$tmpdir/overlay.json" -pgo="$profile" -trimpath -ldflags='-s -w' -o "$out" "$tmpdir/site.go" "$tmpdir/lab.go"
