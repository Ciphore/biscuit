#!/bin/sh
# Start the Blood fused Cloudflare Tunnel + Echo site connector exactly once.
# Staged for review under scratch/shootout/ops/ (not deployed automatically).
BIN=/data/local/biscuit-blood-arm64
LOG=/data/local/biscuit-blood-arm64.log
PIDFILE=/data/local/biscuit-blood-arm64.pid
TOKEN=/data/local/cloudflared.token

if pidof biscuit-blood-arm64 >/dev/null 2>&1; then
	exit 0
fi

if [ ! -x "$BIN" ]; then
	echo "$(date 2>/dev/null) ERROR: $BIN missing or not executable" >> "$LOG"
	exit 1
fi

if [ ! -s "$TOKEN" ]; then
	echo "$(date 2>/dev/null) ERROR: $TOKEN missing or empty" >> "$LOG"
	exit 1
fi

(
	ulimit -n 4096 2>/dev/null || true
	ECHO_SITE_FUSED=1 \
	ECHO_SITE_ADDR=:8081 \
	ECHO_SITE_RESTART_CMD=/data/local/start-blood-connector.sh \
	ECHO_WATCHDOG="${ECHO_WATCHDOG:-1}" \
	"$BIN" --token-file "$TOKEN" \
		>> "$LOG" 2>&1 &
	echo $! > "$PIDFILE"
)
