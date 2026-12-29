#!/bin/sh
# Start the Rust fused Cloudflare Tunnel + Echo site connector exactly once.
# Staged for review under scratch/shootout/ops/ (not deployed automatically).
BIN=/data/local/biscuit-rust-arm64
LOG=/data/local/biscuit-rust-arm64.log
PIDFILE=/data/local/biscuit-rust-arm64.pid
TOKEN=/data/local/cloudflared.token

if pidof biscuit-rust-arm64 >/dev/null 2>&1; then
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
	ECHO_SITE_FUSED=1 \
	ECHO_SITE_ADDR=:8081 \
	ECHO_SITE_HTTPS_ADDR=:8443 \
	ECHO_SITE_TLS_CERT=/data/local/echo-site-tls/fullchain.pem \
	ECHO_SITE_TLS_KEY=/data/local/echo-site-tls/privkey.pem \
	ECHO_SITE_RESTART_CMD=/data/local/start-rust-connector.sh \
	ECHO_WATCHDOG="${ECHO_WATCHDOG:-1}" \
	"$BIN" --token-file "$TOKEN" \
		>> "$LOG" 2>&1 &
	echo $! > "$PIDFILE"
)
