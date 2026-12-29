#!/bin/sh
# Last-resort process recovery for the public-service daemons.
# The architecture mode is explicit so fused, rust, blood, and split engines
# can never supervise each other into a conflicting pair.
# Staged for review under scratch/shootout/ops/ (not deployed automatically).

LOG=/data/local/service-supervisor.log

stop_conflicts() {
	active_label="$1"
	shift
	for other in "$@"; do
		if pidof "$other" >/dev/null 2>&1; then
			echo "$(date 2>/dev/null) stopping conflicting process $other while $active_label mode is active" >> "$LOG"
			killall "$other" 2>/dev/null
		fi
	done
}

while true; do
	mode=$(cat /data/local/echo-architecture 2>/dev/null)
	case "$mode" in
		fused)
			stop_conflicts "fused" echo-site-arm64 cloudflared-arm64 biscuit-rust-arm64 biscuit-blood-arm64
			if ! pidof cloudflared-fused-arm64 >/dev/null 2>&1; then
				echo "$(date 2>/dev/null) restarting cloudflared-fused-arm64" >> "$LOG"
				( /data/local/start-fused-connector.sh >/dev/null 2>&1 & )
			fi
			;;
		rust)
			stop_conflicts "rust" echo-site-arm64 cloudflared-arm64 cloudflared-fused-arm64 biscuit-blood-arm64
			if ! pidof biscuit-rust-arm64 >/dev/null 2>&1; then
				echo "$(date 2>/dev/null) restarting biscuit-rust-arm64" >> "$LOG"
				( /data/local/start-rust-connector.sh >/dev/null 2>&1 & )
			fi
			;;
		blood)
			stop_conflicts "blood" echo-site-arm64 cloudflared-arm64 cloudflared-fused-arm64 biscuit-rust-arm64
			if ! pidof biscuit-blood-arm64 >/dev/null 2>&1; then
				echo "$(date 2>/dev/null) restarting biscuit-blood-arm64" >> "$LOG"
				( /data/local/start-blood-connector.sh >/dev/null 2>&1 & )
			fi
			;;
		split|"")
			stop_conflicts "split" cloudflared-fused-arm64 biscuit-rust-arm64 biscuit-blood-arm64
			if ! pidof echo-site-arm64 >/dev/null 2>&1; then
				echo "$(date 2>/dev/null) restarting echo-site-arm64" >> "$LOG"
				rm -f /data/local/echo-site.sock
				( ECHO_SITE_ADDR=:8081 ECHO_SITE_HTTPS_ADDR=:8443 ECHO_SITE_TLS_CERT=/data/local/echo-site-tls/fullchain.pem ECHO_SITE_TLS_KEY=/data/local/echo-site-tls/privkey.pem GOGC=300 GOMAXPROCS=1 /data/local/echo-site-arm64 >> /data/local/echo-site-arm64.log 2>&1 & )
			fi
			if ! pidof cloudflared-arm64 >/dev/null 2>&1; then
				echo "$(date 2>/dev/null) restarting cloudflared-arm64" >> "$LOG"
				( TUNNEL_TRANSPORT_PROTOCOL=http2 GOGC=300 GOMAXPROCS=2 /data/local/cloudflared-arm64 tunnel --ha-connections 4 --no-autoupdate --metrics localhost:20241 --loglevel warn run --token-file /data/local/cloudflared.token >> /data/local/cloudflared-arm64.log 2>&1 & )
			fi
			;;
		*)
			echo "$(date 2>/dev/null) WARNING: unknown mode '$mode' in /data/local/echo-architecture; refusing to start conflicting engines" >> "$LOG"
			;;
	esac
	sleep 5
done
