#!/bin/sh
# Controlled multi-engine architecture switcher for Project Biscuit.
# Supports: fused | rust | blood | split
# Staged for review under scratch/shootout/ops/ (not deployed automatically).

TARGET="${1:-}"
case "$TARGET" in
	fused)
		REQ_BIN=/data/local/cloudflared-fused-arm64
		REQ_SCRIPT=/data/local/start-fused-connector.sh
		EXPECT_PROCS="cloudflared-fused-arm64"
		;;
	rust)
		REQ_BIN=/data/local/biscuit-rust-arm64
		REQ_SCRIPT=/data/local/start-rust-connector.sh
		EXPECT_PROCS="biscuit-rust-arm64"
		;;
	blood)
		REQ_BIN=/data/local/biscuit-blood-arm64
		REQ_SCRIPT=/data/local/start-blood-connector.sh
		EXPECT_PROCS="biscuit-blood-arm64"
		;;
	split)
		REQ_BIN=/data/local/echo-site-arm64
		REQ_SCRIPT=/data/local/cloudflared-arm64
		EXPECT_PROCS="echo-site-arm64 cloudflared-arm64"
		;;
	*)
		echo "Usage: $0 <fused|rust|blood|split>" >&2
		exit 2
		;;
esac

# Preflight checks before disturbing the currently running service.
if [ ! -x "$REQ_BIN" ]; then
	echo "ERROR: required binary missing or not executable: $REQ_BIN" >&2
	exit 1
fi
if [ ! -x "$REQ_SCRIPT" ]; then
	echo "ERROR: required launcher/binary missing or not executable: $REQ_SCRIPT" >&2
	exit 1
fi

stop_proc() {
	name="$1"
	pids=$(pidof "$name" 2>/dev/null)
	[ -n "$pids" ] || return 0
	kill -TERM $pids 2>/dev/null
	i=0
	while [ $i -lt 30 ] && pidof "$name" >/dev/null 2>&1; do
		sleep 0.2
		i=$((i + 1))
	done
	if pidof "$name" >/dev/null 2>&1; then
		kill -KILL $(pidof "$name" 2>/dev/null) 2>/dev/null
		sleep 0.2
	fi
}

echo "switch-architecture -> $TARGET $(date 2>/dev/null)"

# Atomically persist target architecture before stopping/starting processes so
# neither crash recovery nor an unexpected reboot can mix engines.
echo "$TARGET" > /data/local/echo-architecture.tmp && mv /data/local/echo-architecture.tmp /data/local/echo-architecture

# Pause supervisor while transitioning so it cannot race with teardown/startup.
SUP_PIDS=$(ps | awk '/service-supervisor\.sh/ && !/awk/ {print $1}')
[ -n "$SUP_PIDS" ] && kill $SUP_PIDS 2>/dev/null

# Cleanly stop all competing daemons.
for p in cloudflared-arm64 cloudflared-fused-arm64 biscuit-rust-arm64 biscuit-blood-arm64 echo-site-arm64; do
	stop_proc "$p"
done
rm -f /data/local/echo-site.sock

# Launch selected engine.
case "$TARGET" in
	fused)
		/data/local/start-fused-connector.sh
		;;
	rust)
		/data/local/start-rust-connector.sh
		;;
	blood)
		/data/local/start-blood-connector.sh
		;;
	split)
		( ECHO_SITE_ADDR=:8081 ECHO_SITE_HTTPS_ADDR=:8443 ECHO_SITE_TLS_CERT=/data/local/echo-site-tls/fullchain.pem ECHO_SITE_TLS_KEY=/data/local/echo-site-tls/privkey.pem GOGC=300 GOMAXPROCS=1 /data/local/echo-site-arm64 >> /data/local/echo-site-arm64.log 2>&1 & )
		i=0
		while [ $i -lt 25 ]; do
			wget -qO- -T 1 http://127.0.0.1:8081/healthz 2>/dev/null | grep -q ok && break
			sleep 0.2
			i=$((i + 1))
		done
		( TUNNEL_TRANSPORT_PROTOCOL=http2 GOGC=300 GOMAXPROCS=2 /data/local/cloudflared-arm64 tunnel --ha-connections 4 --no-autoupdate --metrics localhost:20241 --loglevel warn run --token-file /data/local/cloudflared.token >> /data/local/cloudflared-arm64.log 2>&1 & )
		;;
esac

# Verify for up to 20s that BOTH LAN :8081/healthz returns ok AND expected process(es) are alive.
healthy=0
i=0
while [ $i -lt 40 ]; do
	procs_ok=1
	for p in $EXPECT_PROCS; do
		if ! pidof "$p" >/dev/null 2>&1; then
			procs_ok=0
			break
		fi
	done
	if [ "$procs_ok" -eq 1 ]; then
		if wget -qO- -T 1 http://127.0.0.1:8081/healthz 2>/dev/null | grep -q ok; then
			healthy=1
			break
		fi
	fi
	sleep 0.5
	i=$((i + 1))
done

# Always restart the supervisor so the device stays recoverable.
( /data/local/service-supervisor.sh >/dev/null 2>&1 & )

if [ "$healthy" -eq 1 ]; then
	echo "switch-architecture OK: mode=$TARGET procs=[$EXPECT_PROCS]"
	exit 0
fi

echo "switch-architecture FAILED: mode=$TARGET did not pass healthz+proc check within 20s" >&2
exit 1
