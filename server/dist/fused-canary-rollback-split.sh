#!/bin/sh
echo "split-rollback-start $(date 2>/dev/null)"
FUSED_PID=$(cat /data/local/cloudflared-fused-arm64.pid 2>/dev/null)
if [ -n "$FUSED_PID" ] && kill -0 "$FUSED_PID" 2>/dev/null; then
	echo "stopping-fused $FUSED_PID"
	kill -TERM "$FUSED_PID" 2>/dev/null
fi
i=0
while [ $i -lt 40 ] && [ -n "$FUSED_PID" ] && kill -0 "$FUSED_PID" 2>/dev/null; do
	sleep 0.2
	i=$((i + 1))
done
if [ -n "$FUSED_PID" ] && kill -0 "$FUSED_PID" 2>/dev/null; then
	echo "force-stopping-fused"
	kill -KILL "$FUSED_PID" 2>/dev/null
	sleep 0.5
fi
killall echo-site-arm64 cloudflared-arm64 2>/dev/null
rm -f /data/local/echo-site.sock
( ECHO_SITE_ADDR=:8081 ECHO_SITE_HTTPS_ADDR=:8443 ECHO_SITE_TLS_CERT=/data/local/echo-site-tls/fullchain.pem ECHO_SITE_TLS_KEY=/data/local/echo-site-tls/privkey.pem GOGC=300 GOMAXPROCS=1 /data/local/echo-site-arm64 >> /data/local/echo-site-arm64.log 2>&1 & )
i=0
while [ $i -lt 30 ]; do
	if wget -qO- -T 2 http://127.0.0.1:8081/healthz 2>/dev/null | grep -q ok; then
		echo "echo-site-health-ok"
		break
	fi
	sleep 0.2
	i=$((i + 1))
done
( TUNNEL_TRANSPORT_PROTOCOL=http2 GOGC=300 GOMAXPROCS=2 /data/local/cloudflared-arm64 tunnel --ha-connections 4 --no-autoupdate --metrics localhost:20241 --loglevel warn run --token-file /data/local/cloudflared.token >> /data/local/cloudflared-arm64.log 2>&1 & )
( /data/local/service-supervisor.sh >/dev/null 2>&1 & )
sleep 6
echo "split-processes"
ps -eo pid,ppid,comm,args | grep -E "echo-site-arm64|cloudflared-arm64|service-supervisor" | grep -v grep
echo "split-rollback-complete"
