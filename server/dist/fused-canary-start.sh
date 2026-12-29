#!/bin/sh
echo "fused-canary-start $(date 2>/dev/null)"
SUP_PIDS=$(ps -eo pid,args 2>/dev/null | awk '/\/data\/local\/service-supervisor.sh/ && !/awk/ {print $1}')
if [ -n "$SUP_PIDS" ]; then
	echo "stopping-supervisor $SUP_PIDS"
	kill $SUP_PIDS 2>/dev/null
	sleep 1
fi
CF_PID=$(pidof cloudflared-arm64 2>/dev/null)
if [ -n "$CF_PID" ]; then
	echo "stopping-cloudflared $CF_PID"
	kill -TERM $CF_PID 2>/dev/null
fi
i=0
while [ $i -lt 20 ] && pidof cloudflared-arm64 >/dev/null 2>&1; do
	sleep 0.2
	i=$((i + 1))
done
if pidof cloudflared-arm64 >/dev/null 2>&1; then
	echo "force-stopping-cloudflared"
	kill -KILL $(pidof cloudflared-arm64) 2>/dev/null
	sleep 0.5
fi
SITE_PID=$(pidof echo-site-arm64 2>/dev/null)
if [ -n "$SITE_PID" ]; then
	echo "stopping-echo-site $SITE_PID"
	kill -TERM $SITE_PID 2>/dev/null
fi
i=0
while [ $i -lt 30 ] && pidof echo-site-arm64 >/dev/null 2>&1; do
	sleep 0.2
	i=$((i + 1))
done
if pidof echo-site-arm64 >/dev/null 2>&1; then
	echo "force-stopping-echo-site"
	kill -KILL $(pidof echo-site-arm64) 2>/dev/null
	sleep 0.5
fi
rm -f /data/local/echo-site.sock
: > /data/local/cloudflared-fused-arm64.log
( ECHO_SITE_FUSED=1 TUNNEL_TRANSPORT_PROTOCOL=http2 GOGC=300 GOMAXPROCS=2 /data/local/cloudflared-fused-arm64 tunnel --ha-connections 4 --no-autoupdate --metrics localhost:20241 --loglevel info run --token-file /data/local/cloudflared.token >> /data/local/cloudflared-fused-arm64.log 2>&1 & echo $! > /data/local/cloudflared-fused-arm64.pid )
sleep 6
FUSED_PID=$(cat /data/local/cloudflared-fused-arm64.pid 2>/dev/null)
echo "fused-pid $FUSED_PID"
if [ -z "$FUSED_PID" ] || ! kill -0 "$FUSED_PID" 2>/dev/null; then
	echo "fused-start-failed"
	exit 1
fi
echo "fused-process-alive"
grep -a "fused Echo site\|Registered tunnel\|Initial protocol\|Generated Connector" /data/local/cloudflared-fused-arm64.log 2>/dev/null | tail -20
echo "fused-canary-start-complete"
