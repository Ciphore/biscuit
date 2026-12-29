#!/bin/sh
# Controlled rollback to the split echod/cloudflared architecture.
echo "switch-to-split $(date 2>/dev/null)"
echo split > /data/local/echo-architecture.tmp && mv /data/local/echo-architecture.tmp /data/local/echo-architecture
SUP_PIDS=$(ps -eo pid,args 2>/dev/null | awk '/\/data\/local\/service-supervisor.sh/ && !/awk/ {print $1}')
[ -n "$SUP_PIDS" ] && kill $SUP_PIDS 2>/dev/null
FUSED_PID=$(cat /data/local/cloudflared-fused-arm64.pid 2>/dev/null)
[ -z "$FUSED_PID" ] && FUSED_PID=$(pidof cloudflared-fused-arm64 2>/dev/null)
[ -n "$FUSED_PID" ] && kill -TERM $FUSED_PID 2>/dev/null
i=0; while [ $i -lt 40 ] && pidof cloudflared-fused-arm64 >/dev/null 2>&1; do sleep 0.2; i=$((i + 1)); done
pidof cloudflared-fused-arm64 >/dev/null 2>&1 && kill -KILL $(pidof cloudflared-fused-arm64) 2>/dev/null
killall echo-site-arm64 cloudflared-arm64 2>/dev/null
rm -f /data/local/echo-site.sock
( ECHO_SITE_ADDR=:8081 ECHO_SITE_HTTPS_ADDR=:8443 ECHO_SITE_TLS_CERT=/data/local/echo-site-tls/fullchain.pem ECHO_SITE_TLS_KEY=/data/local/echo-site-tls/privkey.pem GOGC=300 GOMAXPROCS=1 /data/local/echo-site-arm64 >> /data/local/echo-site-arm64.log 2>&1 & )
i=0; while [ $i -lt 30 ]; do wget -qO- -T 2 http://127.0.0.1:8081/healthz 2>/dev/null | grep -q ok && break; sleep 0.2; i=$((i + 1)); done
( TUNNEL_TRANSPORT_PROTOCOL=http2 GOGC=300 GOMAXPROCS=2 /data/local/cloudflared-arm64 tunnel --ha-connections 4 --no-autoupdate --metrics localhost:20241 --loglevel warn run --token-file /data/local/cloudflared.token >> /data/local/cloudflared-arm64.log 2>&1 & )
sleep 6
( /data/local/service-supervisor.sh >/dev/null 2>&1 & )
pidof echo-site-arm64 >/dev/null 2>&1 && pidof cloudflared-arm64 >/dev/null 2>&1
