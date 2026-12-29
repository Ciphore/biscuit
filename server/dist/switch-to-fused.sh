#!/bin/sh
# Controlled production transition to the fused connector. The architecture mode
# is written before process startup so a crash cannot restart the split pair.
echo "switch-to-fused $(date 2>/dev/null)"
echo fused > /data/local/echo-architecture.tmp && mv /data/local/echo-architecture.tmp /data/local/echo-architecture
SUP_PIDS=$(ps -eo pid,args 2>/dev/null | awk '/\/data\/local\/service-supervisor.sh/ && !/awk/ {print $1}')
[ -n "$SUP_PIDS" ] && kill $SUP_PIDS 2>/dev/null
CF_PID=$(pidof cloudflared-arm64 2>/dev/null)
[ -n "$CF_PID" ] && kill -TERM $CF_PID 2>/dev/null
i=0; while [ $i -lt 20 ] && pidof cloudflared-arm64 >/dev/null 2>&1; do sleep 0.2; i=$((i + 1)); done
pidof cloudflared-arm64 >/dev/null 2>&1 && kill -KILL $(pidof cloudflared-arm64) 2>/dev/null
SITE_PID=$(pidof echo-site-arm64 2>/dev/null)
[ -n "$SITE_PID" ] && kill -TERM $SITE_PID 2>/dev/null
i=0; while [ $i -lt 30 ] && pidof echo-site-arm64 >/dev/null 2>&1; do sleep 0.2; i=$((i + 1)); done
pidof echo-site-arm64 >/dev/null 2>&1 && kill -KILL $(pidof echo-site-arm64) 2>/dev/null
rm -f /data/local/echo-site.sock
/data/local/start-fused-connector.sh
sleep 6
( /data/local/service-supervisor.sh >/dev/null 2>&1 & )
pidof cloudflared-fused-arm64 >/dev/null 2>&1
