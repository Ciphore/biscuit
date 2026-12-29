#!/bin/sh
# Start the experimental fused connector exactly once. In this architecture the
# cloudflared process also embeds the Echo site handlers and direct LAN listeners.
if pidof cloudflared-fused-arm64 >/dev/null 2>&1; then
	exit 0
fi
( ECHO_SITE_FUSED=1 ECHO_SITE_ADDR=:8081 ECHO_SITE_HTTPS_ADDR=:8443 ECHO_SITE_TLS_CERT=/data/local/echo-site-tls/fullchain.pem ECHO_SITE_TLS_KEY=/data/local/echo-site-tls/privkey.pem ECHO_SITE_RESTART_CMD=/data/local/start-fused-connector.sh TUNNEL_TRANSPORT_PROTOCOL=http2 GOGC=300 GOMAXPROCS=2 /data/local/cloudflared-fused-arm64 tunnel --ha-connections 4 --no-autoupdate --metrics localhost:20241 --loglevel warn run --token-file /data/local/cloudflared.token >> /data/local/cloudflared-fused-arm64.log 2>&1 & echo $! > /data/local/cloudflared-fused-arm64.pid )
