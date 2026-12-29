#!/system/bin/sh
# Runtime network tuning for short-lived web traffic. Values are conservative
# for a 512 MiB MT8163 device and are applied before the listener starts.
[ -w /proc/sys/net/core/somaxconn ] && echo 1024 > /proc/sys/net/core/somaxconn
[ -w /proc/sys/net/ipv4/tcp_max_syn_backlog ] && echo 1024 > /proc/sys/net/ipv4/tcp_max_syn_backlog
[ -w /proc/sys/net/core/netdev_max_backlog ] && echo 2048 > /proc/sys/net/core/netdev_max_backlog
# Allow only this service's LAN TCP port through the stock Fire OS firewall.
if command -v iptables >/dev/null 2>&1; then
  iptables -C INPUT -i wlan0 -p tcp --dport 8081 -j ACCEPT 2>/dev/null || \
    iptables -I INPUT 1 -i wlan0 -p tcp --dport 8081 -j ACCEPT 2>/dev/null
fi
cd /data/local || exit 1
# Start one persistent Wi-Fi watchdog across server restarts.
if [ -x /data/local/wifi-watchdog.sh ]; then
  wpid=$(cat /data/local/wifi-watchdog.pid 2>/dev/null)
  if [ -z "$wpid" ] || ! kill -0 "$wpid" 2>/dev/null; then
    setsid /data/local/wifi-watchdog.sh >/data/local/wifi-watchdog.log 2>&1 </dev/null &
    echo $! > /data/local/wifi-watchdog.pid
  fi
fi
export ECHO_SITE_ADDR=:8081
ulimit -n 4096 2>/dev/null
exec /data/local/echo-site
