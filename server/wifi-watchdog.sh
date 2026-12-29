#!/system/bin/sh
# Keep the single saved station network enabled and DHCP alive on Fire OS.
# wpa_supplicant.conf is owned by wifi and contains only the derived PMK.
CTRL="wpa_cli -p /data/misc/wifi/sockets -i wlan0"
sleep 8
while true; do
  if $CTRL ping >/dev/null 2>&1; then
    networks=$($CTRL list_networks 2>/dev/null)
    echo "$networks" | grep '^0[[:space:]].*DISABLED' >/dev/null 2>&1 && $CTRL enable_network 0 >/dev/null 2>&1
    state=$($CTRL status 2>/dev/null | sed -n 's/^wpa_state=//p' | head -1)
    if [ "$state" != "COMPLETED" ]; then
      $CTRL select_network 0 >/dev/null 2>&1
      $CTRL reassociate >/dev/null 2>&1
    else
      ip=$(getprop dhcp.wlan0.ipaddress)
      if [ -z "$ip" ] && [ "$(getprop init.svc.dhcpcd-wlan0)" != "running" ]; then
        setprop ctl.start dhcpcd-wlan0 >/dev/null 2>&1
      fi
    fi
  fi
  sleep 12
done
