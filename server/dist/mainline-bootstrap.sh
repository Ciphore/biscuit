#!/bin/sh
# Multi-engine mainline boot orchestrator for Project Biscuit.
# Supports echo-architecture modes: fused | rust | blood | split
# Staged for review under scratch/shootout/ops/ (not deployed automatically).

LOG=/data/local/mainline-bootstrap.log
exec >>$LOG 2>&1
echo bootstrap-start $(date 2>/dev/null)

# Auto-reboot on kernel oops/panic and keep TCP cwnd warm across idle gaps over 5 GHz Wi-Fi
# (cubic + slow_start_after_idle=0 beat bbr on pfifo_fast in A-B-B-A testing).
sysctl -w kernel.panic=10 kernel.panic_on_oops=1 net.ipv4.tcp_slow_start_after_idle=0 2>/dev/null || true

ifconfig lo 127.0.0.1 up 2>/dev/null || ip link set lo up 2>/dev/null

# Persist dropbear ed25519 host key across reboots so SSH strict host-key
# checking stays stable after cold power cycles.
PERSIST_KEY=/data/local/dropbear_ed25519_host_key
ETC_KEY=/etc/dropbear/dropbear_ed25519_host_key
if [ -x /usr/sbin/dropbear ]; then
	mkdir -p /etc/dropbear
	if [ -s "$PERSIST_KEY" ]; then
		chmod 600 "$PERSIST_KEY" 2>/dev/null || true
		if ! cmp -s "$PERSIST_KEY" "$ETC_KEY" 2>/dev/null; then
			cp -f "$PERSIST_KEY" "$ETC_KEY" 2>/dev/null || true
			chmod 600 "$ETC_KEY" 2>/dev/null || true
			killall dropbear 2>/dev/null || true
			sleep 0.2
			/usr/sbin/dropbear -s -p 22 -r "$PERSIST_KEY" 2>/dev/null || true
			echo dropbear-restarted-with-persistent-key $(date 2>/dev/null)
		fi
	elif [ -s "$ETC_KEY" ]; then
		cp -f "$ETC_KEY" "$PERSIST_KEY" 2>/dev/null && chmod 600 "$PERSIST_KEY" 2>/dev/null || true
		echo dropbear-persisted-host-key $(date 2>/dev/null)
	elif command -v dropbearkey >/dev/null 2>&1; then
		dropbearkey -t ed25519 -f "$PERSIST_KEY" 2>/dev/null && chmod 600 "$PERSIST_KEY" 2>/dev/null || true
		[ -s "$PERSIST_KEY" ] && cp -f "$PERSIST_KEY" "$ETC_KEY" 2>/dev/null && chmod 600 "$ETC_KEY" 2>/dev/null || true
		echo dropbear-generated-persistent-key $(date 2>/dev/null)
	fi
fi

# Hold all cores at full frequency. Schedutil oscillates under bursty tunnel load;
# sustained testing at performance stayed near 46C on this device.
BOOT_MAX_FREQ=1400000
for c in /sys/devices/system/cpu/cpu[0-9]/cpufreq/scaling_max_freq; do
	echo $BOOT_MAX_FREQ > $c 2>/dev/null
done
for c in /sys/devices/system/cpu/cpu[0-9]/cpufreq/scaling_governor; do
	echo performance > $c 2>/dev/null
done
[ -s /data/local/mainline-epoch ] && date -s @$(cat /data/local/mainline-epoch) 2>/dev/null
echo date-after-restore $(date 2>/dev/null)

# Keep a coarse persistent clock for future boots. TLS only needs a plausible current date.
( while true; do date +%s > /data/local/mainline-epoch.tmp 2>/dev/null && mv /data/local/mainline-epoch.tmp /data/local/mainline-epoch 2>/dev/null; sleep 60; done ) &

# Start the split local service early only when split mode is active.
# Single-binary fused engines (fused, rust, blood) start cleanly after DHCP + NTP.
MODE=$(cat /data/local/echo-architecture 2>/dev/null)
case "$MODE" in
	fused|rust|blood|split) ;;
	"") MODE=split ;;
	*)
		echo "WARNING: unknown echo-architecture '$MODE', falling back to split"
		MODE=split
		;;
esac
echo architecture-mode=$MODE

killall echo-site-arm64 echo-site cloudflared-arm64 cloudflared-fused-arm64 biscuit-rust-arm64 biscuit-blood-arm64 2>/dev/null
rm -f /data/local/echo-site.sock
if [ "$MODE" = "split" ]; then
	( ECHO_SITE_ADDR=:8081 ECHO_SITE_HTTPS_ADDR=:8443 ECHO_SITE_TLS_CERT=/data/local/echo-site-tls/fullchain.pem ECHO_SITE_TLS_KEY=/data/local/echo-site-tls/privkey.pem GOGC=300 GOMAXPROCS=1 /data/local/echo-site-arm64 > /data/local/echo-site-arm64.log 2>&1 & )
fi

# CONSYS/WMT is already initialized by the kernel because the ROM patches are in initramfs.
insmod /data/local/mainline/wlan_mt6625l.ko 2>/dev/null
ifconfig wlan0 up 2>/dev/null
mkdir -p /data/local/wpasock
sed -e "/max_oper_chwidth/d" -e "s#^ctrl_interface=.*#ctrl_interface=/data/local/wpasock#" /data/misc/wifi/wpa_supplicant.conf > /data/local/mainline-wpa.conf 2>/dev/null

# Association can take longer than the DHCP client is willing to wait. Explicitly
# wait for wpa_state=COMPLETED, then retry DHCP until wlan0 has an address.
while true; do
	killall wpa_supplicant 2>/dev/null
	LD_LIBRARY_PATH=/data/local/wpa /data/local/wpa/wpa_supplicant -B -i wlan0 -c /data/local/mainline-wpa.conf -D nl80211
	connected=0
	i=0
	while [ $i -lt 25 ]; do
		state=$(LD_LIBRARY_PATH=/data/local/wpa /data/local/wpa/wpa_cli -p /data/local/wpasock -i wlan0 status 2>/dev/null | sed -n 's/^wpa_state=//p' | head -1)
		if [ "$state" = "COMPLETED" ]; then
			connected=1
			break
		fi
		i=$((i + 1))
		sleep 1
	done
	if [ "$connected" = 1 ]; then
		i=0
		while [ $i -lt 3 ]; do
			udhcpc -i wlan0 -n -q -s /data/local/mainline-dhcp-script && break
			i=$((i + 1))
			sleep 2
		done
	else
		echo wifi-association-timeout $(date 2>/dev/null)
	fi
	if ip addr show wlan0 2>/dev/null | grep -q 'inet '; then
		break
	fi
	echo network-retry $(date 2>/dev/null)
	sleep 5
done

echo network $(ip addr show wlan0 2>/dev/null | tr "\n" " ")
# The RTC is not battery-backed. Step the coarse persisted clock once networking
# is available so downtime does not remain visible as telemetry/TLS clock drift.
timeout 12 ntpd -q -n -p pool.ntp.org -p time.cloudflare.com -p 162.159.200.123 2>/dev/null || true
echo date-after-ntp $(date 2>/dev/null)

killall cloudflared-arm64 cloudflared-fused-arm64 biscuit-rust-arm64 biscuit-blood-arm64 2>/dev/null
case "$MODE" in
	fused)
		( /data/local/start-fused-connector.sh >/dev/null 2>&1 & )
		;;
	rust)
		( /data/local/start-rust-connector.sh >/dev/null 2>&1 & )
		;;
	blood)
		( /data/local/start-blood-connector.sh >/dev/null 2>&1 & )
		;;
	split)
		( TUNNEL_TRANSPORT_PROTOCOL=http2 GOGC=300 GOMAXPROCS=2 /data/local/cloudflared-arm64 tunnel --ha-connections 4 --no-autoupdate --metrics localhost:20241 --loglevel warn run --token-file /data/local/cloudflared.token > /data/local/cloudflared-arm64.log 2>&1 & )
		;;
esac

# Restart the selected public-service daemon(s) if they exit unexpectedly after boot.
( /data/local/service-supervisor.sh >/dev/null 2>&1 & )
# Boot remains capped at the proven 1.4GHz fallback. The thermal governor permits
# 1.5GHz only while temperatures retain margin.
( /data/local/thermal-governor.sh >/dev/null 2>&1 & )
echo bootstrap-done $(date 2>/dev/null)
