#!/bin/sh
# Sustained-performance thermal ceiling for the mild-undervolted 1.5GHz runtime.
# Boot remains capped at 1.4GHz. This loop raises the ceiling only when the
# package is cool, lowers it immediately when hot, and requires sustained cooling
# before stepping back up. It intentionally avoids normal per-packet frequency
# oscillation; it only changes ceilings on multi-second thermal timescales.

HIGH_FREQ=1500000
MID_FREQ=1450000
LOW_FREQ=1400000

LOW_ENTER_CPU=64000
LOW_ENTER_SOC=72000
MID_ENTER_CPU=60000
MID_ENTER_SOC=68000
CLEAR_CPU=56000
CLEAR_SOC=64000
CLEAR_SAMPLES=15
POLL_SECONDS=2

set_ceiling() {
	freq=$1
	for c in /sys/devices/system/cpu/cpu[0-9]/cpufreq/scaling_max_freq; do
		echo "$freq" > "$c" 2>/dev/null
	done
}

read_temp() {
	cat "$1/temp" 2>/dev/null || echo 0
}

current_ceiling() {
	cat /sys/devices/system/cpu/cpufreq/policy0/scaling_max_freq 2>/dev/null || echo 0
}

log_transition() {
	echo "$(date 2>/dev/null) ceiling $1 kHz cpu=$2 soc=$3" >> /data/local/thermal-governor.log
}

# Preserve the conservative 1.4GHz boot cap while userspace, Wi-Fi, and the
# tunnel start. After that, manage the ceiling thermally.
sleep 20
cool_samples=0
while true; do
	cpu=$(read_temp /sys/class/thermal/thermal_zone0)
	gpu=$(read_temp /sys/class/thermal/thermal_zone1)
	soc=$(read_temp /sys/class/thermal/thermal_zone2)
	pkg=$cpu
	[ "$gpu" -gt "$pkg" ] 2>/dev/null && pkg=$gpu

	if [ "$pkg" -ge "$LOW_ENTER_CPU" ] || [ "$soc" -ge "$LOW_ENTER_SOC" ]; then
		target=$LOW_FREQ
	elif [ "$pkg" -ge "$MID_ENTER_CPU" ] || [ "$soc" -ge "$MID_ENTER_SOC" ]; then
		target=$MID_FREQ
	else
		target=$HIGH_FREQ
	fi

	current=$(current_ceiling)
	if [ "$target" -lt "$current" ]; then
		set_ceiling "$target"
		log_transition "$target" "$pkg" "$soc"
		cool_samples=0
	elif [ "$target" -gt "$current" ]; then
		if [ "$pkg" -le "$CLEAR_CPU" ] && [ "$soc" -le "$CLEAR_SOC" ]; then
			cool_samples=$((cool_samples + 1))
		else
			cool_samples=0
		fi
		if [ "$cool_samples" -ge "$CLEAR_SAMPLES" ]; then
			if [ "$current" -le "$LOW_FREQ" ]; then
				next=$MID_FREQ
			else
				next=$HIGH_FREQ
			fi
			set_ceiling "$next"
			log_transition "$next" "$pkg" "$soc"
			cool_samples=0
		fi
	else
		cool_samples=0
	fi
	sleep "$POLL_SECONDS"
done
