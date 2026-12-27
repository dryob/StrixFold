#!/usr/bin/bash
# r9-pin.sh [show]: root, on the rank 0 host. Pins the attached R9700 at profile_peak and keeps its PCIe path out of runtime PM
# (drm/amd #5100: same machine + DEG2 + R9700, the card dies when the SMU goes idle at the default level; #5909).
# Volatile sysfs writes only: gone at the next boot. The main GPU is not touched.
set -u
# Local settings (untracked, root-owned): /etc/tier-s/tier-s.env, see tier-s.env.example. TIER_S_ENV overrides the path.
ENVF=${TIER_S_ENV:-/etc/tier-s/tier-s.env}
[ -r "$ENVF" ] && . "$ENVF"
[[ $EUID == 0 ]] || exit 1
[[ -z ${TIER_S_HOST:-} || $(hostname -s) == "$TIER_S_HOST" ]] || exit 1
bdf=$(lspci -D -d "${TIER_S_GPU_ID:-1002:7551}" | awk 'NR==1{print $1}')
[ -n "$bdf" ] || { echo "r9-pin: no R9700 on the bus"; exit 3; }
dev=/sys/bus/pci/devices/$bdf
drv=$(basename "$(readlink -f "$dev/driver" 2>/dev/null)" 2>/dev/null)
lvl=$dev/power_dpm_force_performance_level
if [ "${1:-}" != show ]; then
  [ "$drv" = amdgpu ] || { echo "r9-pin: $bdf driver=${drv:-none}, not pinned"; exit 4; }
  echo profile_peak > "$lvl" || echo "r9-pin: writing profile_peak failed"
  # the GPU, its audio function and every bridge above it up to the root port: no runtime suspend
  p=$(readlink -f "$dev")
  while [[ $p == /sys/devices/pci* && $(basename "$p") == 0000:* ]]; do
    [ -w "$p/power/control" ] && echo on > "$p/power/control"
    p=$(dirname "$p")
  done
  [ -w "/sys/bus/pci/devices/${bdf%.*}.1/power/control" ] && echo on > "/sys/bus/pci/devices/${bdf%.*}.1/power/control"
fi
echo "r9-pin: $bdf driver=${drv:-none} level=$(cat "$lvl" 2>/dev/null) at $(date +%T)"
p=$(readlink -f "$dev")
while [[ $p == /sys/devices/pci* && $(basename "$p") == 0000:* ]]; do
  b=$(basename "$p")
  echo "  $b control=$(cat "$p/power/control" 2>/dev/null) status=$(cat "$p/power/runtime_status" 2>/dev/null) aspm=$(lspci -vv -s "$b" 2>/dev/null | grep -o 'ASPM [A-Za-z0-9 ]*Enabled\|ASPM Disabled' | head -1)"
  p=$(dirname "$p")
done
for h in "$dev"/hwmon/hwmon*; do
  [ -e "$h/power1_average" ] && echo "  power=$(( $(cat "$h/power1_average") / 1000000 )) W temp=$(( $(cat "$h/temp1_input" 2>/dev/null || echo 0) / 1000 )) C freq_sclk=$(( $(cat "$h/freq1_input" 2>/dev/null || echo 0) / 1000000 )) MHz"
done
[ "$(cat "$lvl" 2>/dev/null)" = profile_peak ]
