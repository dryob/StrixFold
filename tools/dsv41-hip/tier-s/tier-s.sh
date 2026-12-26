#!/usr/bin/bash
# tier-s.sh: root, on the rank 0 host. DS41 with Tier S on the R9700, permanently .
# Installed as /usr/local/libexec/tier-s/tier-s.sh. The pieces are the ones of the soak (12-09, 2 h) and of the A/B windows
# (12-10): the same isolated units, the same safety build (w61-safety 0687c24), the same helper, L2_PREFETCH=1 on both ranks.
#
#   boot         tier-s-boot.service, before rank 0: authorize the dock (r9700-attach.sh, fail-closed), profile_peak +
#                power/control=on on the whole path, checks (MES, ASPM, kernel log), the helper unit, READY. Anything
#                wrong: no helper, exit 0 -> rank 0 still starts and serves PLAIN (the same build without the offload).
#   helper-pre   slab file (only if missing: rank 0 maps it; a recreated file would not be the one it holds)
#   rank0-pre    refuses beside any GPU process outside the two isolated units; clears an old container
#   rank0-stop   clean stop of the rank 0 container
#   guard        tier-s-guard.service, every 20 s: profile_peak written again if it ever changed; a GPU driver alert line
#                in the kernel log, the helper unit gone, or the UPS not on line power (two polls) -> DEGRADE: the helper is
#                stopped, rank 0 replays the round and serves plain from then on (the breaker; nothing restarts, the card
#                stays on the bus untouched: the only detach is a restart of the host). Telemetry every 60 s.
#   recycle      back from a degrade without rebooting: stop rank 0 + helper, new slab, helper, rank 0 (the pair restarts)
#   status       one screen
#   on | off     the mode file read at boot (`off` + a restart of the host = no card; rank 0 then serves plain)
#
# Never here: de-authorizing the dock, unbinding the driver, a GPU reset, an automatic restart of the rank 0 host.
set -u
# Local settings (untracked, root-owned): /etc/tier-s/tier-s.env, see tier-s.env.example. TIER_S_ENV overrides the path.
ENVF=${TIER_S_ENV:-/etc/tier-s/tier-s.env}
[ -r "$ENVF" ] && . "$ENVF"
[[ $EUID == 0 ]] || { echo "tier-s: root only"; exit 1; }
[[ -z ${TIER_S_HOST:-} || $(hostname -s) == "$TIER_S_HOST" ]] || { echo "tier-s: this is not $TIER_S_HOST"; exit 1; }
D=/usr/local/libexec/tier-s
ETC=/etc/tier-s
RUN=/run/tier-s
LOG=/var/log/tier-s
u=${TIER_S_USER:-$(id -un 1000)}; h=$(getent passwd "$u" | cut -d: -f6); uid=$(id -u "$u")
B=${TIER_S_DIR:-$h/tier-s}
GPUID=${TIER_S_GPU_ID:-1002:7551}   # the card's PCI vendor:device
CARD_RENDER=${TIER_S_RENDER_CARD:-renderD129}
DS41_URL=${DS41_URL:?DS41_URL (the rank 0 health URL) is not set in the env file}
slab=/dev/shm/tf-r9700-slab-w61
hu=tier-s-helper.service
ru=tier-s-rank0.service; rc=tier-s-rank0
alert='INVALIDATE_TLBS|MES.*(failed|timeout|full|error)|ring .* timeout|GPU reset|GPU Recovery Failed|amdgpu.*(page.fault|wedged)|SMU.*(unknown response|hanged)|device lost from bus'
MES_EXPECT=${TIER_S_MES_EXPECT:-0x00000093}   # the MES firmware the soak and the windows ran (linux-firmware 20260916)
mkdir -p "$RUN" "$LOG"
say() { echo "$(date '+%F %T') $*" | tee -a "$LOG/tier-s.log"; }
asuser() { runuser -u "$u" -- env HOME="$h" XDG_RUNTIME_DIR=/run/user/$uid "$@"; }
gpu() { lspci -D -d "$GPUID" | awk 'NR==1{print $1}'; }
# The latch covers an attach in progress or a card that disappeared from PCI.
# Only a host restart clears it. An empty result counts only if lspci succeeded.
check_no_card() {
  local devices
  [ -d "$RUN" ] || { echo "isolation: cannot check the latch in $RUN" >&2; exit 1; }
  if [ -e "$RUN/attached" ]; then
    say "isolation: $RUN/attached is set, refusing another attach or rollback"
    return 1
  fi
  if devices=$(lspci -D -d "$GPUID" 2>&1) && [ -z "$devices" ]; then return 0; fi
  : >> "$RUN/attached" || exit 1
  say "isolation: cannot confirm absence of $GPUID (${devices:-lspci failed}), set $RUN/attached"
  return 1
}
mode() { cat "$ETC/mode" 2>/dev/null || echo off; }
# power: "auto" = the card's own power management (default DPM, runtime PM; idle 7 W, measured 12-10); "peak" = profile_peak + power/control=on on the
# path (idle 130-145 W, the setting of every window before 12-10 14:42). /etc/tier-s/power; anything but "auto" means peak.
power() { local p; p=$(cat "$ETC/power" 2>/dev/null); [ "$p" = auto ] && echo auto || echo peak; }
level() { local g; g=$(gpu); [ -n "$g" ] && cat "/sys/bus/pci/devices/$g/power_dpm_force_performance_level" 2>/dev/null; }
# (the READY line of THIS start of the unit: an earlier start's line in the boot's journal let rank 0 start before a helper that loads for a while)
helper_ready() { [ "$(systemctl is-active "$hu" 2>/dev/null)" = active ] && journalctl _SYSTEMD_INVOCATION_ID="$(systemctl show -p InvocationID --value "$hu" 2>/dev/null)" --no-pager -o cat 2>/dev/null | grep -q '^READY '; }
ups_bad() { [ -n "${TIER_S_NUT:-}" ] || return 1   # no UPS configured: never degrades
  # 0 = on battery / low / overloaded; 1 = fine or unknown (an unreachable UPS never degrades)
  local st; st=$(timeout 10 python3 "$D/ups.py" line 2>/dev/null | cut -d'|' -f1)
  case " $st " in *" OB "*|*" LB "*|*" OVER "*|OB*|LB*) return 0;; esac
  return 1
}
mes_of() { # the MES firmware version the card loaded
  local g=$1 f
  for f in /sys/kernel/debug/dri/*/amdgpu_firmware_info; do
    [ -e "$f" ] || continue
    grep -q "dev=$g" "$(dirname "$f")/name" 2>/dev/null || continue
    awk '/^MES feature/{print $NF; exit}' "$f"; return
  done
}
degrade() { # WHY: the helper goes and stays away until a recycle or the next boot
  [ -e "$RUN/degraded" ] && return 0
  echo "$(date '+%F %T') $*" > "$RUN/degraded"
  say "DEGRADE: $* -> helper stopped; rank 0 serves plain"
  systemctl stop "$hu" 2>/dev/null
}

# Guard and recycle hold the same lock while reading/updating this position.
# Keep it across guard restarts, but not host boots (/run). Use a time origin only
# until there is a cursor; cursors distinguish entries within the same second.
save_position() {
  printf '%s\n' "$1" > "$RUN/guard-position.new" && mv -f "$RUN/guard-position.new" "$RUN/guard-position"
}
journal_position() {
  local last=${1##*$'\n'}
  case "$last" in
    '-- cursor: '*) printf '%s\n' "--after-cursor=${last#-- cursor: }";;
    *) return 1;;
  esac
}
poll_kernel() {
  local position batch next hit
  position=$(cat "$RUN/guard-position") || return 1
  batch=$(journalctl -k -b --no-pager --show-cursor "$position") || return 1
  hit=$(grep -E -i "$alert" <<< "$batch" | tail -1)
  if [ -n "$hit" ] && [ ! -e "$RUN/degraded" ]; then
    echo "$(date '+%F %T') $hit" >> "$LOG/KERNEL-ALERT"
    degrade "kernel: ${hit:0:160}"
  fi
  if next=$(journal_position "$batch"); then save_position "$next"; fi
}

STATE=/var/lib/tier-s
SETTLE=${TIER_S_SETTLE:-780}      # s since the card was last in use before an attach is tried
mkdir -p "$STATE"
mark_use() { touch "$STATE/last-use"; }
gap() { local m; m=$(stat -c %Y "$STATE/last-use" 2>/dev/null) || { echo 999999; return; }; echo $(( $(date +%s) - m )); }
attach_all() { # the attach sequence: dock, pin, checks, helper. 0 = helper READY. Otherwise 1 and $WHY says what stopped it.
  WHY=
  # Claim the latch before authorizing the dock, even if another caller raced the check.
  (set -C; : > "$RUN/attached") || { WHY="could not claim $RUN/attached"; say "attach: $WHY"; return 1; }
  mark_use
  say "attach: starting"
  ${TIER_S_ATTACH:-/usr/local/sbin/r9700-attach.sh} now >> "$LOG/tier-s.log" 2>&1 || { WHY="no-card: r9700-attach.sh failed (see the log; the card may need a restart of the host and some minutes)"; say "attach: $WHY"; return 1; }
  mark_use
  local pin g mes
  if [ "$(power)" = peak ]; then
    /usr/bin/bash "$D/r9-pin.sh" >> "$LOG/tier-s.log" 2>&1 || { WHY="no-helper: profile_peak not confirmed"; say "attach: $WHY"; return 1; }
  fi
  pin=$(/usr/bin/bash "$D/r9-pin.sh" show 2>&1 || true)
  if [ "$(power)" = peak ] && grep -E '^ +0000:[0-9a-f:.]+ control=' <<<"$pin" | grep -v -q 'control=on '; then WHY="no-helper: a path device is not power/control=on"; say "attach: $WHY"; return 1; fi
  if [ "$(power)" = peak ] && grep -q -E 'aspm=ASPM [A-Za-z0-9 ]*Enabled' <<<"$pin"; then WHY="no-helper: ASPM is enabled on the path"; say "attach: $WHY"; return 1; fi
  g=$(gpu); mes=$(mes_of "$g")
  say "attach: attached $g level=$(level) MES=${mes:-unread} (expected $MES_EXPECT)"
  [ -n "$mes" ] && [ "$mes" = "$MES_EXPECT" ] || { WHY="no-helper: MES ${mes:-unread} is not the checked version"; say "attach: $WHY"; return 1; }
  if journalctl -k -b --no-pager | grep -E -i -q "$alert"; then WHY="no-helper: a driver alert line is in the kernel log"; say "attach: $WHY"; return 1; fi
  [ "$(basename "$(readlink -f /sys/class/drm/$CARD_RENDER/device 2>/dev/null)")" = "$g" ] || { WHY="no-helper: $CARD_RENDER is not the R9700"; say "attach: $WHY"; return 1; }
  systemctl start "$hu" || { WHY="no-helper: the helper unit did not start"; say "attach: $WHY"; return 1; }
  for _ in $(seq 180); do helper_ready && break; [ "$(systemctl is-active "$hu")" = active ] || break; sleep 0.5; done
  if helper_ready; then say "attach: helper READY"; echo "ready" >> "$RUN/boot.txt"; return 0; fi
  systemctl stop "$hu"; WHY="no-helper: the helper did not become READY"; say "attach: $WHY"; return 1
}
late_attach() { # the guard's: rank 0 has been serving plain since boot; stop it, attach, start it again (the pair restarts)
  say "late attach: stopping rank 0 (the router fallback answers)"
  systemctl stop "$ru"
  rm -f "$RUN/degraded" "$slab"
  attach_all || echo "$WHY" >> "$RUN/boot.txt"
  systemctl start "$ru"; say "late attach: rank 0 started (helper $(systemctl is-active "$hu"))"
}

case "${1:-status}" in
  on|off)
    mkdir -p "$ETC" && echo "$1" > "$ETC/mode" || exit 1
    say "mode file: $1 (read at the next boot)";;
  power-auto|power-peak)   # the card's power setting for the NEXT attach (a running card is changed by hand, see NOTES)
    mkdir -p "$ETC"; echo "${1#power-}" > "$ETC/power"; say "power file: ${1#power-} (read at the next attach)";;

  check-no-card) check_no_card;;  # install.sh disable
  boot)
    check_no_card || exit 0      # leave any live helper's boot and guard state intact
    rm -f "$RUN/degraded" "$RUN/late-tries"
    : > "$RUN/boot.txt"
    fail() { say "boot: NO CARD: $*"; echo "no-card: $*" >> "$RUN/boot.txt"; exit 0; }       # exit 0: rank 0 starts anyway, plain
    [ "$(mode)" = on ] || fail "mode is $(mode)"
    [ -x "$B/run/helper" ] && [ -s "${TIER_S_WEIGHTS_DIR:?}/weights.bin" ] || fail "the helper or its weights are missing (is the weights directory mounted?)"
    [ ! -e /usr/lib/firmware/updates/amdgpu ] || fail "a firmware override is installed (this setup is checked with the packaged firmware only)"
    ups_bad && fail "the UPS is not on line power"
    if compgen -G '/sys/class/kfd/kfd/proc/[0-9]*' > /dev/null; then fail "a process has a GPU open already: $(ls /sys/class/kfd/kfd/proc | xargs)"; fi
    g=$(gap)
    # A card that Linux used a few minutes ago has not settled: 12-10 12:12 the attach 30 s after a restart left it with no amdgpu
    # (MES SET_HW_RSRC failed, IO_PAGE_FAULTs); every attach after >= 13 min idle worked. Start plain now, the guard attaches later.
    [ "$g" -ge "$SETTLE" ] || fail "settling: the card was in use ${g}s ago (< ${SETTLE}s); the guard attaches later"
    attach_all || { echo "$WHY" >> "$RUN/boot.txt"; }
    exit 0;;

  helper-pre)
    if [ ! -e "$slab" ]; then
      gid=$(id -g "$u") && install -o "$uid" -g "$gid" -m 600 /dev/null "$slab"
    fi;;

  rank0-pre)
    if [ -n "$(gpu)" ]; then   # an attached card and a GPU process outside the two isolated units must never meet
      # $ETC/gpu-allow (local to the machine, optional): one name a line of a further unit or container whose cgroup may hold a GPU
      # process beside the card (matched as "/NAME" in /proc/PID/cgroup, like the two units); no file or an empty one = only the two
      allow=$(grep -v -E '^[[:space:]]*(#|$)' "$ETC/gpu-allow" 2>/dev/null | tr -d ' \t\r')
      for p in /sys/class/kfd/kfd/proc/[0-9]*; do
        [ -e "$p" ] || continue; p=${p##*/}
        cg=$(cat "/proc/$p/cgroup" 2>/dev/null); ok=0
        case "$cg" in *"/$hu"*|*"/$ru"*) ok=1;; esac
        for a in $allow; do case "$cg" in *"/$a"*) ok=1;; esac; done
        [ "$ok" = 1 ] || { say "rank0-pre: REFUSED: GPU process $p outside the isolated units ($cg) beside the attached R9700"; exit 1; }
      done
    fi
    asuser podman rm -f -i "$rc" >/dev/null 2>&1 || :
    say "rank0-pre: ok (card=$(gpu || true) helper=$(systemctl is-active "$hu") degraded=$([ -e "$RUN/degraded" ] && echo yes || echo no))";;

  rank0-stop)
    if asuser podman container exists "$rc"; then
      timeout -k 3s 50s runuser -u "$u" -- env HOME="$h" XDG_RUNTIME_DIR=/run/user/$uid podman stop --ignore -t 40 "$rc" || :
    fi;;

  guard)
    say "guard: up (mode $(mode), card $(gpu || true))"
    origin=$(date +%s.%6N); n=0; upsn=0
    exec 9>> "$RUN/guard.lock" || exit 1
    while :; do
      flock -n 9 || { sleep 20; continue; }
      if [ ! -s "$RUN/guard-position" ]; then save_position "--since=@$origin" || exit 1; fi
      g=$(gpu)
      if [ -n "$g" ]; then
        f=/sys/bus/pci/devices/$g/power_dpm_force_performance_level
        l=$(cat "$f" 2>/dev/null)
        # (power=auto, or a power-save test flag /run/tier-s/powersave-test: the level is left alone)
        [ -n "$l" ] && mark_use
        if [ -n "$l" ] && [ "$l" != profile_peak ] && [ ! -e "$RUN/powersave-test" ] && [ "$(power)" = peak ]; then echo profile_peak > "$f"; say "guard: LEVEL was '$l', written again -> $(cat "$f" 2>/dev/null)"; fi
        poll_kernel || say "guard: kernel journal poll failed, will retry"
        if [ -e "$RUN/attached" ] && [ ! -e "$RUN/degraded" ] && grep -q '^ready' "$RUN/boot.txt" 2>/dev/null && [ "$(systemctl is-active "$hu")" != active ]; then
          degrade "the helper unit is not active: $(systemctl is-active "$hu")"
        fi
        if ups_bad; then upsn=$((upsn + 1)); [ "$upsn" -ge 2 ] && degrade "UPS not on line power"; else upsn=0; fi
        if [ $((n % 3)) = 0 ]; then
          d=/sys/bus/pci/devices/$g; hw=$(ls -d "$d"/hwmon/hwmon* 2>/dev/null | head -1)
          mib() { echo $(( $(cat "$d/$1" 2>/dev/null || echo 0) / 1048576 )); }
          ev=""
          for p in /sys/class/kfd/kfd/proc/[0-9]*; do
            [ -d "$p" ] || continue; pid=${p##*/}
            for s in "$p"/stats_*; do [ -e "$s/evicted_ms" ] && ev="$ev $(cat "/proc/$pid/comm" 2>/dev/null):${s##*_}=$(cat "$s/evicted_ms" 2>/dev/null)"; done
          done
          lnk=$(lspci -vv -s "$g" 2>/dev/null | grep -o 'LnkSta:[^,]*,[^,]*' | head -1 | tr -d '\t' | tr ' ' '_')
          echo "$(date '+%F %T') level=$(cat "$f" 2>/dev/null) vram=$(mib mem_info_vram_used)MiB power=$(( $(cat "$hw/power1_average" 2>/dev/null || echo 0) / 1000000 ))W temp=$(( $(cat "$hw/temp1_input" 2>/dev/null || echo 0) / 1000 ))C sclk=$(( $(cat "$hw/freq1_input" 2>/dev/null || echo 0) / 1000000 ))MHz $lnk helper=$(systemctl is-active "$hu" 2>/dev/null) rank0=$(systemctl is-active "$ru" 2>/dev/null) degraded=$([ -e "$RUN/degraded" ] && echo yes || echo no) evicted_ms:$ev" >> "$LOG/telemetry.log"
        fi
      fi
      # a start without the card or the helper ("settling", or an attach that failed): try again once the card has settled, twice at most
      if [ "$(mode)" = on ] && [ ! -e "$RUN/attached" ] && [ ! -e "$RUN/degraded" ] && ! grep -q '^ready' "$RUN/boot.txt" 2>/dev/null \
         && grep -q 'no-card: settling' "$RUN/boot.txt" 2>/dev/null \
         && [ "$(cat "$RUN/late-tries" 2>/dev/null || echo 0)" -lt 2 ] && [ "$(gap)" -ge "$SETTLE" ] && ! ups_bad \
         && [ "$(awk '{print int($1)}' /proc/uptime)" -ge 300 ]; then
        echo $(( $(cat "$RUN/late-tries" 2>/dev/null || echo 0) + 1 )) > "$RUN/late-tries"
        late_attach
      fi
      flock -u 9 || exit 1
      n=$((n + 1)); sleep 20
    done;;

  recycle)   # leave a degrade without a reboot: the pair restarts (a few minutes without the local model; the router fallback answers)
    exec 9>> "$RUN/guard.lock" && flock 9 || exit 1
    # Skip the old journal backlog at recycle admission, not messages from the new start.
    origin=$(date +%s.%6N)
    if ! batch=$(journalctl -k -b --no-pager --show-cursor -n 1); then
      say "recycle: could not read the kernel journal position; leaving the units unchanged"
      exit 4
    fi
    say "recycle: stopping rank 0 and the helper"
    systemctl stop "$ru" "$hu" || { say "recycle: stop failed; leaving the slab and degraded latch untouched"; exit 4; }
    if ! save_position "$(journal_position "$batch" || printf '%s\n' "--since=@$origin")"; then
      say "recycle: could not save the kernel journal position; leaving the units stopped"
      exit 4
    fi
    rm -f "$RUN/degraded" "$slab"
    if [ -z "$(gpu)" ]; then say "recycle: no card on the bus: only a boot (or the guard's late attach) attaches"; systemctl start "$ru"; exit 3; fi
    if [ "$(basename "$(readlink -f /sys/bus/pci/devices/$(gpu)/driver 2>/dev/null)")" != amdgpu ]; then say "recycle: the card has no amdgpu: not touching it"; systemctl start "$ru"; exit 4; fi
    if [ "$(power)" = peak ]; then /usr/bin/bash "$D/r9-pin.sh" >> "$LOG/tier-s.log" 2>&1 || { say "recycle: profile_peak not confirmed; rank 0 starts plain"; systemctl start "$ru"; exit 4; }; fi
    systemctl start "$hu" && for _ in $(seq 180); do helper_ready && break; sleep 0.5; done
    if helper_ready; then say "recycle: helper READY"; echo "ready" >> "$RUN/boot.txt"; else systemctl stop "$hu"; say "recycle: helper not READY; rank 0 starts plain"; fi
    systemctl start "$ru"; say "recycle: rank 0 started";;

  status)
    g=$(gpu)
    echo "mode=$(mode) power=$(power) card=${g:-none} level=$(level) dock_authorized=$(cat "${TIER_S_DOCK_AUTH:-/nonexistent}" 2>/dev/null)"
    echo "boot: $(cat "$RUN/boot.txt" 2>/dev/null | tr '\n' ' ')"
    echo "units: boot=$(systemctl is-active tier-s-boot.service 2>/dev/null) helper=$(systemctl is-active "$hu" 2>/dev/null) rank0=$(systemctl is-active "$ru" 2>/dev/null) guard=$(systemctl is-active tier-s-guard.service 2>/dev/null)   degraded: $(cat "$RUN/degraded" 2>/dev/null || echo no)"
    echo "kfd: $(for p in /sys/class/kfd/kfd/proc/[0-9]*; do [ -e "$p" ] || continue; q=${p##*/}; printf '%s(%s)[%s] ' "$q" "$(cat /proc/$q/comm 2>/dev/null)" "$(find "$p/" -maxdepth 1 -printf '%f\n' | grep -E '^(vram|stats)_[0-9]+$' | cut -d_ -f2 | sort -u | xargs)"; done)"
    echo "ds41: $(curl -s -o /dev/null -w '%{http_code}' -m5 $DS41_URL)   kernel alert lines this boot: $(journalctl -k -b --no-pager | grep -c -E -i "$alert")   trips this boot: $(journalctl -b -u "$ru" --no-pager -o cat 2>/dev/null | grep -c 'the offload failed')"
    journalctl -b -u "$ru" --no-pager -o cat 2>/dev/null | grep -E 'offload failed|on again|not usable|TF_DS_R9700=shared' | awk '!s[$0]++' | tail -n 4 | cut -c1-200
    tail -n 1 "$LOG/telemetry.log" 2>/dev/null | cut -c1-330;;
  *) echo "usage: tier-s.sh boot|helper-pre|rank0-pre|rank0-stop|guard|recycle|status|on|off|check-no-card"; exit 2;;
esac
