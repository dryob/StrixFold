#!/usr/bin/env bash
# Run both entry points in a private tree with only file utilities and fake host commands.
set -euo pipefail
src=$(cd -- "$(dirname -- "$0")" && pwd)
T=$(mktemp -d)
trap 'rm -rf -- "$T"' EXIT
mkdir -p "$T"/{bin,lib,home,units,weights,kit/run,proc}
for cmd in awk cat cut date grep mkdir rm rmdir stat tee touch; do
  ln -s "$(command -v "$cmd")" "$T/bin/$cmd"
done
for script in tier-s.sh install.sh; do
  sed -e '/^\[\[ \$EUID == 0 \]\]/d' \
      -e "s|/usr/local/libexec/tier-s|$T/lib|g; s|/usr/lib/firmware|$T/firmware|g" \
      -e "s|/etc/tier-s|$T/etc|g; s|/var/lib/tier-s|$T/state|g; s|/var/log/tier-s|$T/log|g" \
      -e "s|/run/tier-s|$T/run|g; s|/sys/|$T/sys/|g; s|/proc/|$T/proc/|g; s|/dev/shm/|$T/shm/|g" \
      "$src/$script" > "$T/lib/$script"
  chmod +x "$T/lib/$script"
done
touch "$T/units/tier-s-rank0.service" "$T/kit/run/helper"
chmod +x "$T/kit/run/helper"
echo fixture > "$T/weights/weights.bin"
echo '600 0' > "$T/proc/uptime"
cat > "$T/env" <<'EOF'
TIER_S_USER=operator TIER_S_IMAGE=fixture DS41_URL=unused
TIER_S_DIR=$T/kit TIER_S_UNIT_DIR=$T/units TIER_S_WEIGHTS_DIR=$T/weights
TIER_S_GPU_ID=1002:abcd TIER_S_ATTACH=fake_attach
TIER_S_BLOCK_UNITS=watch.service TIER_S_OLD_USER_UNITS=old.service
id() { echo 2401; }
getent() { echo "operator:x:2401:3402::$HOME:/bin/bash"; }
runuser() { shift 6; "$@"; }
fake_attach() {
  [[ -f $T/run/attached ]] || echo unlatched >> "$T/calls"
  echo attach >> "$T/calls"; return 1
}
flock() { :; }
sleep() { exit 0; }  # one guard poll
lspci() {
  [[ $* == '-D -d 1002:abcd' ]] || return 2
  case $(< "$T/pci") in
    empty) return 0;;
    card) echo '0000:01:00.0 Display controller';;
    *) return 3;;
  esac
}
systemctl() {
  echo "$*" >> "$T/calls"
  case $1 in
    stop)
      [[ $2 != "$scenario.service" ]] || return 1
      if [[ $scenario == race ]]; then echo card > "$T/pci"; fi;;
    show)
      if [[ $scenario == active ]]; then echo active; else echo inactive; fi
      [[ $scenario != show-failed ]];;
    disable) [[ $scenario != disable-failed ]];;
    enable|--user) return 0;;
    *) return 2;;
  esac
}
EOF
run() {
  env -i PATH="$T/bin" HOME="$T/home" T="$T" TIER_S_ENV="$T/env" scenario="$scenario" "$T/lib/$1" "$2"
}
drop=$T/home/.config/systemd/user/watch.service.d/90-tier-s.conf
failed=0
for scenario in boot-latched boot-card-off boot-error boot-empty boot-attach \
                latched card error no-run-dir tier-s-guard tier-s-rank0 tier-s-boot tier-s-helper \
                active show-failed race off-failed disable-failed clean; do
  rm -rf "$T/run" "$T/etc" "$T/state"
  echo empty > "$T/pci"
  run install.sh enable > "$T/out"
  grep -Fxq "ConditionPathExists=!$T/run/attached" "$drop"
  cp "$drop" "$T/before"
  : > "$T/calls"
  case $scenario in
    *latched) echo original > "$T/run/attached";;
    *card*) echo card > "$T/pci";;
    *error) echo error > "$T/pci";;
  esac
  case $scenario in
    boot-card-off|boot-empty) echo off > "$T/etc/mode";;
    boot-latched) echo trip > "$T/run/degraded"; echo ready > "$T/run/boot.txt";;
    boot-error) echo 'no-card: settling' > "$T/run/boot.txt"; echo cursor > "$T/run/guard-position";;
    no-run-dir) rmdir "$T/run"; touch "$T/run";;
    off-failed) rm "$T/etc/mode"; mkdir "$T/etc/mode";;
  esac
  rc=0
  if [[ $scenario == boot-* ]]; then
    run tier-s.sh boot > "$T/out" 2>&1 || rc=$?
    if [[ $scenario == boot-error ]]; then
      # A stale settling record must not authorize a later attach after a bad probe.
      echo empty > "$T/pci"
      run tier-s.sh guard >> "$T/out" 2>&1 || rc=$?
    fi
  else
    run install.sh disable > "$T/out" 2>&1 || rc=$?
  fi
  ok=0
  case $scenario in
    boot-latched)
      [[ $rc == 0 && ! -s $T/calls && -f $T/run/attached && $(< "$T/run/attached") == original &&
         -f $T/run/degraded && -f $T/run/boot.txt && $(< "$T/run/boot.txt") == ready ]] && ok=1;;
    boot-card-off|boot-error)
      [[ $rc == 0 && ! -s $T/calls && -f $T/run/attached ]] && ok=1;;
    boot-empty)
      [[ $rc == 0 && ! -s $T/calls && ! -e $T/run/attached ]] && ok=1;;
    boot-attach)
      [[ $rc == 0 && $(< "$T/calls") == attach && -f $T/run/attached ]] && ok=1;;
    clean)
      [[ $rc == 0 && ! -e $drop && ! -e $T/run/attached && $(< "$T/etc/mode") == off ]] &&
        grep -q '^disable ' "$T/calls" &&
        grep -Fxq -- '--user daemon-reload' "$T/calls" &&
        grep -Fxq -- '--user enable old.service' "$T/calls" &&
        run install.sh disable >> "$T/out" 2>&1 && [[ ! -e $drop ]] && ok=1;;
    *)
      [[ $rc != 0 ]] && cmp -s "$drop" "$T/before" && ! grep -Eq '^--user |^attach' "$T/calls" && ok=1
      case $scenario in
        latched|card|error) [[ -f $T/run/attached && ! -s $T/calls ]] || ok=0;;
        no-run-dir) [[ ! -s $T/calls ]] || ok=0;;
        race|active|show-failed) [[ -f $T/run/attached ]] || ok=0;;
        tier-s-*) [[ -f $T/run/attached && $(grep -Fxc "stop $scenario.service" "$T/calls") == 1 &&
                     $(tail -n 1 "$T/calls") == "stop $scenario.service" ]] || ok=0;;
      esac;;
  esac
  if ((ok)); then echo "PASS $scenario"; else
    echo "FAIL $scenario (exit $rc)" >&2
    head -n 8 "$T/out" "$T/calls" >&2
    failed=1
  fi
done
exit "$failed"
