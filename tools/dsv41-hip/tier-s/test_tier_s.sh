#!/usr/bin/env bash
# Host-only regression: relocate privileged paths and fake external commands.
set -euo pipefail
src=$(cd -- "$(dirname -- "$0")" && pwd)
export T; T=$(mktemp -d)
trap 'rm -rf -- "$T"' EXIT
export HOME=$T/home TIER_S_ENV=$T/tier-s.env TIER_S_USER=operator
export DS41_URL=http://127.0.0.1:1
unset TIER_S_DIR TIER_S_HOST TIER_S_NUT
mkdir -p "$HOME" "$T/etc" "$T/run" \
  "$T/sys/bus/pci/devices/0000:01:00.0" "$T/shm"
printf 'auto\n' > "$T/etc/power"
ln -s "$T/amdgpu" "$T/sys/bus/pci/devices/0000:01:00.0/driver"
touch "$T/amdgpu"
sed -e '/^\[\[ \$EUID == 0 \]\]/d' \
    -e "s|/var/lib/tier-s|$T/state|g; s|/run/tier-s|$T/run|g; s|/var/log/tier-s|$T/log|g" \
    -e "s|/etc/tier-s|$T/etc|g; s|/dev/shm/tf-r9700-slab-w61|$T/shm/slab|g" \
    -e "s|/sys/|$T/sys/|g; s|/usr/local/libexec/tier-s|$T/libexec|g" \
    "$src/tier-s.sh" > "$T/tier-s.sh"
cat > "$T/fakes" <<'EOF'
id() { case $1 in -u) echo 2401;; *) return 2;; esac; }
getent() { printf 'operator:x:2401:3402::%s:/bin/bash\n' "$HOME"; }
lspci() { echo '0000:01:00.0'; }
date() { case $1 in +%s*) echo 1000;; *) echo time;; esac; }
lock_held() { ! flock -n "$T/run/guard.lock" true; }
systemctl() {
  case "$1 $2" in
    'stop tier-s-helper.service') echo inactive > "$T/helper"; echo stop >> "$T/trips";;
    'stop tier-s-rank0.service')
      lock_held || { echo stop-unlocked >> "$T/lifecycle"; return 2; }
      echo stop-pair >> "$T/lifecycle"
      [[ ! -e $T/stop-fails ]] || return 1
      echo inactive > "$T/helper";;
    'start tier-s-helper.service')
      lock_held || { echo helper-unlocked >> "$T/lifecycle"; return 2; }
      echo start-helper >> "$T/lifecycle"
      printf 'helper-%s\n' "$(wc -l < "$T/lifecycle")" > "$T/invocation"
      echo active > "$T/helper"
      if [[ -e $T/inject ]]; then echo '1002.000001 GPU reset during recycle' >> "$T/events"; fi;;
    'start tier-s-rank0.service')
      lock_held && [[ -e $T/ready-$(cat "$T/invocation") ]] || { echo rank-before-ready >> "$T/lifecycle"; return 2; }
      echo start-rank >> "$T/lifecycle";;
    'is-active tier-s-helper.service') cat "$T/helper";;
    is-active\ *) echo active;;
    'show -p') cat "$T/invocation";;
    *) echo "unexpected systemctl: $*" >&2; return 2;;
  esac
}
journalctl() {
  if [[ $1 == _SYSTEMD_INVOCATION_ID=* ]]; then
    [[ $1 == "_SYSTEMD_INVOCATION_ID=$(cat "$T/invocation")" ]] || return 2
    touch "$T/ready-${1#*=}"
    echo 'READY fake helper'; return
  fi
  local after=0 since=0 limit=all cursor=0 arg nr=0 last=0 stamp text
  while (($#)); do
    arg=$1; shift
    case $arg in
      --after-cursor=*) after=${arg#*=};;
      --since=@*) since=${arg#*@};;
      --show-cursor) cursor=1;;
      -n) limit=$1; shift;;
      -k|-b|--no-pager) :;;
      *) echo "unexpected journalctl argument: $arg" >&2; return 2;;
    esac
  done
  if [[ -e $T/journal-fails && $limit == all ]]; then return 1; fi
  while read -r stamp text; do
    nr=$((nr + 1))
    if ((nr > after)) && [[ $stamp > $since || $stamp == "$since" ]]; then
      last=$nr
      if [[ $limit == all ]]; then printf '%s %s\n' "$stamp" "$text"; fi
    fi
  done < "$T/events"
  if [[ $limit == 1 && $last != 0 ]]; then tail -n 1 "$T/events"; fi
  if ((cursor && last)); then printf '%s\n' "-- cursor: $last"; fi
  return 0
}
sleep() {
  [[ $1 == 20 ]] || return 0
  if lock_held; then echo guard-sleep-locked >> "$T/lifecycle"; fi
  printf '%s:%s:%s\n' "$(cat "$T/helper")" "$(wc -l < "$T/log/KERNEL-ALERT")" "$(wc -l < "$T/trips")" >> "$T/polls"
  case $(wc -l < "$T/polls") in
    1) :;;
    2) # A pre-recycle alert not yet consumed by the guard, from the same second.
       echo '1001.000002 GPU reset before recycle' >> "$T/events"
       bash "$T/tier-s.sh" recycle || exit $?;;
    3) # This time a fresh event arrives while the helper is starting.
       touch "$T/inject"
       bash "$T/tier-s.sh" recycle || exit $?
       touch "$T/journal-fails"; exit 0;;
    4) rm "$T/journal-fails";;
    5) exit 0;;
  esac
}
EOF
export BASH_ENV=$T/fakes
check() {
  if [[ $2 == "$3" ]]; then printf 'PASS %s\n' "$1"; else
    printf 'FAIL %s\nexpected:\n%s\nobserved:\n%s\n' "$1" "$2" "$3" >&2; failed=1
  fi
}
failed=0
printf 'active\n' > "$T/helper"
printf '1001.000001 GPU reset first\n' > "$T/events"
mkdir -p "$T/log"
: > "$T/log/KERNEL-ALERT"
: > "$T/trips"
: > "$T/lifecycle"
timeout 10 bash "$T/tier-s.sh" guard > "$T/guard.stdout"
timeout 10 bash "$T/tier-s.sh" guard >> "$T/guard.stdout"
check 'guard logs once, skips old alerts, and retries the fresh alert after restart and read failure' \
  $'inactive:1:1\ninactive:1:1\nactive:1:1\nactive:1:1\ninactive:2:2' "$(cat "$T/polls")"
check 'only the first and fresh kernel entry are recorded' \
  $'1001.000001 GPU reset first\n1002.000001 GPU reset during recycle' "$(cut -d' ' -f2- "$T/log/KERNEL-ALERT")"
check 'recycle owns the lock through new helper READY and rank start; guard sleeps unlocked' \
  $'stop-pair\nstart-helper\nstart-rank\nstop-pair\nstart-helper\nstart-rank' "$(< "$T/lifecycle")"

printf 'mapped slab\n' > "$T/shm/slab"
saved_latch=$(< "$T/run/degraded")
touch "$T/stop-fails"
rc=0; bash "$T/tier-s.sh" recycle >> "$T/guard.stdout" || rc=$?
check 'failed stop refuses rotation and keeps the degraded latch' \
  "4:mapped slab:$saved_latch:stop-pair" "$rc:$(cat "$T/shm/slab"):$([ ! -f "$T/run/degraded" ] || cat "$T/run/degraded"):$(tail -1 "$T/lifecycle")"

exit "$failed"
