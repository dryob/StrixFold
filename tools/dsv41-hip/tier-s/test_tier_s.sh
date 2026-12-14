#!/usr/bin/env bash
# Host-only regression: relocate privileged paths and fake external commands.
set -euo pipefail
src=$(cd -- "$(dirname -- "$0")" && pwd)
export T; T=$(mktemp -d)
trap 'rm -rf -- "$T"' EXIT
export HOME=$T/home TIER_S_ENV=$T/tier-s.env TIER_S_USER=operator
export DS41_URL=http://127.0.0.1:1 TIER_S_WEIGHTS_DIR=$T/weights TIER_S_IMAGE=test-image
unset TIER_S_DIR TIER_S_HOST TIER_S_NUT
mkdir -p "$HOME/tfp/deploy/current/tools/dsv41-hip" "$T/bin" "$T/units" "$T/etc" "$T/run" \
  "$T/sys/bus/pci/devices/0000:01:00.0" "$T/shm"
printf 'auto\n' > "$T/etc/power"
printf '300.00 0.00\n' > "$T/uptime"
ln -s "$T/amdgpu" "$T/sys/bus/pci/devices/0000:01:00.0/driver"
touch "$T/amdgpu"
for script in tier-s.sh install.sh rank.sh; do
  sed -e '/^\[\[ \$EUID == 0 \]\]/d' \
      -e "s|/var/lib/tier-s|$T/state|g; s|/run/tier-s|$T/run|g; s|/var/log/tier-s|$T/log|g" \
      -e "s|/etc/tier-s|$T/etc|g; s|/dev/shm/tf-r9700-slab-w61|$T/shm/slab|g" \
      -e "s|/sys/|$T/sys/|g; s|/var/tmp/halo-gpu.lock|$T/rank.lock|g; s|/usr/local/libexec/tier-s|$T/libexec|g" \
      -e "s|/proc/uptime|$T/uptime|g" \
      "$src/$script" > "$T/$script"
done
cat > "$T/fakes" <<'EOF'
id() { case $1 in -u) echo 2401;; -g) echo 3402;; *) return 2;; esac; }
getent() { printf 'operator:x:2401:3402::%s:/bin/bash\n' "$HOME"; }
install() { printf '%s\n' "$*" >> "$T/installs"; cp "${@: -2:1}" "${@: -1}"; }
lspci() { [[ -e $T/no-card ]] || echo '0000:01:00.0'; }
date() { case $1 in +%s*) cat "$T/clock" 2>/dev/null || echo 1000;; *) echo time;; esac; }
fake_attach() { return 1; }
export TIER_S_ATTACH=fake_attach
systemctl() {
  case $1 in stop|start) printf '%s\n' "$*" >> "$T/service-actions";; esac
  case "$1 $2" in
    'stop tier-s-helper.service') echo inactive > "$T/helper"; echo stop >> "$T/trips";;
    'stop tier-s-rank0.service')
      [[ ! -e $T/stop-fails ]] || return 6
      if [[ ${3:-} == tier-s-helper.service ]]; then echo inactive > "$T/helper"; fi;;
    'start tier-s-helper.service')
      echo active > "$T/helper"
      if [[ -e $T/inject ]]; then echo '1001.000003 GPU reset during recycle' >> "$T/events"; fi;;
    'start tier-s-rank0.service')
      [[ ! -e $T/start-fails ]] || return 7
      if [[ -e $T/inject-rank ]]; then
        echo '1003.000002 GPU reset during rank start' >> "$T/events"
        echo 1003.000003 > "$T/clock"
      fi;;
    'is-active tier-s-helper.service') cat "$T/helper";;
    is-active\ *) echo active;;
    'show -p') echo helper-invocation;;
    *) echo "unexpected systemctl: $*" >&2; return 2;;
  esac
}
journalctl() {
  if [[ $1 == _SYSTEMD_INVOCATION_ID=* ]]; then echo 'READY fake helper'; return; fi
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
  [[ ! -e $T/one-poll ]] || exit 0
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
timeout 10 bash "$T/tier-s.sh" guard > "$T/guard.stdout"
timeout 10 bash "$T/tier-s.sh" guard >> "$T/guard.stdout"
check 'guard logs once, skips old alerts, and retries the fresh alert after restart and read failure' \
  $'inactive:1:1\ninactive:1:1\nactive:1:1\nactive:1:1\ninactive:2:2' "$(cat "$T/polls")"
check 'only the first and fresh kernel entry are recorded' \
  $'1001.000001 GPU reset first\n1001.000003 GPU reset during recycle' "$(cut -d' ' -f2- "$T/log/KERNEL-ALERT")"

# With no cursor yet, the since timestamp must precede the rank start too.
rm "$T/inject"
: > "$T/events"
printf '1003.000001\n' > "$T/clock"
touch "$T/one-poll" "$T/inject-rank"
bash "$T/tier-s.sh" recycle > "$T/recycle.stdout"
timeout 10 bash "$T/tier-s.sh" guard > "$T/guard.stdout"
check 'empty journal preserves the kernel alert from rank startup' \
  '1003.000002 GPU reset during rank start' "$(tail -n 1 "$T/log/KERNEL-ALERT" | cut -d' ' -f2-)"
rm "$T/inject-rank"

bash "$T/tier-s.sh" helper-pre
printf 'existing slab\n' > "$T/shm/slab"
bash "$T/tier-s.sh" helper-pre
check 'new slab is created once with the service user primary UID/GID and mode' \
  "-o 2401 -g 3402 -m 600 /dev/null $T/shm/slab" "$(cat "$T/installs")"
check 'existing slab is not replaced' 'existing slab' "$(cat "$T/shm/slab")"

printf '%s\n' 'existing latch' > "$T/run/degraded"
printf '%s\n' '--after-cursor=0' > "$T/run/guard-position"
touch "$T/stop-fails"
: > "$T/service-actions"
rc=0; bash "$T/tier-s.sh" recycle > "$T/recycle.stdout" 2>&1 || rc=$?
check 'recycle stop failure leaves position, slab and latch intact and never starts units' \
  $'failed\n--after-cursor=0\nexisting slab\nexisting latch\nstop tier-s-rank0.service tier-s-helper.service' \
  "$(if ((rc)); then echo failed; else echo success; fi; cat "$T/run/guard-position" "$T/shm/slab" "$T/run/degraded" "$T/service-actions" 2>/dev/null)"

rm -f "$T/run/degraded"
printf '%s\n' '--after-cursor=1' > "$T/run/guard-position"
printf 'on\n' > "$T/etc/mode"
printf 'no-card: settling\n' > "$T/run/boot.txt"
: > "$T/service-actions"
timeout 10 bash "$T/tier-s.sh" guard > "$T/guard.stdout" 2>&1
check 'late attach stop failure leaves position and slab intact and never attaches or starts rank 0' \
  $'--after-cursor=1\nexisting slab\nstop tier-s-rank0.service' \
  "$(cat "$T/run/guard-position" "$T/shm/slab" "$T/service-actions" 2>/dev/null; if [[ -e $T/run/attached ]]; then echo attached; fi)"

rm "$T/stop-fails"
rm -f "$T/state/last-use"
touch "$T/start-fails"
: > "$T/service-actions"
timeout 10 bash "$T/tier-s.sh" guard > "$T/guard.stdout" 2>&1
check 'late attach reports a failed rank start instead of success and keeps the guard running' \
  $'stop tier-s-rank0.service\nstart tier-s-rank0.service\nlate attach: rank 0 start failed' \
  "$(cat "$T/service-actions"; sed -n 's/^time \(late attach: rank 0 start.*\)/\1/p' "$T/guard.stdout")"

for path in helper plain; do
  if [[ $path == plain ]]; then touch "$T/no-card"; fi
  rc=0; bash "$T/tier-s.sh" recycle > "$T/recycle.stdout" 2>&1 || rc=$?
  check "recycle ($path) propagates a failed rank start without claiming success" \
    $'7\nrecycle: rank 0 start failed' "$rc"$'\n'"$(sed -n 's/^time \(recycle: rank 0 start.*\)/\1/p' "$T/recycle.stdout")"
done

export PATH=$T/bin:$PATH
cat > "$T/bin/taskset" <<'EOF'
#!/usr/bin/env bash
shift 2
exec "$@"
EOF
chmod +x "$T/bin/taskset"
cat > "$HOME/tfp/deploy/current/tools/dsv41-hip/serve_lib.sh" <<'EOF'
serve_load() { ENGINE_CPUS=0; }
serve_check_shutdown_grace() { :; }
serve_env() { SERVE_ENV=(PATH=/usr/bin:/bin); }
serve_cmd() { SERVE_CMD=(unused --hip-kit unused); }
EOF
export TIER_S_DIR=$HOME/alternate
for dir in "$HOME/tier-s" "$TIER_S_DIR"; do
  mkdir -p "$dir/bin"
  cat > "$dir/bin/tensorfold-native" <<'EOF'
#!/usr/bin/env bash
printf '%s\n' "$PWD" "$0" "$2" "$TF_DS_PROMPT_DISK_DIR" "${TF_DS_R9700_ROWS:-unset}"
EOF
  chmod +x "$dir/bin/tensorfold-native"
done
cp "$T/rank.sh" "$TIER_S_DIR/rank.sh"
# The fallback stays compatible. With an override the binary, kit and file gates follow it.
printf '%s\n' "$T/alternate-cache" > "$TIER_S_DIR/prefix-root"
check 'default rank directory' "$HOME/tier-s" "$(env -u TIER_S_DIR bash "$T/rank.sh" 0 r9 | sed -n '1p')"
check 'custom rank directory' "$(printf '%s\n' "$TIER_S_DIR" "$TIER_S_DIR/bin/tensorfold-native" \
  "$TIER_S_DIR/kit/gfx1151/dsv41" "$T/alternate-cache/prefix-r9" unset)" "$(bash "$T/rank.sh" 0 r9)"

# Render, read the generated systemd inputs and simulate Podman's import-by-name.
bash "$T/install.sh" render "$T/units"
unit=$T/units/tier-s-rank0.service
envfile=$(sed -n 's/^EnvironmentFile=-//p' "$unit")
check 'rank 0 has an optional environment file' "$T/etc/rank0.env" "$envfile"
check 'helper and rank 0 use the configured user primary group' $'User=operator\nUser=operator' \
  "$(sed -n '/^\(User\|Group\)=/p' "$T/units/tier-s-helper.service" "$unit")"
execstart=$(sed -n '/^ExecStart=/s/^ExecStart=//p' "$unit")
read -r -a args <<< "$execstart"
fake_podman() {
  local -a container_env=()
  local name
  while (($#)); do
    case $1 in
      --env-host|--env-file*) echo "unexpected bulk env forwarding: $1" >&2; return 2;;
      -e)
        name=$2; shift
        case $name in
          *=*) container_env+=("$name");;
          *\**) echo "wildcard env forwarding: $name" >&2; return 2;;
          *) [[ -v $name ]] && container_env+=("$name=${!name}");;
        esac;;
      test-image) shift; break;;
    esac
    shift
  done
  printf '%s\n' "${container_env[@]}" | sed -n '/^TF_DS_R9700_\|^SESSION_TOKEN=/p' | sort
  [[ $1 == /bin/bash && $2 == "$TIER_S_DIR/rank.sh" ]] || return 2
  env -i PATH="$PATH" BASH_ENV="$BASH_ENV" "${container_env[@]}" "$@" | sed -n '5p'
}
authorized_env=(TF_DS_R9700_ROWS TF_DS_R9700_REARM_S TF_DS_R9700_REARM_MAX TF_DS_R9700_STALE_MS \
  TF_DS_R9700_GRACE_S TF_DS_R9700_GRACE_US TF_DS_R9700_WARMUP_US)
printf '%s=32\n' "${authorized_env[@]}" > "$T/etc/rank0.env"
if [[ -n $envfile ]]; then
  while IFS='=' read -r name value; do export "$name=$value"; done < "$envfile"
fi
export TF_DS_R9700_UNDOCUMENTED=outside-allowlist SESSION_TOKEN=synthetic
check 'only documented knobs cross Podman and a documented value reaches the engine' \
  "$(printf '%s=32\n' "${authorized_env[@]}" | sort; echo 32)" "$(fake_podman "${args[@]:1}")"
exit "$failed"
