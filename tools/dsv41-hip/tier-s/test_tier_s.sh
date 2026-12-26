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
id() { case "$1 $2" in '-u operator') echo 2401;; '-g operator') echo 3402;; *) return 2;; esac; }
getent() { printf 'operator:x:2401:3402::%s:/bin/bash\n' "$HOME"; }
install() { printf '%s\n' "$*" >> "$T/installs"; : > "$T/shm/slab"; }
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

bash "$T/tier-s.sh" helper-pre
printf 'mapped slab\n' > "$T/shm/slab"
bash "$T/tier-s.sh" helper-pre
check 'helper-pre creates a private slab once with the configured UID and primary GID' \
  "-o 2401 -g 3402 -m 600 /dev/null $T/shm/slab" "$(< "$T/installs")"
check 'helper-pre preserves the mapped slab' 'mapped slab' "$(< "$T/shm/slab")"

saved_latch=$(< "$T/run/degraded")
touch "$T/stop-fails"
rc=0; bash "$T/tier-s.sh" recycle >> "$T/guard.stdout" || rc=$?
check 'failed stop refuses rotation and keeps the degraded latch' \
  "4:mapped slab:$saved_latch:stop-pair" "$rc:$(cat "$T/shm/slab"):$([ ! -f "$T/run/degraded" ] || cat "$T/run/degraded"):$(tail -1 "$T/lifecycle")"

# Render only. The service account has no group named after it.
mkdir -p "$T/units" "$T/bin"
sed -e '/^\[\[ \$EUID == 0 \]\]/d' -e 's|power=/etc/tier-s/power|power=$T/etc/power|' \
  "$src/install.sh" > "$T/install.sh"
export TIER_S_DIR=$HOME/alternate
allowed=(TF_DS_R9700_{ROWS,REARM_S,REARM_MAX,STALE_MS,GRACE_S,GRACE_US,WARMUP_US} TENSORFOLD_SHUTDOWN_GRACE_S)
unset "${allowed[@]}"
export TF_DS_R9700_UNDOCUMENTED=unexpected SESSION_TOKEN=synthetic
TIER_S_WEIGHTS_DIR=$T/weights TIER_S_IMAGE=test-image TIER_S_RANK0_MOUNTS= TIER_S_L2=1 \
  bash "$T/install.sh" render "$T/units" > "$T/render.stdout"
unit=$T/units/tier-s-rank0.service
check 'helper and rank 0 use the service account primary group' $'User=operator\nUser=operator' \
  "$(sed -n '/^\(User\|Group\)=/p' "$T/units/tier-s-helper.service" "$unit")"
check 'rank 0 has an optional unit environment file' 'EnvironmentFile=-/etc/tier-s/rank0.env' \
  "$(sed -n '/^EnvironmentFile=/p' "$unit")"
check 'helper and follower do not import the server grace' '' \
  "$(grep -h TENSORFOLD_SHUTDOWN_GRACE_S "$T/units/tier-s-helper.service" "$T/units/50-tier-s.conf" || true)"

# Use the deployed serve_lib.sh and a tiny bundle. Only the lock, affinity and engines are fake.
deploy=$HOME/tfp/deploy/current
mkdir -p "$deploy/tools" "$deploy/ds-kit" "$HOME/tfp/run/conf" "$HOME/cache"
ln -s "$src/.." "$deploy/tools/dsv41-hip"
echo '{"commit":"fixture"}' > "$deploy/DEPLOY.json"
for table in plain-cos plain-sin compressed-cos compressed-sin; do
  truncate -s $((16384 * 128)) "$deploy/ds-kit/rope-$table.f32"
done
touch "$deploy/ds-kit/engram.json" "$HOME/"{config.json,tokenizer.json,chat_template.jinja,dsv41_token_map.json} \
  "$HOME/cache/"rank{0,1}of2-test.bin
cat > "$HOME/inputs_manifest.json" <<'EOF'
{"rank_caches":[{"rank":0,"build":{"report":{"file":"rank0of2-test.bin"}}},
                {"rank":1,"build":{"report":{"file":"rank1of2-test.bin"}}}]}
EOF
cat "$src/../serve.conf" - > "$HOME/tfp/run/conf/my.conf" <<EOF
BUNDLE=\$HOME MODEL_DIR=\$HOME ENGRAM_DIR=\$HOME RANK_CACHE=\$HOME/cache VERIFY_REPORT=0
BUNDLE_SHA256=$(sha256sum "$HOME/inputs_manifest.json" | cut -d' ' -f1)
STOP_TIMEOUT_S=2
EOF
cat > "$T/bin/flock" <<'EOF'
#!/bin/bash
[[ $1 == -n && $2 == -F && $4 == taskset && $7 == env && $8 == -i ]] || exit 2
shift 6
exec "$@"
EOF
chmod +x "$T/bin/flock"
for dir in "$HOME/tier-s" "$TIER_S_DIR"; do
  mkdir -p "$dir/bin" "$dir/kit/gfx1151/dsv41"
  touch "$dir/kit/gfx1151/dsv41/manifest.json"
  cat > "$dir/bin/tensorfold-native" <<'EOF'
#!/bin/bash
printf '%s\n' "$PWD" "$0" "$TENSORFOLD_HIP_KERNELS" "$TF_DS_PROMPT_DISK_DIR" "${TF_DS_R9700_ROWS:-unset}" \
  "${TENSORFOLD_SHUTDOWN_GRACE_S-unset}"
EOF
  chmod +x "$dir/bin/tensorfold-native"
  ln -s tensorfold-native "$dir/bin/tf-dsv41-lanes"
done
cp "$src/rank.sh" "$TIER_S_DIR/rank.sh"
echo "$T/cache" > "$TIER_S_DIR/prefix-root"
rank_path=$T/bin:/usr/bin:/bin
check 'rank defaults to the home tier-s directory and leaves shutdown grace unset' \
  "$(printf '%s\n' "$HOME/tier-s" "$HOME/tier-s/bin/tensorfold-native" "$HOME/tier-s/kit/gfx1151/dsv41" "$HOME/tier-s/prefix-r9" unset unset)" \
  "$(env -i PATH="$rank_path" HOME="$HOME" bash "$src/rank.sh" 0 r9)"
check 'rank 1 ignores even an invalid inherited server grace' \
  "$(printf '%s\n' "$HOME/tier-s" "$HOME/tier-s/bin/tf-dsv41-lanes" "$HOME/tier-s/kit/gfx1151/dsv41" "$HOME/tier-s/prefix-r9" unset unset)" \
  "$(env -i PATH="$rank_path" HOME="$HOME" TENSORFOLD_SHUTDOWN_GRACE_S=05 bash "$src/rank.sh" 1 r9)"

# Simulate Podman's -e NAME imports from the unit, with no inherited host environment.
read -r -a argv <<< "$(sed -n 's/^ExecStart=//p' "$unit")"
imports=()
container_env=()
export TF_DS_R9700_ROWS=32 TENSORFOLD_SHUTDOWN_GRACE_S=35  # set at service start, after rendering
for ((i=1; i<${#argv[@]}; i++)); do
  case ${argv[i]} in
    -e)
      name=${argv[++i]}
      if [[ $name == *=* ]]; then
        container_env+=("$name")
      else
        [[ $name =~ ^[A-Za-z_][A-Za-z_0-9]*$ ]] || { echo "unexpected environment import: $name" >&2; exit 1; }
        imports+=("$name")
        [[ -v $name ]] && container_env+=("$name=${!name}")
      fi;;
    --env*|-e*) echo "unexpected environment option: ${argv[i]}" >&2; exit 1;;
    test-image) break;;
  esac
done
check 'rank 0 imports only the documented R9700 settings and server grace by name' \
  "$(printf '%s\n' "${allowed[@]}" | sort)" "$(printf '%s\n' "${imports[@]}" | sort)"
check 'unrelated and unset variables stay out of the rank container' 'TF_DS_R9700_ROWS=32' \
  "$(printf '%s\n' "${container_env[@]}" | grep -E '^(TF_DS_R9700_|SESSION_TOKEN=)')"
check 'rendered rank uses the override for its binary, kit and cache and receives ROWS and server grace' \
  "$(printf '%s\n' "$TIER_S_DIR" "$TIER_S_DIR/bin/tensorfold-native" "$TIER_S_DIR/kit/gfx1151/dsv41" "$T/cache/prefix-r9-l21" 32 35)" \
  "$(env -i PATH="$rank_path" "${container_env[@]}" "${argv[@]:i+1}")"
if out=$(env -i PATH="$rank_path" "${container_env[@]}" TENSORFOLD_SHUTDOWN_GRACE_S=36 "${argv[@]:i+1}" 2>&1); then
  echo 'FAIL rank 0 accepted invalid shutdown grace' >&2
  exit 1
fi
[[ $out == *TENSORFOLD_SHUTDOWN_GRACE_S* ]]

exit "$failed"
