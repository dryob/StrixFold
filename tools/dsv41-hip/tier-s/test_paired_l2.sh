#!/usr/bin/env bash
# Host only. Run the rendered pair through rank.sh and serve_lib.sh, with fake rank binaries after env -i.
set -euo pipefail
src=$(cd "$(dirname "$0")" && pwd)
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
fail() { echo "FAIL: $*" >&2; exit 1; }

# As in test_tier_s.sh, bypass the root check only in a private copy. Only render runs.
sed '/^\[\[ \$EUID == 0 \]\]/d' "$src/install.sh" > "$tmp/install.sh"
cat > "$tmp/tier-s.env" <<'EOF'
TIER_S_USER=operator
TIER_S_IMAGE=fixture
TIER_S_WEIGHTS_DIR=$HOME/fixture
getent() { printf 'operator:x:2401:3402::%s:/bin/bash\n' "$HOME"; }
id() { echo 2401; }
EOF
mkdir "$tmp/bin"
cat > "$tmp/bin/flock" <<'EOF'
#!/bin/bash
[[ $4 == taskset && $7 == env && $8 == -i ]] || exit 2
shift 6
exec "$@"
EOF
cat > "$tmp/engine" <<'EOF'
#!/bin/bash
set -eu
if [[ ${0##*/} == tf-dsv41-lanes ]]; then
  while [[ $1 != --prefetch ]]; do shift; done
  prefetch=$2
else
  prefetch=$TF_DS_L2_PREFETCH
fi
printf '%s %s %s %s %s\n' "$TF_DS_CONF" "$prefetch" "${DEBUG_HIP_GRAPH_SEGMENT_SCHEDULING-off}" \
  "${TF_DS_PROMPT_DISK_GIB-0}" "$TF_DS_PROMPT_DISK_DIR"
EOF
chmod +x "$tmp/bin/flock" "$tmp/engine"
conf=$tmp/my.conf
{ cat "$src/../serve.conf"; printf '\nL2_PREFETCH=0\nATTN_SIDE=0\nPROMPT_CACHE_GIB=1\nPROMPT_DISK_GIB=1\n'; } > "$conf"
bundle=$tmp/bundle
mkdir -p "$bundle/model" "$bundle/engram" "$bundle/rank0/rank-cache" "$bundle/rank1/rank-cache"
touch "$bundle/model/"{config.json,tokenizer.json,chat_template.jinja} "$bundle/dsv41_token_map.json" \
  "$bundle/rank0/rank-cache/rank0of2-test.bin" "$bundle/rank1/rank-cache/rank1of2-test.bin"
printf '%s\n' '{"rank_caches":[{"rank":0,"build":{"report":{"file":"rank0of2-test.bin"}}},{"rank":1,"build":{"report":{"file":"rank1of2-test.bin"}}}]}' > "$bundle/inputs_manifest.json"
printf '\nBUNDLE=%q\nBUNDLE_SHA256=%s\nENGRAM_DIR=%q\nVERIFY_REPORT=0\n' \
  "$bundle" "$(sha256sum "$bundle/inputs_manifest.json" | cut -d' ' -f1)" "$bundle/engram" >> "$conf"
for rank in 0 1; do
  home=$tmp/home$rank
  deploy=$home/tfp/deploy/current
  mkdir -p "$home/tier-s/bin" "$home/tfp/run/conf" "$deploy/tools" "$deploy/ds-kit"
  mkdir -p "$home/tier-s/kit/gfx1151/dsv41"
  touch "$home/tier-s/kit/gfx1151/dsv41/manifest.json" "$deploy/ds-kit/engram.json"
  ln -s "$src/.." "$deploy/tools/dsv41-hip"
  ln -s "$conf" "$home/tfp/run/conf/my.conf"
  echo '{"commit":"fixture"}' > "$deploy/DEPLOY.json"
  for table in plain-cos plain-sin compressed-cos compressed-sin; do
    truncate -s $((16384 * 128)) "$deploy/ds-kit/rope-$table.f32"
  done
done
ln -s "$tmp/engine" "$tmp/home0/tier-s/bin/tensorfold-native"
ln -s "$tmp/engine" "$tmp/home1/tier-s/bin/tf-dsv41-lanes"
echo "$tmp/remote" > "$tmp/home1/tier-s/prefix-root"

launch() { # rank, expected prefetch, expected disk budget, optional unit
  local rank=$1 l2=$2 disk=$3 unit=${4:-} root=$tmp/home$1/tier-s suffix= debug=off
  local start override=() out id settings
  [[ $rank == 0 ]] || root=$tmp/remote
  [[ $l2 == 0 ]] || debug=1
  if [[ -n $unit ]]; then
    start=$(grep '^ExecStart=/usr/bin/podman ' "$unit")
    [[ $start == *"/rank.sh $rank r9" && $start =~ ' -e R9_L2='([01])' ' ]] || fail "$unit: unexpected start"
    override=(R9_L2="${BASH_REMATCH[1]}")
    suffix=-l2$l2
  fi
  out=$(env -i HOME="$tmp/home$rank" PATH="$tmp/bin:/usr/bin:/bin" "${override[@]}" bash "$src/rank.sh" "$rank" r9)
  read -r id settings <<< "$out"
  [[ $settings == "$l2 $debug $disk $root/prefix-r9$suffix" ]] || fail "rank $rank expected L2=$l2, got $settings"
  [[ $id =~ ^[0-9a-f]{64}$ ]] || fail "rank $rank: invalid config identity"
  echo "$id"
}

for l2 in 1 0; do
  dir=$tmp/render$l2
  mkdir "$dir"
  if [[ $l2 == 0 ]]; then echo TIER_S_L2=0 >> "$tmp/tier-s.env"; fi
  env -i PATH=/usr/bin:/bin HOME="$tmp/home0" TIER_S_ENV="$tmp/tier-s.env" bash "$tmp/install.sh" render "$dir" >/dev/null
  leader[$l2]=$(launch 0 "$l2" 1 "$dir/tier-s-rank0.service")
  follower[$l2]=$(launch 1 "$l2" 1 "$dir/50-tier-s.conf")
  [[ ${leader[l2]} == "${follower[l2]}" ]] || fail "L2=$l2 differs across cache roots"
done

# Model.launchWord compares only these 16 characters, before lanes.attachDisk can drop states.
[[ ${leader[1]} == "$(sha256sum "$conf" | cut -d' ' -f1)" ]] || fail 'default config identity changed'
[[ ${leader[0]:0:16} != "${follower[1]:0:16}" ]] || fail 'stale L2=1 follower would pass the handshake'
unset_id=$(launch 1 0 1)
for l2 in 0 1; do
  [[ ${leader[l2]:0:16} != "${unset_id:0:16}" ]] || fail "missing override would match L2=$l2"
done

echo L2_PREFETCH=1 >> "$conf"
changed=$(launch 1 0 1 "$tmp/render0/50-tier-s.conf")
[[ ${leader[0]:0:16} != "${changed:0:16}" ]] || fail 'L2=0 masked a config change'
echo PROMPT_DISK_GIB=0 >> "$conf"
off=$(launch 0 0 0 "$tmp/render0/tier-s-rank0.service")
[[ $off == "$(sha256sum "$conf" | cut -d' ' -f1)" ]] || fail 'disk-off config identity changed'
echo 'PASS Tier S paired L2 launch and handshake identities'
