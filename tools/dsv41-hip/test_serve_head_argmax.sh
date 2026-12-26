#!/bin/bash
# Host only: resolve the real launch config and exercise Tier S through env -i with stand-in ranks.
set -eu
here=$(cd "$(dirname "$0")" && pwd)
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
mkdir -p "$tmp/deploy/ds-kit"
printf '%s\n' '{"commit":"fixture"}' > "$tmp/deploy/DEPLOY.json"
for f in rope-plain-cos rope-plain-sin rope-compressed-cos rope-compressed-sin; do
  truncate -s $((16384 * 128)) "$tmp/deploy/ds-kit/$f.f32"
done

resolve() (
  local rank=$1; shift
  export TF_SERVE_CONF=$tmp/serve.conf
  { cat "$here/serve.conf"; printf 'DEPLOY_DIR=%q\n' "$tmp/deploy"; printf '%s\n' "$@"; } > "$TF_SERVE_CONF"
  source "$here/serve_lib.sh"
  serve_load "$rank"
  serve_env
  printf '%s\n' "${SERVE_ENV[@]}"
)

# Other resolved values, including the config hash, need not match between fixtures.
head_env() {
  local item
  while IFS= read -r item; do
    case $item in TF_DS_HEAD_ARGMAX=*|TF_DS_SAMPLED_HEAD=*) printf '%s\n' "$item";; esac
  done
}

for rank in 0 1; do
  for setting in 'unset HEAD_ARGMAX' HEAD_ARGMAX= HEAD_ARGMAX=0 HEAD_ARGMAX=1 HEAD_ARGMAX=check \
                 'unset SAMPLED_HEAD' SAMPLED_HEAD= SAMPLED_HEAD=0 SAMPLED_HEAD=1; do
    want=
    case $setting in HEAD_ARGMAX=1|HEAD_ARGMAX=check|SAMPLED_HEAD=0|SAMPLED_HEAD=1) want=TF_DS_$setting;; esac
    env_out=$(resolve "$rank" "$setting")
    got=$(head_env <<< "$env_out")
    if [ "$got" != "$want" ]; then
      printf 'rank %s %s: expected [%s], got [%s]\n' "$rank" "$setting" "$want" "$got" >&2
      exit 1
    fi
  done
  if out=$(resolve "$rank" SAMPLED_HEAD=check 2>&1); then exit 1; fi
  [[ $out == *'SAMPLED_HEAD must be empty, 0 or 1'* ]]
  if out=$(resolve "$rank" WORLD=1 SAMPLED_HEAD=1 2>&1); then exit 1; fi
  [[ $out == *'SAMPLED_HEAD needs WORLD=2'* ]]
done
if out=$(resolve 1 HEAD_ARGMAX='c-h-e-c-k' 2>&1); then
  printf '%s\n' 'invalid HEAD_ARGMAX unexpectedly accepted' >&2
  exit 1
fi
[[ $out == *'HEAD_ARGMAX must be empty, 0, 1 or check'* ]]

fake_home=$tmp/home
mkdir -p "$fake_home/tier-s" "$fake_home/tfp/run/conf" "$fake_home/tfp/deploy/current/tools" "$tmp/bin"
ln -s "$here" "$fake_home/tfp/deploy/current/tools/dsv41-hip"
{ cat "$here/serve.conf"; printf 'DEPLOY_DIR=%q\nHEAD_ARGMAX=1\n' "$tmp/deploy"; } > "$fake_home/tfp/run/conf/my.conf"
conf=$fake_home/tfp/run/conf/my.conf
bundle=$tmp/bundle
mkdir -p "$bundle/model" "$bundle/engram" "$bundle/rank0/rank-cache" "$bundle/rank1/rank-cache"
touch "$bundle/model/"{config.json,tokenizer.json,chat_template.jinja} "$bundle/dsv41_token_map.json" \
  "$bundle/rank0/rank-cache/rank0of2-test.bin" "$bundle/rank1/rank-cache/rank1of2-test.bin"
printf '%s\n' '{"rank_caches":[{"rank":0,"build":{"report":{"file":"rank0of2-test.bin"}}},{"rank":1,"build":{"report":{"file":"rank1of2-test.bin"}}}]}' > "$bundle/inputs_manifest.json"
printf '\nBUNDLE=%q\nBUNDLE_SHA256=%s\nENGRAM_DIR=%q\nVERIFY_REPORT=0\n' \
  "$bundle" "$(sha256sum "$bundle/inputs_manifest.json" | cut -d' ' -f1)" "$bundle/engram" >> "$conf"
mkdir -p "$tmp/deploy/kit" "$fake_home/tier-s/bin"
touch "$tmp/deploy/kit/manifest.json" "$tmp/deploy/ds-kit/engram.json" "$fake_home/tier-s/bin/"{tensorfold-native,tf-dsv41-lanes}
printf 'KIT_SUBDIR=kit\n' >> "$conf"
printf '#!/bin/bash\nprintf "%%s\\n" "$@"\n' > "$tmp/bin/flock"
chmod +x "$tmp/bin/flock"
tier() { HOME=$fake_home PATH="$tmp/bin:$PATH" bash "$here/tier-s/rank.sh" "$1"; }
for rank in 0 1; do
  out=$(tier "$rank")
  [[ $(head_env <<< "$out") == TF_DS_HEAD_ARGMAX=1 ]]
done
printf 'check\n' > "$fake_home/tier-s/head-argmax"
out=$(tier 1)
[[ $(head_env <<< "$out") == TF_DS_HEAD_ARGMAX=check ]]
printf '0\n' > "$fake_home/tier-s/head-argmax"
out=$(tier 0)
[[ -z $(head_env <<< "$out") ]]
printf 'c-h-e-c-k\n' > "$fake_home/tier-s/head-argmax"
if out=$(tier 0 2>&1); then
  printf '%s\n' 'invalid Tier S head-argmax unexpectedly accepted' >&2
  exit 1
fi
[[ $out == *'HEAD_ARGMAX must be empty, 0, 1 or check'* ]]

# Now skip only the lock and CPU pinning. Observe what reaches each binary after the real env -i.
cat > "$tmp/bin/flock" <<'EOF'
#!/bin/bash
[[ $4 == taskset && $7 == env && $8 == -i ]] || exit 2
shift 6
exec "$@"
EOF
cd "$fake_home/tier-s"
mkdir -p bin kit/gfx1151/dsv41
touch kit/gfx1151/dsv41/manifest.json
for binary in tensorfold-native tf-dsv41-lanes; do
  cat > "bin/$binary" <<'EOF'
#!/bin/bash
[[ $TF_DS_R9700 == shared && ! -v TF_DS_LOAD_RING && ! -v TF_FILL_ROUNDS ]] || exit 3
printf '%s %s %s %s %s\n' "${0##*/}" "${TF_DS_HEAD_ARGMAX-unset}" "${TF_DS_SAMPLED_HEAD-unset}" \
  "${TF_FILL_ROUNDS_AUTO-unset}" "${TF_FILL_ROUNDS_STREAM-unset}"
EOF
  chmod +x "bin/$binary"
done
printf 'check\n' > head-argmax
touch load-ring
printf '2\n' > fill-rounds
printf 'FILL_ROUNDS_AUTO=1\nFILL_ROUNDS_STREAM=4\n' >> "$fake_home/tfp/run/conf/my.conf"
export HOME=$fake_home PATH="$tmp/bin:$PATH" TF_DS_SAMPLED_HEAD=inherited
check_sampled() {
  local rank out expected=("tensorfold-native check $1 1 4" "tf-dsv41-lanes check $1 unset unset")
  for rank in 0 1; do
    out=$(bash "$here/tier-s/rank.sh" "$rank" r9)
    if [[ $out != "${expected[rank]}" ]]; then
      printf 'rank %s after env -i: expected [%s], got [%s]\n' "$rank" "${expected[rank]}" "$out" >&2
      exit 1
    fi
  done
}
check_sampled unset
printf 'SAMPLED_HEAD=0\n' >> "$fake_home/tfp/run/conf/my.conf"
check_sampled 0
printf '1\n' > sampled-head
check_sampled 1
rm sampled-head
printf 'SAMPLED_HEAD=1\n' >> "$fake_home/tfp/run/conf/my.conf"
check_sampled 1
printf '0\n1\n' > sampled-head
check_sampled 0
: > sampled-head
check_sampled unset
printf '1x\n' > sampled-head
if out=$(tier 1 2>&1); then exit 1; fi
[[ $out == *'SAMPLED_HEAD must be empty, 0 or 1'* ]]
printf '%s\n' 'HEAD_ARGMAX and SAMPLED_HEAD: serve config and Tier S launcher passed'
