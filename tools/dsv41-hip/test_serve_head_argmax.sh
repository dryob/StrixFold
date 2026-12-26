#!/bin/bash
# Host only: resolve the real launch config and exercise the Tier S wrapper up to the flock boundary.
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
    case $item in TF_DS_HEAD_ARGMAX=*) printf '%s\n' "$item";; esac
  done
}

for rank in 0 1; do
  for setting in 'unset HEAD_ARGMAX' HEAD_ARGMAX= HEAD_ARGMAX=0 HEAD_ARGMAX=1 HEAD_ARGMAX=check; do
    want=
    case $setting in HEAD_ARGMAX=1|HEAD_ARGMAX=check) want=TF_DS_$setting;; esac
    env_out=$(resolve "$rank" "$setting")
    got=$(head_env <<< "$env_out")
    if [ "$got" != "$want" ]; then
      printf 'rank %s %s: expected [%s], got [%s]\n' "$rank" "$setting" "$want" "$got" >&2
      exit 1
    fi
  done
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
printf '%s\n' 'HEAD_ARGMAX: serve config and Tier S launcher passed'