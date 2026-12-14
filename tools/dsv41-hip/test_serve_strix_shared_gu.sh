#!/usr/bin/env bash
# Host-only: the real Tier S wrappers reach env -i with an inert rank binary.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
fake_home=$tmp/home
mkdir -p "$tmp/deploy/ds-kit" "$tmp/bin" "$fake_home"/{tier-s/bin,tfp/run/conf,tfp/deploy/current/tools}
ln -s "$here" "$fake_home/tfp/deploy/current/tools/dsv41-hip"
printf '%s\n' '{"commit":"fixture"}' > "$tmp/deploy/DEPLOY.json"
for f in rope-plain-cos rope-plain-sin rope-compressed-cos rope-compressed-sin; do
  truncate -s $((16384 * 128)) "$tmp/deploy/ds-kit/$f.f32"
done
printf '#!/bin/bash\nshift 6\nexec "$@"\n' > "$tmp/bin/flock"
printf '#!/bin/bash\nexec /usr/bin/env\n' > "$fake_home/tier-s/bin/tensorfold-native"
cp "$fake_home/tier-s/bin/tensorfold-native" "$fake_home/tier-s/bin/tf-dsv41-lanes"
chmod +x "$tmp/bin/flock" "$fake_home/tier-s/bin/"*

module="$tmp/path with spaces/optional.hsaco"
env_for_rank() {
  HOME=$fake_home PATH="$tmp/bin:$PATH" TF_DS_STRIX_SHARED_GU=1 TF_DS_STRIX_SHARED_GU_MODULE=/env-leak \
    TF_DS_STRIX_MOE_TAIL=1 TF_DS_STRIX_MOE_TAIL_MODULE=/env-leak bash "$here/tier-s/rank.sh" "$1"
}
for rank in 0 1; do
  for on in 0 1; do
    { cat "$here/serve.conf"; printf 'DEPLOY_DIR=%q\nSTRIX_SHARED_GU=%q\nSTRIX_SHARED_GU_MODULE=%q\n' "$tmp/deploy" "$on" "$module"; } > "$fake_home/tfp/run/conf/my.conf"
    out=$(env_for_rank "$rank")
    [[ $out != *TF_DS_STRIX_MOE_TAIL* ]]
    if [[ $on == 1 ]]; then
      [[ $out == *$'\n'TF_DS_STRIX_SHARED_GU=1$'\n'* || $out == TF_DS_STRIX_SHARED_GU=1$'\n'* ]]
      [[ $out == *"TF_DS_STRIX_SHARED_GU_MODULE=$module"* ]]
      [[ $out != *'/env-leak'* ]]
    else
      [[ $out != *TF_DS_STRIX_SHARED_GU* ]]
    fi
  done
  printf 'STRIX_SHARED_GU=0\n' >> "$fake_home/tfp/run/conf/my.conf"
  for marker in strix-moe-tail strix-shared-gu; do
    touch "$fake_home/tier-s/$marker"
    out=$(env_for_rank "$rank")
    rm "$fake_home/tier-s/$marker"
    case "$marker" in
      strix-moe-tail) var=TF_DS_STRIX_MOE_TAIL; other=TF_DS_STRIX_SHARED_GU ;;
      strix-shared-gu) var=TF_DS_STRIX_SHARED_GU; other=TF_DS_STRIX_MOE_TAIL ;;
    esac
    [[ $out == *"$var=1"* ]]
    [[ $out == *"${var}_MODULE=$fake_home/tier-s/dsv41-$marker-v1-gfx1151.hsaco"* ]]
    [[ $out != *"$other"* && $out != *'/env-leak'* ]]
  done
done
printf '%s\n' 'both rank env -i launchers preserve independent prefill markers and shared gate/up configuration'
