#!/bin/bash
# Host only: run the Tier S launcher with a tiny verified bundle. Stop at flock, before any lock or engine.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
home=$tmp/home
deploy=$home/tfp/deploy/current
tier=$home/tier-s
kit=$tier/kit/gfx1151/dsv41
bundle=$home/bundle
conf=$home/tfp/run/conf/my.conf
mkdir -p "$tmp/bin" "$deploy/tools" "$deploy/ds-kit/vision" "$home/tfp/run/conf" "$tier/bin" "$kit" \
  "$home/engram" "$home/vision" "$bundle/model"
ln -s "$here/.." "$deploy/tools/dsv41-hip"
printf '#!/bin/bash\nprintf "%%s\\n" "$@" > "$HOME/exec"\n' > "$tmp/bin/flock"
chmod +x "$tmp/bin/flock"
echo '{"commit":"fixture"}' > "$deploy/DEPLOY.json"
for f in rope-plain-cos rope-plain-sin rope-compressed-cos rope-compressed-sin; do
  truncate -s $((16384 * 128)) "$deploy/ds-kit/$f.f32"
done
touch "$deploy/ds-kit/engram.json" "$kit/manifest.json" "$bundle/dsv41_token_map.json"
touch "$bundle/model/"{config.json,tokenizer.json,chat_template.jinja}
echo "$home/engram" > "$tier/engram-dir"
echo bias > "$deploy/ds-kit/vision/gate_bias_vl.safetensors"
echo tower > "$home/vision/tower"
(cd "$home/vision" && sha256sum tower > SHA256SUMS)
cat > "$bundle/inputs_manifest.json" <<'EOF'
{"rank_caches":[
  {"rank":0,"build":{"report":{"file":"rank0of2-test.bin"}}},
  {"rank":1,"build":{"report":{"file":"rank1of2-test.bin"}}}
]}
EOF
sha() { sha256sum "$1" | cut -d' ' -f1; }
pin=$(sha "$bundle/inputs_manifest.json")
for rank in 0 1; do
  mkdir -p "$bundle/rank$rank/rank-cache"
  touch "$bundle/rank$rank/rank-cache/rank${rank}of2-test.bin"
  printf '{"status":"pass","rank":%s,"manifest_sha256":"%s"}\n' "$rank" "$pin" > "$bundle.verify-rank$rank-$(hostname).json"
done
cat "$here/../serve.conf" - > "$conf" <<EOF
BUNDLE='$bundle'
BUNDLE_SHA256=$pin
ENGRAM_DIR='$home/unused'
MODALITIES=text_image
VISION_DIR='$home/vision'
VISION_BIAS_SHA256=$(sha "$deploy/ds-kit/vision/gate_bias_vl.safetensors")
VISION_SUMS_SHA256=$(sha "$home/vision/SHA256SUMS")
PROMPT_CACHE_GIB=1
PROMPT_DISK_GIB=1
PROMPT_DISK_DIR='$home/disk'
EOF

launch() { env -i HOME="$home" PATH="$tmp/bin:/usr/bin:/bin" bash "$here/rank.sh" "$1" r9; }
refused() {
  local rank=$1 want=$2 out
  touch "$tier/skip"
  if out=$(launch "$rank" 2>&1); then
    echo "FAIL rank $rank accepted invalid inputs, expected: $want" >&2
    exit 1
  fi
  [[ $out == *"$want"* ]] || { echo "FAIL rank $rank expected '$want', got: $out" >&2; exit 1; }
  [[ ! -e $home/exec && ! -e $home/disk && ! -e $tier/prefix-r9 && -e $tier/skip ]] ||
    { echo "FAIL rank $rank reached flock or modified cache or probe state" >&2; exit 1; }
  echo "PASS rank $rank refused: $want"
}

# Each host has only its own binary, the r9 kit and the relocated Engram directory.
bins=(tensorfold-native tf-dsv41-lanes)
for rank in 0 1; do
  bin=$tier/bin/${bins[rank]}
  ln -s /bin/false "$bin"
  launch "$rank"
  grep -Fxq "$bin" "$home/exec"
  grep -Fxq "TENSORFOLD_HIP_KERNELS=$kit" "$home/exec"
  if [ "$rank" = 0 ]; then
    grep -Fxq "TF_DS_ENGRAM=$home/engram" "$home/exec"
  else
    grep -Fxq "$kit" "$home/exec"
    grep -Fxq "$home/engram" "$home/exec"
  fi
  echo "PASS rank $rank reached flock with Tier S inputs"
  rm "$home/exec" "$bin"
  rmdir "$home/disk" "$tier/prefix-r9"
done
ln -s /bin/false "$tier/bin/tensorfold-native"
echo changed > "$home/vision/tower"
refused 0 "does not match its SHA256SUMS"
refused 1 "rank 1: missing $tier/bin/tf-dsv41-lanes"
ln -s /bin/false "$tier/bin/tf-dsv41-lanes"
rm "$kit/manifest.json"
refused 1 "rank 1: missing $kit/manifest.json"
touch "$kit/manifest.json"
rmdir "$home/engram"
refused 1 "rank 1: missing $home/engram"
mkdir "$home/engram"
echo >> "$bundle/inputs_manifest.json"
refused 1 "rank 1: inputs_manifest.json is"
