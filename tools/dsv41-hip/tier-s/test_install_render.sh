#!/usr/bin/env bash
# Exercise render only, with a temporary policy, identity and empty helper inputs.
set -euo pipefail
src=$(cd -- "$(dirname -- "$0")" && pwd)
T=$(mktemp -d)
trap 'rm -rf -- "$T"' EXIT
mkdir "$T/units" "$T/build" "$T/weights"
mkdir -m 700 "$T/ipc"
touch "$T/pack"
sed -e '/^\[\[ \$EUID == 0 \]\]/d' -e 's|power=/etc/tier-s/power|power=$T/power|' \
  "$src/install.sh" > "$T/install.sh"
grep -Fq 'power=$T/power' "$T/install.sh"
cat > "$T/tier-s.env" <<'EOF'
TIER_S_USER=operator
TIER_S_DIR=$T/build
TIER_S_IMAGE=fixture
TIER_S_WEIGHTS_DIR=$T/weights
getent() { echo "operator:x:$EUID:1000::$T/home:/bin/bash"; }
id() { echo "${test_uid:-$EUID}"; }
EOF
render() {
  env -i PATH=/usr/bin:/bin T="$T" TIER_S_ENV="$T/tier-s.env" \
    TF_P5_PREFILL_PACK=ignored TF_P5_PREFILL_SOCKET=ignored TF_P5_PREFILL_PCI=ignored "$@" \
    bash "$T/install.sh" render "$T/units" > "$T/log"
}
reject() {
  if render "$@" 2>"$T/error"; then
    echo "unexpected success: $*" >&2
    exit 1
  else
    [[ $? == 2 ]]
  fi
  [[ ! -e $unit && ! -e $T/units/tier-s-boot.service ]]
}

unit=$T/units/tier-s-helper.service
pack=TIER_S_P14_PACK=$T/pack
ipc=TIER_S_P14_SOCKET_DIR=$T/ipc
pci=000a:bc:1f.0
reject "$pack"
reject "$ipc"
reject TIER_S_P14_PCI="$pci"
for bad in bc:1f.0 000A:bc:1f.0 000a:bc:20.0 000a:bc:1f.1 "$pci/.." "$pci OTHER=1"; do
  reject "$pack" "$ipc" TIER_S_P14_PCI="$bad"
done
reject "$ipc" TIER_S_P14_PACK="$T/missing"
reject "$ipc" TIER_S_P14_PACK="$T/weights"
touch "$T/pack:rw" "$T/pack%u"
reject "$ipc" TIER_S_P14_PACK="$T/pack:rw"
reject "$ipc" TIER_S_P14_PACK="$T/pack%u"
reject "$pack" TIER_S_P14_SOCKET_DIR="$T/missing"
reject "$pack" "$ipc" test_uid=$((EUID + 1))
chmod 755 "$T/ipc"
reject "$pack" "$ipc"
chmod 700 "$T/ipc"
touch "$T/ipc/tail.sock"
reject "$pack" "$ipc"
[[ -f $T/ipc/tail.sock ]]
rm "$T/ipc/tail.sock"

render
cp -r "$T/units" "$T/default"
if grep -E 'PREFILL|/p14|/etc/tier-s/power|--env-host|/sys/|ignored' "$unit"; then exit 1; fi
grep -Fxq 'DevicePolicy=closed' "$unit"
grep -Fxq 'Restart=no' "$unit"
grep -Fq -- "-v $T/build/run:/w:ro -v $T/weights:/weights:ro" "$unit"
for value in peak disabled automatic; do
  echo "$value" > "$T/power"
  render TIER_S_P14_PACK= TIER_S_P14_SOCKET_DIR=
  diff -r "$T/default" "$T/units"
done

# Each opt-in must add only these arguments to the existing helper.
power="-v $T/power:/etc/tier-s/power:ro"
mounts="-v $T/pack:/p14.bin:ro -v $T/ipc:/p14:rw"
settings="TF_P5_PREFILL_PACK=/p14.bin TF_P5_PREFILL_SOCKET=/p14/tail.sock TF_P5_PREFILL_SINGLE_STREAM=0"
expected() {
  sed -e "s| --shm-size| $1 --shm-size|" -e "s| /w/helper serve|${2:+ $2} /w/helper serve|" \
    "$T/default/tier-s-helper.service" | diff - "$unit"
  for other in boot rank0 guard; do
    cmp "$T/default/tier-s-$other.service" "$T/units/tier-s-$other.service"
  done
}
echo auto > "$T/power"
render
expected "$power"
render "$pack" "$ipc"
expected "$power $mounts" "$settings"
render "$pack" "$ipc" TIER_S_P14_PCI="$pci"
expected "$power $mounts" "$settings TF_P5_PREFILL_PCI=$pci"
rm "$T/power"
render "$pack" "$ipc"
expected "$mounts" "$settings"
echo 'PASS Tier S helper unit render'
