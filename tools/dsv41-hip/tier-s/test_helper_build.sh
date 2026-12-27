#!/usr/bin/env bash
# Run the real source cut and build scripts with a host-only stand-in for hipcc.
set -euo pipefail
src=$(cd -- "$(dirname -- "$0")" && pwd)
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
cd "$tmp"
unset KERN HIPCC TF_BUILD_P14
export PATH="$tmp:$PATH"
cat > hipcc <<'EOF'
#!/bin/bash
set -eu
[[ $1 != --version ]] || exit 0
[[ ${@: -2:1} == -o && -f ${@: -3:1} ]]
printf '%s\n' "${@: -3:1}" > "${@: -1}"
EOF
chmod +x hipcc

build() {
  bash "$src/helper/build.sh" "$1" > "$1.log"
  [[ -s $1/helper ]]
  for object in "$1"/{subset,dense,drx}-{gfx1151,gfx1201}.hsaco; do
    [[ -s $object ]]
  done
}

build default
for object in default/p14/{exl3,exl3_pf,aux_attn,aux_gate,aux_hc,p14_math}.hsaco; do
  [[ -s $object ]]
done

# Both the helper and the tail must use the same caller-relative kernel tree.
cp -r "$src/../../../zig/kernels/hip/dsv41" 'kernel tree'
echo '// fixture' >> 'kernel tree/dense.hip'
KERN='kernel tree' TF_BUILD_P14=1 build custom
cmp 'kernel tree/dense.hip' custom/src/dense.hip
for unit in exl3 exl3_pf aux_attn aux_gate aux_hc; do
  name=$unit
  case $unit in exl3_pf|aux_attn) name=p14_$unit;; esac
  grep -Fxq "$tmp/kernel tree/$name.hip" "custom/p14/$unit.hsaco"
done
[[ -s custom/p14/p14_math.hsaco ]]

TF_BUILD_P14=0 build decode
[[ ! -e decode/p14 ]]
if TF_BUILD_P14=bad bash "$src/helper/build.sh" invalid >invalid.log 2>&1; then exit 1; fi
[[ ! -e invalid ]]
echo 'PASS Tier S helper build options'
