#!/bin/bash
# build-gfx.sh OUTDIR: compile the tail WMMA and HC translation units as raw
# gfx1201 wave32 code objects. No runtime executable, GPU discovery or launch.
set -euo pipefail
if [[ $# != 1 || -z ${1:-} ]]; then
    printf 'usage: %s OUTDIR\n' "$0" >&2
    exit 2
fi
here=$(cd -- "$(dirname -- "$0")" && pwd)
kern=${KERN:-$here/../../../../zig/kernels/hip/dsv41}
out=$1
mkdir -p -- "$out"
flags=(--offload-arch=gfx1201 --offload-device-only --no-gpu-bundle-output
       -O3 -std=c++20 -fno-gpu-rdc -mno-wavefrontsize64 -ffp-contract=off
       -fno-fast-math -fdenormal-fp-math=ieee -D__HIP_PLATFORM_AMD__)
for unit in exl3 exl3_pf aux_attn aux_gate aux_hc; do
    src=$unit
    case $unit in exl3_pf|aux_attn) src=p14_$unit;; esac
    "${HIPCC:-hipcc}" "${flags[@]}" "$kern/$src.hip" -o "$out/$unit.hsaco"
done
