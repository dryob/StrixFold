#!/bin/bash
# helper/build.sh [OUTDIR]: builds the Tier S helper (helper.hip) and the kernels it loads (subset-*.hsaco, dense-*.hsaco, drx-*.hsaco: the drafter stages' experts) for
# gfx1151 and gfx1201 from this repository's kernel sources. Needs hipcc (run it inside the container the ranks run in).
# The result: OUTDIR/helper + OUTDIR/*.hsaco and, unless TF_BUILD_P14=0, OUTDIR/p14/*.hsaco.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
KERN=${KERN:-$here/../../../../zig/kernels/hip/dsv41}
[[ $KERN == /* ]] || KERN=$PWD/$KERN  # resolve relative to the caller before changing directory
build_p14=${TF_BUILD_P14:-1}
case $build_p14 in 0|1) ;; *) echo "TF_BUILD_P14 must be 0 or 1" >&2; exit 2;; esac
OUT=${1:-$here/build}
mkdir -p "$OUT/src"; cd "$OUT"
cp "$here/helper.hip" "$here/slab.h" "$here/p14_backend.hpp" "$here/p14_server.hpp" .
cp "$KERN/exl3.hip" "$KERN/dense.hip" "$KERN/abi.h" src/
hipcc --version
python3 - <<'PY'
from pathlib import Path
s=Path('src/exl3.hip').read_text()
def ix(x):
    assert s.count(x)==1, x
    return s.index(x)
# Only the two separate dot2 launches run in the helper. Leave the rank's
# persistent fused kernel and its additional arguments out of both cuts.
ranges=[(0,ix('__device__ __forceinline__ f32x8 wmma(')),
        (ix('__device__ __forceinline__ void lds_fence()'),ix('// glinear\'s blocks for EXL3_WIDE_MIN')),
        (ix('// glinear for a block of any layer'),ix('// The prompt path\'s input rotation')),
        (ix('// ==== routed experts (exl3_experts.zig)'),ix('// ---- exl3.experts.grouped_mma:')),
        (ix('// ---- exl3.experts.grouped_cp:'),ix('// ---- exl3.experts.grouped_cp_fused:')),
        (ix('}  // namespace\n\n#define TF_DS_EXL3_GROUPED_ARGS'),ix('#define TF_DS_EXL3_GROUPED(LO_, HI_)'))]
out='\n'.join(s[a:b] for a,b in ranges)
a=s.index('    extern "C" __global__ void __launch_bounds__(128) tf_ds_exl3_experts_grouped_cp_lo')
grouped='#define TF_DS_EXL3_GROUPED(LO_, HI_) '+chr(92)+'\n'+s[a:ix('    extern "C" __global__ void __launch_bounds__(128) tf_ds_exl3_experts_grouped_cp_fused_lo')].rstrip().removesuffix(chr(92)).rstrip()+'\n'
Path('subset.hip').write_text(out+grouped+'TF_DS_EXL3_GROUPED(2, 10)\n')
# The drafter stages' routed experts (layers 40-42, only with TF_P5_DRAFTER_PACK): the same cut instantiating only the
# engine's MTP set (2, 16) (routed K2 8, the shared expert's K2 12), in a module of its own so that subset.hip and the
# kernels of layers 0-39 stay byte for byte as before.
assert s.count('TF_DS_EXL3_GROUPED(2, 16)')==1
# (8, 12): the same kernels for exactly the pack's K2 set (routed 8, shared 12; TF_P5_DRX_K2=8_12): its K2 switch
# compiles 5 cases instead of 15 and its ring is sized for K2 12, so its register and LDS use may be lower.
Path('drx.hip').write_text(out+grouped+'TF_DS_EXL3_GROUPED(2, 16)\nTF_DS_EXL3_GROUPED(8, 12)\n')
PY
flags=(-O3 -std=c++20 -fno-gpu-rdc -mno-wavefrontsize64 -ffp-contract=off -fno-fast-math -fdenormal-fp-math=ieee -Isrc)
for arch in gfx1151 gfx1201; do
  for kind in subset dense drx; do
    source=$kind.hip; [[ $kind != dense ]] || source=src/dense.hip
    hipcc "${flags[@]}" -DEXL3_WIDE=0 --offload-arch="$arch" --offload-device-only --no-gpu-bundle-output "$source" -o "$kind-$arch.hsaco"
  done
done
if [[ $build_p14 == 1 ]]; then
  KERN="$KERN" bash "$here/../tail/build-gfx.sh" "$PWD/p14"
  hipcc "${flags[@]}" --offload-arch=gfx1201 --offload-device-only --no-gpu-bundle-output "$here/p14_math.hip" -o p14/p14_math.hsaco
fi
hipcc "${flags[@]}" -pthread --offload-arch=gfx1151 --offload-arch=gfx1201 helper.hip -o helper
sha256sum subset.hip drx.hip *.hsaco helper
