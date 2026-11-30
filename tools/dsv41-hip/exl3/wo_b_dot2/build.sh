#!/usr/bin/env bash
# Build only; neither this script nor hipcc is given a GPU or a model.
set -euo pipefail
if [[ $# != 1 ]]; then
    printf 'Usage: %s OUTPUT_DIR\n' "$0" >&2
    exit 2
fi
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
repo=$(cd -- "$here/../../../.." && pwd)
abi="$repo/zig/kernels/hip/dsv41"
rocm=${ROCM_PATH:-/opt/rocm}
hipcc=${HIPCC:-$rocm/bin/hipcc}
unset HIPCC_COMPILE_FLAGS_APPEND HIPCC_LINK_FLAGS_APPEND
umask 077
mkdir -p -- "$1"
out=$(cd -- "$1" && pwd)
# Stage a single complete build so a failed rebuild cannot mix new and stale binaries.
stage=$(mktemp -d "$out/.build.XXXXXX")
trap 'rm -r -- "$stage"' EXIT
python3 -B "$here/kernel.py" "$stage/subset.hip"
"$hipcc" --version
for arch in gfx1151 gfx1201; do
    "$hipcc" --rocm-path="$rocm" --offload-arch="$arch" --offload-device-only --no-gpu-bundle-output \
        -O3 -std=c++20 -fno-gpu-rdc -mno-wavefrontsize64 -ffp-contract=off -fno-fast-math -fdenormal-fp-math=ieee \
        -D__HIP_PLATFORM_AMD__ -I"$abi" "$stage/subset.hip" -o "$stage/$arch.hsaco"
    test -s "$stage/$arch.hsaco"
done
"$hipcc" --rocm-path="$rocm" --offload-arch=gfx1151 -O2 -std=c++20 -Wall -Wextra -Werror \
    -D__HIP_PLATFORM_AMD__ -I"$abi" "$here/main.cpp" -o "$stage/wo-b-dot2"
# Publish all outputs only after both code objects and the host executable were built.
for file in subset.hip gfx1151.hsaco gfx1201.hsaco wo-b-dot2; do
    mv -f -- "$stage/$file" "$out/$file"
done
