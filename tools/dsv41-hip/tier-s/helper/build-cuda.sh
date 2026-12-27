#!/usr/bin/env bash
# P14 only. CUDA 12 + cuBLAS, no ROCm or decode slab.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
out=${1:-"$here/build"}
mkdir -p "$out"
blas=(-lcublas)
if [[ -n ${CUBLAS_HOME:-} ]]; then
    # NVIDIA's Python wheels ship only versioned DSOs.
    blas=(-I"$CUBLAS_HOME/include" -L"$CUBLAS_HOME/lib" -Xlinker -rpath -Xlinker "$CUBLAS_HOME/lib" -l:libcublas.so.12)
fi
nvcc -std=c++20 -O3 -arch=sm_89 --fmad=false -Xcompiler=-pthread \
    -I"$here/../../../../zig/kernels/hip/dsv41" "$here/cuda/main.cu" "${blas[@]}" -o "$out/p14-cuda"
