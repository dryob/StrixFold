# Rank 0 layer 10 EXL3 `wo_b` dot2 replay

This standalone replay covers the ordinary two-rank EXL3 `attn.wo_b` projection on rank 0 (zero-based layer 10). It starts
at `round.zig`'s already rotated `rd.xb` (`a_x`), and ends at the FP32 rank-local output before gather. It does not run
rotation, a gather, or the served engine. It uses `K=4096`, `N=5120`, wave32, four waves per block and eight K splits,
matching the shape-derived order in `exl3_linear.zig`. It covers the distinct one-row and 2–6-row dot2 paths.

`kernel.py` extracts the required functions from the hash-pinned `exl3.hip` at
`0337c21f2a014e24d2bb8299e5080442a4b5602a`. The generated translation unit omits the wide dispatcher and all WMMA
implementations; `EXL3_WIDE=0` alone would not do this. The only architecture-specific source change is a `gfx1201` LDS
completion wait (`s_wait_dscnt 0`); on `gfx1151` the production `s_waitcnt lgkmcnt(0)` remains. The dot products and
reduction order are unchanged. The build does not emit or install an engine kit.

## Offline checks

From the repository root (Python 3 and a C++20 compiler; no ROCm needed for the first command):

```bash
h=tools/dsv41-hip/exl3/wo_b_dot2
python3 -B "$h/run.py" --self-test
bash "$h/build.sh" "$BUILD_DIR"
```

The self-test also runs the host runner against a CPU-only HIP stand-in to check that late transport unavailability
does not discard completed comparisons. It does not measure GPU latency.

`build.sh` needs an existing ROCm toolchain (`ROCM_PATH`, default `/opt/rocm`; `HIPCC` can override the compiler).
Use a private, empty output directory. Both code objects, the linked `wo-b-dot2` host executable, and the generated
source are placed there, outside the engine build. A compile-only check can use an existing local Podman image and pipe
in just the sources. From the repository root on the build host, set `ROCM_IMAGE` to that image's local ID:

```bash
set -o pipefail
h=tools/dsv41-hip/exl3/wo_b_dot2
tar -cf - "$h"/{build.sh,kernel.py,main.cpp,inputs.hpp,metrics.hpp} zig/kernels/hip/dsv41/{exl3.hip,abi.h} |
  podman run --rm -i --pull=never --network=none --memory=768m --entrypoint /bin/bash "$ROCM_IMAGE" -ceu '
    umask 077
    work=$(mktemp -d)
    cd "$work"
    tar -xf -
    test ! -e /dev/kfd
    test ! -e /dev/dri
    timeout 240s bash tools/dsv41-hip/exl3/wo_b_dot2/build.sh out
    file out/wo-b-dot2
    wc -c out/gfx1151.hsaco out/gfx1201.hsaco
    llvm=/opt/rocm/lib/llvm/bin
    for arch in gfx1151 gfx1201; do
      "$llvm/llvm-readelf" -h "out/$arch.hsaco" | awk "/Flags:/"
      "$llvm/llvm-objdump" -d --mcpu="$arch" "out/$arch.hsaco" > "out/$arch.isa"
      grep -Eq "v_dot2(acc)?_f32_f16" "out/$arch.isa"
      if grep -qi wmma "out/$arch.isa"; then exit 1; fi
    done
    grep -q "s_waitcnt.*lgkmcnt(0)" out/gfx1151.isa
    grep -Eq "s_wait_dscnt[[:space:]]+(0x)?0[[:space:]]" out/gfx1201.isa
  '
```

## S1 replay (after the R9700 enumerates and GPU use is approved)

Use the pinned deployment's existing read-only, ordinary TP2 `rank0of2-<key>.bin` as `RANK0_CACHE`, not a dense
`wo_b` or a 2D column slice. The index hash checks cache identity against the filename, not weight integrity; verify
that this cache belongs to the pinned deployment before running. Only the rank-0 layer-10 trellis and `svh` bytes are
read from the payload. The harness applies the same strip repack as `weights.zig` and uploads identical weight bytes to
both GPUs. `suh` is checked in the index but not applied again: `rd.xb` already carries the input rotation.

Set `XH_FIXTURE` to a private S1-local file containing six distinct, finite, nonzero `[4096]` rows, in fixed order, from
rank 0 layer 10's `rd.xb` **after** `wo_a` and **before** `wo_b`. The format is contiguous little-endian FP16,
49,152 bytes, no header or padding. Do not use `rd.u` (BF16) or the pre-rotation activations. Capture is separate from
this replay; use the same approved S1-only fixture for every rerun. Do not attach or export either file. The runner
streams weights and activations through a local pipe, holds FP32 results in memory, and prints only summary statistics.

Use a dedicated build output directory and a compatible HIP runtime. Set `HIP_8060S` and `HIP_R9700` to the actual
ordinals in this runtime's visibility namespace. The runner checks their architectures (`gfx1151` and `gfx1201`) and
wave size; do not use `HSA_OVERRIDE_GFX_VERSION`. Run from an approved quiet window on S1, under the site's GPU lock.
If the lock is busy, defer; do not stop or reconfigure the service. Disable core dumps for the fixture run.

```bash
h=tools/dsv41-hip/exl3/wo_b_dot2
ulimit -c 0
args=(--run-gpu --build-dir "$BUILD_DIR" --rank-cache "$RANK0_CACHE" --xh "$XH_FIXTURE"
      --local-device "$HIP_8060S" --remote-device "$HIP_R9700")
flock -n /var/tmp/halo-gpu.lock python3 -B "$h/run.py" "${args[@]}" --correctness-only
# In an approved GPU window, rerun the correctness gate before measuring:
flock -n /var/tmp/halo-gpu.lock python3 -B "$h/run.py" "${args[@]}" --warmups 30 --samples 200
```

The gate first reads back results independently from both GPUs, even if both offload transports are unavailable.
It then checks the complete round trip on each available transport. For each path it compares solo and 2–6-row prefix
results against the 8060S and each batched row against its corresponding solo row. It requires finite FP32 outputs and
equal bits (zero absolute/relative tolerance, including signed zero). The production dot2 loops use the same FP16 decode,
dot2 accumulation, and wave/split summation order across row counts; the two targets use that same arithmetic, and
moving buffers does not round values. A hardware difference is reported rather than hidden by relaxing the gate.
Each check reports bit mismatches, nonfinite pairs, maximum absolute and symmetric relative error
(`abs(a-b)/max(abs(a),abs(b))`, zero at two zeros), and RMSE; error magnitudes exclude nonfinite pairs. This is a
cross-device/row-invariance gate, not an independent FP64 reference or an end-to-end model check.

Timing is suppressed on any numerical mismatch, even if a later copy marks that transport unavailable, or if neither
return transport works. The single-request wall-clock interval starts with the requested input rows ready on the
8060S and ends once its FP32 output buffer is safe to pass to gather. It includes submission, synchronization,
`wo_b`, and both transfer directions for offload. It excludes fixture I/O, weight uploads, allocation, warmup,
verification and gather itself. Both weight copies stay resident.
Each row count reports nearest-rank p50/p95 for 8060S-local, HIP P2P (requires peer access both ways), and explicit
pinned-host staging, separately. Unsupported transports are reported as unavailable, not estimated or substituted.
The HIP P2P label identifies the API and peer-access checks; it does not identify which physical link the driver uses.
