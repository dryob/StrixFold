#!/usr/bin/env bash
# Type-check both HIP transport open paths without ROCm, linking or device access.
set -euo pipefail
zig="${ZIG:-zig}"
root="$(cd "$(dirname "$0")/../.." && pwd)"
scratch="$(mktemp -d "${TMPDIR:-${HOME}/.cache}/tbstream-hip-sema.XXXXXX")"
trap 'rm -rf "$scratch"' EXIT
set -x
"$zig" translate-c "$root/zig/kernels/hip/dsv41/abi.h" -lc > "$scratch/dsv41_abi.zig"
"$zig" test -fno-emit-bin -lc --cache-dir "$scratch/cache" --global-cache-dir "$scratch/global" \
  --dep gpu --dep verbs "-Mroot=$root/zig/src/families/dsv41/tbstream_hip_sema_test.zig" \
  --dep dsv41_abi "-Mgpu=$root/zig/src/gpu/hip_facade.zig" \
  "-Mdsv41_abi=$scratch/dsv41_abi.zig" "-Mverbs=$root/zig/src/fabric/verbs.zig"
set +x
printf 'HIP transport sema: PASS (no ROCm or device access)\n'
