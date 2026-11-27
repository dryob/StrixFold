#!/usr/bin/env bash
# Host-only tbstream all_gather timing breakdown over socketpair rails (no USB4 device, no GPU).
set -euo pipefail
zig="${ZIG:-zig}"
root="$(cd "$(dirname "$0")/../.." && pwd)"
exec "$zig" run -OReleaseFast -lc "$root/zig/src/families/dsv41/tbstream_perf.zig"
