#!/usr/bin/env bash
# CPU only: analyze both production HIP rank entry points and run the dispatch fixture.
set -euo pipefail
export TEST_STRIX_DECODE_ATTN_HSACO
TEST_STRIX_DECODE_ATTN_HSACO=$(realpath -e "${1:?usage: $0 /path/to/built/dsv41-strix-decode-attn-v1-gfx1151.hsaco}")
cd "$(dirname "$0")/../.."
s=$(mktemp -d)
trap 'rm -rf "$s"' EXIT
z=${ZIG:-$HOME/opt/zig-0.17.0/zig}
export ZIG_LOCAL_CACHE_DIR=$s/local ZIG_GLOBAL_CACHE_DIR=$s/global
f=zig/src/families/dsv41
src=zig/src
"$z" version
"$z" translate-c -lc zig/kernels/hip/dsv41/abi.h > "$s/abi.zig"
version=$(python3 -c 'import pathlib,re;print(re.search(r"\.version = \"([^\"]+)\"",pathlib.Path("build.zig.zon").read_text())[1])')
printf 'pub const version = "%s";\n' "$version" > "$s/build_options.zig"
gpu=(--dep dsv41_abi -Mgpu="$src/gpu/hip_facade.zig" -Mdsv41_abi="$s/abi.zig")
family=(--dep gpu --dep lanes --dep core --dep verbs --dep dsv41_registry -Mdsv41="$f/dsv41.zig")
shared=(-Mlanes="$src/core/lanes/lanes.zig" --dep tokenizer -Mcore="$src/core/root.zig" -Mtokenizer="$src/core/tokenizer/tokenizer.zig" -Mverbs="$src/fabric/verbs.zig" -Mdsv41_registry=zig/kernels/hip/dsv41/registry.json "${gpu[@]}")
"$z" build-exe -fno-emit-bin -O ReleaseSafe -lc --dep gpu --dep dsv41 --dep lanes --dep log_time -Mroot="$f/lanes_main.zig" -Mlog_time="$src/server/log_time.zig" "${family[@]}" "${shared[@]}"
printf 'rank 1 HIP no-emit: passed\n'
"$z" build-exe -fno-emit-bin -O ReleaseSafe -lc --dep engine_api --dep tokenizer --dep template --dep native_engines --dep checkpoint_cli --dep build_options -Mroot="$src/server/main.zig" --dep lanes -Mengine_api="$src/core/engine_api.zig" -Mtemplate="$src/core/template/template.zig" --dep gpu --dep engine_api --dep lanes --dep dsv41 -Mnative_engines="$src/native/hip.zig" --dep native_engines -Mcheckpoint_cli="$src/cli/cli.zig" -Mbuild_options="$s/build_options.zig" "${family[@]}" "${shared[@]}"
printf 'rank 0 HIP no-emit: passed\n'
export STRIX_FIXTURE_DEPLOY="$s" TEST_SERVE_LIB="$PWD/tools/dsv41-hip/serve_lib.sh"
printf '{"commit":"fixture"}\n' > "$s/DEPLOY.json"
# The real serve_env feeds env -i; run only an inert env binary, never a rank.
for rank in 0 1; do
  for setting in unset 01 1; do
    bash -c '
      source "$TEST_SERVE_LIB"
      source "$SERVE_CONF"
      RANK=$1 DEPLOY_DIR=$STRIX_FIXTURE_DEPLOY PROMPT_DISK_GIB=0
      unset STRIX_DECODE_ATTN
      [ "$2" = unset ] || STRIX_DECODE_ATTN=$2
      STRIX_DECODE_ATTN_MODULE="/fixture/code object.hsaco"
      serve_env
      exec env -i "${SERVE_ENV[@]}" /usr/bin/env -0
    ' bash "$rank" "$setting" > "$s/env-$rank-$setting"
  done
  cmp "$s/env-$rank-unset" "$s/env-$rank-01"
  python3 - "$s/env-$rank-unset" "$s/env-$rank-1" <<'PY'
from pathlib import Path
import sys
off, on = (dict(x.split(b"=", 1) for x in Path(p).read_bytes().split(b"\0") if x) for p in sys.argv[1:])
assert on.pop(b"TF_DS_STRIX_DECODE_ATTN") == b"1"
assert on.pop(b"TF_DS_STRIX_DECODE_ATTN_MODULE") == b"/fixture/code object.hsaco"
assert off == on
PY
done
printf 'serve_env / env -i: both ranks, exact flag and isolated delta passed\n'
"$z" test -lc --test-filter 'strix decode attention v1' --dep gpu --dep lanes --dep core --dep verbs --dep dsv41_registry -Mroot="$f/hip_test.zig" "${shared[@]}"
"$z" test -lc --test-filter 'every launcher packs exactly' --dep gpu --dep lanes --dep core --dep verbs --dep dsv41_registry -Mroot="$f/hip_test.zig" "${shared[@]}"
