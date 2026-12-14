#!/usr/bin/env bash
# CPU only: analyze both production HIP rank entry points and run the adapter fixtures.
set -euxo pipefail
cd "$(dirname "$0")/../.."
s=$(mktemp -d)
trap 'rm -rf "$s"' EXIT
z=${ZIG:-zig}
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
"$z" build-exe -fno-emit-bin -O ReleaseSafe -lc --dep engine_api --dep tokenizer --dep template --dep native_engines --dep checkpoint_cli --dep build_options -Mroot="$src/server/main.zig" --dep lanes -Mengine_api="$src/core/engine_api.zig" -Mtemplate="$src/core/template/template.zig" --dep gpu --dep engine_api --dep lanes --dep dsv41 -Mnative_engines="$src/native/hip.zig" --dep native_engines -Mcheckpoint_cli="$src/cli/cli.zig" -Mbuild_options="$s/build_options.zig" "${family[@]}" "${shared[@]}"
"$z" test -lc --test-filter 'shared gate/up v1' --dep gpu --dep lanes --dep core --dep verbs --dep dsv41_registry -Mroot="$f/hip_test.zig" "${shared[@]}"
"$z" test -lc --test-filter 'external placement' --dep gpu --dep lanes --dep core --dep verbs --dep dsv41_registry -Mroot="$f/hip_test.zig" "${shared[@]}"
bash tools/dsv41-hip/test_serve_strix_shared_gu.sh
