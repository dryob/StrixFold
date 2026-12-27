#!/usr/bin/env bash
# CPU only: analyze both production HIP rank entry points and run the adapter fixtures.
set -euo pipefail
# Optional local v1 objects enable the two legacy-symbol rejection tests.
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
"$z" build-exe -fno-emit-bin -O ReleaseSafe -lc --dep engine_api --dep tokenizer --dep template --dep native_engines --dep checkpoint_cli --dep build_options -Mroot="$src/server/main.zig" --dep lanes -Mengine_api="$src/core/engine_api.zig" -Mtemplate="$src/core/template/template.zig" --dep gpu --dep engine_api --dep lanes --dep dsv41 -Mnative_engines="$src/native/hip.zig" --dep native_engines -Mcheckpoint_cli="$src/cli/cli.zig" -Mbuild_options="$s/build_options.zig" "${family[@]}" "${shared[@]}"
printf 'HIP no-emit: rank 0 and rank 1 passed\n'

printf '{"commit":"fixture"}\n' > "$s/DEPLOY.json"
# Run the real environment builder, but start only an inert env dump.
for rank in 0 1; do
  for mode in defaults unset off nonexact sweep dense both; do
    env -i HOME="$HOME" PATH="$PATH" bash -ec '
      source tools/dsv41-hip/serve_lib.sh
      SERVE_CONF=tools/dsv41-hip/serve.conf
      source "$SERVE_CONF"
      RANK=$1 DEPLOY_DIR=$3 PROMPT_DISK_GIB=0
      if [ "$2" = defaults ]; then
        [[ $DECODE_SWEEP = 0 && ${DECODE_SWEEP_MODULE-unset} = "" ]]
        [[ $STRIX_DENSE_VERIFY = 0 && ${STRIX_DENSE_VERIFY_MODULE-unset} = "" ]]
      else
        DECODE_SWEEP_MODULE="/fixture/sweep v2.hsaco"
        STRIX_DENSE_VERIFY_MODULE="/fixture/dense v2.hsaco"
      fi
      case $2 in
        unset) unset DECODE_SWEEP STRIX_DENSE_VERIFY;;
        off) DECODE_SWEEP=0 STRIX_DENSE_VERIFY=0;;
        nonexact) DECODE_SWEEP=01 STRIX_DENSE_VERIFY=01;;
        sweep) DECODE_SWEEP=1;;
        dense) STRIX_DENSE_VERIFY=1;;
        both) DECODE_SWEEP=1 STRIX_DENSE_VERIFY=1;;
      esac
      serve_env
      exec env -i "${SERVE_ENV[@]}" /usr/bin/env -0
    ' bash "$rank" "$mode" "$s" > "$s/env-$rank-$mode"
  done
done
python3 - "$s" <<'PY'
from pathlib import Path
import sys

root = Path(sys.argv[1])
adapters = {
    "sweep": (b"TF_DS_DECODE_SWEEP", b"/fixture/sweep v2.hsaco"),
    "dense": (b"TF_DS_STRIX_DENSE_VERIFY", b"/fixture/dense v2.hsaco"),
}

def rank_env(rank, mode):
    return dict(x.split(b"=", 1) for x in (root / f"env-{rank}-{mode}").read_bytes().split(b"\0") if x)

for rank in (0, 1):
    baseline = rank_env(rank, "defaults")
    assert not any(k in baseline or k + b"_MODULE" in baseline for k, _ in adapters.values())
    for mode in ("unset", "off", "nonexact", "sweep", "dense", "both"):
        expected = baseline.copy()
        for label, (key, path) in adapters.items():
            if rank == 1 and mode in (label, "both"):
                expected.update({key: b"1", key + b"_MODULE": path})
        assert rank_env(rank, mode) == expected, (rank, mode)
PY
printf 'serve_env / env -i: 14 rank and flag cases passed\n'

for filter in 'decode sweep v2' 'dense verify v2' 'every launcher packs exactly'; do
  "$z" test -lc --test-filter "$filter" --dep gpu --dep lanes --dep core --dep verbs --dep dsv41_registry -Mroot="$f/hip_test.zig" "${shared[@]}"
done
