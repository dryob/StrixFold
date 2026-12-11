#!/bin/bash
# test_serve_kernel_batch1.sh: serve_lib.sh's keys for the kernel batch from orenaksakal/StrixFold (HEAD_ARGMAX,
# HEAD_ARGMAX_SAMPLED, ATTN_SIDE, L2_PREFETCH_MODE, L2_PREFETCH_BLOCKS): each empty by default and then exports nothing
# and adds nothing to rank 1's argv (a conf without them resolves to exactly what it did before); each value reaches the
# ranks it should; bad values are refused. Host only, as test_serve_round_sha.sh. Exit 0 when every case passes.
set -u
here=$(cd "$(dirname "$0")" && pwd)
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
mkdir -p "$tmp/deploy/ds-kit"
echo '{"commit": "70cfb8c"}' >"$tmp/deploy/DEPLOY.json"
for f in rope-plain-cos rope-plain-sin rope-compressed-cos rope-compressed-sin; do
  truncate -s $((16384 * 128)) "$tmp/deploy/ds-kit/$f.f32"
done
pass=0 fail=0

# resolve RANK KEY=VALUE... (appended to serve.conf): SERVE_ENV and (rank 1) SERVE_CMD one word a line, or the die
resolve() {
  local rank=$1; shift
  { cat "$here/serve.conf"; printf "DEPLOY_DIR='%s'\n" "$tmp/deploy"; printf '%s\n' "$@"; } >"$tmp/serve.conf"
  (
    export TF_SERVE_CONF=$tmp/serve.conf
    # shellcheck source=serve_lib.sh
    source "$here/serve_lib.sh"
    serve_load "$rank"
    serve_env
    if [ "$rank" = 1 ]; then serve_lanes_cmd; fi
    printf 'ENV %s\n' "${SERVE_ENV[@]}"
    [ "$rank" = 1 ] && printf 'CMD %s\n' "${SERVE_CMD[@]}"
    exit 0
  ) 2>&1
}

# check NAME WANT_STATUS PATTERN_PRESENT PATTERN_ABSENT RANK KEY=VALUE...
check() {
  local name=$1 want=$2 has=$3 hasnt=$4 rank=$5; shift 5
  local out st ok=1
  out=$(resolve "$rank" "$@"); st=$?
  if [ "$want" = 0 ] && [ "$st" != 0 ]; then ok=0; fi
  if [ "$want" != 0 ] && [ "$st" = 0 ]; then ok=0; fi
  if [ -n "$has" ] && ! grep -qxE -- "$has" <<<"$out"; then ok=0; fi
  if [ -n "$hasnt" ] && grep -qxE -- "$hasnt" <<<"$out"; then ok=0; fi
  if [ "$ok" = 1 ]; then
    pass=$((pass + 1)); echo "PASS $name"
  else
    fail=$((fail + 1)); echo "FAIL $name (status $st)"; sed 's/^/    /' <<<"$out" | tail -n 20
  fi
}

# same NAME RANK KEY=VALUE...: the resolution equals the one without any of these keys, word for word (but
# TF_DS_CONF, the conf file's own hash, which any appended line changes)
same() {
  local name=$1 rank=$2; shift 2
  local a b
  a=$(resolve "$rank" | grep -v '^ENV TF_DS_CONF='); b=$(resolve "$rank" "$@" | grep -v '^ENV TF_DS_CONF=')
  if [ "$a" = "$b" ]; then pass=$((pass + 1)); echo "PASS $name"; else fail=$((fail + 1)); echo "FAIL $name"; diff <(echo "$a") <(echo "$b") | head -n 10; fi
}

new='TF_DS_HEAD_ARGMAX.*|TF_DS_ATTN_SIDE.*|TF_DS_L2_PREFETCH_MODE.*|TF_DS_L2_PREFETCH_BLOCKS.*'
for r in 0 1; do
  check "rank $r: off by default, nothing exported" 0 "ENV TF_DS_AUX=hip" "ENV ($new)" "$r"
  same "rank $r: empty keys resolve as no keys" "$r" HEAD_ARGMAX= HEAD_ARGMAX_SAMPLED= ATTN_SIDE= L2_PREFETCH_MODE= L2_PREFETCH_BLOCKS=
  same "rank $r: 0 resolves as no keys" "$r" HEAD_ARGMAX=0 HEAD_ARGMAX_SAMPLED=0 ATTN_SIDE=0
  check "rank $r: HEAD_ARGMAX=1 reaches it" 0 "ENV TF_DS_HEAD_ARGMAX=1" "" "$r" HEAD_ARGMAX=1
  check "rank $r: HEAD_ARGMAX=check reaches it" 0 "ENV TF_DS_HEAD_ARGMAX=check" "" "$r" HEAD_ARGMAX=check
  check "rank $r: HEAD_ARGMAX_SAMPLED=1 with HEAD_ARGMAX=1" 0 "ENV TF_DS_HEAD_ARGMAX_SAMPLED=1" "" "$r" HEAD_ARGMAX=1 HEAD_ARGMAX_SAMPLED=1
  check "rank $r: L2_PREFETCH_MODE=line reaches it" 0 "ENV TF_DS_L2_PREFETCH_MODE=line" "" "$r" L2_PREFETCH=1 L2_PREFETCH_MODE=line
  check "rank $r: L2_PREFETCH_BLOCKS=8 reaches it" 0 "ENV TF_DS_L2_PREFETCH_BLOCKS=8" "" "$r" L2_PREFETCH=1 L2_PREFETCH_MODE=line L2_PREFETCH_BLOCKS=8
done
check "HEAD_ARGMAX=on refused" 1 "" "" 0 HEAD_ARGMAX=on
check "HEAD_ARGMAX_SAMPLED=1 alone refused" 1 "" "" 0 HEAD_ARGMAX_SAMPLED=1
check "HEAD_ARGMAX_SAMPLED=2 refused" 1 "" "" 0 HEAD_ARGMAX=1 HEAD_ARGMAX_SAMPLED=2
check "ATTN_SIDE=1: rank 0 env" 0 "ENV TF_DS_ATTN_SIDE=1" "" 0 ATTN_SIDE=1
check "ATTN_SIDE=1: segment scheduling" 0 "ENV DEBUG_HIP_GRAPH_SEGMENT_SCHEDULING=1" "" 0 ATTN_SIDE=1
check "ATTN_SIDE=1: rank 1 argv" 0 "CMD --attn-side" "ENV TF_DS_ATTN_SIDE.*" 1 ATTN_SIDE=1
check "ATTN_SIDE unset: no --attn-side on rank 1" 0 "CMD --prefetch" "CMD --attn-side" 1
check "ATTN_SIDE=2 refused" 1 "" "" 0 ATTN_SIDE=2
check "L2_PREFETCH_MODE=dlc refused (not ported)" 1 "" "" 0 L2_PREFETCH=1 L2_PREFETCH_MODE=dlc
check "L2_PREFETCH_BLOCKS=65 refused" 1 "" "" 0 L2_PREFETCH=1 L2_PREFETCH_MODE=line L2_PREFETCH_BLOCKS=65
check "L2_PREFETCH_BLOCKS without a mode refused" 1 "" "" 0 L2_PREFETCH=1 L2_PREFETCH_BLOCKS=8
echo "$pass passed, $fail failed"
[ "$fail" = 0 ]
