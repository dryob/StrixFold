#!/usr/bin/env bash
# tier-s/rank.sh RANK MODE: the permanent DS41 pair (Tier S): one rank in a fresh container of the strixfold image, the safety
# build (w61-safety 0687c24) from this directory. Copy of probe/rank.sh (the soak and the A/B windows ran it) with here=${TIER_S_DIR:-$HOME/tier-s}.
# Units pass R9_L2 (default 1) on both ranks, R9_PROD=1 (production host and port) and R9_DEADLINE_US=5000 on rank 0.
set -euo pipefail
umask 077
RANK=$1
MODE=${2:-plain}
here=${TIER_S_DIR:-$HOME/tier-s}
cd "$HOME/tfp/deploy/current/tools/dsv41-hip"
export TF_SERVE_CONF=$HOME/tfp/run/conf/my.conf
source ./serve_lib.sh
serve_load "$RANK"
# this host's Engram tables elsewhere (a faster disk the container mounts): the directory's path in $here/engram-dir. Keep the
# directory's NAME (the sf-disk identity has it): a symlink of the same name does.
[ -s "$here/engram-dir" ] && ENGRAM_DIR=$(head -n 1 "$here/engram-dir")
# R9_L2 (0 | 1, the SAME on both ranks): this start's L2_PREFETCH instead of the conf's (production's conf has 0).
# serve_env / serve_cmd below turn it into TF_DS_L2_PREFETCH + DEBUG_HIP_GRAPH_SEGMENT_SCHEDULING=1 (rank 0) and
# --prefetch (rank 1), exactly as the conf's own value would.
case "${R9_L2:-}" in 0|1) L2_PREFETCH=$R9_L2;; "") ;; *) die "R9_L2 must be 0 or 1";; esac
pd=$here/prefix-$MODE${R9_L2:+-l2$R9_L2}
# this host's prompt-cache directory elsewhere (a roomier filesystem the container mounts): its parent's path in $here/prefix-root
[ -s "$here/prefix-root" ] && pd=$(head -n 1 "$here/prefix-root")/prefix-$MODE${R9_L2:+-l2$R9_L2}
# The first line overrides serve.conf. Use the same mode on both ranks; the engine handshake checks it.
if [ -e "$here/head-argmax" ]; then
  HEAD_ARGMAX=$(head -n 1 "$here/head-argmax")
  serve_head_argmax_check
fi
# Check inputs from the rank's working directory before serve_env can create the disk cache.
cd "$here"
BIN=$here/bin
extra=(TF_DS_PROMPT_DISK_DIR="$pd")
case $MODE in
  r9|newkit|twice|twice2)
    KIT=$here/kit/gfx1151/dsv41
    # serve_env sets this on rank 0. Rank 1 also gets --hip-kit from serve_cmd.
    [ "$RANK" = 0 ] || extra+=(TENSORFOLD_HIP_KERNELS="$KIT");;
esac
serve_cmd
serve_check "${SERVE_CMD[0]}"
serve_env
# R9_PROBE=1 (a measurement, both ranks alike): while $here/skip exists a decode round leaves the shared expert out
# (round.zig skipMode), so the replies are not the model's. Off unless asked: a file must not change a serving pair.
[ "${R9_PROBE:-0}" = 1 ] && extra+=(TF_DS_R9700_PROBE="$here/skip")
[ "$MODE" = fuse ] && extra+=(TF_DS_SHARED_FUSE=1)
if [ "$MODE" = r9 ]; then
  extra+=(TF_DS_R9700=shared TF_DS_R9700_SLAB=/dev/shm/tf-r9700-slab-w61 TF_DS_R9700_DEADLINE_US="${R9_DEADLINE_US:-300}")
fi
# twice: every decode round's forward runs twice (TF_DS_ROUND_TWICE, both ranks): the replies must be the plain ones
[ "$MODE" = twice ] && extra+=(TF_DS_ROUND_TWICE=1)
# twice2: every round runs once with every shared expert left out (results dropped), then again as it should
[ "$MODE" = twice2 ] && extra+=(TF_DS_ROUND_TWICE=2)
if [ "$RANK" = 0 ]; then
  for ((i=0;i<${#SERVE_CMD[@]}-1;i++)); do
    # (R9_PROD=1: the production host and port stay, the pair serves the real callers: the soak)
    if [[ -z ${R9_PROD:-} && ${SERVE_CMD[i]} == --host ]]; then SERVE_CMD[i+1]=127.0.0.1; fi
    if [[ -z ${R9_PROD:-} && ${SERVE_CMD[i]} == --port ]]; then SERVE_CMD[i+1]=18870; fi
  done
  extra+=(ROCR_VISIBLE_DEVICES=0)
fi
mkdir -p "$pd"; rm -f "$here/skip" "$here/skip.t" "$here/skip.e"
ulimit -c 0
[ -n "${R9_SLAB:-}" ] && extra+=(TF_DS_R9700_SLAB="$R9_SLAB")
# the safety branch's settings, when the caller passes them (rank 0)
for v in TF_DS_R9700_ROWS TF_DS_R9700_REARM_S TF_DS_R9700_REARM_MAX TF_DS_R9700_STALE_MS TF_DS_R9700_GRACE_S TF_DS_R9700_GRACE_US TF_DS_R9700_WARMUP_US; do [ -n "${!v:-}" ] && extra+=("$v=${!v}"); done
if [ "$RANK" = 0 ]; then
    for v in TF_DS_R9700_YIELD_DIR TF_DS_R9700_REARM_WINDOW_S; do
        [ -n "${!v:-}" ] && extra+=("$v=${!v}")
    done
fi
if [[ $RANK == 0 && ${TF_DS_R9700_FAST_DRAFT_REARM:-} == 1 ]]; then extra+=(TF_DS_R9700_FAST_DRAFT_REARM=1); fi
# the graph cache's bound (TF_DS_GRAPHS_MAX, each rank its own): the number in $here/graphs-max when that file exists
# (builds without the setting ignore it; no file = unbounded, as before)
if [ -s "$here/graphs-max" ]; then gm=$(tr -cd 0-9 < "$here/graphs-max" | head -c 9); [ -n "$gm" ] && extra+=(TF_DS_GRAPHS_MAX="$gm"); fi
# the embed link (TF_DS_EMBED_LINK=1, EVERY rank alike: the file must exist on both hosts or on neither; the handshake
# refuses a pair that differs): only rank 0 keeps the token embedding table, the other rank gets the rows over the link
[ -e "$here/embed-link" ] && extra+=(TF_DS_EMBED_LINK=1)
# the keep grain (TF_DS_KEEP_GRAIN=N, EVERY rank alike: the same file on both hosts or on neither): a prompt pass keeps its
# last state at a multiple of N rows instead of the 2048-row chunk end (a conversation's next turn runs less again)
if [ -s "$here/keep-grain" ]; then kg=$(tr -cd 0-9 < "$here/keep-grain" | head -c 5); [ -n "$kg" ] && extra+=(TF_DS_KEEP_GRAIN="$kg"); fi
[ -e "$here/inline-keep" ] && extra+=(TF_DS_INLINE_KEEP=1)
[ -e "$here/zip-tail-trace" ] && extra+=(TF_DS_ZIP_TAIL_TRACE=1)
# Both ranks opt in. Only rank 0 connects to the separately isolated worker.
if [[ -e "$here/tail-live" ]]; then
  extra+=(TF_DS_TAIL_LIVE=1)
  [[ $RANK != 0 ]] || extra+=(TF_DS_TAIL_SOCKET="$here/p14/tail.sock")
  # the helper's first layer (TF_DS_TAIL_FROM, 15..18, EVERY rank alike: the same file on both hosts or on neither;
  # the handshake refuses a pair that differs, and the helper's pack must be staged with the same --first-layer)
  if [ -s "$here/tail-from" ]; then tf=$(tr -cd 0-9 < "$here/tail-from" | head -c 2); [ -n "$tf" ] && extra+=(TF_DS_TAIL_FROM="$tf"); fi
fi
[ -e "$here/prefill-wide" ] && extra+=(TF_DS_PREFILL_WIDE=1)
# JM prefill: isolated staged launchers only; individual switches also work via extra.
for jm in DENSE MOE ROT HC INDEX FADV PREFETCH; do
  if [ -e "$here/jm-prefill" ] || [ -e "$here/jm-${jm,,}" ]; then extra+=("TF_DS_JM_${jm}=1"); fi
done
# the drafter's experts on the card (TF_DS_DRAFT_EXPERTS=r9700, EVERY rank alike: the file on both hosts or on neither; needs the
# helper started with its drafter pack): no rank loads the DSpark stages' experts; without a usable helper the pair drafts nothing
[ -e "$here/draft-experts" ] && extra+=(TF_DS_DRAFT_EXPERTS=r9700)
# split-prefill scratch experiments (each rank its own; no file = no export)
[ -e "$here/split-blas-ws" ] && extra+=(TF_DS_SPLIT_BLAS_WS=1)
[ -e "$here/prefill-share-indexer" ] && extra+=(TF_DS_PREFILL_SHARE_INDEXER=1)
# Engram host settings, each rank its own: the reader threads (TF_DS_ENGRAM_READERS=N; 64 without the file) and the earlier
# read-ahead (TF_DS_ENGRAM_EARLY=1: the next chunk's rows are read from this chunk's first Engram layer on)
if [ -s "$here/engram-readers" ]; then er=$(tr -cd 0-9 < "$here/engram-readers" | head -c 4); [ -n "$er" ] && extra+=(TF_DS_ENGRAM_READERS="$er"); fi
[ -e "$here/engram-early" ] && extra+=(TF_DS_ENGRAM_EARLY=1)
# host-only settings ported from the orenaksakal fork (builds without them ignore the variables; no file = off, as before):
#   load-ring (each rank its own): expert reads and uploads through a pinned ring (TF_DS_LOAD_RING=1)
#   link-threads (each rank its own): one thread per USB4 link in a prompt pass's exchanges (TF_COLL_LINK_THREADS=1)
#   prompt-wait (each rank its own; spin | mwaitx | block): how the host waits in a prompt pass (TF_COLL_PROMPT_WAIT)
#   copy-corpus (rank 0; a number of tokens): the copy drafter's cross-request corpus (TENSORFOLD_COPY_CORPUS)
#   copy-no-head (rank 0): no head pass before a copy window (TF_LANES_COPY_NO_HEAD=1)
#   fill-rounds (rank 0; a number): decode rounds between two slices of a paused prompt pass (TF_FILL_ROUNDS)
#   tokenizer-thread, models-capabilities (rank 0): TF_TOKENIZER_THREAD=1, TENSORFOLD_MODELS_CAPABILITIES=1
[ -e "$here/load-ring" ] && extra+=(TF_DS_LOAD_RING=1)
[ -e "$here/link-threads" ] && extra+=(TF_COLL_LINK_THREADS=1)
if [ -s "$here/prompt-wait" ]; then pw=$(head -n 1 "$here/prompt-wait" | tr -cd a-z); case "$pw" in spin|mwaitx|block) extra+=(TF_COLL_PROMPT_WAIT="$pw");; esac; fi
if [ "$RANK" = 0 ]; then
  if [ -s "$here/copy-corpus" ]; then cc=$(tr -cd 0-9 < "$here/copy-corpus" | head -c 9); [ -n "$cc" ] && extra+=(TENSORFOLD_COPY_CORPUS="$cc"); fi
  [ -e "$here/copy-no-head" ] && extra+=(TF_LANES_COPY_NO_HEAD=1)
  if [ -s "$here/fill-rounds" ]; then fr=$(tr -cd 0-9 < "$here/fill-rounds" | head -c 3); [ -n "$fr" ] && extra+=(TF_FILL_ROUNDS="$fr"); fi
  [ -e "$here/tokenizer-thread" ] && extra+=(TF_TOKENIZER_THREAD=1)
  [ -e "$here/models-capabilities" ] && extra+=(TENSORFOLD_MODELS_CAPABILITIES=1)
fi
# a measurement (rank 0): the host wall time in each collective call, in the log
[ "$RANK" = 0 ] && [ -e "$here/coll-time" ] && extra+=(TF_DS_COLL_TIME=1)
# a test's gate (rank 0): each prompt's logits' sha256 in the log
[ "$RANK" = 0 ] && [ -e "$here/logits-sha" ] && extra+=(TF_DS_LOGITS_SHA=1)
# Tier H's ceiling probe (the w61-tierh build, every rank alike): R9_HOTSKIP = a placement file's name in this directory
[ -n "${R9_HOTSKIP:-}" ] && extra+=(TF_DS_R9700_HOTSKIP="$here/$R9_HOTSKIP")
# this host's CPU list for the rank (taskset -c syntax) instead of the conf's ENGINE_CPUS, in $here/engine-cpus: on the helper's host
# it must leave out the helper's CPU (an engine thread on it delays the helper's poll, and a late reply trips the deadline)
if [ -s "$here/engine-cpus" ]; then ec=$(head -n 1 "$here/engine-cpus" | tr -cd '0-9,-'); [ -n "$ec" ] && ENGINE_CPUS=$ec; fi
# Before sf-disk reconciles, the handshake compares conf= (its first 16 hex digits). Keep the default -l21
# identity and distinguish -l20 from no suffix. Neither the local prefix-root nor conf= enters the disk keys.
if [[ $MODE == r9 && ${R9_L2:-} != 1 ]] && serve_disk_on; then
  for i in "${!SERVE_ENV[@]}"; do
    [[ ${SERVE_ENV[i]} == TF_DS_CONF=* ]] || continue
    conf=$(printf '%s\n' "${SERVE_ENV[i]}" "R9_L2=${R9_L2:-}" | sha256sum | cut -d' ' -f1)
    SERVE_ENV[i]=TF_DS_CONF=$conf
    break
  done
fi
# Keep the lock in the rank process, so a signal to this PID reaches the engine.
exec flock -n -F /var/tmp/halo-gpu.lock taskset -c "$ENGINE_CPUS" env -i "${SERVE_ENV[@]}" "${extra[@]}" "${SERVE_CMD[@]}"
