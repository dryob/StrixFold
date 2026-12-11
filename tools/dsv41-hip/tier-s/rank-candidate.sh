#!/usr/bin/env bash
# Candidate-only entry point; stage beside serve_lib.sh, bin/ and kit/.
# Run each rank by hand only in an authorized window with the production pair stopped.
# Required: rank, mode, HTTP port, TP control port, TP data port, absolute state root.
# Use the same ports on both ranks and retain each host's state root for cold/write and warm/read.
set -euo pipefail
umask 077

fail() { printf 'rank-candidate: %s\n' "$*" >&2; exit 1; }
[[ $# == 6 ]] || fail 'usage: rank-candidate.sh {0|1} {plain|r9} HTTP_PORT TP_PORT TP_DATA_PORT STATE_ROOT'
[[ $1 == 0 || $1 == 1 ]] || fail 'rank must be 0 or 1'
[[ $2 == plain || $2 == r9 ]] || fail 'mode must be plain or r9'
for port in "$3" "$4" "$5"; do
  [[ $port =~ ^[1-9][0-9]{0,4}$ ]] && ((port <= 65535)) || fail 'ports must be decimal integers from 1 to 65535'
done
[[ $3 != "$4" && $3 != "$5" && $4 != "$5" ]] || fail 'candidate ports must be distinct'
[[ $6 == /* ]] || fail 'state root must be absolute'
readonly candidate_rank=$1 MODE=$2 http_port=$3 control_port=$4 data_port=$5 state_input=$6

stage=$(dirname -- "$(realpath -e -- "$0")")
live=$HOME/tier-s
cd "$HOME/tfp/deploy/current/tools/dsv41-hip"
export TF_SERVE_CONF=$HOME/tfp/run/conf/my.conf

# Normalize both directions: neither an ancestor nor a descendant is isolated.
separate() {
  local a b
  a=$(realpath -m -- "$1") && b=$(realpath -m -- "$2") || fail 'cannot resolve paths'
  if [[ "$a/" == "${b%/}/"* || "$b/" == "${a%/}/"* ]]; then
    fail "overlapping paths: $1 and $2"
  fi
}
separate "$stage" "$live"
separate "$stage" "$HOME/tfp"
separate "$stage" "$PWD"
# Resolve stage artifacts, not symlinks back into a live deployment.
artifact() {
  local resolved
  resolved=$(realpath -e -- "$stage/$1") && [[ $resolved == "$stage/"* ]] || fail "missing or non-staged $1"
  printf '%s\n' "$resolved"
}
lib=$(artifact serve_lib.sh)
[[ -f $lib ]] || fail 'missing staged serve library'
kit=$(artifact kit/gfx1151/dsv41)
manifest=$(artifact kit/gfx1151/dsv41/manifest.json)
[[ -f $manifest ]] || fail 'missing staged kit manifest'
if [[ $candidate_rank == 0 ]]; then
  engine=$(artifact bin/tensorfold-native)
else
  engine=$(artifact bin/tf-dsv41-lanes)
fi
[[ -f $engine && -x $engine ]] || fail 'staged binary is not executable'

unset HEAD_ARGMAX RUN
source "$lib"
serve_load "$candidate_rank"
unset RUN
[[ $WORLD == 2 ]] || fail 'candidate needs WORLD=2'

# The first two links use data+0/1; the proxy uses data+8/9. Reserve the
# whole block on each side, even if a production/candidate setting uses less.
for port in "$SERVE_PORT" "$TP_PORT" "${TP_DATA_PORT:-1}"; do
  [[ $port =~ ^[1-9][0-9]{0,4}$ ]] && ((port <= 65535)) || fail 'invalid production port configuration'
done
live_data=${TP_DATA_PORT:-$((TP_PORT + 16))}
((live_data <= 65526 && data_port <= 65526)) || fail 'TP data port block exceeds 65535'
for ((port=data_port; port<=data_port+9; port++)); do
  ((port != http_port && port != control_port)) || fail 'candidate port overlaps its TP data block'
done
live_ports=("$SERVE_PORT" "$TP_PORT")
for ((port=live_data; port<=live_data+9; port++)); do live_ports+=("$port"); done
for port in "${live_ports[@]}"; do
  ((port != http_port && port != control_port && (port < data_port || port > data_port+9))) || fail 'candidate port overlaps production'
done

# Use an already-owned 0700 directory, separate from the staged code and
# every live cache/resource root. Never chmod an operator-supplied live path.
private_dir() { [[ -d $1 && ! -L $1 && -O $1 && $(stat -c %a -- "$1") == 700 ]]; }
private_dir "${state_input%/}" || fail 'state root must be an owned 0700 directory, not a symlink'
state=$(realpath -e -- "$state_input")
for protected in "$stage" "$live" "$HOME/tfp" "$DEPLOY_DIR" "$BUNDLE" "$MODEL_DIR" "$RANK_CACHE" "$DS_KIT" \
                 "$RUN_ROOT" "$HOME/strixfold-cache" "${PROMPT_DISK_DIR:-$HOME/strixfold-cache/prefix}"; do
  # Explicit relative paths were interpreted from the deploy tools here and
  # from the Tier S cwd after exec. Protect both interpretations.
  separate "$state" "$protected"
  [[ $protected == /* ]] || separate "$state" "$live/$protected"
done
for protected in "$TOKEN_MAP" "$VISION_DIR" "$EDIT"; do
  [[ -n $protected ]] || continue
  separate "$state" "$protected"
  [[ $protected == /* ]] || separate "$state" "$live/$protected"
done
live_prefix=$live
if [[ -s $live/prefix-root ]]; then
  live_prefix=$(head -n 1 "$live/prefix-root")
  [[ -n $live_prefix ]] || fail 'empty live prefix-root'
  separate "$state" "$live_prefix"
  [[ $live_prefix == /* ]] || separate "$state" "$live/$live_prefix"
fi
# A live prefix or skip file may itself be a symlink outside the live tree.
for protected in "$live"/prefix-* "$live_prefix"/prefix-* "$live"/skip{,.t,.e}; do
  separate "$state" "$protected"
  [[ $protected == /* ]] || separate "$state" "$live/$protected"
done

# Baseline host resources and tuning are read from the original settings.
[[ ! -s $live/engram-dir ]] || ENGRAM_DIR=$(head -n 1 "$live/engram-dir")
if [[ -n $ENGRAM_DIR ]]; then
  separate "$state" "$ENGRAM_DIR"
  [[ $ENGRAM_DIR == /* ]] || separate "$state" "$live/$ENGRAM_DIR"
fi
case ${R9_L2:-} in 0|1) L2_PREFETCH=$R9_L2;; esac
if [[ -s $live/engine-cpus ]]; then
  ec=$(head -n 1 "$live/engine-cpus" | tr -cd '0-9,-')
  [[ -z $ec ]] || ENGINE_CPUS=$ec
fi

rank_state=$state/rank$candidate_rank
PROMPT_DISK_DIR=$rank_state/prefix
for dir in "$rank_state" "$PROMPT_DISK_DIR"; do
  if [[ -e $dir || -L $dir ]]; then private_dir "$dir" || fail "unsafe candidate directory: $dir"; fi
done
if [[ -d $PROMPT_DISK_DIR ]]; then
  alias=$(find "$PROMPT_DISK_DIR" \( -type l -o -type f -links +1 \) -print -quit) || fail 'cannot inspect candidate cache'
  [[ -z $alias ]] || fail 'candidate cache contains a symlink or hardlink'
fi
HEAD_ARGMAX=0
for feature in head-argmax split-blas-ws prefill-share-indexer; do
  flag=$rank_state/$feature
  if [[ -e $flag || -L $flag ]]; then
    [[ -f $flag && ! -L $flag && -O $flag && $(stat -c %h -- "$flag") == 1 ]] || fail "unsafe candidate feature file: $flag"
  fi
done
if [[ -f $rank_state/head-argmax ]]; then
  HEAD_ARGMAX=$(head -n 1 "$rank_state/head-argmax")
  serve_head_argmax_check
fi

# Set the actual disk and endpoint inputs before serve_env can mkdir/chmod.
# No R9_PROD branch, and no unit-managed follower stop directory.
SERVE_HOST=127.0.0.1 SERVE_PORT=$http_port TP_PORT=$control_port TP_DATA_PORT=$data_port
KIT=$kit
mkdir -p -- "$PROMPT_DISK_DIR"
serve_env
serve_cmd
SERVE_CMD[0]=$engine
extra=(TF_DS_R9700_PROBE="$rank_state/skip")
serve_disk_on || extra+=(TF_DS_PROMPT_DISK_DIR="$PROMPT_DISK_DIR")
if [[ $MODE == r9 ]]; then
  extra+=(TF_DS_R9700=shared TF_DS_R9700_SLAB="${R9_SLAB:-/dev/shm/tf-r9700-slab-w61}" TF_DS_R9700_DEADLINE_US="${R9_DEADLINE_US:-300}")
elif [[ -n ${R9_SLAB:-} ]]; then
  extra+=(TF_DS_R9700_SLAB="$R9_SLAB")
fi
if [[ $RANK == 0 ]]; then extra+=(ROCR_VISIBLE_DEVICES=0); fi
for v in TF_DS_R9700_ROWS TF_DS_R9700_REARM_S TF_DS_R9700_REARM_MAX TF_DS_R9700_STALE_MS TF_DS_R9700_GRACE_S TF_DS_R9700_GRACE_US TF_DS_R9700_WARMUP_US; do
  [[ -z ${!v:-} ]] || extra+=("$v=${!v}")
done
for setting in graphs-max:TF_DS_GRAPHS_MAX:9 keep-grain:TF_DS_KEEP_GRAIN:5 engram-readers:TF_DS_ENGRAM_READERS:4; do
  IFS=: read -r file var digits <<< "$setting"
  if [[ -s $live/$file ]]; then
    value=$(tr -cd 0-9 < "$live/$file" | head -c "$digits")
    [[ -z $value ]] || extra+=("$var=$value")
  fi
done
[[ ! -e $live/embed-link ]] || extra+=(TF_DS_EMBED_LINK=1)
[[ ! -e $live/draft-experts ]] || extra+=(TF_DS_DRAFT_EXPERTS=r9700)
[[ ! -e $live/engram-early ]] || extra+=(TF_DS_ENGRAM_EARLY=1)
[[ ! -f $rank_state/split-blas-ws ]] || extra+=(TF_DS_SPLIT_BLAS_WS=1)
[[ ! -f $rank_state/prefill-share-indexer ]] || extra+=(TF_DS_PREFILL_SHARE_INDEXER=1)

rm -f -- "$rank_state/skip" "$rank_state/skip.t" "$rank_state/skip.e"
cd "$live"
ulimit -c 0
exec flock -n -F /var/tmp/halo-gpu.lock taskset -c "$ENGINE_CPUS" env -i "${SERVE_ENV[@]}" "${extra[@]}" "${SERVE_CMD[@]}"
