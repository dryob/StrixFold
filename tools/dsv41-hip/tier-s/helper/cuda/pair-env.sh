#!/usr/bin/env bash
# Private P14-only pair. Invoke after rank.sh's env -i, before SERVE_CMD.
# 0 FIRST LIMIT tcp://HOST:PORT TOKEN_FILE COMMAND ...
# 1 FIRST COMMAND ...
set -eu
rank=$1
export TF_DS_TAIL_FROM=$2 TF_DS_TAIL_LIVE=1
shift 2

# Decode stays on TP2, even if the staged launcher picked up draft-experts.
unset "${!TF_DS_R9700@}" TF_DS_DRAFT_EXPERTS
unset TF_DS_TAIL_CAPTURE TF_DS_ZIP_TAIL_TRACE
export TF_DS_PREFILL_SPLIT=256 TF_DS_PREFILL_SPLIT_ZIP=1
export TF_DS_KEEP_GRAIN=256 TF_DS_INLINE_KEEP=1 TF_DS_PREFILL_WIDE=1
export TF_DS_PREFILL_CHUNK_ROWS=4096
if [[ -n ${TF_DS_BASE_MODEL:-} ]]; then export TF_DS_OU_ACCEL=1; fi

unset TF_DS_TAIL_SOCKET TF_DS_TAIL_LIMIT TF_DS_TAIL_TOKEN
if [[ $rank == 0 ]]; then
    export TF_DS_TAIL_LIMIT=$1 TF_DS_TAIL_SOCKET=$2
    # Read inside the cleaned environment so the token never appears in argv.
    TF_DS_TAIL_TOKEN=$(<"$3")
    export TF_DS_TAIL_TOKEN
    shift 3
fi
exec "$@"
