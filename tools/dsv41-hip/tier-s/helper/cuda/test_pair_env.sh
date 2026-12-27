#!/usr/bin/env bash
# Exercise the final rank environments without starting a server or using a device.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
token=$(mktemp)
trap 'rm -f "$token"' EXIT
printf 'test token\n' > "$token"
for rank in 0 1; do
    args=("$rank" 16)
    if [[ $rank == 0 ]]; then args+=(163840 tcp://localhost:1234 "$token"); fi
    env -i TF_DS_EDIT=edit.bin TF_DS_BASE_MODEL=base TF_DS_R9700=shared \
        TF_DS_R9700_SLAB=slab TF_DS_R9700_YIELD_DIR=leases TF_DS_DRAFT_EXPERTS=r9700 \
        TF_DS_TAIL_SOCKET=old.sock TF_DS_TAIL_CAPTURE=old TF_DS_ZIP_TAIL_TRACE=1 \
        TF_DS_TAIL_TOKEN=stale TF_DS_TAIL_LIMIT=1 TF_DS_PREFILL_SPLIT=0 \
        /bin/bash "$here/pair-env.sh" "${args[@]}" /bin/bash -eu -c '
        [[ $TF_DS_TAIL_LIVE == 1 && $TF_DS_TAIL_FROM == 16 ]]
        [[ $TF_DS_EDIT == edit.bin && $TF_DS_OU_ACCEL == 1 ]]
        [[ $TF_DS_PREFILL_CHUNK_ROWS == 4096 && $TF_DS_PREFILL_WIDE == 1 ]]
        [[ $TF_DS_PREFILL_SPLIT == 256 && $TF_DS_PREFILL_SPLIT_ZIP == 1 ]]
        [[ $TF_DS_KEEP_GRAIN == 256 && $TF_DS_INLINE_KEEP == 1 ]]
        [[ -z ${!TF_DS_R9700*} && ! -v TF_DS_DRAFT_EXPERTS ]]
        [[ ! -v TF_DS_TAIL_CAPTURE && ! -v TF_DS_ZIP_TAIL_TRACE ]]
        if [[ $1 == 0 ]]; then
            [[ $TF_DS_TAIL_TOKEN == "test token" && $TF_DS_TAIL_LIMIT == 163840 ]]
            [[ $TF_DS_TAIL_SOCKET == tcp://localhost:1234 ]]
        else
            [[ ! -v TF_DS_TAIL_TOKEN && ! -v TF_DS_TAIL_SOCKET && ! -v TF_DS_TAIL_LIMIT ]]
        fi
        [[ $2 == "preserved argument" ]]
    ' test "$rank" 'preserved argument'
    echo "PASS rank $rank P14 environment"
done
