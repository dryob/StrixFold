#!/bin/bash
# pidexec.sh PIDFILE [--locked LOCKPIDFILE] CMD...: publish the PID of the process that execs CMD.
source "$(dirname "$0")/pidfile.sh"
file=$1; shift
if [ "${1:-}" = --locked ]; then
  holder=$2; shift 2
  exec 9>"$file.guard" && flock -x 9 || exit 1
  if ! pidfile_live "$holder" >/dev/null || pidfile_live "$file" >/dev/null; then
    echo "rank start refused: no live lock holder, or rank already running" >&2
    exit 1
  fi
  pidfile_publish "$file" || exit 1
  exec 9>&-
else
  pidfile_publish "$file" || exit 1
fi
exec "$@"
