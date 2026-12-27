#!/bin/bash
# pidexec.sh PIDFILE [--locked LOCKPIDFILE | --external-lock LOCKPIDFILE] CMD...: publish the PID that execs CMD.
source "$(dirname "$0")/pidfile.sh"
file=$1; shift
case ${1:-} in
  --locked|--external-lock)
    mode=$1 holder=${2:?lock PID file}; shift 2
    exec 9>"$file.guard" && flock -x 9 || exit 1
    if ! pidfile_live "$holder" >/dev/null || pidfile_live "$file" >/dev/null; then
      echo "rank start refused: no live lock holder, or rank already running" >&2
      exit 1
    fi
    if [ "$mode" = --locked ]; then
      # A live watcher can be between polls (or descheduled). Use its published deadline, not its liveness alone.
      if ! { read -r deadline < "$holder.deadline"; } 2>/dev/null || ! [[ $deadline =~ ^[1-9][0-9]{0,14}$ ]]; then
        echo "rank start refused: missing or invalid startup deadline" >&2
        exit 1
      fi
      now=$(pidfile_uptime_cs) || exit 1
      if [ "$now" -ge "$deadline" ]; then
        echo "rank start refused: startup deadline expired" >&2
        exit 1
      fi
    fi
    pidfile_publish "$file" || exit 1
    exec 9>&-;;
  *) pidfile_publish "$file" || exit 1;;
esac
exec "$@"
