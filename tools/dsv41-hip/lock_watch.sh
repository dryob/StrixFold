#!/bin/bash
# lock_watch.sh PIDFILE [STARTUP_S [LOCKPIDFILE]]: expire only the wait for PID publication, not a live rank's lease.
source "$(dirname "$0")/pidfile.sh"
file=$1 grace=${2:-180} holder=${3:-}
[[ $grace =~ ^[1-9][0-9]{0,5}$ ]] || exit 2
read -r now _ < /proc/uptime
# /proc/uptime provides monotonic centiseconds, so polling overhead does not extend the grace.
deadline=$((10#${now/./} + grace * 100))
if [ -n "$holder" ]; then
  exec 9>"$file.guard" && flock -x 9 || exit 1
  # A reused run may have an old PID receipt. A live rank is never removed.
  pidfile_live "$file" >/dev/null || rm -f -- "$file"
  pidfile_publish "$holder" || exit 1
  flock -u 9
fi
while :; do
  # Rank admission and withdrawal of LOCKPIDFILE are serialized on this host.
  if [ -n "$holder" ]; then
    flock -x 9 || exit 1
  fi
  if ! pidfile_live "$file" >/dev/null; then
    [ -z "$holder" ] || [ "$(pidfile_live "$holder")" = "$$" ] || exit 0
    read -r now _ < /proc/uptime
    if [ -s "$file" ] || [ "$((10#${now/./}))" -ge "$deadline" ]; then
      if [ -z "$holder" ] || rm -f -- "$holder"; then exit 0; fi
    fi
  fi
  [ -z "$holder" ] || flock -u 9
  sleep 0.25
done
