# shellcheck shell=bash
# Linux process identity for the first-light launchers. Keep PIDFILE itself a single numeric PID.

# /proc/uptime gives both the watcher and the admitting process the same monotonic centiseconds.
pidfile_uptime_cs() {
  local now
  read -r now _ < /proc/uptime && printf '%s\n' "$((10#${now/./}))"
}

pidfile_identity() {
  local stat
  local -a fields
  stat=$(< "/proc/$1/stat") || return 1
  # comm can contain spaces and parentheses; the fields after its last ')' start at field 3.
  read -ra fields <<< "${stat##*) }"
  [[ -n ${fields[19]:-} ]] || return 1
  # A zombie thread-group leader can still have live threads; num_threads is field 20.
  [[ ${fields[0]} != [ZXx] || ${fields[17]} -gt 1 ]] || return 1
  printf '%s %s %s\n' "$1" "${fields[19]}" "$(< /proc/sys/kernel/random/boot_id)"
}

pidfile_publish() {
  local file=$1 identity
  identity=$(pidfile_identity "$$" 2>/dev/null) || return 1
  # Publish identity first and the numeric PID by rename; an incomplete publication cannot admit a rank.
  printf '%s\n' "$identity" > "$file.identity" &&
    printf '%s\n' "$$" > "$file.$$.tmp" && mv -f -- "$file.$$.tmp" "$file"
}

pidfile_live() {
  local file=$1 pid identity
  [[ -f $file ]] || return 1
  { pid=$(< "$file"); } 2>/dev/null || return 1
  [[ $pid =~ ^[1-9][0-9]*$ ]] || return 1
  identity=$(pidfile_identity "$pid" 2>/dev/null) || return 1
  # Legacy files have no incarnation. Read them conservatively so an upgrade doesn't evict a live old run.
  if [[ -e $file.identity ]]; then
    [[ $identity == "$(< "$file.identity")" ]] || return 1
  fi
  printf '%s\n' "$pid"
}
