#!/usr/bin/bash
# install.sh: root, on the rank 0 host. Installs the permanent Tier S units. Usage: install.sh render DIR | stage | enable | disable
#   render DIR  writes the four local units and the follower's 50-tier-s.conf into DIR (nothing is installed)
#   stage       scripts and unit files only (nothing runs, production untouched)
#   enable      mode on, units enabled; the old user units in TIER_S_OLD_USER_UNITS disabled; the units in TIER_S_BLOCK_UNITS (anything
#               that can start a GPU process, e.g. a fail-over service) get a drop-in that keeps them from starting while the card is
#               attached. Does not start rank 0: that is the caller's step (a restart of the host, or `systemctl start tier-s-boot tier-s-rank0`).
#   disable     restore the old units only on a clean no-card boot (see README.md)
set -eu
# Local settings (untracked, root-owned): /etc/tier-s/tier-s.env, see tier-s.env.example. TIER_S_ENV overrides the path.
ENVF=${TIER_S_ENV:-/etc/tier-s/tier-s.env}
[ -r "$ENVF" ] && . "$ENVF"
[[ $EUID == 0 ]] || { echo "root only"; exit 1; }
[[ -z ${TIER_S_HOST:-} || $(hostname -s) == "$TIER_S_HOST" ]] || { echo "this is not $TIER_S_HOST"; exit 1; }
u=${TIER_S_USER:-$(id -un 1000)}; h=$(getent passwd "$u" | cut -d: -f6); uid=$(id -u "$u")
D=/usr/local/libexec/tier-s
image=${TIER_S_IMAGE:?TIER_S_IMAGE (the container image that runs the ranks) is not set in the env file}
DIR=${TIER_S_DIR:-$h/tier-s}
src=$DIR/ops
UD=${TIER_S_UNIT_DIR:-/etc/systemd/system}          # `render DIR` writes the units into DIR instead (no root needed to look at them)
WDIR=${TIER_S_WEIGHTS_DIR:?TIER_S_WEIGHTS_DIR (the directory holding weights.bin for the helper) is not set in the env file}
RMAIN=${TIER_S_RENDER_MAIN:-renderD128}; RCARD=${TIER_S_RENDER_CARD:-renderD129}; HCPU=${TIER_S_HELPER_CPU:-31}
DEADLINE=${TIER_S_DEADLINE_US:-5000}; L2=${TIER_S_L2:-1}
OLDUNITS=${TIER_S_OLD_USER_UNITS:-}; BLOCKUNITS=${TIER_S_BLOCK_UNITS:-}
MOUNTS=${TIER_S_RANK0_MOUNTS:--v $h:$h -v /var/tmp:/var/tmp -v /etc/localtime:/etc/localtime:ro}   # what the rank 0 container sees besides /dev/kfd and /dev/dri
asuser() { runuser -u "$u" -- env HOME="$h" XDG_RUNTIME_DIR=/run/user/$uid "$@"; }
units() { # DIR: the four unit files
  local U=$1
  local power=/etc/tier-s/power helper_mounts= helper_env=
  # Match tier-s.sh power(). Only expose the explicit auto policy, never its parent.
  if [[ -f $power && ! -L $power && $(<"$power") == auto ]]; then
    helper_mounts+=" -v $power:/etc/tier-s/power:ro"
  fi

  # Validate the private P14 inputs before writing any units. The kit stays under /w/p14.
  local pack=${TIER_S_P14_PACK:-} socket_dir=${TIER_S_P14_SOCKET_DIR:-} pci=${TIER_S_P14_PCI:-} path
  if [[ -n $pack || -n $socket_dir || -n $pci ]]; then
    if [[ -z $pack || -z $socket_dir ]]; then
      echo "set TIER_S_P14_PACK and TIER_S_P14_SOCKET_DIR together" >&2
      return 2
    fi
    for path in "$pack" "$socket_dir"; do
      # One literal systemd argument and one Podman volume source per path.
      if [[ ! $path =~ ^/[A-Za-z0-9_./+-]+$ || $(realpath -e -- "$path") != "$path" ]]; then
        echo "P14 requires existing, canonical absolute paths without special characters" >&2
        return 2
      fi
    done
    if [[ ! -f $pack ]]; then
      echo "TIER_S_P14_PACK must be a regular file" >&2
      return 2
    fi
    if [[ ! -d $socket_dir || $(stat -c '%u:%a' -- "$socket_dir") != "$uid:700" ||
          -z $(find "$socket_dir" -maxdepth 0 -empty -print) ]]; then
      echo "TIER_S_P14_SOCKET_DIR must be an empty 0700 directory owned by $u" >&2
      return 2
    fi
    helper_mounts+=" -v $pack:/p14.bin:ro -v $socket_dir:/p14:rw"
    helper_env+=" TF_P5_PREFILL_PACK=/p14.bin TF_P5_PREFILL_SOCKET=/p14/tail.sock TF_P5_PREFILL_SINGLE_STREAM=0"
    if [[ -n $pci ]]; then
      if [[ ! $pci =~ ^[0-9a-f]{4}:[0-9a-f]{2}:[01][0-9a-f]\.0$ ]]; then
        echo "TIER_S_P14_PCI requires a canonical lowercase PCI address for GPU function 0" >&2
        return 2
      fi
      helper_env+=" TF_P5_PREFILL_PCI=$pci"
    fi
  fi
  cat > "$U"/tier-s-boot.service <<E
[Unit]
Description=Tier S: attach the R9700, pin it at profile_peak, start the helper (before DS41 rank 0)
After=local-fs.target user@$uid.service network-online.target
Wants=network-online.target
Before=tier-s-rank0.service
ConditionPathExists=$D/tier-s.sh
[Service]
Type=oneshot
RemainAfterExit=yes
TimeoutStartSec=420
ExecStart=$D/tier-s.sh boot
[Install]
WantedBy=multi-user.target
E
  cat > "$U"/tier-s-helper.service <<E
[Unit]
Description=Tier S helper on the R9700 (isolated: KFD + $RCARD only, SDMA off)
[Service]
User=$u
Environment=HOME=$h
Environment=XDG_RUNTIME_DIR=/run/user/$uid
Type=exec
DevicePolicy=closed
DeviceAllow=/dev/kfd rw
DeviceAllow=/dev/dri/$RCARD rw
EnvironmentFile=-/etc/tier-s/helper.env
LimitCORE=0
TimeoutStopSec=8
KillMode=mixed
Restart=no
ExecStartPre=+$D/tier-s.sh helper-pre
ExecStart=/usr/bin/podman run --rm --pull=never --network=none --userns=keep-id --group-add keep-groups --security-opt label=disable --cgroups=disabled --ulimit memlock=8388608:8388608 --ulimit core=0:0 --name tier-s-helper -e HSA_CU_MASK -e TF_P5_DRAFTER_PACK -e TF_P5_DRX_* -e TF_P5_STATS_EVERY --device=/dev/kfd -v /dev/dri:/dev/dri:ro -v $DIR/run:/w:ro -v $WDIR:/weights:ro$helper_mounts --shm-size=8m -v /dev/shm/tf-r9700-slab-w61:/dev/shm/tf-r9700-slab -w /w $image /usr/bin/taskset -c $HCPU /usr/bin/env -u ROCR_VISIBLE_DEVICES -u HIP_VISIBLE_DEVICES -u CUDA_VISIBLE_DEVICES HSA_ENABLE_SDMA=0 HSA_ENABLE_PEER_SDMA=0 TF_DS_R9700_SLAB=/dev/shm/tf-r9700-slab$helper_env /w/helper serve /weights/weights.bin /w
E
  # Import only the documented settings from the rank 0 unit at container start.
  local rank0_env=(
    -e TF_DS_R9700_ROWS -e TF_DS_R9700_REARM_S -e TF_DS_R9700_REARM_MAX
    -e TF_DS_R9700_STALE_MS -e TF_DS_R9700_GRACE_S -e TF_DS_R9700_GRACE_US -e TF_DS_R9700_WARMUP_US
    -e TENSORFOLD_SHUTDOWN_GRACE_S
  )
  cat > "$U"/tier-s-rank0.service <<E
[Unit]
Description=DS41 rank 0 with Tier S (isolated: KFD + the main GPU's $RMAIN only; always the r9 mode, L2_PREFETCH=$L2)
After=tier-s-boot.service user@$uid.service network-online.target
Wants=tier-s-boot.service
StartLimitIntervalSec=0
[Service]
User=$u
Environment=HOME=$h
Environment=XDG_RUNTIME_DIR=/run/user/$uid
EnvironmentFile=-/etc/tier-s/rank0.env
Type=exec
DevicePolicy=closed
DeviceAllow=/dev/kfd rw
DeviceAllow=/dev/dri/$RMAIN rw
LimitCORE=0
KillMode=mixed
TimeoutStopSec=70
Restart=always
RestartSec=30
ExecStartPre=+$D/tier-s.sh rank0-pre
ExecStart=/usr/bin/podman run --rm --pull=never --name tier-s-rank0 --cgroups=disabled --network=host --ipc=host --uts=host --userns=keep-id --group-add keep-groups --security-opt label=disable --ulimit core=0:0 --init --device=/dev/kfd -v /dev/dri:/dev/dri $MOUNTS -w $h -e HOME=$h -e R9_DEADLINE_US=$DEADLINE -e R9_PROD=1 -e R9_L2=$L2 -e TIER_S_DIR=$DIR ${rank0_env[*]} $image /bin/bash $DIR/rank.sh 0 r9
ExecStop=+$D/tier-s.sh rank0-stop
[Install]
WantedBy=multi-user.target
E
  cat > "$U"/tier-s-guard.service <<E
[Unit]
Description=Tier S guard: profile_peak keeper, degrade on kernel alert / helper gone / UPS, telemetry
After=tier-s-boot.service
[Service]
Type=simple
ExecStart=$D/tier-s.sh guard
Restart=always
RestartSec=10
[Install]
WantedBy=multi-user.target
E
}
if [[ ${1:-} == render || ${1:-} == stage ]]; then
  case $L2 in 0|1) ;; *) echo "TIER_S_L2 must be 0 or 1" >&2; exit 2;; esac
fi
case "${1:-}" in
render)
  units "${2:?usage: install.sh render DIR}"
  cat > "$2/50-tier-s.conf" <<E
# Install the 50-tier-s.conf from install.sh render in ~/.config/systemd/user/ds41-rank1.service.d/ on the follower.
# Rank 1 of the permanent Tier S pair: the same safety build, mode r9 and L2_PREFETCH=$L2 as rank 0, in a podman exec of the
# strixfold container like the window pairs. The unit keeps its name: a failover watcher (DS41_UNIT=ds41-rank1) still stops / starts it.
# Type=simple + Restart=always: after a rank 0 host restart the process leaves by itself (rank 0 gone) and comes back linking again.
[Unit]
StartLimitIntervalSec=0
[Service]
Type=simple
RemainAfterExit=no
TimeoutStartSec=infinity
TimeoutStopSec=70
Restart=always
RestartSec=20
ExecStart=
ExecStop=
ExecStart=/usr/bin/podman exec -e R9_L2=$L2 strixfold /bin/bash %h/tier-s/rank.sh 1 r9
ExecStop=/usr/bin/podman exec strixfold /bin/bash %h/tier-s/rank1-stop.sh
E
  echo "rendered into $2: $(ls "$2"/tier-s-*.service "$2/50-tier-s.conf" | xargs)";;
stage)
  install -d -m 755 $D /etc/tier-s /var/log/tier-s
  for f in tier-s.sh r9-pin.sh ups.py; do install -m 755 "$src/$f" "$D/$f"; done
  [ -e /etc/tier-s/tier-s.env ] || echo "note: /etc/tier-s/tier-s.env does not exist yet: copy tier-s.env.example and fill it in"
  units "$UD"
  systemctl daemon-reload
  echo "staged: $(ls "$UD"/tier-s-*.service | xargs)";;
enable)
  [ -x $D/tier-s.sh ] && [ -f "$UD/tier-s-rank0.service" ] || { echo "run stage first"; exit 2; }
  $D/tier-s.sh on
  [ -z "$OLDUNITS" ] || asuser systemctl --user disable $OLDUNITS
  for b in $BLOCKUNITS; do
    asuser mkdir -p "$h/.config/systemd/user/$b.d"
    printf '%s\n' '# Tier S: never start a GPU process outside the isolated units while the card is attached (or being attached)' '[Unit]' 'ConditionPathExists=!/run/tier-s/attached' | asuser tee "$h/.config/systemd/user/$b.d/90-tier-s.conf" >/dev/null
  done
  asuser systemctl --user daemon-reload
  systemctl enable tier-s-boot.service tier-s-rank0.service tier-s-guard.service
  echo "enabled; old user units now: $(for o in $OLDUNITS; do echo -n "$o=$(asuser systemctl --user is-enabled $o 2>&1) "; done); blocked while attached: $(for b in $BLOCKUNITS; do test -e "$h/.config/systemd/user/$b.d/90-tier-s.conf" && echo -n "$b "; done)";;
disable)
  "$D/tier-s.sh" check-no-card
  # Quiesce the attach paths first. A failed stop must not disable any interlock.
  for unit in tier-s-guard.service tier-s-boot.service tier-s-rank0.service tier-s-helper.service; do
    if ! systemctl stop "$unit" || ! state=$(systemctl show -p ActiveState --value "$unit") || [ "$state" != inactive ]; then
      echo "disable: could not confirm $unit stopped, keeping GPU interlocks" >&2
      : >> /run/tier-s/attached
      exit 1
    fi
  done
  # An attach may have begun during the stops. Never clear its latch here.
  "$D/tier-s.sh" check-no-card
  "$D/tier-s.sh" off
  systemctl disable tier-s-guard.service tier-s-rank0.service tier-s-boot.service
  for b in $BLOCKUNITS; do rm -f "$h/.config/systemd/user/$b.d/90-tier-s.conf"; rmdir "$h/.config/systemd/user/$b.d" 2>/dev/null || true; done
  asuser systemctl --user daemon-reload
  [ -z "$OLDUNITS" ] || asuser systemctl --user enable $OLDUNITS
  echo "back: old user units: $(for o in $OLDUNITS; do echo -n "$o=$(asuser systemctl --user is-enabled $o 2>&1) "; done); tier-s units disabled (files stay)";;
*) echo "usage: install.sh render DIR|stage|enable|disable"; exit 2;;
esac
