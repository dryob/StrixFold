# Tier S on a USB4 eGPU (R9700) — permanent deployment kit

Tier S (`TF_DS_R9700=shared`) moves the shared expert of every DS41 block off the TP pair and onto a second GPU (an AMD Radeon AI PRO R9700 in a USB4/Thunderbolt dock): rank 0 sends each decode layer's rows to a **helper** process that owns the card, and adds the helper's result back. The engine side is `zig/src/families/dsv41/r9700.zig` and `zig/kernels/hip/dsv41/r9700.hip`; this directory is everything around it that makes it run permanently on a Linux host: boot-time attach, systemd units, a guard, rollback.

Measured on two Strix Halo nodes (gfx1151) with the card on rank 0's host, `L2_PREFETCH=1` on both ranks, same day, same boot, drafts as in production:

| | without the card | with Tier S |
|---|---|---|
| code (400 tokens, one stream) | 69.6 tok/s | 74.5 tok/s |
| prose | 38.0 | 43.3 |
| 4 streams, drafts on | — | 79.2 |
| prefill (unique prompts, 3k–22k tokens) | ~1300 tok/s | 1116–1304 tok/s (no change) |

`L2_PREFETCH=1` alone gave +3.5% (code/prose pooled); Tier S on top of it +7.5…8.4%. Tier S changes the summation order of the shared expert, so its replies are deterministic but **not byte-identical to the plain path**; a sample of replies matches between runs and between restarts.

## What stays untested

- Hang risk beyond a 2-hour soak plus a day of windows. The known failure class (drm/amd #5100, #5909; the MES hang when a non-isolated rank sits beside an attached card) is mitigated, not fixed: see "Rules".
- The "settle" explanation below is a correlation (one failure, six successes), not a proven mechanism.
- Behaviour on firmware other than the one in `TIER_S_MES_EXPECT`.

## Files

| file | where it runs | what it does |
|---|---|---|
| `tier-s.env.example` | — | the local settings (copy to `/etc/tier-s/tier-s.env`; **never commit it**) |
| `install.sh` | root, rank 0 host | `render DIR` (write the units into DIR), `stage` (copy scripts, write the units), `enable`, `disable` |
| `tier-s.sh` | root, rank 0 host | `boot`, `guard`, `recycle`, `status`, `on`, `off`, installer check `check-no-card` and unit helpers `helper-pre`, `rank0-pre`, `rank0-stop` |
| `r9-pin.sh` | root | pins the card at `profile_peak` and keeps its PCIe path out of runtime PM |
| `ups.py` | root | read-only NUT query (optional) |
| `rank.sh` | the ranks' containers | launches one rank with the safety build, mode `r9` |
| `50-tier-s.conf` (rendered), `rank1-stop.sh` | rank 1 host (user unit) | makes the unit that starts rank 1 run `rank.sh 1 r9` |
| `helper/` | build once | `helper.hip`, `slab.h`, `build.sh` (builds the helper and its `.hsaco` kernels from this repo's kernel sources) |

The scripts contain no host name, address, path or service name: everything comes from the env file, and the names of further units or containers that may hold a GPU process beside the attached card come from `/etc/tier-s/gpu-allow` (local to the machine, optional, one name a line, `#` comments; without it `tier-s.sh rank0-pre` accepts only the helper's and rank 0's units). `install.sh render /tmp/units` shows the exact units without touching the system.

## Offline rank phase analysis

Use two archived rank logs from one isolated request. The `dsv41_rank_phase_v1` records carry a connection ID
and wire steps, but no request ID. From this directory, for a run labelled `fixture`, use

```sh
python3 rank_phase_join.py --run fixture rank0.log rank1.log > paired.json
```

The joiner expects layer 20 and six rows. It pairs the original verify step, actual step and attempt within one
invocation. Duplicate, unavailable, unmatched or inconsistent records fail the entire report. Each group separates
verify from redo, eager execution from capture and replay, and Tier S on from off. The medians describe paired
rank 1 minus rank 0 durations in nanoseconds. The gather measures time on the local GPU stream and can include
waiting for the other rank. Host timestamps never enter the differences.

Optional `--igpu0 BDF JSONL` and `--igpu1 BDF JSONL` arguments attach archived `dsv41_igpu_v1` samples to the
corresponding host's monotonic timeline. Use the PCI address recorded on that host. `igpu_phase_sample.py`
reads one synthetic `--sysfs-root` tree for fixture tests. Its timestamps describe the fixture read.

The engine diagnostic is off by default. `TF_DS_RANK_PHASE=20:6:64` means layer 20, six rows, at most 64 matching
attempts (maximum 256, including retries). The ranks compare the setting and `TF_DS_RANK_PHASE_RUN` (1–32 letters,
digits, underscores or hyphens) during the HIP TP2 handshake. The production `rank.sh` environment omits both
variables. The offline tests run with `python3 -m unittest discover -s . -p 'test_*phase*.py' -v`.

## Setup (once)

1. Build the engine (`tools/dsv41-hip/zig_build.sh native-hip …`) for **both** ranks and put the result in `$TIER_S_DIR/bin` (`tf-dsv41-lanes`, `tensorfold-native`) and `$TIER_S_DIR/kit` (the kernel kit), on both hosts. Both ranks must carry the same build: the handshake compares the kit manifest.
2. Build the helper: `helper/build.sh OUTDIR` inside the container the ranks run in; copy `OUTDIR/helper` and the `*.hsaco` to `$TIER_S_DIR/run/` on the rank 0 host. Prepare `weights.bin` (the shared experts) in `$TIER_S_WEIGHTS_DIR`. For a new pack, stage it offline:

   ```sh
   python3 -I helper/stage_shared.py weights.bin --base /path/to/exl3-checkpoint \
     --base-id 'REPO@REV' --edit /path/to/ranks-edit.safetensors
   ```

   Run the command from `tools/dsv41-hip/tier-s`. Omit `--edit` for a plain pack. The helper's shared kernels
   require K2 8 or 10. Existing `TFP5WG01` packs still load; rank-k edits use `TFP5WG02` and a rebuilt helper kit.
   The rank compares the helper's pack edit ID before using it.
3. On rank 0 as root, copy `tier-s.env.example` to `/etc/tier-s/tier-s.env` and fill it in. Copy `rank.sh`, `install.sh`, `tier-s.sh`, `r9-pin.sh`, `ups.py` to `$TIER_S_DIR/ops/` (`rank.sh` also to `$TIER_S_DIR/`). Run `install.sh render DIR` into an existing directory, then `install.sh stage` with the same settings.
4. On rank 1, copy `rank.sh` and `rank1-stop.sh` to `~/tier-s/`. Install **only the rendered** `DIR/50-tier-s.conf` from rank 0 as `~/.config/systemd/user/<rank1 unit>.service.d/50-tier-s.conf`. Run `systemctl --user daemon-reload` and restart the unit. On rank 0 run `install.sh enable` and reboot (or `systemctl start tier-s-boot tier-s-rank0`).
5. `tier-s.sh status` on the rank 0 host.

`TIER_S_L2` sets `R9_L2` on both ranks. The default `1` keeps `prefix-r9-l21` and the original config hash. Setting `0` selects `prefix-r9-l20`. Before changing it, stop the pair and check both cache directories (rule 6 below). Update `rank.sh` on both hosts, render and stage again, and replace the follower drop-in before restarting the pair.

With sf-disk enabled, the `r9` launchers distinguish `0`, `1` and a missing override (`prefix-r9`) in the handshake's `conf=` field. A stale choice fails before the ranks reconcile. This check leaves the disk keys unchanged and cannot detect a wrong or empty local `prefix-root`.

You also need the attach primitive (`TIER_S_ATTACH`, default `/usr/local/sbin/r9700-attach.sh`): a fail-closed script that authorizes the dock, resizes BAR0 to 32 GiB and probes amdgpu, refusing while a non-isolated GPU process exists. It is host-specific (dock UUID) and not part of this directory.

## What it does

- **Boot** (`tier-s-boot`, before rank 0) checks `/run/tier-s/attached` and PCI presence even with mode off. An existing latch, a visible card or an inconclusive probe keeps the latch set and leaves the current helper and guard state alone. Otherwise, when enabled, boot sets the latch before authorizing the dock, pins `profile_peak` and `power/control=on` on the PCIe path, checks ASPM, MES firmware and the kernel log, then starts the isolated helper and waits for `READY`. Rank 0 can still start isolated and serve **plain** without a helper.
- **Settle rule**: a card that Linux used less than `TIER_S_SETTLE` (13 min) ago is not attached at boot: an attach 30 s after a restart left the card without a driver (MES `SET_HW_RSRC` failed), while every attach after 13+ min idle worked. The boot then starts plain; the guard attaches by itself once the card has settled (stops rank 0, attach, helper, starts rank 0: one pair restart), at most twice. A failed attach is not retried in place.
- **Guard** (`tier-s-guard`, every 20 s): writes `profile_peak` again if it ever changes; on a kernel driver alert, a missing helper or an UPS not on line power (two polls) it **degrades**: the helper is stopped, rank 0 replays the round and serves plain, nothing restarts, the card stays untouched. Telemetry every 60 s.
- **In the engine** (`TF_DS_R9700_*`): per-round deadline (5 ms) with a replay without the offload, a non-finite reply refuses the round, a sticky breaker that re-arms after `TF_DS_R9700_REARM_S` (30 s, at most 20 times), a helper heartbeat (`TF_DS_R9700_STALE_MS`), rounds above `TF_DS_R9700_ROWS` rows (16) run plain.
- **Power**: see rule 3 (`peak` or `auto`).
- **Idle helper**: the helper spins for 30 ms after the last request, then sleeps 200 µs per poll (`TF_P5_IDLE_SPIN_US`, `TF_P5_IDLE_SLEEP_US`; 0 = always spin): −3.5 W package power idle, helper CPU 99.8% → 0.3%, speed unchanged.

## Rules (each one is there because of a failure)

1. **Keep GPU processes isolated.** Apart from explicitly enabled co-tenants with their own device isolation, no GPU process outside the two isolated units may exist while the card is attached. A rank 0 that was not device-cgroup isolated (`DevicePolicy=closed`) beside an attached card hung the MES twice. This includes any watcher or fallback service that can start a GPU process (a drop-in on such a unit with `ConditionPathExists=!/run/tier-s/attached` is what `install.sh enable` writes for an optional `fn-halogen`-style unit).
2. **Detach = restart the host.** Never de-authorize the dock, unbind the driver or reset the card while anything uses the GPUs.
3. **Power setting** (`/etc/tier-s/power`, `tier-s.sh power-auto|power-peak`, read at every attach). `peak` (the default and the known-good setting): `profile_peak`, ASPM off and `power/control=on` on the path; the card draws 126–148 W idle or busy. `auto`: the card's own power management (default DPM, runtime PM, ASPM policy untouched): idle 7 W, 25–30 W under light load, decode 2–3% slower than `peak` (code 72.2 vs 74.5 tok/s), replies and prefill unchanged, no trips. `auto` ran 1.7 h with idle-to-load transitions (LINE traffic plus probes) without any driver alert, hang or trip; drm/amd #5100/#5909 report hangs in this state on a non-isolated setup, so keep a watchdog that can power-cycle the host and flips the setting back to `peak` after a hang. A power cap does not help: this card's `power1_cap` range is 210–300 W.
4. Packaged firmware only (the guard refuses another MES version).
5. Never `amdgpu.cg_mask=0`.
6. **Never start a rank with an empty or new prompt-cache directory in production** (`TF_DS_PROMPT_DISK_DIR`; `rank.sh` takes its parent from a `prefix-root` file). At start the two ranks reconcile their kept prompt states and each drops what the other does not have: one rank started on a fresh directory (for a test arm) made the other drop all of its states, and the next start with the real directory dropped that side's too (74 states gone; every conversation ran from 0 once). To move the directory, stop the pair and move the files; for a test that needs prompts to run from 0, use prompts never sent before.
7. **`TF_DS_COLL_TIME` needs eager rounds**: the production build with graphs refuses to load with it (`CollTimeNeedsEagerRounds`) and the unit restart-loops. Measure collectives on a pair started without graphs, never on the serving one.
8. **Build every engine for the pair in the same directory.** The kit manifest's sha is part of the prompt cache's identity and the hand-written kernel objects' bytes depend on the build directory's path: the same commit built in two directories gives two kits, hence an empty prompt cache after the swap.
9. **Check the host's free memory before a compile on the rank 0 host.** A full engine compile takes about 4 GiB beside a model that leaves a few; a memory cap on the build container limits the build, not the dip.

10. **Replace the helper's file by a rename, never by a copy onto it** (`cp new helper.new && mv helper.new helper`): a copy onto the running helper's executable fails ("text file busy") and leaves a half-done swap. `tier-s.sh` waits for the READY line of the helper's current start, not for one earlier in the boot's journal.
11. **A reply that an offload trip interrupts differs from the Tier S reference** (the rounds after the trip run plain for the re-arm time): compare reply bytes only between runs without a trip.

## Settings `rank.sh` reads from files in `$TIER_S_DIR` (none = the build's defaults)

| file | rank | setting |
|---|---|---|
| `keep-grain` (a number) | both, the same | `TF_DS_KEEP_GRAIN`: a prompt pass also keeps a state at a multiple of N rows (256 measured: the next turn of a 50K-token conversation 1.6–2.5 s → 1.4–1.6 s, prefill unchanged; 128 and 64 gave no more) |
| `embed-link` | both, the same | `TF_DS_EMBED_LINK=1` (only rank 0 keeps the embedding table) |
| `graphs-max` (a number) | each its own | `TF_DS_GRAPHS_MAX` |
| `prefix-root` (a path) | each its own | the parent of the prompt-cache directory (see rule 6) |
| `engram-dir` (a path) | each its own | the Engram tables elsewhere; keep the directory's name (a symlink of the same name does), the prompt cache's identity has it |
| `engram-readers` (a number), `engram-early` | each its own | `TF_DS_ENGRAM_READERS`, `TF_DS_ENGRAM_EARLY=1` when the continuous prefetch ring is disabled (`TF_DS_ENGRAM_PREFETCH=0`) (measured: no gain on never-seen 11K / 22K / 50K-token prompts, bytes identical; off) |
| `draft-experts` | both, the same | `TF_DS_DRAFT_EXPERTS=r9700`: no rank loads the DSpark drafter's expert tables; the helper computes each drafter stage's whole MoE (needs the helper started with `TF_P5_DRAFTER_PACK`, a file made by `helper/stage_draft.py`, and `helper/build.sh`'s `drx-*.hsaco`). Measured: 3.2 GiB less GPU memory on each rank, replies byte-identical, prompt cache kept, prefill not slower. Drafted single-stream decode cost: 2–3 % (about 1.3 ms a round) with the first helper; 1.3–1.5 % after the drafter stage went from 7 launches to 5; −0.65 % (code) / −0.81 % (prose), within run-to-run noise, with the stage's own work moved into the wait and the helper's armed head (`TF_P5_DRX_ARM=1` in the helper's environment, see `helper/README.md`). Without a usable helper or while the breaker is tripped, the pair drafts nothing (single-stream decode about 30 instead of 74 tok/s). Off by default |
| `head-argmax` | both, the same | First line overrides `HEAD_ARGMAX` in the serve config (`0`, `1`, `check`, or empty for OFF). See [greedy head parity](../../../docs/TUNING.md#greedy-decode-head-exchange). |
| `sampled-head` | both, the same | First line overrides `SAMPLED_HEAD`. Empty omits `TF_DS_SAMPLED_HEAD`, `0` logs the full-logit baseline for sampling, `1` enables [sampled candidate exchange](../../../docs/TUNING.md#sampled-decode-head-exchange). |
| `tail-live` | both, the same | Requests experimental [P14 prefill](tail/README.md#run-and-compare) with `TF_DS_TAIL_LIVE=1`. Only rank 0 gets `TF_DS_TAIL_SOCKET`. The marker leaves `TF_DS_TAIL_LIMIT` unset. |
| `logits-sha`, `coll-time` | rank 0 | test gates (`TF_DS_LOGITS_SHA=1`; `TF_DS_COLL_TIME=1`, see rule 7) |
| `engine-cpus` (a CPU list, `taskset -c` syntax) | each its own | replaces the conf's `ENGINE_CPUS` for this rank. On the helper's machine, leave out the helper's CPU: an engine thread on it delays the helper's poll, and a late reply trips the offload's deadline. Pin the machine's other busy services off that CPU as well (e.g. `systemctl set-property <unit> AllowedCPUs=...`) |
| `link-threads`, `prompt-wait` (`spin`, `mwaitx` or `block`) | each its own | for builds that have them: `TF_COLL_LINK_THREADS=1`, `TF_COLL_PROMPT_WAIT`; other builds ignore the variables |
| `copy-corpus` (a number of tokens), `copy-no-head`, `tokenizer-thread`, `models-capabilities` | rank 0 | for builds that have them: `TENSORFOLD_COPY_CORPUS`, `TF_LANES_COPY_NO_HEAD=1`, `TF_TOKENIZER_THREAD=1`, `TENSORFOLD_MODELS_CAPABILITIES=1` |

For decode rounds between prompt slices, set `FILL_ROUNDS_AUTO=1` in the serve config. Rank 0 then gets
`TF_FILL_ROUNDS_AUTO=1` and, if set, `FILL_ROUNDS_STREAM` as `TF_FILL_ROUNDS_STREAM` (1–8 rounds per decoding
stream, default 3, capped at 8 rounds total). With AUTO off it runs one round.

In [dual-model mode](../../../docs/UNCENSORED.md#serving-the-base-and-edited-models-together) (`TF_DS_BASE_MODEL`),
the engine disables helpers unless `TF_DS_OU_ACCEL=1` allows them for edited requests only. The stock
`rank.sh` passes neither of those two variables through `env -i`.

The unit's environment may also set `TF_DS_R9700_ROWS`, `_REARM_S`, `_REARM_MAX`, `_STALE_MS`, `_GRACE_S`, `_GRACE_US` and `_WARMUP_US` for rank 0; `rank.sh` passes the ones that are set (builds without a setting ignore it).

### Rank 0 shutdown grace

Rank 0 shares one deadline across request drain and engine close after SIGTERM or SIGINT. The default is
5 seconds. `TENSORFOLD_SHUTDOWN_GRACE_S` accepts whole seconds from 1 to 35 without leading zeros.
Unset or empty leaves the variable out of the binary's environment. Rank 1 and the helper do not use it.

- **Standard launcher.** Set `TENSORFOLD_SHUTDOWN_GRACE_S=15` in the rank 0 launch environment for both
  `serve-rank0.sh check` and `start`. Keep it strictly below `STOP_TIMEOUT_S`. For `first_light.sh`, put the
  assignment in the identical serve config on both hosts. The SSH command does not forward the caller's environment.
- **Tier S.** Make sure the deployed `serve_lib.sh` is updated and render and stage the updated unit as in setup.
  Add `TENSORFOLD_SHUTDOWN_GRACE_S=15` to the optional `/etc/tier-s/rank0.env`. Podman imports it by name
  at service start. The Podman stop limit stays at 40 seconds and the unit's `TimeoutStopSec` stays at 70.

Apply the change at the next planned pair restart. To roll back, remove just that assignment or unset the
variable and restart the pair in a maintenance window. Editing `rank0.env` alone needs no unit regeneration.

### Optional co-tenancy (rank 0 only)

`TF_DS_R9700_REARM_WINDOW_S=3600` applies `TF_DS_R9700_REARM_MAX` (default 20) to successful re-arms in the preceding hour. Each credit returns separately at expiry. An unset or zero window retains the lifetime policy. `_REARM_MAX=0` or `_REARM_S=0` still disables re-arming. Readiness refusals and voluntary yields spend nothing. A full window defers recovery until the oldest success expires and a verify boundary finds the helper ready. Existing cooldown, fast drafter eligibility and slab ownership checks still apply.

`TF_DS_R9700_YIELD_DIR` names a shared local directory. No setting means no directory probes. Use a directory on the same Linux host and monotonic clock, mounted read-only for rank 0 and writable for approved holders, not a bind mount of an individual file. `cotenant_lease.py` provides `with lease(directory, name, seconds=duration) as renew:`. Cover model load and actual work, not idle residency; call `renew()` before expiration during longer jobs. Choose the duration at the caller. Each invocation uses its own filename, even for identical names. The engine has no service list.

An active lease is a regular `*.lease` file with a live exclusive `flock` and an eight-byte little-endian unsigned `CLOCK_MONOTONIC` expiry in nanoseconds. Write or renew with one positional write at offset zero. Unlink only your file and close its non-inherited descriptor on exit. An unlocked orphan or expired lease does not count; a holder in a separate PID namespace needs no host PID access. Do not pass the descriptor to children. Use a shared group and readable files. Rank 0 never removes entries. A missing directory is logged and treated as idle.

One or more live leases suppress remote draft proposals, send the existing plain-round control to the follower, and defer breaker recovery without spending credit. In-flight operations finish under the original fault handling; this is cooperative scheduling, not preemption. P14 drains pending replies, discards an unsent staged prefix if necessary and completes that prompt on TP2. Only a fresh eligible prompt can start the next P14 generation. Busy startup skips rank warm-up requests, not the helper boot handshake. A lease cannot clear a real trip. The shared-expert and prompt backends need not produce identical output bits across modes.

`TF_DS_R9700_FAST_DRAFT_REARM=1` opts rank 0 into trying to re-arm at the first verify boundary at least 1 s after a drafter deadline trip, instead of waiting for the normal cooldown. Early re-arm requires a fresh helper heartbeat, a ready slab header, and a successful reply with `done_seq == req_seq` for that same epoch and request. The late reply is discarded; only subsequent requests use the offload. Other trips and the normal re-arm path are unchanged, including `_REARM_S=0` and `_REARM_MAX`. Leave the setting unset to keep the default behavior.

An orphaned slab request (`done_seq != req_seq`) prevents either re-arm. Restarting just the helper can report `READY` without completing that request. Use the existing Tier S `recycle` for an orphan; do not replace a live slab or edit sequence words.

## Rollback (no card)

1. If the card is attached or `/run/tier-s/attached` exists, run `/usr/local/libexec/tier-s/tier-s.sh off` on rank 0 and check that it succeeds. This changes the next boot only. Have the operator restart that host in a maintenance window to detach the card. Never delete the latch or drop-ins by hand.
2. On a clean no-card boot, run `install.sh disable` with the matching staged `tier-s.sh`. Its `check-no-card` requires an absent latch and a successful empty PCI probe before and after stopping the Tier S units. Each stop must succeed and report `inactive`. Only then does the installer set mode off, disable the system units, remove the Tier S user-unit interlocks and re-enable the old user units. Repeating `disable` on a clean host is safe.
3. On any failure, leave the old units off and investigate. A failed probe or unconfirmed stop sets the latch for the rest of the boot. Do not retry a failed GPU stop. After a successful rollback, remove the rank 1 drop-in and start the old rank units. The engine and `serve.conf` are unchanged.
