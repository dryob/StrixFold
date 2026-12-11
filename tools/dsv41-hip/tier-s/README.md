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
| `tier-s.sh` | root, rank 0 host | `boot`, `guard`, `recycle`, `status`, `on`, `off` (and the unit helpers `helper-pre`, `rank0-pre`, `rank0-stop`) |
| `r9-pin.sh` | root | pins the card at `profile_peak` and keeps its PCIe path out of runtime PM |
| `ups.py` | root | read-only NUT query (optional) |
| `rank.sh` | the ranks' containers | launches one rank with the safety build, mode `r9` |
| `rank1-drop-in.conf`, `rank1-stop.sh` | rank 1 host (user unit) | makes the unit that starts rank 1 run `rank.sh 1 r9` |
| `helper/` | build once | `helper.hip`, `slab.h`, `build.sh` (builds the helper and its `.hsaco` kernels from this repo's kernel sources) |

The scripts contain no host name, address, path or service name: everything comes from the env file, and the names of further units or containers that may hold a GPU process beside the attached card come from `/etc/tier-s/gpu-allow` (local to the machine, optional, one name a line, `#` comments; without it `tier-s.sh rank0-pre` accepts only the helper's and rank 0's units). `install.sh render /tmp/units` shows the exact units without touching the system.

## Setup (once)

1. Build the engine (`tools/dsv41-hip/zig_build.sh native-hip …`) for **both** ranks and put the result in `$TIER_S_DIR/bin` (`tf-dsv41-lanes`, `tensorfold-native`) and `$TIER_S_DIR/kit` (the kernel kit), on both hosts. Both ranks must carry the same build: the handshake compares the kit manifest.
2. Build the helper: `helper/build.sh OUTDIR` inside the container the ranks run in; copy `OUTDIR/helper` and the `*.hsaco` to `$TIER_S_DIR/run/` on the rank 0 host. Prepare `weights.bin` (the shared experts) in `$TIER_S_WEIGHTS_DIR`.
3. Rank 0 host, as root: copy `tier-s.env.example` to `/etc/tier-s/tier-s.env`, fill it in; copy `rank.sh`, `install.sh`, `tier-s.sh`, `r9-pin.sh`, `ups.py` to `$TIER_S_DIR/ops/` (`rank.sh` also to `$TIER_S_DIR/`); `install.sh stage`; `install.sh enable`; reboot (or `systemctl start tier-s-boot tier-s-rank0`).
4. Rank 1 host: copy `rank.sh`, `rank1-stop.sh` to `$TIER_S_DIR/`; install `rank1-drop-in.conf` as `~/.config/systemd/user/<rank1 unit>.service.d/50-tier-s.conf`; `systemctl --user daemon-reload`; restart the unit.
5. `tier-s.sh status` on the rank 0 host.

You also need the attach primitive (`TIER_S_ATTACH`, default `/usr/local/sbin/r9700-attach.sh`): a fail-closed script that authorizes the dock, resizes BAR0 to 32 GiB and probes amdgpu, refusing while a non-isolated GPU process exists. It is host-specific (dock UUID) and not part of this directory.

## What it does

- **Boot** (`tier-s-boot`, before rank 0): attach the card, pin `profile_peak` and `power/control=on` on the whole PCIe path, check ASPM is off on the path, the MES firmware is the tested one, no driver alert is in the kernel log, then start the isolated helper unit and wait for `READY`. Any failure: no helper, rank 0 still starts and serves **plain** (the same build with the offload off: production's bytes).
- **Settle rule**: a card that Linux used less than `TIER_S_SETTLE` (13 min) ago is not attached at boot: an attach 30 s after a restart left the card without a driver (MES `SET_HW_RSRC` failed), while every attach after 13+ min idle worked. The boot then starts plain; the guard attaches by itself once the card has settled (stops rank 0, attach, helper, starts rank 0: one pair restart), at most twice. A failed attach is not retried in place.
- **Guard** (`tier-s-guard`, every 20 s): writes `profile_peak` again if it ever changes; on a kernel driver alert, a missing helper or an UPS not on line power (two polls) it **degrades**: the helper is stopped, rank 0 replays the round and serves plain, nothing restarts, the card stays untouched. Telemetry every 60 s.
- **In the engine** (`TF_DS_R9700_*`): per-round deadline (5 ms) with a replay without the offload, a non-finite reply refuses the round, a sticky breaker that re-arms after `TF_DS_R9700_REARM_S` (30 s, at most 20 times), a helper heartbeat (`TF_DS_R9700_STALE_MS`), rounds above `TF_DS_R9700_ROWS` rows (16) run plain.
- **Power**: see rule 3 (`peak` or `auto`).
- **Idle helper**: the helper spins for 30 ms after the last request, then sleeps 200 µs per poll (`TF_P5_IDLE_SPIN_US`, `TF_P5_IDLE_SLEEP_US`; 0 = always spin): −3.5 W package power idle, helper CPU 99.8% → 0.3%, speed unchanged.

## Rules (each one is there because of a failure)

1. **No GPU process outside the two isolated units may exist while the card is attached.** A rank 0 that was not device-cgroup isolated (`DevicePolicy=closed`) beside an attached card hung the MES twice. This includes any watcher or fallback service that can start a GPU process (a drop-in on such a unit with `ConditionPathExists=!/run/tier-s/attached` is what `install.sh enable` writes for an optional `fn-halogen`-style unit).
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
| `engram-readers` (a number), `engram-early` | each its own | `TF_DS_ENGRAM_READERS`, `TF_DS_ENGRAM_EARLY=1` (measured: no gain on never-seen 11K / 22K / 50K-token prompts, bytes identical; off) |
| `draft-experts` | both, the same | `TF_DS_DRAFT_EXPERTS=r9700`: no rank loads the DSpark drafter's expert tables; the helper computes each drafter stage's whole MoE (needs the helper started with `TF_P5_DRAFTER_PACK`, a file made by `helper/stage_draft.py`, and `helper/build.sh`'s `drx-*.hsaco`). Measured: 3.2 GiB less GPU memory on each rank, replies byte-identical, prompt cache kept, prefill not slower. Drafted single-stream decode cost: 2–3 % (about 1.3 ms a round) with the first helper; 1.3–1.5 % after the drafter stage went from 7 launches to 5; −0.65 % (code) / −0.81 % (prose), within run-to-run noise, with the stage's own work moved into the wait and the helper's armed head (`TF_P5_DRX_ARM=1` in the helper's environment, see `helper/README.md`). Without a usable helper, and for 30 s after every offload trip, the pair drafts nothing (single-stream decode about 30 instead of 74 tok/s). Off by default |
| `head-argmax` | both, the same | First line overrides `HEAD_ARGMAX` in the serve config (`0`, `1`, `check`, or empty for OFF). See [greedy head parity](../../../docs/TUNING.md#greedy-decode-head-exchange). |
| `logits-sha`, `coll-time` | rank 0 | test gates (`TF_DS_LOGITS_SHA=1`; `TF_DS_COLL_TIME=1`, see rule 7) |
| `engine-cpus` (a CPU list, `taskset -c` syntax) | each its own | replaces the conf's `ENGINE_CPUS` for this rank. On the helper's machine, leave out the helper's CPU: an engine thread on it delays the helper's poll, and a late reply trips the offload's deadline. Pin the machine's other busy services off that CPU as well (e.g. `systemctl set-property <unit> AllowedCPUs=...`) |
| `load-ring`, `link-threads`, `prompt-wait` (`spin`, `mwaitx` or `block`) | each its own | for builds that have them: `TF_DS_LOAD_RING=1`, `TF_COLL_LINK_THREADS=1`, `TF_COLL_PROMPT_WAIT`; other builds ignore the variables |
| `copy-corpus` (a number of tokens), `copy-no-head`, `fill-rounds` (a number), `tokenizer-thread`, `models-capabilities` | rank 0 | for builds that have them: `TENSORFOLD_COPY_CORPUS`, `TF_LANES_COPY_NO_HEAD=1`, `TF_FILL_ROUNDS`, `TF_TOKENIZER_THREAD=1`, `TENSORFOLD_MODELS_CAPABILITIES=1` |

The unit's environment may also set `TF_DS_R9700_ROWS`, `_REARM_S`, `_REARM_MAX`, `_STALE_MS`, `_GRACE_S`, `_GRACE_US` and `_WARMUP_US` for rank 0; `rank.sh` passes the ones that are set (builds without the setting ignore it).

## Isolated W61 candidate launcher

`rank-candidate.sh` is a manual entry point, not a replacement for `rank.sh` or an install/unit input. Stage it beside the candidate `serve_lib.sh`, `bin/` and `kit/gfx1151/dsv41/`, outside the live trees. Run only during an authorized window with **both production ranks stopped**, using the existing rank container, device and CPU policy:

```sh
bash "$candidate/rank-candidate.sh" "$rank" r9 "$http_port" "$tp_port" "$tp_data_port" "$state_root"
```

Use the same three explicit ports on both ranks. HTTP binds only to loopback on rank 0; the TP addresses and stripes come from the original config, with alternate control and data ports. The data base reserves offsets 0–9. The launcher reads the existing config, model resources and baseline host settings in their original locations and retains the live rank's working directory. It never installs files or changes units.

Each state's absolute root must be an owned `0700` directory on a separate path visible to the rank. Keep its `<state_root>/rank0` or `<state_root>/rank1` private and free of live cache links. The candidate can start cold; compare A/B arms at like cache state. Reuse the same candidate root if retaining candidate cache data. Never move or copy rollback cache state into it.

The only W61 feature inputs are `head-argmax` (`0`, `check`, `1` on its first line; pair the same setting on both hosts), `split-blas-ws` and `prefill-share-indexer` (presence flags), under the corresponding rank's candidate directory. All default off; live copies and inherited feature environment values are ignored. For a host-only check with synthetic fixtures and no engine, run `python3 tools/dsv41-hip/tier-s/test_rank_candidate.py -v` from the repo root.

### Cand6 offline A/B

From the repo root (thresholds are examples; agree and freeze them **before** collecting samples):

```sh
ab=tools/dsv41-hip/tier-s/cand6_ab.py
python3 "$ab" plan --ttft-margin-pct 2 --decode-gain-pct 2 > plan.json
python3 "$ab" request 20k > request-20k.json
python3 "$ab" request 75k > request-75k.json
python3 "$ab" evaluate plan.json runs.jsonl > report.json
python3 tools/dsv41-hip/tier-s/test_cand6_ab.py -v
```

The helper does not make requests or start services. Use only the already-staged cand6 (`2212441`, kit `bf2d1482`); verify its `SHA256SUMS` for both binaries/kit and the pinned launcher digest on both nodes using the established ops preflight. Keep the preflight/receipts and journals with the evidence. Follow the existing cold/supervised stop, readiness and restore contract (including quiet/rush/UPS, traffic routing, identical topology/power and helper health); the old `qual-w61-cand6.sh` arm loops and old `w61-qual-bench.py` request mix are **not** this schedule.

Each `boots` entry is one fresh supervised pair startup with its own isolated, empty rank state roots, even at same-arm boundaries: three adjacent OFF/ON pairs per flag (`AB`, `BA`, `AB`), no shared OFF controls. Use each rank's exact `rank_files` map, only one switch in ON, none in OFF. After identical readiness with only built-in startup warm-up, issue exactly the two serial requests in the boot's `case_order`; the arm order and length order reverse across pairs, never within a pair. No other inference before or between them. Use the exact request-body bytes emitted above (greedy, fixed seed, draft off, 64 completion tokens). The 20K prompt text matches a prior 20,696-token observation; 75K is an estimate accepted only at 73,500–76,500 **actual** reported prompt tokens, exactly equal within each pair. If calibration lands outside the range, do not stretch the range or edit prompts mid-matrix. Preflight token counts or recalibrate offline before starting; don't count calibration requests.

One JSON object per line in `runs.jsonl`, in **actual boot order**. Keep the raw sources; the evaluator checks normalized records, not hardware or journal authenticity:

| Field | Record from the supervised run |
|---|---|
| `run_id`, `rank_files`, `stage`, `stage_verified` | Run ID from the plan; observed per-rank feature file names and literal contents; stage identity as in the plan and `true` only after successful checksum checks on both nodes. |
| `invocation_ids`, `config_sha256` | Two actual systemd invocation IDs in rank order (32 hex each, captured before stop; not request IDs, PIDs or OS boot IDs). SHA-256 of a stable snapshot of both effective rank configurations and common load/launch settings, excluding only the tested switches and per-boot isolated paths/IDs. Keep the snapshot with the journals. |
| `startup_only_warmup`, `diagnostics`, `clean_stop` | `true`, `false`, `true` from the actual run. No HEAD `check`, full logits, tracing or phase/collective timers in any timed arm. `clean_stop` also requires normal pair shutdown and no trips, fallback, mismatches or health failures. |
| `runs` | Two objects in request order: `case`, SHA-256 of the exact UTF-8 prompt text (`prompt_sha256`) and transmitted request body (`request_sha256`), `seed`, `done` (`true` only on SSE `[DONE]`), `sha256` of the response, `finish`, `prompt_tokens`, `completion_tokens`, `total_tokens`, `cached_tokens` and `reasoning_tokens` from final stream usage, plus `ttft` and `span` in seconds. As in the existing benchmark, hash nonempty UTF-8 `reasoning_content` then `content` per SSE delta, in stream order. With a monotonic clock, `ttft` runs from request start to first nonempty text delta and `span` from first to last. Never substitute zero for missing `prompt_tokens_details.cached_tokens`; use `completion_tokens_details.reasoning_tokens` for reasoning usage. |
| `head_fast` | Fast HEAD only: passive journal records with integer `rank`, `rows`, `pairs_bytes`, `full_bytes`, and string `mode` from both ranks (`argmax`, `8 × rows`, `0` full bytes). Use an empty array for the other arms. Diagnostic-only runs cannot fill timed slots. |
| `rank1_arena_used_bytes`, `split_cases` | Both BLAS/indexer arms: rank-1 `arena_used` at load (not reserved or physical memory); cases with confirmed split-prefill in order. Verify matched effective split and zip settings for both lengths, including large-context split; confirm the path from effective configuration and chunk behavior, not just prompt length. Preserve path evidence separately if it requires diagnostics. |

Budget from the prior cand6 OFF record: 49.4 s load + prompt tokens / (20,696 / 15.6619 s) + two decode spans extrapolated from the old drafts-OFF stream. Approximately **2 min/boot, 4 min/pair, 38 min/matrix**, before stop/readiness overhead, guards and restore; no 75K timing was measured. One pair is a possible bounded window, not a guarantee: the two requests alone project to ~76 s, near the existing 78 s benchmark cap, and ~57 s for 75K prefill risks the old client's 55 s socket-read timeout if the stream is silent. Keep the 380 s work / 220 s restore split, 120 s pre-start admission check and 10 min serving stop-loss; hold if the workload cannot fit, don't widen limits. Z13 `fn-halogen` and `ds41-rank1` conflict: use nine separately bounded two-boot windows, restoring production after each. Do not batch the matrix or reuse an incomplete pair.

Evaluation rejects incomplete, reordered, reused-invocation, cache-hit or parity-mismatched results. It reports each flag and length separately: ON-minus-OFF TTFT and decode throughput deltas, min/median/max and OFF range relative to the OFF median. TTFT is end-to-end first text, not kernel prefill time. Neutrality requires **all** absolute paired TTFT deltas and the OFF spread to fit the predeclared margin; large variation stays on hold. HEAD requires each decode gain to exceed both its threshold and OFF spread at both lengths. BLAS/indexer require paired rank-1 arena savings at least the documented 32 MiB / 339,746,816 bytes respectively, beyond OFF variation. These are conservative review criteria, not statistical equivalence, rank-0/physical memory claims, or permission to ship; review each flag independently. Exit 0 means a complete report was produced, not that any flag passed.

#### Single-pair collector (operator boundary)

`cand6_collect.py` uses Linux Python 3.9+ and does not start or stop anything. Do not call the old launcher script unchanged: its arm loop and benchmark are different. The minimum parent-owned adapter retains its staged `rank-candidate.sh` shim and existing safety/restore hooks, selects the two exact plan slots (OFF → `off`; ON → `fast`, `blas`, or `index`), uses new isolated state for each, and replaces only its benchmark call with the `measure` command below on rank 0. On any failure, retain the window directory, stop/restore through the existing hooks and do not start another boot. Take the following receipts from actual observations (keep the underlying preflight, supervisor and health output beside them):

| Path under `OUT` | Operator-supplied evidence |
| --- | --- |
| `window.json` | `pair` (two ordered `run_id`s), `plan_sha256` of the exact plan file, `synthetic: false`, observed `stage` and `stage_verified: true` after both checksum checks; `keepalive_s` and `keepalive_config_sha256` from the **exact** staged rank-0 launcher config and staged `serve_lib.sh` forwarding preflight, not the repository template or production service's env. `clock_boot_id` is rank 0's `/proc/sys/kernel/random/boot_id`; `start_monotonic`, `work_deadline`, `restore_deadline` are absolute seconds in the collector host's same `CLOCK_MONOTONIC` time namespace. Record the start immediately before the production stop; do not derive a fresh deadline at each boot or pass the control host's clock. |
| `<run_id>/ready.json`, `<run_id>/effective-common.json` | Once ready without inference: `run_id`, observed `rank_files`, both `invocation_ids`, `startup_only_warmup: true`, `diagnostics: false`, `ready_monotonic`, SHA-256 `config_sha256` of the normalized effective common snapshot as described above, plus `rank0_config_sha256` (`TF_DS_CONF`) and effective `keepalive_s` (`TENSORFOLD_SSE_KEEPALIVE`), matching the preflight. Keep the same common snapshot bytes across the entire matrix. |
| `<run_id>/stop.json`, `<run_id>/rank{0,1}.journal.jsonl` | After supervised stop and clean-exit checks: `invocation_ids`, `clean_stop: true`, `stopped_monotonic`. Export invocation-scoped `journalctl -o json` from the actual units (including the rank-1 user journal), retaining `MESSAGE` and `_SYSTEMD_INVOCATION_ID` or `_SYSTEMD_USER_INVOCATION_ID`; reject if the rank's invocation cannot be bound. Do not substitute the old timestamp-filtered `-o cat` files. |
| `restore.json` | `production_healthy: true`, `restored_monotonic` only after the original launchers, rank pair, routing and health are back through the existing restore hooks. |
| `<run_id>/split.json`, `<run_id>/split.evidence` | Required for BLAS/indexer only: actual split/zip path evidence bound to both cases, `invocation_ids`, the two `journal_sha256` values in rank order, corresponding matched `pass_steps`, confirmed `split_cases` in request order, and `evidence_sha256` of the retained path evidence. Passive prompt-pass records report a pass, not its chunk branch; absent defensible evidence, hold those pairs. Diagnostic runs do not fill timed slots. |

Reuse `request-20k.json` and `request-75k.json` above byte-for-byte as `REQ/20k.json` and `REQ/75k.json`. From the rank-0 clock, choose `MEASURE_END` no later than `min(ready_monotonic + 78, work_deadline - 25)` (or any earlier deadline from the operator's existing timeout). Do not round upward. Invoke once per boot, passing the same `FIRST` and `SECOND` both times; run `finalize` only after restoration, optionally off-host using the retained artifacts.

```sh
collector=tools/dsv41-hip/tier-s/cand6_collect.py
python3 "$collector" measure "$PLAN" "$OUT" "$FIRST" "$SECOND" "$RUN_ID" "$REQ" --measure-deadline "$MEASURE_END"
python3 "$collector" finalize "$PLAN" "$OUT" "$FIRST" "$SECOND"
```

The socket idle timeout stays 55 s, including during 75K prefill; SSE comments do not start TTFT and never extend the wall deadline. `measurement.jsonl` is exclusive-create and retains completed cases and a failure marker even on a deadline or bad usage. Successful `finalize` writes `OUT/records.jsonl`, exactly two evaluator-compatible rows, with hashes linking the raw journals, measurements and receipts. Concatenate only real finalized pairs in canonical order; never mix `synthetic: true` rows from the CPU fixture into qualification.

Source preflight for engine `2212441`: `server/server.zig:211–217` and `server/chat.zig:215–224` make both planned requests greedy and draft-disabled. `families/dsv41/lanes.zig:1371–1425` and `model.zig:93–100` do not gate compact **decode** HEAD on prompt length; ON is eligible at both 20K and 75K with an unconstrained round and no full-logit diagnostics. This is not a claim about prefill HEAD or observed 75K behavior. `model.zig:1637–1651` logs first payload by width/mode and every hundred calls without tracing; the historical fast journal confirms the format, not the measured path for these two requests. The collector retains boot-level payload observations and does not turn those sparse counters into per-request proof. `model.zig:1159–1173` selects `fillSplit` using effective split settings and actual chunk/replay bounds; the older prompt-pass lines alone cannot identify that branch.

Focused CPU fixture: `python3 tools/dsv41-hip/tier-s/test_cand6_collect.py -v`.

#### One HEAD pair per window: parent ops adapter

`python3 -B tools/dsv41-hip/tier-s/cand6_head_pair.py SITE.json PLAN REQ NEW_OUT [--pair PAIR_ID]` runs exactly one canonical HEAD pair in the plan's boot and request order. The default is `head-r1` (OFF → fast, 20K → 75K); select `head-r2` (fast → OFF, 75K → 20K) or `head-r3` (OFF → fast, 20K → 75K) in a separate invocation with a new output directory. Each invocation owns one `speedrun.sh` window; do not nest another gate around it or invoke its worker directly. Use only in a separately authorized ops window. It retains each run's scratch/evidence roots for inspection, leaves the staged artifacts/configs/units alone, and never changes the retired FN stack. The adapter checks both launchers against backup, the artifact pins and staged manifests, candidate port availability, both installed supervisor entries, and the keepalive through the pinned staged library. It uses the original stop/start order, atomic launcher replacement/restoration, power and watchdog hold, and publishes `records.jsonl` only after the existing collector gate and production/routing read-back. One pair alone is not a performance verdict.

`SITE.json` is trusted local ops wiring (keep it out of Git); commands are argv arrays except the per-host health snippets. Set:

- `gate`: the existing `speedrun.sh` command prefix (the adapter sets `SPEED_LOG`, `UPSWATCH_LOG`, `OUTAGE_MIN=10`, `QUIET_MIN=3`). `route_restored`: local read-back command verifying the original routing after the outer gate exits; zero means restored. It must also verify an unchanged route if the gate never opened.
- `root0`: existing rank-0 root helper command accepting a Bash script on stdin; `power0`: existing remote power-command prefix, called through that helper with `peak` or `auto`. `hold`: absolute local watchdog hold path. `control_port`, `data_port`: existing isolated TP ports; the collector fixes HTTP to `127.0.0.1:18870`.
- `hosts`: exactly two entries in rank order. Each `remote` argv prefix accepts one shell command argument and passes stdin unmodified (batch/noninteractive SSH with keepalives). `unit` is the installed rank service (rank 1 uses the user manager); `stage`, `live`, `backup`, `config`, `launch_cwd`, `scratch` are absolute per-rank paths. `config` and `launch_cwd` are the exact config and deploy working directory read/used by staged `rank-candidate.sh`; `scratch` must be an existing writable directory on the same host, visible inside its existing Podman mounts and outside staging, deployment and live/cache trees. The remote user must be the rank engine user with permission to inspect its host `/proc` and unit journals. `health` is the existing production health check (on rank 0 include helper, production HTTP and companion HTTP); `helper_health` is the during-candidate check (helper and companion health, no candidate inference; use `:` only on a host without additional checks).

A failed receipt/check prevents the next slot or publication. Inspect `window.log`, retained receipts and command stderr; exit 90 means restoration could not be proven. `rankN.effective.txt` retains raw supervisor properties; `effective-common.json` omits only the invocation-specific execution metadata from `ExecStart` and `ExecStop`, keeping the configured command and options. CPU-only smoke with fake ops commands and real collector/SSE (all three HEAD pairs and one injected cache failure): `python3 -B tools/dsv41-hip/tier-s/test_cand6_head_pair.py -v`.

## Rollback (no card)

`install.sh disable` on the rank 0 host (turns the units off, re-enables the old user units), remove the rank 1 drop-in, restart the rank 0 host (the card leaves the bus), start the old rank units. The engine and the conf (`serve.conf`) were never changed by this kit.
