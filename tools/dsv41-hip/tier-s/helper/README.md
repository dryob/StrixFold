# Tier S helper: notes

## Settings (environment of the helper unit)

| setting | default | effect |
|---|---|---|
| `TF_P5_DRAFTER_PACK` | unset | path of the `TFP5DX01` pack (`stage_draft.py`): also serve layers 40-42, the drafter stages' MoE |
| `TF_P5_DRX_REPLY` | `direct` | `direct`: the drafter reply rows are written into the slab by the experts' combine; `copy`: through device rows and a copy (the first version) |
| `TF_P5_IDLE_SPIN_US` / `TF_P5_IDLE_SLEEP_US` | 30000 / 200 | the poll spins this long after a request, then sleeps this long between polls |
| `TF_P5_IDLE_SPIN_DRAFT_US` | 500000 | after a drafter request the poll does not sleep for this long (0: as the shared requests) |
| `TF_P5_STATS_EVERY` | 0 (off) | print the `STATS` block every N requests (also printed on SIGTERM / SIGINT) |
| `TF_P5_DRX_ARM` | 0 | 1: the armed head (below) |
| `TF_P5_DRX_PUBLISH` | 0 | drafter reply publication: 0 one system release on `done_seq`; 1 an agent fence only (slab must be uncached on the GPU); 2 the earlier system fence + two releases |
| `TF_P5_DRX_ACQUIRE` | 1 | drafter rows in: 1 one system acquire a block; 0 relaxed system-scope loads; 2 one acquire a lane (earlier) |
| `TF_P5_DRX_SKG` | 4 | gate / up K splits of the drafter experts (a divisor of 80: 4, 5, 8, 10, 16, 20) |
| `TF_P5_DRX_K2` | `2_16` | grouped_cp instance: `2_16` or `8_12` (the pack's exact K2 set; refused at load if an expert is outside) |
| `TF_P5_DRX_STAMPS` | 0 | 1: two more stamp kernels (experts split into prep / gate_up / down); `off`: no GPU stamps at all |
| `TF_P5_DRX_ROUTED_ONLY` | 0 | 1: layers 43-45 = stage j's 3 routed experts only (no shared slot), for an engine that adds the shared expert itself |

`STATS` lines: per class (`shared` = layers 0-39, `drafter` = 40-42) and rows: requests, seen-to-done mean p50 p99 max
(us), `hipGraphLaunch`'s CPU time, requests that met the sleeping poll; for the drafter also the GPU segments (mean/max
us): `in+gate`, `route`, `experts`, `publish`, `rows_in(block 0)`, `other` (host launch + dispatch + completion
observation), the distinct experts read, their trellis MB and the experts segment's effective GB/s. Since H3 also
`seen->pub` (to `done_seq` seen in the slab: what rank 0 waits for) and `tail` (from there to the completion seen),
`pre` (`seen->pub` minus the GPU span: launch + first dispatch + publication visibility), `armed` hits and, on a
separate line, the armed heads not taken.

## P14 build and device selection

`build.sh OUTDIR` builds the helper, its decode kernels and the six `p14/*.hsaco` objects by default
(`TF_BUILD_P14=1`). Use `TF_BUILD_P14=0` to skip the P14 objects. Use a fresh output directory because the
script leaves previous builds in place. Set `KERN` to use another matching DSV41 kernel source directory
for both decode and P14. Relative paths start at the directory where you invoke the build.

For P14, set `TF_P5_PREFILL_PCI` to the isolated GPU's canonical lowercase PCI address (`domain:bus:device.0`).
An unset or empty value keeps the original address. The helper reads the power level at that address and
requires the single visible HIP device to match it and be `gfx1201` before mapping the slab.
For [install.sh](../install.sh), set `TIER_S_P14_PCI` alongside `TIER_S_P14_PACK` and `TIER_S_P14_SOCKET_DIR`
to supply this override. Host device discovery and render node isolation still apply.

Only `helper serve` with a nonempty `TF_P5_PREFILL_PACK` checks the R9700's amdgpu
`power_dpm_force_performance_level` at startup. If the first token in `/etc/tier-s/power` is `auto`, the level
must be `auto`. Any other token or a missing, unreadable or empty file requires `profile_peak`. A missing or
mismatched level stops startup before HIP initialization. The helper never sets the level.

For `auto`, bind the host's `/etc/tier-s/power` read-only at the same path in the helper container. Keep the
file to one word because [tier-s.sh](../tier-s.sh) compares the full contents after stripping trailing newlines.
The installer adds the read-only bind only for an explicit `auto` policy at render or stage time.
The [manual P14 window](../tail/P14-V3-WINDOW.md) still requires peak. Its supervisor accepts
`--gpu-bdf`, `--pin-script` and `--helper-cgroup` as optional overrides. Use the same GPU address as the
helper, a trusted root-owned pin script that identifies that GPU with `show`, and the helper's cgroup directory.
The stock `r9-pin.sh` and `tier-s.sh` check the PCIe power path in domain `0000`. For a supervised window in
another domain, supply a pin script that covers its GPU, audio function and upstream bridges.

## Where a drafter stage's time goes (cadb5fd, rows 5: 642 us seen->done)

- **other 109 us** = CPU poll-to-`hipGraphLaunch` (8 us measured) + the queue's dispatch of the first kernel of a
  graph (the launch's doorbell, the CP fetching the graph's first packet, a 1024-thread x 20 block launch) + the
  gaps between the 5 kernels that stamps cannot see (each stamp is the first thread of a kernel, so a gap is inside
  the next segment) + the publication's visibility to the CPU + the completion signal's interrupt-less observation
  by `hipStreamQuery` (the graph's end-of-kernel barrier and its signal write). Only the part before the reply is on
  rank 0's path: `pre` in the new STATS; `tail` is after the reply. The armed head removes the CPU launch and the
  first dispatch from `pre`.
- **publish 59 us**: `__threadfence_system` (on gfx12 a system-scope release: the whole L2's dirty lines written
  back) followed by two more system-scope release stores, each one another writeback, plus the 2 stamp stores to host
  memory the fence has to drain first. The reply rows themselves are already in host memory or in the
  write-combining path (epi2 wrote them with plain stores to a host-registered page). `TF_P5_DRX_PUBLISH=0` keeps one
  release (formally sufficient: the rows were written by an earlier kernel of the stream); `=1` drops the system
  scope (needs an uncached mapping of the slab; confirm with `verify`, which fills `y` with NaN first).
- **experts 397 us**: the STATS field `experts 7.53` is the mean number of distinct experts a stage reads at rows 5
  (rows share routed experts; the shared expert is one of them). Bytes: a routed expert at K2 8 is 3 x 5120 x 2304 x
  8 / 16 = 17.7 MB, the shared one at K2 12 is 26.5 MB, so about 6.53 x 17.7 + 26.5 = 142 MB a stage (the next field
  of that line, `bytes_MB`, prints it), read in 397 us = about 360 GB/s, against about 640 GB/s for the R9700 (256-bit
  GDDR6 at 20 Gbps). Grids at rows 5: gate / up (places 7.5, I / 128 = 18, 2 x SKG x 1) = about 1080 programs of 4
  waves; down (7.5, D / 128 = 40, 1) = about 300 programs, with no K split (EPI 2 has no split reduction: it finishes
  each output column in its program), so down is the latency-bound half (300 x 4 waves over 64 CUs; each wave walks
  144 k tiles in order). gate / up can take a higher split: `TF_P5_DRX_SKG=8` or `10` (2160 / 2700 programs; the
  kernel then sums more partials, same arithmetic order per split). The `8_12` instance compiles a 5-case K2 switch
  and a 6 KiB instead of 8 KiB LDS ring a block, which may raise occupancy. Read `experts: prep / gate_up / down`
  (`TF_P5_DRX_STAMPS=1`) first: it says which half to attack. Changing down's split needs another kernel (EPI 2 with
  a split reduction): a kernel source change, not done.

## The armed head (TF_P5_DRX_ARM=1)

After each request the helper predicts the next one (what followed the same layer and rows last time; first guess:
the next stage, same rows). If it is a drafter request, the head graph of that layer and rows is launched at once on
the drafter's own stream: `drx_wait` (one lane polling `req_seq` over the bus about once a microsecond), then the
whole stage. When the request is published, the GPU starts it without the CPU. The CPU still sees every request:

- the predicted one: waits for the head's answer (`arm.result`) and then for its completion, as before;
- any other request: launched at once (a shared request on the shared stream, never behind the head; a drafter request
  on the drafter stream behind the head's no-op chain); the head saw another layer, rows or sequence and does nothing;
- before the poll sleeps, at shutdown, on an error, after 2 ms without an answer: cancelled, its stream waited for.

The drafter graphs have their own buffers (rows, reply staging, sequence), so a head and a shared graph never share
memory. Cost while armed: one resident wave on one CU, an 8-byte read over the bus each microsecond. A miss costs the
no-op chain (5 short launches) on the drafter stream. Expected gain on a hit: the `pre` part that is the CPU's poll and launch
and the first kernel's dispatch (`launch` 8 us measured; the dispatch is not measured yet: `pre` with and without the
head tells). The prediction learns the sequence: within a pass, stage 1 -> 2 -> 3 hit; the first stage of a pass
follows a shared request or the previous pass's stage 3 and hits when that pattern repeats.

## A routed-only request (TF_P5_DRX_ROUTED_ONLY=1)

Layers 43-45 carry stage j's 3 routed experts only: `slots = 3`, no shared slot; the reply is the routed experts'
weighted sum. On the slab ABI this is only a layer number (no new field). The engine would send layer 43 + j and add
the stage's shared expert itself (it has the shared expert's halves on both ranks, like any decoder layer's).
Card time saved: the shared expert is one more place with K2 12 (26.5 MB of ~142 MB at rows 5, about 19 % of the
experts segment: ~75 us), and it is the place that every row shares, so gate / up's widest place disappears. The
engine side then pays the shared expert locally (TP2 halves) in parallel with the card's work.

## Requests of more than 16 rows (not done: the slab ABI is v1, R = 16)

One request of up to N rows (20: 4 streams x 5; 80: 16 streams x 5) needs, on both sides at once (a new ABI number:
an old peer must refuse the slab, not misread it):

- `slab.h` (helper) and `zig/kernels/hip/dsv41/r9700.hip` + `zig/src/families/dsv41/r9700.zig` (engine): `R = N`, so
  `x` grows to N x 10 KiB and `y` to N x 20 KiB (N = 20: 0.6 MiB slab; N = 80: 2.4 MiB), the offsets and size asserts,
  `abi = 2`; the engine's `rows_max`, its `State` arrays (`n_r[rows_max]` ...: the State's size assert), the `send`
  copy (rows x 640 uint4) and `await`'s grid (a block a row: fine).
- helper: `R` drives the graph tables (`graphs[L][R]`, `dgraphs[DS][R]`: 40 x N + 3 x N graphs, captured before
  READY; at N = 80 that is 3440 graphs, about 5x today's start time and graph memory), the scratch sizes, and
  `drx_front`'s LDS (`R x 512 B`) and per-wave accumulators (`for i < R`, unrolled: at N = 80 split the rows into
  passes of 16 inside the kernel). The decode experts take any rows below 64 (`exl3_experts.exact_rows`): 80 rows is
  past it, the engine's chunk path (`exl3_experts.prompt`, the grouped_mma kernels: WMMA, not in this cut) would be
  needed, so N <= 63 is the practical bound with this kit; `members` is sized by `(R + 127) / 128 * 128` already.
  The shared-expert path (`plain` / `linear`) already passes `r` to every kernel; `glinear` runs rows in passes of 16.
- engine: `draft.zig moeRemote` sends `min(rows_max, rows_cap)` rows a request: with N >= 20 a 4-stream stage is one
  request instead of 16 + 4 (one round trip, one publish, one launch sequence less: about the cost of a 4-row request,
  ~0.3 ms a stage by the measured counters); `r9700.fits` / `TF_DS_R9700_ROWS` likewise for the shared expert.
- the deployment: the slab file is sized by the helper at creation (`ftruncate`); an existing v1 slab must be removed
  while both sides are stopped.
