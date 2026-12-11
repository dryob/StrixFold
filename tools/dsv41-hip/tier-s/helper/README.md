# Tier S helper: notes

## Settings (environment of the helper unit)

| setting | default | effect |
|---|---|---|
| `TF_P5_DRAFTER_PACK` | unset | path of the `TFP5DX01` pack (`stage_draft.py`): also serve layers 40-42, the drafter stages' MoE |
| `TF_P5_DRX_REPLY` | `direct` | `direct`: the drafter reply rows are written into the slab by the experts' combine; `copy`: through device rows and a copy (the first version) |
| `TF_P5_IDLE_SPIN_US` / `TF_P5_IDLE_SLEEP_US` | 30000 / 200 | the poll spins this long after a request, then sleeps this long between polls |
| `TF_P5_IDLE_SPIN_DRAFT_US` | 500000 | after a drafter request the poll does not sleep for this long (0: as the shared requests) |
| `TF_P5_STATS_EVERY` | 0 (off) | print the `STATS` block every N requests (also printed on SIGTERM / SIGINT) |

`STATS` lines: per class (`shared` = layers 0-39, `drafter` = 40-42) and rows: requests, seen-to-done mean p50 p99 max
(us), `hipGraphLaunch`'s CPU time, requests that met the sleeping poll; for the drafter also the GPU segments (mean/max
us): `in+gate`, `route`, `experts`, `publish`, `rows_in(block 0)`, `other` (host launch + dispatch + completion
observation), the distinct experts read, their trellis MB and the experts segment's effective GB/s.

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
