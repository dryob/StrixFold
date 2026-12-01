# Reduced MALL graph-fork benchmark

`mallg_smoke.hip` is a standalone mechanism test derived from `mallg.hip` at
`0337c21f2a014e24d2bb8299e5080442a4b5602a`. It is not part of the HIP kit,
launcher, or inference path.

## Offline checks

From the repository root, compile and run the same scheduling loop used by the
HIP build, with fake elapsed times and no HIP headers or runtime:

```sh
g++ -x c++ -std=c++17 -O2 -Wall -Wextra -Werror -DMALLG_HOST_ONLY \
  tools/dsv41-hip/exl3/kdec/mallg_smoke.hip -o .mallg-host-check
./.mallg-host-check --check-schedule
```

Compile for an explicit target with an existing gfx1151-capable HIP toolchain;
compiling and linking this executable does not run it:

```sh
hipcc --offload-arch=gfx1151 -std=c++17 -O2 \
  tools/dsv41-hip/exl3/kdec/mallg_smoke.hip -o .mallg-smoke
```

## Measurement protocol

The two shapes use one or ten spin kernels for a combined target of 100 µs of
spin time (ticks derived from the device wall clock, excluding kernel overhead).
For each shape, the program instantiates three graphs before the first replay:

| Mode | Dependencies |
| --- | --- |
| `none` | Spin chain, then consumer. |
| `fork` | Touch may run beside the spin chain; both must finish before the consumer. |
| `serial` | Spin chain, touch, then consumer on the main stream. |

All consumers and both touches use the same 16 MiB synthetic weight allocation
and range. The 256 MiB eviction allocation is separate. The two data buffers
sum to 272 MiB, not the peak GPU footprint; the sink, runtime and graphs use
additional memory. Setup synchronizes after initializing all three allocations.
Each replay enqueues an eviction read on the main stream, then records the
start event, launches the graph, records the stop event, and waits for it.
The event interval excludes initialization, capture/instantiation and the
preceding eviction kernel. There are 84 eviction reads (including warm-up),
21 GiB of logical read volume, not measured DRAM traffic.

Each shape has two warm-up rounds and twelve scored rounds. A round contains
all three modes. The six scored permutations each occur twice in the same fixed
order for both shapes and for either scheduling setting. This yields 12 scored
samples per mode per shape, four in each position, and 72 scored plus 12 warm-up
samples in total. Keep both within-round differences: `serial − fork` and
`none − fork`. Compare scored pairs within each shape; keep the individual
records to check order and counts rather than pooling the shapes.

## Optional device run

Run only in a separately approved maintenance window under the existing GPU
admission/lock procedure. For an off/on comparison, run separate processes on
the same device and runtime, with `DEBUG_HIP_GRAPH_SEGMENT_SCHEDULING` explicitly
set to `0` and `1`, respectively. Leave `DEBUG_HIP_GRAPH_CLASSIC_PATH` and
`DEBUG_HIP_FORCE_GRAPH_QUEUES` unset; use identical values for any other runtime
settings. Each process must be started with `--run`. Capture stdout separately
for each process. The `run` record logs the process settings and HIP runtime
version, not independent proof that the runtime honors the debug switch.
Confirm the switch semantics for the installed runtime and record the verified
effective setting with each JSONL file before calling the runs scheduling off/on.
If unconfirmed, label them as requested settings only.

Require exit code zero and a complete JSONL file: one `run` record, 84 `sample`
records, and 28 `pair` records (24 scored and 4 warm-up). `shape` is the spin
kernel count; `round` and `position` are one-based within shape and round,
respectively. `elapsed_us` is the HIP event interval. Each `pair` record contains
`serial_minus_fork_us` and `none_minus_fork_us` for its shape and round.

## Interpretation limits

The consumer is the unmodified `rd<true>` from the pinned source, including
its ordinary-read tail. At 16 MiB and 640 blocks × 256 threads, the unrolled
non-temporal loop accounts for 10 MiB and the ordinary tail for 6 MiB in
logical 16-byte indexing, not measured transaction bytes. Eviction is an
attempt to equalize the starting cache state, not proof of cold residency or
cache placement. A single-wave spin is not representative of a model's
compute or memory pressure. Timing differences can inform the graph-fork
mechanism under these synthetic conditions, not production inference gains
or direct proof of concurrent kernel execution.
