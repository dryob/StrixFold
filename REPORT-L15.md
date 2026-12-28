# P14 from layer 15 on the desktop RTX 4090

**The full L15 cut works at 150 W with the original pack.** Set `TF_DS_P14_STREAM_EXPERTS=1` on the
CUDA helper. It saves **4,320 MiB** of device memory by pinning 5,535 MiB of expert weights in host RAM
and reusing a 1,215 MiB device buffer. The measured helper footprint was 20,231 MiB. Against the original
21,298 MiB free that leaves **1,067 MiB**. All 34 halves and 17 local TCP replies matched the staged
CUDA reference byte for byte.

On the same prompt the helper took **932.0 ms at L15 vs 766.6 ms at L16** per 4,096 rows, including
input and result copies. Moving L15 off the TP2 front costs 165.4 ms more on the helper. A live
window is needed to measure end-to-end TTFT. The [previous live measurements](tools/dsv41-hip/tier-s/helper/cuda/RESULTS-4090.md)
used a different power limit. No ranks, production services, tunnel, Windows settings, drivers, ECC
settings or power tasks were changed. Photos stayed paused.

## Live window

Use Bash at the root of this checkout. The commands locate the existing W557 checkout to **read**
its toolchain environment, original L15 pack and private token. The helper binary and logs go into
this checkout. The old launcher selects a resident cut and runs the old binary, so bypass it.

```bash
set -euo pipefail
umask 077
w557=$(git worktree list --porcelain | awk '
  /^worktree / { path = substr($0,10) }
  $0 == "branch refs/heads/w4090/cuda-prefill-helper" { print path }')
test -n "$w557"
source "$w557/w4090/env.sh"
out="$PWD/build/l15"
pack="$w557/../data/p14-rank2-from15.bin"
test -r "$pack"
test -s "$w557/w4090/p14.token"
mkdir -p "$out/tmp" "$out/cache"
export TMPDIR="$out/tmp" CUDA_CACHE_PATH="$out/cache"
"$H/build-cuda.sh" "$out"
nvidia-smi --query-gpu=memory.free,memory.used,power.limit --format=csv
```

Use the same unloaded card and 150 W limit. Check for roughly 21,300 MiB free and room to pin at
least 5,707 MiB of host buffers. With Photos occupying its earlier ~10 GiB this will not fit.
Then in the same shell run the helper in the foreground. The token stays out of the command line.

```bash
export TF_DS_P14_STREAM_EXPERTS=1 TF_P5_PREFILL_SINGLE_STREAM=0
export TF_DS_TAIL_TOKEN="$(<"$w557/w4090/p14.token")"
"$out/p14-cuda" serve "$pack" tcp://127.0.0.1:29700 2>&1 |
    tee "$out/pair-l15-$(date +%Y%m%d-%H%M%S).log"
```

Expect `pinned=5803868160 slot=1274019840 saved=4529848320`, `warmup ok first=15 stop=20`,
then `READY`. Use the existing SSH forward before starting rank 0. The helper accepts one admitted
connection per process. Restart it for a new rank boot. Keep the token private and use the tunnel.

* Both ranks need `TF_DS_TAIL_LIVE=1 TF_DS_TAIL_FROM=15`. With the private
  [pair wrapper](tools/dsv41-hip/tier-s/helper/cuda/pair-env.sh) use `P14_FIRST=15` on both.
  Keep `TF_DS_PREFILL_CHUNK_ROWS=4096 TF_DS_PREFILL_SPLIT=256` and the existing ZIP/keep settings.
* Rank 0 retains `TF_DS_TAIL_LIMIT=163840`, `TF_DS_TAIL_SOCKET=tcp://127.0.0.1:29700` on its
  end of the forward, and the matching `TF_DS_TAIL_TOKEN`. Use the same bound edit as L16.
  No changes to rank executables, the wire format, decode, or the staged model are required.
* Check matching `P14 submit` and `d2h_done` batches and a positive `tail committed` row count on
  rank 0. Compare cold prompts at the same power limit. For L16, use the previous L16 procedure
  with the streaming variable unset. The new option rejects a mismatched cut.

## Windows and WSL memory accounting

2026-12-28 JST, one RTX 4090, PCIe 4.0 ×16, WDDM, display active. WSL NVIDIA-SMI 620.67.01,
Windows KMD 621.01, CUDA UMD 13.5, nvcc 12.8.93. Both versions of `nvidia-smi -q -d MEMORY,ECC`
agreed at idle. All memory figures below use MiB unless noted.

| Observation | MiB | Interpretation |
|---|---:|---|
| Nominal 24 GiB | 24,576 | The 24,564 figure is a reported total, 12 MiB below nominal. |
| ECC capacity cost | 1,536 | ECC current and pending both enabled. 24,576 × 6.25% exactly explains 24,564 − 23,028. |
| Reported total | 23,028 | Both Windows and WSL. CUDA reports 23,027.5 before rounding. |
| Driver reserved | 420 | Separate from used memory. |
| Initial used / free | 1,311 / 21,298 | Desktop running, no active CUDA worker. Counters round separately. |
| CUDA context used / free | 1,695 / 20,914 | +384 after device initialization, before cuBLAS and the model. |
| `cudaMemGetInfo` free | 21,458 | Different from global device free, even after the context starts. |
| Single / greedy, tracking local FB growth | ≈21,562 / ≈21,728 | Later probe after desktop eviction, 27 live blocks in the greedy test. |
| Single / greedy, including system fallback | ≥24,576 / ≥24,576 | Written and synchronized. Both hit the nominal-card test ceiling. |

The exact 1,536 MiB gap follows [NVIDIA's GDDR ECC accounting](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#theoretical-bandwidth-calculation).
The remaining 12 MiB between nominal and the comparison total was not independently attributed.
[WSL GPU paravirtualization](https://devblogs.microsoft.com/directx/directx-heart-linux/) exposes
the WDDM device through `/dev/dxg` and shares it dynamically. The two sides see the same total.
There is no evidence for another fixed WSL partition. The driver reserve already appears separately
in [NVIDIA's FB memory counters](https://docs.nvidia.com/deploy/nvidia-smi/index.html).

Both process lists were empty at idle. WSL listed the active probe with memory `N/A`.
[NVIDIA documents the WDDM per-process limitation](https://docs.nvidia.com/deploy/nvidia-smi/index.html#processes).
For a second view I queried Windows `Get-Counter` for `\GPU Adapter Memory(*)\Dedicated Usage` and
`\GPU Process Memory(*)\Dedicated Usage`, matching the adapter by the change during CUDA use.
The adapter reported 1,317.6 MiB in a nearby sample. Top process counters on it were DWM 2,069.9,
NVIDIA Overlay 122.7, Explorer 115.0, Command Palette 107.6, csrss 100.3 and Stream Deck 58.1 MiB.
[Windows counts shared surfaces in multiple processes](https://devblogs.microsoft.com/directx/gpus-in-the-task-manager/),
especially DWM and csrss. Adding them would overstate residency. These readings support desktop and
application use, including surfaces for the reported three displays. They cannot isolate a fixed
per-monitor cost. The noninteractive Windows session exposed only a virtual screen.

The [probe](tools/dsv41-hip/tier-s/helper/cuda/probe_vram.cpp) binary-searches in whole MiB and
then holds 1,024 MiB allocations, halving the step on failure or insufficient growth. It writes
each allocation and synchronizes. Growth within 2 MiB of the request is a proxy for local residency.
Desktop eviction and allocator rounding make this a moving boundary. Idle use fell from 1,311 to
981 and later about 450 MiB during the probes, without changing settings. At the 24 GiB bound the
single and greedy samples showed only 22,285 and 22,317 MiB **total used**. Windows shared usage
rose to about 3,006 MiB during the probe. [CUDA system-memory fallback](https://nvidia.custhelp.com/app/answers/detail/a_id/5490)
explains how successful allocations can exceed physical free VRAM. I capped the test at one
nominal card to avoid exhausting Windows RAM. The allocator's ultimate failure point including
host memory is unknown. Use the initial 21,298 MiB for planning.

```bash
# After the build setup above, only with the helper stopped and the card idle
g++ -std=c++20 -O2 -I"$CUDA_HOME/include" "$H/cuda/probe_vram.cpp" \
    -L"$CUDA_HOME/lib" -lcudart -o "$out/probe"
"$out/probe"
# Optional bounded stress test, can evict desktop allocations and use system RAM
"$out/probe" --include-fallback
```

The idle health query already showed 11 aggregate uncorrectable DRAM errors. During the tests
the volatile count was zero, the aggregate stayed at 11 and the row remapper reported seven
uncorrectable rows, no pending remap and no remap failure. Keep ECC enabled.

## Device budget and alternatives

The full `TFP14W02` pack is 23,955,557,120 bytes (22.31 GiB) with 12,024 directory entries.
Its verified SHA-256 is `ab16d81e6d92fe0e02f085903fa08c69b6a589a636c4b574a8d53839f41fe9dc`.
The header and directory stay on the host. A resident load alone would use 22,844.33 MiB for
payload and padding, already 1,546 MiB above initial free.

| Cut | Device weights incl. slot | CUDA allocations | Idle used | Peak used | Added | Min free |
|---|---:|---:|---:|---:|---:|---:|
| Original L17 | 12,860.01 | 14,155.87 | 981 | 15,549 | 14,568 | 7,060 |
| Original L16 | 17,852.17 | 19,148.48 | 981 | 20,541 | 19,560 | 2,068 |
| Resident L15, projected | 22,844.33 | 24,141.09 | 1,311 | ~25,864 needed | ~24,553 | **−3,255** |
| Retest L17 | 12,860.01 | 14,155.87 | 452 | 15,019 | 14,567 | 7,590 |
| Retest L16 | 17,852.17 | 19,148.48 | 452 | 20,011 | 19,559 | 2,598 |
| **Streamed L15** | **18,524.33** | **19,821.09** | **452** | **20,683** | **20,231** | **1,926** |

Original runs used `f3dc6d42`. Retests used this helper, with streaming enabled only at L15.
Sampled `nvidia-smi` during load, warm-up, replay and teardown, roughly 127–132 ms between samples
at the median. Short transients may be missed. Direct allocations come from the backend counter.
The original L16 and L17 added about 412 MiB each beyond that counter, including context, libraries
and allocation overhead. L15 adds 4,992.16 MiB of weights and 0.45 MiB of ring buffers and tables
to L16. Hence 19,560 + 4,992.61 ≈ 24,553 MiB. The old live L16 log also reports
20,078,632,712 directly allocated bytes. A 24 GiB allocation with spill would give no assurance
that the helper's working set fits.

[Backend allocation plan](tools/dsv41-hip/tier-s/helper/p14_backend.hpp) at L15, 163,840-row capacity,
`TF_DS_PREFILL_CHUNK_ROWS=4096` and `TF_DS_PREFILL_SPLIT=256` on TP2. The latter two are rank-side
controls. The helper receives two 2,048-row halves and reuses a single compute workspace.

| Runtime allocations | MiB |
|---|---:|
| Two device input slots | 168.63 |
| State and carry buffers | 160.06 |
| [Expanded L14 cache](tools/dsv41-hip/tier-s/helper/cuda/kernels.cuh), allocated up front | 80.00 |
| Five rings and two complete replies | 3.50 |
| HC, gather, rotation and indices | 138.16 |
| Attention, window and KV scratch | 173.62 |
| Routed expert scratch, shared MLP, routing and pointer tables | 572.79 |
| **Total excluding weights, context and libraries** | **1,296.75** |

### Native Linux estimate

No OS comparison was run. For a card reporting 24,564 MiB with ECC off, use a driver reserve
of 355–504 MiB as a sensitivity range from [Ubuntu RTX 4090 telemetry](https://forums.developer.nvidia.com/t/enable-ecc-on-rtx-4090-on-ubuntu-22-04-lts/262818)
and a [second Linux RTX 4090 sample](https://github.com/isaac-sim/IsaacSim/issues/586).
This is a planning range, not a driver guarantee. Assume zero desktop use headless and budget
300–750 MiB for one display with a compositor and light applications. Actual native CUDA
overhead is unknown. The measured 412 MiB is used only for the illustrative deficits.

| Scenario | Free before helper | Short of 24,553 MiB |
|---|---:|---:|
| 24,564 total, headless | 24,060–24,209 | 344–493 |
| 24,564 total, one display | 23,310–23,909 | 644–1,243 |
| Same ECC-on 23,028 total, headless | 22,524–22,673 | 1,880–2,029 |
| Same ECC-on 23,028 total, one display | 21,774–22,373 | 2,180–2,779 |

Even the favorable headless case has only 68 MiB after the 24,141 MiB of direct allocations.
With this card's ECC state those allocations exceed the entire reported total. Plan on streaming
in all four scenarios. Moving to Linux alone does not make resident L15 a reliable fit.

### Ways to reduce the desktop requirement

These are independent estimates from the pack and explicit assumptions, except for the tested
streaming path. No display configuration or quantization was changed.

| Option | Potential device savings | Cost or limit |
|---|---:|---|
| KVM, leave just one active output | 0 if EDID keeps all displays active, otherwise ~47–190 MiB for two outputs | Three 4-byte surfaces per removed display at 1080p–4K, excluding application surfaces. |
| Move desktop to iGPU | ~71–285 MiB for three such outputs, up to 1,311 MiB if *all* initial use went away | Shared surfaces and apps may stay on the 4090. Even the upper bound misses by ~1,944 MiB. |
| Disable desktop effects | Illustrative 0–95 MiB | Zero to one extra full-screen surface per display. No measured release. |
| Reduce routed EXL3 K2=6 to K2=4 | 1,620 MiB per L15–17 layer, 4,860 MiB for all three, 5,940 MiB for every remaining 3-bit trellis across L15–19 | Requires new quantization and quality checks. Converting two layers saves only 3,240 MiB. |
| Leave L15 attention on TP2 | ~78 MiB | Includes input HC, attention and output edits. A new handoff would also be needed. |
| Leave selected L15 routed experts on TP2 | 12.65625 MiB per expert across both shards, 3,265 MiB for 258 of 384, 4,050 MiB for 320 | Trellises only. Requires synchronized routing and partial sums or an extra exchange. |
| **Pinned streaming** | **4,320 MiB measured by allocation counters** | 5,535 MiB pinned plus normal I/O, 11,070 MiB H2D weight traffic per batch. No rank changes. |
| Managed memory or automatic spill | No guaranteed saving | [WSL has limited UVM and pinning](https://docs.nvidia.com/cuda/wsl-user-guide/index.html#known-limitations-for-linux-cuda-applications). [Managed oversubscription is unsupported here](https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/understanding-memory.html). Driver fallback gives no explicit transfer schedule. |
| Second CUDA device runs L15 | ~4,993 MiB on the first GPU, leaving measured L16 | W557 measured 6,738 MiB for L15 alone. Requires activation and ring transfers. Only one CUDA device here. |

### Implementation

[StreamedExperts](tools/dsv41-hip/tier-s/helper/cuda/streamed_experts.cuh) validates ordered,
disjoint records and contiguous w1/w3/w2 trellises. It reads shard 1's experts 0–191 directly into
pinned host spans, 1,215 MiB each for L15–17 and 945 MiB each for L18–19. It compacts all other
records into one resident allocation. Every streamed pointer addresses the same slot at the appropriate
offset. The original signs, K2 values, edit weights, quantization and reduction order are preserved.

A CUDA event after the preceding layer protects the slot from early overwrite, including L19 → L15
across halves. A dedicated stream starts a refill at the beginning of each layer, overlapping attention
and shard 0. Shard 1 waits for the refill. The request upload stream remains independent. The existing
single-stream mode serializes those copies on the compute stream. Both modes run the same math.

## Replay and parity

CUDA event medians, milliseconds. W557's 34 consecutive halves cover one cold prompt from
start 0 through 67,584 inclusive, 69,632 rows. The timed comparison pre-read the `.wire` inputs.
For L15 I narrowed the original signed 64-bit picks to 32 bits with a round-trip check, preserving
the other bytes. L16 and L17 used W557's resident-run inputs produced by preceding CUDA layers.
They share the same prompt, with no independent TP2 captures at those later cuts.

Two synthetic warm-up halves, file I/O, host conversion, validation and TCP are outside the
timed replay. Compute runs from input-ready through L20 and the ring snapshot, including any
wait for streamed weights. GPU total includes input H2D and reply D2H. Each 4,096-row number
is the median of 17 sums of adjacent halves. Columns have independent medians.

| Cut | Rows | Input H2D | Compute | D2H | GPU total | Total min–max |
|---|---:|---:|---:|---:|---:|---:|
| Streamed L15 | 2,048 | 3.302 | 463.436 | 0.089 | 466.836 | 439.093–472.463 |
| Resident L16 | 2,048 | 3.307 | 380.416 | 0.082 | 383.849 | 338.767–387.506 |
| Resident L17 | 2,048 | 3.300 | 278.724 | 0.080 | 282.108 | 226.534–288.623 |
| **Streamed L15** | **4,096** | 6.607 | **925.205** | 0.181 | **931.996** | 895.677–941.058 |
| Resident L16 | 4,096 | 6.612 | 759.852 | 0.164 | 766.622 | 721.205–771.203 |
| Resident L17 | 4,096 | 6.609 | 557.434 | 0.160 | 564.247 | 466.630–573.358 |

The default three-stream L15 helper adds 21.6% GPU time per batch over L16. A second L15 run
with `TF_P5_PREFILL_SINGLE_STREAM=1` took 954.912 ms total per batch and produced identical
outputs. Replaying directly from `.in` also matched, with a lower 873.007 ms median per batch.
That run had additional host work and gaps between timed regions. The 150 W limit held throughout
the samples. Reported instantaneous board power varied, reaching 160.81 W in the L15 wire run.

### Each protocol batch

A and B are the total GPU times for 2,048 rows starting at the listed row and 2,048 rows later.
The total and compute columns cover all 4,096 rows. All times in ms.

| Start | L15 A | L15 B | L15 total | L15 compute | L16 A | L16 B | L16 total | L16 compute |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 439.093 | 456.584 | 895.677 | 888.852 | 338.767 | 382.438 | 721.205 | 714.404 |
| 4096 | 466.732 | 468.141 | 934.873 | 928.086 | 385.685 | 374.590 | 760.275 | 753.471 |
| 8192 | 455.413 | 451.188 | 906.601 | 899.755 | 373.224 | 381.001 | 754.225 | 747.426 |
| 12288 | 468.601 | 468.435 | 937.036 | 930.253 | 381.572 | 381.242 | 762.814 | 756.039 |
| 16384 | 466.939 | 465.057 | 931.996 | 925.205 | 385.057 | 382.690 | 767.747 | 760.969 |
| 20480 | 469.130 | 467.895 | 937.025 | 930.235 | 381.438 | 383.414 | 764.852 | 758.099 |
| 24576 | 468.385 | 472.004 | 940.389 | 933.581 | 384.749 | 383.711 | 768.460 | 761.586 |
| 28672 | 464.628 | 472.463 | 937.091 | 930.309 | 386.575 | 384.628 | 771.203 | 764.402 |
| 32768 | 452.696 | 457.650 | 910.346 | 903.484 | 385.669 | 383.986 | 769.655 | 762.854 |
| 36864 | 456.316 | 467.416 | 923.732 | 916.967 | 373.714 | 385.794 | 759.508 | 752.736 |
| 40960 | 467.414 | 461.691 | 929.105 | 922.327 | 385.131 | 376.920 | 762.051 | 755.281 |
| 45056 | 452.962 | 452.834 | 905.796 | 898.923 | 385.418 | 376.712 | 762.130 | 755.364 |
| 49152 | 452.915 | 472.046 | 924.961 | 918.180 | 384.019 | 382.603 | 766.622 | 759.852 |
| 53248 | 470.039 | 471.019 | 941.058 | 934.276 | 387.144 | 380.691 | 767.835 | 761.047 |
| 57344 | 471.234 | 465.487 | 936.721 | 929.947 | 379.989 | 387.506 | 767.495 | 760.736 |
| 61440 | 469.595 | 456.450 | 926.045 | 919.273 | 384.628 | 386.323 | 770.951 | 764.182 |
| 65536 | 464.006 | 470.207 | 934.213 | 927.431 | 384.916 | 384.328 | 769.244 | 762.487 |

### Output checks

All 49,856,512 bytes of the 34 L15 replies matched W557's assembled CUDA L15 output. All
L16 and L17 outputs matched their earlier resident results and all shared planes of the staged
reference. The [cache comparison](tools/dsv41-hip/tier-s/tail/compare_cut.py) against the TP2
capture and the independent R9700 replies reproduced the earlier cross-device differences.
Byte equality below is per plane. Ring errors use widened BF16 values against TP2.

| Plane | TP2 equal | R9700 equal | Max abs vs TP2 | Mean abs vs TP2 |
|---|---:|---:|---:|---:|
| KV codes | 89.9691% | 89.9706% | — | — |
| KV scales | 93.3223% | 93.3254% | — | — |
| Index codes | 94.7247% | 94.7532% | — | — |
| Index scales | 99.4539% | 99.4654% | — | — |
| Ring 15 | 99.9790% | 99.9711% | 0.125 | 0.00000537 |
| Ring 16 | 95.1095% | 95.2693% | 0.250 | 0.00125872 |
| Ring 17 | 90.4205% | 90.5258% | 0.390625 | 0.00365882 |
| Ring 18 | 85.3837% | 85.5142% | 0.578125 | 0.00698387 |
| Ring 19 | 84.3080% | 84.3869% | 0.625 | 0.00649708 |

The [Zig 0.17.0 round-trip client](tools/dsv41-hip/tier-s/helper/cuda/roundtrip.zig) exercised the
real authenticated TCP path on local loopback with a disposable token and the bound edit ID.
Ready after 12.44 s in that run. All 17 requests passed byte comparison against W557's staged
output. Each request carried 176,816,128 body bytes and each reply 2,932,736. Median client RTT
was 1,347.880 ms. Helper medians were 458.501 ms through both uploads, 428.991 ms of remaining
compute, 0.141 ms D2H and 891.053 ms from submission to D2H completion. Receiving B overlaps A's
compute. These offsets measure different intervals from the serial replay. No SSH link, live
TTFT, logits, top-1 agreement, decode or HIP device tests were run.

Host checks passed for P14 backend, math, server and tail pipeline, including the new layout
fixture, L15 launch plan in both stream modes, nine helper Python tests, two comparison tests
and both launcher environment checks. The CUDA EXL3 test passed 8,192 values for each K2
of 4, 6, 8, 10, 12 and 16. Invalid streaming flags and a streaming request with an L16 pack
both failed before uploading weights.

### Reproduce offline

Run after the build setup, with no serving process. Use fresh output directories. The conversion
below writes only into this checkout. To use the original capture reader instead, substitute
`"$ref/cap15"` for `"$out/wire15"` on the replay line.

```bash
ref="$w557/w4090"
export TF_P5_PREFILL_SINGLE_STREAM=0
"$PY" - "$ref/cap15" "$out/wire15" <<'PYTHON'
from pathlib import Path
import sys
import numpy as np

src, dst = map(Path, sys.argv[1:])
dst.mkdir()
h, n = 2048 * (40960 + 16), 2048 * 512
for start in range(0, 69632, 2048):
    data = (src / f"{start}.in").read_bytes()
    assert len(data) == h + 8*n + 2048*144
    ids = np.frombuffer(data, "<i8", count=n, offset=h)
    wire = ids.astype("<i4")
    assert np.array_equal(wire, ids)
    (dst / f"{start}.wire").write_bytes(data[:h] + wire.tobytes() + data[h+8*n:])
PYTHON
cat "$out/wire15"/*.wire >/dev/null
TF_DS_P14_STREAM_EXPERTS=1 "$out/p14-cuda" replay "$pack" "$out/wire15" "$out/check15" > "$out/check15.csv"
diff -qr "$ref/out15" "$out/check15"
"$PY" "$T/compare_cut.py" kv "$ref/cap15" 15 "$out/check15" 15
"$PY" "$T/compare_cut.py" kv "$w557/../data" 15 "$out/check15" 15
for cut in 16 17; do
    cat "$ref/resident/cap$cut"/*.wire >/dev/null
    TF_DS_P14_STREAM_EXPERTS=0 "$out/p14-cuda" replay "$ref/resident/from$cut.bin" \
        "$ref/resident/cap$cut" "$out/check$cut" > "$out/check$cut.csv"
    diff -qr "$ref/resident/out$cut" "$out/check$cut"
done
```
