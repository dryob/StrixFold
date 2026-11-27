# tbstream per-call overhead

## Timing tool

`ZIG=/home/mesugaki/opt/zig-0.17.0/zig bash tools/zig/tbstream_perf.sh` runs
`zig/src/families/dsv41/tbstream_perf.zig` (ReleaseFast). It also runs as a 40-iteration smoke test for 1 and
2 rails inside `zig build test`. The tool drives the production `Wire`, `Engine`, `Core` and `Posix` device
code over socketpair "rails" with the DS41 settings (64 KiB chunks, 8 × 4352 KiB slots). Host stand-ins replace
`coll.stage` and `coll.collect`. Environment: `TBS_PERF_ITERS` (default 2000), `TBS_PERF_RAILS` (1 or 2, default
1), `TBS_PERF_WINDOW_KIB` (default 128, `0` alternates). The tool builds unchanged against the base commit
`7bdf2b9`, so it measures before and after with the same code. To reproduce the "before" rows:

```
git worktree add --detach /tmp/tbs-base 7bdf2b9
cp zig/src/families/dsv41/tbstream_perf.zig /tmp/tbs-base/zig/src/families/dsv41/
cp tools/zig/tbstream_perf.sh /tmp/tbs-base/tools/zig/
ZIG=... TBS_PERF_RAILS=2 bash /tmp/tbs-base/tools/zig/tbstream_perf.sh
```

Sections:
- `devop`: one 64 B Posix write+read that never blocks, against a raw write+read. This is the cost of the
  deadline timer and signal mask around each syscall.
- `link`: raw ping-pong on one socketpair, the loopback floor.
- `wire`: `Wire.exchange` on both ranks, with device calls and in-call time per exchange on rank 0.
- `proxy`: slot `ready` → `done` through Core and Engine. This adds the proxy wake-up and handoff.
- `gap`: the same 7 KiB gather after a 30 ms idle gap, which shows the sleep/wake penalty.
- `stage`: host memcpy into the slot. GPU staging cannot be measured on this host.

Loopback is not USB4. What carries over to the real link is the set of differences between sections, the device
call count and the number of round trips per gather: each removed round trip saves one real RTT, which is 9–18 µs
at 1 KiB on USB4STREAM pingpong.

## Before → after (host, median of 3 interleaved runs, p50 µs)

The host was shared with other jobs (load 2.5–5), so single runs vary by ±30 %. Each "before" run (7bdf2b9) was
interleaved with an "after" run (HEAD).

### 1 rail median of 3 interleaved runs, p50 us
| section | n | before | after |
|---|---:|---:|---:|
| calls | 0 | 2.00 | 2.00 |
| calls | 1024 | 4.00 | 3.00 |
| calls | 7168 | 4.00 | 3.00 |
| calls | 65536 | 4.00 | 3.00 |
| calls | 1048576 | 34.20 | 33.00 |
| calls | 4456448 | 152.50 | 138.50 |
| gap | 7168 | 187.03 | 32.26 |
| proxy | 1024 | 45.80 | 14.62 |
| proxy | 7168 | 40.86 | 15.37 |
| proxy | 65536 | 64.70 | 32.65 |
| proxy | 1048576 | 808.52 | 299.67 |
| proxy | 4456448 | 3435.98 | 1346.30 |
| wire | 0 | 10.78 | 8.12 |
| wire | 1024 | 22.24 | 10.23 |
| wire | 7168 | 24.93 | 13.29 |
| wire | 65536 | 32.66 | 26.48 |
| wire | 1048576 | 481.53 | 263.67 |
| wire | 4456448 | 2617.26 | 1041.16 |
| wrap | 64 | 1.41 | 0.72 |
### 2 rails (primary DS41 target) median of 3 interleaved runs, p50 us
| section | n | before | after |
|---|---:|---:|---:|
| calls | 0 | 4.00 | 4.00 |
| calls | 1024 | 6.00 | 5.00 |
| calls | 7168 | 6.00 | 5.00 |
| calls | 65536 | 6.00 | 5.00 |
| calls | 1048576 | 36.10 | 34.00 |
| calls | 4456448 | 154.50 | 141.40 |
| gap | 7168 | 193.15 | 46.06 |
| proxy | 1024 | 29.32 | 18.18 |
| proxy | 7168 | 39.05 | 21.63 |
| proxy | 65536 | 54.51 | 41.12 |
| proxy | 1048576 | 460.11 | 286.84 |
| proxy | 4456448 | 1946.76 | 1148.89 |
| wire | 0 | 27.88 | 17.17 |
| wire | 1024 | 42.44 | 20.21 |
| wire | 7168 | 42.05 | 22.27 |
| wire | 65536 | 56.86 | 29.96 |
| wire | 1048576 | 573.55 | 268.57 |
| wire | 4456448 | 2740.30 | 1221.24 |
| wrap | 64 | 1.47 | 0.74 |

Row `calls` is device calls per exchange on rank 0. Row `wrap` is the per-syscall wrapper overhead (p10).

## What changed (one commit each, `zig build test` + HIP sema green after each)

| commit | change | effect on the breakdown |
|---|---|---|
| `cc40f2c` | Each I/O thread keeps one deadline timer, armed per operation and disarmed after it, instead of `timer_create`/`timer_delete` per syscall. The signal mask is touched only if the thread blocks the signal, and SIGPIPE is drained only after EPIPE. Driver `EAGAIN`/`ETIMEDOUT` now retries until the exchange deadline instead of poisoning `Timeout`; this is defensive only, because the trial driver's blocking I/O never returns them (see below). | wrapper 1.4 → 0.7 µs/op; not the reason busy_poll works (below) |
| `af7779d` | Wire v2: each rail's 64 B header goes out in the same `writev` as its first chunk. Rank 1 checks rank 0's header before reading payload, and on a difference it answers with only its header, so both ranks still report `Mismatch` before any payload is accepted. | one RTT less per small gather; 4 → 3 device calls |
| `0928349` | A one-chunk gather runs in the slot owner itself, with no worker handoff. The owner and workers spin 250 ms (was 20 ms) before sleeping, and `PR_SET_TIMERSLACK` is 1 µs. | proxy 7 KiB 41 → 15 µs; after a 30 ms gap 187 → 32 µs |
| `efcfcc3` | Chunk pipelining per rail: a rank writes up to `TF_TBS_WINDOW_KIB` (default 2 chunks; `0` restores alternation) ahead of what it has read, so both directions stay on the link. The window is part of the handshake identity. | 4.25 MiB proxy 3.4 → 1.3 ms (1 rail), 1.9 → 1.1 ms (2 rails) |
| `52c6e90` | Rail 0 always runs in the slot owner thread; persistent workers exist only for rails 1.. | 2-rail large gathers lose one handoff and one spinning thread |

The byte layout, chunk→rail assignment, error mapping (`PeerLost`/`Mismatch`/`Aborted`/`CollectiveFailed`),
first-error poison, Pair arbitration, and close/teardown bounds are unchanged. Every existing fixture still
passes. New tests cover: an EAGAIN-returning read (defensive path) retried until data arrives and then until the deadline; the
cached timer still interrupting a blocked read after 1000 operations; a one-chunk gather taking at most one write
and one read set per rank; pipelined reconstruction on 1–4 rails with windows 2 KiB and 5 KiB; window
env/validation/handshake; and rail 0 having no worker.

## Deadline that coexists with busy_poll

Mechanism (from the trial kernel's `linux-drivers-thunderbolt/stream.c`, sha256 2cfedd16…, the driver actually
built on S1/Z13): with `busy_poll` or `rx_busy_poll`, read (lines 1354–1357) and write (lines 1512–1515) spin with
`if (signal_pending(current)) return -ERESTARTSYS; cond_resched();` and have no spin limit; only a signal ends the
wait. The backend already arms a repeating 10 ms thread-targeted timer signal around every blocking call, so the
spin returns -ERESTARTSYS, userspace sees EINTR, and `readAll`/`writeAll` check the shared failure word and
`until` and retry. Base `7bdf2b9` already did this, so its deadline already coexisted with busy_poll. `pingpong.c`
relies on the same EINTR path: any other errno exits 5 (lines 153–158), and `kn-bp-1024` exited 0 on both ends.

The `EAGAIN`/`ETIMEDOUT` → retry mapping added in `cc40f2c` is defensive only. In this driver EAGAIN comes back only
with nowait/O_NONBLOCK (lines 1288, 1351, 1509), which this backend never sets, and ETIMEDOUT only when open waits
longer than `open_timeout_ms` (default 30 s, lines 1607, 1643) for the peer. Neither path is reachable from the
backend's blocking read/write, so this change is not why busy_poll now works.

Why the earlier `busy_poll=1` run gave rank 1 `Timeout` is not established. One possible explanation, not proven:
the driver state at the time. A runtime `teardown_reset=N` does not cancel a reset that is already queued, and a
later hop teardown hung (t_2af24bc9). With boot-time `teardown_reset=0`, `b8c4efa` ran 1 rail with `busy_poll=1`
and no Timeout (below).

## Real-link results for `b8c4efa`（操作者，03:30–03:50，boot-time `teardown_reset=0`）

Logs: `~/.hermes/ops/usb4-overnight-20261127/logs/trial-20261128/tbstream-v2-*`. Baseline rows are `7bdf2b9`/earlier
packages from the same trial.

| config | code tok/s | prose tok/s | prefill tok/s | all_gather per call (`COLL_TIME=sync`) | prompt_gather per call |
|---|---|---|---|---|---|
| 1 rail, base | 57 | 33 | 403 | 179–281 µs | 37.4 ms |
| 1 rail, `b8c4efa` | 63.0–63.5 | 35.7–36.0 | 638–640 | 134–196 µs (most frequent 133.6, 138.2) | 19.8–19.9 ms |
| 1 rail, `b8c4efa`, `busy_poll=1` | 64.5–65.2 | 36.3–36.5 | 692–696 | not measured | not measured |
| 2 rail, base (package 6d0a03b) | 63.0–64.0 | 34.6–35.4 | 573–579 | 152–197 µs | 22.4 ms |
| 2 rail, `b8c4efa` | not measured | — | — | — | — |
| single-link TCP | 66 | 37 | 1,100 | 89 µs | 8.85 ms |

- **≤ 40 µs per all_gather is not reached.** On 1 rail the per-call time fell 179–281 → 134–196 µs (about 45 µs at
  the low end) and is still above TCP's 89 µs.
- prompt_gather per call halved (37.4 → 19.9 ms), still about 2.2× TCP's 8.85 ms.
- `busy_poll=1`: no Timeout, rank logs without errors, and the fastest decode of the tbstream runs.
- 2 rail was not measured on `b8c4efa`: in that boot link B had a lane-bonding failure, `tbstream2` itself failed
  pingpong and bulk transfer (S1 NHI config space timeout), and rank 1 got `Timeout` while connecting. That is a
  driver or hardware fault, not this backend.

## Expected vs measured on the real link

| item | expected (host loopback) | measured (1 rail, real link) |
|---|---|---|
| small all_gather | proxy 7 KiB 41 → 15 µs; after an idle gap 187 → 32 µs | 179–281 → 134–196 µs per call; ≤ 40 µs not reached |
| prompt_gather (4.25 MiB) | wire exchange 2.6 → 1.0 ms | 37.4 → 19.9 ms per call |
| busy_poll | must not Timeout | no Timeout; code 64.5–65.2 |

Removed per small all_gather: one header round trip (9–18 µs on the link), timer create/delete and mask syscalls,
a thread handoff, and the 50 µs nanosleep after an idle gap. The host-predicted saving (about 25 µs, more after
an idle gap) is close to the measured drop at the low end (about 45 µs). The remaining 134+ µs on the real link is
mostly outside what the host tool measures: GPU `coll.stage`/`coll.collect` launch and poll latency (TCP pays this
too) and the driver's per-syscall cost. Getting near 40 µs needs that latency measured on hardware first; more
host-side trimming cannot get there. With 2 rails, small gathers still use rail 0 only.

prompt_gather: pipelining keeps both directions on the link. The real link halved the time per call, but it is still
well above the bandwidth floor for its bytes, so per-slot overheads other than the wire dominate there as well.

Cost: after any gather, the slot owner (pinned to `COLL_PROXY_CPU`) and each rail-1.. worker spin for up to
250 ms before they start sleeping. During serving that is one core per rail on each rank.

## 實機驗證組態（操作者執行；本卡未連 S1/Z13）

**主要目標組態：2 rail（線 A 的兩條流）**，boot-time `thunderbolt.teardown_reset=0`：

```
TRANSPORT=tbstream
TBS_DEVICES=/dev/tbstream0,/dev/tbstream2     # 兩端相同、peer order
TBS_RAILS=2
TBS_CHUNK_KIB=64
TBS_DEADLINE_MS=2000
TBS_WINDOW_KIB=                               # 空＝每 rail 2 chunk（128 KiB）寫入超前；0＝舊的交替
COLL_PROXY_CPU=6
COLL_SLOT_KIB=4352                            # 8 slots
COLL_TIME=sync  GRAPHS=0                      # 量 all_gather / prompt_gather 每次時間時
```

量測順序（每組 bench×3 加一次 `COLL_TIME=sync`，對照 2 rail 基準 code 63–64／prose 34.6–35.4／prefill
573–579，all_gather 152–197 µs，prompt_gather 22.4 ms）：

1. 驅動預設值（`busy_poll=0`）：本分支的基本改善。
2. 兩端 `busy_poll=1`：1 rail 已在 `b8c4efa` 驗過沒有 Timeout；2 rail 要再確認。若出現 rank1 `Timeout`，附 rank1 log 與
   `strace -f -e trace=read,write -T`，並記錄當次開機的 `teardown_reset` 與 driver 狀態。
3. 兩端 `rx_busy_poll=1`（`busy_poll=0`）：pingpong 9.9 µs。
4. `TBS_WINDOW_KIB=0`：只關閉管線化，用來區分 prompt_gather 的改善來源；`TBS_WINDOW_KIB=256` 看視窗加大的效果。
   視窗必須小於一個方向的 in-flight 容量（本端 TX ring＋對端 RX ring，ring_size 1024）。若出現雙端都卡在
   write 直到 Timeout，就降回預設或 0。
5. 次要：1 rail（`TBS_DEVICES=/dev/tbstream0`、`TBS_RAILS=1`），用來和 1 rail 基準 57／33／403 對照。

兩端必須跑同一個 commit：wire 版本 2 和 `tbs_window` 都在握手 identity 裡，新舊版本混跑會回 `Mismatch`。

## Raw tool output

Base `7bdf2b9`, 1 rail:

```
tbstream perf (host loopback socketpair, 1 rail, chunk 64 KiB, window n/a (alternating) 128 KiB, slot 4352 KiB, iters 2000)
devop  64B write+read  raw p10 0.73 p50 0.75 us  posix p10 3.55 p50 3.73 us  wrapper overhead/op (p10) 1.41 us
n=       0  link p10     0.01 p50     0.01  wire p10     8.46 p50    10.78 p90    14.37  devcalls/call 2.0  in-call 11.06 us
n=    1024  link p10     4.21 p50     4.53  wire p10    19.27 p50    23.90 p90    28.14  devcalls/call 4.0  in-call 24.01 us
n=    7168  link p10     7.40 p50     9.24  wire p10    21.67 p50    24.93 p90    29.36  devcalls/call 4.0  in-call 25.28 us
n=   65536  link p10    17.52 p50    20.55  wire p10    28.37 p50    32.66 p90    39.73  devcalls/call 4.0  in-call 33.30 us
n= 1048576  link p10   225.31 p50   249.59  wire p10   431.88 p50   481.53 p90   577.92  devcalls/call 34.2  in-call 491.93 us
n= 4456448  link p10  1445.08 p50  1619.22  wire p10  2219.13 p50  2617.26 p90  3120.71  devcalls/call 154.7  in-call 2618.62 us
n=    1024  proxy ready->done p10    31.84 p50    45.80 p90    61.18  stage memcpy 0.04 us
n=    7168  proxy ready->done p10    32.34 p50    40.86 p90    56.99  stage memcpy 0.22 us
n=   65536  proxy ready->done p10    54.15 p50    64.70 p90    83.77  stage memcpy 1.96 us
n= 1048576  proxy ready->done p10   911.43 p50  1023.92 p90  2059.31  stage memcpy 110.29 us
n= 4456448  proxy ready->done p10  3813.15 p50  4106.29 p90  8461.27  stage memcpy 673.09 us
n=    7168  proxy after 30 ms idle gap p50   199.64 p90  3232.84 (steady p50 40.86)
```

HEAD, 1 rail:

```
tbstream perf (host loopback socketpair, 1 rail, chunk 64 KiB, window set 128 KiB, slot 4352 KiB, iters 2000)
devop  64B write+read  raw p10 0.65 p50 0.76 us  posix p10 2.07 p50 2.10 us  wrapper overhead/op (p10) 0.71 us
n=       0  link p10     0.01 p50     0.01  wire p10     7.25 p50     8.04 p90     9.21  devcalls/call 2.0  in-call 7.94 us
n=    1024  link p10     3.67 p50     3.83  wire p10     9.40 p50     9.92 p90    10.57  devcalls/call 3.0  in-call 9.76 us
n=    7168  link p10     6.71 p50     8.25  wire p10    11.26 p50    11.90 p90    14.37  devcalls/call 3.0  in-call 12.40 us
n=   65536  link p10    17.05 p50    18.61  wire p10    24.54 p50    26.48 p90    30.64  devcalls/call 3.0  in-call 26.78 us
n= 1048576  link p10   232.41 p50   247.81  wire p10   245.56 p50   268.77 p90   314.65  devcalls/call 33.0  in-call 270.91 us
n= 4456448  link p10  1064.09 p50  1261.66  wire p10   981.10 p50  1014.44 p90  1149.51  devcalls/call 137.0  in-call 1025.17 us
n=    1024  proxy ready->done p10    11.44 p50    13.03 p90    16.64  stage memcpy 0.04 us
n=    7168  proxy ready->done p10    14.06 p50    15.37 p90    20.83  stage memcpy 0.19 us
n=   65536  proxy ready->done p10    28.89 p50    30.91 p90    35.48  stage memcpy 1.53 us
n= 1048576  proxy ready->done p10   280.98 p50   299.67 p90   400.02  stage memcpy 96.32 us
n= 4456448  proxy ready->done p10  1264.54 p50  1346.30 p90  1735.13  stage memcpy 461.36 us
n=    7168  proxy after 30 ms idle gap p50    29.83 p90    45.93 (steady p50 17.43)
```

Base `7bdf2b9`, 2 rails:

```
tbstream perf (host loopback socketpair, 2 rail(s) for wire/proxy, chunk 64 KiB, window n/a (alternating) 128 KiB, slot 4352 KiB, iters 2000)
devop  64B write+read  raw p10 0.73 p50 0.77 us  posix p10 3.67 p50 3.79 us  wrapper overhead/op (p10) 1.47 us
n=       0  link p10     0.01 p50     0.01  wire p10    16.92 p50    19.58 p90    22.49  devcalls/call 4.0  in-call 19.65 us
n=    1024  link p10     4.11 p50     4.39  wire p10    26.28 p50    33.23 p90    38.90  devcalls/call 6.0  in-call 32.63 us
n=    7168  link p10     6.54 p50     7.65  wire p10    26.62 p50    30.73 p90    35.06  devcalls/call 6.0  in-call 30.38 us
n=   65536  link p10    16.94 p50    17.89  wire p10    36.01 p50    38.67 p90    43.82  devcalls/call 6.0  in-call 39.00 us
n= 1048576  link p10   193.20 p50   204.91  wire p10   380.49 p50   396.02 p90   436.21  devcalls/call 36.1  in-call 399.99 us
n= 4456448  link p10  1061.13 p50  1126.45  wire p10  1624.64 p50  1823.07 p90  2046.46  devcalls/call 142.6  in-call 1852.61 us
n=    1024  proxy ready->done p10    25.00 p50    27.57 p90    37.51  stage memcpy 0.06 us
n=    7168  proxy ready->done p10    27.79 p50    31.25 p90    38.11  stage memcpy 0.19 us
n=   65536  proxy ready->done p10    45.76 p50    51.38 p90    58.82  stage memcpy 1.91 us
n= 1048576  proxy ready->done p10   380.21 p50   445.66 p90   898.50  stage memcpy 104.22 us
n= 4456448  proxy ready->done p10  1578.59 p50  1907.46 p90  3023.88  stage memcpy 449.18 us
n=    7168  proxy after 30 ms idle gap p50   193.15 p90   941.81 (steady p50 45.03)
```

HEAD, 2 rails:

```
tbstream perf (host loopback socketpair, 2 rail(s) for wire/proxy, chunk 64 KiB, window set 128 KiB, slot 4352 KiB, iters 2000)
devop  64B write+read  raw p10 0.72 p50 0.77 us  posix p10 2.37 p50 2.68 us  wrapper overhead/op (p10) 0.83 us
n=       0  link p10     0.01 p50     0.01  wire p10    14.29 p50    15.79 p90    21.75  devcalls/call 4.0  in-call 16.57 us
n=    1024  link p10     3.71 p50     3.95  wire p10    16.05 p50    17.74 p90    19.90  devcalls/call 5.0  in-call 17.46 us
n=    7168  link p10     8.89 p50     9.77  wire p10    22.08 p50    29.02 p90    36.24  devcalls/call 5.0  in-call 28.32 us
n=   65536  link p10    17.71 p50    20.09  wire p10    26.87 p50    29.96 p90    38.23  devcalls/call 5.0  in-call 30.71 us
n= 1048576  link p10   201.53 p50   210.08  wire p10   223.35 p50   227.78 p90   238.76  devcalls/call 34.0  in-call 226.38 us
n= 4456448  link p10  1263.27 p50  1357.01  wire p10  1122.43 p50  1221.24 p90  1419.47  devcalls/call 141.4  in-call 1238.79 us
n=    1024  proxy ready->done p10    16.11 p50    18.18 p90    22.18  stage memcpy 0.04 us
n=    7168  proxy ready->done p10    18.46 p50    21.63 p90    28.55  stage memcpy 0.24 us
n=   65536  proxy ready->done p10    32.59 p50    38.10 p90    46.89  stage memcpy 1.81 us
n= 1048576  proxy ready->done p10   208.79 p50   286.84 p90   495.29  stage memcpy 108.21 us
n= 4456448  proxy ready->done p10   861.21 p50   989.59 p90  1853.15  stage memcpy 497.23 us
n=    7168  proxy after 30 ms idle gap p50    46.06 p90   108.53 (steady p50 23.95)
```

All six runs per configuration are summarized in the table above. Each run prints p10/p50/p90.
