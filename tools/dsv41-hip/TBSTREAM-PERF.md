# tbstream per-call overhead

Host-only timing tool: `ZIG=/home/mesugaki/opt/zig-0.17.0/zig bash tools/zig/tbstream_perf.sh`
(`zig/src/families/dsv41/tbstream_perf.zig`; `TBS_PERF_ITERS` sets iterations; also runs as a 40-iteration
smoke test inside `zig build test`). It drives the production `Wire`, `Engine`, `Core` and `Posix` device code
over a socketpair "rail" (1 rail, 64 KiB chunks, 8 × 4352 KiB slots, the DS41 settings) with host stand-ins for
`coll.stage`/`coll.collect`. Sections:

- `devop`: one 64 B Posix write+read that never blocks against raw write+read (timer/sigmask wrapper cost).
- `link`: raw write-then-read ping-pong; the loopback floor for one exchange.
- `wire`: `Wire.exchange` on both ranks; device calls and in-call time per exchange on rank 0.
- `proxy`: slot `ready` → `done` through Core + Engine rail workers.
- `gap`: the same 7 KiB gather after a 30 ms idle gap (proxy sleep/wake penalty).
- `stage`: host memcpy into the slot (GPU staging itself cannot be measured on this host).

Loopback times are not USB4 times; the useful quantities are the *differences* between sections and the device
call counts, which carry over to the real link (each extra round trip costs one real RTT, 9–18 µs at 1 KiB).

## Baseline (7bdf2b9, this host, ReleaseFast)

```
tbstream perf (host loopback socketpair, 1 rail, chunk 64 KiB, slot 4352 KiB, iters 2000)
devop  64B write+read  raw p50 1.61 us  posix p50 4.06 us  wrapper overhead/op 1.23 us
n=       0  link p50     0.02 p90     0.02  wire p50    10.60 p90    14.12  devcalls/call 2.0  in-call 11.16 us
n=    1024  link p50     5.34 p90     8.13  wire p50    24.09 p90    29.62  devcalls/call 4.0  in-call 24.23 us
n=    7168  link p50    10.30 p90    12.09  wire p50    25.13 p90    32.29  devcalls/call 4.0  in-call 26.04 us
n=   65536  link p50    21.17 p90    25.69  wire p50    38.82 p90    44.58  devcalls/call 4.0  in-call 39.11 us
n= 1048576  link p50   279.48 p90   327.00  wire p50   500.13 p90   637.93  devcalls/call 34.3  in-call 560.84 us
n= 4456448  link p50  1432.03 p90  1564.13  wire p50  2279.77 p90  3035.74  devcalls/call 145.8  in-call 2379.29 us
n=    1024  proxy ready->done p50    35.25 p90    41.89  stage memcpy 0.07 us
n=    7168  proxy ready->done p50    37.55 p90    53.79  stage memcpy 0.23 us
n=   65536  proxy ready->done p50    56.71 p90    69.56  stage memcpy 1.88 us
n= 1048576  proxy ready->done p50   753.03 p90  1174.71  stage memcpy 134.54 us
n= 4456448  proxy ready->done p50  3489.15 p90  5284.25  stage memcpy 512.39 us
n=    7168  proxy after 30 ms idle gap p50   286.57 p90  3945.85 (steady p50 59.44)
```

Breakdown at the decode size (1–7 KiB):
- handshake: the 64 B header is a full write/read round trip before the payload (4 device calls, 2 RTTs per
  exchange); `wire` − `link` ≈ 13–15 µs on loopback, one extra real RTT (9–18 µs) on USB4.
- chunk syscalls: each device op creates, arms and deletes a POSIX timer and swaps the signal mask
  (≈ 1.2 µs/op here, 4 ops/call); large slots alternate 64 KiB write/read half-duplex (≈ 150 calls for 4.25 MiB,
  `wire` ≈ 1.6–2× `link`).
- proxy wake-up: Core → rail worker → Core handoff adds ≈ 12–15 µs; after an idle gap > 20 ms the spinning
  threads fall into 50 µs nanosleeps (plus timer slack) and one gather costs 170–290 µs.
- staging: host memcpy is negligible for decode sizes (< 0.3 µs).
