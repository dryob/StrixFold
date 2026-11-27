# USB4STREAM transport

## Boundary and status

`tbstream_wire.zig` owns the GPU-free, two-rank byte protocol. `tbstream_device.zig`
owns Linux blocking file descriptors and interruptible deadlines. `tbstream_core.zig`
owns persistent rail workers and failure coordination; `tbstream_gather.zig` implements
`coll.Coll`, and `tbstream_proxy.zig` binds its HIP kernels and mapped coherent slab.
`TRANSPORT=tcp` remains the default; inactive `TBS_*` keys export nothing.
`Model.open` retains its existing `open_coll` injection: the shared `tcp_coll.open`
selects tbstream only for `TF_COLL_KIND=tbstream`, including layer/coll-check callers.
It requires HIP/TP2 and a kit; no TCP tensor fallback is used. HIP transport entry
points can be type-checked without ROCm; this does not build kernels or exercise
hardware. The Owner-attended procedure is separate: [TBSTREAM-TEST.md](TBSTREAM-TEST.md).

The collective contract remains `coll.zig`: identical ordered calls on both ranks,
first error retained, idempotent any-thread abort, bounded close. No reduction or
floating-point arithmetic moves into this transport.

## Configuration and control

The opt-in keys are `TBS_DEVICES` (ordered comma-separated `/dev/tbstreamN` paths),
`TBS_RAILS` (1–4), `TBS_CHUNK_KIB` (1–1024), `TBS_DEADLINE_MS` (1–600000),
`TBS_LAYOUT` (layout v2 snapshot) and `TBS_CONTROL_IP` (rank 0's LAN IPv4 address).
The settings are required when enabled; `serve.conf` contains empty inactive keys.
`TP_STRIPE` must be empty and `COLL_PROXY_STRIPE_KIB` empty or zero. A rail is not
a TCP stripe. Both endpoints use the same ordered indices. Four rails are cable A:
0/2, cable B: 1/3. Device order is protocol identity, not a local discovery order.

`serve_lib.sh` maps these to `TF_TBS_*`, overrides `TF_TP_MASTER` with the explicit
LAN control address, and resolves `TF_COLL_KIND=tbstream`. The control handshake
uses `tbstream_control.handshake` over `tcp_coll.handshake` on the Fan LAN connection. No USB4 IP interface
is needed. Its extra identity text comes from `tbstream_wire.Settings.identity`:
protocol version, ordered device list, rail count, chunk bytes, slot bytes, slot
count and deadline. Existing world, kit and model identity is still compared. This control helper is
host-tested; the proxy calls it before paired device open. A second LAN connection
at `TP_DATA_PORT + 10` carries only terminal error proposals/verdicts and EOF, never
tensor bytes. It exchanges the agreed 16-byte epoch before opening device rings,
so it cannot attach to an unrelated pair. The Fan command reader keeps its own socket.
The raw configuration-file SHA-256 calculation is unchanged: no canonicalization,
implicit key insertion or filtering. An unchanged older configuration resolves
to exactly its previous environment and command.

`tbstream_check.py` checks the v2 snapshot, live configfs attributes and access,
plus the slab memlock requirement. Its normal mode does not open a device: open
allocates rings and the last close sends CLOSE to the peer. `--probe-open` is an
explicit paired maintenance operation, with a subprocess time limit; it must not
run against an existing serving pair. Static `openable` is not an open receipt.
Unit launches inspect the user manager's memlock, shell launches the shell limit.
The check never changes configfs, loads modules or attempts recovery.

## Framing and reconstruction

An exchange carries one rank's bytes into the peer half of the caller's receive
buffer. The caller supplies a session epoch, sequence and packed site. The wire
checks identical transmit/receive length and slot capacity before touching I/O.
Chunks are consecutive intervals of at most `chunk_bytes`, assigned round-robin:
chunk `j` uses rail `j % rails`, its offset is `j * chunk_bytes`. A final short
chunk and rails with no payload are valid. The receive side reconstructs directly
at those offsets. Zero-byte calls still exchange a header on each rail.

Every active rail first exchanges a fixed little-endian header: magic/version,
epoch, sequence, total byte length, site, rail index/count and chunk size. The
expected header is compared byte-for-byte before any payload on that rail is
accepted. It therefore detects stale sessions, wrong calls and swapped rails.
Wire version 2 sends the header in the same gather write as the rail's first
chunk (one round trip per small exchange instead of two). Rank 1 reads and checks
rank 0's header before reading anything else; on a difference it answers with
only its own header, so both ranks compare the same pair and report `Mismatch`. Payload is opaque
and byte-exact; there is no payload checksum beyond the driver's link integrity.
A bounded chunk uses rank-ordered send/receive (rank 0 writes then reads, rank 1
reads then writes), avoiding both endpoints filling their TX queues at once.
With `TF_TBS_WINDOW_KIB` (default two chunks; `0` restores the alternation above)
each rail's single thread instead writes up to that many bytes ahead of what it
has read there, so both directions are on the link while it waits in read. Both
ranks can block in write together only when each has more than one direction's
in-flight capacity (own TX ring plus the peer's RX ring) unread, so the window
must stay below it; it is part of the handshake identity, and its byte layout
and per-rail order are unchanged.
The standalone wire executes rails in deterministic order. The proxy's Engine
starts one persistent worker per selected rail; one owner advances the sequence,
publishes immutable generation work, and waits for every active worker before
publishing done. Calls at most one chunk use rail 0 only; larger calls stripe over
all selected rails concurrently. Workers never overlap generations on a rail.
Each exchange uses one absolute deadline for every rail, header and payload.
Parallel bandwidth and optimal chunk size require hardware measurement.

## Slots, flags and graphs

Reuse `coll.stage` and `coll.collect` without changing kernel or TCP/RDMA ABI.
`tbstream_slots.Shared` is the GPU-free slab mirror; HIP compile-time checks compare
its size and field offsets with `tcp_proxy.Shared`. For generation q: wait for `ready=q` with acquire, validate bytes/site, move
all rails, then publish `done=q` with release. Never publish done after an error.
`consumed` and at least two slots preserve the existing transitive RX reuse rule;
a successful local write alone does not release TX or RX ownership. One sequence
owner allocates q; rail workers only execute its fixed intervals.

The Coll is capturable: only stage/collect kernels enter a graph; device calls
remain on persistent CPU workers. Replayed stage kernels allocate fresh sequences.
`GRAPHS=1` requires the largest captured head gather to fit `COLL_SLOT_KIB`.
Larger eager prompt gathers enqueue alternating stage/collect segments of at most
one slot, retaining rank-major destination offsets across segments. The GPU's
consumed/free-slot rule bounds reuse; there is no unbounded host scratch or LAN
payload path. Oversized capture returns CollectiveFailed and poisons the pair.
Zero-byte frontend calls enqueue nothing and retain matched begin/end semantics.
The shared Coll timer wrappers still count all_gather and prompt_gather; use
`COLL_TIME=sync` with `GRAPHS=0` for drained transport comparisons, not enqueue time.

## Deadline, abort and teardown

The Linux adapter opens `O_RDWR|O_CLOEXEC`, never `O_NONBLOCK`, and performs actual
blocking `read`/`write` calls. It does not poll device readiness: busy-poll driver
modes can reject poll and O_NONBLOCK bypasses in-read RX polling. Short operations
are retried to exact length; EINTR retries only after checking failure/deadline.
A per-operation CLOCK_MONOTONIC POSIX timer targets the calling Linux TID with a
reserved signal installed without SA_RESTART. Periodic wakeups bound the
check-to-syscall race and allow another thread's atomic abort to wake blocked
read/write without closing a descriptor that the kernel still uses. A reserved
signal already in use is a startup error, not overwritten application behavior.
Signal setup must precede worker launch; handler installation is process-lifetime.

The operation budget covers header and payload of an exchange, not a fresh budget
per short syscall or rail. Timeout latches `Timeout`; abort latches `Aborted` only
if no earlier error exists. All subsequent calls return that same first error.
EOF and closed/reset peer map to `PeerLost`; a valid but different header maps to
`Mismatch`; other I/O/setup errors map to `CollectiveFailed`. EINTR is internal and retries until the
exchange deadline, so only that deadline or abort ends an operation. This is also how the backend coexists with
the driver's `busy_poll`/`rx_busy_poll`: the driver's spin loop checks `signal_pending()` and returns
-ERESTARTSYS, and the repeating 10 ms per-thread timer signal makes that an EINTR. EAGAIN/ETIMEDOUT are retried
the same way as a defensive measure only; the trial stream driver returns EAGAIN only for O_NONBLOCK (never used
here) and ETIMEDOUT only while open waits for the peer.
Each I/O thread keeps one deadline timer armed per operation and disarmed after it (deleted when the thread's
loop exits) instead of creating and deleting one per syscall.
Driver EIO is a device fault, not proof of an orderly peer close. Writes block
and consume only newly generated SIGPIPE on their own thread, preserving the
process handler and any signal that was already pending.

Close first aborts and drains owned operations, then closes descriptors exactly
once within a shared one-second budget. `Device.close` receives that absolute
deadline; the Linux adapter interrupts close and never retries a released fd.
If draining expires, close returns `Timeout` and the owner retains the object
and buffers until the outstanding operation exits. The object and caller buffers must outlive all I/O callers. Cross-thread
close alone is not a cancellation mechanism. Pair.fail immediately poisons local
I/O and sets Shared.abort. Rank 1 proposes its first error over the LAN; rank 0
arbitrates and publishes one immutable public verdict to both endpoints. Later
Coll calls use that verdict even if the local wire observed another error first.
With the LAN lost or arbitration expired, only a local first-error fallback can
be guaranteed; same-error convergence requires the functioning control channel.
The control monitor detects peer EOF even with no active GPU request.

Proxy close runs cleanup under a separate one-second watchdog: abort, stop the
slot owner, drain/join rail workers, close devices/control, drain the remembered
GPU stream, then free the slab. If a worker, driver close, GPU wait or free cannot
finish, it shuts down the failure socket and fail-stops the process with exit 70;
returning to Model.close would free buffers still owned by I/O/GPU. The external
pair supervisor must reap both ranks and perform recovery. Startup unwind also
fail-stops rather than freeing outstanding engine ownership. No driver module or
configfs reset is attempted automatically; uninterruptible kernel sleep remains
a hardware recovery problem.

## Host checks

From the repository root, `ZIG=/path/to/zig bash tools/zig/check_tbstream_hip_sema.sh`
translates the HIP ABI header and analyzes both `tcp_coll.open` and
`tbstream_proxy.open` with `-fno-emit-bin`. It needs neither ROCm nor device access.
`zig build test` runs the socket-backed Core tests, including oversized slot and
skipped-ready rejection before `done`; `zig build test-server` checks the server.

`python3 -m unittest discover -s tools/dsv41-hip -p 'test_*.py'` runs the serving
fixtures. `test_serve_tbstream.py` needs source Git history at `89dd6b7` to compare
the old TCP/RDMA environment and argv byte-for-byte; a source archive without that
history is not sufficient for those four compatibility tests.

## Driver provenance and 待實測

The source contract is the USB4STREAM driver's `tools/pingpong.c` (blocking exact
I/O, monotonic timer and repeating deadline signal), `tools/stream_mem_bench.c`,
`docs/INSTALL-AND-TEST.md` (layout v2, open side effects),
`docs/QUEUES-AND-RECOVERY.md` and `docs/RECOVERY-2026-10-16.md` (retained/quarantined
contexts and recovery limits), and `tools/lab/usb4stream_describe.py` (derived
openable state). Host socket fixtures test userspace behavior, not driver health.

待實測：

- Whether every deployed driver's open/read/write/last-close wait is interruptible,
  including the reported four-stream failure direction; a kernel task stuck in
  uninterruptible sleep cannot be made bounded by a userspace signal.
- Deadline signal overhead versus the driver's in-read polling and normal latency;
  whether a targeted deadline plus an explicit abort retick is preferable.
- Paired open order, negotiated HopIDs, close/CLOSE latency, and safe re-open after
  abort without retained rings or quarantine. Do not reset a live serving device.
- Concurrent 1/2/4-rail throughput, duplex fairness, chunk sizes and cable/index
  mapping in both directions, including unequal lengths and rail loss.
- Large prompt gathers, slot reuse, graph replay and eager-versus-captured token
  identity with the exact HIP build, checkpoint and settings.
- External supervisor recovery when interruptible cancellation fails in the kernel.
  Host tests cannot establish a clean hardware pair shutdown or any speedup.
