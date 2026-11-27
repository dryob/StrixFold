# USB4STREAM transport

## Boundary and status

`tbstream_wire.zig` owns the GPU-free, two-rank byte protocol. `tbstream_device.zig`
owns Linux blocking file descriptors and interruptible deadlines. `TRANSPORT=tcp`
remains the default; inactive `TBS_*` keys export nothing. The proxy, model routing
and device acceptance belong to the subsequent collective integration. Selecting
`tbstream` before that integration must fail, never fall back silently to TCP.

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
host-tested; the collective open currently returns `TbstreamNeedsProxy` before
opening data links. The subsequent proxy must call the helper before paired open.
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
expected header is compared byte-for-byte before any payload on that rail. It
therefore detects stale sessions, wrong calls and swapped rails. Payload is opaque
and byte-exact; there is no payload checksum beyond the driver's link integrity.
A bounded chunk uses rank-ordered send/receive (rank 0 writes then reads, rank 1
reads then writes), avoiding both endpoints filling their TX queues at once.
This initial wire executes rails in deterministic order; the integration may run
independent rail workers concurrently using the same framing and failure latch.
It must not reorder bytes on an individual rail or overlap two generations there.
Parallel bandwidth and optimal chunk size require hardware measurement.

## Slots, flags and graphs

Reuse `tcp_proxy.Shared`, `Slot`, `coll.stage` and `coll.collect` without changing
ABI. For generation q: wait for `ready=q` with acquire, validate bytes/site, move
all rails, then publish `done=q` with release. Never publish done after an error.
`consumed` and at least two slots preserve the existing transitive RX reuse rule;
a successful local write alone does not release TX or RX ownership. One sequence
owner allocates q; rail workers only execute its fixed intervals.

A wire is not itself capturable. The subsequent proxy is capturable because only
stage/collect kernels enter the graph; blocking device calls remain on CPU worker
threads. `GRAPHS=1` still requires the largest captured head gather to fit the slot.
For larger eager prompt gathers, integration must use bounded tbstream chunks;
using LAN TCP for large gathers would defeat the opt-in data transport. Graph
capture must reject an oversized gather, as the existing proxy does.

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
`Mismatch`; other I/O/setup errors map to `CollectiveFailed`. EINTR is internal.
Driver EIO is a device fault, not proof of an orderly peer close. Writes block
and consume only newly generated SIGPIPE on their own thread, preserving the
process handler and any signal that was already pending.

Close first aborts and drains owned operations, then closes descriptors exactly
once within a shared one-second budget. `Device.close` receives that absolute
deadline; the Linux adapter interrupts close and never retries a released fd.
If draining expires, close returns `Timeout` and the owner retains the object
and buffers until the outstanding operation exits. The object and caller buffers must outlive all I/O callers. Cross-thread
close alone is not a cancellation mechanism. The subsequent proxy must propagate
a wire failure to `Shared.abort` and shut down the LAN control connection so the
other rank also fails, rather than waiting for a fresh data request. It must
bound joins and GPU drain; a non-interruptible kernel fault requires the external
pair supervisor to terminate both processes. Never free a slab still used by a
worker or GPU. No driver module/configfs reset is attempted automatically.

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
