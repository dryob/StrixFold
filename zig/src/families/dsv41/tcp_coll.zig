//! tcp_host: the TP2 collectives over host-staged TCP on the USB4 links (tools/dsv41-hip/COLLECTIVES-DESIGN.md
//! sections 2-3). Each all-gather copies this rank's block to pinned memory once the stream reaches it, exchanges it
//! with the peer over tcp_wire (spinning, SO_BUSY_POLL, one socket per cable), and queues the peer's block and its own
//! block into `recv` on the caller's stream. Eager only (capturable = false): the host thread blocks in the call. Split
//! (coll.Coll.gatherBegin / gatherEnd), the copies start at the begin on a copy stream and the host thread blocks only
//! in the end, so the GPU runs the work queued in between while the bytes move.
//!
//! Opening it: the peers' handshake on the ranks' control link (fan.zig's Link) compares coll.Identity plus this
//! transport's settings and refuses the open on a difference, naming the fields; then the data links connect with the
//! session epoch both ranks drew. Settings (environment, read by both ranks, compared in the handshake):
//!   TF_TP_DATA_PORT   first data port (default: the control link's port + 16; link i uses port + i)
//!   TF_TP_STRIPE      rank 0's address on the second cable, e.g. 10.40.1.1 (default: one data link)
//!   TF_COLL_STRIPE_MIB  payloads of at least this many MiB are split over both links (default 4)
//!   TF_COLL_RTO_MIN_US  TCP_RTO_MIN_US per data socket (default 8000; 0 keeps the kernel's 200 ms floor)
//!   TF_COLL_PROGRESS_MS once the peer's bytes of a call flow, nothing moving this long fails it (default 2000)
//!   TF_COLL_KIND      host (default; eager only), proxy (tcp_proxy.zig, capturable) or rdma (rdma_proxy.zig)
//!   TF_COLL_PIPE_MIB  gathers of at least this many MiB are pipelined in chunks (default 8; 0 disables): the copy
//!                     of chunk k+1 to host memory and the upload of chunk k-1 overlap the exchange of chunk k; the
//!                     own block's copy runs on the copy stream too, off the caller's stream
//!   TF_COLL_CHUNK_MIB the chunk size of a pipelined gather (default 4)
//!   TF_COLL_STAGING   dma (default): hipMemcpyDtoHAsync/HtoDAsync through ordinary pinned memory; blit: mapped
//!                     coherent pinned memory with device-side copies on the stream. Measured alike (DSpark round
//!                     11.6-11.7 ms dma vs 12.2-12.7 ms blit, transport alone ~5.5 ms): the cost is the per-call
//!                     synchronization, not the copy engine
//!   TF_COLL_GPU_WAIT_S  a GPU wait longer than this many seconds fails the collective (1-600, default 10): tcp_host's
//!                     host waits (this rank's block reaching pinned memory, the previous upload) and tcp_proxy's
//!                     device waits (a free slot, the peer's block); plus TF_COLL_PROGRESS_MS: a late peer's limit
//! and one that is this rank's own (not compared): TF_COLL_GPU_WARN_S (0-600, default 2; 0: never), a GPU wait longer
//! than this many seconds is logged when it ends, one line (rank, operation, site, bytes, chunk, ms, outcome);
//! TF_COLL_LINK_THREADS (1: the second link and tcp_host's chunked gathers on threads of their own; off by default),
//! TF_COLL_PROMPT_WAIT (spin, the default: the old spinning; mwaitx: a prompt-phase wait spins 20 us, then waits on its
//! word with AMD's MONITORX/MWAITX, or parks after a long quiet; block: parks) and TF_COLL_DECODE_WAIT (spin, the
//! default, or mwaitx) — those are this rank's own host scheduling too, so the peer's value is neither compared nor
//! needed: the same calls move the same bytes at the same points either way (host_wait.zig)
const std = @import("std");
const gpu = @import("gpu");
const coll = @import("coll.zig");
const Fan = @import("fan.zig").Fan;
const Link = @import("link.zig").Link;
const wire = @import("tcp_wire.zig");
const host_wait = @import("host_wait.zig");

const c = std.c;
const hello_magic: u32 = 0x31484354; // "TCH1"

/// Settings both ranks must agree on (part of the handshake text).
pub const Staging = enum { blit, dma };

pub const Settings = struct {
    data_port: u16,
    staging: Staging = .dma,
    pipe_min: usize = 8 << 20,
    chunk: usize = 4 << 20,
    stripe: ?[4]u8,
    opt: wire.Options,
    /// a GPU wait longer than this fails: tcp_host's (this rank's block reaching pinned memory, the previous upload
    /// finishing) and tcp_proxy's device waits (TF_COLL_GPU_WAIT_S)
    gpu_wait_ns: u64 = 10 * std.time.ns_per_s,
    /// a GPU wait longer than this is logged when it ends (TF_COLL_GPU_WARN_S; 0: never); not in the handshake
    gpu_warn_ns: u64 = 2 * std.time.ns_per_s,
    /// a prompt-phase wait's spinning and parking (TF_COLL_PROMPT_WAIT: spin unless set); this rank's own, not in the
    /// handshake
    wait: host_wait.Settings = .{ .mode = .spin },
    /// a decode round's wait (TF_COLL_DECODE_WAIT: spin, the default, or mwaitx); this rank's own too
    decode: host_wait.Settings = .{ .mode = .spin, .fallback = .spin },
};

/// One GPU wait's clock, GPU-free (the host tests drive it): past `limit_ns` it has expired; `slow` once it is past
/// `warn_ns` (0: never).
pub const WaitClock = struct {
    t0: u64,
    limit_ns: u64,
    warn_ns: u64,

    pub fn expired(w: WaitClock, now: u64) bool {
        return now -| w.t0 > w.limit_ns;
    }

    pub fn slow(w: WaitClock, now: u64) bool {
        return w.warn_ns > 0 and now -| w.t0 > w.warn_ns;
    }

    pub fn ms(w: WaitClock, now: u64) u64 {
        return (now -| w.t0) / std.time.ns_per_ms;
    }
};

pub const TcpColl = struct {
    gpa: std.mem.Allocator,
    ctx: *const gpu.Context,
    d: *const gpu.Driver,
    rank: u32,
    w: wire.Wire,
    /// for the gate's waits (a prompt-phase wait watches or parks on this rank's gate/io)
    io: std.Io,
    /// what a prompt-phase wait does (TF_COLL_PROMPT_WAIT), and what a decode round's does (TF_COLL_DECODE_WAIT)
    wait: host_wait.Plan,
    decode: host_wait.Plan,
    /// prompt-phase waiters wait here: the worker's hand-off, completion and stop bump and wake it
    gate: host_wait.Gate = .{},
    tx: ?gpu.HostBuffer = null,
    rx: ?gpu.HostBuffer = null,
    staged: gpu.Event,
    uploaded: gpu.Event,
    /// pipelined gathers: their copies run on this stream, ordered after the caller's stream by `start`
    copy: gpu.Stream,
    start: gpu.Event,
    chunk_ready: [max_chunks]gpu.Event,
    pipe_min: usize,
    chunk: usize,
    upload_pending: bool = false,
    gpu_wait_ns: u64,
    gpu_warn_ns: u64,
    staging: Staging,
    /// device addresses of tx and rx (blit staging: mapped pinned memory)
    tx_dev: u64 = 0,
    rx_dev: u64 = 0,
    gpu_failed: std.atomic.Value(u32) = .init(0),
    reason: std.atomic.Value(u32) = .init(0),
    /// the gather begun by gatherBegin, which gatherEnd exchanges (or awaits from the async worker)
    begun: ?Begun = null,
    /// the upload `uploaded` marks (its gather), for waitUploaded's log line
    uploading: Wait = .{ .op = "upload", .site = .{ .phase = .test_only, .layer = 0 }, .bytes = 0 },
    /// persistent background worker started at gatherBegin so TCP exchange + H2D upload overlap the engine thread's
    /// submission of the other split half and Engram read-ahead
    worker: ?std.Thread = null,
    worker_stop: std.atomic.Value(u32) = .init(0),
    worker_gen: std.atomic.Value(u64) = .init(0),
    worker_done: std.atomic.Value(u64) = .init(0),
    worker_job: Begun = undefined,
    worker_err: ?coll.Error = null,

    const vtable: coll.Coll.VTable = .{ .all_gather = allGather, .abort = abort, .close = close, .gather_begin = gatherBegin, .gather_end = gatherEnd, .check = check, .counts = counts };

    fn counts(ptr: *anyopaque) coll.Coll.Counts {
        const t: *TcpColl = @ptrCast(@alignCast(ptr));
        return .{ .host = t.w.seq };
    }

    fn check(ptr: *anyopaque) coll.Error!void {
        const t: *TcpColl = @ptrCast(@alignCast(ptr));
        if (t.status()) |e| return e;
    }
    const max_chunks = 64;

    /// A begun gather: its chunks' copies to pinned memory (and the own block's copy) queued on the copy stream.
    /// `whole`: blit staging, gathered in one piece at the end instead. `async_gen`: > 0 when handed to `worker`.
    const Begun = struct { site: coll.Site, send: u64, recv: u64, bytes: usize, chunk: usize, n: usize, whole: bool = false, async_gen: u64 = 0 };

    pub fn coll_(t: *TcpColl) coll.Coll {
        return .{ .ptr = t, .vtable = &vtable, .rank = t.rank, .world = 2, .capturable = false };
    }

    fn ensure(t: *TcpColl, bytes: usize) coll.Error!void {
        if (t.tx) |b| if (b.bytes.len >= bytes) return;
        // grow both staging buffers (rare: the largest call sets the size); an upload still reading rx must finish first
        try t.waitUploaded();
        const n = std.mem.alignForward(usize, @max(bytes, 1 << 20), 1 << 20);
        if (t.tx) |*b| b.free();
        if (t.rx) |*b| b.free();
        t.tx = null;
        t.rx = null;
        const flags: gpu.HostFlags = if (t.staging == .blit) .{ .mapped = true, .coherent = true } else .{};
        t.tx = gpu.HostBuffer.allocFlags(t.d, n, flags) catch return t.gpuFail();
        t.rx = gpu.HostBuffer.allocFlags(t.d, n, flags) catch return t.gpuFail();
        if (t.staging == .blit) {
            t.tx_dev = t.tx.?.device() catch return t.gpuFail();
            t.rx_dev = t.rx.?.device() catch return t.gpuFail();
        }
    }

    fn gpuFail(t: *TcpColl) coll.Error {
        t.gpu_failed.store(1, .release);
        t.w.abort();
        return error.CollectiveFailed;
    }

    fn mapWire(t: *TcpColl, e: wire.Error) coll.Error {
        if (t.gpu_failed.load(.acquire) != 0) return error.CollectiveFailed;
        return switch (e) {
            error.PeerLost => error.PeerLost,
            error.Timeout => error.Timeout,
            error.Mismatch => error.Mismatch,
            error.Aborted => error.Aborted,
            error.SocketFailed => error.CollectiveFailed,
        };
    }

    fn status(t: *TcpColl) ?coll.Error {
        if (t.gpu_failed.load(.acquire) != 0) return error.CollectiveFailed;
        return if (t.w.status()) |e| t.mapWire(e) else null;
    }

    /// What a GPU wait is for, for its log line: this rank's block reaching pinned memory (staged), a pipelined
    /// gather's chunk k + 1 of n reaching it (chunk), or the previous gather's upload out of rx finishing (upload).
    const Wait = struct { op: []const u8, site: coll.Site, bytes: usize, chunk: usize = 0, chunks: usize = 1 };

    /// The plan a wait at `site` uses: a prompt pass's (TF_COLL_PROMPT_WAIT) or a decode round's (TF_COLL_DECODE_WAIT).
    fn planAt(t: *const TcpColl, site: coll.Site) host_wait.Plan {
        return if (coll.promptPhase(site.phase)) t.wait else t.decode;
    }

    /// Whether a wait at `site` leaves its own spin for the gate/primitive: a decode round's not by default (its waits
    /// sit on the round's critical path), a prompt pass's by default (host_wait.zig).
    fn quiet(t: *const TcpColl, site: coll.Site) bool {
        return t.planAt(site).gated();
    }

    /// Spins on `ev` until it completes, the wire fails (abort, or the peer's failure seen earlier), or the GPU wait
    /// deadline passes. With a spin plan this is the old spinning throughout; with block or mwaitx the wait spins
    /// `p.spin_ns` and then polls with a pause (host_wait.pollPause: a sleep, or an MWAITX with the timer — a GPU event
    /// exposes no word to monitor) after checking the status and the deadline every poll. A wait that ends past the
    /// warn threshold, fails or passes the deadline logs one line as it ends.
    fn spinEvent(t: *TcpColl, ev: gpu.Event, what: Wait) coll.Error!void {
        const clock: WaitClock = .{ .t0 = wire.monotonicNs(), .limit_ns = t.gpu_wait_ns, .warn_ns = t.gpu_warn_ns };
        const plan = t.planAt(what.site);
        const parking = plan.gated();
        const spin_until = clock.t0 + plan.spin_ns;
        var spins: u32 = 0;
        while (true) {
            const ok = ev.done() catch return t.gpuFail();
            if (ok) {
                if (spins >= 256) {
                    const now = wire.monotonicNs();
                    if (clock.slow(now)) t.logWait(what, clock.ms(now), "done");
                }
                return;
            }
            spins +%= 1;
            if (!parking) {
                if (spins % 256 == 0) {
                    const now = wire.monotonicNs();
                    if (t.status()) |e| {
                        t.logWait(what, clock.ms(now), @errorName(e));
                        return e;
                    }
                    if (clock.expired(now)) {
                        t.logWait(what, clock.ms(now), "past TF_COLL_GPU_WAIT_S, aborting the collective (Timeout)");
                        t.w.abort();
                        return error.Timeout;
                    }
                }
                std.atomic.spinLoopHint();
                continue;
            }
            const now = wire.monotonicNs();
            if (now < spin_until) {
                std.atomic.spinLoopHint();
                continue;
            }
            if (t.status()) |e| {
                t.logWait(what, clock.ms(now), @errorName(e));
                return e;
            }
            if (clock.expired(now)) {
                t.logWait(what, clock.ms(now), "past TF_COLL_GPU_WAIT_S, aborting the collective (Timeout)");
                t.w.abort();
                return error.Timeout;
            }
            host_wait.pollPause(plan);
        }
    }

    fn logWait(t: *TcpColl, what: Wait, ms: u64, outcome: []const u8) void {
        std.log.warn("collectives: rank {d} tcp_host waited {d} ms for its GPU ({s}, {s} layer {d}, {d} bytes, chunk {d} of {d}, after exchange {d}): {s}", .{
            t.rank, ms, what.op, @tagName(what.site.phase), what.site.layer, what.bytes, what.chunk + 1, what.chunks, t.w.seq, outcome,
        });
    }

    /// One exchange on the wire; a failure logs one line (site, bytes, chunk, how long it ran, the wire's reason).
    fn exchange(t: *TcpColl, site: coll.Site, tx: []const u8, rx: []u8, chunk: usize, chunks: usize) coll.Error!void {
        const t0 = wire.monotonicNs();
        const site_word = (@as(u32, @intFromEnum(site.phase)) << 16) | site.layer;
        t.w.exchange(site_word, tx, rx) catch |e| {
            std.log.warn("collectives: rank {d} tcp_host exchange {d} failed after {d} ms ({s} layer {d}, {d} bytes, chunk {d} of {d}): {s} ({s})", .{
                t.rank, t.w.seq, (wire.monotonicNs() -| t0) / std.time.ns_per_ms, @tagName(site.phase), site.layer, tx.len, chunk + 1, chunks, @errorName(e), std.mem.sliceTo(&t.w.why, 0),
            });
            return t.mapWire(e);
        };
        if (t.gpu_warn_ns > 0 and t.w.peer_wait_ns > t.gpu_warn_ns) std.log.warn("collectives: rank {d} tcp_host exchange {d} waited {d} ms for the peer's arrival ({s} layer {d}, {d} bytes, chunk {d} of {d})", .{
            t.rank, t.w.seq, t.w.peer_wait_ns / std.time.ns_per_ms, @tagName(site.phase), site.layer, tx.len, chunk + 1, chunks,
        });
    }

    fn waitUploaded(t: *TcpColl) coll.Error!void {
        if (!t.upload_pending) return;
        try t.spinEvent(t.uploaded, t.uploading);
        t.upload_pending = false;
    }

    /// A call between gatherBegin and gatherEnd, or an end without a begin: the ranks' sequences can no longer be trusted,
    /// so the collective fails here (and the peer's next call with it).
    fn misuse(t: *TcpColl, what: []const u8) coll.Error {
        std.log.err("collectives: {s}", .{what});
        return t.gpuFail();
    }

    fn allGather(ptr: *anyopaque, stream: gpu.Stream, site: coll.Site, send: u64, recv: u64, bytes: usize) coll.Error!void {
        const t: *TcpColl = @ptrCast(@alignCast(ptr));
        if (t.status()) |e| return e;
        if (t.begun != null) return t.misuse("an all-gather while a begun gather is pending");
        if (bytes == 0) return;
        if (t.pipe_min > 0 and bytes >= t.pipe_min and t.staging == .dma) {
            try gatherBegin(ptr, stream, site, send, recv, bytes);
            return gatherEnd(ptr, stream);
        }
        try t.ensure(bytes);
        try t.waitUploaded(); // rx is about to be overwritten
        const tx = t.tx.?.bytes[0..bytes];
        const rx = t.rx.?.bytes[0..bytes];
        // this rank's block, once the stream reaches it
        if (t.staging == .blit) {
            gpu.copyD2DAsync(t.d, stream.handle, t.tx_dev, send, bytes) catch return t.gpuFail();
        } else {
            t.d.check(t.d.api.hipMemcpyDtoHAsync(@ptrCast(tx.ptr), gpu.abi.ptr(send), bytes, stream.handle), "hipMemcpyDtoHAsync") catch return t.gpuFail();
        }
        t.staged.record(stream) catch return t.gpuFail();
        try t.spinEvent(t.staged, .{ .op = "staged", .site = site, .bytes = bytes });
        try t.exchange(site, tx, rx, 0, 1);
        // the peer's block and this rank's own, in the stream's order
        const peer: u64 = 1 - t.rank;
        if (t.staging == .blit) {
            gpu.copyD2DAsync(t.d, stream.handle, recv + peer * bytes, t.rx_dev, bytes) catch return t.gpuFail();
        } else {
            gpu.uploadPinned(t.d, stream, recv + peer * bytes, rx) catch return t.gpuFail();
        }
        t.uploaded.record(stream) catch return t.gpuFail();
        t.upload_pending = true;
        t.uploading = .{ .op = "upload", .site = site, .bytes = bytes };
        const own = recv + @as(u64, t.rank) * bytes;
        if (own != send) gpu.copyD2DAsync(t.d, stream.handle, own, send, bytes) catch return t.gpuFail();
    }

    /// The first half of a gather (coll.Coll.gatherBegin), and of every large one (>= pipe_min, in chunks): after the
    /// caller's stream reaches this point, the copy stream copies each chunk to pinned memory and then the own block
    /// into `recv`; nothing waits here. Both ranks split the same size the same way (the chunk size is in the
    /// handshake), so their sequences stay in step.
    fn gatherBegin(ptr: *anyopaque, stream: gpu.Stream, site: coll.Site, send: u64, recv: u64, bytes: usize) coll.Error!void {
        const t: *TcpColl = @ptrCast(@alignCast(ptr));
        if (t.status()) |e| return e;
        if (t.begun != null) return t.misuse("a gather begun while another is pending");
        if (t.staging != .dma or bytes == 0) {
            t.begun = .{ .site = site, .send = send, .recv = recv, .bytes = bytes, .chunk = 0, .n = 0, .whole = true };
            return;
        }
        try t.ensure(bytes);
        const chunk = if (t.pipe_min > 0 and bytes >= t.pipe_min) @max(t.chunk, (bytes + max_chunks - 1) / max_chunks) else bytes;
        const n = (bytes + chunk - 1) / chunk;
        const tx = t.tx.?.bytes[0..bytes];
        t.start.record(stream) catch return t.gpuFail();
        t.copy.wait(t.start) catch return t.gpuFail();
        for (0..n) |k| {
            const off = k * chunk;
            const len = @min(chunk, bytes - off);
            t.d.check(t.d.api.hipMemcpyDtoHAsync(@ptrCast(tx.ptr + off), gpu.abi.ptr(send + off), len, t.copy.handle), "hipMemcpyDtoHAsync") catch return t.gpuFail();
            t.chunk_ready[k].record(t.copy) catch return t.gpuFail();
        }
        // the own block off the caller's stream, while the wire runs
        const own = recv + @as(u64, t.rank) * bytes;
        if (own != send) gpu.copyD2DAsync(t.d, t.copy.handle, own, send, bytes) catch return t.gpuFail();
        var b: Begun = .{ .site = site, .send = send, .recv = recv, .bytes = bytes, .chunk = chunk, .n = n };
        if (t.worker != null) {
            const gen = t.worker_gen.load(.monotonic) + 1;
            b.async_gen = gen;
            t.worker_job = b;
            t.worker_err = null;
            t.begun = b;
            t.worker_gen.store(gen, .release);
            if (t.wait.gated()) t.gate.wake(t.io); // a waiting worker takes the hand-off (a parked or a monitoring one)
        } else {
            t.begun = b;
        }
    }

    /// Runs a begun gather's chunk loop: wait for each chunk's D2H, exchange over tcp_wire, and queue its H2D upload.
    fn runBegun(t: *TcpColl, b: Begun) coll.Error!void {
        if (t.status()) |e| return e;
        try t.waitUploaded(); // rx is about to be overwritten
        const tx = t.tx.?.bytes[0..b.bytes];
        const rx = t.rx.?.bytes[0..b.bytes];
        const peer: u64 = 1 - t.rank;
        for (0..b.n) |k| {
            const off = k * b.chunk;
            const len = @min(b.chunk, b.bytes - off);
            try t.spinEvent(t.chunk_ready[k], .{ .op = "chunk", .site = b.site, .bytes = b.bytes, .chunk = k, .chunks = b.n });
            try t.exchange(b.site, tx[off..][0..len], rx[off..][0..len], k, b.n);
            gpu.uploadPinned(t.d, t.copy, b.recv + peer * b.bytes + off, rx[off..][0..len]) catch return t.gpuFail();
        }
        t.uploaded.record(t.copy) catch return t.gpuFail();
        t.upload_pending = true;
        t.uploading = .{ .op = "upload", .site = b.site, .bytes = b.bytes, .chunk = b.n - 1, .chunks = b.n };
    }

    fn workerLoop(t: *TcpColl) void {
        host_wait.nameThread("tf-coll-worker");
        const ctx_ok = if (t.ctx.makeCurrent()) |_| true else |err| blk: {
            std.log.warn("tcp_coll: the exchange worker could not make the GPU context current ({s}); collectives fail", .{@errorName(err)});
            const failed = t.gpuFail();
            std.debug.assert(failed == error.CollectiveFailed);
            break :blk false;
        };
        var seen: u64 = 0;
        var idle_since: u64 = 0;
        var gate_seen: u32 = @atomicLoad(u32, &t.gate.seq, .acquire);
        while (t.worker_stop.load(.acquire) == 0) {
            const gen = t.worker_gen.load(.acquire);
            if (gen == seen) {
                // mwaitx: MONITORX/MWAITX on the gate's count, so the hand-off's store wakes it at once
                // (and a long idle still parks on the futex); block: the same, parked; spin: the old 20 ms window, then
                // sleeps (host_wait.zig)
                if (t.wait.gated()) {
                    gate_seen = t.gate.wait(t.io, gate_seen, t.wait);
                } else workerIdleWait(&idle_since);
                continue;
            }
            idle_since = 0;
            seen = gen;
            t.worker_err = if (!ctx_ok) error.CollectiveFailed else if (t.runBegun(t.worker_job)) |_| null else |e| e;
            t.worker_done.store(gen, .release);
            // a waiter at this gather's site wakes on the completion (a parked one's broadcast, a monitor's store)
            if (t.quiet(t.worker_job.site)) t.gate.wake(t.io);
        }
    }

    fn workerIdleWait(idle_since: *u64) void {
        const now = wire.monotonicNs();
        if (idle_since.* == 0) idle_since.* = now;
        const idle = now - idle_since.*;
        if (idle <= 20 * std.time.ns_per_ms) return std.atomic.spinLoopHint();
        const ns: u64 = if (idle > std.time.ns_per_s) std.time.ns_per_ms else 50 * std.time.ns_per_us;
        var ts: c.timespec = .{ .sec = 0, .nsec = @intCast(ns) };
        _ = c.nanosleep(&ts, null);
    }

    /// Waits for the worker's completion of the gather it was handed: a bare spin on a spin plan (decode's default, as
    /// before); otherwise a brief spin, then a wait on the gate (a park, or MONITORX/MWAITX on its count) that the
    /// worker's completion wakes. The worker always publishes the completion, a failed gather's too, so this is
    /// bounded without a stop.
    fn awaitWorker(t: *TcpColl, b: Begun) coll.Error!void {
        const gen = b.async_gen;
        const plan = t.planAt(b.site);
        if (!plan.gated()) {
            while (t.worker_done.load(.acquire) != gen) std.atomic.spinLoopHint();
            return;
        }
        var seen: u32 = @atomicLoad(u32, &t.gate.seq, .acquire);
        while (t.worker_done.load(.acquire) != gen) seen = t.gate.wait(t.io, seen, plan);
    }

    /// The second half: awaits the async worker (or runs synchronously if no worker), then orders the caller's stream
    /// after the last chunk's upload (and the own block's copy before it).
    fn gatherEnd(ptr: *anyopaque, stream: gpu.Stream) coll.Error!void {
        const t: *TcpColl = @ptrCast(@alignCast(ptr));
        const b = t.begun orelse return t.misuse("a gather ended that was never begun");
        t.begun = null;
        if (b.whole) {
            if (t.status()) |e| return e;
            return allGather(ptr, stream, b.site, b.send, b.recv, b.bytes);
        }
        if (b.async_gen != 0) {
            try t.awaitWorker(b);
            if (t.worker_err) |e| return e;
            if (t.status()) |e| return e;
        } else {
            try t.runBegun(b);
        }
        stream.wait(t.uploaded) catch return t.gpuFail();
    }

    fn abort(ptr: *anyopaque, reason: coll.Reason) void {
        const t: *TcpColl = @ptrCast(@alignCast(ptr));
        _ = t.reason.cmpxchgStrong(0, @as(u32, @intFromEnum(reason)) + 1, .acq_rel, .acquire);
        t.w.abort();
    }

    fn close(ptr: *anyopaque) void {
        const t: *TcpColl = @ptrCast(@alignCast(ptr));
        // Abort first so an in-flight async gather worker exits spinEvent / exchange before teardown (no worker: the
        // wire closes as before)
        if (t.worker != null) t.w.abort();
        t.worker_stop.store(1, .release);
        if (t.wait.gated()) t.gate.wake(t.io); // a waiting worker takes the stop (a parked or a monitoring one)
        var worker_idle = true;
        if (t.worker) |th| {
            const want = t.worker_gen.load(.acquire);
            const t0 = wire.monotonicNs();
            while (t.worker_done.load(.acquire) != want and wire.monotonicNs() - t0 < 2 * std.time.ns_per_s) std.atomic.spinLoopHint();
            if (t.worker_done.load(.acquire) == want) {
                th.join();
                t.worker = null;
            } else {
                worker_idle = false;
            }
        }
        t.w.close(std.time.ns_per_s);
        // the copy stream may still write tx (a begun or failed chunked gather's copies) or read rx: a bounded wait
        // for it before the buffers go, else they leak below
        const copy_idle = if (t.copy.synchronizeFor(2 * std.time.ns_per_s)) |_| true else |_| false;
        // an upload may still read rx: give it a bounded time before the buffers go
        if (t.upload_pending) {
            const t0 = wire.monotonicNs();
            while (wire.monotonicNs() - t0 < 2 * std.time.ns_per_s) {
                const ok = t.uploaded.done() catch break;
                if (ok) {
                    t.upload_pending = false;
                    break;
                }
            }
        }
        if (worker_idle and copy_idle and !t.upload_pending) {
            if (t.tx) |*b| b.free();
            if (t.rx) |*b| b.free();
        } // else: leaked on purpose; freeing memory a DMA may still read is worse
        if (worker_idle) {
            t.staged.deinit();
            t.uploaded.deinit();
            t.start.deinit();
            for (&t.chunk_ready) |*e| e.deinit();
            t.copy.deinit();
            const gpa = t.gpa;
            gpa.destroy(t);
        }
    }
};

fn envInt(comptime T: type, name: [:0]const u8, default: T) !T {
    const v = c.getenv(name) orelse return default;
    return std.fmt.parseInt(T, std.mem.span(v), 10) catch error.BadSetting;
}

/// The settings from the environment, with the control link's own address and port as the defaults.
pub fn settingsFromEnv(control_port: u16) !Settings {
    var s: Settings = .{
        .data_port = try envInt(u16, "TF_TP_DATA_PORT", control_port +% 16),
        .stripe = null,
        .opt = .{},
    };
    if (c.getenv("TF_TP_STRIPE")) |v| s.stripe = try @import("link.zig").parseIp(std.mem.span(v));
    s.opt.stripe_min = (try envInt(usize, "TF_COLL_STRIPE_MIB", 4)) << 20;
    s.opt.rto_min_us = try envInt(c_int, "TF_COLL_RTO_MIN_US", 8000);
    s.opt.progress_ns = (try envInt(u64, "TF_COLL_PROGRESS_MS", 2000)) * std.time.ns_per_ms;
    if (c.getenv("TF_COLL_STAGING")) |v| s.staging = std.meta.stringToEnum(Staging, std.mem.span(v)) orelse return error.BadSetting;
    s.pipe_min = (try envInt(usize, "TF_COLL_PIPE_MIB", 8)) << 20;
    s.chunk = @max(1, try envInt(usize, "TF_COLL_CHUNK_MIB", 4)) << 20;
    s.gpu_wait_ns = try envSeconds("TF_COLL_GPU_WAIT_S", 10, 1, 600);
    s.opt.arrival_ns = s.gpu_wait_ns + s.opt.progress_ns; // a late peer's own GPU wait expires before this
    s.gpu_warn_ns = try envSeconds("TF_COLL_GPU_WARN_S", 2, 0, 600);
    // TF_COLL_LINK_THREADS=1: a striped exchange's second link on a helper thread, tcp_host's chunked gathers on an
    // exchange worker (this rank's own host scheduling, not in the handshake; unset, empty or 0: off)
    if (c.getenv("TF_COLL_LINK_THREADS")) |v| {
        const text = std.mem.span(v);
        s.opt.link_threads = if (text.len == 0 or std.mem.eql(u8, text, "0")) false else if (std.mem.eql(u8, text, "1")) true else return error.BadSetting;
    }
    s.wait = host_wait.settingsFromEnv() catch |e| {
        if (c.getenv("TF_COLL_PROMPT_WAIT")) |v| std.log.err("collectives: TF_COLL_PROMPT_WAIT={s}: spin, mwaitx or block (unset or empty: spin)", .{std.mem.span(v)});
        return e;
    };
    s.decode = host_wait.decodeSettingsFromEnv() catch |e| {
        if (c.getenv("TF_COLL_DECODE_WAIT")) |v| std.log.err("collectives: TF_COLL_DECODE_WAIT={s}: spin or mwaitx (unset: spin; a park is for prompt waits)", .{std.mem.span(v)});
        return e;
    };
    return s;
}

/// Whole seconds in [lo, hi] as nanoseconds (`text` null: the default); BadSetting otherwise.
pub fn parseSeconds(text: ?[]const u8, default: u64, lo: u64, hi: u64) !u64 {
    const v = if (text) |t| (std.fmt.parseInt(u64, t, 10) catch return error.BadSetting) else default;
    if (v < lo or v > hi) return error.BadSetting;
    return v * std.time.ns_per_s;
}

fn envSeconds(name: [:0]const u8, default: u64, lo: u64, hi: u64) !u64 {
    const v = c.getenv(name);
    return parseSeconds(if (v) |p| std.mem.span(p) else null, default, lo, hi) catch |e| {
        std.log.err("collectives: {s}={s}: whole seconds from {d} to {d}", .{ name, if (v) |p| std.mem.span(p) else "", lo, hi });
        return e;
    };
}

/// The control link's two ends: rank 0's address (the data links listen there) and the control port.
fn controlEnds(fd: c.fd_t, rank: u32) !struct { ip: [4]u8, port: u16 } {
    var a: c.sockaddr.in = undefined;
    var len: c.socklen_t = @sizeOf(c.sockaddr.in);
    const rc = if (rank == 0) c.getsockname(fd, @ptrCast(&a), &len) else c.getpeername(fd, @ptrCast(&a), &len);
    if (rc != 0 or a.family != c.AF.INET) return error.NoControlAddress;
    return .{ .ip = @bitCast(a.addr), .port = std.mem.bigToNative(u16, a.port) };
}

/// This rank's handshake text: the identity and the transport settings, as space-separated key=value pairs.
fn identityText(buf: []u8, id: *const coll.Identity, s: Settings, data_links: usize) ![]u8 {
    return std.fmt.bufPrint(buf, "world={d} kit_abi={d} kit_sha256={s} modalities={d} {s} wire={d} data_port={d} links={d} stripe_mib={d} rto_min_us={d} progress_ms={d} gpu_wait_s={d} staging={s} pipe_mib={d} chunk_mib={d}", .{
        id.world, id.kit_abi, &id.kit_sha256, id.modalities, id.plan, wire.version, s.data_port, data_links,
        s.opt.stripe_min >> 20, s.opt.rto_min_us, s.opt.progress_ns / std.time.ns_per_ms, s.gpu_wait_ns / std.time.ns_per_s, @tagName(s.staging), s.pipe_min >> 20, s.chunk >> 20,
    });
}

/// Logs every key whose value differs between the two texts (or that only one side has); true when they are equal.
fn compareText(mine: []const u8, theirs: []const u8) bool {
    var equal = true;
    var it = std.mem.tokenizeScalar(u8, mine, ' ');
    while (it.next()) |kv| {
        const key = kv[0 .. std.mem.indexOfScalar(u8, kv, '=') orelse kv.len];
        const other = findKey(theirs, key);
        if (other == null or !std.mem.eql(u8, other.?, kv)) {
            std.log.warn("collectives handshake: this rank has {s}, the peer has {s}", .{ kv, other orelse "(nothing)" });
            equal = false;
        }
    }
    var it2 = std.mem.tokenizeScalar(u8, theirs, ' ');
    while (it2.next()) |kv| {
        const key = kv[0 .. std.mem.indexOfScalar(u8, kv, '=') orelse kv.len];
        if (findKey(mine, key) == null) {
            std.log.warn("collectives handshake: the peer has {s}, this rank has nothing", .{kv});
            equal = false;
        }
    }
    return equal;
}

fn findKey(text: []const u8, key: []const u8) ?[]const u8 {
    var it = std.mem.tokenizeScalar(u8, text, ' ');
    while (it.next()) |kv| {
        if (kv.len > key.len and kv[key.len] == '=' and std.mem.eql(u8, kv[0..key.len], key)) return kv;
        if (kv.len == key.len and std.mem.eql(u8, kv, key)) return kv;
    }
    return null;
}

/// What the peers' handshake settles: the session epoch, and the data links rank 0 listens on.
pub const Session = struct {
    epoch: [16]u8,
    addrs: [wire.max_links][4]u8,
    links: usize,
    settings: Settings,
};

/// The peers' handshake on the control link: hello (magic, rank, a fresh nonce) both ways, then each rank's identity
/// text (coll.Identity, this transport's settings and `extra`), compared key by key. Both ranks send first (small
/// frames). Refuses with Mismatch, logging every key that differs.
pub fn handshake(fan: *const Fan, id: *const coll.Identity, extra: []const u8) !Session {
    if (id.world != 2) return error.UnsupportedWorld;
    const link: Link = fan.links[0] orelse return error.NoControlLink;
    const ends = try controlEnds(link.fd, id.rank);
    var se: Session = .{ .epoch = undefined, .addrs = undefined, .links = 1, .settings = try settingsFromEnv(ends.port) };
    se.addrs[0] = ends.ip;
    if (se.settings.stripe) |ip| {
        se.addrs[1] = ip;
        se.links = 2;
    }
    var nonce: [16]u8 = undefined;
    if (std.os.linux.getrandom(&nonce, nonce.len, 0) != nonce.len) return error.NoRandom;
    var hello: [24]u8 = undefined;
    std.mem.writeInt(u32, hello[0..4], hello_magic, .little);
    std.mem.writeInt(u32, hello[4..8], id.rank, .little);
    @memcpy(hello[8..24], &nonce);
    try link.send(&hello);
    var text_buf: [2048]u8 = undefined; // (the line is printed twice into it; the line itself stays under the peer's 1280)
    const base = try identityText(&text_buf, id, se.settings, se.links);
    const mine = try std.fmt.bufPrint(text_buf[base.len..], "{s} {s}", .{ base, extra });
    // bufPrint into the tail of the same buffer: copy the whole line to the front first
    std.mem.copyForwards(u8, text_buf[0..mine.len], mine);
    const line = text_buf[0..mine.len];
    try link.send(line);
    var in_buf: [1280]u8 = undefined;
    const peer_hello = try link.recv(&in_buf);
    if (peer_hello.len != 24 or std.mem.readInt(u32, peer_hello[0..4], .little) != hello_magic or
        std.mem.readInt(u32, peer_hello[4..8], .little) != 1 - id.rank) return error.Mismatch;
    for (&se.epoch, nonce, peer_hello[8..24]) |*e, a, b| e.* = a ^ b;
    if (std.mem.allEqual(u8, &se.epoch, 0)) return error.Mismatch;
    var peer_buf: [1280]u8 = undefined;
    const theirs = try link.recv(&peer_buf);
    if (!compareText(line, theirs)) {
        std.log.err("collectives handshake refused: the ranks differ in the settings listed above", .{});
        return error.Mismatch;
    }
    return se;
}

/// tcp_host over the session's data links (`port_offset` past the data port: the proxy keeps its own wire).
pub fn openHost(gpa: std.mem.Allocator, io: std.Io, ctx: *const gpu.Context, rank: u32, se: Session, port_offset: u16) !*TcpColl {
    const d = ctx.d;
    const s = se.settings;
    var opt = s.opt;
    opt.io = io;
    opt.wait = host_wait.resolve(s.wait);
    opt.decode = host_wait.resolve(s.decode);
    var w = try wire.Wire.open(@intCast(rank), se.addrs[0..se.links], s.data_port + port_offset, se.epoch, opt);
    errdefer w.close(std.time.ns_per_s);
    const t = try gpa.create(TcpColl);
    errdefer gpa.destroy(t);
    var staged = try gpu.Event.init(d, false);
    errdefer staged.deinit();
    var uploaded = try gpu.Event.init(d, false);
    errdefer uploaded.deinit();
    var start = try gpu.Event.init(d, false);
    errdefer start.deinit();
    var copy = try gpu.Stream.init(d, true);
    errdefer copy.deinit();
    var ready: [TcpColl.max_chunks]gpu.Event = undefined;
    var made: usize = 0;
    errdefer for (ready[0..made]) |*e| e.deinit();
    while (made < ready.len) : (made += 1) ready[made] = try gpu.Event.init(d, false);
    t.* = .{ .gpa = gpa, .ctx = ctx, .d = d, .rank = rank, .w = w, .io = io, .wait = opt.wait, .decode = opt.decode, .staged = staged, .uploaded = uploaded, .gpu_wait_ns = s.gpu_wait_ns, .gpu_warn_ns = s.gpu_warn_ns, .staging = s.staging, .copy = copy, .start = start, .chunk_ready = ready, .pipe_min = s.pipe_min, .chunk = s.chunk };
    // the exchange worker only with TF_COLL_LINK_THREADS: without it gatherEnd runs the chunks itself, as before
    if (opt.link_threads) t.worker = std.Thread.spawn(.{}, TcpColl.workerLoop, .{t}) catch null;
    // (the line as it was before those settings unless one of them is on)
    var tail_buf: [96]u8 = undefined;
    const tail: []const u8 = if (t.worker != null or t.wait.gated() or t.decode.gated())
        std.fmt.bufPrint(&tail_buf, ", async_worker={}, prompt-phase waits {s}, decode-phase waits {s}", .{ t.worker != null, @tagName(t.wait.mode), @tagName(t.decode.mode) }) catch ""
    else
        "";
    std.log.info("collectives: tcp_host over {d} data link(s) from port {d}, stripe >= {d} MiB, RTO floor {d} us, progress deadline {d} ms (a peer's arrival: {d} ms), GPU waits fail after {d} s (logged past {d} s), {s} staging, gathers >= {d} MiB pipelined in {d} MiB chunks{s}", .{ se.links, s.data_port + port_offset, s.opt.stripe_min >> 20, s.opt.rto_min_us, s.opt.progress_ns / std.time.ns_per_ms, s.opt.arrival_ns / std.time.ns_per_ms, s.gpu_wait_ns / std.time.ns_per_s, s.gpu_warn_ns / std.time.ns_per_s, @tagName(s.staging), s.pipe_min >> 20, s.chunk >> 20, tail });
    return t;
}

/// coll.Open for HIP builds: TF_COLL_KIND=host (default), proxy (tcp_proxy.zig) or rdma (rdma_proxy.zig), with the kit.
pub fn open(gpa: std.mem.Allocator, io: std.Io, ctx: *const gpu.Context, kit: ?*const coll.Kit, fan: *const Fan, id: *const coll.Identity) anyerror!coll.Coll {
    const kind = if (c.getenv("TF_COLL_KIND")) |v| std.mem.span(v) else "host";
    const proxy = std.mem.eql(u8, kind, "proxy");
    if (proxy or std.mem.eql(u8, kind, "rdma")) {
        const k = kit orelse return error.ProxyNeedsKit;
        return if (proxy) @import("tcp_proxy.zig").open(gpa, io, ctx, k, fan, id) else @import("rdma_proxy.zig").open(gpa, io, ctx, k, fan, id);
    }
    if (!std.mem.eql(u8, kind, "host")) return error.BadSetting;
    const se = try handshake(fan, id, "kind=host");
    const t = try openHost(gpa, io, ctx, id.rank, se, 0);
    return t.coll_();
}

test "the handshake text names every differing setting" {
    try std.testing.expect(compareText("a=1 b=2", "b=2 a=1"));
    try std.testing.expect(!compareText("a=1 b=2", "a=1 b=3"));
    try std.testing.expect(!compareText("a=1", "a=1 c=4"));
    try std.testing.expectEqualStrings("b=2", findKey("a=1 b=2", "b").?);
    try std.testing.expect(findKey("ab=1", "a") == null);
}

test "TF_COLL_GPU_WAIT_S and TF_COLL_GPU_WARN_S: whole seconds in range, the defaults when unset" {
    const ns = std.time.ns_per_s;
    try std.testing.expectEqual(@as(u64, 10 * ns), try parseSeconds(null, 10, 1, 600));
    try std.testing.expectEqual(@as(u64, 60 * ns), try parseSeconds("60", 10, 1, 600));
    try std.testing.expectEqual(@as(u64, 1 * ns), try parseSeconds("1", 10, 1, 600));
    try std.testing.expectEqual(@as(u64, 600 * ns), try parseSeconds("600", 10, 1, 600));
    try std.testing.expectEqual(@as(u64, 0), try parseSeconds("0", 2, 0, 600)); // the warn line off
    for ([_][]const u8{ "0", "601", "-5", "1.5", "", "60s", " 60" }) |bad|
        try std.testing.expectError(error.BadSetting, parseSeconds(bad, 10, 1, 600));

    const env = struct {
        extern "c" fn setenv(name: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) c_int;
        extern "c" fn unsetenv(name: [*:0]const u8) c_int;
    };
    defer _ = env.unsetenv("TF_COLL_GPU_WAIT_S");
    defer _ = env.unsetenv("TF_COLL_GPU_WARN_S");
    _ = env.unsetenv("TF_COLL_GPU_WAIT_S");
    _ = env.unsetenv("TF_COLL_GPU_WARN_S");
    var s = try settingsFromEnv(29600);
    try std.testing.expectEqual(@as(u64, 10 * ns), s.gpu_wait_ns); // unchanged when unset
    try std.testing.expectEqual(@as(u64, 2 * ns), s.gpu_warn_ns);
    _ = env.setenv("TF_COLL_GPU_WAIT_S", "60", 1);
    _ = env.setenv("TF_COLL_GPU_WARN_S", "0", 1);
    s = try settingsFromEnv(29600);
    try std.testing.expectEqual(@as(u64, 60 * ns), s.gpu_wait_ns);
    try std.testing.expectEqual(@as(u64, 0), s.gpu_warn_ns);
}

test "the GPU wait deadline is in the handshake, the warn threshold is not" {
    const id: coll.Identity = .{ .rank = 0, .world = 2, .kit_abi = 1, .kit_sha256 = @splat('0'), .modalities = 0, .plan = "p=1" };
    const base: Settings = .{ .data_port = 29616, .stripe = null, .opt = .{} };
    var b0: [1280]u8 = undefined;
    var b1: [1280]u8 = undefined;
    const ten = try identityText(&b0, &id, base, 1);
    try std.testing.expect(std.mem.indexOf(u8, ten, " gpu_wait_s=10 ") != null);
    var sixty = base;
    sixty.gpu_wait_ns = 60 * std.time.ns_per_s;
    try std.testing.expect(!compareText(ten, try identityText(&b1, &id, sixty, 1)));
    var loud = base;
    loud.gpu_warn_ns = 0;
    try std.testing.expect(compareText(ten, try identityText(&b1, &id, loud, 1)));
    // TF_COLL_PROMPT_WAIT and TF_COLL_DECODE_WAIT are this rank's own host scheduling: they move the same bytes in the
    // same order, so the handshake neither prints nor compares them (like the warn threshold above)
    var parked = base;
    parked.wait = .{ .mode = .spin };
    parked.decode = .{ .mode = .mwaitx, .fallback = .spin };
    try std.testing.expect(compareText(ten, try identityText(&b1, &id, parked, 1)));
}
