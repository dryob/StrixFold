//! GPU-free slot owner and persistent per-rail workers for USB4STREAM.
const std = @import("std");
const wire = @import("tbstream_wire.zig");
const slots = @import("tbstream_slots.zig");
const device = @import("tbstream_device.zig");
const c = std.c;
pub const Shared = slots.Shared;

/// Sleeps of an idle wait end within a microsecond of their request instead of the default 50 µs timer slack.
pub fn tightSlack() void {
    _ = std.os.linux.prctl(@intFromEnum(std.os.linux.PR.SET_TIMERSLACK), 1000, 0, 0, 0);
}

/// The slot owner spins this long after its last gather before it starts sleeping between checks; decode rounds,
/// sampling and short host gaps stay inside the window, so the next gather starts without a wake-up.
pub const owner_spin_ns: u64 = 250 * std.time.ns_per_ms;

fn ownerWait(since: *u64) void {
    const now = wire.monotonicNs();
    if (since.* == 0) since.* = now;
    if (now - since.* < owner_spin_ns) return std.atomic.spinLoopHint();
    slots.idleWait(since);
}

pub fn pause() void {
    var ts: c.timespec = .{ .sec = 0, .nsec = 50 * std.time.ns_per_us };
    _ = c.nanosleep(&ts, null);
}

/// One sequence owner; workers never advance the wire or reuse a slot themselves.
pub const Engine = struct {
    w: wire.Wire,
    workers: [wire.max_rails]Worker = @splat(.{}),
    stopping: std.atomic.Value(bool) = .init(false),
    tx: []const u8 = &.{},
    rx: []u8 = &.{},
    site: u32 = 0,
    active: usize = 0,
    until: u64 = 0,
    generation: u64 = 0,
    outstanding: bool = false,
    /// Gathers within one chunk (rail 0 only, no worker); owner-only diagnostics.
    direct: u64 = 0,

    const Worker = struct {
        thread: ?std.Thread = null,
        ready: std.atomic.Value(u64) = .init(0),
        done: std.atomic.Value(u64) = .init(0),
        exited: std.atomic.Value(bool) = .init(false),
    };

    pub fn start(e: *Engine) !void {
        errdefer {
            e.stopping.store(true, .release);
            for (&e.workers) |*worker| if (worker.thread) |th| th.join();
        }
        // Rail 0 always runs in the slot owner itself; only rails 1.. have a persistent worker.
        for (1..e.w.devices.len) |i| e.workers[i].thread = try std.Thread.spawn(.{}, runRail, .{ e, i });
    }

    fn runRail(e: *Engine, i: usize) void {
        const worker = &e.workers[i];
        defer worker.exited.store(true, .release);
        defer device.releaseThread();
        tightSlack();
        var prior: u64 = 0;
        var idle: u64 = 0;
        while (!e.stopping.load(.acquire)) {
            const q = worker.ready.load(.acquire);
            if (q == prior) {
                ownerWait(&idle);
                continue;
            }
            idle = 0;
            e.w.exchangeRail(e.site, e.tx, e.rx, i, e.active, e.until) catch |err| {
                _ = @intFromError(e.w.failure.poison(err));
            };
            prior = q;
            worker.done.store(q, .release);
        }
    }

    pub fn exchange(e: *Engine, site: u32, tx: []const u8, rx: []u8) wire.Error!void {
        try e.w.check();
        if (e.outstanding) return e.w.failure.poison(error.CollectiveFailed);
        try e.w.begin(tx.len, rx.len);
        e.outstanding = true;
        e.tx = tx;
        e.rx = rx;
        e.site = site;
        // One rail for latency-sized gathers; larger slots stripe independent chunks.
        e.active = if (tx.len <= e.w.settings.chunk_bytes) 1 else e.w.devices.len;
        e.until = wire.monotonicNs() + e.w.settings.deadline_ms * std.time.ns_per_ms;
        if (e.active == 1) e.direct += 1 else {
            e.generation += 1;
            for (e.workers[1..e.active]) |*worker| worker.ready.store(e.generation, .release);
        }
        // The owner runs rail 0 itself, so a one-rail gather has no thread handoff at all.
        e.w.exchangeRail(site, tx, rx, 0, e.active, e.until) catch |err| {
            _ = @intFromError(e.w.failure.poison(err));
        };
        while (!e.drained()) {
            e.w.failure.check(e.until) catch |err| return err;
            std.atomic.spinLoopHint();
        }
        e.finish();
        try e.w.failure.check(e.until);
    }

    fn drained(e: *Engine) bool {
        if (e.active < 2) return true;
        for (e.workers[1..e.active]) |*worker| if (worker.done.load(.acquire) != e.generation) return false;
        return true;
    }

    fn finish(e: *Engine) void {
        e.outstanding = false;
        e.w.end();
    }

    /// Owner only. On Timeout retain the engine and its buffers until a later drain succeeds.
    pub fn close(e: *Engine, until: u64) wire.Error!void {
        e.w.abort();
        if (e.outstanding) {
            while (!e.drained()) {
                if (wire.monotonicNs() >= until) return error.Timeout;
                pause();
            }
            e.finish();
        }
        e.stopping.store(true, .release);
        for (e.workers[0..e.w.devices.len]) |*worker| {
            if (worker.thread) |th| {
                while (!worker.exited.load(.acquire)) {
                    if (wire.monotonicNs() >= until) return error.Timeout;
                    pause();
                }
                th.join();
                worker.thread = null;
            }
        }
        try e.w.close();
    }
};

/// LAN-only failure records: rank 0 arbitrates proposals; both publish its verdict.
pub const Pair = struct {
    fd: c.fd_t,
    rank: u1,
    failure: *wire.Failure,
    shared: *slots.Shared,
    proposed: wire.Failure = .{},
    verdict: wire.Failure = .{},
    deadline_ns: u64 = std.time.ns_per_s,
    stop: std.atomic.Value(bool) = .init(false),
    exited: std.atomic.Value(bool) = .init(false),
    thread: ?std.Thread = null,

    pub fn start(p: *Pair) !void {
        p.thread = try std.Thread.spawn(.{}, run, .{p});
    }

    pub fn fail(p: *Pair, err: wire.Error) void {
        _ = @intFromError(p.proposed.poison(err));
        // Stop data workers immediately; pair arbitration still converges the public failure.
        _ = @intFromError(p.failure.poison(err));
        slots.raiseAbort(p.shared);
    }

    fn run(p: *Pair) void {
        defer p.exited.store(true, .release);
        var sent = false;
        while (!p.stop.load(.acquire)) {
            var remote: u8 = 0;
            const n = c.recv(p.fd, &remote, 1, c.MSG.DONTWAIT);
            if (n == 1) {
                if (remote < 1 or remote > 5) {
                    p.publish(5);
                    return;
                }
                if (p.rank == 0) {
                    const local = p.proposed.code.load(.acquire);
                    const verdict = if (local != 0) local else remote;
                    _ = c.send(p.fd, &verdict, 1, c.MSG.NOSIGNAL | c.MSG.DONTWAIT);
                    p.publish(verdict);
                } else p.publish(remote);
                return;
            }
            if (n == 0 or (n < 0 and c.errno(n) != .AGAIN and c.errno(n) != .INTR)) {
                p.fail(error.PeerLost);
                return;
            }
            const local = p.proposed.code.load(.acquire);
            if (local != 0 and !sent) {
                const rc = c.send(p.fd, &local, 1, c.MSG.NOSIGNAL | c.MSG.DONTWAIT);
                if (rc != 1) {
                    p.publish(local);
                    return;
                }
                if (p.rank == 0) {
                    p.publish(local);
                    return;
                }
                sent = true;
            }
            pause();
        }
    }

    fn publish(p: *Pair, code: u8) void {
        // This is the rank-0-agreed public verdict; the wire retains its local first error.
        _ = p.verdict.code.cmpxchgStrong(0, code, .acq_rel, .acquire);
        var f: wire.Failure = .{};
        f.code.store(code, .release);
        f.status() catch |err| {
            _ = @intFromError(p.failure.poison(err));
        };
        slots.raiseAbort(p.shared);
    }

    pub fn check(p: *Pair) wire.Error!void {
        try p.verdict.status();
        if (p.failure.code.load(.acquire) == 0) return;
        const until = wire.monotonicNs() + p.deadline_ns;
        while (p.verdict.code.load(.acquire) == 0) {
            if (p.exited.load(.acquire) or wire.monotonicNs() >= until) {
                _ = p.verdict.code.cmpxchgStrong(0, p.failure.code.load(.acquire), .acq_rel, .acquire);
                break;
            }
            pause();
        }
        return p.verdict.status();
    }

    pub fn close(p: *Pair) void {
        p.stop.store(true, .release);
        _ = c.shutdown(p.fd, c.SHUT.RDWR);
        if (p.thread) |th| th.join();
        _ = c.close(p.fd);
    }
};

pub const Core = struct {
    shared: *slots.Shared,
    tx: []u8,
    rx: []u8,
    engine: *Engine,
    pair: *Pair,
    stop: std.atomic.Value(bool) = .init(false),
    exited: std.atomic.Value(bool) = .init(false),
    exchanged: std.atomic.Value(u64) = .init(0),

    pub fn run(k: *Core) void {
        defer k.exited.store(true, .release);
        defer device.releaseThread();
        tightSlack();
        var q: u64 = 1;
        var idle: u64 = 0;
        while (!k.stop.load(.acquire)) {
            k.engine.w.check() catch |err| {
                k.pair.fail(err);
                return;
            };
            if (@atomicLoad(u32, &k.shared.abort, .acquire) != 0) {
                k.pair.fail(error.Timeout);
                return;
            }
            const s = &k.shared.slot[q % k.engine.w.settings.slots];
            const ready = @atomicLoad(u64, &s.ready, .acquire);
            if (ready != q) {
                if (ready > q) {
                    k.pair.fail(error.Mismatch);
                    return;
                }
                ownerWait(&idle);
                continue;
            }
            idle = 0;
            const n: usize = @intCast(s.bytes);
            if (n > k.engine.w.settings.slot_bytes) {
                k.pair.fail(error.Mismatch);
                return;
            }
            const base = (q % k.engine.w.settings.slots) * k.engine.w.settings.slot_bytes;
            k.engine.exchange(@truncate(s.site), k.tx[base..][0..n], k.rx[base..][0..n]) catch |err| {
                k.pair.fail(err);
                return;
            };
            k.engine.w.check() catch |err| {
                k.pair.fail(err);
                return;
            };
            @atomicStore(u64, &s.done, q, .release);
            _ = k.exchanged.fetchAdd(1, .monotonic);
            q += 1;
        }
    }
};
