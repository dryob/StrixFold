//! Host-only timing breakdown of one tbstream all_gather over socketpair "rails" (no USB4 device, no GPU).
//!
//! Run: `zig run -OReleaseFast -lc zig/src/families/dsv41/tbstream_perf.zig` (or `tools/zig/tbstream_perf.sh`).
//! Env: TBS_PERF_ITERS (default 2000), TBS_PERF_RAILS (1 or 2, default 1), TBS_PERF_WINDOW_KIB (default 128). Sections print p10/p50/p90 in microseconds.
//!   link     raw read/write ping-pong on the same socketpair: the loopback floor for one exchange.
//!   devop    one Posix device write+read of 64 B that never blocks vs raw write+read: wrapper syscalls.
//!   wire     Wire.exchange on both ranks (handshake + chunks), with device-call counts and in-call time.
//!   proxy    slot ready -> done through Core + Engine workers (adds proxy wake-up and handoff).
//!   gap      the same proxy gather after a 30 ms idle gap (idle sleep penalty).
//!   stage    host memcpy of the payload into a slot (GPU staging is not measurable on this host).
const std = @import("std");
const wire = @import("tbstream_wire.zig");
const core = @import("tbstream_core.zig");
const slots = @import("tbstream_slots.zig");
const Posix = @import("tbstream_device.zig").Posix;
const c = std.c;

const chunk = 64 * 1024;
const slot_bytes = 4352 * 1024;
const nslot = 8;
const device_names = [_][]const u8{ "/dev/tbstream0", "/dev/tbstream0,/dev/tbstream2" };
/// Rails for the wire and proxy sections (TBS_PERF_RAILS, 1 or 2; 2 is DS41's cable-A target).
var rails: usize = 1;

/// Pipelining window per rail (TBS_PERF_WINDOW_KIB, default two chunks like TF_TBS_WINDOW_KIB; 0 alternates).
var window_bytes: usize = 2 * chunk;

fn settings(ms: u64) wire.Settings {
    var s: wire.Settings = .{ .devices = device_names[rails - 1], .rails = rails, .chunk_bytes = chunk, .slot_bytes = slot_bytes, .slots = nslot, .deadline_ms = ms };
    if (@hasField(wire.Settings, "window_bytes")) s.window_bytes = window_bytes;
    return s;
}

/// Wraps a device and accounts calls and in-call time for one rank's single rail thread.
const Counting = struct {
    inner: wire.Device,
    calls: u64 = 0,
    ns: u64 = 0,

    fn device(k: *Counting) wire.Device {
        return .{ .ptr = k, .vtable = &vtable };
    }
    // Builds against the pre-optimization Device too (no write2), so one tool measures before and after.
    const vtable: wire.Device.VTable = if (@hasField(wire.Device.VTable, "write2"))
        .{ .read = read, .write = write, .close = close, .write2 = write2 }
    else
        .{ .read = read, .write = write, .close = close };
    fn write2(ptr: *anyopaque, h: []const u8, b: []const u8, f: *wire.Failure, until: u64) wire.IoError!usize {
        const k: *Counting = @ptrCast(@alignCast(ptr));
        const t0 = wire.monotonicNs();
        defer {
            k.calls += 1;
            k.ns += wire.monotonicNs() - t0;
        }
        return k.inner.vtable.write2.?(k.inner.ptr, h, b, f, until); // only referenced when the field exists
    }
    fn read(ptr: *anyopaque, b: []u8, f: *wire.Failure, until: u64) wire.IoError!usize {
        const k: *Counting = @ptrCast(@alignCast(ptr));
        const t0 = wire.monotonicNs();
        defer {
            k.calls += 1;
            k.ns += wire.monotonicNs() - t0;
        }
        return k.inner.vtable.read(k.inner.ptr, b, f, until);
    }
    fn write(ptr: *anyopaque, b: []const u8, f: *wire.Failure, until: u64) wire.IoError!usize {
        const k: *Counting = @ptrCast(@alignCast(ptr));
        const t0 = wire.monotonicNs();
        defer {
            k.calls += 1;
            k.ns += wire.monotonicNs() - t0;
        }
        return k.inner.vtable.write(k.inner.ptr, b, f, until);
    }
    fn close(ptr: *anyopaque, until: u64) wire.Error!void {
        const k: *Counting = @ptrCast(@alignCast(ptr));
        return k.inner.vtable.close(k.inner.ptr, until);
    }
};

const Stats = struct {
    p10: f64,
    p50: f64,
    p90: f64,
    fn of(samples: []u64) Stats {
        std.mem.sort(u64, samples, {}, std.sort.asc(u64));
        return .{ .p10 = us(samples[samples.len / 10]), .p50 = us(samples[samples.len / 2]), .p90 = us(samples[samples.len * 9 / 10]) };
    }
    fn us(ns: u64) f64 {
        return @as(f64, @floatFromInt(ns)) / 1000.0;
    }
};

fn pair() ![2]c.fd_t {
    var sv: [2]c.fd_t = undefined;
    if (c.socketpair(c.AF.UNIX, c.SOCK.STREAM, 0, &sv) != 0) return error.SocketFailed;
    // Large message sections need the whole 4 MiB slot in flight on loopback, as a USB4 ring would carry.
    const big: c_int = 8 * 1024 * 1024;
    for (sv) |fd| {
        _ = c.setsockopt(fd, c.SOL.SOCKET, c.SO.SNDBUF, std.mem.asBytes(&big), @sizeOf(c_int));
        _ = c.setsockopt(fd, c.SOL.SOCKET, c.SO.RCVBUF, std.mem.asBytes(&big), @sizeOf(c_int));
    }
    return sv;
}

fn rawAll(fd: c.fd_t, buf: []u8, comptime is_write: bool) void {
    var off: usize = 0;
    while (off < buf.len) {
        const n = if (is_write) c.write(fd, buf[off..].ptr, buf.len - off) else c.read(fd, buf[off..].ptr, buf.len - off);
        if (n <= 0) @panic("raw socket I/O failed");
        off += @intCast(n);
    }
}

const RawPeer = struct {
    fd: c.fd_t,
    buf: []u8,
    iters: usize,
    fn run(p: *RawPeer) void {
        for (0..p.iters) |_| {
            rawAll(p.fd, p.buf, false);
            rawAll(p.fd, p.buf, true);
        }
    }
};

/// The loopback floor: rank 0 writes then reads, rank 1 echoes.
fn link(n: usize, iters: usize, samples: []u64) !Stats {
    const sv = try pair();
    defer for (sv) |fd| {
        _ = c.close(fd);
    };
    const a = try std.heap.page_allocator.alloc(u8, @max(n, 1));
    defer std.heap.page_allocator.free(a);
    const b = try std.heap.page_allocator.alloc(u8, @max(n, 1));
    defer std.heap.page_allocator.free(b);
    @memset(a, 1);
    var peer: RawPeer = .{ .fd = sv[1], .buf = b[0..n], .iters = iters };
    const th = try std.Thread.spawn(.{}, RawPeer.run, .{&peer});
    for (0..iters) |i| {
        const t0 = wire.monotonicNs();
        rawAll(sv[0], a[0..n], true);
        rawAll(sv[0], a[0..n], false);
        samples[i] = wire.monotonicNs() - t0;
    }
    th.join();
    return Stats.of(samples[0..iters]);
}

/// Per-operation wrapper cost: Posix write+read of 64 B that never blocks, against raw write+read.
fn devop(iters: usize, samples: []u64) !struct { raw: Stats, posix: Stats } {
    const sv = try pair();
    defer for (sv) |fd| {
        _ = c.close(fd);
    };
    var buf: [64]u8 = @splat(5);
    for (0..iters) |i| {
        const t0 = wire.monotonicNs();
        rawAll(sv[0], &buf, true);
        rawAll(sv[1], &buf, false);
        samples[i] = wire.monotonicNs() - t0;
    }
    const raw = Stats.of(samples[0..iters]);
    var p = [_]Posix{ .{ .fd = sv[0] }, .{ .fd = sv[1] } };
    const d0 = p[0].device();
    const d1 = p[1].device();
    var f: wire.Failure = .{};
    const until = wire.monotonicNs() + 60 * std.time.ns_per_s;
    for (0..iters) |i| {
        const t0 = wire.monotonicNs();
        try d0.writeAll(&buf, &f, until);
        try d1.readAll(&buf, &f, until);
        samples[i] = wire.monotonicNs() - t0;
    }
    return .{ .raw = raw, .posix = Stats.of(samples[0..iters]) };
}

const WirePeer = struct {
    w: *wire.Wire,
    tx: []const u8,
    rx: []u8,
    iters: usize,
    err: ?wire.Error = null,
    fn run(p: *WirePeer) void {
        for (0..p.iters) |_| p.w.exchange(3, p.tx, p.rx) catch |e| {
            p.err = e;
            return;
        };
    }
};

const WireResult = struct { stats: Stats, calls: f64, in_call_us: f64 };

fn wireExchange(n: usize, iters: usize, samples: []u64) !WireResult {
    var p: [2][2]Posix = undefined;
    var k: [2][2]Counting = undefined;
    var d: [2][2]wire.Device = undefined;
    for (0..rails) |i| {
        const sv = try pair();
        for (0..2) |rank| {
            p[rank][i] = .{ .fd = sv[rank] };
            k[rank][i] = .{ .inner = p[rank][i].device() };
            d[rank][i] = k[rank][i].device();
        }
    }
    var a = try wire.Wire.init(d[0][0..rails], settings(60000), 0, @splat(4));
    var b = try wire.Wire.init(d[1][0..rails], settings(60000), 1, @splat(4));
    defer a.close() catch {};
    defer b.close() catch {};
    const gpa = std.heap.page_allocator;
    const bufs = try gpa.alloc(u8, 4 * @max(n, 1));
    defer gpa.free(bufs);
    const m = @max(n, 1);
    @memset(bufs, 7);
    var peer: WirePeer = .{ .w = &b, .tx = bufs[m..][0..n], .rx = bufs[3 * m ..][0..n], .iters = iters };
    const th = try std.Thread.spawn(.{}, WirePeer.run, .{&peer});
    for (0..iters) |i| {
        const t0 = wire.monotonicNs();
        try a.exchange(3, bufs[0..n], bufs[2 * m ..][0..n]);
        samples[i] = wire.monotonicNs() - t0;
    }
    th.join();
    if (peer.err) |e| return e;
    const per = @as(f64, @floatFromInt(iters));
    var calls: u64 = 0;
    var ns: u64 = 0;
    for (k[0][0..rails]) |*rail| {
        calls += rail.calls;
        ns += rail.ns;
    }
    // Wire.exchange runs rails one after another on this thread, so in-call time adds up across rails.
    return .{ .stats = Stats.of(samples[0..iters]), .calls = @as(f64, @floatFromInt(calls)) / per, .in_call_us = @as(f64, @floatFromInt(ns)) / per / 1000.0 };
}

const Rank = struct {
    shared: slots.Shared = std.mem.zeroes(slots.Shared),
    tx: []u8 = &.{},
    rx: []u8 = &.{},
    posix: [2]Posix = undefined,
    devices: [2]wire.Device = undefined,
    engine: core.Engine = undefined,
    pair: core.Pair = undefined,
    proxy: core.Core = undefined,
    thread: ?std.Thread = null,
};

/// Two ranks of the production slot/rail engine on one socketpair rail with host stand-ins for coll.stage/collect.
const Proxy = struct {
    ranks: [2]Rank = .{ .{}, .{} },

    fn start(f: *Proxy) !void {
        var control: [2]c.fd_t = undefined;
        if (c.socketpair(c.AF.UNIX, c.SOCK.STREAM, 0, &control) != 0) return error.SocketFailed;
        for (0..rails) |i| {
            const sv = try pair();
            for (&f.ranks, 0..) |*r, rank| {
                r.posix[i] = .{ .fd = sv[rank] };
                r.devices[i] = r.posix[i].device();
            }
        }
        for (&f.ranks, 0..) |*r, rank| {
            r.tx = try std.heap.page_allocator.alloc(u8, nslot * slot_bytes);
            r.rx = try std.heap.page_allocator.alloc(u8, nslot * slot_bytes);
            r.engine = .{ .w = try wire.Wire.init(r.devices[0..rails], settings(60000), @intCast(rank), @splat(9)) };
            r.pair = .{ .fd = control[rank], .rank = @intCast(rank), .failure = &r.engine.w.failure, .shared = &r.shared };
            r.proxy = .{ .shared = &r.shared, .tx = r.tx, .rx = r.rx, .engine = &r.engine, .pair = &r.pair };
            try r.engine.start();
            try r.pair.start();
            r.thread = try std.Thread.spawn(.{}, core.Core.run, .{&r.proxy});
        }
    }

    fn close(f: *Proxy) void {
        const until = wire.monotonicNs() + std.time.ns_per_s;
        for (&f.ranks) |*r| {
            r.proxy.stop.store(true, .release);
            r.pair.fail(error.Aborted);
        }
        for (&f.ranks) |*r| {
            if (r.thread) |th| th.join();
            r.engine.close(until) catch {};
            r.pair.close();
            std.heap.page_allocator.free(r.tx);
            std.heap.page_allocator.free(r.rx);
        }
    }
};

/// Host stand-in for the GPU side of one rank: stage, publish ready, wait done, mark consumed.
const Gpu = struct {
    r: *Rank,
    n: usize,
    iters: usize,
    gap_every: usize = 0,
    samples: []u64,
    gap_samples: []u64 = &.{},
    gaps: usize = 0,
    stage_ns: u64 = 0,
    failed: bool = false,

    fn run(g: *Gpu) void {
        var q: u64 = 1;
        for (0..g.iters) |i| {
            if (g.gap_every != 0 and i % g.gap_every == g.gap_every - 1) {
                var ts: c.timespec = .{ .sec = 0, .nsec = 30 * std.time.ns_per_ms };
                _ = c.nanosleep(&ts, null);
            }
            const s = &g.r.shared.slot[q % nslot];
            const base = (q % nslot) * slot_bytes;
            const t0 = wire.monotonicNs();
            @memset(g.r.tx[base..][0..g.n], @truncate(q));
            const t1 = wire.monotonicNs();
            g.stage_ns += t1 - t0;
            s.bytes = g.n;
            s.site = 0x60003;
            @atomicStore(u64, &g.r.shared.seq, q, .release);
            @atomicStore(u64, &s.ready, q, .release);
            const until = wire.monotonicNs() + 10 * std.time.ns_per_s;
            while (@atomicLoad(u64, &s.done, .acquire) != q) {
                if (@atomicLoad(u32, &g.r.shared.abort, .acquire) != 0 or wire.monotonicNs() > until) {
                    g.failed = true;
                    return;
                }
                std.atomic.spinLoopHint();
            }
            const dt = wire.monotonicNs() - t1;
            if (g.gap_every != 0 and i % g.gap_every == g.gap_every - 1) {
                g.gap_samples[g.gaps] = dt;
                g.gaps += 1;
            } else g.samples[i - g.gaps] = dt;
            @atomicStore(u64, &s.consumed, q, .release);
            q += 1;
        }
    }
};

const ProxyResult = struct { stats: Stats, gap: ?Stats, stage_us: f64 };

fn proxyGather(n: usize, iters: usize, gap_every: usize) !ProxyResult {
    const gpa = std.heap.page_allocator;
    var f = try gpa.create(Proxy);
    defer gpa.destroy(f);
    f.* = .{};
    try f.start();
    defer f.close();
    const ngap = if (gap_every == 0) 0 else iters / gap_every;
    const s = try gpa.alloc(u64, 4 * iters);
    defer gpa.free(s);
    var a: Gpu = .{ .r = &f.ranks[0], .n = n, .iters = iters, .gap_every = gap_every, .samples = s[0..iters], .gap_samples = s[2 * iters ..][0..iters] };
    var b: Gpu = .{ .r = &f.ranks[1], .n = n, .iters = iters, .gap_every = gap_every, .samples = s[iters..][0..iters], .gap_samples = s[3 * iters ..][0..iters] };
    const th = try std.Thread.spawn(.{}, Gpu.run, .{&b});
    a.run();
    th.join();
    if (a.failed or b.failed) return error.ProxyFailed;
    return .{
        .stats = Stats.of(a.samples[0 .. iters - ngap]),
        .gap = if (ngap > 0) Stats.of(a.gap_samples[0..ngap]) else null,
        .stage_us = @as(f64, @floatFromInt(a.stage_ns)) / @as(f64, @floatFromInt(iters)) / 1000.0,
    };
}

pub fn report(iters: usize) !void {
    const p = std.debug.print;
    const gpa = std.heap.page_allocator;
    const samples = try gpa.alloc(u64, iters);
    defer gpa.free(samples);
    const window: []const u8 = if (!@hasField(wire.Settings, "window_bytes")) "n/a (alternating)" else if (window_bytes == 0) "0 (alternating)" else "set";
    p("tbstream perf (host loopback socketpair, {d} rail(s) for wire/proxy, chunk {d} KiB, window {s} {d} KiB, slot {d} KiB, iters {d})\n", .{ rails, chunk >> 10, window, window_bytes >> 10, slot_bytes >> 10, iters });
    const op = try devop(iters, samples);
    p("devop  64B write+read  raw p10 {d:.2} p50 {d:.2} us  posix p10 {d:.2} p50 {d:.2} us  wrapper overhead/op (p10) {d:.2} us\n", .{ op.raw.p10, op.raw.p50, op.posix.p10, op.posix.p50, (op.posix.p10 - op.raw.p10) / 2.0 });
    for ([_]usize{ 0, 1024, 7168, 65536, 1024 * 1024, slot_bytes }) |n| {
        const it = if (n >= 1024 * 1024) @max(iters / 20, 10) else iters;
        const l = try link(n, it, samples);
        const wr = try wireExchange(n, it, samples);
        p("n={d:>8}  link p10 {d:>8.2} p50 {d:>8.2}  wire p10 {d:>8.2} p50 {d:>8.2} p90 {d:>8.2}  devcalls/call {d:.1}  in-call {d:.2} us\n", .{ n, l.p10, l.p50, wr.stats.p10, wr.stats.p50, wr.stats.p90, wr.calls, wr.in_call_us });
    }
    for ([_]usize{ 1024, 7168, 65536, 1024 * 1024, slot_bytes }) |n| {
        const it = if (n >= 1024 * 1024) @max(iters / 20, 10) else iters;
        const r = try proxyGather(n, it, 0);
        p("n={d:>8}  proxy ready->done p10 {d:>8.2} p50 {d:>8.2} p90 {d:>8.2}  stage memcpy {d:.2} us\n", .{ n, r.stats.p10, r.stats.p50, r.stats.p90, r.stage_us });
    }
    const g = try proxyGather(7168, @max(iters / 10, 40), 4);
    p("n=    7168  proxy after 30 ms idle gap p50 {d:>8.2} p90 {d:>8.2} (steady p50 {d:.2})\n", .{ g.gap.?.p50, g.gap.?.p90, g.stats.p50 });
}

pub fn main() !void {
    var iters: usize = 2000;
    if (c.getenv("TBS_PERF_ITERS")) |v| iters = try std.fmt.parseInt(usize, std.mem.span(v), 10);
    if (c.getenv("TBS_PERF_RAILS")) |v| rails = std.math.clamp(try std.fmt.parseInt(usize, std.mem.span(v), 10), 1, 2);
    if (c.getenv("TBS_PERF_WINDOW_KIB")) |v| window_bytes = 1024 * try std.fmt.parseInt(usize, std.mem.span(v), 10);
    try report(@max(iters, 40));
}

test "tbstream perf: timing breakdown runs end to end on loopback with one and two rails" {
    if (@import("builtin").os.tag != .linux) return error.SkipZigTest;
    defer rails = 1;
    for ([_]usize{ 1, 2 }) |r| {
        rails = r;
        try report(40);
    }
}
