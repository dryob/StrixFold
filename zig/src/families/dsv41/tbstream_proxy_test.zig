//! Two ranks, production slot/rail engines, socket devices and host stage/collect stand-ins.
const std = @import("std");
const wire = @import("tbstream_wire.zig");
const core = @import("tbstream_core.zig");
const Shared = @import("tbstream_slots.zig").Shared;
const Posix = @import("tbstream_device.zig").Posix;
const gpu = @import("gpu");
const coll = @import("coll.zig");
const Gather = @import("tbstream_gather.zig").Gather;
const t = std.testing;
const c = std.c;
const slot_bytes = 8192;
const nslot = 4;
const Rank = struct {
    shared: Shared = std.mem.zeroes(Shared),
    tx: [nslot * slot_bytes]u8 = undefined,
    rx: [nslot * slot_bytes]u8 = undefined,
    devices: [4]wire.Device = undefined,
    posix: [4]Posix = undefined,
    engine: core.Engine = undefined,
    pair: core.Pair = undefined,
    proxy: core.Core = undefined,
    thread: ?std.Thread = null,
};

const Fixture = struct {
    ranks: [2]Rank = .{ .{}, .{} },

    fn start(f: *Fixture, ms: u64) !void {
        var control: [2]c.fd_t = undefined;
        if (c.socketpair(c.AF.UNIX, c.SOCK.STREAM, 0, &control) != 0) return error.SocketFailed;
        for (0..4) |i| {
            var sv: [2]c.fd_t = undefined;
            if (c.socketpair(c.AF.UNIX, c.SOCK.STREAM, 0, &sv) != 0) return error.SocketFailed;
            for (&f.ranks, 0..) |*r, rank| {
                r.posix[i] = .{ .fd = sv[rank] };
                r.devices[i] = r.posix[i].device();
            }
        }
        const settings: wire.Settings = .{ .devices = "/dev/tbstream0,/dev/tbstream1,/dev/tbstream2,/dev/tbstream3", .rails = 4, .chunk_bytes = 1024, .slot_bytes = slot_bytes, .slots = nslot, .deadline_ms = ms, .window_bytes = 2048 };
        for (&f.ranks, 0..) |*r, rank| {
            r.engine = .{ .w = try wire.Wire.init(&r.devices, settings, @intCast(rank), @splat(9)) };
            r.pair = .{ .fd = control[rank], .rank = @intCast(rank), .failure = &r.engine.w.failure, .shared = &r.shared };
            r.proxy = .{ .shared = &r.shared, .tx = &r.tx, .rx = &r.rx, .engine = &r.engine, .pair = &r.pair };
            try r.engine.start();
            try r.pair.start();
            r.thread = try std.Thread.spawn(.{}, core.Core.run, .{&r.proxy});
        }
    }

    fn close(f: *Fixture) void {
        const until = wire.monotonicNs() + std.time.ns_per_s;
        for (&f.ranks) |*r| {
            r.proxy.stop.store(true, .release);
            r.pair.fail(error.Aborted);
        }
        for (&f.ranks) |*r| {
            if (r.thread) |th| th.join();
            r.engine.close(until) catch unreachable;
            r.pair.close();
        }
    }
};

fn pattern(q: usize, rank: usize, i: usize) u8 {
    return @truncate((q *% 131) ^ (rank << 7) ^ (i *% 71));
}

const Gpu = struct {
    r: *Rank,
    rank: usize,
    rounds: usize,
    bad: usize = 0,
    failed: bool = false,
    fn run(g: *Gpu) void {
        for (1..g.rounds + 1) |q| {
            const n = ([_]usize{ 1, 3, 1023, 1024, 1025, 4097, slot_bytes })[q % 7];
            const s = &g.r.shared.slot[q % nslot];
            const base = (q % nslot) * slot_bytes;
            for (g.r.tx[base..][0..n], 0..) |*b, i| b.* = pattern(q, g.rank, i);
            s.bytes = n;
            s.site = 0x60003;
            @atomicStore(u64, &g.r.shared.seq, q, .release);
            @atomicStore(u64, &s.ready, q, .release);
            const until = wire.monotonicNs() + 3 * std.time.ns_per_s;
            while (@atomicLoad(u64, &s.done, .acquire) != q) {
                if (@atomicLoad(u32, &g.r.shared.abort, .acquire) != 0 or wire.monotonicNs() > until) {
                    g.failed = true;
                    return;
                }
                std.atomic.spinLoopHint();
            }
            for (g.r.rx[base..][0..n], 0..) |b, i| g.bad += @intFromBool(b != pattern(q, 1 - g.rank, i));
            @atomicStore(u64, &s.consumed, q, .release);
        }
    }
};

test "tbstream proxy: 2048 consecutive all-gathers preserve variable-size content and slot order" {
    var f: Fixture = .{};
    try f.start(2000);
    defer f.close();
    var a: Gpu = .{ .r = &f.ranks[0], .rank = 0, .rounds = 2048 };
    var b: Gpu = .{ .r = &f.ranks[1], .rank = 1, .rounds = 2048 };
    const th = try std.Thread.spawn(.{}, Gpu.run, .{&b});
    a.run();
    th.join();
    try t.expect(!a.failed and !b.failed);
    try t.expectEqual(@as(usize, 0), a.bad + b.bad);
    for (&f.ranks) |*r| try t.expectEqual(@as(u64, 2048), r.proxy.exchanged.load(.acquire));
}

test "tbstream proxy: small gather uses rail zero in the slot owner only, large gather requires parallel rails" {
    var f: Fixture = .{};
    try f.start(1000);
    defer f.close();
    var a: Gpu = .{ .r = &f.ranks[0], .rank = 0, .rounds = 7 };
    var b: Gpu = .{ .r = &f.ranks[1], .rank = 1, .rounds = 7 };
    const th = try std.Thread.spawn(.{}, Gpu.run, .{&b});
    a.run();
    th.join();
    try t.expect(!a.failed and !b.failed);
    // q=1..7 carry 3, 1023, 1024, 1025, 4097, 8192 and 1 bytes: the four within one chunk use rail 0 only, the
    // three larger stripe over rails 1..3's workers too (one worker generation each). Rail 0 runs in the slot
    // owner and has no worker thread.
    for (&f.ranks) |*r| {
        try t.expectEqual(@as(u64, 4), r.engine.direct);
        try t.expectEqual(null, r.engine.workers[0].thread);
        try t.expectEqual(@as(u64, 0), r.engine.workers[0].done.load(.acquire));
        for (r.engine.workers[1..4]) |*worker| try t.expectEqual(@as(u64, 3), worker.done.load(.acquire));
    }
}

test "tbstream proxy: close interrupts in-flight slots within one second" {
    var f: Fixture = .{};
    try f.start(5000);
    const s = &f.ranks[0].shared.slot[1];
    s.bytes = slot_bytes;
    s.site = 7;
    @atomicStore(u64, &s.ready, 1, .release);
    const before = wire.monotonicNs();
    // A full slot stripes over all four rails; rail 0 runs in the slot owner, rails 1..3 in their workers.
    while (f.ranks[0].engine.workers[1].ready.load(.acquire) == 0) core.pause();
    f.close();
    try t.expect(wire.monotonicNs() - before < std.time.ns_per_s);
    try t.expectEqual(@as(u64, 0), s.done);
}

fn expectSlotMismatch(bytes: u64, ready: u64) !void {
    var f: Fixture = .{};
    try f.start(2000);
    defer f.close();
    const bad = &f.ranks[1];
    // Slot 1 ends at each slice boundary: accepting an oversized length would trap in Debug.
    bad.proxy.tx = bad.tx[0 .. 2 * slot_bytes];
    bad.proxy.rx = bad.rx[0 .. 2 * slot_bytes];
    @memset(&bad.rx, 0xa5);
    const s = &bad.shared.slot[1];
    s.bytes = bytes;
    s.site = 7;
    @atomicStore(u64, &bad.shared.seq, ready, .release);
    @atomicStore(u64, &s.ready, ready, .release);
    const until = wire.monotonicNs() + std.time.ns_per_s;
    while (!f.ranks[0].proxy.exited.load(.acquire) or !bad.proxy.exited.load(.acquire)) {
        try t.expect(wire.monotonicNs() < until);
        core.pause();
    }
    for (&f.ranks) |*r| {
        try t.expectError(error.Mismatch, r.pair.check());
        try t.expect(@atomicLoad(u32, &r.shared.abort, .acquire) != 0);
        for (&r.shared.slot) |*slot| try t.expectEqual(@as(u64, 0), @atomicLoad(u64, &slot.done, .acquire));
        try t.expectEqual(@as(u64, 0), r.proxy.exchanged.load(.acquire));
        try t.expectEqual(@as(u64, 0), r.engine.generation);
    }
    try t.expect(std.mem.allEqual(u8, &bad.rx, 0xa5));
    var host: HostGpu = .{ .r = bad };
    host.init(1);
    const counts = host.g.collective().counts();
    try t.expectEqual(ready, counts.staged);
    try t.expectEqual(@as(u64, 0), counts.cable1);
}

test "tbstream core: oversized slot fails both ranks with Mismatch before buffer access or done" {
    try expectSlotMismatch(slot_bytes + 1, 1);
}

test "tbstream core: skipped ready sequence fails both ranks with Mismatch without done" {
    try expectSlotMismatch(1, 1 + nslot);
}

const HostGpu = struct {
    r: *Rank,
    q: u64 = 0,
    capture: bool = false,
    all_gather: bool = false,
    g: Gather = undefined,
    err: ?coll.Error = null,
    send: []u8 = &.{},
    recv: []u8 = &.{},
    timer: coll.Timer = .{ .mode = .call },
    const ops: Gather.Ops = .{ .capturing = capturing, .stage = stage, .collect = collect, .close = close };
    fn init(h: *HostGpu, rank: u32) void {
        h.g = .{ .ptr = h, .ops = &ops, .pair = &h.r.pair, .engine = &h.r.engine, .rank = rank, .slot_bytes = slot_bytes };
    }
    fn stream() gpu.Stream {
        return .{ .d = undefined, .handle = null };
    }
    fn capturing(ptr: *anyopaque, _: gpu.Stream) coll.Error!bool {
        const h: *HostGpu = @ptrCast(@alignCast(ptr));
        return h.capture;
    }
    fn stage(ptr: *anyopaque, _: gpu.Stream, site: coll.Site, send: u64, own: u64, n: usize) coll.Error!void {
        const h: *HostGpu = @ptrCast(@alignCast(ptr));
        h.q += 1;
        const s = &h.r.shared.slot[h.q % nslot];
        const base = (h.q % nslot) * slot_bytes;
        @memcpy(h.r.tx[base..][0..n], @as([*]const u8, @ptrFromInt(send))[0..n]);
        @memcpy(@as([*]u8, @ptrFromInt(own))[0..n], @as([*]const u8, @ptrFromInt(send))[0..n]);
        s.bytes = n;
        s.site = (@as(u32, @backingInt(site.phase)) << 16) | site.layer;
        @atomicStore(u64, &h.r.shared.seq, h.q, .release);
        @atomicStore(u64, &s.ready, h.q, .release);
    }
    fn collect(ptr: *anyopaque, _: gpu.Stream, peer: u64, n: usize) coll.Error!void {
        const h: *HostGpu = @ptrCast(@alignCast(ptr));
        const s = &h.r.shared.slot[h.q % nslot];
        const until = wire.monotonicNs() + 3 * std.time.ns_per_s;
        while (@atomicLoad(u64, &s.done, .acquire) != h.q) {
            try h.r.pair.check();
            if (wire.monotonicNs() > until) return error.Timeout;
            std.atomic.spinLoopHint();
        }
        const base = (h.q % nslot) * slot_bytes;
        @memcpy(@as([*]u8, @ptrFromInt(peer))[0..n], h.r.rx[base..][0..n]);
        @atomicStore(u64, &s.consumed, h.q, .release);
    }
    fn close(_: *anyopaque) void {}
    fn run(h: *HostGpu) void {
        var collective = h.g.collective();
        collective.timer = &h.timer;
        if (h.all_gather) {
            collective.allGather(.at(.round_head, 3), @intFromPtr(h.send.ptr), @intFromPtr(h.recv.ptr), h.send.len, .u8, stream()) catch |err| {
                h.err = err;
            };
            return;
        }
        const pending = collective.gatherBegin(.at(.prompt_head, 3), @intFromPtr(h.send.ptr), @intFromPtr(h.recv.ptr), h.send.len, .u8, stream()) catch |err| {
            h.err = err;
            return;
        };
        collective.gatherEnd(pending, stream()) catch |err| {
            h.err = err;
        };
    }
};

test "tbstream proxy: Coll prompt_gather segments beyond a slot in rank order and retains COLL_TIME" {
    var f: Fixture = .{};
    try f.start(2000);
    defer f.close();
    const n = slot_bytes * 3 + 17;
    var send: [2][n]u8 = undefined;
    var recv: [2][2 * n]u8 = undefined;
    var h: [2]HostGpu = .{ .{ .r = &f.ranks[0] }, .{ .r = &f.ranks[1] } };
    for (&h, 0..) |*host, rank| {
        for (&send[rank], 0..) |*b, i| b.* = pattern(41, rank, i);
        host.init(@intCast(rank));
        host.send = &send[rank];
        host.recv = &recv[rank];
    }
    const th = try std.Thread.spawn(.{}, HostGpu.run, .{&h[1]});
    h[0].run();
    th.join();
    for (&h, 0..) |*host, rank| {
        try t.expectEqual(null, host.err);
        try t.expectEqualSlices(u8, &send[0], recv[rank][0..n]);
        try t.expectEqualSlices(u8, &send[1], recv[rank][n..]);
        try t.expectEqual(@as(u64, 4), host.q);
        try t.expect(host.g.collective().capturable);
        try t.expectEqual(@as(u64, 1), host.timer.rounds.calls[@backingInt(coll.Timer.Kind.prompt_gather)]);
    }
}

test "tbstream proxy: Coll allGather covers zero, odd and full slots with capture refusal and sticky errors" {
    var f: Fixture = .{};
    try f.start(2000);
    defer f.close();
    var send: [2][slot_bytes + 1]u8 = undefined;
    var recv: [2][2 * (slot_bytes + 1)]u8 = undefined;
    var h: [2]HostGpu = .{ .{ .r = &f.ranks[0], .all_gather = true }, .{ .r = &f.ranks[1], .all_gather = true } };
    for (&h, 0..) |*host, rank| {
        host.init(@intCast(rank));
        host.capture = true;
        for (&send[rank], 0..) |*b, i| b.* = pattern(43, rank, i);
    }
    for ([_]usize{ 0, 1, 3, 1024, 1025, slot_bytes }) |n| {
        for (&h, 0..) |*host, rank| {
            host.send = send[rank][0..n];
            host.recv = recv[rank][0 .. 2 * n];
        }
        const th = try std.Thread.spawn(.{}, HostGpu.run, .{&h[1]});
        h[0].run();
        th.join();
        for (&h, 0..) |*host, rank| {
            try t.expectEqual(null, host.err);
            try t.expectEqualSlices(u8, send[0][0..n], recv[rank][0..n]);
            try t.expectEqualSlices(u8, send[1][0..n], recv[rank][n .. 2 * n]);
        }
    }
    for (&h) |*host| {
        try t.expectEqual(@as(u64, 5), host.q);
        try t.expectEqual(@as(u64, 6), host.timer.rounds.calls[@backingInt(coll.Timer.Kind.all_gather)]);
    }
    // A slot-sized captured call is valid; oversized capture fails before staging anything.
    for (&h, 0..) |*host, rank| {
        host.send = &send[rank];
        host.recv = &recv[rank];
    }
    const th = try std.Thread.spawn(.{}, HostGpu.run, .{&h[1]});
    h[0].run();
    th.join();
    for (&h) |*host| {
        try t.expectEqual(error.CollectiveFailed, host.err.?);
        try t.expectEqual(@as(u64, 5), host.q);
        var collective = host.g.collective();
        collective.abort(.shutdown);
        try t.expectError(error.CollectiveFailed, collective.check());
        try t.expectError(error.CollectiveFailed, collective.allGather(.at(.test_only, 0), 0, 0, 0, .u8, HostGpu.stream()));
    }
}

const Stall = struct {
    original: wire.Device,
    entered: std.atomic.Value(bool) = .init(false),
    const vtable: wire.Device.VTable = .{ .read = read, .write = write, .close = close };
    fn read(ptr: *anyopaque, _: []u8, f: *wire.Failure, until: u64) wire.IoError!usize {
        const s: *Stall = @ptrCast(@alignCast(ptr));
        s.entered.store(true, .release);
        while (true) {
            try f.check(until);
            core.pause();
        }
    }
    fn write(ptr: *anyopaque, b: []const u8, f: *wire.Failure, until: u64) wire.IoError!usize {
        const s: *Stall = @ptrCast(@alignCast(ptr));
        return s.original.vtable.write(s.original.ptr, b, f, until);
    }
    fn close(ptr: *anyopaque, until: u64) wire.Error!void {
        const s: *Stall = @ptrCast(@alignCast(ptr));
        return s.original.vtable.close(s.original.ptr, until);
    }
};

fn stageFault(f: *Fixture) void {
    for (&f.ranks) |*r| {
        r.shared.slot[1].bytes = slot_bytes;
        r.shared.slot[1].site = 7;
        @atomicStore(u64, &r.shared.slot[1].ready, 1, .release);
    }
}

test "tbstream proxy: dropped or delayed rail poisons both ranks with the same deadline error" {
    var f: Fixture = .{};
    try f.start(80);
    defer f.close();
    var stall: Stall = .{ .original = f.ranks[1].devices[2] };
    f.ranks[1].devices[2] = .{ .ptr = &stall, .vtable = &Stall.vtable };
    stageFault(&f);
    const until = wire.monotonicNs() + std.time.ns_per_s;
    while (!f.ranks[0].proxy.exited.load(.acquire) or !f.ranks[1].proxy.exited.load(.acquire)) {
        try t.expect(wire.monotonicNs() < until);
        core.pause();
    }
    try t.expect(stall.entered.load(.acquire));
    for (&f.ranks) |*r| {
        try t.expectError(error.Timeout, r.pair.check());
        try t.expectError(error.Timeout, r.pair.check());
        try t.expectEqual(@as(u64, 0), r.shared.slot[1].done);
    }
}

test "tbstream proxy: any-thread abort races an active rail without publishing done or changing poison" {
    var f: Fixture = .{};
    try f.start(2000);
    defer f.close();
    var stall: Stall = .{ .original = f.ranks[1].devices[1] };
    f.ranks[1].devices[1] = .{ .ptr = &stall, .vtable = &Stall.vtable };
    stageFault(&f);
    const until = wire.monotonicNs() + std.time.ns_per_s;
    while (!stall.entered.load(.acquire)) {
        try t.expect(wire.monotonicNs() < until);
        core.pause();
    }
    const Abort = struct {
        fn run(p: *core.Pair) void {
            for (0..100) |_| p.fail(error.Aborted);
        }
    };
    const th = try std.Thread.spawn(.{}, Abort.run, .{&f.ranks[0].pair});
    Abort.run(&f.ranks[1].pair);
    th.join();
    for (&f.ranks) |*r| {
        try t.expectError(error.Aborted, r.pair.check());
        r.pair.fail(error.Timeout);
        try t.expectError(error.Aborted, r.pair.check());
        try t.expectEqual(@as(u64, 0), r.shared.slot[1].done);
    }
}
