//! Byte reconstruction and real blocking cancellation without a USB4 device or GPU.
const std = @import("std");
const w = @import("tbstream_wire.zig");
const Posix = @import("tbstream_device.zig").Posix;
const t = std.testing;
const c = std.c;

fn settings(rails: usize, slot: usize) w.Settings {
    const names = [_][]const u8{
        "/dev/tbstream0",
        "/dev/tbstream0,/dev/tbstream1",
        "/dev/tbstream0,/dev/tbstream1,/dev/tbstream2",
        "/dev/tbstream0,/dev/tbstream1,/dev/tbstream2,/dev/tbstream3",
    };
    return .{ .devices = names[rails - 1], .rails = rails, .chunk_bytes = 1024, .slot_bytes = slot, .deadline_ms = 2000 };
}

const Exchange = struct {
    wire: *w.Wire,
    tx: []const u8,
    rx: []u8,
    err: ?w.Error = null,
    site: u32 = 7,

    fn run(e: *Exchange) void {
        e.wire.exchange(e.site, e.tx, e.rx) catch |err| {
            e.err = err;
        };
    }
};

test "tbstream: uneven chunks, one byte, odd sizes and full slots reconstruct on one to four rails" {
    if (@import("builtin").os.tag != .linux) return error.SkipZigTest;
    const slot = 4352 * 1024;
    // Strict alternation and two pipelined windows (the environment default is two chunks).
    for ([_]usize{ 0, 2048, 5120 }) |window| {
        for (1..5) |rails| {
            var p: [2][4]Posix = undefined;
            var devices: [2][4]w.Device = undefined;
            for (0..rails) |i| {
                var sv: [2]c.fd_t = undefined;
                if (c.socketpair(c.AF.UNIX, c.SOCK.STREAM, 0, &sv) != 0) return error.SocketFailed;
                for (0..2) |rank| {
                    p[rank][i] = .{ .fd = sv[rank] };
                    devices[rank][i] = p[rank][i].device();
                }
            }
            var s = settings(rails, slot);
            s.window_bytes = window;
            var wires = [_]w.Wire{
                try w.Wire.init(devices[0][0..rails], s, 0, @splat(3)),
                try w.Wire.init(devices[1][0..rails], s, 1, @splat(3)),
            };
            defer for (&wires) |*wire| wire.close() catch unreachable;
            for ([_]usize{ 0, 1, 1023, 1025, 1024 * 7 + 3, slot }) |n| {
                const tx0 = try t.allocator.alloc(u8, n);
                defer t.allocator.free(tx0);
                const tx1 = try t.allocator.alloc(u8, n);
                defer t.allocator.free(tx1);
                const rx0 = try t.allocator.alloc(u8, n);
                defer t.allocator.free(rx0);
                const rx1 = try t.allocator.alloc(u8, n);
                defer t.allocator.free(rx1);
                for (tx0, tx1, 0..) |*a, *b, i| {
                    a.* = @truncate(i *% 131);
                    b.* = @truncate((i *% 71) ^ 19);
                }
                var a: Exchange = .{ .wire = &wires[0], .tx = tx0, .rx = rx0 };
                var b: Exchange = .{ .wire = &wires[1], .tx = tx1, .rx = rx1 };
                const th = try std.Thread.spawn(.{}, Exchange.run, .{&b});
                a.run();
                th.join();
                try t.expectEqual(null, a.err);
                try t.expectEqual(null, b.err);
                try t.expectEqualSlices(u8, tx1, rx0);
                try t.expectEqualSlices(u8, tx0, rx1);
            }
        }
    }
}

const Memory = struct {
    bytes: [32]u8 = undefined,
    pos: usize = 0,
    len: usize = 0,
    interrupted: bool = false,
    closes: usize = 0,

    const vtable: w.Device.VTable = .{ .read = read, .write = write, .close = close };
    fn device(m: *Memory) w.Device {
        return .{ .ptr = m, .vtable = &vtable };
    }
    fn read(ptr: *anyopaque, out: []u8, _: *w.Failure, _: u64) w.IoError!usize {
        const m: *Memory = @ptrCast(@alignCast(ptr));
        const n = @min(3, @min(out.len, m.len - m.pos));
        @memcpy(out[0..n], m.bytes[m.pos..][0..n]);
        m.pos += n;
        return n;
    }
    fn write(ptr: *anyopaque, in: []const u8, _: *w.Failure, _: u64) w.IoError!usize {
        const m: *Memory = @ptrCast(@alignCast(ptr));
        if (!m.interrupted) {
            m.interrupted = true;
            return error.Interrupted;
        }
        const n = @min(2, in.len);
        @memcpy(m.bytes[m.len..][0..n], in[0..n]);
        m.len += n;
        return n;
    }
    fn close(ptr: *anyopaque, _: u64) w.Error!void {
        const m: *Memory = @ptrCast(@alignCast(ptr));
        m.closes += 1;
    }
};

test "tbstream: blocking open owns only a regular fixture and validates failure before opening" {
    const fd = try std.posix.memfd_create("tbstream-fixture", 0);
    defer _ = c.close(fd);
    var name: [128]u8 = undefined;
    const text = try std.fmt.bufPrint(&name, "/proc/self/fd/{d}\x00", .{fd});
    const path = text[0 .. text.len - 1 :0];
    var failure: w.Failure = .{};
    var p = try Posix.open(path, &failure, w.monotonicNs() + std.time.ns_per_s);
    try p.device().vtable.close(&p, w.monotonicNs() + std.time.ns_per_s);
    try t.expect(p.closed);
    try t.expectError(error.CollectiveFailed, Posix.open("/nonexistent-tbstream-fixture", &failure, w.monotonicNs() + std.time.ns_per_s));
    _ = @intFromError(failure.poison(error.Aborted));
    try t.expectError(error.CollectiveFailed, Posix.open(path, &failure, w.monotonicNs() + std.time.ns_per_s));
}

test "tbstream: exact I/O retries short operations and EINTR without losing bytes" {
    var m: Memory = .{};
    var failure: w.Failure = .{};
    const until = w.monotonicNs() + std.time.ns_per_s;
    const input = "short transfers";
    try m.device().writeAll(input, &failure, until);
    var out: [input.len]u8 = undefined;
    try m.device().readAll(&out, &failure, until);
    try t.expectEqualSlices(u8, input, &out);
}

const Blocked = struct {
    dev: w.Device,
    failure: *w.Failure,
    until: u64,
    writing: bool,
    started: std.atomic.Value(bool) = .init(false),
    done: std.atomic.Value(bool) = .init(false),
    err: ?w.Error = null,

    fn run(b: *Blocked) void {
        var bytes: [4096]u8 = @splat(1);
        b.started.store(true, .release);
        if (b.writing) {
            while (true) b.dev.writeAll(&bytes, b.failure, b.until) catch |e| {
                b.err = e;
                break;
            };
        } else b.dev.readAll(&bytes, b.failure, b.until) catch |e| {
            b.err = e;
        };
        b.done.store(true, .release);
    }
};

fn pause(ns: u64) void {
    var ts: c.timespec = .{ .sec = @intCast(ns / std.time.ns_per_s), .nsec = @intCast(ns % std.time.ns_per_s) };
    _ = c.nanosleep(&ts, null);
}

test "tbstream: any-thread abort wakes blocked POSIX read and write and retains the first error" {
    if (@import("builtin").os.tag != .linux) return error.SkipZigTest;
    for ([_]bool{ false, true }) |writing| {
        var sv: [2]c.fd_t = undefined;
        if (c.socketpair(c.AF.UNIX, c.SOCK.STREAM, 0, &sv) != 0) return error.SocketFailed;
        defer _ = c.close(sv[1]);
        var posix: Posix = .{ .fd = sv[0] };
        defer posix.device().vtable.close(&posix, w.monotonicNs() + std.time.ns_per_s) catch unreachable;
        var failure: w.Failure = .{};
        var b: Blocked = .{ .dev = posix.device(), .failure = &failure, .writing = writing, .until = w.monotonicNs() + 2 * std.time.ns_per_s };
        const th = try std.Thread.spawn(.{}, Blocked.run, .{&b});
        while (!b.started.load(.acquire)) std.atomic.spinLoopHint();
        pause(50 * std.time.ns_per_ms);
        const pending = !b.done.load(.acquire);
        const start = w.monotonicNs();
        _ = @intFromError(failure.poison(error.Aborted));
        th.join();
        try t.expect(pending);
        try t.expect(w.monotonicNs() - start < std.time.ns_per_s);
        try t.expectEqual(error.Aborted, b.err.?);
        try t.expectError(error.Aborted, b.dev.writeAll("x", &failure, b.until));
        _ = @intFromError(failure.poison(error.Timeout));
        try t.expectError(error.Aborted, failure.status());
    }
}

test "tbstream: deadline interrupts a blocked exchange and poisons every later call with Timeout" {
    if (@import("builtin").os.tag != .linux) return error.SkipZigTest;
    var sv: [2]c.fd_t = undefined;
    if (c.socketpair(c.AF.UNIX, c.SOCK.STREAM, 0, &sv) != 0) return error.SocketFailed;
    defer _ = c.close(sv[1]);
    var p: Posix = .{ .fd = sv[0] };
    var devices = [_]w.Device{p.device()};
    var s = settings(1, 4096);
    s.deadline_ms = 50;
    var wire = try w.Wire.init(&devices, s, 1, @splat(2));
    defer wire.close() catch unreachable;
    var rx: [1]u8 = undefined;
    const start = w.monotonicNs();
    try t.expectError(error.Timeout, wire.exchange(7, "x", &rx));
    const elapsed = w.monotonicNs() - start;
    try t.expect(elapsed >= 50 * std.time.ns_per_ms and elapsed < std.time.ns_per_s);
    wire.abort();
    try t.expectError(error.Timeout, wire.exchange(7, "x", &rx));
}

test "tbstream: close aborts an in-flight exchange before closing its descriptor" {
    var sv: [2]c.fd_t = undefined;
    if (c.socketpair(c.AF.UNIX, c.SOCK.STREAM, 0, &sv) != 0) return error.SocketFailed;
    defer _ = c.close(sv[1]);
    var p: Posix = .{ .fd = sv[0] };
    var devices = [_]w.Device{p.device()};
    var wire = try w.Wire.init(&devices, settings(1, 4096), 1, @splat(2));
    var rx: [1]u8 = undefined;
    var exchange: Exchange = .{ .wire = &wire, .tx = "x", .rx = &rx };
    const th = try std.Thread.spawn(.{}, Exchange.run, .{&exchange});
    while (wire.state.load(.acquire) == 0) std.atomic.spinLoopHint();
    pause(20 * std.time.ns_per_ms);
    const start = w.monotonicNs();
    const result = wire.close();
    th.join();
    try result;
    try t.expect(w.monotonicNs() - start < std.time.ns_per_s);
    try t.expectEqual(error.Aborted, exchange.err.?);
    try t.expect(p.closed);
    try wire.close();
}

test "tbstream: peer EOF maps to PeerLost and close is idempotent" {
    if (@import("builtin").os.tag != .linux) return error.SkipZigTest;
    var sv: [2]c.fd_t = undefined;
    if (c.socketpair(c.AF.UNIX, c.SOCK.STREAM, 0, &sv) != 0) return error.SocketFailed;
    _ = c.close(sv[1]);
    var p: Posix = .{ .fd = sv[0] };
    var devices = [_]w.Device{p.device()};
    var wire = try w.Wire.init(&devices, settings(1, 4096), 1, @splat(2));
    var rx: [1]u8 = undefined;
    try t.expectError(error.PeerLost, wire.exchange(7, "x", &rx));
    wire.close() catch unreachable;
    wire.close() catch unreachable;
    try t.expectError(error.PeerLost, wire.check());
}

test "tbstream: writing a closed peer returns PeerLost without delivering SIGPIPE" {
    var original: c.Sigaction = undefined;
    var action = std.mem.zeroes(c.Sigaction);
    action.handler.handler = c.SIG.DFL;
    try t.expectEqual(@as(c_int, 0), c.sigaction(.PIPE, &action, &original));
    defer _ = c.sigaction(.PIPE, &original, null);
    var sv: [2]c.fd_t = undefined;
    if (c.socketpair(c.AF.UNIX, c.SOCK.STREAM, 0, &sv) != 0) return error.SocketFailed;
    _ = c.close(sv[1]);
    var p: Posix = .{ .fd = sv[0] };
    defer p.device().vtable.close(&p, w.monotonicNs() + std.time.ns_per_s) catch unreachable;
    var failure: w.Failure = .{};
    try t.expectError(error.PeerLost, p.device().writeAll("x", &failure, w.monotonicNs() + std.time.ns_per_s));
}

test "tbstream: handshake refuses rail order, count, chunks, slots, deadlines and windows with Mismatch" {
    const s = settings(2, 4096);
    try s.match(s);
    for (0..7) |field| {
        var peer = s;
        switch (field) {
            6 => peer.window_bytes = 2048,
            0 => peer.devices = "/dev/tbstream1,/dev/tbstream0",
            1 => {
                peer.devices = "/dev/tbstream0";
                peer.rails = 1;
            },
            2 => peer.chunk_bytes += 1,
            3 => peer.slot_bytes += 1,
            4 => peer.slots += 1,
            else => peer.deadline_ms += 1,
        }
        var devices: [2]w.Device = undefined;
        var wire = try w.Wire.init(&devices, s, 0, @splat(1));
        try t.expectError(error.Mismatch, wire.agree(peer));
        try t.expectError(error.Mismatch, wire.check());
    }
}

test "tbstream: different epoch, site, size and sequence fail framed exchanges before payload" {
    if (@import("builtin").os.tag != .linux) return error.SkipZigTest;
    for (0..4) |field| {
        var sv: [2]c.fd_t = undefined;
        if (c.socketpair(c.AF.UNIX, c.SOCK.STREAM, 0, &sv) != 0) return error.SocketFailed;
        var p = [_]Posix{ .{ .fd = sv[0] }, .{ .fd = sv[1] } };
        var d0 = [_]w.Device{p[0].device()};
        var d1 = [_]w.Device{p[1].device()};
        var a = try w.Wire.init(&d0, settings(1, 4096), 0, @splat(1));
        var b = try w.Wire.init(&d1, settings(1, 4096), 1, @splat(1));
        defer a.close() catch unreachable;
        defer b.close() catch unreachable;
        if (field == 0) b.epoch = @splat(2);
        if (field == 3) b.seq = 1;
        var rx0: [2]u8 = undefined;
        var rx1: [2]u8 = undefined;
        var x: Exchange = .{ .wire = &a, .tx = "ab", .rx = &rx0 };
        var y: Exchange = .{ .wire = &b, .tx = if (field == 2) "a" else "ab", .rx = rx1[0..if (field == 2) @as(usize, 1) else 2], .site = if (field == 1) 9 else 7 };
        const th = try std.Thread.spawn(.{}, Exchange.run, .{&y});
        x.run();
        th.join();
        try t.expectEqual(error.Mismatch, x.err.?);
        try t.expectEqual(error.Mismatch, y.err.?);
    }
}

test "tbstream: environment settings retain proxy slot defaults and page alignment" {
    const env = struct {
        extern "c" fn setenv([*:0]const u8, [*:0]const u8, c_int) c_int;
        extern "c" fn unsetenv([*:0]const u8) c_int;
    };
    const keys = [_][:0]const u8{ "TF_TBS_DEVICES", "TF_TBS_RAILS", "TF_TBS_CHUNK_KIB", "TF_TBS_DEADLINE_MS", "TF_COLL_SLOT_KIB", "TF_COLL_SLOTS", "TF_TBS_WINDOW_KIB" };
    defer for (keys) |key| {
        _ = env.unsetenv(key);
    };
    for (keys) |key| {
        _ = env.unsetenv(key);
    }
    _ = env.setenv(keys[0], "/dev/tbstream0,/dev/tbstream1", 1);
    _ = env.setenv(keys[1], "2", 1);
    _ = env.setenv(keys[2], "64", 1);
    _ = env.setenv(keys[3], "2000", 1);
    const defaults = try w.Settings.fromEnv();
    try t.expectEqual(@as(usize, 4352 * 1024), defaults.slot_bytes);
    try t.expectEqual(@as(usize, 8), defaults.slots);
    try t.expectEqual(@as(usize, 128 * 1024), defaults.window_bytes);
    _ = env.setenv(keys[6], "0", 1);
    try t.expectEqual(@as(usize, 0), (try w.Settings.fromEnv()).window_bytes);
    _ = env.setenv(keys[6], "32", 1);
    try t.expectError(error.BadSetting, w.Settings.fromEnv());
    _ = env.setenv(keys[6], "256", 1);
    try t.expectEqual(@as(usize, 256 * 1024), (try w.Settings.fromEnv()).window_bytes);
    _ = env.setenv(keys[4], "5", 1);
    _ = env.setenv(keys[5], "4", 1);
    const overrides = try w.Settings.fromEnv();
    try t.expectEqual(@as(usize, 8192), overrides.slot_bytes);
    try t.expectEqual(@as(usize, 4), overrides.slots);
    _ = env.setenv(keys[2], "0", 1);
    try t.expectError(error.BadSetting, w.Settings.fromEnv());
}

test "tbstream: invalid devices and oversized slots fail without I/O" {
    var s = settings(2, 4096);
    for ([_][]const u8{ "/dev/tbstream0", "/dev/tbstream0,/dev/tbstream0", "/dev/tbstream00,/dev/tbstream1" }) |bad| {
        s.devices = bad;
        try t.expectError(error.BadSetting, s.validate());
    }
    var m: Memory = .{};
    var devices = [_]w.Device{m.device()};
    var wire = try w.Wire.init(&devices, settings(1, 1), 0, @splat(1));
    defer wire.close() catch unreachable;
    var rx: [2]u8 = undefined;
    try t.expectError(error.CollectiveFailed, wire.exchange(7, "xx", &rx));
    try t.expectEqual(@as(usize, 0), m.len);
}

const LateWriter = struct {
    fd: c.fd_t,
    delay_ns: u64,
    fn run(l: *LateWriter) void {
        pause(l.delay_ns);
        _ = c.write(l.fd, "late", 4);
    }
};

test "tbstream: a read returning EAGAIN without data (defensive) retries until data or the deadline" {
    if (@import("builtin").os.tag != .linux) return error.SkipZigTest;
    var sv: [2]c.fd_t = undefined;
    if (c.socketpair(c.AF.UNIX, c.SOCK.STREAM, 0, &sv) != 0) return error.SocketFailed;
    defer _ = c.close(sv[1]);
    // SO_RCVTIMEO makes every blocking read return EAGAIN after 1 ms without data. The trial stream driver never does
    // this for blocking I/O; the test only pins the defensive retry path.
    const tv: c.timeval = .{ .sec = 0, .usec = 1000 };
    try t.expectEqual(@as(c_int, 0), c.setsockopt(sv[0], c.SOL.SOCKET, c.SO.RCVTIMEO, std.mem.asBytes(&tv), @sizeOf(c.timeval)));
    var p: Posix = .{ .fd = sv[0] };
    defer p.device().vtable.close(&p, w.monotonicNs() + std.time.ns_per_s) catch unreachable;
    var failure: w.Failure = .{};
    var late: LateWriter = .{ .fd = sv[1], .delay_ns = 30 * std.time.ns_per_ms };
    const th = try std.Thread.spawn(.{}, LateWriter.run, .{&late});
    var buf: [4]u8 = undefined;
    try p.device().readAll(&buf, &failure, w.monotonicNs() + 2 * std.time.ns_per_s);
    th.join();
    try t.expectEqualStrings("late", &buf);
    try failure.status();
    // With no writer the same early returns still end at the exchange deadline, as Timeout.
    const start = w.monotonicNs();
    try t.expectError(error.Timeout, p.device().readAll(&buf, &failure, start + 100 * std.time.ns_per_ms));
    const took = w.monotonicNs() - start;
    try t.expect(took >= 100 * std.time.ns_per_ms and took < 600 * std.time.ns_per_ms);
    try t.expectError(error.Timeout, failure.status());
}

test "tbstream: the cached per-thread deadline timer still interrupts a blocked read after many operations" {
    if (@import("builtin").os.tag != .linux) return error.SkipZigTest;
    var sv: [2]c.fd_t = undefined;
    if (c.socketpair(c.AF.UNIX, c.SOCK.STREAM, 0, &sv) != 0) return error.SocketFailed;
    defer _ = c.close(sv[1]);
    var p: Posix = .{ .fd = sv[0] };
    defer p.device().vtable.close(&p, w.monotonicNs() + std.time.ns_per_s) catch unreachable;
    var failure: w.Failure = .{};
    var buf: [1]u8 = undefined;
    for (0..1000) |_| {
        try t.expectEqual(@as(isize, 1), c.write(sv[1], "x", 1));
        try p.device().readAll(&buf, &failure, w.monotonicNs() + std.time.ns_per_s);
    }
    const start = w.monotonicNs();
    try t.expectError(error.Timeout, p.device().readAll(&buf, &failure, start + 50 * std.time.ns_per_ms));
    try t.expect(w.monotonicNs() - start < 500 * std.time.ns_per_ms);
}

const Ops = struct {
    inner: w.Device,
    ops: usize = 0,
    const vtable: w.Device.VTable = .{ .read = read, .write = write, .close = close, .write2 = write2 };
    fn device(o: *Ops) w.Device {
        return .{ .ptr = o, .vtable = &vtable };
    }
    fn read(ptr: *anyopaque, b: []u8, f: *w.Failure, until: u64) w.IoError!usize {
        const o: *Ops = @ptrCast(@alignCast(ptr));
        o.ops += 1;
        return o.inner.vtable.read(o.inner.ptr, b, f, until);
    }
    fn write(ptr: *anyopaque, b: []const u8, f: *w.Failure, until: u64) w.IoError!usize {
        const o: *Ops = @ptrCast(@alignCast(ptr));
        o.ops += 1;
        return o.inner.vtable.write(o.inner.ptr, b, f, until);
    }
    fn write2(ptr: *anyopaque, h: []const u8, b: []const u8, f: *w.Failure, until: u64) w.IoError!usize {
        const o: *Ops = @ptrCast(@alignCast(ptr));
        o.ops += 1;
        return o.inner.vtable.write2.?(o.inner.ptr, h, b, f, until);
    }
    fn close(ptr: *anyopaque, until: u64) w.Error!void {
        const o: *Ops = @ptrCast(@alignCast(ptr));
        return o.inner.vtable.close(o.inner.ptr, until);
    }
};

test "tbstream: a gather within one chunk is one write and one read per rank, header included" {
    if (@import("builtin").os.tag != .linux) return error.SkipZigTest;
    var sv: [2]c.fd_t = undefined;
    if (c.socketpair(c.AF.UNIX, c.SOCK.STREAM, 0, &sv) != 0) return error.SocketFailed;
    var p = [_]Posix{ .{ .fd = sv[0] }, .{ .fd = sv[1] } };
    var o = [_]Ops{ .{ .inner = p[0].device() }, .{ .inner = p[1].device() } };
    var d0 = [_]w.Device{o[0].device()};
    var d1 = [_]w.Device{o[1].device()};
    var a = try w.Wire.init(&d0, settings(1, 4096), 0, @splat(1));
    var b = try w.Wire.init(&d1, settings(1, 4096), 1, @splat(1));
    defer a.close() catch unreachable;
    defer b.close() catch unreachable;
    var rx0: [1000]u8 = undefined;
    var rx1: [1000]u8 = undefined;
    const tx0: [1000]u8 = @splat(0xa5);
    const tx1: [1000]u8 = @splat(0x5a);
    for (0..16) |_| {
        var x: Exchange = .{ .wire = &a, .tx = &tx0, .rx = &rx0 };
        var y: Exchange = .{ .wire = &b, .tx = &tx1, .rx = &rx1 };
        const th = try std.Thread.spawn(.{}, Exchange.run, .{&y});
        x.run();
        th.join();
        try t.expectEqual(null, x.err);
        try t.expectEqual(null, y.err);
        try t.expectEqualSlices(u8, &tx1, &rx0);
        try t.expectEqualSlices(u8, &tx0, &rx1);
    }
    // Header and payload share one gather write; reads may split on a socket, so bound rather than fix them.
    try t.expect(o[0].ops <= 16 * 4 and o[1].ops <= 16 * 4);
    try t.expect(o[0].ops >= 16 * 2 and o[1].ops >= 16 * 2);
}
