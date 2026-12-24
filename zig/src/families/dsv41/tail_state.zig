//! P14 cold-only producer and ordered cache installer. No device pointer crosses IPC.
const std = @import("std");
const gpu = @import("gpu");
const prompt = @import("prompt.zig");
pub const half = 2048;
pub const batch = half * 2;
pub const ring_bytes = 144 * 512 * 2;
pub const input_bytes = batch * (40960 + 16 + 2048 + 144);
pub const output_bytes = batch * 356 + 4 * ring_bytes;
pub const timeout_ms = 30000;

pub fn eligible(start: usize, replay: usize, n: usize, cut: bool, images: bool) bool {
    return n == batch and start % batch == 0 and replay -| start >= batch and !cut and !images;
}

pub const Cursor = struct {
    produced: usize = 0,
    committed: usize = 0,
    active: bool = false,

    pub fn produce(c: *Cursor, start: usize) !void {
        if (!c.active or c.produced != start or c.produced - c.committed >= 2 * batch) return error.OutOfStep;
        c.produced += batch;
    }
    pub fn retire(c: *Cursor, start: usize) !void {
        if (!c.active or start != c.committed or c.committed == c.produced) return error.OutOfStep;
        c.committed += batch;
    }
};

pub const State = struct {
    enabled: bool = false,
    client: @import("tail_ipc.zig").Client = .{},
    /// Rank 0: positions the helper's P14 pack holds (TF_DS_TAIL_LIMIT). A batch past it goes to TP2 instead.
    limit: usize = std.math.maxInt(usize),
    running: bool = false,
    cursor: Cursor = .{},
    slot: usize = 0,
    request: u64 = 0,
    snapshots: u64 = 0,
    stride: usize = 0,
    input: [2][]u8 = .{ &.{}, &.{} },
    wide: []i64 = &.{},
    result: []u8 = &.{},

    pub fn reserve(t: *State, m: anytype, a: std.mem.Allocator) !void {
        t.stride = m.snapBytes();
        if (m.eng.ringBytes() != ring_bytes or m.cfg.layers != 40 or m.cfg.ratios[20] != 1 or m.cfg.ratios[14] != 2) return error.BadSetting;
        t.snapshots = try m.arena.take(5 * t.stride);
        t.result = try a.alloc(u8, output_bytes);
        if (m.rank == 0) {
            for (&t.input) |*slot| slot.* = try a.alloc(u8, input_bytes);
            t.wide = try a.alloc(i64, half * 512);
        }
    }
    fn image(t: *const State, start: usize, i: usize) u64 {
        return t.snapshots + (1 + 2 * ((start / batch) % 2) + i) * t.stride;
    }
    /// Rank 0: the connected helper can take the batch at `at`. A closed connection or a batch past the
    /// pack's positions leaves the rows to TP2, the path a co-tenant yield already takes mid-pass.
    pub fn fits(t: *const State, at: usize) bool {
        return t.client.fd >= 0 and at <= t.limit and t.limit - at >= batch;
    }
    pub fn begin(t: *State, m: anytype, request: u64) !void {
        return t.beginSlice(m, request, 0);
    }
    pub fn beginSlice(t: *State, m: anytype, request: u64, committed: usize) !void {
        if (!t.enabled or committed % batch != 0) return error.OutOfStep;
        t.cursor = .{ .active = true, .produced = committed, .committed = committed };
        t.slot = m.fill_slot;
        t.request = request;
        try m.snapCopy(t.slot, t.snapshots, true);
    }
    pub fn rewind(t: *State, m: anytype, start: usize) !void {
        if (!t.cursor.active or t.slot != m.fill_slot or start != t.cursor.committed) return error.OutOfStep;
        m.joinAhead();
        try m.snapCopy(t.slot, t.snapshots, false);
        t.cursor = .{};
    }
    pub fn saved(t: *const State, slot: usize, at: usize) ?u64 {
        if (!t.cursor.active or t.slot != slot or t.cursor.committed < batch) return null;
        const end = t.cursor.committed;
        if (at == end or at == end - half) return t.image(end - batch, @intFromBool(at == end));
        return null;
    }
    pub fn stage(t: *State, m: anytype, halves: [2]*prompt.Chunk, start: usize) !void {
        if (!t.running or m.fill_slot != t.slot or m.eng.cuts[0].at != start + half or m.eng.cuts[1].at != 0) return error.OutOfStep;
        try t.cursor.produce(start);
        try gpu.copyD2DAsync(m.ctx.d, m.stream.handle, t.image(start, 0), m.eng.cuts[0].buf, t.stride);
        try m.snapCopy(t.slot, t.image(start, 1), true);
        if (m.rank != 0) return;
        // Both gathers are closed and HC has posted each half. Consume the copied
        // bytes before reusing either ZIP buffer. The next prefix overlaps card work.
        try m.stream.synchronize();
        try m.coll.check();
        for (halves, 0..) |ch, i| {
            if (ch.start != start + i * half or ch.n != half) return error.BadChunk;
            var dst: []u8 = t.input[(start / batch) % 2][i * (input_bytes / 2) ..][0 .. input_bytes / 2];
            try gpu.copyD2H(m.ctx.d, dst[0 .. half * 40960], ch.h);
            dst = dst[half * 40960 ..];
            try gpu.copyD2H(m.ctx.d, dst[0 .. half * 16], ch.pre);
            dst = dst[half * 16 ..];
            try gpu.copyD2H(m.ctx.d, std.mem.sliceAsBytes(t.wide), ch.cidx);
            try narrow(t.wide, dst[0 .. half * 2048], ch.start);
            dst = dst[half * 2048 ..];
            try gpu.copyD2H(m.ctx.d, dst[0 .. half * 128], m.view.comp_codes[14] + ch.start * 128);
            try gpu.copyD2H(m.ctx.d, dst[half * 128 ..], m.view.comp_scales[14] + ch.start * 16);
        }
    }
    pub fn install(t: *State, m: anytype, start: usize) !void {
        if (m.fill_slot != t.slot or !t.cursor.active or start != t.cursor.committed or start >= t.cursor.produced or start + batch > m.view.cap) return error.OutOfStep;
        try t.place(m.view, m.ring_view, start, Device{ .m = m });
        try m.stream.synchronize();
        try m.coll.check();
    }

    const Device = struct {
        m: *@import("model.zig").Model,
        fn upload(io: Device, dst: u64, src: []const u8) !void {
            try prompt.upload(&io.m.eng, dst, src.ptr, src.len);
        }
        fn copy(io: Device, dst: u64, src: u64, len: usize) !void {
            try gpu.copyD2DAsync(io.m.ctx.d, io.m.stream.handle, dst, src, len);
        }
    };
    fn place(t: *State, view: anytype, rings: []const u64, start: usize, io: anytype) !void {
        for (0..2) |i| {
            const at = start + i * half;
            var src: []const u8 = t.result[i * (output_bytes / 2) ..][0 .. output_bytes / 2];
            const dst = [_]u64{ view.comp_codes[20], view.comp_scales[20], view.idx_codes[20], view.idx_scales[20] };
            for (dst, [_]usize{ 256, 32, 64, 4 }) |p, width| {
                try io.upload(p + at * width, src[0 .. half * width]);
                src = src[half * width ..];
            }
            for (18..20) |li| {
                const ring = t.image(start, i) + li * ring_bytes;
                try io.upload(ring, src[0..ring_bytes]);
                if (i == 1) try io.copy(rings[li], ring, ring_bytes);
                src = src[ring_bytes..];
            }
        }
    }
    pub fn commit(t: *State, m: anytype, start: usize) !void {
        try t.cursor.retire(start);
        // The saved B image, unlike current live L0–17, belongs to this commit.
        try gpu.copyD2DAsync(m.ctx.d, m.stream.handle, t.snapshots, t.image(start, 1), t.stride);
    }
};

fn narrow(src: []const i64, dst: []u8, start: usize) !void {
    if (src.len * 4 != dst.len) return error.BadChunk;
    for (src, 0..) |v, i| {
        if (v < -1 or v >= @as(i64, @intCast((start + i / 512 + 1) / 2))) return error.BadSelection;
        std.mem.writeInt(i32, dst[i * 4 ..][0..4], @intCast(v), .little);
    }
}

test "tail live does not publish the producer cursor or overwrite a pending image" {
    var t = State{ .snapshots = 100, .stride = 10, .cursor = .{ .active = true } };
    try t.cursor.produce(0);
    try t.cursor.produce(batch);
    try std.testing.expect(t.saved(0, half) == null);
    try std.testing.expectError(error.OutOfStep, t.cursor.produce(2 * batch));
    try std.testing.expectError(error.OutOfStep, t.cursor.retire(batch));
    try t.cursor.retire(0);
    try std.testing.expect(t.saved(0, half).? == 110 and t.saved(0, batch).? == 120 and t.saved(1, batch) == null);
    try std.testing.expectError(error.OutOfStep, t.cursor.retire(0));
    try t.cursor.retire(batch);
    try std.testing.expect(t.saved(0, batch) == null and t.saved(0, 2 * batch).? == 140);
    try std.testing.expect(eligible(4096, 8192, 4096, false, false));
    try std.testing.expect(!eligible(4096, 8191, 4096, false, false) and !eligible(0, 8192, 4096, true, false) and !eligible(0, 8192, 4096, false, true));
}

test "tail live signed picks retain masks and reject future keys" {
    var out: [8]u8 = undefined;
    try narrow(&.{ -1, 1023 }, &out, 2048);
    try std.testing.expect(std.mem.readInt(i32, out[0..4], .little) == -1 and std.mem.readInt(i32, out[4..8], .little) == 1023);
    try std.testing.expectError(error.BadSelection, narrow(&.{ -1, 1024 }, &out, 2048));
}
test "tail live production cache scatter respects nonzero extents, both cuts and slot isolation" {
    const Fake = struct {
        data: []u8,
        fn upload(io: @This(), dst: u64, src: []const u8) !void {
            @memcpy(io.data[dst..][0..src.len], src);
        }
        fn copy(io: @This(), dst: u64, src: u64, len: usize) !void {
            @memcpy(io.data[dst..][0..len], io.data[src..][0..len]);
        }
    };
    const a = std.testing.allocator;
    const stride = 20 * ring_bytes;
    const data = try a.alloc(u8, 6 * stride + 4 * batch * 356);
    defer a.free(data);
    @memset(data, 0xab);
    const wire = try a.alloc(u8, output_bytes);
    defer a.free(wire);
    var t = State{ .stride = stride, .snapshots = 0, .result = wire };
    var rings: [20]u64 = undefined;
    for (&rings, 0..) |*p, i| p.* = 5 * stride + i * ring_bytes;
    var view: prompt.Caches = undefined;
    var base: usize = 6 * stride;
    const widths = [_]usize{ 256, 32, 64, 4 };
    const planes = [_]*u64{ &view.comp_codes[20], &view.comp_scales[20], &view.idx_codes[20], &view.idx_scales[20] };
    for (planes, widths) |p, width| {
        p.* = base + batch * width;
        base += 4 * batch * width;
    }
    for (0..2) |i| {
        var at = i * (output_bytes / 2);
        for ([_]usize{ 256 * half, 32 * half, 64 * half, 4 * half, ring_bytes, ring_bytes }, 0..) |n, j| {
            @memset(wire[at..][0..n], @intCast(1 + i * 6 + j));
            at += n;
        }
    }
    try t.place(view, &rings, batch, Fake{ .data = data });
    for (planes, widths, 0..) |p, width, j| {
        const off = p.* + batch * width;
        try std.testing.expect(data[off - 1] == 0xab and data[off + batch * width] == 0xab);
        for (0..2) |i| try std.testing.expect(std.mem.allEqual(u8, data[off + i * half * width ..][0 .. half * width], @intCast(1 + i * 6 + j)));
    }
    for (18..20) |li| {
        try std.testing.expect(data[rings[li]] == li - 7);
        try std.testing.expect(data[t.image(batch, 0) + li * ring_bytes] == li - 13);
        try std.testing.expect(data[t.image(batch, 1) + li * ring_bytes] == li - 7);
    }
    try std.testing.expect(data[rings[17]] == 0xab and data[t.image(0, 0) + 18 * ring_bytes] == 0xab);
}
test "tail live rewind starts at acknowledged B, never next speculative end" {
    const Fake = struct {
        fill_slot: usize = 2,
        saved_at: u64 = 0,
        restored: u64 = 0,
        joined: bool = false,
        fn joinAhead(m: *@This()) void {
            m.joined = true;
        }
        fn snapCopy(m: *@This(), slot: usize, buf: u64, save: bool) !void {
            try std.testing.expect(slot == m.fill_slot);
            if (save) m.saved_at = buf else {
                try std.testing.expect(m.joined);
                m.restored = buf;
            }
        }
    };
    var m: Fake = .{};
    var t = State{ .enabled = true, .snapshots = 65536 };
    try t.begin(&m, 19);
    try t.cursor.produce(0);
    try t.cursor.produce(batch);
    try t.cursor.retire(0);
    try std.testing.expectError(error.OutOfStep, t.rewind(&m, 2 * batch));
    try std.testing.expectError(error.OutOfStep, t.rewind(&m, 0));
    try t.rewind(&m, batch);
    try std.testing.expect(m.restored == 65536 and m.restored == m.saved_at and !t.cursor.active);
    try std.testing.expectError(error.OutOfStep, t.rewind(&m, batch));
}
