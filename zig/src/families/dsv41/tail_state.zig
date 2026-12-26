//! P14 cold-only producer and ordered cache installer. No device pointer crosses IPC.
const std = @import("std");
const gpu = @import("gpu");
const prompt = @import("prompt.zig");
pub const half = 2048;
pub const batch = half * 2;
pub const ring_bytes = 144 * 512 * 2;
pub const input_bytes = batch * (40960 + 16 + 2048 + 144);
/// TF_DS_TAIL_FROM (every rank alike): the helper runs [from, 20) + L20's KV; L15..19 read L14, one ring per layer.
pub const default_from: usize = 18;
pub const min_from: usize = 15;
pub fn outputBytes(from: usize) usize {
    return batch * 356 + 2 * (20 - from) * ring_bytes;
}
pub const timeout_ms = 30000;

/// TF_DS_TAIL_FROM's value: unset is the default 18; 15..18 or the setting is refused.
pub fn parseFrom(v: ?[]const u8) !usize {
    const s = v orelse return default_from;
    if (s.len == 0) return default_from;
    const from = std.fmt.parseInt(usize, s, 10) catch return error.BadSetting;
    if (from < min_from or from > default_from) return error.BadSetting;
    return from;
}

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
    /// The first layer the helper runs; TP2 stops before it on a P14 batch.
    from: usize = default_from,
    /// TF_DS_TAIL_RESULT_DUMP=DIR (rank 0, a measurement): each installed reply as DIR/<start>.res (.out layout).
    result_dump: ?[]const u8 = null,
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
        try checkLayers(&m.cfg, t.from);
        t.snapshots = try m.arena.take(5 * t.stride);
        t.result = try a.alloc(u8, outputBytes(t.from));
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
    /// Rank 1: the reply rank 0 forwarded is this cut's size (TF_DS_TAIL_FROM: one ring per helper layer).
    pub fn acceptReply(t: *const State, len: usize) !void {
        if (len != outputBytes(t.from) or len != t.result.len) return error.OutOfStep;
    }
    pub fn install(t: *State, m: anytype, start: usize) !void {
        if (m.fill_slot != t.slot or !t.cursor.active or start != t.cursor.committed or start >= t.cursor.produced or start + batch > m.view.cap) return error.OutOfStep;
        try t.place(m.view, m.ring_view, start, Device{ .m = m });
        try m.stream.synchronize();
        try m.coll.check();
        t.dumpResult(m.io, start);
    }
    // Only rank 0 dumps. A failed measurement must not split the ranks after install.
    fn dumpResult(t: *const State, io: std.Io, start: usize) void {
        const dir = t.result_dump orelse return;
        t.writeResult(io, dir, start) catch |err| {
            std.log.warn("tail result dump at {d}: {s}", .{ start, @errorName(err) });
        };
    }
    fn writeResult(t: *const State, io: std.Io, dir: []const u8, start: usize) !void {
        var name: [512]u8 = undefined;
        const path = try std.fmt.bufPrint(&name, "{s}/{d}.res", .{ dir, start });
        try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = path, .data = t.result });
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
        const reply_half = outputBytes(t.from) / 2;
        if (t.result.len != 2 * reply_half) return error.OutOfStep;
        for (0..2) |i| {
            const at = start + i * half;
            var src: []const u8 = t.result[i * reply_half ..][0..reply_half];
            const dst = [_]u64{ view.comp_codes[20], view.comp_scales[20], view.idx_codes[20], view.idx_scales[20] };
            for (dst, [_]usize{ 256, 32, 64, 4 }) |p, width| {
                try io.upload(p + at * width, src[0 .. half * width]);
                src = src[half * width ..];
            }
            for (t.from..20) |li| {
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

/// [from, 20): plain ratio-2 readers of L14's KV and selection (no KV, index or candidate source, no Engram).
fn checkLayers(cfg: anytype, from: usize) !void {
    if (from < min_from or from > default_from) return error.BadSetting;
    for (from..20) |li| {
        if (cfg.ratios[li] != 2 or cfg.kv_sources.has(li) or cfg.index_sources.has(li) or cfg.engram_layers.has(li) or
            cfg.candidate_source == li) return error.BadSetting;
    }
}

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
fn placeCase(from: usize) !void {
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
    const wire = try a.alloc(u8, outputBytes(from));
    defer a.free(wire);
    var t = State{ .stride = stride, .snapshots = 0, .result = wire, .from = from };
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
    // Each plane of each half its own byte: the four L20 planes (j 0..3), then one ring per helper layer (j 4..).
    const n_planes = 4 + (20 - from);
    for (0..2) |i| {
        var at = i * (outputBytes(from) / 2);
        for (0..n_planes) |j| {
            const n = if (j < 4) widths[j] * half else ring_bytes;
            @memset(wire[at..][0..n], @intCast(1 + i * n_planes + j));
            at += n;
        }
        try std.testing.expectEqual((i + 1) * (outputBytes(from) / 2), at);
    }
    try t.place(view, &rings, batch, Fake{ .data = data });
    for (planes, widths, 0..) |p, width, j| {
        const off = p.* + batch * width;
        try std.testing.expect(data[off - 1] == 0xab and data[off + batch * width] == 0xab);
        for (0..2) |i| try std.testing.expect(std.mem.allEqual(u8, data[off + i * half * width ..][0 .. half * width], @intCast(1 + i * n_planes + j)));
    }
    for (from..20) |li| {
        const j = 4 + li - from;
        // live ring and the B image hold half B's ring, the A image half A's
        try std.testing.expect(std.mem.allEqual(u8, data[rings[li]..][0..ring_bytes], @intCast(1 + n_planes + j)));
        try std.testing.expect(std.mem.allEqual(u8, data[t.image(batch, 0) + li * ring_bytes ..][0..ring_bytes], @intCast(1 + j)));
        try std.testing.expect(std.mem.allEqual(u8, data[t.image(batch, 1) + li * ring_bytes ..][0..ring_bytes], @intCast(1 + n_planes + j)));
    }
    // TP2's own layers stay untouched
    try std.testing.expect(data[rings[from - 1]] == 0xab and data[t.image(batch, 0) + (from - 1) * ring_bytes] == 0xab);
    try std.testing.expect(data[t.image(0, 0) + from * ring_bytes] == 0xab);
    // a result buffer sized for another first layer is refused, nothing written
    var short = t;
    short.from = if (from == default_from) min_from else default_from;
    @memset(data, 0xcd);
    try std.testing.expectError(error.OutOfStep, short.place(view, &rings, batch, Fake{ .data = data }));
    try std.testing.expect(std.mem.allEqual(u8, data, 0xcd));
}
test "tail live production cache scatter respects nonzero extents, both cuts and slot isolation" {
    try placeCase(default_from);
}
test "tail live from L15 installs the rings of L15..L19 and leaves L14 alone" {
    try placeCase(min_from);
    try placeCase(16);
}
test "tail live a missing result dump directory leaves the installed reply intact" {
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const dir = try std.fmt.bufPrint(&buf, "{s}/{s}/missing", .{ std.testing.TmpDir.parent_dir_path, &tmp.sub_path });
    var reply = [_]u8{ 1, 2, 3 };
    const t = State{ .result_dump = dir, .result = &reply };
    try std.testing.expectError(error.FileNotFound, t.writeResult(std.testing.io, dir, batch));
    t.dumpResult(std.testing.io, batch);
    try std.testing.expectEqualSlices(u8, &.{ 1, 2, 3 }, t.result);
}
test "tail live rank 1 takes the forwarded reply of its own cut only" {
    const a = std.testing.allocator;
    for ([_]usize{ 15, 16, 17, 18 }) |from| {
        const buf = try a.alloc(u8, outputBytes(from));
        defer a.free(buf);
        const t = State{ .from = from, .result = buf };
        try t.acceptReply(outputBytes(from));
        // L15 window 12/26: rank 1 checked the L18 size and left the pair OutOfStep at the first install
        const other = if (from == default_from) min_from else default_from;
        try std.testing.expectError(error.OutOfStep, t.acceptReply(outputBytes(other)));
    }
}
test "tail live TF_DS_TAIL_FROM parses 15..18 only" {
    try std.testing.expectEqual(default_from, try parseFrom(null));
    try std.testing.expectEqual(default_from, try parseFrom(""));
    try std.testing.expectEqual(@as(usize, 15), try parseFrom("15"));
    try std.testing.expectEqual(@as(usize, 18), try parseFrom("18"));
    for ([_][]const u8{ "14", "19", "20", "-1", "x", " 15" }) |bad| try std.testing.expectError(error.BadSetting, parseFrom(bad));
    try std.testing.expectEqual(@as(usize, 2_048_000), outputBytes(default_from));
    try std.testing.expectEqual(@as(usize, 4096 * 356 + 10 * ring_bytes), outputBytes(15));
}
test "tail live helper layers are plain ratio-2 readers of L14 on the DS41 layout" {
    const Ids = @import("config.zig").Ids;
    const ids = struct {
        fn of(xs: []const u16) Ids {
            var out: Ids = .{};
            for (xs, 0..) |x, i| out.items[i] = x;
            out.len = xs.len;
            return out;
        }
    };
    // The 1214 config: ratios 0,0, then 2 up to L19, 1 from L20; KV sources 2/8/14/20; Engram 1/14.
    var cfg = struct { ratios: [43]u8, kv_sources: Ids, index_sources: Ids, engram_layers: Ids, candidate_source: usize }{
        .ratios = @splat(1),
        .kv_sources = ids.of(&.{ 2, 8, 14, 20 }),
        .index_sources = ids.of(&.{ 2, 8, 14, 20, 24, 28, 32, 36 }),
        .engram_layers = ids.of(&.{ 1, 14 }),
        .candidate_source = 20,
    };
    cfg.ratios[0] = 0;
    cfg.ratios[1] = 0;
    for (2..20) |i| cfg.ratios[i] = 2;
    for (15..19) |from| try checkLayers(&cfg, from);
    try std.testing.expectError(error.BadSetting, checkLayers(&cfg, 14));
    try std.testing.expectError(error.BadSetting, checkLayers(&cfg, 19));
    cfg.engram_layers = ids.of(&.{ 1, 16 });
    try std.testing.expectError(error.BadSetting, checkLayers(&cfg, 15));
    try checkLayers(&cfg, 17);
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
