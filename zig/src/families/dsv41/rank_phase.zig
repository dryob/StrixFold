//! Bounded, rank-local TP2 decode timing. No GPU clock origin leaves the process.
const std = @import("std");
const gpu = @import("gpu");
const Ops = @import("ops.zig").Ops;

pub const Context = struct {
    seq: u64, // the original verify frame's step, also on the redo
    step: u64, // this attempt's actual wire step
    attempt: enum { verify, redo },

    pub fn initial(step: u64) Context {
        return .{ .seq = step, .step = step, .attempt = .verify };
    }

    pub fn redo(seq: u64, step: u64) Context {
        return .{ .seq = seq, .step = step, .attempt = .redo };
    }
};

pub const Trace = struct {
    run: []const u8,
    layer: usize,
    rows: usize,
    limit: u16,
    remaining: u16,

    pub const tag_size = " rank_phase=v1/".len + 32 + "/65535/65535/256".len;

    /// Compare the diagnostic settings on the link only. The disk cache keeps its existing identity.
    pub fn planTag(trace: ?Trace, buf: *[tag_size]u8) ![]const u8 {
        const t = trace orelse return "";
        return std.fmt.bufPrint(buf, " rank_phase=v1/{s}/{d}/{d}/{d}", .{ t.run, t.layer, t.rows, t.limit });
    }

    pub fn parse(setting: ?[]const u8, run: ?[]const u8, max_rows: usize) !?Trace {
        const value = setting orelse return null;
        if (value.len == 0 or std.mem.eql(u8, value, "0")) return null;
        const label = run orelse return error.BadRankPhaseSetting;
        if (label.len == 0 or label.len > 32) return error.BadRankPhaseSetting;
        for (label) |c| if (!std.ascii.isAlphanumeric(c) and c != '-' and c != '_') return error.BadRankPhaseSetting;
        var fields = std.mem.splitScalar(u8, value, ':');
        const layer = try number(fields.next());
        const rows = try number(fields.next());
        const limit = try number(fields.next());
        if (fields.next() != null or rows == 0 or rows > max_rows or limit == 0 or limit > 256)
            return error.BadRankPhaseSetting;
        return .{ .run = label, .layer = layer, .rows = rows, .limit = limit, .remaining = limit };
    }

    fn number(text: ?[]const u8) !u16 {
        const value = text orelse return error.BadRankPhaseSetting;
        if (value.len == 0 or value.len > 5) return error.BadRankPhaseSetting;
        for (value) |c| if (!std.ascii.isDigit(c)) return error.BadRankPhaseSetting;
        return std.fmt.parseInt(u16, value, 10) catch error.BadRankPhaseSetting;
    }

    // Charge an eligible verify attempt, even if it later fails; neither rank refills its budget.
    pub fn claim(t: *Trace, key: Context, rows: usize) ?Context {
        if (t.remaining == 0 or rows != t.rows) return null;
        t.remaining -= 1;
        return key;
    }
};

pub const Tag = enum(u32) { gate_up_begin, gate_up_end, down_end, gather_begin, gather_end };
const tag_count = @typeInfo(Tag).@"enum".field_names.len;
pub const Words = [1 + 2 * tag_count]u64;

pub const Markers = struct {
    ops: *const Ops,
    buf: u64,

    pub fn mark(maybe: ?Markers, stream: gpu.Stream, tag: Tag) !void {
        const m = maybe orelse return;
        try m.ops.gpuClock(stream, m.buf, @backingInt(tag), tag == .gate_up_begin, tag_count);
    }
};

pub const Intervals = struct {
    gate_up_ns: u64,
    down_reduce_ns: u64,
    gather_stream_ns: u64,

    pub fn read(words: *const Words) !Intervals {
        if (words[0] != tag_count) return error.IncompleteRankPhase;
        var ticks: [tag_count]u64 = undefined;
        for (&ticks, 0..) |*tick, i| {
            if (words[2 + 2 * i] != i) return error.BadRankPhaseMark;
            tick.* = words[1 + 2 * i];
            if (i != 0 and tick.* < ticks[i - 1]) return error.BadRankPhaseClock;
        }
        // The gap after down excludes the rank-0 helper's wait/add and prefetch issuance from both intervals.
        return .{ .gate_up_ns = ticks[1] - ticks[0], .down_reduce_ns = ticks[2] - ticks[1], .gather_stream_ns = ticks[4] - ticks[3] };
    }
};

pub const Sample = struct {
    pub const Path = enum { eager, capture, replay };

    key: Context,
    wall_ns: i96,
    mono_ns: u64,
    cpu_enqueue_ns: u64 = 0,
    path: Path = .eager,
    tier_s: bool,

    pub fn log(s: Sample, trace: Trace, epoch: [16]u8, rank: u32, durations: Intervals) void {
        std.log.info("dsv41_rank_phase_v1 run={s} invocation={s} rank={d} seq={d} step={d} attempt={s} " ++
            "layer={d} rows={d} path={s} tier_s={} host_realtime_ns={d} host_monotonic_ns={d} cpu_forward_enqueue_ns={d} " ++
            "gpu_gate_up_ns={d} gpu_down_reduce_ns={d} gpu_gather_stream_ns={d}", .{
            trace.run,        std.fmt.bytesToHex(epoch, .lower), rank,                     s.key.seq,                  s.key.step, @tagName(s.key.attempt),
            trace.layer,      trace.rows,                        @tagName(s.path),         s.tier_s,                   s.wall_ns,  s.mono_ns,
            s.cpu_enqueue_ns, durations.gate_up_ns,              durations.down_reduce_ns, durations.gather_stream_ns,
        });
    }

    pub fn unavailable(s: Sample, trace: Trace, epoch: [16]u8, rank: u32, err: anyerror) void {
        std.log.warn("dsv41_rank_phase_v1 run={s} invocation={s} rank={d} seq={d} step={d} attempt={s} " ++
            "layer={d} rows={d} unavailable={t}", .{
            trace.run,   std.fmt.bytesToHex(epoch, .lower), rank, s.key.seq, s.key.step, @tagName(s.key.attempt),
            trace.layer, trace.rows,                        err,
        });
    }
};

test "rank phase uses only local intervals, leaving the helper gap out of compute and gather" {
    var words: Words = .{ 5, 1000, 0, 1040, 1, 1065, 2, 1800, 3, 2000, 4 };
    const want: Intervals = .{ .gate_up_ns = 40, .down_reduce_ns = 25, .gather_stream_ns = 200 };
    try std.testing.expectEqual(want, try Intervals.read(&words));
    for (0..tag_count) |i| words[1 + 2 * i] += 45678;
    try std.testing.expectEqual(want, try Intervals.read(&words));
    words[0] -= 1;
    try std.testing.expectError(error.IncompleteRankPhase, Intervals.read(&words));
    words[0] += 1;
    words[2 + 2 * 3] = 2;
    try std.testing.expectError(error.BadRankPhaseMark, Intervals.read(&words));
    words[2 + 2 * 3] = 3;
    words[1 + 2 * 3] = 99;
    try std.testing.expectError(error.BadRankPhaseClock, Intervals.read(&words));
}

test "rank phase is off by default and only charges compatible shape-bound attempts" {
    try std.testing.expectEqual(null, try Trace.parse(null, "fixture", 48));
    try std.testing.expectEqual(null, try Trace.parse("", null, 48));
    try std.testing.expectEqual(null, try Trace.parse("0", null, 48));
    try std.testing.expectError(error.BadRankPhaseSetting, Trace.parse("20:6:2", null, 48));
    for ([_][]const u8{ "20:6:257", "20:49:2", "20::2", "20:6:0", "20:6:2:1", "20:+6:2" }) |bad|
        try std.testing.expectError(error.BadRankPhaseSetting, Trace.parse(bad, "fixture", 48));
    try std.testing.expectError(error.BadRankPhaseSetting, Trace.parse("20:6:2", "bad label", 48));
    var t = (try Trace.parse("20:6:2", "fixture-1", 48)).?;
    const initial = Context.initial(17);
    const retry = Context.redo(17, 18);
    try std.testing.expectEqual(null, t.claim(initial, 5));
    try std.testing.expectEqual(initial, t.claim(initial, 6).?);
    try std.testing.expectEqual(retry, t.claim(retry, 6).?);
    try std.testing.expectEqual(null, t.claim(retry, 6));
}

test "rank phase handshake omits disabled settings and carries the full bounded trace identity" {
    var buf: [Trace.tag_size]u8 = undefined;
    try std.testing.expectEqualStrings("", try Trace.planTag(null, &buf));
    const trace = try Trace.parse("20:6:256", "fixture-1", 48);
    try std.testing.expectEqualStrings(" rank_phase=v1/fixture-1/20/6/256", try Trace.planTag(trace, &buf));
    const max = try Trace.parse("65535:65535:256", "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa", 65535);
    try std.testing.expectEqual(buf.len, (try Trace.planTag(max, &buf)).len);
}
