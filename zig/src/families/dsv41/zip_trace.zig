//! Local FIFO times. A mark after gatherEnd includes the stream dependency,
//! not a timestamp on the NIC. No timing query on the critical path.
const std = @import("std");
const gpu = @import("gpu");

pub const Mark = enum { begin, a17, b17, a18, m18, a19, m19, kv20 };
const count = @as(usize, @backingInt(Mark.kv20)) + 1;
const Row = struct {
    events: [count]gpu.Event = undefined,
    start: usize = 0,
    slot: usize = 0,
    used: usize = 0,
    rank: u32 = 0,
    pub fn stamp(r: *Row, stream: gpu.Stream, mark: Mark) !void {
        const i: usize = @backingInt(mark);
        try r.events[i].record(stream);
        r.used = i + 1;
    }
};

pub const Trace = struct {
    rows: []Row = &.{},
    used: usize = 0,
    pub fn init(a: std.mem.Allocator, d: *const gpu.Driver, cap: usize) !Trace {
        const rows = try a.alloc(Row, cap / 4096 + 1);
        var made: usize = 0;
        errdefer for (0..made) |i| rows[i / count].events[i % count].deinit();
        for (rows) |*r| {
            r.* = .{};
            for (&r.events) |*ev| {
                ev.* = try gpu.Event.init(d, true);
                made += 1;
            }
        }
        return .{ .rows = rows };
    }
    pub fn take(t: *Trace, rank: u32, slot: usize, start: usize, n: usize, half: usize, replay: usize) ?*Row {
        if (t.used == t.rows.len or n != 4096 or half != 2048 or start + n > replay) return null;
        const r = &t.rows[t.used];
        t.used += 1;
        r.used = 0;
        r.start = start;
        r.slot = slot;
        r.rank = rank;
        return r;
    }
    pub fn flush(t: *Trace) void {
        if (gpu.backend != .hip) return;
        for (t.rows[0..t.used], 0..) |r, i| {
            if (r.used != count) continue;
            var times: [count]f32 = @splat(0);
            for (1..count) |k| times[k] = gpu.Event.elapsedMs(r.events[0], r.events[k]) catch -1;
            var next: f32 = -1;
            if (i + 1 < t.used) {
                const b = t.rows[i + 1];
                if (b.used != 0 and b.start == r.start + 4096 and b.slot == r.slot)
                    next = gpu.Event.elapsedMs(r.events[0], b.events[0]) catch -1;
            }
            std.debug.print("zip_tail rank={d} slot={d} start={d} a17={d:.4} b17={d:.4} a18={d:.4} m18={d:.4} a19={d:.4} m19={d:.4} kv20={d:.4} next={d:.4}\n", .{ r.rank, r.slot, r.start, times[1], times[2], times[3], times[4], times[5], times[6], times[7], next });
        }
        t.used = 0;
    }
    pub fn deinit(t: *Trace) void {
        for (t.rows) |*r| for (&r.events) |*ev| ev.deinit();
        t.* = .{};
    }
};

test "zip tail traces only full encoder steps, never replay" {
    var rows: [2]Row = .{ .{}, .{} };
    var tr = Trace{ .rows = &rows };
    try std.testing.expect(tr.take(0, 1, 0, 1818, 896, 1690) == null);
    try std.testing.expect(tr.take(0, 1, 0, 4096, 2048, 3968) == null);
    for (0..2) |i| _ = tr.take(0, 1, i * 4096, 4096, 2048, 8192);
    try std.testing.expectEqual([3]usize{ 2, 0, 4096 }, [3]usize{ tr.used, rows[0].start, rows[1].start });
}
