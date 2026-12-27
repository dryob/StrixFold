const std = @import("std");
const sampling = @import("sampling.zig");

pub const HeadPair = extern struct { v: f32, id: u32 };
pub const cand_slots = sampling.max_candidates;
pub const cand_stride = 8 + cand_slots * @sizeOf(HeadPair) + 8;

/// A candidate row's flag: nonzero when rank 0's half held a NaN among topCandidates' first `want` values.
pub fn candFlag(recv: []const u8, rank: usize, rows: usize, r: usize) u64 {
    const off = (rank * rows + r) * cand_stride;
    return std.mem.readInt(u64, recv[off..][0..8], .little);
}

/// A candidate row's j-th (value, local id) pair.
pub fn candPair(recv: []const u8, rank: usize, rows: usize, r: usize, j: usize) HeadPair {
    const off = (rank * rows + r) * cand_stride + 8 + j * @sizeOf(HeadPair);
    const bits = std.mem.readInt(u32, recv[off..][0..4], .little);
    const id = std.mem.readInt(u32, recv[off + 4 ..][0..4], .little);
    return .{ .v = @bitCast(bits), .id = id };
}

/// The host's merge of the ranks' per-half candidate lists: the `want` largest by sampling.before, as topCandidates'.
pub fn mergeCandidates(recv: []const u8, rows: usize, r: usize, world: usize, half: usize, want: usize, values: []f32, ids: []i64) usize {
    std.debug.assert(values.len >= want and ids.len >= want and want <= cand_slots);
    var n: usize = 0;
    for (0..world) |rank| {
        for (0..want) |j| {
            const p = candPair(recv, rank, rows, r, j);
            if (p.id == std.math.maxInt(u32)) continue; // an unused pair
            const gid: i64 = @intCast(rank * half + p.id);
            if (n == want and !sampling.before(p.v, gid, values[want - 1], ids[want - 1])) continue;
            var pos: usize = if (n < want) n else want - 1;
            while (pos > 0 and sampling.before(p.v, gid, values[pos - 1], ids[pos - 1])) : (pos -= 1) {
                values[pos] = values[pos - 1];
                ids[pos] = ids[pos - 1];
            }
            values[pos] = p.v;
            ids[pos] = gid;
            if (n < want) n += 1;
        }
    }
    return n;
}

pub fn width(top_k: usize) ?u8 {
    if (top_k == 0 or top_k > sampling.max_candidates - sampling.margin) return null;
    return @intCast(top_k + sampling.margin);
}

// One prefix extension only on the sampled frame. The two ranks negotiate v1 first.
pub fn wireWidth(want: u8) bool {
    return want > sampling.margin and want <= cand_slots;
}

pub fn draw(recv: []const u8, rows: usize, r: usize, world: usize, half: usize, want: u8, position: u64, s: ?sampling.Sampling) !u32 {
    var values: [cand_slots]f32 = undefined;
    var ids: [cand_slots]i64 = undefined;
    const n = mergeCandidates(recv, rows, r, world, half, want, &values, &ids);
    if (n == 0) return error.EmptyCandidates;
    const sm = s orelse return @intCast(ids[0]);
    if (sm.temperature <= 0) return @intCast(ids[0]);
    const k = @max(1, @min(sm.top_k, n));
    return @intCast(sampling.chooseAmong(values[0..k], ids[0..k], position, sm));
}

pub const plan_tag = " sampled_head=1";

pub fn planTag(enabled: bool) []const u8 {
    return if (enabled) plan_tag else "";
}

// Encode one tf_ds_aux_head_topk result. The kernel can emit pairs in any
// order, so send the local winners worst first, with unused slots at the end.
fn testHalf(logits: []const f32, want: u8) [cand_stride]u8 {
    var values: [cand_slots]f32 = undefined;
    var ids: [cand_slots]i64 = undefined;
    const n = sampling.topCandidates(logits, want, &values, &ids);
    var buf: [cand_stride]u8 = @splat(0);
    for (0..cand_slots) |j| {
        const v: f32 = if (j < n) values[n - 1 - j] else -std.math.inf(f32);
        const id: u32 = if (j < n) @intCast(ids[n - 1 - j]) else std.math.maxInt(u32);
        const pair = buf[8 + j * 8 ..][0..8];
        std.mem.writeInt(u32, pair[0..4], @bitCast(v), .little);
        std.mem.writeInt(u32, pair[4..8], id, .little);
    }
    return buf;
}

test "merge breaks ties by global id at the maximum and the last retained slot" {
    const row = [_]f32{
        -2, 4, 4, 5, -3, 1, 3, 0, 2, 4,  2, 3,
        5,  1, 5, 4, -4, 2, 3, 3, 0, -2, 2, 1,
    };
    const half = row.len / 2;
    const want = width(2).?;
    const ranks = [_][cand_stride]u8{ testHalf(row[0..half], want), testHalf(row[half..], want) };
    const recv = std.mem.asBytes(&ranks);
    var values: [cand_slots]f32 = undefined;
    var ids: [cand_slots]i64 = undefined;
    const n = mergeCandidates(recv, 1, 0, 2, half, want, &values, &ids);
    try std.testing.expectEqualSlices(i64, &.{ 3, 12, 14, 1, 2, 9, 15, 6, 11, 18 }, ids[0..n]);
    try std.testing.expectEqualSlices(f32, &.{ 5, 5, 5, 4, 4, 4, 4, 3, 3, 3 }, values[0..n]);

    const greedy = sampling.Sampling{ .seed = 77, .top_k = 2, .temperature = 0 };
    const first: u32 = @intCast(try sampling.sampleRow(&row, 42, greedy));
    try std.testing.expectEqual(first, try draw(recv, 1, 0, 2, half, want, 42, greedy));
    try std.testing.expectEqual(first, try draw(recv, 1, 0, 2, half, want, 42, null));
}

test "unused slots are skipped, even beside real negative infinity logits" {
    const ninf = -std.math.inf(f32);
    const row = [_]f32{ -0.0, -1, ninf, 0, 1, ninf };
    const half = row.len / 2;
    const sm = sampling.Sampling{ .seed = 101, .top_k = 20 };
    const want = width(sm.top_k).?;
    const ranks = [_][cand_stride]u8{ testHalf(row[0..half], want), testHalf(row[half..], want) };
    const recv = std.mem.asBytes(&ranks);
    var values: [cand_slots]f32 = undefined;
    var ids: [cand_slots]i64 = undefined;
    const n = mergeCandidates(recv, 1, 0, 2, half, want, &values, &ids);
    try std.testing.expectEqualSlices(i64, &.{ 4, 0, 3, 1, 2, 5 }, ids[0..n]);
    const token: u32 = @intCast(try sampling.sampleRow(&row, 2229, sm));
    try std.testing.expectEqual(token, try draw(recv, 1, 0, 2, half, want, 2229, sm));

    const empty: [2][cand_stride]u8 = @splat(testHalf(&.{}, want));
    try std.testing.expectError(error.EmptyCandidates, draw(std.mem.asBytes(&empty), 1, 0, 2, half, want, 2229, sm));
}

test "candidate flags are per rank and row, separate from the pairs" {
    // The model checks these flags before draw and falls back to full logits.
    var ranks: [2][3][cand_stride]u8 = @splat(@splat(testHalf(&.{7}, width(1).?)));
    std.mem.writeInt(u64, ranks[0][1][0..8], 1, .little);
    // A synthetic high bit also checks the full width and the second rank's offset.
    std.mem.writeInt(u64, ranks[1][0][0..8], 1 << 63, .little);
    const recv = std.mem.asBytes(&ranks);
    const flags = [2][3]u64{ .{ 0, 1, 0 }, .{ 1 << 63, 0, 0 } };
    for (flags, 0..) |rank_flags, rank| for (rank_flags, 0..) |flag, r| {
        try std.testing.expectEqual(flag, candFlag(recv, rank, 3, r));
    };
    try std.testing.expectEqual(HeadPair{ .v = 7, .id = 0 }, candPair(recv, 0, 3, 1, 0));
}

test "one gathered width serves different eligible top-k rows exactly as sampleRow" {
    const max_k = cand_slots - sampling.margin;
    const settings = [_]sampling.Sampling{
        .{ .seed = 1, .top_k = 1 },
        .{ .seed = 77, .top_k = 5, .top_p = 1 },
        .{ .seed = 101, .top_k = 20, .temperature = 0.7, .top_p = 0.8 },
        .{ .seed = 0x1234_5678_9abc_def0, .top_k = max_k, .temperature = 1.5, .min_p = 0.5 },
    };
    const rows = settings.len;
    const half = 80;
    var want: u8 = 0;
    for (settings) |sm| want = @max(want, width(sm.top_k).?);
    try std.testing.expectEqual(cand_slots, want);
    try std.testing.expect(wireWidth(want));
    try std.testing.expect(width(0) == null and width(max_k + 1) == null);

    var logits: [rows][2 * half]f32 = undefined;
    var ranks: [2][rows][cand_stride]u8 = undefined;
    for (&logits, 0..) |*row, r| {
        // Repeated scores on both ranks, with more candidates per half than fit.
        for (row, 0..) |*v, id| v.* = @as(f32, @floatFromInt((37 * id + 11 * r) % 41)) / 8;
        if (r == 0) row[half + 7] = 6;
        ranks[0][r] = testHalf(row[0..half], want);
        ranks[1][r] = testHalf(row[half..], want);
    }
    const recv = std.mem.asBytes(&ranks);
    for (&logits, settings, 0..) |*row, sm, r| {
        var full_values: [cand_slots]f32 = undefined;
        var full_ids: [cand_slots]i64 = undefined;
        var values: [cand_slots]f32 = undefined;
        var ids: [cand_slots]i64 = undefined;
        const full_n = sampling.topCandidates(row, want, &full_values, &full_ids);
        const n = mergeCandidates(recv, rows, r, 2, half, want, &values, &ids);
        try std.testing.expectEqualSlices(i64, full_ids[0..full_n], ids[0..n]);
        try std.testing.expectEqualSlices(f32, full_values[0..full_n], values[0..n]);

        for ([_]u64{ 0, 1, 17, 2229, 0x1_0000_0001 }) |position| {
            const expected: u32 = @intCast(try sampling.sampleRow(row, position, sm));
            const token = try draw(recv, rows, r, 2, half, want, position, sm);
            try std.testing.expectEqual(expected, token);
            try std.testing.expectEqual(token, try draw(recv, rows, r, 2, half, want, position, sm));
        }
    }
}
