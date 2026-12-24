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
