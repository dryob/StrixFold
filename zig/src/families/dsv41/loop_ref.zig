//! Scalar f32 oracles for the loop adapter's host and GPU parity tests.
const std = @import("std");

const eps: f32 = 1e-6;
// Match loop.hip: ascending residue classes, then low + high at decreasing strides.
const row_partitions = 256;
const entry_partitions = 32;

fn sumTree(comptime partitions: usize, sums: *[partitions]f32) f32 {
    var stride = partitions / 2;
    while (stride != 0) : (stride /= 2) {
        for (0..stride) |i| sums[i] += sums[i + stride];
    }
    return sums[0];
}

fn rms(x: []const f32) f32 {
    var sums: [row_partitions]f32 = @splat(0);
    for (&sums, 0..) |*sum, part| {
        var i = part;
        while (i < x.len) : (i += row_partitions) sum.* += x[i] * x[i];
    }
    return @sqrt(sumTree(row_partitions, &sums) / @as(f32, @floatFromInt(x.len)) + eps);
}

fn allZero(x: []const f32) bool {
    for (x) |v| if (v != 0) return false;
    return true;
}

/// One [in] row through A[in, rank] and B[rank, out].
pub fn loraDelta(out: []f32, x: []const f32, a: []const f32, b: []const f32, scale: f32, mid: []f32) void {
    project(row_partitions, out, x, a, b, scale, mid);
}

fn project(comptime partitions: usize, out: []f32, x: []const f32, a: []const f32, b: []const f32, scale: f32, mid: []f32) void {
    const rank = mid.len;
    std.debug.assert(a.len == x.len * rank and b.len == rank * out.len);
    for (mid, 0..) |*m, k| {
        var sums: [partitions]f32 = @splat(0);
        for (&sums, 0..) |*sum, part| {
            var i = part;
            while (i < x.len) : (i += partitions) sum.* += x[i] * a[i * rank + k];
        }
        m.* = sumTree(partitions, &sums);
    }
    for (out, 0..) |*y, j| {
        var sum: f32 = 0;
        for (mid, 0..) |m, k| sum += m * b[k * out.len + j];
        y.* = sum * scale;
    }
}

/// Contiguous token-major f32 oracle for the ungrouped launch (one block per row).
pub fn loraDeltaRows(out: []f32, x: []const f32, a: []const f32, b: []const f32, scale: f32, mid: []f32) void {
    const k = a.len / mid.len;
    const n = b.len / mid.len;
    std.debug.assert(x.len % k == 0 and out.len == x.len / k * n);
    for (0..x.len / k) |row| loraDelta(out[row * n ..][0..n], x[row * k ..][0..k], a, b, scale, mid);
}

/// x/out are [tokens, groups, dim]; A/B each start with the group axis.
pub fn groupedWoALoraDelta(out: []f32, x: []const f32, a: []const f32, b: []const f32, groups: usize, scale: f32, mid: []f32) void {
    const rank = mid.len;
    const in_dim = a.len / (groups * rank);
    const out_dim = b.len / (groups * rank);
    const tokens = x.len / (groups * in_dim);
    for (0..tokens) |token| for (0..groups) |g| {
        const row = token * groups + g;
        loraDelta(
            out[row * out_dim ..][0..out_dim],
            x[row * in_dim ..][0..in_dim],
            a[g * in_dim * rank ..][0 .. in_dim * rank],
            b[g * rank * out_dim ..][0 .. rank * out_dim],
            scale,
            mid,
        );
    };
}

/// anchor/state/out are [tokens, hc, dim]; gs/gm are [hc, dim]. Scratch: pair[2 * dim], mid[rank].
pub fn entryApply(out: []f32, anchor: []const f32, state: []const f32, gs: []const f32, gm: []const f32, a: []const f32, b: []const f32, dim: usize, pair: []f32, mid: []f32) void {
    const hc = gs.len / dim;
    for (0..anchor.len / dim) |row| {
        const ar = anchor[row * dim ..][0..dim];
        const sr = state[row * dim ..][0..dim];
        const dest = out[row * dim ..][0..dim];
        const slot = (row % hc) * dim;
        const row_gs = gs[slot..][0..dim];
        const row_gm = gm[slot..][0..dim];
        if (allZero(row_gs) and allZero(row_gm)) {
            @memcpy(dest, ar);
            continue;
        }
        const ar_rms = rms(ar);
        const sr_rms = rms(sr);
        const ns = pair[0..dim];
        for (ns, sr) |*n, s| n.* = s / sr_rms;
        for (pair[dim..], ar) |*n, v| n.* = v / ar_rms;
        const state_scale = ar_rms / rms(ns);
        project(entry_partitions, dest, pair, a, b, 1, mid);
        for (dest, ar, ns, row_gs, row_gm) |*y, av, n, s, m| {
            y.* = if (s == 0 and m == 0) av else av + std.math.tanh(s) * (n * state_scale - av) + m * y.*;
        }
    }
}

/// Contrast each [dim] row and restore its final-pass RMS.
pub fn loopCd(out: []f32, final: []const f32, ref: []const f32, omega: f32, dim: usize) void {
    if (omega == 0) {
        @memcpy(out, final);
        return;
    }
    for (0..final.len / dim) |row| {
        const base = final[row * dim ..][0..dim];
        const other = ref[row * dim ..][0..dim];
        const dest = out[row * dim ..][0..dim];
        for (dest, base, other) |*d, f, r| d.* = f + omega * (f - r);
        const scale = rms(base) / rms(dest);
        for (dest) |*d| d.* *= scale;
    }
}

fn expectApprox(expected: []const f32, actual: []const f32) !void {
    try std.testing.expectEqual(expected.len, actual.len);
    for (expected, actual) |e, v| try std.testing.expectApproxEqAbs(e, v, 2e-6);
}

test "loop: LoRA FP32 oracle pairs partitions before merging the small term" {
    const x: [257]f32 = @splat(1);
    var a: [257]f32 = @splat(0);
    a[0] = 0x1p24;
    a[1] = 1;
    a[128] = -0x1p24;
    a[256] = 4;
    var mid: [1]f32 = undefined;
    var out: [1]f32 = undefined;
    // Partition 0 includes the tail 4, then combines with 128 before adding 1.
    // An ascending serial dot instead rounds away the 1 and returns 4.
    loraDelta(&out, &x, &a, &.{1}, 1, &mid);
    try std.testing.expectEqual(@as(f32, 5), out[0]);
}

test "loop: prefill contiguous FP32 LoRA deltas with distinct rows and output stride" {
    var mid: [2]f32 = undefined;
    var out: [9]f32 = undefined;
    loraDeltaRows(&out, &.{ 2, 3, -1, 2, 0, 0 }, &.{ 1, 0, 2, -1 }, &.{ 1, 2, -1, -4, 1, 3 }, 0.5, &mid);
    try std.testing.expectEqualSlices(f32, &.{ 10, 6.5, -8.5, 5.5, 2, -4.5, 0, 0, 0 }, &out);
}

test "loop: LoRA orientation, scale and group isolation on two tokens" {
    var mid: [2]f32 = undefined;
    var out: [8]f32 = undefined;
    loraDelta(out[0..2], &.{ 2, 3 }, &.{ 1, 0, 2, -1 }, &.{ 1, 2, -4, 1 }, 0.5, &mid);
    try std.testing.expectEqualSlices(f32, &.{ 10, 6.5 }, out[0..2]);
    groupedWoALoraDelta(&out, &.{ 2, 3, 5, 7, -1, 2, 4, 1 }, &.{ 1, 0, 2, -1, 2, 1, -1, 3 }, &.{ 1, 2, -4, 1, 3, -2, 0, 1 }, 2, 0.5, &mid);
    try std.testing.expectEqualSlices(f32, &.{ 10, 6.5, 4.5, 10, 5.5, 2, 10.5, -3.5 }, &out);
}

test "loop: entry orders normalized state before anchor and gates per stream" {
    const anchor = [_]f32{ 3, 4, -2, 1 };
    const state = [_]f32{ 1, -3, 4, 2 };
    const gs = [_]f32{ 0.5, -0.25, 0, 1 };
    const gm = [_]f32{ 0.2, 0, -0.5, 0.75 };
    const a = [_]f32{ 2, -1, 0.5, 3 };
    const b = [_]f32{ 0.25, -0.75 };
    var out: [4]f32 = undefined;
    var pair: [4]f32 = undefined;
    var mid: [1]f32 = undefined;
    entryApply(&out, &anchor, &state, &gs, &gm, &a, &b, 2, &pair, &mid);
    try expectApprox(&.{ 2.647042, 6.141425, -2.395285, -0.778781 }, &out);
    const stock = [_]f32{ -0.0, 4, -2, 1 };
    const zero: [4]f32 = @splat(0);
    entryApply(&out, &stock, &state, &zero, &zero, &a, &b, 2, &pair, &mid);
    try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(&stock), std.mem.sliceAsBytes(&out));
}

test "loop: LoopCD contrasts then rescales independently per stream" {
    const final = [_]f32{ 3, 4, -2, 1 };
    const ref = [_]f32{ 1, -3, 4, 2 };
    var out: [4]f32 = undefined;
    loopCd(&out, &final, &ref, 0.3, 2);
    try expectApprox(&.{ 2.541268, 4.306037, -2.199069, 0.405092 }, &out);
    const stock = [_]f32{ -0.0, 4, -2, 1 };
    loopCd(&out, &stock, &ref, -0.0, 2);
    try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(&stock), std.mem.sliceAsBytes(&out));
}
