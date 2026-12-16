//! Dense [N, K] projections with bf16 inputs and fp32 accumulation. Decode and verify use row-invariant
//! GEMV. Prompt chunks use the same kernel for native FP16 weights (compressor, index key and Engram),
//! and hipBLAS GemmEx for bf16 wo_b and shared w2. The shared activation rounds to bf16 before w2.
const std = @import("std");
const gpu = @import("gpu");
const weights = @import("weights.zig");
const blas = @import("blas.zig");

/// dense.hip's kernels (hip_load.zig binds them; absent from a kit without the dense group).
pub const Kernels = struct {
    row_parallel: bool = false,
    eng_parallel: bool = false,
    gemv: gpu.Function,
    swiglu: gpu.Function,
    gemv_fp16: ?gpu.Function = null,
    edit: ?gpu.Function = null,
    edit_k: ?gpu.Function = null,

    pub fn editKernel(k: *const Kernels, rank: u32) ?gpu.Function {
        return if (rank == 1) k.edit else k.edit_k;
    }
};

pub fn requiresFp16(lay: *const weights.Layer) bool {
    for ([_]?weights.Linear{ lay.comp_wkv, lay.comp_wgate, lay.idx_wk, lay.engram_wkv }) |opt| {
        if (opt) |l| if (l.dense != 0) return true;
    }
    return false;
}

pub fn required(lay: *const weights.Layer) bool {
    return requiresFp16(lay) or lay.wo_b.dense != 0 or (lay.shared != null and lay.shared.?.w2.dense != 0);
}

/// The output columns a GEMV block owns (dense.hip: 8 waves of 4).
pub const block_cols = 32;

fn rowGrid(enabled: bool, fp16: bool, rows: usize, n: usize) u32 {
    if (!enabled or !fp16 or rows < 32 or n > 512) return 1;
    return @intCast(@min(256, (rows + 7) / 8));
}

test "Mia narrow FP16 projections split long prompts into disjoint eight-row passes" {
    try std.testing.expectEqual(1, rowGrid(false, true, 2048, 512));
    try std.testing.expectEqual(1, rowGrid(true, false, 2048, 512));
    try std.testing.expectEqual(1, rowGrid(true, true, 6, 512));
    try std.testing.expectEqual(1, rowGrid(true, true, 2048, 25600));
    try std.testing.expectEqual(256, rowGrid(true, true, 2048, 512));
    for ([_]usize{ 33, 67, 2047, 2048, 2049 }) |rows| {
        const groups = rowGrid(true, true, rows, 128);
        try std.testing.expect(groups > 1 and groups <= 256);
        var hits = std.mem.zeroes([2049]u8);
        for (0..groups) |g| {
            var start = g * 8;
            while (start < rows) : (start += groups * 8) {
                for (start..@min(start + 8, rows)) |j| hits[j] += 1;
            }
        }
        for (hits[0..rows]) |h| try std.testing.expectEqual(1, h);
    }
}

fn engStripes(enabled: bool, fp16: bool, rows: usize, n: usize, width: usize) u32 {
    if (!enabled or !fp16 or rows < 64 or n != 12800 or width != 3072) return 0;
    return if (rows <= 128) 16 else 128;
}

test "Engram half projection: striped layout only on eligible prompt rows" {
    try std.testing.expectEqual(128, engStripes(true, true, 1024, 12800, 3072));
    try std.testing.expectEqual(16, engStripes(true, true, 103, 12800, 3072));
    try std.testing.expectEqual(0, engStripes(false, true, 1024, 12800, 3072));
    try std.testing.expectEqual(0, engStripes(true, false, 1024, 12800, 3072));
    try std.testing.expectEqual(0, engStripes(true, true, 1024, 25600, 3072));
    try std.testing.expectEqual(0, engStripes(true, true, 6, 12800, 3072));
    try std.testing.expectEqual(0, engStripes(true, true, 1024, 12800, 5120));
}

/// The final i32's bit 0 retains the old accumulation ABI; bit 2 selects bf16 output.
pub const Output = enum(i32) {
    f32 = 0,
    add_f32 = 1,
    bf16 = 4,

    fn flags(out: Output, fp16: bool) i32 {
        return @backingInt(out) | (if (fp16) @as(i32, 2) else 0);
    }
};

test "dense GEMV flags preserve legacy accumulation and independently select FP16 weights" {
    try std.testing.expectEqual(0, Output.f32.flags(false));
    try std.testing.expectEqual(1, Output.add_f32.flags(false));
    try std.testing.expectEqual(2, Output.f32.flags(true));
    try std.testing.expectEqual(3, Output.add_f32.flags(true));
    try std.testing.expectEqual(6, Output.bf16.flags(true));
}

/// y [rows, l.n] = x [rows, l.k] bf16 . l^T. Both strides count elements of their own dtype.
pub fn gemv(k: *const Kernels, s: gpu.Stream, l: weights.Linear, x: u64, ldx: usize, y: u64, ldy: usize, rows: usize, out: Output) !void {
    if (l.dense == 0) return error.NotDense;
    if (rows == 0) return;
    if (l.k % 128 != 0 or l.dense % 16 != 0 or ldx < l.k or ldy < l.n) return error.UnsupportedShape;
    const entry = if (l.fp16 or out == .bf16) k.gemv_fp16 orelse return error.NoDenseFp16Kernel else k.gemv;
    var a: gpu.Args = .{};
    a.add(l.dense);
    a.add(x);
    a.add(y);
    a.add(@as(i32, @intCast(l.k)));
    a.add(@as(i32, @intCast(l.n)));
    a.add(@as(i32, @intCast(rows)));
    a.add(@as(i64, @intCast(ldx)));
    a.add(@as(i64, @intCast(ldy)));
    const stripes = engStripes(k.eng_parallel, l.fp16, rows, l.n, l.k);
    a.add(out.flags(l.fp16) | (if (stripes != 0) @as(i32, 8) else 0));
    try gpu.launch.launch(entry, .{ .grid = .{ .x = @intCast((l.n + block_cols - 1) / block_cols), .y = if (stripes != 0) stripes else rowGrid(k.row_parallel, l.fp16, rows, l.n) }, .block = .{ .x = 256 } }, s, &a);
}

/// The same product for a prompt chunk: hipBLAS GemmEx (HIP builds only).
pub fn gemm(b: *const blas.Blas, l: weights.Linear, x: u64, ldx: usize, y: u64, ldy: usize, rows: usize, accumulate: bool) !void {
    if (l.dense == 0) return error.NotDense;
    if (rows == 0) return;
    if (l.fp16) return error.UnsupportedDType;
    if (comptime gpu.backend == .hip) {
        try b.gemmBf16(l.dense, x, ldx, y, ldy, rows, l.k, l.n, accumulate);
    } else return error.NotPortedYet;
}

/// h [rows, width] bf16 (rows ldh apart) = silu(min(g, limit)) * clamp(u, -limit, limit) of g, u fp32 (rows ld apart).
pub fn swiglu(k: *const Kernels, s: gpu.Stream, g: u64, u: u64, ld: usize, h: u64, ldh: usize, rows: usize, width: usize, limit: f32) !void {
    if (rows == 0) return;
    var a: gpu.Args = .{};
    a.add(g);
    a.add(u);
    a.add(@as(i64, @intCast(ld)));
    a.add(h);
    a.add(@as(i64, @intCast(ldh)));
    a.add(@as(i32, @intCast(rows)));
    a.add(@as(i32, @intCast(width)));
    a.add(limit);
    const total = rows * width;
    try gpu.launch.launch(k.swiglu, .{ .grid = .{ .x = @intCast(@min((total + 255) / 256, 4096)) }, .block = .{ .x = 256 } }, s, &a);
}

/// out (+)= g * (y - alpha R^T (R y)) for each fp32 row of y (edit.zig); out may be y when not accumulating.
pub fn edit(k: *const Kernels, s: gpu.Stream, ed: weights.Edit, y: u64, ldy: usize, out: u64, ldo: usize, n: usize, rows: usize, accumulate: bool) !void {
    const f = k.editKernel(ed.rank) orelse return error.NoEditKernel;
    if (rows == 0) return;
    if (ldy < n or ldo < n) return error.UnsupportedShape;
    var a: gpu.Args = .{};
    a.add(ed.r);
    a.add(ed.g);
    a.add(ed.alpha);
    a.add(y);
    a.add(@as(i64, @intCast(ldy)));
    a.add(out);
    a.add(@as(i64, @intCast(ldo)));
    a.add(@as(i32, @intCast(n)));
    a.add(@as(i32, @intFromBool(accumulate)));
    const rank_k = ed.rank > 1;
    if (rank_k) a.add(ed.rank);
    try gpu.launch.launch(f, .{ .grid = .{ .x = @intCast(rows) }, .block = .{ .x = 256 }, .shared = if (rank_k) ed.rank * @sizeOf(f32) else 0 }, s, &a);
}
