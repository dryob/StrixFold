//! Device views of the rank-local adapter tensors used by decode. The model arena owns the buffers.
const std = @import("std");
const gpu = @import("gpu");
const loop = @import("loop.zig");
const schedule = @import("loop_schedule.zig");
const plan = @import("plan.zig");
const prompt = @import("prompt.zig");
const hip_load = @import("hip_load.zig");

pub const Entry = struct { a: u64, b: u64, gm: u64, gs: u64 };

pub const Lora = struct {
    a: u64,
    b: u64,
    k: i32,
    n: i32,

    fn upload(e: *const prompt.Engine, arena: *prompt.Arena, bundle: *const loop.Bundle, layer: usize, target: loop.DecodeTarget, k: usize, n: usize) !Lora {
        const a = try bundle.decodeLora(layer, target, .a);
        const b = try bundle.decodeLora(layer, target, .b);
        if (a.shape[0] != k or b.shape[1] != n) return error.BadLoopLayout;
        return .{
            .a = try uploadTensor(e, arena, a),
            .b = try uploadTensor(e, arena, b),
            .k = @intCast(k),
            .n = @intCast(n),
        };
    }

    /// In-place add to a contiguous BF16 or FP32 base, from contiguous BF16 input rows.
    pub fn add(lora: Lora, kernel: hip_load.LoopKernels.LoraAdd, stream: gpu.Stream, rows: usize, x: u64, y: u64, scale: f32, output_f32: bool) !void {
        try kernel.launch(stream, .{ .grid = .{ .x = @intCast(rows) }, .block = .{ .x = hip_load.LoopKernels.block } }, .{ .a = .{
            .x = x,
            .a = lora.a,
            .b = lora.b,
            .y = y,
            .ldx = lora.k,
            .ldy = lora.n,
            .k = lora.k,
            .n = lora.n,
            .groups = 1,
            .scale = scale,
            .output_f32 = @intFromBool(output_f32),
            .pad0 = 0,
        } });
    }
};

pub const GroupedWoA = struct {
    a: u64,
    b: u64,
    k: i32,
    n: i32,
    groups: i32,

    fn upload(e: *const prompt.Engine, arena: *prompt.Arena, bundle: *const loop.Bundle, layer: usize, span: [2]usize) !GroupedWoA {
        const lay = &e.w.layers[layer];
        const first, const groups = span;
        if (groups == 0 or groups != lay.groups) return error.BadLoopLayout;
        const k: usize = lay.wo_a[0].k;
        const n: usize = lay.wo_a[0].n;
        if (groups * k != e.heads() * e.c.head_dim or n != e.c.o_lora) return error.BadLoopLayout;
        const rank: usize = gpu.kernel_abi.TF_DS_LOOP_LORA_RANK;
        const a_bytes = k * rank * @sizeOf(f32);
        const b_bytes = rank * n * @sizeOf(f32);
        const a_dst = try arena.take(groups * a_bytes);
        const b_dst = try arena.take(groups * b_bytes);
        // Plugin groups contiguous heads. Pack g0..g3 or g4..g7 in the
        // same order as weights.zig/plan.woAGroups, with no inter-group padding.
        for (lay.wo_a[0..groups], 0..) |wo, local| {
            const a = try bundle.decodeWoA(layer, first + local, .a);
            const b = try bundle.decodeWoA(layer, first + local, .b);
            if (wo.k != k or wo.n != n or !std.meta.eql(a.shape, .{ k, rank }) or !std.meta.eql(b.shape, .{ rank, n }))
                return error.BadLoopLayout;
            try prompt.upload(e, a_dst + local * a_bytes, a.values.ptr, a_bytes);
            try prompt.upload(e, b_dst + local * b_bytes, b.values.ptr, b_bytes);
        }
        return .{ .a = a_dst, .b = b_dst, .k = @intCast(k), .n = @intCast(n), .groups = @intCast(groups) };
    }

    /// In-place add on contiguous BF16 [rows, local_groups, dim] tensors.
    pub fn add(lora: GroupedWoA, kernel: hip_load.LoopKernels.WoA, stream: gpu.Stream, rows: usize, x: u64, y: u64, scale: f32) !void {
        const blocks = rows * @as(usize, @intCast(lora.groups));
        try kernel.launch(stream, .{ .grid = .{ .x = @intCast(blocks) }, .block = .{ .x = hip_load.LoopKernels.block } }, .{ .a = .{
            .x = x,
            .a = lora.a,
            .b = lora.b,
            .y = y,
            .ldx = lora.k,
            .ldy = lora.n,
            .k = lora.k,
            .n = lora.n,
            .groups = lora.groups,
            .scale = scale,
            .output_f32 = 0,
            .pad0 = 0,
        } });
    }
};

pub const Attention = struct { wq_a: Lora, wq_b: Lora, wkv: Lora, wo_a: GroupedWoA, wo_b: Lora };
pub const Shared = struct { w1: Lora, w3: Lora, w2: Lora };

pub const Decode = struct {
    entry: [loop.trained_passes - 1]Entry, // pass p uses slot p - 1
    attention: []const Attention,
    shared: []const Shared,
    lora_end: usize,
    scale: f32,

    pub fn upload(e: *const prompt.Engine, arena: *prompt.Arena, host: std.mem.Allocator, bundle: *const loop.Bundle, split: plan.Split) !Decode {
        const end = bundle.manifest.lora_end;
        const attention = try host.alloc(Attention, end - schedule.core_start);
        const shared_layers = try host.alloc(Shared, attention.len);
        var result: Decode = .{
            .entry = @splat(.{ .a = 0, .b = 0, .gm = 0, .gs = 0 }),
            .attention = attention,
            .shared = shared_layers,
            .lora_end = end,
            .scale = bundle.manifest.lora_scale,
        };
        const q_start, const q_end = split.wqB(e.c.*);
        const wo_groups = split.woAGroups(e.c.*);
        if (!bundle.control) {
            for (&result.entry, 1..) |*slot, p| slot.* = .{
                .a = try uploadTensor(e, arena, try bundle.entry(p, .a)),
                .b = try uploadTensor(e, arena, try bundle.entry(p, .b)),
                .gm = try uploadTensor(e, arena, try bundle.entry(p, .gm)),
                .gs = try uploadTensor(e, arena, try bundle.entry(p, .gs)),
            };
        }
        for (attention, shared_layers, schedule.core_start..) |*attn, *shared, li| {
            const lay = &e.w.layers[li];
            const uw = @as(usize, lay.groups) * lay.wo_a[0].n;
            if (lay.wo_b.k != uw or lay.wo_b.n != e.c.hidden or lay.wkv.n != e.c.head_dim) return error.BadLoopLayout;
            if (lay.wq_b.k != e.c.q_lora or lay.wq_a.n != lay.wq_b.k or lay.wq_b.n != q_end - q_start)
                return error.BadLoopLayout;
            attn.* = .{
                .wq_a = try Lora.upload(e, arena, bundle, li, .wq_a, e.c.hidden, lay.wq_a.n),
                .wq_b = try Lora.upload(e, arena, bundle, li, .wq_b, lay.wq_b.k, lay.wq_b.n),
                .wkv = try Lora.upload(e, arena, bundle, li, .wkv, e.c.hidden, e.c.head_dim),
                .wo_a = try GroupedWoA.upload(e, arena, bundle, li, wo_groups),
                .wo_b = try Lora.upload(e, arena, bundle, li, .wo_b, uw, e.c.hidden),
            };
            const sh = lay.shared orelse lay.shared_loop orelse return error.MissingLoopSharedWeights;
            const d = e.c.hidden;
            const iw = sh.w1.n;
            if (sh.w1.k != d or sh.w3.k != d or sh.w3.n != iw or sh.w2.k != iw or sh.w2.n != d)
                return error.BadLoopLayout;
            // Bundle.open owns TP2 slicing, with 1152 channels and no padding.
            shared.* = .{
                .w1 = try Lora.upload(e, arena, bundle, li, .w1, d, iw),
                .w3 = try Lora.upload(e, arena, bundle, li, .w3, d, iw),
                .w2 = try Lora.upload(e, arena, bundle, li, .w2, iw, d),
            };
        }
        return result;
    }
};

fn uploadTensor(e: *const prompt.Engine, arena: *prompt.Arena, tensor: loop.Tensor) !u64 {
    // Bundle slices are already contiguous row-major FP32; prompt.upload stages
    // the bytes before returning, so the host bundle can be freed at startup exit.
    const bytes = std.mem.sliceAsBytes(tensor.values);
    const ptr = try arena.take(bytes.len);
    try prompt.upload(e, ptr, bytes.ptr, bytes.len);
    return ptr;
}
