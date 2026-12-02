//! Device views of the rank-local adapter tensors used by decode. The model arena owns the buffers.
const std = @import("std");
const gpu = @import("gpu");
const loop = @import("loop.zig");
const schedule = @import("loop_schedule.zig");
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

pub const Attention = struct { wq_a: Lora, wkv: Lora, wo_b: Lora };

pub const Decode = struct {
    entry: [loop.trained_passes - 1]Entry, // pass p uses slot p - 1
    attention: [schedule.layers - schedule.core_start]Attention,
    scale: f32,

    pub fn upload(e: *const prompt.Engine, arena: *prompt.Arena, bundle: *const loop.Bundle) !Decode {
        var result: Decode = undefined;
        result.scale = bundle.manifest.lora_scale;
        for (&result.entry, 1..) |*slot, p| slot.* = .{
            .a = try uploadTensor(e, arena, try bundle.entry(p, .a)),
            .b = try uploadTensor(e, arena, try bundle.entry(p, .b)),
            .gm = try uploadTensor(e, arena, try bundle.entry(p, .gm)),
            .gs = try uploadTensor(e, arena, try bundle.entry(p, .gs)),
        };
        for (&result.attention, schedule.core_start..) |*attn, li| {
            const lay = &e.w.layers[li];
            const uw = @as(usize, lay.groups) * lay.wo_a[0].n;
            if (lay.wo_b.k != uw or lay.wo_b.n != e.c.hidden or lay.wkv.n != e.c.head_dim) return error.BadLoopLayout;
            attn.* = .{
                .wq_a = try Lora.upload(e, arena, bundle, li, .wq_a, e.c.hidden, lay.wq_a.n),
                .wkv = try Lora.upload(e, arena, bundle, li, .wkv, e.c.hidden, e.c.head_dim),
                .wo_b = try Lora.upload(e, arena, bundle, li, .wo_b, uw, e.c.hidden),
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
