//! Host-only: the real round projection producer, the HIP submit boundary replaced.
const std = @import("std");
const gpu = @import("gpu");
const linear = @import("exl3_linear.zig");
const dense_verify = @import("dense_verify.zig");
const prompt = @import("prompt.zig");

const Witness = struct {
    var driver: gpu.Driver = undefined;
    var calls: [2]usize = undefined;
    var count: usize = 0;
    var native_checks: usize = 0;
    var rows: usize = 0;
    var fail_selected = false;
    var compare = false;
    var baseline: [2]gpu.kernel_abi.tf_ds_exl3_gargs = undefined;
    var dims: [2][3]u32 = undefined;
    var loads: usize = 0;
    var lookups: usize = 0;
    var unloads: usize = 0;
    const native8 = 0x80;
    const native10 = 0xa0;
    const port8 = 0x180;
    const port10 = 0x1a0;

    fn function(handle: usize) gpu.Function {
        return .{ .d = &driver, .handle = @ptrFromInt(handle) };
    }

    fn check(f: gpu.Function, _: gpu.Config, args: *const gpu.Args) gpu.Error!void {
        if (@intFromPtr(f.handle) >= port8 or args.count != 1 or args.sizes[0] != 1424) return error.Invalid;
        native_checks += 1;
    }

    fn load(m: *gpu.abi.Module, image: ?*const anyopaque) callconv(.c) gpu.abi.Result {
        std.debug.assert(image != null);
        loads += 1;
        m.* = @ptrFromInt(0x40);
        return 0;
    }

    fn lookup(f: *gpu.abi.Function, m: gpu.abi.Module, name: [*:0]const u8) callconv(.c) gpu.abi.Result {
        const names = [_][]const u8{ "dsv41_dense_verify_v2_k8_w4", "dsv41_dense_verify_v2_k8_w8", "dsv41_dense_verify_v2_k10_w4", "dsv41_dense_verify_v2_k10_w8" };
        const handles = [_]usize{ 0x181, port8, port10, 0x1a1 };
        std.debug.assert(@intFromPtr(m) == 0x40 and std.mem.eql(u8, std.mem.span(name), names[lookups]));
        f.* = @ptrFromInt(handles[lookups]);
        lookups += 1;
        return 0;
    }

    fn unload(m: gpu.abi.Module) callconv(.c) gpu.abi.Result {
        std.debug.assert(@intFromPtr(m) == 0x40);
        unloads += 1;
        return 0;
    }

    fn submit(f: gpu.abi.Function, gx: c_uint, gy: c_uint, gz: c_uint, bx: c_uint, by: c_uint, bz: c_uint, smem: c_uint, stream: gpu.abi.Stream, params: gpu.abi.Params, extra: gpu.abi.Params) callconv(.c) gpu.abi.Result {
        std.debug.assert(count < calls.len and gy == 1 and gz == 1 and by == 1 and bz == 1 and extra == null and @intFromPtr(stream) == 0x60);
        const wire: *const gpu.kernel_abi.tf_ds_exl3_gargs = @ptrCast(@alignCast(params.?[0].?));
        std.debug.assert(wire.M == rows and wire.n == (if (count == 0) @as(i32, 2) else 1));
        if (compare) {
            std.debug.assert(std.meta.eql(dims[count], [3]u32{ gx, bx, smem }));
            // The production Zig ABI has implicit padding. Compare all named C fields other than that padding.
            inline for (@typeInfo(gpu.kernel_abi.tf_ds_exl3_glayer).@"struct".field_names) |name| {
                if (comptime std.mem.startsWith(u8, name, "pad")) continue;
                for (wire.l, baseline[count].l) |l, want| std.debug.assert(@field(l, name) == @field(want, name));
            }
            std.debug.assert(wire.n == baseline[count].n and wire.M == baseline[count].M and wire.discard == baseline[count].discard);
        } else {
            baseline[count] = wire.*;
            dims[count] = .{ gx, bx, smem };
        }
        const handle = @intFromPtr(f);
        calls[count] = handle;
        count += 1;
        return if (fail_selected and handle == port8) gpu.abi.error_not_ready else 0;
    }
};

test "dense verify v2 round launch preserves native ABI and never retries a selected error" {
    const v = Witness;
    const hook = gpu.launch.before;
    defer gpu.launch.before = hook;
    gpu.launch.before = v.check;
    v.driver.api.hipModuleLaunchKernel = v.submit;
    v.driver.api.hipModuleLoadData = v.load;
    v.driver.api.hipModuleGetFunction = v.lookup;
    v.driver.api.hipModuleUnload = v.unload;
    const stream: gpu.Stream = .{ .d = &v.driver, .handle = @ptrFromInt(0x60) };
    var kernels: linear.Kernels = .{ .module = undefined, .rot_many = undefined };
    kernels.glinear[8][linear.codebook_mul1][1] = v.function(v.native8);
    kernels.glinear[10][linear.codebook_mul1][0] = v.function(v.native10);
    // Also runs with the real emitted v2 image once a device-free ROCm build is available.
    const use_fixture = std.c.getenv("TF_DS_STRIX_DENSE_VERIFY_MODULE") != null;
    var plugin: dense_verify.Plugin = if (use_fixture)
        (try dense_verify.Plugin.fromEnv(std.testing.allocator, std.testing.io, &v.driver, "gfx1151", 1, 2)) orelse return error.TestModuleNotLoaded
    else
        .{ .module = .{ .d = &v.driver, .handle = undefined } };
    if (!use_fixture) {
        plugin.kernels[0][1] = v.function(v.port8);
        plugin.kernels[1][0] = v.function(v.port10);
    }
    const selected8 = plugin.kernels[0][1];
    var engine: prompt.Engine = undefined;
    engine.s = stream;
    engine.lin = &kernels;
    var chunk: prompt.Chunk = undefined;
    chunk.gz = 0x100000;
    chunk.n_counters = 3;
    const q: linear.Call = .{
        .layer = .{ .words = 0x1000, .suh = 0x2000, .svh = 0x3000, .k = 1280, .n = 16384, .k2 = 8 },
        .x = 0,
        .ldx = 0,
        .x_dtype = .bf16,
        .xh = 0x4000,
        .y = 0x5000,
        .ldy = 16384,
        .y_dtype = .bf16,
        .counters = 0,
        .rope = .{ .cos = 0x6000, .sin = 0x7000, .pos = 0x8000, .hd = 512, .rd = 64 },
    };
    var q2 = q;
    q2.layer.words = 0x9000;
    q2.y = 0xa000;
    q2.xh = 0xb000;
    var idx = q;
    idx.layer = .{ .words = 0xc000, .suh = 0xd000, .svh = 0xe000, .k = 1280, .n = 4096, .k2 = 10 };
    idx.y = 0xf000;
    idx.ldy = 4096;
    idx.xh = 0x10000;
    idx.rope = null;
    idx.rot = .{ .suh = 0x11000, .xh = 0x12000, .ldr = 5120, .off = 128 };
    for ([_]linear.Call{ q, q2, idx }, 0..) |c, i| chunk.counters[i] = .{ .words = c.layer.words, .ptr = 0x13000 + i * 4096 };

    for (2..18) |m| {
        v.rows = m;
        v.count = 0;
        v.native_checks = 0;
        v.compare = false;
        v.fail_selected = false;
        engine.dense_verify = null;
        var projections = [_]linear.Call{ q, idx, q2 };
        try prompt.groupedRotated(&engine, &chunk, m, &projections);
        try std.testing.expectEqualSlices(usize, &.{ v.native8, v.native10 }, v.calls[0..v.count]);
        try std.testing.expectEqual(@as(usize, 2), v.native_checks);
        v.compare = true;
        v.count = 0;
        v.native_checks = 0;
        engine.dense_verify = &plugin;
        try prompt.groupedRotatedVerify(&engine, &chunk, m, &projections);
        const eligible = m >= 3 and m <= 16;
        try std.testing.expectEqualSlices(usize, if (eligible) &.{ v.port8, v.port10 } else &.{ v.native8, v.native10 }, v.calls[0..v.count]);
        try std.testing.expectEqual(@as(usize, if (eligible) 0 else 2), v.native_checks);
        if (!eligible) continue;

        v.count = 0;
        v.native_checks = 0;
        try prompt.groupedRotated(&engine, &chunk, m, &projections);
        try std.testing.expectEqualSlices(usize, &.{ v.native8, v.native10 }, v.calls[0..v.count]);
        try std.testing.expectEqual(@as(usize, 2), v.native_checks);

        plugin.kernels[0][1] = null;
        v.count = 0;
        v.native_checks = 0;
        try prompt.groupedRotatedVerify(&engine, &chunk, m, &projections);
        try std.testing.expectEqualSlices(usize, &.{ v.native8, v.port10 }, v.calls[0..v.count]);
        try std.testing.expectEqual(@as(usize, 1), v.native_checks);
        plugin.kernels[0][1] = selected8;

        v.count = 0;
        v.native_checks = 0;
        v.fail_selected = true;
        try std.testing.expectError(error.NotReady, prompt.groupedRotatedVerify(&engine, &chunk, m, &projections));
        try std.testing.expectEqualSlices(usize, &.{v.port8}, v.calls[0..v.count]);
        try std.testing.expectEqual(@as(usize, 0), v.native_checks);
    }
    if (use_fixture) {
        plugin.module.unload();
        try std.testing.expectEqual(@as(usize, 1), v.loads);
        try std.testing.expectEqual(@as(usize, 4), v.lookups);
        try std.testing.expectEqual(@as(usize, 1), v.unloads);
    }
}
