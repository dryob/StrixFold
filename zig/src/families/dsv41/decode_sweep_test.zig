//! Host-only: keep the served launch producer and replace only the HIP submit boundary.
const std = @import("std");
const gpu = @import("gpu");
const exl3 = @import("exl3_experts.zig");
const sweep_mod = @import("decode_sweep.zig");
const weights = @import("weights.zig");

const SweepWitness = struct {
    var driver: gpu.Driver = undefined;
    var seen: [3]usize = undefined;
    var seen_count: usize = 0;
    var native_count: usize = 0;
    var native: *const [3]exl3.DecodeLaunch = undefined;
    var expect_plugin: bool = false;
    var fail_plugin: bool = false;
    var expected_args: sweep_mod.Args = undefined;
    const prep = 0x10;
    const native_gu = 0x20;
    const down = 0x30;

    const sweep2_10 = 0x50;

    fn func(handle: usize) gpu.Function {
        return .{ .d = &driver, .handle = @ptrFromInt(handle) };
    }

    fn checkNative(f: gpu.Function, cfg: gpu.Config, args: *const gpu.Args) gpu.Error!void {
        const i: usize = switch (@intFromPtr(f.handle)) {
            prep => 0,
            native_gu => 1,
            down => 2,
            else => return error.Invalid,
        };
        const want = &native[i];
        if (!std.meta.eql(cfg, want.cfg) or args.count != want.args.count) return error.Invalid;
        for (0..args.count) |j| {
            const n = args.sizes[j];
            const at = args.offsets[j];
            if (n != want.args.sizes[j] or at != want.args.offsets[j] or
                !std.mem.eql(u8, args.storage[at..][0..n], want.args.storage[at..][0..n])) return error.Invalid;
        }
        native_count += 1;
    }

    fn launchFake(f: gpu.abi.Function, gx: c_uint, gy: c_uint, gz: c_uint, bx: c_uint, by: c_uint, bz: c_uint, shared: c_uint, stream: gpu.abi.Stream, params: gpu.abi.Params, extra: gpu.abi.Params) callconv(.c) gpu.abi.Result {
        const handle = @intFromPtr(f);
        std.debug.assert(seen_count < seen.len and @intFromPtr(stream) == 0x60 and extra == null);
        seen[seen_count] = handle;
        seen_count += 1;
        if (handle != sweep2_10) return 0;
        std.debug.assert(expect_plugin and gx == expected_args.rows * expected_args.slots and gy == 9 and gz == 8 and bx == 128 and by == 1 and bz == 1 and shared == 0);
        const wire: *const sweep_mod.Args = @ptrCast(@alignCast(params.?[0].?));
        std.debug.assert(std.mem.eql(u8, std.mem.asBytes(wire), std.mem.asBytes(&expected_args)));
        // Classified by the real Driver.check without logging an unexpected test error.
        return if (fail_plugin) gpu.abi.error_not_ready else 0;
    }
};

test "decode sweep v1 replaces only the served gate/up submit; no retry after selection" {
    if (gpu.backend != .hip) return;
    const v = SweepWitness;
    const saved = gpu.launch.before;
    defer gpu.launch.before = saved;
    gpu.launch.before = v.checkNative;
    v.driver.api.hipModuleLaunchKernel = v.launchFake;
    const s: gpu.Stream = .{ .d = &v.driver, .handle = @ptrFromInt(0x60) };
    const k: exl3.Kernels = .{
        .base = undefined,
        .cb = undefined,
        .group_count = undefined,
        .group_place = undefined,
        .work_list = undefined,
        .rot_in = undefined,
        .gateup_epilogue = undefined,
        .down_combine = undefined,
        .decode_prep = v.func(v.prep),
        .cp = @splat(.{ v.func(v.native_gu), v.func(v.down) }),
    };
    var p: sweep_mod.Plugin = .{
        .module = .{ .d = &v.driver, .handle = undefined },
        .kernel = v.func(v.sweep2_10),
    };
    const sc_base: exl3.DecodeScratch = .{
        .rows = 16,
        .slots = 6,
        .xg = 0x2000,
        .xu = 0x2100,
        .xd = 0x2200,
        .z = 0x2300,
        .y = 0x2400,
        .cnt_gu = 0x2500,
        .cnt_d = 0x2600,
        .epoch = 0x2700,
        .ready = 0x2800,
        .ready_cnt = 0x2900,
        .ids = 0x2a00,
        .count = 0x2b00,
        .members = 0x2c00,
    };
    const ex_base: weights.Experts = .{
        .trellis = 0x1000,
        .gate_ptr = 0x1100,
        .up_ptr = 0x1200,
        .down_ptr = 0x1300,
        .gate_k2 = 0x1400,
        .up_k2 = 0x1500,
        .down_k2 = 0x1600,
        .suh_g = 0x1700,
        .suh_u = 0x1800,
        .svh_g = 0x1900,
        .svh_u = 0x1a00,
        .suh_d = 0x1b00,
        .svh_d = 0x1c00,
        .count = 384,
        .dims = 5120,
        .width = 1152,
        .k2_gu = .{ 8, 8 },
        .k2_d = .{ 6, 10 },
        .down_k = 1152,
        .down_n = 5120,
    };
    const Case = struct { rows: usize, slots: usize = 6, experts: u32 = 384, k2: [2]u32 = .{ 6, 10 }, enabled: bool = true, selected: ?usize, failure: bool = false };
    for ([_]Case{
        .{ .rows = 3, .enabled = false, .selected = null },
        .{ .rows = 2, .selected = null },
        .{ .rows = 3, .k2 = .{ 8, 12 }, .selected = null },
        .{ .rows = 1, .selected = v.sweep2_10 },
        .{ .rows = 3, .selected = v.sweep2_10 },
        .{ .rows = 6, .slots = 7, .experts = 385, .selected = v.sweep2_10 },
        .{ .rows = 6, .k2 = .{ 8, 8 }, .selected = null },
        .{ .rows = 6, .selected = v.sweep2_10, .failure = true },
    }) |c| {
        var ex = ex_base;
        ex.count = c.experts;
        ex.k2_gu = c.k2;
        var sc = sc_base;
        sc.slots = c.slots;
        const r = c.rows;
        const stock = try exl3.decodeLaunches(ex, sc, 0x3000, 5120, 0x3100, 0x3200, 0x3300, r, 10);
        v.native = &stock;
        v.expected_args = .{
            .xg = 0x2000,
            .xu = 0x2100,
            .gate_ptr = 0x1100,
            .up_ptr = 0x1200,
            .gate_k2 = 0x1400,
            .up_k2 = 0x1500,
            .ids = 0x2a00,
            .count = 0x2b00,
            .members = 0x2c00,
            .partials = 0x2300,
            .svh_g = 0x1900,
            .svh_u = 0x1a00,
            .suh_d = 0x1b00,
            .xd = 0x2200,
            .cnt = 0x2500,
            .ready = 0x2800,
            .ready_cnt = 0x2900,
            .epoch = 0x2700,
            .rows = @intCast(r),
            .slots = @intCast(c.slots),
            .limit = 10,
        };
        v.seen_count = 0;
        v.native_count = 0;
        v.expect_plugin = c.selected != null;
        v.fail_plugin = c.failure;
        const result = exl3.decodeWithSweep(&k, s, ex, sc, 0x3000, 5120, 0x3100, 0x3200, 0x3300, r, 10, if (c.enabled) &p else null);
        if (c.failure) {
            try std.testing.expectError(error.NotReady, result);
            try std.testing.expectEqualSlices(usize, &.{ v.prep, c.selected.? }, v.seen[0..v.seen_count]);
            try std.testing.expectEqual(@as(usize, 1), v.native_count);
        } else {
            try result;
            try std.testing.expectEqualSlices(usize, &.{ v.prep, c.selected orelse v.native_gu, v.down }, v.seen[0..v.seen_count]);
            try std.testing.expectEqual(@as(usize, if (c.selected == null) 3 else 2), v.native_count);
        }
    }
}
