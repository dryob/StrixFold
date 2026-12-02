//! Compile with dsv41-hip-gpu-test; run only under the GPU lock with --kit DIR.
const std = @import("std");
const gpu = @import("gpu");
const hip_load = @import("dsv41").hip_load;
const fixture = @import("loop_fixture");
const oracle = @import("loop_ref");
const K = hip_load.LoopKernels;
const lora_rank = gpu.kernel_abi.TF_DS_LOOP_LORA_RANK;
const entry_rank = gpu.kernel_abi.TF_DS_LOOP_ENTRY_RANK;

const Env = struct {
    gpa: std.mem.Allocator,
    driver: *const gpu.Driver,
    stream: gpu.Stream,
    kernels: K,

    fn upload(e: Env, host: anytype) !gpu.DeviceBuffer {
        return gpu.DeviceBuffer.fromHost(e.driver, std.mem.sliceAsBytes(host));
    }

    fn download(e: Env, dev: gpu.DeviceBuffer, host: anytype) !void {
        try e.stream.synchronize();
        try dev.download(0, std.mem.sliceAsBytes(host));
    }
};

fn launchConfig(rows: u32) gpu.Config {
    return .{ .grid = .{ .x = rows }, .block = .{ .x = K.block } };
}

fn bf16Bits(v: f32) u16 {
    const bits: u32 = @bitCast(v);
    return @truncate((bits + 0x7fff + ((bits >> 16) & 1)) >> 16);
}

fn fromBf16(bits: u16) f32 {
    return @bitCast(@as(u32, bits) << 16);
}

fn decode(comptime T: type, value: T) f32 {
    return if (T == u16) fromBf16(value) else value;
}

fn expectUlp(label: []const u8, i: usize, expected: f32, actual: f32) !void {
    const bits: u32 = @bitCast(expected);
    const binade: f32 = @bitCast(bits & 0x7f800000);
    const ulp = @max(binade * 0x1p-7, 0x1p-133);
    if (!std.math.isFinite(expected) or !std.math.isFinite(actual) or @abs(expected - actual) > ulp) {
        std.debug.print("{s}[{d}]: expected {e}, got {e}, limit {e}\n", .{ label, i, expected, actual, ulp });
        return error.ParityMismatch;
    }
}

fn expectBits(label: []const u8, expected: anytype, actual: @TypeOf(expected)) !void {
    if (!std.mem.eql(u8, std.mem.sliceAsBytes(expected), std.mem.sliceAsBytes(actual))) {
        std.debug.print("{s}: output bytes changed\n", .{label});
        return error.IdentityMismatch;
    }
}

fn fillF32(out: []f32, seed: *u32, scale: f32) void {
    for (out) |*v| v.* = fixture.sample(seed) * scale;
}

fn fillActivation(out: []u16, widened: []f32, seed: *u32) void {
    for (out, widened) |*bits, *v| {
        bits.* = bf16Bits(fixture.sample(seed));
        v.* = fromBf16(bits.*);
    }
}

fn launchLora(e: Env, comptime groups: usize, rows: u32, args: gpu.kernel_abi.tf_ds_loop_lora_args) !void {
    if (groups == 1) {
        try e.kernels.lora_add.launch(e.stream, launchConfig(rows), .{ .a = args });
    } else {
        try e.kernels.wo_a.launch(e.stream, launchConfig(rows), .{ .a = args });
    }
}

fn checkLora(e: Env, comptime groups: usize, comptime T: type) !void {
    const label = if (groups == 1) "lora_add" else "wo_a";
    const rows = 2 * groups;
    const k = 259;
    const n = 263; // output spans more than one block's worth of columns
    const ldx = k + 3;
    const ldy = n + 2;
    const scale: f32 = 1.75;
    var seed = fixture.seed;
    const x = try e.gpa.alloc(u16, rows * ldx);
    const x_ref = try e.gpa.alloc(f32, rows * k);
    @memset(x, 0x7fc1); // input stride holes must not be read
    for (0..rows) |r| fillActivation(x[r * ldx ..][0..k], x_ref[r * k ..][0..k], &seed);
    const a = try e.gpa.alloc(f32, groups * k * lora_rank);
    const b = try e.gpa.alloc(f32, groups * lora_rank * n);
    fillF32(a, &seed, 0.0625);
    fillF32(b, &seed, 0.0625);
    const base = try e.gpa.alloc(T, rows * ldy);
    const got = try e.gpa.alloc(T, base.len);
    const delta = try e.gpa.alloc(f32, rows * n);
    for (base) |*v| {
        const f = fixture.sample(&seed) * 2;
        v.* = if (T == u16) bf16Bits(f) else f;
    }
    var mid: [lora_rank]f32 = undefined;
    if (groups == 1) {
        for (0..rows) |r| {
            oracle.loraDelta(delta[r * n ..][0..n], x_ref[r * k ..][0..k], a, b, scale, &mid);
        }
    } else {
        oracle.groupedWoALoraDelta(delta, x_ref, a, b, groups, scale, &mid);
    }

    var dx = try e.upload(x);
    defer dx.free();
    var da = try e.upload(a);
    defer da.free();
    var db = try e.upload(b);
    defer db.free();
    var dy = try e.upload(base);
    defer dy.free();
    var args: gpu.kernel_abi.tf_ds_loop_lora_args = .{
        .x = dx.ptr,
        .a = da.ptr,
        .b = db.ptr,
        .y = dy.ptr,
        .ldx = ldx,
        .ldy = ldy,
        .k = k,
        .n = n,
        .groups = groups,
        .scale = scale,
        .output_f32 = @intFromBool(T == f32),
        .pad0 = 0,
    };
    try launchLora(e, groups, rows, args);
    try e.download(dy, got);
    for (0..rows) |r| {
        for (0..n) |j| {
            const i = r * ldy + j;
            const expected = decode(T, base[i]) + delta[r * n + j];
            try expectUlp(label, i, expected, decode(T, got[i]));
            // LoRA has only ordered multiplies/adds. Its FP32 variant must not round to BF16.
            if (T == f32 and got[i] != expected) {
                std.debug.print("{s} fp32[{d}]: expected {e}, got {e}\n", .{ label, i, expected, got[i] });
                return error.ParityMismatch;
            }
        }
        try expectBits("lora output stride padding", base[r * ldy + n ..][0 .. ldy - n], got[r * ldy + n ..][0 .. ldy - n]);
    }

    base[0] = if (T == u16) 0x8000 else -0.0;
    base[1] = if (T == u16) 0x7f91 else @bitCast(@as(u32, 0x7f812345));
    try dy.upload(0, std.mem.sliceAsBytes(base));
    args.scale = -0.0;
    try launchLora(e, groups, rows, args);
    try e.download(dy, got);
    try expectBits("lora zero scale", base, got);

    @memset(b, 0);
    try db.upload(0, std.mem.sliceAsBytes(b));
    args.scale = scale;
    try launchLora(e, groups, rows, args);
    try e.download(dy, got);
    try expectBits("lora zero B", base, got);
    std.debug.print("PASS {s} ({s}): FP32 oracle, stride padding, zero scale and zero B\n", .{ label, if (T == u16) "bf16" else "f32" });
}

fn checkEntryAndCd(e: Env) !void {
    const dim = gpu.kernel_abi.TF_DS_LOOP_MAX_DIM;
    const hc = 4;
    const rows = 2 * hc;
    const count = rows * dim;
    var seed = fixture.seed;
    const anchor = try e.gpa.alloc(u16, count);
    const state = try e.gpa.alloc(u16, count);
    const anchor_ref = try e.gpa.alloc(f32, count);
    const state_ref = try e.gpa.alloc(f32, count);
    const expected = try e.gpa.alloc(f32, count);
    const got = try e.gpa.alloc(u16, count);
    fillActivation(anchor, anchor_ref, &seed);
    fillActivation(state, state_ref, &seed);
    const gs = try e.gpa.alloc(f32, hc * dim);
    const gm = try e.gpa.alloc(f32, hc * dim);
    const a = try e.gpa.alloc(f32, 2 * dim * entry_rank);
    const b = try e.gpa.alloc(f32, entry_rank * dim);
    fillF32(gs, &seed, 0.125);
    fillF32(gm, &seed, 0.0625);
    @memset(gs[dim..][0..dim], -0.0); // inactive stream amid active ones
    @memset(gm[dim..][0..dim], 0.0);
    fillF32(a, &seed, 0.03125);
    fillF32(b, &seed, 0.015625);

    var d_anchor = try e.upload(anchor);
    defer d_anchor.free();
    var d_state = try e.upload(state);
    defer d_state.free();
    var d_gs = try e.upload(gs);
    defer d_gs.free();
    var d_gm = try e.upload(gm);
    defer d_gm.free();
    var da = try e.upload(a);
    defer da.free();
    var db = try e.upload(b);
    defer db.free();
    var out = try e.upload(state); // distinct from anchor, so a missing store in the identity path is observable
    defer out.free();
    const entry_args: K.Entry.Params = .{ .a = .{
        .anchor = d_anchor.ptr,
        .state = d_state.ptr,
        .gs = d_gs.ptr,
        .gm = d_gm.ptr,
        .a = da.ptr,
        .b = db.ptr,
        .out = out.ptr,
        .dim = dim,
        .hc = hc,
    } };
    const pair = try e.gpa.alloc(f32, 2 * dim);
    var mid: [entry_rank]f32 = undefined;
    oracle.entryApply(expected, anchor_ref, state_ref, gs, gm, a, b, dim, pair, &mid);
    try e.kernels.entry.launch(e.stream, launchConfig(rows), entry_args);
    try e.download(out, got);
    for (expected, got, 0..) |v, bits, i| try expectUlp("loop_entry", i, v, fromBf16(bits));

    const omega: f32 = 0.3;
    var cd_args: K.Cd.Params = .{ .a = .{ .final = d_anchor.ptr, .ref = d_state.ptr, .out = d_state.ptr, .dim = dim, .omega = omega } };
    oracle.loopCd(expected, anchor_ref, state_ref, omega, dim);
    try e.kernels.cd.launch(e.stream, launchConfig(rows), cd_args); // output aliases reference
    try e.download(d_state, got);
    for (expected, got, 0..) |v, bits, i| try expectUlp("loop_cd", i, v, fromBf16(bits));

    @memset(gs, -0.0);
    @memset(gm, 0.0);
    anchor[0] = 0x8000; // signed zero and a NaN payload detect arithmetic instead of a raw copy
    anchor[1] = 0x7f91;
    try d_anchor.upload(0, std.mem.sliceAsBytes(anchor));
    try d_gs.upload(0, std.mem.sliceAsBytes(gs));
    try d_gm.upload(0, std.mem.sliceAsBytes(gm));
    try e.kernels.entry.launch(e.stream, launchConfig(rows), entry_args);
    try e.download(out, got);
    try expectBits("entry zero gates", anchor, got);
    std.debug.print("PASS loop_entry: FP32 oracle and zero gates\n", .{});

    cd_args.a.omega = -0.0;
    try e.kernels.cd.launch(e.stream, launchConfig(rows), cd_args);
    try e.download(d_state, got);
    try expectBits("LoopCD zero strength", anchor, got);
    std.debug.print("PASS loop_cd: FP32 oracle and zero strength\n", .{});
}

pub fn main(init: std.process.Init) !u8 {
    const gpa = init.arena.allocator();
    const args = try init.minimal.args.toSlice(gpa);
    if (args.len != 3 or !std.mem.eql(u8, args[1], "--kit")) {
        std.debug.print("usage: tf-dsv41-loop-check --kit DIR (run under the GPU lock)\n", .{});
        return 2;
    }
    var driver = try gpu.Driver.open();
    defer driver.close();
    var ctx = try gpu.Context.init(&driver, 0);
    defer ctx.deinit();
    const caps = try ctx.caps();
    const kit = try gpu.Kit.open(gpa, init.io, &driver, args[2], caps.archName(), .{});
    defer kit.deinit();
    const kernels = try hip_load.loop(kit) orelse return error.MissingLoopKernels;
    var stream = try gpu.Stream.init(&driver, true);
    defer stream.deinit();
    const env: Env = .{ .gpa = gpa, .driver = &driver, .stream = stream, .kernels = kernels };
    try checkLora(env, 1, u16);
    try checkLora(env, 1, f32);
    try checkLora(env, 4, u16);
    try checkLora(env, 4, f32);
    try checkEntryAndCd(env);
    return 0;
}
