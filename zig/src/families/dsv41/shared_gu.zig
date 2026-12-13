//! Opt-in external shared-expert prefill GEMM. The v1 structs are the public wire layout, not a kit ABI.
const std = @import("std");
const gpu = @import("gpu");
const pf = @import("exl3_prefill.zig");
const linear = @import("exl3_linear.zig");
const weights = @import("weights.zig");

const Item = extern struct {
    xh: u64,
    words: u64,
    stride_k: i64,
    stride_nb: i64,
    svh: u64,
    out: u64,
    out_stride: i64,
};
pub const Args = extern struct {
    rows: i32,
    k: i32,
    cols: i32,
    reserved: i32 = 0,
    proj: [2]Item,
};
comptime {
    std.debug.assert(@sizeOf(Item) == 56 and @alignOf(Item) == 8);
    for (.{ "xh", "words", "stride_k", "stride_nb", "svh", "out", "out_stride" }, 0..) |f, i|
        std.debug.assert(@offsetOf(Item, f) == i * 8);
    std.debug.assert(@sizeOf(Args) == 128 and @alignOf(Args) == 8);
    for (.{ "rows", "k", "cols", "reserved", "proj" }, 0..) |f, i|
        std.debug.assert(@offsetOf(Args, f) == i * 4);
}

const enable_env = "TF_DS_STRIX_SHARED_GU";
const path_env = "TF_DS_STRIX_SHARED_GU_MODULE";
const arch = "gfx1151";
const threads = 256;
const k2s = [_]u32{ 8, 10, 12, 16 };
const bms = [_]u32{ 128, 256 };

pub const Plugin = struct {
    module: gpu.Module,
    kernels: [k2s.len][bms.len]gpu.Function,
    used: std.atomic.Value(bool) = .init(false),
    refused: std.atomic.Value(bool) = .init(false),

    pub fn fromEnv(a: std.mem.Allocator, io: std.Io, d: *const gpu.Driver, device_arch: []const u8) !?Plugin {
        if (gpu.backend != .hip) return null;
        const flag = if (std.c.getenv(enable_env)) |v| std.mem.span(v) else "";
        const path = if (std.c.getenv(path_env)) |v| std.mem.span(v) else "";
        return open(a, io, d, device_arch, flag, path);
    }

    fn open(a: std.mem.Allocator, io: std.Io, d: *const gpu.Driver, device_arch: []const u8, flag: []const u8, path: []const u8) !?Plugin {
        if (!std.mem.eql(u8, flag, "1")) return null;
        return openPath(a, io, d, device_arch, path) catch |err| switch (err) {
            error.DeviceFault, error.GpuFailed, error.OutOfDeviceMemory => return err,
            else => {
                std.log.warn("dsv41: shared gate/up v1 not loaded ({t}); using separate GEMMs", .{err});
                return null;
            },
        };
    }

    fn openPath(a: std.mem.Allocator, io: std.Io, d: *const gpu.Driver, device_arch: []const u8, path: []const u8) !Plugin {
        if (!std.mem.eql(u8, arch, device_arch)) return error.UnsupportedArch;
        if (!std.fs.path.isAbsolute(path)) return error.ModuleNeedsAbsolutePath;
        const image = try std.Io.Dir.cwd().readFileAllocOptions(io, path, a, .limited(16 << 20), .@"16", null);
        defer a.free(image);
        // Inspect all v1 entry points before passing this trusted code object to HIP.
        try gpu.checkImage(image, arch);
        if (std.mem.readInt(u64, image[40..48], .little) >= image.len) return error.NoKernelImage;
        var scratch: std.heap.ArenaAllocator = .init(a);
        defer scratch.deinit();
        const object = try gpu.hsaco.parse(scratch.allocator(), image);
        inline for (k2s) |k2| inline for (bms) |bm| {
            const meta = object.find(symbol(k2, bm)) orelse return error.MissingKernel;
            const args = meta.explicit();
            if (meta.wave != 32 or meta.max_flat_workgroup_size != threads or meta.lds_static > 65536 or meta.dynamic_stack or
                meta.kernarg_size < @sizeOf(Args) or args.len != 1 or args[0].offset != 0 or args[0].size != @sizeOf(Args) or
                !std.mem.eql(u8, args[0].kind, "by_value")) return error.ModuleAbiMismatch;
        };
        var plugin: Plugin = .{ .module = try gpu.Module.load(d, image), .kernels = undefined };
        errdefer plugin.module.unload();
        inline for (k2s, 0..) |k2, i| inline for (bms, 0..) |bm, j| {
            plugin.kernels[i][j] = try plugin.module.function(symbol(k2, bm));
        };
        std.log.info("dsv41: loaded shared gate/up v1 module {s}", .{path});
        return plugin;
    }

    pub fn unload(p: *Plugin) void {
        p.module.unload();
    }
};

fn symbol(comptime k2: u32, comptime bm: u32) [:0]const u8 {
    return std.fmt.comptimePrint("dsv41_strix_gu_v1_k{d}_m{d}", .{ k2, bm });
}

fn specialization(k2: u32) ?usize {
    for (k2s, 0..) |candidate, i| if (k2 == candidate) return i;
    return null;
}

pub fn pairWidth(ls: [2]weights.Linear, ldx: usize) ?usize {
    const gate = ls[0];
    const up = ls[1];
    if (gate.k2 != up.k2 or specialization(gate.k2) == null or gate.dense != 0 or up.dense != 0 or
        gate.k != up.k or gate.k == 0 or gate.k > std.math.maxInt(i32) or gate.k % 128 != 0 or
        gate.n != up.n or gate.n == 0 or gate.n > std.math.maxInt(i32) or gate.n % 128 != 0 or
        ldx < gate.k or ldx % 8 != 0 or ldx > std.math.maxInt(i64)) return null;
    return 2 * @as(usize, gate.k);
}

const Plan = struct { args: Args, tile: usize, blocks: u32 };

fn plan(ls: [2]weights.Linear, x: u64, ldx: usize, ws: pf.Workspace, outs: [2]u64, os: usize, rows: usize) ?Plan {
    const width = pairWidth(ls, ldx) orelse return null;
    if (rows <= 128 or rows > std.math.maxInt(i32) - 255 or rows > ws.xh_elements / width or
        x == 0 or x % 16 != 0 or ws.xh == 0 or ws.xh % 16 != 0 or outs[0] == outs[1] or
        os < ls[0].n or os % 4 != 0 or os > std.math.maxInt(i64) / rows or
        ldx > std.math.maxInt(i64) / 2 / rows) return null;
    // Match the original single-projection M tile, with both rotations stored independently.
    const tile = pf.gemmTile(ls[0].n, rows);
    const bm = bms[tile];
    const blocks = 2 * (@as(usize, ls[0].n) / 128) * ((rows + bm - 1) / bm);
    if (blocks > std.math.maxInt(u32) / threads) return null;
    var args: Args = .{ .rows = @intCast(rows), .k = @intCast(ls[0].k), .cols = @intCast(ls[0].n), .proj = undefined };
    for (ls, outs, 0..) |l, out, i| {
        if (l.suh == 0 or l.suh % 8 != 0 or l.svh == 0 or l.svh % 2 != 0 or l.words == 0 or l.words % 4 != 0 or
            out == 0 or out % 16 != 0) return null;
        const s = linear.strides(l);
        const xh = std.math.add(u64, ws.xh, i * rows * l.k * 2) catch return null;
        args.proj[i] = .{
            .xh = xh,
            .words = l.words,
            .stride_k = s[0],
            .stride_nb = s[1],
            .svh = l.svh,
            .out = out,
            .out_stride = @intCast(os),
        };
    }
    return .{ .args = args, .tile = tile, .blocks = @intCast(blocks) };
}

/// False means nothing was submitted; the caller may run the original GEMMs. A rotation/GEMM error is propagated.
pub fn tryRun(plugin: ?*Plugin, k: *const pf.Kernels, stream: gpu.Stream, ws: pf.Workspace, ls: [2]weights.Linear, x: u64, ldx: usize, outs: [2]u64, os: usize, rows: usize) !bool {
    if (gpu.backend != .hip) return false;
    const p = plugin orelse return false;
    const call = plan(ls, x, ldx, ws, outs, os, rows) orelse {
        if (!p.refused.swap(true, .monotonic)) std.log.info("dsv41: shared gate/up v1: incompatible prefill shape; using separate GEMMs", .{});
        return false;
    };
    const suhs = [2]u64{ ls[0].suh, ls[1].suh };
    const xhs = [2]u64{ call.args.proj[0].xh, call.args.proj[1].xh };
    if (k.rot_in_batch != null) {
        try pf.rotInBatch(k, stream, &.{ x, x }, .bf16, &.{ ldx, ldx }, &suhs, &xhs, &.{ ls[0].k, ls[1].k }, rows);
    } else {
        for (suhs, xhs) |suh, xh| try pf.rotIn(k, stream, x, .bf16, ldx, suh, xh, rows, ls[0].k);
    }
    var ka: gpu.Args = .{};
    ka.add(call.args);
    try gpu.launch.launchExternal(p.kernels[specialization(ls[0].k2).?][call.tile], .{ .grid = .{ .x = call.blocks }, .block = .{ .x = threads } }, stream, &ka);
    if (!p.used.swap(true, .monotonic)) std.log.info("dsv41: shared gate/up v1 submitted (rows={d}, K2={d}, bm={d})", .{ rows, ls[0].k2, bms[call.tile] });
    return true;
}

test "shared gate/up v1 stays off or falls back before touching HIP when module is missing or wrong arch" {
    if (gpu.backend != .hip) return;
    const a = std.testing.allocator;
    const io = std.testing.io;
    const d: *const gpu.Driver = undefined;
    const cwd = try std.process.currentPathAlloc(io, a);
    defer a.free(cwd);
    const missing = try std.fs.path.join(a, &.{ cwd, ".missing-shared-gu-v1-fixture.hsaco" });
    defer a.free(missing);
    try std.testing.expect((try Plugin.open(a, io, d, arch, "0", missing)) == null);
    try std.testing.expect((try Plugin.open(a, io, d, arch, "", missing)) == null);
    try std.testing.expect((try Plugin.open(a, io, d, arch, "1", missing)) == null);
    try std.testing.expect((try Plugin.open(a, io, d, "gfx1201", "1", missing)) == null);
}
