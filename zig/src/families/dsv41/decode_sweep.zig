//! Optional external mixed-K2 decode gate/up. No dependency on the stock kit or another optional module.
const std = @import("std");
const gpu = @import("gpu");

// Neutral v1 wire layout: device addresses, not HIP host pointers.
pub const Args = extern struct {
    xg: u64,
    xu: u64,
    gate_ptr: u64,
    up_ptr: u64,
    gate_k2: u64,
    up_k2: u64,
    ids: u64,
    count: u64,
    members: u64,
    partials: u64,
    svh_g: u64,
    svh_u: u64,
    suh_d: u64,
    xd: u64,
    cnt: u64,
    ready: u64,
    ready_cnt: u64,
    epoch: u64,
    rows: i32,
    slots: i32,
    limit: f32,
    reserved: u32 = 0,
};
comptime {
    std.debug.assert(@sizeOf(Args) == 160 and @alignOf(Args) == 8);
    for (@typeInfo(Args).@"struct".field_names, 0..) |field, i| {
        std.debug.assert(@offsetOf(Args, field) == if (i < 18) i * 8 else 144 + (i - 18) * 4);
    }
}

const threads = 128;
const arch = "gfx1151";
// v2 changes the dispatch geometry, not the 160-byte wire layout. Never bind the old v1 sweep to this grid.
const symbol = "dsv41_decode_sweep_v2_k2_10";

pub const Plugin = struct {
    module: gpu.Module,
    kernel: gpu.Function,
    submitted_rows: std.atomic.Value(u32) = .init(0),

    /// Call before serving/capture, in the context already active for this rank. Identity is fixed until Model.close.
    pub fn fromEnv(a: std.mem.Allocator, io: std.Io, d: *const gpu.Driver, device_arch: []const u8, rank: usize, world: usize) !?Plugin {
        if (gpu.backend != .hip or rank != 1 or world != 2) return null;
        const flag = if (std.c.getenv("TF_DS_DECODE_SWEEP")) |v| std.mem.span(v) else "";
        if (!std.mem.eql(u8, flag, "1")) return null;
        const path = if (std.c.getenv("TF_DS_DECODE_SWEEP_MODULE")) |v| std.mem.span(v) else "";
        return open(a, io, d, device_arch, flag, path);
    }

    fn open(a: std.mem.Allocator, io: std.Io, d: *const gpu.Driver, device_arch: []const u8, flag: []const u8, path: []const u8) !?Plugin {
        if (!std.mem.eql(u8, flag, "1")) return null;
        return openPath(a, io, d, device_arch, path) catch |err| switch (err) {
            error.DeviceFault, error.GpuFailed, error.OutOfDeviceMemory => return err,
            else => {
                std.log.warn("dsv41: decode sweep v2 unavailable ({t}); using native gate/up", .{err});
                return null;
            },
        };
    }

    fn openPath(a: std.mem.Allocator, io: std.Io, d: *const gpu.Driver, device_arch: []const u8, path: []const u8) !Plugin {
        if (!std.mem.eql(u8, device_arch, arch)) return error.UnsupportedArch;
        if (!std.fs.path.isAbsolute(path)) return error.ModuleNeedsAbsolutePath;
        const image = try std.Io.Dir.cwd().readFileAllocOptions(io, path, a, .limited(16 << 20), .@"16", null);
        defer a.free(image);
        // The operator selects a trusted executable artifact. Verify the ELF and explicit kernarg metadata before load.
        try gpu.checkImage(image, arch);
        if (std.mem.readInt(u64, image[40..48], .little) >= image.len) return error.NoKernelImage;
        var parse_mem: std.heap.ArenaAllocator = .init(a);
        defer parse_mem.deinit();
        const object = try gpu.hsaco.parse(parse_mem.allocator(), image);
        const meta = object.find(symbol) orelse return error.MissingKernel;
        const args = meta.explicit();
        if (meta.wave != 32 or meta.max_flat_workgroup_size != threads or meta.lds_static > 65536 or meta.dynamic_stack or
            meta.kernarg_size < @sizeOf(Args) or args.len != 1 or args[0].offset != 0 or args[0].size != @sizeOf(Args) or
            !std.mem.eql(u8, args[0].kind, "by_value")) return error.ModuleAbiMismatch;
        var module = try gpu.Module.load(d, image);
        errdefer module.unload();
        const kernel = try module.function(symbol);
        std.log.info("dsv41: rank1 loaded decode sweep v2 mixed K2 module {s}", .{path});
        return .{ .module = module, .kernel = kernel };
    }

    /// Substitute only the native [2,10] template. The dedicated [8,8] template always stays native.
    pub fn select(p: *const Plugin, s: gpu.Stream, native: gpu.Config, k2: [2]u32, k: usize, n: usize, experts: usize, rows: usize, slots: usize) ?gpu.Function {
        if (gpu.backend != .hip) return null;
        if (s.d != p.module.d or !native.plain() or native.shared != 0 or native.block.x != threads or
            native.block.y != 1 or native.block.z != 1 or native.grid.y != 9 or native.grid.z != 8 or
            k != 5120 or n != 1152 or (experts != 384 and experts != 385) or
            (rows != 1 and rows != 3 and rows != 6) or (slots != 6 and slots != 7) or
            native.grid.x != @min(rows * slots, experts)) return null;
        if (k2[0] == 8 and k2[1] == 8) return null;
        if (k2[0] >= 2 and k2[0] <= k2[1] and k2[1] <= 10) return p.kernel;
        return null;
    }

    pub fn submit(p: *Plugin, f: gpu.Function, s: gpu.Stream, native: gpu.Config, call: Args) !void {
        if (gpu.backend != .hip) return error.Unsupported;
        var args: gpu.Args = .{};
        args.add(call);
        // The stock launch hook checks built-in kit functions only. This entry was checked against its ELF above.
        // Same driver and stream; never retry a selected launch (including graph capture errors).
        gpu.launch.count += 1;
        try f.d.check(f.d.api.hipModuleLaunchKernel(f.handle, native.grid.x, native.grid.y, native.grid.z, threads, 1, 1, 0, s.handle, args.pointers(), null), "hipModuleLaunchKernel (decode sweep v2)");
        const bit = @as(u32, 1) << @as(u5, @intCast(call.rows));
        if (p.submitted_rows.fetchOr(bit, .monotonic) & bit == 0)
            std.log.info("dsv41: rank1 decode sweep v2 mixed K2 submitted (rows={d}; eager or capture)", .{call.rows});
    }
};

test "decode sweep v1 refuses off, missing and foreign architecture before HIP" {
    if (gpu.backend != .hip) return;
    const a = std.testing.allocator;
    const io = std.testing.io;
    const d: gpu.Driver = undefined; // must not be called
    const missing = "/nonexistent/dsv41-decode-sweep-v2-gfx1151.hsaco";
    try std.testing.expect((try Plugin.open(a, io, &d, arch, "", missing)) == null);
    try std.testing.expect((try Plugin.open(a, io, &d, arch, "0", missing)) == null);
    try std.testing.expect((try Plugin.open(a, io, &d, arch, "1", missing)) == null);
    try std.testing.expect((try Plugin.open(a, io, &d, "gfx1201", "1", missing)) == null);
    try std.testing.expect((try Plugin.fromEnv(a, io, &d, arch, 0, 2)) == null);
    try std.testing.expect((try Plugin.fromEnv(a, io, &d, arch, 1, 4)) == null);
}

test "decode sweep v1 object cannot bind to the v2 launch contract" {
    if (gpu.backend != .hip) return;
    const a = std.testing.allocator;
    const io = std.testing.io;
    const legacy_path = if (std.c.getenv("TF_TEST_DECODE_SWEEP_V1_HSACO")) |v| std.mem.span(v) else return error.SkipZigTest;
    var driver: gpu.Driver = undefined;
    driver.api.hipModuleLoadData = struct {
        fn refuse(_: *gpu.abi.Module, _: ?*const anyopaque) callconv(.c) gpu.abi.Result {
            return gpu.abi.error_not_ready;
        }
    }.refuse;
    try std.testing.expectError(error.MissingKernel, Plugin.openPath(a, io, &driver, arch, legacy_path));
}
