//! Optional HIP code object for already-rotated target round projections.
const std = @import("std");
const gpu = @import("gpu");

const arch = "gfx1151";
const symbols = [2][2][:0]const u8{
    .{ "dsv41_dense_verify_v2_k8_w4", "dsv41_dense_verify_v2_k8_w8" },
    .{ "dsv41_dense_verify_v2_k10_w4", "dsv41_dense_verify_v2_k10_w8" },
};
// v2 requires distinct entry points so the old two-bank object cannot be selected.
// The grouped-linear wire ABI is unchanged from v1 and P12.
const kernarg_bytes = 1424;

pub const Plugin = struct {
    module: gpu.Module,
    kernels: [2][2]?gpu.Function = @splat(@splat(null)),
    submitted_rows: std.atomic.Value(u32) = .init(0),

    /// Resolve once per model, outside graph capture, on the follower's current context.
    pub fn fromEnv(a: std.mem.Allocator, io: std.Io, d: *const gpu.Driver, device_arch: []const u8, rank: u32, world: u32) !?Plugin {
        if (gpu.backend != .hip or rank != 1 or world != 2) return null;
        const flag = if (std.c.getenv("TF_DS_STRIX_DENSE_VERIFY")) |v| std.mem.span(v) else "";
        const path = if (std.c.getenv("TF_DS_STRIX_DENSE_VERIFY_MODULE")) |v| std.mem.span(v) else "";
        return open(a, io, d, device_arch, flag, path);
    }

    fn open(a: std.mem.Allocator, io: std.Io, d: *const gpu.Driver, device_arch: []const u8, flag: []const u8, path: []const u8) !?Plugin {
        if (!std.mem.eql(u8, flag, "1")) return null;
        return openPath(a, io, d, device_arch, path) catch |err| switch (err) {
            error.DeviceFault, error.GpuFailed, error.OutOfDeviceMemory => return err,
            else => {
                std.log.warn("dsv41: dense verify v2 unavailable ({t}); using native glinear", .{err});
                return null;
            },
        };
    }

    fn openPath(a: std.mem.Allocator, io: std.Io, d: *const gpu.Driver, device_arch: []const u8, path: []const u8) !Plugin {
        if (!std.mem.eql(u8, device_arch, arch)) return error.UnsupportedArch;
        if (!std.fs.path.isAbsolute(path)) return error.ModuleNeedsAbsolutePath;
        const image = try std.Io.Dir.cwd().readFileAllocOptions(io, path, a, .limited(16 << 20), .@"16", null);
        defer a.free(image);
        // Trusted operator-selected object; reject foreign ISA and mismatched explicit ABI before HIP sees it.
        try gpu.checkImage(image, arch);
        if (std.mem.readInt(u64, image[40..48], .little) >= image.len) return error.NoKernelImage;
        var parse_mem: std.heap.ArenaAllocator = .init(a);
        defer parse_mem.deinit();
        const object = try gpu.hsaco.parse(parse_mem.allocator(), image);
        for (symbols) |pair| for (pair, 0..) |sym, i| {
            const meta = object.find(sym) orelse return error.MissingKernel;
            const args = meta.explicit();
            const threads: u32 = if (i == 0) 128 else 256;
            const dynamic_lds = threads * 128;
            if (meta.wave != 32 or meta.max_flat_workgroup_size != threads or meta.lds_static > 65536 - dynamic_lds or meta.dynamic_stack or
                meta.kernarg_size < kernarg_bytes or args.len != 1 or args[0].offset != 0 or args[0].size != kernarg_bytes or
                !std.mem.eql(u8, args[0].kind, "by_value")) return error.ModuleAbiMismatch;
        };
        var p: Plugin = .{ .module = try gpu.Module.load(d, image) };
        errdefer p.module.unload();
        for (symbols, &p.kernels) |pair, *kernels| for (pair, kernels) |sym, *f| {
            f.* = try p.module.function(sym);
        };
        std.log.info("dsv41: rank1 loaded dense verify v2 module {s}", .{path});
        return p;
    }

    pub fn select(p: *const Plugin, s: gpu.Stream, k2: u32, wk: u32, rows: usize) ?gpu.Function {
        if (gpu.backend != .hip or rows < 3 or rows > 16 or s.d != p.module.d) return null;
        const bits: usize = switch (k2) {
            8 => 0,
            10 => 1,
            else => return null,
        };
        const wave: usize = switch (wk) {
            4 => 0,
            8 => 1,
            else => return null,
        };
        return p.kernels[bits][wave];
    }

    pub fn submit(p: *Plugin, f: gpu.Function, cfg: gpu.Config, s: gpu.Stream, args: *gpu.Args, rows: usize) !void {
        if (gpu.backend != .hip) return error.Unsupported;
        try cfg.validate();
        if (!cfg.plain()) return error.Unsupported;
        std.debug.assert(args.count == 1 and args.sizes[0] == kernarg_bytes);
        // The kit hook continues to verify native launches. This module has its own v2 metadata check.
        gpu.launch.count += 1;
        try f.d.check(f.d.api.hipModuleLaunchKernel(f.handle, cfg.grid.x, 1, 1, cfg.block.x, 1, 1, cfg.shared, s.handle, args.pointers(), null), "hipModuleLaunchKernel (dense verify v2)");
        const bit = @as(u32, 1) << @as(u5, @intCast(rows));
        if (p.submitted_rows.fetchOr(bit, .monotonic) & bit == 0)
            std.log.info("dsv41: rank1 dense verify v2 submitted (rows={d}; eager or capture)", .{rows});
    }
};

test "dense verify v2 off, missing and foreign architecture fall back before HIP" {
    if (gpu.backend != .hip) return;
    const a = std.testing.allocator;
    const io = std.testing.io;
    const never: gpu.Driver = undefined;
    const path = "/nonexistent/dsv41-dense-verify-v2-gfx1151.hsaco";
    try std.testing.expect((try Plugin.open(a, io, &never, arch, "", path)) == null);
    try std.testing.expect((try Plugin.open(a, io, &never, arch, "0", path)) == null);
    try std.testing.expect((try Plugin.open(a, io, &never, arch, "1", "")) == null);
    try std.testing.expect((try Plugin.open(a, io, &never, arch, "1", path)) == null);
    try std.testing.expect((try Plugin.open(a, io, &never, "gfx1201", "1", path)) == null);
    try std.testing.expect((try Plugin.fromEnv(a, io, &never, arch, 0, 2)) == null);
    try std.testing.expect((try Plugin.fromEnv(a, io, &never, arch, 1, 4)) == null);
}

test "dense verify v2 rejects the previous production ELF before HIP" {
    if (gpu.backend != .hip) return;
    const path = std.mem.span(std.c.getenv("TEST_DENSE_VERIFY_V1_HSACO") orelse return error.SkipZigTest);
    const never: gpu.Driver = undefined;
    try std.testing.expectError(error.MissingKernel, Plugin.openPath(std.testing.allocator, std.testing.io, &never, arch, path));
}
