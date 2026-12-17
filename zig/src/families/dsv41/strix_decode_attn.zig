//! Optional raw HIP module. Only the existing P12 by-value attention wire layout crosses this boundary.
const std = @import("std");
const gpu = @import("gpu");
const AttnArgs = @import("tri_aux.zig").AttnArgs;

const arch = "gfx1151";
const symbol: [:0]const u8 = "dsv41_strix_decode_attn_v1_h32_d512";
const threads = 256;
const splits = 8;
const ring_packed_based = 1 | 2 | 4 | 16;

fn matchesTarget(target: []const u8) bool {
    const tail = std.mem.cutPrefix(u8, target, "amdgcn-amd-amdhsa-") orelse return false;
    var parts = std.mem.splitScalar(u8, tail, '-');
    const env = parts.next().?;
    const cpu_features = parts.rest();
    const cpu = cpu_features[0 .. std.mem.indexOfScalar(u8, cpu_features, ':') orelse cpu_features.len];
    return (env.len == 0 or std.mem.eql(u8, env, "unknown")) and std.mem.eql(u8, cpu, arch);
}

test "strix decode attention v1 matches only equivalent metadata triples" {
    for ([_][]const u8{ "amdgcn-amd-amdhsa--gfx1151", "amdgcn-amd-amdhsa-unknown-gfx1151", "amdgcn-amd-amdhsa-unknown-gfx1151:xnack-" }) |target|
        try std.testing.expect(matchesTarget(target));
    for ([_][]const u8{ "amdgcn-amd-amdhsa-gnu-gfx1151", "amdgcn-amd-amdhsa-unknown-gfx1201", "amdgcn-amd-amdhsa--gfx11511", "amdgcn-amd-amdhsa-gfx1151", "amdgcn-amd-amdpal--gfx1151" }) |target|
        try std.testing.expect(!matchesTarget(target));
}

pub const Plugin = struct {
    module: gpu.Module,
    function: gpu.Function,
    used: std.atomic.Value(u32) = .init(0),

    pub fn fromEnv(a: std.mem.Allocator, io: std.Io, d: *const gpu.Driver, device_arch: []const u8) !?Plugin {
        if (gpu.backend != .hip) return null;
        const flag = if (std.c.getenv("TF_DS_STRIX_DECODE_ATTN")) |v| std.mem.span(v) else "";
        const path = if (std.c.getenv("TF_DS_STRIX_DECODE_ATTN_MODULE")) |v| std.mem.span(v) else "";
        return open(a, io, d, device_arch, flag, path);
    }

    pub fn open(a: std.mem.Allocator, io: std.Io, d: *const gpu.Driver, device_arch: []const u8, flag: []const u8, path: []const u8) !?Plugin {
        if (!std.mem.eql(u8, flag, "1")) return null;
        return openPath(a, io, d, device_arch, path) catch |err| switch (err) {
            error.DeviceFault, error.GpuFailed, error.OutOfDeviceMemory, error.OutOfMemory => return err,
            else => {
                std.log.warn("dsv41: strix decode attention v1 unavailable ({t}); retaining native attention", .{err});
                return null;
            },
        };
    }

    fn openPath(a: std.mem.Allocator, io: std.Io, d: *const gpu.Driver, device_arch: []const u8, path: []const u8) !Plugin {
        if (!std.mem.eql(u8, arch, device_arch)) return error.UnsupportedArch;
        if (!std.fs.path.isAbsolute(path)) return error.ModuleNeedsAbsolutePath;
        const image = try std.Io.Dir.cwd().readFileAllocOptions(io, path, a, .limited(16 << 20), .@"16", null);
        defer a.free(image);
        try gpu.checkImage(image, arch);
        const shoff = std.mem.readInt(u64, image[40..48], .little);
        const stride = std.mem.readInt(u16, image[58..60], .little);
        const sections = std.mem.readInt(u16, image[60..62], .little);
        if (shoff > image.len or stride != 64 or @as(usize, sections) * 64 > image.len - shoff) return error.NoKernelImage;
        var scratch: std.heap.ArenaAllocator = .init(a);
        defer scratch.deinit();
        const object = try gpu.hsaco.parse(scratch.allocator(), image);
        const meta = object.find(symbol) orelse return error.MissingKernel;
        const args = meta.explicit();
        if (!matchesTarget(object.target) or
            !std.mem.eql(u8, meta.symbol, symbol ++ ".kd") or
            meta.wave != 32 or meta.max_flat_workgroup_size != threads or meta.lds_static > 65536 or meta.dynamic_stack or
            meta.kernarg_size < @sizeOf(AttnArgs) or args.len != 1 or args[0].offset != 0 or args[0].size != @sizeOf(AttnArgs) or
            !std.mem.eql(u8, args[0].kind, "by_value")) return error.ModuleAbiMismatch;
        for (meta.args[1..]) |arg| if (!arg.hidden()) return error.ModuleAbiMismatch;
        var module = try gpu.Module.load(d, image);
        errdefer module.unload();
        const function = try module.function(symbol);
        std.log.info("dsv41: loaded strix decode attention v1 module {s}", .{path});
        return .{ .module = module, .function = function };
    }

    /// False means nothing was submitted. Never retry after selecting the external entry.
    pub fn tryRun(plugin: ?*Plugin, stream: gpu.Stream, call: AttnArgs) !bool {
        if (gpu.backend != .hip) return false;
        const p = plugin orelse return false;
        if (stream.d != p.module.d or call.flags != ring_packed_based or call.splits != splits or
            call.rows < 1 or call.rows > 16 or call.n_idx < 256 or call.n_idx > 512 or
            call.ring_size < 128 or call.comp == 0 or call.comp % 16 != 0 or call.csc == 0) return false;
        // Existing aux eligibility (H32/D512/W128) was checked by the producer. The module has
        // its own validated contract; leave the strict native kit hook intact for all other calls.
        const grid: u32 = @as(u32, @intCast(call.rows)) * splits;
        const cfg: gpu.Config = .{ .grid = .{ .x = grid }, .block = .{ .x = threads } };
        try cfg.validate();
        var args: gpu.Args = .{};
        args.add(call);
        const d = p.module.d;
        gpu.launch.count += 1;
        try d.check(d.api.hipModuleLaunchKernel(p.function.handle, grid, 1, 1, threads, 1, 1, 0, stream.handle, args.pointers(), null), "hipModuleLaunchKernel (strix decode attention v1)");
        const bit = @as(u32, 1) << @as(u5, @intCast(call.rows - 1));
        if (p.used.fetchOr(bit, .monotonic) & bit == 0) std.log.info("dsv41: strix decode attention v1 submitted (rows={d}, picks={d}; eager or capture)", .{ call.rows, call.n_idx });
        return true;
    }
};
