//! Optional JM Round 3 attention; the stock aux kit and its strict launch hook stay bound.
const std = @import("std");
const gpu = @import("gpu");
const AttnArgs = @import("tri_aux.zig").AttnArgs;

const arch = "gfx1151";
const symbol: [:0]const u8 = "tf_ds_aux_sparse_attn_r3_v1_h32_d512";
const threads = 256;

fn matchesTarget(target: []const u8) bool {
    const base = target[0 .. std.mem.indexOfScalar(u8, target, ':') orelse target.len];
    return std.mem.eql(u8, base, "amdgcn-amd-amdhsa--" ++ arch) or
        std.mem.eql(u8, base, "amdgcn-amd-amdhsa-unknown-" ++ arch);
}

pub const Plugin = struct {
    module: gpu.Module,
    function: gpu.Function,

    pub fn fromEnv(a: std.mem.Allocator, io: std.Io, d: *const gpu.Driver, device_arch: []const u8) !?Plugin {
        if (gpu.backend != .hip) return null;
        const flag = std.c.getenv("TF_DS_R3_AUX") orelse return null;
        if (!std.mem.eql(u8, std.mem.span(flag), "1")) return null;
        const file = std.c.getenv("TF_DS_R3_AUX_MODULE") orelse return error.ModuleNeedsAbsolutePath;
        const path = std.mem.span(file);
        if (!std.mem.eql(u8, device_arch, arch)) return error.UnsupportedArch;
        if (!std.fs.path.isAbsolute(path)) return error.ModuleNeedsAbsolutePath;
        const image = try std.Io.Dir.cwd().readFileAllocOptions(io, path, a, .limited(16 << 20), .@"16", null);
        defer a.free(image);
        try gpu.checkImage(image, arch);
        const shoff = std.mem.readInt(u64, image[40..48], .little);
        const stride = std.mem.readInt(u16, image[58..60], .little);
        const sections = std.mem.readInt(u16, image[60..62], .little);
        if (shoff > image.len or stride != 64 or @as(usize, sections) * 64 > image.len - shoff) return error.NoKernelImage;
        var scratch = std.heap.ArenaAllocator.init(a);
        defer scratch.deinit();
        const object = try gpu.hsaco.parse(scratch.allocator(), image);
        const meta = object.find(symbol) orelse return error.MissingKernel;
        const args = meta.explicit();
        if (!matchesTarget(object.target) or !std.mem.eql(u8, meta.symbol, symbol ++ ".kd") or
            meta.wave != 32 or meta.max_flat_workgroup_size != threads or meta.lds_static > 65536 or meta.dynamic_stack or
            meta.kernarg_size < @sizeOf(AttnArgs) or args.len != 1 or args[0].offset != 0 or
            args[0].size != @sizeOf(AttnArgs) or !std.mem.eql(u8, args[0].kind, "by_value")) return error.ModuleAbiMismatch;
        for (meta.args[1..]) |arg| if (!arg.hidden()) return error.ModuleAbiMismatch;
        var module = try gpu.Module.load(d, image);
        errdefer module.unload();
        const function = try module.function(symbol);
        std.log.info("dsv41: loaded Round 3 aux attention module {s}", .{path});
        return .{ .module = module, .function = function };
    }

    /// Called only inside the existing H32/D512/W128 aux eligibility gate, on its original grid.
    /// Once selected, submission failure propagates; never submit stock as a retry.
    pub fn submit(p: *const Plugin, stream: gpu.Stream, grid: [3]u32, call: AttnArgs) !void {
        if (gpu.backend != .hip) return error.Unsupported;
        const d = p.module.d;
        if (stream.d != d) return error.Invalid;
        const cfg: gpu.Config = .{ .grid = .{ .x = grid[0], .y = grid[1], .z = grid[2] }, .block = .{ .x = threads } };
        try cfg.validate();
        var args: gpu.Args = .{};
        args.add(call);
        gpu.launch.count += 1;
        try d.check(d.api.hipModuleLaunchKernel(p.function.handle, grid[0], grid[1], grid[2], threads, 1, 1, 0, stream.handle, args.pointers(), null), "hipModuleLaunchKernel (Round 3 aux attention)");
    }
};
