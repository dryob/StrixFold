//! Optional rank1 JM prefill module. The shared stock kit and the 04 decode module remain independent.
const std = @import("std");
const gpu = @import("gpu");
const Args = @import("exl3_experts.zig").PfArgs;
const names = [_][:0]const u8{ "tf_jm_gu_b2_v1_k4", "tf_jm_gu_b2_v1_k6", "tf_jm_gu_b2_v1_k8" };

pub const Plugin = struct {
    module: gpu.Module,
    gu: [names.len]gpu.Function,
    submitted: bool = false,

    pub fn fromEnv(a: std.mem.Allocator, io: std.Io, d: *const gpu.Driver, arch: []const u8) !?Plugin {
        const flag = std.c.getenv("TF_DS_JM_GU_B2") orelse return null;
        if (!std.mem.eql(u8, std.mem.span(flag), "1")) return null;
        const file = std.c.getenv("TF_DS_JM_GU_B2_MODULE") orelse return error.ModuleNeedsAbsolutePath;
        const path = std.mem.span(file);
        if (!std.mem.eql(u8, arch, "gfx1151")) return error.UnsupportedArch;
        if (!std.fs.path.isAbsolute(path)) return error.ModuleNeedsAbsolutePath;
        const image = try std.Io.Dir.cwd().readFileAllocOptions(io, path, a, .limited(16 << 20), .@"16", null);
        defer a.free(image);
        try gpu.checkImage(image, arch);
        if (std.mem.readInt(u64, image[40..48], .little) >= image.len) return error.NoKernelImage;
        var mem = std.heap.ArenaAllocator.init(a);
        defer mem.deinit();
        const object = try gpu.hsaco.parse(mem.allocator(), image);
        for (names) |name| {
            const meta = object.find(name) orelse return error.MissingKernel;
            const args = meta.explicit();
            if (meta.wave != 32 or meta.max_flat_workgroup_size != 256 or meta.lds_static > 65536 or meta.dynamic_stack or
                meta.kernarg_size < @sizeOf(Args) or args.len != 1 or args[0].offset != 0 or args[0].size != @sizeOf(Args) or
                !std.mem.eql(u8, args[0].kind, "by_value")) return error.ModuleAbiMismatch;
        }
        var module = try gpu.Module.load(d, image);
        errdefer module.unload();
        var result = Plugin{ .module = module, .gu = undefined };
        for (names, 0..) |name, i| result.gu[i] = try module.function(name);
        std.log.info("rank1 JM GU b2 loaded {s}", .{path});
        return result;
    }

    // Only RB=3,4 use two raw words. JM keeps KC2, the original job grid and
    // the native fallback for K2=10 where the windows need a third word.
    pub fn submit(p: *Plugin, stream: gpu.Stream, k2: u32, blocks: usize, call: Args) !bool {
        if (gpu.backend != .hip or call.nmax != 64 or call.d != 5120 or call.i != 1152 or k2 < 4 or k2 > 8 or k2 % 2 != 0) return false;
        const f = p.gu[(k2 - 4) / 2];
        var args: gpu.Args = .{};
        args.add(call);
        gpu.launch.count += 1;
        try f.d.check(f.d.api.hipModuleLaunchKernel(f.handle, @intCast(blocks), 1, 1, 256, 1, 1, 0, stream.handle, args.pointers(), null), "hipModuleLaunchKernel (JM GU b2)");
        if (!p.submitted) {
            p.submitted = true;
            std.log.info("rank1 JM GU b2 submitted rows={d} k2={d}", .{ call.r, k2 });
        }
        return true;
    }
};
