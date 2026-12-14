//! Optional gfx1151 job placement. This host ABI has no kernel or weight dependencies.
const std = @import("std");
const gpu = @import("gpu");
const name = "dsv41_strix_moe_tail_v1";
const arch = "gfx1151";
const threads = 256;

const Args = extern struct {
    ids: u64,
    order: u64,
    jobs: u64,
    meta: u64,
    rows: u32,
    slots: u32,
    experts: u32,
    max_jobs: u32,
};

pub const Plugin = struct {
    module: gpu.Module,
    place: gpu.Function,

    pub fn fromEnv(a: std.mem.Allocator, io: std.Io, driver: *const gpu.Driver, device: []const u8) !?Plugin {
        const flag = std.c.getenv("TF_DS_STRIX_MOE_TAIL") orelse return null;
        if (!std.mem.eql(u8, std.mem.span(flag), "1")) return null;
        const path = std.c.getenv("TF_DS_STRIX_MOE_TAIL_MODULE") orelse return error.MissingMoeTailModule;
        return try load(a, io, driver, device, std.mem.span(path));
    }

    fn load(a: std.mem.Allocator, io: std.Io, driver: *const gpu.Driver, device: []const u8, path: []const u8) !Plugin {
        if (!std.mem.eql(u8, device, arch)) return error.UnsupportedArch;
        if (!std.fs.path.isAbsolute(path)) return error.ModuleNeedsAbsolutePath;
        const image = try std.Io.Dir.cwd().readFileAllocOptions(io, path, a, .limited(16 << 20), .@"16", null);
        defer a.free(image);
        try gpu.checkImage(image, arch);
        var arena = std.heap.ArenaAllocator.init(a);
        defer arena.deinit();
        const object = try gpu.hsaco.parse(arena.allocator(), image);
        const meta = object.find(name) orelse return error.MissingKernel;
        const fields = meta.explicit();
        if (meta.wave != 32 or meta.max_flat_workgroup_size != threads or meta.lds_static > 65536 or meta.dynamic_stack or
            meta.kernarg_size < @sizeOf(Args) or fields.len != 1 or fields[0].offset != 0 or fields[0].size != @sizeOf(Args) or
            !std.mem.eql(u8, fields[0].kind, "by_value")) return error.ModuleAbiMismatch;
        var module = try gpu.Module.load(driver, image);
        errdefer module.unload();
        const f = try module.function(name);
        std.log.info("dsv41: loaded external MoE placement v1: {s}", .{path});
        return .{ .module = module, .place = f };
    }
};

/// Replace only placement; both scans and the sorted-order scratch stay on the caller's compute FIFO.
pub fn dispatch(f: ?gpu.Function, s: gpu.Stream, p: anytype) !bool {
    if (gpu.backend != .hip) return false;
    const kernel = f orelse return false;
    if (p.nmax != 64 or p.r < 64 or p.r > 2048 or p.d != 5120 or p.i != 1152 or
        !((p.e == 384 and p.slots == 6) or (p.e == 385 and (p.slots == 6 or p.slots == 7)))) return false;
    var args: gpu.Args = .{};
    args.add(Args{ .ids = p.ids, .order = p.order, .jobs = p.jobs, .meta = p.meta, .rows = p.r, .slots = p.slots, .experts = p.e, .max_jobs = p.maxjobs });
    try gpu.launch.launchExternal(kernel, .{ .grid = .{ .x = (p.e + 7) / 8 }, .block = .{ .x = threads } }, s, &args);
    return true;
}
test "external placement uses the caller FIFO for compacted, fused-table and seven-slot TP2 prompts" {
    if (gpu.backend != .hip) return;
    const ex = @import("exl3_experts.zig");
    const Mock = struct {
        var log: [4]usize = undefined;
        var n: usize = 0;
        var args: Args = undefined;
        var blocks: u32 = 0;
        fn submit(handle: gpu.abi.Function, gx: c_uint, _: c_uint, _: c_uint, bx: c_uint, _: c_uint, _: c_uint, _: c_uint, stream: gpu.abi.Stream, params: gpu.abi.Params, _: gpu.abi.Params) callconv(.c) gpu.abi.Result {
            if (@intFromPtr(stream) != 0xabc) return 1;
            log[n] = @intFromPtr(handle);
            n += 1;
            if (@intFromPtr(handle) == 5) {
                if (bx != 256) return 1;
                const p: *const Args = @ptrCast(@alignCast(params.?[0].?));
                args = p.*;
                blocks = gx;
            }
            return 0;
        }
        fn fake(driver: *const gpu.Driver, id: usize) gpu.Function {
            return .{ .d = driver, .handle = @ptrFromInt(id) };
        }
    };
    var driver: gpu.Driver = undefined;
    driver.api.hipModuleLaunchKernel = Mock.submit;
    const s = gpu.Stream{ .d = &driver, .handle = @ptrFromInt(0xabc) };
    var pf = ex.Pf{ .count = Mock.fake(&driver, 1), .place = Mock.fake(&driver, 2), .rot = Mock.fake(&driver, 3), .combine = Mock.fake(&driver, 4) };
    var p = std.mem.zeroes(ex.PfArgs);
    p.r = 2048;
    p.d = 5120;
    p.i = 1152;
    p.nmax = 64;
    p.ids = 101;
    p.order = 102;
    p.jobs = 103;
    p.meta = 104;
    for ([_][2]u32{ .{ 384, 6 }, .{ 385, 6 }, .{ 385, 7 } }) |shape| {
        p.e = shape[0];
        p.slots = shape[1];
        p.maxjobs = p.r * p.slots / 64 + p.e;
        const plan = ex.PfPlan{ .args = p, .nm = 0, .grids = .{ 1, (p.e + 7) / 8, p.r * p.slots, 8192 } };
        for ([_]bool{ false, true }) |enabled| {
            pf.external_place = if (enabled) Mock.fake(&driver, 5) else null;
            Mock.n = 0;
            try ex.promptPf(&pf, s, plan);
            try std.testing.expectEqualSlices(usize, &.{ 1, if (enabled) @as(usize, 5) else 2, 3, 4 }, Mock.log[0..Mock.n]);
            if (enabled) {
                try std.testing.expectEqual((p.e + 7) / 8, Mock.blocks);
                try std.testing.expectEqual(Args{ .ids = 101, .order = 102, .jobs = 103, .meta = 104, .rows = 2048, .slots = p.slots, .experts = p.e, .max_jobs = p.maxjobs }, Mock.args);
            }
        }
    }
    p.nmax = 128;
    try std.testing.expect(!try dispatch(pf.external_place, s, p));
}
