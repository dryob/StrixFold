//! CPU-only dispatch through sparseAttn, the real HIP facade and the translated kit ABI.
const std = @import("std");
const gpu = @import("gpu");
const attn = @import("tri_attn.zig");
const Tri = @import("tri.zig").Tri;
const Aux = @import("tri_aux.zig").Aux;
const AttnArgs = @import("tri_aux.zig").AttnArgs;
const Plugin = @import("strix_decode_attn.zig").Plugin;
const symbol = "dsv41_strix_decode_attn_v1_h32_d512";

comptime {
    const C = gpu.kernel_abi.tf_ds_aux_attn_args;
    std.debug.assert(@sizeOf(C) == 152 and @sizeOf(C) == @sizeOf(AttnArgs) and @alignOf(C) == @alignOf(AttnArgs));
    for (@typeInfo(AttnArgs).@"struct".field_names) |f| std.debug.assert(@offsetOf(C, f) == @offsetOf(AttnArgs, f));
}

const Fake = struct {
    var driver: gpu.Driver = undefined;
    var loads: usize = 0;
    var lookups: usize = 0;
    var unloads: usize = 0;
    var hooks: usize = 0;
    var entries: [4]usize = undefined;
    var submitted: usize = 0;
    var wire: AttnArgs = undefined;
    var merge: [12]u64 = undefined;
    var fail: bool = false;

    fn load(m: *gpu.abi.Module, data: ?*const anyopaque) callconv(.c) gpu.abi.Result {
        std.debug.assert(data != null);
        loads += 1;
        m.* = @ptrFromInt(0x40);
        return 0;
    }
    fn lookup(f: *gpu.abi.Function, m: gpu.abi.Module, name: [*:0]const u8) callconv(.c) gpu.abi.Result {
        std.debug.assert(@intFromPtr(m) == 0x40 and std.mem.eql(u8, std.mem.span(name), symbol));
        lookups += 1;
        f.* = @ptrFromInt(0x20);
        return 0;
    }
    fn unload(m: gpu.abi.Module) callconv(.c) gpu.abi.Result {
        std.debug.assert(@intFromPtr(m) == 0x40);
        unloads += 1;
        return 0;
    }
    fn before(f: gpu.Function, cfg: gpu.Config, args: *const gpu.Args) gpu.Error!void {
        switch (@intFromPtr(f.handle)) {
            0x10 => if (cfg.block.x != 256 or args.count != 1 or args.sizes[0] != 152) return error.Invalid,
            0x50 => if (cfg.block.x != 128 or args.count != 12) return error.Invalid,
            else => return error.Invalid,
        }
        hooks += 1;
    }
    fn launch(f: gpu.abi.Function, gx: c_uint, gy: c_uint, gz: c_uint, bx: c_uint, by: c_uint, bz: c_uint, shared: c_uint, s: gpu.abi.Stream, params: gpu.abi.Params, extra: gpu.abi.Params) callconv(.c) gpu.abi.Result {
        const id = @intFromPtr(f);
        entries[submitted] = id;
        submitted += 1;
        std.debug.assert(by == 1 and bz == 1 and shared == 0 and @intFromPtr(s) == 0x30 and extra == null);
        if (id == 0x50) {
            for (merge[0..10], 0..) |*p, i| p.* = @as(*const u64, @ptrCast(@alignCast(params.?[i].?))).*;
            merge[10] = @intCast(@as(*const i32, @ptrCast(@alignCast(params.?[10].?))).*);
            merge[11] = @as(*const u64, @ptrCast(@alignCast(params.?[11].?))).*;
            std.debug.assert(gx == merge[10] and gy == 32 and gz == 1 and bx == 128 and merge[11] == 0);
        } else {
            std.debug.assert(id == 0x10 or id == 0x20);
            wire = @as(*const AttnArgs, @ptrCast(@alignCast(params.?[0].?))).*;
            std.debug.assert(bx == 256 and gy == 1);
            if (id == 0x20) std.debug.assert(gx == wire.rows * 8 and gz == 1) else std.debug.assert(gx == wire.rows and gz == wire.splits);
        }
        return if (fail and id == 0x20) gpu.abi.error_not_ready else 0;
    }
    fn expect(ids: []const usize, n_hooks: usize) !void {
        try std.testing.expectEqualSlices(usize, ids, entries[0..submitted]);
        try std.testing.expectEqual(n_hooks, hooks);
        submitted = 0;
        hooks = 0;
    }
};

fn fixture(tmp: *std.testing.TmpDir, filename: []const u8, bytes: []const u8) ![:0]u8 {
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = filename, .data = bytes });
    return tmp.dir.realPathFileAlloc(std.testing.io, filename, std.testing.allocator);
}

test "strix decode attention v1 preflights and dispatches the native producer, retaining merge and no retry" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const good = std.mem.span(std.c.getenv("TEST_STRIX_DECODE_ATTN_HSACO") orelse return error.SkipZigTest);
    const bad_bytes = try std.Io.Dir.cwd().readFileAlloc(io, good, a, .limited(16 << 20));
    defer a.free(bad_bytes);
    // Change only the emitted explicit argument size, retaining the real target and ELF layout.
    const field = "\xa5.size\xcc\x98\xab.value_kind\xa8by_value";
    const at = std.mem.indexOf(u8, bad_bytes, field) orelse return error.UnexpectedFixture;
    bad_bytes[at + "\xa5.size\xcc".len] = 144;
    const bad_abi = try fixture(&tmp, "bad-abi.elf", bad_bytes);
    defer a.free(bad_abi);
    const bad_elf = try fixture(&tmp, "bad.elf", "not an ELF");
    defer a.free(bad_elf);
    const missing = try std.fmt.allocPrint(a, "{s}.absent", .{good});
    defer a.free(missing);

    Fake.driver.api.hipModuleLoadData = Fake.load;
    Fake.driver.api.hipModuleGetFunction = Fake.lookup;
    Fake.driver.api.hipModuleUnload = Fake.unload;
    Fake.driver.api.hipModuleLaunchKernel = Fake.launch;
    const old = gpu.launch.before;
    gpu.launch.before = Fake.before;
    defer gpu.launch.before = old;
    const d = &Fake.driver;
    const stream: gpu.Stream = .{ .d = d, .handle = @ptrFromInt(0x30) };
    const aux: Aux = .{ .attn = .{ .d = d, .handle = @ptrFromInt(0x10) } };
    var set: gpu.aot.Set = .{ .gpa = a, .variants = &.{}, .strict = true };
    var meta: gpu.manifest.Triton = .{ .@"fn" = "_sparse_attn_merge_rot2", .num_warps = 4, .params = &.{
        .{ .name = "PM", .type = "*fp32", .div16 = true },  .{ .name = "PL", .type = "*fp32", .div16 = true },
        .{ .name = "PO", .type = "*fp32", .div16 = true },  .{ .name = "SINK", .type = "*fp32", .div16 = true },
        .{ .name = "OUT", .type = "*bf16", .div16 = true }, .{ .name = "COS", .type = "*fp32", .div16 = true },
        .{ .name = "SIN", .type = "*fp32", .div16 = true }, .{ .name = "POS", .type = "*i64", .div16 = true },
        .{ .name = "SUH", .type = "*fp16", .div16 = true }, .{ .name = "XH", .type = "*fp16", .div16 = true },
        .{ .name = "rows", .type = "i32", .nospec = true },
    }, .hidden = &.{"scratch"} };
    defer meta.consts.map.deinit(a);
    for ([_]gpu.aot.Const{ gpu.aot.ci("H", 32), gpu.aot.ci("HD", 512), gpu.aot.ci("HB", 16), gpu.aot.ci("SPLITS", 8), gpu.aot.ci("RD", 64), gpu.aot.ci("GH", 4), gpu.aot.ci("DISCARD", 1), gpu.aot.ci("PDL", 1) }) |c| {
        try meta.consts.map.put(a, c.name, .{ .int = c.int });
    }
    var variants = [_]@typeInfo(@TypeOf(set.variants)).pointer.child{.{ .t = meta, .f = .{ .d = d, .handle = @ptrFromInt(0x50) }, .entry = 0, .wave = 32 }};
    set.variants = &variants;
    var t: Tri = .{ .stream = stream, .aux = &aux, .set = &set };
    const base: attn.Attn = .{
        .target_decode = true,
        .q = 0x100,
        .out = 0x200,
        .rows = 6,
        .h = 32,
        .hd = 512,
        .sink = 0x300,
        .wsrc = 0x400,
        .wsrc_rows = 176,
        .wlo = 0x500,
        .ring = true,
        .ring_rows = 176,
        .comp = .{ .fp4 = .{ .codes = 0x600, .scales = 0x700 } },
        .idx = 0x800,
        .n_idx = 512,
        .pos = 0x900,
        .wbase = 0xa00,
        .cbase = 0xb00,
        .scale = 0.044194173,
        .window = 128,
        .parts = .{ .pm = 0xc00, .pl = 0xd00, .po = 0xe00 },
        .rot = .{ .cos = 0xf00, .sin = 0x1000, .rd = 64, .suh = 0x1100, .xh = 0x1200, .gh = 4 },
    };
    for ([_]struct { flag: []const u8, arch: []const u8, path: []const u8 }{
        .{ .flag = "", .arch = "gfx1151", .path = good },     .{ .flag = "01", .arch = "gfx1151", .path = good },
        .{ .flag = "1", .arch = "gfx1201", .path = good },    .{ .flag = "1", .arch = "gfx1151", .path = "relative.elf" },
        .{ .flag = "1", .arch = "gfx1151", .path = missing }, .{ .flag = "1", .arch = "gfx1151", .path = bad_abi },
        .{ .flag = "1", .arch = "gfx1151", .path = bad_elf },
    }) |f| {
        try std.testing.expect((try Plugin.open(a, io, d, f.arch, f.flag, f.path)) == null);
        try attn.sparseAttn(t, base);
        try Fake.expect(&.{ 0x10, 0x50 }, 2);
    }
    try std.testing.expectEqual(@as(usize, 0), Fake.loads);
    var plugin = (try Plugin.open(a, io, d, "gfx1151", "1", good)).?;
    defer plugin.module.unload();
    try std.testing.expectEqual(@as(usize, 1), Fake.loads);
    try std.testing.expectEqual(@as(usize, 1), Fake.lookups);
    for ([_]usize{ 3, 6, 9, 15, 16 }) |rows| {
        var call = base;
        call.rows = rows;
        t.strix_decode_attn = null;
        try attn.sparseAttn(t, call);
        const native = Fake.wire;
        const native_merge = Fake.merge;
        try Fake.expect(&.{ 0x10, 0x50 }, 2);
        t.strix_decode_attn = &plugin;
        try attn.sparseAttn(t, call);
        try Fake.expect(&.{ 0x20, 0x50 }, 1);
        try std.testing.expectEqualSlices(u8, std.mem.asBytes(&native), std.mem.asBytes(&Fake.wire));
        try std.testing.expectEqual(native_merge, Fake.merge);
        try std.testing.expectEqual(@as(i32, 8), Fake.wire.splits);
        try std.testing.expectEqual(@as(u64, 0xa00), Fake.wire.rbase);
        try std.testing.expectEqual(@as(u64, 0xb00), Fake.wire.cbase);
        try std.testing.expectEqual(@as(u64, 0x1200), Fake.merge[9]);
    }
    var short = base;
    short.n_idx = 255;
    try attn.sparseAttn(t, short);
    try Fake.expect(&.{ 0x10, 0x50 }, 2);
    var window = base;
    window.comp = .none;
    try attn.sparseAttn(t, window);
    try Fake.expect(&.{ 0x10, 0x50 }, 2);
    var prompt = base;
    prompt.target_decode = false;
    try attn.sparseAttn(t, prompt); // small ring-prefill can also split
    try Fake.expect(&.{ 0x10, 0x50 }, 2);
    prompt.one_split = true;
    try attn.sparseAttn(t, prompt);
    try Fake.expect(&.{0x10}, 1);
    Fake.fail = true;
    defer Fake.fail = false;
    try std.testing.expectError(error.NotReady, attn.sparseAttn(t, base));
    try Fake.expect(&.{0x20}, 0);
}
