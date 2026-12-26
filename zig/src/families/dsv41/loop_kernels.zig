//! Optional loop code object. It does not participate in the installed kit's manifest or strict launch hook.
const std = @import("std");
const gpu = @import("gpu");

pub const Entry = enum {
    workspace_entry_prep,
    workspace_entry_mix,
    cd,
    bf16_to_f32_strided,
    lora_add_bf16,
    add_f32,
    swiglu_limit,
    zero_slot_wt,
    drop_slot,
    lora_r16_add2_f32,
    lora_r16_dual_bf16,

    fn symbol(comptime self: Entry) [:0]const u8 {
        return "tf_ds_loop_" ++ @tagName(self) ++ "_v1";
    }

    fn threads(self: Entry) u32 {
        return switch (self) {
            .lora_r16_add2_f32, .lora_r16_dual_bf16 => 128,
            else => 256,
        };
    }

    // p = device pointer, q = 64-bit scalar, i/f = 32-bit scalar. Order is the HIP entry signature.
    fn params(self: Entry) []const u8 {
        return switch (self) {
            .workspace_entry_prep => "ppppif",
            .workspace_entry_mix => "ppppppqii",
            .cd => "pppiff",
            .bf16_to_f32_strided, .lora_add_bf16 => "pqpii",
            .add_f32 => "ppq",
            .swiglu_limit => "pppqf",
            .zero_slot_wt => "piii",
            .drop_slot => "ppiii",
            .lora_r16_add2_f32 => "ppppii",
            .lora_r16_dual_bf16 => "pppippiii",
        };
    }

    fn validate(self: Entry, meta: gpu.hsaco.Kernel) !void {
        if (meta.wave != 32 or meta.max_flat_workgroup_size != self.threads() or
            meta.lds_static > 65536 or meta.dynamic_stack) return error.LoopModuleAbiMismatch;
        const args = meta.explicit();
        const layout = self.params();
        if (args.len != layout.len) return error.LoopModuleAbiMismatch;
        var end: u32 = 0;
        for (args, layout) |arg, ty| {
            const size: u32 = if (ty == 'p' or ty == 'q') 8 else 4;
            const kind = if (ty == 'p') "global_buffer" else "by_value";
            const offset = std.mem.alignForward(u32, end, size);
            if (arg.offset != offset or arg.size != size or !std.mem.eql(u8, arg.kind, kind))
                return error.LoopModuleAbiMismatch;
            end = offset + size;
        }
        if (meta.kernarg_size < end) return error.LoopModuleAbiMismatch;
        for (meta.args[args.len..]) |arg| if (!arg.hidden()) return error.LoopModuleAbiMismatch;
    }
};

/// The caller owns this snapshot from the rank handshake through Module.load.
pub const Image = []align(16) const u8;

pub fn readImage(a: std.mem.Allocator, io: std.Io, path: []const u8) !Image {
    if (!std.fs.path.isAbsolute(path)) return error.ModuleNeedsAbsolutePath;
    return std.Io.Dir.cwd().readFileAllocOptions(io, path, a, .limited(16 << 20), .@"16", null);
}

pub const Module = struct {
    module: gpu.Module,
    functions: std.EnumArray(Entry, gpu.Function),

    pub fn load(a: std.mem.Allocator, d: *const gpu.Driver, arch: []const u8, image: Image) !Module {
        if (!std.mem.eql(u8, arch, "gfx1151")) return error.UnsupportedArch;
        try gpu.checkImage(image, arch);
        if (std.mem.readInt(u64, image[40..48], .little) >= image.len) return error.NoKernelImage;
        var arena = std.heap.ArenaAllocator.init(a);
        defer arena.deinit();
        const object = try gpu.hsaco.parse(arena.allocator(), image);
        inline for (std.enums.values(Entry)) |entry| {
            try entry.validate(object.find(entry.symbol()) orelse return error.MissingKernel);
        }
        var module = try gpu.Module.load(d, image);
        errdefer module.unload();
        var result: Module = .{ .module = module, .functions = undefined };
        inline for (std.enums.values(Entry)) |entry| result.functions.set(entry, try module.function(entry.symbol()));
        return result;
    }

    pub fn unload(m: *Module) void {
        m.module.unload();
    }

    pub fn submit(m: *const Module, entry: Entry, s: gpu.Stream, grid: u32, args: *gpu.Args) !void {
        const f = m.functions.get(entry);
        const cfg: gpu.launch.Config = .{ .grid = .{ .x = grid }, .block = .{ .x = entry.threads() } };
        try cfg.validate();
        // Only these prevalidated entries bypass the installed kit hook, which rejects unknown functions.
        gpu.launch.count += 1;
        try f.d.check(f.d.api.hipModuleLaunchKernel(f.handle, grid, 1, 1, cfg.block.x, 1, 1, 0, s.handle, args.pointers(), null), "hipModuleLaunchKernel (DSV41 loop)");
    }
};
