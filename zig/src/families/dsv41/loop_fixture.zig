//! Synthetic safetensors for loop.zig; the inventory is transcribed from the R5-A@300 headers.
const std = @import("std");

pub const manifest =
    \\{"core":[24,36],"coda":[36,37,38,39],"passes":3,"hidden":5120,"hc_mult":4,
    \\ "entry_rank":128,"lora_rank":16,"lora_scale":2.0,"control":false,"source":{"step":300}}
;

pub const control_manifest =
    \\{"format":"sushi-dsv41-loop-v1","core":[24,36],"coda":[36,37,38,39],"passes":3,
    \\ "entry_rank":128,"hidden":5120,"hc_mult":4,"lora_rank":16,"lora_scale":2.0,"control":true}
;

pub const v41_manifest =
    \\{"core":[24,36],"coda":[36,37],"passes":3,"hidden":5120,"hc_mult":4,
    \\ "entry_rank":128,"lora_rank":16,"lora_scale":2.0,"control":false,
    \\ "coda_lora_layers":2,"delta_rms_match":false}
;

pub const File = enum {
    entry,
    core,
    coda,

    pub fn path(file: File) []const u8 {
        return switch (file) {
            .entry => "entry.safetensors",
            .core => "core/adapter.safetensors",
            .coda => "coda/adapter.safetensors",
        };
    }
};

pub const Fault = enum { none, missing, shape, dtype, overlap };
const fault_tensor = "blocks.39.attn.linears.wo_a.g7.lora_b";

const pairs = [_]struct { []const u8, [2]usize, [2]usize }{
    .{ "attn.linears.wkv", .{ 5120, 16 }, .{ 16, 512 } },
    .{ "attn.linears.wo_b", .{ 8192, 16 }, .{ 16, 5120 } },
    .{ "attn.linears.wq_a", .{ 5120, 16 }, .{ 16, 1280 } },
    .{ "attn.linears.wq_b", .{ 1280, 16 }, .{ 16, 32768 } },
    .{ "ffn.shared_experts.w1", .{ 5120, 16 }, .{ 16, 2304 } },
    .{ "ffn.shared_experts.w2", .{ 2304, 16 }, .{ 16, 5120 } },
    .{ "ffn.shared_experts.w3", .{ 5120, 16 }, .{ 16, 2304 } },
    .{ "attn.linears.wo_a.g0", .{ 4096, 16 }, .{ 16, 1024 } },
    .{ "attn.linears.wo_a.g1", .{ 4096, 16 }, .{ 16, 1024 } },
    .{ "attn.linears.wo_a.g2", .{ 4096, 16 }, .{ 16, 1024 } },
    .{ "attn.linears.wo_a.g3", .{ 4096, 16 }, .{ 16, 1024 } },
    .{ "attn.linears.wo_a.g4", .{ 4096, 16 }, .{ 16, 1024 } },
    .{ "attn.linears.wo_a.g5", .{ 4096, 16 }, .{ 16, 1024 } },
    .{ "attn.linears.wo_a.g6", .{ 4096, 16 }, .{ 16, 1024 } },
    .{ "attn.linears.wo_a.g7", .{ 4096, 16 }, .{ 16, 1024 } },
};

const entry = [_]struct { []const u8, [2]usize }{
    .{ "a", .{ 10240, 128 } },
    .{ "b", .{ 128, 5120 } },
    .{ "gm", .{ 4, 5120 } },
    .{ "gs", .{ 4, 5120 } },
};

const Header = struct {
    text: std.ArrayList(u8) = .empty,
    offset: usize = 0,
    fault: Fault,

    fn add(h: *Header, a: std.mem.Allocator, name: []const u8, shape: [2]usize) !void {
        const fault = if (std.mem.eql(u8, name, fault_tensor)) h.fault else .none;
        if (fault == .missing) return;
        const dims = if (fault == .shape) [2]usize{ shape[1], shape[0] } else shape;
        const dtype = if (fault == .dtype) "I32" else "F32";
        const size = dims[0] * dims[1] * 4;
        const begin = if (fault == .overlap) h.offset - 4 else h.offset;
        const json = try std.fmt.allocPrint(a, "{s}\"{s}\":{{\"dtype\":\"{s}\",\"shape\":[{d},{d}],\"data_offsets\":[{d},{d}]}}", .{ if (h.offset == 0) "" else ",", name, dtype, dims[0], dims[1], begin, begin + size });
        defer a.free(json);
        try h.text.appendSlice(a, json);
        h.offset += size;
    }
};

/// The tensor fixtures and kernel parity tests use the same seeded values in [-1, -0.5] or [0.5, 1].
pub const seed: u32 = 0x5eed;

pub fn sample(state: *u32) f32 {
    state.* ^= state.* << 13;
    state.* ^= state.* >> 17;
    state.* ^= state.* << 5;
    return @bitCast((state.* & 0x807fffff) | 0x3f000000);
}

// A seeded periodic payload keeps full-size fixtures cheap while avoiding row-aligned repetitions.
fn pattern(file: File) [4093 * 4]u8 {
    var bytes: [4093 * 4]u8 = undefined;
    var state = seed + @as(u32, @backingInt(file));
    for (0..bytes.len / 4) |i| {
        std.mem.writeInt(u32, bytes[4 * i ..][0..4], @bitCast(sample(&state)), .little);
    }
    return bytes;
}

pub fn write(dir: std.Io.Dir, which: File, fault: Fault, header_only: bool, coda_end: usize) !void {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var h: Header = .{ .fault = fault };
    defer h.text.deinit(a);
    try h.text.append(a, '{');
    if (which == .entry) {
        for (1..3) |pass| for (entry) |e| {
            var name: [96]u8 = undefined;
            try h.add(a, try std.fmt.bufPrint(&name, "entry.p{d}.{s}", .{ pass, e[0] }), e[1]);
        };
    } else {
        const span: [2]usize = if (which == .core) .{ 24, 36 } else .{ 36, coda_end };
        for (span[0]..span[1]) |layer| for (pairs) |p| {
            var name: [96]u8 = undefined;
            try h.add(a, try std.fmt.bufPrint(&name, "blocks.{d}.{s}.lora_a", .{ layer, p[0] }), p[1]);
            try h.add(a, try std.fmt.bufPrint(&name, "blocks.{d}.{s}.lora_b", .{ layer, p[0] }), p[2]);
        };
    }
    try h.text.append(a, '}');
    while (h.text.items.len % 8 != 0) try h.text.append(a, ' ');
    var size: [8]u8 = undefined;
    std.mem.writeInt(u64, &size, h.text.items.len, .little);
    const f = try dir.createFile(io, which.path(), .{});
    defer f.close(io);
    try f.writePositionalAll(io, &size, 0);
    try f.writePositionalAll(io, h.text.items, size.len);
    const data_start = size.len + h.text.items.len;
    if (header_only) {
        try f.setLength(io, data_start + h.offset);
        return;
    }
    const bytes = pattern(which);
    var offset: usize = 0;
    while (offset < h.offset) : (offset += bytes.len) {
        try f.writePositionalAll(io, bytes[0..@min(bytes.len, h.offset - offset)], data_start + offset);
    }
}

pub fn setup(dir: std.Io.Dir, header_only: bool) !void {
    const io = std.testing.io;
    try dir.writeFile(io, .{ .sub_path = "loop.json", .data = manifest });
    try dir.createDirPath(io, "core");
    try dir.createDirPath(io, "coda");
    for ([_]File{ .entry, .core, .coda }) |file| try write(dir, file, .none, header_only, 40);
}
