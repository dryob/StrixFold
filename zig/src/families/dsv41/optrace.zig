//! Diagnostic snapshots: only while the synchronous prompt thread runs one full ZIP batch.
const std = @import("std");
const gpu = @import("gpu");

pub const Trace = struct {
    dir: []const u8,
    io: std.Io,
    alloc: std.mem.Allocator,
    driver: *const gpu.Driver,
    stream: gpu.Stream,
    rank: u32,
    start: usize = 0,
    layer: usize = 0,
    ffn: bool = false,
};
pub threadlocal var active: ?*Trace = null;

pub fn at(start: usize, layer: usize, ffn: bool) void {
    if (active) |a| {
        a.start = start;
        a.layer = layer;
        a.ffn = ffn;
    }
}

pub fn save(tag: []const u8, addr: u64, bytes: usize) !void {
    const a = active orelse return;
    if (a.layer < 18 or a.layer > 20) return;
    const host = try a.alloc.alloc(u8, bytes);
    defer a.alloc.free(host);
    try a.stream.synchronize();
    try gpu.copyD2H(a.driver, host, addr);
    var buf: [512]u8 = undefined;
    const path = try std.fmt.bufPrint(&buf, "{s}/{d}.{d}.{s}.r{d}", .{ a.dir, a.start, a.layer, tag, a.rank });
    try std.Io.Dir.cwd().writeFile(a.io, .{ .sub_path = path, .data = host });
}

pub fn mix(comptime suffix: []const u8, addr: u64, bytes: usize) !void {
    const a = active orelse return;
    try save(if (a.ffn) "fm." ++ suffix else "am." ++ suffix, addr, bytes);
}

// Match rotated rows by the output address, not by batched vs fallback launch order.
pub threadlocal var qa: u64 = 0;
pub threadlocal var kv: u64 = 0;
pub fn rotated(dst: u64, xh: u64, size: usize) !void {
    const a = active orelse return;
    if (a.layer < 18 or a.layer > 19 or a.ffn) return;
    if (dst == qa or dst == kv) try save(if (dst == qa) "qa_rot" else "kv_rot", xh, size);
}
