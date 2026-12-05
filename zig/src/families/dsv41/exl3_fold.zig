//! Decode epilogue descriptors, independent of the GPU launcher.
const std = @import("std");
const schedule = @import("loop_schedule.zig");

pub const RopeOut = struct {
    cos: u64,
    sin: u64,
    pos: u64,
    hd: u32,
    rd: u32,

    pub fn forDecode(fold: RopeOut, adapted: bool) ?RopeOut {
        return if (adapted) null else fold;
    }
};

pub const RotOut = struct {
    suh: u64,
    xh: u64,
    ldr: i64,
    off: u32,

    pub fn forDecode(fold: RotOut, dense_consumer: bool, adapted: bool) ?RotOut {
        return if (dense_consumer or adapted) null else fold;
    }
};

test "loop: only adapted decode visits change the EXL3 epilogue parameters" {
    const t = std.testing;
    const q: RopeOut = .{ .cos = 0x1000, .sin = 0x2000, .pos = 0x3000, .hd = 512, .rd = 64 };
    const expected = [3][3]u16{ .{ 0, 0, 0 }, .{ 0, 0xffff, 0 }, .{ 0, 0x0fff, 0xffff } };
    for (expected, 1..) |masks, depth| {
        for ([_]bool{ false, true }) |has_adapter| {
            var tail: schedule.Tail = .{ .depth = depth, .lora_end = if (has_adapter) schedule.layers else null };
            while (tail.next()) |span| {
                for (span.lo..span.hi) |layer| {
                    const bit = @as(u16, 1) << @intCast(layer - schedule.core_start);
                    const unfold = has_adapter and masks[span.pass.id] & bit != 0;
                    const adapted = span.pass.loraIndex(layer) != null;
                    try t.expectEqualDeep(if (unfold) null else @as(?RopeOut, q), q.forDecode(adapted));
                    for (0..4) |g| {
                        const wo: RotOut = .{ .suh = 0x4000, .xh = 0x5000, .ldr = 4096, .off = @intCast(g * 1024) };
                        try t.expectEqualDeep(if (unfold) null else @as(?RotOut, wo), wo.forDecode(false, adapted));
                        try t.expectEqual(@as(?RotOut, null), wo.forDecode(true, adapted));
                    }
                }
            }
        }
    }
}
