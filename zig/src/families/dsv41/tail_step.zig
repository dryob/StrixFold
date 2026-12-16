const std = @import("std");
pub fn end(replay: usize, stride: usize) usize {
    return replay / stride * stride;
}
pub fn rows(start: usize, len: usize, last: usize) usize {
    const stop = if (start < last) last else len;
    return @min(2048 - start % 2048, stop - start);
}
test "last checkpoint before 128-row replay; keep full interior chunks" {
    try std.testing.expectEqual(@as(usize, 30720), end(32535 - 128, 2048));
    try std.testing.expectEqual(@as(usize, 31744), end(32535 - 128, 1024));
    try std.testing.expectEqual(@as(usize, 32256), end(32535 - 128, 512));
    try std.testing.expectEqual(@as(usize, 0), end(511, 512));
    try std.testing.expectEqual(@as(usize, 2048), rows(0, 32535, 32256));
    try std.testing.expectEqual(@as(usize, 1536), rows(30720, 32535, 32256));
    try std.testing.expectEqual(@as(usize, 279), rows(32256, 32535, 32256));
    try std.testing.expectEqual(@as(usize, 512), rows(32256, 33047, 32768));
}
pub fn parse(opt: []const u8) usize {
    if (std.mem.eql(u8, opt, "256")) return 256;
    if (std.mem.eql(u8, opt, "512")) return 512;
    if (std.mem.eql(u8, opt, "1024")) return 1024;
    return 2048;
}
test "256-token tail opt-in with unchanged default and replay" {
    try std.testing.expectEqual(@as(usize, 256), parse("256"));
    try std.testing.expectEqual(@as(usize, 2048), parse("255"));
    try std.testing.expectEqual(@as(usize, 512), parse("512"));
    for (128..8193) |len| {
        const last = end(len - 128, parse("256"));
        try std.testing.expect(len - last >= 128 and len - last < 384);
        var pos: usize = 0;
        while (pos < last) {
            const n = rows(pos, len, last);
            try std.testing.expect(n > 0 and n <= 2048 and n % 256 == 0);
            pos += n;
        }
        try std.testing.expectEqual(last, pos);
    }
}
