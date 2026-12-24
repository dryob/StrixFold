//! TF_DS_PREFILL_INDEX_ROWS' setting values, ported alone from upstream StrixFold's prefill_index_rows.zig: the
//! off / 1 / check parse TF_DS_ROUND_ENGRAM_ROWS uses (the query-row partition itself is not in this fork).
const std = @import("std");

pub const Mode = enum {
    off,
    split,
    check,

    pub fn parse(value: ?[]const u8) error{BadSetting}!Mode {
        const v = value orelse return .off;
        if (v.len == 0 or std.mem.eql(u8, v, "0")) return .off;
        if (std.mem.eql(u8, v, "1")) return .split;
        if (std.mem.eql(u8, v, "check")) return .check;
        return error.BadSetting;
    }
};

test "the mode is opt-in: unset, empty and 0 are off; 1 and check only, spelled exactly" {
    try std.testing.expectEqual(Mode.off, try Mode.parse(null));
    try std.testing.expectEqual(Mode.off, try Mode.parse(""));
    try std.testing.expectEqual(Mode.off, try Mode.parse("0"));
    try std.testing.expectEqual(Mode.split, try Mode.parse("1"));
    try std.testing.expectEqual(Mode.check, try Mode.parse("check"));
    for ([_][]const u8{ "on", "2", "Check", "1 " }) |s| try std.testing.expectError(error.BadSetting, Mode.parse(s));
}
