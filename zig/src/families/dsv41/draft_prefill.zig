//! Row range shared by prefill tap staging and the drafter's absorb call.
const std = @import("std");

pub const max_rows = 128; // main_proj's prompt GEMM limit, not the padded ring size

pub const Rows = struct {
    source_row: usize,
    n: usize,
    start: usize,

    pub fn init(start: usize, n: usize, window: usize) Rows {
        // Only the live attention window is read at the next chunk/round.
        const keep = @min(n, window, max_rows);
        const skip = n - keep;
        return .{ .source_row = skip, .n = keep, .start = start + skip };
    }
};

const cases = [_]struct { n: usize, want: Rows }{
    .{ .n = 10, .want = .{ .source_row = 0, .n = 10, .start = 2048 } },
    .{ .n = 128, .want = .{ .source_row = 0, .n = 128, .start = 2048 } },
    .{ .n = 129, .want = .{ .source_row = 1, .n = 128, .start = 2049 } },
    .{ .n = 2048, .want = .{ .source_row = 1920, .n = 128, .start = 3968 } },
};

test "loop: prefill draft tap staging fits the 144-row allocation" {
    for (cases) |case| {
        const rows = Rows.init(2048, case.n, 128);
        try std.testing.expect(rows.n <= 144);
    }
}

test "loop: prefill draft absorb keeps a bounded suffix and the absolute chunk end" {
    const window = 128;
    const start = 2048; // exercise a nonzero chunk start
    for (cases) |case| {
        const rows = Rows.init(start, case.n, window);
        try std.testing.expect(rows.n <= window);
        try std.testing.expectEqual(case.want, rows);
        try std.testing.expectEqual(case.n, rows.source_row + rows.n);
        try std.testing.expectEqual(start + case.n, rows.start + rows.n);
    }
}
