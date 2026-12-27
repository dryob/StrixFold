//! Offline replay of a reply's committed token ids through the thinking guards (no model, no GPU).
//! Usage: guard_replay <ids-file> <think-end-id> [novelty-windows] [novelty-pct]
//! The ids file holds the reply's tokens in order (reasoning first), decimal, separated by whitespace or commas.
//! Prints where the exact-cycle guard and, separately, the novelty guard would close thinking, or that neither does,
//! and each block's self-copy rate: the share of tokens the reply's own earlier text predicts (the 8 tokens before it
//! were seen before, followed by this token). A copy drafter's acceptance follows this rate; rumination that rewords
//! itself keeps it high without an exact period. It is printed for reading, not acted on.
const std = @import("std");
const stream = @import("stream.zig");

const Result = struct { at: ?usize, period: ?u32, pct: ?f64, think_closed_at: ?usize };

fn replay(gpa: std.mem.Allocator, ids: []const u32, think_end: u32, novelty: ?stream.LoopNovelty) !Result {
    // a close marker the replay never emits, so a forced close is visible as the guard's latch
    const close = [_]u32{ std.math.maxInt(u32), std.math.maxInt(u32) - 1 };
    var s = try stream.Stream.init(gpa, .{
        .id = "replay",
        .prompt = &.{0},
        .max_new = @intCast(@max(ids.len + 1, 1)),
        .think_close = &close,
        .think_end = think_end,
        .loop_guard = true,
        .loop_novelty = novelty,
    });
    defer s.deinit(gpa);
    var closed_at: ?usize = null;
    for (ids, 0..) |t, i| {
        _ = try s.commit(gpa, &.{t});
        if (s.loop_period != null or s.loop_novelty_pct != null)
            return .{ .at = i + 1, .period = s.loop_period, .pct = s.loop_novelty_pct, .think_closed_at = null };
        if (closed_at == null and !s.think_open) closed_at = i + 1;
        if (s.finished) break;
    }
    return .{ .at = null, .period = null, .pct = null, .think_closed_at = closed_at };
}

fn parseIds(gpa: std.mem.Allocator, text: []const u8) ![]u32 {
    var out: std.ArrayList(u32) = .empty;
    errdefer out.deinit(gpa);
    var it = std.mem.tokenizeAny(u8, text, " \t\r\n,[]");
    while (it.next()) |tok| try out.append(gpa, try std.fmt.parseInt(u32, tok, 10));
    return out.toOwnedSlice(gpa);
}

fn report(name: []const u8, r: Result) void {
    if (r.at) |at| {
        if (r.period) |p| std.debug.print("{s}: fires at token {d} (exact cycle, period {d})\n", .{ name, at, p });
        if (r.pct) |pct| std.debug.print("{s}: fires at token {d} (novelty {d:.2}%)\n", .{ name, at, pct });
    } else if (r.think_closed_at) |c| {
        std.debug.print("{s}: does not fire; thinking closes by itself at token {d}\n", .{ name, c });
    } else std.debug.print("{s}: does not fire; thinking never closes\n", .{name});
}

/// Each block's share of tokens predicted by the reply's own earlier 8-grams (the last seen follower).
fn copyRates(gpa: std.mem.Allocator, ids: []const u32, block: usize) ![]f64 {
    const n = 8;
    var follow: std.AutoHashMapUnmanaged(u64, u32) = .empty;
    defer follow.deinit(gpa);
    var rates: std.ArrayList(f64) = .empty;
    errdefer rates.deinit(gpa);
    var hit: usize = 0;
    var seen: usize = 0;
    for (ids, 0..) |t, i| {
        if (i >= n) {
            const h = std.hash.Wyhash.hash(0, std.mem.sliceAsBytes(ids[i - n .. i]));
            if (follow.get(h)) |f| hit += @intFromBool(f == t);
            try follow.put(gpa, h, t);
        }
        seen += 1;
        if (seen == block or i + 1 == ids.len) {
            try rates.append(gpa, @as(f64, @floatFromInt(hit)) / @as(f64, @floatFromInt(seen)));
            hit = 0;
            seen = 0;
        }
    }
    return rates.toOwnedSlice(gpa);
}

pub fn main(init: std.process.Init) !void {
    const gpa = init.gpa;
    const a = init.arena.allocator();
    const args = try init.minimal.args.toSlice(a);
    if (args.len < 3) {
        std.debug.print("usage: guard_replay <ids-file> <think-end-id> [novelty-windows] [novelty-pct]\n", .{});
        return error.InvalidArguments;
    }
    const text = try std.Io.Dir.cwd().readFileAlloc(init.io, args[1], a, .limited(1 << 30));
    const ids = try parseIds(gpa, text);
    defer gpa.free(ids);
    const think_end = try std.fmt.parseInt(u32, args[2], 10);
    var novelty: stream.LoopNovelty = .{};
    if (args.len > 3) novelty.windows = try std.fmt.parseInt(u32, args[3], 10);
    if (args.len > 4) novelty.pct = try std.fmt.parseInt(u8, args[4], 10);

    std.debug.print("tokens {d}, think_end {d}, novelty windows {d} pct {d}\n", .{ ids.len, think_end, novelty.windows, novelty.pct });
    report("exact guard (served today)", try replay(gpa, ids, think_end, null));
    report("exact + novelty (TF_LANES_LOOP_NOVELTY=1)", try replay(gpa, ids, think_end, novelty));
    const rates = try copyRates(gpa, ids, 1024);
    defer gpa.free(rates);
    std.debug.print("self-copy rate per 1024 tokens:", .{});
    for (rates) |r| std.debug.print(" {d:.0}", .{r * 100});
    std.debug.print("\n", .{});
}

test "a paragraph loop longer than 64 tokens passes the exact guard and trips the novelty guard" {
    const gpa = std.testing.allocator;
    var ids: std.ArrayList(u32) = .empty;
    defer ids.deinit(gpa);
    for (0..500) |i| try ids.append(gpa, @intCast(10_000 + i)); // varied reasoning
    for (0..40) |_| for (0..120) |k| try ids.append(gpa, @intCast(20_000 + k)); // a 120-token paragraph, 40 times
    const exact = try replay(gpa, ids.items, 7, null);
    try std.testing.expect(exact.at == null and exact.think_closed_at == null);
    const nov = try replay(gpa, ids.items, 7, .{});
    try std.testing.expect(nov.at != null and nov.pct != null);
    try std.testing.expect(nov.at.? > 500 and nov.at.? < 500 + 120 * 15);
}

test "a short exact cycle trips the exact guard; a reply that closes thinking trips nothing" {
    const gpa = std.testing.allocator;
    var ids: std.ArrayList(u32) = .empty;
    defer ids.deinit(gpa);
    for (0..100) |i| try ids.append(gpa, @intCast(10_000 + i));
    for (0..300) |i| try ids.append(gpa, @intCast(30_000 + i % 5));
    const r = try replay(gpa, ids.items, 7, null);
    try std.testing.expectEqual(@as(?u32, 5), r.period);
    var ok: std.ArrayList(u32) = .empty;
    defer ok.deinit(gpa);
    for (0..300) |i| try ok.append(gpa, @intCast(10_000 + i));
    try ok.append(gpa, 7);
    for (0..50) |i| try ok.append(gpa, @intCast(40_000 + i));
    const c = try replay(gpa, ok.items, 7, .{});
    try std.testing.expect(c.at == null and c.think_closed_at.? == 301);
}

test "self-copy rate: varied text is low, a reworded paragraph loop is high" {
    const gpa = std.testing.allocator;
    var ids: std.ArrayList(u32) = .empty;
    defer ids.deinit(gpa);
    for (0..1024) |i| try ids.append(gpa, @intCast(10_000 + i));
    // the same 200-token paragraph with one token changed each time: no exact period, little new text
    for (0..10) |r| for (0..200) |k| try ids.append(gpa, @intCast(if (k == 100) 50_000 + r else 20_000 + k));
    const rates = try copyRates(gpa, ids.items, 1024);
    defer gpa.free(rates);
    try std.testing.expect(rates[0] == 0);
    try std.testing.expect(rates[1] > 0.6 and rates[2] > 0.9);
    // neither guard catches it: no exact period, and each pass brings 8 new 8-grams (about 4%, above the 2% default)
    try std.testing.expect((try replay(gpa, ids.items, 7, null)).at == null);
    try std.testing.expect((try replay(gpa, ids.items, 7, .{})).at == null);
}
