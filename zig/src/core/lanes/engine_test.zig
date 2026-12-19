//! The round loop on the fake target: drafted == one-token rounds, shared rounds == solo, greedy and sampled.
const std = @import("std");
const Config = @import("config.zig").Config;
const Engine = @import("engine.zig").Engine;
const sm = @import("stream.zig");
const fake = @import("fake.zig");
const SuffixLookup = @import("proposer.zig").SuffixLookup;
const Proposer = @import("proposer.zig").Proposer;
const Sampling = @import("sampling.zig").Sampling;
const ev = @import("events.zig");

const gpa = std.testing.allocator;

const Case = struct {
    prompt: []const u32,
    max_new: u32 = 40,
    sampling: ?Sampling = null,
    drafts: bool = true,
    think_budget: u32 = 0,
};

fn model() !Config {
    var costs: [16]@import("config.zig").Cost = undefined;
    for (&costs, 1..) |*c, w| c.* = .{ .width = @intCast(w), .ms = 5.0 + 0.8 * @as(f64, @floatFromInt(w)) };
    return Config.init(gpa, .{ .exact_width = 16, .gpu_tokens = true, .mtp = true, .speculate = true, .speculate_early = false, .drafts = 4, .window_costs = &costs, .mtp_step_ms = 0.5, .hidden_rows = true, .batch_rows = 32, .max_streams = 8, .draft_streams = true }, 16, 15);
}

// The served HIP geometry: six rows/stream, sixteen per shared round, eight streams,
// five held proposals. This remains a host fake: it has no HIP tap rings or peer wire.
fn servedModel() !Config {
    const ms = [_]f64{ 36.06, 43.76, 50.38, 56.29, 59.52, 61.52, 66.27, 71.02, 75.77, 80.52, 85.27, 90.02, 94.77, 99.52, 104.27, 109.02 };
    var costs: [16]@import("config.zig").Cost = undefined;
    for (&costs, ms, 1..) |*c, value, width| c.* = .{ .width = @intCast(width), .ms = value };
    return Config.init(gpa, .{ .exact_width = 6, .gpu_tokens = true, .mtp = true, .speculate = true, .speculate_early = false, .drafts = 5, .window_costs = costs[0..6], .shared_costs = &costs, .mtp_step_ms = 0, .hidden_rows = true, .batch_rows = 16, .max_streams = 8, .draft_probabilities = true, .draft_streams = true }, 6, 5);
}

test "recurrent loop gates share a turn only at the same depth and each group gets served" {
    try checkLoopBatches(false);
    try checkLoopBatches(true);
}

fn checkLoopBatches(recurrent_loop: bool) !void {
    var cfg = try model();
    defer cfg.deinit(gpa);
    cfg.pipelined = false; // dsv41 lands each token in verify, not a queued one-token round
    cfg.recurrent_loop = recurrent_loop;
    var target: fake.Fake = .{ .gpa = gpa };
    defer target.deinit();
    var backend = target.backend();
    var vtable = backend.vtable.*;
    vtable.prefill_pair = struct {
        fn prefill(ptr: *anyopaque, a: *sm.Stream, b: *sm.Stream) anyerror!bool {
            const fake_target: *fake.Fake = @ptrCast(@alignCast(ptr));
            try fake_target.backend().prefill(a);
            try fake_target.backend().prefill(b);
            return true;
        }
    }.prefill;
    backend.vtable = &vtable;
    var clock: fake.FixedClock = .{};
    var engine = Engine.init(gpa, &cfg, backend, clock.clock());
    defer engine.deinit();

    var fast = try sm.Stream.init(gpa, .{ .id = "fast", .prompt = &.{1}, .max_new = 10, .drafts = false, .loop_policy = .off });
    defer fast.deinit(gpa);
    // Fake's second token for prompt {2} is 42, the close marker in this test.
    var think = try sm.Stream.init(gpa, .{ .id = "think", .prompt = &.{2}, .max_new = 10, .drafts = false, .think_end = 42, .loop_policy = .think_only });
    defer think.deinit(gpa);
    var always = try sm.Stream.init(gpa, .{ .id = "always", .prompt = &.{3}, .max_new = 10, .drafts = false });
    defer always.deinit(gpa);
    const paired = try engine.fillPair(&fast, &think);
    if (recurrent_loop) {
        try std.testing.expect(paired == null);
        try std.testing.expectEqual(@as(usize, 0), target.prefill_count);
        try engine.addStream(&fast);
        try engine.addStream(&think);
    } else {
        try std.testing.expectEqual([2]?anyerror{ null, null }, paired.?);
    }
    try engine.addStream(&always);

    try engine.step();
    try std.testing.expectEqual(@as(?u64, 1), fast.served);
    if (!recurrent_loop) {
        try std.testing.expectEqual(@as(?u64, 1), think.served);
        try std.testing.expectEqual(@as(?u64, 1), always.served);
        try std.testing.expectEqual(@as(usize, 3), target.max_verify_streams);
        return;
    }
    try std.testing.expectEqual(@as(?u64, null), think.served);
    try std.testing.expectEqual(@as(?u64, null), always.served);

    try engine.step();
    try std.testing.expectEqual(@as(?u64, 1), fast.served);
    try std.testing.expectEqual(@as(?u64, 2), think.served);
    try std.testing.expectEqual(@as(?u64, 2), always.served);

    // The real verify/commit landed the close; the next turn groups this stream with fast.
    try std.testing.expectEqual(@as(u32, 42), think.emitted()[1]);
    try std.testing.expect(!think.wantsLoop());
    try engine.step();
    try std.testing.expectEqual(@as(?u64, 3), fast.served);
    try std.testing.expectEqual(@as(?u64, 3), think.served);
    try std.testing.expectEqual(@as(?u64, 2), always.served);
}

/// Every case's emitted tokens, the cases admitted together and stepped until done.
fn run(cases: []const Case) ![][]u32 {
    return runWithBypass(cases, null);
}

fn runWithBypass(cases: []const Case, bypass: ?u32) ![][]u32 {
    return runWithGeometry(cases, bypass, false);
}

fn runWithGeometry(cases: []const Case, bypass: ?u32, served: bool) ![][]u32 {
    var cfg = if (served) try servedModel() else try model();
    defer cfg.deinit(gpa);
    if (bypass) |at| {
        cfg.node_probabilities = true;
        try cfg.setDraftBypassAt(at);
    }
    var target: fake.Fake = .{ .gpa = gpa };
    defer target.deinit();
    var clock: fake.FixedClock = .{};
    var engine = Engine.init(gpa, &cfg, target.backend(), clock.clock());
    defer engine.deinit();
    const streams = try gpa.alloc(sm.Stream, cases.len);
    defer gpa.free(streams);
    const proposers = try gpa.alloc(SuffixLookup, cases.len);
    defer gpa.free(proposers);
    for (cases, streams, proposers) |c, *s, *p| {
        p.* = try SuffixLookup.init(gpa, .{ .min_match = 4 });
        s.* = try sm.Stream.init(gpa, .{ .id = "s", .prompt = c.prompt, .max_new = c.max_new, .eos = &.{96}, .sampling = c.sampling, .drafts = c.drafts, .proposer = p.proposer(), .think_budget = c.think_budget, .think_close = &.{ 90, 91, 92 }, .think_end = 91 });
    }
    defer for (streams, proposers) |*s, *p| {
        s.deinit(gpa);
        p.deinit();
    };
    for (streams) |*s| try engine.addStream(s);
    while (engine.activeCount() > 0) try engine.step();
    const out = try gpa.alloc([]u32, cases.len);
    for (out, streams) |*o, *s| o.* = try gpa.dupe(u32, s.emitted());
    return out;
}

fn free(runs: [][]u32) void {
    for (runs) |r| gpa.free(r);
    gpa.free(runs);
}

const GuardCase = struct {
    prompt: []const u32,
    max_new: u32 = 400,
    drafts: bool = true,
    think_budget: u32 = 0,
    loop_guard: bool = true,
    loop_novelty: ?sm.LoopNovelty = null,
    think_open: ?bool = null,
    cycle_after: usize = 70,
    pattern: []const u32 = &.{ 11, 12, 13 },
    answer_cycles: bool = false,
};

const GuardOut = struct {
    emitted: []u32,
    reason: sm.Reason,
    period: ?u32,
    finished: bool,
    exact_hits: usize,
    novelty_hits: usize,
    forced_closes: usize,
};

fn runGuard(cases: []const GuardCase, step_limit: usize) ![]GuardOut {
    var cfg = try model();
    defer cfg.deinit(gpa);
    const c = cases[0];
    var target: fake.Fake = .{ .gpa = gpa, .cycle_after = c.cycle_after, .probe_prompt = c.prompt.len, .pattern = c.pattern, .answer_cycles = c.answer_cycles };
    defer target.deinit();
    var clock: fake.FixedClock = .{};
    var engine = Engine.init(gpa, &cfg, target.backend(), clock.clock());
    defer engine.deinit();
    const streams = try gpa.alloc(sm.Stream, cases.len);
    defer gpa.free(streams);
    const proposers = try gpa.alloc(SuffixLookup, cases.len);
    defer gpa.free(proposers);
    for (cases, streams, proposers) |item, *s, *p| {
        p.* = try SuffixLookup.init(gpa, .{ .min_match = 4 });
        s.* = try sm.Stream.init(gpa, .{ .id = "guard", .prompt = item.prompt, .max_new = item.max_new, .eos = &.{96}, .drafts = item.drafts, .proposer = p.proposer(), .think_budget = item.think_budget, .think_close = &.{ 90, 91, 92 }, .think_end = 91, .think_open = item.think_open, .loop_guard = item.loop_guard, .loop_novelty = item.loop_novelty });
    }
    defer for (streams, proposers) |*s, *p| {
        s.deinit(gpa);
        p.deinit();
    };
    for (streams) |*s| try engine.addStream(s);
    var steps: usize = 0;
    while (engine.activeCount() > 0 and steps < step_limit) : (steps += 1) try engine.step();
    const out = try gpa.alloc(GuardOut, cases.len);
    for (out, streams) |*result, *s| result.* = .{ .emitted = try gpa.dupe(u32, s.emitted()), .reason = s.reason, .period = s.loop_period, .finished = s.finished, .exact_hits = s.exact_hits, .novelty_hits = s.novelty_hits, .forced_closes = s.forced_closes };
    return out;
}

fn freeGuard(runs: []GuardOut) void {
    for (runs) |run_result| gpa.free(run_result.emitted);
    gpa.free(runs);
}

const p1 = [_]u32{ 3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5 };
const p2 = [_]u32{ 2, 7, 1, 8, 2, 8, 1, 8, 2, 8, 4, 5, 9 };

test "draft bypass preserves greedy and keyed sampled output with mixed streams and unequal endings" {
    for ([_]?Sampling{ null, .{ .seed = 5, .temperature = 0.7, .top_k = 0, .top_p = 0.95 } }) |sampling| {
        const cases = [_]Case{
            .{ .prompt = &p1, .sampling = sampling, .max_new = 40 },
            .{ .prompt = &p2, .sampling = sampling, .max_new = 3 },
            .{ .prompt = &p1, .sampling = sampling, .max_new = 13, .drafts = false },
        };
        const normal = try runWithBypass(&cases, 0);
        defer free(normal);
        const bypassed = try runWithBypass(&cases, 2);
        defer free(bypassed);
        for (normal, bypassed) |a, b| try std.testing.expectEqualSlices(u32, a, b);
    }
}

test "draft bypass clears held rows and resumes when active selected load falls" {
    var cfg = try model();
    defer cfg.deinit(gpa);
    cfg.node_probabilities = true;
    try cfg.setDraftBypassAt(2);
    var target: fake.Fake = .{ .gpa = gpa };
    defer target.deinit();
    var clock: fake.FixedClock = .{};
    var engine = Engine.init(gpa, &cfg, target.backend(), clock.clock());
    defer engine.deinit();
    var one = try sm.Stream.init(gpa, .{ .id = "one", .prompt = &p1, .max_new = 40, .eos = &.{}, .drafts = true });
    defer one.deinit(gpa);
    var two = try sm.Stream.init(gpa, .{ .id = "two", .prompt = &p2, .max_new = 40, .eos = &.{}, .drafts = true });
    defer two.deinit(gpa);
    try engine.addStream(&one);
    try engine.addStream(&two);
    try engine.step();
    try std.testing.expectEqual(@as(u32, 0), one.next.?.count);
    try std.testing.expectEqual(@as(u32, 0), two.next.?.count);
    two.paused = true;
    try engine.step();
    try std.testing.expect(one.next.?.count > 0); // paused requests do not hold the bypass on
    two.paused = false;
    try engine.step();
    try std.testing.expectEqual(@as(u32, 0), one.next.?.count);
    try std.testing.expectEqual(@as(u32, 0), two.next.?.count);
    while (engine.activeCount() > 0) try engine.step();
    for ([_]*sm.Stream{ &one, &two }) |s| {
        var history: std.ArrayList(u32) = .empty;
        defer history.deinit(gpa);
        try history.appendSlice(gpa, s.prompt());
        for (s.emitted()) |token| {
            try std.testing.expectEqual(fake.next(history.items, s.sampling, history.items.len), token);
            try history.append(gpa, token);
        }
    }
}

test "draft bypass served geometry preserves eight mixed requests through unequal endings" {
    for ([_]?Sampling{ null, .{ .seed = 17, .temperature = 0.7, .top_k = 0, .top_p = 0.95 } }) |sampling| {
        var cases: [8]Case = undefined;
        for (&cases, 0..) |*c, i| c.* = .{ .prompt = if (i % 2 == 0) &p1 else &p2, .sampling = sampling, .max_new = @intCast(3 + i * 9), .drafts = i != 3, .think_budget = if (i == 5) 9 else 0 };
        const normal = try runWithGeometry(&cases, 0, true);
        defer free(normal);
        const bypassed = try runWithGeometry(&cases, 6, true);
        defer free(bypassed);
        for (normal, bypassed) |a, b| try std.testing.expectEqualSlices(u32, a, b);
    }
}

test "draft bypass served geometry clears backend holds and resumes at lower selected load" {
    var cfg = try servedModel();
    defer cfg.deinit(gpa);
    try cfg.setDraftBypassAt(6);
    var target: fake.Fake = .{ .gpa = gpa };
    defer target.deinit();
    var clock: fake.FixedClock = .{};
    var engine = Engine.init(gpa, &cfg, target.backend(), clock.clock());
    defer engine.deinit();
    var streams: [8]sm.Stream = undefined;
    for (&streams, 0..) |*s, i| s.* = try sm.Stream.init(gpa, .{ .id = "served", .prompt = if (i % 2 == 0) &p1 else &p2, .max_new = 128, .eos = &.{}, .drafts = true });
    defer for (&streams) |*s| s.deinit(gpa);
    for (&streams) |*s| try engine.addStream(s);
    // Initial prefill heads are allowed. Inspect only the subsequent round's calls.
    for ([_]usize{ 8, 6, 2, 1, 8 }) |active| {
        for (&streams, 0..) |*s, i| s.paused = i >= active;
        const positive_before = target.positive_depth_requests;
        const zero_before = target.zero_depth_requests;
        try engine.step();
        if (active >= 6) {
            try std.testing.expectEqual(positive_before, target.positive_depth_requests);
            try std.testing.expectEqual(@as(u64, @intCast(active)), target.zero_depth_requests - zero_before);
            for (streams[0..active]) |*s| {
                try std.testing.expect(s.drafts); // request flag stays set; not proof of HIP absorption
                try std.testing.expectEqual(@as(u32, 0), s.next.?.count);
                try std.testing.expectEqual(@as(usize, 0), target.lanes.getPtr(s).?.held.items.len);
            }
        } else {
            try std.testing.expect(target.positive_depth_requests > positive_before);
            for (streams[0..active]) |*s| {
                try std.testing.expect(s.next.?.count > 0);
                try std.testing.expectEqual(@as(usize, s.next.?.count), target.lanes.getPtr(s).?.held.items.len);
            }
        }
    }
    try std.testing.expectEqual(@as(usize, 8), target.max_verify_streams);
    try std.testing.expect(target.max_verify_rows <= 16);
    try std.testing.expect(target.max_draft_depth <= 5);
    // Cancellation releases the backend state; new admission must not inherit held data.
    engine.discard(&streams[7]);
    try std.testing.expect(!target.lanes.contains(&streams[7]));
    var replacement = try sm.Stream.init(gpa, .{ .id = "replacement", .prompt = &p2, .max_new = 5, .eos = &.{}, .drafts = true });
    defer replacement.deinit(gpa);
    try engine.addStream(&replacement);
    try engine.step();
    for (&streams) |*s| s.paused = false;
    while (engine.activeCount() > 0) try engine.step();
    for (&streams) |*s| try expectFakeHistory(s);
    try expectFakeHistory(&replacement);
}

test "draft bypass verifies one row a stream from the first shared round at the bypass load" {
    var cfg = try servedModel();
    defer cfg.deinit(gpa);
    try cfg.setDraftBypassAt(6);
    var target: fake.Fake = .{ .gpa = gpa };
    defer target.deinit();
    var clock: fake.FixedClock = .{};
    var engine = Engine.init(gpa, &cfg, target.backend(), clock.clock());
    defer engine.deinit();
    var streams: [8]sm.Stream = undefined;
    for (&streams, 0..) |*s, i| s.* = try sm.Stream.init(gpa, .{ .id = "step", .prompt = if (i % 2 == 0) &p1 else &p2, .max_new = 24, .eos = &.{}, .drafts = true });
    defer for (&streams) |*s| s.deinit(gpa);
    for (&streams) |*s| try engine.addStream(s);
    // the first five joined below the load and hold drafts; the rest joined at it with none
    for (streams[0..5]) |*s| try std.testing.expect(s.next.?.count > 0);
    for (streams[5..]) |*s| try std.testing.expectEqual(@as(u32, 0), s.next.?.count);
    try engine.step();
    try std.testing.expectEqual(@as(usize, 8), target.max_verify_rows);
    for (&streams) |*s| try std.testing.expectEqual(@as(usize, 2), s.emitted().len);
    while (engine.activeCount() > 0) try engine.step();
    for (&streams) |*s| try expectFakeHistory(s);
}

fn expectFakeHistory(s: *sm.Stream) !void {
    var history: std.ArrayList(u32) = .empty;
    defer history.deinit(gpa);
    try history.appendSlice(gpa, s.prompt());
    for (s.emitted()) |token| {
        try std.testing.expectEqual(fake.next(history.items, s.sampling, history.items.len), token);
        try history.append(gpa, token);
    }
}

test "a backend that cannot draft now: one row a stream and no drafts, together or alone; drafts again once it can" {
    var cfg = try servedModel();
    defer cfg.deinit(gpa);
    var target: fake.Fake = .{ .gpa = gpa };
    defer target.deinit();
    var clock: fake.FixedClock = .{};
    var engine = Engine.init(gpa, &cfg, target.backend(), clock.clock());
    defer engine.deinit();
    var streams: [3]sm.Stream = undefined;
    for (&streams, 0..) |*s, i| s.* = try sm.Stream.init(gpa, .{ .id = "nd", .prompt = if (i % 2 == 0) &p1 else &p2, .max_new = 48, .eos = &.{}, .drafts = true });
    defer for (&streams) |*s| s.deinit(gpa);
    target.no_drafts = true;
    // joining: no drafts asked (depth 0), as a stream joining at the bypass load
    for (&streams) |*s| try engine.addStream(s);
    for (&streams) |*s| try std.testing.expectEqual(@as(u32, 0), s.next.?.count);
    try std.testing.expectEqual(@as(u64, 0), target.positive_depth_requests);
    // shared rounds: a row a stream, a token a round
    for (0..3) |_| try engine.step();
    try std.testing.expectEqual(@as(usize, 3), target.max_verify_rows);
    try std.testing.expectEqual(@as(u64, 0), target.positive_depth_requests);
    for (&streams) |*s| try std.testing.expectEqual(@as(usize, 4), s.emitted().len);
    // a stream alone: the same
    streams[1].paused = true;
    streams[2].paused = true;
    try engine.step();
    try std.testing.expectEqual(@as(usize, 5), streams[0].emitted().len);
    try std.testing.expectEqual(@as(u32, 0), streams[0].next.?.count);
    try std.testing.expectEqual(@as(u64, 0), target.positive_depth_requests);
    // the head can draft again: this round still verifies one row (nothing is held), then asks for drafts
    target.no_drafts = false;
    try engine.step();
    try std.testing.expectEqual(@as(usize, 6), streams[0].emitted().len);
    try std.testing.expect(target.positive_depth_requests > 0);
    try std.testing.expect(streams[0].next.?.count > 0);
    // and held drafts are dropped when it cannot again: the next round is one row
    target.no_drafts = true;
    try engine.step();
    try std.testing.expectEqual(@as(usize, 7), streams[0].emitted().len);
    try std.testing.expectEqual(@as(u32, 0), streams[0].next.?.count);
    target.no_drafts = false;
    streams[1].paused = false;
    streams[2].paused = false;
    while (engine.activeCount() > 0) try engine.step();
    for (&streams) |*s| try expectFakeHistory(s);
}

test "draft bypass refuses unsupported backends and invalid thresholds" {
    var cfg = try model();
    defer cfg.deinit(gpa);
    try cfg.setDraftBypassAt(0);
    try std.testing.expectError(error.BadDraftBypass, cfg.setDraftBypassAt(2)); // no node probabilities
    cfg.node_probabilities = true;
    try std.testing.expectError(error.BadDraftBypass, cfg.setDraftBypassAt(1));
    try std.testing.expectError(error.BadDraftBypass, cfg.setDraftBypassAt(cfg.batch_streams + 1));
    try cfg.setDraftBypassAt(2);
    try std.testing.expectEqual(@as(u32, 2), cfg.draft_bypass_at);
    try cfg.setDraftBypassAt(0);
}

test "drafted rounds commit the one-token decode, greedy and sampled" {
    for ([_]?Sampling{ null, .{ .seed = 5, .temperature = 0.7, .top_k = 0, .top_p = 0.95 } }) |s| {
        const drafted = try run(&.{.{ .prompt = &p1, .sampling = s }});
        defer free(drafted);
        const plain = try run(&.{.{ .prompt = &p1, .sampling = s, .drafts = false }});
        defer free(plain);
        try std.testing.expectEqualSlices(u32, plain[0], drafted[0]);
        // and the fake target's own decode
        var history: std.ArrayList(u32) = .empty;
        defer history.deinit(gpa);
        try history.appendSlice(gpa, &p1);
        for (drafted[0]) |t| {
            try std.testing.expectEqual(fake.next(history.items, s, history.items.len), t);
            try history.append(gpa, t);
        }
    }
}

test "shared rounds commit what each stream commits alone" {
    const sampled: Sampling = .{ .seed = 9, .temperature = 1.0, .top_k = 0, .top_p = 0.9 };
    const together = try run(&.{ .{ .prompt = &p1 }, .{ .prompt = &p2, .sampling = sampled, .max_new = 30 } });
    defer free(together);
    const one = try run(&.{.{ .prompt = &p1 }});
    defer free(one);
    const two = try run(&.{.{ .prompt = &p2, .sampling = sampled, .max_new = 30 }});
    defer free(two);
    try std.testing.expectEqualSlices(u32, one[0], together[0]);
    try std.testing.expectEqualSlices(u32, two[0], together[1]);
}

test "the thinking budget's forced close is the same drafted, plain and shared" {
    const drafted = try run(&.{.{ .prompt = &p2, .think_budget = 9 }});
    defer free(drafted);
    const plain = try run(&.{.{ .prompt = &p2, .think_budget = 9, .drafts = false }});
    defer free(plain);
    const shared = try run(&.{ .{ .prompt = &p2, .think_budget = 9 }, .{ .prompt = &p1, .drafts = false } });
    defer free(shared);
    try std.testing.expectEqualSlices(u32, plain[0], drafted[0]);
    try std.testing.expectEqualSlices(u32, plain[0], shared[0]);
    try std.testing.expectEqual(@as(u32, 90), drafted[0][8]);
}

test "the loop guard matches drafted and plain, reports its period, and answers after close" {
    const plain = try runGuard(&.{.{ .prompt = &p2, .drafts = false }}, 5000);
    defer freeGuard(plain);
    const drafted = try runGuard(&.{.{ .prompt = &p2 }}, 5000);
    defer freeGuard(drafted);
    try std.testing.expectEqualSlices(u32, plain[0].emitted, drafted[0].emitted);
    try std.testing.expectEqual(@as(?u32, 3), drafted[0].period);
    try std.testing.expectEqual(@as(usize, 1), drafted[0].exact_hits);
    try std.testing.expectEqual(@as(usize, 0), drafted[0].novelty_hits);
    try std.testing.expectEqual(@as(usize, 1), drafted[0].forced_closes);
    try std.testing.expect(plain[0].finished and plain[0].reason == .stop);
    try std.testing.expectEqualSlices(u32, &.{ 90, 91, 92, 40, 41, 42, 96 }, plain[0].emitted[329..]);

    const off = try runGuard(&.{.{ .prompt = &p2, .loop_guard = false, .think_open = true }}, 5000);
    defer freeGuard(off);
    try std.testing.expect(off[0].finished and off[0].reason == .length and off[0].emitted.len == 400);
}

test "the novelty loop guard closes aperiodic paraphrases but not fresh reasoning" {
    const Word = enum(u32) { wait = 100, maybe, the, bug, is, in, this, function, hang, on, perhaps, error_word, comes, from, dispatch };
    // Each synthetic token stands for a word. Thue-Morse chooses between two paraphrases
    // without a short exact period: "Wait, maybe the bug is in this function" /
    // "Hang on, perhaps the error comes from dispatch".
    const phrases = [2][8]Word{
        .{ .wait, .maybe, .the, .bug, .is, .in, .this, .function },
        .{ .hang, .on, .perhaps, .the, .error_word, .comes, .from, .dispatch },
    };
    var loop: [1024]u32 = undefined;
    var fresh: [1024]u32 = undefined;
    for (0..128) |i| {
        const phrase = phrases[@popCount(i) % 2];
        for (phrase, 0..) |word, j| {
            loop[i * 8 + j] = @backingInt(word);
            fresh[i * 8 + j] = if (j == 7) @intCast(1000 + i) else @backingInt(word);
        }
    }
    const prefix_len = 704; // 64 tokens to learn the vocabulary, then ten low-novelty windows
    for ([_]bool{ false, true }) |drafts| {
        const guarded = try runGuard(&.{.{ .prompt = &p2, .cycle_after = 0, .max_new = loop.len, .pattern = &loop, .loop_novelty = .{}, .drafts = drafts }}, 5000);
        defer freeGuard(guarded);
        try std.testing.expectEqual(sm.Reason.stop, guarded[0].reason);
        try std.testing.expectEqual(@as(?u32, null), guarded[0].period);
        try std.testing.expectEqual(@as(usize, 0), guarded[0].exact_hits);
        try std.testing.expectEqual(@as(usize, 1), guarded[0].novelty_hits);
        try std.testing.expectEqual(@as(usize, 1), guarded[0].forced_closes);
        try std.testing.expectEqualSlices(u32, loop[0..prefix_len], guarded[0].emitted[0..prefix_len]);
        try std.testing.expectEqualSlices(u32, &.{ 90, 91, 92, 40, 41, 42, 96 }, guarded[0].emitted[prefix_len..]);
    }
    const cases = [_]GuardCase{
        .{ .prompt = &p2, .cycle_after = 0, .max_new = fresh.len, .pattern = &fresh, .loop_novelty = .{} },
        .{ .prompt = &p2, .cycle_after = 0, .max_new = loop.len, .pattern = &loop },
        .{ .prompt = &p2, .cycle_after = 0, .max_new = loop.len, .pattern = &loop, .loop_novelty = .{}, .loop_guard = false, .think_open = true },
    };
    for (cases) |case| {
        const uncut = try runGuard(&.{case}, 5000);
        defer freeGuard(uncut);
        try std.testing.expectEqual(sm.Reason.length, uncut[0].reason);
        try std.testing.expectEqualSlices(u32, case.pattern, uncut[0].emitted);
    }
}

test "a cycle in the answer does not refire or reclose" {
    const plain = try runGuard(&.{.{ .prompt = &p2, .drafts = false, .max_new = 800, .answer_cycles = true }}, 5000);
    defer freeGuard(plain);
    const drafted = try runGuard(&.{.{ .prompt = &p2, .max_new = 800, .answer_cycles = true }}, 5000);
    defer freeGuard(drafted);
    try std.testing.expectEqualSlices(u32, plain[0].emitted, drafted[0].emitted);
    try std.testing.expectEqual(@as(?u32, 3), plain[0].period);
    try std.testing.expect(plain[0].finished and plain[0].reason == .length);
    var close_count: usize = 0;
    for (plain[0].emitted) |token| close_count += @intFromBool(token == 90);
    try std.testing.expectEqual(@as(usize, 1), close_count);
}

/// The rule's learned overhead entries after one drafted request, with or without frozen timing.
fn overheadsAfter(frozen: bool) !usize {
    var cfg = try model();
    defer cfg.deinit(gpa);
    cfg.frozen_timing = frozen;
    var target: fake.Fake = .{ .gpa = gpa };
    defer target.deinit();
    var clock: fake.FixedClock = .{};
    var engine = Engine.init(gpa, &cfg, target.backend(), clock.clock());
    defer engine.deinit();
    var p = try SuffixLookup.init(gpa, .{ .min_match = 4 });
    defer p.deinit();
    var s = try sm.Stream.init(gpa, .{ .id = "s", .prompt = &.{ 1, 2, 3, 4, 5, 6 }, .max_new = 40, .eos = &.{96}, .sampling = null, .drafts = true, .proposer = p.proposer(), .think_budget = 0, .think_close = &.{ 90, 91, 92 }, .think_end = 91 });
    defer s.deinit(gpa);
    try engine.addStream(&s);
    while (engine.activeCount() > 0) try engine.step();
    return engine.rule.overhead.items.len;
}

test "frozen timing: the round loop learns no overhead from the clock" {
    try std.testing.expect(try overheadsAfter(false) > 0);
    try std.testing.expectEqual(@as(usize, 0), try overheadsAfter(true));
}

/// The suffix proposer with copies made to miss or withheld by context length, so the probe and the plan agree.
const Missing = struct {
    inner: SuffixLookup,
    buf: [64]u32 = undefined,

    fn proposer(m: *Missing) Proposer {
        return .{ .ptr = m, .vtable = &vtable };
    }

    const vtable: Proposer.VTable = .{ .propose = propose, .last_match = lastMatch, .observe = observe };

    fn of(ptr: *anyopaque) *Missing {
        return @ptrCast(@alignCast(ptr));
    }

    fn propose(ptr: *anyopaque, context: []const u32, max_draft: i64) anyerror![]const u32 {
        const m = of(ptr);
        const got = try m.inner.propose(context, max_draft);
        const pick = ((context.len *% 2654435761) >> 7) % 8;
        if (pick == 2) return got[0..0]; // no copy ahead: the head drafts
        const n = @min(got.len, m.buf.len);
        @memcpy(m.buf[0..n], got[0..n]);
        if (n > 0) switch (pick) {
            0 => m.buf[0] = (m.buf[0] + 1) % fake.vocab, // the window keeps nothing
            1, 3 => m.buf[n / 2] = (m.buf[n / 2] + 1) % fake.vocab, // it keeps a part
            else => {},
        };
        return m.buf[0..n];
    }

    fn lastMatch(ptr: *anyopaque) i64 {
        return of(ptr).inner.last_match;
    }

    fn observe(ptr: *anyopaque, proposed: i64, accepted: i64) void {
        of(ptr).inner.observe(proposed, accepted) catch {};
    }
};

const CopyRun = struct {
    emitted: [2][]const u32 = .{ &.{}, &.{} },
    copies: usize = 0, // copy windows planned
    missed: usize = 0, // copy windows that kept fewer rows than they verified
    resumed: usize = 0, // head windows right after a missed copy window
    head_rounds: usize = 0,

    fn deinit(r: CopyRun) void {
        for (r.emitted) |e| gpa.free(e);
    }
};

fn field(e: []const ev.Field, k: []const u8) ?ev.Value {
    for (e) |x| if (std.mem.eql(u8, x.k, k)) return x.v;
    return null;
}

const p3 = [_]u32{ 2, 7, 1, 8, 2, 8, 1, 8, 2, 8, 4 }; // p1's length: the fake's cycle starts as far into both replies

/// One or two streams on the fake target (copies fire 20 tokens in): no head drafts exactly before a copy window.
fn runCopies(prompts: []const []const u32, drafts: bool, served: bool, sampling: ?Sampling) !CopyRun {
    return runCopiesWith(prompts, drafts, served, sampling, true);
}

/// `no_head`: Config.copy_no_head (TF_LANES_COPY_NO_HEAD); off, a copy ahead still asks the head for one draft.
fn runCopiesWith(prompts: []const []const u32, drafts: bool, served: bool, sampling: ?Sampling, no_head: bool) !CopyRun {
    var cfg = if (served) try servedModel() else try model();
    defer cfg.deinit(gpa);
    cfg.copy_no_head = no_head;
    var target: fake.Fake = .{ .gpa = gpa, .cycle_after = 20, .probe_prompt = p1.len };
    defer target.deinit();
    var clock: fake.FixedClock = .{};
    var engine = Engine.init(gpa, &cfg, target.backend(), clock.clock());
    defer engine.deinit();
    var log = ev.Log.init(gpa);
    defer log.deinit();
    engine.log = &log;
    const ids = [_][]const u8{ "a", "b" };
    var missing: [2]Missing = undefined;
    var streams: [2]sm.Stream = undefined;
    for (prompts, 0..) |p, i| {
        missing[i] = .{ .inner = try SuffixLookup.init(gpa, .{ .min_match = 4 }) };
        streams[i] = try sm.Stream.init(gpa, .{ .id = ids[i], .prompt = p, .max_new = @intCast(120 + 37 * i), .sampling = sampling, .drafts = drafts, .proposer = missing[i].proposer() });
    }
    defer for (streams[0..prompts.len], missing[0..prompts.len]) |*s, *m| {
        s.deinit(gpa);
        m.inner.deinit();
    };
    for (streams[0..prompts.len]) |*s| try engine.addStream(s);
    while (engine.activeCount() > 0) try engine.step();
    var out: CopyRun = .{};
    errdefer out.deinit();
    for (streams[0..prompts.len], 0..) |*s, i| {
        out.emitted[i] = try gpa.dupe(u32, s.emitted());
        if (no_head) try std.testing.expectEqual(@as(i64, 0), missing[i].inner.silenced_rounds);
    }
    // per stream: the depth of the head request after its last round (null: none yet), and that round's outcome
    var depth: [2]?i64 = .{ null, null };
    var last_copy_missed: [2]bool = .{ false, false };
    for (log.events.items) |e| {
        const kind = field(e, "ev").?.str;
        const stream = field(e, "stream") orelse continue;
        const i: usize = if (std.mem.eql(u8, stream.str, "a")) 0 else 1;
        if (std.mem.eql(u8, kind, "draft")) {
            if (field(e, "rows").? != .null) depth[i] = field(e, "depth").?.int; // (the first request has no rows)
        } else if (std.mem.eql(u8, kind, "plan")) {
            const plan = field(e, "kind").?.str;
            const copy = std.mem.eql(u8, plan, "copy");
            out.copies += @intFromBool(copy);
            if (std.mem.eql(u8, plan, "head")) {
                out.head_rounds += 1;
                out.resumed += @intFromBool(last_copy_missed[i]);
            }
            if (no_head) if (depth[i]) |d| try std.testing.expectEqual(copy, d == 0);
        } else if (std.mem.eql(u8, kind, "round")) {
            const copy = std.mem.eql(u8, field(e, "kind").?.str, "copy");
            const missed = field(e, "path").?.u32s.len < field(e, "window").?.u32s.len;
            out.missed += @intFromBool(copy and missed);
            last_copy_missed[i] = copy and missed;
        }
    }
    return out;
}

test "no head pass before a copy window: replies stay the plain decode's, alone and shared, after hits and misses" {
    for ([_]?Sampling{ null, .{ .seed = 3, .temperature = 0.8, .top_k = 0, .top_p = 0.95 } }) |sampling| {
        for ([_]bool{ false, true }) |served| {
            const plain = try runCopies(&.{ &p1, &p3 }, false, served, sampling);
            defer plain.deinit();
            const alone = try runCopies(&.{&p1}, true, served, sampling);
            defer alone.deinit();
            const shared = try runCopies(&.{ &p1, &p3 }, true, served, sampling);
            defer shared.deinit();
            try std.testing.expectEqualSlices(u32, plain.emitted[0], alone.emitted[0]);
            try std.testing.expectEqualSlices(u32, plain.emitted[0], shared.emitted[0]);
            try std.testing.expectEqualSlices(u32, plain.emitted[1], shared.emitted[1]);
            try std.testing.expectEqual(@as(usize, 0), plain.copies);
            for ([_]CopyRun{ alone, shared }) |r| {
                try std.testing.expect(r.copies > 0 and r.missed > 0 and r.resumed > 0 and r.head_rounds > r.resumed);
            }
        }
    }
}

test "copy_no_head off (the default) and on give the same replies" {
    for ([_]?Sampling{ null, .{ .seed = 3, .temperature = 0.8, .top_k = 0, .top_p = 0.95 } }) |sampling| {
        for ([_]bool{ false, true }) |served| {
            const off = try runCopiesWith(&.{ &p1, &p3 }, true, served, sampling, false);
            defer off.deinit();
            const on = try runCopiesWith(&.{ &p1, &p3 }, true, served, sampling, true);
            defer on.deinit();
            try std.testing.expectEqualSlices(u32, off.emitted[0], on.emitted[0]);
            try std.testing.expectEqualSlices(u32, off.emitted[1], on.emitted[1]);
        }
    }
}

fn runProposerFixes(fixed: bool, drafts: bool, shared: bool) ![]u32 {
    const prompt: [8]u32 = @splat(7);
    const pattern = [_]u32{ 7, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30 };
    const Corpus = @import("proposer.zig").Corpus;
    var corpus = if (fixed) Corpus.initRanked(gpa, 1024) else Corpus.init(gpa, 1024);
    defer corpus.deinit();
    try corpus.add(&.{ 9, 7, 7, 7, 7, 7, 7, 7, 40, 41, 42, 43, 44, 45, 46 }); // shorter match, longer continuation
    try corpus.add(&(prompt ++ [_]u32{ 60, 61, 62, 65, 66, 67 })); // older exact tie
    try corpus.add(&(prompt ++ [_]u32{ 20, 21, 22, 55, 56, 57 })); // correct first copy, then a miss
    try corpus.add(&(prompt ++ [_]u32{ 80, 81 })); // usable but shorter, even with a two-token draft cap
    try corpus.add(&(prompt ++ [_]u32{ 7, 70 })); // longer match, one token left
    try corpus.add(&(prompt ++ [_]u32{7})); // longer match, no continuation
    var cfg = try servedModel();
    defer cfg.deinit(gpa);
    cfg.first_copy = 2;
    cfg.max_copy = 2;
    cfg.copy_no_head = true;
    cfg.speculate_early = !shared;
    var target: fake.Fake = .{ .gpa = gpa, .cycle_after = 0, .probe_prompt = prompt.len, .pattern = &pattern };
    defer target.deinit();
    var clock: fake.FixedClock = .{};
    var engine = Engine.init(gpa, &cfg, target.backend(), clock.clock());
    defer engine.deinit();
    var proposer = try SuffixLookup.init(gpa, .{ .corpus = &corpus, .copy_proposer_fixes = fixed, .window = 1, .silence_rounds = 2 });
    defer proposer.deinit();
    var a = try sm.Stream.init(gpa, .{ .id = "a", .prompt = &prompt, .max_new = pattern.len, .drafts = drafts, .proposer = if (drafts) proposer.proposer() else null });
    defer a.deinit(gpa);
    var b = try sm.Stream.init(gpa, .{ .id = "b", .prompt = &prompt, .max_new = pattern.len, .drafts = false });
    defer b.deinit(gpa);
    try engine.addStream(&a);
    if (shared) try engine.addStream(&b);
    try engine.step();
    if (fixed) {
        try std.testing.expectEqual(@as(i64, 1), proposer.corpus_proposals);
        try std.testing.expectEqual(@as(i64, 2), proposer.accepted_tokens);
    }
    try engine.step();
    if (fixed) {
        try std.testing.expectEqual(@as(i64, 2), proposer.corpus_proposals);
        try std.testing.expectEqual(@as(i64, 4), proposer.judged_tokens);
        try std.testing.expectEqual(@as(i64, 2), proposer.silent_for); // next-depth probes did not spend it
        try std.testing.expectEqual(@as(i64, 0), proposer.silenced_rounds);
        target.fail_round.store(true, .release);
        try std.testing.expectError(error.RoundFailed, engine.step());
        try std.testing.expectEqual(@as(i64, 2), proposer.silent_for);
        try engine.step();
        try std.testing.expectEqual(@as(i64, 1), proposer.silent_for);
        try engine.step();
        try std.testing.expectEqual(@as(i64, 0), proposer.silent_for);
        try std.testing.expectEqual(@as(i64, 2), proposer.silenced_rounds);
    }
    while (engine.activeCount() > 0) try engine.step();
    return gpa.dupe(u32, a.emitted());
}

test "copy proposer fixes preserve normal committed IDs after selected corpus hits and round-based silence" {
    for ([_]bool{ false, true }) |shared| {
        const normal = try runProposerFixes(false, false, shared);
        defer gpa.free(normal);
        const legacy = try runProposerFixes(false, true, shared);
        defer gpa.free(legacy);
        const candidate = try runProposerFixes(true, true, shared);
        defer gpa.free(candidate);
        try std.testing.expectEqualSlices(u32, normal, legacy);
        try std.testing.expectEqualSlices(u32, normal, candidate);
    }
}

const AdaptiveCase = struct {
    enabled: bool = true,
    drafts: bool = true,
    corpus: bool = false,
    miss: bool = false,
    selected: u32 = 0, // 0: lone; otherwise two live, this many selected
    sampling: ?Sampling = null,
    batch_rows: u32 = 16,
    verify_rows: u32 = 16,
    max_new: u32 = 68,
};

fn runAdaptive(c: AdaptiveCase, widths: [3]usize) !void {
    const prefix = [_]u32{ 80, 81, 82, 83, 84, 85, 86, 87 };
    var pattern: [64]u32 = undefined;
    for (&pattern, 0..) |*id, i| id.* = @intCast(10 + i);
    const match = prefix ++ pattern;
    if (c.miss) pattern[9] = 79; // inside the first wide round
    const own = match ++ prefix;
    const prompt: []const u32 = if (c.corpus) &prefix else &own;
    var corpus = @import("proposer.zig").Corpus.init(gpa, 1024);
    defer corpus.deinit();
    if (c.corpus) try corpus.add(&match);
    var cfg = try Config.init(gpa, .{
        .exact_width = 6,
        .copy_only_rows = if (c.enabled) 48 else 0,
        .mtp = true,
        .speculate = true,
        .speculate_early = false,
        .drafts = 5,
        .hidden_rows = true,
        .batch_rows = c.batch_rows,
        .max_streams = @max(1, c.selected),
        .draft_streams = true,
    }, c.verify_rows, 5);
    defer cfg.deinit(gpa);
    try std.testing.expectEqual(@as(u32, 6), cfg.family_width);
    try std.testing.expectEqual(@as(u32, 5), cfg.most_drafts);
    var target: fake.Fake = .{ .gpa = gpa, .cycle_after = 0, .probe_prompt = prompt.len, .pattern = &pattern };
    defer target.deinit();
    var clock: fake.FixedClock = .{};
    var engine = Engine.init(gpa, &cfg, target.backend(), clock.clock());
    defer engine.deinit();
    var log = ev.Log.init(gpa);
    defer log.deinit();
    engine.log = &log;
    var proposer = try SuffixLookup.init(gpa, .{ .corpus = if (c.corpus) &corpus else null });
    defer proposer.deinit();
    var a = try sm.Stream.init(gpa, .{ .id = "a", .prompt = prompt, .max_new = c.max_new, .drafts = c.drafts, .sampling = c.sampling, .proposer = proposer.proposer() });
    defer a.deinit(gpa);
    var b = try sm.Stream.init(gpa, .{ .id = "b", .prompt = prompt, .max_new = 128, .drafts = false, .sampling = .{ .seed = 5, .temperature = 0.7 } });
    defer b.deinit(gpa);
    try engine.addStream(&a);
    if (c.selected != 0) try engine.addStream(&b);
    while (engine.activeCount() > 0) try engine.step();

    // Independent plain target sequence, the same with adaptive ON/OFF.
    try std.testing.expectEqual(@as(usize, c.max_new), a.emitted().len);
    for (a.emitted(), 0..) |id, j| try std.testing.expectEqual(pattern[j % pattern.len], id);
    if (c.selected != 0) {
        try std.testing.expectEqual(@as(usize, c.selected), target.max_verify_streams);
        try std.testing.expect(engine.shared_rounds > 0);
        for (b.emitted(), 0..) |id, j| try std.testing.expectEqual(pattern[j % pattern.len], id);
    }
    if (c.corpus and c.drafts) try std.testing.expect(proposer.corpus_proposals > 0);
    try std.testing.expect(target.max_draft_depth <= 5);
    var i: usize = 0;
    for (log.events.items) |event| {
        if (!std.mem.eql(u8, field(event, "ev").?.str, "round")) continue;
        if (!std.mem.eql(u8, field(event, "stream").?.str, "a")) continue;
        try std.testing.expectEqual(widths[i], field(event, "window").?.u32s.len);
        if (c.miss and c.enabled and i == 1) try std.testing.expectEqual(@as(usize, 3), field(event, "path").?.u32s.len);
        i += 1;
        if (i == widths.len) break;
    }
    try std.testing.expectEqual(widths.len, i);
}

test "adaptive copy: verified same-request and corpus matches grow in lone and single-selected rounds" {
    try runAdaptive(.{}, .{ 6, 12, 16 });
    try runAdaptive(.{ .corpus = true, .selected = 1 }, .{ 6, 12, 16 });
    try runAdaptive(.{ .batch_rows = 13 }, .{ 6, 12, 13 });
    try runAdaptive(.{ .verify_rows = 14 }, .{ 6, 12, 14 });
    try runAdaptive(.{ .enabled = false, .corpus = true, .selected = 1 }, .{ 6, 6, 6 });
}

test "adaptive copy: first miss, short tail, sampled, actual multi-window and drafts off" {
    try runAdaptive(.{ .miss = true }, .{ 6, 12, 3 }); // first miss breaks the match; the normal head resumes
    try runAdaptive(.{ .max_new = 15 }, .{ 6, 6, 2 });
    try runAdaptive(.{ .sampling = .{ .seed = 3, .temperature = 0.8 } }, .{ 6, 6, 6 });
    try runAdaptive(.{ .selected = 2 }, .{ 6, 6, 6 });
    try runAdaptive(.{ .drafts = false }, .{ 1, 1, 1 });
}
