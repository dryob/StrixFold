//! LaneHost's fill cadence: fill_rounds decode rounds between two slices of a paused prompt pass (the fake backend).
const std = @import("std");
const lanes = @import("lanes");
const api = @import("engine_api.zig");
const LaneHost = @import("lane_host.zig").LaneHost;
const Reason = api.Reason;
const Id = api.Id;
const Event = api.Event;
const Request = api.Request;

const decoder = [_]u32{ 2, 7, 1, 8 }; // request 1: it decodes, or ends, beside the paused pass
const long = [_]u32{ 3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5, 8, 9, 7, 9, 3 }; // request 2: its pass pauses between slices
const short = [_]u32{ 9, 7, 9, 3, 2 }; // request 3: sent during the long pass, it cuts in and reads whole
const chunks = 12; // the long prompt's pass, a chunk a slice

/// Each request's tokens and end, and at every chunk of the long and short passes the decoding stream's tokens
/// committed by then (that stream drafts nothing, so a round lands one token and two chunks' counts differ by the
/// rounds run between them).
const Seen = struct {
    mutex: std.Io.Mutex = .init,
    target: *lanes.fake.Fake,
    e: api.Engine = undefined,
    submit_short_at: ?usize = null, // a short request arrives in this chunk of the long pass
    cancel_long_at: ?usize = null, // the paused pass is cancelled in this chunk
    cancel_decoder_at: ?usize = null, // the decoding stream is, from the test's own thread, in this chunk
    long_chunks: usize = 0,
    long_decoded: [chunks]usize = @splat(0),
    short_chunks: usize = 0,
    short_decoded: [chunks]usize = @splat(0),
    long_at_short: ?usize = null, // the long pass's chunks read when the short pass began
    long_at_short_done: ?usize = null, // and when the short request ended
    // the requests themselves outlive each submit call: the streams keep their eos and the engine reads them
    decoder_request: Request = .{ .prompt = &decoder, .max_tokens = 1, .drafts = false },
    long_request: Request = .{ .prompt = &long, .max_tokens = 1, .drafts = false },
    short_request: Request = .{ .prompt = &short, .max_tokens = 3, .drafts = false },
    tokens: [4]std.ArrayList(u32) = @splat(.empty),
    done: [4]?Reason = @splat(null),

    fn hook(ctx: *anyopaque, s: *lanes.stream.Stream, chunk: usize) void {
        const q: *Seen = @ptrCast(@alignCast(ctx));
        var submit = false;
        var cancel: ?Id = null;
        q.mutex.lockUncancelable(std.testing.io);
        if (s.prompt_len == long.len) {
            if (q.long_chunks < chunks) q.long_decoded[q.long_chunks] = q.tokens[1].items.len;
            q.long_chunks += 1;
            if (q.submit_short_at == chunk) submit = true;
            if (q.cancel_long_at == chunk) cancel = 2;
            if (q.cancel_decoder_at == chunk) cancel = 1;
        } else if (s.prompt_len == short.len) {
            if (q.short_chunks == 0) q.long_at_short = q.long_chunks;
            if (q.short_chunks < chunks) q.short_decoded[q.short_chunks] = q.tokens[1].items.len;
            q.short_chunks += 1;
        }
        q.mutex.unlock(std.testing.io);
        if (submit) q.e.submit(3, &q.short_request, .{ .ctx = q, .event = event }) catch unreachable;
        if (cancel) |id| q.e.cancel(id);
    }

    fn event(ctx: *anyopaque, id: Id, e: *const Event) void {
        const q: *Seen = @ptrCast(@alignCast(ctx));
        q.mutex.lockUncancelable(std.testing.io);
        const i: usize = @intCast(id);
        switch (e.*) {
            .tokens => |t| q.tokens[i].appendSlice(std.testing.allocator, t) catch {},
            .finished => |f| {
                q.done[i] = f.reason;
                if (i == 3) q.long_at_short_done = q.long_chunks;
            },
            else => {},
        }
        q.mutex.unlock(std.testing.io);
    }

    fn count(q: *Seen, id: usize) usize {
        q.mutex.lockUncancelable(std.testing.io);
        defer q.mutex.unlock(std.testing.io);
        return q.tokens[id].items.len;
    }

    fn waitDone(q: *Seen, id: usize) ?Reason {
        for (0..10000) |_| {
            q.mutex.lockUncancelable(std.testing.io);
            const d = q.done[id];
            q.mutex.unlock(std.testing.io);
            if (d) |r| return r;
            std.Io.sleep(std.testing.io, .fromMilliseconds(1), .awake) catch {};
        }
        return null;
    }
};

/// Every token of a reply, in order, from the fake's greedy next() over the history each token extends.
fn expectReply(prompt: []const u32, got: []const u32) !void {
    try std.testing.expect(prompt.len + got.len <= 512);
    var hist: [512]u32 = undefined;
    @memcpy(hist[0..prompt.len], prompt);
    for (got, 0..) |t, i| {
        const at = prompt.len + i;
        try std.testing.expectEqual(lanes.fake.next(hist[0..at], null, at), t);
        hist[at] = t;
    }
}

/// A lane host of three lanes over the fake: every pass of n chunks, one a slice, rounds between the slices.
const Rig = struct {
    cfg: lanes.Config,
    target: lanes.fake.Fake,
    clock: lanes.fake.FixedClock,
    core: lanes.Engine,
    host: LaneHost,
    seen: Seen,
    stopped: bool = false,

    fn start(r: *Rig, rounds: u32, cut_in: u32) !void {
        const gpa = std.testing.allocator;
        r.cfg = try lanes.Config.init(gpa, .{ .exact_width = 8, .gpu_tokens = true, .hidden_rows = true }, 8, 7);
        r.target = .{ .gpa = gpa, .prefill_chunks = chunks, .slice_chunks = 1 };
        r.clock = .{};
        r.core = lanes.Engine.init(gpa, &r.cfg, r.target.backend(), r.clock.clock());
        r.seen = .{ .target = &r.target };
        r.target.prefill_hook = Seen.hook;
        r.target.prefill_hook_ctx = &r.seen;
        r.host = LaneHost.init(gpa, std.testing.io, &r.core, .{ .lanes = 3, .fill_slice_ns = std.time.ns_per_s, .fill_cut_in = cut_in, .fill_rounds = rounds });
        r.stopped = false;
        try r.host.start();
        r.seen.e = r.host.engine();
    }

    fn stop(r: *Rig) void {
        if (!r.stopped) r.host.stop();
        r.stopped = true;
    }

    fn deinit(r: *Rig) void {
        r.stop();
        for (&r.seen.tokens) |*t| t.deinit(std.testing.allocator);
        r.core.deinit();
        r.target.deinit();
        r.cfg.deinit(std.testing.allocator);
    }

    /// The decoder in (its pass read whole: nothing else decodes), then the long prompt, whose pass pauses. Neither
    /// drafts, so a round lands one token: the decoder's tokens count the rounds run between two slices.
    fn begin(r: *Rig, decoder_max: u32, long_max: u32) !void {
        const sink: api.Sink = .{ .ctx = &r.seen, .event = Seen.event };
        r.seen.decoder_request.max_tokens = decoder_max;
        r.seen.long_request.max_tokens = long_max;
        try r.seen.e.submit(1, &r.seen.decoder_request, sink);
        try r.seen.e.submit(2, &r.seen.long_request, sink);
    }

    /// The decoder ended (cancelled, or at its max_tokens if the fake got there first), then the host stopped: no lane
    /// and no paused pass left.
    fn finish(r: *Rig) !void {
        r.seen.e.cancel(1);
        const reason = r.seen.waitDone(1);
        try std.testing.expect(reason == .cancelled or reason == .length);
        r.stop();
        try std.testing.expectEqual(@as(usize, 0), r.target.lanes.count());
        try std.testing.expect(r.host.filling == null);
    }
};

test "fill_rounds: N decode rounds run between two slices of a paused pass" {
    for ([_]u32{ 1, 2, 4 }) |n| {
        var r: Rig = undefined;
        try r.start(n, 0);
        defer r.deinit();
        try r.begin(400, 3); // it decodes past the read; 400 stays within expectReply's history
        try std.testing.expectEqual(@as(?Reason, Reason.length), r.seen.waitDone(2));
        try expectReply(&long, r.seen.tokens[2].items);
        // every chunk a slice, N rounds between two
        try std.testing.expectEqual(@as(usize, chunks), r.seen.long_chunks);
        for (1..chunks) |i| try std.testing.expectEqual(@as(usize, n), r.seen.long_decoded[i] - r.seen.long_decoded[i - 1]);
        try r.finish();
        try expectReply(&decoder, r.seen.tokens[1].items);
    }
}

test "a paused pass cancelled between rounds frees its lane; the decoder goes on" {
    for ([_]u32{ 1, 4 }) |n| {
        var r: Rig = undefined;
        try r.start(n, 0);
        defer r.deinit();
        r.seen.cancel_long_at = 2;
        try r.begin(400, 3); // it decodes past the read; 400 stays within expectReply's history
        try std.testing.expectEqual(@as(?Reason, Reason.cancelled), r.seen.waitDone(2));
        try std.testing.expectEqual(@as(usize, 0), r.seen.tokens[2].items.len);
        try std.testing.expectEqual(@as(usize, 3), r.seen.long_chunks); // no slice after the chunk it was cancelled in
        try std.testing.expectEqual(@as(usize, 1), r.target.lanes.count()); // its lane went, the decoder's stays
        const before = r.seen.count(1);
        while (r.seen.count(1) < before + 4) std.Io.sleep(std.testing.io, .fromMilliseconds(1), .awake) catch {};
        try r.finish();
        try expectReply(&decoder, r.seen.tokens[1].items);
    }
}

test "a waiting short request cuts in between two slices, at any fill_rounds" {
    for ([_]u32{ 1, 4 }) |n| {
        var r: Rig = undefined;
        try r.start(n, short.len);
        defer r.deinit();
        r.seen.submit_short_at = 1;
        try r.begin(400, 3); // it decodes past the read; 400 stays within expectReply's history
        try std.testing.expectEqual(@as(?Reason, Reason.length), r.seen.waitDone(3));
        try expectReply(&short, r.seen.tokens[3].items);
        // its own pass ran whole between two slices: every chunk of it with the same rounds behind it
        try std.testing.expectEqual(@as(usize, chunks), r.seen.short_chunks);
        for (1..chunks) |i| try std.testing.expectEqual(r.seen.short_decoded[0], r.seen.short_decoded[i]);
        // it began by the long pass's second slice, and ended long before the pass did
        try std.testing.expect(r.seen.long_at_short.? <= 2);
        try std.testing.expect(r.seen.long_at_short_done.? < chunks);
        try std.testing.expectEqual(@as(?Reason, Reason.length), r.seen.waitDone(2));
        try expectReply(&long, r.seen.tokens[2].items);
        try std.testing.expectEqual(@as(usize, chunks), r.seen.long_chunks); // the pass read every slice after it
        try r.finish();
    }
}

test "the decoder ending during the rounds leaves the pass to read the rest at once" {
    var r: Rig = undefined;
    try r.start(4, 0);
    defer r.deinit();
    try r.begin(12, 2); // twelve tokens: three slices' worth of rounds, then its end
    try std.testing.expectEqual(@as(?Reason, Reason.length), r.seen.waitDone(1));
    try std.testing.expectEqual(@as(?Reason, Reason.length), r.seen.waitDone(2));
    try expectReply(&decoder, r.seen.tokens[1].items);
    try expectReply(&long, r.seen.tokens[2].items);
    try std.testing.expectEqual(@as(usize, chunks), r.seen.long_chunks);
    // four rounds before each of the first two slices, the last token before the third, whole after
    try std.testing.expectEqual(@as(usize, 1), r.seen.long_decoded[0]);
    try std.testing.expectEqual(@as(usize, 5), r.seen.long_decoded[1]);
    try std.testing.expectEqual(@as(usize, 9), r.seen.long_decoded[2]);
    for (r.seen.long_decoded[3..chunks]) |d| try std.testing.expectEqual(@as(usize, 12), d);
    r.stop();
    try std.testing.expectEqual(@as(usize, 0), r.target.lanes.count());
    try std.testing.expect(r.host.filling == null);
}

test "the pass finishes when its last decoding stream ends" {
    var r: Rig = undefined;
    try r.start(4, 0);
    defer r.deinit();
    r.seen.cancel_decoder_at = 1;
    try r.begin(400, 3); // it decodes past the read; 400 stays within expectReply's history
    try std.testing.expectEqual(@as(?Reason, Reason.cancelled), r.seen.waitDone(1));
    try std.testing.expectEqual(@as(?Reason, Reason.length), r.seen.waitDone(2));
    try expectReply(&long, r.seen.tokens[2].items);
    try std.testing.expectEqual(@as(usize, chunks), r.seen.long_chunks);
    // from the chunk it ended on the rest reads at once: no rounds between the chunks
    for (2..chunks) |i| try std.testing.expectEqual(r.seen.long_decoded[1], r.seen.long_decoded[i]);
    r.stop();
    try std.testing.expectEqual(@as(usize, 0), r.target.lanes.count());
    try std.testing.expect(r.host.filling == null);
}

test "with no stream decoding the pass reads whole, whatever fill_rounds says" {
    var r: Rig = undefined;
    try r.start(8, 0);
    defer r.deinit();
    r.seen.long_request.max_tokens = 2;
    try r.seen.e.submit(2, &r.seen.long_request, .{ .ctx = &r.seen, .event = Seen.event });
    try std.testing.expectEqual(@as(?Reason, Reason.length), r.seen.waitDone(2));
    try expectReply(&long, r.seen.tokens[2].items);
    try std.testing.expectEqual(@as(usize, chunks), r.seen.long_chunks);
    for (r.seen.long_decoded) |d| try std.testing.expectEqual(@as(usize, 0), d); // no round ran between its chunks
    r.stop();
    try std.testing.expectEqual(@as(usize, 0), r.target.lanes.count());
    try std.testing.expect(r.host.filling == null);
}
