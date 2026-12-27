//! Random picture requests through the real Encoder over a fake tower. Args: SECONDS SEED CACHE_BYTES BUDGET_BYTES.
const std = @import("std");
const lanes = @import("lanes");
const enc = @import("encoder.zig");
const Allocator = std.mem.Allocator;
const Image = lanes.stream.Image;

pub const std_options: std.Options = .{ .log_level = .warn }; // no line a request

const pictures = 24; // distinct ones
const row_bytes = 64;
const cap_rows = 96; // above any request
const most_waiting = 12;
const stall_ns = 10 * std.time.ns_per_s; // nothing finished for so long: stalled

pub const Options = struct { ms: u64 = 1000, seed: u64 = 1, cache: usize = 4000, budget: usize = 6000 };
pub const Counts = struct { served: u64 = 0, cancelled: u64 = 0, taken: u64 = 0 };

fn tokensOf(picture: usize) u32 {
    return @intCast(1 + (picture * 7) % 13);
}

fn payloadOf(gpa: Allocator, picture: usize) Allocator.Error![]align(16) u8 {
    const b = try gpa.alignedAlloc(u8, .@"16", 200 + picture);
    for (b, 0..) |*x, i| x.* = @truncate(picture *% 31 +% i *% 7);
    b[0] = @intCast(picture);
    return b;
}

fn rowByte(picture: usize, i: usize) u8 {
    return @truncate(picture *% 131 +% i *% 17 +% 3);
}

const Request = struct {
    arena: std.heap.ArenaAllocator,
    images: []Image = &.{},
    which: []usize = &.{}, // each image's picture
    cancel: bool,
    whole: bool, // every picture is taken, whatever the resume covered
    from: u32 = 0, // the resume's first position

    fn wake(_: *anyopaque) void {}
};

const Stress = struct {
    gpa: Allocator,
    io: std.Io,
    o: Options,
    e: enc.Encoder = undefined,
    mu: std.Io.Mutex = .init,
    waiting: std.ArrayList(*Request) = .empty,
    failed: std.atomic.Value(bool) = .init(false), // a client ran out of memory
    halt: std.atomic.Value(bool) = .init(false),

    fn tower(s: *Stress) enc.Tower {
        return .{ .ctx = s, .bind = bind, .rows = rows, .row_bytes = row_bytes, .prepare = prepare };
    }

    fn bind(_: *anyopaque) anyerror!void {}

    fn rows(ctx: *anyopaque, payload: []const u8, gpa: Allocator, out: *std.ArrayList(u8), pace: enc.Pace) anyerror!usize {
        const s: *Stress = @ptrCast(@alignCast(ctx));
        for (0..3) |_| {
            s.sleepUs(200);
            if (pace.pausing()) pace.yield();
        }
        const n = @as(usize, tokensOf(payload[0])) * row_bytes;
        try out.ensureUnusedCapacity(gpa, n);
        for (0..n) |i| out.appendAssumeCapacity(rowByte(payload[0], i));
        return tokensOf(payload[0]);
    }

    fn prepare(_: *anyopaque, gpa: Allocator, source: []const u8) anyerror![]align(16) u8 {
        return payloadOf(gpa, source[0]);
    }

    fn sleepUs(s: *Stress, us: i64) void {
        std.Io.sleep(s.io, .fromMicroseconds(us), .awake) catch {};
    }

    fn now(s: *Stress) i96 {
        return std.Io.Clock.awake.now(s.io).toNanoseconds();
    }

    fn client(s: *Stress, seed: u64) void {
        var prng = std.Random.DefaultPrng.init(seed);
        while (!s.halt.load(.acquire)) {
            s.submit(prng.random()) catch return s.failed.store(true, .release);
            s.sleepUs(prng.random().uintLessThan(u16, 1500));
            while (s.count() > most_waiting and !s.halt.load(.acquire)) s.sleepUs(500);
        }
    }

    fn count(s: *Stress) usize {
        s.mu.lockUncancelable(s.io);
        defer s.mu.unlock(s.io);
        return s.waiting.items.len;
    }

    /// One request of 1 to 6 pictures, as payloads or as sources, some of them covered by its resume.
    fn submit(s: *Stress, r: std.Random) Allocator.Error!void {
        const q = try s.gpa.create(Request);
        errdefer s.gpa.destroy(q);
        q.* = .{ .arena = .init(s.gpa), .cancel = r.uintLessThan(u8, 5) == 0, .whole = r.boolean() };
        errdefer q.arena.deinit();
        const a = q.arena.allocator();
        q.images = try a.alloc(Image, 1 + r.uintLessThan(usize, 6));
        q.which = try a.alloc(usize, q.images.len);
        var at: u32 = r.uintLessThan(u32, 5);
        const lazy = r.boolean();
        for (q.images, q.which) |*im, *w| {
            w.* = r.uintLessThan(usize, pictures);
            const payload = try payloadOf(a, w.*);
            im.* = .{ .at = at, .tokens = tokensOf(w.*), .bytes = &.{}, .digest = lanes.image_key.imageDigest(payload) };
            if (lazy) im.source = payload[0..1] else im.bytes = payload;
            at += im.tokens + r.uintLessThan(u32, 3);
        }
        if (r.uintLessThan(u8, 3) == 0) q.from = r.uintLessThan(u32, at + 4);
        s.mu.lockUncancelable(s.io);
        defer s.mu.unlock(s.io);
        try s.waiting.ensureUnusedCapacity(s.gpa, 1);
        const h = s.e.hook();
        h.start(h.ctx, q.images, q.from, .{ .ctx = q, .call = Request.wake });
        s.waiting.appendAssumeCapacity(q);
    }

    /// The oldest request that is ready or was cancelled.
    fn pick(s: *Stress) ?*Request {
        const h = s.e.hook();
        s.mu.lockUncancelable(s.io);
        defer s.mu.unlock(s.io);
        for (s.waiting.items, 0..) |q, i| if (q.cancel or h.ready(h.ctx, q.images)) return s.waiting.orderedRemove(i);
        return null;
    }

    /// Takes the rows of `q`'s pictures and compares each byte.
    fn take(s: *Stress, q: *Request, n: *Counts) !void {
        for (q.images, q.which, 0..) |im, picture, k| {
            if (!q.whole and im.at + im.tokens <= q.from) continue;
            var out: std.ArrayList(u8) = .empty;
            defer out.deinit(s.gpa);
            const got = try s.e.take(q.images, k, s.gpa, &out);
            if (got != tokensOf(picture) or out.items.len != got * row_bytes) return error.WrongRowCount;
            for (out.items, 0..) |b, i| if (b != rowByte(picture, i)) return error.WrongRows;
            n.taken += 1;
        }
        n.served += 1;
    }

    /// The lane host's side: rounds that hold the tower, slices, free spells; requests taken and forgotten one by one.
    fn serve(s: *Stress, done: *std.ArrayList(*Request)) !Counts {
        var n: Counts = .{};
        var prng = std.Random.DefaultPrng.init(s.o.seed);
        const r = prng.random();
        const h = s.e.hook();
        const end = s.now() + @as(i96, s.o.ms) * std.time.ns_per_ms;
        var last = s.now();
        while (s.now() < end or s.count() > 0) {
            if (s.now() >= end) s.halt.store(true, .release);
            if (s.failed.load(.acquire)) return error.OutOfMemory;
            if (s.now() - last > stall_ns) return error.Stalled;
            switch (r.uintLessThan(u8, 4)) {
                0, 1 => {
                    h.hold.?(h.ctx);
                    s.sleepUs(100);
                    h.slice.?(h.ctx, r.uintLessThan(u64, 400_000));
                },
                2 => h.release.?(h.ctx),
                else => {},
            }
            try done.ensureUnusedCapacity(s.gpa, 1);
            const q = s.pick() orelse {
                h.release.?(h.ctx);
                s.sleepUs(50);
                continue;
            };
            done.appendAssumeCapacity(q);
            defer h.forget(h.ctx, q.images);
            if (q.cancel) n.cancelled += 1 else try s.take(q, &n);
            last = s.now();
        }
        return n;
    }

    /// The clients end, what they left waiting is forgotten and the tower runs free.
    fn leave(s: *Stress, clients: []const std.Thread) void {
        s.halt.store(true, .release);
        for (clients) |t| t.join();
        const h = s.e.hook();
        for (s.waiting.items) |q| h.forget(h.ctx, q.images);
        h.release.?(h.ctx);
    }

    fn jobsLeft(s: *Stress) usize {
        s.e.lock();
        defer s.e.unlock();
        return s.e.jobs.items.len;
    }
};

/// Runs for `o.ms`, then until every request has finished; a stall, wrong rows or a charge left over is an error.
pub fn run(gpa: Allocator, io: std.Io, o: Options) !Counts {
    var s: Stress = .{ .gpa = gpa, .io = io, .o = o };
    s.e = enc.Encoder.init(gpa, io, s.tower(), cap_rows);
    s.e.options = .{ .rows_cache_bytes = o.cache, .rows_budget_bytes = o.budget };
    var done: std.ArrayList(*Request) = .empty; // kept until the encoder stopped: it may still wake them
    defer {
        for ([_]*std.ArrayList(*Request){ &done, &s.waiting }) |list| {
            for (list.items) |q| {
                q.arena.deinit();
                gpa.destroy(q);
            }
            list.deinit(gpa);
        }
    }
    try s.e.start();
    defer s.e.stop();
    var threads: [4]std.Thread = undefined;
    var started: usize = 0;
    defer s.leave(threads[0..started]);
    for (&threads, 0..) |*t, i| {
        t.* = try std.Thread.spawn(.{}, Stress.client, .{ &s, o.seed * 10 + i });
        started += 1;
    }
    const n = try s.serve(&done);
    s.leave(threads[0..started]);
    started = 0;
    const last = s.now();
    while (s.jobsLeft() > 0) : (s.sleepUs(500)) if (s.now() - last > stall_ns) return error.Stalled;
    s.e.lock();
    defer s.e.unlock();
    return if (s.e.charged == 0 and s.e.cache.used <= o.cache) n else error.ChargeLeft;
}

/// Build this file as the root with core/lanes/lanes.zig as its module `lanes`, and libc.
pub fn main(init: std.process.Init) !void {
    var dbg: std.heap.DebugAllocator(.{ .thread_safe = true }) = .init;
    var args = init.minimal.args.iterate();
    _ = args.next();
    var v = [_]u64{ 10, 1, 4000, 6000 };
    for (&v) |*x| x.* = try std.fmt.parseInt(u64, args.next() orelse break, 10);
    const n = try run(dbg.allocator(), init.io, .{ .ms = v[0] * 1000, .seed = v[1], .cache = v[2], .budget = v[3] });
    std.debug.print("served {d}, cancelled {d}, pictures compared {d}\n", .{ n.served, n.cancelled, n.taken });
    if (dbg.deinit() != .ok) return error.Leak;
}

test "random picture requests keep finishing with the rows cache and the budget on, alone and together" {
    for ([_][2]usize{ .{ 4000, 0 }, .{ 0, 6000 }, .{ 4000, 6000 } }) |c| {
        const n = try run(std.testing.allocator, std.testing.io, .{ .ms = 300, .cache = c[0], .budget = c[1] });
        try std.testing.expect(n.taken > 0);
    }
}
