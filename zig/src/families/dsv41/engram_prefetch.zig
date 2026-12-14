//! Continuous 3-slot Engram prefetch ring: reads L1 then L14 across chunks ahead of GPU execution; joined on fill_seq.
const std = @import("std");
const Config = @import("config.zig").Config;
const NextLen = *const fn (start: usize, len: usize, replay: usize) usize;

pub const ring_slots: usize = 3;

pub const ReadFn = *const fn (ctx: *anyopaque, c: *const Config, seq: []const i32, start: usize, n: usize, layer_idx: usize, out: []u16) anyerror!void;

pub const Slot = struct {
    start: usize = 0,
    n: usize = 0,
    active: bool = false,
    ready: [2]bool = .{ false, false },
    consumed: [2]bool = .{ false, false },
    rows: [2][]u16 = .{ &.{}, &.{} },
};

pub const Ring = struct {
    gpa: std.mem.Allocator,
    io: std.Io,
    mutex: std.Io.Mutex = .init,
    cond: std.Io.Condition = .init,
    slots: [ring_slots]Slot = .{ .{}, .{}, .{} },
    cap: usize,
    row_u16: usize, // u16 elements per token row: (hi - lo) * row_w
    n_layers: usize,
    // Active fill job (protected by mutex while thread is running)
    thread: ?std.Thread = null,
    stop_req: bool = false,
    err: ?anyerror = null,
    seq: []const i32 = &.{},
    next_len: NextLen,
    replay: usize = 0,
    next_start: usize = 0,
    ctx: ?*anyopaque = null,
    cfg: ?*const Config = null,
    read_fn: ?ReadFn = null,


    pub fn init(gpa: std.mem.Allocator, io: std.Io, cap: usize, row_u16: usize, n_layers: usize, next_len: NextLen) !*Ring {
        const r = try gpa.create(Ring);
        errdefer gpa.destroy(r);
        r.* = .{
            .gpa = gpa,
            .io = io,
            .cap = cap,
            .row_u16 = row_u16,
            .n_layers = @min(2, n_layers),
            .next_len = next_len,
        };
        var allocated: usize = 0;
        errdefer {
            for (0..allocated) |k| {
                const s = k / 2;
                const j = k % 2;
                if (r.slots[s].rows[j].len > 0) gpa.free(r.slots[s].rows[j]);
            }
        }
        for (0..ring_slots) |s| {
            for (0..r.n_layers) |j| {
                r.slots[s].rows[j] = try gpa.alloc(u16, cap * row_u16);
                allocated = s * 2 + j + 1;
            }
        }
        return r;
    }

    pub fn deinit(r: *Ring) void {
        r.stop();
        for (&r.slots) |*sl| {
            for (&sl.rows) |*b| if (b.len > 0) r.gpa.free(b.*);
        }
        r.gpa.destroy(r);
    }

    /// Stop the background reader thread (if running) and clear all slot assignments.
    pub fn stop(r: *Ring) void {
        if (r.thread) |th| {
            r.mutex.lockUncancelable(r.io);
            r.stop_req = true;
            r.cond.broadcast(r.io);
            r.mutex.unlock(r.io);
            th.join();
            r.thread = null;
        }
        r.stop_req = false;
        r.err = null;
        r.seq = &.{};
        r.replay = 0;
        r.next_start = 0;
        for (&r.slots) |*sl| {
            sl.active = false;
            sl.ready = .{ false, false };
            sl.consumed = .{ false, false };
        }
    }

    /// The consumer visits slots in order. Never predict a fixed stride: a resumed
    /// prefix and the final cache keep point may both split the execution grid.
    pub fn covers(r: *Ring, start: usize, n: usize) bool {
        if (r.thread == null) return false;
        r.mutex.lockUncancelable(r.io);
        defer r.mutex.unlock(r.io);
        for (r.slots) |sl| if (sl.active and sl.start == start and sl.n == n) return true;
        return false;
    }

    pub fn ensureStarted(r: *Ring, ctx: *anyopaque, cfg: *const Config, read_fn: ReadFn, full_seq: []const i32, start: usize, n: usize, replay: usize) !void {
        if (r.n_layers == 0 or n == 0 or n > r.cap or start > full_seq.len or n > full_seq.len - start) return error.BadPrefetch;
        if (n != r.next_len(start, full_seq.len, replay)) return error.BadPrefetch;
        if (full_seq.ptr == r.seq.ptr and full_seq.len == r.seq.len and replay == r.replay and r.covers(start, n)) return;
        r.stop();
        r.ctx = ctx;
        r.cfg = cfg;
        r.read_fn = read_fn;
        r.seq = full_seq;
        r.replay = replay;
        r.next_start = start;
        r.stop_req = false;
        r.err = null;
        r.assignFreeSlotsLocked();
        r.thread = try std.Thread.spawn(.{}, workerLoop, .{r});
    }

    /// Wait for a layer of an assigned sub-chunk; the in-order consumer must free a slot before future work can be assigned.
    pub fn waitLayer(r: *Ring, sub_start: usize, sub_n: usize, layer_idx: usize) ![]const u16 {
        r.mutex.lockUncancelable(r.io);
        defer r.mutex.unlock(r.io);
        while (true) {
            if (r.err) |e| return e;
            if (r.stop_req) return error.Aborted;
            for (&r.slots) |*sl| {
                if (sl.active and sl.start <= sub_start and sub_start + sub_n <= sl.start + sl.n) {
                    if (sl.ready[layer_idx]) {
                        return sl.rows[layer_idx][(sub_start - sl.start) * r.row_u16 ..][0 .. sub_n * r.row_u16];
                    }
                    break;
                }
            } else return error.BadPrefetch;
            r.cond.waitUncancelable(r.io, &r.mutex);
        }
    }

    /// Mark layer_idx consumed once its final sub-chunk uploads; frees slot when done and wakes reader.
    pub fn consumeLayer(r: *Ring, sub_end: usize, layer_idx: usize) void {
        r.mutex.lockUncancelable(r.io);
        defer r.mutex.unlock(r.io);
        for (&r.slots) |*sl| {
            if (sl.active and sub_end == sl.start + sl.n) {
                sl.consumed[layer_idx] = true;
                var all_done = true;
                for (0..r.n_layers) |j| if (!sl.consumed[j]) {
                    all_done = false;
                };
                if (all_done) {
                    sl.active = false;
                    sl.ready = .{ false, false };
                    sl.consumed = .{ false, false };
                    r.assignFreeSlotsLocked();
                    r.cond.broadcast(r.io);
                }
                return;
            }
        }
    }

    fn assignFreeSlotsLocked(r: *Ring) void {
        while (r.next_start < r.seq.len) {
            var free_idx: ?usize = null;
            for (r.slots, 0..) |sl, i| if (!sl.active) {
                free_idx = i;
                break;
            };
            const idx = free_idx orelse break;
            const nn = r.next_len(r.next_start, r.seq.len, r.replay);
            r.slots[idx].start = r.next_start;
            r.slots[idx].n = nn;
            r.slots[idx].active = true;
            r.slots[idx].ready = .{ false, false };
            r.slots[idx].consumed = .{ false, false };
            r.next_start += nn;
        }
    }

    fn workerLoop(r: *Ring) void {
        while (true) {
            r.mutex.lockUncancelable(r.io);
            r.assignFreeSlotsLocked();
            var pick_slot: ?usize = null;
            var pick_layer: usize = 0;
            while (!r.stop_req and r.err == null) {
                // Pick the active slot with smallest start and an unread layer, reading L1 before L14.
                pick_slot = null;
                var best_start: usize = std.math.maxInt(usize);
                for (r.slots, 0..) |sl, si| {
                    if (!sl.active) continue;
                    for (0..r.n_layers) |j| {
                        if (!sl.ready[j]) {
                            if (sl.start < best_start) {
                                best_start = sl.start;
                                pick_slot = si;
                                pick_layer = j;
                            }
                            break;
                        }
                    }
                }
                if (pick_slot != null) break;
                r.cond.waitUncancelable(r.io, &r.mutex);
                r.assignFreeSlotsLocked();
            }
            if (r.stop_req or r.err != null) {
                r.mutex.unlock(r.io);
                return;
            }
            const si = pick_slot.?;
            const j = pick_layer;
            const start = r.slots[si].start;
            const n = r.slots[si].n;
            const out = r.slots[si].rows[j][0 .. n * r.row_u16];
            const seq = r.seq[0 .. start + n];
            const ctx = r.ctx.?;
            const cfg = r.cfg.?;
            const read_fn = r.read_fn.?;
            r.mutex.unlock(r.io);

            read_fn(ctx, cfg, seq, start, n, j, out) catch |e| {
                r.mutex.lockUncancelable(r.io);
                r.err = e;
                r.cond.broadcast(r.io);
                r.mutex.unlock(r.io);
                return;
            };

            r.mutex.lockUncancelable(r.io);
            r.slots[si].ready[j] = true;
            r.cond.broadcast(r.io);
            r.mutex.unlock(r.io);
        }
    }
};

test "engram prefetch ring advances continuously across 5 chunks and stops cleanly" {
    var threaded = std.Io.Threaded.init(std.testing.allocator, .{});
    defer threaded.deinit();
    const io = threaded.io();
    const ring = try Ring.init(std.testing.allocator, io, 4, 2, 2, struct {
        fn next(start: usize, len: usize, _: usize) usize {
            return @min(4, len - start);
        }
    }.next);
    defer ring.deinit();
    const Ctx = struct {
        reads: std.atomic.Value(usize) = .init(0),
        fn read(ptr: *anyopaque, _: *const Config, seq: []const i32, start: usize, n: usize, layer_idx: usize, out: []u16) anyerror!void {
            const self: *@This() = @ptrCast(@alignCast(ptr));
            _ = self.reads.fetchAdd(1, .monotonic);
            for (0..n) |i| {
                out[i * 2 + 0] = @intCast(seq[start + i]);
                out[i * 2 + 1] = @intCast(layer_idx * 100 + start + i);
            }
        }
    };
    var ctx: Ctx = .{};
    var cfg: Config = undefined;
    var seq: [18]i32 = undefined;
    for (&seq, 0..) |*v, i| v.* = @intCast(i + 1);
    try ring.ensureStarted(&ctx, &cfg, Ctx.read, &seq, 0, 4, seq.len);
    try std.testing.expectError(error.BadPrefetch, ring.waitLayer(3, 2, 0)); // crosses two assigned slots
    try std.testing.expectError(error.BadPrefetch, ring.waitLayer(12, 1, 0)); // not assigned until a slot is consumed
    try std.testing.expectError(error.BadPrefetch, ring.ensureStarted(&ctx, &cfg, Ctx.read, &seq, 0, 3, seq.len));
    var pos: usize = 0;
    while (pos < seq.len) {
        const n = @min(4, seq.len - pos);
        try std.testing.expect(ring.covers(pos, n));
        for (0..2) |l| {
            const h0 = try ring.waitLayer(pos, n / 2, l);
            try std.testing.expectEqual(@as(u16, @intCast(pos + 1)), h0[0]);
            const h1 = try ring.waitLayer(pos + n / 2, n - n / 2, l);
            try std.testing.expectEqual(@as(u16, @intCast(pos + n / 2 + 1)), h1[0]);
            ring.consumeLayer(pos + n, l);
        }
        pos += n;
    }
    ring.stop();
    try std.testing.expectEqual(@as(usize, 10), ctx.reads.load(.monotonic));
}
