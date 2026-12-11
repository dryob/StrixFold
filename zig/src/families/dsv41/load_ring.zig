//! A reader thread fills a small ring of pinned host buffers with positional reads of one contiguous file range; the
//! loader consumes the pieces in file order (uploading with asynchronous copies) and hands a piece back for reuse only
//! after the copy that read it was queued behind an event. One range at a time: start(), view(), releaseBefore(),
//! finish(). The bytes and their destinations are the caller's; the ring only moves them.
const std = @import("std");
const dio = @import("core").direct_io;
const gpu = @import("gpu");

/// A positional read of `len` bytes at `offset` (both 4 KiB aligned, as direct_io reads are) into `dst`.
pub const ReadFn = *const fn (ctx: *anyopaque, dst: dio.Buffer, offset: u64, len: usize) anyerror!void;

pub const default_slots = 4;
pub const default_piece = 64 << 20;

pub const Ring = struct {
    gpa: std.mem.Allocator,
    /// null: host-only slots (the tests); else hipHostMalloc'd buffers and events on `stream`.
    d: ?*const gpu.Driver = null,
    stream: ?gpu.Stream = null,
    piece: usize = default_piece,
    slots: []Slot = &.{},
    ctx: *anyopaque = undefined,
    read_fn: ReadFn = undefined,

    base: u64 = 0,
    need: usize = 0,
    n_pieces: usize = 0,
    thread: ?std.Thread = null,

    read_done: std.atomic.Value(usize) = .init(0), // pieces [0, read_done) are in their slots
    released: std.atomic.Value(usize) = .init(0), // pieces [0, released) may be read into again
    next_release: usize = 0,
    cancel: std.atomic.Value(bool) = .init(false),
    failed: std.atomic.Value(bool) = .init(false),
    /// @intFromError of the read error behind `failed` (0: none); written before the release of `failed`.
    err_code: std.atomic.Value(u16) = .init(0),

    /// Bytes actually read and the time the reads took (the reader thread, cumulative since init).
    read_bytes: u64 = 0,
    read_ns: u64 = 0,

    pub const Slot = struct {
        buf: []align(dio.alignment) u8,
        pin: ?gpu.HostBuffer = null,
        ev: ?gpu.Event = null,
        /// The allocator of a host-only slot (the tests); prod slots are `pin`'s.
        host_gpa: ?std.mem.Allocator = null,
        len: usize = 0,
        state: enum { free, full } = .free,
    };

    pub const View = struct {
        first: []const u8,
        /// The bytes continuing into the next piece (empty when the range fits its piece).
        second: []const u8 = &.{},
        pub fn len(v: View) usize {
            return v.first.len + v.second.len;
        }
    };

    /// `nslots` pieces of `piece` bytes (a multiple of the direct-read alignment). `d`/`stream` null: a host ring for
    /// the tests, whose slots come from page_allocator.
    pub fn init(gpa: std.mem.Allocator, d: ?*const gpu.Driver, stream: ?gpu.Stream, nslots: usize, piece: usize) !Ring {
        if (nslots == 0 or piece == 0 or piece % dio.alignment != 0) return error.Invalid;
        const slots = try gpa.alloc(Slot, nslots);
        errdefer gpa.free(slots);
        var made: usize = 0;
        errdefer for (slots[0..made]) |*s| freeSlot(s);
        for (slots, 0..) |*s, i| {
            s.* = .{ .buf = undefined };
            if (d) |drv| {
                // hipHostMalloc's pages are page-aligned in practice; keep room to align the slice when they are not.
                const pin = try gpu.HostBuffer.alloc(drv, piece + dio.alignment);
                s.pin = pin;
                errdefer if (s.pin) |*p| p.free();
                const at = std.mem.alignForward(usize, @intFromPtr(pin.bytes.ptr), dio.alignment);
                s.buf = @as([*]align(dio.alignment) u8, @ptrFromInt(at))[0..piece];
                s.ev = try gpu.Event.init(drv, false);
            } else {
                s.buf = try gpa.alignedAlloc(u8, .fromByteUnits(dio.alignment), piece);
                s.host_gpa = gpa;
            }
            made = i + 1;
        }
        return .{ .gpa = gpa, .d = d, .stream = stream, .piece = piece, .slots = slots };
    }

    pub fn deinit(r: *Ring) void {
        r.finish();
        // Every copy reading a slot was queued on the loader stream; wait for them before the pages go back.
        if (r.stream) |s| s.synchronize() catch {};
        for (r.slots) |*s| freeSlot(s);
        r.gpa.free(r.slots);
        r.slots = &.{};
    }

    fn freeSlot(s: *Slot) void {
        if (s.ev) |*e| e.deinit();
        if (s.pin) |*p| p.free();
        s.ev = null;
        s.pin = null;
        if (s.host_gpa) |a| if (s.buf.len > 0) a.free(s.buf);
        s.host_gpa = null;
        s.len = 0;
        s.state = .free;
    }

    /// Reads [lo, hi) of the file (lo and hi unaligned as the cache's entries are) through the ring.
    pub fn start(r: *Ring, lo: u64, hi: u64, ctx: *anyopaque, read_fn: ReadFn) !void {
        r.finish();
        if (hi <= lo) return error.Empty;
        // A previous range's copies may still be reading the slots.
        if (r.stream) |s| try s.synchronize();
        for (r.slots) |*s| s.state = .free;
        r.base = std.mem.alignBackward(u64, lo, dio.alignment);
        r.need = dio.span(lo, @intCast(hi - lo));
        r.n_pieces = (r.need + r.piece - 1) / r.piece;
        r.ctx = ctx;
        r.read_fn = read_fn;
        r.next_release = 0;
        r.read_done.store(0, .monotonic);
        r.released.store(0, .monotonic);
        r.cancel.store(false, .monotonic);
        r.failed.store(false, .monotonic);
        r.err_code.store(0, .monotonic);
        r.thread = try std.Thread.spawn(.{}, run, .{r});
    }

    /// Waits for the end of a range and lets the reader go (the caller has every byte it needs).
    pub fn finish(r: *Ring) void {
        r.cancel.store(true, .release);
        if (r.thread) |t| {
            t.join();
            r.thread = null;
        }
    }

    fn fail(r: *Ring, e: anyerror) void {
        r.err_code.store(@intCast(@intFromError(e)), .monotonic);
        r.failed.store(true, .release);
    }

    fn errGet(r: *Ring) anyerror {
        const code = r.err_code.load(.acquire);
        return if (code == 0) error.ReadFailed else @errorFromInt(code);
    }

    fn run(r: *Ring) void {
        r.readLoop() catch |e| r.fail(e);
    }

    fn readLoop(r: *Ring) !void {
        var p: usize = 0;
        while (p < r.n_pieces) : (p += 1) {
            while (p >= r.released.load(.acquire) + r.slots.len) {
                if (r.cancel.load(.acquire)) return;
                if (r.failed.load(.acquire)) return;
                std.Thread.yield() catch {};
            }
            if (r.cancel.load(.acquire) or r.failed.load(.acquire)) return;
            const slot = &r.slots[p % r.slots.len];
            // The consumer released this slot only after queueing its last copy behind the event.
            if (p >= r.slots.len) if (slot.ev) |ev| try ev.synchronize();
            const at = r.base + @as(u64, @intCast(p)) * @as(u64, r.piece);
            const len = @min(r.piece, r.need - p * r.piece);
            const t0 = nowNs();
            try r.read_fn(r.ctx, slot.buf, at, len);
            r.read_ns += nowNs() - t0;
            r.read_bytes += @as(u64, dio.span(at, len));
            slot.len = len;
            slot.state = .full;
            r.read_done.store(p + 1, .release);
        }
    }

    fn waitPiece(r: *Ring, p: usize) !void {
        while (r.read_done.load(.acquire) <= p) {
            if (r.failed.load(.acquire)) return r.errGet();
            if (r.cancel.load(.acquire)) return error.Cancelled;
            std.Thread.yield() catch {};
        }
    }

    /// The bytes [abs, abs + len) of the current range, in one or two slot slices. The caller must not hold a view
    /// across releaseBefore(abs of a later item); the ring keeps the pieces until then.
    pub fn view(r: *Ring, abs: u64, len: usize) !View {
        if (len == 0) return .{ .first = &.{} };
        if (abs < r.base or abs + @as(u64, @intCast(len)) > r.base + @as(u64, @intCast(r.need))) return error.OutOfRange;
        const rel: usize = @intCast(abs - r.base);
        const p = rel / r.piece;
        const off = rel % r.piece;
        if (p >= r.n_pieces) return error.OutOfRange;
        try r.waitPiece(p);
        const slot = &r.slots[p % r.slots.len];
        if (off >= slot.len) return error.OutOfRange;
        if (off + len <= slot.len) return .{ .first = slot.buf[off..][0..len] };
        const first = slot.buf[off..slot.len];
        const rest = len - first.len;
        if (p + 1 >= r.n_pieces) return error.OutOfRange;
        try r.waitPiece(p + 1);
        const next = &r.slots[(p + 1) % r.slots.len];
        if (rest > next.len) return error.TooLong;
        return .{ .first = first, .second = next.buf[0..rest] };
    }

    /// Hands back every piece that ends at or before `abs`; the copies that read them must already be queued.
    pub fn releaseBefore(r: *Ring, abs: u64) void {
        if (abs <= r.base) return;
        const end = @min(r.n_pieces, @as(usize, @intCast((abs - r.base) / @as(u64, r.piece))));
        while (r.next_release < end) : (r.next_release += 1) {
            const slot = &r.slots[r.next_release % r.slots.len];
            if (r.stream) |s| if (slot.ev) |ev| ev.record(s) catch {};
            slot.state = .free;
            r.released.store(r.next_release + 1, .release);
        }
    }

    /// The bytes a piece holds (tests: the partial last piece).
    pub fn pieceLen(r: *const Ring, p: usize) usize {
        return @min(r.piece, r.need - p * r.piece);
    }
};

fn nowNs() u64 {
    var ts: std.c.timespec = undefined;
    _ = std.c.clock_gettime(.MONOTONIC, &ts);
    return @as(u64, @intCast(ts.sec)) * std.time.ns_per_s + @as(u64, @intCast(ts.nsec));
}

// -- tests -----------------------------------------------------------------------------------------------------

const TestSource = struct {
    fail_at: ?u64 = null,

    fn byteAt(off: u64) u8 {
        return @truncate(off *% 131 +% 7);
    }

    fn read(ctx: *anyopaque, dst: dio.Buffer, offset: u64, len: usize) anyerror!void {
        const t: *TestSource = @ptrCast(@alignCast(ctx));
        if (t.fail_at) |at| if (offset >= at) return error.ReadFailed;
        const lo = std.mem.alignBackward(u64, offset, dio.alignment);
        const n = dio.span(offset, len);
        if (n > dst.len) return error.BufferTooSmall;
        for (0..n) |k| dst[k] = byteAt(lo + k);
    }
};

fn expectRange(r: *Ring, lo: u64, hi: u64) !void {
    var at = lo;
    while (at < hi) {
        const n: usize = @intCast(@min(hi - at, 1000));
        const v = try r.view(at, n);
        try std.testing.expectEqual(n, v.len());
        for (v.first, 0..) |b, k| try std.testing.expectEqual(TestSource.byteAt(at + k), b);
        for (v.second, 0..) |b, k| try std.testing.expectEqual(TestSource.byteAt(at + v.first.len + k), b);
        at += n;
        r.releaseBefore(at);
    }
}

test "ring: pieces arrive in order, span piece boundaries, and the partial last piece" {
    var src: TestSource = .{};
    var r = try Ring.init(std.testing.allocator, null, null, 2, 8192);
    defer r.deinit();
    const lo: u64 = 123;
    const hi: u64 = lo + 10_000; // not a piece multiple, and off the alignment grid
    try r.start(lo, hi, &src, TestSource.read);
    try expectRange(&r, lo, hi);
    r.finish();
    try std.testing.expectEqual(@as(usize, 2), r.n_pieces);
    try std.testing.expectEqual(@as(usize, 8192), r.pieceLen(0));
    try std.testing.expect(r.pieceLen(1) < 8192);
    try std.testing.expect(r.read_bytes >= r.need);
}

test "ring: a read error mid-ring reaches the consumer and the ring still tears down" {
    var src: TestSource = .{ .fail_at = 4096 };
    var r = try Ring.init(std.testing.allocator, null, null, 2, 4096);
    defer r.deinit();
    try r.start(0, 10_000, &src, TestSource.read);
    try expectRange(&r, 0, 4096); // the first piece is fine
    try std.testing.expectError(error.ReadFailed, r.view(4096, 1000));
    r.finish();
}

test "ring: a second range reuses the slots after the first" {
    var src: TestSource = .{};
    var r = try Ring.init(std.testing.allocator, null, null, 2, 4096);
    defer r.deinit();
    try r.start(100, 5000, &src, TestSource.read);
    try expectRange(&r, 100, 5000);
    r.finish();
    try r.start(9000, 9001 + 8192, &src, TestSource.read);
    try expectRange(&r, 9000, 9001 + 8192);
    r.finish();
}
