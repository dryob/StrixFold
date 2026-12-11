//! Tier S (TF_DS_R9700=shared, every rank alike; default off): the shared expert of every block leaves the TP pair.
//! Rank 1 adds nothing for it; rank 0 sends each decode layer's input rows to a helper process (another GPU, its own
//! KFD process) through a host slab and adds the helper's full-width rows to its MoE partial before the gather
//! (r9700.hip's send and await). Prompt chunks are untouched, and so is the drafter unless TF_DS_DRAFT_EXPERTS=r9700
//! sends its blocks' whole MoE to the same helper (draft.zig moeRemote: layers 40 and up, a failed request of a pass
//! read after it by passFailure, the breaker tripped by lanes.zig with nothing run again). A refusal or a missed deadline sets the
//! sticky `failed` on the device; `check` (after the round's synchronize, before its tokens are used) then refuses
//! the round with R9700Failed. The fallback is lanes.zig's: the breaker trips (`tripped`), rank 0 tells rank 1 (a redo
//! frame) and both run that round again without the offload, as every round after it (a decode round leaves the same
//! state when it runs twice: TF_DS_ROUND_TWICE's test).
//! The report (the log's "r9700:" lines: at a trip, when the model closes, and every TF_DS_R9700_REPORT replies) is
//! split by what a request was for (Class): the kernels count every request alike in State, whose layout is the
//! kit's, so the host takes the counters' change after each round and after each drafter pass (harvest).
const std = @import("std");
const gpu = @import("gpu");

pub const magic: u64 = 0x5446523937303031;
pub const abi: u32 = 1;
pub const rows_max = 16;
pub const dims = 5120;
pub const slab_bytes = 495616;

/// The slab's header fields the host reads (the helper's slab.h: each on its own 64-byte line).
const off = struct {
    const magic_ = 0;
    const abi_ = 64;
    const epoch = 128;
    const req_seq = 192;
    const done_seq = 256;
    const heartbeat_ns = 512;
};

/// r9700.hip's R9State: rank 0's own mapped coherent words.
pub const State = extern struct {
    failed: u32,
    reason: u32,
    epoch: u32,
    pad: u32,
    seq: u64,
    publish: u64,
    sent: u64,
    ok: u64,
    wait_sum: u64,
    wait_max: u64,
    late: u64,
    soft_ticks: u64,
    total_sum: u64,
    total_max: u64,
    // per row count (index rows - 1)
    n_r: [rows_max]u64,
    wait_r: [rows_max]u64,
    waitmax_r: [rows_max]u64,
    total_r: [rows_max]u64,
    totalmax_r: [rows_max]u64,
    waited_r: [rows_max]u64,
};

comptime {
    std.debug.assert(@sizeOf(State) == 96 + 6 * 8 * rows_max);
}

pub const params = struct {
    pub const Send = extern struct { slab: u64, x: u64, state: u64, rows: u32, layer: u32 };
    pub const Await = extern struct { slab: u64, out: u64, state: u64, rows: u32, deadline: u64 };
};

// CUDA shares the model type but has no Tier S kernels or kit.
const SendK = if (gpu.backend == .hip) gpu.Kernel("r9700.send", params.Send) else void;
const AwaitK = if (gpu.backend == .hip) gpu.Kernel("r9700.await", params.Await) else void;

extern "c" fn mlock(addr: *const anyopaque, len: usize) c_int;

/// TF_DS_R9700=shared (model.zig sets it before the plan text): the mode both ranks start in.
pub var shared: bool = false;
/// The breaker, sticky until the pair restarts: the offload failed once (rank 0 saw it after a round, rank 1 heard it
/// in rank 0's redo frame), so every later round runs as without TF_DS_R9700, the shared expert on both ranks again.
pub var tripped: bool = false;
/// Rank 0, after a trip: when it happened (Model.now's ns) and how often; the offload is tried again TF_DS_R9700_REARM_S
/// (default 30; 0: never) after a trip, at most TF_DS_R9700_REARM_MAX (20) times in the pair's life. (Seen in the
/// soak of 10 Dec: memory reclaim evicted the GPUs' queues for 7.5 ms, one round missed its 5 ms deadline, and the
/// offload would have stayed off for good.)
pub var tripped_at: u64 = 0;
pub var trips: u32 = 0;
pub var rearm_ns: u64 = 30 * std.time.ns_per_s;
pub var rearm_max: u32 = 20;

/// Rank 0: the breaker trips.
pub fn trip(now_ns: u64) void {
    tripped = true;
    tripped_at = now_ns;
    trips += 1;
}

/// Rank 0: whether a re-arm is due.
pub fn rearmDue(now_ns: u64) bool {
    return shared and tripped and rearm_ns != 0 and trips <= rearm_max and now_ns -% tripped_at >= rearm_ns;
}

/// This one round runs as without the offload on both ranks (its rows are more than the slab holds): set by lanes.zig
/// around the round on rank 0, and on rank 1 by rank 0's `plain` frame. Nothing trips.
pub var plain_round: bool = false;

/// Whether this round runs with the shared expert offloaded.
pub fn active() bool {
    return shared and !tripped and !plain_round;
}

/// TF_DS_R9700_ROWS (rank 0; 1..16, default 16): a round of more rows than this runs plain on both ranks.
pub var rows_cap: usize = rows_max;

/// Whether a round of `rows` rows is offloaded.
pub fn fits(rows: usize) bool {
    return rows <= rows_cap;
}

/// TF_DS_R9700_REPORT (each rank its own): the number, null when unset, empty or 0 (the default: off).
pub fn reportSetting() error{BadSetting}!?u64 {
    const v = std.c.getenv("TF_DS_R9700_REPORT") orelse return null;
    if (std.mem.span(v).len == 0) return null;
    const n = std.fmt.parseInt(u64, std.mem.span(v), 10) catch return error.BadSetting;
    return if (n == 0) null else n;
}

/// What a request was for, in the report: a decode round's shared-expert layers, or a drafter pass's stages
/// (TF_DS_DRAFT_EXPERTS=r9700: layers 40 and up).
pub const Class = enum(u1) { shared, drafter };
const class_names = [_][]const u8{ "shared-expert layers", "drafter stages" };

/// One class's counters on the host, in wall-clock ticks as State's: replies, those whose exposed wait passed the
/// soft bound, the exposed wait (the await's own wait) and the time from the publish to the reply seen, each as a sum
/// and a maximum, and the same by the request's rows (index rows - 1) with the replies not yet there at the await.
pub const Counters = struct {
    ok: u64 = 0,
    late: u64 = 0,
    wait_sum: u64 = 0,
    wait_max: u64 = 0,
    total_sum: u64 = 0,
    total_max: u64 = 0,
    n_r: [rows_max]u64 = @splat(0),
    wait_r: [rows_max]u64 = @splat(0),
    waitmax_r: [rows_max]u64 = @splat(0),
    total_r: [rows_max]u64 = @splat(0),
    totalmax_r: [rows_max]u64 = @splat(0),
    waited_r: [rows_max]u64 = @splat(0),
};

/// r9700.hip's reasons for the sticky `failed` (State.reason).
const reason_names = [_][]const u8{ "?", "slab header", "a request still outstanding", "deadline", "another helper epoch", "done past seq", "helper status", "rows", "a reply row is not finite" };

pub const R9700 = struct {
    map: []align(std.heap.page_size_min) u8,
    slab: gpu.HostBuffer,
    slab_dev: u64,
    state_buf: gpu.HostBuffer,
    state: *State,
    state_dev: u64,
    send: SendK,
    wait: AwaitK,
    deadline_ticks: u64,
    hz: u64,
    logged_ok: u64 = 0,
    told: bool = false,
    stale_ns: u64 = 1_500_000_000,
    // the report's split (harvest): State's sums as the last harvest read them, and each class's counters
    seen: Counters = .{},
    by: [2]Counters = .{ .{}, .{} },
    report_every: u64 = 20000, // TF_DS_R9700_REPORT: replies between two reports while serving
    reports: u64 = 0, // reports logged so far (model.zig adds its draft-pass lines to each)

    fn word(comptime T: type, map: []const u8, at: usize) T {
        return @atomicLoad(T, @as(*const T, @ptrCast(@alignCast(map.ptr + at))), .acquire);
    }

    pub fn open(d: *const gpu.Driver, kit: *const gpu.Kit, wall_clock_hz: u64) !R9700 {
        const path: [*:0]const u8 = if (std.c.getenv("TF_DS_R9700_SLAB")) |v| v else "/dev/shm/tf-r9700-slab";
        const deadline_us: u64 = if (std.c.getenv("TF_DS_R9700_DEADLINE_US")) |v| std.fmt.parseInt(u64, std.mem.span(v), 10) catch return error.BadSetting else 300;
        // (counted only: exposed waits longer than this are `late` in the log line)
        const soft_us: u64 = if (std.c.getenv("TF_DS_R9700_SOFT_US")) |v| std.fmt.parseInt(u64, std.mem.span(v), 10) catch return error.BadSetting else 50;
        if (deadline_us == 0 or deadline_us > 10_000_000) return error.BadSetting;
        const send = SendK.bind(kit, &.{}) catch |err| {
            std.log.err("TF_DS_R9700=shared: the kit has no r9700.send / r9700.await ({t})", .{err});
            return err;
        };
        const wait = try AwaitK.bind(kit, &.{});
        const fd = std.c.open(path, .{ .ACCMODE = .RDWR, .CLOEXEC = true }, @as(std.c.mode_t, 0));
        if (fd < 0) {
            std.log.err("TF_DS_R9700=shared: no slab {s} (the helper makes it)", .{std.mem.span(path)});
            return error.R9700NoSlab;
        }
        defer _ = std.c.close(fd);
        if (std.c.lseek64(fd, 0, 2) != slab_bytes) return error.R9700SlabSize;
        const map = try std.posix.mmap(null, slab_bytes, .{ .READ = true, .WRITE = true }, .{ .TYPE = .SHARED }, fd, 0);
        errdefer std.posix.munmap(map);
        if (mlock(map.ptr, map.len) != 0) std.log.warn("TF_DS_R9700=shared: mlock of the slab's host view failed (RLIMIT_MEMLOCK?); it stays pinned by the GPU registration only", .{});
        const req = word(u64, map, off.req_seq);
        const done = word(u64, map, off.done_seq);
        const epoch = word(u32, map, off.epoch); // a helper restart publishes its epoch before retiring done_seq
        if (word(u64, map, off.magic_) != magic or word(u32, map, off.abi_) != abi or epoch == 0) {
            std.log.err("TF_DS_R9700=shared: the slab {s} has no ready ABI v1 helper (epoch {d})", .{ std.mem.span(path), epoch });
            return error.R9700HelperNotReady;
        }
        if (req != done) {
            std.log.err("TF_DS_R9700=shared: the slab has a request outstanding (req {d}, done {d}): restart the helper", .{ req, done });
            return error.R9700HelperNotReady;
        }
        var slab = try gpu.HostBuffer.register(d, map);
        errdefer slab.free();
        var state_buf = try gpu.HostBuffer.allocFlags(d, 4096, .{ .mapped = true, .coherent = true });
        errdefer state_buf.free();
        @memset(state_buf.bytes, 0);
        const st: *State = @ptrCast(@alignCast(state_buf.bytes.ptr));
        const ticks = struct {
            fn of(hz: u64, micros: u64) u64 {
                return @intCast(@as(u128, hz) * micros / std.time.us_per_s);
            }
        }.of;
        st.epoch = epoch;
        st.seq = req;
        st.soft_ticks = ticks(wall_clock_hz, soft_us);
        std.log.info("dsv41: TF_DS_R9700=shared: slab {s}, helper epoch {d}, seq {d}, deadline {d} us (soft {d} us); a miss reruns its round without the offload", .{ std.mem.span(path), epoch, req, deadline_us, soft_us });
        const stale_ms: u64 = if (std.c.getenv("TF_DS_R9700_STALE_MS")) |v| std.fmt.parseInt(u64, std.mem.span(v), 10) catch return error.BadSetting else 1500;
        if (stale_ms == 0) return error.BadSetting;
        std.log.info("dsv41: TF_DS_R9700=shared: rounds of up to {d} rows are offloaded; a heartbeat older than {d} ms ends the offload", .{ rows_cap, stale_ms });
        // TF_DS_R9700_REPORT=N (rank 0's own; unset, empty or 0: 20000, as before): the report is logged every N
        // replies while serving, besides at a trip and when the model closes
        const every: u64 = (try reportSetting()) orelse 20000;
        if (every != 20000) std.log.info("dsv41: TF_DS_R9700_REPORT={d}: the offload's report is logged every {d} replies", .{ every, every });
        return .{ .report_every = every, .stale_ns = stale_ms * std.time.ns_per_ms, .map = map, .slab = slab, .slab_dev = try slab.device(), .state_buf = state_buf, .state = st, .state_dev = try state_buf.device(), .send = send, .wait = wait, .deadline_ticks = ticks(wall_clock_hz, deadline_us), .hz = wall_clock_hz };
    }

    pub fn close(r: *R9700) void {
        r.harvest(.shared); // (nothing is left when the last round and pass were harvested)
        _ = r.report(true);
        r.state_buf.free();
        r.slab.free();
        std.posix.munmap(r.map);
        r.* = undefined;
    }

    /// The layer's input rows to the helper (before the routing: the shared expert needs only x).
    pub fn sendX(r: *const R9700, s: gpu.Stream, x: u64, rows: usize, layer: usize) !void {
        if (gpu.backend != .hip) return error.Unsupported;
        if (rows == 0 or rows > rows_max) return error.R9700Rows;
        try r.send.launch(s, .{ .grid = .{ .x = 1 }, .block = .{ .x = 256 } }, .{ .slab = r.slab_dev, .x = x, .state = r.state_dev, .rows = @intCast(rows), .layer = @intCast(layer) });
    }

    /// out (fp32 [rows, dims]) += the helper's rows, once they are there (bounded).
    pub fn awaitAdd(r: *const R9700, s: gpu.Stream, out: u64, rows: usize) !void {
        if (gpu.backend != .hip) return error.Unsupported;
        try r.wait.launch(s, .{ .grid = .{ .x = @intCast(rows) }, .block = .{ .x = 256 } }, .{ .slab = r.slab_dev, .out = out, .state = r.state_dev, .rows = @intCast(rows), .deadline = r.deadline_ticks });
    }

    fn us(r: *const R9700, ticks: u64) f64 {
        return @as(f64, @floatFromInt(ticks)) * 1e6 / @as(f64, @floatFromInt(r.hz));
    }

    /// The counters' change since the last harvest goes to `class`. Called with the stream synchronized (no kernel of
    /// this rank is running), after a round and after a drafter pass: everything sent in between was that one's. Sums
    /// are taken by difference; State's maxima are read and cleared (this rank's own words: the kernels only raise
    /// them), so each class keeps its own.
    pub fn harvest(r: *R9700, class: Class) void {
        const st = r.state;
        if (@atomicLoad(u64, &st.ok, .acquire) == r.seen.ok) return; // no reply since the last one
        const c = &r.by[@intFromEnum(class)];
        inline for (.{ "ok", "late", "wait_sum", "total_sum" }) |f| {
            const now = @atomicLoad(u64, &@field(st, f), .acquire);
            @field(c, f) += now -% @field(r.seen, f);
            @field(r.seen, f) = now;
        }
        inline for (.{ "wait_max", "total_max" }) |f| {
            const now = @atomicLoad(u64, &@field(st, f), .acquire);
            if (now > @field(c, f)) @field(c, f) = now;
            if (now != 0) @atomicStore(u64, &@field(st, f), 0, .release);
        }
        for (0..rows_max) |k| {
            inline for (.{ "n_r", "wait_r", "total_r", "waited_r" }) |f| {
                const now = @atomicLoad(u64, &@field(st, f)[k], .acquire);
                @field(c, f)[k] += now -% @field(r.seen, f)[k];
                @field(r.seen, f)[k] = now;
            }
            inline for (.{ "waitmax_r", "totalmax_r" }) |f| {
                const now = @atomicLoad(u64, &@field(st, f)[k], .acquire);
                if (now > @field(c, f)[k]) @field(c, f)[k] = now;
                if (now != 0) @atomicStore(u64, &@field(st, f)[k], 0, .release);
            }
        }
    }

    /// The report, when one is due (`final`: whatever was counted; else every report_every replies): the line of all
    /// requests as before, then each class's own and its lines by the request's rows. True when it was logged.
    pub fn report(r: *R9700, final: bool) bool {
        const st = r.state;
        const ok = @atomicLoad(u64, &st.ok, .acquire);
        if (ok == 0 or (!final and ok - r.logged_ok < r.report_every)) return false;
        r.logged_ok = ok;
        r.reports += 1;
        var all: Counters = .{};
        for (r.by) |c| {
            all.ok += c.ok;
            all.late += c.late;
            all.wait_sum += c.wait_sum;
            all.total_sum += c.total_sum;
            all.wait_max = @max(all.wait_max, c.wait_max);
            all.total_max = @max(all.total_max, c.total_max);
        }
        const n: f64 = @floatFromInt(@max(all.ok, 1));
        std.log.info("r9700: sent {d} ok {d} late {d}; exposed wait mean {d:.2} us max {d:.1} us; publish-to-seen mean {d:.1} us max {d:.1} us", .{
            @atomicLoad(u64, &st.sent, .acquire), ok,                    all.late,
            r.us(all.wait_sum) / n,               r.us(all.wait_max),
            r.us(all.total_sum) / n,              r.us(all.total_max),
        });
        for (r.by, class_names) |c, name| {
            if (c.ok == 0) continue;
            const cn: f64 = @floatFromInt(c.ok);
            std.log.info("r9700: {s}: {d} replies, {d} late; exposed wait mean {d:.2} us max {d:.1} us; publish-to-seen mean {d:.1} us max {d:.1} us", .{
                name,                     c.ok,               c.late,
                r.us(c.wait_sum) / cn,    r.us(c.wait_max),
                r.us(c.total_sum) / cn,   r.us(c.total_max),
            });
            // by the request's rows: how often the reply was not yet there when the rank's own work was done
            for (0..rows_max) |k| {
                if (c.n_r[k] == 0) continue;
                const cf: f64 = @floatFromInt(c.n_r[k]);
                std.log.info("r9700: {s}, rows {d}: {d} replies, {d} not yet there at the await; exposed wait mean {d:.2} us max {d:.1} us; publish-to-seen mean {d:.1} us max {d:.1} us", .{
                    name,                     k + 1,                   c.n_r[k],                c.waited_r[k],
                    r.us(c.wait_r[k]) / cf,   r.us(c.waitmax_r[k]),
                    r.us(c.total_r[k]) / cf,  r.us(c.totalmax_r[k]),
                });
            }
        }
        return true;
    }

    /// Before a round is sent: the helper's heartbeat (CLOCK_MONOTONIC ns, written every ms while idle and after each
    /// request) must be fresh. A stale one means a stopped or dead helper: the round is not offloaded at all.
    pub fn alive(r: *const R9700, now_ns: u64) bool {
        const hb = word(u64, r.map, off.heartbeat_ns);
        return hb != 0 and (now_ns < hb or now_ns - hb < r.stale_ns);
    }

    /// After a trip, between rounds (the stream idle): whether the helper takes requests again (a fresh heartbeat, a
    /// ready header, nothing outstanding); then the device state is cleared for it, its epoch and sequence taken anew.
    pub fn rearm(r: *R9700, mono_ns: u64) bool {
        if (!r.alive(mono_ns)) return false;
        const req = word(u64, r.map, off.req_seq);
        const done = word(u64, r.map, off.done_seq);
        const epoch = word(u32, r.map, off.epoch); // pair a retired request with the new helper, as in open()
        if (word(u64, r.map, off.magic_) != magic or word(u32, r.map, off.abi_) != abi or epoch == 0 or req != done) return false;
        const st = r.state;
        st.epoch = epoch;
        st.seq = req;
        st.reason = 0;
        @atomicStore(u32, &st.failed, 0, .release);
        r.told = false;
        return true;
    }

    /// After a drafter pass's stream synchronized (TF_DS_DRAFT_EXPERTS=r9700): why a request of it failed, null when
    /// none did. Nothing runs again for it: the caller trips the breaker (the sticky `failed` stays until a re-arm).
    pub fn passFailure(r: *R9700) ?[]const u8 {
        if (@atomicLoad(u32, &r.state.failed, .acquire) == 0) return null;
        const why = @atomicLoad(u32, &r.state.reason, .acquire);
        if (!r.told) {
            r.told = true;
            _ = r.report(true);
        }
        return reason_names[@min(why, reason_names.len - 1)];
    }

    /// After the stream synchronized: a round whose offload failed is refused before any of its logits are read.
    pub fn check(r: *R9700) !void {
        if (@atomicLoad(u32, &r.state.failed, .acquire) != 0) {
            if (!r.told) {
                r.told = true;
                const why = @atomicLoad(u32, &r.state.reason, .acquire);
                std.log.warn("r9700: the offload failed ({s}) after {d} requests: the round runs again without it; the offload is off until it is re-armed or the pair restarts", .{ reason_names[@min(why, reason_names.len - 1)], @atomicLoad(u64, &r.state.sent, .acquire) });
                _ = r.report(true);
            }
            return error.R9700Failed;
        }
        _ = r.report(false);
    }
};

test "normal re-arm refuses an outstanding sequence and adopts its new epoch after retirement" {
    if (gpu.backend != .hip) return error.SkipZigTest;
    var slab: [slab_bytes]u8 align(std.heap.page_size_min) = @splat(0);
    const put = struct {
        fn at(bytes: []u8, comptime T: type, offset: usize, value: T) void {
            @atomicStore(T, @as(*T, @ptrCast(@alignCast(bytes.ptr + offset))), value, .release);
        }
    }.at;
    put(&slab, u64, off.magic_, magic);
    put(&slab, u32, off.abi_, abi);
    put(&slab, u64, off.heartbeat_ns, 100);
    put(&slab, u32, off.epoch, 1);
    put(&slab, u64, off.req_seq, 7);
    put(&slab, u64, off.done_seq, 6);
    var st = std.mem.zeroes(State);
    st.failed = 1;
    st.epoch = 1;
    st.seq = 7;
    var r: R9700 = undefined;
    r.map = &slab;
    r.state = &st;
    r.stale_ns = 20;
    try std.testing.expect(!r.rearm(101));
    try std.testing.expectEqual(@as(u32, 1), st.failed);

    put(&slab, u32, off.epoch, 2);
    try std.testing.expect(!r.rearm(101));
    put(&slab, u64, off.done_seq, 7);
    try std.testing.expect(r.rearm(101));
    try std.testing.expectEqual(@as(u32, 2), st.epoch);
    try std.testing.expectEqual(@as(u64, 7), st.seq);
    try std.testing.expectEqual(@as(u32, 0), st.failed);
}

test "harvest: the kernels' counters go to the class whose requests ran since the last one, sums by difference, maxima read and cleared" {
    if (gpu.backend != .hip) return error.SkipZigTest; // (R9700 holds kit kernels: a HIP build's type)
    var st = std.mem.zeroes(State);
    var r: R9700 = undefined;
    r.state = &st;
    r.seen = .{};
    r.by = .{ .{}, .{} };
    r.hz = 100_000_000;
    r.logged_ok = 0;
    r.reports = 0;
    r.report_every = 20000;
    // a round of 40 one-row requests
    st.sent = 40;
    st.ok = 40;
    st.wait_sum = 400;
    st.wait_max = 30;
    st.total_sum = 8000;
    st.total_max = 900;
    st.n_r[0] = 40;
    st.wait_r[0] = 400;
    st.waitmax_r[0] = 30;
    st.total_r[0] = 8000;
    st.totalmax_r[0] = 900;
    st.waited_r[0] = 2;
    r.harvest(.shared);
    try std.testing.expectEqual(@as(u64, 40), r.by[0].ok);
    try std.testing.expectEqual(@as(u64, 30), r.by[0].wait_max);
    try std.testing.expectEqual(@as(u64, 0), r.by[1].ok);
    try std.testing.expectEqual(@as(u64, 0), st.wait_max); // cleared: the next class's maxima are its own
    try std.testing.expectEqual(@as(u64, 0), st.totalmax_r[0]);
    // a pass of three five-row requests, slower than any of the round's
    st.sent += 3;
    st.ok += 3;
    st.late += 3;
    st.wait_sum += 1500;
    st.wait_max = 700;
    st.total_sum += 2100;
    st.total_max = 800;
    st.n_r[4] = 3;
    st.wait_r[4] = 1500;
    st.waitmax_r[4] = 700;
    st.total_r[4] = 2100;
    st.totalmax_r[4] = 800;
    st.waited_r[4] = 3;
    r.harvest(.drafter);
    r.harvest(.shared); // nothing new: nothing moves
    try std.testing.expectEqual(@as(u64, 40), r.by[0].ok);
    try std.testing.expectEqual(@as(u64, 400), r.by[0].wait_sum);
    try std.testing.expectEqual(@as(u64, 900), r.by[0].total_max);
    try std.testing.expectEqual(@as(u64, 40), r.by[0].n_r[0]);
    try std.testing.expectEqual(@as(u64, 0), r.by[0].n_r[4]);
    try std.testing.expectEqual(@as(u64, 3), r.by[1].ok);
    try std.testing.expectEqual(@as(u64, 3), r.by[1].late);
    try std.testing.expectEqual(@as(u64, 1500), r.by[1].wait_sum);
    try std.testing.expectEqual(@as(u64, 700), r.by[1].wait_max);
    try std.testing.expectEqual(@as(u64, 800), r.by[1].total_max);
    try std.testing.expectEqual(@as(u64, 3), r.by[1].n_r[4]);
    try std.testing.expectEqual(@as(u64, 3), r.by[1].waited_r[4]);
    try std.testing.expectEqual(@as(u64, 700), r.by[1].waitmax_r[4]);
    try std.testing.expectEqual(@as(u64, 0), r.by[1].n_r[0]);
    // a report is due at once when final, and every report_every replies otherwise
    try std.testing.expect(!r.report(false));
    try std.testing.expect(r.report(true));
    try std.testing.expectEqual(@as(u64, 1), r.reports);
    r.report_every = 2;
    try std.testing.expect(!r.report(false));
    st.ok += 2;
    try std.testing.expect(r.report(false));
}
