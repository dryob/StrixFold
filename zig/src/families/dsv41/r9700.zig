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
//! A start: before the rank serves, every request the slab can carry is run once against the helper with a long
//! deadline, its results dropped and a failure no trip (model.zig r9Warm), and for a while after the offload opens and
//! after each re-arm the await's deadline is a longer one (Grace): the first requests after a start were seen late.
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
    const status = 448;
    const heartbeat_ns = 512;
    const edit_id = 640;
    const edit_epoch = 648;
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
    trip_ticks: u64,
    trip_deadline: u64,
};

comptime {
    std.debug.assert(@offsetOf(State, "trip_ticks") == 96 + 6 * 8 * rows_max);
    std.debug.assert(@sizeOf(State) == 112 + 6 * 8 * rows_max);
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
/// (default 30; 0: never) after a trip, at most TF_DS_R9700_REARM_MAX (20) times in the pair's life by default. (Seen in the
/// soak of 10 Dec: memory reclaim evicted the GPUs' queues for 7.5 ms, one round missed its 5 ms deadline, and the
/// offload would have stayed off for good.)
pub var tripped_at: u64 = 0;
pub var trips: u32 = 0;
pub var rearm_ns: u64 = 30 * std.time.ns_per_s;
pub var rearm_max: u32 = 20;
/// When nonzero, budget successful re-arms in a rolling window instead of lifetime trips.
pub var rearm_window_ns: u64 = 0;
pub var fast_draft_rearm: bool = false;
pub const Trip = enum { normal, drafter_deadline };
pub const Rearm = enum { normal, fast_draft };
pub const PassFailure = struct { why: []const u8, trip: Trip };
const deadline_reason = 3; // r9700.hip's sticky State.reason for an await timeout
const fast_draft_rearm_ns = std.time.ns_per_s;
var trip_kind: Trip = .normal;
var rearm_retry_at: u64 = 0;
var rearm_successes: std.Deque(u64) = .empty;

/// Rank 0 configuration, after setting rearm_max. Starts a fresh budget; zero restores legacy mode.
pub fn configureWindow(seconds: u64) void {
    rearm_successes.deinit(std.heap.page_allocator);
    rearm_successes = .empty;
    rearm_window_ns = seconds *| std.time.ns_per_s;
}

fn expireRearmSuccesses(now_ns: u64) void {
    while (rearm_successes.len != 0 and now_ns -| rearm_successes.at(0) >= rearm_window_ns) {
        _ = rearm_successes.popFront();
    }
}

/// Rank 0: record a successful ready check, using monotonic ns. The caller clears tripped.
pub fn rearmSucceeded(now_ns: u64) void {
    if (rearm_window_ns == 0) return;
    expireRearmSuccesses(now_ns);
    rearm_successes.pushBack(std.heap.page_allocator, now_ns) catch {
        std.log.warn("r9700: could not record a successful re-arm in the rolling budget (out of memory)", .{});
    };
}

/// Log count as of the latest budget check or success, or the legacy lifetime trip count.
pub fn rearmUsage() u32 {
    return if (rearm_window_ns == 0) trips else @intCast(@min(rearm_successes.len, std.math.maxInt(u32)));
}

/// Rank 0: the breaker trips.
pub fn trip(now_ns: u64, kind: Trip) void {
    tripped = true;
    tripped_at = now_ns;
    trip_kind = kind;
    rearm_retry_at = now_ns;
    if (rearm_window_ns == 0) trips += 1 else trips +|= 1;
}

/// Rank 0: whether a re-arm is due.
pub fn rearmDue(now_ns: u64) ?Rearm {
    if (rearm_window_ns != 0) expireRearmSuccesses(now_ns);
    if (!shared or !tripped or rearm_ns == 0 or now_ns < rearm_retry_at) return null;
    if (rearm_window_ns == 0) {
        if (trips > rearm_max) return null;
    } else if (rearm_successes.len >= rearm_max) return null;
    const elapsed = now_ns -| tripped_at;
    if (elapsed >= rearm_ns) return .normal;
    if (fast_draft_rearm and trip_kind == .drafter_deadline and elapsed >= fast_draft_rearm_ns) return .fast_draft;
    return null;
}

/// Rank 0: a re-arm that was due found the helper not ready (R9700.rearmWhy). It is asked again rearm_retry_ns later,
/// not a whole cooldown later: the cooldown is the wait after a trip, and a helper that is ready a moment after it
/// would else stay unused for another one (each refusal restarted it, with no line in the log).
pub var rearm_retry_ns: u64 = std.time.ns_per_s;

pub fn rearmRefused(now_ns: u64, mode: Rearm) void {
    rearm_retry_at = now_ns +| @min(rearm_retry_ns, rearm_ns);
    if (mode == .fast_draft) rearm_retry_at = @min(rearm_retry_at, tripped_at +| rearm_ns);
}

/// The await's deadline in wall-clock ticks: `normal`, or `long` while a grace period runs: TF_DS_R9700_GRACE_S seconds
/// from the first round or pass after the offload opens and after each re-arm (TF_DS_R9700_GRACE_US). The span runs
/// from that first request, not from the open: what is cold after a start is cold until traffic comes, however long
/// the rank sat idle. Times are the host's monotonic ns. A captured graph holds the deadline it was captured with, so
/// round.Graphs and draft.PassGraphs key their captures by `on` and drop the grace ones when it ends (model.zig
/// r9GraceTick).
pub const Grace = struct {
    normal: u64,
    long: u64 = 0,
    span_ns: u64 = 0, // 0: no grace period
    until: u64 = 0,
    on: bool = false,
    waiting: bool = false, // begun, and no round or pass since: the span starts at the first one (use)

    /// A grace period begins (the offload opened, or was re-armed); false when there is none to begin (off, or the
    /// grace deadline is no longer than the normal one).
    pub fn begin(g: *Grace, now_ns: u64) bool {
        if (g.span_ns == 0 or g.long <= g.normal) return false;
        g.on = true;
        g.waiting = true;
        g.until = now_ns +| g.span_ns;
        return true;
    }

    /// A round or a pass is about to be launched: the first one after a begin starts the span.
    pub fn use(g: *Grace, now_ns: u64) void {
        if (!g.on or !g.waiting) return;
        g.waiting = false;
        g.until = now_ns +| g.span_ns;
    }

    /// Only a span that has seen its first request can expire.
    pub fn running(g: Grace) bool {
        return g.on and !g.waiting;
    }

    /// True once, when the running grace period is over at `now_ns`: the deadline is the normal one from here.
    pub fn tick(g: *Grace, now_ns: u64) bool {
        if (!g.running() or now_ns < g.until) return false;
        g.on = false;
        return true;
    }

    /// The deadline an await launched now carries.
    pub fn ticks(g: Grace) u64 {
        return if (g.on) g.long else g.normal;
    }
};

/// Whether the warm-up runs before the rank serves: only against a helper that was opened and whose heartbeat is fresh.
pub const Warm = enum { run, off, no_helper, stale };

pub fn warmDecision(enabled: bool, helper: bool, alive: bool) Warm {
    if (!helper) return .no_helper;
    if (!enabled) return .off;
    if (!alive) return .stale;
    return .run;
}

/// The warm-up's requests: for every row count a request may carry (1 .. rows), each shared-expert layer and each
/// drafter stage the helper runs (stages: 0 without TF_DS_DRAFT_EXPERTS=r9700).
pub fn warmRequests(rows: usize, layers: usize, stages: usize) usize {
    return @min(rows, rows_max) * (layers + stages);
}

/// CLOCK_MONOTONIC in ns (the helper's heartbeat clock, and the grace period's); 0 if the clock cannot be read.
pub fn monoNow() u64 {
    var ts: std.c.timespec = undefined;
    if (std.c.clock_gettime(.MONOTONIC, &ts) != 0) return 0;
    return @as(u64, @intCast(ts.sec)) * std.time.ns_per_s + @as(u64, @intCast(ts.nsec));
}

/// A number setting: `default` when unset or empty.
fn envU64(name: [*:0]const u8, default: u64) error{BadSetting}!u64 {
    const v = std.c.getenv(name) orelse return default;
    if (std.mem.span(v).len == 0) return default;
    return std.fmt.parseInt(u64, std.mem.span(v), 10) catch return error.BadSetting;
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
pub const Class = enum(u2) { shared, drafter, warm };
const class_names = [_][]const u8{ "shared-expert layers", "drafter stages", "warm-up requests" };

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

pub const EditIdentity = struct {
    id: u64 = 0,
    require_bound: bool = false,

    fn matches(want: EditIdentity, map: []const u8, epoch: u32) bool {
        if (R9700.word(u32, map, off.edit_epoch) != epoch) return !want.require_bound;
        return R9700.word(u64, map, off.edit_id) == want.id and
            R9700.word(u32, map, off.epoch) == epoch and R9700.word(u32, map, off.edit_epoch) == epoch;
    }
};

pub const R9700 = struct {
    map: []align(std.heap.page_size_min) u8,
    slab: gpu.HostBuffer,
    slab_dev: u64,
    state_buf: gpu.HostBuffer,
    state: *State,
    state_dev: u64,
    send: SendK,
    wait: AwaitK,
    grace: Grace, // the await's deadline: the normal one, or the grace one for a while after the open and a re-arm
    warm_ticks: u64, // the warm-up requests' deadline (TF_DS_R9700_WARMUP_US; 0: no warm-up)
    hz: u64,
    logged_ok: u64 = 0,
    told: bool = false,
    stale_ns: u64 = 1_500_000_000,
    edit: EditIdentity = .{},
    // the report's split (harvest): State's sums as the last harvest read them, and each class's counters
    seen: Counters = .{},
    by: [3]Counters = .{ .{}, .{}, .{} },
    report_every: u64 = 20000, // TF_DS_R9700_REPORT: replies between two reports while serving
    reports: u64 = 0, // reports logged so far (model.zig adds its draft-pass lines to each)
    warm_told: bool = false, // the warm-up's lines were in a report (they are logged once)

    fn word(comptime T: type, map: []const u8, at: usize) T {
        return @atomicLoad(T, @as(*const T, @ptrCast(@alignCast(map.ptr + at))), .acquire);
    }

    pub fn open(d: *const gpu.Driver, kit: *const gpu.Kit, wall_clock_hz: u64, edit: EditIdentity) !R9700 {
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
        const epoch = word(u32, map, off.epoch); // restart publishes its epoch before retiring done_seq
        if (word(u64, map, off.magic_) != magic or word(u32, map, off.abi_) != abi or epoch == 0) {
            std.log.err("TF_DS_R9700=shared: the slab {s} has no ready ABI v1 helper (epoch {d})", .{ std.mem.span(path), epoch });
            return error.R9700HelperNotReady;
        }
        if (!edit.matches(map, epoch)) return error.R9700EditMismatch;
        if (req != done) {
            std.log.err("TF_DS_R9700=shared: the slab has a request outstanding (req {d}, done {d}); wait for the ready helper or use a coordinated recycle", .{ req, done });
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
        // TF_DS_R9700_GRACE_S (default 120; 0: none) and TF_DS_R9700_GRACE_US (default 50000): the await's deadline for
        // that long from the first round or pass after the offload opens and after each re-arm (Grace). TF_DS_R9700_WARMUP_US (default 2000000; 0: none):
        // the deadline of the warm-up's requests before the rank serves. Rank 0's own (rank 1 launches no await)
        const grace_s = try envU64("TF_DS_R9700_GRACE_S", 120);
        const grace_us = try envU64("TF_DS_R9700_GRACE_US", 50000);
        const warm_us = try envU64("TF_DS_R9700_WARMUP_US", 2_000_000);
        if (grace_s > 86400 or grace_us > 10_000_000 or warm_us > 60_000_000) return error.BadSetting;
        const grace: Grace = .{ .normal = ticks(wall_clock_hz, deadline_us), .long = ticks(wall_clock_hz, grace_us), .span_ns = grace_s * std.time.ns_per_s };
        if (grace.span_ns != 0 and grace.long > grace.normal) {
            std.log.info("dsv41: TF_DS_R9700=shared: for {d} s from the first request after the offload opens and after each re-arm the deadline is {d} us (TF_DS_R9700_GRACE_S, TF_DS_R9700_GRACE_US)", .{ grace_s, grace_us });
        } else std.log.info("dsv41: TF_DS_R9700=shared: no grace deadline (TF_DS_R9700_GRACE_S {d}, TF_DS_R9700_GRACE_US {d} against the deadline's {d} us)", .{ grace_s, grace_us, deadline_us });
        const every: u64 = (try reportSetting()) orelse 20000;
        if (every != 20000) std.log.info("dsv41: TF_DS_R9700_REPORT={d}: the offload's report is logged every {d} replies", .{ every, every });
        return .{ .report_every = every, .edit = edit, .stale_ns = stale_ms * std.time.ns_per_ms, .map = map, .slab = slab, .slab_dev = try slab.device(), .state_buf = state_buf, .state = st, .state_dev = try state_buf.device(), .send = send, .wait = wait, .grace = grace, .warm_ticks = ticks(wall_clock_hz, warm_us), .hz = wall_clock_hz };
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

    /// out (fp32 [rows, dims]) += the helper's rows, once they are there (bounded: the deadline now, Grace.ticks; a
    /// capture holds that value, a kernel parameter).
    pub fn awaitAdd(r: *const R9700, s: gpu.Stream, out: u64, rows: usize) !void {
        return r.awaitAddWithin(s, out, rows, r.grace.ticks());
    }

    /// awaitAdd with a deadline of its own (the warm-up's).
    pub fn awaitAddWithin(r: *const R9700, s: gpu.Stream, out: u64, rows: usize, deadline_ticks: u64) !void {
        if (gpu.backend != .hip) return error.Unsupported;
        try r.wait.launch(s, .{ .grid = .{ .x = @intCast(rows) }, .block = .{ .x = 256 } }, .{ .slab = r.slab_dev, .out = out, .state = r.state_dev, .rows = @intCast(rows), .deadline = deadline_ticks });
    }

    /// Wall-clock ticks as microseconds.
    pub fn us(r: *const R9700, ticks: u64) f64 {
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
        // (sent and ok count every request; the times are the rounds' and passes': the warm-up's requests, cold by
        // design, have their own lines)
        var all: Counters = .{};
        for (r.by[0..2]) |c| {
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
        for (r.by, class_names, 0..) |c, name, ci| {
            if (c.ok == 0) continue;
            if (ci == @intFromEnum(Class.warm)) {
                if (r.warm_told) continue;
                r.warm_told = true;
            }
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
        return r.rearmWhy(mono_ns, .normal) == null;
    }

    /// rearm; null when the offload is armed again, else why the helper does not take requests yet.
    pub fn rearmWhy(r: *R9700, mono_ns: u64, mode: Rearm) ?[]const u8 {
        if (!r.alive(mono_ns)) return "its heartbeat is stale";
        const req = word(u64, r.map, off.req_seq);
        const done = word(u64, r.map, off.done_seq);
        const epoch = word(u32, r.map, off.epoch); // both modes acquire completion before reading its epoch
        if (word(u64, r.map, off.magic_) != magic or word(u32, r.map, off.abi_) != abi or epoch == 0) return "the slab's header is not a ready helper's";
        if (!r.edit.matches(r.map, epoch)) return "its shared weights use a different edit";
        if (req != done) return "a request is still outstanding in the slab";
        const st = r.state;
        if (mode == .fast_draft) {
            if (word(u32, r.map, off.status) != 0) return "the timed-out drafter reply has a helper error";
            if (req != st.seq or epoch != st.epoch or epoch != word(u32, r.map, off.epoch))
                return "the timed-out drafter request no longer owns the slab";
        }
        st.epoch = epoch;
        st.seq = req;
        st.reason = 0;
        @atomicStore(u32, &st.failed, 0, .release);
        r.told = false;
        return null;
    }

    /// The warm-up, after a request of it failed (the stream synchronized): the failure cleared as a re-arm clears it,
    /// once the helper takes requests again; it is asked for up to two seconds (a late reply still has to land). False:
    /// the failure stays.
    pub fn warmClear(r: *R9700) bool {
        var tries: usize = 0;
        while (tries < 40) : (tries += 1) {
            if (r.rearm(monoNow())) return true;
            var ts: std.c.timespec = .{ .sec = 0, .nsec = 50 * std.time.ns_per_ms };
            _ = std.c.nanosleep(&ts, null);
        }
        return false;
    }

    /// With the stream synchronized: why the offload's sticky failure is set, null when it is not (nothing logged, the
    /// failure left as it is).
    pub fn failedWhy(r: *const R9700) ?[]const u8 {
        if (@atomicLoad(u32, &r.state.failed, .acquire) == 0) return null;
        return reason_names[@min(@atomicLoad(u32, &r.state.reason, .acquire), reason_names.len - 1)];
    }

    fn replyAtFailure(r: *const R9700, seq: u64, done: u64) []const u8 {
        if (done != seq) return "no reply yet";
        const status = word(u32, r.map, off.status);
        if (word(u32, r.map, off.epoch) != r.state.epoch) return "helper epoch changed; no reply from the armed epoch";
        if (status != 0) return "the helper reported failure";
        return "its reply is there now";
    }

    /// One line at a failure, for its cause: whether the reply was there when the host looked (a reply that came after
    /// the deadline, or an await that could not run, against a request nobody answered), the helper's heartbeat's age
    /// and the deadline the await carried.
    fn failureFacts(r: *const R9700) void {
        const seq = @atomicLoad(u64, &r.state.seq, .acquire);
        const done = word(u64, r.map, off.done_seq);
        const hb = word(u64, r.map, off.heartbeat_ns);
        const mono = monoNow();
        std.log.info("r9700: at the failure: request {d}, the slab's done_seq {d} ({s}); the helper's heartbeat {d:.1} ms old; the deadline {d:.0} us ({s})", .{
            seq,                                       done,                  r.replyAtFailure(seq, done),
            @as(f64, @floatFromInt(mono -| hb)) / 1e6, r.us(r.grace.ticks()), if (r.grace.on) "the grace one" else "the normal one",
        });
        // The stream is idle; only the GPU's winning failure block wrote these ticks.
        if (@atomicLoad(u32, &r.state.reason, .acquire) == deadline_reason and r.state.trip_deadline != 0) {
            std.log.info("r9700: deadline trip epoch={d} seq={d} await_elapsed_us={d:.3} deadline_us={d:.3}", .{
                r.state.epoch, seq, r.us(r.state.trip_ticks), r.us(r.state.trip_deadline),
            });
        }
    }

    /// After a drafter pass's stream synchronized (TF_DS_DRAFT_EXPERTS=r9700): why a request of it failed, null when
    /// none did. Nothing runs again for it: the caller trips the breaker (the sticky `failed` stays until a re-arm).
    pub fn passFailure(r: *R9700) ?PassFailure {
        if (@atomicLoad(u32, &r.state.failed, .acquire) == 0) return null;
        const why = @atomicLoad(u32, &r.state.reason, .acquire);
        if (!r.told) {
            r.told = true;
            r.failureFacts();
            _ = r.report(true);
        }
        return .{ .why = reason_names[@min(why, reason_names.len - 1)], .trip = if (why == deadline_reason) .drafter_deadline else .normal };
    }

    /// After the stream synchronized: a round whose offload failed is refused before any of its logits are read.
    pub fn check(r: *R9700) !void {
        if (@atomicLoad(u32, &r.state.failed, .acquire) != 0) {
            if (!r.told) {
                r.told = true;
                const why = @atomicLoad(u32, &r.state.reason, .acquire);
                std.log.warn("r9700: the offload failed ({s}) after {d} requests: the round runs again without it; the offload is off until it is re-armed or the pair restarts", .{ reason_names[@min(why, reason_names.len - 1)], @atomicLoad(u64, &r.state.sent, .acquire) });
                r.failureFacts();
                _ = r.report(true);
            }
            return error.R9700Failed;
        }
        _ = r.report(false);
    }
};

test "preserved slab retirement rejects the old drafter and is not a successful reply" {
    var slab: [std.heap.page_size_min]u8 align(std.heap.page_size_min) = @splat(0);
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
    st.reason = deadline_reason;
    st.epoch = 1;
    st.seq = 7;
    var r: R9700 = undefined;
    r.map = &slab;
    r.state = &st;
    r.stale_ns = 20;
    r.told = true;
    try std.testing.expect(!r.rearm(101));
    try std.testing.expectEqualStrings("no reply yet", r.replyAtFailure(7, R9700.word(u64, &slab, off.done_seq)));

    put(&slab, u32, off.status, 2); // hip_failure
    put(&slab, u32, off.epoch, 2);
    try std.testing.expect(!r.rearm(101));
    put(&slab, u64, off.done_seq, 7);
    put(&slab, u64, off.heartbeat_ns, 101);
    try std.testing.expectEqualStrings("the timed-out drafter reply has a helper error", r.rearmWhy(102, .fast_draft).?);
    try std.testing.expectEqual(@as(u32, 1), st.failed);
    try std.testing.expectEqual(@as(u32, 1), st.epoch);
    try std.testing.expectEqualStrings("helper epoch changed; no reply from the armed epoch", r.replyAtFailure(7, R9700.word(u64, &slab, off.done_seq)));

    try std.testing.expect(r.rearm(102));
    try std.testing.expectEqual(@as(u32, 2), st.epoch);
    try std.testing.expectEqual(@as(u64, 7), st.seq);
    try std.testing.expectEqual(@as(u32, 0), st.failed);
    // A new request in the replacement epoch can still be reported as a genuine reply.
    put(&slab, u64, off.req_seq, 8);
    put(&slab, u32, off.status, 0);
    put(&slab, u64, off.done_seq, 8);
    try std.testing.expectEqualStrings("its reply is there now", r.replyAtFailure(8, R9700.word(u64, &slab, off.done_seq)));
}

test "harvest: the kernels' counters go to the class whose requests ran since the last one, sums by difference, maxima read and cleared" {
    if (gpu.backend != .hip) return error.SkipZigTest; // (R9700 holds kit kernels: a HIP build's type)
    var st = std.mem.zeroes(State);
    var r: R9700 = undefined;
    r.state = &st;
    r.seen = .{};
    r.by = .{ .{}, .{}, .{} };
    r.hz = 100_000_000;
    r.logged_ok = 0;
    r.reports = 0;
    r.warm_told = false;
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

test "the grace deadline: the long one from a begin, its span from the first request after it; one tick ends it" {
    const sec = std.time.ns_per_s;
    var g: Grace = .{ .normal = 500_000, .long = 5_000_000, .span_ns = 120 * sec };
    try std.testing.expectEqual(@as(u64, 500_000), g.ticks()); // before any begin: the normal deadline
    try std.testing.expect(!g.tick(1));
    // the offload opens at 10 s; the rank then sits idle for an hour: the grace waits for its first request
    try std.testing.expect(g.begin(10 * sec));
    try std.testing.expectEqual(@as(u64, 5_000_000), g.ticks());
    try std.testing.expect(!g.tick(3610 * sec));
    try std.testing.expect(g.on);
    // the first round at 3610 s starts the span; later rounds do not move it
    g.use(3610 * sec);
    g.use(3700 * sec);
    try std.testing.expect(!g.tick(3730 * sec - 1));
    try std.testing.expectEqual(@as(u64, 5_000_000), g.ticks());
    try std.testing.expect(g.tick(3730 * sec)); // the end, told once
    try std.testing.expectEqual(@as(u64, 500_000), g.ticks());
    try std.testing.expect(!g.tick(3731 * sec));
    g.use(3732 * sec); // (no grace running: nothing)
    try std.testing.expect(!g.on);
    // A re-arm resets grace. Only the first offloaded verify or pass starts the clock.
    try std.testing.expect(g.begin(5000 * sec));
    try std.testing.expect(!g.running());
    g.use(5001 * sec);
    try std.testing.expect(g.running());
    try std.testing.expect(!g.tick(5121 * sec - 1));
    try std.testing.expect(g.tick(5121 * sec));
    try std.testing.expect(!g.running());
    // off: no span, or a grace deadline no longer than the normal one
    var none: Grace = .{ .normal = 500_000, .long = 5_000_000, .span_ns = 0 };
    try std.testing.expect(!none.begin(5));
    try std.testing.expectEqual(@as(u64, 500_000), none.ticks());
    var short: Grace = .{ .normal = 500_000, .long = 500_000, .span_ns = 120 * sec };
    try std.testing.expect(!short.begin(5));
    try std.testing.expect(!short.on);
}

test "the warm-up runs only against an opened helper with a fresh heartbeat, and covers every request the slab carries" {
    try std.testing.expectEqual(Warm.run, warmDecision(true, true, true));
    try std.testing.expectEqual(Warm.no_helper, warmDecision(true, false, true));
    try std.testing.expectEqual(Warm.no_helper, warmDecision(false, false, false));
    try std.testing.expectEqual(Warm.off, warmDecision(false, true, true));
    try std.testing.expectEqual(Warm.stale, warmDecision(true, true, false));
    // 16 row counts: 40 shared-expert layers, and the drafter's 3 stages with TF_DS_DRAFT_EXPERTS=r9700
    try std.testing.expectEqual(@as(usize, 640), warmRequests(16, 40, 0));
    try std.testing.expectEqual(@as(usize, 688), warmRequests(16, 40, 3));
    try std.testing.expectEqual(@as(usize, 344), warmRequests(8, 40, 3)); // TF_DS_R9700_ROWS=8
    try std.testing.expectEqual(@as(usize, 688), warmRequests(48, 40, 3)); // never more rows than the slab's
}

test "a refused re-arm is asked again a second later, not a cooldown later; a trip waits the whole cooldown" {
    const saved = .{ shared, tripped, tripped_at, trips, rearm_ns, rearm_max, rearm_retry_ns, trip_kind, rearm_retry_at };
    defer {
        shared = saved[0];
        tripped = saved[1];
        tripped_at = saved[2];
        trips = saved[3];
        rearm_ns = saved[4];
        rearm_max = saved[5];
        rearm_retry_ns = saved[6];
        trip_kind = saved[7];
        rearm_retry_at = saved[8];
    }
    const sec = std.time.ns_per_s;
    shared = true;
    tripped = false;
    trips = 0;
    rearm_ns = 30 * sec;
    rearm_max = 20;
    rearm_retry_ns = sec;
    trip(1000 * sec, .normal);
    try std.testing.expectEqual(null, rearmDue(1029 * sec));
    try std.testing.expectEqual(Rearm.normal, rearmDue(1030 * sec).?);
    // the helper was not ready at 1030 s: due again at 1031 s (before: at 1060 s)
    rearmRefused(1030 * sec, .normal);
    try std.testing.expectEqual(null, rearmDue(1030 * sec + sec / 2));
    try std.testing.expectEqual(Rearm.normal, rearmDue(1031 * sec).?);
    try std.testing.expectEqual(@as(u32, 1), trips); // a refusal is no trip
    // a cooldown shorter than the retry: the cooldown
    rearm_ns = sec / 4;
    rearmRefused(2000 * sec, .normal);
    try std.testing.expectEqual(Rearm.normal, rearmDue(2000 * sec + sec / 4).?);
}

test "fast drafter re-arm waits for the timed-out reply and keeps the breaker budget" {
    const saved = .{ shared, tripped, tripped_at, trips, rearm_ns, rearm_max, rearm_retry_ns, fast_draft_rearm };
    const saved_trip = .{ trip_kind, rearm_retry_at };
    defer {
        shared = saved[0];
        tripped = saved[1];
        tripped_at = saved[2];
        trips = saved[3];
        rearm_ns = saved[4];
        rearm_max = saved[5];
        rearm_retry_ns = saved[6];
        fast_draft_rearm = saved[7];
        trip_kind, rearm_retry_at = saved_trip;
    }
    const sec = std.time.ns_per_s;
    const t0 = 1000 * sec;
    shared = true;
    trips = 0;
    rearm_ns = 30 * sec;
    rearm_max = 2;
    rearm_retry_ns = sec;
    var slab: [std.heap.page_size_min]u8 align(std.heap.page_size_min) = @splat(0);
    const put = struct {
        fn at(map: []u8, comptime T: type, offset: usize, val: T) void {
            const ptr: *T = @ptrCast(@alignCast(map.ptr + offset));
            @atomicStore(T, ptr, val, .release);
        }
    }.at;
    put(&slab, u64, off.magic_, magic);
    put(&slab, u32, off.abi_, abi);
    put(&slab, u32, off.epoch, 9);
    put(&slab, u64, off.req_seq, 73);
    put(&slab, u64, off.done_seq, 72);
    put(&slab, u64, off.heartbeat_ns, t0 + sec);
    var st = std.mem.zeroes(State);
    st.failed = 1;
    st.reason = deadline_reason;
    st.epoch = 9;
    st.seq = 73;
    var r: R9700 = undefined;
    r.map = &slab;
    r.state = &st;
    r.stale_ns = sec;
    r.edit = .{};
    r.told = true;
    const failure = r.passFailure().?;

    // Rank-k offload cannot use an unbound helper, an old epoch, or another edit.
    const edited: EditIdentity = .{ .id = 0x1234, .require_bound = true };
    try std.testing.expect(!edited.matches(&slab, 9));
    put(&slab, u64, off.edit_id, edited.id);
    put(&slab, u32, off.edit_epoch, 9);
    try std.testing.expect(edited.matches(&slab, 9));
    try std.testing.expect(!edited.matches(&slab, 10));
    put(&slab, u64, off.edit_id, 0x5678);
    try std.testing.expect(!edited.matches(&slab, 9));
    put(&slab, u32, off.edit_epoch, 0);

    fast_draft_rearm = false;
    trip(t0, failure.trip);
    try std.testing.expectEqual(null, rearmDue(t0 + sec));
    try std.testing.expectEqual(@as(?Rearm, .normal), rearmDue(t0 + 30 * sec));

    fast_draft_rearm = true;
    trip(t0, failure.trip);
    try std.testing.expectEqual(null, rearmDue(t0 + sec - 1));
    const early = rearmDue(t0 + sec);
    try std.testing.expectEqual(@as(?Rearm, .fast_draft), early);
    try std.testing.expectEqualStrings("a request is still outstanding in the slab", r.rearmWhy(t0 + sec, early.?).?);
    rearmRefused(t0 + sec, early.?);
    try std.testing.expectEqual(null, rearmDue(t0 + sec + sec / 2));
    try std.testing.expectEqual(@as(u32, 2), trips);

    put(&slab, u64, off.done_seq, 73);
    const later = t0 + 2 * sec;
    const retry = rearmDue(later).?;
    try std.testing.expectEqualStrings("its heartbeat is stale", r.rearmWhy(later, retry).?);
    put(&slab, u64, off.heartbeat_ns, later);
    put(&slab, u32, off.epoch, 10);
    try std.testing.expectEqualStrings("the timed-out drafter request no longer owns the slab", r.rearmWhy(later, retry).?);
    put(&slab, u32, off.epoch, 9);
    put(&slab, u64, off.req_seq, 74);
    put(&slab, u64, off.done_seq, 74);
    try std.testing.expectEqualStrings("the timed-out drafter request no longer owns the slab", r.rearmWhy(later, retry).?);
    put(&slab, u64, off.req_seq, 73);
    put(&slab, u64, off.done_seq, 73);
    put(&slab, u32, off.status, 2); // helper's hip_failure status
    try std.testing.expectEqualStrings("the timed-out drafter reply has a helper error", r.rearmWhy(later, retry).?);
    try std.testing.expectEqual(@as(u32, 1), st.failed);
    try std.testing.expectEqual(@as(u64, 73), st.seq);
    try std.testing.expectEqual(@as(u32, 9), st.epoch);
    put(&slab, u32, off.status, 0);
    r.edit = edited;
    try std.testing.expectEqualStrings("its shared weights use a different edit", r.rearmWhy(later, retry).?);
    put(&slab, u64, off.edit_id, edited.id);
    put(&slab, u32, off.edit_epoch, 9);
    try std.testing.expectEqual(null, r.rearmWhy(later, retry));
    try std.testing.expectEqual(@as(u32, 0), st.failed);
    try std.testing.expectEqual(@as(u64, 73), R9700.word(u64, &slab, off.req_seq));
    try std.testing.expectEqual(@as(u64, 73), R9700.word(u64, &slab, off.done_seq));

    rearmRefused(t0 + 30 * sec - 1, .fast_draft);
    try std.testing.expectEqual(@as(?Rearm, .normal), rearmDue(t0 + 30 * sec));
    trip(later, failure.trip);
    try std.testing.expectEqual(null, rearmDue(later + 30 * sec)); // lifetime budget not reset by recovery
    trips = 0;
    trip(later, .normal); // a shared trip isn't sped up (even if it too timed out)
    try std.testing.expectEqual(null, rearmDue(later + sec));
    try std.testing.expectEqual(@as(?Rearm, .normal), rearmDue(later + 30 * sec));
    st.failed = 1;
    st.reason = 8; // non-finite drafter reply
    r.told = true;
    trip(later, r.passFailure().?.trip);
    try std.testing.expectEqual(null, rearmDue(later + sec));
    try std.testing.expectEqual(@as(?Rearm, .normal), rearmDue(later + 30 * sec));
    trips = 0;
    rearm_ns = 0;
    trip(later, failure.trip);
    try std.testing.expectEqual(null, rearmDue(later + 30 * sec));
}

test "rolling re-arm budget counts successes, not refusals or yielded checks, and expires them separately" {
    const saved = .{ shared, tripped, tripped_at, trips, rearm_ns, rearm_max, rearm_retry_ns, fast_draft_rearm, trip_kind, rearm_retry_at };
    defer {
        configureWindow(0);
        shared, tripped, tripped_at, trips, rearm_ns, rearm_max, rearm_retry_ns, fast_draft_rearm, trip_kind, rearm_retry_at = saved;
    }
    const sec = std.time.ns_per_s;
    shared = true;
    trips = 0;
    rearm_ns = 4 * sec;
    rearm_max = 2;
    rearm_retry_ns = sec;
    fast_draft_rearm = true;
    configureWindow(10);

    trip(10 * sec, .drafter_deadline);
    try std.testing.expectEqual(null, rearmDue(11 * sec - 1));
    try std.testing.expectEqual(@as(?Rearm, .fast_draft), rearmDue(11 * sec)); // no ready check on this round
    try std.testing.expectEqual(@as(?Rearm, .fast_draft), rearmDue(12 * sec));
    rearmRefused(12 * sec, .fast_draft);
    try std.testing.expectEqual(null, rearmDue(13 * sec - 1));
    try std.testing.expectEqual(@as(u32, 0), rearmUsage());
    try std.testing.expectEqual(@as(?Rearm, .fast_draft), rearmDue(13 * sec));
    rearmSucceeded(13 * sec);
    try std.testing.expect(tripped); // the caller owns the breaker
    tripped = false;
    try std.testing.expectEqual(@as(u32, 1), rearmUsage());

    trip(14 * sec, .normal);
    try std.testing.expectEqual(null, rearmDue(18 * sec - 1));
    try std.testing.expectEqual(@as(?Rearm, .normal), rearmDue(18 * sec));
    rearmSucceeded(18 * sec);
    tripped = false;
    try std.testing.expectEqual(@as(u32, 2), rearmUsage());

    // The lifetime trip count already exceeds the configured maximum.
    trip(21 * sec, .drafter_deadline);
    try std.testing.expectEqual(null, rearmDue(23 * sec - 1));
    try std.testing.expectEqual(@as(?Rearm, .fast_draft), rearmDue(23 * sec));
    try std.testing.expectEqual(@as(u32, 1), rearmUsage());
    rearmSucceeded(23 * sec);
    tripped = false;

    trip(24 * sec, .normal);
    try std.testing.expectEqual(@as(?Rearm, .normal), rearmDue(28 * sec));
    try std.testing.expectEqual(@as(u32, 1), rearmUsage());
}

test "rolling re-arm budget honors a large maximum and preserves zero settings" {
    const saved = .{ shared, tripped, tripped_at, trips, rearm_ns, rearm_max, fast_draft_rearm, trip_kind, rearm_retry_at };
    defer {
        configureWindow(0);
        shared, tripped, tripped_at, trips, rearm_ns, rearm_max, fast_draft_rearm, trip_kind, rearm_retry_at = saved;
    }
    const sec = std.time.ns_per_s;
    shared = true;
    trips = 0;
    rearm_ns = sec;
    fast_draft_rearm = true;
    rearm_max = 4097;
    configureWindow(10000);
    for (0..rearm_max) |i| {
        const now: u64 = 2 * @as(u64, i) * sec;
        trip(now, .normal);
        try std.testing.expectEqual(@as(?Rearm, .normal), rearmDue(now + sec));
        rearmSucceeded(now + sec);
        tripped = false;
    }
    try std.testing.expectEqual(rearm_max, rearmUsage());
    trip(9000 * sec, .normal);
    try std.testing.expectEqual(null, rearmDue(9001 * sec));

    // In rolling mode the lifetime trip count is only diagnostic and must not overflow.
    trips = std.math.maxInt(u32);
    trip(9002 * sec, .normal);
    try std.testing.expectEqual(null, rearmDue(9003 * sec));
    try std.testing.expectEqual(std.math.maxInt(u32), trips);

    rearm_max = 0;
    configureWindow(10);
    try std.testing.expectEqual(null, rearmDue(10000 * sec));
    rearm_max = 1;
    rearm_ns = 0;
    trip(10000 * sec, .drafter_deadline);
    try std.testing.expectEqual(null, rearmDue(10001 * sec));

    configureWindow(0);
    rearm_ns = sec;
    rearm_max = 0;
    try std.testing.expectEqual(null, rearmDue(10001 * sec));
    try std.testing.expectEqual(trips, rearmUsage());

    rearm_max = std.math.maxInt(u32);
    configureWindow(10);
    try std.testing.expectEqual(@as(?Rearm, .normal), rearmDue(10001 * sec));
    rearmSucceeded(10001 * sec);
    try std.testing.expectEqual(@as(u32, 1), rearmUsage());
}
