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

const SendK = gpu.Kernel("r9700.send", params.Send);
const AwaitK = gpu.Kernel("r9700.await", params.Await);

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
        const epoch = word(u32, map, off.epoch);
        const req = word(u64, map, off.req_seq);
        const done = word(u64, map, off.done_seq);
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
        return .{ .stale_ns = stale_ms * std.time.ns_per_ms, .map = map, .slab = slab, .slab_dev = try slab.device(), .state_buf = state_buf, .state = st, .state_dev = try state_buf.device(), .send = send, .wait = wait, .deadline_ticks = ticks(wall_clock_hz, deadline_us), .hz = wall_clock_hz };
    }

    pub fn close(r: *R9700) void {
        r.report(true);
        r.state_buf.free();
        r.slab.free();
        std.posix.munmap(r.map);
        r.* = undefined;
    }

    /// The layer's input rows to the helper (before the routing: the shared expert needs only x).
    pub fn sendX(r: *const R9700, s: gpu.Stream, x: u64, rows: usize, layer: usize) !void {
        if (rows == 0 or rows > rows_max) return error.R9700Rows;
        try r.send.launch(s, .{ .grid = .{ .x = 1 }, .block = .{ .x = 256 } }, .{ .slab = r.slab_dev, .x = x, .state = r.state_dev, .rows = @intCast(rows), .layer = @intCast(layer) });
    }

    /// out (fp32 [rows, dims]) += the helper's rows, once they are there (bounded).
    pub fn awaitAdd(r: *const R9700, s: gpu.Stream, out: u64, rows: usize) !void {
        try r.wait.launch(s, .{ .grid = .{ .x = @intCast(rows) }, .block = .{ .x = 256 } }, .{ .slab = r.slab_dev, .out = out, .state = r.state_dev, .rows = @intCast(rows), .deadline = r.deadline_ticks });
    }

    fn us(r: *const R9700, ticks: u64) f64 {
        return @as(f64, @floatFromInt(ticks)) * 1e6 / @as(f64, @floatFromInt(r.hz));
    }

    fn report(r: *R9700, final: bool) void {
        const st = r.state;
        const ok = @atomicLoad(u64, &st.ok, .acquire);
        if (ok == 0 or (!final and ok - r.logged_ok < 20000)) return;
        r.logged_ok = ok;
        const n: f64 = @floatFromInt(ok);
        std.log.info("r9700: sent {d} ok {d} late {d}; exposed wait mean {d:.2} us max {d:.1} us; publish-to-seen mean {d:.1} us max {d:.1} us", .{
            @atomicLoad(u64, &st.sent, .acquire),            ok,                                                    @atomicLoad(u64, &st.late, .acquire),
            r.us(@atomicLoad(u64, &st.wait_sum, .acquire)) / n, r.us(@atomicLoad(u64, &st.wait_max, .acquire)),
            r.us(@atomicLoad(u64, &st.total_sum, .acquire)) / n, r.us(@atomicLoad(u64, &st.total_max, .acquire)),
        });
        // by the round's row count: how often the reply was not yet there when the routed experts were done
        for (0..rows_max) |k| {
            const c = @atomicLoad(u64, &st.n_r[k], .acquire);
            if (c == 0) continue;
            const cf: f64 = @floatFromInt(c);
            std.log.info("r9700: rows {d}: {d} replies, {d} not yet there at the await; exposed wait mean {d:.2} us max {d:.1} us; publish-to-seen mean {d:.1} us max {d:.1} us", .{
                k + 1,                                                 c,                                                  @atomicLoad(u64, &st.waited_r[k], .acquire),
                r.us(@atomicLoad(u64, &st.wait_r[k], .acquire)) / cf,  r.us(@atomicLoad(u64, &st.waitmax_r[k], .acquire)),
                r.us(@atomicLoad(u64, &st.total_r[k], .acquire)) / cf, r.us(@atomicLoad(u64, &st.totalmax_r[k], .acquire)),
            });
        }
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
        const epoch = word(u32, r.map, off.epoch);
        const req = word(u64, r.map, off.req_seq);
        const done = word(u64, r.map, off.done_seq);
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
            r.report(true);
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
                r.report(true);
            }
            return error.R9700Failed;
        }
        r.report(false);
    }
};
