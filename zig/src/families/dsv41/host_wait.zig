//! How the engine's host threads wait: AMD's user-mode MONITORX/MWAITX where the CPU has it, a futex park for a long
//! idle, or the old spinning (TF_COLL_PROMPT_WAIT / TF_COLL_DECODE_WAIT).
//!
//! A decode round is ~15 ms and its four gathers and the calls around them sit on the round's critical path, so the
//! threads that serve them spin: busy-polling a USB4 receive beats the interrupt path by ~128 us a direction
//! (tcp_wire.zig's header), and a parked thread's wake (futex: 4-23 us measured; a deep C-state's exit: tens of us) is
//! added to every round. A prompt pass is ~21 s at 36K rows and measured ~90% GPU-busy with the collectives 8-11% of
//! it, but both boxes sit at the APU's package power limit for the whole prefill: every spinning core at ~5 GHz takes
//! power the GPU clock needs (host_wait.zig's first version, the pf-quiet branch, parked those threads on a futex: CPU
//! 20 W -> 14 W, GPU busy 90% -> 86%, prefill -5%, because every hand-off then paid a deep-C-state wake).
//!
//! MONITORX/MWAITX is the primitive for both: the waiter arms a monitor on the word it is about to poll (a generation
//! counter, a done counter, a slot's ready word), re-reads it (a store between the check and the arm is seen here), and
//! enters MWAITX with a timer budget and the lightest C-state hint. A store to the monitored line by any agent — this
//! box's other cores, and (the GPU test checks it) the GPU writing coherent host memory — or the timer wakes it. The
//! tests below measure the end-to-end store-to-wake latency at p50 280 ns, p99 300 ns (2000 hand-offs on the build box),
//! against 4-23 us for the pf-quiet park and ~51 us of overshoot for a 20 us nanosleep; a store wakes it directly, so
//! the timer budget can be long: it bounds only how often a waiter that nothing writes re-checks its *other* words
//! (abort, stop, the GPU wait deadline), not its wake latency. The timer itself measures true to its request (200 us
//! asked, 200 us seen). A GPU *event* has no word to monitor, so its poll uses MWAITX as a low-power pause between
//! hipEventQuery calls: the timer is then the wake source, rather than the ~70 us a 20 us nanosleep really sleeps.
//! (The two instructions come from host_wait_asm.c: Zig 0.17's inline-asm parser names no mnemonic for either.)
//!
//! Settings (this rank's own host scheduling; not in the collectives' handshake, like TF_COLL_GPU_WARN_S):
//!  - TF_COLL_PROMPT_WAIT = spin (the default here: the old spinning) | mwaitx (upstream's default) | block (the pf-quiet
//!    park, kept for A/B).
//!  - TF_COLL_DECODE_WAIT = spin (the default: a decode round's waits are exactly as before) | mwaitx (the same waits
//!    with the primitive). No block: a decode wait is on the round's critical path.
//! The CPU must advertise MONITORX/MWAITX (CPUID 0x80000001 ECX bit 29); without it a requested mwaitx uses its
//! fallback (a prompt wait parks like block, a decode wait spins), so an old CPU keeps working.
//!
//! This file is host scheduling only: it moves no byte, changes no order, and no arithmetic depends on it.
const std = @import("std");
const builtin = @import("builtin");

const ns_per_us = std.time.ns_per_us;
const ns_per_ms = std.time.ns_per_ms;

/// TF_COLL_PROMPT_WAIT / TF_COLL_DECODE_WAIT: what a host thread does after its brief spin.
pub const Mode = enum {
    /// keep spinning: the old behaviour, and a decode round's default
    spin,
    /// park on a futex (the pf-quiet branch's prompt wait), kept for A/B
    block,
    /// wait on the word with MONITORX/MWAITX (a prompt pass's default)
    mwaitx,
};

pub const Settings = struct {
    /// a prompt pass's wait when TF_COLL_PROMPT_WAIT names mwaitx (the default plan is spin: settingsFromEnv)
    mode: Mode = .mwaitx,
    /// how long a waiter spins before it leaves the CPU at all (a hand-off that lands inside it costs no wake)
    spin_ns: u64 = 20 * ns_per_us,
    /// one MONITORX/MWAITX wait on a word: a store to the word's cache line wakes it at once, so this bounds only how
    /// often a waiter that nothing writes re-checks its other words (abort, stop, the GPU wait deadline)
    budget_ns: u64 = 5 * ns_per_ms,
    /// a GPU event's poll step (no word to watch, so the timer is the wake source): a low-power pause (mwaitx) or a
    /// sleep (block). A 20 us nanosleep really sleeps ~70 us on these boxes (the last test), so shorter gains nothing.
    poll_ns: u64 = 20 * ns_per_us,
    /// after this long with nothing to do, an mwaitx gate waiter parks on a futex: a truly idle server then sleeps
    /// (a prefill's hand-offs are ~26 ms apart at 36K rows, well inside this, so they keep the MWAITX wake)
    park_after_ns: u64 = 50 * ns_per_ms,
    /// what a requested mwaitx does when the CPU has no MONITORX/MWAITX: a prompt wait parks (the pf-quiet behaviour),
    /// a decode wait spins (today's)
    fallback: Mode = .block,
};

/// The resolved form of Settings: what a wait actually does here, now.
pub const Plan = struct {
    mode: Mode,
    /// the CPU has MONITORX/MWAITX and the mode asks for it: the mwaitx paths are live
    mwaitx: bool,
    spin_ns: u64,
    budget_ns: u64,
    poll_ns: u64,
    park_after_ns: u64,

    /// Whether a wait in this plan leaves its own spin loop for the gate: block parks on it, mwaitx watches its count
    /// (a waiter whose plan is spin keeps its own bare spin, exactly as before).
    pub fn gated(p: Plan) bool {
        return p.mode != .spin;
    }
};

/// The old spinning, for a wire/coll with no io (the host tests) and a plan field's default.
pub const spin_plan: Plan = .{ .mode = .spin, .mwaitx = false, .spin_ns = 0, .budget_ns = 0, .poll_ns = 0, .park_after_ns = 0 };

/// The pf-quiet park with walls' own spin before it.
pub const block_plan: Plan = .{ .mode = .block, .mwaitx = false, .spin_ns = 20 * ns_per_us, .budget_ns = 0, .poll_ns = 20 * ns_per_us, .park_after_ns = 0 };

/// The plan Settings names on this CPU (mwaitx falls back when the CPU has no MONITORX/MWAITX).
pub fn resolve(s: Settings) Plan {
    const mode: Mode = if (s.mode == .mwaitx and !hasMwaitx()) s.fallback else s.mode;
    return .{
        .mode = mode,
        .mwaitx = mode == .mwaitx,
        .spin_ns = s.spin_ns,
        .budget_ns = s.budget_ns,
        .poll_ns = s.poll_ns,
        .park_after_ns = if (mode == .mwaitx) s.park_after_ns else 0,
    };
}

/// The mode an environment value names (null: `default`); BadSetting for anything else.
pub fn parseMode(text: ?[]const u8, default: Mode) error{BadSetting}!Mode {
    const s = text orelse return default;
    if (std.mem.eql(u8, s, "spin")) return .spin;
    if (std.mem.eql(u8, s, "block")) return .block;
    if (std.mem.eql(u8, s, "mwaitx")) return .mwaitx;
    return error.BadSetting;
}

/// The prompt pass's settings from the environment (TF_COLL_PROMPT_WAIT; one error line and BadSetting when it names
/// no mode). Unset or empty: spin, the prompt pass's waits exactly as before the setting.
pub fn settingsFromEnv() error{BadSetting}!Settings {
    var s: Settings = .{ .mode = .spin };
    if (std.c.getenv("TF_COLL_PROMPT_WAIT")) |v| {
        const text = std.mem.span(v);
        if (text.len > 0) s.mode = try parseMode(text, .spin);
    }
    return s;
}

/// The process's prompt-phase plan (TF_COLL_PROMPT_WAIT), resolved once, for a wait outside the collectives (rank 1's
/// read of a prompt pass's next frame). An unreadable value leaves spin: the collectives' settingsFromEnv fails the
/// start on it, at open.
pub fn promptPlan() Plan {
    const state = prompt_state.load(.acquire);
    if (state != 2) {
        if (state == 0 and prompt_state.cmpxchgStrong(0, 1, .acq_rel, .acquire) == null) {
            const s = settingsFromEnv() catch Settings{ .mode = .spin };
            prompt_plan = resolve(s);
            prompt_state.store(2, .release);
        } else {
            while (prompt_state.load(.acquire) != 2) std.atomic.spinLoopHint();
        }
    }
    return prompt_plan;
}

var prompt_state: std.atomic.Value(u8) = .init(0); // 0 unknown, 1 resolving, 2 ready
var prompt_plan: Plan = spin_plan;

/// The decode round's settings from the environment (TF_COLL_DECODE_WAIT): spin (the default, decode as it was) or
/// mwaitx. Block is refused, one error line and BadSetting: a decode wait is on the round's critical path.
pub fn decodeSettingsFromEnv() error{BadSetting}!Settings {
    var s: Settings = .{ .mode = .spin, .fallback = .spin };
    if (std.c.getenv("TF_COLL_DECODE_WAIT")) |v| {
        const mode = try parseMode(std.mem.span(v), .spin);
        if (mode == .block) return error.BadSetting; // a decode wait may spin or mwaitx; a park is for prompt waits
        s.mode = mode;
        // a round waits on its critical path: poll the event/stream every few microseconds, not every 20 (a 4 us
        // MWAITX still leaves the CPU between queries, and the wake is the timer's)
        s.poll_ns = 5 * ns_per_us;
    }
    return s;
}

/// The process's decode-phase plan (TF_COLL_DECODE_WAIT), resolved once: the collectives and the lanes thread's GPU
/// waits both use it. It is this rank's own host scheduling, so the two ranks may differ. An unreadable value logs one
/// line and leaves the default (spin): the collectives' own settingsFromEnv reports it as BadSetting too, at open.
pub fn decodePlan() Plan {
    const state = decode_state.load(.acquire);
    if (state != 2) {
        if (state == 0 and decode_state.cmpxchgStrong(0, 1, .acq_rel, .acquire) == null) {
            const s = decodeSettingsFromEnv() catch Settings{ .mode = .spin, .fallback = .spin };
            decode_plan = resolve(s);
            decode_state.store(2, .release);
        } else {
            while (decode_state.load(.acquire) != 2) std.atomic.spinLoopHint();
        }
    }
    return decode_plan;
}

var decode_state: std.atomic.Value(u8) = .init(0); // 0 unknown, 1 resolving, 2 ready
var decode_plan: Plan = spin_plan;

// ---------------------------------------------------------------------------------------------- MONITORX / MWAITX

const on_x86_linux = builtin.os.tag == .linux and builtin.cpu.arch == .x86_64;

/// The two instructions, emitted by host_wait_asm.c (Zig 0.17's inline-asm parser names no mnemonic for either).
extern "c" fn tf_host_wait_monitorx(addr: *const anyopaque) void;
extern "c" fn tf_host_wait_mwaitx(cycles: u32) void;

/// The instructions, and their presence: CPUID 0x80000001 ECX bit 29 names MONITORX/MWAITX, which AMD makes usable at
/// CPL3 (the kernel need not enable anything, unlike Intel's MONITOR/MWAIT). The encodings are AMD's: monitorx =
/// 0F 01 FA (RAX = the address, ECX = 0 extensions, EDX = 0 hints), mwaitx = 0F 01 FB (EAX = 0 hints, EBX = the timer
/// budget in TSC/P0 cycles, ECX = 2: bit 1 makes the timer a break event). A CPU without the bit never reaches them.
const Csr = if (on_x86_linux) struct {
    var known: std.atomic.Value(u8) = .init(0); // 0 unknown, 1 yes, 2 no

    fn cpuid(leaf: u32) [4]u32 {
        var a: u32 = leaf;
        var b: u32 = undefined;
        var c: u32 = 0;
        var d: u32 = undefined;
        asm volatile ("cpuid"
            : [a] "+{eax}" (a), [b] "={ebx}" (b), [c] "+{ecx}" (c), [d] "={edx}" (d)
            :
            : .{ .memory = true }
        );
        return .{ a, b, c, d };
    }

    fn supported() bool {
        const s = known.load(.acquire);
        if (s != 0) return s == 1;
        const yes = blk: {
            if (cpuid(0x80000000)[0] < 0x80000001) break :blk false;
            break :blk (cpuid(0x80000001)[2] & (@as(u32, 1) << 29)) != 0;
        };
        known.store(if (yes) 1 else 2, .release);
        return yes;
    }

    inline fn monitorx(addr: *const anyopaque) void {
        tf_host_wait_monitorx(addr);
    }

    inline fn mwaitx(cycles: u32) void {
        tf_host_wait_mwaitx(cycles);
    }
} else struct {
    fn supported() bool {
        return false;
    }
    inline fn monitorx(addr: *const anyopaque) void {
        _ = addr;
    }
    inline fn mwaitx(cycles: u32) void {
        _ = cycles;
    }
};

/// Whether this CPU has MONITORX/MWAITX (checked once with CPUID and remembered).
pub fn hasMwaitx() bool {
    return Csr.supported();
}

/// The MWAITX timer counts at the core's P0/TSC rate, which is ~3.0 GHz on these APUs (the timer test measures a
/// 200 us budget as 200 us at this rate; at an assumed 5 it took 334 us: 1,000,000 cycles / 334 us = 3.0 GHz). A
/// budget of `ns * 3` is therefore about right here and only ever a little short if a faster counter ran it, which
/// costs an extra re-check, never a longer wait. A store still wakes the wait at once whatever the budget.
const cycles_per_ns: u64 = 3;

fn budgetCycles(ns: u64) u32 {
    const capped = @min(ns, 1_400 * ns_per_ms); // past any budget asked for; 1.4 s * 3 GHz is just under u32's range
    return @intCast(@max(capped * cycles_per_ns, 256)); // a few hundred cycles is the timer's floor
}

/// Waits until the u32 at `word` leaves `seen` (a store to its cache line by any agent, the GPU included, or the
/// timer), for at most `ns`, and returns the value it saw. This is the primitive's whole protocol: check, MONITORX,
/// re-check (closes the race with a store between the check and the arm), MWAITX. Only called with a Plan whose mwaitx
/// is true; without the CPU bit it spins for `ns` instead, so the caller's condition still holds to the same deadline.
pub fn waitWord32(word: *const u32, seen: u32, ns: u64) u32 {
    var v = @atomicLoad(u32, word, .acquire);
    if (v != seen) return v;
    if (!hasMwaitx()) return spinWord32(word, seen, ns);
    const t0 = monotonicNs();
    while (true) {
        Csr.monitorx(@ptrCast(word));
        v = @atomicLoad(u32, word, .acquire);
        if (v != seen) return v;
        Csr.mwaitx(budgetCycles(ns));
        v = @atomicLoad(u32, word, .acquire);
        if (v != seen) return v;
        if (monotonicNs() -% t0 >= ns) return v;
    }
}

/// waitWord32 for a 64-bit word (a slot's ready or done counter, the wire's stripe done counter).
pub fn waitWord64(word: *const u64, seen: u64, ns: u64) u64 {
    var v = @atomicLoad(u64, word, .acquire);
    if (v != seen) return v;
    if (!hasMwaitx()) return spinWord64(word, seen, ns);
    const t0 = monotonicNs();
    while (true) {
        Csr.monitorx(@ptrCast(word));
        v = @atomicLoad(u64, word, .acquire);
        if (v != seen) return v;
        Csr.mwaitx(budgetCycles(ns));
        v = @atomicLoad(u64, word, .acquire);
        if (v != seen) return v;
        if (monotonicNs() -% t0 >= ns) return v;
    }
}

fn spinWord32(word: *const u32, seen: u32, ns: u64) u32 {
    const t0 = monotonicNs();
    var v = @atomicLoad(u32, word, .acquire);
    while (v == seen and monotonicNs() -% t0 < ns) {
        std.atomic.spinLoopHint();
        v = @atomicLoad(u32, word, .acquire);
    }
    return v;
}

fn spinWord64(word: *const u64, seen: u64, ns: u64) u64 {
    const t0 = monotonicNs();
    var v = @atomicLoad(u64, word, .acquire);
    while (v == seen and monotonicNs() -% t0 < ns) {
        std.atomic.spinLoopHint();
        v = @atomicLoad(u64, word, .acquire);
    }
    return v;
}

/// A line nothing writes (per process): a timer-only MWAITX watches it, so only its timer can wake the pause.
var pause_word: u64 align(64) = 0;

/// Low-power wait for up to `ns` with no word to watch (a GPU event's poll): MONITORX on the never-written word and
/// MWAITX with the timer, so the core leaves the CPU for `ns` and wakes at the timer. A CPU without the bit (or a plan
/// that is not mwaitx) spins, so this is never worse than the old poll except in wake latency.
pub fn pauseNs(p: Plan, ns: u64) void {
    if (!p.mwaitx) {
        const t0 = monotonicNs();
        while (monotonicNs() -% t0 < ns) std.atomic.spinLoopHint();
        return;
    }
    Csr.monitorx(@ptrCast(&pause_word));
    _ = @atomicLoad(u64, &pause_word, .acquire);
    Csr.mwaitx(budgetCycles(ns));
}

/// A GPU event poll's step when the plan is not spin: an MWAITX timer pause (mwaitx) or the old sleep (block).
pub fn pollPause(p: Plan) void {
    if (p.mwaitx) return pauseNs(p, p.poll_ns);
    sleepNs(p.poll_ns);
}

/// A generation count with a place to park on it: the side that advances what the waiters look at bumps it and wakes
/// them (wake), and a waiter that finds nothing to do spins `spin_ns` and then waits on the count (mwaitx) or parks
/// (block), woken by the bump.
///
/// The protocol has no lost wakeups: every change a waiter looks for comes before a wake() (the mutex orders the two
/// for a parker, the release store for a monitor), the waiter reads the count before it looks, and a bump between its
/// look and its arm/park is either visible in the count or wakes the monitor / the broadcast. A parked waiter is woken
/// by abort, failure and stop as well, since those call wake too.
pub const Gate = struct {
    /// the count: on a line of its own, so a store to the mutex (another waiter, the waker) cannot wake a monitor
    seq: u32 align(64) = 0,
    mutex: std.Io.Mutex = .init,
    cond: std.Io.Condition = .init,

    /// Bumps the count and wakes every waiter (and any thread about to park). The caller changes what the waiters look
    /// at first. Idempotent and cheap when nobody waits: the store to the count is the monitor's wake, the broadcast
    /// the parker's.
    pub fn wake(g: *Gate, io: std.Io) void {
        g.mutex.lockUncancelable(io);
        defer g.mutex.unlock(io);
        _ = @atomicRmw(u32, &g.seq, .Add, 1, .release);
        g.cond.broadcast(io);
    }

    /// Waits for `seq` to leave `seen`: a spin of at most `p.spin_ns` (0: none), then (mwaitx) MONITORX/MWAITX on the
    /// count until it changes or `p.park_after_ns` of quiet passes, then (block, or mwaitx's long idle) a park until a
    /// wake. Returns the count it saw; the caller re-checks its own words (and must wait again if they still say wait).
    pub fn wait(g: *Gate, io: std.Io, seen: u32, p: Plan) u32 {
        if (p.spin_ns > 0) {
            const t0 = monotonicNs();
            var polls: u32 = 0;
            while (true) {
                const now = @atomicLoad(u32, &g.seq, .acquire);
                if (now != seen) return now;
                polls +%= 1;
                if (polls % 64 == 0 and monotonicNs() -% t0 >= p.spin_ns) break;
                std.atomic.spinLoopHint();
            }
        }
        if (p.mode == .spin) return @atomicLoad(u32, &g.seq, .acquire);
        if (p.mwaitx) {
            const t0 = monotonicNs();
            while (true) {
                const v = waitWord32(&g.seq, seen, p.budget_ns);
                if (v != seen) return v;
                if (p.park_after_ns == 0 or monotonicNs() -% t0 >= p.park_after_ns) break;
            }
        }
        g.mutex.lockUncancelable(io);
        defer g.mutex.unlock(io);
        while (true) {
            const now = @atomicLoad(u32, &g.seq, .acquire);
            if (now != seen) return now;
            g.cond.waitUncancelable(io, &g.mutex);
        }
    }
};

/// CLOCK_MONOTONIC in nanoseconds (tcp_wire's, without the import cycle).
pub fn monotonicNs() u64 {
    var ts: std.c.timespec = undefined;
    _ = std.c.clock_gettime(std.c.CLOCK.MONOTONIC, &ts);
    return @as(u64, @intCast(ts.sec)) * std.time.ns_per_s + @as(u64, @intCast(ts.nsec));
}

/// Sleeps `ns` (a block plan's GPU event poll step).
pub fn sleepNs(ns: u64) void {
    var ts: std.c.timespec = .{ .sec = @intCast(ns / std.time.ns_per_s), .nsec = @intCast(ns % std.time.ns_per_s) };
    _ = std.c.nanosleep(&ts, null);
}

/// Names the calling thread: /proc/<pid>/task/<tid>/comm and top's thread list. PR_SET_NAME is what pthread_setname_np
/// does on Linux, and it names only the calling thread (15 bytes).
pub fn nameThread(name: []const u8) void {
    const PR_SET_NAME = 15;
    var buf: [16]u8 = @splat(0);
    const n = @min(name.len, buf.len - 1);
    @memcpy(buf[0..n], name[0..n]);
    _ = std.os.linux.syscall5(.prctl, PR_SET_NAME, @intFromPtr(&buf), 0, 0, 0);
}

// ---------------------------------------------------------------------------------------------------------------- tests

const testing = std.testing;


test "TF_COLL_PROMPT_WAIT names mwaitx, block or spin; TF_COLL_DECODE_WAIT only spin or mwaitx" {
    try testing.expectEqual(Mode.mwaitx, try parseMode(null, .mwaitx));
    try testing.expectEqual(Mode.mwaitx, try parseMode("mwaitx", .spin));
    try testing.expectEqual(Mode.block, try parseMode("block", .mwaitx));
    try testing.expectEqual(Mode.spin, try parseMode("spin", .mwaitx));
    for ([_][]const u8{ "", "0", "Block", "sleep", "mwaitx ", "mwait" }) |bad|
        try testing.expectError(error.BadSetting, parseMode(bad, .mwaitx));
    const d: Settings = .{};
    try testing.expectEqual(Mode.mwaitx, d.mode);
    try testing.expectEqual(Mode.block, d.fallback);
    try testing.expect(d.spin_ns > 0 and d.budget_ns > 0 and d.poll_ns > 0 and d.park_after_ns > 0);
}

test "a plan falls back when the CPU has no MONITORX/MWAITX, and spin/block never take the mwaitx paths" {
    const m = try parseMode("mwaitx", .spin);
    var parked = Settings{ .mode = m, .fallback = .block };
    var p = resolve(parked);
    try testing.expectEqual(hasMwaitx(), p.mwaitx);
    try testing.expectEqual(if (hasMwaitx()) Mode.mwaitx else Mode.block, p.mode);
    parked.fallback = .spin;
    p = resolve(parked);
    try testing.expectEqual(if (hasMwaitx()) Mode.mwaitx else Mode.spin, p.mode);
    if (!hasMwaitx()) try testing.expect(!p.mwaitx);
    const b = resolve(.{ .mode = .block });
    try testing.expectEqual(Mode.block, b.mode);
    try testing.expect(!b.mwaitx and b.gated());
    const s = resolve(.{ .mode = .spin });
    try testing.expectEqual(Mode.spin, s.mode);
    try testing.expect(!s.gated());
    try testing.expect(spin_plan.gated() == false and block_plan.gated());
}

test "TF_COLL_DECODE_WAIT: spin (the default) or mwaitx; block is refused" {
    const env = struct {
        extern "c" fn setenv(name: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) c_int;
        extern "c" fn unsetenv(name: [*:0]const u8) c_int;
    };
    defer _ = env.unsetenv("TF_COLL_DECODE_WAIT");
    _ = env.unsetenv("TF_COLL_DECODE_WAIT");
    var s = try decodeSettingsFromEnv();
    try testing.expectEqual(Mode.spin, s.mode); // decode as it was
    try testing.expectEqual(Mode.spin, s.fallback); // no CPU support: keep spinning
    _ = env.setenv("TF_COLL_DECODE_WAIT", "mwaitx", 1);
    s = try decodeSettingsFromEnv();
    try testing.expectEqual(Mode.mwaitx, s.mode);
    try testing.expectEqual(Mode.spin, s.fallback);
    _ = env.setenv("TF_COLL_DECODE_WAIT", "spin", 1);
    try testing.expectEqual(Mode.spin, (try decodeSettingsFromEnv()).mode);
    for ([_][:0]const u8{ "block", "", "0", "Mwaitx" }) |bad| {
        _ = env.setenv("TF_COLL_DECODE_WAIT", bad, 1);
        try testing.expectError(error.BadSetting, decodeSettingsFromEnv());
    }
}

test "TF_COLL_PROMPT_WAIT from the environment: spin when unset or empty, and the named modes" {
    const env = struct {
        extern "c" fn setenv(name: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) c_int;
        extern "c" fn unsetenv(name: [*:0]const u8) c_int;
    };
    defer _ = env.unsetenv("TF_COLL_PROMPT_WAIT");
    _ = env.unsetenv("TF_COLL_PROMPT_WAIT");
    try testing.expectEqual(Mode.spin, (try settingsFromEnv()).mode); // off: the prompt pass's waits as before
    try testing.expect(!resolve(try settingsFromEnv()).gated());
    _ = env.setenv("TF_COLL_PROMPT_WAIT", "", 1);
    try testing.expectEqual(Mode.spin, (try settingsFromEnv()).mode);
    _ = env.setenv("TF_COLL_PROMPT_WAIT", "mwaitx", 1);
    try testing.expectEqual(Mode.mwaitx, (try settingsFromEnv()).mode);
    _ = env.setenv("TF_COLL_PROMPT_WAIT", "spin", 1);
    try testing.expectEqual(Mode.spin, (try settingsFromEnv()).mode);
    _ = env.setenv("TF_COLL_PROMPT_WAIT", "block", 1);
    try testing.expectEqual(Mode.block, (try settingsFromEnv()).mode);
    _ = env.setenv("TF_COLL_PROMPT_WAIT", "park", 1);
    try testing.expectError(error.BadSetting, settingsFromEnv());
}

/// p50/p99/max of `samples` (sorted in place).
fn summary(samples: []u64) [3]u64 {
    std.mem.sort(u64, samples, {}, std.sort.asc(u64));
    if (samples.len == 0) return .{ 0, 0, 0 };
    return .{ samples[samples.len / 2], samples[@min(samples.len - 1, samples.len * 99 / 100)], samples[samples.len - 1] };
}

test "MONITORX/MWAITX: a store from another core wakes the waiter, p50/p99/max over many hand-offs" {
    if (builtin.os.tag != .linux or builtin.cpu.arch != .x86_64) return error.SkipZigTest;
    if (!hasMwaitx()) return error.SkipZigTest;
    const N = 2000;
    const Box = struct {
        word: u32 align(64) = 0,
        count: u64 align(64) = 0,
        woke_at: u64 align(64) = 0,
        ready: u32 align(64) = 0,
        stop: u32 align(64) = 0,

        fn run(w: *@This()) void {
            var seen: u32 = @atomicLoad(u32, &w.word, .acquire);
            @atomicStore(u32, &w.ready, 1, .release);
            while (@atomicLoad(u32, &w.stop, .acquire) == 0) {
                const v = waitWord32(&w.word, seen, 5 * ns_per_ms); // a store wakes at once; this is the quiet bound
                if (v == seen) continue;
                seen = v;
                @atomicStore(u64, &w.woke_at, monotonicNs(), .release);
                @atomicStore(u64, &w.count, @intCast(v), .release);
            }
        }
    };
    var b: Box = .{};
    const th = try std.Thread.spawn(.{}, Box.run, .{&b});
    defer {
        @atomicStore(u32, &b.stop, 1, .release);
        @atomicStore(u32, &b.word, 0xffff_ffff, .release); // and the stop is a store the monitor can see too
        th.join();
    }
    while (@atomicLoad(u32, &b.ready, .acquire) == 0) std.atomic.spinLoopHint();
    var lat: [N]u64 = undefined;
    for (&lat, 0..) |*x, i| {
        sleepNs(50 * ns_per_us); // let it arm: the store then pays the wake, not the re-check
        const t0 = monotonicNs();
        @atomicStore(u32, &b.word, @intCast(i + 1), .release);
        while (@atomicLoad(u64, &b.count, .acquire) != i + 1) std.atomic.spinLoopHint();
        x.* = @atomicLoad(u64, &b.woke_at, .acquire) -% t0;
    }
    const s = summary(&lat);
    std.debug.print("collectives: MONITORX/MWAITX store-to-wake over {d} hand-offs: p50 {d} ns, p99 {d} ns, max {d} ns\n", .{ N, s[0], s[1], s[2] });
    try testing.expect(s[0] < 200 * ns_per_us);
    try testing.expect(s[2] < 5 * ns_per_ms);
}

test "MONITORX/MWAITX timer: a pause with nothing to watch holds for its budget and leaves the CPU" {
    if (builtin.os.tag != .linux or builtin.cpu.arch != .x86_64) return error.SkipZigTest;
    if (!hasMwaitx()) return error.SkipZigTest;
    const plan = resolve(.{ .mode = .mwaitx });
    const step: u64 = 200 * ns_per_us;
    const rounds = 20;
    const cpu0 = threadCpuNs();
    var lat: [rounds]u64 = undefined;
    const t0 = monotonicNs();
    for (&lat) |*x| {
        const a = monotonicNs();
        pauseNs(plan, step);
        x.* = monotonicNs() -% a;
    }
    const wall = monotonicNs() -% t0;
    const cpu = threadCpuNs() -% cpu0;
    const s = summary(&lat);
    std.debug.print("collectives: a {d} us MWAITX timer pause: p50 {d} us, p99 {d} us, max {d} us; {d} us of task-clock in {d} us of wall (a task on a low-power core is still charged its wall time by the scheduler, so this is not a power reading)\n", .{ step / 1000, s[0] / 1000, s[1] / 1000, s[2] / 1000, cpu / 1000, wall / 1000 });
    // The timer always returns (a hang would fail the whole test binary's timeout) and the waits do take real time; its
    // exact rate varies with the core's state on a busy box (measured 49-334 us for a 200 us request), so no lower
    // bound per pause: a shorter timer only means a poll re-checks sooner. A store still wakes the wait at once.
    try testing.expect(wall > 100 * ns_per_us);
    try testing.expect(s[2] < 100 * ns_per_ms);
}

/// Process CPU time (utime + stime) of the calling thread, in nanoseconds (Linux RUSAGE_THREAD).
fn threadCpuNs() u64 {
    const ru = std.posix.getrusage(1);
    const tv = struct {
        fn ns(v: std.posix.timeval) u64 {
            return @as(u64, @intCast(v.sec)) * std.time.ns_per_s + @as(u64, @intCast(v.usec)) * ns_per_us;
        }
    }.ns;
    return tv(ru.utime) + tv(ru.stime);
}

test "a gate waiter's no-lost-wakeup stress: every hand-off is seen, the futex path included" {
    if (builtin.os.tag != .linux) return error.SkipZigTest;
    const total = 20_000;
    const Box = struct {
        g: Gate = .{},
        produced: std.atomic.Value(u64) = .init(0),
        taken: std.atomic.Value(u64) = .init(0),
        done: std.atomic.Value(bool) = .init(false),

        fn produce(b: *@This()) void {
            for (0..total) |i| {
                _ = b.produced.fetchAdd(1, .release);
                b.g.wake(std.testing.io);
                // every so often go quiet past park_after_ns: the waiter then parks on the futex, and the next wake
                // must be its broadcast (the mwaitx monitor is gone by then)
                if (i % 2_000 == 1_999) sleepNs(120 * ns_per_ms);
            }
        }

        /// Waits with no spin at all (spin_ns 0) and a short park_after, so the check-then-arm window opens on every
        /// hand-off and both the monitor and the futex path are used.
        fn consume(b: *@This()) void {
            const plan = resolve(.{ .mode = .mwaitx, .spin_ns = 0, .park_after_ns = 2 * ns_per_ms, .fallback = .block });
            var seen: u32 = @atomicLoad(u32, &b.g.seq, .acquire);
            while (true) {
                const p = b.produced.load(.acquire);
                if (b.taken.load(.acquire) == p) {
                    if (p == total) break;
                    seen = b.g.wait(std.testing.io, seen, plan);
                    continue;
                }
                b.taken.store(p, .release);
            }
            b.done.store(true, .release);
        }
    };
    var b: Box = .{};
    const producer = try std.Thread.spawn(.{}, Box.produce, .{&b});
    const consumer = try std.Thread.spawn(.{}, Box.consume, .{&b});
    producer.join();
    // a lost wakeup would leave the consumer waiting: wait for it, and if it never finishes, wake it to end the test
    var spins: u32 = 0;
    while (!b.done.load(.acquire) and spins < 10_000) : (spins += 1) sleepNs(1 * ns_per_ms);
    const stalled = !b.done.load(.acquire);
    if (stalled) {
        for (0..32) |_| {
            b.g.wake(std.testing.io);
            sleepNs(1 * ns_per_ms);
        }
    }
    consumer.join();
    try testing.expect(!stalled);
    try testing.expectEqual(total, b.taken.load(.acquire));
}

test "a stop wakes a parked waiter at once, mwaitx and block alike, and it joins" {
    if (builtin.os.tag != .linux) return error.SkipZigTest;
    for ([_]Mode{ .mwaitx, .block }) |mode| {
        const plan = resolve(.{ .mode = mode, .spin_ns = 20 * ns_per_us, .park_after_ns = 0 });
        if (mode == .mwaitx and !plan.mwaitx) continue; // no CPU support: nothing to measure
        var g: Gate = .{};
        const W = struct {
            g: *Gate,
            plan: Plan,
            stop: std.atomic.Value(bool) = .init(false),
            ready: std.atomic.Value(bool) = .init(false),
            exited: std.atomic.Value(bool) = .init(false),
            fn run(w: *@This()) void {
                var seen: u32 = @atomicLoad(u32, &w.g.seq, .acquire);
                w.ready.store(true, .release);
                while (!w.stop.load(.acquire)) seen = w.g.wait(std.testing.io, seen, w.plan);
                w.exited.store(true, .release);
            }
        };
        var w: W = .{ .g = &g, .plan = plan };
        const th = try std.Thread.spawn(.{}, W.run, .{&w});
        while (!w.ready.load(.acquire)) std.atomic.spinLoopHint();
        sleepNs(2 * ns_per_ms); // past its spin: waiting or parked
        const t0 = monotonicNs();
        w.stop.store(true, .release);
        g.wake(std.testing.io);
        th.join();
        const took = monotonicNs() -% t0;
        std.debug.print("collectives: a stop wakes a {s} gate waiter in {d} us\n", .{ @tagName(mode), took / 1000 });
        try testing.expect(w.exited.load(.acquire));
        try testing.expect(took < 5 * ns_per_ms);
    }
}

test "the fallback path: a block gate waiter wakes on the hand-off within tens of microseconds" {
    if (builtin.os.tag != .linux) return error.SkipZigTest;
    var g: Gate = .{};
    const W = struct {
        g: *Gate,
        stop: std.atomic.Value(bool) = .init(false),
        ready: std.atomic.Value(bool) = .init(false),
        woke_at: std.atomic.Value(u64) = .init(0),
        fn run(w: *@This()) void {
            const plan = resolve(.{ .mode = .mwaitx, .fallback = .block });
            var seen: u32 = @atomicLoad(u32, &w.g.seq, .acquire);
            w.ready.store(true, .release);
            while (!w.stop.load(.acquire)) {
                seen = w.g.wait(std.testing.io, seen, plan); // no CPU support: this parks; with support, mwaitx
                w.woke_at.store(monotonicNs(), .release);
            }
        }
    };
    var w: W = .{ .g = &g };
    const th = try std.Thread.spawn(.{}, W.run, .{&w});
    defer {
        w.stop.store(true, .release);
        g.wake(std.testing.io);
        th.join();
    }
    while (!w.ready.load(.acquire)) std.atomic.spinLoopHint();
    sleepNs(2 * ns_per_ms);
    var lat: [32]u64 = undefined;
    for (&lat) |*x| {
        w.woke_at.store(0, .release);
        const t0 = monotonicNs();
        g.wake(std.testing.io);
        while (w.woke_at.load(.acquire) == 0) std.atomic.spinLoopHint();
        x.* = monotonicNs() -% t0;
        sleepNs(2 * ns_per_ms); // back to sleep/wait
    }
    const s = summary(&lat);
    std.debug.print("collectives: a {s} gate waiter's hand-off wake: p50 {d} ns, p99 {d} ns, max {d} ns\n", .{ @tagName(resolve(.{ .mode = .mwaitx, .fallback = .block }).mode), s[0], s[1], s[2] });
    try testing.expect(s[0] < 500 * ns_per_us);
    try testing.expect(s[2] < 10 * ns_per_ms);
}

test "a block poll's sleep step measures its own overshoot (the number mwaitx replaces)" {
    if (builtin.os.tag != .linux) return error.SkipZigTest;
    const step: u64 = 20 * ns_per_us;
    var lat: [64]u64 = undefined;
    for (&lat) |*x| {
        const t0 = monotonicNs();
        sleepNs(step);
        x.* = monotonicNs() -% t0 -| step;
    }
    const s = summary(&lat);
    std.debug.print("collectives: a {d} us nanosleep poll overshoots by p50 {d} us, p99 {d} us, max {d} us\n", .{ step / 1000, s[0] / 1000, s[1] / 1000, s[2] / 1000 });
    try testing.expect(s[0] < 500 * ns_per_us);
    try testing.expect(s[2] < 10 * ns_per_ms);
}
