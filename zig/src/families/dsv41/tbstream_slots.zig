//! The coll.stage/coll.collect mapped-slab ABI, usable without a GPU backend.
const std = @import("std");
pub const Slot = extern struct { ready: u64, done: u64, consumed: u64, bytes: u64, site: u64, pad: [3]u64 };
pub const Shared = extern struct {
    abort: u32,
    pad0: u32,
    seq: u64,
    staged: u32,
    collected: u32,
    pad1: [5]u64,
    slot: [16]Slot,
};
pub fn raiseAbort(s: *Shared) void {
    _ = @cmpxchgStrong(u32, &s.abort, 0, 1, .acq_rel, .acquire);
}
pub fn idleWait(since: *u64) void {
    const now = @import("tbstream_wire.zig").monotonicNs();
    if (since.* == 0) since.* = now;
    if (now - since.* < 20 * std.time.ns_per_ms) return std.atomic.spinLoopHint();
    var ts: std.c.timespec = .{ .sec = 0, .nsec = if (now - since.* > std.time.ns_per_s) 2 * std.time.ns_per_ms else 50 * std.time.ns_per_us };
    _ = std.c.nanosleep(&ts, null);
}
