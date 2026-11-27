//! Collective frontend: graph-sized slots, eager prompt segmentation and unchanged Coll timing wrappers.
const std = @import("std");
const gpu = @import("gpu");
const coll = @import("coll.zig");
const core = @import("tbstream_core.zig");

pub const Gather = struct {
    ptr: *anyopaque,
    ops: *const Ops,
    pair: *core.Pair,
    engine: *core.Engine,
    rank: u32,
    slot_bytes: usize,
    begun: ?Begun = null,
    pub const Ops = struct {
        capturing: *const fn (*anyopaque, gpu.Stream) coll.Error!bool,
        stage: *const fn (*anyopaque, gpu.Stream, coll.Site, u64, u64, usize) coll.Error!void,
        collect: *const fn (*anyopaque, gpu.Stream, u64, usize) coll.Error!void,
        close: *const fn (*anyopaque) void,
    };
    const Begun = struct { stream: gpu.Stream, peer: u64, bytes: usize, eager: bool };
    const vtable: coll.Coll.VTable = .{ .all_gather = allGather, .gather_begin = begin, .gather_end = end, .abort = abort, .check = check, .close = close, .counts = counts };

    pub fn collective(g: *Gather) coll.Coll {
        return .{ .ptr = g, .vtable = &vtable, .rank = g.rank, .world = 2, .capturable = true };
    }
    fn self(ptr: *anyopaque) *Gather {
        return @ptrCast(@alignCast(ptr));
    }
    fn fail(g: *Gather, err: coll.Error) coll.Error {
        g.pair.fail(err);
        g.pair.check() catch |first| return first;
        return err;
    }
    fn check(ptr: *anyopaque) coll.Error!void {
        const g = self(ptr);
        if (@atomicLoad(u32, &g.pair.shared.abort, .acquire) != 0 and g.engine.w.failure.code.load(.acquire) == 0) g.pair.fail(error.Timeout);
        return g.pair.check();
    }
    fn counts(ptr: *anyopaque) coll.Coll.Counts {
        const g = self(ptr);
        return .{ .staged = @atomicLoad(u64, &g.pair.shared.seq, .acquire), .cable1 = @atomicLoad(u64, &g.pair.shared.seq, .acquire) };
    }
    fn begin(ptr: *anyopaque, stream: gpu.Stream, site: coll.Site, send: u64, recv: u64, bytes: usize) coll.Error!void {
        const g = self(ptr);
        try check(ptr);
        if (g.begun != null or bytes > std.math.maxInt(u64) / 2 or recv > std.math.maxInt(u64) - bytes * 2 or send > std.math.maxInt(u64) - bytes) return g.fail(error.CollectiveFailed);
        const large = bytes > g.slot_bytes;
        if (large and (g.ops.capturing(g.ptr, stream) catch |err| return g.fail(err))) return g.fail(error.CollectiveFailed);
        const own = recv + @as(u64, g.rank) * bytes;
        const peer = recv + @as(u64, 1 - g.rank) * bytes;
        g.begun = .{ .stream = stream, .peer = peer, .bytes = bytes, .eager = large };
        if (large) {
            var off: usize = 0;
            while (off < bytes) {
                const n = @min(g.slot_bytes, bytes - off);
                g.ops.stage(g.ptr, stream, site, send + off, own + off, n) catch |err| return g.fail(err);
                g.ops.collect(g.ptr, stream, peer + off, n) catch |err| return g.fail(err);
                off += n;
            }
        } else if (bytes != 0) g.ops.stage(g.ptr, stream, site, send, own, bytes) catch |err| return g.fail(err);
    }
    fn end(ptr: *anyopaque, stream: gpu.Stream) coll.Error!void {
        const g = self(ptr);
        try check(ptr);
        const b = g.begun orelse return g.fail(error.CollectiveFailed);
        g.begun = null;
        if (stream.handle != b.stream.handle) return g.fail(error.CollectiveFailed);
        if (!b.eager and b.bytes != 0) g.ops.collect(g.ptr, stream, b.peer, b.bytes) catch |err| return g.fail(err);
    }
    fn allGather(ptr: *anyopaque, stream: gpu.Stream, site: coll.Site, send: u64, recv: u64, bytes: usize) coll.Error!void {
        try begin(ptr, stream, site, send, recv, bytes);
        return end(ptr, stream);
    }
    fn abort(ptr: *anyopaque, _: coll.Reason) void {
        self(ptr).pair.fail(error.Aborted);
    }
    fn close(ptr: *anyopaque) void {
        const g = self(ptr);
        g.ops.close(g.ptr);
    }
};
