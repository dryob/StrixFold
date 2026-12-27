//! Rank 0 only. Each local user owns an independent, exclusive flock on a
//! *.lease file containing a little-endian CLOCK_MONOTONIC deadline in ns.
//! No host PID lookup: holders can live in unrelated PID namespaces.
const std = @import("std");
const c = std.c;
const r9700 = @import("r9700.zig");

pub var directory: ?[*:0]const u8 = null;
var yielding = false;
var unavailable = false;

pub fn busy() bool {
    const dir = directory orelse return false;
    const current = scan(dir, r9700.monoNow());
    if (current != yielding) {
        yielding = current;
        std.log.info("r9700: co-tenant {s}; trips={d}", .{ if (current) "busy: yield" else "idle: release", r9700.trips });
    }
    return current;
}

fn scan(path: [*:0]const u8, now: u64) bool {
    const dir = c.opendir(path) orelse {
        if (!unavailable) std.log.warn("r9700: co-tenant directory unavailable; continuing without yield", .{});
        unavailable = true;
        return false;
    };
    defer _ = c.closedir(dir);
    unavailable = false;
    while (c.readdir(dir)) |entry| {
        if (entry.type != c.DT.REG and entry.type != c.DT.UNKNOWN) continue;
        const name = std.mem.sliceTo(&entry.name, 0);
        if (!std.mem.endsWith(u8, name, ".lease")) continue;
        var buf: [std.fs.max_path_bytes]u8 = undefined;
        const file = std.fmt.bufPrintSentinel(&buf, "{s}/{s}", .{ std.mem.span(path), name }, 0) catch continue;
        const fd = c.open(file, .{ .ACCMODE = .RDONLY, .CLOEXEC = true, .NOFOLLOW = true, .NONBLOCK = true });
        if (fd < 0) continue;
        defer _ = c.close(fd);
        var bytes: [9]u8 = undefined;
        if (c.read(fd, &bytes, bytes.len) != 8 or std.mem.readInt(u64, bytes[0..8], .little) <= now) continue;
        // An unlocked file is debris. A shared probe never conflicts with another reader.
        const rc = c.flock(fd, c.LOCK.SH | c.LOCK.NB);
        if (rc != 0 and c.errno(rc) == .AGAIN) return true;
    }
    return false;
}

test "co-tenant leases overlap, expire while locked and stop on owner close" {
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(io, ".", std.testing.allocator);
    defer std.testing.allocator.free(dir);
    const a = try tmp.dir.createFile(io, "alpha.lease", .{});
    const b = try tmp.dir.createFile(io, "other-name.lease", .{});
    defer b.close(io);
    try a.lock(io, .exclusive);
    try b.lock(io, .exclusive);
    var bytes: [8]u8 = undefined;
    std.mem.writeInt(u64, &bytes, 200, .little);
    try a.writeStreamingAll(io, &bytes);
    std.mem.writeInt(u64, &bytes, 150, .little);
    try b.writeStreamingAll(io, &bytes);
    try std.testing.expect(scan(dir, 100));
    try std.testing.expect(scan(dir, 150));
    a.close(io);
    try std.testing.expect(!scan(dir, 150));
    try std.testing.expect(scan(dir, 149));
    try tmp.dir.deleteFile(io, "other-name.lease");
    try std.testing.expect(!scan(dir, 100));
}
