//! Host subprocess fixture for the follower's real framed control link and signal handling.
const std = @import("std");
const Link = @import("link").Link;
const stop = @import("follower_stop");
const c = std.c;

fn announce(line: []const u8) void {
    _ = c.write(1, line.ptr, line.len);
}

pub fn main(init: std.process.Init) !u8 {
    const args = try init.minimal.args.toSlice(init.arena.allocator());
    const port = try std.fmt.parseInt(u16, args[1], 10);
    stop.install();
    var link = try Link.connect(init.io, .{ 127, 0, 0, 1 }, port, 1);
    defer link.close();
    const owner = std.Thread.getCurrentId();
    defer {
        if (std.Thread.getCurrentId() != owner) c._exit(99);
        announce("close begin\n");
        if (args.len == 3) std.Io.sleep(init.io, .fromSeconds(60), .awake) catch unreachable;
        announce("close done\n");
    }
    announce("ready\n");
    var buf: [9]u8 = undefined;
    const frame = link.recvSpinUntil(&buf, 20 * std.time.ns_per_ms, stop.stopping) catch |err| {
        if (err != error.Stopping) return err;
        announce("stopping\n");
        return 0;
    };
    if (!std.mem.eql(u8, frame, &([1]u8{9} ++ @as([8]u8, @splat(0))))) return error.BadDone;
    announce("done\n");
    return 0;
}
