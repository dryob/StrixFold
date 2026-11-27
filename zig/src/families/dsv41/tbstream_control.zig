//! USB4STREAM settings on the existing rank control handshake, before any device is opened.
const std = @import("std");
const tcp = @import("tcp_coll.zig");
const wire = @import("tbstream_wire.zig");
const Fan = @import("fan.zig").Fan;
const coll = @import("coll.zig");
const c = std.c;

pub fn handshake(fan: *const Fan, id: *const coll.Identity, settings: wire.Settings) !tcp.Session {
    var buf: [512]u8 = undefined;
    const session = try tcp.handshake(fan, id, try settings.identity(&buf));
    if (session.links != 1) return error.BadSetting;
    return session;
}

const Side = struct {
    fan: Fan,
    id: coll.Identity,
    settings: wire.Settings,
    session: ?tcp.Session = null,
    err: ?anyerror = null,

    fn run(s: *Side) void {
        s.session = handshake(&s.fan, &s.id, s.settings) catch |err| {
            s.err = err;
            return;
        };
    }
};

fn pair() ![2]Fan {
    const listener = c.socket(c.AF.INET, c.SOCK.STREAM, 0);
    if (listener < 0) return error.SocketFailed;
    defer _ = c.close(listener);
    var address: c.sockaddr.in = .{ .addr = @bitCast([4]u8{ 127, 0, 0, 1 }), .port = 0 };
    if (c.bind(listener, @ptrCast(&address), @sizeOf(c.sockaddr.in)) != 0) return error.BindFailed;
    if (c.listen(listener, 1) != 0) return error.ListenFailed;
    var len: c.socklen_t = @sizeOf(c.sockaddr.in);
    if (c.getsockname(listener, @ptrCast(&address), &len) != 0) return error.SocketFailed;
    const client = c.socket(c.AF.INET, c.SOCK.STREAM, 0);
    if (client < 0) return error.SocketFailed;
    errdefer _ = c.close(client);
    if (c.connect(client, @ptrCast(&address), len) != 0) return error.ConnectFailed;
    const server = c.accept(listener, null, null);
    if (server < 0) return error.AcceptFailed;
    for ([_]c.fd_t{ server, client }) |fd| {
        const timeout: c.timeval = .{ .sec = 2, .usec = 0 };
        _ = c.setsockopt(fd, c.SOL.SOCKET, c.SO.RCVTIMEO, std.mem.asBytes(&timeout), @sizeOf(c.timeval));
    }
    return .{ .{ .links = .{ .{ .fd = server }, null, null } }, .{ .links = .{ .{ .fd = client }, null, null } } };
}

test "tbstream: LAN control handshake compares byte settings before device open" {
    for (0..7) |field| {
        const pid = c.fork();
        if (pid < 0) return error.ForkFailed;
        if (pid == 0) {
            _ = c.alarm(10);
            checkField(field) catch c._exit(1);
            c._exit(0);
        }
        var status: c_int = 0;
        if (c.waitpid(pid, &status, 0) != pid) return error.WaitFailed;
        try std.testing.expectEqual(@as(c_int, 0), status);
    }
}

fn checkField(field: usize) !void {
    const t = std.testing;
    const settings: wire.Settings = .{ .devices = "/dev/tbstream0,/dev/tbstream1", .rails = 2, .chunk_bytes = 1024, .slot_bytes = 8192, .deadline_ms = 2000 };
    {
        var fans = try pair();
        defer for (&fans) |*fan| fan.close();
        var a: Side = .{ .fan = fans[0], .settings = settings, .id = .{ .rank = 0, .world = 2, .kit_abi = 1, .kit_sha256 = @splat('0'), .modalities = 0, .plan = "p=1" } };
        var b = a;
        b.fan = fans[1];
        b.id.rank = 1;
        switch (field) {
            1 => b.settings.devices = "/dev/tbstream1,/dev/tbstream0",
            2 => {
                b.settings.devices = "/dev/tbstream0";
                b.settings.rails = 1;
            },
            3 => b.settings.chunk_bytes = 2048,
            4 => b.settings.slot_bytes = 16384,
            5 => b.settings.slots = 4,
            6 => b.settings.deadline_ms = 3000,
            else => {},
        }
        const th = try std.Thread.spawn(.{}, Side.run, .{&b});
        a.run();
        th.join();
        if (field == 0) {
            try t.expectEqual(null, a.err);
            try t.expectEqual(null, b.err);
            try t.expectEqualSlices(u8, &a.session.?.epoch, &b.session.?.epoch);
        } else {
            try t.expectEqual(error.Mismatch, a.err.?);
            try t.expectEqual(error.Mismatch, b.err.?);
        }
    }
}
