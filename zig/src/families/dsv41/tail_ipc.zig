const std = @import("std");
const c = std.c;

const count = 4096;
const tcp_prefix = "tcp://";
const request_magic = "TFP14IN2";
const response_magic = "TFP14OK2";
const Header = [8 + 6 * @sizeOf(u64)]u8;

pub const Ticket = struct { generation: u64, request_id: u64, slot: u64, base: u64, start: u64 };
pub const input_bytes: usize = count * (40960 + 16 + 2048 + 144);
/// The helper runs layers [first, 20) and returns one window ring per layer and half (TF_DS_TAIL_FROM).
pub const legacy_first: usize = 18;
pub fn outputBytes(first: usize) usize {
    return count * 356 + 2 * (20 - first) * 144 * 512 * 2;
}
pub const output_bytes: usize = outputBytes(legacy_first);

/// One connection for the lifetime of rank 0. Owns the descriptor; do not copy or share an open client.
pub const Client = struct {
    fd: c.fd_t = -1,
    pending: ?Ticket = null,
    /// Elapsed-time cap for each connect, submit, or receive, including partial transfers.
    timeout_ms: u32 = 30_000,
    /// The first layer the helper must run; the reply size follows from it.
    first: usize = legacy_first,

    pub fn connect(self: *Client, path: []const u8) !void {
        if (self.fd >= 0) return error.AlreadyConnected;
        if (std.mem.startsWith(u8, path, tcp_prefix)) {
            const token = std.mem.span(c.getenv("TF_DS_TAIL_TOKEN") orelse return error.MissingTailToken);
            return self.connectTcp(path[tcp_prefix.len..], token);
        }
        const addr = try unixAddress(path);
        try self.dial(c.AF.UNIX, @ptrCast(&addr), @sizeOf(c.sockaddr.un), try self.operationDeadline());
    }

    fn connectTcp(self: *Client, endpoint: []const u8, token: []const u8) !void {
        if (token.len == 0) return error.MissingTailToken;
        const sep = std.mem.lastIndexOfScalar(u8, endpoint, ':') orelse return error.InvalidSocketPath;
        const alloc = std.heap.c_allocator;
        const host = try alloc.dupeSentinel(u8, endpoint[0..sep], 0);
        defer alloc.free(host);
        const port = try alloc.dupeSentinel(u8, endpoint[sep + 1 ..], 0);
        defer alloc.free(port);
        var hints = std.mem.zeroes(c.addrinfo);
        hints.family = c.AF.INET;
        hints.socktype = c.SOCK.STREAM;
        var res: ?*c.addrinfo = null;
        if (@backingInt(c.getaddrinfo(host.ptr, port.ptr, &hints, &res)) != 0) return error.ConnectFailed;
        const addr = res orelse return error.ConnectFailed;
        defer c.freeaddrinfo(addr);

        const deadline = try self.operationDeadline();
        try self.dial(c.AF.INET, addr.addr.?, addr.addrlen, deadline);
        errdefer self.close();
        var frame: [16]u8 = undefined;
        @memcpy(frame[0..8], "TFP14TK1");
        std.mem.writeInt(u64, frame[8..16], token.len, .little);
        try transfer(.write, self.fd, &frame, deadline);
        try transfer(.write, self.fd, token, deadline);
    }

    fn dial(self: *Client, family: c_uint, addr: *const c.sockaddr, size: c.socklen_t, deadline: u64) !void {
        const fd = c.socket(family, c.SOCK.STREAM | c.SOCK.NONBLOCK | c.SOCK.CLOEXEC, 0);
        if (fd < 0) return error.SocketFailed;
        errdefer _ = c.close(fd);

        const rc = c.connect(fd, addr, size);
        if (rc != 0) {
            // Linux AF_UNIX reports EAGAIN for a full backlog, not an in-progress connect.
            if (c.errno(rc) != .INPROGRESS) return error.ConnectFailed;
            try waitReady(fd, c.POLL.OUT, deadline);
            var status: c_int = undefined;
            var len: c.socklen_t = @sizeOf(c_int);
            if (c.getsockopt(fd, c.SOL.SOCKET, c.SO.ERROR, &status, &len) != 0 or status != 0)
                return error.ConnectFailed;
        }
        if (try monotonicNs() >= deadline) return error.Timeout;
        self.fd = fd;
    }

    /// Called once during Model.open, before registering the shared decode slab.
    /// A second connect queued on the old socket cannot receive this admission.
    pub fn claim(self: *Client, path: []const u8, edit_id: ?u64) !void {
        try self.connect(path);
        try self.admit(edit_id);
    }

    /// A missing TCP helper leaves fits() false. Keep the local slab boot
    /// contract and all pack identity checks unchanged.
    pub fn claimForPrefill(self: *Client, path: []const u8, edit_id: ?u64) !void {
        self.claim(path, edit_id) catch |err| {
            if (!std.mem.startsWith(u8, path, tcp_prefix)) return err;
            switch (err) {
                error.ConnectFailed, error.Disconnected, error.Timeout, error.SocketFailed => {
                    self.close();
                    std.log.warn("P14 TCP helper unavailable ({s}), prefilling on TP2", .{@errorName(err)});
                },
                else => return err,
            }
        };
    }

    /// First layer 18 greets TFP14UP2/UP3; another greets TFP14UP4 + u64 first, bound flag, edit id; else refused.
    fn admit(self: *Client, edit_id: ?u64) !void {
        errdefer self.close();
        const deadline = try self.operationDeadline();
        var hello: [8]u8 = undefined;
        try transfer(.read, self.fd, &hello, deadline);
        if (self.first != legacy_first or std.mem.eql(u8, &hello, "TFP14UP4")) {
            if (!std.mem.eql(u8, &hello, "TFP14UP4")) return error.TailLayersMismatch;
            var raw: [24]u8 = undefined;
            try transfer(.read, self.fd, &raw, deadline);
            if (std.mem.readInt(u64, raw[0..8], .little) != self.first) return error.TailLayersMismatch;
            const bound = std.mem.readInt(u64, raw[8..16], .little);
            const id = std.mem.readInt(u64, raw[16..24], .little);
            if (edit_id) |expected| {
                if (bound != 1 or id != expected) return error.TailEditMismatch;
            } else if (bound != 0) return error.TailEditMismatch;
            return;
        }
        if (edit_id) |expected| {
            if (!std.mem.eql(u8, &hello, "TFP14UP3")) return error.TailEditMismatch;
            var raw: [8]u8 = undefined;
            try transfer(.read, self.fd, &raw, deadline);
            if (std.mem.readInt(u64, &raw, .little) != expected) return error.TailEditMismatch;
        } else if (!std.mem.eql(u8, &hello, "TFP14UP2")) {
            return if (std.mem.eql(u8, &hello, "TFP14UP3")) error.TailEditMismatch else error.InvalidResponse;
        }
    }

    pub fn submit(self: *Client, ticket: Ticket, input: []const u8) !void {
        if (self.fd < 0) return error.NotConnected;
        if (self.pending != null) return error.RequestInFlight;
        if (input.len != input_bytes) return error.InvalidInputSize;
        errdefer self.close();
        const deadline = try self.operationDeadline();
        const header = encode(request_magic, ticket);
        try transfer(.write, self.fd, &header, deadline);
        try transfer(.write, self.fd, input, deadline);
        self.pending = ticket;
    }

    /// `out` is usable only on success. The caller validates cidx and restores the last
    /// committed state on failure; this client never reuses a failed stream.
    pub fn receive(self: *Client, ticket: Ticket, out: []u8) !void {
        if (self.fd < 0) return error.NotConnected;
        const pending = self.pending orelse return error.NoRequestInFlight;
        errdefer self.close();
        if (!std.meta.eql(ticket, pending)) return error.TicketMismatch;
        if (out.len != outputBytes(self.first)) return error.InvalidOutputSize;

        const deadline = try self.operationDeadline();
        var received: Header = undefined;
        try transfer(.read, self.fd, &received, deadline);
        const expected = encode(response_magic, pending);
        if (!std.mem.eql(u8, &received, &expected)) return error.InvalidResponse;
        try transfer(.read, self.fd, out, deadline);
        self.pending = null;
    }

    pub fn close(self: *Client) void {
        if (self.fd >= 0) _ = c.close(self.fd);
        self.fd = -1;
        self.pending = null;
    }

    fn operationDeadline(self: *const Client) !u64 {
        return (try monotonicNs()) + @as(u64, self.timeout_ms) * std.time.ns_per_ms;
    }
};

/// One outstanding transfer on a CPU thread, never a HIP thread. The producer
/// writes a different host buffer until finish joins this exchange. Drop paths
/// join before the device arena, connection or IO slices can be recycled.
pub const Exchange = struct {
    thread: ?std.Thread = null,
    status: anyerror!void = {},

    pub fn begin(self: *Exchange, client: *Client, ticket: Ticket, src: []const u8, dst: []u8) !void {
        if (self.thread != null) return error.RequestInFlight;
        self.thread = try std.Thread.spawn(.{}, exchange, .{ self, client, ticket, src, dst });
    }
    fn exchange(self: *Exchange, client: *Client, ticket: Ticket, src: []const u8, dst: []u8) void {
        client.submit(ticket, src) catch |err| {
            self.status = err;
            return;
        };
        self.status = client.receive(ticket, dst);
    }
    pub fn finish(self: *Exchange) !void {
        const thread = self.thread orelse return error.NoRequestInFlight;
        thread.join();
        self.thread = null;
        return self.status;
    }
    pub fn deinit(self: *Exchange) void {
        if (self.thread != null) self.finish() catch {};
    }
};

fn unixAddress(path: []const u8) !c.sockaddr.un {
    var addr: c.sockaddr.un = .{ .path = @splat(0) };
    if (path.len == 0 or path.len >= addr.path.len or std.mem.indexOfScalar(u8, path, 0) != null)
        return error.InvalidSocketPath;
    @memcpy(addr.path[0..path.len], path);
    return addr;
}

fn encode(magic: *const [8]u8, ticket: Ticket) Header {
    var header: Header = undefined;
    @memcpy(header[0..8], magic);
    const fields = .{ ticket.generation, ticket.request_id, ticket.slot, ticket.base, ticket.start, count };
    inline for (fields, 1..) |value, i| std.mem.writeInt(u64, header[i * 8 ..][0..8], value, .little);
    return header;
}

fn monotonicNs() !u64 {
    var ts: c.timespec = undefined;
    if (c.clock_gettime(.MONOTONIC, &ts) != 0) return error.ClockFailed;
    return @as(u64, @intCast(ts.sec)) * std.time.ns_per_s + @as(u64, @intCast(ts.nsec));
}

fn waitReady(fd: c.fd_t, events: i16, deadline: u64) !void {
    var pfd: [1]c.pollfd = .{.{ .fd = fd, .events = events, .revents = 0 }};
    while (true) {
        const left = deadline -| (try monotonicNs());
        if (left == 0) return error.Timeout;
        const ms = 1 + (left - 1) / std.time.ns_per_ms;
        const rc = c.poll(&pfd, pfd.len, @intCast(@min(ms, std.math.maxInt(c_int))));
        if (rc > 0) return; // The next syscall handles readiness, peer EOF, or socket errors.
        if (rc < 0 and c.errno(rc) != .INTR) return error.Disconnected;
    }
}

fn transfer(comptime dir: enum { read, write }, fd: c.fd_t, bytes: if (dir == .read) []u8 else []const u8, deadline: u64) !void {
    var rest = bytes;
    while (rest.len != 0) {
        if (try monotonicNs() >= deadline) return error.Timeout;
        const n = switch (dir) {
            .read => c.recv(fd, rest.ptr, rest.len, c.MSG.DONTWAIT),
            .write => c.send(fd, rest.ptr, rest.len, c.MSG.DONTWAIT | c.MSG.NOSIGNAL),
        };
        if (n > 0) {
            rest = rest[@intCast(n)..];
        } else if (n == 0) {
            return error.Disconnected;
        } else switch (c.errno(n)) {
            .INTR => continue,
            .AGAIN => try waitReady(fd, if (dir == .read) c.POLL.IN else c.POLL.OUT, deadline),
            else => return error.Disconnected,
        }
    }
}

const test_ticket: Ticket = .{
    .generation = 0x0807060504030201,
    .request_id = 0x1817161514131211,
    .slot = 0x2827262524232221,
    .base = 0x3837363534333231,
    .start = 0x4847464544434241,
};
const test_fields = "\x01\x02\x03\x04\x05\x06\x07\x08" ++ "\x11\x12\x13\x14\x15\x16\x17\x18" ++
    "\x21\x22\x23\x24\x25\x26\x27\x28" ++ "\x31\x32\x33\x34\x35\x36\x37\x38" ++
    "\x41\x42\x43\x44\x45\x46\x47\x48" ++ "\x00\x10\x00\x00\x00\x00\x00\x00";
const test_response = "TFP14OK2" ++ test_fields;

extern "c" fn mkdtemp(template: [*:0]u8) ?[*:0]u8;

fn socketPair() ![2]c.fd_t {
    var fds: [2]c.fd_t = undefined;
    try std.testing.expectEqual(@as(c_int, 0), c.socketpair(c.AF.UNIX, c.SOCK.STREAM | c.SOCK.NONBLOCK | c.SOCK.CLOEXEC, 0, &fds));
    return fds;
}

fn fixtureSend(fd: c.fd_t, bytes: []const u8) !void {
    try std.testing.expectEqual(@as(isize, @intCast(bytes.len)), c.send(fd, bytes.ptr, bytes.len, c.MSG.NOSIGNAL));
}

const Fixture = struct {
    fd: c.fd_t,
    input: []const u8,
    result: anyerror!void = {},

    fn run(self: *Fixture) void {
        defer _ = c.close(self.fd);
        self.result = self.exchange();
    }

    fn exchange(self: *const Fixture) !void {
        const request = "TFP14IN2" ++ test_fields;
        var header: [request.len]u8 = undefined;
        try self.readExact(&header);
        try std.testing.expectEqualSlices(u8, request, &header);

        var buf: [64 * 1024]u8 = undefined;
        var offset: usize = 0;
        while (offset < self.input.len) {
            const part = buf[0..@min(buf.len, self.input.len - offset)];
            try self.readExact(part);
            if (!std.mem.eql(u8, self.input[offset..][0..part.len], part)) return error.BadInputBody;
            offset += part.len;
        }

        try fixtureSend(self.fd, test_response[0..7]);
        try fixtureSend(self.fd, test_response[7..]);
        @memset(&buf, 0x83);
        const split = 4096 * 356;
        offset = 0;
        while (offset < split) {
            const len = @min(buf.len, split - offset);
            try fixtureSend(self.fd, buf[0..len]);
            offset += len;
        }
        @memset(&buf, 0xe6);
        while (offset < 2_048_000) {
            const len = @min(buf.len, 2_048_000 - offset);
            try fixtureSend(self.fd, buf[0..len]);
            offset += len;
        }
    }

    fn readExact(self: *const Fixture, bytes: []u8) !void {
        try std.testing.expectEqual(@as(isize, @intCast(bytes.len)), c.recv(self.fd, bytes.ptr, bytes.len, c.MSG.WAITALL));
    }
};

test "P14 boot admission binds rank-k to the staged edit without changing legacy hello" {
    const id: u64 = 0x0807060504030201;
    for ([_]struct { hello: []const u8, expected: ?u64, failure: ?anyerror = null }{
        .{ .hello = "TFP14UP2", .expected = null },
        .{ .hello = "TFP14UP3\x01\x02\x03\x04\x05\x06\x07\x08", .expected = id },
        .{ .hello = "TFP14UP3\x01\x02\x03\x04\x05\x06\x07\x08", .expected = id + 1, .failure = error.TailEditMismatch },
        .{ .hello = "TFP14UP2", .expected = id, .failure = error.TailEditMismatch },
        .{ .hello = "TFP14UP3", .expected = null, .failure = error.TailEditMismatch },
        .{ .hello = "TFP14UP3\x01\x02", .expected = id, .failure = error.Disconnected },
    }) |case| {
        const fds = try socketPair();
        defer _ = c.close(fds[1]);
        var client: Client = .{ .fd = fds[0], .timeout_ms = 1000 };
        defer client.close();
        try fixtureSend(fds[1], case.hello);
        try std.testing.expectEqual(@as(c_int, 0), c.shutdown(fds[1], std.os.linux.SHUT.WR));
        if (case.failure) |failure| {
            try std.testing.expectError(failure, client.admit(case.expected));
            try std.testing.expectEqual(@as(c.fd_t, -1), client.fd);
        } else {
            try client.admit(case.expected);
            try std.testing.expectEqual(fds[0], client.fd);
        }
    }
}

test "P14 boot admission checks the helper's first layer" {
    const id: u64 = 0x0807060504030201;
    const up4 = struct {
        fn hello(first: u8, bound: u8, edit: u64) [32]u8 {
            var h: [32]u8 = @splat(0);
            @memcpy(h[0..8], "TFP14UP4");
            h[8] = first;
            h[16] = bound;
            std.mem.writeInt(u64, h[24..32], edit, .little);
            return h;
        }
    };
    const plain15 = up4.hello(15, 0, 0);
    const bound15 = up4.hello(15, 1, id);
    const plain16 = up4.hello(16, 0, 0);
    for ([_]struct { hello: []const u8, first: usize, expected: ?u64, failure: ?anyerror = null }{
        .{ .hello = &plain15, .first = 15, .expected = null },
        .{ .hello = &bound15, .first = 15, .expected = id },
        .{ .hello = &plain16, .first = 15, .expected = null, .failure = error.TailLayersMismatch },
        .{ .hello = &bound15, .first = 15, .expected = id + 1, .failure = error.TailEditMismatch },
        .{ .hello = &bound15, .first = 15, .expected = null, .failure = error.TailEditMismatch },
        .{ .hello = &plain15, .first = 15, .expected = id, .failure = error.TailEditMismatch },
        // A legacy greeting cannot serve another first layer, and a rank left at 18 refuses a UP4 helper.
        .{ .hello = "TFP14UP2", .first = 15, .expected = null, .failure = error.TailLayersMismatch },
        .{ .hello = &plain15, .first = 18, .expected = null, .failure = error.TailLayersMismatch },
        .{ .hello = plain15[0..19], .first = 15, .expected = null, .failure = error.Disconnected },
    }) |case| {
        const fds = try socketPair();
        defer _ = c.close(fds[1]);
        var client: Client = .{ .fd = fds[0], .timeout_ms = 1000, .first = case.first };
        defer client.close();
        try fixtureSend(fds[1], case.hello);
        try std.testing.expectEqual(@as(c_int, 0), c.shutdown(fds[1], std.os.linux.SHUT.WR));
        if (case.failure) |failure| {
            try std.testing.expectError(failure, client.admit(case.expected));
            try std.testing.expectEqual(@as(c.fd_t, -1), client.fd);
        } else {
            try client.admit(case.expected);
            try std.testing.expectEqual(fds[0], client.fd);
        }
    }
    try std.testing.expectEqual(@as(usize, 2_048_000), outputBytes(18));
    try std.testing.expectEqual(@as(usize, 2_048_000 + 6 * 144 * 512 * 2), outputBytes(15));
}

test "a reply for another first layer has its own size" {
    const fds = try socketPair();
    defer _ = c.close(fds[1]);
    var client: Client = .{ .fd = fds[0], .pending = test_ticket, .timeout_ms = 1000, .first = 15 };
    defer client.close();
    const legacy = try std.testing.allocator.alloc(u8, output_bytes);
    defer std.testing.allocator.free(legacy);
    try std.testing.expectError(error.InvalidOutputSize, client.receive(test_ticket, legacy));
}

test "pathname Unix stream exchanges exact raw full batches, one request in flight" {
    const tmp = if (c.getenv("TMPDIR")) |path| std.mem.span(path) else ".";
    var dir_buf: [108]u8 = undefined;
    const dir = try std.mem.printSentinel(&dir_buf, "{s}/p14-ipc-XXXXXX", .{tmp}, 0);
    if (mkdtemp(dir.ptr) == null) return error.FixtureDirectoryFailed;
    defer _ = c.rmdir(dir.ptr);
    var path_buf: [108]u8 = undefined;
    const path = try std.mem.printSentinel(&path_buf, "{s}/peer", .{dir}, 0);
    const addr = try unixAddress(path);
    const listener = c.socket(c.AF.UNIX, c.SOCK.STREAM | c.SOCK.NONBLOCK | c.SOCK.CLOEXEC, 0);
    try std.testing.expect(listener >= 0);
    defer _ = c.close(listener);
    try std.testing.expectEqual(@as(c_int, 0), c.bind(listener, @ptrCast(&addr), @sizeOf(c.sockaddr.un)));
    defer _ = c.unlink(path.ptr);
    try std.testing.expectEqual(@as(c_int, 0), c.listen(listener, 1));

    const input: [*]u8 = @ptrCast(c.calloc(1, 176_816_128) orelse return error.OutOfMemory);
    defer c.free(input);
    const body = input[0..176_816_128];
    body[0] = 0xf3;
    body[body.len / 2 - 1] = 0xb5;
    body[body.len / 2] = 0xd2;
    body[body.len - 1] = 0x74;
    const out = try std.testing.allocator.alloc(u8, 2_048_000);
    defer std.testing.allocator.free(out);

    var client: Client = .{};
    defer client.close();
    try std.testing.expectError(error.NotConnected, client.submit(test_ticket, body));
    try client.connect(path);
    try std.testing.expectError(error.AlreadyConnected, client.connect(path));
    try std.testing.expectError(error.InvalidInputSize, client.submit(test_ticket, body[1..]));
    const fd = c.accept4(listener, null, null, c.SOCK.CLOEXEC);
    try std.testing.expect(fd >= 0);
    var fixture: Fixture = .{ .fd = fd, .input = body };
    const thread = blk: {
        errdefer _ = c.close(fd);
        const timeout: c.timeval = .{ .sec = 10, .usec = 0 };
        try std.testing.expectEqual(@as(c_int, 0), c.setsockopt(fd, c.SOL.SOCKET, c.SO.RCVTIMEO, &timeout, @sizeOf(c.timeval)));
        try std.testing.expectEqual(@as(c_int, 0), c.setsockopt(fd, c.SOL.SOCKET, c.SO.SNDTIMEO, &timeout, @sizeOf(c.timeval)));
        break :blk try std.Thread.spawn(.{}, Fixture.run, .{&fixture});
    };
    {
        defer thread.join();
        defer client.close();
        var flight: Exchange = .{};
        defer flight.deinit();
        try flight.begin(&client, test_ticket, body, out);
        try std.testing.expectError(error.RequestInFlight, flight.begin(&client, test_ticket, body, out));
        try flight.finish();
        try std.testing.expectError(error.NoRequestInFlight, client.receive(test_ticket, out));
    }
    try fixture.result;
    try std.testing.expect(std.mem.allEqual(u8, out[0 .. 4096 * 356], 0x83));
    try std.testing.expect(std.mem.allEqual(u8, out[4096 * 356 ..], 0xe6));
    client.close();
}

test "stale response on a live stream invalidates the client before reading the body" {
    const out = try std.testing.allocator.alloc(u8, output_bytes);
    defer std.testing.allocator.free(out);
    @memset(out, 0x71);
    // Corrupt the magic and each 64-bit wire field in turn; no response body is sent.
    for ([_]usize{ 0, 8, 16, 24, 32, 40, 48 }) |offset| {
        const fds = try socketPair();
        defer _ = c.close(fds[1]);
        var client: Client = .{ .fd = fds[0], .pending = test_ticket, .timeout_ms = 1000 };
        defer client.close();
        var stale = test_response.*;
        stale[offset] ^= 1;
        try fixtureSend(fds[1], &stale);
        try std.testing.expectError(error.InvalidResponse, client.receive(test_ticket, out));
        try std.testing.expectError(error.NotConnected, client.receive(test_ticket, out));
        var byte: u8 = undefined;
        try std.testing.expectEqual(@as(isize, 0), c.recv(fds[1], &byte, 1, c.MSG.DONTWAIT));
    }
    try std.testing.expect(std.mem.allEqual(u8, out, 0x71));
}

test "partial response body fails closed on EOF or timeout" {
    const out = try std.testing.allocator.alloc(u8, output_bytes);
    defer std.testing.allocator.free(out);
    for ([_]bool{ true, false }) |eof| {
        const fds = try socketPair();
        defer _ = c.close(fds[1]);
        var client: Client = .{ .fd = fds[0], .pending = test_ticket, .timeout_ms = if (eof) 1000 else 50 };
        defer client.close();
        try fixtureSend(fds[1], test_response ++ "\xfa");
        if (eof) try std.testing.expectEqual(@as(c_int, 0), c.shutdown(fds[1], std.os.linux.SHUT.WR));
        try std.testing.expectError(if (eof) error.Disconnected else error.Timeout, client.receive(test_ticket, out));
        try std.testing.expectError(error.NotConnected, client.receive(test_ticket, out));
    }
}

test "submit fails closed after write backpressure or a broken pipe" {
    const input: [*]const u8 = @ptrCast(c.calloc(1, input_bytes) orelse return error.OutOfMemory);
    defer c.free(@constCast(input));
    for ([_]bool{ false, true }) |broken| {
        const fds = try socketPair();
        defer if (!broken) {
            _ = c.close(fds[1]);
        };
        if (broken) _ = c.close(fds[1]);
        var client: Client = .{ .fd = fds[0], .timeout_ms = if (broken) 1000 else 50 };
        defer client.close();
        const body = input[0..input_bytes];
        try std.testing.expectError(if (broken) error.Disconnected else error.Timeout, client.submit(test_ticket, body));
        try std.testing.expectError(error.NotConnected, client.submit(test_ticket, body));
    }
}

test "TCP admission sends the token first and a disconnect leaves the tail unavailable" {
    const listener = c.socket(c.AF.INET, c.SOCK.STREAM | c.SOCK.CLOEXEC, 0);
    try std.testing.expect(listener >= 0);
    defer _ = c.close(listener);
    var address: c.sockaddr.in = .{ .port = 0, .addr = @bitCast([4]u8{ 127, 0, 0, 1 }) };
    var size: c.socklen_t = @sizeOf(c.sockaddr.in);
    try std.testing.expectEqual(@as(c_int, 0), c.bind(listener, @ptrCast(&address), size));
    try std.testing.expectEqual(@as(c_int, 0), c.getsockname(listener, @ptrCast(&address), &size));
    var buf: [32]u8 = undefined;
    const endpoint = try std.fmt.bufPrint(&buf, "127.0.0.1:{d}", .{std.mem.bigToNative(u16, address.port)});
    var client: Client = .{};
    defer client.close();
    // Bound but not listening, so no other process can take this port.
    try std.testing.expectError(error.ConnectFailed, client.connectTcp(endpoint, "test"));
    try std.testing.expectEqual(@as(c.fd_t, -1), client.fd);
    try std.testing.expectEqual(@as(c_int, 0), c.listen(listener, 1));
    try client.connectTcp(endpoint, "test");
    const fd = c.accept4(listener, null, null, c.SOCK.CLOEXEC);
    try std.testing.expect(fd >= 0);
    defer _ = c.close(fd);
    var frame: [20]u8 = undefined;
    try transfer(.read, fd, &frame, try client.operationDeadline());
    try std.testing.expectEqualSlices(u8, "TFP14TK1\x04\x00\x00\x00\x00\x00\x00\x00test", &frame);
    try fixtureSend(fd, "TFP14UP2");
    try client.admit(null);
    client.pending = test_ticket;
    try fixtureSend(fd, test_response ++ "short");
    try std.testing.expectEqual(@as(c_int, 0), c.shutdown(fd, std.os.linux.SHUT.WR));
    const out = try std.testing.allocator.alloc(u8, output_bytes);
    defer std.testing.allocator.free(out);
    try std.testing.expectError(error.Disconnected, client.receive(test_ticket, out));
    try std.testing.expect(client.pending == null and client.fd == -1);
}
