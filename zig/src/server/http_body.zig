//! Bounded request bodies, fixed-length or chunked, refused as the Python server refuses them.
const std = @import("std");
const json = @import("json.zig");
const clock = @import("clock.zig");
const log = @import("log.zig");
const errors = @import("errors.zig");
const queue_cap = @import("queue_cap.zig");
const Conn = @import("http_conn.zig").Conn;
const Allocator = std.mem.Allocator;

pub const limit = 32 * 1024 * 1024;
const metadata_limit = 65536;
/// A body is counted against Conn.uploads in pieces of this size, the first one not: small requests always have room.
const piece = 256 << 10;

/// A body, or the refusal a RequestError carries (the connection then closes).
pub const Body = union(enum) { ok: []const u8, refused: []const u8 };

fn refuse(c: *Conn, message: []const u8) Body {
    c.close = true; // once framing is uncertain, unread bytes must not become another request
    return .{ .refused = message };
}

fn isSpace(ch: u8) bool {
    return switch (ch) {
        ' ', '\t', '\n', '\r', 0x0b, 0x0c, 0x1c...0x1f, 0x85, 0xa0 => true,
        else => false,
    };
}

fn strip(s: []const u8) []const u8 {
    var start: usize = 0;
    var end = s.len;
    while (start < end and isSpace(s[start])) start += 1;
    while (end > start and isSpace(s[end - 1])) end -= 1;
    return s[start..end];
}

/// Reads one body without consuming the next request on the connection.
pub fn read(c: *Conn, a: Allocator, max: usize) Allocator.Error!Body {
    if (c.body) |b| return b; // read already (routes.gated)
    var body: std.ArrayList(u8) = .empty;
    return switch (try readInto(c, a, max, &body)) {
        .ok => .{ .ok = body.items },
        .refused => |message| .{ .refused = message },
    };
}

/// Reads one body as ``read`` does and keeps none of it.
pub fn discard(c: *Conn, a: Allocator, max: usize) Allocator.Error!void {
    _ = try readInto(c, a, max, null);
}

fn readInto(c: *Conn, a: Allocator, max: usize, body: ?*std.ArrayList(u8)) Allocator.Error!Body {
    c.upload = .{ .began = clock.nowNs(log.io()) };
    defer c.upload = null;
    const too_big = try std.fmt.allocPrint(a, "request body exceeds the {d} MiB limit", .{max / (1024 * 1024)});
    var transfers = false;
    var lengths = false;
    for (c.headers) |h| {
        if (std.ascii.eqlIgnoreCase(h.name, "Transfer-Encoding")) transfers = true;
        if (std.ascii.eqlIgnoreCase(h.name, "Content-Length")) lengths = true;
    }
    if (transfers) {
        if (lengths) return refuse(c, "Content-Length and Transfer-Encoding cannot be combined");
        var codings: usize = 0;
        var chunked = true;
        for (c.headers) |h| {
            if (!std.ascii.eqlIgnoreCase(h.name, "Transfer-Encoding")) continue;
            var it = std.mem.splitScalar(u8, h.value, ',');
            while (it.next()) |coding| {
                codings += 1;
                if (!std.ascii.eqlIgnoreCase(strip(coding), "chunked")) chunked = false;
            }
        }
        if (!chunked or codings != 1 or !std.mem.eql(u8, c.version, "HTTP/1.1"))
            return refuse(c, "unsupported request Transfer-Encoding; expected chunked over HTTP/1.1");
        return chunks(c, a, max, too_big, body);
    }
    if (!lengths) return .{ .ok = "" };
    var size: ?u64 = null;
    for (c.headers) |h| {
        if (!std.ascii.eqlIgnoreCase(h.name, "Content-Length")) continue;
        var it = std.mem.splitScalar(u8, h.value, ',');
        while (it.next()) |raw| {
            const value = strip(raw);
            if (value.len == 0 or value.len > 4300) return refuse(c, "invalid Content-Length");
            for (value) |ch| if (!std.ascii.isDigit(ch)) return refuse(c, "invalid Content-Length");
            const n = std.fmt.parseInt(u64, value, 10) catch std.math.maxInt(u64);
            if (size != null and size.? != n) return refuse(c, "conflicting Content-Length values");
            size = n;
        }
    }
    if (size.? > max) return refuse(c, too_big);
    if (body) |b| if (size.? > 0) {
        // one block (growing would leave the smaller ones in the arena), its pages untouched until the bytes come
        const room = a.rawAlloc(@intCast(size.?), .@"1", @returnAddress()) orelse return error.OutOfMemory;
        b.* = .initBuffer(room[0..@intCast(size.?)]);
    };
    if ((keep(c, a, body, size.?) catch |e| switch (e) {
        error.OutOfMemory => return error.OutOfMemory,
        else => 0,
    }) != size.?) return refuse(c, "incomplete request body");
    return .{ .ok = "" };
}

/// ``Conn.readExact`` into `body`, a piece at a time, as long as the bodies on their way in have room (else short).
fn keep(c: *Conn, a: Allocator, body: ?*std.ArrayList(u8), n: usize) !usize {
    const b = body orelse return c.readExact(a, null, n);
    var got: usize = 0;
    while (got < n) {
        const want = @min(n - got, piece);
        if (b.items.len + want > piece and !c.countUpload(want)) break;
        const read_ = try c.readExact(a, b, want);
        got += read_;
        if (read_ < want) break;
    }
    return got;
}

fn metaLine(c: *Conn, a: Allocator) Allocator.Error!?[]const u8 {
    const data = c.readLine(a, metadata_limit + 1, c.timeouts.read_ms) catch |e| switch (e) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return null,
    };
    if (data.len > metadata_limit or !std.mem.endsWith(u8, data, "\r\n")) return null;
    return data[0 .. data.len - 2];
}

fn chunks(c: *Conn, a: Allocator, max: usize, too_big: []const u8, body: ?*std.ArrayList(u8)) Allocator.Error!Body {
    var total: u64 = 0;
    var extensions: usize = 0;
    while (true) {
        const head = try metaLine(c, a) orelse return refuse(c, "invalid or oversized chunked request framing");
        const semi = std.mem.indexOfScalar(u8, head, ';');
        const size_text = if (semi) |i| std.mem.trimEnd(u8, head[0..i], " \t") else head;
        if (size_text.len == 0) return refuse(c, "invalid chunk size");
        for (size_text) |ch| if (!std.ascii.isHex(ch)) return refuse(c, "invalid chunk size");
        if (semi) |i| extensions += head.len - i - 1;
        if (extensions > metadata_limit) return refuse(c, "chunk extensions exceed the request framing limit");
        const size = std.fmt.parseInt(u64, size_text, 16) catch std.math.maxInt(u64);
        if (size > max or total + size > max) return refuse(c, too_big);
        total += size;
        if (size == 0) {
            var trailers: usize = 0;
            while (true) {
                const trailer = try metaLine(c, a) orelse return refuse(c, "invalid or oversized chunked request framing");
                if (trailer.len == 0) return .{ .ok = "" };
                trailers += trailer.len + 2;
                if (trailers > metadata_limit or !trailerName(trailer)) return refuse(c, "invalid or oversized request trailers");
            }
        }
        const got = keep(c, a, body, size) catch |e| switch (e) {
            error.OutOfMemory => return error.OutOfMemory,
            else => 0,
        };
        if (got != size) return refuse(c, "incomplete request body");
        var crlf: std.ArrayList(u8) = .empty;
        const n = c.readExact(a, &crlf, 2) catch |e| switch (e) {
            error.OutOfMemory => return error.OutOfMemory,
            else => 0,
        };
        if (n != 2) return refuse(c, "incomplete request body");
        if (!std.mem.eql(u8, crlf.items, "\r\n")) return refuse(c, "invalid chunk terminator");
    }
}

/// A trailer opens with a token and a colon.
fn trailerName(line: []const u8) bool {
    var i: usize = 0;
    while (i < line.len) : (i += 1) {
        const ch = line[i];
        const token = std.ascii.isAlphanumeric(ch) or std.mem.indexOfScalar(u8, "!#$%&'*+.^_`|~-", ch) != null;
        if (!token) break;
    }
    return i > 0 and i < line.len and line[i] == ':';
}

/// The body as JSON (an empty body reads as ``{}``): a framing refusal, or the decoder's message as another exception.
pub fn readJson(conn: *Conn, cx: *errors.Cx) errors.Refused!json.Value {
    const raw = switch (try read(conn, cx.a, limit)) {
        .ok => |b| b,
        .refused => |message| return cx.refuse(message),
    };
    return parseJson(cx, raw);
}

/// Long bodies are parsed one at a time: the values take many times their text, and are counted before the next.
const parse_alone = 1 << 20;
var parsing: std.Io.Mutex = .init;

/// A read body as JSON, what it holds charged to its request's queue cap (a 429 past the cap, as at the render).
pub fn parseJson(cx: *errors.Cx, raw: []const u8) errors.Refused!json.Value {
    const alone = raw.len > parse_alone;
    if (alone) parsing.lockUncancelable(log.io());
    defer if (alone) parsing.unlock(log.io());
    switch (try json.parse(cx.a, if (raw.len == 0) "{}" else raw)) {
        .ok => |v| {
            try queue_cap.charge(cx);
            return v;
        },
        .err => |message| return cx.other(message),
    }
}

test "a discarded body is read whole and none of it kept, fixed or chunked" {
    const Send = struct {
        fn all(fd: std.posix.fd_t, parts: []const []const u8) void {
            for (parts) |part| {
                var sent: usize = 0;
                while (sent < part.len) {
                    const n = std.c.write(fd, part[sent..].ptr, part.len - sent);
                    if (n <= 0) return;
                    sent += @intCast(n);
                }
            }
        }
    };
    const body = try std.testing.allocator.alloc(u8, 4 << 20);
    defer std.testing.allocator.free(body);
    @memset(body, 'x');
    for ([_][]const []const u8{
        &.{ "POST /nope HTTP/1.1\r\nContent-Length: 4194304\r\n\r\n", body, "GET /next HTTP/1.1\r\n\r\n" },
        &.{ "POST /nope HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n400000\r\n", body, "\r\n0\r\n\r\nGET /next HTTP/1.1\r\n\r\n" },
    }) |parts| {
        var pair: [2]std.c.fd_t = undefined;
        if (std.c.socketpair(std.posix.AF.UNIX, std.posix.SOCK.STREAM, 0, &pair) != 0) return error.SocketPair;
        defer _ = std.c.close(pair[1]);
        const sender = try std.Thread.spawn(.{}, Send.all, .{ pair[0], parts });
        defer _ = std.c.close(pair[0]);
        defer sender.join();
        var conn = try Conn.init(std.testing.allocator, pair[1], "test");
        defer conn.deinit();
        const room = try std.testing.allocator.alloc(u8, 64 << 10); // far less than the body
        defer std.testing.allocator.free(room);
        var fba: std.heap.FixedBufferAllocator = .init(room);
        const a = fba.allocator();
        try std.testing.expectEqual(.ready, try conn.readRequest(a, false));
        try discard(&conn, a, limit);
        try std.testing.expect(!conn.close);
        try std.testing.expectEqual(.ready, try conn.readRequest(a, false));
        try std.testing.expectEqualStrings("/next", conn.path);
    }
}
