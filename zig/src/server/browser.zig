//! Posts a web page may not make: any site may send a plain one here from its visitor's browser, and the model runs.
const std = @import("std");
const Conn = @import("http_conn.zig").Conn;

/// Why this request is refused (plain words, no quotes), or null. ``port``: the one the server listens on.
pub fn refusal(conn: *const Conn, port: u16) ?[]const u8 {
    if (!std.mem.eql(u8, conn.method, "POST")) return null; // (a DELETE always has a preflight)
    const origin = conn.header("Origin") orelse return null;
    // extensions and desktop apps (chrome-extension://, app://, file://) are not web pages
    const http = std.ascii.startsWithIgnoreCase(origin, "http://");
    if (!http and !std.ascii.startsWithIgnoreCase(origin, "https://") and !std.mem.eql(u8, origin, "null")) return null;
    // a browser sends JSON to another origin only after a preflight, which this server never grants
    if (!isJson(conn.header("Content-Type") orelse ""))
        return "a request from a web page must have Content-Type: application/json";
    // no page of ours posts: a public name here is DNS rebinding, unless the Host differs (a proxy forwarded it)
    if (http and rebound(origin["http://".len..], port) and std.ascii.eqlIgnoreCase(origin["http://".len..], conn.header("Host") orelse ""))
        return "a web page cannot post to this server under a public DNS name: use its IP address, localhost or a local name";
    return null;
}

fn isJson(content_type: []const u8) bool {
    const end = std.mem.indexOfScalar(u8, content_type, ';') orelse content_type.len;
    return std.ascii.eqlIgnoreCase(std.mem.trim(u8, content_type[0..end], " \t"), "application/json");
}

/// ``authority`` is ``name:port`` with this server's port and a name only public DNS answers.
fn rebound(authority: []const u8, port: u16) bool {
    const colon = std.mem.lastIndexOfScalar(u8, authority, ':') orelse return false; // port 80: a proxy's page
    if ((std.fmt.parseInt(u16, authority[colon + 1 ..], 10) catch return false) != port) return false;
    const name = authority[0..colon];
    if (std.mem.startsWith(u8, name, "[")) return false; // IPv6
    if (std.mem.indexOfScalar(u8, name, '.') == null) return false; // localhost, a host name
    if (std.Io.net.IpAddress.parse(name, 0)) |_| return false else |_| {}
    for ([_][]const u8{ ".localhost", ".local", ".lan", ".internal", ".home.arpa", ".ts.net" }) |end| if (std.ascii.endsWithIgnoreCase(name, end)) return false;
    return true;
}

fn asked(method: []const u8, origin: ?[]const u8, content_type: ?[]const u8) !?[]const u8 {
    const o = origin orelse "";
    return askedAt(if (std.mem.indexOf(u8, o, "://")) |i| o[i + 3 ..] else "node0:8080", method, origin, content_type);
}

fn askedAt(host: []const u8, method: []const u8, origin: ?[]const u8, content_type: ?[]const u8) !?[]const u8 {
    var conn = try Conn.init(std.testing.allocator, -1, "test");
    defer conn.deinit();
    conn.method = method;
    const Header = @import("http_conn.zig").Header;
    var headers: [3]Header = undefined;
    headers[0] = .{ .name = "Host", .value = host };
    var n: usize = 1;
    if (origin) |o| {
        headers[n] = .{ .name = "Origin", .value = o };
        n += 1;
    }
    if (content_type) |t| {
        headers[n] = .{ .name = "content-type", .value = t };
        n += 1;
    }
    conn.headers = headers[0..n];
    return refusal(&conn, 8080);
}

test "clients that are not web pages post as before" {
    const t = std.testing;
    try t.expect(try asked("POST", null, null) == null);
    try t.expect(try asked("POST", null, "text/plain") == null);
    try t.expect(try asked("POST", "chrome-extension://abc", "text/plain") == null);
    try t.expect(try asked("POST", "file://", null) == null);
    try t.expect(try asked("GET", "http://evil.example", null) == null);
}

test "a web page's post must be JSON, which a browser asks about first" {
    const t = std.testing;
    for ([_][]const u8{ "https://evil.example", "http://evil.example", "null", "HTTPS://evil.example" }) |origin| {
        for ([_]?[]const u8{ null, "text/plain", "application/x-www-form-urlencoded", "multipart/form-data; boundary=x", "text/plain; application/json" }) |kind|
            try t.expect(try asked("POST", origin, kind) != null);
        try t.expect(try asked("POST", origin, "application/json") == null);
        try t.expect(try asked("POST", origin, "Application/JSON; charset=utf-8") == null);
    }
}

test "a page loaded from this port under a public name was rebound" {
    const t = std.testing;
    try t.expect(try asked("POST", "http://evil.example:8080", "application/json") != null);
    try t.expect(try askedAt("EVIL.example:8080", "POST", "http://evil.example:8080", "application/json") != null);
    // a proxy on another machine with the same port: it asks this server by the server's own name
    try t.expect(try askedAt("node0:8080", "POST", "http://chat.example:8080", "application/json") == null);
    try t.expect(try askedAt("node0:8080", "POST", "http://chat.example:8080", "text/plain") != null);
    for ([_][]const u8{
        "http://localhost:8080",    "http://127.0.0.1:8080", "http://192.168.1.20:8080",  "http://[::1]:8080",
        "http://node0:8080",        "http://node0.lan:8080", "http://box.tail1.ts.net:8080", "https://chat.example:8080",
        "http://chat.example:3000", "http://chat.example",
    }) |origin| try t.expect(try asked("POST", origin, "application/json") == null);
}
