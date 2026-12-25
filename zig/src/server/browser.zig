//! Posts a web page may not make. A browser lets any site send a "simple" POST to an address its visitor can reach,
//! this server included, without asking first: the site cannot read the reply, but the model runs. Two rules, for
//! requests that carry an Origin (browsers add it to every POST; curl and the API clients send none):
//! - the body must be declared application/json, which a browser sends to another origin only after a preflight, and
//!   this server grants none (a proxy that does decides for itself);
//! - the page must not have been loaded from this server's own port under a DNS name: this server has no page that
//!   posts, so that name was pointed here by its owner (DNS rebinding), whose page could read the replies too.
const std = @import("std");
const Conn = @import("http_conn.zig").Conn;

/// Why this request is refused (plain words, no quotes), or null. ``port``: the one the server listens on.
pub fn refusal(conn: *const Conn, port: u16) ?[]const u8 {
    if (!std.mem.eql(u8, conn.method, "POST")) return null; // (a DELETE always has a preflight)
    const origin = conn.header("Origin") orelse return null;
    // extensions and desktop apps (chrome-extension://, app://, file://) are not web pages
    const http = std.ascii.startsWithIgnoreCase(origin, "http://");
    if (!http and !std.ascii.startsWithIgnoreCase(origin, "https://") and !std.mem.eql(u8, origin, "null")) return null;
    if (!isJson(conn.header("Content-Type") orelse ""))
        return "a request from a web page must have Content-Type: application/json";
    if (http and rebound(origin["http://".len..], port))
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
    var conn = try Conn.init(std.testing.allocator, -1, "test");
    defer conn.deinit();
    conn.method = method;
    const Header = @import("http_conn.zig").Header;
    var headers: [2]Header = undefined;
    var n: usize = 0;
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
    for ([_][]const u8{
        "http://localhost:8080",    "http://127.0.0.1:8080", "http://192.168.1.20:8080",  "http://[::1]:8080",
        "http://node0:8080",        "http://node0.lan:8080", "http://box.tail1.ts.net:8080", "https://chat.example:8080",
        "http://chat.example:3000", "http://chat.example",
    }) |origin| try t.expect(try asked("POST", origin, "application/json") == null);
}
