//! Method and path dispatch, as ``do_GET``, ``do_POST`` and ``do_DELETE`` route them.
const std = @import("std");
const json = @import("json.zig");
const http_conn = @import("http_conn.zig");
const http_body = @import("http_body.zig");
const auth = @import("auth.zig");
const openai = @import("openai.zig");
const responses = @import("responses.zig");
const anthropic = @import("anthropic.zig");
const tokens = @import("tokens.zig");
const decisions = @import("decisions.zig");
const status = @import("status_routes.zig");
const queue_cap = @import("queue_cap.zig");
const Server = @import("server.zig").Server;
const Conn = http_conn.Conn;
const Allocator = std.mem.Allocator;

pub fn dispatch(srv: *Server, conn: *Conn, a: Allocator) void {
    const m = conn.method;
    if (std.mem.eql(u8, m, "GET")) return get(srv, conn, a);
    if (std.mem.eql(u8, m, "POST")) return post(srv, conn, a);
    if (std.mem.eql(u8, m, "DELETE")) return responses.delete(srv, conn, a, responses.route(auth.routePath(conn.path)));
    const message = std.fmt.allocPrint(a, "Unsupported method ({s})", .{http_conn.pyRepr(a, m) catch m}) catch return;
    conn.sendError(a, 501, message, null) catch {};
}

/// Python's ``json.dumps(payload)`` sent as a JSON reply.
pub fn sendValue(conn: *Conn, a: Allocator, code: u16, payload: json.Value) void {
    const body = json.stringify(a, payload, .{}) catch return;
    conn.sendJson(code, body);
}

pub fn unknown(conn: *Conn, a: Allocator) void {
    const message = std.fmt.allocPrint(a, "unknown path {s}", .{conn.requestPath(a)}) catch return;
    const body = std.fmt.allocPrint(a, "{{\"error\": {{\"message\": {s}}}}}", .{json.quote(a, message, .{}) catch return}) catch return;
    conn.sendJson(404, body);
}

fn get(srv: *Server, conn: *Conn, a: Allocator) void {
    const route = auth.routePath(conn.path);
    if (responses.route(route)) |rid| if (rid.len > 0) return responses.get(srv, conn, a, rid);
    if (std.mem.eql(u8, route, "/metrics") or std.mem.eql(u8, route, "/v1/metrics")) return status.metrics(srv, conn, a);
    if (std.mem.eql(u8, route, "/dashboard")) return status.dashboard(srv, conn, a);
    if (std.mem.eql(u8, route, "/stats")) return status.stats(srv, conn, a);
    if (route.len == 0 or std.mem.eql(u8, route, "/health")) return status.health(srv, conn, a) catch {};
    if (std.mem.endsWith(u8, route, "/models")) return status.models(srv, conn, a) catch {};
    unknown(conn, a);
}

/// A refused route's body is read and dropped, so it cannot reach the next request on this connection.
fn discardBody(conn: *Conn, a: Allocator) void {
    http_body.discard(conn, a, http_body.limit) catch {};
}

fn post(srv: *Server, conn: *Conn, a: Allocator) void {
    const route = auth.routePath(conn.path);
    if (std.mem.endsWith(u8, route, "/decisions")) return gated(srv, conn, a, .decisions);
    if (anthropic.route(conn.path)) return gated(srv, conn, a, if (std.mem.endsWith(u8, route, "/count_tokens")) .count_tokens else .messages);
    if (responses.route(route)) |rid| if (rid.len == 0) return gated(srv, conn, a, .responses);
    for (tokens.paths) |r| if (std.mem.eql(u8, route, r)) return gated(srv, conn, a, if (std.mem.endsWith(u8, route, "/detokenize")) .detokenize else .tokenize);
    const is_chat = std.mem.endsWith(u8, route, "/chat/completions");
    if (!is_chat and !std.mem.endsWith(u8, route, "/completions")) {
        discardBody(conn, a);
        return unknown(conn, a);
    }
    gated(srv, conn, a, if (is_chat) .chat else .completions);
}

const Gated = enum {
    chat,
    completions,
    messages,
    responses,
    // answered beside the lanes, under their own cap (Server.aside)
    count_tokens,
    tokenize,
    detokenize,
    decisions,
};

/// The longest body a refused request has read and dropped before its 429.
const drain_max = 1 << 20;

/// A route that reads a body, behind its queue cap: 429 at the head when full, else the body is read, and only then does
/// the request take a place, which it holds to the end of its reply: a slow or stalled upload holds none.
fn gated(srv: *Server, conn: *Conn, a: Allocator, which: Gated) void {
    var ticket: queue_cap.Ticket = undefined;
    const gate = switch (which) {
        .chat, .completions, .messages, .responses => &srv.queue,
        .count_tokens, .tokenize, .detokenize, .decisions => &srv.aside,
    };
    const full = gate.full();
    if (!full) conn.body = http_body.read(conn, a, http_body.limit) catch {
        conn.uploaded();
        conn.close = true;
        return;
    };
    const entered = !full and !conn.crowded and gate.enter(&ticket, conn.arena);
    conn.uploaded();
    if (!entered) {
        if (full) { // (else the body is read already, or was refused for room and the connection closes)
            const length = if (conn.header("Content-Length")) |v| std.fmt.parseInt(u64, std.mem.trim(u8, v, " "), 10) catch null else null;
            // drained, not closed: a close over unread bytes resets the connection and the client may lose the 429
            if (length != null and length.? <= drain_max and conn.header("Transfer-Encoding") == null) discardBody(conn, a) else conn.close = true;
        }
        const message = json.quote(a, if (conn.crowded) "the server is receiving too many large requests at once; retry shortly" else queue_cap.fullMessage(a, gate) catch return, .{}) catch return;
        const body = if (which == .messages or which == .count_tokens)
            std.fmt.allocPrint(a, "{{\"type\": \"error\", \"error\": {{\"type\": \"rate_limit_error\", \"message\": {s}}}}}", .{message}) catch return
        else
            std.fmt.allocPrint(a, "{{\"error\": {{\"message\": {s}, \"type\": \"requests\", \"param\": null, \"code\": \"rate_limit_exceeded\"}}}}", .{message}) catch return;
        return conn.sendJson(429, body);
    }
    defer ticket.leave();
    switch (which) {
        .chat, .completions => openai.post(srv, conn, a, which == .chat),
        .messages, .count_tokens => anthropic.post(srv, conn, a),
        .responses => responses.post(srv, conn, a),
        .tokenize, .detokenize => tokens.post(srv, conn, a, which == .detokenize),
        .decisions => decisions.post(srv, conn, a),
    }
}
