//! tool_choice "none" over the DeepSeek-V4.1 template: a DSML block the model writes anyway is text, never a call.
const std = @import("std");
const api = @import("engine_api");
const assets = @import("dsv41_assets");
const server = @import("root.zig");
const json = server.json;
const openai = @import("openai.zig");
const Conn = @import("http_conn.zig").Conn;
const Rig = @import("dsv41_schema_prompt_test.zig").Rig;
const Value = json.Value;

const D = "\u{ff5c}DSML\u{ff5c}";
const block = "\n\n<" ++ D ++ " calls>\n<" ++ D ++ " invoke name=\"ping\">\n\n</" ++ D ++ " invoke>\n</" ++ D ++ " calls>";

/// Answers every request with `answer`, a character an event (Rig's bytes decode no half character).
const Engine = struct {
    answer: []const u8,

    fn engine(e: *@This()) api.Engine {
        return .{ .ctx = e, .vtable = &.{ .info = info, .submit = submit, .cancel = cancel, .status = status, .memory = memory } };
    }

    fn info(_: *anyopaque) api.Info {
        return .{ .context_window = 1 << 16, .structures = true };
    }

    fn submit(ctx: *anyopaque, id: api.Id, _: *const api.Request, sink: api.Sink) api.SubmitError!void {
        const e: *Engine = @ptrCast(@alignCast(ctx));
        sink.event(sink.ctx, id, &.{ .prefilled = 0 });
        var ids: [4]u32 = undefined;
        var at: usize = 0;
        while (at < e.answer.len) {
            const n = std.unicode.utf8ByteSequenceLength(e.answer[at]) catch unreachable;
            for (e.answer[at..][0..n], ids[0..n]) |b, *t| t.* = b;
            sink.event(sink.ctx, id, &.{ .tokens = ids[0..n] });
            at += n;
        }
        sink.event(sink.ctx, id, &.{ .finished = .{ .reason = .stop } });
    }

    fn cancel(_: *anyopaque, _: api.Id) void {}

    fn status(_: *anyopaque, out: *api.Status, _: []u32) void {
        out.* = .{};
    }

    fn memory(_: *anyopaque, _: bool) ?api.Memory {
        return null;
    }
};

/// What the client got, whole or put together from the stream's deltas.
const Seen = struct {
    a: std.mem.Allocator,
    content: std.ArrayList(u8) = .empty,
    reasoning: std.ArrayList(u8) = .empty,
    calls: usize = 0,
    finish: []const u8 = "",

    fn out(c: *Seen) openai.Out {
        return .{ .ctx = c, .vt = &.{ .open = open, .event = event, .reply = reply } };
    }

    fn open(_: *anyopaque, _: usize) error{Closed}!void {}

    fn take(c: *Seen, payload: Value, part: []const u8) !void {
        const choices = payload.get("choices") orelse return;
        if (choices.array.len == 0) return;
        const choice = choices.array[0];
        if (choice.get("finish_reason")) |f| if (f == .string) {
            c.finish = try c.a.dupe(u8, f.string);
        };
        const m = choice.get(part) orelse return;
        if (m.get("content")) |t| if (t == .string) try c.content.appendSlice(c.a, t.string);
        if (m.get("reasoning_content")) |t| if (t == .string) try c.reasoning.appendSlice(c.a, t.string);
        if (m.get("tool_calls")) |t| for (t.array) |call| if (call.get("id") != null) {
            c.calls += 1; // (a streamed call's arguments follow in deltas without its id)
        };
    }

    fn event(ctx: *anyopaque, payload: ?Value) error{Closed}!void {
        const c: *Seen = @ptrCast(@alignCast(ctx));
        c.take(payload orelse return, "delta") catch return error.Closed;
    }

    fn reply(ctx: *anyopaque, _: u16, payload: Value) void {
        const c: *Seen = @ptrCast(@alignCast(ctx));
        c.take(payload, "message") catch {};
    }
};

const Ask = struct { choice: []const u8 = "none", thinking: bool = false, stream: bool = false };

fn ask(a: std.mem.Allocator, answer: []const u8, o: Ask) !Seen {
    var rig = try Rig.init(a, assets.chat_template);
    var e: Engine = .{ .answer = answer };
    var srv = try server.Server.init(std.testing.allocator, std.testing.io, e.engine(), rig.text(), .{ .served_name = "m", .model_ids = &.{"m"}, .use_drafts = false, .enable_thinking = o.thinking }, null);
    defer srv.deinit();
    const body = try std.fmt.allocPrint(a, "{{\"model\":\"m\",\"messages\":[{{\"role\":\"user\",\"content\":\"x\"}}],\"tools\":[{{\"type\":\"function\",\"function\":{{\"name\":\"ping\"}}}}],\"tool_choice\":\"{s}\",\"stream\":{},\"max_tokens\":4096}}", .{ o.choice, o.stream });
    var conn: Conn = .{ .fd = -1, .peer = "", .buf = &.{}, .gpa = a };
    var seen: Seen = .{ .a = a };
    openai.run(srv, a, seen.out(), .{ .conn = &conn }, true, (try json.parse(a, body)).ok);
    return seen;
}

test "tool_choice none: a calls block the model writes is content, whole and streamed; auto still reads the call" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    for ([_]bool{ false, true }) |stream| {
        const none = try ask(a, "Done." ++ block, .{ .stream = stream });
        try std.testing.expectEqual(@as(usize, 0), none.calls);
        try std.testing.expectEqualStrings("stop", none.finish);
        try std.testing.expectEqualStrings("Done." ++ block, none.content.items);
        const auto = try ask(a, "Done." ++ block, .{ .choice = "auto", .stream = stream });
        try std.testing.expectEqual(@as(usize, 1), auto.calls);
        try std.testing.expectEqualStrings("tool_calls", auto.finish);
        try std.testing.expectEqualStrings("Done.", auto.content.items);
    }
}

test "tool_choice none with thinking: a calls block in the reasoning or the answer stays where it was written" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    for ([_]bool{ false, true }) |stream| {
        const inside = try ask(a, "I could" ++ block ++ " but no.</think>Done.", .{ .thinking = true, .stream = stream });
        try std.testing.expectEqual(@as(usize, 0), inside.calls);
        try std.testing.expectEqualStrings("I could" ++ block ++ " but no.", inside.reasoning.items);
        try std.testing.expectEqualStrings("Done.", inside.content.items);
        const after = try ask(a, "Hm.</think>Done." ++ block, .{ .thinking = true, .stream = stream });
        try std.testing.expectEqual(@as(usize, 0), after.calls);
        try std.testing.expectEqualStrings("stop", after.finish);
        try std.testing.expectEqualStrings("Hm.", after.reasoning.items);
        try std.testing.expectEqualStrings("Done." ++ block, after.content.items);
        const open = try ask(a, "Still going" ++ block, .{ .thinking = true, .stream = stream });
        try std.testing.expectEqual(@as(usize, 0), open.calls);
        try std.testing.expectEqualStrings("Still going" ++ block, open.reasoning.items);
    }
}
