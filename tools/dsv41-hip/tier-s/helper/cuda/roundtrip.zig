// Standalone wire benchmark using rank 0's actual socket and admission code.
// P14_INPUT contains numbered .wire halves and P14_EXPECTED the replay .out files.
const std = @import("std");
const ipc = @import("ipc");
const c = std.c;

fn env(name: [*:0]const u8) ![]const u8 {
    return std.mem.span(c.getenv(name) orelse return error.MissingSetting);
}

fn read(dir: []const u8, start: usize, ext: []const u8, dst: []u8) !void {
    const a = std.heap.c_allocator;
    const path = try a.printSentinel("{s}/{d}.{s}", .{ dir, start, ext }, 0);
    defer a.free(path);
    const fd = c.open(path.ptr, .{ .ACCMODE = .RDONLY, .CLOEXEC = true });
    if (fd < 0) return error.OpenFailed;
    defer _ = c.close(fd);
    var left = dst;
    while (left.len > 0) {
        const n = c.read(fd, left.ptr, left.len);
        if (n <= 0) return error.ShortRead;
        left = left[@intCast(n)..];
    }
}

fn now() u64 {
    var ts: c.timespec = undefined;
    _ = c.clock_gettime(.MONOTONIC, &ts);
    return @intCast(ts.sec * std.time.ns_per_s + ts.nsec);
}

pub fn main() !void {
    const input = try env("P14_INPUT");
    const expected = try env("P14_EXPECTED");
    const count = try std.fmt.parseInt(usize, try env("P14_BATCHES"), 10);
    const edit = if (c.getenv("P14_EDIT_ID")) |id| try std.fmt.parseInt(u64, std.mem.span(id), 16) else null;
    const a = std.heap.c_allocator;
    var client: ipc.Client = .{};
    if (c.getenv("TF_DS_TAIL_FROM")) |v| client.first = try std.fmt.parseInt(usize, std.mem.span(v), 10);
    const body = try a.alloc(u8, ipc.input_bytes);
    defer a.free(body);
    const output = try a.alloc(u8, ipc.outputBytes(client.first));
    defer a.free(output);
    const reference = try a.alloc(u8, output.len);
    defer a.free(reference);
    try client.claimForPrefill(try env("TF_DS_TAIL_SOCKET"), edit);
    defer client.close();
    if (client.fd < 0) return error.HelperUnavailable;
    std.debug.print("start,submit_ns,receive_ns,roundtrip_ns\n", .{});
    for (0..count) |i| {
        const start = i * 4096;
        for (0..2) |half| {
            const at = start + half * 2048;
            try read(input, at, "wire", body[half * (body.len / 2) ..][0 .. body.len / 2]);
            try read(expected, at, "out", reference[half * (output.len / 2) ..][0 .. output.len / 2]);
        }
        const ticket: ipc.Ticket = .{ .generation = 1, .request_id = i, .slot = 0, .base = 0, .start = start };
        const begin = now();
        try client.submit(ticket, body);
        const sent = now();
        try client.receive(ticket, output);
        const done = now();
        if (!std.mem.eql(u8, reference, output)) return error.OutputMismatch;
        std.debug.print("{d},{d},{d},{d}\n", .{ start, sent - begin, done - sent, done - begin });
    }
}
