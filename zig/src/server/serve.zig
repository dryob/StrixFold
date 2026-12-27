//! A server's life: keys, the listening socket, the startup lines, the live line, and a clean stop on SIGTERM or SIGINT.
const std = @import("std");
const api = @import("engine_api");
const json = @import("json.zig");
const auth = @import("auth.zig");
const cli = @import("cli.zig");
const log = @import("log.zig");
const log_time = @import("log_time.zig");
const live = @import("live.zig");
const listener_mod = @import("listener.zig");
const model_text = @import("model_text.zig");
const server_mod = @import("server.zig");
const Allocator = std.mem.Allocator;
const posix = std.posix;

var stop_requested: std.atomic.Value(bool) = .init(false);
const default_shutdown_grace_s = 5;
const max_shutdown_grace_s = 35;

fn shutdownGrace(value: []const u8) ?u8 {
    if (value.len == 0) return default_shutdown_grace_s;
    if (value[0] == '0') return null;
    for (value) |c| if (!std.ascii.isDigit(c)) return null;
    const seconds = std.fmt.parseInt(u8, value, 10) catch return null;
    return if (seconds <= max_shutdown_grace_s) seconds else null;
}

fn onStop(_: posix.SIG) callconv(.c) void {
    stop_requested.store(true, .release);
}

/// Install before model load; the shutdown watchdog stays armed through engine close and process exit.
pub fn installSignals(environ: *const std.process.Environ.Map) !void {
    const grace_s = shutdownGrace(environ.get("TENSORFOLD_SHUTDOWN_GRACE_S") orelse "") orelse {
        log_time.print("tensorfold: TENSORFOLD_SHUTDOWN_GRACE_S must be whole seconds from 1 to {d} (unset or empty: {d})\n", .{
            max_shutdown_grace_s, default_shutdown_grace_s,
        });
        return error.InvalidShutdownGrace;
    };
    const watchdog = try std.Thread.spawn(.{}, watchShutdown, .{grace_s});
    watchdog.detach();
    const stop: posix.Sigaction = .{ .handler = .{ .handler = onStop }, .mask = posix.sigemptyset(), .flags = 0 };
    posix.sigaction(.TERM, &stop, null);
    posix.sigaction(.INT, &stop, null);
    const ignore: posix.Sigaction = .{ .handler = .{ .handler = posix.SIG.IGN }, .mask = posix.sigemptyset(), .flags = 0 };
    posix.sigaction(.PIPE, &ignore, null);
}

pub fn stopping() bool {
    return stop_requested.load(.acquire);
}

fn watchShutdown(grace_s: u8) void {
    // Avoid the server, its IO, libc exit handlers and logging: they may be gone or holding a shutdown lock.
    const tick: std.c.timespec = .{ .sec = 0, .nsec = 25 * std.time.ns_per_ms };
    while (!stopping()) _ = std.c.nanosleep(&tick, null);
    // Worker drain and engine close share this deadline, even after another signal.
    const deadline = monotonicNs() + @as(i64, grace_s) * std.time.ns_per_s;
    while (true) {
        const ns = deadline - monotonicNs();
        if (ns <= 0) break;
        const remaining: std.c.timespec = .{
            .sec = @intCast(@divTrunc(ns, std.time.ns_per_s)),
            .nsec = @intCast(@rem(ns, std.time.ns_per_s)),
        };
        _ = std.c.nanosleep(&remaining, null);
    }
    std.c._exit(1);
}

fn monotonicNs() i64 {
    var now: std.c.timespec = undefined;
    // CLOCK_MONOTONIC is supported on the native server's Linux and macOS hosts.
    _ = std.c.clock_gettime(.MONOTONIC, &now);
    return @as(i64, now.sec) * std.time.ns_per_s + now.nsec;
}

/// The hard limit macOS reads as unlimited.
const rlim_infinity: u64 = std.c.RLIM.INFINITY;

/// The targets to try, in order: the hard limit when finite, else the fallbacks 65536 then 10240, first that works; never an unlimited soft limit, since a loop over every descriptor would do absurd work.
fn fillTargets(max: u64, out: *[2]u64) []const u64 {
    if (max != rlim_infinity) {
        out[0] = max;
        return out[0..1];
    }
    out[0] = 65536;
    out[1] = 10240;
    return out;
}

/// Best-effort raise of the soft open-file limit so idle keep-alives cannot exhaust a default 1024; a failure keeps the current limits, and null (caller logs) means nothing moved.
fn raiseOpenFileLimit() ?[2]u64 {
    const limit = posix.getrlimit(.NOFILE) catch return null;
    const cur: u64 = @intCast(limit.cur);
    if (cur == rlim_infinity) return null; // already unlimited
    var buf: [2]u64 = undefined;
    for (fillTargets(@intCast(limit.max), &buf)) |target| {
        if (target <= cur) continue;
        posix.setrlimit(.NOFILE, .{ .cur = @intCast(target), .max = limit.max }) catch continue;
        return .{ cur, target };
    }
    return null;
}

/// What a server needs besides its flags.
pub const Setup = struct {
    engine: api.Engine,
    text: model_text.Text,
    served: []const u8,
    model_type: []const u8 = "",
    /// Sampling defaults from generation_config.json and the flags, as a JSON object; null: greedy.
    sampling: ?json.Value = null,
    environ: ?*const std.process.Environ.Map = null,
    started: i96 = 0,
    /// Called once the socket listens, with its port (tests read it).
    on_listen: ?*const fn (port: u16) void = null,
};

fn env(s: Setup, name: []const u8) ?[]const u8 {
    const m = s.environ orelse return null;
    return m.get(name);
}

/// Serves until a stop signal; the process exit status.
pub fn run(gpa: Allocator, io: std.Io, args: cli.Args, s: Setup) u8 {
    if (stopping()) return 0;
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var problem: []const u8 = "";
    var store = auth.Store.init(gpa, args.api_key, env(s, "TENSORFOLD_API_KEY") orelse "", args.api_key_file, args.metrics_open, &problem) catch {
        log_time.print("tensorfold: {s}\n", .{if (problem.len > 0) problem else "API key file cannot be opened safely"});
        return 1;
    };
    if (!store.enabled() and !auth.loopback(args.host)) log.line("warning: non-loopback server has no API key; requests are open", .{});
    var ids: std.ArrayList([]const u8) = .empty;
    for ([_][]const []const u8{ &.{s.served}, args.alias }) |group| for (group) |raw| {
        const id = std.mem.trim(u8, raw, " \t\r\n");
        if (id.len == 0) continue;
        for (ids.items) |seen| {
            if (std.mem.eql(u8, seen, id)) break;
        } else ids.append(a, id) catch return 1;
    };
    if (s.engine.info().base_model) |id| {
        for (ids.items) |seen| if (std.mem.eql(u8, id, seen)) {
            log_time.print("tensorfold: TF_DS_BASE_MODEL conflicts with a base name or alias\n", .{});
            return 1;
        };
        ids.append(a, id) catch return 1;
    }
    const salt = if (env(s, "TENSORFOLD_SEED_SALT")) |t| std.fmt.parseInt(i64, std.mem.trim(u8, t, " "), 10) catch {
        log_time.print("tensorfold: TENSORFOLD_SEED_SALT={s}: an integer\n", .{t});
        return 1;
    } else 0;
    const keepalive_s: u32 = if (env(s, "TENSORFOLD_SSE_KEEPALIVE")) |t| std.fmt.parseInt(u32, std.mem.trim(u8, t, " "), 10) catch {
        log_time.print("tensorfold: TENSORFOLD_SSE_KEEPALIVE={s}: whole seconds (0: off)\n", .{t});
        return 1;
    } else 0;
    const schema_prompt = if (env(s, "TF_DSV41_SCHEMA_PROMPT")) |t| blk: {
        const v = std.mem.trim(u8, t, " ");
        if (v.len == 0 or std.mem.eql(u8, v, "0")) break :blk false;
        if (std.mem.eql(u8, v, "1")) break :blk true;
        std.debug.print("tensorfold: TF_DSV41_SCHEMA_PROMPT={s}: 0 or 1\n", .{t});
        return 1;
    } else false;
    const config: server_mod.Config = .{
        .served_name = s.served,
        .model_ids = ids.items,
        .default_max_tokens = args.max_tokens,
        .output_token_cap = if (std.mem.eql(u8, s.model_type, "deepseek_v41")) 65536 else null,
        .max_images = args.vision_max_images,
        .image_memo = args.vision_image_memo,
        .enable_thinking = args.thinking,
        .reasoning_effort = args.reasoning_effort,
        .thinking_budget = args.thinking_budget,
        .loop_guard = args.loop_guard,
        .keep_warm_s = args.keep_warm,
        .sse_keepalive_ms = std.math.mul(u32, keepalive_s, 1000) catch std.math.maxInt(u32),
        .dsv41_schema_prompt = schema_prompt,
        .default_sampling = s.sampling,
        .use_drafts = !args.no_drafts,
        .seed_salt = salt,
        .request_log = env(s, "TENSORFOLD_REQUEST_LOG"),
        .dashboard = args.dashboard,
        .compact_at = if (args.compact_auto) .{ .auto = {} } else if (args.compact_fraction) |f| .{ .fraction = f } else null,
        .compact_keep = args.compact_keep,
        .compact_memory = args.compact_memory,
    };
    const srv = server_mod.Server.init(gpa, io, s.engine, s.text, config, if (store.enabled()) &store else null) catch {
        log_time.print("tensorfold: the server could not start\n", .{});
        return 1;
    };
    defer srv.deinit();
    if (args.loop_guard and !srv.info.loop_guard) {
        log_time.print("tensorfold: --loop-guard is not supported by this native engine\n", .{});
        return 2;
    }
    if (raiseOpenFileLimit()) |r| log.line("open-file limit raised: soft {d} -> {d}", .{ r[0], r[1] });
    const address = resolve(io, args.host, args.port) orelse {
        log_time.print("tensorfold: cannot resolve --host {s}\n", .{args.host});
        return 1;
    };
    const lis = listener_mod.Listener.open(address) catch |e| {
        log_time.print("tensorfold: cannot listen on {s}:{d} ({s})\n", .{ args.host, args.port, @errorName(e) });
        return 1;
    };
    if (store.enabled()) auth.installHangup();
    const port = lis.port();
    if (s.on_listen) |f| f(port);
    const window = srv.info.context_window;
    if (srv.info.startup.len > 0) log.line("{s}", .{srv.info.startup});
    const now = std.Io.Clock.awake.now(io).toNanoseconds();
    const loaded = if (s.started > 0) @as(f64, @floatFromInt(now - s.started)) / 1e9 else 0;
    var window_text: [24]u8 = undefined;
    log.line("serving {s} at http://{s}:{d}/v1 (sampling: {s}; drafts: {s}; context: {s}; loaded in {d:.1}s)", .{
        s.served,                            args.host,                                                                                   port,   shownSampling(a, s.sampling),
        if (args.no_drafts) "off" else "on", if (window > 0) std.fmt.bufPrint(&window_text, "{d}", .{window}) catch "?" else "unlimited", loaded,
    });
    if (args.thinking and std.mem.indexOf(u8, s.text.templateSource(), "enable_thinking") != null)
        log.line("thinking on (the chat template's default): replies reason in reasoning_content before the answer in content, and max_tokens counts both. --no-thinking turns it off; a request can send chat_template_kwargs {{\"enable_thinking\": false}}", .{});
    live.columns_env = env(s, "COLUMNS");
    var ticker: live.Ticker = .{ .engine = s.engine };
    const drawing = live.wanted(io, if (env(s, "TENSORFOLD_NO_LIVE")) |v| std.mem.eql(u8, v, "1") else false);
    if (drawing) ticker.start();
    srv.serve(lis, &stop_requested);
    stop_requested.store(true, .release);
    lis.close();
    srv.stopConnections();
    if (drawing) ticker.finish();
    // A worker can still be waiting for the engine's finished event after socket shutdown.
    // Keep the server and caller-owned engine alive until every worker releases them.
    while (srv.open_connections.load(.acquire) > 0) std.Io.sleep(io, .fromMilliseconds(10), .awake) catch {};
    return 0;
}

/// ``--host`` as an address: an IP literal, else a name the resolver knows (localhost first).
fn resolve(io: std.Io, host: []const u8, port: u16) ?std.Io.net.IpAddress {
    if (std.Io.net.IpAddress.parse(host, port)) |ip| return ip else |_| {}
    if (std.ascii.eqlIgnoreCase(host, "localhost")) return .{ .ip4 = .loopback(port) };
    return std.Io.net.IpAddress.resolve(io, host, port) catch null;
}

/// The serving line's sampling: greedy, or each default as ``name value``.
fn shownSampling(a: Allocator, sampling: ?json.Value) []const u8 {
    const v = sampling orelse return "greedy";
    if (v != .object) return "greedy";
    const t = v.get("temperature") orelse return "greedy";
    const temp: f64 = switch (t) {
        .float => |f| f,
        .int => |i| std.fmt.parseFloat(f64, i) catch 0,
        else => 0,
    };
    if (temp <= 0) return "greedy";
    var parts: std.ArrayList([]const u8) = .empty;
    for (v.object.keys(), v.object.values()) |k, x| {
        var buf: [40]u8 = undefined;
        const text = switch (x) {
            .float => |f| json.floatRepr(&buf, f),
            .int => |i| i,
            else => "?",
        };
        parts.append(a, std.fmt.allocPrint(a, "{s} {s}", .{ k, text }) catch return "greedy") catch return "greedy";
    }
    return std.mem.join(a, ", ", parts.items) catch "greedy";
}

test "shutdown grace defaults to five seconds and accepts both bounds" {
    try std.testing.expectEqual(@as(?u8, 5), shutdownGrace(""));
    try std.testing.expectEqual(@as(?u8, 1), shutdownGrace("1"));
    try std.testing.expectEqual(@as(?u8, 35), shutdownGrace("35"));
}

test "the targets are the hard limit, or the fallbacks under an unlimited one" {
    var buf: [2]u64 = undefined;
    try std.testing.expectEqualSlices(u64, &.{524288}, fillTargets(524288, &buf));
    try std.testing.expectEqualSlices(u64, &.{ 65536, 10240 }, fillTargets(rlim_infinity, &buf));
}

test "the raise lifts a low soft limit, and a second raise does nothing" {
    const before = try posix.getrlimit(.NOFILE);
    defer posix.setrlimit(.NOFILE, before) catch {};
    if (@as(u64, @intCast(before.max)) <= 256) return error.SkipZigTest;
    try posix.setrlimit(.NOFILE, .{ .cur = 256, .max = before.max });
    const raised = raiseOpenFileLimit() orelse return error.TestExpectedRaise;
    try std.testing.expectEqual(@as(u64, 256), raised[0]);
    try std.testing.expectEqual(raised[1], @as(u64, @intCast((try posix.getrlimit(.NOFILE)).cur)));
    try std.testing.expect(raiseOpenFileLimit() == null);
}
