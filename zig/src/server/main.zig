//! ``tensorfold-native``: ``capabilities --json`` for the Python switch, and ``serve MODEL [flags]`` with no Python.
const std = @import("std");
const json = @import("json.zig");
const cli = @import("cli.zig");
const log = @import("log.zig");
const hub = @import("hub.zig");
const engines = @import("engines.zig");
const serve = @import("serve.zig");
const leave = @import("leave.zig");
const hf_text = @import("hf_text.zig");
const checkpoint_cli = @import("checkpoint_cli");
const log_time = @import("log_time.zig");

pub const std_options: std.Options = .{ .logFn = log_time.logFn };

const usage_line = "usage: tensorfold serve [-h] [--host HOST] [--port PORT] [--name NAME] [--alias ALIAS] [--api-key API_KEY] [--api-key-file API_KEY_FILE] [--metrics-open] [--dashboard] [--vision-max-images VISION_MAX_IMAGES] [--context CONTEXT] [--speed-up SETTINGS] [--prompt-cache-gib PROMPT_CACHE_GIB] [--prompt-cache-over-cap] [--learn] [--learn-dir LEARN_DIR] [--learn-gib LEARN_GIB] [--max-tokens MAX_TOKENS] [--temperature TEMPERATURE] [--top-p TOP_P] [--top-k TOP_K] [--min-p MIN_P] [--draft-temperature DRAFT_TEMPERATURE] [--thinking | --no-thinking] [--reasoning-effort {low,medium,high,xhigh}] [--thinking-budget THINKING_BUDGET] [--loop-guard] [--no-drafts] [--compact-at COMPACT_AT] [--compact-keep COMPACT_KEEP] [--compact-memory COMPACT_MEMORY] [--parallel PARALLEL] [--no-update-check] [--backend {auto,mlx,cuda}] [--device DEVICE] [--segments SEGMENTS] model\n";

pub fn main(init: std.process.Init) !u8 {
    const gpa = init.gpa;
    const io = init.io;
    const a = init.arena.allocator();
    const argv = try init.minimal.args.toSlice(a);
    // These commands must work without a model, driver, GPU or checkout.
    if (argv.len == 2 and std.mem.eql(u8, argv[1], "--version")) {
        try std.Io.File.stdout().writeStreamingAll(io, "tensorfold-native " ++ @import("build_options").version ++ "\n");
        return 0;
    }
    if (argv.len == 2 and (std.mem.eql(u8, argv[1], "--help") or std.mem.eql(u8, argv[1], "-h"))) {
        try std.Io.File.stdout().writeStreamingAll(io, "usage: tensorfold-native --version | capabilities --json | models | info MODEL | pull REPO[@REVISION] | serve MODEL [flags]\n" ++ usage_line);
        return 0;
    }
    if (argv.len >= 3 and std.mem.eql(u8, argv[1], "serve")) {
        for (argv[2..]) |arg| if (std.mem.eql(u8, arg, "--help") or std.mem.eql(u8, arg, "-h")) {
            try std.Io.File.stdout().writeStreamingAll(io, usage_line);
            return 0;
        };
    }
    // the checkpoint commands need no model, GPU or driver either
    if (argv.len >= 2 and checkpoint_cli.wants(@ptrCast(argv[1..]))) return checkpoint_cli.main(init, argv[1..]);
    log.init(io, false);
    if (argv.len == 3 and std.mem.eql(u8, argv[1], "capabilities") and std.mem.eql(u8, argv[2], "--json")) {
        var out: std.Io.Writer.Allocating = .init(a);
        try cli.capabilities(&out.writer, engines.capabilities(a));
        try std.Io.File.stdout().writeStreamingAll(io, out.written());
        return 0;
    }
    if (argv.len < 2 or !std.mem.eql(u8, argv[1], "serve")) {
        log_time.print("usage: tensorfold-native capabilities --json | models | info MODEL | pull REPO[@REVISION] | serve MODEL [flags]\n", .{});
        return 2;
    }
    const started = std.Io.Clock.awake.now(io).toNanoseconds();
    var u: cli.Usage = .{};
    const args = cli.parse(a, argv[2..], &u) catch |e| switch (e) {
        error.Usage => {
            log_time.print("{s}tensorfold serve: error: {s}\n", .{ usage_line, u.message });
            return 2;
        },
        else => |x| return x,
    };
    var problem: []const u8 = "";
    const dir = try hub.resolve(a, io, init.environ_map, args.model, &problem) orelse return fail(problem);
    // an engine with raw_exit ends the process through leave() after the teardown below (this defer runs last)
    var code: u8 = 0;
    var leaving = false; // only once serve.run has returned; an earlier exit (a bad flag, a failed open) is unchanged
    defer if (leaving) leave.leave(code);
    // TF_TOKENIZER_THREAD=1: the tokenizer and the grammar tables (CPU and file work over the checkpoint's JSON,
    // independent of the engine's GPU and weight work) load on a thread of their own, under a thread-safe allocator,
    // while the engine opens, and are joined before the first request. Unset or 0: loaded first, as before.
    const tok_thread_on = if (std.c.getenv("TF_TOKENIZER_THREAD")) |v| std.mem.eql(u8, std.mem.span(v), "1") else false;
    const t_tok = std.Io.Timestamp.now(io, .awake);
    var tok: TokenizerLoad = .{ .io = io, .dir = dir };
    defer if (tok.text) |t| t.deinit(); // (after the join below: the thread may still be writing it)
    var tok_thread: ?std.Thread = null;
    defer if (tok_thread) |th| th.join();
    if (tok_thread_on) {
        tok_thread = std.Thread.spawn(.{}, TokenizerLoad.run, .{&tok}) catch null;
        if (tok_thread == null) TokenizerLoad.run(&tok);
    } else {
        tok.text = hf_text.HfText.load(gpa, io, dir, a, &problem) catch |e| return fail(if (problem.len > 0) problem else @errorName(e));
    }
    const model_type = modelType(a, io, dir);
    const opened = try engines.open(a, gpa, io, dir, model_type, args, &problem) orelse return fail(problem);
    defer opened.close(opened.ctx);
    if (tok_thread) |th| {
        th.join();
        tok_thread = null;
    }
    if (tok.err) |e| return fail(if (tok.problem.len > 0) tok.problem else @errorName(e));
    const text = tok.text.?;
    if (tok_thread_on) std.log.info("startup: tokenizer: its own {d:.2} s, {d:.2} s from spawn to join (concurrent with the engine open)", .{ @as(f64, @floatFromInt(tok.ns)) / 1e9, @as(f64, @floatFromInt(t_tok.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / 1e9 });
    code = serve.run(gpa, io, args, .{
        .engine = opened.engine,
        .text = text.text(),
        .served = hub.servedName(args.name, args.model, dir),
        .sampling = try sampling(a, io, dir, args),
        .environ = init.environ_map,
        .started = started,
    });
    leaving = opened.raw_exit;
    return code;
}

/// The tokenizer and chat template the server needs before its first request (TF_TOKENIZER_THREAD=1: loaded on its own
/// thread while the engine opens, under a thread-safe allocator separate from the engine's).
const TokenizerLoad = struct {
    io: std.Io,
    dir: []const u8,
    text: ?*hf_text.HfText = null,
    problem: []const u8 = "",
    err: ?anyerror = null,
    ns: u64 = 0, // the thread's own wall time

    fn run(t: *TokenizerLoad) void {
        const t0 = std.Io.Timestamp.now(t.io, .awake);
        t.text = hf_text.HfText.load(std.heap.smp_allocator, t.io, t.dir, std.heap.smp_allocator, &t.problem) catch |e| {
            t.err = e;
            return;
        };
        t.ns = @intCast(t0.durationTo(std.Io.Timestamp.now(t.io, .awake)).nanoseconds);
    }
};

fn fail(message: []const u8) u8 {
    log_time.print("tensorfold: {s}\n", .{message});
    return 1;
}

fn modelType(a: std.mem.Allocator, io: std.Io, dir: []const u8) []const u8 {
    const path = std.fs.path.join(a, &.{ dir, "config.json" }) catch return "unknown";
    const bytes = std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(16 << 20)) catch return "unknown";
    const doc = std.json.parseFromSliceLeaky(std.json.Value, a, bytes, .{}) catch return "unknown";
    if (doc != .object) return "unknown";
    const t = doc.object.get("model_type") orelse return "unknown";
    return if (t == .string) t.string else "unknown";
}

/// generation_config.json's sampling (``do_sample`` false is greedy), then the serve flags over it.
fn sampling(a: std.mem.Allocator, io: std.Io, dir: []const u8, args: cli.Args) !?json.Value {
    const out = try json.newObject(a);
    const path = try std.fs.path.join(a, &.{ dir, "generation_config.json" });
    if (std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(1 << 20))) |bytes| {
        if ((try json.parse(a, bytes)) == .ok) {
            const cfg = (try json.parse(a, bytes)).ok;
            for ([_][]const u8{ "temperature", "top_k", "top_p", "min_p" }) |k| if (cfg.field(k)) |v| try out.put(a, k, v);
            if (cfg.get("do_sample")) |d| if (d == .bool) {
                if (!d.bool) try out.put(a, "temperature", .{ .float = 0 }) else if (out.get("temperature") == null) try out.put(a, "temperature", .{ .float = 1 });
            };
        }
    } else |_| {}
    if (args.temperature) |t| try out.put(a, "temperature", .{ .float = t });
    if (args.top_p) |t| try out.put(a, "top_p", .{ .float = t });
    if (args.top_k) |t| try out.put(a, "top_k", try json.intValue(a, t));
    if (args.min_p) |t| try out.put(a, "min_p", .{ .float = t });
    if (args.draft_temperature) |t| try out.put(a, "draft_temperature", .{ .float = t });
    return if (out.count() > 0) json.Value{ .object = out } else null;
}
