//! ``fake_serve serve FIXTURES [flags]``: the scripted engine; TF_FAKE_CONTEXT, TF_FAKE_TOKENIZER, TF_FAKE_SCRIPTS.
const std = @import("std");
const server = @import("server");
const FakeText = @import("fake_text.zig").FakeText;
const ScriptEngine = @import("fake_engine.zig").ScriptEngine;
const api = @import("engine_api");

fn imagePrepare(_: *anyopaque, _: std.mem.Allocator, bytes: []const u8, problem: *[]const u8) api.Vision.PrepareError!api.Vision.Prepared {
    if (std.mem.eql(u8, bytes, "image-X")) { // refused when prepared: a test sees whether a picture was reached
        problem.* = "image input: fake_serve prepared image-X";
        return error.BadImage;
    }
    const large = std.mem.eql(u8, bytes, "image-L"); // a large picture: few tokens, many pixels
    return .{ .tokens = if (std.mem.eql(u8, bytes, "image-B")) 8 else 4, .payload = bytes, .pixels = if (large) 1 << 20 else 100 };
}

fn announce(port: u16) void {
    var buf: [32]u8 = undefined;
    const line = std.fmt.bufPrint(&buf, "PORT {d}\n", .{port}) catch return;
    server.log.raw(line);
}

pub fn main(init: std.process.Init) !u8 {
    const gpa = init.gpa;
    const io = init.io;
    const a = init.arena.allocator();
    const argv = try init.minimal.args.toSlice(a);
    server.log.init(io, false);
    if (argv.len < 3 or !std.mem.eql(u8, argv[1], "serve")) {
        std.debug.print("usage: fake_serve serve FIXTURES [serve flags]\n", .{});
        return 2;
    }
    var u: server.cli.Usage = .{};
    const args = server.cli.parse(a, argv[2..], &u) catch {
        std.debug.print("tensorfold serve: error: {s}\n", .{u.message});
        return 2;
    };
    server.serve.installSignals(init.environ_map) catch |err| switch (err) {
        error.InvalidShutdownGrace => return 2,
        else => return err,
    };
    const dir = args.model;
    const vocab_bytes = try std.Io.Dir.cwd().readFileAlloc(io, try std.fs.path.join(a, &.{ dir, "vocab.json" }), a, .limited(1 << 20));
    const vocab = try std.json.parseFromSliceLeaky(std.json.Value, a, vocab_bytes, .{});
    var pieces: std.ArrayList([]const u8) = .empty;
    for (vocab.object.get("pieces").?.array.items) |p| try pieces.append(a, p.string);
    var fake = FakeText.init(pieces.items);
    var problem: []const u8 = "";
    const real = if (init.environ_map.get("TF_FAKE_TOKENIZER")) |path| server.hf_text.HfText.load(gpa, io, path, a, &problem) catch {
        std.debug.print("tensorfold: {s}\n", .{problem});
        return 1;
    } else null;
    defer if (real) |r| r.deinit();
    const text = if (real) |r| r.text() else fake.text();
    const scripts_path = init.environ_map.get("TF_FAKE_SCRIPTS") orelse try std.fs.path.join(a, &.{ dir, "scripts.json" });
    const scripts_bytes = try std.Io.Dir.cwd().readFileAlloc(io, scripts_path, a, .limited(4 << 20));
    const scripts = try std.json.parseFromSliceLeaky(std.json.Value, a, scripts_bytes, .{});
    const context: u32 = if (init.environ_map.get("TF_FAKE_CONTEXT")) |c| try std.fmt.parseInt(u32, c, 10) else 0;
    var engine: ScriptEngine = .{ .gpa = gpa, .io = io, .text = text, .scripts = scripts, .info_ = .{ .lanes = server.cli.parallel(args.parallel) orelse 8, .context_window = context, .call_gates = true } };
    if (init.environ_map.get("TF_FAKE_VISION")) |v| if (std.mem.eql(u8, v, "1")) {
        engine.image_tokens = if (init.environ_map.get("TF_FAKE_VISION_MAX")) |m| std.fmt.parseInt(u32, m, 10) catch 0 else 0;
        const placeholder = "<\u{ff5c}deepseek_image\u{ff5c}>";
        engine.info_.vision = .{ .ctx = &engine, .placeholder = placeholder, .token = text.tokenId(placeholder) orelse return error.NoImageToken, .prepare = imagePrepare, .max_pixels = if (init.environ_map.get("TF_FAKE_VISION_MAX_PIXELS")) |m| std.fmt.parseInt(u64, m, 10) catch 0 else 0 };
    };
    // A synthetic engine close lives outside serve.run, as the real engine's close does.
    defer if (init.environ_map.get("TF_FAKE_CLOSE")) |mode| {
        server.log.raw("CLOSE begin\n");
        if (std.mem.eql(u8, mode, "stall")) std.Io.sleep(io, .fromSeconds(60), .awake) catch unreachable;
        server.log.raw("CLOSE done\n");
    };
    return server.serve.run(gpa, io, args, .{
        .engine = engine.engine(),
        .text = text,
        .served = server.hub.servedName(args.name, args.model, dir),
        .environ = init.environ_map,
        .on_listen = announce,
    });
}
