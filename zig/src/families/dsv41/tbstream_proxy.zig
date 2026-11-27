//! HIP/TP2 mapped coherent slots; tensor data never uses TCP.
const std = @import("std");
const gpu = @import("gpu");
const coll = @import("coll.zig");
const proxy = @import("tcp_proxy.zig");
const wire = @import("tbstream_wire.zig");
const device = @import("tbstream_device.zig");
const core = @import("tbstream_core.zig");
const Gather = @import("tbstream_gather.zig").Gather;
const Fan = @import("fan.zig").Fan;
const Link = @import("link.zig").Link;
const Stage = gpu.Kernel("coll.stage", proxy.params.Stage);
const Collect = gpu.Kernel("coll.collect", proxy.params.Collect);
const c = std.c;

pub const TbstreamProxy = struct {
    gpa: std.mem.Allocator,
    slab: gpu.HostBuffer,
    dev: u64,
    tx_off: usize,
    rx_off: usize,
    stage: Stage,
    collect: Collect,
    deadline_ticks: u64,
    posix: [wire.max_rails]device.Posix = undefined,
    devices: [wire.max_rails]wire.Device = undefined,
    engine: core.Engine = undefined,
    pair: core.Pair = undefined,
    worker: core.Core = undefined,
    gather: Gather = undefined,
    thread: ?std.Thread = null,
    stream: ?gpu.Stream = null,
    cpu: i32,
    cleanup_done: std.atomic.Value(bool) = .init(false),

    const ops: Gather.Ops = .{ .capturing = capturing, .stage = stageSlot, .collect = collectSlot, .close = close };
    fn self(ptr: *anyopaque) *TbstreamProxy {
        return @ptrCast(@alignCast(ptr));
    }
    fn capturing(_: *anyopaque, stream: gpu.Stream) coll.Error!bool {
        return stream.capturing() catch error.CollectiveFailed;
    }
    fn remember(t: *TbstreamProxy, stream: gpu.Stream) coll.Error!void {
        if (t.stream) |s| {
            if (s.handle != stream.handle) return error.CollectiveFailed;
        }
        t.stream = stream;
    }
    fn stageSlot(ptr: *anyopaque, stream: gpu.Stream, site: coll.Site, send: u64, own: u64, bytes: usize) coll.Error!void {
        const t = self(ptr);
        try t.remember(stream);
        const s = t.engine.w.settings;
        const cfg: gpu.Config = .{ .grid = .{ .x = proxy.TcpProxy.blocks(bytes), .y = 1, .z = 1 }, .block = .{ .x = 256, .y = 1, .z = 1 } };
        t.stage.launch(stream, cfg, .{ .s = t.dev, .send = send, .tx = t.dev + t.tx_off, .own = own, .bytes = bytes, .slot_bytes = s.slot_bytes, .nslot = @intCast(s.slots), .site = (@as(u32, @backingInt(site.phase)) << 16) | site.layer, .deadline = t.deadline_ticks }) catch return error.CollectiveFailed;
    }
    fn collectSlot(ptr: *anyopaque, stream: gpu.Stream, peer: u64, bytes: usize) coll.Error!void {
        const t = self(ptr);
        const s = t.engine.w.settings;
        const cfg: gpu.Config = .{ .grid = .{ .x = proxy.TcpProxy.blocks(bytes), .y = 1, .z = 1 }, .block = .{ .x = 256, .y = 1, .z = 1 } };
        t.collect.launch(stream, cfg, .{ .s = t.dev, .rx = t.dev + t.rx_off, .peer = peer, .bytes = bytes, .slot_bytes = s.slot_bytes, .nslot = @intCast(s.slots), .deadline = t.deadline_ticks }) catch return error.CollectiveFailed;
    }
    fn run(t: *TbstreamProxy) void {
        proxy.TcpProxy.pin(t.cpu);
        t.worker.run();
    }
    fn teardown(t: *TbstreamProxy) void {
        t.worker.stop.store(true, .release);
        t.pair.fail(error.Aborted);
        const until = wire.monotonicNs() + std.time.ns_per_s;
        while (!t.worker.exited.load(.acquire)) {
            if (wire.monotonicNs() >= until) return;
            core.pause();
        }
        if (t.thread) |th| th.join();
        t.engine.close(until) catch return;
        t.pair.close();
        if (t.stream) |stream| stream.synchronizeFor(until -| wire.monotonicNs()) catch return;
        // Free can itself enter the driver: the outer owner applies the same shutdown bound.
        t.slab.free();
        t.cleanup_done.store(true, .release);
    }
    fn close(ptr: *anyopaque) void {
        const t = self(ptr);
        const th = std.Thread.spawn(.{}, teardown, .{t}) catch c._exit(70);
        const until = wire.monotonicNs() + std.time.ns_per_s;
        while (!t.cleanup_done.load(.acquire)) {
            if (wire.monotonicNs() >= until) {
                // Fail-stop before Model.close frees anything still owned by workers or GPU.
                _ = c.shutdown(t.pair.fd, c.SHUT.RDWR);
                c._exit(70);
            }
            core.pause();
        }
        th.join();
        t.gpa.destroy(t);
    }
};

pub fn open(gpa: std.mem.Allocator, io: std.Io, ctx: *const gpu.Context, kit_: ?*const coll.Kit, fan: *const Fan, id: *const coll.Identity) anyerror!coll.Coll {
    if (gpu.backend != .hip or id.world != 2 or id.rank > 1) return error.UnsupportedWorld;
    const kit = kit_ orelse return error.ProxyNeedsKit;
    const settings = try wire.Settings.fromEnv();
    if (try proxy.envU("TF_COLL_PROXY_STRIPE_KIB", 0) != 0) return error.BadSetting;
    const cpu = try proxy.envU("TF_COLL_PROXY_CPU", 6);
    if (cpu >= @bitSizeOf(std.os.linux.cpu_set_t)) return error.BadSetting;
    try device.prepare();
    const se = try @import("tbstream_control.zig").handshake(fan, id, settings);
    const stage = try Stage.bind(kit, &.{});
    const collect = try Collect.bind(kit, &.{});
    const caps = try ctx.caps();
    const tx_off = 4096;
    const rx_off = tx_off + settings.slots * settings.slot_bytes;
    var slab = try gpu.HostBuffer.allocFlags(ctx.d, rx_off + settings.slots * settings.slot_bytes, .{ .mapped = true, .coherent = true });
    errdefer slab.free();
    comptime {
        if (@sizeOf(core.Shared) != @sizeOf(proxy.Shared)) @compileError("tbstream slab size differs");
        for (@typeInfo(core.Shared).@"struct".field_names) |name| {
            if (@offsetOf(core.Shared, name) != @offsetOf(proxy.Shared, name)) @compileError("tbstream slab offset differs");
        }
    }
    @memset(slab.bytes[0..@sizeOf(core.Shared)], 0);
    const t = try gpa.create(TbstreamProxy);
    errdefer gpa.destroy(t);
    t.* = .{ .gpa = gpa, .slab = slab, .dev = try slab.device(), .tx_off = tx_off, .rx_off = rx_off, .stage = stage, .collect = collect, .deadline_ticks = proxy.deadlineTicks(caps.wall_clock_hz, se.settings.gpu_wait_ns), .cpu = @intCast(cpu) };
    // A dedicated LAN failure channel cannot race the Fan's command reader.
    var control = if (id.rank == 0) try Link.listen(se.addrs[0], se.settings.data_port + 10, FanWait) else try Link.connect(io, se.addrs[0], se.settings.data_port + 10, FanWait);
    var control_owned = true;
    errdefer if (control_owned) control.close();
    // Bind this independent channel to the already agreed Fan session before opening rings.
    var control_device: device.Posix = .{ .fd = control.fd };
    var control_failure: wire.Failure = .{};
    const control_until = wire.monotonicNs() + settings.deadline_ms * std.time.ns_per_ms;
    var peer_epoch: [16]u8 = undefined;
    if (id.rank == 0) {
        try control_device.device().writeAll(&se.epoch, &control_failure, control_until);
        try control_device.device().readAll(&peer_epoch, &control_failure, control_until);
    } else {
        try control_device.device().readAll(&peer_epoch, &control_failure, control_until);
        try control_device.device().writeAll(&se.epoch, &control_failure, control_until);
    }
    if (!std.mem.eql(u8, &peer_epoch, &se.epoch)) return error.Mismatch;
    t.engine = .{ .w = try wire.Wire.init(t.devices[0..settings.rails], settings, @intCast(id.rank), se.epoch) };
    var made: usize = 0;
    errdefer for (t.posix[0..made]) |*p| device.Posix.close(p, wire.monotonicNs() + std.time.ns_per_s) catch {};
    const until = wire.monotonicNs() + settings.deadline_ms * std.time.ns_per_ms;
    var names = std.mem.splitScalar(u8, settings.devices, ',');
    while (names.next()) |name| {
        var buf: [64]u8 = undefined;
        t.posix[made] = try device.Posix.open(try std.fmt.bufPrintSentinel(&buf, "{s}", .{name}, 0), &t.engine.w.failure, until);
        t.devices[made] = t.posix[made].device();
        made += 1;
    }
    const shared: *core.Shared = @ptrCast(@alignCast(slab.bytes.ptr));
    t.pair = .{ .fd = control.fd, .rank = @intCast(id.rank), .failure = &t.engine.w.failure, .shared = shared, .deadline_ns = settings.deadline_ms * std.time.ns_per_ms };
    t.worker = .{ .shared = shared, .tx = slab.bytes[tx_off..rx_off], .rx = slab.bytes[rx_off..], .engine = &t.engine, .pair = &t.pair };
    t.gather = .{ .ptr = t, .ops = &TbstreamProxy.ops, .pair = &t.pair, .engine = &t.engine, .rank = id.rank, .slot_bytes = settings.slot_bytes };
    try t.engine.start();
    errdefer t.engine.close(wire.monotonicNs() + std.time.ns_per_s) catch c._exit(70);
    try t.pair.start();
    control_owned = false;
    errdefer t.pair.close();
    t.thread = try std.Thread.spawn(.{}, TbstreamProxy.run, .{t});
    std.log.info("collectives: tbstream {d} rails, chunks {d} KiB, {d} slots of {d} KiB, deadline {d} ms; eager prompt segmentation, no TCP tensor fallback", .{ settings.rails, settings.chunk_bytes >> 10, settings.slots, settings.slot_bytes >> 10, settings.deadline_ms });
    return t.gather.collective();
}
const FanWait = @import("fan.zig").link_wait_s;
