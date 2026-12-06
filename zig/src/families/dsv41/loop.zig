//! Host-side admission for sushi loop exports on DSV41 TP2.
const std = @import("std");
const st = @import("core").safetensors;
const schedule = @import("loop_schedule.zig");

const tp_size = 2;
const hidden = 5120;
const hc_mult = 4;
const q_lora = 1280;
const head_dim = 512;
const q_heads = 64;
const o_groups = 8;
const o_lora = 1024;
const shared_inter = 2304;
const core_range = [2]usize{ schedule.core_start, schedule.core_end };
pub const trained_passes = 3;
const entry_rank = 128;
const lora_rank = 16;

pub const CdRef = enum { prev, first };

pub const Runtime = struct {
    dir: []const u8 = "",
    depth: u32 = 1,
    omega: f32 = 0,
    ref: CdRef = .prev,
    zero: bool = false,
    control: bool = false,

    pub const Keys = struct {
        LOOP_DIR: ?[]const u8 = null,
        LOOP_DEPTH: ?[]const u8 = null,
        LOOP_CONTROL: ?[]const u8 = null,
        LOOP_ZERO: ?[]const u8 = null,
        LOOP_CD_OMEGA: ?[]const u8 = null,
        LOOP_CD_REF: ?[]const u8 = null,
    };

    /// Parse unquoted serve.conf values; the result borrows the directory string.
    pub fn parse(keys: Keys) !Runtime {
        var cfg: Runtime = .{};
        if (keys.LOOP_DIR) |s| cfg.dir = trim(s);
        if (keys.LOOP_DEPTH) |s| cfg.depth = std.fmt.parseInt(u32, trim(s), 10) catch return error.BadLoopDepth;
        if (keys.LOOP_CD_OMEGA) |s| cfg.omega = std.fmt.parseFloat(f32, trim(s)) catch return error.BadLoopOmega;
        if (keys.LOOP_CD_REF) |s| cfg.ref = std.meta.stringToEnum(CdRef, trim(s)) orelse return error.BadLoopCdRef;
        if (keys.LOOP_ZERO) |s| {
            const v = trim(s);
            if (std.mem.eql(u8, v, "1")) cfg.zero = true else if (!std.mem.eql(u8, v, "0")) return error.BadLoopZero;
        }
        if (keys.LOOP_CONTROL) |s| {
            const v = trim(s);
            if (std.mem.eql(u8, v, "1")) cfg.control = true else if (!std.mem.eql(u8, v, "0")) return error.BadLoopControl;
        }
        try cfg.check();
        if (cfg.zero) cfg.omega = 0;
        return cfg;
    }

    pub fn fromEnv() !Runtime {
        return parse(.{
            .LOOP_DIR = env("TF_DS_LOOP_DIR"),
            .LOOP_DEPTH = env("TF_DS_LOOP_DEPTH"),
            .LOOP_CONTROL = env("TF_DS_LOOP_CONTROL"),
            .LOOP_ZERO = env("TF_DS_LOOP_ZERO"),
            .LOOP_CD_OMEGA = env("TF_DS_LOOP_CD_OMEGA"),
            .LOOP_CD_REF = env("TF_DS_LOOP_CD_REF"),
        });
    }

    fn env(comptime name: [:0]const u8) ?[]const u8 {
        return if (std.c.getenv(name)) |v| std.mem.span(v) else null;
    }

    /// Bounds the decode scheduler; bundle-specific hook admission is separate.
    pub fn checkDecode(cfg: Runtime) !void {
        try cfg.check();
        if (cfg.depth == 1) return;
        if (cfg.depth > trained_passes) return error.BadLoopDepth;
        if (cfg.zero and cfg.omega != 0) return error.BadLoopOmega;
    }

    pub fn active(cfg: Runtime) bool {
        return cfg.depth > 1 or cfg.control;
    }

    /// Unset preserves stock bounded replay, but loop prefill must visit every row.
    /// An explicit attempt to enable either incompatible path is a startup error.
    pub fn boundedReplay(cfg: Runtime, setting: ?[]const u8, split_min: usize) !bool {
        const enabled = if (setting) |value| blk: {
            if (std.mem.eql(u8, value, "0")) break :blk false;
            if (std.mem.eql(u8, value, "1")) break :blk true;
            return error.BadBoundedReplaySetting;
        } else !cfg.active();
        if (!enabled and split_min != 0) {
            if (cfg.active()) return error.LoopNeedsNoPrefillSplit;
            return error.PrefillSplitNeedsBoundedReplay;
        }
        if (cfg.active() and enabled) return error.LoopNeedsNoBoundedReplay;
        return enabled;
    }

    /// The loop-specific serving restrictions, before opening any ranks or allocating state.
    pub fn checkServing(cfg: Runtime, options: anytype, hip: bool, replay: ?[]const u8, split_min: usize) !bool {
        const bounded_replay = try cfg.boundedReplay(replay, split_min);
        if (cfg.active()) {
            if (!hip or options.world != 2) return error.LoopNeedsHipTp2;
            if (options.graphs) return error.LoopNeedsEager;
            if (options.modalities != .text) return error.LoopNeedsText;
            if (options.disk) return error.LoopNoDiskCache;
        }
        return bounded_replay;
    }

    /// Unadapted depth one retains the stock plan bytes, even with LOOP_ZERO.
    pub fn zeroHandshake(cfg: Runtime, buf: []u8) ![]const u8 {
        try cfg.checkDecode();
        if (!cfg.active()) return "";
        if (!cfg.zero) return error.LoopAdapterRequiresHandshake;
        return std.fmt.bufPrint(buf, " loop=zero,{d},00000000,{s}", .{ cfg.depth, @tagName(cfg.ref) });
    }

    fn trim(value: []const u8) []const u8 {
        return std.mem.trim(u8, value, " \t\r\n");
    }

    fn check(cfg: Runtime) !void {
        if (cfg.depth == 0) return error.BadLoopDepth;
        if (!std.math.isFinite(cfg.omega)) return error.BadLoopOmega;
        if (std.mem.indexOfScalar(u8, cfg.dir, 0) != null) return error.BadLoopDirectory;
        if (cfg.control) {
            if (cfg.zero) return error.LoopControlConflictsWithLoopZero;
            if (cfg.depth != 1) return error.LoopControlNeedsDepthOne;
            if (cfg.omega != 0) return error.LoopControlNeedsZeroOmega;
            if (cfg.dir.len == 0) return error.MissingLoopDirectory;
        }
        if (cfg.depth > 1) {
            if (cfg.zero and cfg.depth > trained_passes) return error.BadLoopDepth;
            if (!cfg.zero and cfg.dir.len == 0) return error.MissingLoopDirectory;
        }
    }
};

test "loop: prefill startup rejects replay and split, leaves stock defaults unchanged" {
    const t = std.testing;
    const stock: Runtime = .{};
    try t.expect(try stock.boundedReplay(null, 256));
    try t.expect(try stock.boundedReplay("1", 256));
    try t.expect(!try stock.boundedReplay("0", 0));
    try t.expectError(error.PrefillSplitNeedsBoundedReplay, stock.boundedReplay("0", 256));
    for (2..trained_passes + 1) |depth| {
        const cfg: Runtime = .{ .depth = @intCast(depth), .zero = true };
        try t.expect(!try cfg.boundedReplay(null, 0));
        try t.expect(!try cfg.boundedReplay("0", 0));
        try t.expectError(error.LoopNeedsNoBoundedReplay, cfg.boundedReplay("1", 0));
        try t.expectError(error.LoopNeedsNoBoundedReplay, cfg.boundedReplay("1", 256));
        try t.expectError(error.LoopNeedsNoPrefillSplit, cfg.boundedReplay(null, 256));
        try t.expectError(error.LoopNeedsNoPrefillSplit, cfg.boundedReplay("0", 256));
        try t.expectError(error.BadBoundedReplaySetting, cfg.boundedReplay("yes", 0));
    }
}

test "loop: serving admits eager TP2 HIP with drafts, but rejects graphs and split" {
    const t = std.testing;
    const Options = struct { world: u32 = 2, graphs: bool = false, drafts: bool = true, modalities: enum { text, text_image } = .text, disk: bool = false };
    for (2..trained_passes + 1) |depth| {
        const cfg: Runtime = .{ .depth = @intCast(depth), .zero = true };
        var options: Options = .{};
        try t.expectError(error.LoopNeedsNoPrefillSplit, cfg.checkServing(options, true, "0", 256));
        options.graphs = true;
        try t.expectError(error.LoopNeedsEager, cfg.checkServing(options, true, "0", 0));
        options.graphs = false;
        try t.expect(!try cfg.checkServing(options, true, "0", 0));
    }
}

pub const Manifest = struct {
    /// Exclusive end of the contiguous LoRA inventory starting at core_start.
    lora_end: usize,
    lora_scale: f32,
    control: bool,

    const Export = struct {
        layers: ?[]const usize = null,
        adapter_sha256: ?[]const u8 = null,
    };

    const Json = struct {
        core: [2]usize,
        coda: []const usize,
        passes: usize,
        hidden: usize,
        hc_mult: usize,
        entry_rank: usize,
        lora_rank: usize,
        lora_scale: f32,
        control: bool = false,
        coda_lora_layers: usize = schedule.layers - schedule.core_end,
        delta_rms_match: bool = false,
        entry_sha256: ?[]const u8 = null,
        adapters: struct { core: Export = .{}, coda: Export = .{} } = .{},
    };

    const Parsed = struct {
        manifest: Manifest,
        sha256: [3]?[32]u8, // entry, core, coda
    };

    fn parse(a: std.mem.Allocator, bytes: []const u8) !Parsed {
        const parsed = try std.json.parseFromSlice(Json, a, bytes, .{ .ignore_unknown_fields = true });
        defer parsed.deinit();
        const m = parsed.value;
        if (!std.mem.eql(usize, &m.core, &core_range) or
            m.passes != trained_passes or m.hidden != hidden or m.hc_mult != hc_mult or
            m.entry_rank != entry_rank or m.lora_rank != lora_rank or
            !std.math.isFinite(m.lora_scale) or m.lora_scale <= 0)
            return error.BadLoopManifest;
        if (m.coda.len == 0 or m.coda.len > schedule.layers - schedule.core_end) return error.BadLoopManifest;
        for (m.coda, schedule.core_end..) |layer, want| if (layer != want) return error.BadLoopManifest;
        if (m.coda_lora_layers != m.coda.len) return error.BadLoopCodaLoraLayers;
        // delta_rms_match requires different LoRA numerics; the kernels do not implement it.
        if (m.delta_rms_match) return error.LoopDeltaRmsMatchNotImplemented;
        if (m.adapters.core.layers) |core| {
            if (core.len != schedule.core_layers) return error.BadLoopManifest;
            for (core, schedule.core_start..) |layer, want| if (layer != want) return error.BadLoopManifest;
        }
        if (m.adapters.coda.layers) |coda| if (!std.mem.eql(usize, coda, m.coda)) return error.BadLoopManifest;
        // Compact exports omit hashes; the exact file inventories are still mandatory.
        return .{
            .manifest = .{ .lora_end = schedule.core_end + m.coda.len, .lora_scale = m.lora_scale, .control = m.control },
            .sha256 = .{ try parseSha(m.entry_sha256), try parseSha(m.adapters.core.adapter_sha256), try parseSha(m.adapters.coda.adapter_sha256) },
        };
    }

    fn parseSha(text: ?[]const u8) !?[32]u8 {
        const hex = text orelse return null;
        var digest: [32]u8 = undefined;
        if (hex.len != digest.len * 2) return error.BadLoopSha256;
        _ = std.fmt.hexToBytes(&digest, hex) catch return error.BadLoopSha256;
        return digest;
    }
};

const Partition = enum { replicated, rows, columns };
const Target = struct {
    path: []const u8,
    input: usize,
    output: usize,
    a_partition: Partition = .replicated,
    b_partition: Partition = .replicated,
};

// Trainer layout is A[in, rank], B[rank, out]; the 1152 shared-expert channels per rank need no padding.
const targets = [_]Target{
    .{ .path = "attn.linears.wq_a", .input = hidden, .output = q_lora },
    .{ .path = "attn.linears.wq_b", .input = q_lora, .output = q_heads * head_dim, .b_partition = .columns },
    .{ .path = "attn.linears.wkv", .input = hidden, .output = head_dim },
    .{ .path = "attn.linears.wo_b", .input = o_groups * o_lora, .output = hidden, .a_partition = .rows },
    .{ .path = "ffn.shared_experts.w1", .input = hidden, .output = shared_inter, .b_partition = .columns },
    .{ .path = "ffn.shared_experts.w3", .input = hidden, .output = shared_inter, .b_partition = .columns },
    .{ .path = "ffn.shared_experts.w2", .input = shared_inter, .output = hidden, .a_partition = .rows },
};

const entry_parts = [_]struct { name: []const u8, shape: [2]usize }{
    .{ .name = "a", .shape = .{ 2 * hidden, entry_rank } },
    .{ .name = "b", .shape = .{ entry_rank, hidden } },
    .{ .name = "gm", .shape = .{ hc_mult, hidden } },
    .{ .name = "gs", .shape = .{ hc_mult, hidden } },
};

const Part = enum {
    entry,
    core,
    coda,

    fn path(part: Part) []const u8 {
        return switch (part) {
            .entry => "entry.safetensors",
            .core => "core/adapter.safetensors",
            .coda => "coda/adapter.safetensors",
        };
    }
};

const Spec = struct {
    name: []const u8,
    shape: [2]usize,
    partition: Partition = .replicated,
    group: ?usize = null,
};

fn specs(a: std.mem.Allocator, part: Part, manifest: Manifest) ![]const Spec {
    var out: std.ArrayList(Spec) = .empty;
    if (part == .entry) {
        for (1..trained_passes) |pass| for (entry_parts) |field| {
            try out.append(a, .{
                .name = try std.fmt.allocPrint(a, "entry.p{d}.{s}", .{ pass, field.name }),
                .shape = field.shape,
            });
        };
    } else {
        const span = if (part == .core) core_range else [2]usize{ schedule.core_end, manifest.lora_end };
        for (span[0]..span[1]) |layer| {
            for (targets) |t| try addPair(a, &out, layer, t, null);
            for (0..o_groups) |group| {
                const path = try std.fmt.allocPrint(a, "attn.linears.wo_a.g{d}", .{group});
                try addPair(a, &out, layer, .{
                    .path = path,
                    .input = q_heads * head_dim / o_groups,
                    .output = o_lora,
                }, group);
            }
        }
    }
    return out.items;
}

fn addPair(a: std.mem.Allocator, out: *std.ArrayList(Spec), layer: usize, t: Target, group: ?usize) !void {
    const sides = [_][]const u8{ "a", "b" };
    const shapes = [_][2]usize{ .{ t.input, lora_rank }, .{ lora_rank, t.output } };
    const partitions = [_]Partition{ t.a_partition, t.b_partition };
    for (sides, shapes, partitions) |side, shape, partition| {
        try out.append(a, .{
            .name = try std.fmt.allocPrint(a, "blocks.{d}.{s}.lora_{s}", .{ layer, t.path, side }),
            .shape = shape,
            .partition = partition,
            .group = group,
        });
    }
}

/// A rectangular little-endian F32 slice. Values outside the source are right/bottom zero padding.
const Slice = struct {
    shape: [2]usize,
    row_start: usize = 0,
    col_start: usize = 0,

    fn tp(shape: [2]usize, axis: Partition, rank: usize, per_rank: usize) !Slice {
        if (rank >= tp_size) return error.BadLoopRank;
        if (axis == .replicated) return .{ .shape = shape };
        const dim: usize = if (axis == .rows) 0 else 1;
        const padded = try std.math.mul(usize, tp_size, per_rank);
        if (per_rank == 0 or shape[dim] > padded) return error.BadLoopPartition;
        return switch (axis) {
            .rows => .{ .shape = .{ per_rank, shape[1] }, .row_start = rank * per_rank },
            .columns => .{ .shape = .{ shape[0], per_rank }, .col_start = rank * per_rank },
            .replicated => unreachable,
        };
    }

    fn copy(s: Slice, src: []const u8, shape: [2]usize, dest: []f32) void {
        const rows = @min(s.shape[0], shape[0] -| s.row_start);
        const cols = @min(s.shape[1], shape[1] -| s.col_start);
        if (rows != s.shape[0] or cols != s.shape[1]) @memset(dest, 0);
        if (cols == 0) return;
        for (0..rows) |row| {
            const start = (s.row_start + row) * shape[1] + s.col_start;
            for (dest[row * s.shape[1] ..][0..cols], start..) |*value, at| {
                value.* = @bitCast(std.mem.readInt(u32, src[at * 4 ..][0..4], .little));
            }
        }
    }
};

const Sha256 = std.crypto.hash.sha2.Sha256;
const max_header_bytes = 1 << 20;
const max_manifest_bytes = 16 << 10;

const Indexed = struct {
    spec: Spec,
    offset: usize,
    size: usize,

    fn lessThan(_: void, a: Indexed, b: Indexed) bool {
        return a.offset < b.offset;
    }
};

const Index = struct {
    file: std.Io.File,
    prefix: [8]u8,
    header: []const u8,
    tensors: []const Indexed,

    fn open(a: std.mem.Allocator, io: std.Io, dir: std.Io.Dir, part: Part, manifest: Manifest) !Index {
        const file = try dir.openFile(io, part.path(), .{});
        errdefer file.close(io);
        const len = std.math.cast(usize, try file.length(io)) orelse return error.BadSafetensors;
        var prefix: [8]u8 = undefined;
        if (len < prefix.len or try file.readPositionalAll(io, &prefix, 0) != prefix.len)
            return error.BadSafetensors;
        const header_len = std.mem.readInt(u64, &prefix, .little);
        if (header_len == 0 or header_len > max_header_bytes or header_len > len - prefix.len)
            return error.BadSafetensors;
        const header = try a.alloc(u8, @intCast(header_len));
        if (try file.readPositionalAll(io, header, prefix.len) != header.len) return error.BadSafetensors;
        const data_start = prefix.len + header.len;
        const names = try st.parseHeader(a, header, len - data_start);
        const expected = try specs(a, part, manifest);
        const tensors = try a.alloc(Indexed, expected.len);
        for (expected, tensors) |s, *dest| {
            const e = names.get(s.name) orelse return error.MissingLoopTensor;
            if (e.dtype != .f32) return error.BadLoopDType;
            if (e.rank != s.shape.len or !std.mem.eql(usize, &s.shape, e.shape[0..e.rank]))
                return error.BadLoopShape;
            dest.* = .{ .spec = s, .offset = data_start + e.begin, .size = e.end - e.begin };
        }
        if (names.count() != expected.len) return error.UnexpectedLoopTensor;
        std.mem.sort(Indexed, tensors, {}, Indexed.lessThan);
        var next = data_start;
        for (tensors) |t| {
            if (t.offset != next) return error.BadSafetensors;
            next += t.size;
        }
        if (next != len) return error.BadSafetensors;
        return .{ .file = file, .prefix = prefix, .header = header, .tensors = tensors };
    }
};

pub const Tensor = struct {
    shape: [2]usize,
    values: []const f32,
};

pub const DecodeTarget = enum { wq_a, wq_b, wkv, wo_b, w1, w3, w2 };
pub const EntryPart = enum { a, b, gm, gs };
pub const LoraSide = enum { a, b };

pub const Bundle = struct {
    arena: std.heap.ArenaAllocator,
    manifest: Manifest,
    /// Full trainer names are retained; non-local wo_a groups are absent.
    tensors: std.StringHashMapUnmanaged(Tensor),
    sha256: [64]u8,
    depth: u32,
    omega: f32,
    ref: CdRef,

    control: bool,

    /// An inactive directory is optional, but a present manifest can opt into control.
    pub fn open(gpa: std.mem.Allocator, io: std.Io, settings: Runtime, rank: usize) !?Bundle {
        try settings.check();
        if (settings.dir.len == 0) return null;
        const required = settings.active() and !settings.zero;
        if (required and rank >= tp_size) return error.BadLoopRank;
        var arena = std.heap.ArenaAllocator.init(gpa);
        var retained = false;
        defer if (!retained) arena.deinit();
        const a = arena.allocator();
        const dir = std.Io.Dir.cwd().openDir(io, settings.dir, .{}) catch |err| {
            if (!required and (err == error.FileNotFound or err == error.NotDir)) return null;
            return err;
        };
        defer dir.close(io);
        const json = dir.readFileAlloc(io, "loop.json", a, .limited(max_manifest_bytes)) catch |err| {
            if (!required and err == error.FileNotFound) return null;
            return err;
        };
        const parsed = try Manifest.parse(a, json);
        const manifest = parsed.manifest;
        var cfg = settings;
        cfg.control = cfg.control or manifest.control;
        try cfg.checkDecode();
        if (!cfg.active() or cfg.zero) return null;
        if (rank >= tp_size) return error.BadLoopRank;
        const parts = [_]Part{ .entry, .core, .coda };
        var indexes: [parts.len]Index = undefined;
        var opened: usize = 0;
        defer for (indexes[0..opened]) |index| index.file.close(io);
        var largest: usize = 0;
        for (parts, &indexes) |part, *index| {
            index.* = try Index.open(a, io, dir, part, manifest);
            opened += 1;
            for (index.tensors) |t| largest = @max(largest, t.size);
        }

        // Verify all headers before reading data. Both ranks hash the same complete bytes, not just their TP slices.
        const scratch = try gpa.alloc(u8, largest);
        defer gpa.free(scratch);
        var hash = Sha256.init(.{});
        hash.update("dsv41-loop-tp2-v1\x00");
        var json_len: [8]u8 = undefined;
        std.mem.writeInt(u64, &json_len, json.len, .little);
        hash.update(&json_len);
        // Bind the exact ordered coda layer list as part of the raw manifest bytes.
        hash.update(json);
        var tensors: std.StringHashMapUnmanaged(Tensor) = .empty;
        for (parts, indexes, parsed.sha256) |part, index, expected_sha| {
            var file_hash = Sha256.init(.{});
            if (expected_sha != null) {
                file_hash.update(&index.prefix);
                file_hash.update(index.header);
            }
            hash.update(&index.prefix);
            hash.update(index.header);
            for (index.tensors) |t| {
                const bytes = scratch[0..t.size];
                if (try index.file.readPositionalAll(io, bytes, t.offset) != bytes.len) return error.BadSafetensors;
                hash.update(bytes);
                if (expected_sha != null) file_hash.update(bytes);
                if (cfg.control and part == .entry) continue;
                // Hash even the other rank's groups, but retain only this rank's assigned groups.
                if (t.spec.group) |group| if (group / (o_groups / tp_size) != rank) continue;
                const shape = t.spec.shape;
                const axis = t.spec.partition;
                const per_rank = if (axis == .rows) shape[0] / tp_size else shape[1] / tp_size;
                const slice = try Slice.tp(shape, axis, rank, per_rank);
                const values = try a.alloc(f32, slice.shape[0] * slice.shape[1]);
                slice.copy(bytes, shape, values);
                try tensors.put(a, t.spec.name, .{ .shape = slice.shape, .values = values });
            }
            if (expected_sha) |expected| {
                var actual: [32]u8 = undefined;
                file_hash.final(&actual);
                if (!std.mem.eql(u8, &expected, &actual)) return switch (part) {
                    .entry => error.LoopEntrySha256Mismatch,
                    .core => error.LoopCoreSha256Mismatch,
                    .coda => error.LoopCodaSha256Mismatch,
                };
            }
        }
        var digest: [32]u8 = undefined;
        hash.final(&digest);
        retained = true;
        return .{
            .arena = arena,
            .manifest = manifest,
            .tensors = tensors,
            .sha256 = std.fmt.bytesToHex(digest, .lower),
            .depth = cfg.depth,
            .omega = cfg.omega,
            .ref = cfg.ref,
            .control = cfg.control,
        };
    }

    pub fn entry(bundle: *const Bundle, pass: usize, part: EntryPart) !Tensor {
        var buf: [64]u8 = undefined;
        const key = try std.fmt.bufPrint(&buf, "entry.p{d}.{s}", .{ pass, @tagName(part) });
        return bundle.tensors.get(key) orelse error.MissingLoopTensor;
    }

    pub fn decodeLora(bundle: *const Bundle, layer: usize, target: DecodeTarget, side: LoraSide) !Tensor {
        var buf: [64]u8 = undefined;
        const prefix = switch (target) {
            .w1, .w3, .w2 => "ffn.shared_experts",
            else => "attn.linears",
        };
        const key = try std.fmt.bufPrint(&buf, "blocks.{d}.{s}.{s}.lora_{s}", .{ layer, prefix, @tagName(target), @tagName(side) });
        return bundle.tensors.get(key) orelse error.MissingLoopTensor;
    }

    /// Groups are keyed by global id, not by their slot in the rank's packed buffer.
    pub fn decodeWoA(bundle: *const Bundle, layer: usize, group: usize, side: LoraSide) !Tensor {
        var buf: [64]u8 = undefined;
        const key = try std.fmt.bufPrint(&buf, "blocks.{d}.attn.linears.wo_a.g{d}.lora_{s}", .{ layer, group, @tagName(side) });
        return bundle.tensors.get(key) orelse error.MissingLoopTensor;
    }

    pub fn close(bundle: *Bundle) void {
        bundle.arena.deinit();
        bundle.* = undefined;
    }
};

/// Rank-independent plan suffix (empty for stock); omega is encoded as canonical f32 bits in hex.
pub fn handshake(bundle: ?*const Bundle, buf: []u8) ![]const u8 {
    const b = bundle orelse return "";
    const omega_bits: u32 = if (b.omega == 0) 0 else @bitCast(b.omega);
    return std.fmt.bufPrint(buf, " loop={s},{d},{x:0>8},{s}{s}", .{ b.sha256[0..16], b.depth, omega_bits, @tagName(b.ref), if (b.control) ",control=1" else "" });
}

pub fn requirePeer(local: []const u8, peer: []const u8) !void {
    if (!std.mem.eql(u8, local, peer)) return error.LoopHandshakeMismatch;
}

const fixture = @import("loop_fixture.zig");
comptime {
    if (@import("builtin").is_test) {
        _ = @import("loop_ref.zig");
        _ = @import("loop_schedule.zig");
        _ = @import("draft_prefill.zig");
        _ = @import("exl3_fold.zig");
    }
}

test "loop: serve settings are opt-in and depth one has no file or handshake dependency" {
    const expect = std.testing;
    const cfg = try Runtime.parse(.{});
    try expect.expectEqual(@as(u32, 1), cfg.depth);
    try expect.expectEqual(@as(f32, 0), cfg.omega);
    try expect.expectEqual(CdRef.prev, cfg.ref);
    const stock = try Runtime.parse(.{ .LOOP_DIR = "no-such-loop-fixture", .LOOP_DEPTH = "1", .LOOP_CD_OMEGA = "0.3" });
    try expect.expect(try Bundle.open(expect.allocator, expect.io, stock, 0) == null);
    var buf: [80]u8 = undefined;
    try expect.expectEqualStrings("", try handshake(null, &buf));
    try expect.expectError(error.BadLoopDepth, Runtime.parse(.{ .LOOP_DEPTH = "0" }));
    try expect.expectError(error.BadLoopDepth, Runtime.parse(.{ .LOOP_DEPTH = "two" }));
    try expect.expectError(error.BadLoopOmega, Runtime.parse(.{ .LOOP_CD_OMEGA = "nan" }));
    try expect.expectError(error.BadLoopCdRef, Runtime.parse(.{ .LOOP_CD_REF = "last" }));
    try expect.expectError(error.MissingLoopDirectory, Runtime.parse(.{ .LOOP_DEPTH = "2" }));
}

fn expectTensorBytes(values: []const f32, bytes: []const u8) !void {
    if (@import("builtin").cpu.arch.endian() == .little) {
        try std.testing.expectEqualSlices(u8, bytes, std.mem.sliceAsBytes(values));
    } else {
        try std.testing.expectEqual(bytes.len, values.len * 4);
        for (values, 0..) |v, i| {
            const bits = std.mem.readInt(u32, bytes[i * 4 ..][0..4], .little);
            try std.testing.expectEqual(bits, @as(u32, @bitCast(v)));
        }
    }
}

fn checkReassembly(name: []const u8, full: st.Tensor, zero: ?Tensor, one: ?Tensor) !void {
    const expect = std.testing;
    const group_prefix = ".attn.linears.wo_a.g";
    if (std.mem.indexOf(u8, name, group_prefix)) |pos| {
        const group = name[pos + group_prefix.len] - '0';
        const local = (if (group < 4) zero else one) orelse return error.TestUnexpectedResult;
        try expect.expect((if (group < 4) one else zero) == null);
        try expect.expectEqual([2]usize{ full.shape[0], full.shape[1] }, local.shape);
        return expectTensorBytes(local.values, full.bytes);
    }
    const t0 = zero orelse return error.TestUnexpectedResult;
    const t1 = one orelse return error.TestUnexpectedResult;
    const rows = full.shape[0];
    const cols = full.shape[1];
    if (std.mem.endsWith(u8, name, ".wo_b.lora_a") or std.mem.endsWith(u8, name, ".w2.lora_a")) {
        try expect.expectEqual([2]usize{ rows / 2, cols }, t0.shape);
        try expect.expectEqual(t0.shape, t1.shape);
        const mid = full.bytes.len / 2;
        try expectTensorBytes(t0.values, full.bytes[0..mid]);
        try expectTensorBytes(t1.values, full.bytes[mid..]);
    } else if (std.mem.endsWith(u8, name, ".wq_b.lora_b") or std.mem.endsWith(u8, name, ".w1.lora_b") or
        std.mem.endsWith(u8, name, ".w3.lora_b"))
    {
        try expect.expectEqual([2]usize{ rows, cols / 2 }, t0.shape);
        try expect.expectEqual(t0.shape, t1.shape);
        const local = cols / 2;
        for (0..rows) |r| {
            const row = full.bytes[r * cols * 4 ..][0 .. cols * 4];
            try expectTensorBytes(t0.values[r * local ..][0..local], row[0 .. local * 4]);
            try expectTensorBytes(t1.values[r * local ..][0..local], row[local * 4 ..]);
        }
    } else {
        try expect.expectEqual([2]usize{ rows, cols }, t0.shape);
        try expect.expectEqual(t0.shape, t1.shape);
        try expectTensorBytes(t0.values, full.bytes);
        try expectTensorBytes(t1.values, full.bytes);
    }
}

fn checkSharedDeltas(core: *const st.File, ranks: *const [2]Bundle) !void {
    const t = std.testing;
    const ref = @import("loop_ref.zig");
    const width = shared_inter / tp_size;
    const layer = core_range[0];
    // Use the real fixture shapes and the decode lookup, not a separate TP slicer.
    inline for ([_]DecodeTarget{ .w1, .w3, .w2 }) |target| {
        const down = target == .w2;
        const input = if (down) shared_inter else hidden;
        const output = if (down) hidden else shared_inter;
        const key = std.fmt.comptimePrint("blocks.{d}.ffn.shared_experts.{s}.lora_", .{ layer, @tagName(target) });
        const a = try t.allocator.alloc(f32, input * lora_rank);
        defer t.allocator.free(a);
        const b = try t.allocator.alloc(f32, output * lora_rank);
        defer t.allocator.free(b);
        (try Slice.tp(.{ input, lora_rank }, .replicated, 0, lora_rank)).copy(core.get(key ++ "a").?.bytes, .{ input, lora_rank }, a);
        (try Slice.tp(.{ lora_rank, output }, .replicated, 0, output)).copy(core.get(key ++ "b").?.bytes, .{ lora_rank, output }, b);
        // Nonzero inputs on both ranks, including across the 1152 boundary.
        var x: [input]f32 = @splat(0);
        x[7] = 0.5;
        x[width - 1] = -0.25;
        x[width] = 0.125;
        x[input - 1] = -0.375;
        var mid: [lora_rank]f32 = undefined;
        var full: [output]f32 = undefined;
        var joined: [output]f32 = undefined;
        const scale = ranks[0].manifest.lora_scale;
        ref.loraDelta(&full, &x, a, b, scale, &mid);
        if (down) {
            var parts: [tp_size][output]f32 = undefined;
            for (ranks, &parts, 0..) |*rank, *part, i| {
                const aa = try rank.decodeLora(layer, target, .a);
                const bb = try rank.decodeLora(layer, target, .b);
                try t.expectEqual([2]usize{ width, lora_rank }, aa.shape);
                try t.expectEqual([2]usize{ lora_rank, output }, bb.shape);
                ref.loraDelta(part, x[i * width ..][0..width], aa.values, bb.values, scale, &mid);
            }
            for (full, parts[0], parts[1]) |want, p0, p1| try t.expectApproxEqAbs(want, p0 + p1, 0.00002);
        } else {
            for (ranks, 0..) |*rank, i| {
                const aa = try rank.decodeLora(layer, target, .a);
                const bb = try rank.decodeLora(layer, target, .b);
                try t.expectEqual([2]usize{ input, lora_rank }, aa.shape);
                try t.expectEqual([2]usize{ lora_rank, width }, bb.shape);
                ref.loraDelta(joined[i * width ..][0..width], &x, aa.values, bb.values, scale, &mid);
            }
            try t.expectEqualSlices(f32, &full, &joined);
        }
    }
}

fn checkFixture(dir: std.Io.Dir, root: []const u8, ranks: *const [2]Bundle) !void {
    const a = std.testing.allocator;
    const io = std.testing.io;
    const files = [_]fixture.File{ .entry, .core, .coda };
    for (files, [_]usize{ 8, 360, 120 }) |file, count| {
        var path_buf: [192]u8 = undefined;
        const path = try std.fmt.bufPrint(&path_buf, "{s}/{s}", .{ root, file.path() });
        var original = try st.File.open(a, io, path);
        defer original.close(io);
        try std.testing.expectEqual(count, original.names.count());
        for (original.names.keys()) |name| {
            try checkReassembly(name, original.get(name).?, ranks[0].tensors.get(name), ranks[1].tensors.get(name));
        }
        if (file == .core) try checkSharedDeltas(&original, ranks);
    }
    const file = try dir.openFile(io, fixture.File.coda.path(), .{ .mode = .read_write });
    defer file.close(io);
    var path_buf: [192]u8 = undefined;
    const path = try std.fmt.bufPrint(&path_buf, "{s}/{s}", .{ root, fixture.File.coda.path() });
    var original = try st.File.open(a, io, path);
    defer original.close(io);
    const name = "blocks.39.attn.linears.wo_a.g7.lora_b";
    try std.testing.expect(ranks[0].tensors.get(name) == null);
    const offset = original.data + original.names.get(name).?.begin;
    const old = original.get(name).?.bytes[0];
    try file.writePositionalAll(io, &.{old ^ 1}, offset);
}

test "loop: TP2 reassembles the R5-A inventory and both ranks bind the same full-file digest" {
    const expect = std.testing;
    var tmp = expect.tmpDir(.{});
    defer tmp.cleanup();
    try fixture.setup(tmp.dir, false);
    var root_buf: [96]u8 = undefined;
    const root = try std.fmt.bufPrint(&root_buf, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    const cfg = try Runtime.parse(.{ .LOOP_DIR = root, .LOOP_DEPTH = "2", .LOOP_CD_OMEGA = "0.3" });
    var ranks: [2]Bundle = undefined;
    var opened: usize = 0;
    defer for (ranks[0..opened]) |*rank| rank.close();
    for (&ranks, 0..) |*rank, i| {
        rank.* = (try Bundle.open(expect.allocator, expect.io, cfg, i)).?;
        opened += 1;
        try expect.expectEqual(@as(usize, 360), rank.tensors.count());
        try expect.expectEqual(@as(f32, 2), rank.manifest.lora_scale);
    }
    var buf0: [80]u8 = undefined;
    var buf1: [80]u8 = undefined;
    const hello = try handshake(&ranks[0], &buf0);
    try requirePeer(hello, try handshake(&ranks[1], &buf1));
    try expect.expectEqualStrings("4187f6040f1790474866991996b53bfb09fa54e8db969e27e6eb4eddc4c4eec2", &ranks[0].sha256);
    try expect.expectEqual(ranks[0].sha256, ranks[1].sha256);
    try expect.expectEqualStrings(" loop=4187f6040f179047,2,3e99999a,prev", hello);
    try cfg.checkDecode();
    try expect.expectError(error.LoopAdapterRequiresHandshake, cfg.zeroHandshake(&buf1));
    try expect.expectError(error.LoopHandshakeMismatch, requirePeer(hello, ""));
    var peer = ranks[1]; // Borrow its arena/tensors; only the handshake settings change.
    peer.depth += 1;
    try expect.expectError(error.LoopHandshakeMismatch, requirePeer(hello, try handshake(&peer, &buf1)));
    peer.depth = cfg.depth;
    peer.omega = 0.25;
    try expect.expectError(error.LoopHandshakeMismatch, requirePeer(hello, try handshake(&peer, &buf1)));
    peer.omega = cfg.omega;
    peer.ref = .first;
    try expect.expectError(error.LoopHandshakeMismatch, requirePeer(hello, try handshake(&peer, &buf1)));
    try checkFixture(tmp.dir, root, &ranks);
    // Only a rank-1 group changed on disk. Rank 0 must still refuse the earlier handshake.
    var changed = (try Bundle.open(expect.allocator, expect.io, cfg, 0)).?;
    defer changed.close();
    try expect.expectError(error.LoopHandshakeMismatch, requirePeer(hello, try handshake(&changed, &buf1)));
}

test "loop: compact control loads both TP2 slices and binds the effective mode to the handshake" {
    const t = std.testing;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const root_path = try std.fmt.allocPrint(t.allocator, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    defer t.allocator.free(root_path);
    try fixture.setup(tmp.dir, false);
    const settings = try Runtime.parse(.{ .LOOP_DIR = root_path });
    // Giving stock a regular bundle's directory does not activate its LoRA.
    try t.expect(try Bundle.open(t.allocator, t.io, settings, 0) == null);
    try tmp.dir.writeFile(t.io, .{ .sub_path = "loop.json", .data = fixture.control_manifest });
    var r0 = (try Bundle.open(t.allocator, t.io, settings, 0)).?;
    defer r0.close();
    const explicit = try Runtime.parse(.{ .LOOP_DIR = root_path, .LOOP_CONTROL = " 1 " });
    var r1 = (try Bundle.open(t.allocator, t.io, explicit, 1)).?;
    defer r1.close();
    for ([_]*const Bundle{ &r0, &r1 }) |rank| {
        try t.expect(rank.control and rank.manifest.control);
        try t.expectEqual(@as(usize, 40), rank.manifest.lora_end);
        try t.expectEqual(@as(usize, 352), rank.tensors.count());
        try t.expectError(error.MissingLoopTensor, rank.entry(1, .a));
    }
    for ([_]fixture.File{ .core, .coda }) |part| {
        var path_buf: [192]u8 = undefined;
        const path = try std.fmt.bufPrint(&path_buf, "{s}/{s}", .{ root_path, part.path() });
        var source = try st.File.open(t.allocator, t.io, path);
        defer source.close(t.io);
        for (source.names.keys()) |name| try checkReassembly(name, source.get(name).?, r0.tensors.get(name), r1.tensors.get(name));
    }
    var buf0: [80]u8 = undefined;
    var buf1: [80]u8 = undefined;
    const hello = try handshake(&r0, &buf0);
    try requirePeer(hello, try handshake(&r1, &buf1));
    r1.control = false; // Isolate the flag: identical manifest, weights, depth and omega.
    try t.expectError(error.LoopHandshakeMismatch, requirePeer(hello, try handshake(&r1, &buf1)));
    try t.expectError(error.LoopHandshakeMismatch, requirePeer(hello, try settings.zeroHandshake(&buf1)));
}

test "loop: control rejects conflicting runtime settings and invalid compact inventory" {
    const t = std.testing;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var buf: [96]u8 = undefined;
    const path = try std.fmt.bufPrint(&buf, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    try fixture.setup(tmp.dir, true);
    try tmp.dir.writeFile(t.io, .{ .sub_path = "loop.json", .data = fixture.control_manifest });
    const cases = [_]struct { keys: Runtime.Keys, cfg: Runtime, err: anyerror }{
        .{ .keys = .{ .LOOP_DEPTH = "2" }, .cfg = .{ .depth = 2 }, .err = error.LoopControlNeedsDepthOne },
        .{ .keys = .{ .LOOP_CD_OMEGA = "0.3" }, .cfg = .{ .omega = 0.3 }, .err = error.LoopControlNeedsZeroOmega },
        .{ .keys = .{ .LOOP_ZERO = "1" }, .cfg = .{ .zero = true }, .err = error.LoopControlConflictsWithLoopZero },
    };
    for (cases) |case| {
        var keys = case.keys;
        keys.LOOP_DIR = path;
        keys.LOOP_CONTROL = "1";
        try t.expectError(case.err, Runtime.parse(keys));
        var cfg = case.cfg;
        cfg.dir = path;
        try t.expectError(case.err, Bundle.open(t.allocator, t.io, cfg, 0));
    }
    try t.expectError(error.BadLoopControl, Runtime.parse(.{ .LOOP_DIR = path, .LOOP_CONTROL = "yes" }));
    try t.expectError(error.MissingLoopDirectory, Runtime.parse(.{ .LOOP_CONTROL = "1" }));
    const cfg: Runtime = .{ .dir = path };
    try fixture.write(tmp.dir, .coda, .missing, true, 40);
    try t.expectError(error.MissingLoopTensor, Bundle.open(t.allocator, t.io, cfg, 0));
    try fixture.write(tmp.dir, .coda, .shape, true, 40);
    try t.expectError(error.BadLoopShape, Bundle.open(t.allocator, t.io, cfg, 0));
    const bad = try std.mem.replaceOwned(u8, t.allocator, fixture.control_manifest, "[36,37,38,39]", "[36,37,38,40]");
    defer t.allocator.free(bad);
    try tmp.dir.writeFile(t.io, .{ .sub_path = "loop.json", .data = bad });
    try t.expectError(error.BadLoopManifest, Bundle.open(t.allocator, t.io, cfg, 0));
}

test "loop: explicit control compares declared SHA-256 and zero B leaves oracle output unchanged" {
    const t = std.testing;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var buf: [96]u8 = undefined;
    const path = try std.fmt.bufPrint(&buf, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    try fixture.setup(tmp.dir, true); // Sparse, zero-filled fixture tensors, including every B.
    const cfg = try Runtime.parse(.{ .LOOP_DIR = path, .LOOP_CONTROL = "1" });
    // Hash the complete synthetic entry file independently of the loader's tensor walk.
    const bytes = try tmp.dir.readFileAlloc(t.io, fixture.File.entry.path(), t.allocator, .limited(16 << 20));
    defer t.allocator.free(bytes);
    var digest: [32]u8 = undefined;
    Sha256.hash(bytes, &digest, .{});
    var json_buf: [512]u8 = undefined;
    const json = try std.fmt.bufPrint(&json_buf, "{s},\"entry_sha256\":\"{s}\"}}", .{
        fixture.manifest[0 .. fixture.manifest.len - 1], &std.fmt.bytesToHex(digest, .lower),
    });
    try tmp.dir.writeFile(t.io, .{ .sub_path = "loop.json", .data = json });
    var bundle = (try Bundle.open(t.allocator, t.io, cfg, 0)).?;
    defer bundle.close();
    try t.expect(bundle.control and !bundle.manifest.control);
    const pass: schedule.Pass = .singlePass(bundle.manifest.lora_end);
    const x: [hidden]f32 = @splat(1);
    const stock: [head_dim]f32 = @splat(1.25);
    var mid: [lora_rank]f32 = undefined;
    for ([_]usize{ 24, 39 }) |layer| {
        const index = pass.loraIndex(layer).?;
        const a = try bundle.decodeLora(24 + index, .wkv, .a);
        const b = try bundle.decodeLora(24 + index, .wkv, .b);
        var got: [head_dim]f32 = undefined;
        @import("loop_ref.zig").loraDelta(&got, &x, a.values, b.values, bundle.manifest.lora_scale, &mid);
        for (&got, stock) |*y, base| y.* += base;
        try t.expectEqualSlices(u8, std.mem.asBytes(&stock), std.mem.asBytes(&got));
    }
    const entry = try tmp.dir.openFile(t.io, fixture.File.entry.path(), .{ .mode = .read_write });
    defer entry.close(t.io);
    try entry.writePositionalAll(t.io, &.{1}, bytes.len - 1);
    try t.expectError(error.LoopEntrySha256Mismatch, Bundle.open(t.allocator, t.io, cfg, 0));
}

test "loop: missing, wrong-shape, wrong-dtype and overlapping tensors are refused even on the other rank" {
    const expect = std.testing;
    var tmp = expect.tmpDir(.{});
    defer tmp.cleanup();
    try fixture.setup(tmp.dir, true);
    var root_buf: [96]u8 = undefined;
    const root = try std.fmt.bufPrint(&root_buf, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    const cfg = try Runtime.parse(.{ .LOOP_DIR = root, .LOOP_DEPTH = "2" });
    const faults = [_]fixture.Fault{ .missing, .shape, .dtype, .overlap };
    const errors = [_]anyerror{ error.MissingLoopTensor, error.BadLoopShape, error.BadLoopDType, error.BadSafetensors };
    for (faults, errors) |fault, err| {
        try fixture.write(tmp.dir, .coda, fault, true, 40);
        try expect.expectError(err, Bundle.open(expect.allocator, expect.io, cfg, 0));
    }
    try expect.expectError(error.BadLoopRank, Bundle.open(expect.allocator, expect.io, cfg, 2));
    try tmp.dir.deleteFile(expect.io, fixture.File.coda.path());
    try expect.expectError(error.FileNotFound, Bundle.open(expect.allocator, expect.io, cfg, 0));
    const bad_manifest =
        \\{"core":[24,35],"coda":[36,37,38,39],"passes":3,"hidden":5120,"hc_mult":4,
        \\ "entry_rank":128,"lora_rank":16,"lora_scale":2.0,"control":false}
    ;
    try tmp.dir.writeFile(expect.io, .{ .sub_path = "loop.json", .data = bad_manifest });
    try expect.expectError(error.BadLoopManifest, Bundle.open(expect.allocator, expect.io, cfg, 0));
}

test "loop: v4.1 coda prefix requires only the declared tensors" {
    const t = std.testing;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    try fixture.setup(tmp.dir, true);
    try tmp.dir.writeFile(t.io, .{ .sub_path = "loop.json", .data = fixture.v41_manifest });
    var root_buf: [96]u8 = undefined;
    const root = try std.fmt.bufPrint(&root_buf, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    const cfg: Runtime = .{ .dir = root, .depth = 2 };
    // The R5-A file is still present. Admission must reach inventory validation.
    try t.expectError(error.UnexpectedLoopTensor, Bundle.open(t.allocator, t.io, cfg, 0));
    try fixture.write(tmp.dir, .coda, .none, true, 37);
    try t.expectError(error.MissingLoopTensor, Bundle.open(t.allocator, t.io, cfg, 0));
}

test "loop: invalid coda prefixes, inconsistent counts and delta RMS match are refused" {
    const t = std.testing;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var root_buf: [96]u8 = undefined;
    const root = try std.fmt.bufPrint(&root_buf, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    const cfg: Runtime = .{ .dir = root, .depth = 2 };
    const cases = [_]struct { coda: []const u8, extra: []const u8 = "", want: anyerror }{
        .{ .coda = "36,37", .extra = ",\"coda_lora_layers\":3", .want = error.BadLoopCodaLoraLayers },
        .{ .coda = "36,37", .want = error.BadLoopCodaLoraLayers },
        .{ .coda = "36,38", .extra = ",\"coda_lora_layers\":2", .want = error.BadLoopManifest },
        .{ .coda = "35,36", .extra = ",\"coda_lora_layers\":2", .want = error.BadLoopManifest },
        .{ .coda = "36,37,38,39,40", .extra = ",\"coda_lora_layers\":5", .want = error.BadLoopManifest },
        .{ .coda = "", .extra = ",\"coda_lora_layers\":0", .want = error.BadLoopManifest },
        .{ .coda = "36,37", .extra = ",\"coda_lora_layers\":2,\"delta_rms_match\":true", .want = error.LoopDeltaRmsMatchNotImplemented },
    };
    for (cases) |case| {
        var buf: [512]u8 = undefined;
        const json = try std.fmt.bufPrint(&buf,
            \\{{"core":[24,36],"coda":[{s}],"passes":3,"hidden":5120,"hc_mult":4,
            \\ "entry_rank":128,"lora_rank":16,"lora_scale":2.0{s}}}
        , .{ case.coda, case.extra });
        try tmp.dir.writeFile(t.io, .{ .sub_path = "loop.json", .data = json });
        try t.expectError(case.want, Bundle.open(t.allocator, t.io, cfg, 0));
    }
}

test "loop: v4.1 reassembles 60 coda tensors across TP2 and rejects the R5-A peer" {
    const t = std.testing;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    try fixture.setup(tmp.dir, true);
    try tmp.dir.writeFile(t.io, .{ .sub_path = "loop.json", .data = fixture.v41_manifest });
    try fixture.write(tmp.dir, .coda, .none, false, 38);
    var root_buf: [96]u8 = undefined;
    const root = try std.fmt.bufPrint(&root_buf, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    const cfg: Runtime = .{ .dir = root, .depth = 2, .omega = 0.3 };
    var r0 = (try Bundle.open(t.allocator, t.io, cfg, 0)).?;
    defer r0.close();
    var r1 = (try Bundle.open(t.allocator, t.io, cfg, 1)).?;
    defer r1.close();
    for ([_]*const Bundle{ &r0, &r1 }) |rank| {
        try t.expectEqual(@as(usize, 38), rank.manifest.lora_end);
        try t.expectEqual(@as(usize, 316), rank.tensors.count());
        for (38..40) |li| try t.expectError(error.MissingLoopTensor, rank.decodeLora(li, .wkv, .a));
    }
    var path_buf: [192]u8 = undefined;
    const path = try std.fmt.bufPrint(&path_buf, "{s}/{s}", .{ root, fixture.File.coda.path() });
    var original = try st.File.open(t.allocator, t.io, path);
    defer original.close(t.io);
    try t.expectEqual(@as(usize, 60), original.names.count());
    for (original.names.keys()) |name| {
        try checkReassembly(name, original.get(name).?, r0.tensors.get(name), r1.tensors.get(name));
    }

    var buf0: [80]u8 = undefined;
    var buf1: [80]u8 = undefined;
    const hello = try handshake(&r0, &buf0);
    try t.expectEqual(r0.sha256, r1.sha256);
    try requirePeer(hello, try handshake(&r1, &buf1));
    const want = try std.fmt.bufPrint(&buf1, " loop={s},2,3e99999a,prev", .{r0.sha256[0..16]});
    try t.expectEqualStrings(want, hello);
    // Same runtime settings, but the identity of the four-layer fixture above.
    try t.expectError(error.LoopHandshakeMismatch, requirePeer(hello, " loop=4187f6040f179047,2,3e99999a,prev"));
}

test "loop: pad before slicing on rows and columns" {
    const src = [_]f32{ 1, 2, 3, 4, 5, 6 };
    var bytes: [src.len * 4]u8 = undefined;
    for (src, 0..) |v, i| std.mem.writeInt(u32, bytes[4 * i ..][0..4], @bitCast(v), .little);
    var out: [4]f32 = undefined;
    const col = try Slice.tp(.{ 2, 3 }, .columns, 1, 2);
    col.copy(&bytes, .{ 2, 3 }, &out);
    try std.testing.expectEqualSlices(f32, &.{ 3, 0, 6, 0 }, &out);
    const row = try Slice.tp(.{ 3, 2 }, .rows, 1, 2);
    row.copy(&bytes, .{ 3, 2 }, &out);
    try std.testing.expectEqualSlices(f32, &.{ 5, 6, 0, 0 }, &out);
    const empty = try Slice.tp(.{ 3, 2 }, .rows, 1, 3);
    var absent: [6]f32 = undefined;
    empty.copy(&bytes, .{ 3, 2 }, &absent);
    try std.testing.expectEqualSlices(f32, &.{ 0, 0, 0, 0, 0, 0 }, &absent);
    try std.testing.expectError(error.BadLoopPartition, Slice.tp(.{ 2, 3 }, .columns, 1, 1));
}

test "loop: zero mode never reads files and has a distinct peer identity" {
    const t = std.testing;
    const zero = try Runtime.parse(.{ .LOOP_ZERO = " 1 ", .LOOP_DEPTH = "2", .LOOP_DIR = "no-such-loop-fixture", .LOOP_CD_OMEGA = "0.3" });
    try zero.checkDecode();
    try t.expectEqual(@as(f32, 0), zero.omega);
    try t.expect(try Bundle.open(t.allocator, t.io, zero, 0) == null);
    var buf: [80]u8 = undefined;
    const hello = try zero.zeroHandshake(&buf);
    try t.expectEqualStrings(" loop=zero,2,00000000,prev", hello);
    var peer_buf: [80]u8 = undefined;
    const stock = try Runtime.parse(.{ .LOOP_ZERO = "1" });
    try t.expectEqualStrings("", try stock.zeroHandshake(&peer_buf));
    try t.expectError(error.LoopHandshakeMismatch, requirePeer(hello, try stock.zeroHandshake(&peer_buf)));
    const deeper = try Runtime.parse(.{ .LOOP_ZERO = "1", .LOOP_DEPTH = "3" });
    try t.expectError(error.LoopHandshakeMismatch, requirePeer(hello, try deeper.zeroHandshake(&peer_buf)));
    try t.expectError(error.MissingLoopDirectory, (Runtime{ .depth = 2 }).checkDecode());
    try t.expectError(error.BadLoopDepth, (Runtime{ .depth = 4, .dir = "unused" }).checkDecode());
    try t.expectError(error.BadLoopDepth, Runtime.parse(.{ .LOOP_ZERO = "1", .LOOP_DEPTH = "4" }));
    try t.expectError(error.BadLoopZero, Runtime.parse(.{ .LOOP_ZERO = "yes" }));
}

test "loop: summing rank-local wo_b deltas matches the unsliced delta" {
    const ref = @import("loop_ref.zig");
    const a = [8]f32{ 1, -2, 3, 1, 2, 5, -4, 2 }; // A[4, 2], input rows split across TP2
    const b = [6]f32{ 1, 2, -4, -3, 1, 2 }; // B[2, 3], replicated
    const x = [4]f32{ 2, -3, 1, 5 };
    const scale = 0.5;
    var bytes: [a.len * 4]u8 = undefined;
    for (a, 0..) |v, i| std.mem.writeInt(u32, bytes[i * 4 ..][0..4], @bitCast(v), .little);
    var mid: [2]f32 = undefined;
    var full: [3]f32 = undefined;
    var parts: [2][3]f32 = undefined;
    ref.loraDelta(&full, &x, &a, &b, scale, &mid);
    for (&parts, 0..) |*delta, rank| {
        var local: [4]f32 = undefined;
        const slice = try Slice.tp(.{ 4, 2 }, .rows, rank, 2);
        slice.copy(&bytes, .{ 4, 2 }, &local);
        ref.loraDelta(delta, x[rank * 2 ..][0..2], &local, &b, scale, &mid);
    }
    // Dyadic nonzero inputs avoid regrouping error in this partition test.
    for (full, parts[0], parts[1]) |want, rank0, rank1| try std.testing.expectEqual(want, rank0 + rank1);
}

test "loop: concatenating rank-local wq_b head deltas matches the unsliced delta" {
    const ref = @import("loop_ref.zig");
    const config = @import("config.zig");
    const Split = @import("plan.zig").Split;
    // Keep the model's head count but use two scalars per head for the oracle.
    const hd = 2;
    const cols = q_heads * hd;
    const rank_dim = 2;
    var why: config.Why = .{};
    var c = try config.parse(std.testing.allocator, config.test_config, &why);
    c.head_dim = hd;
    const a = [6]f32{ 1, -2, 3, 1, 2, 5 };
    const x = [3]f32{ 2, -3, 1 };
    const scale = 0.5;
    var b: [rank_dim * cols]f32 = undefined;
    var bytes: [b.len * 4]u8 = undefined;
    for (&b, 0..) |*v, i| {
        v.* = @floatFromInt(@as(i32, @intCast(i)) - 7);
        std.mem.writeInt(u32, bytes[i * 4 ..][0..4], @bitCast(v.*), .little);
    }
    var a_bytes: [a.len * 4]u8 = undefined;
    for (a, 0..) |v, i| std.mem.writeInt(u32, a_bytes[i * 4 ..][0..4], @bitCast(v), .little);
    var mid: [rank_dim]f32 = undefined;
    var full: [cols]f32 = undefined;
    var joined: [cols]f32 = undefined;
    ref.loraDelta(&full, &x, &a, &b, scale, &mid);
    for (0..tp_size) |rank| {
        const split: Split = .{ .rank = @intCast(rank), .world = tp_size };
        const begin, const end = split.wqB(c);
        const width = cols / tp_size;
        try std.testing.expectEqual([2]usize{ rank * width, (rank + 1) * width }, .{ begin, end });
        const a_slice = try Slice.tp(.{ x.len, rank_dim }, .replicated, rank, rank_dim);
        const b_slice = try Slice.tp(.{ rank_dim, cols }, .columns, rank, width);
        var local_a: [a.len]f32 = undefined;
        var local_b: [rank_dim * width]f32 = undefined;
        a_slice.copy(&a_bytes, .{ x.len, rank_dim }, &local_a);
        b_slice.copy(&bytes, .{ rank_dim, cols }, &local_b);
        ref.loraDelta(joined[begin..end], &x, &local_a, &local_b, scale, &mid);
    }
    try std.testing.expectEqualSlices(f32, &full, &joined);
}

test "loop: TP2 wo_a preserves contiguous head-group order and grouped deltas" {
    const ref = @import("loop_ref.zig");
    const config = @import("config.zig");
    const Split = @import("plan.zig").Split;
    const t = std.testing;
    var why: config.Why = .{};
    const c = try config.parse(t.allocator, config.test_config, &why);
    const per_rank = o_groups / tp_size;
    const tokens = 2;
    const k = 8; // one synthetic scalar per head in the group
    const n = 3;
    const rank_dim = 2;
    const scale = 0.25;
    const layer = 36;
    var x: [tokens * o_groups * k]f32 = undefined;
    var a: [o_groups * k * rank_dim]f32 = undefined;
    var b: [o_groups * rank_dim * n]f32 = undefined;
    for (&x, 0..) |*v, i| v.* = @floatFromInt(1 + i);
    for (&a, 0..) |*v, i| v.* = @floatFromInt(@as(i32, @intCast(i % 23)) - 11);
    for (&b, 0..) |*v, i| v.* = @floatFromInt(1 + i);
    var mid: [rank_dim]f32 = undefined;
    var full: [tokens * o_groups * n]f32 = undefined;
    var sum: [tokens * o_groups * n]f32 = @splat(0);
    ref.groupedWoALoraDelta(&full, &x, &a, &b, o_groups, scale, &mid);
    for (0..tp_size) |rank| {
        const split: Split = .{ .rank = @intCast(rank), .world = tp_size };
        const first, const count = split.woAGroups(c);
        try t.expectEqual([2]usize{ rank * per_rank, per_rank }, .{ first, count });
        try t.expectEqual([2]usize{ first * k, count * k }, split.headSpan(c));

        // Assemble a small rank-local Bundle with plugin's global keys. Use the
        // same accessor as GPU upload to pack each group's A and B.
        var bundle: Bundle = undefined;
        bundle.arena = std.heap.ArenaAllocator.init(t.allocator);
        bundle.tensors = .empty;
        defer bundle.close();
        const alloc = bundle.arena.allocator();
        for (first..first + count) |g| {
            try bundle.tensors.put(alloc, try std.fmt.allocPrint(alloc, "blocks.36.attn.linears.wo_a.g{d}.lora_a", .{g}), .{ .shape = .{ k, rank_dim }, .values = a[g * k * rank_dim ..][0 .. k * rank_dim] });
            try bundle.tensors.put(alloc, try std.fmt.allocPrint(alloc, "blocks.36.attn.linears.wo_a.g{d}.lora_b", .{g}), .{ .shape = .{ rank_dim, n }, .values = b[g * rank_dim * n ..][0 .. rank_dim * n] });
        }
        try t.expectError(error.MissingLoopTensor, bundle.decodeWoA(layer, (first + count) % o_groups, .a));
        var local_a: [per_rank * k * rank_dim]f32 = undefined;
        var local_b: [per_rank * rank_dim * n]f32 = undefined;
        for (0..count) |g| {
            @memcpy(local_a[g * k * rank_dim ..][0 .. k * rank_dim], (try bundle.decodeWoA(layer, first + g, .a)).values);
            @memcpy(local_b[g * rank_dim * n ..][0 .. rank_dim * n], (try bundle.decodeWoA(layer, first + g, .b)).values);
        }
        var local_x: [tokens * per_rank * k]f32 = undefined;
        var local_delta: [tokens * per_rank * n]f32 = undefined;
        for (0..tokens) |r| @memcpy(local_x[r * per_rank * k ..][0 .. per_rank * k], x[(r * o_groups + first) * k ..][0 .. per_rank * k]);
        ref.groupedWoALoraDelta(&local_delta, &local_x, &local_a, &local_b, count, scale, &mid);
        // Grouped outputs are disjoint; summing zero-extended partials preserves the global order.
        for (0..tokens) |r| {
            const out = sum[(r * o_groups + first) * n ..][0 .. per_rank * n];
            const delta = local_delta[r * per_rank * n ..][0 .. per_rank * n];
            for (out, delta) |*v, d| v.* += d;
        }
    }
    try t.expectEqualSlices(f32, &full, &sum);
}
