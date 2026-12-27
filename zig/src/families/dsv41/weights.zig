//! One rank's weights on the GPU in the served engine's layouts (weights.py, exl3/linear.py, exl3/experts.py): EXL3
//! linears in strips, each layer's experts in one trellis buffer with pointer, width and scale tables, the rest as the
//! loader keeps it. Every device tensor is listed by the Python engine's name for digests against its weights.
const std = @import("std");
const gpu = @import("gpu");
const Config = @import("config.zig").Config;
const plan = @import("plan.zig");
const rank_cache = @import("rank_cache.zig");
const checkpoint = @import("checkpoint.zig");
const edit_mod = @import("edit.zig");
const prefetch = @import("prefetch.zig");
const dio = @import("core").direct_io;
const load_ring = @import("load_ring.zig");

/// The largest stretch of the rank cache read whole for one layer's experts.
const max_span = 4 << 30;
/// The size of one direct read within such a stretch.
const span_piece = 64 << 20;

/// An EXL3 linear in the strips layout: words int32 [N/128, K/16, 8, 8 * bits], fp16 suh [K] and svh [N].
/// plan_n: the N its decode plan is made for, when not n: a 2D node's column part of a TP2 slice keeps that slice's
/// plan (linear.py pinned plans), so its columns sum in the slice's K order.
/// dense: a projection the checkpoint stores as a bf16 weight [N, K] (a fine-tuned pack's wo_b and shared
/// w2; checkpoint.zig part "dense"): its rows on the device, words / suh / svh / k2 zero; dense.zig runs it.
pub const Linear = struct { words: u64, suh: u64, svh: u64, k: u32, n: u32, k2: u32, plan_n: u32 = 0, dense: u64 = 0 };

/// A block's shared expert run alone (its w2 dense, or EXL3 with an edit of its output: not in the grouped experts'
/// table): gate and up EXL3 by output columns as the table's entries are split, down by input rows.
pub const SharedFfn = struct { w1: Linear, w3: Linear, w2: Linear, edit: ?Edit = null };

/// edit.zig's edit of one projection's output rows, on the device: r and g fp32 [D] (dense.zig's edit).
pub const Edit = struct { r: u64, g: u64, alpha: f32, rank: u32 };

/// A layer's routed experts and its shared expert (the last entry), as exl3_experts.prepare lays them out. On a 2D node
/// (exl3/experts2d.py prepare) gate / up hold its intermediate blocks (width of the half's down_k) and down its
/// output columns (down_n of dims) over the half's whole intermediate.
pub const Experts = struct {
    trellis: u64, // gate trellises of every expert, then up, then down (pack_trellises)
    gate_ptr: u64, // int64 [E]
    up_ptr: u64,
    down_ptr: u64,
    gate_k2: u64, // int32 [E]: half-bits a value
    up_k2: u64,
    down_k2: u64,
    suh_g: u64, // fp16 [E, D]
    suh_u: u64,
    svh_g: u64, // fp16 [E, I]
    svh_u: u64,
    suh_d: u64, // fp16 [E, I]: down's input signs on the gate / up blocks here
    svh_d: u64, // fp16 [E, down_n]
    count: u32,
    dims: u32,
    width: u32,
    k2_gu: [2]u32,
    k2_d: [2]u32,
    /// The K2 values the experts' gate / up (bit K2 of [0]) and down ([1]) hold, when every expert's gate and up share
    /// one (the AMD kit's prompt experts launch gu and down once a K2: exl3_experts.pfPlan); else null.
    k2_masks: ?[2]u32 = null,
    /// How many experts hold each K2 (gate/up in [0], down in [1]) when k2_masks is set; pfPlan's tight per-K2 job grids.
    k2_counts: ?[2][17]u16 = null,
    down_k: u32, // down's K: the rank's whole intermediate (width but on a 2D node)
    down_n: u32, // down's output columns here (dims but on a 2D node)
    shared_gate: [2]u64 = .{ 0, 0 }, // the shared expert's gate trellis: its first byte and length (the paced L2 prefetch)
    shared_up: [2]u64 = .{ 0, 0 }, // its up and down trellises the same way (the served "moe" fork reads all three)
    shared_down: [2]u64 = .{ 0, 0 },
};

pub const Layer = struct {
    idx: u32,
    ratio: u8,
    hc_attn: [3]u64 = .{ 0, 0, 0 }, // fn [24, hc * d] f32, scale [3], base [24]
    hc_ffn: [3]u64 = .{ 0, 0, 0 },
    attn_norm: u64 = 0,
    ffn_norm: u64 = 0,
    wq_a: Linear = undefined,
    q_norm: u64 = 0,
    wq_b: Linear = undefined, // this rank's heads' columns
    wkv: Linear = undefined,
    kv_norm: u64 = 0,
    sink: u64 = 0, // this rank's heads, f32
    wo_a: [4]Linear = undefined, // this rank's groups
    groups: u32 = 4, // wo_a's entries loaded: the rank's groups, its pair's half of them on a 2D node
    wo_b: Linear = undefined, // this rank's groups' input rows (a 2D node: its pair's output columns of them)
    wo_b_edit: ?Edit = null, // an edit of wo_b's output (edit.zig): on this rank's partial sum, before the gather
    comp_wkv: ?Linear = null,
    comp_wgate: ?Linear = null,
    comp_norm: u64 = 0,
    idx_wq_b: ?Linear = null,
    idx_proj: u64 = 0, // [idx_heads, d] f32
    idx_proj_h: u64 = 0, // the same in fp16 (Model.__init__)
    idx_wk: ?Linear = null,
    idx_k_norm: u64 = 0,
    gate_w: u64 = 0, // [E, d] f16
    gate_b: u64 = 0, // [E] f32
    gate_b_vl: u64 = 0, // [E] f32: the routing bias of image-span tokens (the checkpoint's extra gate_bias_vl)
    experts: Experts = undefined, // the routed experts and, unless `shared` is set, the shared one last
    shared: ?SharedFfn = null, // the shared expert alone (w2 dense or edited): experts.count is the routed experts'
    // fuse_shared on an edited block: the table holds the shared expert too (experts.count is the routed experts' + 1,
    // as in a block that is not edited) and a decode round runs it there, its edit after; `shared` stays for the
    // prompt chunks
    shared_fused: bool = false,
    // Loop-only EXL3 strips for a shared expert that remains in the stock expert table.
    loop_shared: ?SharedFfn = null,
    // TF_DS_DRAFT_EXPERTS=r9700 (a drafter block): its expert tables are not on this rank (`experts` holds their shape
    // alone, every pointer 0, `shared` null): the R9700 helper runs the block's MoE (draft.zig moeRemote)
    no_experts: bool = false,
    engram_wkv: ?Linear = null, // this rank's hash columns' input rows
    engram_qk: u64 = 0, // q_weight * k_weight [hc, d] f32

    pub fn sharedForLoop(lay: Layer) ?SharedFfn {
        return lay.shared orelse lay.loop_shared;
    }
};

/// TF_DS_SHARED_FUSE=1 (every rank alike; model.zig sets it before the weights load): an edited block's shared expert
/// is loaded into the routed experts' table as well (Layer.shared_fused).
pub var fuse_shared: bool = false;
/// Target layers that need separate shared-expert strips when Loop LoRA is active.
/// Set before weights.load; does not change the stock experts table or drafter.
pub var loop_shared_layers: u64 = 0;

/// TF_DS_EMBED_LINK=1 (every rank alike; model.zig sets it before the weights load): only rank 0 loads the token
/// embedding table (embed.weight, [V, d] bf16); the other rank's `embed` stays 0 and each launch's rows reach it over
/// the collective (prompt.Engine.embed).
pub var embed_link: bool = false;

/// TF_DS_DRAFT_EXPERTS=r9700 (every rank alike; model.zig sets it before the weights load, after checking that the
/// drafter, TF_DS_R9700=shared, HIP and two ranks are there): no rank loads the drafter blocks' expert tables
/// (mtp.N.ffn.experts.* and mtp.N.ffn.shared_experts.*; Layer.no_experts); the rest of the drafter loads as before.
pub var draft_experts_r9700: bool = false;

pub const DSpark = struct { blocks: []Layer, main_proj: Linear, main_norm: u64, norm: u64, markov_embed: u64, markov_head: u64, conf: u64 };

/// A device tensor by the Python engine's dotted name.
pub const Named = struct { name: []u8, ptr: u64, len: usize };

pub const Weights = struct {
    gpa: std.mem.Allocator,
    embed: u64 = 0, // [V, d] bf16
    norm: u64 = 0,
    head: Linear = undefined, // this rank's vocabulary columns
    vocab_lo: usize = 0,
    vocab_hi: usize = 0,
    layers: []Layer = &.{},
    dspark: ?DSpark = null,
    buffers: std.ArrayList(gpu.DeviceBuffer) = .empty,
    named: std.ArrayList(Named) = .empty,
    bytes: u64 = 0,
    left_out: u64 = 0, // draft_experts_r9700: the bytes of the rank cache's entries this load left out

    pub fn deinit(w: *Weights) void {
        for (w.buffers.items) |*b| b.free();
        for (w.named.items) |n| w.gpa.free(n.name);
        w.buffers.deinit(w.gpa);
        w.named.deinit(w.gpa);
        if (w.dspark) |d| w.gpa.free(d.blocks);
        w.gpa.free(w.layers);
        w.* = undefined;
    }
};

/// Where entries come from: the lane's rank cache file, or the checkpoint read by the split.
pub const Source = union(enum) {
    cache: struct { file: std.Io.File, index: *const rank_cache.Index, io: std.Io },
    shards: *const checkpoint.Shards,

    pub fn size(s: Source, key: []const u8) !usize {
        return switch (s) {
            .cache => |c| (c.index.get(key) orelse return error.MissingEntry).bytes,
            .shards => |sh| (try checkpoint.describe(sh, key)).bytes,
        };
    }

    pub fn read(s: Source, key: []const u8, out: []u8) !void {
        switch (s) {
            .cache => |c| {
                const e = c.index.get(key) orelse return error.MissingEntry;
                if (e.bytes != out.len) return error.BadSize;
                if (try c.file.readPositionalAll(c.io, out, e.offset) != out.len) return error.ShortRead;
            },
            .shards => |sh| try checkpoint.read(sh, key, out),
        }
    }
};

/// Trellis int16 [kt, nt, w16] as int32 words [nt / 8, kt, 8, w16 / 2] (linear.py strips): each 128-column block's
/// tiles in k order. `tile` is one tile's bytes (w16 * 2).
pub fn strips(src: []const u8, out: []u8, kt: usize, nt: usize, tile: usize) void {
    for (0..nt / 8) |j| for (0..kt) |i| {
        const from = (i * nt + j * 8) * tile;
        const to = (j * kt + i) * 8 * tile;
        @memcpy(out[to..][0 .. 8 * tile], src[from..][0 .. 8 * tile]);
    };
}

/// Fills `buf` from `f` at the aligned offset `base`, in direct reads of at most `piece` (aligned) bytes.
fn readWhole(f: dio.File, buf: dio.Buffer, base: u64, piece: usize) !void {
    var done: usize = 0;
    while (done < buf.len) {
        const n = @min(buf.len - done, piece);
        _ = try f.read(@alignCast(buf[done..][0..n]), base + done, n);
        done += n;
    }
}

/// One of the experts' six stacked scale rows (prepare's stacks): where it goes, its row in the entry and the bytes.
const StackRow = struct { dst: *u64, proj: usize, part: []const u8, len: usize, src_len: usize, off: usize, name: []const u8 };

/// One entry the expert load reads, by its cache byte range; `off`/`len`: the bytes copied (whole trellis for `tr`).
const Item = struct {
    off: u64,
    len: usize,
    j: u8,
    e: u32,
    part: Part,
    const Part = enum { tr, suh, svh };
};

fn stackIndex(j: u8, part: Item.Part) usize {
    return switch (part) {
        .suh => switch (j) {
            0 => 0,
            1 => 1,
            2 => 4,
            else => unreachable,
        },
        .svh => switch (j) {
            0 => 2,
            1 => 3,
            2 => 5,
            else => unreachable,
        },
        .tr => unreachable,
    };
}

/// A ring piece's read: the cache's direct descriptor.
fn cacheRead(ctx: *anyopaque, dst: dio.Buffer, offset: u64, len: usize) anyerror!void {
    const f: *dio.File = @ptrCast(@alignCast(ctx));
    _ = try f.read(dst, offset, len);
}

fn nowNs() u64 {
    var ts: std.c.timespec = undefined;
    _ = std.c.clock_gettime(.MONOTONIC, &ts);
    return @as(u64, @intCast(ts.sec)) * std.time.ns_per_s + @as(u64, @intCast(ts.nsec));
}

fn getenv(name: [:0]const u8) ?[]const u8 {
    return if (std.c.getenv(name)) |v| std.mem.span(v) else null;
}

/// TF_DS_LOAD_RING: unset, empty or 1 = the pinned ring (HIP builds); 0 = the sequential span read and upload.
fn loadRingFrom(v: ?[]const u8) error{BadSetting}!bool {
    const s = v orelse return true;
    if (s.len == 0 or std.mem.eql(u8, s, "1")) return true;
    if (std.mem.eql(u8, s, "0")) return false;
    return error.BadSetting;
}

const head_row_scale_env = "TF_DS_HEAD_ROW_SCALE";
const HeadRowScale = struct { token: usize, factor: f64 };
const HeadRowScaleSpec = struct { text: []const u8, vocab: usize, rank: usize };

fn parseHeadRowScale(pair: []const u8, vocab: usize) ?HeadRowScale {
    const sep = std.mem.indexOfScalar(u8, pair, ':') orelse return null;
    const id = std.mem.trim(u8, pair[0..sep], &std.ascii.whitespace);
    for (id) |ch| if (!std.ascii.isDigit(ch)) return null;
    const token = std.fmt.parseInt(usize, id, 10) catch return null;
    if (token >= vocab) return null;
    const text = std.mem.trim(u8, pair[sep + 1 ..], &std.ascii.whitespace);
    const factor = std.fmt.parseFloat(f64, text) catch return null;
    if (!(factor > 0 and factor <= 4)) return null; // also rejects NaN and infinities
    return .{ .token = token, .factor = factor };
}

/// Patch the staged, little-endian F16 output scales, never the cache file or checkpoint.
/// The first valid pair for a token wins so repeated IDs cannot compound at load.
fn scaleHeadRows(gpa: std.mem.Allocator, svh: []u8, spec: []const u8, vocab: usize, rank: usize, cols: [2]usize) !void {
    var seen: std.DynamicBitSetUnmanaged = .{};
    defer seen.deinit(gpa);
    var pairs = std.mem.splitScalar(u8, spec, ',');
    while (pairs.next()) |pair| {
        const scale = parseHeadRowScale(pair, vocab) orelse {
            std.log.warn("dsv41: " ++ head_row_scale_env ++ ": ignoring invalid pair '{s}'", .{pair});
            continue;
        };
        if (scale.token < cols[0] or scale.token >= cols[1]) continue;
        const col = scale.token - cols[0];
        if (seen.bit_length == 0) {
            if (svh.len != (cols[1] - cols[0]) * @sizeOf(f16)) return error.UnexpectedTensor;
            seen = try std.DynamicBitSetUnmanaged.initEmpty(gpa, cols[1] - cols[0]);
        }
        if (seen.isSet(col)) {
            std.log.warn("dsv41: " ++ head_row_scale_env ++ ": ignoring duplicate token {d}", .{scale.token});
            continue;
        }
        seen.set(col);
        const entry = svh[col * @sizeOf(f16) ..][0..@sizeOf(f16)];
        const before: f16 = @bitCast(std.mem.readInt(u16, entry, .little));
        const after: f16 = @floatCast(@as(f64, before) * scale.factor);
        std.mem.writeInt(u16, entry, @bitCast(after), .little);
        std.log.info("dsv41: " ++ head_row_scale_env ++ " token={d} factor={d} rank={d} local_col={d} svh={d}->{d}", .{ scale.token, scale.factor, rank, col, before, after });
    }
}

const Loader = struct {
    gpa: std.mem.Allocator,
    d: *const gpu.Driver,
    src: Source,
    w: *Weights,
    edits: ?*const edit_mod.File = null, // the blocks' edits (load's `edits`)
    dual: bool = false,
    host: std.ArrayList(u8) = .empty,
    aux: std.ArrayList(u8) = .empty,
    // A layer's expert entries read whole: experts() visits them out of file order, which defeats kernel readahead.
    span: []u8 = &.{},
    span_lo: u64 = 0,
    span_buf: ?dio.Buffer = null, // page_allocator's, so its pages go back to the system before the pool is sized
    direct: ?dio.File = null, // the cache reopened for direct reads (no page cache to fill and then reclaim)
    span_bytes: u64 = 0, // bytes read as spans and the time they took, for the load's log line
    span_ns: u64 = 0,
    // TF_DS_LOAD_RING (HIP): a reader thread and a pinned ring for the expert spans; the copies run on `stream`.
    ring_on: bool = false,
    ring: ?load_ring.Ring = null,
    stream: ?gpu.Stream = null,
    expert_bytes: u64 = 0,
    expert_ns: u64 = 0,
    upload_bytes: u64 = 0,
    upload_ns: u64 = 0,
    // The ring path's six stacked scale rows (kept across layers: no per-layer allocation churn) and its entry list.
    ring_stacks: [6]std.ArrayList(u8) = .{ .empty, .empty, .empty, .empty, .empty, .empty },
    items: std.ArrayList(Item) = .empty,
    dest: std.ArrayList(usize) = .empty, // the packed trellis buffer's per-entry offsets
    stack_bytes: u64 = 0,
    stack_ns: u64 = 0,
    // Where the entries came from: a span view (the whole layer read at once) or a read of their own.
    span_hits: u64 = 0,
    span_hit_bytes: u64 = 0,
    entry_reads: u64 = 0,
    entry_bytes: u64 = 0,
    entry_ns: u64 = 0,
    trace: bool = false, // TF_DS_LOAD_TRACE: a line for every layer's experts
    skip_experts: bool = false, // the blocks loaded from here on keep no expert tables (draft_experts_r9700)
    pf: ?*prefetch.Prefetch = null,

    fn deinit(L: *Loader) void {
        if (L.pf) |p| p.stop(); // join before load returns the borrowed cache file to its caller
        if (L.stream) |s| s.synchronize() catch {};
        if (L.ring) |*r| r.deinit();
        if (L.stream) |*s| s.deinit();
        L.host.deinit(L.gpa);
        L.aux.deinit(L.gpa);
        for (&L.ring_stacks) |*b| b.deinit(L.gpa);
        L.items.deinit(L.gpa);
        L.dest.deinit(L.gpa);
        if (L.span_buf) |b| std.heap.page_allocator.free(b);
        if (L.direct) |*f| f.close();
    }

    /// Block `i`'s edit of `which` on the device, null when it has none.
    fn edit(L: *Loader, i: usize, which: edit_mod.Which, d: usize) !?Edit {
        const f = L.edits orelse return null;
        const v = (try f.get(i, which, d)) orelse return null;
        var nb: [96]u8 = undefined;
        const r = try L.upload(try std.fmt.bufPrint(&nb, "layers.{d}.{s}.edit.r", .{ i, @tagName(which) }), v.r);
        const g = try L.upload(try std.fmt.bufPrint(&nb, "layers.{d}.{s}.edit.g", .{ i, @tagName(which) }), v.g);
        return .{ .r = r, .g = g, .alpha = v.alpha, .rank = v.rank };
    }

    fn upload(L: *Loader, name: []const u8, bytes: []const u8) !u64 {
        var b = try gpu.DeviceBuffer.alloc(L.d, bytes.len);
        errdefer b.free();
        const t0 = nowNs();
        try b.upload(0, bytes);
        L.upload_bytes += bytes.len;
        L.upload_ns += nowNs() - t0;
        try L.w.buffers.append(L.gpa, b);
        try L.w.named.append(L.gpa, .{ .name = try L.gpa.dupe(u8, name), .ptr = b.ptr, .len = bytes.len });
        L.w.bytes += bytes.len;
        return b.ptr;
    }

    /// An asynchronous host-to-device copy from a pinned ring piece (TF_DS_LOAD_RING).
    fn pinned(L: *Loader, dst: u64, bytes: []const u8) !void {
        if (bytes.len == 0) return;
        const t0 = nowNs();
        try gpu.uploadPinned(L.d, L.stream.?, dst, bytes);
        L.upload_bytes += bytes.len;
        L.upload_ns += nowNs() - t0;
    }

    /// The cache reopened for direct reads (no page cache to fill and then reclaim).
    fn directCache(L: *Loader) !*dio.File {
        const c = switch (L.src) {
            .cache => |x| x,
            .shards => return error.NotApplicable,
        };
        if (L.direct == null) {
            var path: [64]u8 = undefined;
            L.direct = try dio.File.open(try std.fmt.bufPrintSentinel(&path, "/proc/self/fd/{d}", .{c.file.handle}, 0));
        }
        return &L.direct.?;
    }

    fn ensureRing(L: *Loader) !*load_ring.Ring {
        if (L.ring == null) {
            const s = try gpu.Stream.init(L.d, true);
            errdefer {
                var x = s;
                x.deinit();
            }
            const r = try load_ring.Ring.init(L.gpa, L.d, s, load_ring.default_slots, load_ring.default_piece);
            L.stream = s;
            L.ring = r;
        }
        return &L.ring.?;
    }

    /// The expert entries in cache file order (w1 / w3 / w2, then suh / svh rows); NotApplicable off that layout.
    fn expertItems(L: *Loader, prefixes: []const [3][]u8, pq: anytype, e_count: usize, stacks: *const [6]StackRow) ![]const Item {
        const c = switch (L.src) {
            .cache => |x| x,
            .shards => return error.NotApplicable,
        };
        L.items.clearRetainingCapacity();
        var kb: [256]u8 = undefined;
        var prev_end: u64 = 0;
        for (0..e_count) |e| {
            for (0..3) |j| {
                const en = c.index.get(try plan.partKey(&kb, prefixes[e][j], pq.cols(j), pq.rows(j), "tr")) orelse return error.NotApplicable;
                if (en.offset < prev_end) return error.NotApplicable;
                try L.items.append(L.gpa, .{ .off = en.offset, .len = en.bytes, .j = @intCast(j), .e = @intCast(e), .part = .tr });
                prev_end = en.offset + en.bytes;
                for ([_]Item.Part{ .suh, .svh }) |part| {
                    const st = &stacks[stackIndex(@intCast(j), part)];
                    const pe = c.index.get(try plan.partKey(&kb, prefixes[e][j], pq.cols(j), pq.rows(j), @tagName(part))) orelse return error.NotApplicable;
                    if (pe.bytes != st.src_len * 2) return error.NotApplicable;
                    const start = pe.offset + st.off * 2;
                    if (start < prev_end) return error.NotApplicable;
                    try L.items.append(L.gpa, .{ .off = start, .len = st.len * 2, .j = @intCast(j), .e = @intCast(e), .part = part });
                    prev_end = start + st.len * 2;
                }
            }
        }
        return L.items.items;
    }

    /// Starts the ring over the items' byte range; a failure here falls back to the span path, never fails the load.
    fn startExpertRing(L: *Loader, items: []const Item) !*load_ring.Ring {
        const dr = try L.directCache();
        const r = try L.ensureRing();
        try r.start(items[0].off, items[items.len - 1].off + items[items.len - 1].len, @ptrCast(dr), cacheRead);
        return r;
    }

    /// The entry's bytes, valid until the next entry() (a view into the span until endSpan).
    fn entry(L: *Loader, key: []const u8) ![]u8 {
        if (L.spanned(key)) |bytes| {
            L.span_hits += 1;
            L.span_hit_bytes += bytes.len;
            return bytes;
        }
        const t0 = nowNs();
        try L.host.resize(L.gpa, try L.src.size(key));
        if (L.pf) |p| {
            const e = L.src.cache.index.get(key).?; // a pool is only started for a cache source
            p.reach(e.offset + e.bytes);
        }
        try L.src.read(key, L.host.items);
        L.entry_ns += nowNs() - t0;
        L.entry_reads += 1;
        L.entry_bytes += L.host.items.len;
        return L.host.items;
    }

    /// The entry's bytes in the span, when it lies inside it.
    fn spanned(L: *const Loader, key: []const u8) ?[]u8 {
        if (L.span.len == 0) return null;
        const c = switch (L.src) {
            .cache => |c| c,
            .shards => return null,
        };
        const e = c.index.get(key) orelse return null;
        if (e.offset < L.span_lo or e.offset + e.bytes > L.span_lo + L.span.len) return null;
        return L.span[@intCast(e.offset - L.span_lo)..][0..@intCast(e.bytes)];
    }

    /// The cache bytes [lo, hi) holding every part experts() reads of a layer; null without a cache or an entry.
    fn expertSpan(L: *const Loader, prefixes: []const [3][]u8, pq: anytype) !?[2]u64 {
        const c = switch (L.src) {
            .cache => |c| c,
            .shards => return null,
        };
        var kb: [256]u8 = undefined;
        var lo: u64 = std.math.maxInt(u64);
        var hi: u64 = 0;
        for (prefixes) |pp| for (0..3) |j| for ([_][]const u8{ "tr", "suh", "svh" }) |part| {
            const e = c.index.get(try plan.partKey(&kb, pp[j], pq.cols(j), pq.rows(j), part)) orelse return null;
            lo = @min(lo, e.offset);
            hi = @max(hi, e.offset + e.bytes);
        };
        return if (hi > lo) .{ lo, hi } else null;
    }

    /// Serves the entries in the cache bytes [lo, hi) from one whole read until endSpan; on failure each is read alone.
    fn beginSpan(L: *Loader, lo: u64, hi: u64) void {
        L.readSpan(lo, hi) catch |err| {
            std.log.warn("rank cache: reading bytes {d}..{d} whole failed ({t}); their entries are read one by one", .{ lo, hi, err });
            L.span = &.{};
        };
    }

    fn readSpan(L: *Loader, lo: u64, hi: u64) !void {
        const c = switch (L.src) {
            .cache => |c| c,
            .shards => return,
        };
        if (hi <= lo or hi - lo > max_span) return;
        if (L.pf) |p| p.reach(hi); // direct span reads also move the read-ahead window
        const direct = try L.directCache();
        const base = std.mem.alignBackward(u64, lo, dio.alignment);
        const need = dio.span(lo, @intCast(hi - lo));
        if (L.span_buf == null or L.span_buf.?.len < need) {
            if (L.span_buf) |b| std.heap.page_allocator.free(b);
            L.span_buf = null;
            L.span_buf = try std.heap.page_allocator.alignedAlloc(u8, .fromByteUnits(dio.alignment), need);
        }
        const t0 = std.Io.Timestamp.now(c.io, .awake);
        try readWhole(direct.*, L.span_buf.?[0..need], base, span_piece);
        L.span_ns += @intCast(t0.durationTo(std.Io.Timestamp.now(c.io, .awake)).nanoseconds);
        L.span_bytes += need;
        L.span = L.span_buf.?[@intCast(lo - base)..][0..@intCast(hi - lo)];
        L.span_lo = lo;
    }

    fn endSpan(L: *Loader) void {
        L.span = &.{};
    }

    /// plain(name, dtype).cuda(): the entry as it is.
    fn plain(L: *Loader, tensor: []const u8, dtype: ?rank_cache.DType) !u64 {
        var kb: [256]u8 = undefined;
        return L.upload(tensor, try L.entry(try plan.plainKey(&kb, tensor, dtype)));
    }

    fn linear(L: *Loader, prefix: []const u8, cols: ?[2]usize, rows: ?[2]usize) !Linear {
        return L.linearWithHeadScale(prefix, cols, rows, null);
    }

    /// linear(prefix, cols, rows): Exl3Linear.from_tensors in strips.
    fn linearWithHeadScale(L: *Loader, prefix: []const u8, cols: ?[2]usize, rows: ?[2]usize, head_scale: ?HeadRowScaleSpec) !Linear {
        var kb: [256]u8 = undefined;
        var nb: [256]u8 = undefined;
        const tr = try L.entry(try plan.partKey(&kb, prefix, cols, rows, "tr"));
        const t = try L.shape(try plan.partKey(&kb, prefix, cols, rows, "tr"));
        const kt = t[0];
        const nt = t[1];
        const w16 = t[2];
        if (w16 % 8 != 0 or nt % 8 != 0) return error.UnexpectedTensor;
        try L.aux.resize(L.gpa, tr.len);
        strips(tr, L.aux.items, kt, nt, w16 * 2);
        const words = try L.upload(try std.fmt.bufPrint(&nb, "{s}.words", .{prefix}), L.aux.items);
        const suh = try L.upload(try std.fmt.bufPrint(&nb, "{s}.suh", .{prefix}), try L.entry(try plan.partKey(&kb, prefix, cols, rows, "suh")));
        const svh_bytes = try L.entry(try plan.partKey(&kb, prefix, cols, rows, "svh"));
        if (head_scale) |scale| try scaleHeadRows(L.gpa, svh_bytes, scale.text, scale.vocab, scale.rank, cols.?);
        const svh = try L.upload(try std.fmt.bufPrint(&nb, "{s}.svh", .{prefix}), svh_bytes);
        return .{ .words = words, .suh = suh, .svh = svh, .k = @intCast(kt * 16), .n = @intCast(nt * 16), .k2 = @intCast(w16 / 8) };
    }

    /// Whether the source holds `key`.
    fn has(L: *const Loader, key: []const u8) bool {
        return switch (L.src) {
            .cache => |c| c.index.get(key) != null,
            .shards => |sh| if (checkpoint.describe(sh, key)) |_| true else |_| false,
        };
    }

    /// A dense projection's slice (plan.zig Builder.dense: `prefix|cols|rows|dense`, bf16 [N, K]) as it is.
    fn dense(L: *Loader, prefix: []const u8, cols: ?[2]usize, rows: ?[2]usize) !Linear {
        var kb: [256]u8 = undefined;
        var nb: [256]u8 = undefined;
        const key = try plan.partKey(&kb, prefix, cols, rows, "dense");
        const nk: [2]usize = switch (L.src) {
            .cache => |c| blk: {
                const e = c.index.get(key) orelse return error.MissingEntry;
                if (e.rank != 2 or e.dtype != .bf16) return error.UnexpectedTensor;
                break :blk .{ e.shape[0], e.shape[1] };
            },
            .shards => |sh| blk: {
                const d = try checkpoint.describe(sh, key);
                if (d.rank != 2 or d.dtype != .bf16) return error.UnexpectedTensor;
                break :blk .{ d.shape[0], d.shape[1] };
            },
        };
        const ptr = try L.upload(try std.fmt.bufPrint(&nb, "{s}.dense", .{prefix}), try L.entry(key));
        return .{ .words = 0, .suh = 0, .svh = 0, .k = @intCast(nk[1]), .n = @intCast(nk[0]), .k2 = 0, .dense = ptr };
    }

    /// A trellis entry's [kt, nt, w16].
    fn shape(L: *Loader, key: []const u8) ![3]usize {
        return switch (L.src) {
            .cache => |c| blk: {
                const e = c.index.get(key) orelse return error.MissingEntry;
                if (e.rank != 3) return error.UnexpectedTensor;
                break :blk .{ e.shape[0], e.shape[1], e.shape[2] };
            },
            .shards => |sh| blk: {
                const s = try checkpoint.describe(sh, key);
                if (s.rank != 3) return error.UnexpectedTensor;
                break :blk .{ s.shape[0], s.shape[1], s.shape[2] };
            },
        };
    }

    /// load_block's experts: exl3_parts of w1 / w3 by output columns and w2 by input rows for every expert and the
    /// shared one, packed as pack_trellises packs them, with prepare's tables. `half`: the rank's intermediate; `gu`:
    /// gate / up's columns of it here (the half, or a 2D node's blocks); `dcols`: down's output columns (null: all).
    /// `shared_alone`: the shared expert is loaded apart (Layer.shared), the table holds the routed experts only.
    fn experts(L: *Loader, p: []const u8, n: usize, half: [2]usize, gu: [2]usize, dcols: ?[2]usize, d: usize, shared_alone: bool) !Experts {
        const e_count = if (shared_alone) n else n + 1;
        const width = gu[1] - gu[0];
        const down_k = half[1] - half[0];
        const down_n = if (dcols) |dc| dc[1] - dc[0] else d;
        var kb: [256]u8 = undefined;
        var nb: [256]u8 = undefined;
        const prefixes = try L.gpa.alloc([3][]u8, e_count);
        defer {
            for (prefixes) |pp| for (pp) |x| L.gpa.free(x);
            L.gpa.free(prefixes);
        }
        for (0..e_count) |e| {
            const ep = if (e < n) try std.fmt.bufPrint(&nb, "{s}.ffn.experts.{d}", .{ p, e }) else try std.fmt.bufPrint(&nb, "{s}.ffn.shared_experts", .{p});
            for ([_][]const u8{ "w1", "w3", "w2" }, 0..) |proj, j| prefixes[e][j] = try std.fmt.allocPrint(L.gpa, "{s}.{s}", .{ ep, proj });
        }
        // exl3_parts' (cols, rows) of projection j: gate / up by output columns, down by input rows (and on a 2D
        // node by its output columns too)
        const Parts = struct {
            gu: [2]usize,
            half: [2]usize,
            dcols: ?[2]usize,
            fn cols(q: @This(), j: usize) ?[2]usize {
                return if (j < 2) q.gu else q.dcols;
            }
            fn rows(q: @This(), j: usize) ?[2]usize {
                return if (j == 2) q.half else null;
            }
        };
        const pq: Parts = .{ .gu = gu, .half = half, .dcols = dcols };
        var x: Experts = undefined;
        // stack(mats, j, n): every expert's scale row in order; suh_d is down's input signs on gate / up's blocks
        // (experts2d.prepare: the half's [gu - half), all of it but on a 2D node)
        const off = gu[0] - half[0];
        const stacks = [_]StackRow{
            .{ .dst = &x.suh_g, .proj = 0, .part = "suh", .len = d, .src_len = d, .off = 0, .name = "suh_g" },
            .{ .dst = &x.suh_u, .proj = 1, .part = "suh", .len = d, .src_len = d, .off = 0, .name = "suh_u" },
            .{ .dst = &x.svh_g, .proj = 0, .part = "svh", .len = width, .src_len = width, .off = 0, .name = "svh_g" },
            .{ .dst = &x.svh_u, .proj = 1, .part = "svh", .len = width, .src_len = width, .off = 0, .name = "svh_u" },
            .{ .dst = &x.suh_d, .proj = 2, .part = "suh", .len = width, .src_len = down_k, .off = off, .name = "suh_d" },
            .{ .dst = &x.svh_d, .proj = 2, .part = "svh", .len = down_n, .src_len = down_n, .off = 0, .name = "svh_d" },
        };
        // The cache holds the parts expert-major: the ring reads them in that order, else the span is read whole first.
        var items: []const Item = &.{};
        var ring: ?*load_ring.Ring = null;
        const cache_src = switch (L.src) {
            .cache => true,
            .shards => false,
        };
        if (comptime gpu.backend == .hip) {
            if (L.ring_on and cache_src) {
                if (L.expertItems(prefixes, pq, e_count, &stacks)) |it| {
                    items = it;
                    ring = L.startExpertRing(items) catch |err| blk: {
                        std.log.warn("rank cache: ring read of {s}'s experts failed ({t}); reading them the old way", .{ p, err });
                        break :blk null;
                    };
                } else |err| switch (err) {
                    error.NotApplicable => {},
                    else => return err,
                }
            }
        }
        if (ring == null) {
            // the old path: one whole read of the layer's expert bytes, before the device buffer is allocated
            if (try L.expertSpan(prefixes, pq)) |extent| L.beginSpan(extent[0], extent[1]);
        }
        // The span, when the old path read one, must stay valid through the row stacks after the tables.
        defer L.endSpan();
        // sizes first: one buffer, gate trellises of every expert, then up, then down
        const sizes = try L.gpa.alloc(usize, 3 * e_count);
        defer L.gpa.free(sizes);
        const k2s = try L.gpa.alloc(i32, 3 * e_count);
        defer L.gpa.free(k2s);
        var total: usize = 0;
        for (0..3) |j| for (0..e_count) |e| {
            const idx = j * e_count + e;
            const key = try plan.partKey(&kb, prefixes[e][j], pq.cols(j), pq.rows(j), "tr");
            sizes[idx] = try L.src.size(key);
            k2s[idx] = @intCast((try L.shape(key))[2] / 8);
            total += sizes[idx];
        };
        var buf = try gpu.DeviceBuffer.alloc(L.d, total);
        errdefer buf.free();
        const ptrs = try L.gpa.alloc(u64, 3 * e_count);
        defer L.gpa.free(ptrs);
        // device offsets in the packed trellis buffer: gate trellises of every expert, then up, then down
        try L.dest.resize(L.gpa, 3 * e_count);
        const dest = L.dest.items;
        {
            var at: usize = 0;
            for (0..3) |j| for (0..e_count) |e| {
                const idx = j * e_count + e;
                dest[idx] = at;
                at += sizes[idx];
            };
        }
        if (ring) |r| {
            // the six stacked rows fill as their entries come in (file order), in buffers kept across layers
            for (stacks, 0..) |s, k| try L.ring_stacks[k].resize(L.gpa, e_count * s.len * 2);
            const t_stack = nowNs();
            for (items) |it| {
                try r.releaseBefore(it.off);
                const v = try r.view(it.off, it.len);
                switch (it.part) {
                    .tr => {
                        const idx = @as(usize, it.j) * e_count + it.e;
                        const dst = buf.ptr + dest[idx];
                        try L.pinned(dst, v.first);
                        if (v.second.len > 0) try L.pinned(dst + v.first.len, v.second);
                        ptrs[idx] = dst;
                    },
                    .suh, .svh => {
                        const k = stackIndex(it.j, it.part);
                        const st = &stacks[k];
                        const dst = L.ring_stacks[k].items[@as(usize, it.e) * st.len * 2 ..][0 .. st.len * 2];
                        if (v.len() != dst.len) return error.UnexpectedTensor;
                        @memcpy(dst[0..v.first.len], v.first);
                        if (v.second.len > 0) @memcpy(dst[v.first.len..][0..v.second.len], v.second);
                    },
                }
            }
            L.stack_ns += nowNs() - t_stack;
            for (stacks, 0..) |_, k| L.stack_bytes += L.ring_stacks[k].items.len;
            r.finish();
        } else {
            // the span (read above) holds them; visit them in memory
            for (0..3) |j| for (0..e_count) |e| {
                const idx = j * e_count + e;
                const key = try plan.partKey(&kb, prefixes[e][j], pq.cols(j), pq.rows(j), "tr");
                const tr = try L.entry(key);
                try buf.upload(dest[idx], tr);
                ptrs[idx] = buf.ptr + dest[idx];
            };
        }
        try L.w.buffers.append(L.gpa, buf);
        try L.w.named.append(L.gpa, .{ .name = try std.fmt.allocPrint(L.gpa, "{s}.ffn.experts.trellis", .{p}), .ptr = buf.ptr, .len = total });
        L.w.bytes += total;
        L.expert_bytes += total;
        x.trellis = buf.ptr;
        if (shared_alone) {
            x.shared_gate = .{ 0, 0 };
            x.shared_up = .{ 0, 0 };
            x.shared_down = .{ 0, 0 };
        } else {
            x.shared_gate = .{ ptrs[n], sizes[n] }; // j = 0 (gate), e = n (the shared expert)
            x.shared_up = .{ ptrs[e_count + n], sizes[e_count + n] };
            x.shared_down = .{ ptrs[2 * e_count + n], sizes[2 * e_count + n] };
        }
        x.count = @intCast(e_count);
        x.dims = @intCast(d);
        x.width = @intCast(width);
        x.down_k = @intCast(down_k);
        x.down_n = @intCast(down_n);
        const tables = [_]*u64{ &x.gate_ptr, &x.up_ptr, &x.down_ptr };
        const k2t = [_]*u64{ &x.gate_k2, &x.up_k2, &x.down_k2 };
        for (0..3) |j| {
            tables[j].* = try L.upload(try std.fmt.bufPrint(&nb, "{s}.ffn.experts.ptr{d}", .{ p, j }), std.mem.sliceAsBytes(ptrs[j * e_count ..][0..e_count]));
            k2t[j].* = try L.upload(try std.fmt.bufPrint(&nb, "{s}.ffn.experts.k2{d}", .{ p, j }), std.mem.sliceAsBytes(k2s[j * e_count ..][0..e_count]));
        }
        x.k2_gu = .{ std.math.maxInt(u32), 0 };
        x.k2_d = .{ std.math.maxInt(u32), 0 };
        for (k2s[0 .. 2 * e_count]) |v| x.k2_gu = .{ @min(x.k2_gu[0], @as(u32, @intCast(v))), @max(x.k2_gu[1], @as(u32, @intCast(v))) };
        for (k2s[2 * e_count ..]) |v| x.k2_d = .{ @min(x.k2_d[0], @as(u32, @intCast(v))), @max(x.k2_d[1], @as(u32, @intCast(v))) };
        x.k2_masks = .{ 0, 0 };
        x.k2_counts = .{ @splat(0), @splat(0) };
        for (0..e_count) |e| {
            if (k2s[e] != k2s[e_count + e]) {
                x.k2_masks = null;
                x.k2_counts = null;
                break;
            }
            x.k2_masks.?[0] |= @as(u32, 1) << @intCast(k2s[e]);
            x.k2_masks.?[1] |= @as(u32, 1) << @intCast(k2s[2 * e_count + e]);
            x.k2_counts.?[0][@intCast(k2s[e])] += 1;
            x.k2_counts.?[1][@intCast(k2s[2 * e_count + e])] += 1;
        }
        if (ring != null) {
            for (stacks, 0..) |s, k| {
                s.dst.* = try L.upload(try std.fmt.bufPrint(&nb, "{s}.ffn.experts.{s}", .{ p, s.name }), L.ring_stacks[k].items);
            }
        } else {
            // the old path, exactly: one aux buffer per row stack, filled after the trellises
            for (stacks) |s| {
                try L.aux.resize(L.gpa, e_count * s.len * 2);
                const t_stack = nowNs();
                for (0..e_count) |e| {
                    const j = s.proj;
                    const row = try L.entry(try plan.partKey(&kb, prefixes[e][j], pq.cols(j), pq.rows(j), s.part));
                    if (row.len != s.src_len * 2) return error.UnexpectedTensor;
                    @memcpy(L.aux.items[e * s.len * 2 ..][0 .. s.len * 2], row[s.off * 2 ..][0 .. s.len * 2]);
                }
                L.stack_ns += nowNs() - t_stack;
                L.stack_bytes += L.aux.items.len;
                s.dst.* = try L.upload(try std.fmt.bufPrint(&nb, "{s}.ffn.experts.{s}", .{ p, s.name }), L.aux.items);
            }
        }
        return x;
    }

    /// A block whose expert tables stay off this rank (draft_experts_r9700): the table's shape as experts() would give
    /// it (the routed experts and the shared one counted, no device pointer), and, from a rank cache, the bytes of the
    /// entries left out (Weights.left_out; an entry the cache does not hold counts nothing).
    fn expertsLeftOut(L: *Loader, p: []const u8, n: usize, xp: plan.ExpertParts, d: usize) !Experts {
        switch (L.src) {
            .cache => |c| {
                var kb: [256]u8 = undefined;
                var pb: [256]u8 = undefined;
                for (0..n + 1) |e| for ([_][]const u8{ "w1", "w3", "w2" }, 0..) |proj, j| {
                    const prefix = if (e < n) try std.fmt.bufPrint(&pb, "{s}.ffn.experts.{d}.{s}", .{ p, e, proj }) else try std.fmt.bufPrint(&pb, "{s}.ffn.shared_experts.{s}", .{ p, proj });
                    const cols: ?[2]usize = if (j < 2) xp.gu else xp.dcols;
                    const rows: ?[2]usize = if (j == 2) xp.half else null;
                    for ([_][]const u8{ "tr", "suh", "svh" }) |part| {
                        if (c.index.get(try plan.partKey(&kb, prefix, cols, rows, part))) |hit| L.w.left_out += hit.bytes;
                    }
                };
            },
            .shards => {},
        }
        return .{
            .trellis = 0,
            .gate_ptr = 0,
            .up_ptr = 0,
            .down_ptr = 0,
            .gate_k2 = 0,
            .up_k2 = 0,
            .down_k2 = 0,
            .suh_g = 0,
            .suh_u = 0,
            .svh_g = 0,
            .svh_u = 0,
            .suh_d = 0,
            .svh_d = 0,
            .count = @intCast(n + 1),
            .dims = @intCast(d),
            .width = @intCast(xp.gu[1] - xp.gu[0]),
            .k2_gu = .{ 0, 0 },
            .k2_d = .{ 0, 0 },
            .down_k = @intCast(xp.half[1] - xp.half[0]),
            .down_n = @intCast(if (xp.dcols) |dc| dc[1] - dc[0] else d),
        };
    }

    fn block(L: *Loader, c: Config, s: plan.Split, p: []const u8, i: usize, n_experts: usize) !Layer {
        var nb: [256]u8 = undefined;
        const gl = s.groups(c);
        var lay: Layer = .{ .idx = @intCast(i), .ratio = c.ratios[i] };
        for ([_][]const u8{ "fn", "scale", "base" }, 0..) |part, k| {
            lay.hc_attn[k] = try L.plain(try std.fmt.bufPrint(&nb, "{s}.hc_attn_{s}", .{ p, part }), .f32);
            lay.hc_ffn[k] = try L.plain(try std.fmt.bufPrint(&nb, "{s}.hc_ffn_{s}", .{ p, part }), .f32);
        }
        lay.attn_norm = try L.plain(try std.fmt.bufPrint(&nb, "{s}.attn_norm.weight", .{p}), null);
        lay.ffn_norm = try L.plain(try std.fmt.bufPrint(&nb, "{s}.ffn_norm.weight", .{p}), null);
        lay.wq_a = try L.linear(try std.fmt.bufPrint(&nb, "{s}.attn.wq_a", .{p}), null, null);
        lay.q_norm = try L.plain(try std.fmt.bufPrint(&nb, "{s}.attn.q_norm.weight", .{p}), null);
        lay.wq_b = try L.linear(try std.fmt.bufPrint(&nb, "{s}.attn.wq_b", .{p}), s.wqB(c), null);
        lay.wkv = try L.linear(try std.fmt.bufPrint(&nb, "{s}.attn.wkv", .{p}), null, null);
        lay.kv_norm = try L.plain(try std.fmt.bufPrint(&nb, "{s}.attn.kv_norm.weight", .{p}), null);
        {
            var kb: [256]u8 = undefined;
            const name = try std.fmt.bufPrint(&nb, "{s}.attn.attn_sink", .{p});
            const all = try L.entry(try plan.plainKey(&kb, name, .f32));
            const hs = s.headSpan(c);
            lay.sink = try L.upload(name, all[hs[0] * 4 ..][0 .. hs[1] * 4]);
        }
        const ga = s.woAGroups(c);
        for (0..ga[1]) |g| lay.wo_a[g] = try L.linear(try std.fmt.bufPrint(&nb, "{s}.attn.wo_a.slice.{d}", .{ p, ga[0] + g }), null, null);
        lay.groups = @intCast(ga[1]);
        {
            const wp = try std.fmt.bufPrint(&nb, "{s}.attn.wo_b", .{p});
            var kb: [256]u8 = undefined;
            lay.wo_b = if (L.has(try plan.partKey(&kb, wp, s.woBCols(c), s.range(gl * c.o_lora), "dense")))
                try L.dense(wp, s.woBCols(c), s.range(gl * c.o_lora))
            else
                try L.linear(wp, s.woBCols(c), s.range(gl * c.o_lora));
            // an edit applies to the EXL3 weights it was made from, never to a dense pack's
            lay.wo_b_edit = if (i < c.layers) try L.edit(i, .wo_b, c.hidden) else null;
            if (lay.wo_b_edit != null and lay.wo_b.dense != 0) return error.EditOfDenseProjection;
        }
        if (s.pair != null) {
            // the 2D column parts keep their TP2 slices' decode plans
            lay.wq_b.plan_n = @intCast(s.heads(c) * c.head_dim);
            lay.wo_b.plan_n = @intCast(c.hidden);
        }
        if (c.kv_sources.has(i)) {
            // the compressor's projections may be kept at 16 bits (plan.Dense comp_wkv / comp_wgate)
            var cb: [256]u8 = undefined;
            const cw = try std.fmt.bufPrint(&nb, "{s}.attn.compressor.wkv", .{p});
            lay.comp_wkv = if (L.has(try plan.partKey(&cb, cw, null, null, "dense"))) try L.dense(cw, null, null) else try L.linear(cw, null, null);
            lay.comp_norm = try L.plain(try std.fmt.bufPrint(&nb, "{s}.attn.compressor.norm.weight", .{p}), null);
            if (c.ratios[i] > 1) {
                const cg = try std.fmt.bufPrint(&nb, "{s}.attn.compressor.wgate", .{p});
                lay.comp_wgate = if (L.has(try plan.partKey(&cb, cg, null, null, "dense"))) try L.dense(cg, null, null) else try L.linear(cg, null, null);
            }
        }
        if (c.index_sources.has(i)) {
            lay.idx_wq_b = try L.linear(try std.fmt.bufPrint(&nb, "{s}.attn.indexer.wq_b", .{p}), null, null);
            const name = try std.fmt.bufPrint(&nb, "{s}.attn.indexer.weights_proj.weight", .{p});
            var kb: [256]u8 = undefined;
            const f32s = try L.entry(try plan.plainKey(&kb, name, .f32));
            lay.idx_proj = try L.upload(name, f32s);
            // Model.__init__: idx_proj.to(float16), the stored f16 values back (the f32 copy widened them exactly)
            try L.aux.resize(L.gpa, f32s.len / 2);
            for (0..f32s.len / 4) |k| {
                const v: f32 = @bitCast(std.mem.readInt(u32, f32s[4 * k ..][0..4], .little));
                std.mem.writeInt(u16, L.aux.items[2 * k ..][0..2], @bitCast(@as(f16, @floatCast(v))), .little);
            }
            lay.idx_proj_h = try L.upload(try std.fmt.bufPrint(&nb, "{s}.attn.indexer.weights_proj_h", .{p}), L.aux.items);
            if (c.kv_sources.has(i)) {
                const wk = try std.fmt.bufPrint(&nb, "{s}.attn.indexer.wk", .{p});
                var wb: [256]u8 = undefined;
                lay.idx_wk = if (L.has(try plan.partKey(&wb, wk, null, null, "dense"))) try L.dense(wk, null, null) else try L.linear(wk, null, null);
                lay.idx_k_norm = try L.plain(try std.fmt.bufPrint(&nb, "{s}.attn.indexer.k_norm.weight", .{p}), null);
            }
        }
        lay.gate_w = try L.plain(try std.fmt.bufPrint(&nb, "{s}.ffn.gate.weight", .{p}), .f16);
        lay.gate_b = try L.plain(try std.fmt.bufPrint(&nb, "{s}.ffn.gate.bias", .{p}), .f32);
        const xp = s.expertParts(c);
        var kb2: [256]u8 = undefined;
        var sb: [256]u8 = undefined;
        const dense_w2 = L.has(try plan.partKey(&kb2, try std.fmt.bufPrint(&sb, "{s}.ffn.shared_experts.w2", .{p}), xp.dcols, xp.half, "dense"));
        // an edited down runs apart from the table too, as its EXL3 linear, its output edited before it is added
        const w2_edit = if (i < c.layers) try L.edit(i, .shared_w2, c.hidden) else null;
        if (w2_edit != null and dense_w2) return error.EditOfDenseProjection;
        const shared_alone = !L.skip_experts and (dense_w2 or w2_edit != null);
        lay.shared_fused = fuse_shared and w2_edit != null;
        // The final table entry is the unmodified shared expert. Keep the strips for OU.
        const dual_shared = L.dual and w2_edit != null;
        lay.no_experts = L.skip_experts;
        const before = L.w.bytes;
        const t0 = nowNs();
        lay.experts = if (L.skip_experts)
            try L.expertsLeftOut(p, n_experts, xp, c.hidden)
        else
            try L.experts(p, n_experts, xp.half, xp.gu, xp.dcols, c.hidden, shared_alone and !lay.shared_fused and !dual_shared);
        const ns = nowNs() - t0;
        L.expert_ns += ns;
        if (L.trace) std.log.info("startup: {s} experts: {d:.1} GiB in {d:.2} s", .{ p, @as(f64, @floatFromInt(L.w.bytes - before)) / (1 << 30), @as(f64, @floatFromInt(ns)) / 1e9 });
        if (dual_shared and !lay.shared_fused) lay.experts.count -= 1;
        const loop_shared = !L.skip_experts and i < c.layers and plan.Dense.has(loop_shared_layers, i);
        if (shared_alone or loop_shared) {
            var pb: [256]u8 = undefined;
            const sh: SharedFfn = .{
                .w1 = try L.linear(try std.fmt.bufPrint(&pb, "{s}.ffn.shared_experts.w1", .{p}), xp.gu, null),
                .w3 = try L.linear(try std.fmt.bufPrint(&pb, "{s}.ffn.shared_experts.w3", .{p}), xp.gu, null),
                .w2 = if (dense_w2)
                    try L.dense(try std.fmt.bufPrint(&pb, "{s}.ffn.shared_experts.w2", .{p}), xp.dcols, xp.half)
                else
                    try L.linear(try std.fmt.bufPrint(&pb, "{s}.ffn.shared_experts.w2", .{p}), xp.dcols, xp.half),
                .edit = w2_edit,
            };
            if (shared_alone) lay.shared = sh else lay.loop_shared = sh;
        }
        if (c.engram_layers.has(i)) {
            const ep = try std.fmt.bufPrint(&nb, "{s}.engram.wkv", .{p});
            var eb: [256]u8 = undefined;
            const dense_ekv = L.has(try plan.partKey(&eb, ep, s.engramCols(c), s.range(s.engramRows(c)), "dense"));
            lay.engram_wkv = if (dense_ekv) try L.dense(ep, s.engramCols(c), s.range(s.engramRows(c))) else try L.linear(ep, s.engramCols(c), s.range(s.engramRows(c)));
            if (s.pair != null and !dense_ekv) lay.engram_wkv.?.plan_n = @intCast((c.hc + 1) * c.hidden);
            var kb: [256]u8 = undefined;
            const q = try L.gpa.dupe(u8, try L.entry(try plan.plainKey(&kb, try std.fmt.bufPrint(&nb, "{s}.engram.q_weight", .{p}), .f32)));
            defer L.gpa.free(q);
            const k = try L.entry(try plan.plainKey(&kb, try std.fmt.bufPrint(&nb, "{s}.engram.k_weight", .{p}), .f32));
            if (q.len != k.len) return error.UnexpectedTensor;
            // q * k on the GPU in f32: one rounding a product, the same on the host
            for (0..q.len / 4) |j| {
                const a: f32 = @bitCast(std.mem.readInt(u32, q[4 * j ..][0..4], .little));
                const b: f32 = @bitCast(std.mem.readInt(u32, k[4 * j ..][0..4], .little));
                std.mem.writeInt(u32, q[4 * j ..][0..4], @bitCast(a * b), .little);
            }
            lay.engram_qk = try L.upload(try std.fmt.bufPrint(&nb, "{s}.engram.qk", .{p}), q);
        }
        return lay;
    }
};

/// Every tensor of rank `s` on device `d`, from `src` (weights.py _load, in its order); `edits`: edit.zig's file.
pub fn load(gpa: std.mem.Allocator, d: *const gpu.Driver, src: Source, c: Config, s: plan.Split, dspark: bool, edits: ?*const edit_mod.File) !Weights {
    return loadVariants(gpa, d, src, c, s, dspark, edits, false);
}

/// The standard layer descriptors borrow every device allocation from the owning OU weights.
pub fn baseView(a: std.mem.Allocator, edited: *const Weights) !Weights {
    var base = edited.*;
    base.layers = try a.dupe(Layer, edited.layers);
    for (base.layers) |*lay| {
        lay.wo_b_edit = null;
        if (lay.shared) |sh| if (sh.edit != null) {
            if (!lay.shared_fused) lay.experts.count += 1;
            lay.shared_fused = false;
            if (plan.Dense.has(loop_shared_layers, lay.idx)) {
                lay.loop_shared = sh;
                lay.loop_shared.?.edit = null;
            }
            lay.shared = null;
        };
    }
    return base;
}

pub fn loadVariants(gpa: std.mem.Allocator, d: *const gpu.Driver, src: Source, c: Config, s: plan.Split, dspark: bool, edits: ?*const edit_mod.File, dual: bool) !Weights {
    const t_all = nowNs();
    const ring_on = if (comptime gpu.backend == .hip) loadRingFrom(getenv("TF_DS_LOAD_RING")) catch {
        std.log.err("TF_DS_LOAD_RING must be empty, 0 or 1", .{});
        return error.BadSetting;
    } else false;
    const trace = if (getenv("TF_DS_LOAD_TRACE")) |v| !std.mem.eql(u8, v, "0") else false;
    var w: Weights = .{ .gpa = gpa };
    errdefer w.deinit();
    var L: Loader = .{ .gpa = gpa, .d = d, .src = src, .w = &w, .edits = edits, .dual = dual, .ring_on = ring_on, .trace = trace };
    defer L.deinit();
    if (src == .cache) L.pf = prefetch.start(gpa, src.cache.file.handle, src.cache.index);
    if (!(embed_link and s.rank != 0)) w.embed = try L.plain("embed.weight", null);
    w.norm = try L.plain("norm.weight", null);
    const vr = s.headCols(c);
    // The target and DSpark share this head. Scale its staged svh once, before uploading either path's weights.
    const head_scale: ?HeadRowScaleSpec = if (std.c.getenv(head_row_scale_env)) |text|
        .{ .text = std.mem.span(text), .vocab = c.vocab, .rank = s.rank }
    else
        null;
    w.head = try L.linearWithHeadScale("head", vr, null, head_scale);
    if (s.pair != null) w.head.plan_n = @intCast(s.vocab(c)); // the vocabulary half's plan
    w.vocab_lo = vr[0];
    w.vocab_hi = vr[1];
    w.layers = try gpa.alloc(Layer, c.layers);
    var nb: [64]u8 = undefined;
    for (0..c.layers) |i| w.layers[i] = try L.block(c, s, try std.fmt.bufPrint(&nb, "layers.{d}", .{i}), i, c.experts);
    if (dspark and c.dspark_block > 0) {
        const blocks = try gpa.alloc(Layer, c.draft_layers);
        errdefer gpa.free(blocks);
        // DSpark stays TP2 inside the pair on a 2D node (weights.py _load_2d)
        const tp2: plan.Split = .{ .rank = s.rank, .world = s.world };
        L.skip_experts = draft_experts_r9700; // (the drafter's blocks are the last ones loaded)
        for (0..c.draft_layers) |j| blocks[j] = try L.block(c, tp2, try std.fmt.bufPrint(&nb, "mtp.{d}", .{j}), c.layers + j, c.draft_experts);
        var lb: [64]u8 = undefined;
        const last = try std.fmt.bufPrint(&lb, "mtp.{d}", .{c.draft_layers - 1});
        var tb: [128]u8 = undefined;
        w.dspark = .{
            .blocks = blocks,
            .main_proj = try L.linear("mtp.0.main_proj", null, null),
            .main_norm = try L.plain("mtp.0.main_norm.weight", null),
            .norm = try L.plain(try std.fmt.bufPrint(&tb, "{s}.norm.weight", .{last}), null),
            .markov_embed = try L.plain(try std.fmt.bufPrint(&tb, "{s}.markov_head.embed.weight", .{last}), null),
            .markov_head = try L.plain(try std.fmt.bufPrint(&tb, "{s}.markov_head.head.weight", .{last}), null),
            .conf = try L.plain(try std.fmt.bufPrint(&tb, "{s}.confidence_head.proj.weight", .{last}), null),
        };
    }
    // The copies on the loader stream must have landed before any kernel reads the weights.
    const t_sync = nowNs();
    if (L.stream) |st| try st.synchronize();
    const sync_ns = nowNs() - t_sync;
    const total_ns = nowNs() - t_all;
    const gib = struct {
        fn of(bytes: u64) f64 {
            return @as(f64, @floatFromInt(bytes)) / (1 << 30);
        }
        fn rate(bytes: u64, ns: u64) f64 {
            if (ns == 0) return 0;
            return of(bytes) / (@as(f64, @floatFromInt(ns)) / 1e9);
        }
    };
    if (L.ring) |*r| {
        if (r.read_bytes > 0) std.log.info("startup: weights expert reads (ring): {d:.1} GiB in {d:.2} s ({d:.1} GiB/s)", .{ gib.of(r.read_bytes), @as(f64, @floatFromInt(r.read_ns)) / 1e9, gib.rate(r.read_bytes, r.read_ns) });
    } else if (L.span_bytes > 0) {
        std.log.info("startup: weights expert reads (span): {d:.1} GiB in {d:.2} s ({d:.1} GiB/s)", .{ gib.of(L.span_bytes), @as(f64, @floatFromInt(L.span_ns)) / 1e9, gib.rate(L.span_bytes, L.span_ns) });
    }
    std.log.info("startup: weights experts: {d:.1} GiB in {d:.2} s", .{ gib.of(L.expert_bytes), @as(f64, @floatFromInt(L.expert_ns)) / 1e9 });
    std.log.info("startup: weights entries: {d} span hits ({d:.1} GiB), {d} single reads ({d:.1} GiB in {d:.2} s)", .{ L.span_hits, gib.of(L.span_hit_bytes), L.entry_reads, gib.of(L.entry_bytes), @as(f64, @floatFromInt(L.entry_ns)) / 1e9 });
    std.log.info("startup: weights expert stacks: {d:.1} GiB copied in {d:.2} s", .{ gib.of(L.stack_bytes), @as(f64, @floatFromInt(L.stack_ns)) / 1e9 });
    std.log.info("startup: weights non-expert: {d:.1} GiB in {d:.2} s", .{ gib.of(w.bytes - L.expert_bytes), @as(f64, @floatFromInt(if (total_ns > L.expert_ns) total_ns - L.expert_ns else 0)) / 1e9 });
    std.log.info("startup: weights uploads: {d:.1} GiB in {d:.2} s ({d:.1} GiB/s), final stream wait {d:.2} s", .{ gib.of(L.upload_bytes), @as(f64, @floatFromInt(L.upload_ns)) / 1e9, gib.rate(L.upload_bytes, L.upload_ns), @as(f64, @floatFromInt(sync_ns)) / 1e9 });
    std.log.info("startup: weights load (all): {d:.1} GiB in {d:.2} s ({d:.1} GiB/s)", .{ gib.of(w.bytes), @as(f64, @floatFromInt(total_ns)) / 1e9, gib.rate(w.bytes, total_ns) });
    return w;
}

test "TF_DS_LOAD_RING is on by default, 0 turns it off" {
    for ([_]?[]const u8{ null, "", "1" }) |v| try std.testing.expect(try loadRingFrom(v));
    try std.testing.expect(!try loadRingFrom("0"));
    try std.testing.expectError(error.BadSetting, loadRingFrom("yes"));
}

test "head row scale parses token and factor and rejects malformed or out-of-range pairs" {
    const eq = std.testing.expectEqual;
    try eq(@as(?HeadRowScale, .{ .token = 128822, .factor = 1.05 }), parseHeadRowScale("128822:1.05", 129280));
    try eq(@as(?HeadRowScale, .{ .token = 0, .factor = 4 }), parseHeadRowScale(" 0 : 4 ", 129280));
    for ([_][]const u8{ "", "2", "2:", ":2", "2:1:1", "-1:1", "1_2:1", "129280:1", "999999999999999999999:1", "2:0", "2:-0.1", "2:4.00000001", "2:nan", "2:inf", "2:x" }) |pair| {
        try eq(@as(?HeadRowScale, null), parseHeadRowScale(pair, 129280));
    }
}

test "head row scale updates only the owning rank's F16 columns, once per token" {
    const a = std.testing.allocator;
    var c: Config = undefined;
    c.vocab = 4;
    const s0: plan.Split = .{ .rank = 0, .world = 2 };
    const s1: plan.Split = .{ .rank = 1, .world = 2 };
    const before = [_]u8{ 0x00, 0x3c, 0x00, 0x40 }; // little-endian F16: 1, 2
    var r0 = before;
    var r1 = before;
    const spec = "2:1.05,3:0,2:2,3:0.25,4:3";
    try scaleHeadRows(a, &r0, spec, c.vocab, s0.rank, s0.headCols(c));
    try scaleHeadRows(a, &r1, spec, c.vocab, s1.rank, s1.headCols(c));
    try std.testing.expectEqualSlices(u8, &before, &r0);
    try std.testing.expectEqualSlices(u8, &.{ 0x33, 0x3c, 0x00, 0x38 }, &r1); // 1.05 rounded to F16, 0.5
}

test "strips: each 128-column block's tiles in k order" {
    // kt 2, nt 16 (two blocks of 8 tiles), one byte a tile
    var src: [32]u8 = undefined;
    for (&src, 0..) |*x, i| x.* = @intCast(i);
    var out: [32]u8 = undefined;
    strips(&src, &out, 2, 16, 1);
    // block 0: k row 0 tiles 0..7, k row 1 tiles 16..23; block 1: tiles 8..15, then 24..31
    const want = [_]u8{ 0, 1, 2, 3, 4, 5, 6, 7, 16, 17, 18, 19, 20, 21, 22, 23, 8, 9, 10, 11, 12, 13, 14, 15, 24, 25, 26, 27, 28, 29, 30, 31 };
    try std.testing.expectEqualSlices(u8, &want, &out);
}

test "rank cache span: entries read whole come back byte for byte, the rest one by one" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    // every boundary off the 4 KiB grid; "after" keeps the aligned end of [first, last] inside the file
    const name = "rank0of1-span.bin";
    try rank_cache.writeFake(a, io, tmp.dir, name, &.{
        .{ .key = "before", .dtype = "uint8", .shape = &.{5000}, .fill = 1 },
        .{ .key = "first", .dtype = "uint8", .shape = &.{3000}, .fill = 2 },
        .{ .key = "middle", .dtype = "uint8", .shape = &.{70001}, .fill = 3 },
        .{ .key = "last", .dtype = "uint8", .shape = &.{4096}, .fill = 4 },
        .{ .key = "after", .dtype = "uint8", .shape = &.{9000}, .fill = 5 },
    });
    var ix = try rank_cache.open(std.testing.allocator, io, tmp.dir, name);
    defer ix.deinit();
    var file = try tmp.dir.openFile(io, name, .{});
    defer file.close(io);
    var L: Loader = .{ .gpa = std.testing.allocator, .d = undefined, .src = .{ .cache = .{ .file = file, .index = &ix, .io = io } }, .w = undefined };
    defer L.deinit();

    const first = ix.get("first").?;
    const last = ix.get("last").?;
    L.beginSpan(first.offset, last.offset + last.bytes);
    try std.testing.expect(L.span.len > 0);
    for ([_]struct { key: []const u8, len: usize, fill: u8 }{
        .{ .key = "first", .len = 3000, .fill = 2 },
        .{ .key = "middle", .len = 70001, .fill = 3 },
        .{ .key = "last", .len = 4096, .fill = 4 },
    }) |want| {
        const got = L.spanned(want.key).?;
        try std.testing.expectEqual(want.len, got.len);
        for (got) |b| try std.testing.expectEqual(want.fill, b);
    }
    try std.testing.expect(L.spanned("before") == null);
    try std.testing.expect(L.spanned("after") == null);
    const before = try L.entry("before");
    try std.testing.expectEqual(@as(usize, 5000), before.len);
    for (before) |b| try std.testing.expectEqual(@as(u8, 1), b);
    L.endSpan();
    try std.testing.expect(L.spanned("first") == null);

    // reads in pieces smaller than the span: the file's bytes, as a buffered read sees them
    const pieces = try std.heap.page_allocator.alignedAlloc(u8, .fromByteUnits(dio.alignment), 12 * dio.alignment);
    defer std.heap.page_allocator.free(pieces);
    try readWhole(L.direct.?, pieces, 0, dio.alignment);
    var buffered: [12 * dio.alignment]u8 = undefined;
    try std.testing.expectEqual(@as(usize, buffered.len), try file.readPositionalAll(io, &buffered, 0));
    try std.testing.expectEqualSlices(u8, &buffered, pieces);

    // a span that runs past the end of the file is given up, and its entries are still read one by one
    const after = ix.get("after").?;
    L.beginSpan(after.offset, after.offset + after.bytes + (1 << 20));
    try std.testing.expectEqual(@as(usize, 0), L.span.len);
    const tail = try L.entry("after");
    try std.testing.expectEqual(@as(usize, 9000), tail.len);
    for (tail) |b| try std.testing.expectEqual(@as(u8, 5), b);
}
