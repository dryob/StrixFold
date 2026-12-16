//! A prompt chunk's forward on one TP rank, the served build's Model._forward_k (model.py) step by step on the served
//! build's kernels: the streams of the chunk's tokens (embed_init), then a layer at a time the attention mixes (hc_pre, or
//! hc_pre_pf with the previous layer's gathered MoE partials posted first), attention (attention_k), the gather of its
//! partials, the FFN mixes with that post fused in (hc_pre_pf), the MoE and its gather, whose post goes into the next
//! layer's mixes (switch "hc_pf2"); before an Engram layer's mixes, its Engram (engram_apply). Compressed layers
//! (ratio 1, 2): a kv source's compressor and index keys into the caches (kv_source_update), the indexer's top-k
//! (prompt_keys: scored keys and the selection; from the candidate source on: fp32 scores and topk_indices), and the
//! sparse attention over the window (a later chunk's first keys from the ring) and the selected latents. Decode-sized
//! rows (1..128) take the grouped EXL3 linears. With replay (bounded replay prefill) the decoder's first layer cuts the
//! chunk to its rows at or past replay (replayCut); DSpark taps (tap) and the head on the last row (head) end it.
//! Not yet: ring mode (verify windows), a pool that leaves blocks out, a chunk starting inside a compressor group;
//! those return error.NotPortedYet.
const std = @import("std");
const gpu = @import("gpu");
const Config = @import("config.zig").Config;
const weights = @import("weights.zig");
const tri = @import("tri.zig");
const tri_basic = @import("tri_basic.zig");
const tri_hc = @import("tri_hc.zig");
const tri_norm = @import("tri_norm.zig");
const tri_attn = @import("tri_attn.zig");
const tri_markov = @import("tri_markov.zig");
const exl3_prefill = @import("exl3_prefill.zig");
const exl3_experts = @import("exl3_experts.zig");
const exl3_experts2d = @import("exl3_experts2d.zig");
const ops = @import("ops.zig");
const blas = @import("blas.zig");
const coll = @import("coll.zig");
const engram = @import("engram.zig");
const engram_io = @import("engram_io.zig");
const engram_aio = @import("engram_aio.zig");
const exact = @import("exact.zig");
const tri_index = @import("tri_index.zig");
const exl3_linear = @import("exl3_linear.zig");
const dense = @import("dense.zig");
const prompt2d = @import("prompt2d.zig");
const rdma = @import("rdma.zig");
const loop_mod = @import("loop.zig");

/// The four-node 2D split (prompt2d.zig) and the verbs RDMA ring (rdma.zig) exist in CUDA builds only
/// (gpu.features): on HIP their types are empty and two2d() is null at compile time, so none of their code is built.
pub const Two = if (gpu.features.world4) prompt2d.Two else opaque {};
pub const Ring = if (gpu.features.verbs_rdma) rdma.Ring else opaque {};

/// The engine's 2D node, null at compile time in a build without the split (its branches are then not compiled).
pub inline fn two2d(e: *const Engine) ?*const Two {
    if (!gpu.features.world4) return null;
    return e.two;
}

/// The indexer's [rows, n_comp] keys a row block holds at most (model.py: rb * n_comp <= 2^26 / 4 past 16 rows).
const key_elems: usize = 1 << 24;
/// A row block's rows at most where the layers before the candidate source prune (prunes: n_comp > 32,768, so rb =
/// 2^26 / (4 n_comp) < 512).
const pruned_rows: usize = 512;

/// model.py's RING_EXTRA: window ring slots beyond the window (a verify window never clobbers a key it reads).
pub const ring_extra = 16;
/// A pair contains two fresh text sequences, each at most this many rows.
pub const batch_max_rows = 8;

pub fn envBatch() bool {
    const v = std.c.getenv("TF_DS_PROMPT_BATCH") orelse return false;
    return std.mem.eql(u8, std.mem.span(v), "1");
}
/// model.py's RAW: per-position compressor inputs kept (a ratio-2 group's earlier row for the next chunk).
pub const raw_rows = 64;

/// Device memory carved in 256-byte aligned pieces from blocks allocated as it grows, all freed together: the first
/// block init's size, then blocks of `block` bytes; a piece of `own` bytes or more takes a block of its own (the
/// pool's caches), so a pool of any size costs what its pieces take plus at most one block. `used`: the pieces'
/// bytes; `reserved`: the blocks'.
pub const Arena = struct {
    d: *const gpu.Driver,
    blocks: [max_blocks]gpu.DeviceBuffer = undefined,
    n: usize = 0,
    cur: ?usize = null, // the block small pieces come from
    at: usize = 0, // its next free byte
    used: usize = 0,
    reserved: usize = 0,

    const max_blocks = 1024;
    const block: usize = 256 << 20;
    const own: usize = 64 << 20;

    pub fn init(d: *const gpu.Driver, bytes: usize) !Arena {
        var a: Arena = .{ .d = d };
        if (bytes > 0) {
            a.cur = try a.grow(bytes);
            a.at = 0;
        }
        return a;
    }

    fn grow(a: *Arena, bytes: usize) !usize {
        if (a.n == max_blocks) return error.ArenaFull;
        a.blocks[a.n] = try gpu.DeviceBuffer.alloc(a.d, bytes);
        a.reserved += bytes;
        a.n += 1;
        return a.n - 1;
    }

    pub fn deinit(a: *Arena) void {
        for (a.blocks[0..a.n]) |*b| b.free();
        a.n = 0;
    }

    pub fn take(a: *Arena, bytes: usize) !u64 {
        if (bytes >= own) {
            const i = try a.grow(std.mem.alignForward(usize, bytes, 256));
            a.used += bytes;
            return a.blocks[i].ptr;
        }
        var at = std.mem.alignForward(usize, a.at, 256);
        if (a.cur == null or at + bytes > a.blocks[a.cur.?].len) {
            a.cur = try a.grow(block);
            at = 0;
        }
        a.at = at + bytes;
        a.used += bytes;
        return a.blocks[a.cur.?].ptr + at;
    }
};

/// A RoPE kind's tables on the device: cos, sin fp32 [rows, rope_dim / 2] (ops.RopeTables' rows).
pub const Rope = struct { cos: u64, sin: u64 };

/// A temporary slot image in Model.snapCopy order. Both ZIP halves update
/// the same image in compute-stream order, never the collective stream.
pub const KeepCut = struct {
    at: usize = 0,
    buf: u64 = 0,
    raw: [64]u64 = @splat(0),

    /// A circular store needs at most the last `rows` writes before the cut.
    pub fn capture(cut: *const KeepCut, e: *const Engine, start: usize, n: usize, src: u64, dst: u64, rows: usize, stride: usize) !void {
        const end = @min(cut.at, start + n);
        if (end <= start) return;
        const count = @min(rows, end - start);
        const first = end - count;
        const offset = first % rows;
        const leading = @min(count, rows - offset);
        const from = src + (first - start) * stride;
        try gpu.copyD2DAsync(e.d, e.s.handle, dst + offset * stride, from, leading * stride);
        if (count > leading) try gpu.copyD2DAsync(e.d, e.s.handle, dst, from + leading * stride, (count - leading) * stride);
    }
};

/// What a chunk's steps run on: one rank's weights, kernels, stream and gather.
pub const Engine = struct {
    d: *const gpu.Driver,
    s: gpu.Stream,
    t: tri.Tri,
    blas: *const blas.Blas,
    comm: *const coll.Coll, // the TP collectives: NCCL on CUDA, the host-staged transport on HIP (coll.zig)
    pf: *const exl3_prefill.Kernels,
    lin: *const exl3_linear.Kernels,
    dense_verify: ?*@import("dense_verify.zig").Plugin = null,
    ex: *const exl3_experts.Kernels,
    decode_sweep: ?*@import("decode_sweep.zig").Plugin = null, // target round only
    ops: *const ops.Ops,
    exact: *const exact.Exact,
    c: *const Config,
    w: *const weights.Weights,
    world: usize,
    plain: Rope,
    compressed: Rope,
    cuts: [2]KeepCut = .{ .{}, .{} },
    wide_zip: bool = false,
    round_rows: usize = 16, // a concurrent round's rows at most (TF_DS_ROUND_ROWS; round.max_rows at most)
    two: ?*const Two = null, // a node of the four-node 2D split (prompt2d.zig, CUDA only); `world` stays TP2's
    ring: ?*Ring = null, // TP2 on CUDA: the decode-size all-gathers over the RDMA ring (the served lane's), else NCCL
    loop: ?*loop_mod.State = null, // loaded recurrence and LoRA state; null is stock
    staging: ?*gpu.Staging = null, // host bytes to the device (upload); required on HIP, where pageable copies are not staged
    dk: ?*const dense.Kernels = null, // dense.hip's GEMV and swiglu (weights with a dense projection need them)
    r9: ?*const @import("r9700.zig").R9700 = null, // rank 0 with TF_DS_R9700=shared: the shared expert's offload
    // engramHalves' rows exchange (engramPeerLoad), by Engram layer: the peer rank's projection of this rank's column
    // half (colHalf of its linear: its strips' words and svh, and its suh); null: the fp32 projections exchange
    engram_peer: [2]?weights.Linear = .{ null, null },

    /// TF_DS_EMBED_LINK=1 (weights.embed_link): the rows' buffers (model.zig takes them); null: every rank its own table.
    embed_link: ?EmbedLink = null,

    /// recv [world, cap, D] bf16: an all-gather's blocks, rank 0's the rows; iota int64 [cap] = 0, 1, ..
    pub const EmbedLink = struct { recv: u64, iota: u64, cap: usize };

    /// embed_init of `rows` rows: h [rows, hc, D] = the ids' embedding rows in every stream, pre = (1, 0, 0, 0).
    /// With the embed link rank 0 also copies the rows out of its table (glue.gather_rows: bytes) into its block of
    /// an all-gather at `site`, and the other rank runs the same embed_init on those rows (ids 0 .. rows - 1) instead
    /// of a table of its own: the same bytes in h. Every rank issues the gather, so the setting is every rank's.
    pub fn embed(e: *const Engine, ids: u64, h: u64, pre: u64, rows: usize, invalid: u64, site: coll.Site) !void {
        const d = e.c.hidden;
        const l = e.embed_link orelse return tri_basic.embedInit(e.t, e.w.embed, ids, h, pre, rows, d, e.c.hc);
        if (rows > l.cap) return error.EmbedLinkRows;
        const bytes = rows * d * 2;
        const own = l.recv + @as(u64, e.comm.rank) * bytes;
        if (e.comm.rank == 0) try e.ops.gatherRows(e.s, e.w.embed, e.c.vocab, ids, own, d * 2, rows, invalid);
        try e.comm.allGather(site, own, l.recv, rows * d, .bf16, e.s);
        if (e.comm.rank == 0) return tri_basic.embedInit(e.t, e.w.embed, ids, h, pre, rows, d, e.c.hc);
        try tri_basic.embedInit(e.t, l.recv, l.iota, h, pre, rows, d, e.c.hc);
    }

    /// A decode-size all-gather of `count` fp32 a rank into `dst`, rank after rank, at `site`: the RDMA ring when the
    /// engine has one and the slice fits a slot (whole float4s), else the Coll. The same bytes either way.
    pub fn gatherF32(e: *const Engine, src: u64, dst: u64, count: usize, site: coll.Site) !void {
        if (gpu.features.verbs_rdma) if (e.ring) |r| if (count % 4 == 0 and count * 4 <= r.s.max_bytes) return r.gather(e.s, src, @intCast(count / 4), dst);
        return e.comm.allGather(site, src, dst, count, .f32, e.s);
    }

    /// Where this rank's part of an all-gather of `bytes` a rank into `recv` is written: on HIP the rank's own block of
    /// `recv` (send = recv + rank * bytes, an in-place gather: tcp_host and tcp_proxy skip the copy of the own block),
    /// else `buf` (CUDA's NCCL and RDMA ring, and the four-node split, keep their send buffers).
    pub fn sendOf(e: *const Engine, buf: u64, recv: u64, bytes: usize) u64 {
        if (gpu.backend != .hip or two2d(e) != null) return buf;
        return recv + @as(u64, e.comm.rank) * bytes;
    }

    pub fn heads(e: *const Engine) usize {
        if (two2d(e)) |t| return t.heads;
        return e.c.heads / e.world;
    }

    pub fn slots(e: *const Engine) usize {
        return e.c.top_k + 1;
    }

    fn shareSplitIndexer(e: *const Engine, flag: ?[]const u8, zip: bool, phase_timer: bool) bool {
        // Only the HIP TP2 zipped path is audited. Its indexer mixes Tri and Ops launches on one FIFO.
        return gpu.backend == .hip and e.world == 2 and zip and !phase_timer and
            e.s.handle == e.t.stream.handle and std.mem.eql(u8, flag orelse "", "1");
    }

    /// A sequence's window ring for one layer: bf16 [window + RING_EXTRA, head_dim].
    pub fn ringBytes(e: *const Engine) usize {
        return (e.c.window + ring_extra) * e.c.head_dim * 2;
    }
};

/// A prompt chunk's buffers for up to `cap` rows (model.py _forward_k's and its steps' torch.empty's).
/// An image span of the prompt: positions [at, at + len), its rows from row `row` of the image rows buffer.
pub const Span = struct {
    at: usize,
    len: usize,
    row: usize,

    /// The image rows buffer's row for the span's position `pos`.
    pub fn rowOf(sp: Span, pos: usize) usize {
        return sp.row + (pos - sp.at);
    }
};

/// The rows [r0, r1) of the chunk (relative to its start) a span covers, if any.
pub fn overlap(sp: Span, start: usize, n: usize) ?[2]usize {
    const lo = @max(sp.at, start);
    const hi = @min(sp.at + sp.len, start + n);
    return if (lo < hi) .{ lo - start, hi - start } else null;
}

pub const Chunk = struct {
    cap: usize,
    spans: []const Span = &.{}, // the prompt's image spans (absolute positions)
    img_rows: u64 = 0, // bf16 [span tokens, D]: their rows
    pick_vl: u64 = 0, // int32 [cap, slots]: the routing of span rows with the image bias, before it joins pick
    wts_vl: u64 = 0, // fp32 [cap, slots]
    n: usize = 0,
    start: usize = 0,
    ids: u64, // int64 [cap]
    pos: u64, // int64 [n]: start .. start + n (pos0; a replay cut uploads pos[first:] there)
    pos0: u64, // int64 [cap]: the chunk's positions (begin() writes them, a replay cut its rows')
    h: u64, // bf16 [cap, hc, D]: the streams
    h_alt: u64, // their second buffer (hc_pre_pf writes the posted streams there)
    x: u64, // bf16 [cap, D]: a block's input rows
    part: u64, // fp32 [cap * HC_BLOCKS * 32]
    pre: u64, // fp32 [cap, hc]: the layer's input pre (the previous layer's FFN pre_out)
    pre_a: u64, // fp32 [cap, hc]
    pre_f: u64, // fp32 [cap, hc]
    post: u64, // fp32 [cap, hc]
    comb: u64, // fp32 [cap, hc, hc]
    // attention
    qa: u64, // bf16 [cap, q_lora]
    y: u64, // bf16 [cap, head_dim]
    qr: u64, // bf16 [cap, q_lora]
    q: u64, // bf16 [cap, heads, head_dim]
    wsrc: u64, // bf16 [window - 1 + cap, head_dim]
    wlo: u64, // int64 [1]
    o: u64, // bf16 [cap, heads, head_dim]
    u: u64, // bf16 [cap, groups * o_lora]
    pa: u64, // fp32 [cap, D]: the attention partial
    ga: u64, // fp32 [world, cap, D]: its gather
    neg: u64, // int64 [cap], -1: no ring slot (model.py _neg)
    ring_idx: u64, // int64 [ring]
    ring_scatter_idx: u64, // distinct from ring_idx only while caching
    rslot: u64 = 0, // int64 [RING_EXTRA]: ring mode's slots, pos % R
    pm_: u64 = 0, // fp32 [16, heads, 8]: the split attention's partials (ring mode's rows)
    pl_: u64 = 0,
    po_: u64 = 0, // fp32 [16, heads, 8, head_dim]
    invalid: u64, // uint32 [1]
    // compressed layers
    kvc: u64 = 0, // fp32 [cap, head_dim]: the compressor's kv projection
    scc: u64 = 0, // fp32 [cap, head_dim]: its gate scores
    lat: u64 = 0, // bf16 [cap, head_dim]: the compressed latents
    lat2: u64 = 0, // bf16 [cap, head_dim]: their RoPE'd copy (the cache's)
    ik: u64 = 0, // bf16 [cap, index_head_dim]: the index keys
    groups: u64 = 0, // int64 [cap]: the new latents' groups
    gpos: u64 = 0, // int64 [cap]: their positions (group * ratio)
    raw_idx: u64 = 0, // int64 [RAW]
    iq: u64 = 0, // bf16 [cap, index_heads * index_head_dim]
    iq4: u64 = 0, // bf16 [cap, index_heads * index_head_dim]: fp4_qd's bytes
    wl: u64 = 0, // fp32 [cap, index_heads]
    iw: u64 = 0, // bf16 [cap, index_heads]: the heads' weights
    vis: u64 = 0, // int64 [cap]: compressed entries a row sees
    vis_blk: u64 = 0, // int64 [cap]: an indexer row block's vis when its view of vis is not 16-byte aligned
    keys: u64 = 0, // int64 [rows of a block, n_comp]: at most key_elems
    score: u64 = 0, // fp32 [rows of a block, n_comp]: the candidate pool's layers' index scores
    tmax: u64 = 0, // int64 [rows of a block, cdiv(n_comp, 64)]
    cidx: u64 = 0, // int64 [cap, index_topk]: the selected latents
    max_comp: usize = 0,
    // the candidate pool past candidate_blocks blocks (model.py _candidates, apply_candidates): the chunk's block mask
    // (u8 [cap, pool_ms]), a row block's block maxima (fp32) and their top blocks (int64 [rows, candidate_blocks]), a
    // row's every_vis (no mask); the layers before the candidate source's pruned selection (tpos, cand: up to
    // pruned_rows rows)
    pool: u64 = 0,
    pool_ms: usize = 0,
    bmax: u64 = 0,
    pidx: u64 = 0,
    every: u64 = 0,
    pbufs: tri_index.PrunedBufs = .{ .tpos = 0, .cand = 0, .every = 0 },
    // MoE
    xf: u64, // fp32 [cap, D]
    gate_f: u64, // fp32 [experts, D]
    logits: u64, // fp32 [cap, experts]
    pick: u64, // int32 [cap, slots]
    wts: u64, // fp32 [cap, slots]
    // a block whose shared expert runs alone (weights.Layer.shared; zero when none does): the routed slots' picks and
    // weights (int32 / fp32 [cap, slots - 1]), its gate and up (fp32 [cap, I]) and their activation (bf16 [cap, I])
    pick_r: u64 = 0,
    wts_r: u64 = 0,
    sh_g: u64 = 0,
    sh_u: u64 = 0,
    sh_h: u64 = 0,
    sh_y: u64 = 0, // an edited shared down's rows before their edit (fp32 [cap, D]; zero when no block is edited)
    pm: u64, // fp32 [cap, D]: the MoE partial
    gm: u64, // fp32 [world, cap, D]: its gather (the pending post)
    xs: exl3_experts.Scratch,
    // Model._moe_scratch's decode scratch: windows under 64 rows (a prompt's small chunk, every decode round), one for
    // every layer of the same slots and experts, its epoch carried from call to call
    xsd: exl3_experts.DecodeScratch,
    gl: u64, // fp32 [16, D / 256, experts]: rowmm_gate's chunk sums (chunks of up to 16 rows)
    cidxp: u64 = 0, // int64 [cap, index_topk + 16]: the selection padded with -1 to whole 16-column tiles
    // Engram (zero when no layer has it)
    eb: u64 = 0, // bf16 [cap, cols * engram_head_dim]: the rows read
    ek: u64 = 0, // fp32 [cap, hc * D + D]: their projection, this rank's columns
    ekg: u64 = 0, // fp32 [world, cap, hc * D + D]: its gather
    kv: u64 = 0, // bf16 [cap, hc * D + D]: the ranks' sum
    ws: exl3_prefill.Workspace,
    blas_ws: u64, // cuBLAS workspace
    // the grouped EXL3 linears of decode-sized rows (1..128): rotated rows, split-K partials, each layer's counters
    gxh: u64 = 0, // fp16 [128, the largest group's sum of K]
    gz: u64 = 0, // fp32 [the largest group's split-K partials at 128 rows]
    counters: [640]Counter = undefined,
    n_counters: usize = 0,
    ktop: u64 = 0, // int64 [cap, index_topk]: torch's top-k values for _topk_finish
    // the DSpark taps and the head
    taps: u64 = 0, // bf16 [taps, cap, D]: each tap layer's mean of the streams (Model.forward's taps)
    head_x: u64 = 0, // bf16 [1, D]: collapse_norm of the last row
    head_l: u64 = 0, // fp32 [1, this rank's vocabulary columns]: its logits
    head_g: u64 = 0, // fp32 [world, 1, columns]: their gather (the prompt's logits, rank after rank)
    head_b: u64 = 0, // the first prompt's gathered logits in a pair (head_g holds the second)
    pending: bool = false, // gm holds a MoE gather whose post is not in h yet
    // the last moe()'s router input (what tri_norm.route read): fp32 chunk sums [n, route_kc, E] (rowmm_gate, a
    // decode-sized chunk), else fp32 logits [n, E] (route_kc 0: hipBLAS / cuBLAS, or rowmm2's fallback)
    route_in: u64 = 0,
    route_kc: usize = 0,

    // These tables are private to each ZIP half, even when it borrows indexer scratch.
    upload_cache: ?UploadCache = null,

    const UploadCache = struct {
        const Key = [3]usize; // base/start, count, modulus/ratio

        vis: ?Key = null,
        wlo: ?i64 = null,
        rslot: ?Key = null,
        ring_gather: ?Key = null,
        ring_scatter: ?Key = null,
        raw: ?Key = null,
        groups: ?Key = null,

        // A failed upload (including a partial groups/gpos update) must not leave an old hit.
        fn needsUpload(slot: anytype, key: anytype) bool {
            if (slot.*) |old| if (std.meta.eql(old, key)) return false;
            slot.* = null;
            return true;
        }
    };

    fn resetUploadCache(ch: *Chunk) void {
        if (ch.upload_cache) |*cache| cache.* = .{};
    }

    fn allocRingIndices(ch: *Chunk, a: *Arena, ring_rows: usize) !void {
        ch.ring_idx = try a.take(ring_rows * 8);
        ch.ring_scatter_idx = if (ch.upload_cache != null) try a.take(ring_rows * 8) else ch.ring_idx;
    }

    /// Every buffer for `cap` rows from `a`, the compressed layers' for chunks ending by position `tokens`; the scratch
    /// the served build zeros (or fills with -1) is set the same.
    /// Where the layer writes its attention partial [n, D] and the MoE's (fp32), an Engram layer its projection [n, cols]
    /// and the head its columns: pa, pm, ek, head_l, or on HIP their gathers' own blocks (Engine.sendOf). The gathers
    /// send from the same place.
    pub fn attnOut(ch: *const Chunk, e: *const Engine) u64 {
        return e.sendOf(ch.pa, ch.ga, ch.n * e.c.hidden * 4);
    }
    pub fn moeOut(ch: *const Chunk, e: *const Engine) u64 {
        return e.sendOf(ch.pm, ch.gm, ch.n * e.c.hidden * 4);
    }
    pub fn engramOut(ch: *const Chunk, e: *const Engine, cols: usize) u64 {
        return e.sendOf(ch.ek, ch.ekg, ch.n * cols * 4);
    }
    pub fn headOut(ch: *const Chunk, e: *const Engine) u64 {
        return e.sendOf(ch.head_l, ch.head_g, e.w.head.n * 4);
    }

    pub fn init(e: *const Engine, a: *Arena, cap: usize, tokens: usize) !Chunk {
        return initWithScratch(e, a, cap, tokens, .{});
    }

    /// A nonzero cap is the second half of Model.fillSplit; `first` came from the same engine and arena.
    pub fn initSplitHalf(e: *const Engine, a: *Arena, cap: usize, tokens: usize, first: *const Chunk, share_blas: bool, zip: bool, phase_timer: bool) !?Chunk {
        if (cap == 0) return null;
        const flag = if (std.c.getenv("TF_DS_PREFILL_SHARE_INDEXER")) |v| std.mem.span(v) else null;
        var borrow = ScratchBorrow.split(e, first, share_blas, flag, zip, phase_timer);
        // A and B finish expert combine into private gm before Zip.next. The
        // copy stream never sees xg/xu/xd/z or the prompt GEMM workspace.
        if (e.wide_zip and cap == first.cap and e.shareSplitIndexer("1", zip, phase_timer)) borrow.wide = first;
        return try initWithScratch(e, a, cap, tokens, borrow);
    }

    const ScratchBorrow = struct {
        blas_ws: ?u64 = null,
        indexer: ?*const Chunk = null,
        wide: ?*const Chunk = null,

        fn split(e: *const Engine, first: *const Chunk, share_blas: bool, indexer_flag: ?[]const u8, zip: bool, phase_timer: bool) ScratchBorrow {
            return .{
                // Model opens BLAS on the first half only, regardless of the indexer mode.
                .blas_ws = if (share_blas) first.blas_ws else null,
                .indexer = if (e.shareSplitIndexer(indexer_flag, zip, phase_timer)) first else null,
            };
        }
    };

    fn initWithScratch(e: *const Engine, a: *Arena, cap: usize, tokens: usize, borrow: ScratchBorrow) !Chunk {
        const c = e.c;
        const d = c.hidden;
        const hc = c.hc;
        const l0 = e.w.layers[0];
        const hl = e.heads();
        const hd = c.head_dim;
        const groups = l0.groups;
        const o_lora = l0.wo_a[0].n;
        const ex = l0.experts;
        const sl = e.slots();
        var ch: Chunk = undefined;
        ch.spans = &.{};
        ch.img_rows = 0;
        ch.cap = cap;
        ch.n = 0;
        ch.start = 0;
        ch.pending = false;
        ch.upload_cache = if (std.c.getenv("TF_DS_R3_UPLOAD_CACHE")) |v|
            (if (std.mem.eql(u8, std.mem.span(v), "1")) UploadCache{} else null) else null;
        ch.ids = try a.take(cap * 8);
        ch.pos0 = try a.take(cap * 8);
        ch.pos = ch.pos0;
        ch.h = try a.take(cap * hc * d * 2);
        ch.h_alt = try a.take(cap * hc * d * 2);
        ch.x = try a.take(cap * d * 2);
        ch.part = try a.take(cap * tri_basic.hc_blocks * 32 * 4);
        ch.pre = try a.take(cap * hc * 4);
        ch.pre_a = try a.take(cap * hc * 4);
        ch.pre_f = try a.take(cap * hc * 4);
        ch.post = try a.take(cap * hc * 4);
        ch.comb = try a.take(cap * hc * hc * 4);
        ch.qa = try a.take(cap * l0.wq_a.n * 2);
        ch.y = try a.take(cap * hd * 2);
        ch.qr = try a.take(cap * l0.wq_a.n * 2);
        ch.q = try a.take(cap * hl * hd * 2);
        ch.wsrc = try a.take((c.window - 1 + cap) * hd * 2);
        ch.wlo = try a.take(8);
        ch.o = try a.take(cap * hl * hd * 2);
        ch.u = try a.take(cap * groups * o_lora * 2);
        ch.pa = try a.take(cap * d * 4);
        ch.ga = try a.take(e.world * cap * d * 4);
        ch.neg = try a.take(cap * 8);
        try ch.allocRingIndices(a, c.window + ring_extra);
        ch.rslot = try a.take(ring_extra * 8);
        ch.pm_ = try a.take(ring_extra * hl * tri_attn.attn_splits * 4);
        ch.pl_ = try a.take(ring_extra * hl * tri_attn.attn_splits * 4);
        ch.po_ = try a.take(ring_extra * hl * tri_attn.attn_splits * hd * 4);
        ch.invalid = try a.take(4);
        ch.xf = try a.take(cap * d * 4);
        ch.gate_f = try a.take(c.experts * d * 4);
        ch.logits = try a.take(cap * c.experts * 4);
        ch.pick = try a.take(cap * sl * 4);
        ch.wts = try a.take(cap * sl * 4);
        ch.pick_r = 0;
        ch.wts_r = 0;
        ch.sh_g = 0;
        ch.sh_u = 0;
        ch.sh_h = 0;
        ch.sh_y = 0;
        for (e.w.layers) |lay| {
            const sh = lay.shared orelse continue;
            ch.pick_r = try a.take(cap * (sl - 1) * 4);
            ch.wts_r = try a.take(cap * (sl - 1) * 4);
            ch.sh_g = try a.take(cap * sh.w1.n * 4);
            ch.sh_u = try a.take(cap * sh.w3.n * 4);
            ch.sh_h = try a.take(cap * sh.w1.n * 2);
            break;
        }
        for (e.w.layers) |lay| if (lay.shared) |sh| if (sh.edit != null) {
            ch.sh_y = try a.take(cap * d * 4);
            break;
        };
        ch.pick_vl = try a.take(cap * sl * 4);
        ch.wts_vl = try a.take(cap * sl * 4);
        ch.pm = try a.take(cap * d * 4);
        ch.gm = try a.take(e.world * cap * d * 4);
        // compressed layers: the smallest ratio sets the most compressed entries a row can see
        var min_ratio: usize = 0;
        for (e.w.layers) |lay| {
            if (lay.ratio != 0 and (min_ratio == 0 or lay.ratio < min_ratio)) min_ratio = lay.ratio;
        }
        if (min_ratio != 0) {
            const ih = c.index_heads * c.index_head_dim;
            ch.max_comp = tokens / min_ratio;
            ch.kvc = try a.take(cap * c.head_dim * 4);
            ch.scc = try a.take(cap * c.head_dim * 4);
            ch.lat = try a.take(cap * c.head_dim * 2);
            ch.lat2 = try a.take(cap * c.head_dim * 2);
            ch.ik = try a.take(cap * c.index_head_dim * 2);
            ch.groups = try a.take(cap * 8);
            ch.gpos = try a.take(cap * 8);
            ch.raw_idx = try a.take(raw_rows * 8);
            ch.iq = try a.take(cap * ih * 2);
            ch.iq4 = try a.take(cap * ih * 2);
            ch.wl = try a.take(cap * c.index_heads * 4);
            ch.iw = try a.take(cap * c.index_heads * 2);
            ch.vis = try a.take(cap * 8);
            ch.vis_blk = try a.take(cap * 8);
            try ch.allocIndexerScratch(a, c, borrow.indexer);
            {
                const ev = try std.heap.page_allocator.alloc(i64, cap);
                defer std.heap.page_allocator.free(ev);
                @memset(ev, tri_index.every_vis);
                try upload(e, ch.every, ev.ptr, cap * 8);
                try e.s.synchronize(); // (the host copy is freed next)
            }
        }
        for (e.w.layers) |lay| {
            const ew = lay.engram_wkv orelse continue;
            const en = if (two2d(e)) |t| t.engramWidth() else ew.n; // the summed projection's width (2D: both pairs')
            ch.eb = try a.take(cap * ew.k * 2);
            ch.ek = try a.take(cap * ew.n * 4);
            ch.ekg = try a.take(e.world * cap * en * 4);
            ch.kv = try a.take(cap * en * 2);
            break;
        }
        const sz = exl3_experts.Scratch.sizes(cap, sl, ex.dims, ex.width, ex.count);
        var xs: exl3_experts.Scratch = undefined;
        xs.rows = cap;
        xs.slots = sl;
        inline for (.{ "xg", "xu", "xd", "z", "no_y", "ids", "count", "counts", "members", "work_gu", "work_d", "order", "jobs", "meta" }, 0..) |f, j| {
            // Only the four large write-before-read arrays; keep all metadata
            // (including grouped fallback counters and members) half-local.
            @field(xs, f) = if (j < 4 and borrow.wide != null) @field(borrow.wide.?.xs, f) else try a.take(sz[j]);
        }
        ch.xs = xs;
        ch.xsd = try decodeScratch(e, a, ex, sl);
        ch.gl = try a.take(16 * (d / 256) * c.experts * 4);
        // prefill.Workspace: the largest prompt GEMM's rotated input and W_q (fp16) over every layer, and the Hadamard
        var max_xk: usize = 0;
        var max_kn: usize = 0;
        for (e.w.layers) |lay| {
            var ls: [16]?weights.Linear = @splat(null);
            ls[0] = lay.wq_a;
            ls[1] = lay.wkv;
            ls[2] = lay.wq_b;
            ls[3] = lay.wo_b;
            for (lay.wo_a[0..lay.groups], 0..) |wo, g| ls[4 + g] = wo;
            ls[8] = lay.comp_wkv;
            ls[9] = lay.comp_wgate;
            ls[10] = lay.idx_wq_b;
            ls[11] = lay.idx_wk;
            ls[12] = lay.engram_wkv;
            if (lay.shared) |sh| {
                ls[13] = sh.w1;
                ls[14] = sh.w3;
                ls[15] = sh.w2; // an edited block's EXL3 down (a dense one is skipped below)
            }
            for (ls) |ol| {
                const l = ol orelse continue;
                if (l.dense != 0) continue; // GEMV and hipBLAS read dense weights directly
                max_xk = @max(max_xk, l.k);
                max_kn = @max(max_kn, @as(usize, l.k) * l.n);
            }
            if (e.pf.rot_in_batch != null) {
                var input_k = @as(usize, lay.wq_a.k) + lay.wkv.k;
                if (lay.comp_wkv) |kv| if (lay.comp_wgate) |gate| {
                    input_k += @as(usize, kv.k) + gate.k;
                };
                var output_k: usize = 0;
                for (lay.wo_a[0..lay.groups]) |wo| output_k += wo.k;
                const query_k = @as(usize, lay.wq_b.k) + if (lay.idx_wq_b) |iq| iq.k else 0;
                max_xk = @max(max_xk, input_k, output_k, query_k);
            }
        }
        ch.ws = if (borrow.wide) |other| other.ws else .{ .xh = try a.take(cap * max_xk * 2), .w = try a.take(max_kn * 2), .h = try a.take(128 * 128 * 2) };
        ch.blas_ws = try takeBlasWorkspace(a, borrow.blas_ws);
        // grouped linears: every layer's counters (int32 [8 N / 128], zeros, left zero by each launch), the largest
        // group's rotated rows and partials at 128 rows
        var max_gk: usize = 0;
        var max_gz: usize = 0;
        ch.n_counters = 0;
        for (e.w.layers) |lay| try layerLinears(e, &ch, a, lay, &max_gk, &max_gz);
        {
            // the head: one row through its own group
            const l = e.w.head;
            try addLinear(e, &ch, a, l, &max_gk, &max_gz);
            ch.head_x = try a.take(d * 2);
            ch.head_l = try a.take(l.n * 4);
            const hn = if (two2d(e)) |t| t.hw[0] + t.hw[1] else l.n; // a rank's vocabulary half (2D: both pairs' parts)
            ch.head_g = try a.take(e.world * hn * 4);
            ch.head_b = 0;
        }
        if (e.w.dspark) |ds| {
            // the drafter (draft.zig): its stages' linears as a layer's, main_proj, and the stages' wkv as one group
            // (Drafter.stage_kv)
            var kv_k: usize = 0;
            var kv: [8]weights.Linear = undefined;
            if (ds.blocks.len > kv.len) return error.TooManyStages;
            for (ds.blocks, 0..) |lay, j| {
                try layerLinears(e, &ch, a, lay, &max_gk, &max_gz);
                kv[j] = lay.wkv;
                kv_k += lay.wkv.k;
            }
            max_gk = @max(max_gk, kv_k);
            max_gz = @max(max_gz, exl3_linear.zFloats(kv[0..ds.blocks.len], 128));
            try addLinear(e, &ch, a, ds.main_proj, &max_gk, &max_gz);
        }
        ch.taps = try a.take(@max(c.dspark_taps.slice().len, 1) * cap * d * 2);
        ch.gxh = try a.take(128 * max_gk * 2);
        ch.gz = try a.take(@max(max_gz, 1) * 4);
        // the scratch as experts.py makes it: zeros, the member lists -1
        for ([_]u64{ xs.xg, xs.xu, xs.xd, xs.z, xs.no_y, xs.ids, xs.count, xs.counts }, [_]usize{ sz[0], sz[1], sz[2], sz[3], sz[4], sz[5], sz[6], sz[7] }, 0..) |p, n, j| {
            if (j >= 4 or borrow.wide == null) try fill(e, p, 0, n);
        }
        try fill32(e, xs.members, 0xffffffff, sz[8] / 4);
        try fill(e, ch.neg, 0xff, cap * 8);
        if (borrow.wide == null) {
            var had: [128 * 128]u16 = undefined;
            exl3_prefill.hadamard(&had);
            try upload(e, ch.ws.h, &had, had.len * 2);
        }
        return ch;
    }

    /// Reuse only row-block indexer temporaries; attention, other layers and collectives retain private storage.
    fn allocIndexerScratch(ch: *Chunk, a: *Arena, c: *const Config, first: ?*const Chunk) !void {
        const cap = ch.cap;
        const donor = if (first) |f| if (f.cap == cap and f.max_comp == ch.max_comp) f else null else null;
        // The indexer's row blocks keep rows * n_comp under 2^24 (model.py rb), so their keys under key_elems.
        const ke: usize = @min(cap * ch.max_comp, key_elems);
        ch.keys = if (donor) |f| f.keys else try a.take(ke * 8);
        ch.score = if (donor) |f| f.score else try a.take(ke * 4);
        ch.tmax = if (donor) |f| f.tmax else try a.take((ke / tri_index.tile + cap) * 8);
        ch.cidx = try a.take(cap * c.index_topk * 8);
        ch.ktop = try a.take(cap * c.index_topk * 8);
        ch.cidxp = try a.take(cap * (c.index_topk + 16) * 8);
        // the pool: only past candidate_blocks blocks, so a row block holds at most key_elems / 2048 rows there
        const cb = c.candidate_block;
        ch.pool_ms = (ch.max_comp + cb - 1) / cb;
        ch.pool = 0;
        ch.bmax = 0;
        ch.pidx = 0;
        if (ch.pool_ms > c.candidate_blocks) {
            ch.pool = try a.take(cap * ch.pool_ms);
            ch.bmax = try a.take(@max(16 * ch.pool_ms, key_elems / cb + cap) * 4);
            ch.pidx = try a.take(cap * c.candidate_blocks * 8);
        }
        ch.every = try a.take(cap * 8);
        ch.pbufs = .{ .tpos = 0, .cand = 0, .every = 0 };
        if (tri_index.prunes(ch.max_comp, c.index_topk)) {
            ch.pbufs = .{
                .tpos = if (donor) |f| f.pbufs.tpos else try a.take(pruned_rows * c.index_topk * 8),
                .cand = if (donor) |f| f.pbufs.cand else try a.take(pruned_rows * c.index_topk * tri_index.tile * 8),
                .every = ch.every,
            };
        }
    }
};

/// TF_DS_SPLIT_BLAS_WS: unset or "0" keeps both allocations; "1" reuses the first half's workspace.
pub fn splitBlasWorkspaceSetting(v: ?[]const u8) error{BadSetting}!bool {
    const s = v orelse return false;
    if (std.mem.eql(u8, s, "0")) return false;
    if (std.mem.eql(u8, s, "1")) return true;
    return error.BadSetting;
}

fn takeBlasWorkspace(a: *Arena, first_blas_ws: ?u64) !u64 {
    return first_blas_ws orelse try a.take(blas.Blas.workspace_bytes);
}

test "split prefill BLAS workspace is shared only on opt-in" {
    try std.testing.expectError(error.BadSetting, splitBlasWorkspaceSetting(""));
    try std.testing.expectError(error.BadSetting, splitBlasWorkspaceSetting("2"));
    try std.testing.expectError(error.BadSetting, splitBlasWorkspaceSetting("true"));
    const bytes = 32 << 20;
    const driver: gpu.Driver = undefined;
    for ([_]?[]const u8{ null, "0", "1" }, [_]bool{ false, false, true }) |setting, shared| {
        // A reserved block's metadata is enough to exercise Arena.take without a GPU allocation.
        var a: Arena = .{ .d = &driver, .n = 1, .cur = 0, .reserved = 2 * bytes };
        a.blocks[0] = .{ .d = &driver, .ptr = 256, .len = a.reserved };
        const first = try takeBlasWorkspace(&a, null);
        try std.testing.expectEqual(@as(u64, 256), first);
        try std.testing.expectEqual(@as(usize, bytes), a.used);
        const reuse = try splitBlasWorkspaceSetting(setting);
        const second = try takeBlasWorkspace(&a, if (reuse) first else null);
        try std.testing.expectEqual(if (shared) first else first + bytes, second);
        try std.testing.expectEqual(@as(usize, if (shared) bytes else 2 * bytes), a.used);
    }
}

/// A layer's linears in the chunk's grouped-linear sizes (its attention input group, its wo_a group, each alone at 128
/// rows) and each one's split-K counters (Chunk.init).
fn layerLinears(e: *const Engine, ch: *Chunk, a: *Arena, lay: weights.Layer, max_gk: *usize, max_gz: *usize) !void {
    const in_group = [_]weights.Linear{ lay.wq_a, lay.wkv };
    max_gk.* = @max(max_gk.*, lay.wq_a.k + lay.wkv.k);
    max_gz.* = @max(max_gz.*, exl3_linear.zFloats(&in_group, 128));
    var wo_k: usize = 0;
    for (lay.wo_a[0..lay.groups]) |wo| wo_k += wo.k;
    max_gk.* = @max(max_gk.*, wo_k);
    max_gz.* = @max(max_gz.*, exl3_linear.zFloats(lay.wo_a[0..lay.groups], 128));
    var ls: [16]?weights.Linear = @splat(null);
    ls[0] = lay.wq_a;
    ls[1] = lay.wkv;
    ls[2] = lay.wq_b;
    ls[3] = lay.wo_b;
    for (lay.wo_a[0..lay.groups], 0..) |wo, g| ls[4 + g] = wo;
    ls[8] = lay.comp_wkv;
    ls[9] = lay.comp_wgate;
    ls[10] = lay.idx_wq_b;
    ls[11] = lay.idx_wk;
    ls[12] = lay.engram_wkv;
    if (lay.shared) |sh| {
        // the shared expert alone: gate and up as one group
        const g = [_]weights.Linear{ sh.w1, sh.w3 };
        max_gk.* = @max(max_gk.*, sh.w1.k + sh.w3.k);
        max_gz.* = @max(max_gz.*, exl3_linear.zFloats(&g, 128));
        ls[13] = sh.w1;
        ls[14] = sh.w3;
        ls[15] = sh.w2; // an edited block's EXL3 down (addLinear skips a dense one)
    }
    for (ls) |ol| {
        const l = ol orelse continue;
        try addLinear(e, ch, a, l, max_gk, max_gz);
    }
}

/// One linear alone at 128 rows in the chunk's grouped-linear sizes, and its split-K counters (int32 [8 N / 128], zeros,
/// left zero by each launch).
fn addLinear(e: *const Engine, ch: *Chunk, a: *Arena, l: weights.Linear, max_gk: *usize, max_gz: *usize) !void {
    if (l.dense != 0) return; // dense.zig's: no rotated rows, no split-K counters
    max_gk.* = @max(max_gk.*, l.k);
    max_gz.* = @max(max_gz.*, exl3_linear.zFloats(&[_]weights.Linear{l}, 128));
    if (ch.n_counters == ch.counters.len) return error.TooManyLinears;
    const bytes = 8 * (l.n / 128) * 4;
    const ptr = try a.take(bytes);
    try fill(e, ptr, 0, bytes);
    ch.counters[ch.n_counters] = .{ .words = l.words, .ptr = ptr };
    ch.n_counters += 1;
}

/// Model._moe_scratch's decode scratch: experts.py Scratch(rows=max(n, 64), prompt=False), zeros but its member lists'
/// -1 (made at the first window under 64 rows and never replaced).
pub fn decodeScratch(e: *const Engine, a: *Arena, ex: weights.Experts, slots: usize) !exl3_experts.DecodeScratch {
    const rows = exl3_experts.exact_rows;
    const sz = if (two2d(e) != null) try exl3_experts2d.decodeSizes(rows, slots, ex) else try exl3_experts.DecodeScratch.sizes(rows, slots, ex.dims, ex.width, ex.count); // 2D: this node's widths
    var sc: exl3_experts.DecodeScratch = undefined;
    sc.rows = rows;
    sc.slots = slots;
    inline for (.{ "xg", "xu", "xd", "z", "y", "cnt_gu", "cnt_d", "epoch", "ready", "ready_cnt", "ids", "count", "members" }, 0..) |f, j| {
        const ptr = try a.take(sz[j]);
        @field(sc, f) = ptr;
        if (j == 12) try fill32(e, ptr, 0xffffffff, sz[j] / 4) else try fill(e, ptr, 0, sz[j]);
    }
    return sc;
}

/// Host bytes to the device in the stream's order (the stream is non-blocking: the legacy stream's synchronous copies
/// would not wait for its kernels). Pageable host memory is staged before the call returns: by CUDA itself, or on HIP
/// through the engine's pinned ring (gpu.Staging), so callers pass stack arrays.
pub fn upload(e: *const Engine, dst: u64, src: *const anyopaque, bytes: usize) !void {
    const b = @as([*]const u8, @ptrCast(src))[0..bytes];
    if (e.staging) |st| return st.upload(e.s, dst, b);
    if (gpu.backend != .cuda) return error.NoStaging;
    try gpu.uploadPinned(e.d, e.s, dst, b);
}

/// cuMemsetD8 in the stream's order.
pub fn fill(e: *const Engine, dst: u64, value: u8, bytes: usize) !void {
    try gpu.fill8Async(e.d, e.s.handle, dst, value, bytes);
}

/// cuMemsetD32 in the stream's order.
fn fill32(e: *const Engine, dst: u64, value: u32, words: usize) !void {
    try gpu.fill32Async(e.d, e.s.handle, dst, value, words);
}

/// A layer's split-K counters (Exl3Linear.counters) by its trellis words.
pub const Counter = struct { words: u64, ptr: u64 };

pub fn counterOf(ch: *const Chunk, l: weights.Linear) !u64 {
    for (ch.counters[0..ch.n_counters]) |c| if (c.words == l.words) return c.ptr;
    return error.NoCounters;
}

/// Exl3Group(ls) on m (1..128) rows (linear.py): one rot_many launch rotating every layer's input rows xs[i] (bf16,
/// row stride ldxs[i]) into the group's buffer, then a glinear launch for each (bits, warps) set, outputs into outs[i]
/// (row stride ldos[i], dtype types[i]); programmatic dependent launches, split-K partials dropped from L2 (the served
/// TF_EXL3_PDL and TF_EXL3_L2_DISCARD).
pub fn grouped(e: *const Engine, ch: *const Chunk, m: usize, ls: []const weights.Linear, xs: []const u64, ldxs: []const usize, outs: []const u64, ldos: []const usize, types: []const exl3_linear.DType) !void {
    if (m == 0 or m > 128 or ls.len > 8) return error.NotADecodeWindow;
    var calls: [8]exl3_linear.Call = undefined;
    var off: usize = 0;
    var count: usize = 0;
    for (ls, 0..) |l, i| {
        if (l.dense != 0) {
            const out: dense.Output = switch (types[i]) {
                .bf16 => .bf16,
                .f32 => .f32,
                .f16 => return error.UnsupportedDType,
            };
            try dense.gemv(e.dk orelse return error.NoDenseKernels, e.s, l, xs[i], ldxs[i], outs[i], ldos[i], m, out);
            continue;
        }
        calls[count] = .{ .layer = l, .x = xs[i], .ldx = @intCast(ldxs[i]), .x_dtype = .bf16, .xh = ch.gxh + off * 2, .y = outs[i], .ldy = @intCast(ldos[i]), .y_dtype = types[i], .counters = try counterOf(ch, l) };
        count += 1;
        off += m * l.k;
    }
    if (count == 0) return;
    try exl3_linear.rotMany(e.lin, e.s, calls[0..count], m, true);
    try exl3_linear.glinear(e.lin, e.s, calls[0..count], m, ch.gz, true, true);
}

/// Exl3Group.rotated on m rows already rotated into each call's xh (a kernel that folds the rotation in wrote them):
/// the glinear launches alone, each call's counters and folds as given.
pub fn groupedRotated(e: *const Engine, ch: *const Chunk, m: usize, calls: []exl3_linear.Call) !void {
    try prepareGroupedRotated(ch, m, calls);
    try exl3_linear.glinear(e.lin, e.s, calls, m, ch.gz, true, true);
}

/// Same producer and scratch as groupedRotated, selected only by the target round.
pub fn groupedRotatedVerify(e: *const Engine, ch: *const Chunk, m: usize, calls: []exl3_linear.Call) !void {
    try prepareGroupedRotated(ch, m, calls);
    try exl3_linear.glinearVerify(e.lin, e.s, calls, m, ch.gz, e.dense_verify);
}

fn prepareGroupedRotated(ch: *const Chunk, m: usize, calls: []exl3_linear.Call) !void {
    if (m == 0 or m > 128 or calls.len > exl3_linear.gmax) return error.NotADecodeWindow;
    for (calls) |*c| c.counters = try counterOf(ch, c.layer);
}

/// The pool's compressed-attention caches (model.py PoolCache: comp, index_k, comp_raw), by kv-source layer: the
/// compressed latents as packed FP4 (codes [rows, head_dim / 2], E8M0 scales [rows, head_dim / 16]), the index keys
/// (codes [rows, index_head_dim / 2], scales [rows, index_head_dim / 32], 127 when unwritten) over `cap` positions of
/// streams' extents (rows = cap / ratio + 2), and, at ratio 2, each slot's positional store of the compressor's raw kv
/// and scores (fp32 [RAW, head_dim] each, `slots` of them). One stream's caches (SeqCache) are a view.
pub const Caches = struct {
    comp_codes: [64]u64 = @splat(0),
    comp_scales: [64]u64 = @splat(0),
    idx_codes: [64]u64 = @splat(0),
    idx_scales: [64]u64 = @splat(0),
    raw_kv: [64]u64 = @splat(0),
    raw_score: [64]u64 = @splat(0),
    cap: usize = 0, // positions
    slots: usize = 1, // the positional stores' slots

    pub fn init(e: *const Engine, a: *Arena, cap: usize, slots: usize) !Caches {
        const c = e.c;
        var cs: Caches = .{ .cap = cap, .slots = slots };
        for (e.w.layers, 0..) |lay, i| {
            if (lay.comp_wkv == null) continue;
            const r: usize = lay.ratio;
            const rows = cap / r + 2;
            cs.comp_codes[i] = try a.take(rows * c.head_dim / 2);
            cs.comp_scales[i] = try a.take(rows * c.head_dim / 16);
            if (lay.idx_wk != null) {
                cs.idx_codes[i] = try a.take(rows * c.index_head_dim / 2);
                cs.idx_scales[i] = try a.take(rows * c.index_head_dim / 32);
            }
            if (r > 1) {
                cs.raw_kv[i] = try a.take(slots * raw_rows * c.head_dim * 4);
                cs.raw_score[i] = try a.take(slots * raw_rows * c.head_dim * 4);
            }
        }
        try cs.clear(e);
        return cs;
    }

    /// A new pool's caches, as PoolCache makes them: zeros, the index keys' E8M0 scales 127 (1.0).
    pub fn clear(cs: *const Caches, e: *const Engine) !void {
        const c = e.c;
        for (e.w.layers, 0..) |lay, i| {
            if (lay.comp_wkv == null) continue;
            const r: usize = lay.ratio;
            const rows = cs.cap / r + 2;
            try fill(e, cs.comp_codes[i], 0, rows * c.head_dim / 2);
            try fill(e, cs.comp_scales[i], 0, rows * c.head_dim / 16);
            if (lay.idx_wk != null) {
                try fill(e, cs.idx_codes[i], 0, rows * c.index_head_dim / 2);
                try fill(e, cs.idx_scales[i], 127, rows * c.index_head_dim / 32);
            }
            if (r > 1) {
                try fill(e, cs.raw_kv[i], 0, cs.slots * raw_rows * c.head_dim * 4);
                try fill(e, cs.raw_score[i], 0, cs.slots * raw_rows * c.head_dim * 4);
            }
        }
    }

    /// The stream in pool slot `slot` with its extent from position `base` (MultiDecoder: pool_view): its compressed
    /// rows from base / ratio, its slot's positional stores (one slot's view: its prompt chunks read positions from 0).
    pub fn view(cs: *const Caches, e: *const Engine, slot: usize, base: usize) !Caches {
        const c = e.c;
        if (slot >= cs.slots or base >= cs.cap) return error.BadView;
        var v = cs.*;
        v.slots = 1;
        v.cap = cs.cap - base;
        for (e.w.layers, 0..) |lay, i| {
            if (lay.comp_wkv == null) continue;
            const r: usize = lay.ratio;
            if (base % r != 0) return error.BadView;
            const g = base / r;
            v.comp_codes[i] += g * c.head_dim / 2;
            v.comp_scales[i] += g * c.head_dim / 16;
            if (lay.idx_wk != null) {
                v.idx_codes[i] += g * c.index_head_dim / 2;
                v.idx_scales[i] += g * c.index_head_dim / 32;
            }
            if (r > 1) {
                v.raw_kv[i] += slot * raw_rows * c.head_dim * 4;
                v.raw_score[i] += slot * raw_rows * c.head_dim * 4;
            }
        }
        return v;
    }
};

/// What one forward carries from layer to layer (model.py _forward_k's `shared`): the latest kv-source layer, and the
/// latest indexer's selection (in the chunk's cidx, kk a row).
pub const Shared = struct { kv_layer: ?usize = null, kk: ?usize = null, pool: bool = false };

/// The chunk's rows: token ids at positions start .., their streams h [n, hc, D] (every stream the token's embedding
/// row) and pre [n, hc] = (1, 0, 0, 0): embed_init, the bytes of forward()'s embedding rows expanded over the streams.
pub fn begin(e: *const Engine, ch: *Chunk, ids: []const i64, start: usize, host_pos: []i64) !void {
    const n = ids.len;
    if (n > ch.cap or host_pos.len < n) return error.ChunkTooLong;
    ch.n = n;
    ch.start = start;
    ch.pending = false;
    ch.resetUploadCache();
    for (host_pos[0..n], 0..) |*p, i| p.* = @intCast(start + i);
    try upload(e, ch.ids, ids.ptr, n * 8);
    ch.pos = ch.pos0;
    try upload(e, ch.pos, host_pos.ptr, n * 8);
    try e.embed(ch.ids, ch.h, ch.pre, n, ch.invalid, .at(.prompt_embed, 0));
}

/// Embed [A, B] together. Segment kernels both start at zero and share the same aligned position table.
pub fn beginMerged(e: *const Engine, ch: *Chunk, ids: []const i64, n: usize, host_pos: []i64) !void {
    ch.n = 2 * n;
    ch.start = 0;
    ch.pending = false;
    ch.resetUploadCache();
    for (host_pos[0..n], 0..) |*p, i| p.* = @intCast(i);
    try upload(e, ch.ids, ids.ptr, ids.len * 8);
    ch.pos = ch.pos0;
    try upload(e, ch.pos, host_pos.ptr, n * 8);
    try e.embed(ch.ids, ch.h, ch.pre, ch.n, ch.invalid, .at(.prompt_embed, 0));
}

/// View a segment of the mixed input; only the selection and candidate mask survive into later attention layers.
/// Other scratch (including the aligned positional uploads) can be reused on this one FIFO stream.
pub fn placeSegment(e: *const Engine, ch: *const Chunk, seg: *Chunk, i: usize) void {
    const r = i * seg.n;
    seg.x = ch.x + r * e.c.hidden * 2;
    seg.cidx = ch.cidx + r * e.c.index_topk * 8;
    seg.pool = if (ch.pool != 0) ch.pool + r * ch.pool_ms else 0;
}

/// A segment's collective lays out [rank, n, D]. The shared HC mixes need [rank, 2n, D].
pub fn placeGather(e: *const Engine, n: usize, i: usize, src: u64, dst: u64) !void {
    const bytes = n * e.c.hidden * 4;
    for (0..e.world) |q| {
        try gpu.copyD2DAsync(e.d, e.s.handle, dst + (2 * q + i) * bytes, src + q * bytes, bytes);
    }
}

/// merge_image_embeddings on the chunk: each span row's embedding (in every one of the hc streams) replaced by its
/// image row (the delimiters' learned rows and the aligner's), before the first layer.
pub fn embedSpans(e: *const Engine, ch: *Chunk) !void {
    const c = e.c;
    const row = c.hidden * 2;
    for (ch.spans) |sp| {
        const o = overlap(sp, ch.start, ch.n) orelse continue;
        const src = ch.img_rows + sp.rowOf(ch.start + o[0]) * row;
        for (0..c.hc) |s| try e.ops.copyRows(e.s, src, row, ch.h + (o[0] * c.hc + s) * row, c.hc * row, row, o[1] - o[0]);
    }
}

/// The streams' second buffer becomes the streams (hc_pre_pf wrote the posted ones there) and the old one the spare.
fn swapStreams(ch: *Chunk, src: u64) void {
    std.debug.assert(src == ch.h_alt);
    ch.h_alt = ch.h;
    ch.h = src;
}

/// Layer `li`'s attention mixes: x = RMSNorm of the streams mixed by pre, pre_a / post / comb from their own mixes;
/// with a pending MoE gather, hc_pre_pf posts it into the streams first.
pub fn attnMixes(e: *const Engine, ch: *Chunk, li: usize) !void {
    const lay = e.w.layers[li];
    const c = e.c;
    if (ch.pending) {
        const src = try tri_hc.hcPrePf(e.t, ch.h, lay.hc_attn[0], lay.hc_attn[1], lay.hc_attn[2], ch.pre, lay.attn_norm, c.eps, c.hc_eps, c.hc_iters, ch.x, ch.pre_a, ch.post, ch.comb, ch.part, .{ .gathered = ch.gm, .world = e.world, .h_out = ch.h_alt }, ch.n, c.hidden);
        swapStreams(ch, src);
        ch.pending = false;
    } else {
        try tri_basic.hcPre(e.t, ch.h, lay.hc_attn[0], lay.hc_attn[1], lay.hc_attn[2], ch.pre, lay.attn_norm, c.eps, c.hc_eps, c.hc_iters, ch.x, ch.pre_a, ch.post, ch.comb, ch.part, ch.n, c.hidden);
    }
}

/// mm(layer, x, out_dtype) of m rows: the prompt GEMM beyond 128 rows, the layer's own group (GROUPED) up to 128.
fn mmRows(e: *const Engine, ch: *const Chunk, m: usize, l: weights.Linear, x: u64, ldx: usize, out: u64, out_type: tri_markov.OutType, os: usize) !void {
    if (l.dense != 0) {
        // Mixed FP16 weights and bf16 inputs cannot use the all-bf16 hipBLAS path.
        if (l.fp16 or out_type == .bf16)
            return dense.gemv(e.dk orelse return error.NoDenseKernels, e.s, l, x, ldx, out, os, m, if (out_type == .bf16) .bf16 else .f32);
        return dense.gemm(e.blas, l, x, ldx, out, os, m, false);
    }
    if (m > 128) return exl3_prefill.matmul(e.pf, e.t, ch.ws, l, x, .bf16, ldx, out, out_type, os, m);
    const dt: exl3_linear.DType = switch (out_type) {
        .bf16 => .bf16,
        .fp32 => .f32,
    };
    try grouped(e, ch, m, &.{l}, &.{x}, &.{ldx}, &.{out}, &.{os}, &.{dt});
}

/// mm of the chunk's rows.
pub fn mm(e: *const Engine, ch: *const Chunk, l: weights.Linear, x: u64, ldx: usize, out: u64, out_type: tri_markov.OutType, os: usize) !void {
    try mmRows(e, ch, ch.n, l, x, ldx, out, out_type, os);
}

/// Batched prompt mm for 2..4 dense EXL3 projections sharing the same row count (> 128).
fn mmBatch(e: *const Engine, ch: *const Chunk, ls: []const weights.Linear, xs: []const u64, ldxs: []const usize, outs: []const u64, out_types: []const tri_markov.OutType, oss: []const usize) !void {
    // A dense edit needs mmRows (hipBLAS), not the EXL3 fallback.
    for (ls) |l| if (l.dense != 0) {
        for (ls, 0..) |item, i| try mm(e, ch, item, xs[i], ldxs[i], outs[i], out_types[i], oss[i]);
        return;
    };
    try exl3_prefill.matmulBatch(e.pf, e.t, ch.ws, ls, xs, .bf16, ldxs, outs, out_types, oss, ch.n);
}

/// TF_DS_REPLAY_FLOOR=1 (model.zig sets it on every rank): a small chunk whose window reaches below the floor reads it
/// by the gather path (off: ring mode, as the served lane reads, the slot's previous request's keys below the floor).
pub var replay_floor = false;

fn uploadModuloIndices(comptime capacity: usize, e: *const Engine, dst: u64, slot: ?*?Chunk.UploadCache.Key, base: usize, len: usize, modulus: usize) !void {
    const key: Chunk.UploadCache.Key = .{ base, len, modulus };
    if (slot) |s| if (!Chunk.UploadCache.needsUpload(s, key)) return;
    var idx: [capacity]i64 = undefined;
    for (0..len) |j| idx[j] = @intCast((base + j) % modulus);
    try upload(e, dst, &idx, len * 8);
    if (slot) |s| s.* = key;
}

/// attention_k: the partial pa [n, D] fp32 of this rank's heads; the chunk's keys go into the layer's window ring
/// (bf16 [window + RING_EXTRA, head_dim]). A compressed layer also attends to its kv source's latents the indexer picks
/// (a kv source first compresses the chunk into them). `floor`: no window key before this position.
pub fn attention(e: *const Engine, ch: *Chunk, cs: *const Caches, sh: *Shared, li: usize, ring: u64, floor: usize, kv_done: bool) !void {
    return attentionImpl(e, ch, cs, sh, li, ring, floor, kv_done, null, replay_floor);
}

/// The caller supplies the active pass's window ring and enables LoRA only on adapted layers.
pub fn attentionLoop(e: *const Engine, ch: *Chunk, cs: *const Caches, sh: *Shared, li: usize, ring: u64, floor: usize, kv_done: bool, lora_on: bool) !void {
    // Bounded replay leaves no pass-local history below the cut, including the first pass and frozen coda.
    return attentionImpl(e, ch, cs, sh, li, ring, floor, kv_done, layerAdapter(e, li, lora_on), replay_floor or e.loop != null);
}

fn attentionImpl(e: *const Engine, ch: *Chunk, cs: *const Caches, sh: *Shared, li: usize, ring: u64, floor: usize, kv_done: bool, lp: ?*const loop_mod.State, respect_floor: bool) !void {
    const lay = e.w.layers[li];
    const c = e.c;
    const n = ch.n;
    const start = ch.start;
    const hd = c.head_dim;
    const rd = c.rope_dim;
    const hl = e.heads();
    // _cs: the layer's RoPE kind (compressed layers rotate by the compressed table) for every rotation it makes
    const rope = if (lay.ratio != 0) e.compressed else e.plain;
    const ring_rows = c.window + ring_extra;
    // ring mode (a chunk of RING_EXTRA rows or fewer): the rows' keys into the ring first, the attention reads the ring.
    // With respect_floor, not when the window reaches below `floor` (the replay's cut: below it the ring holds the slot's
    // previous request's keys): such a chunk reads by the gather path from the floor, as one large chunk's rows would
    const below = floor > start -| (c.window - 1);
    const ring_mode = n <= ring_extra and !(respect_floor and below);
    const one_split = !ring_mode and n <= tri.decode_rows;
    const batch = n > 128 and e.pf.rot_in_batch != null;
    const batch_comp = batch and lay.comp_wkv != null and lay.comp_wgate != null and !kv_done and lay.ratio == 2 and start % 2 == 0;
    if (batch_comp) {
        try mmBatch(e, ch, &.{ lay.wq_a, lay.wkv, lay.comp_wkv.?, lay.comp_wgate.? }, &.{ ch.x, ch.x, ch.x, ch.x }, &.{ c.hidden, c.hidden, c.hidden, c.hidden }, &.{ ch.qa, ch.y, ch.kvc, ch.scc }, &.{ .bf16, .bf16, .fp32, .fp32 }, &.{ lay.wq_a.n, hd, hd, hd });
    } else if (batch) {
        try mmBatch(e, ch, &.{ lay.wq_a, lay.wkv }, &.{ ch.x, ch.x }, &.{ c.hidden, c.hidden }, &.{ ch.qa, ch.y }, &.{ .bf16, .bf16 }, &.{ lay.wq_a.n, hd });
    } else if (n > 128) {
        try mm(e, ch, lay.wq_a, ch.x, c.hidden, ch.qa, .bf16, lay.wq_a.n);
        try mm(e, ch, lay.wkv, ch.x, c.hidden, ch.y, .bf16, hd);
    } else {
        try grouped(e, ch, n, &.{ lay.wq_a, lay.wkv }, &.{ ch.x, ch.x }, &.{ c.hidden, c.hidden }, &.{ ch.qa, ch.y }, &.{ lay.wq_a.n, hd }, &.{ .bf16, .bf16 });
    }
    if (lp) |l| try l.applyWqAWkvLora(e, li, ch.x, ch.qa, ch.y, n);
    try tri_basic.rmsnorm(e.t, ch.qa, lay.wq_a.n, lay.q_norm, ch.qr, lay.wq_a.n, c.eps, n, lay.wq_a.n);
    const iq_done = batch and lay.ratio != 0 and lay.idx_wq_b != null and (start + n) / lay.ratio <= ch.max_comp;
    if (iq_done) {
        const wqb = lay.idx_wq_b.?;
        try mmBatch(e, ch, &.{ lay.wq_b, wqb }, &.{ ch.qr, ch.qr }, &.{ lay.wq_a.n, lay.wq_a.n }, &.{ ch.q, ch.iq }, &.{ .bf16, .bf16 }, &.{ hl * hd, c.index_heads * c.index_head_dim });
    } else try mm(e, ch, lay.wq_b, ch.qr, lay.wq_a.n, ch.q, .bf16, hl * hd);
    if (lp) |l| try l.applyWqBLora(e, li, ch.qr, ch.q, n);
    try tri_norm.ropeHeads(e.t, ch.q, rope.cos, rope.sin, ch.pos, rd, false, n, hl, hd);
    // the window keys: the ring's last window - 1 positions before start, then this chunk's rows
    const lo = @max(floor, start -| (c.window - 1));
    const wsrc_rows = if (ring_mode) ring_rows else start - lo + n;
    const cached = if (ch.upload_cache) |*cache| cache else null;
    if (ring_mode) {
        // kv_norm_rope into ring rows pos % R (and its rows out), the attention's window keys the ring, WLO zero
        try uploadModuloIndices(ring_extra, e, ch.rslot, if (cached) |cache| &cache.rslot else null, start, n, ring_rows);
        try tri_norm.kvNormRope(e.t, ch.y, lay.kv_norm, rope.cos, rope.sin, ch.pos, ring, ring_rows, ch.rslot, c.eps, true, rd, ch.wsrc, n, hd);
    } else if (start > lo) {
        // wsrc[:start - lo] = ring[arange(lo, start) % R]
        if (start - lo > 256) return error.WindowTooLong;
        try uploadModuloIndices(256, e, ch.ring_idx, if (cached) |cache| &cache.ring_gather else null, lo, start - lo, ring_rows);
        try fill(e, ch.invalid, 0, 4);
        try e.ops.gatherRows(e.s, ring, ring_rows, ch.ring_idx, ch.wsrc, hd * 2, start - lo, ch.invalid);
    }
    var lo64: i64 = if (ring_mode) 0 else @intCast(lo);
    if (cached == null or Chunk.UploadCache.needsUpload(&cached.?.wlo, lo64)) {
        try upload(e, ch.wlo, &lo64, 8);
        if (cached) |cache| cache.wlo = lo64;
    }
    const kv = ch.wsrc + (start - lo) * hd * 2;
    // slots -1: the keys go to wsrc only (ring_mode is off); the ring is written after the attention
    if (!ring_mode) try tri_norm.kvNormRope(e.t, ch.y, lay.kv_norm, rope.cos, rope.sin, ch.pos, ring, ring_rows, ch.neg, c.eps, true, rd, kv, n, hd);
    var comp: tri_attn.Comp = .none;
    var n_idx: usize = 0;
    var padded = false;
    if (lay.ratio != 0) {
        const r: usize = lay.ratio;
        if (lay.comp_wkv != null and !kv_done) try kvSourceUpdate(e, ch, cs, sh, li, batch_comp);
        const src = sh.kv_layer orelse return error.NoKvSource;
        const n_comp_end = (start + n) / r;
        // vis = (pos + 1) // ratio: the compressed entries row i may see (host-made: the same integers)
        const key: Chunk.UploadCache.Key = .{ start, n, r };
        if (cached == null or Chunk.UploadCache.needsUpload(&cached.?.vis, key)) {
            var vis_host: [4096]i64 = undefined;
            if (n > vis_host.len) return error.ChunkTooLong;
            for (0..n) |i| vis_host[i] = @intCast((start + i + 1) / r);
            try upload(e, ch.vis, &vis_host, n * 8);
            if (cached) |cache| cache.vis = key;
        }
        if (lay.idx_wq_b) |wqb| try indexer(e, ch, cs, sh, li, wqb, src, n_comp_end, rope, iq_done);
        const kk = sh.kk orelse return error.NoIndexerSelection;
        comp = .{ .fp4 = .{ .codes = cs.comp_codes[src], .scales = cs.comp_scales[src] } };
        n_idx = kk;
        if (kk % 16 != 0 and (n > tri.decode_rows or one_split)) {
            // sparse_attn: a prompt chunk's pick list padded with -1 to whole 16-column tiles (F.pad), read from there
            const kp = (kk + 15) / 16 * 16;
            try fill(e, ch.cidxp, 0xff, n * kp * 8);
            try e.ops.copyRows(e.s, ch.cidx, kk * 8, ch.cidxp, kp * 8, kk * 8, n);
            padded = true;
        }
    }
    try tri_attn.sparseAttn(e.t, .{
        .prompt_fill = true,
        .q = ch.q,
        .out = ch.o,
        .rows = n,
        .h = hl,
        .hd = hd,
        .sink = lay.sink,
        .wsrc = if (ring_mode) ring else ch.wsrc,
        .wsrc_rows = wsrc_rows,
        .wlo = ch.wlo,
        .ring = ring_mode,
        .parts = .{ .pm = ch.pm_, .pl = ch.pl_, .po = ch.po_ },
        .comp = comp,
        .idx = if (n_idx > 0) (if (padded) ch.cidxp else ch.cidx) else 0,
        .n_idx = n_idx,
        .pos = ch.pos,
        .scale = scale(hd),
        .window = c.window,
        .one_split = one_split,
    });
    try tri_norm.ropeHeads(e.t, ch.o, rope.cos, rope.sin, ch.pos, rd, true, n, hl, hd);
    if (li < c.layers / 2) for (&e.cuts) |*cut| {
        if (cut.at > start) try cut.capture(e, start, n, kv, cut.buf + li * e.ringBytes(), ring_rows, hd * 2);
    };
    // ring[pos[-keep:] % R] = kv[-keep:] (ring mode wrote them before the attention)
    const keep: usize = if (ring_mode) 0 else @min(n, ring_rows);
    if (keep > 0) {
        try uploadModuloIndices(256, e, ch.ring_scatter_idx, if (cached) |cache| &cache.ring_scatter else null, start + n - keep, keep, ring_rows);
        try e.ops.scatterRows(e.s, kv + (n - keep) * hd * 2, hd * 2, ch.ring_scatter_idx, ring, hd * 2, hd * 2, keep);
    }
    // wo_a: each group's column block of o read in place, written into its column block of u; then wo_b to fp32
    const groups = lay.groups;
    const gk = hl * hd / groups;
    const uw = groups * lay.wo_a[0].n;
    var col: usize = 0;
    if (n > 128 and !batch) {
        for (lay.wo_a[0..groups], 0..) |wo, g| {
            try mm(e, ch, wo, ch.o + g * gk * 2, hl * hd, ch.u + col * 2, .bf16, uw);
            col += wo.n;
        }
    } else {
        // one group: the column blocks of o read in place, written into u's column blocks
        var xs: [4]u64 = undefined;
        var outs: [4]u64 = undefined;
        for (lay.wo_a[0..groups], 0..) |wo, g| {
            xs[g] = ch.o + g * gk * 2;
            outs[g] = ch.u + col * 2;
            col += wo.n;
        }
        const lds = [_]usize{ hl * hd, hl * hd, hl * hd, hl * hd };
        const oss = [_]usize{ uw, uw, uw, uw };
        if (batch) {
            const ots: [4]tri_markov.OutType = @splat(.bf16);
            try mmBatch(e, ch, lay.wo_a[0..groups], xs[0..groups], lds[0..groups], outs[0..groups], ots[0..groups], oss[0..groups]);
        } else {
            const dts = [_]exl3_linear.DType{ .bf16, .bf16, .bf16, .bf16 };
            try grouped(e, ch, n, lay.wo_a[0..groups], xs[0..groups], lds[0..groups], outs[0..groups], oss[0..groups], dts[0..groups]);
        }
    }
    if (lp) |l| try l.applyWoALora(e, li, ch.o, ch.u, n);
    if (two2d(e)) |t| return t.woB(e, ch, lay); // 2D: the column partner's groups first, then this pair's columns
    try mm(e, ch, lay.wo_b, ch.u, uw, ch.attnOut(e), .fp32, c.hidden);
    if (lp) |l| try l.applyWoBLora(e, li, ch.u, ch.attnOut(e), n);
    // As in decode, edit the rank's complete partial (including LoRA) before the gather.
    if (lay.wo_b_edit) |ed| try dense.edit(e.dk orelse return error.NoDenseKernels, e.s, ed, ch.attnOut(e), c.hidden, ch.attnOut(e), c.hidden, c.hidden, ch.n, false);
}

/// kv_source_update of a kv-source layer on the chunk (no earlier pending row: a chunk starting on a group boundary):
/// _compress's new latents (ratio 1: RMSNorm of the bf16 projection; ratio 2: of the pairs' softmax-weighted kv), its
/// positional store's last RAW rows, then the index keys (RMSNorm of idx_wk's projection, RoPE) and the RoPE'd latents
/// into the caches as FP4 (fp4_store).
fn kvSourceUpdate(e: *const Engine, ch: *Chunk, cs: *const Caches, sh: *Shared, li: usize, done: bool) !void {
    const lay = e.w.layers[li];
    const c = e.c;
    const n = ch.n;
    const start = ch.start;
    const hd = c.head_dim;
    const rd = c.rope_dim;
    const r: usize = lay.ratio;
    const cwkv = lay.comp_wkv.?;
    if (start % r != 0) return notPorted(@src()); // the group's earlier rows from the positional store
    const full = n / r;
    if (r == 1) {
        try mm(e, ch, cwkv, ch.x, c.hidden, ch.lat2, .bf16, hd);
        try e.exact.rmsNorm(e.s, ch.lat2, hd, lay.comp_norm, ch.lat, hd, n, hd, c.eps);
    } else {
        if (r != 2) return notPorted(@src());
        if (!done) {
            if (n > 128 and e.pf.rot_in_batch != null) {
                try mmBatch(e, ch, &.{ cwkv, lay.comp_wgate.? }, &.{ ch.x, ch.x }, &.{ c.hidden, c.hidden }, &.{ ch.kvc, ch.scc }, &.{ .fp32, .fp32 }, &.{ hd, hd });
            } else {
                try mm(e, ch, cwkv, ch.x, c.hidden, ch.kvc, .fp32, hd);
                try mm(e, ch, lay.comp_wgate.?, ch.x, c.hidden, ch.scc, .fp32, hd);
            }
        }
        for (&e.cuts) |*cut| if (cut.at > start) {
            try cut.capture(e, start, n, ch.kvc, cut.raw[li], raw_rows, hd * 4);
            try cut.capture(e, start, n, ch.scc, cut.raw[li] + raw_rows * hd * 4, raw_rows, hd * 4);
        };
        // rk[pw] = kv[-keep:], rs[pw] = score[-keep:]: pw = positions start + n - keep .. % RAW
        const keep: usize = @min(n, raw_rows);
        try uploadModuloIndices(raw_rows, e, ch.raw_idx, if (ch.upload_cache) |*cache| &cache.raw else null, start + n - keep, keep, raw_rows);
        try e.ops.scatterRows(e.s, ch.kvc + (n - keep) * hd * 4, hd * 4, ch.raw_idx, cs.raw_kv[li], hd * 4, hd * 4, keep);
        try e.ops.scatterRows(e.s, ch.scc + (n - keep) * hd * 4, hd * 4, ch.raw_idx, cs.raw_score[li], hd * 4, hd * 4, keep);
        if (full == 0) { // a one-row chunk (a prompt one past a chunk end): its row waits in the store, no new group
            sh.kv_layer = li;
            return;
        }
        try e.exact.compress2(e.s, ch.kvc, ch.scc, ch.lat2, full, hd);
        try e.exact.rmsNorm(e.s, ch.lat2, hd, lay.comp_norm, ch.lat, hd, full, hd, c.eps);
    }
    sh.kv_layer = li;
    // groups first // r .. and their positions group * r (the rotations _rot reads)
    const cached = if (ch.upload_cache) |*cache| cache else null;
    const key: Chunk.UploadCache.Key = .{ start, full, r };
    if (cached == null or Chunk.UploadCache.needsUpload(&cached.?.groups, key)) {
        var g_host: [4096]i64 = undefined;
        var p_host: [4096]i64 = undefined;
        if (full > g_host.len) return error.ChunkTooLong;
        for (0..full) |j| {
            g_host[j] = @intCast(start / r + j);
            p_host[j] = @intCast((start / r + j) * r);
        }
        try upload(e, ch.groups, &g_host, full * 8);
        try upload(e, ch.gpos, &p_host, full * 8);
        if (cached) |cache| cache.groups = key;
    }
    const rot = e.compressed;
    if (lay.idx_wk) |iwk| {
        const id = c.index_head_dim;
        try mmRows(e, ch, full, iwk, ch.lat, hd, ch.lat2, .bf16, id);
        try e.exact.rmsNorm(e.s, ch.lat2, id, lay.idx_k_norm, ch.ik, id, full, id, c.eps);
        try e.exact.rope(e.s, ch.ik, id, id - rd, rot.cos, rot.sin, ch.gpos, full, rd / 2, false);
        // switch "comp": the packed cache's rows in one launch (fp4_store: store_rows' bytes)
        try tri_attn.fp4Store(e.t, ch.ik, id, cs.idx_codes[li], cs.idx_scales[li], ch.groups, full, id, 32, false);
    }
    try e.ops.copyRows(e.s, ch.lat, hd * 2, ch.lat2, hd * 2, hd * 2, full);
    try e.exact.rope(e.s, ch.lat2, hd, hd - rd, rot.cos, rot.sin, ch.gpos, full, rd / 2, false);
    try tri_attn.fp4Store(e.t, ch.lat2, hd, cs.comp_codes[li], cs.comp_scales[li], ch.groups, full, hd, 16, true);
}

/// vis[r0..][0..m] at a 16-byte-aligned address, as the kit's indexer variants take VIS: the view, else a copy.
fn visBlock(e: *const Engine, ch: *const Chunk, r0: usize, m: usize) !u64 {
    const view = ch.vis + r0 * 8;
    if (view % 16 == 0) return view;
    try e.ops.copyRows(e.s, view, m * 8, ch.vis_blk, m * 8, m * 8, 1);
    return ch.vis_blk;
}

/// The indexer of a layer with index queries (switch "prompt_keys", layers before the candidate source): the
/// queries (idx_wq_b of q's latent, RoPE, fp4_qd's bytes), the heads' weights (x.float() @ idx_proj.t() through cuBLAS,
/// or aux.gate_logits from the fp16 weight; to bf16, times idx_dim ** -0.5 * idx_heads ** -0.5), each row's int64 keys
/// of the kv source's index keys and the top-k selection into cidx.
fn indexer(e: *const Engine, ch: *Chunk, cs: *const Caches, sh: *Shared, li: usize, wqb: weights.Linear, src: usize, n_comp_end: usize, rope: Rope, iq_done: bool) !void {
    // Shared split scratch must stay on the compute stream: Ops and Tri consume it here, never the gather stream.
    const lay = e.w.layers[li];
    const c = e.c;
    const n = ch.n;
    const ih = c.index_heads;
    const id = c.index_head_dim;
    if (n_comp_end == 0) { // cidx [n, 0]: no compressed entry yet (a one-token prompt), the attention reads none
        sh.kk = 0;
        return;
    }
    if (n_comp_end > ch.max_comp) return error.ChunkTooLong;
    if (!iq_done) try mm(e, ch, wqb, ch.qr, lay.wq_a.n, ch.iq, .bf16, ih * id);
    try tri_norm.ropeHeads(e.t, ch.iq, rope.cos, rope.sin, ch.pos, c.rope_dim, false, n, ih, id);
    // switch "idx": fp4_qd's bytes in one launch
    try tri_attn.fp4QdP2(e.t, ch.iq, ch.iq4, n * ih * id);
    if (n <= tri.decode_rows) {
        // a decode-sized chunk: the row-invariant matmul of the fp16 projection (rowmm2)
        try tri_norm.rowmm2(e.t, ch.x, c.hidden, lay.idx_proj_h, ch.wl, n, c.hidden, ih);
    } else if (!try tri_norm.gateLogits(e.t, ch.x, lay.idx_proj_h, ch.wl, n, c.hidden, ih)) {
        try e.ops.toF32(e.s, ch.x, ch.xf, n * c.hidden);
        try e.blas.xwT(ch.xf, lay.idx_proj, ch.wl, n, c.hidden, ih);
    }
    try e.exact.bf16Scale(e.s, ch.wl, ch.iw, n * ih, exact.indexScale(id, ih));
    const kk = @min(c.index_topk, n_comp_end);
    // rows in blocks so the [rows, n_comp] keys stay bounded at long contexts
    const raw_rb = @min(n, (@as(usize, 1) << 26) / (4 * @max(n_comp_end, 1)));
    const tiled = if (e.t.aux) |ax| ax.topk_i64_tiles != null else false;
    const rb = @max(16, if (tiled and raw_rb < n) raw_rb & ~@as(usize, 7) else raw_rb);
    if (rb * n_comp_end > key_elems) return error.ChunkTooLong;
    const keyed = li != c.candidate_source and !(c.candidate_source < li) and kk & (kk - 1) == 0;
    const k: tri_index.IndexK = .{ .fp4 = .{ .codes = cs.idx_codes[src], .scales = cs.idx_scales[src] } };
    const torch_topk: tri_index.TopK = .{ .top = ch.ktop, .ctx = @ptrCast(@constCast(e)), .run = torchTopk };
    if (keyed and tri_index.prunes(n_comp_end, kk) and (rb > pruned_rows or ch.pbufs.cand == 0)) return error.ChunkTooLong;
    // the candidate source and the layers after it: fp32 scores, the pool (_candidates at the source, apply_candidates
    // after it), topk_indices and -1 past vis. While every block of the scores fits in the pool (cand_blocks of them)
    // the pool keeps each block with a finite score (the newest pinned: it holds the row's last visible key) and
    // apply_candidates rewrites only scores already -inf: no launch changes a byte. Past it the source's block maxima
    // (the newest block pinned to +inf) pick the pool's cand_blocks blocks (topk_indices: ties to the lower block), the
    // picked blocks with a finite maximum make the chunk's mask, and the later layers' scores outside it become -inf.
    const cb = c.candidate_block;
    const nbk = (n_comp_end + cb - 1) / cb;
    const pooled = !keyed and nbk > c.candidate_blocks;
    if (pooled and (ch.pool == 0 or nbk > ch.pool_ms)) return error.ChunkTooLong;
    const pk = @min(c.candidate_blocks, nbk);
    var r0: usize = 0;
    while (r0 < n) : (r0 += rb) {
        // the block's rows: iq[r0:r1] and wts[r0:r1] as views (their offsets the served pointers'), vis[r0:r1] at a
        // 16-byte-aligned address (visBlock), its selection into cidx[r0:r1]
        const m = @min(n, r0 + rb) - r0;
        const q = ch.iq4 + r0 * ih * id * 2;
        const wb = ch.iw + r0 * ih * 2;
        const vr = try visBlock(e, ch, r0, m);
        const out = ch.cidx + r0 * kk * 8;
        if (keyed) {
            try tri_index.indexScore(e.t, q, k, wb, vr, n_comp_end, ch.keys, null, true, ch.tmax, false, m, ih, id);
            try tri_index.topkSelectPruned(e.t, ch.keys, n_comp_end, ch.tmax, kk, vr, out, ch.pbufs, torch_topk, m, n_comp_end);
        } else {
            try tri_index.indexScore(e.t, q, k, wb, vr, n_comp_end, ch.score, null, false, null, false, m, ih, id);
            const mrows = ch.pool + r0 * ch.pool_ms;
            if (pooled and li == c.candidate_source) {
                try e.ops.blockMax(e.s, ch.score, n_comp_end, n_comp_end, cb, vr, ch.bmax, nbk, m);
                try e.ops.topkIndices(e.s, ch.bmax, nbk, m, nbk, pk, ch.every, ch.pidx);
                try e.ops.poolPick(e.s, ch.bmax, nbk, nbk, ch.pidx, pk, mrows, ch.pool_ms, 0, m);
            } else if (pooled and c.candidate_source < li) {
                if (!sh.pool) return error.NoCandidatePool;
                try e.ops.applyPool(e.s, ch.score, n_comp_end, n_comp_end, cb, mrows, ch.pool_ms, m);
            }
            try e.ops.topkIndices(e.s, ch.score, n_comp_end, m, n_comp_end, kk, vr, out);
        }
    }
    if (pooled and li == c.candidate_source) sh.pool = true;
    sh.kk = kk;
}

/// topk_select's torch step, keys.topk(k).values: the top-k set of the unique int64 keys (ops.topkI64).
pub fn torchTopk(ctx: ?*anyopaque, _: tri.Tri, keys: u64, ks: usize, rows: usize, n: usize, k: usize, top: u64) anyerror!void {
    const e: *const Engine = @ptrCast(@alignCast(ctx.?));
    try e.ops.topkI64(e.s, keys, ks, rows, n, k, top);
}

/// hd ** -0.5 as Triton passes the Python float: rounded to fp32.
pub fn scale(hd: usize) f32 {
    return @floatCast(std.math.pow(f64, @floatFromInt(hd), -0.5));
}

/// Comm.gather: [world, n, D] fp32 of every rank's partial, in rank order (`site`: .prompt_attn or .prompt_moe).
pub fn gather(e: *const Engine, ch: *const Chunk, src: u64, dst: u64, site: coll.Site) !void {
    if (two2d(e)) |t| return t.quarters(e, src, dst, ch.n, t.ow, 4); // 2D: the same [2, n, D] from the four quarters
    try e.comm.allGather(site, src, dst, ch.n * e.c.hidden, .f32, e.s);
}

/// Layer `li`'s FFN mixes: hc_pre_pf with the gathered attention partials posted into the streams first; x the MoE's
/// input rows, pre_f / post / comb the FFN's.
pub fn ffnMixes(e: *const Engine, ch: *Chunk, li: usize) !void {
    const lay = e.w.layers[li];
    const c = e.c;
    const src = try tri_hc.hcPrePf(e.t, ch.h, lay.hc_ffn[0], lay.hc_ffn[1], lay.hc_ffn[2], ch.pre_a, lay.ffn_norm, c.eps, c.hc_eps, c.hc_iters, ch.x, ch.pre_f, ch.post, ch.comb, ch.part, .{ .gathered = ch.ga, .world = e.world, .h_out = ch.h_alt }, ch.n, c.hidden);
    swapStreams(ch, src);
}

/// Model.moe of a prompt chunk: the gate's logits in fp32 (x.float() @ gate_w.float().t(), one cuBLAS GEMM as torch
/// issues it, or aux.gate_logits from the fp16 weight as stored), the routing (the shared expert in every row's last
/// slot) and the routed experts: the partial pm [n, D].
pub fn moe(e: *const Engine, ch: *Chunk, li: usize) !void {
    return moeLoop(e, ch, li, false);
}

fn layerAdapter(e: *const Engine, li: usize, lora_on: bool) ?*const loop_mod.State {
    if (!lora_on) return null;
    const lp = e.loop orelse return null;
    return if (lp.hasLayerLora(li)) lp else null;
}

pub fn moeLoop(e: *const Engine, ch: *Chunk, li: usize, lora_on: bool) !void {
    const lp = layerAdapter(e, li, lora_on);
    const lay = e.w.layers[li];
    const c = e.c;
    const n = ch.n;
    const d = c.hidden;
    const sl = e.slots();
    // the shared expert's id, in every row's last slot: the table's last entry, or past it when it runs alone
    // (a fused block's table holds the shared expert too, as its last entry: the same id as a block without an edit;
    // the prompt chunks still run it apart, below)
    const shared_id = lay.experts.count - @intFromBool(lay.shared == null or lay.shared_fused);
    var kc: usize = 0;
    if (n <= tri.decode_rows) {
        // a decode-sized chunk: the row-invariant gate (rowmm_gate's chunk sums) and its routing
        kc = try tri_norm.rowmmGate(e.t, ch.x, d, lay.gate_w, ch.gl, n, d, c.experts);
        try tri_norm.route(e.t, ch.gl, kc, lay.gate_b, c.top_k, c.routed_scaling, shared_id, ch.pick, ch.wts, n, c.experts, sl);
    } else {
        if (!try tri_norm.gateLogits(e.t, ch.x, lay.gate_w, ch.logits, n, d, c.experts)) {
            try e.ops.toF32(e.s, ch.x, ch.xf, n * d);
            try e.ops.f16ToF32(e.s, lay.gate_w, ch.gate_f, c.experts * d);
            try e.blas.xwT(ch.xf, ch.gate_f, ch.logits, n, d, c.experts);
        }
        try tri_norm.route(e.t, ch.logits, 0, lay.gate_b, c.top_k, c.routed_scaling, shared_id, ch.pick, ch.wts, n, c.experts, sl);
    }
    ch.route_in = if (n <= tri.decode_rows) ch.gl else ch.logits;
    ch.route_kc = kc;
    try routeSpans(e, ch, lay, shared_id, sl, kc);
    if (two2d(e)) |t| {
        if (lay.shared != null) return error.NotPortedYet; // (a dense shared expert on the 2D split)
        return t.experts(e, ch, lay); // 2D: gate / up here, the intermediate's exchange, down here
    }
    var pick = ch.pick;
    var wts = ch.wts;
    var xsd = ch.xsd;
    var xs = ch.xs;
    if (lay.shared != null) {
        // the routed slots alone through the table; the shared expert (the last slot, weight 1) after them below
        try compactSlots(e, ch.pick, ch.wts, ch.pick_r, ch.wts_r, sl, n);
        pick = ch.pick_r;
        wts = ch.wts_r;
        xsd.slots = sl - 1;
        xs.slots = sl - 1;
    }
    // routed(): a chunk of fewer than EXACT_ROWS rows takes the decode window's fused path and scratch
    const win_path = n < exl3_experts.exact_rows;
    const out = ch.moeOut(e);
    const suppress_shared = lp != null and lay.shared == null;
    if (win_path) {
        if (suppress_shared) {
            try e.ops.dropSlot(e.s, pick, wts, n, sl, c.top_k);
            try exl3_experts.decodeWithSweepOpt(e.ex, e.s, lay.experts, xsd, ch.x, d, pick, wts, out, n, c.swiglu_limit, null, false);
        } else try exl3_experts.decode(e.ex, e.s, lay.experts, xsd, ch.x, d, pick, wts, out, n, c.swiglu_limit);
    } else {
        // Grouped prefill still requires a valid expert ID in every slot.
        if (suppress_shared) try e.ops.zeroSlotWt(e.s, wts, n, sl, c.top_k);
        try exl3_experts.prompt(e.ex, e.s, lay.experts, xs, ch.x, d, pick, wts, out, n, c.swiglu_limit);
        if (pfHistOn()) try pfHist(e, ch, li, lay.experts.count);
    }
    if (lp) |l| {
        try l.applySharedExpert(e, ch, lay, li, ch.x, out, n, false);
    } else if (lay.shared) |sh| try sharedExpert(e, ch, sh, ch.x, n, .{ .g = ch.sh_g, .u = ch.sh_u, .h = ch.sh_h, .y = ch.sh_y }, out, false);
}

/// TF_DS_PF_HIST=1 (debug: synchronizes after every prompt MoE, so never in a timed run): each prompt chunk's routed
/// rows per expert (the prompt experts' count, meta's offsets) on stderr, one JSON line a layer and chunk.
fn pfHistOn() bool {
    const S = struct {
        var v: ?bool = null;
    };
    if (S.v == null) S.v = if (std.c.getenv("TF_DS_PF_HIST")) |x| std.mem.eql(u8, std.mem.span(x), "1") else false;
    return S.v.?;
}

fn pfHist(e: *const Engine, ch: *const Chunk, li: usize, ne: usize) !void {
    if (ne > 1024) return;
    try e.s.synchronize();
    var meta: [1025]i32 = undefined;
    try gpu.copyD2H(e.d, std.mem.sliceAsBytes(meta[0 .. ne + 1]), ch.xs.meta);
    var buf: [12288]u8 = undefined;
    var at = (try std.fmt.bufPrint(&buf, "{{\"pf_hist\": {d}, \"start\": {d}, \"rows\": {d}, \"counts\": [", .{ li, ch.start, ch.n })).len;
    for (0..ne) |i| at += (try std.fmt.bufPrint(buf[at..], "{s}{d}", .{ if (i == 0) "" else ",", meta[i + 1] - meta[i] })).len;
    at += (try std.fmt.bufPrint(buf[at..], "]}}\n", .{})).len;
    std.debug.print("{s}", .{buf[0..at]});
}

/// The routed slots of every row (its first slots - 1: the shared expert is the last) into rows of their own.
pub fn compactSlots(e: *const Engine, pick: u64, wts: u64, pick_r: u64, wts_r: u64, slots: usize, rows: usize) !void {
    try e.ops.copyRows(e.s, pick, slots * 4, pick_r, (slots - 1) * 4, (slots - 1) * 4, rows);
    try e.ops.copyRows(e.s, wts, slots * 4, wts_r, (slots - 1) * 4, (slots - 1) * 4, rows);
}

/// A shared expert's scratch: gate and up (fp32 [rows, I]) and their activation (bf16 [rows, I]).
pub const SharedBufs = struct { g: u64, u: u64, h: u64, y: u64 = 0 }; // y: an edited down's rows, fp32 [rows, D]

/// A block's shared expert run alone (weights.Layer.shared: its down dense, or EXL3 and edited) on n rows of x (bf16
/// [n, D]), added to out (fp32 [n, D], the routed slots' sum: the served sum adds the shared slot, weight 1, last):
/// gate and up through the EXL3 group (1..128 rows) or the prompt GEMM, the activation in fp32 then bf16 (swiglu), a
/// dense down by the row-invariant GEMV in a window, else hipBLAS; an EXL3 down as gate / up, then its edit (edit.zig).
pub fn sharedExpert(e: *const Engine, ch: *const Chunk, sh: weights.SharedFfn, x: u64, n: usize, b: SharedBufs, out: u64, window: bool) !void {
    try sharedGateUp(e, ch, sh, x, n, b);
    try sharedDown(e, ch, sh, n, b, out, window);
}

pub fn sharedGateUp(e: *const Engine, ch: *const Chunk, sh: weights.SharedFfn, x: u64, n: usize, b: SharedBufs) !void {
    const d = e.c.hidden;
    const iw: usize = sh.w1.n;
    const dk = e.dk orelse return error.NoDenseKernels;
    if (n <= 128) {
        try grouped(e, ch, n, &.{ sh.w1, sh.w3 }, &.{ x, x }, &.{ d, d }, &.{ b.g, b.u }, &.{ iw, iw }, &.{ .f32, .f32 });
    } else {
        try mm(e, ch, sh.w1, x, d, b.g, .fp32, iw);
        try mm(e, ch, sh.w3, x, d, b.u, .fp32, iw);
    }
    try dense.swiglu(dk, e.s, b.g, b.u, iw, b.h, iw, n, iw, e.c.swiglu_limit);
}

pub fn sharedDown(e: *const Engine, ch: *const Chunk, sh: weights.SharedFfn, n: usize, b: SharedBufs, out: u64, window: bool) !void {
    const d = e.c.hidden;
    const iw: usize = sh.w1.n;
    const dk = e.dk orelse return error.NoDenseKernels;
    if (sh.w2.dense == 0) {
        const ed = sh.edit orelse return error.SharedDownNotEdited;
        if (b.y == 0) return error.NoEditBuffer;
        if (n <= 128) {
            try grouped(e, ch, n, &.{sh.w2}, &.{b.h}, &.{iw}, &.{b.y}, &.{d}, &.{.f32});
        } else try mm(e, ch, sh.w2, b.h, iw, b.y, .fp32, d);
        return dense.edit(dk, e.s, ed, b.y, d, out, d, d, n, true);
    }
    if (window) return dense.gemv(dk, e.s, sh.w2, b.h, iw, out, d, n, .add_f32);
    try dense.gemm(e.blas, sh.w2, b.h, iw, out, d, n, true);
}

/// The VL routing (Gate.forward's bias = where(image_mask, bias_vl, bias)) as the served build runs it (recording v0's
/// launches): every row routed with the text bias, then each span's rows of the gate's output (the logits, or a
/// decode-sized chunk's chunk sums [n, kc, NE]) routed again with the image bias in a launch of their own, their picks and
/// weights put over the text ones. Row by row the routing is independent, so the text rows keep theirs.
fn routeSpans(e: *const Engine, ch: *Chunk, lay: weights.Layer, shared_id: usize, sl: usize, kc: usize) !void {
    if (ch.spans.len == 0) return;
    if (lay.gate_b_vl == 0) return error.NoImageRoutingBias;
    const c = e.c;
    const n = ch.n;
    const src = if (n <= tri.decode_rows) ch.gl else ch.logits;
    const row = @max(kc, 1) * c.experts * 4;
    for (ch.spans) |sp| {
        const o = overlap(sp, ch.start, n) orelse continue;
        const rows = o[1] - o[0];
        try tri_norm.route(e.t, src + o[0] * row, kc, lay.gate_b_vl, c.top_k, c.routed_scaling, shared_id, ch.pick_vl, ch.wts_vl, rows, c.experts, sl);
        const dd = e.d;
        try gpu.copyD2DAsync(dd, e.s.handle, ch.pick + o[0] * sl * 4, ch.pick_vl, rows * sl * 4);
        try gpu.copyD2DAsync(dd, e.s.handle, ch.wts + o[0] * sl * 4, ch.wts_vl, rows * sl * 4);
    }
}

/// Engram on the host: the hasher (the compressed token map, the multipliers), this rank's hash columns [lo, hi) of
/// each Engram layer's, its tables and readers, and host buffers for a chunk's rows (model.py's Engram).
pub const EngramHost = struct {
    hasher: engram.Hasher,
    tables: *const engram_io.Tables,
    pool: *engram_io.Pool,
    lo: usize,
    hi: usize,
    hashes: []i64, // [cap][layers][cols]
    flat: []i64, // [cap * (hi - lo)]
    w: []u8, // FP8 rows
    s: []u8, // their E8M0 scales
    rows: []u16, // bf16 [cap, (hi - lo) * head_dim]
    aio: ?*engram_aio.Aio = null, // a round's reads by Linux AIO on the tables' O_DIRECT descriptors (else the pool)
    paio: ?*engram_aio.Aio = null, // a prompt chunk's reads the same way, on a ring of its own (else the pool)
    prefetch: ?*@import("engram_prefetch.zig").Ring = null,
    // the rounds' Engram host time (ns, summed; a profile reads it): hashing, the table reads, the decode, the upload
    io: ?std.Io = null,
    t_hash: u64 = 0,
    t_read: u64 = 0,
    t_decode: u64 = 0,
    t_upload: u64 = 0,
    calls: u64 = 0,
    // a prompt chunk's rows read ahead on a thread (engramReadAhead) into a set: Engram layer j's rows of the chunk at
    // [start, start + n), ready when its ready[j]. The chunk in hand takes its rows from sets[cur]; the chunk before
    // planned them into sets[planned]. Without `early` there is one set (cur = planned = 0, as before); with it
    // (TF_DS_ENGRAM_EARLY) the next chunk's rows go to the other set, so their read can start while this chunk still
    // keeps its second Engram layer's rows.
    sets: [2]AheadSet = .{ .{}, .{} },
    cur: usize = 0,
    planned: usize = 0,
    early: bool = false,
    // a profile's prompt Engram split (ns summed, the stream synchronized at each cut): the rows ready on the host,
    // their upload, the projection, the quarters' exchange, the sum and gate
    p_rows: u64 = 0,
    p_upload: u64 = 0,
    p_mm: u64 = 0,
    p_x: u64 = 0,
    p_gate: u64 = 0,
    p_calls: u64 = 0,

    pub fn init(gpa: std.mem.Allocator, c: *const Config, hasher: engram.Hasher, tables: *const engram_io.Tables, pool: *engram_io.Pool, rank: usize, world: usize, cap: usize) !EngramHost {
        const cols = hasher.cols();
        const lo = rank * cols / world;
        const hi = (rank + 1) * cols / world;
        const k = hi - lo;
        const t = tables.layers.get(@intCast(c.engram_layers.slice()[0])) orelse return error.MissingEngramTable;
        return .{
            .sets = .{ try allocSet(gpa, c, hasher, tables, k, cap), .{} },
            .hasher = hasher,
            .tables = tables,
            .pool = pool,
            .lo = lo,
            .hi = hi,
            .hashes = try gpa.alloc(i64, cap * hasher.layers * cols),
            .flat = try gpa.alloc(i64, cap * k),
            .w = try gpa.alloc(u8, cap * k * t.row_w),
            .s = try gpa.alloc(u8, cap * k * t.row_s),
            .rows = try gpa.alloc(u16, cap * k * t.row_w),
        };
    }

    fn allocSet(gpa: std.mem.Allocator, c: *const Config, hasher: engram.Hasher, tables: *const engram_io.Tables, k: usize, cap: usize) !AheadSet {
        var st: AheadSet = .{ .hashes = try gpa.alloc(i64, cap * hasher.layers * hasher.cols()) };
        for (0..@min(2, c.engram_layers.slice().len)) |j| {
            const tj = tables.layers.get(@intCast(c.engram_layers.slice()[j])) orelse return error.MissingEngramTable;
            st.w[j] = try gpa.alloc(u8, cap * k * tj.row_w);
            st.s[j] = try gpa.alloc(u8, cap * k * tj.row_s);
            st.rows[j] = try gpa.alloc(u16, cap * k * tj.row_w);
            st.flat[j] = try gpa.alloc(i64, cap * k);
        }
        return st;
    }

    /// TF_DS_ENGRAM_EARLY: the second read-ahead set (as init's first, for chunks of `cap` rows).
    pub fn enableEarly(eh: *EngramHost, gpa: std.mem.Allocator, c: *const Config, cap: usize) !void {
        eh.sets[1] = try allocSet(gpa, c, eh.hasher, eh.tables, eh.hi - eh.lo, cap);
        eh.early = true;
    }
};

/// One chunk's Engram rows read ahead (EngramHost.sets): the n-grams' hashes, and each of the first two Engram layers'
/// row ids, FP8 rows, scales and decoded rows.
pub const AheadSet = struct {
    hashes: []i64 = &.{}, // [cap][layers][cols]
    w: [2][]u8 = .{ &.{}, &.{} },
    s: [2][]u8 = .{ &.{}, &.{} },
    rows: [2][]u16 = .{ &.{}, &.{} },
    flat: [2][]i64 = .{ &.{}, &.{} },
    ready: [2]bool = .{ false, false },
    start: usize = 0,
    n: usize = 0,
    err: ?anyerror = null,
};

/// A prompt chunk's Engram layer j rows ahead of its layer, on a thread of the caller's while the GPU runs the layers
/// before it: the n-grams hashed (j 0: every layer's at once), the rows read and decoded into set si's rows[j], exactly
/// as engramApply would at the layer. Errors land in the set's err.
pub fn engramReadAhead(eh: *EngramHost, c: *const Config, seq: []const i32, start: usize, n: usize, j: usize, si: usize) void {
    engramAhead1(eh, c, seq, start, n, j, si) catch |err| {
        eh.sets[si].err = err;
    };
}

/// The next chunk's rows of both Engram layers into set si (fillChunk starts it once this chunk's last Engram layer is
/// applied; with TF_DS_ENGRAM_EARLY once its first is, when the chunk has its own second layer's rows already).
pub fn engramReadAheadAll(eh: *EngramHost, c: *const Config, seq: []const i32, start: usize, n: usize, si: usize) void {
    for (0..@min(2, c.engram_layers.slice().len)) |j| {
        engramAhead1(eh, c, seq, start, n, j, si) catch |err| {
            eh.sets[si].err = err;
            return;
        };
    }
}

fn engramAhead1(eh: *EngramHost, c: *const Config, seq: []const i32, start: usize, n: usize, j: usize, si: usize) !void {
    try engramAheadInto(eh, c, seq, start, n, j, si, eh.sets[si].rows[j]);
    eh.sets[si].ready[j] = true;
}

/// The WS4 worker alone owns set 0's hash and read scratch. The two
/// layers of a slot run consecutively; the pinned upload copies before reuse.
pub fn engramPrefetchRead(ctx: *anyopaque, c: *const Config, seq: []const i32, start: usize, n: usize, j: usize, out: []u16) anyerror!void {
    const eh: *EngramHost = @ptrCast(@alignCast(ctx));
    try engramAheadInto(eh, c, seq, start, n, j, 0, out);
}

fn engramAheadInto(eh: *EngramHost, c: *const Config, seq: []const i32, start: usize, n: usize, j: usize, si: usize, out: []u16) !void {
    const li = c.engram_layers.slice()[j];
    const t = eh.tables.layers.get(@intCast(li)) orelse return error.MissingEngramTable;
    const cols = eh.hasher.cols();
    const k = eh.hi - eh.lo;
    const st = &eh.sets[si];
    if (j == 0) eh.hasher.hashes(seq, start, n, st.hashes[0 .. n * eh.hasher.layers * cols]);
    for (0..n) |r| {
        for (0..k) |q| st.flat[j][r * k + q] = st.hashes[(r * eh.hasher.layers + j) * cols + eh.lo + q];
    }
    const m = n * k;
    // by AIO on the prompt's ring when it is open (the main thread reads by it only after joining this one)
    if (eh.paio) |aio| try aioGather(aio, t, st.flat[j][0..m], st.w[j][0 .. m * t.row_w], st.s[j][0 .. m * t.row_s]) else try eh.pool.gather(t, st.flat[j][0..m], st.w[j][0 .. m * t.row_w], st.s[j][0 .. m * t.row_s]);
    engram.decodeRows(st.w[j][0 .. m * t.row_w], st.s[j][0 .. m * t.row_s], out[0 .. m * t.row_w], m, t.row_w, t.row_s, 8);
}

/// Layer li's Engram on the chunk (engram_apply, no image span), as _forward_k runs it before the attention mixes: a
/// pending MoE post into the streams first (hc_post), then the rows of each position's n-grams (hashed on the host from
/// `seq`, the whole sequence's ids so far; read from the tables; decoded to bf16 as Engram._decode does), their
/// projection summed over the ranks in rank order, rounded to bf16, and the gate into the streams.
pub fn engramApply(e: *const Engine, ch: *Chunk, eh: *EngramHost, li: usize, seq: []const i32) !void {
    if (e.w.layers[li].engram_wkv == null) return;
    var tq = try engramRows(e, ch, eh, li, seq, false, true);
    try engramGather(e, ch, eh, li, &tq);
}

/// Hash and read each prompt from its own start, then project and exchange both sets of rows together.
/// The ordinary read-ahead state belongs to a single sequence, so a pair does not consult it.
pub fn engramApplyMerged(e: *const Engine, ch: *Chunk, eh: *EngramHost, li: usize, a: []const i32, b: []const i32) !void {
    const ew = e.w.layers[li].engram_wkv orelse return;
    const j = std.mem.indexOfScalar(u16, e.c.engram_layers.slice(), @intCast(li)) orelse return error.NotAnEngramLayer;
    const t = eh.tables.layers.get(@intCast(li)) orelse return error.MissingEngramTable;
    if ((eh.hi - eh.lo) * t.row_w != ew.k) return error.EngramShape;
    try engramPost(e, ch);
    var tq = if (eh.io != null) pstamp(e, eh) else 0;
    var dst = ch.eb;
    for ([_][]const i32{ a, b }) |seq| {
        const rows = try readEngramRows(eh, seq, 0, seq.len, j, t);
        try upload(e, dst, rows.ptr, rows.len * 2);
        dst += rows.len * 2;
    }
    try mm(e, ch, ew, ch.eb, ew.k, ch.engramOut(e, ew.n), .fp32, ew.n);
    try engramGather(e, ch, eh, li, &tq);
}

fn engramGather(e: *const Engine, ch: *Chunk, eh: *EngramHost, li: usize, tq: *u64) !void {
    const ew = e.w.layers[li].engram_wkv.?;
    const n = ch.n;
    const ek = ch.engramOut(e, ew.n); // where engramRows wrote the projection (TP2 on HIP: in place)
    // 2D chunks past the rings: the pair's sum then the pairs' bf16 halves (Two.engramSum), the same bits
    const psum = if (two2d(e)) |two| two.rings == null or n >= 64 else false;
    if (psum) {
        try two2d(e).?.engramSum(e, ek, ch.ekg, ch.kv, n);
    } else {
        if (two2d(e)) |two| try two.quarters(e, ek, ch.ekg, n, two.ew, 4) else try e.comm.allGather(.at(.prompt_engram, li), ek, ch.ekg, n * ew.n, .f32, e.s);
    }
    if (eh.io != null) eh.p_x += lap(e, eh, tq);
    try engramGate(e, ch, eh, li, if (psum) .summed else .whole, tq);
}

fn readEngramRows(eh: *EngramHost, seq: []const i32, start: usize, n: usize, l: usize, t: engram_io.Table) ![]const u16 {
    const cols = eh.hasher.cols();
    const k = eh.hi - eh.lo;
    const m = n * k;
    eh.hasher.hashes(seq, start, n, eh.hashes[0 .. n * eh.hasher.layers * cols]);
    for (0..n) |r| {
        for (0..k) |j| eh.flat[r * k + j] = eh.hashes[(r * eh.hasher.layers + l) * cols + eh.lo + j];
    }
    if (eh.paio) |aio| try aioGather(aio, t, eh.flat[0..m], eh.w[0 .. m * t.row_w], eh.s[0 .. m * t.row_s]) else try eh.pool.gather(t, eh.flat[0..m], eh.w[0 .. m * t.row_w], eh.s[0 .. m * t.row_s]);
    const rows = eh.rows[0 .. m * t.row_w];
    engram.decodeRows(eh.w[0 .. m * t.row_w], eh.s[0 .. m * t.row_s], rows, m, t.row_w, t.row_s, 8);
    return rows;
}

/// engramApply up to its gather: the pending MoE post, the rows (read ahead when fillChunk's thread has them: a
/// half-chunk takes its rows out of the whole chunk's), their upload and this rank's projection into
/// ch.engramOut (ch.ek, or on HIP its gather's own block). Returns
/// the profile's clock (0 without a profile).
pub fn engramRows(e: *const Engine, ch: *Chunk, eh: *EngramHost, li: usize, seq: []const i32, halves: bool, post: bool) !u64 {
    const lay = e.w.layers[li];
    const ew = lay.engram_wkv orelse return error.NotAnEngramLayer;
    const c = e.c;
    const n = ch.n;
    if (post) try engramPost(e, ch);
    const li32: u16 = @intCast(li);
    const l = std.mem.indexOfScalar(u16, c.engram_layers.slice(), li32) orelse return error.NotAnEngramLayer;
    const t = eh.tables.layers.get(@intCast(li)) orelse return error.MissingEngramTable;
    const k = eh.hi - eh.lo;
    const m = n * k;
    const prof = eh.io != null;
    var tq = if (prof) pstamp(e, eh) else 0;
    // the rows read ahead (fillChunk's thread) when they cover this chunk's, else read here
    var rows: []const u16 = eh.rows;
    const st = &eh.sets[eh.cur];
    if (eh.prefetch) |ring| {
        rows = try ring.waitLayer(ch.start, n, l);
    } else if (l < 2 and st.ready[l] and st.start <= ch.start and ch.start + n <= st.start + st.n) {
        rows = st.rows[l][(ch.start - st.start) * k * t.row_w ..];
        if (ch.start + n == st.start + st.n) st.ready[l] = false;
    } else {
        rows = try readEngramRows(eh, seq, ch.start, n, l, t);
    }
    if (m * t.row_w != n * ew.k) return error.EngramShape;
    if (prof) eh.p_rows += lap(e, eh, &tq);
    const rows_x = halves and engramPeer(e, li) != null; // the rows exchange (engramPeerLoad)
    const own_rows = if (rows_x) engramRowsAt(e, ch, ew.k, e.comm.rank) else ch.eb;
    try upload(e, own_rows, rows.ptr, m * t.row_w * 2);
    if (eh.prefetch) |ring| ring.consumeLayer(ch.start + n, l);
    if (prof) eh.p_upload += lap(e, eh, &tq);
    if (rows_x) {
        // rows exchange: this rank's column half into ek; the peer's projection of it after the rows gather (engramSum)
        try mm(e, ch, colHalf(ew, e.comm.rank), own_rows, ew.k, ch.ek, .fp32, ew.n / 2);
    } else if (halves) {
        // engramHalves: this rank's column half into ek, the other rank's straight into this rank's block of the
        // phase-0 gather (the columns are independent: the same bits as the one GEMM)
        const r: usize = e.comm.rank;
        const h = ew.n / 2;
        try mm(e, ch, colHalf(ew, r), ch.eb, ew.k, ch.ek, .fp32, h);
        try mm(e, ch, colHalf(ew, 1 - r), ch.eb, ew.k, ch.ekg + r * n * h * 4, .fp32, h);
    } else {
        const ek = ch.engramOut(e, ew.n);
        try mm(e, ch, ew, ch.eb, ew.k, ek, .fp32, ew.n);
    }
    if (prof) eh.p_mm += lap(e, eh, &tq);
    return tq;
}

/// What engramGate finds after the exchange: 2D's sum already in ch.kv; TP2's whole gather in ch.ekg (the ranks'
/// projections, summed here); engramHalves' gathered bf16 column halves of the sum (side by side here).
pub const EngramGathered = enum { summed, whole, halves };

/// The pending MoE post into the streams (hc_post), as engramRows does first: fillSplit's early Engram rows (the
/// layer before) leave it to the Engram layer itself, right before its gate.
pub fn engramPost(e: *const Engine, ch: *Chunk) !void {
    if (ch.pending) {
        try tri_basic.hcPost(e.t, ch.gm, ch.h, ch.post, ch.comb, ch.h, e.world, ch.n, e.c.hidden);
        ch.pending = false;
    }
}

/// engramApply after its gather: the ranks' projections summed in rank order and rounded to bf16 (`gathered`: where
/// that sum is), then the gate into the streams (image span rows keep theirs).
pub fn engramGate(e: *const Engine, ch: *Chunk, eh: *EngramHost, li: usize, gathered: EngramGathered, tq: *u64) !void {
    const lay = e.w.layers[li];
    const c = e.c;
    const n = ch.n;
    if (gathered != .summed) {
        if (e.world != 2) return notPorted(@src()); // Comm.sum of more ranks: acc += g[r]
        // 2D (model.py esum): this node's columns of its rank's projection; the quarters give both ranks' whole ones
        const en = if (two2d(e)) |two| two.engramWidth() else (lay.engram_wkv orelse return error.NotAnEngramLayer).n;
        if (gathered == .halves) {
            const hb = (en / 2) * 2;
            for (0..2) |q| try e.ops.copyRows(e.s, halvesSums(ch, en) + q * n * hb, hb, ch.kv + q * hb, en * 2, hb, n);
        } else try e.ops.add2Bf16(e.s, ch.ekg, ch.ekg + n * en * 4, ch.kv, n * en);
    }
    try tri_basic.engramGate(e.t, ch.h, ch.kv, lay.engram_qk, ch.h_alt, c.eps, n, c.hidden);
    swapStreams(ch, ch.h_alt);
    // image spans take no Engram contribution: their rows keep the streams they came with (engram_mask)
    const rowb = c.hc * c.hidden * 2;
    for (ch.spans) |sp| {
        const o = overlap(sp, ch.start, n) orelse continue;
        try e.ops.copyRows(e.s, ch.h_alt + o[0] * rowb, rowb, ch.h + o[0] * rowb, rowb, rowb, o[1] - o[0]);
    }
    if (eh.io != null) {
        eh.p_gate += lap(e, eh, tq);
        eh.p_calls += 1;
    }
}

/// fillSplit's Engram exchange on TP2 HIP: each rank sums one column half of the two ranks' projections (rank r the
/// columns [r en / 2, (r + 1) en / 2)), so a half's two gathers carry 3/4 of the bytes of the whole fp32 one: phase 0
/// n x en / 2 fp32 a rank (each rank's projection of the other's half), phase 1 n x en / 2 bf16 (each rank's half of the
/// sum). The same IEEE add of the two ranks' fp32 values in rank order and the same rounding as engramGate's add2Bf16
/// of the whole gather, so the same bits. The whole exchange's buffers: ek holds this rank's own half, ekg's first
/// n x en fp32 the phase-0 gather, the bf16 phase-1 gather after it. engramApply (fillWhole, the layer gate) keeps the
/// whole exchange.
pub fn engramHalves(e: *const Engine) bool {
    return gpu.backend == .hip and two2d(e) == null and e.world == 2;
}

pub const EngramXchg = struct { send: u64, recv: u64, count: usize, dtype: coll.DType };

/// engramHalves' gather `phase` of Engram layer li's chunk: this rank's block (in place) and the whole. Phase 0 is the
/// rows (n x K bf16 a rank) when the engine has the peer's projection (engramPeerLoad), else the projections.
pub fn engramXchg(e: *const Engine, ch: *const Chunk, li: usize, phase: u1) EngramXchg {
    const ew = e.w.layers[li].engram_wkv.?;
    const en: usize = ew.n;
    const per = ch.n * (en / 2);
    const r: u64 = e.comm.rank;
    if (phase == 0 and engramPeer(e, li) != null)
        return .{ .send = engramRowsAt(e, ch, ew.k, r), .recv = ch.ekg, .count = ch.n * ew.k, .dtype = .bf16 };
    return switch (phase) {
        0 => .{ .send = ch.ekg + r * per * 4, .recv = ch.ekg, .count = per, .dtype = .f32 },
        1 => .{ .send = halvesSums(ch, en) + r * per * 2, .recv = halvesSums(ch, en), .count = per, .dtype = .bf16 },
    };
}

/// engramHalves, after phase 0's gather ended: this rank's column half of the ranks' sum (rank 0's value + rank 1's),
/// rounded to bf16, into its block of phase 1's gather. Rows exchange: the peer's value is its projection of the peer's
/// rows, computed here with its words (the same kernel on the same bytes as the peer's own).
pub fn engramSum(e: *const Engine, ch: *const Chunk, li: usize) !void {
    const ew = e.w.layers[li].engram_wkv.?;
    const en: usize = ew.n;
    const r: u64 = e.comm.rank;
    const per = ch.n * (en / 2);
    var other = ch.ekg + (1 - r) * per * 4;
    if (engramPeer(e, li)) |pl| {
        other = engramRowsAt(e, ch, ew.k, e.world);
        try mm(e, ch, pl, engramRowsAt(e, ch, ew.k, 1 - r), pl.k, other, .fp32, en / 2);
    }
    const out = halvesSums(ch, en) + r * per * 2;
    if (r == 0) try e.ops.add2Bf16(e.s, ch.ek, other, out, per) else try e.ops.add2Bf16(e.s, other, ch.ek, out, per);
}

/// Where engramHalves' phase-1 gather lands: in ekg past phase 0's (world * n * en / 2 fp32).
fn halvesSums(ch: *const Chunk, en: usize) u64 {
    return ch.ekg + ch.n * en * 4;
}

/// Rows exchange: rank q's rows (n x K bf16) in phase 0's space of ekg, rank after rank as the gather lays them; q =
/// world: where the peer's projection of this rank's columns goes, after them (n x en / 2 fp32; engramPeerLoad checks
/// both fit in phase 0's world * n * en / 2 fp32).
fn engramRowsAt(e: *const Engine, ch: *const Chunk, k: usize, q: usize) u64 {
    const rows = ch.n * k * 2;
    return ch.ekg + if (q < e.world) q * rows else std.mem.alignForward(usize, e.world * rows, 256);
}

/// Engram layer li's peer projection when the rows exchange runs for it (engramPeerLoad), else null.
fn engramPeer(e: *const Engine, li: usize) ?weights.Linear {
    const j = std.mem.indexOfScalar(u16, e.c.engram_layers.slice(), @intCast(li)) orelse return null;
    return if (j < e.engram_peer.len) e.engram_peer[j] else null;
}

fn densePeerBytes(local: u32, remote: u32, k: usize, n: usize) usize {
    return if (local == 2 and remote == 2 and k == 3072 and n == 12800) k * n * 2 else 0;
}

test "FP16 Engram rows require mutual agreement and exact TP2 shape" {
    try std.testing.expectEqual(@as(usize, 75 << 20), densePeerBytes(2, 2, 3072, 12800));
    for ([_]u32{ 0, 1, 3 }) |other| {
        try std.testing.expectEqual(0, densePeerBytes(2, other, 3072, 12800));
        try std.testing.expectEqual(0, densePeerBytes(other, 2, 3072, 12800));
    }
    try std.testing.expectEqual(0, densePeerBytes(2, 2, 3072, 25600));
    try std.testing.expectEqual(0, densePeerBytes(2, 2, 6144, 12800));
}

/// engramHalves' rows exchange (model.zig, TF_DS_ENGRAM_ROWS): each rank keeps the peer's projection of its own column
/// half, gathered once here: the peer's strips of these columns, their svh and the peer's suh (and k, n, k2, plan_n), so
/// a half's phase 0 moves its n x K bf16 rows instead of n x en / 2 fp32 projections. Both ranks reach the same choice:
/// a layer whose linears differ in K or K2, has a dense copy or whose rows and projection do not fit phase 0's space
/// keeps the projections exchange.
pub fn engramPeerLoad(e: *Engine, a: *Arena) !void {
    const r: usize = e.comm.rank;
    const ne = @min(2, e.c.engram_layers.slice().len);
    const allow_dense = if (std.c.getenv("TF_DS_FP16_PEER")) |v| std.mem.eql(u8, std.mem.span(v), "1") else false;
    const part: usize = 3 << 20;
    var staging: ?u64 = null;
    for (e.c.engram_layers.slice()[0..ne], 0..) |li16, j| {
        const li: usize = li16;
        const ew = e.w.layers[li].engram_wkv orelse continue;
        const mine = colHalf(ew, 1 - r); // the peer's columns, as the peer projects this rank's rows with them
        const st = exl3_linear.strides(ew);
        const wb = std.mem.alignForward(usize, (mine.n / 128) * @as(usize, @intCast(st[1])) * 4, 256);
        const vb = std.mem.alignForward(usize, @as(usize, mine.n) * 2, 256);
        const ub = std.mem.alignForward(usize, @as(usize, ew.k) * 2, 256);
        // the headers first: k, n, k2, plan_n, dense, the block's bytes
        const Hdr = extern struct { k: u32, n: u32, k2: u32, plan_n: u32, dense: u32, bytes: u32, pad: [58]u32 = @splat(0) };
        const hb = @sizeOf(Hdr);
        const bytes = hb + wb + vb + ub;
        const hdr: Hdr = .{ .k = ew.k, .n = mine.n, .k2 = ew.k2, .plan_n = mine.plan_n, .dense = if (allow_dense and ew.fp16 and ew.dense != 0) 2 else @intFromBool(ew.dense != 0), .bytes = @intCast(bytes) };
        const hbuf = try a.take(2 * hb);
        try upload(e, hbuf + r * hb, &hdr, hb);
        try e.comm.allGather(.at(.prompt_engram, li), hbuf + r * hb, hbuf, hb / 4, .u32, e.s);
        try e.s.synchronize();
        var hs: [2]Hdr = undefined;
        try gpu.copyD2H(e.d, std.mem.asBytes(&hs), hbuf);
        const ph = hs[1 - r];
        if (ph.k != hdr.k or ph.k2 != hdr.k2 or ph.n != hdr.n or ph.bytes != hdr.bytes) continue;
        // a row's rows (world x K bf16) and peer projection (en / 2 fp32) within phase 0's en fp32, the alignment's 256
        // bytes spare
        if (2 * @as(usize, ew.k) * 2 + @as(usize, ew.n) / 2 * 4 + 256 > @as(usize, ew.n) * 4) continue;
        if (ph.dense != 0 or hdr.dense != 0) {
            // Dense FP16: cache the other rank's weights for our output columns once.
            // Use bounded gathers, in stream order, and leave the existing row sum unchanged.
            const len = densePeerBytes(hdr.dense, ph.dense, ew.k, mine.n);
            if (len == 0) continue;
            if (staging == null) staging = try a.take(2 * part);
            const scratch = staging.?;
            var remote = mine;
            remote.dense = try a.take(len);
            var off: usize = 0;
            while (off < len) : (off += part) {
                const size = @min(part, len - off);
                const send = scratch + r * size;
                try gpu.copyD2DAsync(e.d, e.s.handle, send, mine.dense + off, size);
                try e.comm.allGather(.at(.prompt_engram, li), send, scratch, size / 4, .u32, e.s);
                try gpu.copyD2DAsync(e.d, e.s.handle, remote.dense + off, scratch + (1 - r) * size, size);
            }
            try e.s.synchronize();
            e.engram_peer[j] = remote;
            std.log.info("FP16 peer layer {d}: {d} bytes, exchanging input rows", .{ li, len });
            continue;
        }
        const buf = try a.take(2 * bytes);
        const own = buf + r * bytes;
        try gpu.copyD2DAsync(e.d, e.s.handle, own, hbuf + r * hb, hb);
        try gpu.copyD2DAsync(e.d, e.s.handle, own + hb, mine.words, (mine.n / 128) * @as(usize, @intCast(st[1])) * 4);
        try gpu.copyD2DAsync(e.d, e.s.handle, own + hb + wb, mine.svh, @as(usize, mine.n) * 2);
        try gpu.copyD2DAsync(e.d, e.s.handle, own + hb + wb + vb, ew.suh, @as(usize, ew.k) * 2);
        try e.comm.allGather(.at(.prompt_engram, li), own, buf, bytes / 4, .u32, e.s);
        try e.s.synchronize();
        const peer = buf + (1 - r) * bytes;
        e.engram_peer[j] = .{ .words = peer + hb, .svh = peer + hb + wb, .suh = peer + hb + wb + vb, .k = ph.k, .n = ph.n, .k2 = ph.k2, .plan_n = ph.plan_n };
    }
}

/// Column half `half`: contiguous dense rows, or EXL3 strips and svh (N a multiple of 256) with the whole
/// linear's decode plan (plan_n), so each column is computed exactly as by the whole.
fn colHalf(l: weights.Linear, half: usize) weights.Linear {
    const hn = l.n / 2;
    var p = l;
    if (l.dense != 0) {
        p.dense += half * hn * l.k * 2;
        p.n = hn;
        return p;
    }
    const s = exl3_linear.strides(l);
    p.words = l.words + half * (hn / 128) * @as(u64, @intCast(s[1])) * 4;
    p.svh = l.svh + half * hn * 2;
    p.n = hn;
    p.plan_n = if (l.plan_n != 0) l.plan_n else l.n;
    return p;
}

test "dense Engram halves select contiguous output rows" {
    const l: weights.Linear = .{ .k = 512, .n = 1024, .dense = 0x10000, .k2 = 0, .words = 0, .suh = 0, .svh = 0 };
    try std.testing.expectEqual(l.dense, colHalf(l, 0).dense);
    const right = colHalf(l, 1);
    try std.testing.expectEqual(l.n / 2, right.n);
    try std.testing.expectEqual(l.dense + right.n * l.k * 2, right.dense);
}

/// A profile's clock after the stream drains (prompt Engram split).
fn pstamp(e: *const Engine, eh: *const EngramHost) u64 {
    e.s.synchronize() catch {};
    return @intCast(std.Io.Timestamp.now(eh.io.?, .awake).nanoseconds);
}

fn lap(e: *const Engine, eh: *const EngramHost, t: *u64) u64 {
    const now = pstamp(e, eh);
    defer t.* = now;
    return now - t.*;
}

/// A chunk's rows `ids` of table `t` by AIO (the pool's bytes, at ~0.07 s for 24,576 rows where the pool's preads take
/// ~0.5 s on one GB10): batches of a quarter of the ring's slots (two reads a row), all submitted (a submit reaps while the
/// ring is full), then waited for in order.
fn aioGather(aio: *engram_aio.Aio, t: engram_io.Table, ids: []const i64, out_w: []u8, out_s: []u8) !void {
    const per = @max(aio.slots / 4, 1);
    var batch: [64]u64 = undefined;
    var nb: usize = 0;
    var at: usize = 0;
    errdefer for (batch[0..nb]) |id| aio.wait(id) catch {};
    while (at < ids.len) : (at += per) {
        const n = @min(per, ids.len - at);
        if (nb == batch.len) return error.TooManyRows;
        batch[nb] = try aio.start(t, ids[at..][0..n], out_w[at * t.row_w ..][0 .. n * t.row_w], out_s[at * t.row_s ..][0 .. n * t.row_s]);
        nb += 1;
    }
    for (batch[0..nb], 0..) |id, i| {
        aio.wait(id) catch |err| {
            for (batch[i + 1 .. nb]) |rest| aio.wait(rest) catch {};
            nb = 0;
            return err;
        };
    }
    nb = 0;
}

/// The decoder's bounded replay at its first layer (_forward_k's `replay`, CED's prefill): the layer's attention mixes
/// (the pending MoE post fused in) and its kv-source update over every row of the chunk, then the chunk cut to its rows
/// at positions >= replay, the streams and their pre copied down (h[first:], pre[first:]). The decoder layers then run
/// on those rows with no window key before replay and this layer's update done. False: an encoder-only chunk (no
/// row at or past replay), which ends here.
pub fn replayCut(e: *const Engine, ch: *Chunk, cs: *const Caches, sh: *Shared, li: usize, replay: usize, host_pos: []i64) !bool {
    try attnMixes(e, ch, li);
    try replayKeys(e, ch, cs, sh, li);
    const first = @max(ch.start, replay) - ch.start;
    if (first >= ch.n) return false;
    if (first == 0) return true;
    // host_pos must be the slice begin() wrote for this chunk: its rows' positions from ch.start on
    if (host_pos.len < ch.n or host_pos[0] != @as(i64, @intCast(ch.start))) return error.ReplayPositionsMismatch;
    const c = e.c;
    const n = ch.n - first;
    const row_h = c.hc * c.hidden * 2;
    try e.ops.copyRows(e.s, ch.h + first * row_h, row_h, ch.h_alt, row_h, row_h, n);
    std.mem.swap(u64, &ch.h, &ch.h_alt);
    const row_p = c.hc * 4;
    try e.ops.copyRows(e.s, ch.pre + first * row_p, row_p, ch.pre_f, row_p, row_p, n);
    std.mem.swap(u64, &ch.pre, &ch.pre_f);
    ch.start += first;
    ch.n = n;
    ch.resetUploadCache();
    // pos[first:] uploaded to the aligned pos0: a view first * 8 bytes in is 8 bytes off 16 when first is odd
    try upload(e, ch.pos0, host_pos[first..].ptr, n * 8);
    ch.pos = ch.pos0;
    return true;
}

/// The replay boundary's compressor, separated so a pair can mix jointly and write each cache independently.
pub fn replayKeys(e: *const Engine, ch: *Chunk, cs: *const Caches, sh: *Shared, li: usize) !void {
    if (e.w.layers[li].comp_wkv == null) return error.NoKvSource;
    try kvSourceUpdate(e, ch, cs, sh, li, false);
}

/// DSpark tap j (_forward_k at a tap layer): a pending MoE gather posted into the streams first (hc_post, not fused),
/// then h.to(fp32).mean(1).to(bf16) into tap j's rows.
pub fn tap(e: *const Engine, ch: *Chunk, j: usize) !void {
    const c = e.c;
    if (ch.pending) {
        try tri_basic.hcPost(e.t, ch.gm, ch.h, ch.post, ch.comb, ch.h, e.world, ch.n, c.hidden);
        ch.pending = false;
    }
    try e.exact.hcMean4(e.s, ch.h, ch.taps + j * ch.cap * c.hidden * 2, c.hidden, ch.n, c.hidden);
}

/// Tap j's rows (bf16 [n, D]).
pub fn tapRows(e: *const Engine, ch: *const Chunk, j: usize) u64 {
    return ch.taps + j * ch.cap * e.c.hidden * 2;
}

/// Rows [r0, r0 + rows) of the chunk through the head (teacher-forced: each row's next-token logits), as a round's
/// head runs them (rows <= 16): collapse_norm into ch.x, this rank's columns into out_l, gathered into out_g
/// ([world, rows, columns]). A pending MoE gather is posted first, as head does. For TF_DS_WINDOW_LOGITS (model.zig).
pub fn windowLogits(e: *const Engine, ch: *Chunk, r0: usize, rows: usize, out_l: u64, out_g: u64) !void {
    const c = e.c;
    if (ch.pending) {
        try tri_basic.hcPost(e.t, ch.gm, ch.h, ch.post, ch.comb, ch.h, e.world, ch.n, c.hidden);
        ch.pending = false;
    }
    const hl = e.w.head;
    try tri_basic.collapseNorm(e.t, ch.h + r0 * c.hc * c.hidden * 2, ch.pre + r0 * c.hc * 4, e.w.norm, ch.x, c.eps, rows, c.hidden);
    try mmRows(e, ch, rows, hl, ch.x, c.hidden, out_l, .fp32, hl.n);
    try e.comm.allGather(.at(.prompt_head, e.w.layers.len + 1), out_l, out_g, rows * hl.n, .f32, e.s);
}

/// The head on the chunk's last row (_forward_k without all_logits): the pending MoE post, collapse_norm of the row with
/// its pre, the head's columns (one row through the head's own group, fp32) and their gather: head_g holds the
/// prompt's logits, the ranks' columns in rank order.
pub fn head(e: *const Engine, ch: *Chunk) !void {
    try headAt(e, ch, ch.n - 1);
}

/// The stock one-row head at an explicit row. Only the first call posts the pending MoE gather.
pub fn headAt(e: *const Engine, ch: *Chunk, row: usize) !void {
    const c = e.c;
    try engramPost(e, ch);
    const last_h = ch.h + row * c.hc * c.hidden * 2;
    const last_pre = ch.pre + row * c.hc * 4;
    try tri_basic.collapseNorm(e.t, last_h, last_pre, e.w.norm, ch.head_x, c.eps, 1, c.hidden);
    const hl = e.w.head;
    try mmRows(e, ch, 1, hl, ch.head_x, c.hidden, ch.headOut(e), .fp32, hl.n);
    if (two2d(e)) |t| return t.quarters(e, ch.head_l, ch.head_g, 1, t.hw, 4); // 2D: the vocabulary quarters, TP2's layout
    try e.comm.allGather(.at(.prompt_head, e.w.layers.len), ch.headOut(e), ch.head_g, hl.n, .f32, e.s);
}

/// A layer's end: the MoE's gather is pending (the next layer's attention mixes post it) and the FFN's pre_out is the
/// next layer's pre (_forward_k's `pre, pre_f = pre_f, pre`).
pub fn endLayer(ch: *Chunk) void {
    ch.pending = true;
    std.mem.swap(u64, &ch.pre, &ch.pre_f);
}

test "hd ** -0.5 as the served build passes it" {
    try std.testing.expectEqual(@as(u32, 0x3d3504f3), @as(u32, @bitCast(scale(512))));
}

test "merged prompt gather interleaves segments within each rank" {
    if (gpu.backend != .hip) return error.SkipZigTest;
    const Fake = struct {
        fn copy(dst: gpu.abi.Ptr, src: gpu.abi.Ptr, n: usize, _: gpu.abi.Stream) callconv(.c) gpu.abi.Result {
            const d: [*]u8 = @ptrCast(dst.?);
            const s: [*]const u8 = @ptrCast(src.?);
            @memcpy(d[0..n], s[0..n]);
            return gpu.abi.success;
        }
    };
    var d: gpu.Driver = undefined;
    d.api.hipMemcpyDtoDAsync = Fake.copy;
    var c: Config = undefined;
    c.hidden = 2;
    var e: Engine = undefined;
    e.c = &c;
    e.world = 2;
    e.d = &d;
    e.s = .{ .d = &d, .handle = null };

    for (1..batch_max_rows + 1) |n| {
        var src: [2 * 2 * batch_max_rows]f32 = undefined;
        var dst: [2 * 2 * 2 * batch_max_rows]f32 = @splat(-1);
        for (0..2) |i| {
            for (0..2) |rank| @memset(src[rank * n * c.hidden ..][0 .. n * c.hidden], @floatFromInt(2 * rank + i));
            try placeGather(&e, n, i, @intFromPtr(&src), @intFromPtr(&dst));
        }
        for (dst[0 .. 4 * n * c.hidden], 0..) |v, j| try std.testing.expectEqual(@as(f32, @floatFromInt(j / (n * c.hidden))), v);
        for (dst[4 * n * c.hidden ..]) |v| try std.testing.expectEqual(@as(f32, -1), v);
    }
}

test "R3 upload cache keeps ZIP ring tables private across reuse" {
    if (gpu.backend != .hip) return error.SkipZigTest;
    const testing = std.testing;
    const Fake = struct {
        fn capturing(_: gpu.abi.Stream, status: *gpu.abi.CaptureStatus) callconv(.c) gpu.abi.Result {
            status.* = .none;
            return gpu.abi.success;
        }
        fn copy(dst: gpu.abi.Ptr, src: gpu.abi.Ptr, n: usize, _: gpu.abi.Stream) callconv(.c) gpu.abi.Result {
            const d: [*]u8 = @ptrCast(dst.?);
            const s: [*]const u8 = @ptrCast(src.?);
            @memcpy(d[0..n], s[0..n]);
            return gpu.abi.success;
        }
        fn record(_: gpu.abi.Event, _: gpu.abi.Stream) callconv(.c) gpu.abi.Result {
            return gpu.abi.success;
        }
        fn query(_: gpu.abi.Event) callconv(.c) gpu.abi.Result {
            return gpu.abi.success;
        }
        fn indices(addr: u64) []const i64 {
            return @as([*]const i64, @ptrFromInt(addr))[0..3];
        }
    };
    var driver: gpu.Driver = undefined;
    driver.api.hipStreamIsCapturing = Fake.capturing;
    driver.api.hipMemcpyHtoDAsync = Fake.copy;
    driver.api.hipEventRecord = Fake.record;
    driver.api.hipEventQuery = Fake.query;
    var pinned: [512]u8 align(16) = undefined;
    var st: gpu.Staging = .{
        .d = &driver,
        .ring = .{ .d = &driver, .bytes = &pinned },
        .events = @splat(.{ .d = &driver, .handle = null }),
        .free_len = 1,
    };
    st.free_events[0] = 0;
    var e: Engine = undefined;
    e.s = .{ .d = &driver, .handle = null };
    e.staging = &st;

    var device: [5 * 256]u8 align(256) = undefined;
    var a: Arena = .{ .d = &driver, .n = 1, .cur = 0 };
    a.blocks[0] = .{ .d = &driver, .ptr = @intFromPtr(&device), .len = device.len };
    var off: Chunk = undefined;
    off.upload_cache = null;
    try off.allocRingIndices(&a, 16);
    try testing.expectEqual(off.ring_idx, off.ring_scatter_idx);
    var halves: [2]Chunk = undefined;
    for (&halves, 0..) |*ch, i| {
        ch.upload_cache = .{};
        try ch.allocRingIndices(&a, 16);
        const cache = &ch.upload_cache.?;
        try uploadModuloIndices(16, &e, ch.ring_idx, &cache.ring_gather, 15 + i * 3, 3, 16);
        try uploadModuloIndices(16, &e, ch.ring_scatter_idx, &cache.ring_scatter, 4 + i * 3, 3, 16);
    }
    try testing.expectEqualSlices(i64, &.{ 15, 0, 1 }, Fake.indices(halves[0].ring_idx));
    try testing.expectEqualSlices(i64, &.{ 4, 5, 6 }, Fake.indices(halves[0].ring_scatter_idx));
    try testing.expectEqualSlices(i64, &.{ 2, 3, 4 }, Fake.indices(halves[1].ring_idx));
    try testing.expectEqualSlices(i64, &.{ 7, 8, 9 }, Fake.indices(halves[1].ring_scatter_idx));
    const ch = &halves[0];
    const staged = st.staged;
    try uploadModuloIndices(16, &e, ch.ring_idx, &ch.upload_cache.?.ring_gather, 15, 3, 16);
    try testing.expectEqual(staged, st.staged);
    ch.resetUploadCache();
    try uploadModuloIndices(16, &e, ch.ring_idx, &ch.upload_cache.?.ring_gather, 15, 3, 16);
    try testing.expectEqual(staged + 24, st.staged);
    try testing.expect(halves[1].upload_cache.?.ring_gather != null);

    e.staging = null;
    try testing.expectError(error.NoStaging, uploadModuloIndices(16, &e, ch.ring_idx, &ch.upload_cache.?.ring_gather, 14, 3, 16));
    try testing.expect(ch.upload_cache.?.ring_gather == null);
}

test "split scratch flags independently alias BLAS and eligible indexer buffers" {
    const testing = std.testing;
    // Synthetic device addresses: exercise the production borrow decisions and arena carves without the driver.
    var a: Arena = .{ .d = undefined, .n = 1, .cur = 0 };
    a.blocks[0] = .{ .d = undefined, .ptr = 0x1000_0000, .len = 256 << 20 };
    var e: Engine = undefined;
    e.s = .{ .d = undefined, .handle = @ptrFromInt(1) };
    e.t = .{ .stream = e.s };
    e.world = 2;

    var c: Config = undefined;
    c.index_topk = 32;
    c.candidate_block = 64;
    c.candidate_blocks = 8;
    var first: Chunk = undefined;
    first.cap = 64;
    first.max_comp = 32769;
    const defaults: Chunk.ScratchBorrow = .{};
    try first.allocIndexerScratch(&a, &c, defaults.indexer);
    first.blas_ws = try takeBlasWorkspace(&a, defaults.blas_ws);
    try testing.expect(first.pbufs.cand != 0);
    const after_first = a;
    // The production second-half constructor must return before reading the donor or carving anything.
    try testing.expect(try Chunk.initSplitHalf(&e, &a, 0, 0, &first, true, true, false) == null);
    try testing.expectEqual(after_first.used, a.used);

    const Case = struct {
        blas_flag: ?[]const u8 = "1",
        indexer_flag: ?[]const u8 = "1",
        zip: bool = true,
        timing: bool = false,
        world: usize = 2,
        same_stream: bool = true,
        cap: usize = 64,
        max_comp: usize = 32769,
        share_blas: bool = true,
        share_indexer: bool = false,
    };
    for ([_]Case{
        .{ .blas_flag = null, .indexer_flag = null, .share_blas = false },
        .{ .indexer_flag = "0" },
        .{ .blas_flag = "0", .share_blas = false, .share_indexer = gpu.backend == .hip },
        .{ .share_indexer = gpu.backend == .hip },
        .{ .indexer_flag = "true" },
        .{ .zip = false },
        .{ .timing = true },
        .{ .world = 4 },
        .{ .same_stream = false },
        .{ .cap = 63 },
        .{ .max_comp = 32770 },
    }) |case| {
        a = after_first;
        e.world = case.world;
        e.t.stream.handle = if (case.same_stream) e.s.handle else @ptrFromInt(2);
        const borrow = Chunk.ScratchBorrow.split(&e, &first, try splitBlasWorkspaceSetting(case.blas_flag), case.indexer_flag, case.zip, case.timing);
        var second: Chunk = undefined;
        second.cap = case.cap;
        second.max_comp = case.max_comp;
        try second.allocIndexerScratch(&a, &c, borrow.indexer);
        second.blas_ws = try takeBlasWorkspace(&a, borrow.blas_ws);
        try testing.expectEqual(case.share_blas, first.blas_ws == second.blas_ws);
        for ([_]u64{ first.keys, first.score, first.tmax, first.pbufs.tpos, first.pbufs.cand }, [_]u64{ second.keys, second.score, second.tmax, second.pbufs.tpos, second.pbufs.cand }) |x, y| try testing.expectEqual(case.share_indexer, x == y);
        for ([_]u64{ first.cidx, first.cidxp, first.ktop, first.pool, first.bmax, first.pidx, first.every }, [_]u64{ second.cidx, second.cidxp, second.ktop, second.pool, second.bmax, second.pidx, second.every }) |x, y| try testing.expect(x != y);
        try testing.expectEqual(second.every, second.pbufs.every);
        if (case.cap == first.cap and case.max_comp == first.max_comp) {
            var saved: usize = 0;
            if (case.share_blas) saved += 32 << 20;
            if (case.share_indexer) saved += 33_948_936;
            try testing.expectEqual(after_first.used - saved, a.used - after_first.used);
        }
    }
}

/// error.NotPortedYet with its site on stderr (a request that reaches a path the port lacks names it in the log).
fn notPorted(src: std.builtin.SourceLocation) error{NotPortedYet} {
    std.debug.print("{{\"not_ported\": \"{s}:{d}\"}}\n", .{ src.file, src.line });
    return error.NotPortedYet;
}
