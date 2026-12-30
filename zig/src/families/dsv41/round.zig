//! A decode round on one TP rank: the served build's RoundDecoder (rounds.py) for the rows of one or more streams' windows,
//! with the served switches (hc fused with the Sinkhorn half deferred and the posted mixes' dots on it; glue, rot_q,
//! rot_attn, rot_wob, idx, comp, rowmm on; hc_rot and SHARED_OVERLAP off): the rows' streams from their token ids
//! (embed_init), then a stretch at a time (cut before each Engram layer) every layer's attention mixes with the last
//! sublayer's post fused in, its DSpark tap, attention (_attention2 and _kv_idx: the q norm with the window KV into the
//! ring and the rotations folded in, q's RoPE in wq_b's epilogue, the compressor and the indexer, the sparse attention
//! whose merge applies the inverse RoPE and rotates wo_a's inputs, wo_a's epilogue rotating wo_b's), its gather, the
//! FFN mixes, the MoE and its gather; a stretch's last post alone; the head on every row. The served side streams (the
//! Sinkhorn half, the L2 prefetches) run in this stream's order here, the RDMA gathers are NCCL all-gathers (the same
//! bytes), and the round's index arithmetic (rounds.py _ix: integer ops on the positions and the stream's extent) is
//! made on the host. A node of the four-node 2D split takes its column parts and their exchanges through round2d.zig's
//! hooks (Engine.two).
const std = @import("std");
const gpu = @import("gpu");
const prompt = @import("prompt.zig");
const weights = @import("weights.zig");
const tri = @import("tri.zig");
const tri_basic = @import("tri_basic.zig");
const tri_hc = @import("tri_hc.zig");
const tri_norm = @import("tri_norm.zig");
const tri_attn = @import("tri_attn.zig");
const tri_index = @import("tri_index.zig");
const exl3_linear = @import("exl3_linear.zig");
const exl3_experts = @import("exl3_experts.zig");
const dense = @import("dense.zig");
const r9700 = @import("r9700.zig");
const round2d = @import("round2d.zig");
const exl3_experts2d = @import("exl3_experts2d.zig");
const engram = @import("engram.zig");
const exact = @import("exact.zig");
const ops_mod = @import("ops.zig");
const rank_phase = @import("rank_phase.zig");
const loop_mod = @import("loop.zig");
const coll = @import("coll.zig");
const index_rows = @import("prefill_index_rows.zig");

const sampling = @import("sampling.zig");
const HeadPayload = struct { full: usize = 0, pairs: usize = 0, candidates: usize = 0 };

const Engine = prompt.Engine;
const two2d = prompt.two2d;
const Chunk = prompt.Chunk;
const Caches = prompt.Caches;

const SharedSide = struct {
    stream: gpu.Stream,
    fork: gpu.Event,
    join: gpu.Event,
    unjoined: bool = false, // eager submissions only; captured work cannot execute until instantiation and replay

    fn init(e: *const Engine) !SharedSide {
        var stream = try gpu.Stream.init(e.d, true);
        errdefer stream.deinit();
        var fork = try gpu.Event.init(e.d, false);
        errdefer fork.deinit();
        return .{ .stream = stream, .fork = fork, .join = try gpu.Event.init(e.d, false) };
    }

    fn joinMain(side: *SharedSide, main: gpu.Stream) !void {
        try side.join.record(side.stream);
        try main.wait(side.join);
        side.unjoined = false;
    }

    fn drainUnjoined(side: *SharedSide) !void {
        if (!side.unjoined) return;
        try side.stream.synchronize();
        side.unjoined = false;
    }
};

/// kernels.ROUND_ROWS (TF_DS_ROUND_ROWS unset: TF_DS_DECODE_ROWS, 16): a round's rows at most.
pub const max_rows = 48; // the most rows any round-row setting (Engine.round_rows) gives a round
/// The served round-row bound when TF_DS_ROUND_ROWS is unset (kernels.DECODE_ROWS); the four-node lane serves 48.
pub const default_rows = 16;
/// graph.py BUCKET_MIN (TF_DS_BUCKET_MIN unset).
pub const bucket_min = 1024;
/// The window ring's rows a slot (model.py: window + RING_EXTRA).
const ring_extra = prompt.ring_extra;
/// The compressor's positional store's rows a slot (model.py RAW).
const raw_rows = prompt.raw_rows;

/// graph.py bucket_for: the context bucket of a round whose deepest row sees n positions, in a pool of `cap`.
pub fn bucketFor(n: usize, cap: usize) usize {
    var b: usize = bucket_min;
    while (b < n) b *= 2;
    return @min(b, @max(cap, bucket_min));
}

/// The points a round exchanges or ends with, in the order the served build's recorder sees them (a checker's hook).
/// (route_in: the gate's chunk sums the routing read, fp32 [R, kc, E] (kc = tri_norm.gateParts; 0: logits [R, E]);
/// route_pick / route_wts: its picks (int32) and weights (fp32), [R, slots] with the shared expert last)
pub const Point = enum { engram_proj, engram_gather, attn_in, attn_out, attn_gather, moe_in, moe_out, route_in, route_pick, route_wts, moe_gather, head_cols, head_gather, logits, taps };

/// A checker of a round's buffers between its steps (synchronized first by the checker): false stops the round.
pub const Probe = struct {
    ctx: *anyopaque,
    at: *const fn (ctx: *anyopaque, what: Point, layer: usize, dev: u64) anyerror!bool,
    /// A layer harness's re-anchoring (tf-dsv41-layer --anchor): before layer `layer` it may write reference streams
    /// over h (bf16 [R, hc, D]) and the carried pre-mix over pre (fp32 [R, hc]); true drops the pending post, so the
    /// layer starts from the reference.
    anchor: ?*const fn (ctx: *anyopaque, layer: usize, h: u64, pre: u64) anyerror!bool = null,
    /// A layer harness's dump of a buffer no checked point holds (tf-dsv41-layer --dump): `name`, the engine's shape and
    /// dtype (an index layer's selection).
    put: ?*const fn (ctx: *anyopaque, name: []const u8, layer: usize, dev: u64, shape: []const i64, dtype: []const u8) anyerror!void = null,

    fn check(pb: ?Probe, what: Point, layer: usize, dev: u64) !void {
        const p = pb orelse return;
        if (!try p.at(p.ctx, what, layer, dev)) return error.RoundMismatch;
    }

    fn dump(pb: ?Probe, name: []const u8, layer: usize, dev: u64, shape: []const i64, dtype: []const u8) !void {
        const p = pb orelse return;
        const f = p.put orelse return;
        try f(p.ctx, name, layer, dev, shape, dtype);
    }

    fn reanchor(pb: ?Probe, layer: usize, h: u64, pre: u64) !bool {
        const p = pb orelse return false;
        const f = p.anchor orelse return false;
        return f(p.ctx, layer, h, pre);
    }
};

/// A round's rows: token ids at positions pos. One stream's (consecutive positions) in pool slot 0 with its extent [base,
/// end) of positions; or a concurrent round's (MultiDecoder: several streams' windows, each window's rows contiguous):
/// each row's pool slot and its stream's extent, and each window's first row with its stream's ids through the window.
pub const Rows = struct {
    ids: []const i64,
    pos: []const i64,
    base: i64 = 0,
    end: i64 = 0,
    slots: ?[]const i64 = null,
    bases: ?[]const i64 = null,
    ends: ?[]const i64 = null,
    windows: ?[]const Window = null,
    /// TF_DS_HEAD_ARGMAX: how the round's head ends, as agreed in the verify frame.
    head: HeadMode = .full,
    head_want: u8 = 0,
    greedy: bool = false,

    fn slotOf(r: Rows, i: usize) i64 {
        return if (r.slots) |v| v[i] else 0;
    }
    fn baseOf(r: Rows, i: usize) i64 {
        return if (r.bases) |v| v[i] else r.base;
    }
    fn endOf(r: Rows, i: usize) i64 {
        return if (r.ends) |v| v[i] else r.end;
    }
};

/// A window of a concurrent round: its first row, its rows, its stream's ids through the window (Engram's n-grams).
pub const Window = struct { row: usize, n: usize, seq: []const i32 };

/// TF_DS_HEAD_ARGMAX: how a round's head ends; full = the logits gather, the rest exchange the halves' small results.
pub const HeadMode = enum(u8) { full = 0, argmax = 1, check = 2, candidates = 3, check_candidates = 4 };

/// A rank's half-argmax pair (glue_argmax_half's 8-byte output, head_merge's input); a candidate pair shares it.
pub const HeadPair = sampled_head.HeadPair;
const sampled_head = @import("sampled_head.zig");

/// A sampled round's candidate row: a u64 flag, then `sampling.max_candidates` (value, id) pairs, padded to 16 bytes.
pub const cand_slots = sampled_head.cand_slots;
pub const cand_stride = sampled_head.cand_stride;

/// Host copy of tf_ds_glue_argmax_half: a half's first largest, a NaN never larger; `first` marks vocab 0's half.
pub fn halfArgmax(row: []const f32, first: bool) HeadPair {
    var bv: f32 = -std.math.inf(f32);
    var bi: u32 = 0x7fffffff;
    for (row, 0..) |v, i| {
        if (v == v and (v > bv or (v == bv and i < bi))) {
            bv = v;
            bi = @intCast(i);
        }
    }
    if (first and row.len > 0 and row[0] != row[0]) return .{ .v = row[0], .id = 0 };
    return .{ .v = bv, .id = bi };
}

/// Host copy of tf_ds_glue_head_merge: the ranks' half pairs into out[0..rows] -- argmaxRows' answer over the halves.
pub fn mergeHalfArgmax(pairs: []const HeadPair, rows: usize, world: usize, half: usize, out: []u32) void {
    for (0..rows) |r| {
        const v0 = pairs[r].v;
        if (v0 != v0) {
            out[r] = 0;
            continue;
        }
        var bv = v0;
        var bi: u32 = pairs[r].id;
        for (1..world) |k| {
            const p = pairs[k * rows + r];
            const id: u32 = @intCast(k * half + @as(usize, p.id));
            if (p.v > bv or (p.v == bv and id < bi)) {
                bv = p.v;
                bi = id;
            }
        }
        out[r] = bi;
    }
}

pub const candFlag = sampled_head.candFlag;
pub const candPair = sampled_head.candPair;
pub const mergeCandidates = sampled_head.mergeCandidates;

/// The index tensors rounds.py's _ix makes from a round's inputs, by row (int64 [R] each, gi [R, 2]).
const Glue = enum(u8) { wslot, wbase, cbase1, ctarget1, gpos1, vis1, cbase2, ctarget2, gpos2, vis2, rslot, gi };
const glue_n = @as(usize, @backingInt(Glue.gi)) + 2; // gi (the last) takes two

/// The fewest rows a round exchanges its Engram rows at: one row saves too few bytes to pay for the second gather.
const engram_rows_min = 2;

/// Whether a round of `rows` rows runs engramByRows: one answer for both ranks, from the rows in Graphs.Key.
fn engramRowsOn(e: *const Engine, rows: usize) bool {
    return e.round_engram != .off and rows >= engram_rows_min;
}

/// R rounded up to even: a row of R int64 at that stride starts 16-byte aligned.
fn evenRows(r: usize) usize {
    return (r + 1) & ~@as(usize, 1);
}

/// A round's buffers for up to max_rows rows (Python allocates them a round; their contents never carry over).
pub const Round = struct {
    r: usize = 0,
    bucket: usize = 0,
    glue: u64, // int64 [glue_n, max_rows]
    // RoundDecoder.inputs: one int64 buffer of five rows (ids, positions, slots, the extent's base and end). The
    // served [5, R] puts the positions R * 8 bytes in, 16-byte aligned at even R only. Here each row is R rounded up
    // to even, so they always are: the HIP Triton kit holds the aligned variants of the kernels that read them (a
    // pointer's alignment is a specialization, not the math)
    inputs: u64,
    ids: u64 = 0,
    pos: u64 = 0,
    zero: u64, // int64 [1] = 0: m._zero, sparse_attn's WLO in ring mode
    // the streams and the mHC state
    h: u64,
    h_alt: u64,
    x: u64,
    part: u64,
    pre: u64,
    pre_a: u64,
    pre_f: u64,
    post: u64,
    comb: u64,
    // attention
    qa: u64, // bf16 [R, q_lora]
    ykv: u64, // bf16 [R, head_dim]
    ckv: u64, // the compressor's kv projection: bf16 (ratio 1) or fp32 [R, head_dim]
    cgate: u64, // fp32 [R, head_dim]
    qr: u64, // bf16 [R, q_lora]
    kout: u64, // bf16 [R, head_dim]: q_kv_norm's KV rows
    xhq: u64, // fp16 [wq_b, idx_wq_b][R, q_lora]: their rotated input rows (q_proj's group buffers)
    q: u64, // bf16 [R, heads, head_dim]
    iq: u64, // bf16 [R, index_heads, index_head_dim]
    iq4: u64, // its fp4_qd bytes
    iw: u64, // bf16 [R, index_heads]
    keys: u64, // int64 [R, nb]
    score: u64, // fp32 [R, nb]
    cand: u64, // u8 [R, nb / candidate_block]
    has_cand: bool = false,
    // past candidate_blocks blocks (TF_DS_CAND_ONLY, served on): the candidate source's block maxima, their top blocks
    // and the pool as block ids (int32 [R, candidate_blocks], -1 none) the later layers score alone
    bmax: u64, // fp32 [R, nb / candidate_block]
    pidx: u64, // int64 [R, candidate_blocks]
    cblk: u64, // int32 [R, candidate_blocks]
    has_cblk: bool = false,
    cidx: u64, // int64 [R, index_topk]
    kk: usize = 0,
    ktop: u64, // int64 [R, index_topk]: torch's top-k values
    tmax: u64, // int64 [R, nb / 64]: each 64-key tile's largest key (past TOPK_FUSED_MAX keys)
    pbufs: tri_index.PrunedBufs, // topk_select_pruned's tpos [R, k], cand [R, k * 64] and every [R]
    kvg: u64, // fp32 [R, 2, head_dim]: the group's positional-store rows
    sg: u64,
    lat2: u64, // bf16 [R, head_dim]: the pair's weighted sum
    lat: u64, // bf16 [R, head_dim]: the compressed latent
    ikp: u64, // bf16 [R, index_head_dim]: idx_wk's projection
    ik: u64, // bf16 [R, index_head_dim]: the index key
    o: u64, // bf16 [R, heads, head_dim]
    pm_: u64, // fp32 [R, heads, 8]: the split keys' partials
    pl_: u64,
    po_: u64, // fp32 [R, heads, 8, head_dim]
    xhwo: u64, // fp16 [wo_a group][R, K]: wo_a's rotated input rows (the merge writes them)
    xb: u64, // fp16 [R, wo_b.k]: wo_b's rotated input rows (wo_a's epilogue writes them)
    u: u64, // bf16 [R, groups * o_lora]
    pa: u64, // fp32 [R, D]
    ga: u64, // fp32 [world, R, D]
    // MoE
    gl: u64, // fp32 [R, D / 256, experts]: the gate's chunk sums
    pick: u64, // int32 [R, slots]
    mw: u64, // fp32 [R, slots]
    // Routed picks and weights [R, slots - 1] when the shared expert runs separately or its table slot is skipped.
    pick_r: u64 = 0,
    mw_r: u64 = 0,
    // A separate shared expert's gate / up (fp32 [R, I]) and their activation (bf16 [R, I]).
    sh_g: u64 = 0,
    sh_u: u64 = 0,
    sh_h: u64 = 0,
    sh_y: u64 = 0, // an edited shared down's rows before their edit (fp32 [R, D]; zero when no block is edited)
    shared_overlap: bool = false,
    shared_side: ?SharedSide = null,
    // this round leaves the shared expert out (skip_file; its sum is then not the model's): bit 0 in the blocks that
    // hold it in the table, bit 1 in the blocks that have it apart (Layer.shared)
    skip_shared: u8 = 0,
    mw_z: u64 = 0, // fp32 [R, slots]: a fused block's weights, the shared slot's 0 (its column stays zero)
    pm: u64, // fp32 [R, D]
    gm: u64, // fp32 [world, R, D]
    // Engram
    e_in: u64, // bf16 [R, cols * engram_head_dim]: the rows read for this rank's hash columns
    ek: u64, // fp32 [R, engram_wkv.n]
    ekg: u64, // fp32 [world, R, engram_wkv.n]
    ekv: u64, // bf16 [R, engram_wkv.n]
    ekv_ref: u64 = 0, // TF_DS_ROUND_ENGRAM_ROWS=check: bf16 [Engram layers, 2, R, engram_wkv.n] (ekvRef)
    // the head and the taps
    xc: u64, // bf16 [R, D]
    hl: u64, // fp32 [R, columns]
    hg: u64, // fp32 [world, R, columns]
    logits: u64, // fp32 [R, world * columns]: the rows' logits, the ranks' columns in rank order
    // TF_DS_HEAD_ARGMAX: the pairs' gather [world, R] (8 B a row) and its send buffer; amax = the merge's u32 [R] out
    hp: u64,
    hpair: u64,
    // TF_DS_HEAD_ARGMAX sampled rounds: the candidates' send buffer and their gather; want = each half's top count
    hc: u64,
    hcr: u64,
    head_payload: HeadPayload = .{},
    want: u8,
    head: HeadMode,
    amax: u64,
    taps: u64, // bf16 [R, taps * D]
    loop_on: bool = false, // selected per round by the model, before capture or eager execution
    // wo_a's suh concatenated a layer (wo_a_rot: torch.cat of the slices' suh, cached on the layer)
    wo_suh: []u64,
    sink: tri_hc.Sink,
    // the mixes' side work (their dots and the Sinkhorn: useSide) on a stream of its own, joined at the next mix
    side: ?gpu.Stream = null,
    join: ?gpu.Event = null,
    side_out: bool = false,
    // the paced L2 prefetch (usePrefetch): the next kernels' weights touched into L2 on a stream of its own
    pf: ?gpu.Stream = null,
    pf_fork: ?gpu.Event = null,
    pf_join: ?gpu.Event = null,
    pf_out: bool = false,
    pf_pending: ?ops_mod.Prefetch = null, // a gather site's prefetch waiting for its gather's stage (gatherPf)
    // the attention side stream (useAttnSide, TF_DS_ATTN_SIDE): a compressed layer's kv source work beside q's linears
    cside: ?gpu.Stream = null,
    cfork: ?gpu.Event = null,
    cjoin: ?gpu.Event = null,
    cgz: u64 = 0, // its split-K partials (the indexer keys' linear: ch.gz is wq_b's meanwhile)
    timer: ?*PhaseTimer = null, // eager rounds' GPU time by phase (a profile)
    rank_phase_buf: u64,
    rank_phase_layer: ?usize,
    rank_phase_path: rank_phase.Sample.Path,
    // a profile's GPU clocks a round (Model.useClock): at the forward's start, then before and after each stretch
    // a profile's kernel launches by the phase they end in (eager rounds: in a graph only its capture launches)
    launches: [32]u64 = @splat(0),
    launch_mark: u64 = 0,
    clk_layers: bool = false, // a clock at each layer's end alone (tag 64 + the layer), TF_DS_CLOCK_MARKS=2
    clk_marks: bool = false,
    clk_ratio: ?u8 = null, // phase clocks only in the layers of this compress ratio (TF_DS_CLOCK_MARKS=3: ratio 2)
    cur_ratio: u8 = 0, // the layer a stretch is on (its compress ratio) // clocks at every phase mark too (Model.useClock(true)), not only around the stretches
    clk: u64 = 0, // [1 + 2 * max_clocks] u64: the count, then each clock and its phase (PhaseTimer.Phase or clock_*)

    /// Where the round writes its attention partial and the MoE's [r, D] (fp32): pa / pm, or on HIP their gathers' own
    /// blocks (Engine.sendOf: in-place gathers); the gathers send from the same place.
    fn attnOut(rd: *const Round, e: *const Engine) u64 {
        return e.sendOf(rd.pa, rd.ga, rd.r * e.c.hidden * 4);
    }
    fn moeOut(rd: *const Round, e: *const Engine) u64 {
        return e.sendOf(rd.pm, rd.gm, rd.r * e.c.hidden * 4);
    }

    fn allocSharedScratch(rd: *Round, e: *const Engine, a: *prompt.Arena, skip_table: bool) !void {
        const R = e.round_rows;
        rd.pick_r = 0;
        rd.mw_r = 0;
        rd.sh_g = 0;
        rd.sh_u = 0;
        rd.sh_h = 0;
        const shared = for (e.w.layers) |lay| {
            if (lay.shared) |sh| break sh;
        } else null;
        if (shared == null and !skip_table) return;
        const bytes = R * (e.slots() - 1) * 4;
        rd.pick_r = try a.take(bytes);
        rd.mw_r = try a.take(bytes);
        const sh = shared orelse return;
        rd.sh_g = try a.take(R * sh.w1.n * 4);
        rd.sh_u = try a.take(R * sh.w3.n * 4);
        rd.sh_h = try a.take(R * sh.w1.n * 2);
    }

    pub fn init(e: *const Engine, a: *prompt.Arena, gpa: std.mem.Allocator, context_cap: usize) !Round {
        const c = e.c;
        const w = e.w;
        const R = e.round_rows;
        if (R < default_rows or R > max_rows) return error.BadRoundRows;
        const d = c.hidden;
        const hc = c.hc;
        const hd = c.head_dim;
        const hl = e.heads();
        const l0 = w.layers[0];
        const nb_max = bucketFor(context_cap, context_cap); // (a stream reaches context_cap positions at most)
        var rd: Round = undefined;
        rd.loop_on = false;
        rd.r = 0;
        rd.rank_phase_buf = 0;
        rd.rank_phase_layer = null;
        rd.rank_phase_path = .eager;
        // the profile's clocks off until Model.useClock (rd starts undefined: a field default does not apply)
        rd.launches = @splat(0);
        rd.launch_mark = 0;
        rd.clk_layers = false;
        rd.clk_marks = false;
        rd.clk_ratio = null;
        rd.cur_ratio = 0;
        rd.clk = 0;
        rd.bucket = 0;
        rd.has_cand = false;
        rd.kk = 0;
        rd.glue = try a.take(glue_n * max_rows * 8); // glue rows at max_rows apart
        rd.inputs = try a.take(5 * evenRows(R) * 8);
        rd.ids = rd.inputs;
        rd.pos = rd.inputs;
        rd.zero = try a.take(8);
        try prompt.fill(e, rd.zero, 0, 8);
        rd.h = try a.take(R * hc * d * 2);
        rd.h_alt = try a.take(R * hc * d * 2);
        rd.x = try a.take(R * d * 2);
        rd.part = try a.take(R * tri_basic.hc_blocks * 32 * 4);
        const hc_cnt = try a.take(64 * 4); // _hc_fused's arrival counters (tri_hc.Sink.cnt), zero; launches leave them zero
        try prompt.fill(e, hc_cnt, 0, 64 * 4);
        if (std.c.getenv("TF_HC_FUSE")) |v| tri_hc.fuse = std.mem.eql(u8, std.mem.span(v), "1"); // every rank alike (default off)
        rd.pre = try a.take(R * hc * 4);
        rd.pre_a = try a.take(R * hc * 4);
        rd.pre_f = try a.take(R * hc * 4);
        rd.post = try a.take(R * hc * 4);
        rd.comb = try a.take(R * hc * hc * 4);
        rd.qa = try a.take(R * c.q_lora * 2);
        rd.ykv = try a.take(R * hd * 2);
        rd.ckv = try a.take(R * hd * 4);
        rd.cgate = try a.take(R * hd * 4);
        rd.qr = try a.take(R * c.q_lora * 2);
        rd.kout = try a.take(R * hd * 2);
        rd.xhq = try a.take(2 * R * c.q_lora * 2);
        rd.q = try a.take(R * hl * hd * 2);
        rd.iq = try a.take(R * c.index_heads * c.index_head_dim * 2);
        rd.iq4 = try a.take(R * c.index_heads * c.index_head_dim * 2);
        rd.iw = try a.take(R * c.index_heads * 2);
        rd.keys = try a.take(R * nb_max * 8);
        rd.score = try a.take(R * nb_max * 4);
        rd.cand = try a.take(R * (nb_max / c.candidate_block + 1));
        rd.bmax = try a.take(R * (nb_max / c.candidate_block + 1) * 4);
        rd.pidx = try a.take(R * c.candidate_blocks * 8);
        rd.cblk = try a.take(R * c.candidate_blocks * 4);
        rd.has_cblk = false;
        rd.cidx = try a.take(R * c.index_topk * 8);
        rd.ktop = try a.take(R * c.index_topk * 8);
        rd.tmax = try a.take(R * (nb_max / tri_index.tile + 1) * 8);
        rd.pbufs = .{ .tpos = try a.take(R * c.index_topk * 8), .cand = try a.take(R * c.index_topk * tri_index.tile * 8), .every = try a.take(R * 8) };
        {
            // topk_select_pruned's `every`: a visible count past every tile position (torch.full, each call)
            var ev: [max_rows]i64 = @splat(tri_index.every_vis);
            try prompt.upload(e, rd.pbufs.every, &ev, R * 8);
        }
        rd.kvg = try a.take(R * 2 * hd * 4);
        var cgz: usize = 1;
        for (w.layers) |lay| if (lay.idx_wk) |iwk| {
            cgz = @max(cgz, exl3_linear.zFloats(&.{iwk}, R));
        };
        rd.cgz = try a.take(cgz * 4);
        rd.sg = try a.take(R * 2 * hd * 4);
        rd.lat2 = try a.take(R * hd * 2);
        rd.lat = try a.take(R * hd * 2);
        rd.ikp = try a.take(R * c.index_head_dim * 2);
        rd.ik = try a.take(R * c.index_head_dim * 2);
        rd.o = try a.take(R * hl * hd * 2);
        rd.pm_ = try a.take(R * hl * tri_attn.attn_splits * 4);
        rd.pl_ = try a.take(R * hl * tri_attn.attn_splits * 4);
        rd.po_ = try a.take(R * hl * tri_attn.attn_splits * hd * 4);
        var wo_k: usize = 0;
        for (l0.wo_a[0..l0.groups]) |wo| wo_k += wo.k;
        rd.xhwo = try a.take(R * wo_k * 2);
        rd.xb = try a.take(R * l0.wo_b.k * 2);
        rd.u = try a.take(R * l0.groups * l0.wo_a[0].n * 2);
        rd.pa = try a.take(R * d * 4);
        rd.ga = try a.take(e.world * R * d * 4);
        rd.gl = try a.take(R * (d / 256) * c.experts * 4);
        rd.pick = try a.take(R * e.slots() * 4);
        rd.mw = try a.take(R * e.slots() * 4);
        rd.pm = try a.take(R * d * 4);
        rd.gm = try a.take(e.world * R * d * 4);
        try rd.allocSharedScratch(e, a, canSkipTable(e, std.c.getenv("TF_DS_ROUND_TWICE")));
        rd.sh_y = 0;
        rd.shared_overlap = false;
        rd.shared_side = null;
        rd.mw_z = 0;
        for (w.layers) |lay| if (lay.shared_fused) {
            rd.mw_z = try a.take(R * e.slots() * 4);
            try prompt.fill(e, rd.mw_z, 0, R * e.slots() * 4);
            break;
        };
        // an edited down's rows before their edit (prompt.SharedBufs.y)
        for (w.layers) |lay| if (lay.shared) |sh| if (sh.edit != null) {
            rd.sh_y = try a.take(R * d * 4);
            break;
        };
        rd.e_in = 0;
        rd.ek = 0;
        rd.ekg = 0;
        rd.ekv = 0;
        rd.ekv_ref = 0;
        for (w.layers) |lay| {
            const ew = lay.engram_wkv orelse continue;
            rd.e_in = try a.take(R * ew.k * 2);
            const en = if (two2d(e)) |tw| tw.engramWidth() else ew.n; // the summed projection's width (2D: both pairs')
            rd.ek = try a.take(R * ew.n * 4);
            rd.ekg = try a.take(e.world * R * en * 4);
            rd.ekv = try a.take(R * en * 2);
            if (e.round_engram == .check) rd.ekv_ref = try a.take(c.engram_layers.slice().len * 2 * R * en * 2);
            break;
        }
        rd.xc = try a.take(R * d * 2);
        const hh = if (two2d(e)) |tw| tw.hw[0] + tw.hw[1] else w.head.n; // a rank's vocabulary half (2D: both pairs' parts)
        rd.hl = try a.take(R * w.head.n * 4);
        rd.hg = try a.take(e.world * R * hh * 4);
        rd.logits = try a.take(R * e.world * hh * 4);
        rd.hp = try a.take(R * 8);
        rd.hpair = try a.take(e.world * R * 8);
        rd.hc = try a.take(R * cand_stride);
        rd.hcr = try a.take(e.world * R * cand_stride);
        rd.want = 0;
        rd.head = .full;
        rd.amax = 0;
        rd.taps = try a.take(R * @max(c.dspark_taps.slice().len, 1) * d * 2);
        // wo_a_rot's suh: the slices' suh one after another (torch.cat's bytes)
        rd.wo_suh = try gpa.alloc(u64, w.layers.len);
        for (w.layers, 0..) |lay, li| {
            var k: usize = 0;
            for (lay.wo_a[0..lay.groups]) |wo| k += wo.k;
            const dst = try a.take(k * 2);
            var off: usize = 0;
            for (lay.wo_a[0..lay.groups]) |wo| {
                try gpu.copyD2DAsync(e.d, e.s.handle, dst + off * 2, wo.suh, wo.k * 2);
                off += wo.k;
            }
            rd.wo_suh[li] = dst;
        }
        var ev = try gpu.Event.init(e.d, false);
        errdefer ev.deinit();
        // the Sinkhorn half's side stream is this stream (useSide gives it one of its own): its launches keep their
        // order and plain (no-PDL) launches
        rd.sink = .{ .s = e.s, .fork = ev, .cnt = hc_cnt };
        rd.side = null;
        rd.join = null;
        rd.side_out = false;
        rd.pf = null;
        rd.pf_fork = null;
        rd.pf_join = null;
        rd.pf_out = false;
        rd.pf_pending = null;
        rd.cside = null;
        rd.cfork = null;
        rd.cjoin = null;
        rd.head_payload = .{};
        rd.timer = null;
        return rd;
    }

    pub fn useSide(rd: *Round, e: *const Engine) !void {
        if (tri_hc.inline_mix) return error.HcInlineHasNoSide; // (TF_DS_HC_INLINE: no side work is left)
        if (rd.side != null) return;
        var s = try gpu.Stream.init(e.d, true);
        errdefer s.deinit();
        rd.join = try gpu.Event.init(e.d, false);
        rd.side = s;
        rd.sink.s = s;
    }

    pub fn dropSide(rd: *Round, e: *const Engine) void {
        if (rd.join) |*j| j.deinit();
        if (rd.side) |*s| s.deinit();
        rd.join = null;
        rd.side = null;
        rd.sink.s = e.s;
    }

    /// TF_DS_ATTN_SIDE: a compressed layer's kv source work and the indexer's weights on a side stream; same bytes.
    pub fn useAttnSide(rd: *Round, e: *const Engine) !void {
        if (rd.cside != null) return;
        var s = try gpu.Stream.init(e.d, true);
        errdefer s.deinit();
        var f = try gpu.Event.init(e.d, false);
        errdefer f.deinit();
        rd.cjoin = try gpu.Event.init(e.d, false);
        rd.cfork = f;
        rd.cside = s;
    }

    pub fn dropAttnSide(rd: *Round) void {
        if (rd.cfork) |*x| x.deinit();
        if (rd.cjoin) |*x| x.deinit();
        if (rd.cside) |*s| s.deinit();
        rd.cfork = null;
        rd.cjoin = null;
        rd.cside = null;
    }

    /// TF_DS_SHARED_OVERLAP=1 (default off): HIP target decode only. Open the side stream lazily, before any capture
    /// of a round that actually runs a separate shared expert locally.
    pub fn enableSharedOverlap(rd: *Round, e: *const Engine) void {
        if (gpu.backend != .hip) return;
        const v = std.c.getenv("TF_DS_SHARED_OVERLAP") orelse return;
        if (!std.mem.eql(u8, std.mem.span(v), "1")) return;
        for (e.w.layers) |lay| if (lay.shared != null and !lay.shared_fused) {
            rd.shared_overlap = true;
            return;
        };
    }

    pub fn dropSharedSide(rd: *Round) void {
        if (rd.shared_side) |*side| {
            side.join.deinit();
            side.fork.deinit();
            side.stream.deinit();
            rd.shared_side = null;
        }
    }

    pub fn drainSharedSide(rd: *Round) !void {
        if (rd.shared_side) |*side| try side.drainUnjoined();
    }

    /// The paced L2 prefetch, as the served build's trace shows it: three launches a layer on a stream of its own, each
    /// touching the next kernels' weights into L2 while the current ones run (after the q/kv linears: wo_a and wo_b;
    /// after wo_b: the router; after the experts: the next layer's input linears). It writes nothing.
    pub fn usePrefetch(rd: *Round, e: *const Engine) !void {
        if (rd.pf != null) return;
        var s = try gpu.Stream.init(e.d, true);
        errdefer s.deinit();
        rd.pf_fork = try gpu.Event.init(e.d, false);
        rd.pf_join = try gpu.Event.init(e.d, false);
        rd.pf = s;
    }

    pub fn dropPrefetch(rd: *Round) void {
        if (rd.pf_fork) |*x| x.deinit();
        if (rd.pf_join) |*x| x.deinit();
        if (rd.pf) |*s| s.deinit();
        rd.pf_fork = null;
        rd.pf_join = null;
        rd.pf = null;
    }

    /// These ranges touched into L2 behind the work queued so far, on the prefetch stream.
    /// One paced L2 prefetch launch on its stream: `ranges` in order, the last one cut where the launch reaches `budget`
    /// bytes (the served launches move at most 16 MiB, 8 MiB behind wo_b).
    fn prefetch(rd: *Round, e: *const Engine, ranges: []const [2]u64, budget: u64, at_gather: bool) !void {
        if (rd.pf == null) return;
        var a: ops_mod.Prefetch = .{};
        var left = budget;
        for (ranges) |r| {
            if (r[1] == 0 or a.n == 16 or left == 0) continue;
            const take = @min(r[1], left);
            a.ptr[@intCast(a.n)] = r[0];
            a.bytes[@intCast(a.n)] = take;
            a.n += 1;
            left -= take;
        }
        if (a.n == 0) return;
        if (at_gather and two2d(e) == null and !gatherUsesRing(e)) {
            if (rd.pf_pending != null) return error.PrefetchPending;
            rd.pf_pending = a; // forked by gatherPf, between the gather's stage and collect
            return;
        }
        try rd.forkPrefetch(e, a);
    }

    fn forkPrefetch(rd: *Round, e: *const Engine, a: ops_mod.Prefetch) !void {
        const s = rd.pf.?;
        try rd.pf_fork.?.record(e.s);
        try s.wait(rd.pf_fork.?);
        try e.ops.l2Prefetch(s, a);
        try rd.pf_join.?.record(s);
        rd.pf_out = true;
    }

    /// Begins a site's gather and forks any deferred prefetch behind its stage; a failed fork aborts the collectives.
    fn gatherBeginPf(rd: *Round, e: *const Engine, src: u64, dst: u64, count: usize, site: coll.Site) !coll.Coll.Pending {
        const a = rd.pf_pending;
        rd.pf_pending = null;
        const p = try e.comm.gatherBegin(site, src, dst, count, .f32, e.s);
        if (a) |pf| rd.forkPrefetch(e, pf) catch |err| {
            std.log.warn("round: the prefetch fork in {s} {d}'s begun gather failed ({s}); collectives aborted", .{ @tagName(site.phase), site.layer, @errorName(err) });
            e.comm.abort(.device_fault);
            return error.CollectiveFailed;
        };
        return p;
    }

    /// A site's gather, a deferred prefetch forked between its stage and collect; a failed fork aborts the collectives.
    fn gatherPf(rd: *Round, e: *const Engine, src: u64, dst: u64, count: usize, site: coll.Site) !void {
        if (rd.pf_pending == null) return e.gatherF32(src, dst, count, site);
        const p = try rd.gatherBeginPf(e, src, dst, count, site);
        try e.comm.gatherEnd(p, e.s);
    }

    /// The main stream waits for the prefetches forked so far (a stretch ends joined: its graph's every stream).
    fn joinPrefetch(rd: *Round, e: *const Engine) !void {
        if (rd.pf_pending != null) return error.PrefetchPending; // a deferred fork never met its gather
        if (!rd.pf_out) return;
        try e.s.wait(rd.pf_join.?);
        rd.pf_out = false;
    }

    pub const max_clocks = 512;
    pub const clock_start = 250; // the forward's start
    pub const clock_wait = 251; // before a stretch: the GPU waiting on the host since the last clock
    pub const clock_tail = 252; // after a stretch: its work past its last phase

    /// A clock kernel on the main stream (captured into a graph like any kernel, its slot fixed by the round's order).
    fn clock(rd: *Round, e: *const Engine, ph: u8) !void {
        if (rd.clk == 0) return;
        try e.ops.gpuClock(e.s, rd.clk, ph, ph == clock_start, max_clocks);
    }

    fn mark(rd: *Round, e: *const Engine, p: PhaseTimer.Phase) !void {
        if (rd.clk != 0 and rd.clk_marks and (rd.clk_ratio == null or rd.clk_ratio.? == rd.cur_ratio)) {
            const now = gpu.launch.count;
            rd.launches[@backingInt(p)] += now -% rd.launch_mark;
            rd.launch_mark = now;
            try rd.clock(e, @backingInt(p));
        }
        if (rd.timer) |t| try t.mark(e.s, p);
    }

    /// The main stream waits for the side work forked so far.
    fn joinSide(rd: *Round, e: *const Engine) !void {
        if (!rd.side_out) return;
        try e.s.wait(rd.join.?);
        rd.side_out = false;
    }

    fn g(rd: *const Round, k: Glue) u64 {
        return rd.glue + @as(u64, @backingInt(k)) * max_rows * 8;
    }

    /// Engram layer li's block `which` of ekv_ref (0: the projections' gather's sum, 1: the rows exchange's).
    fn ekvRef(rd: *const Round, e: *const Engine, li: usize, which: usize) !u64 {
        const j = std.mem.indexOfScalar(u16, e.c.engram_layers.slice(), @intCast(li)) orelse return error.NotAnEngramLayer;
        return rd.ekv_ref + (2 * j + which) * e.round_rows * e.w.layers[li].engram_wkv.?.n * 2;
    }

    /// Where an Engram layer's own rows are uploaded: this rank's block of engramByRows' gather, or engramWhole's e_in.
    fn engramIn(rd: *const Round, e: *const Engine, li: usize, k: usize) !u64 {
        if (!engramRowsOn(e, rd.r)) return rd.e_in;
        if (k != e.w.layers[li].engram_wkv.?.k) return error.EngramShape;
        return rd.ekg + e.comm.rank * rd.r * k * 2;
    }
};

/// rounds.py _ix's tensors for these rows (each row's slot and extent), made on the host and uploaded in one copy.
fn setGlue(e: *const Engine, rd: *Round, rows: Rows) !void {
    const R = rows.ids.len;
    var hg: [glue_n * max_rows]i64 = @splat(0);
    const rs: i64 = @intCast(e.c.window + ring_extra);
    const raw: i64 = raw_rows;
    for (0..R) |i| {
        const p = rows.pos[i];
        const at = struct {
            fn f(buf: []i64, k: Glue, r: usize) *i64 {
                return &buf[@as(usize, @backingInt(k)) * max_rows + r];
            }
        }.f;
        const slot = rows.slotOf(i);
        const base = rows.baseOf(i);
        // wbase = slot * RS, wslot = wbase + pos % RS
        at(&hg, .wbase, i).* = slot * rs;
        at(&hg, .wslot, i).* = slot * rs + @mod(p, rs);
        // ratio 1: cbase = base, ctarget = cbase + pos, gpos = pos, vis = pos + 1
        at(&hg, .cbase1, i).* = base;
        at(&hg, .ctarget1, i).* = base + p;
        at(&hg, .gpos1, i).* = p;
        at(&hg, .vis1, i).* = p + 1;
        // ratio 2: groups = pos // 2, target = groups if the group is complete else the extent's last row (scratch)
        const cb2 = @divFloor(base, 2);
        const groups = @divFloor(p, 2);
        const scratch = @divFloor(rows.endOf(i), 2) - 1 - cb2;
        at(&hg, .cbase2, i).* = cb2;
        at(&hg, .ctarget2, i).* = cb2 + (if (@mod(p + 1, 2) == 0) groups else scratch);
        at(&hg, .gpos2, i).* = groups * 2;
        at(&hg, .vis2, i).* = @divFloor(p + 1, 2);
        // rslot = slot * RAW + pos % RAW; gi = rbase + (groups * 2 + [0, 1]) % RAW, rbase = slot * RAW
        at(&hg, .rslot, i).* = slot * raw + @mod(p, raw);
        const gi0 = @as(usize, @backingInt(Glue.gi)) * max_rows;
        hg[gi0 + 2 * i] = slot * raw + @mod(groups * 2, raw);
        hg[gi0 + 2 * i + 1] = slot * raw + @mod(groups * 2 + 1, raw);
    }
    try prompt.upload(e, rd.glue, &hg, hg.len * 8);
    // RoundDecoder.set: [ids, pos, slots, base, end] in one copy, each row evenRows(R) long (16-byte aligned)
    const rp = evenRows(R);
    var in: [5 * evenRows(max_rows)]i64 = @splat(0);
    for (0..R) |i| {
        in[i] = rows.ids[i];
        in[rp + i] = rows.pos[i];
        in[2 * rp + i] = rows.slotOf(i);
        in[3 * rp + i] = rows.baseOf(i);
        in[4 * rp + i] = rows.endOf(i);
    }
    try prompt.upload(e, rd.inputs, &in, 5 * rp * 8);
    rd.ids = rd.inputs;
    rd.pos = rd.inputs + rp * 8;
}

/// The layer's RoPE table rows (model.py _cs: the compressed table for a compressed layer).
fn ropeOf(e: *const Engine, lay: weights.Layer) prompt.Rope {
    return if (lay.ratio != 0) e.compressed else e.plain;
}

/// _attention2 with _kv_idx (kv_done: q_kv_norm wrote the window KV), the served switches, xh none (hc_rot off): the
/// layer's attention partial pa [R, D] fp32 from its mixed rows x.
fn attention(e: *const Engine, rd: *Round, ch: *const Chunk, cs: *const Caches, rings: []const u64, sh: *prompt.Shared, li: usize, lora: ?*const loop_mod.State) !void {
    const lay = e.w.layers[li];
    const c = e.c;
    const t = e.t;
    const R = rd.r;
    const hd = c.head_dim;
    const rd_dim = c.rope_dim;
    const hl = e.heads();
    const ratio: usize = lay.ratio;
    const rope = ropeOf(e, lay);
    const ring = rings[li];
    const ring_rows = c.window + ring_extra;
    const pos = rd.pos;
    // attn_in: wq_a, wkv and (a kv source of a compressed layer) the compressor's, one group
    const has_comp = ratio != 0 and lay.comp_wkv != null;
    const ck_dt: exl3_linear.DType = if (ratio == 1) .bf16 else .f32;
    {
        var ls: [4]weights.Linear = undefined;
        var outs: [4]u64 = undefined;
        var lds: [4]usize = undefined;
        var dts: [4]exl3_linear.DType = undefined;
        var n: usize = 0;
        ls[n] = lay.wq_a;
        outs[n] = rd.qa;
        lds[n] = lay.wq_a.n;
        dts[n] = .bf16;
        n += 1;
        ls[n] = lay.wkv;
        outs[n] = rd.ykv;
        lds[n] = hd;
        dts[n] = .bf16;
        n += 1;
        if (has_comp) {
            ls[n] = lay.comp_wkv.?;
            outs[n] = rd.ckv;
            lds[n] = hd;
            dts[n] = ck_dt;
            n += 1;
            if (lay.comp_wgate) |cg| {
                ls[n] = cg;
                outs[n] = rd.cgate;
                lds[n] = hd;
                dts[n] = .f32;
                n += 1;
            }
        }
        const xs = [_]u64{ rd.x, rd.x, rd.x, rd.x };
        const ldxs = [_]usize{ c.hidden, c.hidden, c.hidden, c.hidden };
        try prompt.grouped(e, ch, R, ls[0..n], xs[0..n], ldxs[0..n], outs[0..n], lds[0..n], dts[0..n]);
    }
    if (lora) |lp| try lp.applyWqAWkvLora(e, li, rd.x, rd.qa, rd.ykv, R);
    try rd.mark(e, .a_in);
    // the indexer's top-k takes every entry it scans (short contexts): its selection needs no scores
    const has_idx = ratio != 0 and lay.idx_wq_b != null;
    const nb: usize = if (ratio != 0) rd.bucket / ratio else 0;
    const idx_all = has_idx and li != c.candidate_source and nb <= c.index_topk;
    const need_iq = has_idx and !idx_all;
    // TF_DS_ATTN_SIDE: the compressor's chain and indexer weights on a side stream, joined before the indexer
    const comp_side = rd.cside != null and ratio != 0 and lay.comp_wkv != null;
    if (comp_side) {
        const side = rd.cside.?;
        try rd.cfork.?.record(e.s);
        try side.wait(rd.cfork.?);
        var es = e.*;
        es.s = side;
        es.t.stream = side;
        try compressKv(&es, rd, ch, cs, rd.cgz, lay, li, rope);
        sh.kv_layer = li;
        if (need_iq) try tri_norm.rowmmWts(es.t, rd.x, c.hidden, lay.idx_proj_h, exact.indexScale(c.index_head_dim, c.index_heads), rd.iw, R, c.hidden, c.index_heads);
        try rd.cjoin.?.record(side);
    }
    // q_proj with kv (rot_q): q's RMSNorm writes wq_b's (and the indexer wq_b's) rotated rows and the window KV into
    // the ring in one launch; wq_b's epilogue applies q's RoPE
    {
        var rot: [2]tri_norm.Rot = undefined;
        var calls: [2]exl3_linear.Call = undefined;
        var n: usize = 0;
        const qls = [_]?weights.Linear{ lay.wq_b, if (need_iq) lay.idx_wq_b else null };
        const outs = [_]u64{ rd.q, rd.iq };
        for (qls) |ol| {
            const l = ol orelse continue;
            const xh = rd.xhq + n * R * c.q_lora * 2;
            rot[n] = .{ .suh = l.suh, .h = xh };
            calls[n] = .{ .layer = l, .x = 0, .ldx = 0, .x_dtype = .bf16, .xh = xh, .y = outs[n], .ldy = @intCast(l.n), .y_dtype = .bf16, .counters = 0 };
            if (n == 0 and lora == null) calls[n].rope = .{ .cos = rope.cos, .sin = rope.sin, .pos = pos, .hd = @intCast(hd), .rd = @intCast(rd_dim) };
            n += 1;
        }
        try tri_norm.qKvNorm(t, rd.qa, lay.wq_a.n, lay.q_norm, c.eps, rot[0..n], rd.ykv, lay.kv_norm, rope.cos, rope.sin, pos, ring, ring_rows, rd.g(.wslot), true, rd_dim, rd.qr, rd.kout, R, lay.wq_a.n, hd);
        try prompt.groupedRotatedVerify(e, ch, R, calls[0..n]);
        if (lora) |lp| {
            try lp.applyWqBLora(e, li, rd.qr, rd.q, R);
            try tri_norm.ropeHeads(t, rd.q, rope.cos, rope.sin, pos, rd_dim, false, R, hl, hd);
        }
    }
    // the prefetch: this layer's wo_a and wo_b behind q's linears
    {
        var r: [5][2]u64 = @splat(.{ 0, 0 });
        for (lay.wo_a[0..lay.groups], 0..) |wo, j| r[j] = linearBytes(wo);
        r[4] = linearBytes(lay.wo_b);
        try rd.prefetch(e, &r, prefetch_budget, false);
    }
    try rd.mark(e, .a_q);
    // _kv_idx: the compressor's caches (a kv source) and the indexer's selection
    var comp: tri_attn.Comp = .none;
    var cbase: ?u64 = null;
    if (ratio != 0) {
        const cb_k: Glue = if (ratio == 1) .cbase1 else .cbase2;
        cbase = rd.g(cb_k);
        if (comp_side) {
            try e.s.wait(rd.cjoin.?);
        } else if (lay.comp_wkv != null) {
            try compressKv(e, rd, ch, cs, ch.gz, lay, li, rope);
            sh.kv_layer = li;
        }
        const src = sh.kv_layer orelse return error.NoKvSource;
        const vis = rd.g(if (ratio == 1) .vis1 else .vis2);
        if (idx_all) {
            // topk_indices of every scanned key is 0 .. nb - 1 whatever the scores, then the visible mask (on the
            // device: no host round trip in the round)
            if (nb > 512) return notPorted(@src());
            try e.ops.iotaVis(e.s, vis, rd.cidx, nb, R);
            rd.kk = nb;
        } else if (lay.idx_wq_b != null) {
            const ih = c.index_heads;
            const id = c.index_head_dim;
            const k: tri_index.IndexK = .{ .fp4 = .{ .codes = cs.idx_codes[src], .scales = cs.idx_scales[src] } };
            try tri_norm.ropeHeads(t, rd.iq, rope.cos, rope.sin, pos, rd_dim, false, R, ih, id);
            try tri_attn.fp4QdP2(t, rd.iq, rd.iq4, R * ih * id);
            if (!comp_side) try tri_norm.rowmmWts(t, rd.x, c.hidden, lay.idx_proj_h, exact.indexScale(c.index_head_dim, c.index_heads), rd.iw, R, c.hidden, ih);
            const kk = @min(c.index_topk, nb);
            const pow2 = kk & (kk - 1) == 0;
            const after_src = c.candidate_source < li;
            const top: tri_index.TopK = .{ .top = rd.ktop, .ctx = @ptrCast(@constCast(e)), .run = prompt.torchTopk };
            if (pow2 and after_src and rd.has_cblk) {
                // past the pool's width: the pool's blocks scored alone (the same keys there; the -inf keys elsewhere
                // left out: the same top-k), then the selection
                const nblk = c.candidate_blocks;
                try tri_index.indexKeysCand(t, rd.iq4, k, rd.iw, vis, nb, rd.cblk, nblk, nblk, c.candidate_block, cbase, rd.keys, R, ih, id);
                try tri_index.topkSelect(t, rd.keys, nblk * c.candidate_block, kk, vis, rd.cidx, top, R, nblk * c.candidate_block);
            } else if (pow2 and li != c.candidate_source) {
                // scores -> (the pool's mask) -> top-k keys in one launch, then the selection
                if (after_src and nb > c.candidate_blocks * c.candidate_block) return error.NoCandidatePool;
                const cand: ?tri_index.Cand = if (after_src) (if (rd.has_cand) .{ .mask = rd.cand, .stride = nb / c.candidate_block } else return error.NoCandidatePool) else null;
                if (nb > tri_index.topk_fused_max) {
                    // long buckets: each 64-key tile's maximum too; topk_select_pruned (the k best tiles, or torch's
                    // top-k of every key when there are no more tiles than k)
                    try tri_index.indexKeys(t, rd.iq4, k, rd.iw, vis, nb, cbase, cand, c.candidate_block, rd.tmax, kk, rd.keys, R, ih, id);
                    try tri_index.topkSelectPruned(t, rd.keys, nb, rd.tmax, kk, vis, rd.cidx, rd.pbufs, top, R, nb);
                } else {
                    try tri_index.indexKeys(t, rd.iq4, k, rd.iw, vis, nb, cbase, cand, c.candidate_block, null, kk, rd.keys, R, ih, id);
                    try tri_index.topkSelect(t, rd.keys, nb, kk, vis, rd.cidx, top, R, nb);
                }
            } else if (pow2 and li == c.candidate_source) {
                // the candidate source: the scores, the pool from them, then their keys' top-k
                try tri_index.indexScore(t, rd.iq4, k, rd.iw, vis, nb, rd.score, cbase, false, null, false, R, ih, id);
                const cb = c.candidate_block;
                if (nb > c.candidate_blocks * cb) {
                    // _candidate_blocks: the block maxima (the newest pinned), their candidate_blocks best (ties to the
                    // lower block, ascending), those with a finite maximum as block ids, the rest -1
                    const nbk = (nb + cb - 1) / cb;
                    try e.ops.blockMax(e.s, rd.score, nb, nb, cb, vis, rd.bmax, nbk, R);
                    try e.ops.topkIndices(e.s, rd.bmax, nbk, R, nbk, c.candidate_blocks, rd.pbufs.every, rd.pidx);
                    try e.ops.poolPick(e.s, rd.bmax, nbk, nbk, rd.pidx, c.candidate_blocks, 0, 0, rd.cblk, R);
                    rd.has_cblk = true;
                } else {
                    if (nb % cb != 0) return notPorted(@src()); // _candidates' padded path (buckets are whole blocks)
                    try e.ops.candFast(e.s, rd.score, nb, nb / cb, cb, vis, rd.cand, nb / cb, R);
                    rd.has_cand = true;
                }
                if (nb > tri_index.topk_fused_max) {
                    try tri_index.scoreKeys(t, rd.score, rd.tmax, rd.keys, R, nb);
                    try tri_index.topkSelectPruned(t, rd.keys, nb, rd.tmax, kk, vis, rd.cidx, rd.pbufs, top, R, nb);
                } else {
                    try tri_index.scoreKeys(t, rd.score, null, rd.keys, R, nb);
                    try tri_index.topkSelect(t, rd.keys, nb, kk, vis, rd.cidx, top, R, nb);
                }
            } else return notPorted(@src()); // the scores' topk_indices path (a top-k of no power of two)
            rd.kk = kk;
        }
        comp = .{ .fp4 = .{ .codes = cs.comp_codes[src], .scales = cs.comp_scales[src] } };
    }
    try rd.mark(e, .a_idx);
    // rot_attn: the merge applies the inverse RoPE and writes wo_a's rotated input rows; wo_ab with its fold
    const gk = lay.wo_a[0].k;
    try tri_attn.sparseAttn(t, .{
        .target_decode = true,
        .q = rd.q,
        .out = rd.o,
        .rows = R,
        .h = hl,
        .hd = hd,
        .sink = lay.sink,
        .wsrc = ring,
        .wsrc_rows = ring_rows,
        .wlo = rd.zero,
        .ring = true,
        .comp = comp,
        .idx = if (ratio != 0) rd.cidx else 0,
        .n_idx = if (ratio != 0) rd.kk else 0,
        .pos = pos,
        .scale = prompt.scale(hd),
        .window = c.window,
        .wbase = rd.g(.wbase),
        .cbase = cbase,
        .ring_rows = ring_rows,
        .rot = if (lora == null) .{ .cos = rope.cos, .sin = rope.sin, .rd = rd_dim, .suh = rd.wo_suh[li], .xh = rd.xhwo, .gh = gk / hd } else null,
        .parts = .{ .pm = rd.pm_, .pl = rd.pl_, .po = rd.po_ },
    });
    try rd.mark(e, .a_core);
    const uw = lay.groups * lay.wo_a[0].n;
    if (lora) |lp| {
        // The plain HIP merge leaves O in the attention frame. Both the base projection and the adapter need inverse RoPE.
        try tri_norm.ropeHeads(t, rd.o, rope.cos, rope.sin, pos, rd_dim, true, R, hl, hd);
        var calls: [exl3_linear.gmax]exl3_linear.Call = undefined;
        var col: usize = 0;
        var off: usize = 0;
        for (lay.wo_a[0..lay.groups], 0..) |wo, gi| {
            calls[gi] = .{ .layer = wo, .x = rd.o + gi * gk * 2, .ldx = @intCast(hl * hd), .x_dtype = .bf16, .xh = rd.xhwo + off * 2, .y = rd.u + col * 2, .ldy = @intCast(uw), .y_dtype = .bf16, .counters = 0 };
            col += wo.n;
            off += R * wo.k;
        }
        try exl3_linear.rotMany(e.lin, e.s, calls[0..lay.groups], R, true);
        try prompt.groupedRotatedVerify(e, ch, R, calls[0..lay.groups]);
        try lp.applyWoALora(e, li, rd.o, rd.u, R);
        try rd.mark(e, .a_woa);
        try rd.mark(e, .a_x);
        if (lay.wo_b.dense != 0) {
            try dense.gemv(e.dk orelse return error.NoDenseKernels, e.s, lay.wo_b, rd.u, uw, rd.attnOut(e), c.hidden, R, false);
        } else {
            var cb_call = [_]exl3_linear.Call{.{ .layer = lay.wo_b, .x = rd.u, .ldx = @intCast(uw), .x_dtype = .bf16, .xh = rd.xb, .y = rd.attnOut(e), .ldy = @intCast(lay.wo_b.n), .y_dtype = .f32, .counters = 0 }};
            try exl3_linear.rotMany(e.lin, e.s, &cb_call, R, true);
            try prompt.groupedRotatedVerify(e, ch, R, &cb_call);
        }
        try lp.applyWoBLora(e, li, rd.u, rd.attnOut(e), R);
    } else {
        var calls: [exl3_linear.gmax]exl3_linear.Call = undefined;
        var col: usize = 0;
        var off: usize = 0;
        // a dense wo_b (weights.Linear.dense) reads u as it is: wo_a's epilogue rotates no rows for it
        const dense_wo_b = lay.wo_b.dense != 0;
        if ((dense_wo_b or lay.wo_b_edit != null) and two2d(e) != null) return error.NotPortedYet;
        for (lay.wo_a[0..lay.groups], 0..) |wo, gi| {
            const rot: ?exl3_linear.RotOut = if (two2d(e)) |tw| round2d.woRot(tw, lay, col) else if (dense_wo_b) null else .{ .suh = lay.wo_b.suh, .xh = rd.xb, .ldr = @intCast(lay.wo_b.k), .off = @intCast(col) };
            calls[gi] = .{ .layer = wo, .x = 0, .ldx = 0, .x_dtype = .bf16, .xh = rd.xhwo + off * 2, .y = rd.u + col * 2, .ldy = @intCast(uw), .y_dtype = .bf16, .counters = 0, .rot = rot };
            col += wo.n;
            off += R * wo.k;
        }
        try prompt.groupedRotatedVerify(e, ch, R, calls[0..lay.groups]);
        try rd.mark(e, .a_woa);
        if (two2d(e)) |tw| try round2d.woExchange(tw, e, rd.xb, R); // 2D: the column partner's half of wo_b's input rows
        try rd.mark(e, .a_x);
        if (dense_wo_b) {
            try dense.gemv(e.dk orelse return error.NoDenseKernels, e.s, lay.wo_b, rd.u, uw, rd.attnOut(e), c.hidden, R, false);
        } else {
            var cb_call = [_]exl3_linear.Call{.{ .layer = lay.wo_b, .x = 0, .ldx = 0, .x_dtype = .bf16, .xh = rd.xb, .y = rd.attnOut(e), .ldy = @intCast(lay.wo_b.n), .y_dtype = .f32, .counters = 0 }};
            try prompt.groupedRotatedVerify(e, ch, R, &cb_call);
        }
    }
    // an edited wo_b (edit.zig): this rank's partial rows edited in place, before the gather sums them
    if (lay.wo_b_edit) |ed| try dense.edit(e.dk orelse return error.NoDenseKernels, e.s, ed, rd.attnOut(e), c.hidden, rd.attnOut(e), c.hidden, c.hidden, R, false);
    // LoRA runs the standalone linears, not the shared expert in the routed table.
    const loop_shared = if (lora != null) lay.sharedForLoop() else null;
    const shared = if (loop_shared) |sx|
        [3][2]u64{ linearBytes(sx.w1), linearBytes(sx.w3), linearBytes(sx.w2) }
    else
        [3][2]u64{ lay.experts.shared_gate, lay.experts.shared_up, lay.experts.shared_down };
    try rd.prefetch(e, &.{ .{ lay.hc_ffn[0], hcFnBytes(c) }, .{ lay.gate_w, @as(u64, c.experts) * c.hidden * 2 }, shared[0], shared[1], shared[2] }, prefetch_budget / 2, true);
}

/// A compressed layer's kv source (compressor latent, indexer keys) rotated and stored to the FP4 caches, on e's stream
fn compressKv(e: *const Engine, rd: *Round, ch: *const Chunk, cs: *const Caches, gz: u64, lay: weights.Layer, li: usize, rope: prompt.Rope) !void {
    const c = e.c;
    const t = e.t;
    const R = rd.r;
    const hd = c.head_dim;
    const rd_dim = c.rope_dim;
    const ratio: usize = lay.ratio;
    if (ratio == 1) {
        try tri_basic.rmsnorm(t, rd.ckv, hd, lay.comp_norm, rd.lat, hd, c.eps, R, hd);
    } else if (ratio == 2) {
        // rk[rslot] = kv, rs[rslot] = score; the group's two rows back (rk[gi], rs[gi]); the pair's softmax-
        // weighted sum to bf16 (torch's ops: exact.compress2's bytes), then the RMSNorm (Triton's)
        try e.ops.scatterRows(e.s, rd.ckv, hd * 4, rd.g(.rslot), cs.raw_kv[li], hd * 4, hd * 4, R);
        try e.ops.scatterRows(e.s, rd.cgate, hd * 4, rd.g(.rslot), cs.raw_score[li], hd * 4, hd * 4, R);
        try gpu.fill8Async(e.d, e.s.handle, ch.invalid, 0, 4);
        try e.ops.gatherRows(e.s, cs.raw_kv[li], cs.slots * raw_rows, rd.g(.gi), rd.kvg, hd * 4, 2 * R, ch.invalid);
        try e.ops.gatherRows(e.s, cs.raw_score[li], cs.slots * raw_rows, rd.g(.gi), rd.sg, hd * 4, 2 * R, ch.invalid);
        try e.exact.compress2(e.s, rd.kvg, rd.sg, rd.lat2, R, hd);
        try tri_basic.rmsnorm(t, rd.lat2, hd, lay.comp_norm, rd.lat, hd, c.eps, R, hd);
    } else return notPorted(@src());
    const ctarget = rd.g(if (ratio == 1) .ctarget1 else .ctarget2);
    const gpos = rd.g(if (ratio == 1) .gpos1 else .gpos2);
    if (lay.idx_wk) |iwk| {
        const id = c.index_head_dim;
        try prompt.groupedZ(e, ch, gz, R, &.{iwk}, &.{rd.lat}, &.{hd}, &.{rd.ikp}, &.{id}, &.{.bf16});
        try tri_basic.rmsnorm(t, rd.ikp, id, lay.idx_k_norm, rd.ik, id, c.eps, R, id);
        try tri_norm.ropeHeads(t, rd.ik, rope.cos, rope.sin, gpos, rd_dim, false, R, 1, id);
        try tri_attn.fp4Store(t, rd.ik, id, cs.idx_codes[li], cs.idx_scales[li], ctarget, R, id, 32, false);
    }
    // the latent rotated in place (it is not read again), then stored
    try tri_norm.ropeHeads(t, rd.lat, rope.cos, rope.sin, gpos, rd_dim, false, R, 1, hd);
    try tri_attn.fp4Store(t, rd.lat, hd, cs.comp_codes[li], cs.comp_scales[li], ctarget, R, hd, 16, true);
}

/// Model.moe of a decode window (shared_side off: SHARED_OVERLAP unset in the served lane): the gate's chunk sums
/// (rowmm_gate), the routing with the shared expert in every row's last slot, the routed experts' decode path.
fn moe(e: *const Engine, rd: *Round, ch: *const Chunk, li: usize, next_li: usize, captured: bool, lora: ?*const loop_mod.State, marks: ?rank_phase.Markers) !void {
    const lay = e.w.layers[li];
    const c = e.c;
    const R = rd.r;
    const sl = e.slots();
    // Tier S on rank 0: the layer's rows go to the helper first (the shared expert needs only x), its rows are added
    // after the routed experts, before the gather
    const r9 = if (lora == null and e.sharedOffload()) e.r9 else null;
    if (r9) |r| try r.sendX(e.s, rd.x, R, li);
    const kc = try tri_norm.rowmmGate(e.t, rd.x, c.hidden, lay.gate_w, rd.gl, R, c.hidden, c.experts);
    // the shared expert's id, in every row's last slot: the table's last entry, or past it when it runs alone
    const in_table = if (lora != null) lay.experts.count > c.experts else lay.shared == null or lay.shared_fused;
    const skip = rd.skip_shared & (if (lay.shared == null) @as(u8, 1) else 2) != 0;
    try tri_norm.route(e.t, rd.gl, kc, lay.gate_b, c.top_k, c.routed_scaling, lay.experts.count - @intFromBool(in_table), rd.pick, rd.mw, R, c.experts, sl);
    try rd.mark(e, .m_rt);
    if (lora) |lp| {
        // Applies in both layouts: when shared is in the table, don't execute it; when it is already separate,
        // mark the out-of-table slot absent so the decode epilogue won't read its old y. Add the adapted expert once.
        try e.ops.dropSlot(e.s, rd.pick, rd.mw, R, sl, c.top_k);
        try exl3_experts.decodeMarked(e.ex, e.s, lay.experts, ch.xsd, rd.x, c.hidden, rd.pick, rd.mw, rd.moeOut(e), R, c.swiglu_limit, e.decode_sweep, false, marks);
        try lp.applySharedExpert(e, ch, lay, li, rd.x, rd.moeOut(e), R, true);
    } else if (in_table and skip) {
        // the shared expert is the table's last entry: the routed slots alone through the table (its slot dropped)
        if (two2d(e) != null or rd.pick_r == 0) return error.NotPortedYet;
        try prompt.compactSlots(e, rd.pick, rd.mw, rd.pick_r, rd.mw_r, sl, R);
        var xsd = ch.xsd;
        xsd.slots = sl - 1;
        try exl3_experts.decodeMarked(e.ex, e.s, lay.experts, xsd, rd.x, c.hidden, rd.pick_r, rd.mw_r, rd.moeOut(e), R, c.swiglu_limit, e.decode_sweep, true, marks);
    } else if (lay.shared_fused) {
        // an edited block's shared expert in the table: every slot through it, the shared slot's weight 0 (the routed
        // slots' sum, the same fma chain), then its output rows (the scratch's y, the last slot of each row) edited
        // and added
        if (two2d(e) != null or rd.mw_z == 0) return error.NotPortedYet;
        const ed = lay.shared.?.edit orelse return error.SharedDownNotEdited;
        try e.ops.copyRows(e.s, rd.mw, sl * 4, rd.mw_z, sl * 4, (sl - 1) * 4, R);
        try exl3_experts.decodeMarked(e.ex, e.s, lay.experts, ch.xsd, rd.x, c.hidden, rd.pick, rd.mw_z, rd.moeOut(e), R, c.swiglu_limit, e.decode_sweep, true, marks);
        try dense.edit(e.dk orelse return error.NoDenseKernels, e.s, ed, ch.xsd.y + (sl - 1) * c.hidden * 4, sl * c.hidden, rd.moeOut(e), c.hidden, c.hidden, R, true);
    } else if (lay.shared) |sh| {
        // the routed slots through the table, then the shared expert alone added after them (its weight-1 slot last)
        if (two2d(e) != null) return error.NotPortedYet;
        const b: prompt.SharedBufs = .{ .g = rd.sh_g, .u = rd.sh_u, .h = rd.sh_h, .y = rd.sh_y };
        const side = if (!skip and r9 == null and rd.shared_side != null) &rd.shared_side.? else null;
        var forked = false;
        // On capture failure, close the fork if possible so Graphs.run can end and discard the capture. Never sync a
        // capturing stream. Eager failures instead drain any unjoined submissions before the scratch can be reused.
        errdefer if (captured and forked) side.?.joinMain(e.s) catch |err| {
            std.log.warn("dsv41: shared side capture cleanup failed ({t})", .{err});
        };
        if (side) |s| {
            // The main stream has written x and finished the previous users of gxh/gz and the shared counters.
            // Routed decode only reads x and writes its own xsd and output. The join also fences gxh/gz reuse.
            try s.fork.record(e.s);
            if (!captured) s.unjoined = true;
            try s.stream.wait(s.fork);
            forked = true;
            var se = e.*;
            se.s = s.stream; // sharedGateUp uses grouped EXL3 and dense swiglu, both taking e.s directly
            try prompt.sharedGateUp(&se, ch, sh, rd.x, R, b);
        }
        try prompt.compactSlots(e, rd.pick, rd.mw, rd.pick_r, rd.mw_r, sl, R);
        var xsd = ch.xsd;
        xsd.slots = sl - 1;
        try exl3_experts.decodeMarked(e.ex, e.s, lay.experts, xsd, rd.x, c.hidden, rd.pick_r, rd.mw_r, rd.moeOut(e), R, c.swiglu_limit, e.decode_sweep, true, marks);
        if (side) |s| {
            try s.joinMain(e.s);
            forked = false;
            // Keep the original accumulating down/edit: a zeroed temporary plus an extra add can change signed zero.
            try prompt.sharedDown(e, ch, sh, R, b, rd.moeOut(e), true);
        } else if (!skip) try prompt.sharedExpert(e, ch, sh, rd.x, R, b, rd.moeOut(e), true);
    } else if (two2d(e)) |tw| {
        // 2D (round2d.experts, the profile's marks between): gate / up, the intermediate's exchange, down
        try exl3_experts2d.decodeGateUp(e.ex, e.s, lay.experts, ch.xsd, rd.x, c.hidden, rd.pick, rd.mw, rd.pm, R, c.swiglu_limit);
        try rd.mark(e, .m_gu);
        try tw.catRank(e, ch.xsd.xd, tw.xd_full, R * ch.xsd.slots, tw.gu, 2);
        try rd.mark(e, .m_x);
        try exl3_experts2d.decodeDown(e.ex, e.s, lay.experts, ch.xsd, tw.xd_full, rd.pick, rd.mw, rd.pm, R);
    } else try exl3_experts.decodeMarked(e.ex, e.s, lay.experts, ch.xsd, rd.x, c.hidden, rd.pick, rd.mw, rd.moeOut(e), R, c.swiglu_limit, e.decode_sweep, true, marks);
    if (r9) |r| try r.awaitAdd(e.s, rd.moeOut(e), R);
    // the prefetch behind the experts: the next layer's attention mix and input linears (an Engram layer: the first
    // 4 MiB of its wkv), after the last layer the head
    if (next_li < e.w.layers.len) {
        const nx = e.w.layers[next_li];
        if (nx.engram_wkv) |ew| {
            try rd.prefetch(e, &.{if (engramRowsOn(e, R)) prompt.halfWords(ew, e.comm.rank) else linearBytes(ew)}, prefetch_budget / 4, true);
        } else {
            try rd.prefetch(e, &.{ .{ nx.hc_attn[0], hcFnBytes(c) }, linearBytes(nx.wq_a), linearBytes(nx.wkv), if (nx.comp_wkv) |x| linearBytes(x) else .{ 0, 0 }, if (nx.comp_wgate) |x| linearBytes(x) else .{ 0, 0 }, linearBytes(nx.wq_b) }, prefetch_budget, true);
        }
    } else try rd.prefetch(e, &.{linearBytes(e.w.head)}, prefetch_budget, true);
}

/// An EXL3 linear's words: their first byte and length (k * n values of k2 / 2 bits); a dense one's bf16 weight.
fn linearBytes(l: weights.Linear) [2]u64 {
    if (l.dense != 0) return .{ l.dense, @as(u64, l.k) * l.n * 2 };
    return .{ l.words, @as(u64, l.k) * l.n * l.k2 / 16 };
}

/// A paced prefetch launch's most bytes (the served launch trace: 16 MiB; 8 MiB behind wo_b, 4 MiB before an Engram
/// layer).
const prefetch_budget: u64 = 16 << 20;

/// An mHC mix's weights hc_*_fn: fp32 [24, hc * d].
fn hcFnBytes(c: anytype) u64 {
    return 24 * @as(u64, c.hc) * c.hidden * 4;
}

/// A round's GPU time by phase (tf-dsv41-lanes --profile 2): a timing event on the main stream at each phase's end,
/// the elapsed times read after the round. Eager rounds only (in a graph the events would be captured).
pub const PhaseTimer = struct {
    pub const Phase = enum(u8) { start, embed, engram, mix_attn, attn, gather_a, mix_ffn, moe, gather_m, post, head, a_in, a_q, a_idx, a_core, a_woa, a_x, m_rt, m_gu, m_x };
    pub const phases = @typeInfo(Phase).@"enum".field_names;
    const max_marks = 1024;
    events: []gpu.Event,
    phase: [max_marks]Phase = undefined,
    n: usize = 0,
    ms: [phases.len]f64 = @splat(0),
    rounds: u64 = 0,
    gpa: std.mem.Allocator,

    pub fn init(gpa: std.mem.Allocator, d: *const gpu.Driver) !PhaseTimer {
        const ev = try gpa.alloc(gpu.Event, max_marks);
        var made: usize = 0;
        errdefer {
            for (ev[0..made]) |*x| x.deinit();
            gpa.free(ev);
        }
        for (ev) |*x| {
            x.* = try gpu.Event.init(d, true);
            made += 1;
        }
        return .{ .events = ev, .gpa = gpa };
    }

    pub fn deinit(t: *PhaseTimer) void {
        for (t.events) |*x| x.deinit();
        t.gpa.free(t.events);
    }

    pub fn mark(t: *PhaseTimer, s: gpu.Stream, p: Phase) !void {
        if (t.n == max_marks) return;
        try t.events[t.n].record(s);
        t.phase[t.n] = p;
        t.n += 1;
    }

    /// The round's marks read: each phase's time is from the mark before it to its own.
    pub fn finish(t: *PhaseTimer) !void {
        if (t.n == 0) return;
        try t.events[t.n - 1].synchronize();
        for (1..t.n) |i| t.ms[@backingInt(t.phase[i])] += try gpu.Event.elapsedMs(t.events[i - 1], t.events[i]);
        t.n = 0;
        t.rounds += 1;
    }
};

/// What a stretch of a round leaves the next on the host: the stream buffers' roles, the taps written, the latest kv
/// source and selection, the indexer's pool flags and k. Every round starts from the same roles (the buffers' contents
/// never carry over), so a stretch's launches and what it leaves depend on its rows and bucket alone.
const Carry = struct {
    h: u64,
    spare: u64,
    pre: u64,
    pre_f: u64,
    ntap: usize = 0,
    sh: prompt.Shared = .{},
    kk: usize = 0,
    has_cand: bool = false,
    has_cblk: bool = false,
    head_payload: HeadPayload = .{},
};

/// Whether gatherF32 may take a configured RDMA ring (CUDA); a gather site's prefetch then forks at once.
fn gatherUsesRing(e: *const Engine) bool {
    return gpu.features.verbs_rdma and e.ring != null;
}

/// The rounds' stretches as CUDA graphs (the served graph.py: one capture a rows and context bucket, the round cut
/// before each Engram layer, whose rows the host reads between the stretches): a stretch is captured the first time
/// its (rows, bucket, stretch) comes up and replayed after, with what it leaves. The same launches with the same
/// arguments as the eager round, so the same bytes.
pub const Graphs = struct {
    gpa: std.mem.Allocator,
    map: std.AutoHashMapUnmanaged(Key, Entry) = .empty,
    /// Since open: stretches captured, stretches run from a capture, stretches run eagerly in a forced-eager round.
    captured: u64 = 0,
    replayed: u64 = 0,
    eager: u64 = 0,
    rounds: u64 = 0,
    /// TF_DS_GRAPHS_EAGER=N (every rank alike): every Nth round runs its stretches eagerly instead of from their graphs
    /// (0: never), the check that the eager path leaves the state the graphs do.
    eager_every: u64 = 0,
    /// TF_DS_GRAPHS_MAX=N (each rank its own; 0, the default: no bound, as before): at most N captured stretches are
    /// kept. A capture beyond that first drops the stretch replayed longest ago (the stream synchronized, then its exec
    /// destroyed); it is captured again when it next comes up. A capture and its replays launch the same kernels with
    /// the same arguments, so the bytes do not depend on the bound. (Every exec holds device memory for its launches:
    /// unbounded, a rank's GTT grows with every new rows / bucket / stretch / skip_shared it meets.)
    cap: usize = 0,
    dropped: u64 = 0,
    tick: u64 = 0,
    engram_rows: u64 = 0, // rounds that exchanged their Engram rows (TF_DS_ROUND_ENGRAM_ROWS), since open

    /// grace: captured while the offload's grace deadline ran (r9700.Grace: the awaits in it hold that deadline).
    pub const Key = struct {
        rows: u32,
        bucket: u64,
        stretch: u32,
        skip_shared: u8 = 0,
        head: HeadMode = .full,
        head_want: u8 = 0,
        grace: bool = false,
        offload: bool = false,
        loops: bool = false,
        base_view: bool = false,
        rank_phase: bool = false, // a marked capture must never replay after the trace budget runs out
    };
    const Entry = struct { exec: gpu.graph.Exec, start: Carry, end: Carry, used: u64 = 0 };

    pub fn init(gpa: std.mem.Allocator) Graphs {
        return .{ .gpa = gpa };
    }

    pub fn deinit(g: *Graphs) void {
        var it = g.map.valueIterator();
        while (it.next()) |en| en.exec.deinit();
        g.map.deinit(g.gpa);
        g.* = undefined;
    }

    /// The captured stretches.
    pub fn count(g: *const Graphs) usize {
        return g.map.count();
    }

    fn run(g: *Graphs, key: Key, e: *const Engine, rd: *Round, ch: *const Chunk, cs: *const Caches, rings: []const u64, cy: *Carry, li: usize, end: usize) !void {
        if (g.map.getPtr(key)) |en| {
            if (!std.meta.eql(en.start, cy.*)) return error.GraphStateMismatch;
            try en.exec.launchOn(e.s);
            if (key.rank_phase) rd.rank_phase_path = .replay;
            g.replayed += 1;
            g.tick += 1;
            en.used = g.tick;
            cy.* = en.end;
            rd.kk = cy.kk;
            rd.has_cand = cy.has_cand;
            rd.has_cblk = cy.has_cblk;
            return;
        }
        if (g.cap != 0) while (g.map.count() >= g.cap) try g.drop(e);
        const start = cy.*;
        try gpu.graph.beginCapture(e.s, .thread_local);
        stretch(e, rd, ch, cs, rings, cy, li, end, null, true) catch |err| {
            if (gpu.graph.endCapture(e.s)) |got| {
                var x = got;
                x.deinit();
            } else |_| {}
            return err;
        };
        var graph = try gpu.graph.endCapture(e.s);
        defer graph.deinit();
        try g.launchNew(key, e.s, try graph.instantiate(), start, cy.*);
        if (key.rank_phase) rd.rank_phase_path = .capture;
    }

    fn launchNew(g: *Graphs, key: Key, s: gpu.Stream, fresh: gpu.graph.Exec, start: Carry, end: Carry) !void {
        var exec = fresh;
        errdefer exec.deinit();
        try g.map.ensureUnusedCapacity(g.gpa, 1);
        try exec.launchOn(s);
        g.tick += 1;
        g.map.putAssumeCapacityNoClobber(key, .{ .exec = exec, .start = start, .end = end, .used = g.tick });
        g.captured += 1;
        if (g.captured % 32 == 0) std.log.info("dsv41: graphs: {d} captured, {d} kept, {d} dropped (TF_DS_GRAPHS_MAX {d})", .{ g.captured, g.map.count(), g.dropped, g.cap });
    }

    /// The offload's grace period ended: the stretches captured under it go (their awaits hold the grace deadline; the
    /// next rounds capture them again with the normal one). The stream is synchronized first, as for any drop.
    /// Returns how many went.
    pub fn dropGrace(g: *Graphs, s: gpu.Stream) !usize {
        var n: usize = 0;
        while (true) {
            var found: ?Key = null;
            var it = g.map.keyIterator();
            while (it.next()) |key| if (key.grace) {
                found = key.*;
                break;
            };
            const k = found orelse break;
            if (n == 0) try s.synchronize();
            var gone = g.map.fetchRemove(k).?;
            gone.value.exec.deinit();
            g.dropped += 1;
            n += 1;
        }
        return n;
    }

    /// Drops the stretch used longest ago. The stream is synchronized first: a launch of it may still be running
    /// (a stretch ends with its graph's every stream joined, so the main stream's end is the graph's).
    fn drop(g: *Graphs, e: *const Engine) !void {
        var oldest: ?Key = null;
        var best: u64 = std.math.maxInt(u64);
        var it = g.map.iterator();
        while (it.next()) |kv| {
            if (kv.value_ptr.used < best) {
                best = kv.value_ptr.used;
                oldest = kv.key_ptr.*;
            }
        }
        const k = oldest orelse return;
        try e.s.synchronize();
        var gone = g.map.fetchRemove(k).?;
        gone.value.exec.deinit();
        g.dropped += 1;
    }
};

/// TF_DS_R9700_PROBE=FILE (a measurement, each rank its own; unset: off, the rounds as before): while FILE exists a
/// decode round leaves the shared expert out of every layer's MoE sum on this rank (the time a rank saves when the
/// shared expert runs elsewhere; the sum, and so the text, is then not the model's). Graphs keep the two apart.
pub var skip_file: ?[*:0]const u8 = null;

/// A test's switch (model.zig TF_DS_ROUND_TWICE=2): this round leaves every shared expert out, whatever the mode.
pub var force_skip: bool = false;

// Size for any round on either rank. The helper can re-arm, the probe file can appear, and
// Model.verify sets force_skip for TF_DS_ROUND_TWICE=2 only after Round.init.
fn canSkipTable(e: *const Engine, twice: ?[*:0]const u8) bool {
    if (two2d(e) != null) return false;
    if (force_skip or (!e.base_view and (r9700.shared or skip_file != null))) return true;
    const v = twice orelse return false;
    return (std.fmt.parseInt(u8, std.mem.span(v), 10) catch 0) == 2;
}

/// The round's skip bits from skip_file: FILE itself: both; FILE.t: the table blocks; FILE.e: the blocks apart.
fn skipMode() u8 {
    const f = skip_file orelse return 0;
    if (std.c.access(f, 0) == 0) return 3;
    var buf: [512]u8 = undefined;
    var mode: u8 = 0;
    for ([_][]const u8{ ".t", ".e" }, 0..) |suffix, bit| {
        const path = std.fmt.bufPrintSentinel(&buf, "{s}{s}", .{ std.mem.span(f), suffix }, 0) catch continue;
        if (std.c.access(path.ptr, 0) == 0) mode |= @as(u8, 1) << @intCast(bit);
    }
    return mode;
}

/// Only a stretch containing the whole recurrent core emits a different graph.
fn stretchLoops(core_start: usize, core_end: usize, li: usize, end: usize) bool {
    return li <= core_start and core_end <= end;
}

fn stretchLoop(e: *const Engine, rd: *const Round, li: usize, end: usize) ?*const loop_mod.State {
    if (!rd.loop_on) return null;
    const lp = e.loop orelse return null;
    return if (stretchLoops(lp.core_start, lp.core_end, li, end)) lp else null;
}

/// Run each layer and extend the prompt caches; write taps and full logits, merged IDs, or both in check mode.
pub fn forward(e: *const Engine, rd: *Round, ch: *const Chunk, cs: *const Caches, rings: []const u64, eh: ?*prompt.EngramHost, seq: []const i32, rows: Rows, context_cap: usize, probe: ?Probe, graphs: ?*Graphs) !void {
    const w = e.w;
    const R = rows.ids.len;
    if (R == 0 or R > e.round_rows or rows.pos.len != R) return error.BadRound;
    if (rd.loop_on) if (e.loop) |lp| {
        if (gpu.backend != .hip or e.world != 2 or two2d(e) != null) return error.UnsupportedLoopRound;
        if (lp.core_start >= lp.core_end or lp.core_end > w.layers.len) return error.BadLoopRound;
        // The supported T2 layout puts the whole core and coda in the final Engram stretch.
        for (w.layers[lp.core_start + 1 ..]) |lay| if (lay.engram_wkv != null) return error.LoopStretchSplit;
        for (e.c.dspark_taps.slice()) |tap| if (tap >= lp.core_start and tap < lp.core_end) return error.LoopCoreDraftTap;
    };
    rd.r = R;
    rd.head = if (probe != null or two2d(e) != null) .full else rows.head;
    rd.want = rows.head_want;
    // kernels.round_rows(): up to the round's bound its rows take the row-invariant decode kernels
    const bound = tri.decode_rows;
    tri.decode_rows = e.round_rows;
    defer tri.decode_rows = bound;
    var deepest: usize = 0;
    for (rows.pos) |p| deepest = @max(deepest, @as(usize, @intCast(p)) + 1);
    rd.bucket = bucketFor(deepest, context_cap);
    rd.has_cand = false;
    rd.has_cblk = false;
    rd.kk = 0;
    // a failed round's deferred ranges dropped (host metadata, never launched)
    rd.pf_pending = null;
    // TF_DS_R9700_PROBE (a measurement): this rank leaves the shared expert out of the round while the file exists
    rd.skip_shared = if (force_skip or e.sharedOffload()) 3 else if (e.base_view) 0 else skipMode(); // (Tier S: no rank runs the shared expert in a round)
    try rd.drainSharedSide(); // also refuses reuse if an earlier error left the side stream unjoined
    if (rd.shared_overlap and rd.skip_shared & 2 == 0 and rd.shared_side == null) rd.shared_side = try SharedSide.init(e);
    errdefer rd.drainSharedSide() catch |err| {
        std.log.warn("dsv41: shared side drain failed ({t})", .{err});
    };
    try setGlue(e, rd, rows);
    var cy: Carry = .{ .h = rd.h, .spare = rd.h_alt, .pre = rd.pre, .pre_f = rd.pre_f };
    // the round's Engram reads, every layer's at once (AIO): hashed and submitted once the first stretch is issued
    // (its GPU time covers the reads), landed on the host before each Engram layer's stretch
    var ah: Ahead = .{};
    var ahead = e.c.engram_layers.slice().len == 0;
    // the stretches: cut before each Engram layer (TF_DS_ENGRAM_SPLIT on), its rows read on the host before it
    var li: usize = 0;
    var sn: u32 = 0;
    try rd.clock(e, Round.clock_start);
    rd.launch_mark = gpu.launch.count;
    // a forced-eager round (TF_DS_GRAPHS_EAGER): its stretches run as they would without graphs
    const eager = if (graphs) |g| g.eager_every > 0 and g.rounds % g.eager_every == g.eager_every - 1 else false;
    if (graphs) |g| g.rounds += 1;
    if (graphs) |g| g.engram_rows += @intFromBool(engramRowsOn(e, R));
    while (li < w.layers.len) : (sn += 1) {
        var end = li + 1;
        while (end < w.layers.len and w.layers[end].engram_wkv == null) end += 1;
        if (w.layers[li].engram_wkv != null) {
            // Engram hashes these rows from seq, which includes the history through the current round.
            if (!ahead) try engramAhead(e, eh orelse return error.NoEngramTables, seq, rows, &ah);
            ahead = true;
            try engramLand(e, rd, eh orelse return error.NoEngramTables, &ah, li);
        }
        try rd.clock(e, Round.clock_wait);
        if (graphs != null and !eager) {
            // Only the last stretch executes the head; pre-head graphs are shared by every mode.
            const head = if (end == w.layers.len) rd.head else .full;
            // (a stretch whose awaits carry the grace deadline is a capture of its own)
            const offload = e.sharedOffload();
            const graced = if (offload) (if (e.r9) |r| r.grace.on else false) else false;
            try graphs.?.run(.{
                .rows = @intCast(R),
                .bucket = rd.bucket,
                .stretch = sn,
                .skip_shared = rd.skip_shared,
                .head = head,
                .head_want = if (head == .candidates) rd.want else 0,
                .grace = graced,
                .offload = offload,
                .loops = stretchLoop(e, rd, li, end) != null,
                .base_view = e.base_view,
                .rank_phase = if (rd.rank_phase_layer) |layer| li <= layer and layer < end else false,
            }, e, rd, ch, cs, rings, &cy, li, end);
        } else {
            try stretch(e, rd, ch, cs, rings, &cy, li, end, probe, false);
            if (graphs) |g| g.eager += 1;
        }
        try rd.clock(e, Round.clock_tail);
        if (!ahead) try engramAhead(e, eh orelse return error.NoEngramTables, seq, rows, &ah);
        ahead = true;
        li = end;
    }
    rd.head_payload = cy.head_payload;
    if (graphs != null) {
        try Probe.check(probe, .logits, w.layers.len, rd.logits);
        if (cy.ntap > 0) try Probe.check(probe, .taps, w.layers.len, rd.taps);
    }
}

fn runLayer(e: *const Engine, rd: *Round, ch: *const Chunk, cs: *const Caches, rings: []const u64, cy: *Carry, pending: *?u64, end: usize, l: usize, next_li: usize, lora: ?*const loop_mod.State, probe: ?Probe, captured: bool) !void {
    const c = e.c;
    const w = e.w;
    const t = e.t;
    const R = rd.r;
    const d = c.hidden;
    const lay = w.layers[l];
    rd.cur_ratio = lay.ratio;
    if (try Probe.reanchor(probe, l, cy.h, cy.pre)) pending.* = null;
    if (lay.engram_wkv) |ew| {
        if (pending.*) |gp| {
            try tri_basic.hcPost(t, gp, cy.h, rd.post, rd.comb, cy.h, e.world, R, d);
            pending.* = null;
        }
        if (!engramRowsOn(e, R)) {
            try engramWhole(e, rd, ch, l, ew, rd.ekv, probe);
        } else {
            try engramByRows(e, rd, ch, l, ew);
            if (e.round_engram == .check) {
                // the round goes on with ekv; the projections' gather reuses ekg, which nothing reads any more
                try e.ops.copyRows(e.s, rd.ekv, ew.n * 2, try rd.ekvRef(e, l, 1), ew.n * 2, ew.n * 2, R);
                try engramWhole(e, rd, ch, l, ew, try rd.ekvRef(e, l, 0), null);
            }
        }
        try tri_basic.engramGate(t, cy.h, rd.ekv, lay.engram_qk, cy.spare, c.eps, R, d);
        std.mem.swap(u64, &cy.h, &cy.spare);
        try rd.mark(e, .engram);
    }
    // the attention mixes, the pending post fused in (pre_mix)
    cy.h = try mix(e, rd, cy.h, &cy.spare, pending, lay.hc_attn, cy.pre, lay.attn_norm, rd.pre_a, R);
    try rd.mark(e, .mix_attn);
    if (std.mem.indexOfScalar(u16, c.dspark_taps.slice(), @intCast(l)) != null) {
        // one launch a tap, straight into its block of the taps buffer
        try tri_basic.tap(t, cy.h, rd.taps + cy.ntap * d * 2, c.dspark_taps.slice().len * d, R, d);
        cy.ntap += 1;
    }
    try Probe.check(probe, .attn_in, l, rd.x);
    try attention(e, rd, ch, cs, rings, &cy.sh, l, lora);
    try rd.mark(e, .attn);
    try Probe.check(probe, .attn_out, l, rd.attnOut(e));
    // an index layer's selection: int64 [R, kk], -1 past each row's visible entries
    if (lay.ratio != 0 and lay.idx_wq_b != null and rd.kk > 0) try Probe.dump(probe, "Ref.indexer.cidx", l, rd.cidx, &.{ @intCast(R), @intCast(rd.kk) }, "int64");
    if (two2d(e)) |tw| try tw.quarters(e, rd.pa, rd.ga, R, tw.ow, 4) else try rd.gatherPf(e, rd.attnOut(e), rd.ga, R * d, .at(.round_attn, l));
    try rd.mark(e, .gather_a);
    try Probe.check(probe, .attn_gather, l, rd.ga);
    pending.* = rd.ga;
    cy.h = try mix(e, rd, cy.h, &cy.spare, pending, lay.hc_ffn, rd.pre_a, lay.ffn_norm, cy.pre_f, R);
    try rd.mark(e, .mix_ffn);
    try Probe.check(probe, .moe_in, l, rd.x);
    const marks: ?rank_phase.Markers = if (rd.rank_phase_layer == l) .{ .ops = e.ops, .buf = rd.rank_phase_buf } else null;
    try moe(e, rd, ch, l, next_li, captured, lora, marks);
    try rd.mark(e, .moe);
    try Probe.check(probe, .moe_out, l, rd.moeOut(e));
    try Probe.check(probe, .route_in, l, rd.gl);
    try Probe.check(probe, .route_pick, l, rd.pick);
    try Probe.check(probe, .route_wts, l, rd.mw);
    const can_fold = probe == null and rd.timer == null and two2d(e) == null and e.ring == null and e.comm.canFold();
    if (can_fold and !rd.clk_layers and marks == null and (l + 1 == end or (next_li < w.layers.len and w.layers[next_li].engram_wkv != null))) {
        const pf = try rd.gatherBeginPf(e, rd.moeOut(e), rd.gm, R * d, .at(.round_moe, l));
        try rd.joinSide(e);
        if (!try e.comm.gatherEndHcPost(pf, rd.moeOut(e), cy.h, cy.h, rd.post, rd.comb, R, d, e.s)) {
            try e.comm.gatherEnd(pf, e.s);
            try tri_basic.hcPost(t, rd.gm, cy.h, rd.post, rd.comb, cy.h, e.world, R, d);
        }
        pending.* = null;
    } else {
        try rank_phase.Markers.mark(marks, e.s, .gather_begin);
        if (two2d(e)) |tw| try tw.quarters(e, rd.pm, rd.gm, R, tw.dw, 4) else try rd.gatherPf(e, rd.moeOut(e), rd.gm, R * d, .at(.round_moe, l));
        try rank_phase.Markers.mark(marks, e.s, .gather_end);
        try rd.mark(e, .gather_m);
        if (rd.clk_layers) try rd.clock(e, @intCast(64 + l));
        try Probe.check(probe, .moe_gather, l, rd.gm);
        pending.* = rd.gm;
    }
    std.mem.swap(u64, &cy.pre, &cy.pre_f);
}

fn materialize(e: *const Engine, rd: *Round, h: u64, pending: *?u64) !void {
    try rd.joinSide(e);
    if (pending.*) |gp| {
        try tri_basic.hcPost(e.t, gp, h, rd.post, rd.comb, h, e.world, rd.r, e.c.hidden);
        pending.* = null;
    }
}

/// Layers li .. end of a round (the first stretch starts with the rows' streams, the last ends with the head), from
/// what the stretch before left (cy), which it updates. No host step: the Engram rows are uploaded (Round.engramIn).
fn stretch(e: *const Engine, rd: *Round, ch: *const Chunk, cs: *const Caches, rings: []const u64, cy: *Carry, li: usize, end: usize, probe: ?Probe, captured: bool) !void {
    const c = e.c;
    const w = e.w;
    const t = e.t;
    const R = rd.r;
    const d = c.hidden;
    if (li == 0) {
        try rd.mark(e, .start);
        try e.embed(rd.ids, cy.h, cy.pre, R, ch.invalid, .at(.round_embed, 0));
        try rd.mark(e, .embed);
    }
    var pending: ?u64 = null;
    if (stretchLoop(e, rd, li, end)) |lp| {
        const row_h = c.hc * d * 2;
        const row_p = c.hc * 4;
        for (li..lp.core_start) |l| try runLayer(e, rd, ch, cs, rings, cy, &pending, end, l, l + 1, null, probe, captured);
        try materialize(e, rd, cy.h, &pending);
        try e.ops.copyRows(e.s, cy.h, row_h, lp.rd_anchor_h, row_h, row_h, R);
        try e.ops.copyRows(e.s, cy.pre, row_p, lp.rd_anchor_pre, row_p, row_p, R);

        for (0..lp.cfg.depth) |pass| {
            if (pass != 0) {
                try lp.applyWorkspaceEntry(e, pass, lp.rd_anchor_h, cy.h, cy.spare, R);
                std.mem.swap(u64, &cy.h, &cy.spare);
                try e.ops.copyRows(e.s, lp.rd_anchor_pre, row_p, cy.pre, row_p, row_p, R);
            }
            const pass_rings = lp.ringsForPass(rings, pass);
            const adapt = lp.coreLoraActive(pass);
            for (lp.core_start..lp.core_end) |l| {
                const next = if (l + 1 == lp.core_end and pass + 1 < lp.cfg.depth) lp.core_start else l + 1;
                const lora = if (adapt and lp.hasLayerLora(l)) lp else null;
                try runLayer(e, rd, ch, cs, pass_rings, cy, &pending, end, l, next, lora, probe, captured);
            }
            try materialize(e, rd, cy.h, &pending);
            if (lp.cfg.omega != 0.0) {
                if (lp.cfg.cd_ref == .first and pass == 0) {
                    try e.ops.copyRows(e.s, cy.h, row_h, lp.rd_s_first, row_h, row_h, R);
                } else if (lp.cfg.cd_ref == .prev and pass + 2 == lp.cfg.depth) {
                    try e.ops.copyRows(e.s, cy.h, row_h, lp.rd_s_prev, row_h, row_h, R);
                }
            }
        }
        if (lp.cfg.depth >= 2 and lp.cfg.omega != 0.0) {
            const ref_h = if (lp.cfg.cd_ref == .first) lp.rd_s_first else lp.rd_s_prev;
            try lp.applyLoopCd(e, cy.h, ref_h, cy.spare, R);
            std.mem.swap(u64, &cy.h, &cy.spare);
        }
        // In T2, only L36–37 have coda adapters; L38–39 and their DSpark taps keep the stock path.
        for (lp.core_end..end) |l| {
            const lora = if (lp.codaLoraActiveForLayer(l)) lp else null;
            try runLayer(e, rd, ch, cs, rings, cy, &pending, end, l, l + 1, lora, probe, captured);
        }
    } else {
        for (li..end) |l| try runLayer(e, rd, ch, cs, rings, cy, &pending, end, l, l + 1, null, probe, captured);
    }
    try rd.joinSide(e); // (a stretch ends joined: the post reads the side work's post and comb)
    try rd.joinPrefetch(e);
    if (pending) |gp| try tri_basic.hcPost(t, gp, cy.h, rd.post, rd.comb, cy.h, e.world, R, d);
    try rd.mark(e, .post);
    cy.kk = rd.kk;
    cy.has_cand = rd.has_cand;
    cy.has_cblk = rd.has_cblk;
    cy.head_payload = .{};
    if (end < w.layers.len) return;
    // the head on every row: the logits, the ranks' columns in rank order (g.permute(1, 0, 2))
    try tri_basic.collapseNorm(t, cy.h, cy.pre, w.norm, rd.xc, c.eps, R, d);
    const hn: usize = w.head.n;
    const hl = e.sendOf(rd.hl, rd.hg, R * hn * 4);
    try prompt.grouped(e, ch, R, &.{w.head}, &.{rd.xc}, &.{d}, &.{hl}, &.{hn}, &.{.f32});
    try Probe.check(probe, .head_cols, w.layers.len, hl);
    const hh = if (two2d(e)) |tw| tw.hw[0] + tw.hw[1] else hn; // a rank's vocabulary half (2D: both pairs' quarters)
    const can_fold = probe == null and rd.timer == null and two2d(e) == null and e.ring == null and e.comm.canFold();
    const head_mode: HeadMode = if (probe != null or two2d(e) != null) .full else rd.head;
    if (head_mode == .full or head_mode == .check or head_mode == .check_candidates) {
        if (two2d(e)) |tw| {
            try tw.quarters(e, hl, rd.hg, R, tw.hw, 4);
            try Probe.check(probe, .head_gather, w.layers.len, rd.hg);
            for (0..e.world) |k| try e.ops.copyRows(e.s, rd.hg + k * R * hh * 4, hh * 4, rd.logits + k * hh * 4, e.world * hh * 4, hh * 4, R);
        } else if (R > 1 and can_fold) {
            const p = try e.comm.gatherBegin(.at(.round_head, w.layers.len), hl, rd.hg, R * hn, .f32, e.s);
            if (!try e.comm.gatherEndHeadRows(p, hl, rd.logits, R, hh * 4, e.s)) {
                try e.comm.gatherEnd(p, e.s);
                for (0..e.world) |k| try e.ops.copyRows(e.s, rd.hg + k * R * hh * 4, hh * 4, rd.logits + k * hh * 4, e.world * hh * 4, hh * 4, R);
            }
        } else {
            try e.gatherF32(hl, rd.hg, R * hn, .at(.round_head, w.layers.len));
            try Probe.check(probe, .head_gather, w.layers.len, rd.hg);
            for (0..e.world) |k| try e.ops.copyRows(e.s, rd.hg + k * R * hh * 4, hh * 4, rd.logits + k * hh * 4, e.world * hh * 4, hh * 4, R);
        }
    }
    if (head_mode == .argmax or head_mode == .check) {
        // TF_DS_HEAD_ARGMAX: hl as a (value, id) pair a row, gathered (8 B a row), merged into amax as argmaxRows would
        if (e.world != 2) return notPorted(@src());
        const pair = e.sendOf(rd.hp, rd.hpair, R * 8);
        try e.ops.argmaxHalf(e.s, hl, hn, hn, R, pair, e.comm.rank == 0);
        try e.comm.allGather(.at(.round_head_amax, w.layers.len), pair, rd.hpair, R, .u64, e.s);
        try e.ops.headMerge(e.s, rd.hpair, R, e.world, hh, rd.amax);
    }
    if (head_mode == .candidates or head_mode == .check_candidates) {
        // TF_DS_HEAD_ARGMAX sampled rows: the half's top `want` (value, id) pairs, gathered (528 B a row at want 64)
        if (e.world != 2 or rd.want == 0) return notPorted(@src());
        const send = e.sendOf(rd.hc, rd.hcr, R * cand_stride);
        try e.ops.headTopk(e.s, hl, hn, hn, R, e.comm.rank == 0, rd.want, send, cand_stride);
        try e.comm.allGather(.at(.round_head_cand, w.layers.len), send, rd.hcr, R * cand_stride / 8, .u64, e.s);
    }
    try rd.mark(e, .head);
    if (head_mode == .full or head_mode == .check or head_mode == .check_candidates) try Probe.check(probe, .logits, w.layers.len, rd.logits);
    if (head_mode == .full or head_mode == .check or head_mode == .check_candidates) cy.head_payload.full = R * hn * 4;
    if (head_mode == .argmax or head_mode == .check) cy.head_payload.pairs = R * 8;
    if (head_mode == .candidates or head_mode == .check_candidates) cy.head_payload.candidates = R * cand_stride;
}

/// rounds.py pre_mix: hc_pre2 of the streams h with the pending gathered partials posted in (into the spare buffer,
/// which becomes the streams), the Sinkhorn half deferred to the side stream (this one); returns the streams.
/// Engram layer l's sum of the ranks' projections into out (bf16 [R, N]): the fp32 projections gathered, then added.
fn engramWhole(e: *const Engine, rd: *Round, ch: *const Chunk, l: usize, ew: weights.Linear, out: u64, probe: ?Probe) !void {
    const R = rd.r;
    const can_fold = probe == null and rd.timer == null and two2d(e) == null and e.ring == null and e.comm.canFold();
    const ek = e.sendOf(rd.ek, rd.ekg, R * ew.n * 4);
    try prompt.grouped(e, ch, R, &.{ew}, &.{rd.e_in}, &.{ew.k}, &.{ek}, &.{ew.n}, &.{.f32});
    try Probe.check(probe, .engram_proj, l, ek);
    const en = if (two2d(e)) |tw| tw.engramWidth() else ew.n;
    if (two2d(e)) |tw| {
        try tw.quarters(e, ek, rd.ekg, R, tw.ew, 4);
        try Probe.check(probe, .engram_gather, l, rd.ekg);
        if (e.world != 2) return notPorted(@src());
        try e.ops.add2Bf16(e.s, rd.ekg, rd.ekg + R * en * 4, out, R * en);
    } else if (can_fold) {
        const p = try e.comm.gatherBegin(.at(.round_engram, l), ek, rd.ekg, R * ew.n, .f32, e.s);
        if (!try e.comm.gatherEndAdd2Bf16(p, ek, out, R * en, e.s)) {
            try e.comm.gatherEnd(p, e.s);
            try e.ops.add2Bf16(e.s, rd.ekg, rd.ekg + R * en * 4, out, R * en);
        }
    } else {
        try e.gatherF32(ek, rd.ekg, R * ew.n, .at(.round_engram, l));
        try Probe.check(probe, .engram_gather, l, rd.ekg);
        if (e.world != 2) return notPorted(@src());
        try e.ops.add2Bf16(e.s, rd.ekg, rd.ekg + R * en * 4, out, R * en);
    }
}

/// engramWhole's sum into ekv: the input rows gathered, a column half of both projections here, the halves gathered.
fn engramByRows(e: *const Engine, rd: *Round, ch: *const Chunk, l: usize, ew: weights.Linear) !void {
    if (e.world != 2) return notPorted(@src());
    const R = rd.r;
    const r: usize = e.comm.rank;
    const half: usize = ew.n / 2;
    const row = ew.k * 2; // bytes
    // ekg's first half holds both ranks' rows and the peer's projection, its second half the sums' gather
    const mine = rd.ekg + r * R * row;
    const other = rd.ekg + std.mem.alignForward(usize, 2 * R * row, 256);
    const sums = rd.ekg + R * ew.n * 4;
    if (other + R * half * 4 > sums) return error.EngramShape;
    // the rows cross while this rank projects its own, which engramLand uploaded into the gather (Round.engramIn)
    const p = try e.comm.gatherBegin(.at(.round_engram_rows, l), mine, rd.ekg, R * ew.k, .bf16, e.s);
    prompt.engramHalfRows(e, ch, R, l, r, mine, rd.ek) catch |err| {
        std.log.warn("round: a launch inside {s} {d}'s begun gather failed ({s}); collectives aborted", .{ @tagName(p.site.phase), l, @errorName(err) });
        e.comm.abort(.device_fault);
        return error.CollectiveFailed;
    };
    try e.comm.gatherEnd(p, e.s);
    try prompt.engramHalfRows(e, ch, R, l, 1 - r, rd.ekg + (1 - r) * R * row, other);
    const own = sums + r * R * half * 2;
    if (r == 0) try e.ops.add2Bf16(e.s, rd.ek, other, own, R * half) else try e.ops.add2Bf16(e.s, other, rd.ek, own, R * half);
    // the halves side by side a row (this fork has no COLL_FOLD head-rows collect: the gather, then two row copies)
    try e.comm.allGather(.at(.round_engram_sums, l), own, sums, R * half, .bf16, e.s);
    for (0..2) |k| try e.ops.copyRows(e.s, sums + k * R * half * 2, half * 2, rd.ekv + k * half * 2, ew.n * 2, half * 2, R);
}

/// TF_DS_ROUND_ENGRAM_ROWS=check, after a synchronized round: a differing bit or a failed comparison ends the pair.
pub fn checkEngramRows(e: *const Engine, rd: *const Round) !void {
    if (!engramRowsOn(e, rd.r)) return;
    compareEngramRows(e, rd) catch |err| {
        std.log.warn("dsv41: TF_DS_ROUND_ENGRAM_ROWS=check: rank {d}: {s}; collectives aborted", .{ e.comm.rank, @errorName(err) });
        e.comm.abort(.device_fault);
        return error.CollectiveFailed;
    };
}

/// engramByRows' sums of the round's Engram layers against engramWhole's, bit for bit.
fn compareEngramRows(e: *const Engine, rd: *const Round) !void {
    const a = std.heap.page_allocator;
    for (e.c.engram_layers.slice()) |li| {
        const n: usize = e.w.layers[li].engram_wkv.?.n;
        const want = try a.alloc(u16, rd.r * n);
        defer a.free(want);
        const got = try a.alloc(u16, rd.r * n);
        defer a.free(got);
        try gpu.copyD2H(e.d, std.mem.sliceAsBytes(want), try rd.ekvRef(e, li, 0));
        try gpu.copyD2H(e.d, std.mem.sliceAsBytes(got), try rd.ekvRef(e, li, 1));
        const i = std.mem.indexOfDiff(u16, want, got) orelse continue;
        std.log.err("dsv41: TF_DS_ROUND_ENGRAM_ROWS=check: rank {d} layer {d} row {d} of {d} column {d}: the rows exchange gives 0x{x:0>4}, the projections' gather 0x{x:0>4}", .{ e.comm.rank, li, i / n, rd.r, i % n, got[i], want[i] });
        return error.EngramRowsMismatch;
    }
}

/// rounds.py pre_mix: hc_pre2 of the streams h with the pending gathered partials posted in (into the spare buffer,
/// which becomes the streams), the Sinkhorn half deferred to the side stream (this one); returns the streams.
fn mix(e: *const Engine, rd: *Round, h: u64, spare: *u64, pending: *?u64, params: [3]u64, pre_in: u64, norm: u64, pre_out: u64, R: usize) !u64 {
    const c = e.c;
    try rd.joinSide(e);
    defer if (rd.side) |s| if (rd.join.?.record(s)) {
        rd.side_out = true;
    } else |_| {};
    const sink = mixSink(rd.sink); // TF_DS_HC_INLINE: none, so the mixes then _hc_finish_s with its Sinkhorn half
    if (pending.*) |gp| {
        const out = try tri_hc.hcPre2(e.t, h, params[0], params[1], params[2], pre_in, norm, c.eps, c.hc_eps, c.hc_iters, rd.x, pre_out, rd.post, rd.comb, rd.part, .{ .gathered = gp, .world = e.world, .h_out = spare.* }, sink, R, c.hidden);
        pending.* = null;
        spare.* = h;
        return out;
    }
    return tri_hc.hcPre2(e.t, h, params[0], params[1], params[2], pre_in, norm, c.eps, c.hc_eps, c.hc_iters, rd.x, pre_out, rd.post, rd.comb, rd.part, null, sink, R, c.hidden);
}

/// The `sink` a round's mixes hand hcPre2: the round's, or none with tri_hc.inline_mix (TF_DS_HC_INLINE).
fn mixSink(sink: tri_hc.Sink) ?tri_hc.Sink {
    return if (tri_hc.inline_mix) null else sink;
}

/// A round's Engram reads, ahead of the stretches that use them: every window's n-grams hashed once (all the Engram
/// layers), each layer's ids in its own part of the host buffers (two layers in flight); with AIO every layer's reads
/// go out at the round's start, else each layer's when its stretch comes (the reader pool).
const Ahead = struct { ids: [2]u64 = .{ 0, 0 }, aio: bool = false, R: usize = 0 };

/// Layer slot j's first row in the Engram host's buffers (a round's rows of each Engram layer apart).
fn aheadRow(j: usize) usize {
    return j * max_rows;
}

fn engramAhead(e: *const Engine, eh: *prompt.EngramHost, seq: []const i32, rows: Rows, ah: *Ahead) !void {
    const c = e.c;
    const R = rows.ids.len;
    const cols = eh.hasher.cols();
    const k = eh.hi - eh.lo;
    const one = [_]Window{.{ .row = 0, .n = R, .seq = seq }};
    const windows = rows.windows orelse &one;
    if (c.engram_layers.slice().len > 2 or eh.flat.len < 2 * max_rows * k) return error.EngramShape;
    const t0 = stamp(eh);
    for (windows) |w| {
        const start: usize = @intCast(rows.pos[w.row]);
        if (w.row + w.n > R or w.seq.len < start + w.n) return error.ShortSequence;
        const per = eh.hasher.layers * cols;
        eh.hasher.hashes(w.seq, start, w.n, eh.hashes[w.row * per .. (w.row + w.n) * per]);
    }
    ah.* = .{ .aio = eh.aio != null, .R = R };
    for (c.engram_layers.slice(), 0..) |li, j| {
        const tbl = eh.tables.layers.get(li) orelse return error.MissingEngramTable;
        const f0 = aheadRow(j) * k;
        for (0..R) |r| {
            for (0..k) |q| eh.flat[f0 + r * k + q] = eh.hashes[(r * eh.hasher.layers + j) * cols + eh.lo + q];
        }
        if (eh.aio) |aio| ah.ids[j] = try aio.start(tbl, eh.flat[f0..][0 .. R * k], eh.w[f0 * tbl.row_w ..][0 .. R * k * tbl.row_w], eh.s[f0 * tbl.row_s ..][0 .. R * k * tbl.row_s]);
    }
    if (eh.io != null) eh.t_hash += stamp(eh) - t0;
}

/// Layer li's Engram rows of the round's rows (Engram.hashes of each row's stream's ids through the row, this rank's
/// columns, the tables' FP8 rows decoded to bf16 as Engram._decode does) into Round.engramIn: their reads landed (or
/// made now), decoded, uploaded.
fn engramLand(e: *const Engine, rd: *Round, eh: *prompt.EngramHost, ah: *const Ahead, li: usize) !void {
    const c = e.c;
    const j = std.mem.indexOfScalar(u16, c.engram_layers.slice(), @intCast(li)) orelse return error.NotAnEngramLayer;
    const tbl = eh.tables.layers.get(@intCast(li)) orelse return error.MissingEngramTable;
    const k = eh.hi - eh.lo;
    const f0 = aheadRow(j) * k;
    const m = ah.R * k;
    const t1 = stamp(eh);
    if (ah.aio) {
        try eh.aio.?.wait(ah.ids[j]);
    } else try eh.pool.gather(tbl, eh.flat[f0..][0..m], eh.w[f0 * tbl.row_w ..][0 .. m * tbl.row_w], eh.s[f0 * tbl.row_s ..][0 .. m * tbl.row_s]);
    const t2 = stamp(eh);
    const w0 = f0 * tbl.row_w;
    const s0 = f0 * tbl.row_s;
    for (0..m) |i| engram.decodeRow(eh.w[w0 + i * tbl.row_w ..][0..tbl.row_w], eh.s[s0 + i * tbl.row_s ..][0..tbl.row_s], eh.rows[w0 + i * tbl.row_w ..][0..tbl.row_w]);
    const t3 = stamp(eh);
    try prompt.upload(e, try rd.engramIn(e, li, m * tbl.row_w / rd.r), eh.rows[w0..].ptr, m * tbl.row_w * 2);
    if (e.round_engram == .check and engramRowsOn(e, rd.r)) try prompt.upload(e, rd.e_in, eh.rows[w0..].ptr, m * tbl.row_w * 2);
    if (eh.io != null) {
        eh.t_read += t2 - t1;
        eh.t_decode += t3 - t2;
        eh.t_upload += stamp(eh) - t3;
        eh.calls += 1;
    }
}

/// The host clock (ns) when the Engram host keeps time (0 when it does not).
fn stamp(eh: *const prompt.EngramHost) u64 {
    const io = eh.io orelse return 0;
    return @intCast(std.Io.Timestamp.now(io, .awake).nanoseconds);
}

fn checkSharedScratch(e: *const Engine, twice: ?[*:0]const u8, expected: [3]u64, separate: bool) !void {
    // Reserved block metadata exercises Arena.take without a driver.
    var a: prompt.Arena = .{ .d = undefined, .n = 1, .cur = 0 };
    a.blocks[0] = .{ .d = undefined, .ptr = 0x1000, .len = 1 << 20 };
    var rd: Round = undefined;
    try rd.allocSharedScratch(e, &a, canSkipTable(e, twice));
    try std.testing.expectEqualSlices(u64, &expected, &.{ rd.pick_r, rd.mw_r, a.used });
    if (separate) {
        try std.testing.expect(rd.sh_g > rd.mw_r and rd.sh_u > rd.sh_g and rd.sh_h > rd.sh_u);
    } else try std.testing.expect(rd.sh_g == 0 and rd.sh_u == 0 and rd.sh_h == 0);
}

test "round shared scratch: TP2 table-only offload needs just the routed picks and weights" {
    const saved = .{ r9700.shared, r9700.tripped, r9700.plain_round, force_skip, skip_file };
    defer {
        r9700.shared, r9700.tripped, r9700.plain_round, force_skip, skip_file = saved;
    }
    r9700.shared = true;
    r9700.tripped = false;
    r9700.plain_round = false;
    force_skip = false;
    skip_file = null;
    var c: @import("config.zig").Config = undefined;
    c.top_k = 6;
    const linear: weights.Linear = .{ .words = 0, .suh = 0, .svh = 0, .k = 5120, .n = 1152, .k2 = 0 };
    const sh: weights.SharedFfn = .{ .w1 = linear, .w3 = linear, .w2 = undefined };
    var layers = [_]weights.Layer{ .{ .idx = 0, .ratio = 0 }, .{ .idx = 1, .ratio = 0 } };
    var w: weights.Weights = undefined;
    w.layers = &layers;
    var e: Engine = undefined;
    e.c = &c;
    e.w = &w;
    e.world = 2;
    e.two = null;
    e.round_rows = default_rows;
    e.base_view = false;
    e.r9 = null; // rank 1 also drops the shared slot
    try std.testing.expect(e.sharedOffload());

    // pick_r, mw_r (256-byte aligned), requested bytes. Loop-only strips leave unadapted passes in the table.
    const compact = [3]u64{ 0x1000, 0x1200, 768 };
    const none = [3]u64{ 0, 0, 0 };
    try checkSharedScratch(&e, null, compact, false);
    layers[1].loop_shared = sh;
    e.round_rows = max_rows;
    try checkSharedScratch(&e, null, .{ 0x1000, 0x1500, 2304 }, false);
    e.round_rows = default_rows;
    r9700.tripped = true;
    try std.testing.expect(!e.sharedOffload());
    try checkSharedScratch(&e, null, compact, false); // re-arm can enable offload later
    r9700.tripped = false;
    e.base_view = true;
    try checkSharedScratch(&e, null, none, false);
    e.base_view = false;
    r9700.shared = false;
    try checkSharedScratch(&e, null, none, false);
    try checkSharedScratch(&e, "1", none, false);
    try checkSharedScratch(&e, "2", compact, false);
    force_skip = true;
    try checkSharedScratch(&e, null, compact, false);
    force_skip = false;
    skip_file = "probe";
    try checkSharedScratch(&e, null, compact, false);
    skip_file = null;

    // Mixed and separate layouts still share one compact pair and one gate / up / activation set.
    const separate = [3]u64{ 0x1000, 0x1200, 768 + 16 * 1152 * (4 + 4 + 2) };
    layers[1].loop_shared = null;
    layers[1].shared = sh;
    try checkSharedScratch(&e, null, separate, true);
    r9700.shared = true;
    try checkSharedScratch(&e, null, separate, true);
    layers[0].shared = sh;
    try checkSharedScratch(&e, null, separate, true);
}

test "context buckets as graph.py makes them" {
    try std.testing.expectEqual(@as(usize, 1024), bucketFor(1, 1 << 20));
    try std.testing.expectEqual(@as(usize, 4096), bucketFor(2230, 1 << 20));
    try std.testing.expectEqual(@as(usize, 4096), bucketFor(4096, 1 << 20));
    try std.testing.expectEqual(@as(usize, 8192), bucketFor(4097, 1 << 20));
    try std.testing.expectEqual(@as(usize, 4096), bucketFor(5000, 4096));
}

/// A graph handle backed by host counters for the round and draft cache tests.
pub const FakeGraphExec = struct {
    fail: bool = false,
    launches: usize = 0,
    releases: usize = 0,

    pub fn exec(f: *FakeGraphExec, d: *gpu.Driver) gpu.graph.Exec {
        if (gpu.backend == .hip) {
            d.api.hipGraphLaunch = launch;
            d.api.hipGraphExecDestroy = destroy;
        } else {
            d.api.cuGraphLaunch = launch;
            d.api.cuGraphExecDestroy = destroy;
        }
        return .{ .d = d, .handle = @ptrCast(f) };
    }

    fn launch(handle: gpu.abi.GraphExec, _: gpu.abi.Stream) callconv(.c) gpu.abi.Result {
        const f: *FakeGraphExec = @ptrCast(@alignCast(handle.?));
        f.launches += 1;
        return if (f.fail) gpu.abi.error_not_ready else gpu.abi.success;
    }

    fn destroy(handle: gpu.abi.GraphExec) callconv(.c) gpu.abi.Result {
        const f: *FakeGraphExec = @ptrCast(@alignCast(handle.?));
        f.releases += 1;
        return gpu.abi.success;
    }
};

test "round graph cache owns the exec only after a successful first launch" {
    const t = std.testing;
    const key: Graphs.Key = .{ .rows = 1, .bucket = 1024, .stretch = 0 };
    const start: Carry = .{ .h = 1, .spare = 2, .pre = 3, .pre_f = 4 };
    var end = start;
    end.kk = 7;
    end.has_cand = true;
    var d: gpu.Driver = undefined;
    var e: Engine = undefined;
    e.s = .{ .d = &d, .handle = null };
    var oom: FakeGraphExec = .{};
    var failed: FakeGraphExec = .{ .fail = true };
    var good: FakeGraphExec = .{};
    {
        var g = Graphs.init(t.failing_allocator);
        defer g.deinit();
        try t.expectError(error.OutOfMemory, g.launchNew(key, e.s, oom.exec(&d), start, end));
        try t.expectEqual(0, g.count());
        try t.expectEqual(0, oom.launches);
        try t.expectEqual(1, oom.releases);
        g.gpa = t.allocator;
        try t.expectError(error.NotReady, g.launchNew(key, e.s, failed.exec(&d), start, end));
        try t.expectEqual(0, g.count());
        try t.expectEqual(1, failed.launches);
        try t.expectEqual(1, failed.releases);
        try t.expectEqual(0, g.tick);
        try t.expectEqual(0, g.captured);
        try t.expectEqual(0, g.replayed);
        try t.expectEqual(0, g.dropped);

        try g.launchNew(key, e.s, good.exec(&d), start, end);
        try t.expectEqual(1, g.map.get(key).?.used);
        var cy = start;
        var rd: Round = undefined;
        try g.run(key, &e, &rd, undefined, undefined, &.{}, &cy, 0, 1);
        try t.expectEqualDeep(end, cy);
        try t.expectEqual(end.kk, rd.kk);
        try t.expect(rd.has_cand);
        try t.expectEqual(1, g.count());
        try t.expectEqual(1, g.captured);
        try t.expectEqual(1, g.replayed);
        try t.expectEqual(2, g.tick);
        try t.expectEqual(g.tick, g.map.get(key).?.used);
        try t.expectEqual(2, good.launches);
        try t.expectEqual(0, good.releases);
    }
    try t.expectEqual(1, oom.releases);
    try t.expectEqual(1, failed.releases);
    try t.expectEqual(1, good.releases);
}

test "rank phase graph replay selects the marked stretch only while tracing" {
    var g = Graphs.init(std.testing.allocator);
    defer g.deinit();
    const plain: Graphs.Key = .{ .rows = 6, .bucket = 1024, .stretch = 1 };
    var marked = plain;
    marked.rank_phase = true;
    const start: Carry = .{ .h = 1, .spare = 2, .pre = 3, .pre_f = 4 };
    var d: gpu.Driver = undefined;
    var e: Engine = undefined;
    e.s = .{ .d = &d, .handle = null };
    var timed: FakeGraphExec = .{};
    var stock: FakeGraphExec = .{};
    try g.launchNew(marked, e.s, timed.exec(&d), start, start);
    try std.testing.expect(!g.map.contains(plain));
    try g.launchNew(plain, e.s, stock.exec(&d), start, start);

    var cy = start;
    var rd: Round = undefined;
    rd.rank_phase_path = .eager;
    try g.run(marked, &e, &rd, undefined, undefined, &.{}, &cy, 20, 21);
    try std.testing.expectEqual(rank_phase.Sample.Path.replay, rd.rank_phase_path);
    try std.testing.expectEqual(2, timed.launches);
    rd.rank_phase_path = .eager;
    try g.run(plain, &e, &rd, undefined, undefined, &.{}, &cy, 20, 21);
    try std.testing.expectEqual(rank_phase.Sample.Path.eager, rd.rank_phase_path);
    try std.testing.expectEqual(2, stock.launches);
    try std.testing.expectEqual(2, timed.launches);
}

/// error.NotPortedYet with its site on stderr (a request that reaches a path the port lacks names it in the log).
fn notPorted(src: std.builtin.SourceLocation) error{NotPortedYet} {
    std.debug.print("{{\"not_ported\": \"{s}:{d}\"}}\n", .{ src.file, src.line });
    return error.NotPortedYet;
}

test "TF_DS_HC_INLINE: a round's mixes hand hcPre2 no sink, and the side stream is refused" {
    const sk: tri_hc.Sink = .{ .s = undefined, .fork = undefined, .cnt = 0x40 };
    try std.testing.expectEqual(@as(u64, 0x40), mixSink(sk).?.cnt); // off: the round's sink, as before
    tri_hc.inline_mix = true;
    defer tri_hc.inline_mix = false;
    try std.testing.expect(mixSink(sk) == null);
    // refused before it reads the round or the engine
    var rd: Round = undefined;
    try std.testing.expectError(error.HcInlineHasNoSide, rd.useSide(undefined));
}

test "TF_DS_ROUND_ENGRAM_ROWS: the rows exchange from 2 rows on, its own rows read straight into the gather" {
    const li = 1;
    var c: @import("config.zig").Config = undefined;
    c.engram_layers = .{};
    c.engram_layers.items[0] = li;
    c.engram_layers.len = 1;
    var layers: [2]weights.Layer = undefined;
    layers[li].engram_wkv = .{ .words = 0x1000, .suh = 0x2000, .svh = 0x3000, .k = 3072, .n = 25600, .k2 = 12 };
    var w: weights.Weights = undefined;
    w.layers = &layers;
    var e: Engine = undefined;
    e.c = &c;
    e.w = &w;
    e.round_rows = default_rows;
    var rd: Round = undefined;
    rd.e_in = 0x10000;
    rd.ekg = 0x20000;
    rd.ekv_ref = 0x30000;
    var cm: coll.Coll = undefined;
    e.comm = &cm;
    for ([_]index_rows.Mode{ .off, .split, .check }) |mode| for (0..2) |rank| for (1..default_rows + 1) |rows| {
        e.round_engram = mode;
        cm.rank = @intCast(rank);
        rd.r = rows;
        const on = mode != .off and rows >= 2;
        try std.testing.expectEqual(on, engramRowsOn(&e, rows));
        const at = if (on) rd.ekg + rank * rows * 3072 * 2 else rd.e_in;
        try std.testing.expectEqual(at, try rd.engramIn(&e, li, 3072));
    };
    try std.testing.expectEqual(rd.ekv_ref + default_rows * 25600 * 2, try rd.ekvRef(&e, li, 1));
    // the rank's own half of the words, which the prefetch before the layer touches
    const whole = linearBytes(layers[li].engram_wkv.?);
    try std.testing.expectEqual([2]u64{ whole[0], whole[1] / 2 }, prompt.halfWords(layers[li].engram_wkv.?, 0));
    try std.testing.expectEqual([2]u64{ whole[0] + whole[1] / 2, whole[1] / 2 }, prompt.halfWords(layers[li].engram_wkv.?, 1));
}

/// Two ranks' Engram layer on host memory: recorded launches and gathers, run in lockstep by kernel stand-ins.
const EngramSim = struct {
    const Op = union(enum) {
        kernel: struct { f: usize, y: u32, args: gpu.Args },
        begin: struct { site: coll.Site, send: u64, recv: u64, bytes: usize },
        end,
    };
    const rot = 0x100;
    const lin = 0x200;
    const add = 0x300;
    const copy = 0x400;
    const strided = 0x500;
    var ops: [2]std.ArrayList(Op) = .{ .empty, .empty };
    var rank: usize = 0;
    var wire: usize = 0; // a rank's bytes sent
    var aborts: usize = 0;
    var readback_ok = true;
    var driver: gpu.Driver = undefined;

    fn accept(_: gpu.abi.Function, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: gpu.abi.Stream, _: gpu.abi.Params, _: gpu.abi.Params) callconv(.c) gpu.abi.Result {
        return 0;
    }
    fn readback(dst: gpu.abi.Ptr, src: gpu.abi.Ptr, n: usize) callconv(.c) gpu.abi.Result {
        if (!readback_ok) return 600; // (hipErrorNotReady)
        @memcpy(at(u8, @intFromPtr(dst))[0..n], at(u8, @intFromPtr(src))[0..n]);
        return 0;
    }
    fn push(o: Op) void {
        ops[rank].append(std.testing.allocator, o) catch @panic("out of memory");
    }
    fn launch(f: gpu.Function, cfg: gpu.launch.Config, a: *const gpu.Args) gpu.Error!void {
        push(.{ .kernel = .{ .f = @intFromPtr(f.handle.?), .y = cfg.grid.y, .args = a.* } });
    }
    fn begin(_: *anyopaque, _: gpu.Stream, s: coll.Site, send: u64, recv: u64, bytes: usize) coll.Error!void {
        push(.{ .begin = .{ .site = s, .send = send, .recv = recv, .bytes = bytes } });
    }
    fn end(_: *anyopaque, _: gpu.Stream) coll.Error!void {
        push(.end);
    }
    fn gather(p: *anyopaque, s: gpu.Stream, site: coll.Site, send: u64, recv: u64, bytes: usize) coll.Error!void {
        try begin(p, s, site, send, recv, bytes);
        try end(p, s);
    }
    fn abort(_: *anyopaque, _: coll.Reason) void {
        aborts += 1;
    }
    fn close(_: *anyopaque) void {}
    const vt: coll.Coll.VTable = .{ .all_gather = gather, .abort = abort, .close = close, .gather_begin = begin, .gather_end = end };

    fn at(comptime T: type, p: u64) [*]T {
        return @ptrFromInt(p);
    }
    fn arg(comptime T: type, a: *const gpu.Args) *align(8) const T {
        return @ptrCast(@alignCast(&a.storage));
    }
    fn addRows(a: [*]const f32, b: [*]const f32, out: [*]u16, n: usize) void {
        for (0..n) |i| {
            const u: u32 = @bitCast(a[i] + b[i]);
            out[i] = @truncate((u +% 0x7fff +% (u >> 16 & 1)) >> 16); // (finite values: nearest, ties to even)
        }
    }
    /// A kernel's stand-in: an output depends on every input it should, and on its own column block's words alone.
    fn kernel(f: usize, a: *const gpu.Args) !void {
        switch (f) {
            rot => {
                const g = arg(exl3_linear.RArgs, a);
                for (g.l[0..@intCast(g.n)]) |l| for (0..@intCast(g.M)) |r| for (0..@intCast(l.K)) |k| {
                    at(u16, l.xh)[r * @as(usize, @intCast(l.K)) + k] = (at(u16, l.x)[r * @as(usize, @intCast(l.ldx)) + k] ^ at(u16, l.suh)[k]) *% 0x6255;
                };
            },
            lin => {
                const g = arg(exl3_linear.GArgs, a);
                for (g.l[0..@intCast(g.n)]) |l| {
                    try std.testing.expect(l.SK == 1 and l.counters != 0);
                    const n: usize = @intCast(l.N);
                    const words: usize = @intCast(l.stride_nb);
                    for (0..@intCast(g.M)) |r| {
                        const row = std.hash.Wyhash.hash(0, std.mem.sliceAsBytes(at(u16, l.xh)[r * @as(usize, @intCast(l.ldx)) ..][0..@intCast(l.K)]));
                        for (0..n / 128) |nb| {
                            const t = at(u32, l.T)[nb * words ..][0..words];
                            const tile = std.hash.Wyhash.hash(row, std.mem.sliceAsBytes(t[0..16])) ^ std.hash.Wyhash.hash(row, std.mem.sliceAsBytes(t[words - 16 ..]));
                            for (0..128) |j| {
                                const h = (tile +% at(u16, l.svh)[nb * 128 + j]) *% (0x9e3779b97f4a7c15 +% 2 * j);
                                const v: f32 = @floatFromInt(@as(i32, @truncate(@as(i64, @bitCast(h)) >> 32)));
                                at(f32, l.y)[r * @as(usize, @intCast(l.ldy)) + nb * 128 + j] = std.math.ldexp(v, -@as(i32, @intCast(h & 31)));
                            }
                        }
                    }
                }
            },
            add => {
                const g = arg([4]u64, a);
                addRows(at(f32, g[0]), at(f32, g[1]), at(u16, g[2]), g[3]);
            },
            else => return error.UnexpectedKernel,
        }
    }

    /// Both ranks' recorded work: each up to a gather's end, then the two ends.
    fn run() !void {
        const gpa = std.testing.allocator;
        defer for (&ops) |*l| l.clearRetainingCapacity();
        var i: [2]usize = .{ 0, 0 };
        wire = 0;
        while (true) {
            var sent: [2][]u8 = undefined;
            var begun: [2]@FieldType(Op, "begin") = undefined;
            var n: usize = 0;
            defer for (sent[0..n]) |s| gpa.free(s);
            for (0..2) |k| {
                var open = false;
                while (i[k] < ops[k].items.len) : (i[k] += 1) switch (ops[k].items[i[k]]) {
                    .kernel => |x| if (x.f == copy) {
                        // copy_rows16: (src, src stride, dst, dst stride, words of 16 bytes), a row a grid y
                        const g = arg([5]u64, &x.args);
                        for (0..x.y) |r| @memcpy(at(u8, g[2] + r * g[3] * 16)[0 .. g[4] * 16], at(u8, g[0] + r * g[1] * 16)[0 .. g[4] * 16]);
                    } else try kernel(x.f, &x.args),
                    .begin => |b| {
                        try std.testing.expect(!open);
                        open = true;
                        begun[k] = b;
                        sent[k] = try gpa.dupe(u8, at(u8, b.send)[0..b.bytes]);
                        n = k + 1;
                        if (k == 0) wire += b.bytes;
                        @memcpy(at(u8, b.recv + k * b.bytes)[0..b.bytes], sent[k]);
                        // the peer's block is poison until the gather's end
                        @memset(at(u8, b.recv + (1 - k) * b.bytes)[0..b.bytes], 0xa5);
                    },
                    else => break,
                };
                try std.testing.expectEqual(open, i[k] < ops[k].items.len);
            }
            if (i[0] == ops[0].items.len) return std.testing.expectEqual(ops[1].items.len, i[1]);
            try std.testing.expect(i[1] < ops[1].items.len);
            // the two ranks at one site with one size
            try std.testing.expect(std.meta.eql(begun[0].site, begun[1].site) and begun[0].bytes == begun[1].bytes);
            for (0..2) |k| {
                const peer = sent[1 - k];
                switch (ops[k].items[i[k]]) {
                    .end => @memcpy(at(u8, begun[k].recv + (1 - k) * peer.len)[0..peer.len], peer),
                    else => unreachable,
                }
                i[k] += 1;
            }
        }
    }
};

test "TF_DS_ROUND_ENGRAM_ROWS: both ranks' rows exchange gives the projections' gather's bytes at 2 to 16 rows" {
    if (gpu.backend != .hip) return error.SkipZigTest; // the kernels' stand-ins hook HIP launches
    const S = EngramSim;
    const saved = gpu.launch.before;
    defer gpu.launch.before = saved;
    gpu.launch.before = S.launch;
    defer for (&S.ops) |*l| {
        l.deinit(std.testing.allocator);
        l.* = .empty;
    };
    S.driver.api.hipModuleLaunchKernel = S.accept;
    const d = &S.driver;
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();
    const a = arena_state.allocator();
    var rng = std.Random.DefaultPrng.init(20261223);
    const li = 1;
    const K = 1024;
    const N = 8192;
    const k2 = 12;
    const R = default_rows;
    var c: @import("config.zig").Config = undefined;
    c.engram_layers = .{};
    c.engram_layers.items[0] = li;
    c.engram_layers.len = 1;
    var kernels: exl3_linear.Kernels = .{ .module = undefined, .rot_many = .{ .d = d, .handle = @ptrFromInt(S.rot) }, .kit_owned = true };
    kernels.glinear[k2][exl3_linear.codebook_mul1][1] = .{ .d = d, .handle = @ptrFromInt(S.lin) };
    var o: ops_mod.Ops = undefined;
    o.add2_bf16 = .{ .d = d, .handle = @ptrFromInt(S.add) };
    o.copy16 = .{ .d = d, .handle = @ptrFromInt(S.copy) };
    o.strided = .{ .d = d, .handle = @ptrFromInt(S.strided) };
    var fk: u8 = 0;
    const guard = 4096;
    const canary: u8 = 0x5c;
    var layers: [2][2]weights.Layer = undefined;
    var ws: [2]weights.Weights = undefined;
    var comms: [2]coll.Coll = undefined;
    var e: [2]Engine = undefined;
    var rd: [2]Round = undefined;
    const ch = try a.alloc(Chunk, 2);
    var ekg: [2][]u8 = undefined;
    var ins: [2][]u8 = undefined;
    for (0..2) |k| {
        // the rank's K slice of the layer: every byte its own
        const st = exl3_linear.strides(.{ .words = 0, .suh = 0, .svh = 0, .k = K, .n = N, .k2 = k2 });
        const words = try a.alignedAlloc(u8, .fromByteUnits(256), N / 128 * @as(usize, @intCast(st[1])) * 4);
        const suh = try a.alignedAlloc(u8, .fromByteUnits(256), K * 2);
        const svh = try a.alignedAlloc(u8, .fromByteUnits(256), N * 2);
        for ([_][]u8{ words, suh, svh }) |b| rng.random().bytes(b);
        layers[k][li].engram_wkv = .{ .words = @intFromPtr(words.ptr), .suh = @intFromPtr(suh.ptr), .svh = @intFromPtr(svh.ptr), .k = K, .n = N, .k2 = k2 };
        ws[k] = undefined;
        ws[k].layers = &layers[k];
        comms[k] = .{ .ptr = &fk, .vtable = &S.vt, .rank = @intCast(k), .world = 2, .capturable = true };
        const x = &e[k];
        x.* = undefined;
        x.d = d;
        x.s = .{ .d = d, .handle = null };
        x.c = &c;
        x.w = &ws[k];
        x.world = 2;
        x.two = null;
        x.comm = &comms[k];
        x.lin = &kernels;
        x.ops = &o;
        x.round_rows = R;
        ch[k].gxh = @intFromPtr((try a.alignedAlloc(u8, .fromByteUnits(256), R * K * 2)).ptr);
        ch[k].gz = 0;
        ch[k].counters[0] = .{ .words = @intFromPtr(words.ptr), .ptr = 0x40 };
        ch[k].n_counters = 1;
        rd[k] = undefined;
        ins[k] = try a.alignedAlloc(u8, .fromByteUnits(256), R * K * 2);
        rng.random().bytes(ins[k]);
        ekg[k] = try a.alignedAlloc(u8, .fromByteUnits(256), 2 * R * N * 4 + guard);
        rd[k].e_in = @intFromPtr(ins[k].ptr);
        rd[k].ek = @intFromPtr((try a.alignedAlloc(u8, .fromByteUnits(256), R * N * 4)).ptr);
        rd[k].ekg = @intFromPtr(ekg[k].ptr);
        rd[k].ekv = @intFromPtr((try a.alignedAlloc(u8, .fromByteUnits(256), R * N * 2)).ptr);
    }
    // what engramPeerLoad leaves: the peer's strips and svh of this rank's columns, with the peer's suh
    for (0..2) |k| {
        const pl = layers[1 - k][li].engram_wkv.?;
        const half = prompt.halfWords(pl, k);
        e[k].engram_peer = .{ .{ .words = half[0], .suh = pl.suh, .svh = pl.svh + k * N, .k = K, .n = N / 2, .k2 = k2, .plan_n = N }, null };
        try std.testing.expect(prompt.engramRoundRows(&e[k], li));
    }
    const want = try a.alloc(u8, R * N * 2);
    for (2..R + 1) |rows| {
        for (0..2) |k| {
            rd[k].r = rows;
            e[k].round_engram = .off;
            S.rank = k;
            @memset(ekg[k], canary);
            try engramWhole(&e[k], &rd[k], &ch[k], li, layers[k][li].engram_wkv.?, rd[k].ekv, null);
        }
        try S.run();
        try std.testing.expectEqual(rows * N * 4, S.wire);
        const got = [2][]const u8{ S.at(u8, rd[0].ekv)[0 .. rows * N * 2], S.at(u8, rd[1].ekv)[0 .. rows * N * 2] };
        try std.testing.expectEqualSlices(u8, got[0], got[1]);
        @memcpy(want[0..got[0].len], got[0]);
        for (0..2) |k| {
            e[k].round_engram = .split;
            S.rank = k;
            @memset(ekg[k], canary);
            @memset(@constCast(got[k]), 0);
            @memcpy(S.at(u8, try rd[k].engramIn(&e[k], li, K))[0 .. rows * K * 2], ins[k][0 .. rows * K * 2]);
            try engramByRows(&e[k], &rd[k], &ch[k], li, layers[k][li].engram_wkv.?);
        }
        try S.run();
        try std.testing.expectEqual(rows * (K * 2 + N / 2 * 2), S.wire);
        for (0..2) |k| {
            try std.testing.expectEqualSlices(u8, want[0..got[k].len], got[k]);
            for (ekg[k][2 * rows * N * 4 ..][0..guard]) |b| try std.testing.expectEqual(canary, b);
        }
    }
    // a launch that fails inside the rows' begun gather aborts the collectives: the peer is not left waiting
    kernels.glinear[k2][exl3_linear.codebook_mul1][1] = null;
    S.aborts = 0;
    S.rank = 0;
    try std.testing.expectError(error.CollectiveFailed, engramByRows(&e[0], &rd[0], &ch[0], li, layers[0][li].engram_wkv.?));
    try std.testing.expectEqual(@as(usize, 1), S.aborts);
    // check: equal sums pass; a readback that fails aborts the collectives, as a difference does
    S.driver.api.hipMemcpyDtoH = S.readback;
    e[0].round_engram = .check;
    const refs = try a.alignedAlloc(u8, .fromByteUnits(256), 2 * R * N * 2);
    @memset(refs, 0);
    rd[0].ekv_ref = @intFromPtr(refs.ptr);
    try checkEngramRows(&e[0], &rd[0]);
    try std.testing.expectEqual(@as(usize, 1), S.aborts);
    S.readback_ok = false;
    try std.testing.expectError(error.CollectiveFailed, checkEngramRows(&e[0], &rd[0]));
    try std.testing.expectEqual(@as(usize, 2), S.aborts);
    // no peer projection, a dense layer or one with split-K partials: refused, never projected with the wrong words
    const peer = e[0].engram_peer;
    e[0].engram_peer = .{ null, null };
    try std.testing.expect(!prompt.engramRoundRows(&e[0], li));
    try std.testing.expectError(error.NoEngramPeer, prompt.engramHalfRows(&e[0], &ch[0], 2, li, 1, rd[0].ekg, rd[0].ek));
    e[0].engram_peer = peer;
    e[0].engram_peer[0].?.plan_n = 1024;
    try std.testing.expect(!prompt.engramRoundRows(&e[0], li));
    e[0].engram_peer = peer;
    layers[0][li].engram_wkv.?.dense = 1;
    try std.testing.expect(!prompt.engramRoundRows(&e[0], li));
}

test "TF_DS_HEAD_ARGMAX: the halves' argmax and their merge take argmaxRows' choice" {
    const half = 41;
    const world = 2;
    const vocab = world * half;
    const nan = std.math.nan(f32);
    const inf = std.math.inf(f32);
    const rows = 11;
    var x: [rows][vocab]f32 = undefined;
    var rng = std.Random.DefaultPrng.init(20261210);
    for (&x) |*r| {
        for (r) |*v| v.* = rng.random().floatNorm(f32) * 8;
    }
    x[1][5] = 7.0;
    x[1][half + 9] = 7.0; // equal maxima across the halves: the lower id
    x[2][half - 1] = -3.0;
    x[2][half] = -3.0; // equal at the boundary
    @memset(&x[3], -1.0);
    x[3][3] = -0.0;
    x[3][7] = 0.0; // -0.0 before +0.0: equal, the first
    x[4][0] = nan;
    x[4][half + 1] = 1e9; // a leading NaN: 0, whatever the rest
    x[5][11] = nan;
    x[5][half + 4] = nan; // NaNs never win
    @memset(&x[6], -inf); // all -inf: 0
    @memset(&x[7], nan); // all NaN: 0
    x[8][12] = inf;
    x[8][half + 2] = inf; // +inf twice: the lower id
    @memset(&x[9], 3.5); // all equal: 0
    @memset(x[10][half..], nan); // rank 1's half all NaN: nothing from it can win
    var pairs: [world * rows]HeadPair = undefined; // [rank, rows]
    for (0..rows) |r| {
        pairs[r] = halfArgmax(x[r][0..half], true);
        pairs[rows + r] = halfArgmax(x[r][half..], false);
    }
    var got: [rows]u32 = undefined;
    mergeHalfArgmax(&pairs, rows, world, half, &got);
    for (0..rows) |r| try std.testing.expectEqual(@as(u32, @intCast(sampling.argmax(&x[r]))), got[r]);
}

test "candidate merge: the per-half top lists' union is topCandidates' first want, and draws as sampleRow" {
    const half = 97;
    const world = 2;
    const vocab = world * half;
    const want = 64; // >= every top_k + margin the test draws with
    const rows = 5;
    var x: [rows][vocab]f32 = undefined;
    var rng = std.Random.DefaultPrng.init(20261210);
    for (&x) |*row| {
        for (row) |*v| v.* = rng.random().floatNorm(f32) * 8;
    }
    x[1][3] = 7.0;
    x[1][4] = 7.0; // ties inside a half
    x[2][half - 1] = -3.0;
    x[2][half] = -3.0; // equal at the boundary: the lower global id
    x[3][half + 2] = 9.0; // the top on rank 1
    @memset(&x[4], -1.0);
    x[4][5] = -0.0;
    x[4][6] = 0.0; // -0.0 == +0.0: the lower id
    var recv: [world * rows * cand_stride]u8 = @splat(0);
    for (0..rows) |r| {
        for (0..world) |rank| {
            var cv: [sampling.max_candidates]f32 = undefined;
            var ci: [sampling.max_candidates]i64 = undefined;
            const n = sampling.topCandidates(x[r][rank * half ..][0..half], want, &cv, &ci);
            const base = (rank * rows + r) * cand_stride;
            for (0..want) |j| {
                const off = base + 8 + j * @sizeOf(HeadPair);
                const v: f32 = if (j < n) cv[j] else -std.math.inf(f32);
                const id: u32 = if (j < n) @intCast(ci[j]) else std.math.maxInt(u32);
                std.mem.writeInt(u32, recv[off..][0..4], @bitCast(v), .little);
                std.mem.writeInt(u32, recv[off + 4 ..][0..4], id, .little);
            }
        }
        var values: [sampling.max_candidates]f32 = undefined;
        var ids: [sampling.max_candidates]i64 = undefined;
        const n = mergeCandidates(&recv, rows, r, world, half, want, &values, &ids);
        var ev: [sampling.max_candidates]f32 = undefined;
        var ei: [sampling.max_candidates]i64 = undefined;
        const en = sampling.topCandidates(&x[r], want, &ev, &ei);
        try std.testing.expectEqual(en, n);
        for (0..n) |j| {
            try std.testing.expectEqual(ei[j], ids[j]);
            try std.testing.expectEqual(@as(u32, @bitCast(ev[j])), @as(u32, @bitCast(values[j])));
        }
        for ([_]usize{ 1, 5, 20, 56 }) |top_k| {
            const s: sampling.Sampling = .{ .seed = 0xabc + top_k, .temperature = 0.6, .top_k = top_k, .top_p = 0.95 };
            const pos: u64 = 400 + 3 * r;
            try std.testing.expectEqual(try sampling.sampleRow(&x[r], pos, s), sampling.chooseCandidates(values[0..n], ids[0..n], pos, s));
        }
    }
}

test "a gather site's deferred prefetch must meet its gather before the stretch joins" {
    // refused before it reads the engine or the prefetch stream
    var rd: Round = undefined;
    rd.pf_pending = .{};
    try std.testing.expectError(error.PrefetchPending, rd.joinPrefetch(undefined));
}

test "a gather site's prefetch forks between its gather's begin and end; a failed fork aborts the begun gather" {
    if (gpu.backend != .hip) return error.SkipZigTest; // the fake runtime below is HIP's
    const F = struct {
        const Ev = struct { k: u8, a: usize = 0, b: usize = 0 };
        var log: [32]Ev = undefined;
        var n: usize = 0;
        var fail: bool = false;
        var driver: gpu.Driver = undefined;
        fn push(k: u8, a: usize, b: usize) void {
            log[n] = .{ .k = k, .a = a, .b = b };
            n += 1;
        }
        fn h(x: ?*anyopaque) usize {
            return if (x) |q| @intFromPtr(q) else 0;
        }
        fn record(ev: gpu.abi.Event, st: gpu.abi.Stream) callconv(.c) gpu.abi.Result {
            push('R', h(ev), h(st));
            return 0;
        }
        fn wait(st: gpu.abi.Stream, ev: gpu.abi.Event, _: c_uint) callconv(.c) gpu.abi.Result {
            push('W', h(st), h(ev));
            return 0;
        }
        var mode: c_int = -1; // the last launch's Prefetch.mode, from its argument bytes
        fn launch(f: gpu.abi.Function, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, st: gpu.abi.Stream, args: gpu.abi.Params, _: gpu.abi.Params) callconv(.c) gpu.abi.Result {
            mode = @as(*const ops_mod.Prefetch, @ptrCast(@alignCast(args.?[0].?))).mode;
            push('L', h(st), h(f));
            return 0;
        }
        fn before(_: gpu.Function, _: gpu.Config, _: *const gpu.Args) gpu.Error!void {
            if (fail) return error.OutOfDeviceMemory; // a GPU failure lanes.zig does not count as the pair's
        }
        fn gather(_: *anyopaque, _: gpu.Stream, site: coll.Site, _: u64, _: u64, bytes: usize) coll.Error!void {
            push('G', site.layer, bytes);
        }
        fn begin(_: *anyopaque, _: gpu.Stream, site: coll.Site, _: u64, _: u64, bytes: usize) coll.Error!void {
            push('B', site.layer, bytes);
        }
        fn end(_: *anyopaque, _: gpu.Stream) coll.Error!void {
            push('E', 0, 0);
        }
        fn abort(_: *anyopaque, r: coll.Reason) void {
            push('A', @backingInt(r), 0);
        }
        fn close(_: *anyopaque) void {}
        fn expect(want: []const Ev) !void {
            defer n = 0;
            try std.testing.expectEqual(want.len, n);
            for (want, log[0..n]) |x, y| try std.testing.expectEqual(x, y);
        }
    };
    const saved = gpu.launch.before;
    defer gpu.launch.before = saved;
    gpu.launch.before = F.before;
    F.driver.api.hipEventRecord = F.record;
    F.driver.api.hipStreamWaitEvent = F.wait;
    F.driver.api.hipModuleLaunchKernel = F.launch;
    const d = &F.driver;
    var fk: u8 = 0;
    const vt: coll.Coll.VTable = .{ .all_gather = F.gather, .abort = F.abort, .close = F.close, .gather_begin = F.begin, .gather_end = F.end };
    const c: coll.Coll = .{ .ptr = &fk, .vtable = &vt, .rank = 0, .world = 2, .capturable = true };
    var o: ops_mod.Ops = undefined;
    o.l2_prefetch = .{ .d = d, .handle = @ptrFromInt(0x90) };
    var e: Engine = undefined;
    e.s = .{ .d = d, .handle = @ptrFromInt(0x10) }; // the main stream
    e.comm = &c;
    e.ops = &o;
    e.ring = null;
    e.two = null;
    var rd: Round = undefined;
    rd.pf = .{ .d = d, .handle = @ptrFromInt(0x20) }; // the prefetch stream, its fork (0x30) and join (0x40) events
    rd.pf_fork = .{ .d = d, .handle = @ptrFromInt(0x30) };
    rd.pf_join = .{ .d = d, .handle = @ptrFromInt(0x40) };
    rd.pf_out = false;
    rd.pf_pending = null;
    const ranges = [_][2]u64{ .{ 0x1000, 6 << 20 }, .{ 0x2000, 4 << 20 }, .{ 0, 0 }, .{ 0x3000, 1 << 20 } };

    // a gather site: nothing launched yet, the ranges packed (the budget cuts the second); a second one refused
    try rd.prefetch(&e, &ranges, 8 << 20, true);
    try F.expect(&.{});
    try std.testing.expectEqual(@as(u32, 2), @as(u32, @intCast(rd.pf_pending.?.n)));
    try std.testing.expectEqual(@as(u64, 2 << 20), rd.pf_pending.?.bytes[1]);
    try std.testing.expectError(error.PrefetchPending, rd.prefetch(&e, &ranges, 8 << 20, true));
    // its gather: begin, the fork (main -> prefetch stream), the launch, the join recorded, end; then the join
    try rd.gatherPf(&e, 0x5000, 0x6000, 96, .at(.round_attn, 7));
    try std.testing.expect(rd.pf_pending == null and rd.pf_out);
    try std.testing.expectEqual(@as(c_int, 0), F.mode); // plain loads
    F.mode = -1;
    try rd.joinPrefetch(&e);
    try F.expect(&.{ .{ .k = 'B', .a = 7, .b = 384 }, .{ .k = 'R', .a = 0x30, .b = 0x10 }, .{ .k = 'W', .a = 0x20, .b = 0x30 }, .{ .k = 'L', .a = 0x20, .b = 0x90 }, .{ .k = 'R', .a = 0x40, .b = 0x20 }, .{ .k = 'E' }, .{ .k = 'W', .a = 0x10, .b = 0x40 } });
    try std.testing.expect(!rd.pf_out);
    // no prefetch waiting: the plain gather; the wq_b site (not a gather site) forks at once
    try rd.gatherPf(&e, 0x5000, 0x6000, 96, .at(.round_moe, 7));
    try rd.prefetch(&e, &ranges, 16 << 20, false);
    try std.testing.expectEqual(@as(c_int, 0), F.mode);
    try F.expect(&.{ .{ .k = 'G', .a = 7, .b = 384 }, .{ .k = 'R', .a = 0x30, .b = 0x10 }, .{ .k = 'W', .a = 0x20, .b = 0x30 }, .{ .k = 'L', .a = 0x20, .b = 0x90 }, .{ .k = 'R', .a = 0x40, .b = 0x20 } });
    try rd.joinPrefetch(&e);
    F.n = 0;

    // the fork's launch fails inside the begun gather: the collectives aborted (device_fault), no end, the pair's error
    try rd.prefetch(&e, &ranges, 8 << 20, true);
    F.fail = true;
    defer F.fail = false;
    try std.testing.expectError(error.CollectiveFailed, rd.gatherPf(&e, 0x5000, 0x6000, 96, .at(.round_moe, 9)));
    try F.expect(&.{ .{ .k = 'B', .a = 9, .b = 384 }, .{ .k = 'R', .a = 0x30, .b = 0x10 }, .{ .k = 'W', .a = 0x20, .b = 0x30 }, .{ .k = 'A', .a = @backingInt(coll.Reason.device_fault) } });
    try std.testing.expect(rd.pf_pending == null);
}
