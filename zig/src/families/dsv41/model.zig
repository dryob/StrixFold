//! One TP rank of DeepSeek-V4.1-Flash loaded for serving: the weights, kernels, caches and buffers the layer gate sets
//! up (layer_main.zig), for a pool of draft.max_streams streams (MultiDecoder's slots: each stream's window rings,
//! positional stores and drafter rings in its slot, its compressed rows in its extent of one shared plane), and the
//! primitives a lane round runs on them. Both ranks run the same primitives in the same order (lanes.zig sends them
//! to rank 1): a prompt's chunks into its stream's slot and extent (fill), one round over every stream's window and
//! the windows' taps absorbed (verify), and the drafter's batched pass (pass). Every primitive is the gates' own code
//! path (prompt.zig, round.zig, draft.zig) with no checks.
const std = @import("std");
const gpu = @import("gpu");
const Config = @import("config.zig").Config;
const rank_cache = @import("rank_cache.zig");
const weights = @import("weights.zig");
const prompt = @import("prompt.zig");
const prompt_tiles = @import("prompt_tiles.zig");
const loop_mod = @import("loop.zig");
const loop_kernels = @import("loop_kernels.zig");
const tri_basic = @import("tri_basic.zig");
const prompt2d = @import("prompt2d.zig");
const round = @import("round.zig");
const rank_phase = @import("rank_phase.zig");
const draft = @import("draft.zig");
const engram = @import("engram.zig");
const engram_io = @import("engram_io.zig");
const engram_cache = @import("engram_cache.zig");
const engram_aio = @import("engram_aio.zig");
const engram_prefetch = @import("engram_prefetch.zig");
const exl3_prefill = @import("exl3_prefill.zig");
const exl3_linear = @import("exl3_linear.zig");
const dense = @import("dense.zig");
const r9700 = @import("r9700.zig");
const cotenant = @import("cotenant.zig");
const edit_mod = @import("edit.zig");
const exl3_experts = @import("exl3_experts.zig");
const ops_mod = @import("ops.zig");
const exact = @import("exact.zig");
const blas = @import("blas.zig");
const comm_mod = @import("comm.zig");
const coll = @import("coll.zig");
const index_rows = @import("prefill_index_rows.zig");
const fan_mod = @import("fan.zig");
/// HIP builds: kernel sets from the AMD kit (CUDA builds never reference it).
const hip_load = @import("hip_load.zig");
const tri_aux = @import("tri_aux.zig");
const tri_hc = @import("tri_hc.zig");
const link = @import("link.zig");
const ring2d = @import("ring2d.zig");
const rdma = @import("rdma.zig");

/// One startup phase in the rank log: wall seconds, and GiB/s when it moved weights.
fn logPhase(io: std.Io, t0: std.Io.Timestamp, name: []const u8, bytes: u64) void {
    const ns: u64 = @intCast(t0.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds);
    const secs = @as(f64, @floatFromInt(ns)) / 1e9;
    if (bytes > 0) {
        const gib = @as(f64, @floatFromInt(bytes)) / (1 << 30);
        std.log.info("startup: {s}: {d:.2} s ({d:.1} GiB, {d:.1} GiB/s)", .{ name, secs, gib, if (ns > 0) gib / secs else 0 });
    } else std.log.info("startup: {s}: {d:.2} s", .{ name, secs });
}

/// What a served request may carry (ADAPTER.md D13): text, or text with images when the vision tower is opened. The
/// checkpoint's config.json is never changed: a text model keeps its vision_config and simply never opens the tower.
pub const Modalities = enum { text, text_image };
/// CUDA keeps serving images when the checkpoint has a tower; HIP serves text unless asked (TF_DS_MODALITIES).
pub const default_modalities: Modalities = if (gpu.backend == .cuda and gpu.features.vision) .text_image else .text;

/// CUDA-only state (gpu.features): NCCL behind the collectives, the four-node split, its RDMA rings. Empty on HIP.
const Nccl = if (gpu.backend == .cuda) comm_mod.Comm else void;
const TwoNode = if (gpu.features.world4) prompt2d.Two else void;
const Rings2d = if (gpu.features.world4 and gpu.features.verbs_rdma) ring2d.Rings else void;
const HipKit = if (gpu.backend == .hip) *gpu.Kit else void;

/// The served prompt chunk (TF_DS_PREFILL_CHUNK): a prompt runs in chunks that start at its multiples.
pub const chunk_rows = 2048;

/// TF_DS_KEEP_GRAIN=N (every rank alike; default chunk_rows: as before): a prompt pass keeps its last state at the
/// multiple of N at or before its replay cut instead of the chunk end before it, so the conversation's next turn
/// runs again at most N + the window rows of this prompt instead of up to a chunk. N divides chunk_rows and is a
/// multiple of 16 (the compressors' ratio 2 and the candidates' blocks of 8 stay whole at a chunk's start). The pass
/// normally cuts at that point, then realigns a resume. TF_DS_INLINE_KEEP instead executes up to chunk_rows from
/// the resume and snapshots interior cuts while the per-layer rows are still live. Disk marks stay on their grid.
pub var keep_grain: usize = chunk_rows;
pub var inline_keep = false;
// Only the execution buffers widen. A disk block, a mark and a pool
// allocation unit remain 2048 rows; preRead and both peers use chunkLen.
var exec_rows: usize = chunk_rows;

test "wide ZIP preserves grid and fine saves with off-grid starts" {
    const old = inline_keep;
    const saved = keep_grain;
    const width = exec_rows;
    defer {
        inline_keep = old;
        keep_grain = saved;
        exec_rows = width;
    }
    inline_keep = true;
    keep_grain = 256;
    exec_rows = 4096;
    const caps = chunkCaps(256);
    var misses: usize = 0;
    for ([_]usize{ 0, 256, 768, 1536, 1792 }) |from| {
        for ([_]usize{ 1818, 2049, 3841, 4095, 4096, 4097, 20000, 75000, 160000 }) |len| {
            var start = from;
            const replay = len - 128;
            const fine = keepEnd(len, replay);
            var next: usize = chunk_rows;
            var kept = fine <= start;
            while (start < len) {
                const n = chunkLen(start, len, replay);
                const end = start + n;
                const halves = Model.splitAt(n, replay -| start, caps[0], caps[1]) orelse 0;
                if (halves > caps[0] or n - halves > caps[1]) misses += 1;
                const cuts = interiorCuts(start, end, replay);
                for ([_]usize{ cuts[0], cuts[1], end }) |at| {
                    if (at == 0 or at > replay) continue;
                    if (at == fine) kept = true;
                    if (at % chunk_rows == 0) {
                        misses += @intFromBool(at != next);
                        next += chunk_rows;
                    }
                }
                start = end;
            }
            misses += @intFromBool(!kept or next <= replay or start != len);
        }
    }
    try std.testing.expectEqualSlices(usize, &.{ 2048, 2048, 4096, 0 }, &.{ caps[0], caps[1], chunkLen(0, 75000, 74872), misses });
}

test "wide ZIP plans only splits that fit at the replay cut" {
    const width = exec_rows;
    defer exec_rows = width;
    exec_rows = 4096;
    const caps = chunkCaps(256);
    for ([_][3]usize{ .{ 0, 0, 2048 }, .{ 256, 259, 2048 }, .{ 256, 265, 2056 } }) |case| {
        const start, const replay, const want = case;
        const n = chunkLen(start, 4096, replay);
        try std.testing.expectEqual(want, n);
        if (n > caps[0]) try std.testing.expect(Model.splitAt(n, replay -| start, caps[0], caps[1]) != null);
    }
}

test "inline keep executes the full uncached span without losing a fine resume" {
    const saved = keep_grain;
    const old = inline_keep;
    defer {
        keep_grain = saved;
        inline_keep = old;
    }
    keep_grain = 256;
    inline_keep = false;
    const legacy = chunkLen(0, 1818, 1690);
    inline_keep = true;
    try std.testing.expectEqualSlices(usize, &.{ 1536, 1818, 1536, 282, 2048, 1700 }, &.{
        legacy,                     chunkLen(0, 1818, 1690),    keepEnd(1818, 1690), chunkLen(1536, 1818, 1690),
        chunkLen(1536, 3584, 3456), chunkLen(1536, 3236, 3108),
    });
}

/// Where a prompt of `len` tokens keeps its last state (replay = len - the window): 0, none.
pub fn keepEnd(len: usize, replay: usize) usize {
    return @min(replay, len - 1) / keep_grain * keep_grain;
}

/// The inline path packs from the resume position; otherwise keep the legacy cut and realignment.
pub fn chunkLen(start: usize, len: usize, replay: usize) usize {
    if (exec_rows > chunk_rows and len - start > chunk_rows) {
        // End a full batch on the disk grid, also after an off-grid resume.
        // At most one interior disk mark plus one fine keep can then occur.
        // The first half must end before replay on a four-row split boundary.
        const first: usize = @min(replay -| start, @as(usize, chunk_rows)) / 4 * 4;
        return @min(exec_rows - start % chunk_rows, len - start, first + chunk_rows);
    }
    if (keep_grain == chunk_rows or inline_keep) return @min(chunk_rows, len - start);
    var n = @min(chunk_rows - start % chunk_rows, len - start);
    const k = keepEnd(len, replay);
    if (k > start and k - start < n) n = k - start;
    return n;
}

/// At most one disk-grid boundary and one distinct fine keep fit inside a pass chunk.
/// Zero is not a keep. A cut at the chunk end uses the ordinary live snapshot.
pub fn interiorCuts(start: usize, end: usize, replay: usize) [2]usize {
    const grid = start - start % chunk_rows + chunk_rows;
    const fine = replay / keep_grain * keep_grain;
    return .{
        if (grid < end and grid <= replay) grid else 0,
        if (start < fine and fine < end and fine != grid) fine else 0,
    };
}

/// The version of lanes.zig's frames (the handshake compares it): 2 since fill_chunk carries rank 0's read-ahead plan;
/// 3 pass draft keys; 5 a pass may pause; 6 fill_begin's pictures; 7 fill_resume; 8 head mode; 9 candidate width;
/// 10 snap_save answers.
pub const frame_protocol = 10;

const sampled_head = @import("sampled_head.zig");

/// The ranks negotiate argmax and sampled heads independently. With both off, verify keeps its legacy frame.
/// Enabling either adds a mode byte. Only `.candidates` adds a width byte and only `.check` requires a follower ACK.
pub const HeadArgmax = enum { off, on, check };

pub fn headArgmaxFrom(v: ?[]const u8) error{BadSetting}!HeadArgmax {
    const s = v orelse return .off;
    if (s.len == 0 or std.mem.eql(u8, s, "0")) return .off;
    if (std.mem.eql(u8, s, "1")) return .on;
    if (std.mem.eql(u8, s, "check")) return .check;
    return error.BadSetting;
}

/// Only an unconstrained, all-greedy round can use the compact head. Check still supplies full logits.
pub fn decodeHead(setting: HeadArgmax, greedy: bool, constrained: bool, full_logits: bool) round.HeadMode {
    if (!greedy or constrained) return .full;
    return switch (setting) {
        .off => .full,
        .on => if (full_logits) .full else .argmax,
        .check => .check,
    };
}

/// The prompt chunk buffers' rows: one of `prefill_chunk`, or two halves when chunks split (TF_DS_PREFILL_SPLIT).
pub fn chunkCapsFor(split_min: usize, prefill_chunk: usize) [2]usize {
    return if (split_min > 0) .{ prefill_chunk / 2, prefill_chunk / 2 } else .{ prefill_chunk, 0 };
}

/// The prompt chunk buffers' rows at default chunk_rows (2048).
pub fn chunkCaps(split_min: usize) [2]usize {
    return chunkCapsFor(split_min, exec_rows);
}

/// Active prefill width (TF_DS_PREFILL_CHUNK_ROWS): 2048 (default) or 4096 (two 2048-row split halves).
pub fn prefillChunkFrom(v: ?[]const u8) error{BadSetting}!usize {
    const s = v orelse return chunk_rows;
    if (s.len == 0) return chunk_rows;
    const n = std.fmt.parseInt(usize, s, 10) catch return error.BadSetting;
    if (n != 2048 and n != 4096) return error.BadSetting;
    return n;
}

/// The most positions one stream reaches in a pool of `pool` (Options.context; 0: the pool), at most the pool.
pub fn contextCap(pool: usize, context: usize) error{BadPool}!usize {
    if (pool == 0) return error.BadPool;
    if (context == 0) return pool;
    if (context > pool) return error.BadPool;
    return context;
}

test "the context defaults to the pool and never exceeds it" {
    try std.testing.expectEqual(@as(usize, 8192), try contextCap(8192, 0));
    try std.testing.expectEqual(@as(usize, 1048527), try contextCap(2097152, 1048527));
    try std.testing.expectEqual(@as(usize, 8192), try contextCap(8192, 8192));
    try std.testing.expectError(error.BadPool, contextCap(8192, 8193));
    try std.testing.expectError(error.BadPool, contextCap(0, 0));
}
/// The pool's streams (--parallel 4).
pub const max_streams = draft.max_streams;
/// The pool's streams when unset (--parallel 4).
pub const max_streams_default = draft.default_streams;
/// The RDMA ring's slot (the served 4.25 MiB: a 16-row round's logits half fits).
pub const ring_bytes = 4456448;
/// A request's image tokens at most when unset (four pictures of a whole span).
pub const image_rows_default = 4096;
/// The least cap: one picture of a whole span (picture.zig).
pub const image_rows_min = 1024;
/// The largest cap (vision.md's --vision-image-tokens ceiling): 640 MiB of device memory per rank.
pub const image_rows_max = 65536;

/// A request's image tokens at most, from TF_DS_IMAGE_TOKENS / --image-tokens (unset: image_rows_default); HIP only.
pub fn imageRowsFrom(v: ?[]const u8, hip: bool) error{ BadImageTokens, ImageTokensNeedHip }!usize {
    const t = v orelse return image_rows_default;
    if (!hip) return error.ImageTokensNeedHip;
    const n = std.fmt.parseInt(usize, t, 10) catch return error.BadImageTokens;
    if (n < image_rows_min or n > image_rows_max) return error.BadImageTokens;
    return n;
}

/// The rows between states kept inside replies: the window, so a pass that resumes one begins with 128 rows at least.
pub const reply_rows = 128;

comptime {
    std.debug.assert(chunk_rows % reply_rows == 0 and reply_rows % 4 == 0); // (4: the compressor's groups)
}

/// What TF_DS_REPLY_STATES takes, for a start that refuses its value (either rank).
pub const reply_states_help = "TF_DS_REPLY_STATES: 0 or empty (prompt states only) or 1 (states inside replies too), the same on both ranks";

/// Options.reply_states from TF_DS_REPLY_STATES: unset, empty or "0" off, "1" on.
pub fn replyStatesFrom(v: ?[]const u8) error{BadReplyStates}!bool {
    const t = v orelse return false;
    if (t.len == 0 or std.mem.eql(u8, t, "0")) return false;
    if (std.mem.eql(u8, t, "1")) return true;
    return error.BadReplyStates;
}

test "TF_DS_REPLY_STATES: unset, empty and 0 are off, 1 is on, anything else is refused" {
    for ([_]?[]const u8{ null, "", "0" }) |v| try std.testing.expect(!try replyStatesFrom(v));
    try std.testing.expect(try replyStatesFrom("1"));
    for ([_][]const u8{ "2", "on", " 1", "01" }) |v| try std.testing.expectError(error.BadReplyStates, replyStatesFrom(v));
}

test "TF_DS_IMAGE_TOKENS: 4096 unless set, 1024 .. 65536, and only on HIP" {
    try std.testing.expectEqual(@as(usize, 4096), try imageRowsFrom(null, true));
    try std.testing.expectEqual(@as(usize, 4096), try imageRowsFrom(null, false));
    try std.testing.expectEqual(@as(usize, 32768), try imageRowsFrom("32768", true));
    try std.testing.expectEqual(@as(usize, 1024), try imageRowsFrom("1024", true));
    try std.testing.expectEqual(@as(usize, 65536), try imageRowsFrom("65536", true));
    for ([_][]const u8{ "1023", "65537", "0", "32k", "", "-4096" }) |v| try std.testing.expectError(error.BadImageTokens, imageRowsFrom(v, true));
    try std.testing.expectError(error.ImageTokensNeedHip, imageRowsFrom("32768", false));
}

pub const Options = struct {
    model_dir: []const u8, // config.json
    cache_dir: []const u8, // the lane's per-rank weight file (TF_DS_RANK_CACHE)
    kit_dir: []const u8, // a gate dir's layout: aot/, cubins/, rope-{plain,compressed}-{cos,sin}.f32, engram.json
    aot_dir: ?[]const u8 = null, // the recorded Triton set (aot.json and its cubins; null: kit_dir/aot)
    rank: u32,
    world: u32,
    master: [4]u8,
    port: u16,
    engram_dir: ?[]const u8 = null, // the Engram tables (none: a checkpoint without Engram layers)
    token_map: ?[]const u8 = null, // the compressed token map (the lane's JSON cache)
    pool: usize = 1 << 18, // positions of the streams' shared plane (their extents together)
    // one stream's most positions (--context; 0: the pool): the RoPE rows, chunk keys and context buckets
    context: usize = 0,
    drafts: bool = true, // load the DSpark drafter
    rdma_devices: ?[]const u8 = null, // the decode gathers over RDMA on these devices (comma separated), else NCCL: TP2's
    // ring (rdma.zig), or at world 4 the 2D split's decode-size exchanges over its rings (ring2d.zig)
    rdma_kernels: ?[]const u8 = null, // world 4: the rings' kernels' image (rdma_gather.cu's fatbin; null: the embedded one)
    graphs: bool = false, // the rounds' stretches as CUDA graphs (round.Graphs)
    side: bool = false, // the mixes' side work on a stream of its own (round.Round.useSide)
    prefetch: bool = false, // the paced L2 prefetch (round.Round.usePrefetch)
    attn_side: bool = false, // a compressed layer's kv source work beside q's linears (round.Round.useAttnSide)
    engram_aio: bool = false, // a round's Engram reads by Linux AIO on O_DIRECT (else the reader pool)
    phase_timer: bool = false, // usePhaseTimer may be called (lanes' --profile 2): a timed chunk runs its halves apart,
    // so the pair handshake compares it
    arena_bytes: usize = 0, // the device arena's first block (0: it grows from 256 MiB blocks as the buffers ask)
    round_rows: usize = round.default_rows, // a round's rows at most (TF_DS_ROUND_ROWS; the four-node lane's 48)
    streams: usize = draft.default_streams, // the pool's streams (--parallel; the four-node lane's 16)
    round_ms: ?[]const f64 = null, // the lane core's round costs by rows (TF_DS_ROUND_MS; null: the served ROUND_MS)
    draft_ms: f64 = draft.draft_ms, // a drafter pass's cost, measured with round_ms on the same backend (TF_DS_DRAFT_MS)
    vision_bias: ?[]const u8 = null, // gate_bias_vl.safetensors (null: the kit's vision/): the image-span routing bias
    modalities: Modalities = default_modalities, // .text: the image routing bias is never loaded (native.zig: the tower)
    image_rows: usize = image_rows_default, // HIP: a request's image rows at most, img_buf's size (TF_DS_IMAGE_TOKENS)
    open_coll: ?coll.Open = null, // the collectives' transport (HIP: w-link's TCP; null on CUDA: NCCL over the links)
    hip_kit: ?[]const u8 = null, // HIP: the AMD kit (manifest.json); null: kit_dir/hip
    disk: bool = false, // sf-disk on (disk.zig): the handshake's plan says " disk=1", so both ranks must agree
    reply_states: bool = false, // prompt states kept inside replies too (TF_DS_REPLY_STATES; the plan's " reply_states=1")
};

/// TF_DS_ROUND_TWICE (a test, every rank alike; the replies must be the bytes of a run without it): 1 = every round's
/// forward runs twice; 2 = every round runs whole (forward and absorb) with every shared expert left out, its results
/// dropped, then again as it should: what Tier S's fallback does after a failed offload, on every round.
var round_twice: u8 = 0;

pub const Model = struct {
    /// What host readback Model.verify prepares right after round.forward (overlapped with drafter absorbMany).
    pub const VerifyRead = enum { none, argmax, logits, candidates };

    gpa: std.mem.Allocator,
    host: std.heap.ArenaAllocator, // allocations that live as long as the model
    io: std.Io,
    ctx: *const gpu.Context,
    stream: gpu.Stream,
    cfg: Config,
    rank: u32,
    world: u32,
    streams: usize, // the pool's streams (Options.streams)
    round_ms: []const f64, // the lane core's round costs by rows (Options.round_ms, else draft.round_ms)
    draft_ms: f64, // a drafter pass's cost (Options.draft_ms): with round_ms, the profile lanes and chooseK use
    pool_cap: usize,
    context_cap: usize, // the most positions one stream reaches (Options.context; at most pool_cap)
    cache_dir: std.Io.Dir,
    cache_file: std.Io.File,
    ix: rank_cache.Index,
    w: weights.Weights,
    base_view: ?weights.Weights = null,
    base_model: ?[]const u8 = null,
    ou_accel: bool = false,
    slot_edits: [max_streams]bool = @splat(false),
    fan: fan_mod.Fan,
    nccl: Nccl, // CUDA: the communicator behind `coll`
    coll: coll.Coll, // the TP collectives the engine calls
    coll_timer: coll.Timer, // TF_DS_COLL_TIME on rank 0: coll.timer points here (off: coll.timer null, this unused)
    staging: gpu.Staging, // host bytes to the device (prompt.upload)
    kit: HipKit, // HIP: the AMD kit every kernel comes from
    aux_which: tri_aux.Which = tri_aux.Which.triton, // HIP: TF_DS_AUX, which Triton launches take w-tri's HIP kernels
    aux: tri_aux.Aux = .{}, // their kernels (Engine.t.aux)
    prompt_aux: tri_aux.Aux = .{},
    r3_aux: ?@import("r3_aux.zig").Plugin = null,
    dk: ?dense.Kernels = null, // HIP: dense.hip's kernels, when the kit has them (Engine.dk)
    r9: ?r9700.R9700 = null, // HIP rank 0 with TF_DS_R9700=shared (Engine.r9)
    r9_want: bool = false, // rank 0 with TF_DS_R9700=shared: an offloaded round needs r9
    edit_id: []const u8 = "", // TF_DS_EDIT's file (edit.zig): its SHA-256's first 16 hex characters, "" when none
    rdma_mod: ?gpu.Module = null, // the RDMA kernels (TP2's ring or world 4's rings)
    ring: ?*prompt.Ring = null,
    set: gpu.aot.Set,
    pf: exl3_prefill.Kernels,
    lg: exl3_linear.Kernels,
    exk: exl3_experts.Kernels,
    gu_b2: ?@import("gu_b2.zig").Plugin = null,
    decode_sweep: ?@import("decode_sweep.zig").Plugin = null,
    decode_attn: ?@import("strix_decode_attn.zig").Plugin = null,
    dense_verify: ?@import("dense_verify.zig").Plugin = null,
    ops: ops_mod.Ops,
    ex: exact.Exact,
    rope_buf: gpu.DeviceBuffer,
    arena: prompt.Arena,
    eng: prompt.Engine,
    loop: ?*loop_mod.State = null,
    fill_loop: bool = false,
    ch: prompt.Chunk,
    prompt_batch: bool = false,
    pair_gather: u64 = 0, // [rank, batch_max_rows, D] fp32, one segment at a time
    // TF_DS_PREFILL_SPLIT: a chunk's second half (fillSplit; ch then holds the first), and the fewest rows of a first
    // half worth splitting for (0: off)
    ch2: ?prompt.Chunk = null,
    split_min: usize = 0,
    // TF_DS_ENGRAM_ROWS=0: fillSplit's Engram phase 0 moves the fp32 projections of the peer's columns, as before the
    // rows exchange (prompt.engramPeerLoad; the same bits either way)
    engram_rows: bool = true,
    engram_pipe: bool = false, // TF_DS_ENGRAM_PIPE (WS5): overlap Engram phase-0/phase-1 gathers with full attn/MoE steps
    engram_prefetch: bool = false, // TF_DS_ENGRAM_PREFETCH (WS4): continuous 3-slot background Engram prefetch ring
    index_rows: index_rows.Mode = .off,
    index_min_keys: usize = index_rows.default_min_keys,
    split_zip: bool = true, // TF_DS_PREFILL_SPLIT_ZIP=0: the halves one after the other (fillWhole), to compare with
    prefill_chunk: usize = chunk_rows, // TF_DS_PREFILL_CHUNK_ROWS: 2048 (default) or 4096
    head_argmax: HeadArgmax = .off, // TF_DS_HEAD_ARGMAX: greedy decode rounds' head exchange (HIP TP2; round.HeadMode)
    moe_atomic: bool = false, // TF_DS_PREFILL_MOE_ATOMIC (opt-in, default off): fused fp32 atomicAdd in down_atomic; NOT bit-exact with the combine path and NOT run-to-run deterministic (the workgroups' add order varies)
    round_engram: index_rows.Mode = .off, // TF_DS_ROUND_ENGRAM_ROWS: decode rounds exchange the Engram rows (HIP TP2)
    // TF_DS_WINDOW_LOGITS=DIR (every rank alike): the replay window's teacher-forced logits of each prompt, written by
    // rank 0 (dumpWindow); the head's columns and their gather for 16 rows, and the prompts dumped so far
    window_dir: ?[]const u8 = null,
    window_l: ?gpu.DeviceBuffer = null,
    window_g: ?gpu.DeviceBuffer = null,
    window_k: usize = 0,
    caches: prompt.Caches,
    blas: blas.Blas,
    rings: []u64, // each layer's window rings, max_streams slots
    ring_view: []u64, // a filling stream's slot of them
    rd: round.Round,
    graphs: ?round.Graphs = null,
    pgraphs: ?draft.PassGraphs = null, // the drafter pass as CUDA graphs (with graphs)
    dpool: ?draft.Pool = null,
    dr: ?draft.Drafter = null,
    tables: ?engram_io.Tables = null,
    epool: ?*engram_io.Pool = null,
    ecache: ?*engram_cache.RowCache = null, // TF_DS_ENGRAM_ROW_CACHE_MIB: the prompt chunks' Engram rows kept dense
    aio: ?*engram_aio.Aio = null,
    paio: ?*engram_aio.Aio = null,
    eprefetch: ?*engram_prefetch.Ring = null, // the prompt chunks' Engram reads, on a ring of their own
    eh: ?prompt.EngramHost = null,
    host_pos: []i64,
    ids64: []i64,
    vocab: usize,
    logits: []f32, // round.max_rows rows of logits on the host (backed by pinned logits_buf)
    logits_buf: ?gpu.HostBuffer = null, // pinned host logits buffer for async D2H overlapped with absorbMany
    cand_buf: ?gpu.HostBuffer = null, // TF_DS_HEAD_ARGMAX sampled rows: the gathered candidates [world, R], pinned
    cand_fell_back: bool = false, // a rank 0 half held a NaN among the first `want` values: the round ran the full path
    amax: u64, // u32 [round.max_rows]: device address of mapped amax_buf (roundArgmax)
    amax_buf: ?gpu.HostBuffer = null, // mapped (HIP: coherent) host buffer written directly by argmaxRows
    // TF_DS_HEAD_ARGMAX=check: argmaxRows on the full logits, compared with the halves' merge each round
    amax_ref: u64 = 0,
    amax_ref_buf: ?gpu.HostBuffer = null,
    ev_head: ?gpu.Event = null, // recorded after round.forward + readback, before absorbMany
    read_ready: VerifyRead = .none, // set by verify when ev_head completed argmax or logits readback
    sampled_enabled: bool = false,
    sampled_observe: bool = false,
    head_counts: [4]HeadCounts = @splat(.{}),
    // the stream a fill is running: its slot and its view of the caches (its extent from base)
    fill_slot: usize = 0,
    zip_trace: @import("zip_trace.zig").Trace,
    front_spans: bool = false,
    e2_gather: bool = false,
    e2_logged: bool = false,
    tail: @import("tail_state.zig").State,
    tail_dump: ?[]const u8,
    tail_next: ?usize,
    // the prompt a fill's chunks come from (the caller's, set for the fill) and the thread reading the next chunk's
    // Engram rows during this one (fillChunk), joined before the prompt can change (joinAhead)
    fill_seq: []const i32 = &.{},
    fill_replay: usize = 0, // the pass's replay cut, as its chunks carry it (the read-ahead plans the next chunk's rows with it)
    ahead: ?std.Thread = null,
    // the chunk before this one planned this chunk's Engram rows read-ahead (set where it plans it, whether or not its
    // thread started; cleared by joinAhead and by the chunk taking it): the same on every rank, so fillSplit decides
    // the order of its collectives on it, never on the thread's progress
    ahead_planned: bool = false,
    pre_engram: ?struct {
        seq_ptr: [*]const i32,
        start: usize,
        n: usize,
        s: usize,
        li: usize,
        tq: [2]u64,
    } = null,
    view: prompt.Caches = undefined,
    // the filling prompt's image spans and their rows (setImages; cleared by fillBegin)
    spans: std.ArrayList(prompt.Span) = .empty,
    img_buf: ?gpu.DeviceBuffer = null,
    snap_spare: ?gpu.DeviceBuffer = null, // a dropped kept state's buffer for the next one (snapTake; reply states only)
    snap_reuse: bool = false, // Options.reply_states
    image_rows: usize = image_rows_default, // Options.image_rows (imageRowsCap)
    // profiling (lanes' --profile): the last round's forward and absorb, synchronized apart (ns)
    prof: bool = false,
    timer: ?*round.PhaseTimer = null, // a profile's GPU time by phase (eager rounds)
    ptimer: ?*round.PhaseTimer = null, // the same for prompt chunks (fills), a chunk a 'round'
    phase_timer: bool = false, // Options.phase_timer: the handshake said this rank may time its phases
    rank_phase_trace: ?rank_phase.Trace = null,
    t_enqueue: u64 = 0, // the host's time to issue the forward (the GPU idle before it)
    // Model.useClock: the rounds' GPU clock gaps summed (ns; gap i = clock i + 1 - clock i: the forward's start to
    // the first stretch, then each stretch, then the wait before the next), and the rounds counted
    clk_ph: [256]u64 = @splat(0), // by the phase of the clock that ends it
    clk_cnt: [256]u64 = @splat(0),
    clk_rounds: u64 = 0,
    t_forward: u64 = 0,
    t_absorb: u64 = 0,
    // the drafter passes' wall time on this rank (Model.pass: its uploads, launches, wait and read), by the pass's
    // streams (index streams - 1): how many, their ns summed and the longest. Logged by reportPasses
    pass_n: [max_streams]u64 = @splat(0),
    pass_ns: [max_streams]u64 = @splat(0),
    pass_max: [max_streams]u64 = @splat(0),
    pass_count: u64 = 0,
    pass_logged: u64 = 0, // pass_count at the last report
    pass_every: u64 = 0, // TF_DS_R9700_REPORT on a rank without the offload: passes between two reports (0: none)
    r9_reports: u64 = 0, // the offload's reports this rank added its pass lines to
    // sf-disk's identity (disk.zig): the handshake's plan text and the inputs beyond the bundle
    plan_text: []const u8 = "",
    kit_dir: []const u8 = "",
    engram_dir: ?[]const u8 = null,
    token_map: ?[]const u8 = null,
    // world 4: the 2D split's exchanges (prompt2d.zig, TP4's), with the RDMA rings when asked
    two: ?TwoNode = null,
    rdma_rings: ?Rings2d = null,

    /// Loads rank o.rank's weights from the lane's rank cache, links the ranks (rank 0 listens on o.port), opens NCCL
    /// and sets up every buffer. Needs `ctx` current on this thread.
    pub fn open(gpa: std.mem.Allocator, io: std.Io, ctx: *const gpu.Context, options: Options) !*Model {
        var o = options;
        if (o.world != 2 and o.world != 4) return error.BadWorld; // TP2, or the four-node 2D split (prompt2d.zig)
        if (o.world == 4 and !gpu.features.world4) return error.BadWorld; // the 2D split is CUDA's
        if (o.rdma_devices != null and !gpu.features.verbs_rdma) return error.NoVerbsRdma;
        if (o.prefetch and gpu.backend != .hip and !gpu.features.l2_prefetch) return error.NoL2Prefetch;
        if (o.modalities == .text_image and !gpu.features.vision) return error.VisionUnsupported;
        if (o.image_rows < image_rows_min or o.image_rows > image_rows_max) return error.BadImageTokens;
        const t_all = std.Io.Timestamp.now(io, .awake);
        const m = try gpa.create(Model);
        errdefer gpa.destroy(m);
        m.* = undefined;
        m.gpa = gpa;
        m.loop = null;
        m.fill_loop = false;
        m.aux_which = tri_aux.Which.triton;
        m.aux = .{};
        m.dk = null;
        m.r9 = null;
        m.r9_want = false;
        cotenant.directory = null;
        round_twice = if (std.c.getenv("TF_DS_ROUND_TWICE")) |v| std.fmt.parseInt(u8, std.mem.span(v), 10) catch return error.BadSetting else 0;
        if (round_twice > 2) return error.BadSetting;
        if (round_twice != 0) std.log.info("dsv41: TF_DS_ROUND_TWICE={d}: every decode round runs twice (a replay test)", .{round_twice});
        const phase_setting = if (std.c.getenv("TF_DS_RANK_PHASE")) |v| try rank_phase.Trace.parse(
            std.mem.span(v),
            if (std.c.getenv("TF_DS_RANK_PHASE_RUN")) |label| std.mem.span(label) else null,
            o.round_rows,
        ) else null;
        if (phase_setting != null and (gpu.backend != .hip or o.world != 2 or o.open_coll == null or o.phase_timer or round_twice != 0))
            return error.BadRankPhaseSetting;
        m.rank_phase_trace = phase_setting;
        m.edit_id = ""; // (m.* is undefined: field defaults do not apply)
        m.ahead = null; // read by the first prompt chunk (joined if set), with ahead_planned and fill_seq (#86)
        m.ahead_planned = false;
        m.fill_seq = &.{};
        m.base_view = null;
        m.slot_edits = @splat(false);
        m.base_model = if (std.c.getenv("TF_DS_BASE_MODEL")) |v| std.mem.span(v) else null;
        if (m.base_model) |id| {
            if (id.len == 0 or gpu.backend != .hip or o.world != 2 or std.mem.indexOfAny(u8, id, " \t\r\n") != null) return error.BadBaseModel;
        }
        m.ou_accel = m.base_model != null and (if (std.c.getenv("TF_DS_OU_ACCEL")) |v| std.mem.eql(u8, std.mem.span(v), "1") else false);
        // In two-view mode, OU can draft with either local or offloaded experts.
        const allow_helper = m.base_model == null or m.ou_accel;
        if (m.base_model != null) o.drafts = o.drafts and m.ou_accel;
        r9700.shared = allow_helper and (if (std.c.getenv("TF_DS_R9700")) |v| (if (std.mem.eql(u8, std.mem.span(v), "shared")) true else if (std.mem.span(v).len == 0) false else return error.BadSetting) else false);
        m.prompt_batch = gpu.backend == .hip and o.world == 2 and o.streams >= 2 and prompt.envBatch();
        if (std.c.getenv("TF_DS_REPLAY_FLOOR")) |v| prompt.replay_floor = std.mem.eql(u8, std.mem.span(v), "1"); // every rank alike
        weights.fuse_shared = if (std.c.getenv("TF_DS_SHARED_FUSE")) |v| std.mem.eql(u8, std.mem.span(v), "1") else false; // every rank alike
        weights.embed_link = if (std.c.getenv("TF_DS_EMBED_LINK")) |v| std.mem.eql(u8, std.mem.span(v), "1") else false; // every rank alike
        if (weights.embed_link and (o.world != 2 or gpu.backend != .hip)) return error.BadSetting;
        // TF_DS_DRAFT_EXPERTS=r9700 (every rank alike): the drafter blocks' expert tables are not loaded and rank 0 sends
        // each block's MoE rows to the R9700 helper (draft.zig moeRemote). Unset or empty: off, the drafter as before
        weights.draft_experts_r9700 = false;
        if (std.c.getenv("TF_DS_DRAFT_EXPERTS")) |v| if (allow_helper and std.mem.span(v).len > 0) {
            if (!std.mem.eql(u8, std.mem.span(v), "r9700")) {
                std.log.err("dsv41: TF_DS_DRAFT_EXPERTS={s}: the one value is r9700 (unset or empty: off)", .{std.mem.span(v)});
                return error.BadSetting;
            }
            if (!o.drafts or !r9700.shared or gpu.backend != .hip or o.world != 2) {
                std.log.err("dsv41: TF_DS_DRAFT_EXPERTS=r9700 needs drafts on, TF_DS_R9700=shared, the HIP backend and two ranks (here: drafts {}, TF_DS_R9700=shared {}, backend {s}, {d} ranks)", .{ o.drafts, r9700.shared, @tagName(gpu.backend), o.world });
                return error.BadSetting;
            }
            weights.draft_experts_r9700 = true;
        };
        keep_grain = chunk_rows;
        if (std.c.getenv("TF_DS_KEEP_GRAIN")) |v| if (std.mem.span(v).len > 0) {
            const g = std.fmt.parseInt(usize, std.mem.span(v), 10) catch return error.BadSetting;
            if (g < 16 or g % 16 != 0 or chunk_rows % g != 0) return error.BadSetting;
            keep_grain = g;
            if (g != chunk_rows) std.log.info("dsv41: TF_DS_KEEP_GRAIN={d}: keep at a multiple of {d} rows", .{ g, g });
        }; // every rank alike
        inline_keep = gpu.backend == .hip and o.world == 2 and keep_grain == 256 and
            (if (std.c.getenv("TF_DS_INLINE_KEEP")) |v| std.mem.eql(u8, std.mem.span(v), "1") else false);
        // TF_DS_HEAD_ARGMAX (every rank alike; before identity puts it in the plan text): HIP TP2 only
        m.head_argmax = try headArgmaxFrom(if (std.c.getenv("TF_DS_HEAD_ARGMAX")) |v| std.mem.span(v) else null);
        const sample_setting = if (std.c.getenv("TF_DS_SAMPLED_HEAD")) |v| std.mem.span(v) else "";
        m.sampled_enabled = std.mem.eql(u8, sample_setting, "1");
        m.sampled_observe = m.sampled_enabled or std.mem.eql(u8, sample_setting, "0");
        if (m.sampled_enabled and (gpu.backend != .hip or o.world != 2)) return error.BadSetting;
        m.head_counts = @splat(.{});
        if (m.head_argmax != .off and (gpu.backend != .hip or o.world != 2)) {
            std.log.err("dsv41: TF_DS_HEAD_ARGMAX needs a TP2 HIP build", .{});
            return error.BadSetting;
        }
        if (weights.fuse_shared) std.log.info("dsv41: TF_DS_SHARED_FUSE: an edited block's shared expert runs in the experts' table in decode rounds", .{});
        if (std.c.getenv("TF_DS_R9700_PROBE")) |v| if (std.mem.span(v).len > 0) {
            round.skip_file = v;
            std.log.info("dsv41: TF_DS_R9700_PROBE: a round leaves the shared expert out while {s} exists (a measurement)", .{std.mem.span(v)});
        };
        m.spans = .empty;
        m.img_buf = null;
        m.logits_buf = null;
        m.amax_buf = null;
        m.amax_ref = 0;
        m.amax_ref_buf = null;
        m.ev_head = null;
        m.read_ready = .none;
        m.snap_spare = null;
        m.host = std.heap.ArenaAllocator.init(gpa);
        errdefer m.host.deinit();
        const a = m.host.allocator();
        m.io = io;
        m.ctx = ctx;
        m.rank = o.rank;
        m.world = o.world;
        m.plan_text = "";
        m.kit_dir = try a.dupe(u8, o.kit_dir);
        if (m.rank_phase_trace) |*t| t.run = try a.dupe(u8, t.run);
        m.engram_dir = if (o.engram_dir) |e| try a.dupe(u8, e) else null;
        m.token_map = if (o.token_map) |t| try a.dupe(u8, t) else null;
        if (o.streams == 0 or o.streams > max_streams) return error.BadStreams;
        m.streams = o.streams;
        const profile: draft.scheduler_costs.Profile = .{ .round_ms = o.round_ms orelse &draft.round_ms, .draft_ms = o.draft_ms };
        try profile.validate();
        m.round_ms = try a.dupe(f64, profile.round_ms);
        m.draft_ms = profile.draft_ms;
        m.pool_cap = o.pool;
        m.context_cap = try contextCap(o.pool, o.context);
        m.fill_slot = 0;
        m.prof = false;
        m.timer = null;
        m.ptimer = null;
        m.t_enqueue = 0;
        m.t_forward = 0;
        m.t_absorb = 0;
        m.pass_n = @splat(0);
        m.pass_ns = @splat(0);
        m.pass_max = @splat(0);
        m.pass_count = 0;
        m.pass_logged = 0;
        m.r9_reports = 0;
        // TF_DS_R9700_REPORT=N (each rank its own; unset: off here): a rank logs its drafter passes' times every N
        // passes; rank 0 with the offload logs them with each of the offload's reports instead (r9700.zig: every N replies)
        m.pass_every = (try r9700.reportSetting()) orelse 0;
        m.clk_ph = @splat(0);
        m.clk_cnt = @splat(0);
        m.clk_rounds = 0;
        m.dpool = null;
        m.dr = null;
        m.tables = null;
        m.epool = null;
        m.aio = null;
        m.paio = null;
        m.ecache = null; // (m starts undefined: without a row cache the prompt reads would follow a stale pointer)
        m.eprefetch = null;
        m.eh = null;
        m.ahead = null;
        m.ahead_planned = false;
        m.fill_seq = &.{};
        m.rdma_mod = null;
        m.ring = null;
        m.graphs = null;
        m.pgraphs = null;
        m.two = null;
        m.rdma_rings = null;
        m.ch2 = null;
        // every rank alike (the plan text carries it)
        m.split_min = if (std.c.getenv("TF_DS_PREFILL_SPLIT")) |v| std.fmt.parseInt(usize, std.mem.span(v), 10) catch return error.BadSetting else 0;
        m.split_zip = if (std.c.getenv("TF_DS_PREFILL_SPLIT_ZIP")) |v| !std.mem.eql(u8, std.mem.span(v), "0") else true;
        m.prefill_chunk = try prefillChunkFrom(if (std.c.getenv("TF_DS_PREFILL_CHUNK_ROWS")) |v| std.mem.span(v) else null);
        m.index_rows = try index_rows.Mode.parse(if (std.c.getenv("TF_DS_PREFILL_INDEX_ROWS")) |v| std.mem.span(v) else null);
        if (m.index_rows != .off and (gpu.backend != .hip or o.world != 2)) return error.BadSetting;
        m.index_min_keys = try index_rows.parseMinKeys(if (std.c.getenv("TF_DS_PREFILL_INDEX_MIN_KEYS")) |v| std.mem.span(v) else null);
        m.moe_atomic = if (std.c.getenv("TF_DS_PREFILL_MOE_ATOMIC")) |v| !std.mem.eql(u8, std.mem.span(v), "0") else false;
        if (m.moe_atomic and (gpu.backend != .hip or o.world != 2)) {
            std.log.err("dsv41: TF_DS_PREFILL_MOE_ATOMIC=1 is supported on TP2 HIP builds only", .{});
            return error.BadSetting;
        }
        m.engram_rows = if (std.c.getenv("TF_DS_ENGRAM_ROWS")) |v| !std.mem.eql(u8, std.mem.span(v), "0") else true;
        m.engram_pipe = if (std.c.getenv("TF_DS_ENGRAM_PIPE")) |v| !std.mem.eql(u8, std.mem.span(v), "0") else (gpu.backend == .hip and o.world == 2);
        if (m.engram_pipe and (gpu.backend != .hip or o.world != 2)) m.engram_pipe = false;
        m.engram_prefetch = if (std.c.getenv("TF_DS_ENGRAM_PREFETCH")) |v| !std.mem.eql(u8, std.mem.span(v), "0") else (gpu.backend == .hip);
        m.round_engram = try index_rows.Mode.parse(if (std.c.getenv("TF_DS_ROUND_ENGRAM_ROWS")) |v| std.mem.span(v) else null);
        if (m.round_engram != .off and (gpu.backend != .hip or o.world != 2 or m.split_min == 0 or !m.split_zip or !m.engram_rows)) {
            std.log.err("dsv41: TF_DS_ROUND_ENGRAM_ROWS needs a TP2 HIP build with the prompt pass's rows exchange (TF_DS_PREFILL_SPLIT > 0, TF_DS_PREFILL_SPLIT_ZIP and TF_DS_ENGRAM_ROWS not 0), whose peer projections it uses", .{});
            return error.BadSetting;
        }
        // TF_DS_HC_INLINE, before identity builds the plan text that carries it: the value the rounds run with
        _ = try resolveHcInline();
        m.phase_timer = o.phase_timer;
        const wide = if (std.c.getenv("TF_DS_PREFILL_WIDE")) |v| std.mem.eql(u8, std.mem.span(v), "1") else false;
        if (wide and inline_keep and m.split_min > 0 and m.split_zip and !o.phase_timer) m.prefill_chunk = 2 * chunk_rows;
        exec_rows = m.prefill_chunk;
        m.image_rows = o.image_rows;
        m.snap_reuse = o.reply_states;
        m.window_dir = if (std.c.getenv("TF_DS_WINDOW_LOGITS")) |v| std.mem.span(v) else null;
        m.window_l = null;
        m.window_g = null;
        m.window_k = 0;
        const d = ctx.d;
        m.cfg = try Config.read(a, io, o.model_dir);
        const c = &m.cfg;
        if (phase_setting) |t| if (t.layer >= c.layers) return error.BadRankPhaseSetting;
        m.stream = try gpu.Stream.init(d, true);
        errdefer m.stream.deinit();
        m.zip_trace = .{};
        m.tail = .{};
        m.tail.enabled = allow_helper and (if (std.c.getenv("TF_DS_TAIL_LIVE")) |v| std.mem.eql(u8, std.mem.span(v), "1") else false);
        m.front_spans = o.rank == 0 and m.tail.enabled and if (std.c.getenv("TF_DS_FRONT_SPANS")) |v| std.mem.eql(u8, std.mem.span(v), "1") else false;
        m.e2_gather = o.rank == 0 and m.tail.enabled and if (std.c.getenv("TF_DS_E2_GATHER")) |v| std.mem.eql(u8, std.mem.span(v), "1") else false;
        m.e2_logged = false;
        if (m.tail.enabled and (gpu.backend != .hip or o.world != 2 or exec_rows != 4096 or keep_grain != 256 or o.open_coll == null or
            std.c.getenv("TF_DS_TAIL_CAPTURE") != null or std.c.getenv("TF_DS_ZIP_TAIL_TRACE") != null)) return error.BadSetting;
        // TF_DS_TAIL_FROM=F (every rank alike, 15..18): the helper runs F..19; the handshake refuses a mismatch
        m.tail.from = try @import("tail_state.zig").parseFrom(if (std.c.getenv("TF_DS_TAIL_FROM")) |v| std.mem.span(v) else null);
        m.tail.client.first = m.tail.from;
        if (m.tail.enabled and o.rank == 0) m.tail.result_dump = if (std.c.getenv("TF_DS_TAIL_RESULT_DUMP")) |v| std.mem.span(v) else null;
        if (m.tail.enabled and m.tail.from != @import("tail_state.zig").default_from)
            std.log.info("dsv41: P14 tail runs layers {d}..19 on the helper (TF_DS_TAIL_FROM)", .{m.tail.from});
        const tail_socket = if (m.tail.enabled and o.rank == 0)
            std.c.getenv("TF_DS_TAIL_SOCKET") orelse return error.BadSetting
        else
            null;
        // The helper's P14 pack holds this many positions (its header `limit`); later batches go to TP2.
        if (tail_socket != null) {
            if (std.c.getenv("TF_DS_TAIL_LIMIT")) |v| {
                m.tail.limit = std.fmt.parseInt(usize, std.mem.span(v), 10) catch return error.BadSetting;
                std.log.info("dsv41: P14 tail takes positions below {d}; the rest of a longer prompt prefills on TP2", .{m.tail.limit});
            }
        }
        errdefer m.tail.client.close();
        m.tail_dump = if (gpu.backend == .hip and o.rank == 0 and exec_rows == 4096)
            (if (std.c.getenv("TF_DS_TAIL_CAPTURE")) |v| std.mem.span(v) else null)
        else
            null;
        m.tail_next = null;
        if (gpu.backend == .hip and exec_rows == 4096) {
            if (std.c.getenv("TF_DS_ZIP_TAIL_TRACE")) |v| if (std.mem.eql(u8, std.mem.span(v), "1")) {
                m.zip_trace = try @import("zip_trace.zig").Trace.init(a, d, m.context_cap);
            };
        }
        errdefer m.zip_trace.deinit();
        // 32 MiB: a split prompt half's Engram rows (n x the projection's K bf16, 6 MiB at 1,024 rows) go up in one
        // piece behind the queued GPU work; a 4 MiB ring cut them into 2 MiB pieces whose third waited for the first to be
        // copied, i.e. for the whole queued step, with the host blocked and the GPU then idle (rank 1 trace on 7aa9b40:
        // 1-8 ms before the second half's early Engram projection)
        m.staging = try gpu.Staging.init(d, 32 << 20);
        errdefer m.staging.deinit();
        // HIP: the AMD kit first (ADAPTER.md 7.4: every code object checked against its manifest, every kernel this
        // configuration reaches resolved), so a refused kit fails before the weights load, and its manifest's hash is
        // there for the peers' handshake
        const t_kit = std.Io.Timestamp.now(io, .awake);
        if (gpu.backend == .hip) {
            const caps = try ctx.caps();
            m.kit = try gpu.Kit.open(gpa, io, d, o.hip_kit orelse try std.fs.path.join(a, &.{ o.kit_dir, "hip" }), caps.archName(), .{ .drafts = o.drafts, .engram = c.engram_layers.slice().len > 0, .graphs = o.graphs, .vision = o.modalities == .text_image and o.rank == 0, .profile = phase_setting != null });
            m.aux_which = try tri_aux.Which.fromEnv();
        }
        errdefer if (gpu.backend == .hip) m.kit.deinit();
        logPhase(io, t_kit, "kit and code objects", 0);

        // the weights (and the DSpark blocks) from the lane's rank cache
        const t_cache = std.Io.Timestamp.now(io, .awake);
        m.cache_dir = try std.Io.Dir.cwd().openDir(io, o.cache_dir, .{ .iterate = true });
        errdefer m.cache_dir.close(io);
        const cache_name = try rank_cache.find(a, io, m.cache_dir, o.rank, o.world);
        m.ix = try rank_cache.open(gpa, io, m.cache_dir, cache_name);
        errdefer m.ix.deinit();
        m.cache_file = try m.cache_dir.openFile(io, cache_name, .{});
        errdefer m.cache_file.close(io);
        logPhase(io, t_cache, "rank cache find, open and validate", 0);
        const sp = try fan_mod.split(o.rank, o.world);
        // TF_DS_EDIT: an edit of blocks' wo_b and shared w2 outputs (edit.zig), loaded with the weights; not on 2D
        var edits: ?edit_mod.File = null;
        defer if (edits) |*x| x.close(io);
        if (std.c.getenv("TF_DS_EDIT")) |v| if (std.mem.span(v).len > 0) {
            if (sp.pair != null) return error.NotPortedYet;
            edits = try edit_mod.File.open(gpa, io, std.mem.span(v));
            try edits.?.check(c.layers, c.hidden);
            if (m.base_model != null) if (std.c.getenv("TF_DS_EDIT_SHA256")) |hash| {
                if (!std.mem.eql(u8, std.mem.span(hash), &edits.?.sha256)) return error.EditHashMismatch;
            };
            m.edit_id = try a.dupe(u8, edits.?.sha256[0..16]);
        };
        const t_w = std.Io.Timestamp.now(io, .awake);
        const loop_cfg = if (gpu.backend == .hip and allow_helper) loop_mod.EnvConfig.fromEnv() else loop_mod.EnvConfig{};
        weights.loop_shared_layers = try loop_mod.sharedLayerMask(gpa, io, c.layers, loop_cfg);
        defer weights.loop_shared_layers = 0;
        if (m.base_model != null and edits == null) return error.MissingEdit;
        m.w = try weights.loadVariants(gpa, d, .{ .cache = .{ .file = m.cache_file, .index = &m.ix, .io = io } }, c.*, sp, o.drafts, if (edits) |*x| x else null, m.base_model != null);
        errdefer m.w.deinit();
        logPhase(io, t_w, "weights load", m.w.bytes);
        var r9_edit: r9700.EditIdentity = .{};
        if (m.edit_id.len != 0) {
            r9_edit.id = try std.fmt.parseInt(u64, m.edit_id, 16);
            for (m.w.layers) |lay| for ([_]?weights.Edit{ lay.wo_b_edit, if (lay.shared) |sh| sh.edit else null }) |maybe| {
                if (maybe) |ed| r9_edit.require_bound = r9_edit.require_bound or ed.rank > 1;
            };
        }
        if (tail_socket) |socket| {
            try m.tail.client.claim(std.mem.span(socket), if (r9_edit.require_bound) r9_edit.id else null);
        }
        if (o.drafts and m.w.dspark == null) return error.NoDrafter;
        if (weights.draft_experts_r9700) {
            const ds = m.w.dspark.?;
            std.log.info("dsv41: TF_DS_DRAFT_EXPERTS=r9700: the expert tables of the drafter's {d} blocks ({d} routed experts and the shared one each) are not loaded on this rank ({d:.2} GiB of its rank cache left out); rank 0 sends each block's MoE rows to the R9700 helper, and no drafts are asked while the helper is not usable", .{ ds.blocks.len, c.draft_experts, @as(f64, @floatFromInt(m.w.left_out)) / (1 << 30) });
        }

        // Pin the exact code object through the handshake, even if its path is replaced during startup.
        var loop_buf: [144]u8 = undefined;
        const loop_path = if (loop_cfg.enabled()) std.mem.span(std.c.getenv("LOOP_MODULE")) else null;
        const loop = try loopIdentity(gpa, io, c.layers, loop_cfg, loop_path, &loop_buf);
        defer if (loop.image) |image| gpa.free(image);

        // the ranks' links (rank 0 listens: rank 1 retries its connect while rank 0 loads), then the collectives: a
        // transport handed in (HIP: w-link's host-staged TCP, after the peers' handshake on coll.Identity), else NCCL
        // over the links
        const t_coll = std.Io.Timestamp.now(io, .awake);
        const engram_startup = gpu.backend == .hip and o.world == 2 and m.split_min > 0 and m.split_zip and
            m.engram_rows and c.engram_layers.slice().len > 0;
        m.fan = try fan_mod.Fan.open(io, o.master, o.port, o.rank, o.world);
        errdefer m.fan.close();
        if (o.open_coll) |open_coll| {
            var plan: [plan_text_max]u8 = undefined;
            var id = try m.identity(o, loop.key, &plan);
            // Never seed the ordinary disk namespace with experimental tail state.
            var from_buf: [24]u8 = undefined;
            const from_flag = if (m.tail.enabled and m.tail.from != @import("tail_state.zig").default_from)
                try std.fmt.bufPrint(&from_buf, " r9_tail_from={d}", .{m.tail.from})
            else
                "";
            m.plan_text = if (m.tail.enabled) try std.fmt.allocPrint(a, "{s} r9_tail_v2=1{s}", .{ id.plan, from_flag }) else try a.dupe(u8, id.plan);
            // Refuse mixed binaries at the identity handshake; the startup frame does not change the disk plan.
            const ready_flag = " engram_startup=1";
            const keep_flag = " inline_keep=1"; // snap_save also carries the absolute cut; disk layout unchanged
            const tail_flag = " r9_tail_v2=1";
            const pair_flag = " prompt_batch=1"; // handshake only: no change to the ordinary prompt-cache namespace
            const sampled_flag = sampled_head.planTag(m.sampled_enabled);
            var phase_buf: [rank_phase.Trace.tag_size]u8 = undefined;
            const phase_flag = try rank_phase.Trace.planTag(m.rank_phase_trace, &phase_buf);
            var handshake_plan: [plan.len + ready_flag.len + keep_flag.len + tail_flag.len + from_buf.len + pair_flag.len + sampled_head.plan_tag.len + phase_buf.len]u8 = undefined;
            id.plan = try std.fmt.bufPrint(&handshake_plan, "{s}{s}{s}{s}{s}{s}{s}{s}", .{ id.plan, if (engram_startup) ready_flag else "", if (inline_keep) keep_flag else "", if (m.tail.enabled) tail_flag else "", from_flag, if (m.prompt_batch) pair_flag else "", sampled_flag, phase_flag });
            m.coll = try open_coll(gpa, io, ctx, if (gpu.backend == .hip) m.kit else null, &m.fan, &id);
        } else if (gpu.backend == .cuda) {
            m.nccl = try comm_mod.Comm.fromFan(&m.fan, o.rank, o.world);
            m.coll = m.nccl.coll();
        } else return error.NoCollective;
        errdefer m.coll.close();
        logPhase(io, t_coll, "collectives bootstrap and handshake", 0);
        if (o.graphs and !m.coll.capturable) return error.GraphsNeedCapturableCollective;
        // TF_DS_COLL_TIME (coll.Timer): every rank checks the value, rank 0 times its calls (lanes logs them)
        if (try coll.Timer.parseMode(if (std.c.getenv("TF_DS_COLL_TIME")) |v| std.mem.span(v) else null)) |mode| {
            if (o.graphs) return error.CollTimeNeedsEagerRounds; // a replayed graph makes no host call to time
            if (o.rank == 0) {
                m.coll_timer = .{ .mode = mode };
                m.coll.timer = &m.coll_timer;
            }
        }
        // TP2: the decode gathers' RDMA ring (both ranks connect before either returns)
        if (gpu.features.verbs_rdma and sp.pair == null and o.rdma_devices != null) {
            const list = o.rdma_devices.?;
            if (!gpu.kernels.available) return error.NoKernelImages;
            m.rdma_mod = try gpu.Module.load(d, gpu.kernels.dsv41_rdma);
            var devices: std.ArrayList([]const u8) = .empty;
            var it = std.mem.splitScalar(u8, list, ',');
            while (it.next()) |dev| try devices.append(a, dev);
            m.ring = try openRing(gpa, d, try rdma.Kernels.load(m.rdma_mod.?), devices.items, o.rank, &m.coll, m.stream);
        }
        errdefer if (gpu.features.verbs_rdma) if (m.ring) |r| r.destroy(gpa);
        errdefer if (m.rdma_mod) |*x| x.unload();

        const t_kern = std.Io.Timestamp.now(io, .awake);
        if (gpu.backend == .cuda) {
            // kernels: the recorded Triton set, the served extension cubins, the torch-op images
            m.set = try gpu.aot.Set.load(gpa, io, d, ctx.device, o.aot_dir orelse try std.fs.path.join(a, &.{ o.kit_dir, "aot" }));
            errdefer m.set.deinit();
            m.pf = try exl3_prefill.Kernels.load(d, try readKit(a, io, o.kit_dir, "linear.cubin"));
            errdefer m.pf.unload();
            m.lg = try exl3_linear.Kernels.load(d, try readKit(a, io, o.kit_dir, "linear_grouped.cubin"));
            errdefer m.lg.unload();
            m.exk = try exl3_experts.Kernels.load(d, try readKit(a, io, o.kit_dir, "experts.cubin"), try readKit(a, io, o.kit_dir, "experts_cb.cubin"), exl3_linear.codebook_mul1);
            errdefer m.exk.unload();
            if (!gpu.kernels.available) return error.NoKernelImages;
            m.ops = try ops_mod.Ops.load(d, gpu.kernels.torch_pointwise, gpu.kernels.torch_movement, gpu.kernels.dsv41_ops);
            errdefer m.ops.unload();
            m.ex = try exact.Exact.load(d, gpu.kernels.dsv41_torch);
        } else {
            // from the kit opened above: the Triton variants and the helpers, never resolved mid-request
            const caps = try ctx.caps();
            m.set = try gpu.aot.Set.fromKit(gpa, m.kit);
            errdefer m.set.deinit();
            m.ops = try hip_load.ops(m.kit, caps.wall_clock_hz);
            m.ex = try hip_load.exact(m.kit);
            m.pf = try hip_load.exl3Prefill(m.kit);
            m.lg = try hip_load.exl3Linear(m.kit);
            m.exk = try hip_load.exl3Experts(m.kit);
            m.aux = try hip_load.aux(m.kit, m.aux_which);
            m.prompt_aux = m.aux;
            var nb: [32]u8 = undefined;
            std.log.info("dsv41: w-tri's HIP kernels in place of Triton: {s} (TF_DS_AUX)", .{m.aux_which.name(&nb)});
            // every specialization these weights reach, now rather than at its first launch (the sets hold only the
            // kit's functions: the set's errdefer above is all there is to undo)
            try hip_load.coverage(&m.w, &m.pf, &m.lg, &m.exk);
            m.dk = try hip_load.dense(m.kit);
            if (r9700.shared and o.rank == 0) {
                m.r9_want = true;
                if (std.c.getenv("TF_DS_R9700_YIELD_DIR")) |path| {
                    if (path[0] != 0) cotenant.directory = path;
                }
                if (std.c.getenv("TF_DS_R9700_ROWS")) |v| {
                    const n = std.fmt.parseInt(usize, std.mem.span(v), 10) catch return error.BadSetting;
                    if (n == 0 or n > r9700.rows_max) return error.BadSetting;
                    r9700.rows_cap = n;
                }
                if (std.c.getenv("TF_DS_R9700_REARM_S")) |v| r9700.rearm_ns = (std.fmt.parseInt(u64, std.mem.span(v), 10) catch return error.BadSetting) * std.time.ns_per_s;
                if (std.c.getenv("TF_DS_R9700_REARM_MAX")) |v| r9700.rearm_max = std.fmt.parseInt(u32, std.mem.span(v), 10) catch return error.BadSetting;
                const seconds = if (std.c.getenv("TF_DS_R9700_REARM_WINDOW_S")) |v| std.fmt.parseInt(u64, std.mem.span(v), 10) catch blk: {
                    std.log.warn("r9700: invalid re-arm window; retaining lifetime budget", .{});
                    break :blk 0;
                } else 0;
                r9700.configureWindow(seconds);
                if (seconds != 0) std.log.info("r9700: budget of {d} successful re-arms per rolling {d} s", .{ r9700.rearm_max, seconds });
                r9700.fast_draft_rearm = if (std.c.getenv("TF_DS_R9700_FAST_DRAFT_REARM")) |v|
                    std.mem.eql(u8, std.mem.span(v), "1")
                else
                    false;
                // no slab or no ready helper: the model starts all the same; the first round finds the offload
                // unavailable (Model.r9Usable), trips the breaker and both ranks run as without TF_DS_R9700
                m.r9 = r9700.R9700.open(d, m.kit, caps.wall_clock_hz, r9_edit) catch |err| switch (err) {
                    error.R9700NoSlab, error.R9700HelperNotReady, error.R9700SlabSize, error.R9700EditMismatch => blk: {
                        std.log.warn("dsv41: TF_DS_R9700=shared but the helper is not usable ({t}): serving without the offload", .{err});
                        break :blk null;
                    },
                    else => return err,
                };
            }
        }
        errdefer m.unloadKernels();
        logPhase(io, t_kern, "kernel sets and coverage", 0);
        errdefer if (m.r9) |*x| x.close();
        if (r9700.shared and (gpu.backend != .hip or sp.world != 2)) return error.NotPortedYet;
        if (gpu.backend == .hip) if (loop.image) |image| {
            var arch_buf: [256]u8 = undefined;
            const arch = try ctx.arch(&arch_buf);
            try m.ops.loadLoop(gpa, d, std.mem.sliceTo(arch, ':'), image);
        };
        errdefer if (gpu.backend == .hip) m.ops.unloadLoop();
        // the paced L2 prefetch needs its kernel: CUDA's tf_ds_l2_prefetch_kernel, on HIP the kit's exl3.l2_prefetch
        // (a touch into the 32 MB memory-side cache); a kit without it refuses TF_DS_L2_PREFETCH here
        if (o.prefetch and m.ops.l2_prefetch == null) return error.NoL2Prefetch;
        // TF_DS_HEAD_ARGMAX needs the kit's glue.argmax_half and glue.head_merge (a kit without them refuses it here)
        if (m.sampled_enabled and m.ops.head_topk == null) return error.NoHeadTopkKernel;
        if (m.head_argmax != .off and (m.ops.argmax_half == null or m.ops.head_merge == null)) return error.NoHeadArgmaxKernel;
        // a checkpoint with dense projections (a fine-tuned pack's wo_b / shared w2, the 1214 pack's indexer wk /
        // Engram wkv) needs dense.hip's kernels: refused here, not at its first round (a CUDA build has none)
        for (m.w.layers) |lay| if ((lay.wo_b.dense != 0 or (lay.shared != null and lay.shared.?.w2.dense != 0) or
            (lay.idx_wk != null and lay.idx_wk.?.dense != 0) or (lay.engram_wkv != null and lay.engram_wkv.?.dense != 0) or
            (lay.comp_wkv != null and lay.comp_wkv.?.dense != 0) or (lay.comp_wgate != null and lay.comp_wgate.?.dense != 0)) and m.dk == null)
        {
            std.log.err("layer {d} has a dense projection and the kit has no dense.gemv / dense.swiglu", .{lay.idx});
            return error.MissingKernel;
        };
        // an edited projection (TF_DS_EDIT) needs dense.hip's edit too (a kit built before it has none)
        var n_edits: usize = 0;
        for (m.w.layers) |lay| {
            for ([_]?weights.Edit{ lay.wo_b_edit, if (lay.shared) |sh| sh.edit else null }) |maybe| {
                const ed = maybe orelse continue;
                n_edits += 1;
                if (m.dk == null or m.dk.?.editKernel(ed.rank) == null) {
                    std.log.err("layer {d} has a rank-{d} edit (TF_DS_EDIT) and the kit lacks {s}", .{ lay.idx, ed.rank, if (ed.rank == 1) "dense.edit" else "dense.edit_k" });
                    return error.MissingKernel;
                }
            }
        }
        if (m.edit_id.len > 0) std.log.info("dsv41: TF_DS_EDIT {s}: {d} projections edited", .{ m.edit_id, n_edits });

        // the RoPE tables (the served build's bits: torch CPU pow and polar) for every position a stream reaches
        const t_rope = std.Io.Timestamp.now(io, .awake);
        const half = c.rope_dim / 2;
        const rope_rows = m.context_cap + round.max_rows + 1;
        m.rope_buf = try gpu.DeviceBuffer.alloc(d, 4 * rope_rows * half * 4);
        errdefer m.rope_buf.free();
        {
            const part = try gpa.alloc(u8, rope_rows * half * 4);
            defer gpa.free(part);
            for ([_][]const u8{ "rope-plain-cos.f32", "rope-plain-sin.f32", "rope-compressed-cos.f32", "rope-compressed-sin.f32" }, 0..) |name, j| {
                var f = try std.Io.Dir.cwd().openFile(io, try std.fs.path.join(a, &.{ o.kit_dir, name }), .{});
                defer f.close(io);
                // a table of fewer rows than the context
                if (try f.readPositionalAll(io, part, 0) != part.len) return error.ShortRopeTable;
                try m.rope_buf.upload(j * part.len, part);
            }
        }
        const tbl = rope_rows * half * 4;
        const rope: prompt.Rope = .{ .cos = m.rope_buf.ptr, .sin = m.rope_buf.ptr + tbl };
        const rope_c: prompt.Rope = .{ .cos = m.rope_buf.ptr + 2 * tbl, .sin = m.rope_buf.ptr + 3 * tbl };
        logPhase(io, t_rope, "rope tables", @intCast(m.rope_buf.len));

        const t_setup = std.Io.Timestamp.now(io, .awake);
        m.arena = try prompt.Arena.init(d, o.arena_bytes);
        m.arena.communication = &m.coll; // error-unwind also drains staged DMA before freeing its GPU source/destination
        errdefer m.arena.deinit();
        // world 4 (layer_main's setup): the 2D exchanges' buffers, and with rdma_devices their rings (whose infos go
        // round over NCCL world 4)
        errdefer if (gpu.features.world4 and gpu.features.verbs_rdma) if (m.rdma_rings) |*x| x.close(gpa);
        if (gpu.features.world4 and sp.pair != null) {
            m.two = try prompt2d.Two.init(c, &m.w, &m.arena, sp, m.prefill_chunk);
            if (o.rdma_devices) |devs| {
                const image: []const u8 = if (o.rdma_kernels) |path|
                    try std.Io.Dir.cwd().readFileAllocOptions(io, path, a, .limited(1 << 26), .@"16", null)
                else if (gpu.kernels.available) gpu.kernels.dsv41_rdma else return error.NoRdmaKernels;
                m.rdma_mod = try gpu.Module.load(d, image);
                var devices: std.ArrayList([]const u8) = .empty;
                var dit = std.mem.splitScalar(u8, devs, ',');
                while (dit.next()) |x| try devices.append(a, x);
                m.rdma_rings = try ring2d.Rings.open(gpa, d, try rdma.Kernels.load(m.rdma_mod.?), devices.items, o.rank, .{ .max_bytes = ring_bytes, .gid_index = try rdma.servedGidIndex() }, &m.nccl, m.stream);
                m.two.?.rings = &m.rdma_rings.?;
            }
        }
        if (m.index_rows != .off and !m.coll.directBuffers()) {
            std.log.err("TF_DS_PREFILL_INDEX_ROWS requires DMA-BUF RDMA on both ranks", .{});
            return error.BadSetting;
        }
        m.eng = .{ .d = d, .s = m.stream, .t = .{ .set = &m.set, .stream = m.stream, .aux = if (gpu.backend == .hip) &m.aux else null }, .blas = undefined, .comm = &m.coll, .pf = &m.pf, .lin = &m.lg, .ex = &m.exk, .ops = &m.ops, .exact = &m.ex, .c = c, .w = &m.w, .world = sp.world, .plain = rope, .compressed = rope_c, .ring = m.ring, .two = if (gpu.features.world4) (if (m.two) |*t| t else null) else null, .staging = &m.staging, .dk = if (m.dk) |*k| k else null, .r9 = if (m.r9) |*x| x else null, .round_engram = m.round_engram, .moe_atomic = m.moe_atomic, .index_rows = m.index_rows, .index_min_keys = m.index_min_keys };
        m.eng.round_rows = o.round_rows;
        // split prefill: two halves in the space of one whole chunk (TP2 only; an Engram layer past the replay cut would
        // need fillSplit's Engram steps after it)
        if (m.split_min > 0) {
            if (m.two != null) return error.SplitNeedsTp2;
            for (c.engram_layers.slice()) |l| if (l >= c.layers / 2) return error.SplitEngramPastCut;
        }
        const caps = chunkCapsFor(m.split_min, m.prefill_chunk); // (the handshake's chunk_caps)
        // a chunk's compressed keys are its stream's (to the context); the caches hold every stream's extent (the pool)
        if (weights.embed_link) {
            // a launch's rows at most: a prompt chunk's (the rounds' and the drafter's are fewer; embed() refuses more)
            const cap = @max(@max(caps[0], caps[1]), 1024);
            const recv = try m.arena.take(o.world * cap * c.hidden * 2);
            const iota = try m.arena.take(cap * 8);
            const host = try a.alloc(i64, cap);
            for (host, 0..) |*x, i| x.* = @intCast(i);
            try gpu.fill8Async(d, m.stream.handle, recv, 0, o.world * cap * c.hidden * 2);
            try prompt.upload(&m.eng, iota, host.ptr, cap * 8);
            m.eng.embed_link = .{ .recv = recv, .iota = iota, .cap = cap };
            std.log.info("dsv41: TF_DS_EMBED_LINK: rank 0's embedding rows reach this rank over the collective (rows a launch at most {d}; this rank {s} the table)", .{ cap, if (o.rank == 0) "keeps" else "does not load" });
        }
        m.ch = try prompt.Chunk.init(&m.eng, &m.arena, caps[0], m.context_cap);
        // the second half shares step-local scratch with the first (halves run sequentially on one stream)
        if (caps[1] > 0) m.ch2 = try prompt.Chunk.initSharing(&m.eng, &m.arena, caps[1], m.context_cap, &m.ch);
        m.pair_gather = 0;
        if (m.prompt_batch) {
            m.pair_gather = try m.arena.take(o.world * prompt.batch_max_rows * c.hidden * 4);
            m.ch.head_b = try m.arena.take(o.world * m.w.head.n * 4);
        }
        m.caches = try prompt.Caches.init(&m.eng, &m.arena, o.pool, m.streams);
        m.blas = try blas.Blas.open(m.stream, m.ch.blas_ws);
        errdefer m.blas.close();
        m.eng.blas = &m.blas;
        m.rings = try a.alloc(u64, c.layers);
        m.ring_view = try a.alloc(u64, c.layers);
        for (m.rings) |*r| {
            r.* = try m.arena.take(m.streams * m.eng.ringBytes());
            try gpu.fill8Async(d, m.stream.handle, r.*, 0, m.streams * m.eng.ringBytes());
        }
        if (gpu.backend == .hip and allow_helper) {
            // replayCut at L20 precedes the recurrent core. Only the final
            // sliding window reaches L24, even on wide, split or P14 fills.
            m.loop = try loop_mod.State.open(gpa, io, d, &m.eng, &m.arena, m.rings, m.streams, sp, c.window);
            m.eng.loop = m.loop;
        }
        errdefer if (m.loop) |lp| lp.deinit();
        if (inline_keep) m.bindCuts(try m.arena.take(2 * m.snapBytes()));
        if (m.tail.enabled) try m.tail.reserve(m, a);
        m.rd = try round.Round.init(&m.eng, &m.arena, a, m.context_cap); // buckets to the context
        if (phase_setting) |t| {
            // A v1 record identifies one visit to a layer. Repeated visits would overwrite the same markers.
            if (m.loop) |lp| if (lp.cfg.depth > 1 and t.layer >= lp.core_start and t.layer < lp.core_end)
                return error.BadRankPhaseSetting;
            if (m.coll.session_epoch == null or m.ops.gpu_clock == null or m.ops.clock_ns_q32 == 0)
                return error.RankPhaseUnavailable;
            m.rd.rank_phase_buf = try m.arena.take(@sizeOf(rank_phase.Words));
        }
        m.rd.enableSharedOverlap(&m.eng);
        errdefer m.rd.dropSharedSide();
        if (o.graphs) {
            m.graphs = round.Graphs.init(gpa);
            if (std.c.getenv("TF_DS_GRAPHS_EAGER")) |v| m.graphs.?.eager_every = std.fmt.parseInt(u64, std.mem.span(v), 10) catch return error.BadSetting;
            if (std.c.getenv("TF_DS_GRAPHS_MAX")) |v| {
                m.graphs.?.cap = std.fmt.parseInt(usize, std.mem.span(v), 10) catch return error.BadSetting;
                if (m.graphs.?.cap != 0) std.log.info("dsv41: TF_DS_GRAPHS_MAX={d}: at most that many captured stretches are kept (the one used longest ago is dropped)", .{m.graphs.?.cap});
            }
        }
        if (o.side) try m.rd.useSide(&m.eng);
        errdefer m.rd.dropSide(&m.eng);
        errdefer m.rd.dropPrefetch();
        if (o.prefetch) try m.rd.usePrefetch(&m.eng);
        if (o.attn_side) try m.rd.useAttnSide(&m.eng);
        if (o.drafts) {
            m.dpool = try draft.Pool.init(&m.eng, &m.arena, m.streams);
            m.dr = try draft.Drafter.init(&m.eng, &m.arena, sp);
            // TF_DS_DRAFT_PREFETCH=1 (a measurement, each rank its own: it writes nothing, so the ranks need not agree;
            // unset: off) with TF_DS_DRAFT_EXPERTS=r9700 and the paced L2 prefetch: a stage's wait for the helper also
            // touches the next stage's first weights into the memory-side cache (draft.zig prefetchNext)
            if (weights.draft_experts_r9700 and o.prefetch) if (std.c.getenv("TF_DS_DRAFT_PREFETCH")) |v| if (std.mem.eql(u8, std.mem.span(v), "1")) {
                m.dr.?.prefetch = true;
                std.log.info("dsv41: TF_DS_DRAFT_PREFETCH=1: a drafter stage's wait for the helper prefetches the next stage's first weights (a measurement)", .{});
            };
            if (o.graphs) {
                m.pgraphs = draft.PassGraphs.init(gpa);
                m.dr.?.graphs = &m.pgraphs.?;
            }
        }
        logPhase(io, t_setup, "pool, prompt, round and drafter setup", 0);
        const t_sync = std.Io.Timestamp.now(io, .awake);
        try m.stream.synchronize();
        try ctx.synchronize(); // the setup's legacy-stream copies too
        logPhase(io, t_sync, "warm-up sync", 0);
        // Tier S on rank 0, before it serves: every request the slab carries once against the helper, then the grace
        // deadline from here (r9Warm; rank 1 has no part in a request)
        // (a warm-up that cannot run fails no start: the rank serves as it would have without one; the grace deadline
        // begins either way)
        if (m.r9_want) {
            m.r9Warm() catch |err| std.log.warn("dsv41: TF_DS_R9700=shared: the warm-up could not run ({t}); the rank serves without it", .{err});
            if (m.r9) |*x| if (x.grace.begin(r9700.monoNow())) std.log.info("dsv41: TF_DS_R9700=shared: the grace deadline of {d:.0} us holds from here, until its span has passed from the first round or pass", .{x.us(x.grace.ticks())});
        }

        // Engram on the host: the compressed token map, the multipliers, the tables and 64 readers
        const t_engram = std.Io.Timestamp.now(io, .awake);
        errdefer if (m.tables) |*t| t.close();
        errdefer if (m.epool) |p| p.deinit(gpa);
        errdefer if (m.eprefetch) |r| r.deinit();
        errdefer if (m.aio) |x| x.deinit();
        errdefer if (m.paio) |x| x.deinit();
        if (o.engram_dir) |edir| {
            const map_text = try std.Io.Dir.cwd().readFileAlloc(io, o.token_map orelse return error.NoTokenMap, a, .limited(1 << 26));
            const map = try std.json.parseFromSliceLeaky([]i32, a, map_text, .{});
            const EngramJson = struct { multipliers: [][]i64 };
            const ej_text = try std.Io.Dir.cwd().readFileAlloc(io, try std.fs.path.join(a, &.{ o.kit_dir, "engram.json" }), a, .limited(1 << 26));
            const ej = try std.json.parseFromSliceLeaky(EngramJson, a, ej_text, .{ .ignore_unknown_fields = true });
            var mult: [engram.max_layers][engram.max_ngram]i64 = @splat(@splat(0));
            for (ej.multipliers, 0..) |row, l| for (row, 0..) |v, k| {
                mult[l][k] = v;
            };
            m.tables = try engram_io.Tables.open(gpa, io, edir);
            // TF_DS_ENGRAM_READERS=N (this rank's own; 64 without it): the pool's threads, one pread each
            var readers: usize = 64;
            if (std.c.getenv("TF_DS_ENGRAM_READERS")) |v| if (std.mem.span(v).len > 0) {
                readers = std.fmt.parseInt(usize, std.mem.span(v), 10) catch return error.BadSetting;
                if (readers < 1 or readers > 512) return error.BadSetting;
            };
            m.epool = try engram_io.Pool.init(gpa, io, readers);
            m.eh = try prompt.EngramHost.init(a, c, engram.Hasher.init(c.*, map, mult), &m.tables.?, m.epool.?, sp.rank, sp.world, m.prefill_chunk);
            if (try rowCacheMib()) |mib| {
                m.ecache = try engramCache(gpa, io, &m.tables.?, c, mib, m.prefill_chunk * (m.eh.?.hi - m.eh.?.lo));
                std.log.info("engram row cache: {d} MiB, {d} rows of {d} bytes", .{ mib, m.ecache.?.sets * 8, m.ecache.?.slot });
            }
            m.eh.?.rcache = m.ecache;
            // TF_DS_ENGRAM_EARLY=1 (this rank's own; off without it): a second read-ahead set, so the next chunk's rows
            // are read from this chunk's first Engram layer on instead of its last (the same rows, earlier)
            if (!m.engram_prefetch) if (std.c.getenv("TF_DS_ENGRAM_EARLY")) |v| if (std.mem.span(v).len > 0 and !std.mem.eql(u8, std.mem.span(v), "0")) {
                try m.eh.?.enableEarly(a, c, exec_rows);
            };
            if (readers != 64 or m.eh.?.early) std.log.info("dsv41: Engram host: {d} readers, read-ahead {s}", .{ readers, if (m.eh.?.early) "early (TF_DS_ENGRAM_EARLY: the next chunk's rows from this chunk's first Engram layer on)" else "as before" });
            if (o.engram_aio) {
                // a round's reads, 2 x 12 x its rows at most: 1,024 slots for each 16 rows of the round-row setting
                m.aio = try engram_aio.Aio.init(gpa, io, 1024 * ((o.round_rows + 15) / 16));
                m.eh.?.aio = m.aio;
                // The prompt ring reuses its 4,096 read slots (32 MiB) across batches of 1,024 table rows.
                // Gather runs one layer at a time: wide TP2 needs at most 48 batches at 4,096 tokens x 12 rows.
                m.paio = try engram_aio.Aio.init(gpa, io, 4096);
                m.eh.?.paio = m.paio;
            }
            if (m.engram_prefetch and c.engram_layers.slice().len > 0) {
                const t0 = m.tables.?.layers.get(@intCast(c.engram_layers.slice()[0])) orelse return error.MissingEngramTable;
                const row_u16 = (m.eh.?.hi - m.eh.?.lo) * t0.row_w;
                m.eprefetch = try engram_prefetch.Ring.init(gpa, io, m.prefill_chunk, row_u16, c.engram_layers.slice().len, m.eh.?.trace_io, m.rank, chunkLen);
                m.eh.?.front_spans = m.front_spans;
                m.eh.?.prefetch = m.eprefetch;
            }
        } else if (c.engram_layers.slice().len > 0) return error.NoEngramTables;
        logPhase(io, t_engram, "engram tables", 0);

        // a vision checkpoint's image routing bias (without it a prompt with images is refused; text runs as ever)
        errdefer if (m.img_buf) |*b| b.free();
        if (gpu.features.vision and c.vision and o.modalities == .text_image) {
            const path = o.vision_bias orelse try std.fs.path.join(a, &.{ o.kit_dir, "vision", "gate_bias_vl.safetensors" });
            // HIP: both ranks need it (a rank without it would refuse the spans its peer routes): none starts without
            m.loadVisionBias(path) catch |err| if (gpu.backend == .hip or o.vision_bias != null or err != error.FileNotFound) return if (err == error.FileNotFound) error.NoVisionKit else err;
            // HIP: a request's image rows at most (Options.image_rows), at open: an image prompt allocates nothing
            if (gpu.backend == .hip) m.img_buf = try gpu.DeviceBuffer.alloc(m.ctx.d, m.image_rows * c.hidden * 2);
        }

        // fillSplit's Engram rows exchange: the peer's projection of this rank's columns (both ranks alike)
        if (engram_startup) {
            // Readiness includes the local setup and warm-up above. Do not spend the GPU gather's peer-arrival
            // deadline waiting for any of that work on the other rank.
            const control = m.fan.links[0] orelse return error.NoControlLink;
            control.engramStartupReady(io, fan_mod.link_wait_s * std.time.ns_per_s) catch |err| {
                std.log.warn("dsv41: rank {d} Engram startup readiness failed ({t})", .{ o.rank, err });
                return err;
            };
            try prompt.engramPeerLoad(&m.eng, &m.arena);
        }
        if (m.round_engram != .off) for (c.engram_layers.slice()) |li| if (!prompt.engramRoundRows(&m.eng, li)) {
            std.log.err("dsv41: TF_DS_ROUND_ENGRAM_ROWS: Engram layer {d} has no peer projection a decode round can use (engramPeerLoad)", .{li});
            return error.BadSetting;
        };
        m.host_pos = try a.alloc(i64, m.prefill_chunk);
        m.ids64 = try a.alloc(i64, m.prefill_chunk);
        m.vocab = sp.world * (if (gpu.features.world4) (if (m.two) |t| t.hw[0] + t.hw[1] else m.w.head.n) else m.w.head.n); // 2D: both pairs' parts
        m.amax_buf = if (comptime gpu.backend == .hip)
            try gpu.HostBuffer.allocFlags(d, round.max_rows * 4, .{ .mapped = true, .coherent = true })
        else
            try gpu.HostBuffer.allocMapped(d, round.max_rows * 4);
        errdefer if (m.amax_buf) |*b| {
            b.free();
            m.amax_buf = null;
        };
        m.amax = try m.amax_buf.?.device();
        if (m.head_argmax == .check) {
            m.amax_ref_buf = if (comptime gpu.backend == .hip)
                try gpu.HostBuffer.allocFlags(d, round.max_rows * 4, .{ .mapped = true, .coherent = true })
            else
                try gpu.HostBuffer.allocMapped(d, round.max_rows * 4);
            m.amax_ref = try m.amax_ref_buf.?.device();
            errdefer if (m.amax_ref_buf) |*b| {
                b.free();
                m.amax_ref_buf = null;
            };
        }
        m.ev_head = try gpu.Event.init(d, false);
        errdefer if (m.ev_head) |*ev| {
            ev.deinit();
            m.ev_head = null;
        };
        m.logits_buf = try gpu.HostBuffer.alloc(d, round.max_rows * m.vocab * @sizeOf(f32));
        errdefer if (m.logits_buf) |*b| {
            b.free();
            m.logits_buf = null;
        };
        m.logits = m.logits_buf.?.slice(f32);
        m.cand_buf = try gpu.HostBuffer.alloc(d, round.max_rows * sp.world * round.cand_stride);
        errdefer if (m.cand_buf) |*b| {
            b.free();
            m.cand_buf = null;
        };
        m.cand_fell_back = false;
        logPhase(io, t_all, "model open (ready)", m.w.bytes);
        m.r3_aux = null;
        if (gpu.backend == .hip and (m.prompt_aux.attn != null)) {
            m.r3_aux = try @import("r3_aux.zig").Plugin.fromEnv(gpa, io, d, m.kit.m.arch);
            m.eng.t.r3_aux = if (m.r3_aux) |*plugin| plugin else null;
        }
        errdefer if (m.r3_aux) |*p| p.module.unload();
        m.gu_b2 = null;
        m.decode_sweep = null;
        m.decode_attn = null;
        m.dense_verify = null;
        // Keep these guards in scope through the fallible base view setup below.
        errdefer if (m.gu_b2) |*p| p.module.unload();
        errdefer if (m.decode_sweep) |*p| p.module.unload();
        errdefer if (m.decode_attn) |*p| p.module.unload();
        errdefer if (m.dense_verify) |*p| p.module.unload();
        if (gpu.backend == .hip and o.rank == 1 and o.world == 2) {
            if (std.c.getenv("TF_DS_JM_MOE")) |v| if (std.mem.eql(u8, std.mem.span(v), "1")) {
                if (m.exk.pf) |*pf| {
                    m.gu_b2 = try @import("gu_b2.zig").Plugin.fromEnv(gpa, io, d, m.kit.m.arch);
                    if (m.gu_b2) |*plugin| pf.b2 = plugin;
                }
            };
            m.decode_sweep = try @import("decode_sweep.zig").Plugin.fromEnv(gpa, io, d, m.kit.m.arch, o.rank, o.world);
            if (m.aux.attn != null) m.decode_attn = try @import("strix_decode_attn.zig").Plugin.fromEnv(gpa, io, d, m.kit.m.arch);
            m.dense_verify = try @import("dense_verify.zig").Plugin.fromEnv(gpa, io, d, m.kit.m.arch, o.rank, o.world);
            m.eng.decode_sweep = if (m.decode_sweep) |*p| p else null;
            m.eng.t.strix_decode_attn = if (m.decode_attn) |*p| p else null;
            m.eng.dense_verify = if (m.dense_verify) |*p| p else null;
        }
        if (m.base_model != null) {
            // Copy after all layer descriptors, including vision biases, are initialized.
            m.base_view = try weights.baseView(a, &m.w);
            m.selectVariant(false);
        }
        return m;
    }

    // Only the engine thread switches views. The default is the incumbent single view.
    fn selectVariant(m: *Model, edited: bool) void {
        if (m.base_view) |*base| {
            m.eng.w = if (edited) &m.w else base;
            m.eng.base_view = !edited;
        }
    }

    /// In single-model mode the configured (possibly edited) weights are the only route.
    pub fn ouSlot(m: *const Model, slot: usize) bool {
        return m.base_model == null or (slot < m.streams and m.slot_edits[slot]);
    }

    pub fn close(m: *Model) void {
        if (m.r9_want) r9700.configureWindow(0);
        m.joinAhead();
        m.rd.drainSharedSide() catch |err| {
            // A failed eager join may have left the side stream using the arena independently of the main stream.
            std.log.err("dsv41: retaining model after failed shared side drain ({t})", .{err});
            return;
        };
        const drained = if (m.stream.synchronize()) |_| true else |_| false;
        m.tail.client.close();
        m.zip_trace.flush();
        m.zip_trace.deinit();
        m.coll.releaseDevices(); // QPs/MRs must stop before any device allocation can be freed.
        if (m.ev_head) |*ev| ev.deinit();
        if (m.amax_buf) |*b| b.free();
        if (m.amax_ref_buf) |*b| b.free();
        if (m.logits_buf) |*b| b.free();
        if (m.cand_buf) |*b| b.free();
        if (m.img_buf) |*b| b.free();
        if (m.snap_spare) |*b| b.free();
        if (m.window_l) |*b| b.free();
        if (m.window_g) |*b| b.free();
        m.spans.deinit(m.gpa);
        if (m.graphs) |*g| g.deinit();
        if (m.pgraphs) |*g| g.deinit();
        m.rd.dropSharedSide();
        if (drained) {
            if (gpu.backend == .hip) m.ops.unloadLoop();
            if (m.r3_aux) |*p| p.module.unload();
            if (m.gu_b2) |*p| p.module.unload();
            if (m.decode_sweep) |*p| p.module.unload();
            if (m.decode_attn) |*p| p.module.unload();
            if (m.dense_verify) |*p| p.module.unload();
        } else if (m.r3_aux != null or m.gu_b2 != null or m.decode_sweep != null or m.decode_attn != null or m.dense_verify != null) {
            std.log.warn("dsv41: retaining external modules after failed stream drain", .{});
        }
        if (m.timer) |t| {
            t.deinit();
            m.gpa.destroy(t);
        }
        if (m.ptimer) |t| {
            t.deinit();
            m.gpa.destroy(t);
        }
        if (m.r9) |*x| x.close();
        m.reportPasses();
        m.rd.dropSide(&m.eng);
        m.rd.dropPrefetch();
        m.rd.dropAttnSide();
        if (m.eprefetch) |r| r.deinit();
        if (m.aio) |x| x.deinit();
        if (m.paio) |x| x.deinit();
        if (m.ecache) |x| x.deinit();
        if (m.epool) |p| p.deinit(m.gpa);
        if (m.tables) |*t| t.close();
        if (gpu.features.world4 and gpu.features.verbs_rdma) if (m.rdma_rings) |*r| r.close(m.gpa);
        if (m.loop) |lp| lp.deinit();
        m.blas.close();
        m.arena.deinit();
        m.rope_buf.free();
        m.unloadKernels();
        if (gpu.features.verbs_rdma) if (m.ring) |r| {
            r.stop();
            r.destroy(m.gpa);
        };
        if (m.rdma_mod) |*x| x.unload();
        m.coll.close();
        m.fan.close();
        m.w.deinit();
        m.cache_file.close(m.io);
        m.ix.deinit();
        m.cache_dir.close(m.io);
        if (gpu.backend == .hip) m.kit.deinit();
        m.staging.deinit();
        m.stream.deinit();
        m.host.deinit();
        m.gpa.destroy(m);
    }

    /// Every kernel set this rank holds, in reverse load order (on HIP the sets' functions are the kit's: their unload
    /// leaves its modules, which close() releases last).
    fn unloadKernels(m: *Model) void {
        m.ex.unload();
        m.ops.unload();
        m.exk.unload();
        m.lg.unload();
        m.pf.unload();
        m.set.deinit();
    }

    /// This rank's side of the peers' handshake (coll.Identity): the kit, the modalities, and the settings that decide
    /// which collectives it issues and their sizes, as text in `buf`.
    fn identity(m: *const Model, o: Options, loop_key: []const u8, buf: []u8) !coll.Identity {
        var id: coll.Identity = .{ .rank = o.rank, .world = o.world, .kit_abi = 0, .kit_sha256 = @splat('0'), .modalities = @backingInt(o.modalities), .plan = "" };
        if (gpu.backend == .hip) {
            id.kit_abi = gpu.kit.abi_version;
            id.kit_sha256 = m.kit.manifest_sha256;
        }
        // (not the rank caches: each rank's file name carries its own content key, rank{r}of{w}-<key>.bin, so no part
        // of it is common to the ranks; the inputs' one bundle is checked per box against its pinned manifest hash,
        // serve.conf BUNDLE_SHA256)
        var nb: [32]u8 = undefined;
        // and the served launch's identity (serve_lib.sh hands both ranks the same values; "-" off a served launch): the
        // deployed commit, the inputs bundle's manifest hash (the checkpoint's config, tokenizer and chat template, the
        // rank caches) and serve.conf's hash, each a 16-hex prefix; the KV caches' formats; strict mode
        const strict = if (gpu.backend == .hip) m.kit.strict else false;
        var ob: [128]u8 = undefined;
        var dual_buf: [22]u8 = undefined;
        id.plan = try planText(buf, .{
            .loop_key = loop_key,
            .drafts = o.drafts,
            .engram = m.cfg.engram_layers.slice().len > 0,
            .graphs = o.graphs,
            .pool = o.pool,
            .context = m.context_cap,
            .streams = o.streams,
            .round_rows = o.round_rows,
            .replay_floor = prompt.replay_floor,
            .aux = m.aux_which.name(&nb),
            .gather = try gatherOrderFor(&ob, m.split_min, m.split_zip, m.phase_timer, m.prefill_chunk),
            .engram_rows = m.engram_rows,
            .deploy = launchId("TF_DS_DEPLOY"),
            .bundle = launchId("TF_DS_BUNDLE"),
            .conf = launchId("TF_DS_CONF"),
            .strict = strict,
            .disk = o.disk,
            .edit = if (m.base_model != null) try std.fmt.bufPrint(&dual_buf, "{s}-{s}", .{ if (m.ou_accel) "dual3" else "dual2", m.edit_id }) else m.edit_id,
            .hc_inline = tri_hc.inline_mix,
            .image_rows = o.image_rows,
            .moe_atomic = m.moe_atomic,
            .index_rows = m.index_rows,
            .index_min_keys = m.index_min_keys,
            .engram_pipe = m.engram_pipe,
            .reply_states = o.reply_states,
            .shared_fuse = weights.fuse_shared,
            .r9700 = r9700.shared,
            .embed_link = weights.embed_link,
            .draft_experts = weights.draft_experts_r9700,
            .keep_grain = keep_grain,
            .head_argmax = m.head_argmax,
            .vision = if (o.modalities == .text_image) visionId(if (std.c.getenv("TF_DS_VISION_ID")) |v| std.mem.span(v) else null) else "",
            .round_engram = m.round_engram,
        });
        return id;
    }

    /// TF_DS_HC_INLINE into tri_hc.inline_mix, before identity puts it in the plan text: the one value the rounds run.
    fn resolveHcInline() error{BadSetting}!bool {
        tri_hc.inline_mix = try tri_hc.inlineSetting(if (std.c.getenv(tri_hc.inline_env)) |v| std.mem.span(v) else null);
        return tri_hc.inline_mix;
    }

    const LoopIdentity = struct {
        key: []const u8 = "",
        image: ?loop_kernels.Image = null,
    };

    const loop_files = [_][]const u8{ "loop.json", "entry.safetensors", "core/adapter_config.json", "core/adapter.safetensors", "coda/adapter_config.json", "coda/adapter.safetensors" };

    // The ranks can stage the same export and module under different paths. OFF opens neither.
    fn loopIdentity(a: std.mem.Allocator, io: std.Io, n_layers: usize, cfg: loop_mod.EnvConfig, module_path: ?[]const u8, buf: []u8) !LoopIdentity {
        if (!cfg.enabled()) return .{};
        const dir = cfg.dir orelse return error.MissingLoopDir;
        const image = try loop_kernels.readImage(a, io, module_path orelse return error.MissingLoopModule);
        errdefer a.free(image);
        const mode = @tagName(cfg.mode);
        const Sha = std.crypto.hash.sha2.Sha256;
        var digest = Sha.init(.{});
        try loop_mod.hashAdapterFiles(a, io, dir, n_layers, &digest);
        // The same loop identity covers both the negotiated plan and sf-disk's namespace.
        // Use the bytes that will be loaded, not the rank-local module path.
        var module_hash: [Sha.digest_length]u8 = undefined;
        Sha.hash(image, &module_hash, .{});
        digest.update(&module_hash);
        return .{ .key = try loopKey(buf, mode, cfg.omega, digest.finalResult()), .image = image };
    }

    fn loopKey(buf: []u8, mode: []const u8, omega: f32, digest: [32]u8) ![]const u8 {
        return std.fmt.bufPrint(buf, " loop=2:{s}:{x}:{s}", .{ mode, @as(u32, @bitCast(omega)), std.fmt.bytesToHex(digest, .lower) });
    }

    pub const PlanParts = struct {
        loop_key: []const u8 = "",
        drafts: bool,
        engram: bool,
        graphs: bool,
        pool: usize,
        context: usize = 0, // " context=N" after pool= only when below the pool (0: the pool)
        streams: usize,
        round_rows: usize,
        replay_floor: bool,
        aux: []const u8,
        gather: []const u8,
        engram_rows: bool,
        deploy: []const u8,
        bundle: []const u8,
        conf: []const u8,
        strict: bool,
        disk: bool, // sf-disk: " disk=1" at the end, only when on (the text is the stock one when off)
        edit: []const u8 = "", // TF_DS_EDIT's file by its hash: " edit=<16 hex>" at the end, only when set
        hc_inline: bool = false, // TF_DS_HC_INLINE (tri_hc.inline_mix): " hc_inline=1" after edit=, only when on
        image_rows: usize = image_rows_default, // " image_tokens=N" after hc_inline=, only when not the default
        index_rows: index_rows.Mode = .off,
        index_min_keys: usize = index_rows.default_min_keys,
        engram_pipe: bool = false,
        moe_atomic: bool = false, // TF_DS_PREFILL_MOE_ATOMIC: " prefill_moe_atomic=1" when on (opt-in, default off; not run-to-run deterministic)
        reply_states: bool = false, // TF_DS_REPLY_STATES: " reply_states=1" before head_argmax, only when on
        shared_fuse: bool = false, // TF_DS_SHARED_FUSE (weights.fuse_shared): " shared_fuse=1", only when on
        r9700: bool = false, // TF_DS_R9700=shared (r9700.shared): " r9700=shared", only when on
        embed_link: bool = false, // TF_DS_EMBED_LINK (weights.embed_link): " embed_link=1", only when on
        draft_experts: bool = false, // TF_DS_DRAFT_EXPERTS=r9700 (weights.draft_experts_r9700): " draft_experts=r9700", only when on
        keep_grain: usize = chunk_rows, // TF_DS_KEEP_GRAIN: " keep_grain=N", only when not the chunk
        head_argmax: HeadArgmax = .off, // TF_DS_HEAD_ARGMAX: " head_argmax=1|check" last, only when on
        vision: []const u8 = "", // text_image: TF_DS_VISION_ID (serve_lib.sh: the routing bias's and the tower sidecar's hashes), " vision=<id>" before head_argmax
        round_engram: index_rows.Mode = .off, // TF_DS_ROUND_ENGRAM_ROWS: " round_engram_rows=1|check" after head_argmax=, only when on
    };

    pub const plan_text_max = 768; // the longest planText, every optional setting in it

    /// The handshake's plan text (identity), in `buf`.
    pub fn planText(buf: []u8, p: PlanParts) ![]u8 {
        var gb: [32]u8 = undefined;
        const grain = if (p.keep_grain != chunk_rows) try std.fmt.bufPrint(&gb, " keep_grain={d}", .{p.keep_grain}) else "";
        var cb: [32]u8 = undefined;
        const ctx = if (p.context != 0 and p.context != p.pool) try std.fmt.bufPrint(&cb, " context={d}", .{p.context}) else "";
        var ib: [32]u8 = undefined;
        const img = if (p.image_rows != image_rows_default) try std.fmt.bufPrint(&ib, " image_tokens={d}", .{p.image_rows}) else "";
        var mk_buf: [40]u8 = undefined;
        const mk_tok = if (p.index_rows != .off and p.index_min_keys != index_rows.default_min_keys)
            try std.fmt.bufPrint(&mk_buf, " prefill_index_min_keys={d}", .{p.index_min_keys})
        else
            "";
        const ha = switch (p.head_argmax) {
            .off => "",
            .on => " head_argmax=1",
            .check => " head_argmax=check head_ack=1",
        };
        const re = switch (p.round_engram) {
            .off => "",
            .split => " round_engram_rows=1",
            .check => " round_engram_rows=check",
        };
        const common = try std.fmt.bufPrint(buf, "drafts={} engram={} graphs={} pool={d}{s} streams={d} round_rows={d} chunk_rows={d} replay_floor={} aux={s} {s} engram_rows={} deploy={s} bundle={s} conf={s} kv={s} strict={}{s}{s}{s}{s}{s}{s}{s}{s}{s}{s}", .{
            p.drafts,                                    p.engram,                                          p.graphs,                                      p.pool,        ctx,                                     p.streams, p.round_rows,          chunk_rows,
            p.replay_floor,                              p.aux,                                             p.gather,                                      p.engram_rows, p.deploy,                                p.bundle,  p.conf,                kv_format,
            p.strict,                                    if (p.disk) " disk=1" else "",                     if (p.edit.len > 0) " edit=" else "",          p.edit,        if (p.hc_inline) " hc_inline=1" else "", img,       p.index_rows.suffix(), mk_tok,
            if (p.engram_pipe) " engram_pipe=1" else "", if (p.moe_atomic) " prefill_moe_atomic=1" else "", if (p.reply_states) " reply_states=1" else "",
        });
        const extra = try std.fmt.bufPrint(buf[common.len..], "{s}{s}{s}{s}{s}{s}{s}{s}{s}{s}", .{
            if (p.shared_fuse) " shared_fuse=1" else "", if (p.r9700) " r9700=shared" else "", if (p.embed_link) " embed_link=1" else "", if (p.draft_experts) " draft_experts=r9700" else "", grain,
            if (p.vision.len > 0) " vision=" else "",    p.vision,                             ha,                                        re,                                                  p.loop_key,
        });
        return buf[0 .. common.len + extra.len];
    }

    /// The settings that decide the order of a prompt chunk's gathers, for the handshake (two ranks that differ in them
    /// would issue the same gathers in different orders, which the wire sees as a stall or a Mismatch only later): the
    /// split, the zip, the chunk buffers' rows, the phase timer (a timed chunk runs its halves apart) and the frames'
    /// protocol.
    pub fn gatherOrderFor(buf: []u8, split_min: usize, split_zip: bool, phase_timer: bool, prefill_chunk: usize) ![]u8 {
        const caps = chunkCapsFor(split_min, prefill_chunk);
        return std.fmt.bufPrint(buf, "prefill_split={d} prefill_zip={} chunk_caps={d}/{d} phase_timer={} frames={d}", .{ split_min, split_zip, caps[0], caps[1], phase_timer, frame_protocol });
    }

    pub fn gatherOrder(buf: []u8, split_min: usize, split_zip: bool, phase_timer: bool) ![]u8 {
        return gatherOrderFor(buf, split_min, split_zip, phase_timer, chunk_rows);
    }

    /// The KV caches' formats (fixed in this build): the window rings bf16 after an FP8 quant-dequant, the compressed
    /// latents and the indexer's keys FP4 with scales.
    const kv_format = "win-fp8qd,cmp-fp4,idx-fp4";

    /// A launch identity from the environment (launchWord).
    fn launchId(name: [*:0]const u8) []const u8 {
        return launchWord(if (std.c.getenv(name)) |v| std.mem.span(v) else null);
    }

    /// TF_DS_VISION_ID (serve_lib.sh: "<bias 16 hex>-<sidecar SHA256SUMS 16 hex>"): at most 33 characters up to the
    /// first space, "-" when unset or empty (a text_image launch outside serve_lib.sh).
    fn visionId(v: ?[]const u8) []const u8 {
        const s = v orelse return "-";
        const end = @min(33, std.mem.indexOfScalar(u8, s, ' ') orelse s.len);
        return if (end == 0) "-" else s[0..end];
    }

    /// At most 16 characters up to the first space (one key=value token of the plan), "-" when unset or empty.
    fn launchWord(v: ?[]const u8) []const u8 {
        const s = v orelse return "-";
        const end = @min(16, std.mem.indexOfScalar(u8, s, ' ') orelse s.len);
        return if (end == 0) "-" else s[0..end];
    }

    /// TP2's RDMA ring for the decode gathers: created on both ranks, the queue-pair infos exchanged over NCCL,
    /// connected, and started once both are (an all-gather as the barrier).
    pub fn openRing(gpa: std.mem.Allocator, d: *const gpu.Driver, k: rdma.Kernels, devices: []const []const u8, rank: u32, comm: *const coll.Coll, stream: gpu.Stream) !*rdma.Ring {
        if (comm.world != 2) return error.NotTwoRanks;
        const r = try rdma.Ring.create(gpa, d, k, devices, rank, 2, .{ .max_bytes = ring_bytes, .gid_index = try rdma.servedGidIndex() });
        errdefer r.destroy(gpa);
        const per = @sizeOf(rdma.Info);
        const mine = [2]rdma.Info{ r.info(0), r.info(1) };
        var dev = try gpu.DeviceBuffer.alloc(d, 3 * 2 * per);
        defer dev.free();
        try dev.upload(0, std.mem.sliceAsBytes(&mine));
        try comm.allGather(.at(.ring_setup, 0), dev.ptr, dev.ptr + 2 * per, 2 * per, .u8, stream);
        try stream.synchronize();
        var all: [2][2]rdma.Info = undefined;
        try dev.download(2 * per, std.mem.sliceAsBytes(&all));
        try r.connect(&.{ all[0][rank], all[1][rank] });
        // every queue pair ready on both ranks before either sends
        try comm.allGather(.at(.ring_setup, 1), dev.ptr, dev.ptr + 2 * per, 1, .u8, stream);
        try stream.synchronize();
        try r.start();
        return r;
    }

    fn readKit(a: std.mem.Allocator, io: std.Io, kit: []const u8, name: []const u8) ![]const u8 {
        return std.Io.Dir.cwd().readFileAllocOptions(io, try std.fs.path.join(a, &.{ kit, "cubins", name }), a, .limited(1 << 28), .@"16", null);
    }

    /// The link to the other rank (rank 0's to rank 1, rank 1's to rank 0).
    pub fn peer(m: *const Model) link.Link {
        return m.fan.links[0].?;
    }

    /// Rank 0's links to its followers: rank 1's, or ranks 1-3's on the four-node split.
    pub fn followers(m: *const Model) []const ?link.Link {
        return m.fan.links[0 .. m.world - 1];
    }

    /// Whether this rank's device failed for good: a call saw a sticky fault (gpu.health) or the stream's query fails.
    pub fn contextFailed(m: *Model) bool {
        if (gpu.health() != null) return true;
        _ = m.stream.done() catch return true;
        return false;
    }

    pub fn drafting(m: *const Model) bool {
        return m.dr != null;
    }

    // -- the primitives (both ranks, in the same order) ----------------------------------------------------------

    /// A stream's prompt is about to fill pool slot `slot`, its compressed rows in its extent from position `base`.
    /// Wait for the next chunk's Engram read-ahead, if one runs (before the prompt it reads changes or goes).
    pub fn joinAhead(m: *Model) void {
        if (m.eprefetch) |r| r.stop();
        if (m.ahead) |th| m.joinEngram(th);
        m.ahead = null;
        m.ahead_planned = false;
        m.pre_engram = null;
    }

    /// CPU join intervals may overlap queued GPU work; the profiler intersects them with GPU idle intervals.
    fn joinEngram(m: *Model, th: std.Thread) void {
        const trace = if (m.eh) |*eh| eh.trace_io else false;
        const t0 = if (trace) coll.Timer.nowNs() else 0;
        th.join();
        if (trace) std.log.info("prefill_io join rank={d} start={d} rows={d} begin_ns={d} end_ns={d}", .{
            m.rank, m.eh.?.sets[m.eh.?.planned].start, m.eh.?.sets[m.eh.?.planned].n, t0, coll.Timer.nowNs(),
        });
    }

    /// Whether the chunk at `start` of n rows has its Engram rows planned by the chunk before (a split chunk then reads
    /// its first Engram layer's rows a layer early, which moves that layer's gathers). Rank 0 sends it with the chunk:
    /// a rank's own plan is reset by the frames it gets between chunks and would order the gathers differently.
    pub fn preRead(m: *const Model, start: usize, n: usize) bool {
        if (!m.ahead_planned) return false;
        if (m.eprefetch) |r| if (r.covers(start, n)) return true;
        return m.eh != null and m.eh.?.sets[m.eh.?.planned].start == start and m.eh.?.sets[m.eh.?.planned].n == n;
    }

    /// A kept prompt state's own bytes (the prompt cache's snapshots; the compressed plane stays in the stream's
    /// extent): one slot's window ring of every layer and positional stores of every ratio-2 layer.
    pub fn snapBytes(m: *const Model) usize {
        const pb = prompt.raw_rows * m.eng.c.head_dim * 4;
        var n: usize = m.rings.len * m.eng.ringBytes();
        for (m.caches.raw_kv[0..m.eng.c.layers], m.caches.raw_score[0..m.eng.c.layers]) |k, sc| {
            if (k != 0) n += pb;
            if (sc != 0) n += pb;
        }
        return n;
    }

    /// A kept state's buffer: with reply states the last dropped one (a free mid-decode waits for the device).
    pub fn snapTake(m: *Model) !gpu.DeviceBuffer {
        if (m.snap_spare) |b| {
            m.snap_spare = null;
            return b;
        }
        return gpu.DeviceBuffer.alloc(m.ctx.d, m.snapBytes());
    }

    pub fn snapGive(m: *Model, b: *gpu.DeviceBuffer) void {
        if (m.snap_reuse and m.snap_spare == null) m.snap_spare = b.* else b.free();
    }

    fn bindCuts(m: *Model, buf: u64) void {
        for (&m.eng.cuts, 0..) |*cut, i| {
            cut.* = .{ .buf = buf + i * m.snapBytes() };
            var next = cut.buf + m.rings.len * m.eng.ringBytes();
            for (m.caches.raw_kv[0..m.eng.c.layers], 0..) |live, li| if (live != 0) {
                cut.raw[li] = next;
                next += 2 * prompt.raw_rows * m.eng.c.head_dim * 4;
            };
        }
    }

    /// Both ranks snapshot the pre-chunk state, then patch only the encoder
    /// rows preceding each cut. Decoder rings must not include the suffix.
    fn prepareCuts(m: *Model, start: usize, end: usize, replay: usize) !void {
        const cuts = interiorCuts(start, end, replay);
        for (&m.eng.cuts, cuts) |*cut, at| {
            cut.at = at;
            if (at != 0) try m.snapCopy(m.fill_slot, cut.buf, true);
        }
    }

    pub fn saveAt(m: *Model, slot: usize, buf: u64, at: usize) !void {
        if (m.tail.saved(slot, at)) |image| return m.copyState(image, buf, m.snapBytes(), true);
        if (inline_keep) for (&m.eng.cuts) |*cut| {
            if (cut.at == at and at != 0) return m.copyState(cut.buf, buf, m.snapBytes(), true);
        };
        return m.snapCopy(slot, buf, true);
    }

    /// Slot `slot`'s own state into `buf` (save: true) or back from it, in the stream's order (no wait): with the
    /// extent's compressed rows, the state a prompt pass stands in at a chunk end.
    pub fn snapCopy(m: *Model, slot: usize, buf: u64, save: bool) !void {
        const rb = m.eng.ringBytes();
        const pb = prompt.raw_rows * m.eng.c.head_dim * 4;
        var at = buf;
        for (m.rings) |r| {
            try m.copyState(r + slot * rb, at, rb, save);
            at += rb;
        }
        for (m.caches.raw_kv[0..m.eng.c.layers], m.caches.raw_score[0..m.eng.c.layers]) |k, sc| {
            for ([_]u64{ k, sc }) |live| if (live != 0) {
                try m.copyState(live + slot * pb, at, pb, save);
                at += pb;
            };
        }
    }

    /// The compressed rows of positions [0, at) of the extent at `from` copied into the extent at `to` (a kept prompt
    /// resumed in another extent while a live stream holds its own), in the stream's order: every kv-source layer's
    /// codes and scales and its index keys, the rows view() places at those positions.
    pub fn copyExtent(m: *Model, from: usize, to: usize, at: usize) !void {
        const c = m.eng.c;
        const cs = &m.caches;
        for (m.eng.w.layers, 0..) |lay, i| {
            if (lay.comp_wkv == null) continue;
            const r: usize = lay.ratio;
            if (from % r != 0 or to % r != 0 or at % r != 0) return error.BadView;
            const n = at / r;
            try m.copySpan(cs.comp_codes[i], from / r, to / r, n, c.head_dim / 2);
            try m.copySpan(cs.comp_scales[i], from / r, to / r, n, c.head_dim / 16);
            if (lay.idx_wk != null) {
                try m.copySpan(cs.idx_codes[i], from / r, to / r, n, c.index_head_dim / 2);
                try m.copySpan(cs.idx_scales[i], from / r, to / r, n, c.index_head_dim / 32);
            }
        }
    }

    fn copySpan(m: *Model, plane: u64, from: usize, to: usize, n: usize, row: usize) !void {
        const d = m.ctx.d;
        try gpu.copyD2DAsync(d, m.stream.handle, plane + to * row, plane + from * row, n * row);
    }

    fn copyState(m: *Model, live: u64, kept: u64, bytes: usize, save: bool) !void {
        const d = m.ctx.d;
        const dst = if (save) kept else live;
        const src = if (save) live else kept;
        try gpu.copyD2DAsync(d, m.stream.handle, dst, src, bytes);
    }

    /// Each layer's gate_bias_vl (f32 [experts], the checkpoint's extra file) on the device: Gate.forward's bias at
    /// image-span positions.
    fn loadVisionBias(m: *Model, path: []const u8) !void {
        const core = @import("core");
        var f = try core.safetensors.File.open(m.gpa, m.io, path);
        defer f.close(m.io);
        var nb: [64]u8 = undefined;
        for (m.w.layers, 0..) |*lay, i| {
            const t = f.get(try std.fmt.bufPrint(&nb, "layers.{d}.ffn.gate.bias_vl", .{i})) orelse return error.MissingVisionBias;
            if (!t.is(.f32, &.{m.cfg.experts})) return error.BadVisionBias;
            const dst = try m.arena.take(t.bytes.len);
            const tmp = try m.gpa.dupe(u8, t.bytes); // (a copy out of the file mapping first: see vit.zig)
            defer m.gpa.free(tmp);
            try gpu.copyH2D(m.ctx.d, dst, tmp);
            lay.gate_b_vl = dst;
        }
    }

    /// A request's image rows at most (HIP: what its open reserved, Options.image_rows; CUDA grows its buffer instead).
    pub fn imageRowsCap(m: *const Model) ?usize {
        return if (gpu.backend == .hip) m.image_rows else null;
    }

    /// The filling prompt's image spans (absolute positions, in order) and their rows bf16 [tokens, hidden] from the
    /// host, after fillBegin and before its chunks.
    pub fn setImages(m: *Model, spans: []const prompt.Span, rows: []const u8) !void {
        if (rows.len > 0) {
            if (m.img_buf == null or m.img_buf.?.len < rows.len) {
                if (m.imageRowsCap() != null) return error.TooManyImageRows; // HIP never reallocates (both ranks alike)
                if (m.img_buf) |*b| b.free();
                m.img_buf = null;
                m.img_buf = try gpu.DeviceBuffer.alloc(m.ctx.d, rows.len);
            }
            // after the work already queued (it may read the previous prompt's rows), then a blocking copy: the
            // caller's rows may go once this returns
            try m.stream.synchronize();
            try gpu.copyH2D(m.ctx.d, m.img_buf.?.ptr, rows);
        }
        try m.setSpans(spans);
    }

    /// The filling prompt's image spans over the rows already in img_buf (a pass resumed after a cut-in; setImages).
    pub fn setSpans(m: *Model, spans: []const prompt.Span) !void {
        m.spans.clearRetainingCapacity();
        try m.spans.appendSlice(m.gpa, spans);
        m.ch.spans = m.spans.items;
        m.ch.img_rows = if (m.img_buf) |b| b.ptr else 0;
    }

    pub fn fillBegin(m: *Model, slot: usize, base: usize) !void {
        if (slot >= m.streams) return error.BadSlot;
        m.spans.clearRetainingCapacity();
        m.ch.spans = &.{};
        m.pre_engram = null;
        m.view = try m.caches.view(&m.eng, slot, base);
        for (m.rings, m.ring_view) |r, *v| v.* = r + slot * m.eng.ringBytes();
        if (m.loop) |lp| lp.setFillSlot(slot, m.rings, m.eng.ringBytes());
        m.fill_slot = slot;
        m.tail.cursor = .{};
        m.tail_next = if (m.tail_dump != null) 0 else null;
    }

    /// The prompt's chunk of n rows from position `start` (seq: the stream's ids through the chunk's end) through every
    /// layer with the served bounded replay (replay = the prompt's length - the window: an encoder-only chunk stops at
    /// the decoder's first layer). A chunk that reaches the head leaves the logits of its last row in ch.head_g and,
    /// drafting, its DSpark taps absorbed into the slot's drafter rings. True when it reached the head. pre_read: rank
    /// 0's preRead for this chunk, which its frame carries to every rank (it orders a split chunk's Engram gathers).
    pub fn fillChunk(m: *Model, seq: []const i32, start: usize, n: usize, replay: usize, pre_read: bool) !bool {
        if (n == 0 or n > m.prefill_chunk or seq.len != start + n) return error.BadChunk;
        try m.coll.configureProducerPoll(n);
        m.selectVariant(m.slot_edits[m.fill_slot]);
        const saved_aux = m.eng.t.aux;
        if (gpu.backend == .hip) m.eng.t.aux = &m.prompt_aux;
        defer m.eng.t.aux = saved_aux;
        m.fill_replay = replay;
        if (inline_keep) try m.prepareCuts(start, start + n, replay);
        if (m.split_min > 0) {
            const s = splitAt(n, replay -| start, m.ch.cap, m.ch2.?.cap) orelse 0;
            if (s >= m.split_min or n > m.ch.cap) {
                if (s == 0) return error.ChunkTooLong;
                if (m.ptimer == null and m.split_zip) return m.fillSplit(seq, start, n, s, replay, pre_read);
                // a profile times the halves one after the other, each with fillChunk's phases (and without the zip
                // they run so, for comparing its results)
                _ = try m.fillWhole(seq[0 .. start + s], start, s, replay);
                return m.fillWhole(seq, start + s, n - s, replay);
            }
        }
        return m.fillWhole(seq, start, n, replay);
    }

    /// One layer pass over two fresh text prompts. The caller owns distinct live slots and extents.
    /// A's last-row logits are in ch.head_b, B's are in ch.head_g.
    pub fn fillMerged(m: *Model, a: []const i32, b: []const i32, slot_a: usize, base_a: usize, slot_b: usize, base_b: usize) !void {
        if (!m.prompt_batch) return error.NeedsPromptBatch;
        const e = &m.eng;
        const c = e.c;
        const ch = &m.ch;
        const n = a.len;
        if (n == 0 or b.len != n or n > @min(c.window, prompt.batch_max_rows) or 2 * n > ch.cap or n > m.caches.cap) return error.BadChunk;
        if (slot_a == slot_b or slot_a >= m.streams or slot_b >= m.streams) return error.BadSlot;
        if (m.slot_edits[slot_a] != m.slot_edits[slot_b]) return error.MixedVariant;
        m.selectVariant(m.slot_edits[slot_a]);
        const gap = @max(base_a, base_b) - @min(base_a, base_b);
        if (gap < n or @max(base_a, base_b) > m.caches.cap -| n) return error.BadView;
        for ([_][]const i32{ a, b }, 0..) |seq, i| for (seq, m.ids64[i * n ..][0..n]) |id, *out| {
            if (id < 0 or @as(u32, @intCast(id)) >= c.vocab or c.image_token == @as(u32, @intCast(id))) return error.MergeNeedsText;
            out.* = id;
        };
        const views = [2]prompt.Caches{ try m.caches.view(e, slot_a, base_a), try m.caches.view(e, slot_b, base_b) };

        m.joinAhead(); // no single-sequence reader may own the AIO lane while this pair reads
        const saved_aux = e.t.aux;
        e.t.aux = &m.prompt_aux;
        defer e.t.aux = saved_aux;
        const saved_spans = ch.spans;
        ch.spans = &.{};
        defer ch.spans = saved_spans;
        // These short prompts have no interior keep cut. Don't patch the state of a paused long prompt.
        const saved_cuts = e.cuts;
        for (&e.cuts) |*cut| cut.at = 0;
        defer e.cuts = saved_cuts;

        try prompt.beginMerged(e, ch, m.ids64[0 .. 2 * n], n, m.host_pos);
        var seg = ch.*;
        seg.n = n;
        seg.ga = m.pair_gather;
        seg.gm = m.pair_gather;
        const slots = [2]usize{ slot_a, slot_b };
        var shared: [2]prompt.Shared = .{ .{}, .{} };
        for (e.w.layers, 0..) |lay, li| {
            const kv_done = li == c.layers / 2;
            if (kv_done) {
                // As in fillWhole's replay=0, post/mix once here to make the decoder's initial keys,
                // then do its normal attention mix below. Only the compressor is segment-local.
                try prompt.attnMixes(e, ch, li);
                for (&views, &shared, 0..) |*cs, *sh, i| {
                    prompt.placeSegment(e, ch, &seg, i);
                    try prompt.replayKeys(e, &seg, cs, sh, li);
                }
            }
            if (lay.engram_wkv != null) try prompt.engramApplyMerged(e, ch, if (m.eh) |*eh| eh else return error.NoEngramTables, li, a, b);
            try prompt.attnMixes(e, ch, li);
            if (m.dr != null and !e.base_view) if (std.mem.indexOfScalar(u16, c.dspark_taps.slice(), @intCast(li))) |j| try prompt.tap(e, ch, j);
            for (&views, &shared, slots, 0..) |*cs, *sh, slot, i| {
                prompt.placeSegment(e, ch, &seg, i);
                try prompt.attention(e, &seg, cs, sh, li, m.rings[li] + slot * e.ringBytes(), 0, kv_done);
                try prompt.gather(e, &seg, seg.attnOut(e), seg.ga, .at(.prompt_attn, li));
                try prompt.placeGather(e, n, i, seg.ga, ch.ga);
            }
            try prompt.ffnMixes(e, ch, li);
            for (0..2) |i| {
                prompt.placeSegment(e, ch, &seg, i);
                try prompt.moe(e, &seg, li);
                try prompt.gather(e, &seg, seg.moeOut(e), seg.gm, .at(.prompt_moe, li));
                try prompt.placeGather(e, n, i, seg.gm, ch.gm);
            }
            prompt.endLayer(ch);
        }
        ch.syncUploadKeys(&seg); // one cache tracks the same device tables for both equal segment shapes
        try prompt.headAt(e, ch, n - 1);
        try gpu.copyD2DAsync(e.d, e.s.handle, ch.head_b, ch.head_g, e.world * e.w.head.n * 4);
        try prompt.headAt(e, ch, 2 * n - 1);
        if (!e.base_view and m.dr != null) {
            const dr = &m.dr.?;
            const dw = c.hidden;
            for (slots, 0..) |slot, i| {
                for (0..c.dspark_taps.slice().len) |j| {
                    try e.ops.copyRows(e.s, prompt.tapRows(e, ch, j) + i * n * dw * 2, dw * 2, dr.at + j * dw * 2, dr.taps_w * 2, dw * 2, n);
                }
                try dr.absorb(e, ch, &m.dpool.?, slot, dr.at, n, 0);
            }
        }
    }

    /// Where fillSplit cuts a chunk of n rows whose first `enc` rows are before the replay cut: near n / 2, the first
    /// half encoder-only (<= enc) and each half within its chunk's rows; on a multiple of 128 rows (the window) when
    /// one fits, else of 4 (the compressor's ratio; even, so the second half's cut keeps its parity and the positions
    /// view after it stays 16-byte aligned). Null when no cut fits.
    fn splitAt(n: usize, enc: usize, cap_a: usize, cap_b: usize) ?usize {
        const hi = @min(enc, cap_a);
        const lo = n -| cap_b;
        const mid = @min(n / 2, hi);
        if (mid / 128 * 128 >= lo and mid / 128 * 128 > 0) return mid / 128 * 128;
        if (mid / 4 * 4 >= lo and mid / 4 * 4 > 0) return mid / 4 * 4;
        const up = (lo + 3) / 4 * 4;
        return if (up > 0 and up <= hi) up else null;
    }

    /// fillChunk on one Chunk (m.ch), every gather in place.
    // P14 and the inline disk cuts end at the L20 replay boundary. Nothing
    // past that cut can appear in a reusable prefix. Both the split and whole
    // final chunk rebuild all recurrent rings from the same bounded suffix.
    fn fillRecurrent(m: *Model, lp: *loop_mod.State, ch: *prompt.Chunk, shared: *prompt.Shared, floor: usize) !void {
        const e = &m.eng;
        const c = e.c;
        const n = ch.n;
        if (n > lp.ch_cap) return error.ChunkTooLong;
        const row_h = c.hc * c.hidden * 2;
        const row_p = c.hc * 4;
        try postBoundary(e, ch);
        try e.ops.copyRows(e.s, ch.h, row_h, lp.ch_anchor_h, row_h, row_h, n);
        try e.ops.copyRows(e.s, ch.pre, row_p, lp.ch_anchor_pre, row_p, row_p, n);
        for (0..lp.cfg.depth) |pass_index| {
            if (pass_index != 0) {
                try lp.applyWorkspaceEntry(e, pass_index, lp.ch_anchor_h, ch.h, ch.h_alt, n);
                std.mem.swap(u64, &ch.h, &ch.h_alt);
                try e.ops.copyRows(e.s, lp.ch_anchor_pre, row_p, ch.pre, row_p, row_p, n);
            }
            const rings = lp.ringViewForPass(m.ring_view, pass_index);
            for (lp.core_start..lp.core_end) |li| {
                try m.loopLayer(ch, shared, floor, li, rings[li], lp.coreLoraActive(pass_index));
            }
            try postBoundary(e, ch);
            if (pass_index == 0 and lp.cfg.omega != 0) {
                try e.ops.copyRows(e.s, ch.h, row_h, lp.ch_s_prev, row_h, row_h, n);
            }
        }
        if (lp.cfg.omega != 0) {
            try lp.applyLoopCd(e, ch.h, lp.ch_s_prev, ch.h_alt, n);
            std.mem.swap(u64, &ch.h, &ch.h_alt);
        }
        for (lp.core_end..c.layers) |li| {
            try m.loopLayer(ch, shared, floor, li, m.ring_view[li], lp.codaLoraActiveForLayer(li));
        }
    }

    fn postBoundary(e: *const prompt.Engine, ch: *prompt.Chunk) !void {
        if (!ch.pending) return;
        try tri_basic.hcPost(e.t, ch.gm, ch.h, ch.post, ch.comb, ch.h, e.world, ch.n, e.c.hidden);
        ch.pending = false;
    }

    fn loopLayer(m: *Model, ch: *prompt.Chunk, shared: *prompt.Shared, floor: usize, li: usize, ring_ptr: u64, lora: bool) !void {
        const e = &m.eng;
        try prompt.attnMixes(e, ch, li);
        // U52: taps see the same fused post as stock, not a separately rounded post.
        if (m.dr != null) if (std.mem.indexOfScalar(u16, e.c.dspark_taps.slice(), @intCast(li))) |j| try prompt.tap(e, ch, j);
        try prompt.attentionLoop(e, ch, &m.view, shared, li, ring_ptr, floor, false, lora);
        try prompt.gather(e, ch, ch.attnOut(e), ch.ga, .at(.prompt_attn, li));
        try prompt.ffnMixes(e, ch, li);
        try prompt.moeLoop(e, ch, li, lora);
        try prompt.gather(e, ch, ch.moeOut(e), ch.gm, .at(.prompt_moe, li));
        prompt.endLayer(ch);
    }

    fn fillWhole(m: *Model, seq: []const i32, start: usize, n: usize, replay: usize) !bool {
        m.pre_engram = null;
        const e = &m.eng;
        const c = e.c;
        const ch = &m.ch;
        // an image position's id is negative in the sequence (its n-grams dead for Engram): its embedding's id is the
        // image token's, which its span row then replaces
        const image_id: i64 = if (c.image_token) |t| t else 0;
        for (0..n) |j| m.ids64[j] = if (seq[start + j] < 0) image_id else seq[start + j];
        var shared: prompt.Shared = .{};
        const pt = m.ptimer;
        if (pt) |t| try t.mark(m.stream, .start);
        try prompt.begin(e, ch, m.ids64[0..n], start, m.host_pos);
        if (ch.spans.len > 0) try prompt.embedSpans(e, ch);
        if (pt) |t| try t.mark(m.stream, .embed);
        const taps = m.dr != null and !e.base_view;
        var floor: usize = 0;
        var kv_done: ?usize = null;
        // Engram rows read ahead on a thread while the GPU runs the layers before them (the served reader pool's
        // overlap): continuous 3-slot ring when available, else single-chunk read-ahead thread.
        var ahead: ?std.Thread = m.ahead;
        m.ahead = null;
        m.ahead_planned = false;
        defer if (ahead) |th| m.joinEngram(th);
        var ring_active = false;
        if (m.eh) |*eh| {
            if (m.eprefetch) |r| {
                if (ahead) |th| {
                    m.joinEngram(th);
                    ahead = null;
                }
                if (m.fill_seq.len >= start + n and m.fill_seq.ptr == seq.ptr) {
                    r.ensureStarted(eh, c, prompt.engramPrefetchRead, m.fill_seq, start, n, replay) catch {
                        r.stop();
                    };
                    ring_active = r.hasSubchunk(start, n);
                    if (ring_active) m.ahead_planned = (start + n < m.fill_seq.len);
                } else {
                    r.stop();
                }
            }
            if (!ring_active) {
                if (ahead != null) eh.cur = eh.planned;
                if (ahead != null and (eh.sets[eh.cur].start != start or eh.sets[eh.cur].n != n)) {
                    m.joinEngram(ahead.?);
                    ahead = null;
                }
                if (ahead == null) {
                    eh.sets[eh.cur].start = start;
                    eh.sets[eh.cur].n = n;
                    eh.sets[eh.cur].ready = .{ false, false };
                    eh.sets[eh.cur].err = null;
                    ahead = std.Thread.spawn(.{}, prompt.engramReadAhead, .{ eh, c, seq, start, n, @as(usize, 0), eh.cur }) catch null;
                }
            }
        }
        for (0..c.layers) |li| {
            if (m.fill_loop and li == m.loop.?.core_start) {
                try m.fillRecurrent(m.loop.?, ch, &shared, floor);
                break;
            }
            if (li == c.layers / 2) {
                if (!try prompt.replayCut(e, ch, &m.view, &shared, li, replay, m.host_pos)) {
                    // encoder-only: no synchronize either (as at the chunk's end below), so the next chunk's host steps
                    // run while this one's last layers do; the profile alone waits
                    if (pt) |t| {
                        try m.stream.synchronize();
                        try t.finish();
                    }
                    return false;
                }
                floor = replay;
                kv_done = li;
            }
            if (e.w.layers[li].engram_wkv != null) {
                const eh = if (m.eh) |*x| x else return error.NoEngramTables;
                if (ahead) |th| {
                    m.joinEngram(th);
                    ahead = null;
                }
                if (eh.sets[eh.cur].err) |err| return err;
                try prompt.engramApply(e, ch, eh, li, seq);
                if (!ring_active) try m.engramAheadNext(li, seq, start, n, &ahead);
                if (pt) |t| try t.mark(m.stream, .engram);
            }
            try prompt.attnMixes(e, ch, li);
            // a DSpark tap reads the streams after the layer's Engram (_forward_k's order), once the mixes have posted
            // the pending MoE gather into them, as a round takes it: the prompt's arithmetic is then the same whether or
            // not the drafter is loaded (a tap before the mixes posted on its own, which the fused mixes do not match bit
            // for bit, U52)
            if (taps) if (std.mem.indexOfScalar(u16, c.dspark_taps.slice(), @intCast(li))) |j| try prompt.tap(e, ch, j);
            if (pt) |t| try t.mark(m.stream, .mix_attn);
            try prompt.attention(e, ch, &m.view, &shared, li, m.ring_view[li], floor, kv_done != null and kv_done.? == li);
            if (pt) |t| try t.mark(m.stream, .attn);
            try prompt.gather(e, ch, ch.attnOut(e), ch.ga, .at(.prompt_attn, li));
            if (pt) |t| try t.mark(m.stream, .gather_a);
            try prompt.ffnMixes(e, ch, li);
            if (pt) |t| try t.mark(m.stream, .mix_ffn);
            try prompt.moe(e, ch, li);
            if (pt) |t| try t.mark(m.stream, .moe);
            try prompt.gather(e, ch, ch.moeOut(e), ch.gm, .at(.prompt_moe, li));
            if (pt) |t| try t.mark(m.stream, .gather_m);
            prompt.endLayer(ch);
        }
        try m.dumpWindow(ch, seq);
        try prompt.head(e, ch);
        if (pt) |t| try t.mark(m.stream, .head);
        if (taps) {
            const dr = &m.dr.?;
            // its taps (the tap layers side by side) into the slot's drafter rings
            const dw = c.hidden;
            for (0..c.dspark_taps.slice().len) |j| try e.ops.copyRows(e.s, prompt.tapRows(e, ch, j), dw * 2, dr.at + j * dw * 2, dr.taps_w * 2, dw * 2, ch.n);
            try dr.absorb(e, ch, &m.dpool.?, m.fill_slot, dr.at, ch.n, ch.start);
        }
        // no synchronize: the next chunk's host steps (its first Engram layer's hashing, table reads and decode, ~0.14 s
        // at 2,048 rows) run while this chunk's kernels do; readers of the results (the prompt's logits) synchronize.
        // The profile (--profile 2) times a chunk to its end, so it alone waits.
        if (pt) |t| {
            try m.stream.synchronize();
            try t.finish();
        }
        return true;
    }

    /// fillSplit, once both halves' Engram rows of layer li are uploaded: the next Engram layer's rows, or the next
    /// chunk's, may be read now (on a thread).
    fn engramAheadNext(m: *Model, li: usize, seq: []const i32, start: usize, n: usize, ahead: *?std.Thread) !void {
        const c = m.eng.c;
        const eh = &m.eh.?;
        const j = std.mem.indexOfScalar(u16, c.engram_layers.slice(), @intCast(li)).?;
        const ne = @min(2, c.engram_layers.slice().len);
        const more = m.fill_seq.len > start + n and m.fill_seq.ptr == seq.ptr;
        if (j + 1 < ne) {
            if (!eh.sets[eh.cur].ready[j + 1]) {
                ahead.* = std.Thread.spawn(.{}, prompt.engramReadAhead, .{ eh, c, seq, start, n, j + 1, eh.cur }) catch null;
            } else if (eh.early and more and !m.ahead_planned) m.planNext(eh, start, n); // (this chunk's rows are all in hand)
        } else if (more and !m.ahead_planned) m.planNext(eh, start, n);
    }

    /// The next chunk's rows of both Engram layers, read on a thread while this chunk's layers run: into the set in
    /// hand, which this chunk is done with (its last Engram layer has its rows), or with TF_DS_ENGRAM_EARLY into the
    /// other one. No reader of this chunk's runs then (the callers joined it), so the pool has one gather at a time.
    fn planNext(m: *Model, eh: *prompt.EngramHost, start: usize, n: usize) void {
        const nn = chunkLen(start + n, m.fill_seq.len, m.fill_replay);
        const si = if (eh.early) 1 - eh.cur else eh.cur;
        const st = &eh.sets[si];
        st.start = start + n;
        st.n = nn;
        st.ready = .{ false, false };
        st.err = null;
        eh.planned = si;
        m.ahead_planned = true;
        m.ahead = std.Thread.spawn(.{}, prompt.engramReadAheadAll, .{ eh, m.eng.c, m.fill_seq[0 .. start + n + nn], start + n, nn, si }) catch null;
    }

    /// A chunk as two halves zipped layer by layer (TF_DS_PREFILL_SPLIT): rows [start, start + s) in m.ch, always
    /// encoder-only (s <= replay - start), and [start + s, start + n) in m.ch2. Every step of a half (its Engram rows,
    /// its gate and attention, its FFN) is followed by the other half's previous gather's end and its own gather's begin
    /// (coll.Coll.gatherBegin / gatherEnd), so each gather moves while the GPU runs the other half's next step; the
    /// steps of a layer run A then B, which keeps the caches' and rings' order. At the replay cut the first half stops
    /// and the second runs on alone as fillWhole does. The rows are fillWhole's (as two chunks of s and n - s rows).
    fn fillSplit(m: *Model, seq: []const i32, start: usize, n: usize, s: usize, replay: usize, pre_read: bool) !bool {
        const e = &m.eng;
        const c = e.c;
        const trace = m.zip_trace.take(m.rank, m.fill_slot, start, n, s, replay);
        const capture = m.tail_next == start and n == 4096 and s == 2048 and start + n <= replay and m.ch.spans.len == 0;
        m.tail_next = if (capture) start + n else null;
        if (trace) |r| try r.stamp(e.s, .begin);
        const hs = [2]*prompt.Chunk{ &m.ch, &m.ch2.? };
        const image_id: i64 = if (c.image_token) |t| t else 0;
        for (0..n) |j| m.ids64[j] = if (seq[start + j] < 0) image_id else seq[start + j];
        hs[1].spans = hs[0].spans;
        hs[1].img_rows = hs[0].img_rows;
        try prompt.begin(e, hs[0], m.ids64[0..s], start, m.host_pos[0..s]);
        try prompt.begin(e, hs[1], m.ids64[s..n], start + s, m.host_pos[s..n]);
        for (hs) |ch| if (ch.spans.len > 0) try prompt.embedSpans(e, ch);
        var sh: [2]prompt.Shared = .{ .{}, .{} };
        const taps = m.dr != null and !e.base_view;
        // the whole chunk's Engram rows read ahead as fillWhole reads them; each half takes its rows out of them
        // (pre_read, rank 0's preRead from the frame: the chunk before planned them, so they are likely read by now; it
        // moves the first Engram layer's gathers a layer early, so every rank takes rank 0's, never its own)
        m.ahead_planned = false;
        var ahead: ?std.Thread = m.ahead;
        m.ahead = null;
        defer if (ahead) |th| m.joinEngram(th);
        var ring_active = false;
        if (m.eh) |*eh| {
            if (m.eprefetch) |r| {
                if (ahead) |th| {
                    m.joinEngram(th);
                    ahead = null;
                }
                if (m.fill_seq.len >= start + n and m.fill_seq.ptr == seq.ptr) {
                    r.ensureStarted(eh, c, prompt.engramPrefetchRead, m.fill_seq, start, n, replay) catch {
                        r.stop();
                    };
                    ring_active = r.hasSubchunk(start, n);
                    if (ring_active) m.ahead_planned = (start + n < m.fill_seq.len);
                } else {
                    r.stop();
                }
            }
            if (!ring_active) {
                if (ahead != null) eh.cur = eh.planned;
                if (ahead != null and (eh.sets[eh.cur].start != start or eh.sets[eh.cur].n != n)) {
                    m.joinEngram(ahead.?);
                    ahead = null;
                }
                if (ahead == null) {
                    eh.sets[eh.cur].start = start;
                    eh.sets[eh.cur].n = n;
                    eh.sets[eh.cur].ready = .{ false, false };
                    eh.sets[eh.cur].err = null;
                    ahead = std.Thread.spawn(.{}, prompt.engramReadAhead, .{ eh, c, seq, start, n, @as(usize, 0), eh.cur }) catch null;
                }
            }
        }
        // Primary pending hidden gather (`pend`) plus per-half side Engram gathers (`pend_e[0..2]`).
        // With inflight=3, a side Engram gather stays live across attention/MoE and is drained only right before
        // engramSum or engramGate reads its destination buffer (or before queuing another gather for the same half).
        const Unpack = prompt_tiles.Unpack;
        var pend: ?coll.Coll.Pending = null;
        var pend_e: [2]?coll.Coll.Pending = .{ null, null };
        var pend_unpack: ?Unpack = null;
        const Zip = struct {
            fn beforeRows(mm: *Model, eh: *prompt.EngramHost, ch: *const prompt.Chunk, li: usize, p: *?coll.Coll.Pending, u: *?Unpack) !void {
                if (!mm.e2_gather or !mm.tail.running) return;
                const ring = eh.prefetch orelse return;
                const layer = std.mem.indexOfScalar(u16, mm.eng.c.engram_layers.slice(), @intCast(li)) orelse return;
                if (try drainForRows(ring, p, mm.eng.comm, mm.eng.s, ch.start, ch.n, layer)) {
                    try prompt_tiles.flushUnpack(&mm.eng, u);
                    if (!mm.e2_logged or mm.front_spans) std.log.info("E2 gather start={d} layer={d} rows={d}", .{ ch.start, li, ch.n });
                    mm.e2_logged = true;
                }
            }
            fn flush(en: *const prompt.Engine, p: *?coll.Coll.Pending, u: *?Unpack) !void {
                if (p.*) |q| {
                    try en.comm.gatherEnd(q, en.s);
                    p.* = null;
                }
                try prompt_tiles.flushUnpack(en, u);
            }
            fn flushHalfSide(en: *const prompt.Engine, pe: *[2]?coll.Coll.Pending, hi: usize) !void {
                if (pe[hi]) |qe| {
                    try en.comm.gatherEnd(qe, en.s);
                    pe[hi] = null;
                }
            }
            fn flushAllSide(en: *const prompt.Engine, pe: *[2]?coll.Coll.Pending) !void {
                for (0..2) |hi| try flushHalfSide(en, pe, hi);
            }
            fn flushAll(en: *const prompt.Engine, p: *?coll.Coll.Pending, pe: *[2]?coll.Coll.Pending, u: *?Unpack) !void {
                try flush(en, p, u);
                try flushAllSide(en, pe);
            }
            fn queueSide(en: *const prompt.Engine, p: *?coll.Coll.Pending, pe: *[2]?coll.Coll.Pending, hi: usize, u: *?Unpack, site: coll.Site, x: prompt.EngramXchg) !void {
                // Only this half's previous Engram gather shares its buffer; the other half's ekg is disjoint.
                try flushHalfSide(en, pe, hi);
                if (p.*) |q| {
                    if (en.comm.canQueue(q, site.phase, x.send, x.recv, x.count, x.dtype, en.s)) {
                        pe[hi] = try en.comm.gatherBegin(site, x.send, x.recv, x.count, x.dtype, en.s);
                        return;
                    }
                } else {
                    const other = pe[1 - hi];
                    if (other == null or en.comm.canQueue(other.?, site.phase, x.send, x.recv, x.count, x.dtype, en.s)) {
                        pe[hi] = try en.comm.gatherBegin(site, x.send, x.recv, x.count, x.dtype, en.s);
                        return;
                    }
                }
                // Capacity or non-bulk fallback: drain older pending gathers, then start this side Engram gather.
                try flushAll(en, p, pe, u);
                pe[hi] = try en.comm.gatherBegin(site, x.send, x.recv, x.count, x.dtype, en.s);
            }
            fn next(en: *const prompt.Engine, p: *?coll.Coll.Pending, pe: *[2]?coll.Coll.Pending, u: *?Unpack, site: coll.Site, src: u64, dst: u64, count: usize, dtype: coll.DType) !void {
                // Disjoint DMA tickets overlap whenever bulk queue has a free slot; only drain side Engram if capacity is full.
                if (p.*) |q| {
                    if (en.comm.canQueue(q, site.phase, src, dst, count, dtype, en.s)) {
                        const next_pending = try en.comm.gatherBegin(site, src, dst, count, dtype, en.s);
                        try en.comm.gatherEnd(q, en.s);
                        try prompt_tiles.flushUnpack(en, u);
                        p.* = next_pending;
                        return;
                    }
                }
                try flush(en, p, u);
                if (pe[0] != null or pe[1] != null) {
                    const ref = pe[0] orelse pe[1].?;
                    if (!en.comm.canQueue(ref, site.phase, src, dst, count, dtype, en.s)) {
                        try flushAllSide(en, pe);
                    }
                }
                p.* = try en.comm.gatherBegin(site, src, dst, count, dtype, en.s);
            }
            fn nextHidden(en: *const prompt.Engine, ch: *const prompt.Chunk, p: *?coll.Coll.Pending, pe: *[2]?coll.Coll.Pending, u: *?Unpack, site: coll.Site, src: u64, dst: u64) !void {
                const count = ch.n * en.c.hidden;
                try next(en, p, pe, u, site, src, dst, count, .f32);
            }
            fn hasSide(pe: [2]?coll.Coll.Pending) bool {
                return pe[0] != null or pe[1] != null;
            }
            fn sideCount(pe: [2]?coll.Coll.Pending) usize {
                return @as(usize, @intFromBool(pe[0] != null)) + @as(usize, @intFromBool(pe[1] != null));
            }
        };
        const cut = c.layers / 2;
        var tq: [2]u64 = .{ 0, 0 }; // a profile's Engram clocks (engramRows to engramGate)
        const halves = prompt.engramHalves(e); // the Engram exchange in two column-half gathers (TP2 on HIP)
        const engram_pipe = halves and e.comm.directBuffers() and m.engram_pipe;
        const EarlyEngram = struct {
            // halves: a half's Engram rows of layer li (the next layer's: they depend on the tokens only) uploaded and
            // projected, then its phase-0 gather begun (the step before's gather ends); the pending MoE post waits for
            // layer li itself
            fn rows(mm: *Model, eh: *prompt.EngramHost, ahead_: *?std.Thread, ch: *prompt.Chunk, li: usize, sq: []const i32, t: *u64, p: *?coll.Coll.Pending, pe: *[2]?coll.Coll.Pending, u: *?Unpack) !void {
                const en = &mm.eng;
                if (ahead_.*) |th| {
                    mm.joinEngram(th);
                    ahead_.* = null;
                }
                if (eh.sets[eh.cur].err) |err| return err;
                try Zip.beforeRows(mm, eh, ch, li, p, u);
                t.* = try prompt.engramRows(en, ch, eh, li, sq, true, false);
                const x = prompt.engramXchg(en, ch, li, 0);
                try Zip.next(en, p, pe, u, .at(.prompt_engram, li), x.send, x.recv, x.count, x.dtype);
            }
            fn rowsSide(mm: *Model, eh: *prompt.EngramHost, ahead_: *?std.Thread, ch: *prompt.Chunk, hi: usize, li: usize, sq: []const i32, t: *u64, p: *?coll.Coll.Pending, pe: *[2]?coll.Coll.Pending, u: *?Unpack) !void {
                const en = &mm.eng;
                if (ahead_.*) |th| {
                    mm.joinEngram(th);
                    ahead_.* = null;
                }
                if (eh.sets[eh.cur].err) |err| return err;
                try Zip.beforeRows(mm, eh, ch, li, p, u);
                t.* = try prompt.engramRows(en, ch, eh, li, sq, true, false);
                const x = prompt.engramXchg(en, ch, li, 0);
                try Zip.queueSide(en, p, pe, hi, u, .at(.prompt_engram, li), x);
            }
        };
        var early_rows: usize = std.math.maxInt(usize); // legacy early-rows tracker (when !engram_pipe)
        var pipe_phase0_done: usize = std.math.maxInt(usize); // Engram layer whose phase-0 gathers were queued early
        var pipe_phase1_done: usize = std.math.maxInt(usize); // Engram layer whose phase-1 gathers were queued early
        const stop: usize = if (m.tail.running) m.tail.from else cut;
        for (0..stop) |li| {
            const lay = e.w.layers[li];
            // Overlap phase-0 and phase-1 Engram gathers in side tickets alongside hidden gathers.
            const pipe_rows_at_0 = engram_pipe and li == 0 and pre_read and cut > 1 and e.w.layers[1].engram_wkv != null;
            const pipe_rows_at_moe = engram_pipe and li + 2 < cut and e.w.layers[li + 2].engram_wkv != null and
                (pre_read or li + 2 != c.engram_layers.slice()[0]);
            const early = !engram_pipe and halves and li + 1 < cut and e.w.layers[li + 1].engram_wkv != null and
                (pre_read or li + 1 != c.engram_layers.slice()[0]);
            if (lay.engram_wkv) |ew| {
                if (pipe_phase1_done != li) {
                    const eh = if (m.eh) |*x| x else return error.NoEngramTables;
                    if (early_rows != li and pipe_phase0_done != li) {
                        if (ahead) |th| {
                            m.joinEngram(th);
                            ahead = null;
                        }
                        if (eh.sets[eh.cur].err) |err| return err;
                        const pre_hit = if (m.pre_engram) |pe| (halves and pe.seq_ptr == seq.ptr and pe.start == start and pe.n == n and pe.s == s and pe.li == li) else false;
                        const pre_tq = if (pre_hit) m.pre_engram.?.tq else .{ 0, 0 };
                        if (pre_hit) m.pre_engram = null;
                        for (hs, &tq, 0..) |ch, *t, hi| {
                            if (pre_hit) {
                                try prompt.engramPost(e, ch);
                                t.* = pre_tq[hi];
                            } else {
                                try Zip.beforeRows(m, eh, ch, li, &pend, &pend_unpack);
                                t.* = try prompt.engramRows(e, ch, eh, li, seq, halves, true);
                            }
                            if (halves) {
                                const x = prompt.engramXchg(e, ch, li, 0);
                                try Zip.next(e, &pend, &pend_e, &pend_unpack, .at(.prompt_engram, li), x.send, x.recv, x.count, x.dtype);
                            } else try Zip.next(e, &pend, &pend_e, &pend_unpack, .at(.prompt_engram, li), ch.engramOut(e, ew.n), ch.ekg, ch.n * ew.n, .f32);
                        }
                        if (!ring_active) try m.engramAheadNext(li, seq, start, n, &ahead);
                    }
                    // halves: each half's bf16 sums once its phase-0 gather has ended, then their gather
                    if (halves) for (hs, 0..) |ch, hi| {
                        try Zip.flushHalfSide(e, &pend_e, hi);
                        try prompt.engramSum(e, ch, li);
                        const x = prompt.engramXchg(e, ch, li, 1);
                        try Zip.next(e, &pend, &pend_e, &pend_unpack, .at(.prompt_engram, li), x.send, x.recv, x.count, x.dtype);
                    };
                }
            }
            const pre_l1 = pipe_rows_at_0 and if (m.pre_engram) |pe| (pe.seq_ptr == seq.ptr and pe.start == start and pe.n == n and pe.s == s and pe.li == 1) else false;
            const pre_l1_tq = if (pre_l1) m.pre_engram.?.tq else .{ 0, 0 };
            if (pipe_rows_at_0) m.pre_engram = null;
            for (hs, &sh, &tq, 0..) |ch, *shh, *t, hi| {
                if (pipe_rows_at_0) {
                    // Stagger hs[0] and hs[1] phase-0 L1 Engram across L0 halves so at most one L1 side ticket is active at a time.
                    if (pre_l1) {
                        t.* = pre_l1_tq[hi];
                        const x = prompt.engramXchg(e, ch, 1, 0);
                        try Zip.queueSide(e, &pend, &pend_e, hi, &pend_unpack, .at(.prompt_engram, 1), x);
                    } else {
                        const eh = if (m.eh) |*x| x else return error.NoEngramTables;
                        try EarlyEngram.rowsSide(m, eh, &ahead, ch, hi, 1, seq, t, &pend, &pend_e, &pend_unpack);
                    }
                    if (hi == 1) {
                        if (!ring_active) try m.engramAheadNext(1, seq, start, n, &ahead);
                        pipe_phase0_done = 1;
                    }
                }
                if (lay.engram_wkv != null) {
                    // Drain only this half's side Engram gather right before engramGate reads its buffer.
                    try Zip.flushHalfSide(e, &pend_e, hi);
                    if (halves) try prompt.engramPost(e, ch); // (the early rows left the pending MoE post for here)
                    try prompt.engramGate(e, ch, &m.eh.?, li, if (halves) .halves else .whole, t);
                }
                try prompt.attnMixes(e, ch, li);
                // Only the second half reaches the decoder; its taps may share the step-local scratch.
                if (taps and hi == 1) if (std.mem.indexOfScalar(u16, c.dspark_taps.slice(), @intCast(li))) |j| try prompt.tap(e, ch, j);
                if (capture and li == m.tail.from) try m.dumpTail(ch.start, "in", &.{
                    .{ ch.h, ch.n * 4 * 5120 * 2 },                                  .{ ch.pre, ch.n * 4 * 4 },                                      .{ ch.cidx, ch.n * 512 * 8 },
                    .{ m.view.comp_codes[14] + ch.start / 2 * 256, ch.n / 2 * 256 }, .{ m.view.comp_scales[14] + ch.start / 2 * 32, ch.n / 2 * 32 },
                });
                // Keep prompt_tiles enabled even when a side Engram ticket is in flight if the bulk queue can overlap them.
                const attn_tiled = blk: {
                    const split_idx = (try prompt.indexRowPlan(e, ch, li)) != null;
                    if (Zip.hasSide(pend_e) and split_idx) {
                        const ref = pend_e[0] orelse pend_e[1].?;
                        if (Zip.sideCount(pend_e) > 1 or (pend != null and !e.comm.canQueue(ref, .prompt_index, ch.cidx, ch.cidx, ch.n * 256, .i64, e.s))) {
                            try Zip.flushAllSide(e, &pend_e);
                        }
                    }
                    if (try prompt_tiles.attention(e, ch, &m.view, shh, li, m.ring_view[li], &pend, &pend_unpack)) break :blk true;
                    break :blk false;
                };
                if (!attn_tiled) {
                    if (Zip.hasSide(pend_e) and (try prompt.indexRowPlan(e, ch, li)) != null) {
                        // Drain side gathers only if queue cannot hold pend + side + prompt_index simultaneously.
                        const ref = pend_e[0] orelse pend_e[1].?;
                        if (Zip.sideCount(pend_e) > 1 or (pend != null and !e.comm.canQueue(ref, .prompt_index, ch.cidx, ch.cidx, ch.n * 256, .i64, e.s))) {
                            try Zip.flushAllSide(e, &pend_e);
                        }
                    }
                    try prompt.attentionPreparePending(e, ch, &m.view, shh, li, m.ring_view[li], 0, false, &pend);
                    if (pend == null) try prompt_tiles.flushUnpack(e, &pend_unpack);
                    const lay_a = e.w.layers[li];
                    if (prompt.two2d(e)) |t2| try t2.woB(e, ch, lay_a) else {
                        try prompt.attentionOutputRange(e, ch, li, 0, ch.n);
                        if (lay_a.wo_b_edit) |ed| try dense.edit(e.dk orelse return error.NoDenseKernels, e.s, ed, ch.attnOut(e), e.c.hidden, ch.attnOut(e), e.c.hidden, e.c.hidden, ch.n, false);
                    }
                    try Zip.nextHidden(e, ch, &pend, &pend_e, &pend_unpack, .at(.prompt_attn, li), ch.attnOut(e), ch.ga);
                }
                if (trace) |r| {
                    // A18's Zip.next completes B17; A18 compute overlaps that transfer.
                    if (li == 18) try r.stamp(e.s, if (ch == hs[0]) .b17 else .a18);
                    if (li == 19 and ch == hs[1]) try r.stamp(e.s, .a19);
                }
            }
            // Evaluated AFTER pipe_rows_at_0 so L1 pipelines phase-1 behind L0 MoE too.
            const pipe_sum_at_moe = engram_pipe and li + 1 < cut and e.w.layers[li + 1].engram_wkv != null and
                pipe_phase0_done == li + 1;
            if (early) {
                try EarlyEngram.rows(m, &m.eh.?, &ahead, hs[0], li + 1, seq, &tq[0], &pend, &pend_e, &pend_unpack);
                early_rows = li + 1;
            }
            for (hs, 0..) |ch, hi| {
                if (pipe_rows_at_moe) {
                    const eh = if (m.eh) |*x| x else return error.NoEngramTables;
                    try EarlyEngram.rowsSide(m, eh, &ahead, ch, hi, li + 2, seq, &tq[hi], &pend, &pend_e, &pend_unpack);
                    if (hi == 1) {
                        if (!ring_active) try m.engramAheadNext(li + 2, seq, start, n, &ahead);
                        pipe_phase0_done = li + 2;
                    }
                } else if (pipe_sum_at_moe) {
                    // Drain only this half's phase-0 gather immediately before engramSum reads ch.ekg.
                    try Zip.flushHalfSide(e, &pend_e, hi);
                    try prompt.engramSum(e, ch, li + 1);
                    const x = prompt.engramXchg(e, ch, li + 1, 1);
                    try Zip.queueSide(e, &pend, &pend_e, hi, &pend_unpack, .at(.prompt_engram, li + 1), x);
                    if (hi == 1) pipe_phase1_done = li + 1;
                }
                try prompt.ffnMixes(e, ch, li);
                if (try prompt_tiles.moe(e, ch, li, &pend, &pend_unpack)) {
                    // tiled moe queued gm and drained prior pend while keeping side Engram alive
                } else {
                    try prompt.moe(e, ch, li);
                    try Zip.nextHidden(e, ch, &pend, &pend_e, &pend_unpack, .at(.prompt_moe, li), ch.moeOut(e), ch.gm);
                }
                if (trace) |r| if (hi == 1) switch (li) {
                    17 => try r.stamp(e.s, .a17),
                    18 => try r.stamp(e.s, .m18),
                    19 => try r.stamp(e.s, .m19),
                    else => {},
                };
                prompt.endLayer(ch);
                if (early and hi == 0) {
                    try EarlyEngram.rows(m, &m.eh.?, &ahead, hs[1], li + 1, seq, &tq[1], &pend, &pend_e, &pend_unpack);
                    if (!ring_active) try m.engramAheadNext(li + 1, seq, start, n, &ahead);
                }
            }
        }
        if (m.tail.running) {
            // A17 is already complete, B17 is still pending. Fuse the post with
            // the normal mix on the producer, and send only h and carried pre.
            // The helper reconstructs the L18 mix without posting a second time.
            if (n != 4096 or s != 2048 or start + n > replay or sh[0].kv_layer != 14 or sh[1].kv_layer != 14 or
                sh[0].kk != 512 or sh[1].kk != 512) return error.OutOfStep;
            try prompt.attnMixes(e, hs[0], m.tail.from);
            try Zip.flushAll(e, &pend, &pend_e, &pend_unpack);
            try prompt.attnMixes(e, hs[1], m.tail.from);
            try m.tail.stage(m, hs, start);
            return false;
        }
        // A's cut (its layer-cut mixes and kv source: A's own gathered rows only) while B's last MoE gather moves
        const a_past = try prompt.replayCut(e, hs[0], &m.view, &sh[0], cut, replay, m.host_pos[0..s]);
        // Overlap next chunk's rank-local L1 engramRows (~10.6 ms GEMMs) with B's final L19 MoE RDMA gather!
        // Safe because replayCut(hs[1]) never reads or writes hs[0..1].ek / hs[0..1].ekg, and engramRows is rank-local.
        m.pre_engram = null;
        if (!a_past and engram_pipe and cut > 1 and e.w.layers[1].engram_wkv != null and
            hs[0].spans.len == 0 and m.fill_seq.ptr == seq.ptr and start + n < replay and
            start + n < m.fill_seq.len)
        {
            if (m.eh) |*eh| if (m.eprefetch) |ring| {
                const next_start = start + n;
                const next_n = @min(n, m.fill_seq.len - next_start);
                if (splitAt(next_n, replay -| next_start, hs[0].cap, hs[1].cap)) |next_s| {
                    if ((next_s >= m.split_min or next_n > hs[0].cap) and ring.isLayerReady(next_start, next_n, 0)) {
                        const save0_start = hs[0].start;
                        const save0_n = hs[0].n;
                        const save1_start = hs[1].start;
                        const save1_n = hs[1].n;
                        defer {
                            hs[0].start = save0_start;
                            hs[0].n = save0_n;
                            hs[1].start = save1_start;
                            hs[1].n = save1_n;
                        }
                        hs[0].start = next_start;
                        hs[0].n = next_s;
                        hs[1].start = next_start + next_s;
                        hs[1].n = next_n - next_s;
                        const next_seq = m.fill_seq[0 .. next_start + next_n];
                        const t0 = try prompt.engramRows(e, hs[0], eh, 1, next_seq, true, false);
                        const t1 = try prompt.engramRows(e, hs[1], eh, 1, next_seq, true, false);
                        m.pre_engram = .{ .seq_ptr = m.fill_seq.ptr, .start = next_start, .n = next_n, .s = next_s, .li = 1, .tq = .{ t0, t1 } };
                    }
                }
            };
        }
        try Zip.flushAll(e, &pend, &pend_e, &pend_unpack);
        if (a_past) return error.SplitPastReplay;
        const ch = hs[1];
        const past = try prompt.replayCut(e, ch, &m.view, &sh[1], cut, replay, m.host_pos[s..n]);
        if (trace) |r| try r.stamp(e.s, .kv20);
        if (capture) {
            // The disk cut at A's end and the full B boundary. No cache writes.
            for (hs, 0..) |half, i| {
                const rb = e.ringBytes();
                const rings = if (i == 0) e.cuts[0].buf else 0;
                // the helper's reply layout: the four L20 planes, then one ring per helper layer (from..19)
                var out: [4 + 20 - @import("tail_state.zig").min_from]TailPlane = undefined;
                out[0..4].* = .{
                    .{ m.view.comp_codes[20] + half.start * 256, half.n * 256 },
                    .{ m.view.comp_scales[20] + half.start * 32, half.n * 32 },
                    .{ m.view.idx_codes[20] + half.start * 64, half.n * 64 },
                    .{ m.view.idx_scales[20] + half.start * 4, half.n * 4 },
                };
                for (m.tail.from..20, 4..) |li, j| out[j] = .{ if (i == 0) rings + li * rb else m.ring_view[li], rb };
                try m.dumpTail(half.start, "out", out[0 .. 4 + 20 - m.tail.from]);
            }
        }
        if (!past) return false;
        for (cut..c.layers) |li| {
            if (m.fill_loop and li == m.loop.?.core_start) {
                try m.fillRecurrent(m.loop.?, ch, &sh[1], replay);
                break;
            }
            try prompt.attnMixes(e, ch, li);
            if (taps) if (std.mem.indexOfScalar(u16, c.dspark_taps.slice(), @intCast(li))) |j| try prompt.tap(e, ch, j); // (after the mixes, U52)
            try prompt.attention(e, ch, &m.view, &sh[1], li, m.ring_view[li], replay, li == cut);
            try prompt.gather(e, ch, ch.attnOut(e), ch.ga, .at(.prompt_attn, li));
            try prompt.ffnMixes(e, ch, li);
            try prompt.moe(e, ch, li);
            try prompt.gather(e, ch, ch.moeOut(e), ch.gm, .at(.prompt_moe, li));
            prompt.endLayer(ch);
        }
        try m.dumpWindow(ch, seq);
        try prompt.head(e, ch);
        // the prompt's logits where promptLogits reads them (shared on split chunks)
        if (m.ch.head_g != ch.head_g) try gpu.copyD2DAsync(e.d, e.s.handle, m.ch.head_g, ch.head_g, e.world * e.w.head.n * 4);
        if (taps) {
            const dr = &m.dr.?;
            const dw = c.hidden;
            for (0..c.dspark_taps.slice().len) |j| try e.ops.copyRows(e.s, prompt.tapRows(e, ch, j), dw * 2, dr.at + j * dw * 2, dr.taps_w * 2, dw * 2, ch.n);
            try dr.absorb(e, ch, &m.dpool.?, m.fill_slot, dr.at, ch.n, ch.start);
        }
        return true;
    }

    // Diagnostic replay only, never for scored runs. Capture one synthetic cold
    // request in a fresh private directory. No file is read by a serving rank.
    const TailPlane = struct { u64, usize };
    fn dumpTail(m: *Model, start: usize, kind: []const u8, planes: []const TailPlane) !void {
        var size: usize = 0;
        for (planes) |plane| size += plane[1];
        const bytes = try m.gpa.alloc(u8, size);
        defer m.gpa.free(bytes);
        try m.stream.synchronize();
        var off: usize = 0;
        for (planes) |plane| {
            try gpu.copyD2H(m.ctx.d, bytes[off..][0..plane[1]], plane[0]);
            off += plane[1];
        }
        var name: [512]u8 = undefined;
        const path = try std.fmt.bufPrint(&name, "{s}/{d}.{s}", .{ m.tail_dump.?, start, kind });
        try std.Io.Dir.cwd().writeFile(m.io, .{ .sub_path = path, .data = bytes });
    }

    /// TF_DS_WINDOW_LOGITS=DIR: before the head, every row the chunk took through the decoder (the replay window) gets
    /// its logits, 16 rows at a time as a round's head (a collective: every rank runs it); rank 0 writes
    /// DIR/<k>-<start>-<n>.bin: u32 n, u32 vocab, u64 start, i32 ids[n + 1] (the rows' tokens and the one after them,
    /// -1 past the prompt), f32 logits[n][vocab] in vocabulary order. For comparing two settings teacher-forced.
    fn dumpWindow(m: *Model, ch: *prompt.Chunk, seq: []const i32) !void {
        const dir = m.window_dir orelse return;
        const e = &m.eng;
        const hn = e.w.head.n;
        const world = e.world;
        const vocab = world * hn;
        const n = ch.n;
        const d = m.ctx.d;
        if (m.window_l == null) m.window_l = try gpu.DeviceBuffer.alloc(d, 16 * hn * 4);
        if (m.window_g == null) m.window_g = try gpu.DeviceBuffer.alloc(d, world * 16 * hn * 4);
        const head_bytes = 16 + (n + 1) * 4;
        const bytes = try m.gpa.alignedAlloc(u8, .@"4", head_bytes + n * vocab * 4);
        defer m.gpa.free(bytes);
        const logits = std.mem.bytesAsSlice(f32, @as([]align(4) u8, @alignCast(bytes[head_bytes..])));
        const blk = try m.gpa.alloc(f32, world * 16 * hn);
        defer m.gpa.free(blk);
        var r0: usize = 0;
        while (r0 < n) : (r0 += 16) {
            const rows = @min(16, n - r0);
            try prompt.windowLogits(e, ch, r0, rows, try m.window_l.?.at(0), try m.window_g.?.at(0));
            try m.stream.synchronize();
            try gpu.copyD2H(d, std.mem.sliceAsBytes(blk[0 .. world * rows * hn]), try m.window_g.?.at(0));
            for (0..rows) |r| for (0..world) |k| {
                @memcpy(logits[(r0 + r) * vocab + k * hn ..][0..hn], blk[(k * rows + r) * hn ..][0..hn]);
            };
        }
        m.window_k += 1;
        if (m.rank != 0) return;
        std.mem.writeInt(u32, bytes[0..4], @intCast(n), .little);
        std.mem.writeInt(u32, bytes[4..8], @intCast(vocab), .little);
        std.mem.writeInt(u64, bytes[8..16], ch.start, .little);
        for (0..n + 1) |i| {
            const p = ch.start + i;
            const id: i32 = if (p < seq.len) seq[p] else -1;
            std.mem.writeInt(i32, bytes[16 + i * 4 ..][0..4], id, .little);
        }
        var name: [256]u8 = undefined;
        const path = try std.fmt.bufPrint(&name, "{s}/{d:0>3}-{d}-{d}.bin", .{ dir, m.window_k, ch.start, n });
        try std.Io.Dir.cwd().writeFile(m.io, .{ .sub_path = path, .data = bytes });
    }

    /// The prompt's logits (its last row's, the ranks' columns in rank order) after a fill's last chunk.
    pub fn promptLogits(m: *const Model) u64 {
        return m.ch.head_g;
    }

    /// One round over every stream's window (rows.windows, each with its stream's slot and extent), then each window
    /// whose stream drafts has its rows' taps absorbed into its slot's drafter rings at its positions (the served
    /// eager absorb: rows past the ones the round keeps sit where the drafter never reads, and the next window
    /// overwrites them). absorb[i]: window i's stream drafts.
    pub fn verify(m: *Model, rows: round.Rows, absorb: []const bool, phase_key: rank_phase.Context) !void {
        if (m.base_model != null) {
            const slots = rows.slots orelse return error.BadSlot;
            if (slots.len == 0 or slots[0] < 0 or slots[0] >= m.streams) return error.BadSlot;
            const edited = m.slot_edits[@intCast(slots[0])];
            for (slots[1..]) |slot| {
                if (slot < 0 or slot >= m.streams) return error.BadSlot;
                if (m.slot_edits[@intCast(slot)] != edited) return error.MixedVariant;
            }
            m.selectVariant(edited);
        }
        const key = if (m.rank_phase_trace) |*t| t.claim(phase_key, rows.ids.len) else null;
        if (round_twice == 2) {
            round.force_skip = true;
            defer round.force_skip = false;
            try m.verifyOnce(rows, absorb, null);
        }
        round.force_skip = false;
        try m.verifyOnce(rows, absorb, key);
        if (m.head_argmax != .off or m.sampled_observe) m.noteHead(rows.ids.len);
    }

    fn verifyOnce(m: *Model, rows: round.Rows, absorb: []const bool, key: ?rank_phase.Context) !void {
        // Tier S on rank 0 with no helper object: this round would leave the shared expert out and add nothing for
        // it. Refused before it runs (lanes.zig ends the offload before its first round; this is every other caller's)
        if (m.r9_want and m.r9 == null and m.eng.sharedOffload() and !round.force_skip) return error.R9700Failed;
        const e = &m.eng;
        const R = rows.ids.len;
        m.read_ready = .none;
        m.cand_fell_back = false;
        const read: VerifyRead = if (m.rank != 0) .none else switch (rows.head) {
            .argmax, .check => .argmax,
            .candidates => .candidates,
            else => if (rows.greedy) .argmax else .logits,
        };
        m.rd.amax = m.amax;
        if (m.prof) try m.stream.synchronize(); // (the GPU idle, so the issue time shows whether the host keeps it fed)
        const t0 = m.now();
        const sample = try m.verifyForward(rows, key);
        // TF_DS_ROUND_TWICE=1 (a test, every rank alike): each round runs again at once, the first run's results
        // dropped: a replayed round must leave what a single one does (the replies' bytes are the single run's)
        if (round_twice == 1) try round.forward(e, &m.rd, &m.ch, &m.caches, m.rings, if (m.eh) |*x| x else null, &.{}, rows, m.context_cap, null, if (m.graphs) |*g| g else null);
        // In check mode, compute the full-logit reference after the round's head work.
        if (m.rd.head == .check) try m.ops.argmaxRows(m.stream, m.rd.logits, m.vocab, m.vocab, rows.ids.len, m.amax_ref);
        if (m.prof) {
            m.t_enqueue = m.now() - t0;
            try m.stream.synchronize();
            m.t_forward = m.now() - t0;
            if (m.timer) |t| try t.finish();
            if (m.rd.clk != 0) {
                var h: [1 + 2 * round.Round.max_clocks]u64 = undefined;
                const d = m.ctx.d;
                try gpu.copyD2H(d, std.mem.sliceAsBytes(&h), m.rd.clk);
                const n = @min(h[0], round.Round.max_clocks);
                for (1..n) |i| {
                    const tag = h[2 + 2 * i] & 0xff;
                    m.clk_ph[tag] += h[1 + 2 * i] -% h[1 + 2 * (i - 1)];
                    m.clk_cnt[tag] += 1;
                }
                m.clk_rounds += 1;
            }
        }
        // `read` (non-profiling, not .none): the readback is enqueued before absorbMany; ev_head's sync overlaps it.
        const cand = m.rd.head == .candidates or m.rd.head == .check_candidates;
        const overlap = !m.prof and (read != .none or cand) and m.ev_head != null;
        if (overlap) {
            if (cand) {
                const bytes = R * e.world * round.cand_stride;
                const dev: gpu.DeviceBuffer = .{ .d = m.ctx.d, .ptr = m.rd.hcr, .len = bytes };
                try dev.downloadAsync(0, m.cand_buf.?.bytes[0..bytes], m.stream.handle);
            }
            switch (read) {
                .none, .candidates => {},
                .argmax => if (m.rd.head == .full) try m.ops.argmaxRows(m.stream, m.rd.logits, m.vocab, m.vocab, R, m.amax), // (else the round's head wrote it)
                .logits => {
                    const bytes = R * m.vocab * @sizeOf(f32);
                    const dev: gpu.DeviceBuffer = .{ .d = m.ctx.d, .ptr = m.rd.logits, .len = bytes };
                    try dev.downloadAsync(0, m.logits_buf.?.bytes[0..bytes], m.stream.handle);
                },
            }
            try m.ev_head.?.record(m.stream);
        }
        const t1 = m.now();
        if (m.dr) |*dr| {
            const wins = rows.windows orelse return error.BadRound;
            var items: [max_streams]draft.Item = undefined;
            var n: usize = 0;
            for (wins, absorb) |win, yes| {
                if (!yes) continue;
                items[n] = .{ .slot = @intCast(rows.slots.?[win.row]), .taps = m.rd.taps + win.row * dr.taps_w * 2, .n = win.n, .start = @intCast(rows.pos[win.row]) };
                n += 1;
            }
            if (n > 0) try dr.absorbMany(e, &m.ch, &m.dpool.?, items[0..n]);
        }
        if (overlap) {
            try m.ev_head.?.synchronize();
        } else {
            try m.stream.synchronize();
        }
        // a gather inside the round that gave up (a captured proxy gather past its deadline: its stretch ran on with
        // the peer's half missing) fails the round here, before any of its logits are read
        try m.coll.check();
        m.zip_trace.flush();
        if (cand) {
            // TF_DS_HEAD_ARGMAX sampled rows: candidates to the host; a rank-0 NaN flag falls back to the full gather
            if (!overlap) {
                const bytes = R * e.world * round.cand_stride;
                try gpu.copyD2H(m.ctx.d, m.cand_buf.?.bytes[0..bytes], m.rd.hcr);
            }
            var flagged = false;
            for (0..e.world) |k| {
                for (0..R) |r| {
                    if (round.candFlag(m.cand_buf.?.bytes, k, R, r) != 0) flagged = true;
                }
            }
            if (flagged) {
                m.cand_fell_back = true;
                if (m.rd.head == .candidates) {
                    try m.fullHeadGather(R);
                    try m.coll.check();
                    m.rd.head_payload.full = R * e.w.head.n * 4;
                } else if (!(overlap and read == .logits)) {
                    try gpu.copyD2H(m.ctx.d, std.mem.sliceAsBytes(m.logits[0 .. R * m.vocab]), m.rd.logits);
                }
            }
        }
        if (overlap and read != .none) m.read_ready = read else if (m.cand_fell_back) m.read_ready = .logits;
        // Tier S: the requests since the last drafter pass were this round's (the report's split by class), then a
        // missed or refused offload refuses the round here too (R9700Failed: lanes.zig runs it again)
        if (m.r9) |*x| x.harvest(.shared);
        defer m.passLinesWithReport();
        if (m.eng.sharedOffload()) if (m.r9) |*x| try x.check();
        if (m.rd.head == .check) try m.checkHeadArgmax(rows.ids.len);
        if (m.round_engram == .check) try round.checkEngramRows(e, &m.rd);
        if (m.prof) m.t_absorb = m.now() - t1;
        // Only local-success samples, after the verify path's existing stream sync and checks.
        if (sample) |s| try m.readRankPhase(s);
    }

    fn verifyForward(m: *Model, rows: round.Rows, key: ?rank_phase.Context) !?rank_phase.Sample {
        var sample: ?rank_phase.Sample = null;
        if (key) |k| {
            sample = .{
                .key = k,
                .wall_ns = std.Io.Timestamp.now(m.io, .real).nanoseconds,
                .mono_ns = m.now(),
                .tier_s = m.eng.sharedOffload(),
            };
            m.rd.rank_phase_layer = m.rank_phase_trace.?.layer;
            m.rd.rank_phase_path = .eager;
        }
        defer if (key != null) {
            m.rd.rank_phase_layer = null;
        };
        try round.forward(&m.eng, &m.rd, &m.ch, &m.caches, m.rings, if (m.eh) |*x| x else null, &.{}, rows, m.context_cap, null, if (m.graphs) |*g| g else null);
        if (sample) |*s| {
            s.cpu_enqueue_ns = m.now() - s.mono_ns;
            s.path = m.rd.rank_phase_path;
        }
        return sample;
    }

    fn readRankPhase(m: *Model, sample: rank_phase.Sample) error{DeviceFault}!void {
        var words: rank_phase.Words = undefined;
        const trace = m.rank_phase_trace.?;
        const epoch = m.coll.session_epoch.?;
        gpu.copyD2H(m.ctx.d, std.mem.asBytes(&words), m.rd.rank_phase_buf) catch |err| {
            sample.unavailable(trace, epoch, m.rank, err);
            // A sticky fault must fail verify, including on the follower, not just the receipt.
            if (err == error.DeviceFault) return error.DeviceFault;
            return;
        };
        const durations = rank_phase.Intervals.read(&words) catch |err| {
            sample.unavailable(trace, epoch, m.rank, err);
            return;
        };
        sample.log(trace, epoch, m.rank, durations);
    }

    pub fn roundSampledHead(m: *const Model, rows: usize) ?[]const u8 {
        if (m.rd.head != .candidates or m.cand_fell_back) return null;
        return m.cand_buf.?.bytes[0 .. rows * m.eng.world * round.cand_stride];
    }

    fn compareHeadIds(rank: u32, merged: []const u32, full: []const u32) error{HeadArgmaxMismatch}!void {
        std.debug.assert(merged.len == full.len); // both buffers are sliced to this round's row count
        if (std.mem.findDiff(u32, merged, full)) |r| {
            std.log.warn("dsv41: HeadArgmaxMismatch rank {d}, row {d}/{d}: merged {d}, full {d}", .{ rank, r + 1, full.len, merged[r], full[r] });
            return error.HeadArgmaxMismatch;
        }
    }

    const HeadCounts = struct {
        calls: u64 = 0,
        rows: u64 = 0,
        pairs_bytes: u64 = 0,
        candidate_bytes: u64 = 0,
        full_bytes: u64 = 0,
        widths: std.StaticBitSet(round.max_rows) = .empty,
    };

    /// After successful verify, record the final forward's actual gather sizes, including graph replays.
    fn noteHead(m: *Model, rows: usize) void {
        const payload = m.rd.head_payload;
        const mode = m.rd.head;
        const n = &m.head_counts[@backingInt(mode)];
        n.calls += 1;
        n.rows += rows;
        n.pairs_bytes += payload.pairs;
        n.full_bytes += payload.full;
        n.candidate_bytes += payload.candidates;
        // Log the first observation per width and mode, then every hundred, regardless of tracing.
        if (!n.widths.isSet(rows - 1) or n.calls % 100 == 0) {
            n.widths.set(rows - 1);
            std.log.info("dsv41: head rank={d} mode={s} rows={d} pairs_bytes={d} full_bytes={d} calls_total={d} rows_total={d} pairs_bytes_total={d} full_bytes_total={d} candidate_bytes={d} candidate_bytes_total={d}", .{
                m.rank, @tagName(mode), rows, payload.pairs, payload.full, n.calls, n.rows, n.pairs_bytes, n.full_bytes, payload.candidates, n.candidate_bytes,
            });
        }
    }

    /// TF_DS_HEAD_ARGMAX's sampled rows on a rank-0 NaN flag: this round's full head gather, then its rows on the host.
    fn fullHeadGather(m: *Model, R: usize) !void {
        const e = &m.eng;
        if (e.world != 2) return error.NotPortedYet;
        const hn = e.w.head.n;
        const hl = e.sendOf(m.rd.hl, m.rd.hg, R * hn * @sizeOf(f32));
        try e.gatherF32(hl, m.rd.hg, R * hn, .at(.round_head, e.w.layers.len));
        for (0..e.world) |k| try e.ops.copyRows(e.s, m.rd.hg + k * R * hn * 4, hn * 4, m.rd.logits + k * hn * 4, e.world * hn * 4, hn * 4, R);
        try m.stream.synchronize();
        try gpu.copyD2H(m.ctx.d, std.mem.sliceAsBytes(m.logits[0 .. R * m.vocab]), m.rd.logits);
    }

    /// TF_DS_HEAD_ARGMAX=check: the halves' merged tokens against argmaxRows' on the full logits; a difference fatal.
    fn checkHeadArgmax(m: *Model, R: usize) !void {
        const got = m.amax_buf.?.slice(u32)[0..R];
        const want = m.amax_ref_buf.?.slice(u32)[0..R];
        try compareHeadIds(m.rank, got, want);
    }

    pub fn costs(m: *const Model) draft.scheduler_costs.Profile {
        return .{ .round_ms = m.round_ms, .draft_ms = m.draft_ms };
    }

    /// The rounds' GPU clocks (a profile): the forward's start and each stretch's ends, for its gaps.
    pub fn useClock(m: *Model, marks: u8) !void {
        if (m.rank_phase_trace != null) return error.BadRankPhaseSetting;
        m.rd.clk_marks = marks == 1 or marks == 3;
        m.rd.clk_ratio = if (marks == 3) 2 else null;
        m.rd.clk_layers = marks == 2 or marks == 3;
        if (m.rd.clk == 0) m.rd.clk = try m.arena.take((1 + 2 * round.Round.max_clocks) * 8);
    }

    /// The rounds' GPU time by phase (eager rounds; --profile 2): a timer on the round.
    pub fn usePhaseTimer(m: *Model) !void {
        if (!m.phase_timer) return error.PhaseTimerNotInHandshake; // (Options.phase_timer at open)
        if (m.timer != null) return;
        const t = try m.gpa.create(round.PhaseTimer);
        errdefer m.gpa.destroy(t);
        t.* = try round.PhaseTimer.init(m.gpa, m.ctx.d);
        m.timer = t;
        const pt = try m.gpa.create(round.PhaseTimer);
        errdefer m.gpa.destroy(pt);
        pt.* = try round.PhaseTimer.init(m.gpa, m.ctx.d);
        m.ptimer = pt;
        m.rd.timer = t;
    }

    /// Rank 0, Tier S on and not tripped: whether the next round can be offloaded (a helper was there at start and
    /// its heartbeat is fresh). False = the caller trips the breaker before the round (lanes.zig).
    pub fn r9Usable(m: *const Model) bool {
        const r = if (m.r9) |*x| x else return false;
        return r.alive(monoNs() orelse return true);
    }

    /// Rank 0 with the offload opened, once before it serves (Model.open): the first requests after a start were seen
    /// late on this rank's side (one reply 53.9 ms after its publish, against a helper that took 3.6 ms), and one late
    /// request trips the offload and, with TF_DS_DRAFT_EXPERTS=r9700, drafting with it. So for every row count a
    /// request carries (1 .. TF_DS_R9700_ROWS) each shared-expert layer, and then each drafter stage the helper runs
    /// (a pass's three, in a pass's order), is sent and awaited once with r9700.send and r9700.await as the rounds and
    /// passes launch them (the same stream, slab and state): zero rows in, the reply added to a scratch buffer and
    /// dropped, a deadline of TF_DS_R9700_WARMUP_US (2 s; 0: no warm-up). That pays here what a first request pays:
    /// the two kernels' first launches, the slab's and the state's first use from this GPU, every row count's launch
    /// geometry, and on the helper each graph's first launch against a real request. Rank 1 takes no part (it sends
    /// and awaits nothing), so no frame goes out and the ranks stay in step: nothing of the model's state is read or
    /// written.
    /// A failure trips nothing: it is logged, that part of the warm-up ends, and the helper is asked whether it takes
    /// requests again (as a re-arm asks); if it does not, the first round finds the failure as before. A stale
    /// heartbeat: skipped with a line (the first round then serves without the offload, as before).
    /// Model.open then begins the grace deadline (r9700.Grace): what a warm-up cannot reach (the rounds' and passes'
    /// captured graphs, which are made as their shapes come up) gets TF_DS_R9700_GRACE_US for TF_DS_R9700_GRACE_S.
    fn r9Warm(m: *Model) !void {
        if (cotenant.busy()) return;
        const decision = if (m.r9) |*h| r9700.warmDecision(h.warm_ticks != 0, true, h.alive(r9700.monoNow())) else r9700.warmDecision(true, false, false);
        if (decision == .no_helper) {
            std.log.warn("dsv41: TF_DS_R9700=shared: no warm-up: no helper was opened (the rank serves without the offload{s})", .{if (weights.draft_experts_r9700) " and without drafts" else ""});
            return;
        }
        const r = &m.r9.?;
        const c = &m.cfg;
        const stages: usize = if (weights.draft_experts_r9700) c.draft_layers else 0;
        const rows: usize = @min(r9700.rows_cap, r9700.rows_max);
        switch (decision) {
            .off => std.log.info("dsv41: TF_DS_R9700=shared: no warm-up (TF_DS_R9700_WARMUP_US=0)", .{}),
            .stale => std.log.warn("dsv41: TF_DS_R9700=shared: no warm-up: the helper's heartbeat is stale (the first round finds it and serves without the offload)", .{}),
            .no_helper => {},
            .run => {
                const d = m.ctx.d;
                var x = try gpu.DeviceBuffer.alloc(d, r9700.rows_max * r9700.dims * 2);
                defer x.free();
                var y = try gpu.DeviceBuffer.alloc(d, r9700.rows_max * r9700.dims * 4);
                defer y.free();
                try gpu.fill8Async(d, m.stream.handle, x.ptr, 0, x.len);
                try gpu.fill8Async(d, m.stream.handle, y.ptr, 0, y.len);
                try m.stream.synchronize();
                const t0 = m.now();
                var w: Warmed = .{};
                // the shared-expert layers first, then the drafter stages: a helper without the drafter's pack refuses
                // those, which must not cut the layers' warm-up short
                const shared_ok = try m.r9WarmPart(r, x.ptr, y.ptr, rows, 0, c.layers, &w);
                if (shared_ok and stages > 0) _ = try m.r9WarmPart(r, x.ptr, y.ptr, rows, c.layers, stages, &w);
                r.harvest(.warm);
                const wm = r.by[@backingInt(r9700.Class.warm)];
                std.log.info("dsv41: TF_DS_R9700=shared: warm-up: {d} of {d} requests ({d} row counts x {d} shared-expert layers and {d} drafter stages) in {d:.0} ms; the first request {d:.2} ms, the first drafter one {d:.2} ms, the slowest {d:.2} ms; publish-to-seen at most {d:.0} us", .{
                    w.sent,                                      r9700.warmRequests(rows, c.layers, stages), rows,                                         c.layers,                                 stages,
                    @as(f64, @floatFromInt(m.now() - t0)) / 1e6, @as(f64, @floatFromInt(w.first)) / 1e6,     @as(f64, @floatFromInt(w.first_draft)) / 1e6, @as(f64, @floatFromInt(w.slowest)) / 1e6, r.us(wm.total_max),
                });
                if (w.failed) {
                    if (r.warmClear()) {
                        std.log.info("dsv41: TF_DS_R9700=shared: the helper takes requests again after the warm-up's failure: the offload starts on", .{});
                    } else std.log.warn("dsv41: TF_DS_R9700=shared: the helper takes no requests after the warm-up's failure: the first round ends the offload", .{});
                }
            },
        }
    }

    /// What the warm-up's requests took on this rank (ns: a request's send, await and the wait for both).
    const Warmed = struct { sent: usize = 0, first: u64 = 0, first_draft: u64 = 0, slowest: u64 = 0, failed: bool = false };

    /// The warm-up's requests of layers [layer0, layer0 + count) for 1 .. rows rows, a row count after the other and
    /// its layers in order. False at the first failure (logged; the rest of this part is left out).
    fn r9WarmPart(m: *Model, r: *r9700.R9700, x: u64, y: u64, rows: usize, layer0: usize, count: usize, w: *Warmed) !bool {
        for (1..rows + 1) |n| {
            for (layer0..layer0 + count) |layer| {
                if (cotenant.busy()) return false;
                const q0 = m.now();
                try r.sendX(m.stream, x, n, layer);
                try r.awaitAddWithin(m.stream, y, n, r.warm_ticks);
                try m.stream.synchronize();
                const took = m.now() - q0;
                w.sent += 1;
                if (w.sent == 1) w.first = took;
                if (layer >= m.cfg.layers and w.first_draft == 0) w.first_draft = took;
                w.slowest = @max(w.slowest, took);
                if (r.failedWhy()) |why| {
                    w.failed = true;
                    std.log.warn("dsv41: TF_DS_R9700=shared: the warm-up's request {d} (layer {d}, {d} rows) failed ({s}) after {d:.1} ms: no trip, this part of the warm-up ends here", .{ w.sent, layer, n, why, @as(f64, @floatFromInt(took)) / 1e6 });
                    return false;
                }
            }
        }
        return true;
    }

    /// Rank 0, between rounds (lanes.zig, before a round's frame): the grace deadline's span and its end. From then the awaits carry
    /// the normal deadline; the stretches and passes captured under the grace one are dropped (they hold it as a kernel
    /// argument) and are captured again when they next come up. True when it ended now.
    pub fn r9GraceTick(m: *Model) !bool {
        const r = if (m.r9) |*x| x else return false;
        const mono = r9700.monoNow();
        const ended = r.grace.tick(mono);
        r.grace.use(mono); // (a round follows: the first one after a begin starts the span)
        if (!ended) return false;
        const stretches = if (m.graphs) |*g| try g.dropGrace(m.stream) else 0;
        const passes = if (m.pgraphs) |*g| try g.dropGrace(m.stream) else 0;
        std.log.info("dsv41: TF_DS_R9700=shared: the grace deadline ended: the deadline is {d:.0} us from here ({d} round stretches and {d} drafter passes captured under it are captured again)", .{ r.us(r.grace.ticks()), stretches, passes });
        return true;
    }

    /// Rank 0 with TF_DS_DRAFT_EXPERTS=r9700: whether a drafter pass can be asked now: the offload is on and not
    /// tripped, a helper was there at start and its heartbeat is fresh. (Rank 1 runs no round loop and never asks.)
    pub fn draftOffloadUsable(m: *const Model) bool {
        return r9700.shared and !r9700.tripped and m.r9Usable();
    }

    /// Rank 0, after a drafter pass (its stream synchronized): why a request of it to the helper failed, null when none
    /// did (r9700.R9700.passFailure). The pass itself ended as any other; the caller trips the breaker.
    pub fn draftOffloadFailure(m: *Model) ?r9700.PassFailure {
        const r = if (m.r9) |*x| x else return null;
        return r.passFailure();
    }

    /// Rank 0, tripped: the helper is asked to take requests again (r9700.R9700.rearmWhy): null when the offload is
    /// armed again (a grace period then begins), else why not.
    pub fn r9RearmWhy(m: *Model, mode: r9700.Rearm) ?[]const u8 {
        const r = if (m.r9) |*x| x else return "no helper was there at start";
        const mono = monoNs() orelse return "the monotonic clock cannot be read";
        if (r.rearmWhy(mono, mode)) |why| return why;
        _ = r.grace.begin(mono);
        return null;
    }

    /// r9RearmWhy as a yes or no.
    pub fn r9Rearm(m: *Model) bool {
        return m.r9RearmWhy(.normal) == null;
    }

    /// CLOCK_MONOTONIC in ns (the helper's heartbeat clock).
    fn monoNs() ?u64 {
        var ts: std.c.timespec = undefined;
        if (std.c.clock_gettime(.MONOTONIC, &ts) != 0) return null;
        return @as(u64, @intCast(ts.sec)) * std.time.ns_per_s + @as(u64, @intCast(ts.nsec));
    }

    /// The monotonic clock (ns).
    pub fn now(m: *const Model) u64 {
        return @intCast(std.Io.Timestamp.now(m.io, .awake).nanoseconds);
    }

    /// The round's greedy tokens, R rows (the device's argmax of the round's logits, as sampling.argmax), on the host.
    pub fn roundArgmax(m: *Model, R: usize) ![]const u32 {
        if (m.read_ready == .argmax) {
            m.read_ready = .none;
            return m.amax_buf.?.slice(u32)[0..R];
        }
        if (m.rd.head != .full) { // TF_DS_HEAD_ARGMAX: the round's head merged the halves' argmax into amax
            try m.stream.synchronize();
            return m.amax_buf.?.slice(u32)[0..R];
        }
        try m.ops.argmaxRows(m.stream, m.rd.logits, m.vocab, m.vocab, R, m.amax);
        try m.stream.synchronize();
        return m.amax_buf.?.slice(u32)[0..R];
    }

    /// The round's logits, R rows of the vocabulary, on the host (after verify).
    pub fn roundLogits(m: *Model, R: usize) ![]const f32 {
        if (m.rd.head == .argmax or (m.rd.head == .candidates and !m.cand_fell_back)) return error.NoFullLogits; // (the round's head took a halves' path and gathered no logits)
        if (m.read_ready == .logits) {
            m.read_ready = .none;
            return m.logits[0 .. R * m.vocab];
        }
        const d = m.ctx.d;
        try m.stream.synchronize();
        try gpu.copyD2H(d, std.mem.sliceAsBytes(m.logits[0 .. R * m.vocab]), m.rd.logits);
        return m.logits[0 .. R * m.vocab];
    }

    /// TF_DS_SAMPLED_HEAD's sampled round candidates: the recv buffer [world, R] rows of round.cand_stride bytes.
    pub fn roundCandidates(m: *Model, R: usize) ![]const u8 {
        if (m.rd.head != .candidates and m.rd.head != .check_candidates) return error.NoCandidates;
        return m.cand_buf.?.bytes[0 .. R * m.eng.world * round.cand_stride];
    }

    /// The round's effective head mode (TF_DS_HEAD_ARGMAX=off forces .full; =check runs both paths).
    pub fn headMode(m: *const Model) round.HeadMode {
        return m.rd.head;
    }

    /// Whether a candidate round's rank 0 half held a NaN in the first `want` values: verify ran the full gather.
    pub fn headFellBack(m: *const Model) bool {
        return m.cand_fell_back;
    }

    /// Row `r` of the round's logits on the host (after verify): a constrained greedy row whose argmax its grammar refused.
    pub fn roundLogitsRow(m: *Model, r: usize) ![]const f32 {
        if (m.rd.head == .argmax or (m.rd.head == .candidates and !m.cand_fell_back)) return error.NoFullLogits;
        const d = m.ctx.d;
        try m.stream.synchronize();
        const V = m.vocab;
        try gpu.copyD2H(d, std.mem.sliceAsBytes(m.logits[r * V ..][0..V]), m.rd.logits + r * V * @sizeOf(f32));
        return m.logits[r * V ..][0..V];
    }

    /// The prompt's logits on the host (after a fill's last chunk).
    pub fn promptLogitsHost(m: *Model) ![]const f32 {
        return m.promptLogitsHostAt(m.ch.head_g);
    }

    /// Last-row logits at a prompt head buffer. The next read reuses the same host slice.
    pub fn promptLogitsHostAt(m: *Model, src: u64) ![]const f32 {
        const d = m.ctx.d;
        try m.stream.synchronize();
        m.zip_trace.flush();
        try m.coll.check();
        try gpu.copyD2H(d, std.mem.sliceAsBytes(m.logits[0..m.vocab]), src);
        return m.logits[0..m.vocab];
    }

    /// Whether a pass may carry the streams' sampling keys (draft.Drafter.races); both ranks run one kit.
    pub fn draftRaces(m: *const Model) bool {
        return if (m.dr) |*dr| dr.races(&m.eng) else false;
    }

    /// The drafter's batched pass for N streams: each one's pending token at position q0 in its slot (its rings hold
    /// its positions below q0), `steps` drafts each on the host; `keys` (draftRaces()) draw each stream's drafts.
    pub fn pass(m: *Model, tokens: []const i64, q0: []const i64, slots: []const i64, steps: usize, keys: ?[]const draft.SampleKey) !void {
        if (m.dr == null) return error.NoDrafter;
        if (m.base_model != null) for (slots) |slot| {
            if (slot < 0 or !m.ouSlot(@intCast(slot))) return error.MixedVariant;
        };
        const dr = &m.dr.?;
        const pool = &m.dpool.?;
        for (q0, slots) |q, s| pool.absorbed[@intCast(s)] = @intCast(q);
        if (m.r9) |*x| x.grace.use(r9700.monoNow()); // (a stream's first pass comes before its first round)
        const t0 = m.now();
        try dr.pass(&m.eng, &m.ch, pool, tokens, q0, slots, steps, keys, null);
        m.passTimed(tokens.len, m.now() - t0);
        // (the pass read its drafts back: the stream is synchronized) the requests since the round were this pass's
        if (m.r9) |*x| x.harvest(.drafter);
        try m.coll.check();
    }

    /// A drafter pass of `streams` streams took `ns` on this rank (the pass timer).
    fn passTimed(m: *Model, streams: usize, ns: u64) void {
        if (streams == 0 or streams > max_streams) return;
        const k = streams - 1;
        m.pass_n[k] += 1;
        m.pass_ns[k] += ns;
        m.pass_max[k] = @max(m.pass_max[k], ns);
        m.pass_count += 1;
        if (m.r9 == null and m.pass_every != 0 and m.pass_count - m.pass_logged >= m.pass_every) m.reportPasses();
    }

    /// Rank 0 with the offload: the pass lines after each report the offload logged (a trip's, or every
    /// TF_DS_R9700_REPORT replies), so one report holds both.
    fn passLinesWithReport(m: *Model) void {
        const r = if (m.r9) |*x| x else return;
        if (r.reports == m.r9_reports) return;
        m.r9_reports = r.reports;
        m.reportPasses();
    }

    /// The drafter passes so far, by streams: how many, their mean and longest wall time on this rank (the same
    /// measure with the drafter's experts here or on the helper, so two arms compare). Nothing without a new pass.
    pub fn reportPasses(m: *Model) void {
        if (m.pass_count == m.pass_logged) return;
        m.pass_logged = m.pass_count;
        for (m.pass_n, m.pass_ns, m.pass_max, 1..) |n, ns, most, streams| {
            if (n == 0) continue;
            std.log.info("dsv41: rank {d} draft passes, {d} stream{s}: {d} passes, mean {d:.3} ms max {d:.3} ms", .{ m.rank, streams, if (streams == 1) "" else "s", n, @as(f64, @floatFromInt(ns)) / @as(f64, @floatFromInt(n)) / 1e6, @as(f64, @floatFromInt(most)) / 1e6 });
        }
    }
};

test "merged prompt rejects ineligible requests before launching" {
    var m: Model = undefined;
    m.prompt_batch = false;
    try std.testing.expectError(error.NeedsPromptBatch, m.fillMerged(&.{1}, &.{2}, 0, 0, 1, 8));

    var c: Config = undefined;
    c.window = 128;
    c.vocab = 16;
    c.image_token = 15;
    m.eng.c = &c;
    m.ch.cap = 16;
    m.caches.cap = 32;
    m.prompt_batch = true;
    m.streams = 2;
    var ids: [16]i64 = undefined;
    m.ids64 = &ids;
    try std.testing.expectError(error.BadChunk, m.fillMerged(&.{}, &.{}, 0, 0, 1, 8));
    try std.testing.expectError(error.BadChunk, m.fillMerged(&.{1}, &.{ 2, 3 }, 0, 0, 1, 8));
    const long: [prompt.batch_max_rows + 1]i32 = @splat(1);
    try std.testing.expectError(error.BadChunk, m.fillMerged(&long, &long, 0, 0, 1, 16));
    try std.testing.expectError(error.BadSlot, m.fillMerged(&.{1}, &.{2}, 0, 0, 0, 8));
    try std.testing.expectError(error.BadView, m.fillMerged(&.{ 1, 2 }, &.{ 2, 3 }, 0, 0, 1, 1));
    try std.testing.expectError(error.BadView, m.fillMerged(&.{ 1, 2 }, &.{ 2, 3 }, 0, 0, 1, 31));
    try std.testing.expectError(error.MergeNeedsText, m.fillMerged(&.{1}, &.{-2}, 0, 0, 1, 8));
    try std.testing.expectError(error.MergeNeedsText, m.fillMerged(&.{1}, &.{15}, 0, 0, 1, 8));
    try std.testing.expectError(error.MergeNeedsText, m.fillMerged(&.{1}, &.{16}, 0, 0, 1, 8));
}

test "inline keep restores only prefix rows across both ZIP halves and the disk grid" {
    if (gpu.backend != .hip) return error.SkipZigTest;
    const Host = struct {
        fn copy(dst: ?*anyopaque, src: ?*anyopaque, n: usize, _: gpu.abi.Stream) callconv(.c) c_int {
            @memcpy(@as([*]u8, @ptrCast(dst.?))[0..n], @as([*]const u8, @ptrCast(src.?))[0..n]);
            return 0;
        }
    };
    const old = inline_keep;
    const grain = keep_grain;
    defer {
        inline_keep = old;
        keep_grain = grain;
    }
    inline_keep = true;
    keep_grain = 256;
    var d: gpu.Driver = undefined;
    d.api.hipMemcpyDtoDAsync = Host.copy;
    const ctx: gpu.Context = .{ .d = &d, .device = 0 };
    const m = try std.testing.allocator.create(Model);
    defer std.testing.allocator.destroy(m);
    m.ctx = &ctx;
    m.stream = .{ .d = &d, .handle = null };
    m.eng.d = &d;
    m.eng.s = m.stream;
    m.cfg.layers = 2;
    m.cfg.window = 128;
    m.cfg.head_dim = 1;
    m.eng.c = &m.cfg;
    m.fill_slot = 0;
    m.tail = .{};
    const ring = 128 + prompt.ring_extra;
    const raw = prompt.raw_rows;
    const Image = extern struct { enc: [ring]u16, dec: [ring]u16, kv: [raw]u32, score: [raw]u32 };
    var live: Image = undefined;
    var rings = [_]u64{ @intFromPtr(&live.enc), @intFromPtr(&live.dec) };
    m.rings = &rings;
    m.caches = .{};
    m.caches.raw_kv[0] = @intFromPtr(&live.kv);
    m.caches.raw_score[0] = @intFromPtr(&live.score);
    var tmp: [2]Image = undefined;
    m.bindCuts(@intFromPtr(&tmp));
    var rows: [2048]u16 = undefined;
    var kv: [2048]u32 = undefined;
    var score: [2048]u32 = undefined;
    for ([_][3]usize{ .{ 0, 1818, 1536 }, .{ 1536, 3236, 3072 }, .{ 1792, 2304, 2048 }, .{ 0, 2050, 1792 } }) |case| {
        const start, const len, const fine = case;
        const replay = len - 128;
        const n = chunkLen(start, len, replay);
        const split = Model.splitAt(n, replay - start, 1024, 1024).?;
        @memset(std.mem.asBytes(&live), 0x35);
        const before = live;
        try m.prepareCuts(start, start + n, replay);
        for (0..n) |i| {
            rows[i] = @intCast(i + 1);
            kv[i] = @intCast(i + 3000);
            score[i] = @intCast(i + 6000);
        }
        for ([_]usize{ 0, split }, [_]usize{ split, n - split }) |off, size| {
            for (&m.eng.cuts) |*cut| if (cut.at != 0) {
                try cut.capture(&m.eng, start + off, size, @intFromPtr(&rows[off]), cut.buf, ring, 2);
                try cut.capture(&m.eng, start + off, size, @intFromPtr(&kv[off]), cut.raw[0], raw, 4);
                try cut.capture(&m.eng, start + off, size, @intFromPtr(&score[off]), cut.raw[0] + raw * 4, raw, 4);
            };
        }
        const points: []const usize = if (start == 1536) &.{ 2048, fine } else &.{fine};
        for (points) |at| {
            var want = before;
            for (start..at, 0..) |pos, i| {
                want.enc[pos % ring] = rows[i];
                want.kv[pos % raw] = kv[i];
                want.score[pos % raw] = score[i];
            }
            @memset(std.mem.asBytes(&live), 0xee);
            var kept: Image = undefined;
            try m.saveAt(0, @intFromPtr(&kept), at);
            try m.snapCopy(0, @intFromPtr(&kept), false);
            try std.testing.expectEqualSlices(u8, std.mem.asBytes(&want), std.mem.asBytes(&live));
        }
    }
}

test "tail live commit saves previous A and B while next L0-17 already advanced" {
    if (gpu.backend != .hip) return error.SkipZigTest;
    const Host = struct {
        fn copy(dst: ?*anyopaque, src: ?*anyopaque, n: usize, _: gpu.abi.Stream) callconv(.c) c_int {
            @memcpy(@as([*]u8, @ptrCast(dst.?))[0..n], @as([*]const u8, @ptrCast(src.?))[0..n]);
            return 0;
        }
    };
    var d: gpu.Driver = undefined;
    d.api.hipMemcpyDtoDAsync = Host.copy;
    const ctx: gpu.Context = .{ .d = &d, .device = 0 };
    const m = try std.testing.allocator.create(Model);
    defer std.testing.allocator.destroy(m);
    m.ctx = &ctx;
    m.stream = .{ .d = &d, .handle = null };
    m.eng.d = &d;
    m.eng.s = m.stream;
    m.cfg.layers = 1;
    m.cfg.window = 128;
    m.cfg.head_dim = 1;
    m.eng.c = &m.cfg;
    m.fill_slot = 0;
    m.eh = null;
    m.eprefetch = null;
    m.ahead = null;
    m.caches = .{};
    const Image = [(128 + prompt.ring_extra) * 2]u8;
    var live: Image = @splat(0);
    var rings = [_]u64{@intFromPtr(&live)};
    m.rings = &rings;
    var images: [5]Image = undefined;
    m.tail = .{ .enabled = true, .snapshots = @intFromPtr(&images), .stride = @sizeOf(Image) };
    try m.tail.begin(m, 77);
    for (0..4) |i| {
        try m.tail.cursor.produce(i * 4096);
        const index = 1 + 2 * (i % 2);
        @memset(&images[index], @intCast(2 * i + 1));
        @memset(&images[index + 1], @intCast(2 * i + 2));
        live = images[index + 1];
        if (i == 0) continue;
        try m.tail.commit(m, (i - 1) * 4096);
        for (0..2) |half| {
            var kept: Image = undefined;
            try m.saveAt(0, @intFromPtr(&kept), (i - 1) * 4096 + (half + 1) * 2048);
            try std.testing.expect(std.mem.allEqual(u8, &kept, @intCast(2 * i - 1 + half)));
        }
    }
    try m.tail.rewind(m, 3 * 4096);
    try std.testing.expect(std.mem.allEqual(u8, &live, 6));
}

test "JM prefetch follows off-grid resume, cache cut, final tail and pause" {
    const saved = keep_grain;
    const old = inline_keep;
    const width = exec_rows;
    defer {
        keep_grain = saved;
        inline_keep = old;
        exec_rows = width;
    }
    inline_keep = true;
    exec_rows = 4096; // also exercise the 3-slot reader on the wider plan
    keep_grain = 256;
    var threaded = std.Io.Threaded.init(std.testing.allocator, .{});
    defer threaded.deinit();
    const ring = try @import("engram_prefetch.zig").Ring.init(std.testing.allocator, threaded.io(), exec_rows, 1, 2, false, 0, chunkLen);
    defer ring.deinit();
    const Reader = struct {
        fn read(_: *anyopaque, _: *const Config, ids: []const i32, start: usize, n: usize, j: usize, out: []u16) !void {
            for (ids[start..][0..n], out) |id, *row| row.* = @intCast(id + @as(i32, @intCast(j * 16384)));
        }
    };
    var cfg: Config = undefined;
    var seq: [10010]i32 = undefined;
    for (&seq, 0..) |*v, i| v.* = @intCast(i);
    var start: usize = 1536;
    const replay = seq.len - 128;
    var mismatch: usize = 0;
    while (start < seq.len) {
        const n = chunkLen(start, seq.len, replay);
        try ring.ensureStarted(&cfg, &cfg, Reader.read, &seq, start, n, replay);
        for (0..2) |j| {
            const mid = n / 2;
            for ([_]usize{ 0, mid }, [_]usize{ mid, n - mid }) |off, count| {
                const got = try ring.waitLayer(start + off, count, j);
                for (got, 0..) |row, i| mismatch += @intFromBool(row != start + off + i + j * 16384);
                ring.consumeLayer(start + off + count, j);
            }
        }
        if (start == 1536) ring.stop();
        start += n;
    }
    try std.testing.expectEqual(@as(usize, 0), mismatch);
}

const PrefetchRing = @import("engram_prefetch.zig").Ring;

// gatherBegin has queued the copy. End the pending host exchange while
// the independent prefetch worker is still producing the token-only rows.
// No additional stream or communication thread; the next Zip.next sees null.
fn drainForRows(ring: *PrefetchRing, pending: *?coll.Coll.Pending, comm: *const coll.Coll, stream: gpu.Stream, start: usize, n: usize, layer: usize) !bool {
    const prev = pending.* orelse return false;
    if (!ring.reading(start, n, layer)) return false;
    try comm.gatherEnd(prev, stream);
    pending.* = null;
    return true;
}

test "E2 gather overlaps an unpublished layer and preserves both halves bitwise" {
    const Probe = struct {
        io: std.Io,
        reading: std.Io.Event = .unset,
        release: std.Io.Event = .unset,
        ended: usize = 0,
        before_ready: bool = false,
        source: [64]u32 = undefined,
        received: [64]u32 = undefined,

        fn next(_: usize, len: usize, _: usize) usize {
            return len;
        }
        fn read(ptr: *anyopaque, _: *const Config, _: []const i32, _: usize, n: usize, layer: usize, out: []u16) !void {
            const self: *@This() = @ptrCast(@alignCast(ptr));
            if (layer == 0) {
                self.reading.set(self.io);
                self.release.waitUncancelable(self.io);
            }
            const w: [32]u8 = @splat(@intCast(0x33 + layer));
            for (0..n) |i| engram.decodeRow(&w, &.{@intCast(120 + i % 12)}, out[i * 32 ..][0..32]);
        }
        fn gather(_: *anyopaque, _: gpu.Stream, _: coll.Site, _: u64, _: u64, _: usize) coll.Error!void {
            return error.Mismatch;
        }
        fn end(ptr: *anyopaque, _: gpu.Stream) coll.Error!void {
            const self: *@This() = @ptrCast(@alignCast(ptr));
            self.before_ready = !self.release.isSet();
            self.received = self.source;
            self.ended += 1;
        }
        fn abort(_: *anyopaque, _: coll.Reason) void {}
        fn close(_: *anyopaque) void {}
        const vt: coll.Coll.VTable = .{ .all_gather = gather, .gather_end = end, .abort = abort, .close = close };
    };
    var threaded = std.Io.Threaded.init(std.testing.allocator, .{});
    defer threaded.deinit();
    var probe: Probe = .{ .io = threaded.io() };
    const comm: coll.Coll = .{ .ptr = &probe, .vtable = &Probe.vt, .world = 2, .rank = 0, .capturable = false };
    const ring = try PrefetchRing.init(std.testing.allocator, probe.io, 4096, 32, 2, false, 0, Probe.next);
    defer ring.deinit();
    defer probe.release.set(probe.io);
    var cfg: Config = undefined;
    const seq: [4096]i32 = @splat(0);
    for (&probe.source, 0..) |*v, i| v.* = @as(u32, @intCast(i)) *% 0x9e3779b9;
    try ring.ensureStarted(&probe, &cfg, Probe.read, &seq, 0, seq.len, seq.len);
    probe.reading.waitUncancelable(probe.io);
    var pending: ?coll.Coll.Pending = try comm.gatherBegin(.at(.prompt_moe, 0), @intFromPtr(&probe.source), @intFromPtr(&probe.received), 64, .f32, undefined);
    try std.testing.expect(try drainForRows(ring, &pending, &comm, undefined, 0, 2048, 0));
    try std.testing.expect(probe.before_ready and pending == null);
    probe.release.set(probe.io);
    for (0..2) |layer| {
        const w: [32]u8 = @splat(@intCast(0x33 + layer));
        for ([_]usize{ 0, 2048 }) |start| {
            const rows = try ring.waitLayer(start, 2048, layer);
            if (start != 0) {
                pending = try comm.gatherBegin(.at(.prompt_attn, 13), @intFromPtr(&probe.source), @intFromPtr(&probe.received), 64, .f32, undefined);
                try std.testing.expect(!try drainForRows(ring, &pending, &comm, undefined, start, 2048, layer));
                try comm.gatherEnd(pending.?, undefined);
                pending = null;
            }
            for (0..2048) |i| {
                var expected: [32]u16 = undefined;
                engram.decodeRow(&w, &.{@intCast(120 + (start + i) % 12)}, &expected);
                try std.testing.expectEqualSlices(u16, &expected, rows[i * 32 ..][0..32]);
            }
        }
        ring.consumeLayer(seq.len, layer);
    }
    try std.testing.expectEqual(@as(usize, 3), probe.ended);
    try std.testing.expectEqualSlices(u32, &probe.source, &probe.received);
}

test "a split keeps the first half encoder-only and both halves within their chunks" {
    try std.testing.expectEqual(@as(?usize, 1024), Model.splitAt(2048, 2048, 1024, 1024));
    try std.testing.expectEqual(@as(?usize, 1024), Model.splitAt(2048, 1920, 1024, 1024)); // the prompt's last chunk
    try std.testing.expectEqual(@as(?usize, 1004), Model.splitAt(2010, 1882, 1024, 1024));
    try std.testing.expectEqual(@as(?usize, 1024), Model.splitAt(2047, 1919, 1024, 1024));
    try std.testing.expectEqual(@as(?usize, 384), Model.splitAt(800, 2048, 1024, 1024));
    try std.testing.expectEqual(@as(?usize, 72), Model.splitAt(200, 72, 1024, 1024));
    try std.testing.expectEqual(@as(?usize, null), Model.splitAt(2048, 900, 1024, 1024)); // the second half cannot fit
}

test "a launch identity is one plan token of at most 16 characters" {
    try std.testing.expectEqualStrings("-", Model.launchWord(null));
    try std.testing.expectEqualStrings("-", Model.launchWord(""));
    try std.testing.expectEqualStrings("dcaaee0c2178", Model.launchWord("dcaaee0c2178"));
    try std.testing.expectEqualStrings("243b984d1069b190", Model.launchWord("243b984d1069b190e762b3f9eaf12c90"));
    try std.testing.expectEqualStrings("abc", Model.launchWord("abc def"));
}

test "the handshake names what orders a prompt chunk's gathers: split, zip, chunk rows, phase timer, frames" {
    var b: [128]u8 = undefined;
    const frames = std.fmt.comptimePrint("{d}", .{frame_protocol});
    try std.testing.expectEqualStrings("prefill_split=256 prefill_zip=true chunk_caps=1024/1024 phase_timer=false frames=" ++ frames, try Model.gatherOrder(&b, 256, true, false));
    try std.testing.expectEqualStrings("prefill_split=0 prefill_zip=true chunk_caps=2048/0 phase_timer=true frames=" ++ frames, try Model.gatherOrder(&b, 0, true, true));
    try std.testing.expectEqualStrings("prefill_split=256 prefill_zip=true chunk_caps=2048/2048 phase_timer=false frames=" ++ frames, try Model.gatherOrderFor(&b, 256, true, false, 4096));
    try std.testing.expectEqual(@as(usize, 2048), try prefillChunkFrom(null));
    try std.testing.expectEqual(@as(usize, 2048), try prefillChunkFrom(""));
    try std.testing.expectEqual(@as(usize, 2048), try prefillChunkFrom("2048"));
    try std.testing.expectEqual(@as(usize, 4096), try prefillChunkFrom("4096"));
    for ([_][]const u8{ "0", "1024", "3072", "8192", "abc" }) |v| try std.testing.expectError(error.BadSetting, prefillChunkFrom(v));
}

test "with reply states a dropped kept state's buffer serves the next one; without them it is freed" {
    var m: Model = undefined;
    m.snap_spare = null;
    m.snap_reuse = true;
    var b: gpu.DeviceBuffer = .{ .d = undefined, .ptr = 0, .len = 0 }; // (address 0: a free calls no driver)
    m.snapGive(&b);
    try std.testing.expect(m.snap_spare != null);
    const again = try m.snapTake();
    try std.testing.expect(again.len == 0 and m.snap_spare == null);
    m.snap_reuse = false;
    m.snapGive(&b);
    try std.testing.expect(m.snap_spare == null);
}

test "the handshake's plan text is the stock one with sf-disk off, and says disk=1, edit= and image_tokens= only when set" {
    var gb: [128]u8 = undefined;
    const gather = try Model.gatherOrder(&gb, 256, true, false);
    // the stock format, byte for byte (frames= is the protocol number: the disk frames do not change it)
    const stock = "drafts=true engram=true graphs=false pool=8192 streams=1 round_rows=16 chunk_rows=2048 replay_floor=false aux=hip prefill_split=256 prefill_zip=true chunk_caps=1024/1024 phase_timer=false frames=" ++
        std.fmt.comptimePrint("{d}", .{frame_protocol}) ++
        " engram_rows=true deploy=70cfb8c bundle=c178a012 conf=abcd kv=win-fp8qd,cmp-fp4,idx-fp4 strict=true";
    var p: Model.PlanParts = .{ .drafts = true, .engram = true, .graphs = false, .pool = 8192, .streams = 1, .round_rows = 16, .replay_floor = false, .aux = "hip", .gather = gather, .engram_rows = true, .deploy = "70cfb8c", .bundle = "c178a012", .conf = "abcd", .strict = true, .disk = false };
    var buf: [512]u8 = undefined;
    try std.testing.expectEqualStrings(stock, try Model.planText(&buf, p));
    p.disk = true;
    try std.testing.expectEqualStrings(stock ++ " disk=1", try Model.planText(&buf, p));
    // a context at the pool is the stock layout; below it, the ranks compare it
    p.disk = false;
    p.context = 8192;
    try std.testing.expectEqualStrings(stock, try Model.planText(&buf, p));
    p.context = 4096;
    const split = try Model.planText(&buf, p);
    try std.testing.expect(std.mem.indexOf(u8, split, "pool=8192 context=4096 streams=1 ") != null);
    // an edited launch names its edit file's hash after disk=1, so peers and sf-disk tell it from the unedited pack
    p.context = 0;
    p.disk = true;
    p.edit = "0123456789abcdef";
    try std.testing.expectEqualStrings(stock ++ " disk=1 edit=0123456789abcdef", try Model.planText(&buf, p));
    // a cap other than the default comes last, so peers that reserved different image rows refuse each other at start
    p.image_rows = image_rows_default;
    try std.testing.expectEqualStrings(stock ++ " disk=1 edit=0123456789abcdef", try Model.planText(&buf, p));
    p.image_rows = 32768;
    try std.testing.expectEqualStrings(stock ++ " disk=1 edit=0123456789abcdef image_tokens=32768", try Model.planText(&buf, p));
    p.disk = false;
    p.edit = "";
    try std.testing.expectEqualStrings(stock ++ " image_tokens=32768", try Model.planText(&buf, p));
    // states kept inside replies come after it, only when on
    p.reply_states = true;
    try std.testing.expectEqualStrings(stock ++ " image_tokens=32768 reply_states=1", try Model.planText(&buf, p));
    p.image_rows = image_rows_default;
    try std.testing.expectEqualStrings(stock ++ " reply_states=1", try Model.planText(&buf, p));
    p.reply_states = false;
    try std.testing.expectEqualStrings(stock, try Model.planText(&buf, p));
    // TF_DS_DRAFT_EXPERTS=r9700 says so after the other settings (before keep_grain=), so a pair that differs refuses
    p.draft_experts = true;
    try std.testing.expectEqualStrings(stock ++ " draft_experts=r9700", try Model.planText(&buf, p));
    p.draft_experts = false;
    try std.testing.expect(!@hasField(Options, "disk") or (Options{ .model_dir = "", .cache_dir = "", .kit_dir = "", .rank = 0, .world = 2, .master = .{ 0, 0, 0, 0 }, .port = 0 }).disk == false);
}

test "loop plan pins LOOP_MODULE bytes across a path replacement and ignores paths when disabled" {
    if (gpu.backend != .hip) return error.SkipZigTest;
    const a = std.testing.allocator;
    const io = std.testing.io;
    var buf: [3][144]u8 = undefined;
    for (0..2) |depth| {
        const off = try Model.loopIdentity(a, io, 40, .{ .depth = depth }, "relative.hsaco", &buf[0]);
        try std.testing.expectEqualStrings("", off.key);
        try std.testing.expect(off.image == null);
    }

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(dir);
    const cfg: loop_mod.EnvConfig = .{ .depth = 2, .dir = dir };
    try std.testing.expectError(error.MissingLoopModule, Model.loopIdentity(a, io, 40, cfg, null, &buf[0]));
    try tmp.dir.createDirPath(io, "core");
    try tmp.dir.createDirPath(io, "coda");
    for (Model.loop_files) |leaf| {
        const bytes = if (std.mem.eql(u8, leaf, "loop.json"))
            \\{"format":"sushi-dsv41-loop-v1","core":[24,36]}
        else if (std.mem.endsWith(u8, leaf, ".json")) "{}" else leaf;
        try tmp.dir.writeFile(io, .{ .sub_path = leaf, .data = bytes });
    }

    // A gfx1151 ELF header without metadata stops at the parser, before any driver call.
    var elf: [64]u8 = @splat(0);
    @memcpy(elf[0..6], "\x7fELF\x02\x01");
    std.mem.writeInt(u16, elf[18..20], gpu.hsaco.em_amdgpu, .little);
    std.mem.writeInt(u32, elf[48..52], gpu.hsaco.machOf("gfx1151").?, .little);
    for ([_][]const u8{ "a.hsaco", "b.hsaco" }) |name| try tmp.dir.writeFile(io, .{ .sub_path = name, .data = &elf });
    const path = try tmp.dir.realPathFileAlloc(io, "a.hsaco", a);
    defer a.free(path);
    const other = try tmp.dir.realPathFileAlloc(io, "b.hsaco", a);
    defer a.free(other);
    const first = try Model.loopIdentity(a, io, 40, cfg, path, &buf[0]);
    defer a.free(first.image.?);
    const same = try Model.loopIdentity(a, io, 40, cfg, other, &buf[1]);
    defer a.free(same.image.?);
    try std.testing.expectEqualStrings(first.key, same.key);

    elf[48] ^= 1;
    try tmp.dir.writeFile(io, .{ .sub_path = "a.hsaco", .data = &elf });
    const changed = try Model.loopIdentity(a, io, 40, cfg, path, &buf[2]);
    defer a.free(changed.image.?);
    try std.testing.expect(!std.mem.eql(u8, first.key, changed.key));
    var d: gpu.Driver = undefined;
    var ops: ops_mod.Ops = undefined;
    ops.loop_module = null;
    try std.testing.expectError(error.NoMetadata, ops.loadLoop(a, &d, "gfx1151", first.image.?));
    try std.testing.expectError(error.NoKernelImage, ops.loadLoop(a, &d, "gfx1151", changed.image.?));
}

fn adapterIdentity(a: std.mem.Allocator, io: std.Io, n_layers: usize, cfg: loop_mod.EnvConfig, buf: []u8) ![]const u8 {
    if (!cfg.enabled()) return "";
    const dir = cfg.dir orelse return error.MissingLoopDir;
    const mode = @tagName(cfg.mode);
    const Sha = std.crypto.hash.sha2.Sha256;
    var digest = Sha.init(.{});
    try loop_mod.hashAdapterFiles(a, io, dir, n_layers, &digest);
    return Model.loopKey(buf, mode, cfg.omega, digest.finalResult());
}

test "loop identity follows optional configs and the loaded adapter layers" {
    const io = std.testing.io;
    const a = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(dir);
    const cfg: loop_mod.EnvConfig = .{ .depth = 2, .dir = dir };
    var buf: [144]u8 = undefined;
    var other: [144]u8 = undefined;

    try std.testing.expectEqualStrings("", try adapterIdentity(a, .failing, 40, .{ .dir = dir }, &buf));
    try std.testing.expectError(error.FileNotFound, adapterIdentity(a, io, 40, cfg, &buf));
    try tmp.dir.createDirPath(io, "core");
    try tmp.dir.createDirPath(io, "coda");
    try tmp.dir.writeFile(io, .{ .sub_path = "loop.json", .data =
        \\{"format":"sushi-dsv41-loop-v1","core":[24,36],"adapters":{"coda":{"layers":[]}}}
    });
    try tmp.dir.writeFile(io, .{ .sub_path = "entry.safetensors", .data = "entry" });
    try tmp.dir.writeFile(io, .{ .sub_path = "core/adapter_config.json", .data = "{}" });
    try tmp.dir.writeFile(io, .{ .sub_path = "core/adapter.safetensors", .data = "core" });
    try tmp.dir.writeFile(io, .{ .sub_path = "coda/adapter_config.json", .data =
        \\{"adapter_layers":[37]}
    });
    try tmp.dir.writeFile(io, .{ .sub_path = "coda/adapter.safetensors", .data = "coda" });
    // The original six-file digest, independent of the staging directory.
    const complete = try adapterIdentity(a, io, 40, cfg, &buf);
    try std.testing.expectEqualStrings(" loop=2:think:0:44beb0cba650d1dcd10a2a794a7b7d3fb6e3daa83e072045bdbebdbf0cd70b9b", complete);

    try tmp.dir.writeFile(io, .{ .sub_path = "core/adapter_config.json", .data =
        \\{"adapter_layers":[]}
    });
    try tmp.dir.deleteFile(io, "core/adapter.safetensors");
    try std.testing.expectEqual(@as(u64, 1) << 37, try loop_mod.sharedLayerMask(a, io, 40, cfg));
    const skipped = try adapterIdentity(a, io, 40, cfg, &other);
    try std.testing.expect(!std.mem.eql(u8, complete, skipped));

    try tmp.dir.writeFile(io, .{ .sub_path = "core/adapter.safetensors", .data = "core" });
    try tmp.dir.deleteFile(io, "core/adapter_config.json");
    try std.testing.expectEqual(@as(u64, 0xfff) << 24 | @as(u64, 1) << 37, try loop_mod.sharedLayerMask(a, io, 40, cfg));
    const fallback = try adapterIdentity(a, io, 40, cfg, &other);
    try std.testing.expect(!std.mem.eql(u8, complete, fallback));
    try tmp.dir.deleteFile(io, "coda/adapter.safetensors");
    try std.testing.expectError(error.FileNotFound, adapterIdentity(a, io, 40, cfg, &buf));

    try tmp.dir.deleteFile(io, "coda/adapter_config.json");
    try std.testing.expectEqual(@as(u64, 0xfff) << 24, try loop_mod.sharedLayerMask(a, io, 40, cfg));
    const empty = try adapterIdentity(a, io, 40, cfg, &buf);
    try tmp.dir.writeFile(io, .{ .sub_path = "coda/adapter.safetensors", .data = "unused" });
    try std.testing.expectEqualStrings(empty, try adapterIdentity(a, io, 40, cfg, &other));
    try tmp.dir.writeFile(io, .{ .sub_path = "core/adapter.safetensors", .data = "changed" });
    try std.testing.expect(!std.mem.eql(u8, empty, try adapterIdentity(a, io, 40, cfg, &other)));
    try tmp.dir.deleteFile(io, "core/adapter.safetensors");
    try std.testing.expectError(error.FileNotFound, adapterIdentity(a, io, 40, cfg, &other));
}

test "loop identity distinguishes missing config slots and propagates input errors" {
    const io = std.testing.io;
    const a = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(dir);
    const cfg: loop_mod.EnvConfig = .{ .depth = 2, .dir = dir };
    var buf: [144]u8 = undefined;
    var other: [144]u8 = undefined;

    // No adapted layers. Moving the same config between parts leaves the
    // sequence of present file hashes identical.
    try tmp.dir.writeFile(io, .{ .sub_path = "loop.json", .data =
        \\{"format":"sushi-dsv41-loop-v1","core":[24,40],"adapters":{"core":{"layers":[]}}}
    });
    try std.testing.expectError(error.FileNotFound, adapterIdentity(a, io, 40, cfg, &buf));
    try tmp.dir.writeFile(io, .{ .sub_path = "entry.safetensors", .data = "entry" });
    try tmp.dir.createDirPath(io, "core");
    try tmp.dir.writeFile(io, .{ .sub_path = "core/adapter_config.json", .data = "{}" });
    const first = try adapterIdentity(a, io, 40, cfg, &buf);
    try tmp.dir.rename("core", tmp.dir, "coda", io);
    try std.testing.expect(!std.mem.eql(u8, first, try adapterIdentity(a, io, 40, cfg, &other)));

    try tmp.dir.writeFile(io, .{ .sub_path = "coda/adapter_config.json", .data = "[]" });
    try std.testing.expectError(error.BadLoopConfig, adapterIdentity(a, io, 40, cfg, &buf));
    try tmp.dir.writeFile(io, .{ .sub_path = "coda/adapter_config.json", .data = "!" });
    try std.testing.expectError(error.SyntaxError, adapterIdentity(a, io, 40, cfg, &buf));
    try tmp.dir.deleteFile(io, "coda/adapter_config.json");
    try tmp.dir.writeFile(io, .{ .sub_path = "core", .data = "" });
    try std.testing.expectError(error.NotDir, adapterIdentity(a, io, 40, cfg, &buf));
}
test "loop plan separates the sf-disk namespace and chain by actual adapter, omega and mode" {
    const di = @import("disk_identity.zig");
    var host = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer host.deinit();
    const a = host.allocator();
    var plan_buf: [768]u8 = undefined;
    var key: [144]u8 = undefined;
    var p: Model.PlanParts = .{ .drafts = true, .engram = true, .graphs = true, .pool = 524288, .streams = 4, .round_rows = 16, .replay_floor = false, .aux = "hip", .gather = "prefill_zip=true", .engram_rows = true, .deploy = "a", .bundle = "b", .conf = "c", .strict = true, .disk = true, .edit = "xyz" };
    var parts: di.Parts = .{ .rank = 0, .world = 2, .deploy = "a", .bundle = "b", .kit_sha256 = "k", .hip_runtime = 1, .arch = "gfx1151", .plan = "", .engram = "e", .token_map = "t", .ds_kit = "d", .window = 128, .snap_bytes = 1, .planes = "" };
    var ids: [5][]const u8 = undefined;
    var seeds: [5][]const u8 = undefined;
    for (0..5) |i| {
        if (i != 0) p.loop_key = try Model.loopKey(&key, if (i == 3) "effort_think" else "think", if (i == 2) 0.15 else 0, @splat(if (i == 4) 1 else 0));
        parts.plan = try Model.planText(&plan_buf, p);
        ids[i] = try di.identityText(a, parts);
        seeds[i] = try di.seedText(a, parts);
        for (0..i) |j| {
            try std.testing.expect(!std.mem.eql(u8, ids[i], ids[j]));
            try std.testing.expect(!std.mem.eql(u8, seeds[i], seeds[j]));
        }
    }
}

test "TF_DS_DRAFT_EXPERTS=r9700 is in the handshake's plan and in neither sf-disk's namespace nor its chain seed" {
    const di = @import("disk_identity.zig");
    var gb: [128]u8 = undefined;
    const gather = try Model.gatherOrder(&gb, 256, true, false);
    var p: Model.PlanParts = .{ .drafts = true, .engram = true, .graphs = true, .pool = 8192, .streams = 8, .round_rows = 16, .replay_floor = false, .aux = "hip", .gather = gather, .engram_rows = true, .deploy = "70cfb8c", .bundle = "c178a012", .conf = "abcd", .strict = false, .disk = true, .r9700 = true };
    var ob: [512]u8 = undefined;
    var nb: [512]u8 = undefined;
    const off = try Model.planText(&ob, p);
    try std.testing.expect(std.mem.indexOf(u8, off, "draft_experts") == null); // off: today's text
    p.draft_experts = true;
    const on = try Model.planText(&nb, p);
    try std.testing.expect(std.mem.endsWith(u8, on, " r9700=shared draft_experts=r9700")); // the peers compare it
    // a pair that turns it on or off keeps its states on disk: the same namespace, the same chain
    const a = std.testing.allocator;
    var parts: di.Parts = .{ .rank = 0, .world = 2, .deploy = "70cfb8c", .bundle = "c178a012", .kit_sha256 = "k", .hip_runtime = 1, .arch = "gfx1151", .plan = off, .engram = "none", .token_map = "none", .ds_kit = "d", .window = 128, .snap_bytes = 1, .planes = "" };
    const id_off = try di.identityText(a, parts);
    defer a.free(id_off);
    const seed_off = try di.seedText(a, parts);
    defer a.free(seed_off);
    parts.plan = on;
    const id_on = try di.identityText(a, parts);
    defer a.free(id_on);
    const seed_on = try di.seedText(a, parts);
    defer a.free(seed_on);
    try std.testing.expectEqualStrings(id_off, id_on);
    try std.testing.expectEqualStrings(seed_off, seed_on);
    // and so does a pair started with and without the decode offload (TF_DS_R9700=shared): a prompt pass's bytes are
    // the same either way; only the prompt tail on the card (its own token) gets a namespace of its own
    p.draft_experts = false;
    p.r9700 = false;
    var pb: [512]u8 = undefined;
    const plain = try Model.planText(&pb, p);
    try std.testing.expect(std.mem.indexOf(u8, plain, "r9700") == null);
    parts.plan = plain;
    const id_plain = try di.identityText(a, parts);
    defer a.free(id_plain);
    const seed_plain = try di.seedText(a, parts);
    defer a.free(seed_plain);
    try std.testing.expectEqualStrings(id_off, id_plain);
    try std.testing.expectEqualStrings(seed_off, seed_plain);
    var tb: [600]u8 = undefined;
    parts.plan = try std.fmt.bufPrint(&tb, "{s} r9_tail_v2=1", .{off});
    const id_tail = try di.identityText(a, parts);
    defer a.free(id_tail);
    try std.testing.expect(!std.mem.eql(u8, id_off, id_tail));
}

test "HEAD_ARGMAX check refuses a tie resolved to the wrong rank on a later row" {
    const lower: u32 = 64639;
    const upper: u32 = 64640;
    const full = [_]u32{ 17, lower, 23 };
    try Model.compareHeadIds(1, &full, &full);
    try std.testing.expectError(error.HeadArgmaxMismatch, Model.compareHeadIds(1, &.{ 17, upper, 23 }, &full));
}

test "HEAD_ARGMAX only uses compact pairs for all-greedy unconstrained windows" {
    const expect = std.testing.expectEqual;
    try expect(round.HeadMode.full, decodeHead(.off, true, false, false));
    try expect(round.HeadMode.argmax, decodeHead(.on, true, false, false));
    try expect(round.HeadMode.full, decodeHead(.on, true, false, true));
    try expect(round.HeadMode.check, decodeHead(.check, true, false, true));
    for ([_]HeadArgmax{ .on, .check }) |setting| {
        try expect(round.HeadMode.full, decodeHead(setting, false, false, false));
        try expect(round.HeadMode.full, decodeHead(setting, true, true, false));
    }
}

test "HEAD_ARGMAX: unset/empty/0 keeps the stock plan; 1 and check alter the handshake but not sf-disk" {
    try std.testing.expectEqual(HeadArgmax.off, try headArgmaxFrom(null));
    try std.testing.expectEqual(HeadArgmax.off, try headArgmaxFrom(""));
    try std.testing.expectEqual(HeadArgmax.off, try headArgmaxFrom("0"));
    try std.testing.expectEqual(HeadArgmax.on, try headArgmaxFrom("1"));
    try std.testing.expectEqual(HeadArgmax.check, try headArgmaxFrom("check"));
    try std.testing.expectError(error.BadSetting, headArgmaxFrom("2"));
    try std.testing.expectError(error.BadSetting, headArgmaxFrom("on"));
    try std.testing.expect(frame_protocol == 10); // snap_save answers also with the head off
    const di = @import("disk_identity.zig");
    var gb: [128]u8 = undefined;
    const gather = try Model.gatherOrder(&gb, 256, true, false);
    const stock = "drafts=true engram=true graphs=true pool=8192 streams=4 round_rows=16 chunk_rows=2048 replay_floor=false aux=hip prefill_split=256 prefill_zip=true chunk_caps=1024/1024 phase_timer=false frames=" ++
        std.fmt.comptimePrint("{d}", .{frame_protocol}) ++
        " engram_rows=true deploy=fixture bundle=bundle conf=conf kv=win-fp8qd,cmp-fp4,idx-fp4 strict=false disk=1";
    var p: Model.PlanParts = .{ .drafts = true, .engram = true, .graphs = true, .pool = 8192, .streams = 4, .round_rows = 16, .replay_floor = false, .aux = "hip", .gather = gather, .engram_rows = true, .deploy = "fixture", .bundle = "bundle", .conf = "conf", .strict = false, .disk = true };
    var ob: [512]u8 = undefined;
    const off = try Model.planText(&ob, p);
    try std.testing.expectEqualStrings(stock, off); // off: today's text, byte for byte
    var nb: [512]u8 = undefined;
    const a = std.testing.allocator;
    var parts: di.Parts = .{ .rank = 0, .world = 2, .deploy = "fixture", .bundle = "bundle", .kit_sha256 = "k", .hip_runtime = 1, .arch = "gfx1151", .plan = off, .engram = "none", .token_map = "none", .ds_kit = "d", .window = 128, .snap_bytes = 1, .planes = "" };
    const id_off = try di.identityText(a, parts);
    defer a.free(id_off);
    const seed_off = try di.seedText(a, parts);
    defer a.free(seed_off);
    inline for (.{ .{ HeadArgmax.on, stock ++ " head_argmax=1" }, .{ HeadArgmax.check, stock ++ " head_argmax=check head_ack=1" } }) |c| {
        p.head_argmax = c[0];
        parts.plan = try Model.planText(&nb, p);
        try std.testing.expectEqualStrings(c[1], parts.plan);
        const id = try di.identityText(a, parts);
        defer a.free(id);
        const seed = try di.seedText(a, parts);
        defer a.free(seed);
        try std.testing.expectEqualStrings(id_off, id);
        try std.testing.expectEqualStrings(seed_off, seed);
    }
}

test "TF_DS_ROUND_ENGRAM_ROWS: off keeps the stock plan; 1 and check come after head_argmax=, before the loop key" {
    var gb: [128]u8 = undefined;
    const gather = try Model.gatherOrder(&gb, 256, true, false);
    const stock = "drafts=true engram=true graphs=false pool=8192 streams=1 round_rows=16 chunk_rows=2048 replay_floor=false aux=hip prefill_split=256 prefill_zip=true chunk_caps=1024/1024 phase_timer=false frames=" ++
        std.fmt.comptimePrint("{d}", .{frame_protocol}) ++
        " engram_rows=true deploy=70cfb8c bundle=c178a012 conf=abcd kv=win-fp8qd,cmp-fp4,idx-fp4 strict=true";
    var p: Model.PlanParts = .{ .drafts = true, .engram = true, .graphs = false, .pool = 8192, .streams = 1, .round_rows = 16, .replay_floor = false, .aux = "hip", .gather = gather, .engram_rows = true, .deploy = "70cfb8c", .bundle = "c178a012", .conf = "abcd", .strict = true, .disk = false };
    var buf: [768]u8 = undefined; // Model.open's plan buffer
    try std.testing.expectEqualStrings(stock, try Model.planText(&buf, p)); // the default: today's text, byte for byte
    p.round_engram = .split;
    try std.testing.expectEqualStrings(stock ++ " round_engram_rows=1", try Model.planText(&buf, p));
    p.head_argmax = .check;
    p.round_engram = .check;
    try std.testing.expectEqualStrings(stock ++ " head_argmax=check head_ack=1 round_engram_rows=check", try Model.planText(&buf, p));
    var key: [144]u8 = undefined;
    p.loop_key = try Model.loopKey(&key, "effort_think", 0.15, @splat(1));
    const with_loop = try Model.planText(&buf, p);
    try std.testing.expect(std.mem.endsWith(u8, with_loop, " round_engram_rows=check" ++ " loop=2:effort_think:3e19999a:0101010101010101010101010101010101010101010101010101010101010101"));
    // every optional setting at its longest still fits Model.open's buffer
    const id16 = "0123456789abcdef";
    const longest = try Model.planText(&buf, .{ .loop_key = p.loop_key, .drafts = false, .engram = false, .graphs = false, .pool = 16777216, .context = 10485760, .streams = max_streams, .round_rows = 48, .replay_floor = false, .aux = "index,hc,gate,idxw,rope", .gather = try Model.gatherOrder(&gb, chunk_rows, false, false), .engram_rows = false, .deploy = id16, .bundle = id16, .conf = id16, .strict = false, .disk = true, .edit = "dual3-" ++ id16, .hc_inline = true, .image_rows = image_rows_max, .shared_fuse = true, .r9700 = true, .embed_link = true, .draft_experts = true, .keep_grain = 16, .vision = id16 ++ "-" ++ id16, .head_argmax = .check, .round_engram = .check });
    try std.testing.expect(std.mem.indexOf(u8, longest, " head_ack=1 round_engram_rows=check loop=2:") != null);
}

test "TF_DS_HC_INLINE is resolved before any Round: off keeps the stock plan and namespace, on changes both" {
    const env = struct {
        extern "c" fn setenv(name: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) c_int;
        extern "c" fn unsetenv(name: [*:0]const u8) c_int;
    };
    defer _ = env.unsetenv(tri_hc.inline_env);
    defer tri_hc.inline_mix = false;
    const di = @import("disk_identity.zig");
    var gb: [128]u8 = undefined;
    const gather = try Model.gatherOrder(&gb, 256, true, false);
    const stock = "drafts=true engram=true graphs=true pool=8192 streams=4 round_rows=16 chunk_rows=2048 replay_floor=false aux=hip prefill_split=256 prefill_zip=true chunk_caps=1024/1024 phase_timer=false frames=" ++
        std.fmt.comptimePrint("{d}", .{frame_protocol}) ++
        " engram_rows=true deploy=70cfb8c bundle=c178a012 conf=abcd kv=win-fp8qd,cmp-fp4,idx-fp4 strict=false disk=1";
    var p: Model.PlanParts = .{ .drafts = true, .engram = true, .graphs = true, .pool = 8192, .streams = 4, .round_rows = 16, .replay_floor = false, .aux = "hip", .gather = gather, .engram_rows = true, .deploy = "70cfb8c", .bundle = "c178a012", .conf = "abcd", .strict = false, .disk = true };
    // what Model.open does before identity (no Round), then the plan text identity builds from that same variable
    var ob: [512]u8 = undefined;
    var nb: [512]u8 = undefined;
    _ = env.unsetenv(tri_hc.inline_env);
    tri_hc.inline_mix = true; // (a stale value: the resolution overwrites it)
    try std.testing.expect(!try Model.resolveHcInline());
    try std.testing.expect(!tri_hc.inline_mix);
    p.hc_inline = tri_hc.inline_mix;
    const off = try Model.planText(&ob, p);
    try std.testing.expectEqualStrings(stock, off); // off: today's text, byte for byte
    _ = env.setenv(tri_hc.inline_env, "0", 1);
    try std.testing.expect(!try Model.resolveHcInline());
    _ = env.setenv(tri_hc.inline_env, "1", 1);
    try std.testing.expect(try Model.resolveHcInline());
    try std.testing.expect(tri_hc.inline_mix);
    p.hc_inline = tri_hc.inline_mix;
    const on = try Model.planText(&nb, p);
    try std.testing.expectEqualStrings(stock ++ " hc_inline=1", on);
    // a value other than 0 or 1 is refused, and leaves the variable as it was
    _ = env.setenv(tri_hc.inline_env, "yes", 1);
    try std.testing.expectError(error.BadSetting, Model.resolveHcInline());
    _ = env.setenv(tri_hc.inline_env, "", 1);
    try std.testing.expectError(error.BadSetting, Model.resolveHcInline());
    try std.testing.expect(tri_hc.inline_mix);
    // sf-disk's namespace and chain seed (conf= dropped from both): the two settings never share a directory or a chain
    const a = std.testing.allocator;
    var parts: di.Parts = .{ .rank = 0, .world = 2, .deploy = "70cfb8c", .bundle = "c178a012", .kit_sha256 = "k", .hip_runtime = 1, .arch = "gfx1151", .plan = off, .engram = "none", .token_map = "none", .ds_kit = "d", .window = 128, .snap_bytes = 1, .planes = "" };
    const id_off = try di.identityText(a, parts);
    defer a.free(id_off);
    const seed_off = try di.seedText(a, parts);
    defer a.free(seed_off);
    try std.testing.expect(std.mem.indexOf(u8, id_off, "hc_inline") == null);
    parts.plan = on;
    const id_on = try di.identityText(a, parts);
    defer a.free(id_on);
    const seed_on = try di.seedText(a, parts);
    defer a.free(seed_on);
    try std.testing.expect(!std.mem.eql(u8, id_off, id_on));
    try std.testing.expect(!std.mem.eql(u8, seed_off, seed_on));
    try std.testing.expect(std.mem.indexOf(u8, id_on, "\nplan.hc_inline=1\n") != null);
    try std.testing.expect(std.mem.indexOf(u8, seed_on, "\nplan.hc_inline=1\n") != null);
    // the namespace's directory name (pd.namespaceOf) differs too
    const pd = @import("core").prompt_disk;
    try std.testing.expect(!std.mem.eql(u8, &pd.namespaceOf(id_off), &pd.namespaceOf(id_on)));
}

/// TF_DS_ENGRAM_ROW_CACHE_MIB: the dense Engram row cache's MiB on this rank; unset, empty or 0: none.
fn rowCacheMib() !?usize {
    const v = std.mem.span(std.c.getenv("TF_DS_ENGRAM_ROW_CACHE_MIB") orelse return null);
    if (v.len == 0) return null;
    const mib = std.fmt.parseInt(usize, v, 10) catch return error.BadSetting;
    if (mib > 1 << 16) return error.BadSetting;
    return if (mib == 0) null else mib;
}

/// The row cache for the prompt Engram layers' tables (the widest rows), gathers of up to `cap` rows.
fn engramCache(gpa: std.mem.Allocator, io: std.Io, tables: *const engram_io.Tables, c: *const Config, mib: usize, cap: usize) !*engram_cache.RowCache {
    var rw: usize = 0;
    var rs: usize = 0;
    for (c.engram_layers.slice()[0..@min(2, c.engram_layers.slice().len)]) |li| {
        const t = tables.layers.get(li) orelse return error.MissingEngramTable;
        rw = @max(rw, t.row_w);
        rs = @max(rs, t.row_s);
    }
    return engram_cache.RowCache.init(gpa, io, mib << 20, rw, rs, cap);
}

test "split index rows leave the original plan intact when off and isolate both enabled modes" {
    var p: Model.PlanParts = .{ .drafts = true, .engram = true, .graphs = true, .pool = 1048576, .streams = 8, .round_rows = 16, .replay_floor = false, .aux = "hip", .gather = "zip", .engram_rows = true, .deploy = "candidate", .bundle = "same", .conf = "same", .strict = false, .disk = true };
    var a: [1024]u8 = undefined;
    var b: [1024]u8 = undefined;
    const off = try Model.planText(&a, p);
    try std.testing.expect(std.mem.indexOf(u8, off, "prefill_index_rows") == null);
    p.index_rows = .split;
    const split = try Model.planText(&b, p);
    try std.testing.expect(std.mem.startsWith(u8, split, off));
    try std.testing.expect(std.mem.endsWith(u8, split, " prefill_index_rows=1"));
    p.index_rows = .check;
    const check = try Model.planText(&b, p);
    try std.testing.expect(std.mem.startsWith(u8, check, off));
    try std.testing.expect(std.mem.endsWith(u8, check, " prefill_index_rows=check"));
    p.index_rows = .off;
    p.engram_pipe = true;
    const epipe = try Model.planText(&b, p);
    try std.testing.expect(std.mem.endsWith(u8, epipe, " engram_pipe=1"));
    p.engram_pipe = false;
    p.moe_atomic = true;
    const matom = try Model.planText(&b, p);
    try std.testing.expect(std.mem.endsWith(u8, matom, " prefill_moe_atomic=1"));
    _ = engram_prefetch;
}

test "the plan text names the vision files' hashes only when set" {
    var gb: [128]u8 = undefined;
    var buf: [768]u8 = undefined;
    var want: [768]u8 = undefined;
    var p: Model.PlanParts = .{ .drafts = true, .engram = true, .graphs = true, .pool = 8192, .streams = 4, .round_rows = 16, .replay_floor = false, .aux = "hip", .gather = try Model.gatherOrder(&gb, chunk_rows, false, false), .engram_rows = true, .deploy = "a", .bundle = "b", .conf = "c", .strict = false, .disk = true };
    const stock = try std.fmt.bufPrint(&want, "{s}", .{try Model.planText(&buf, p)});
    try std.testing.expect(std.mem.indexOf(u8, stock, "vision") == null);
    p.vision = Model.visionId("0123456789abcdef-fedcba9876543210 rest");
    var want2: [768]u8 = undefined;
    try std.testing.expectEqualStrings(try std.fmt.bufPrint(&want2, "{s} vision=0123456789abcdef-fedcba9876543210", .{stock}), try Model.planText(&buf, p));
    p.vision = Model.visionId(null);
    try std.testing.expect(std.mem.endsWith(u8, try Model.planText(&buf, p), " vision=-"));
}
