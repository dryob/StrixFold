// SPDX-License-Identifier: Apache-2.0
// Ported from Mikehutu/Looped-DeepSeek-v4.1-Flash-2x-DGX-Sparks, patches 0069, 0070, 0073–0075.
//! DeepSeek-V4.1-Flash recurrent-depth loop adapter (`sushi-dsv41-loop-v1`, e.g. R5-A@300 / R4-B'@200)
//! and LoopCD-Hidden (arXiv:2610.02185) runtime state, TP2 weight sharding, and GPU op helpers.
//!
//! HIP runtime: LOOP_PASSES=0/1 preserves stock execution; 2 uses entry.p1.
//! LOOP_DIR selects the adapter; LOOP_CD_OMEGA sets hidden contrast strength.
//! LOOP_MODE selects the serving gate (think or effort_think).
const std = @import("std");
const gpu = @import("gpu");
const core = @import("core");
const Config = @import("config.zig").Config;
const max_layers = @import("config.zig").max_layers;
const plan = @import("plan.zig");
const weights = @import("weights.zig");
const prompt = @import("prompt.zig");
const dense = @import("dense.zig");
const exl3_linear = @import("exl3_linear.zig");

pub const entry_eps: f32 = 1e-6;
pub const max_depth: usize = 4;
pub const tile_rows: usize = 64; // One tile covers a decode round (<=48 rows).

pub const CdRef = enum { prev, first };
pub const Mode = enum { think, effort_think };

pub const EnvConfig = struct {
    depth: usize = 1,
    dir: ?[]const u8 = null,
    omega: f32 = 0.0,
    cd_ref: CdRef = .prev,
    zero: bool = false,
    replay: bool = true,
    margin_tau: f32 = 0.0,
    fp32_lora: bool = false,
    probe_path: ?[:0]const u8 = null,
    mode: Mode = .think,
    valid: bool = true,

    pub fn enabled(self: EnvConfig) bool {
        return self.depth > 1;
    }

    pub fn fromEnv() EnvConfig {
        var cfg: EnvConfig = .{};
        if (std.c.getenv("LOOP_PASSES")) |v| {
            cfg.depth = std.fmt.parseInt(usize, std.mem.span(v), 10) catch {
                cfg.valid = false;
                return cfg;
            };
        }
        if (!cfg.enabled()) return cfg;
        if (std.c.getenv("LOOP_DIR")) |v| {
            const dir = std.mem.span(v);
            if (dir.len != 0) cfg.dir = dir;
        }
        if (std.c.getenv("LOOP_CD_OMEGA")) |v| {
            cfg.omega = std.fmt.parseFloat(f32, std.mem.span(v)) catch std.math.nan(f32);
            if (!std.math.isFinite(cfg.omega)) cfg.valid = false;
        }
        if (std.c.getenv("LOOP_MODE")) |v| {
            const mode = std.mem.span(v);
            if (std.mem.eql(u8, mode, "think")) {
                cfg.mode = .think;
            } else if (std.mem.eql(u8, mode, "effort_think")) {
                cfg.mode = .effort_think;
            } else {
                cfg.valid = false;
            }
        }
        return cfg;
    }
};

pub const Pair = struct {
    a: u64 = 0, // [in_dim, rank], BF16 by default
    b: u64 = 0, // [rank, out_dim], BF16 with scale folded by default
    in_dim: u32 = 0,
    out_dim: u32 = 0,
    rank: u32 = 0,
};

pub const EntryWeights = struct {
    gs: u64 = 0, // fp32 [hc, D]
    gm: u64 = 0, // fp32 [hc, D]
    a: u64 = 0, // fp32 [2*D, entry_rank]
    b: u64 = 0, // fp32 [entry_rank, D]
    rank: u32 = 0,
    is_zero: bool = false,
};

pub const LayerLora = struct {
    wq_a: ?Pair = null,
    wq_b: ?Pair = null,
    wkv: ?Pair = null,
    wo_a: [4]?Pair = @splat(null),
    wo_a_groups: u32 = 0,
    wo_b: ?Pair = null,
    w1: ?Pair = null,
    w3: ?Pair = null,
    w2: ?Pair = null,
    // Pre-scaled BF16 Tensor-Core fused projections (populated when !cfg.fp32_lora):
    wqa_wkv_a: u64 = 0, // bf16 [hidden, 2 * r]
    w1_w3_a: u64 = 0, // bf16 [hidden, 2 * r]
    w1_w3_b: u64 = 0, // bf16 [2, r, inter_local] (pre-scaled, stacked for strided-batched GEMM)
    wo_a_batched_a: u64 = 0, // bf16 [wo_a_groups, wo_a_in, r]
    wo_a_batched_b: u64 = 0, // bf16 [wo_a_groups, r, o_lora] (pre-scaled)
};

pub const State = struct {
    gpa: std.mem.Allocator,
    cfg: EnvConfig,
    core_start: usize,
    core_end: usize,
    trained_passes: usize,
    entry_rank: usize,
    lora_rank: usize,
    lora_scale: f32,
    control: bool,
    ch_cap: usize = 0, // capacity of the prompt boundary buffers

    entries: [max_depth]EntryWeights = @splat(.{}),
    layers: [max_layers]?LayerLora = @splat(null),
    buffers: std.ArrayList(gpu.DeviceBuffer) = .empty,
    weight_bytes: u64 = 0,

    // Per-pass SWA window rings (passes 1 .. depth-1): full layer arrays with [core_start..core_end) replaced
    // by dedicated per-pass device buffers (streams * ringBytes each).
    pass_rings: [max_depth - 1][max_layers]u64 = @splat(@splat(0)),
    pass_ring_views: [max_depth - 1][max_layers]u64 = @splat(@splat(0)),

    // Boundary buffers for decode rounds (R <= round.max_rows)
    rd_anchor_h: u64 = 0, // bf16 [R_max, hc, D]
    rd_s_first: u64 = 0, // bf16 [R_max, hc, D] (allocated when omega != 0 and cd_ref == .first)
    rd_s_prev: u64 = 0, // bf16 [R_max, hc, D] (allocated when omega != 0 and cd_ref == .prev)
    rd_anchor_pre: u64 = 0, // fp32 [R_max, hc]

    // Boundary buffers for prompt chunks (n <= chunk_rows)
    ch_anchor_h: u64 = 0, // bf16 [cap, hc, D]
    ch_s_first: u64 = 0, // bf16 [cap, hc, D]
    ch_s_prev: u64 = 0, // bf16 [cap, hc, D]
    ch_anchor_pre: u64 = 0, // fp32 [cap, hc]

    // Tiled WorkspaceEntry and LoRA scratch
    ws_pair: u64 = 0, // fp32 [tile_rows * hc, 2 * D]
    ws_shat: u64 = 0, // fp32 [tile_rows * hc, D]
    ws_mid: u64 = 0, // fp32 [tile_rows * hc, max(entry_rank, lora_rank)]
    ws_delta: u64 = 0, // fp32 [tile_rows, hc * D] (or max(hc * D, wq_b_local_out) when fp32_lora)
    lora_xf: u64 = 0, // fp32 [tile_rows, D] (only allocated when fp32_lora)
    ws_mid_bf16: u64 = 0, // bf16 [tile_rows * max(2, wo_a_groups) * lora_rank] (allocated when !fp32_lora)

    // Unfused shared-expert scratch (L24..39 when LoRA is active)
    sh_g: u64 = 0, // bf16 [tile_rows, inter_local]
    sh_u: u64 = 0, // bf16 [tile_rows, inter_local]
    sh_act: u64 = 0, // bf16 [tile_rows, inter_local]
    sh_d_rd: u64 = 0, // fp32 [tile_rows, D], used for both decode and prefill
    sh_xh: u64 = 0, // rotated input for two EXL3 strip calls
    sh_z: u64 = 0, // grouped EXL3 split-K partials
    sh_counters: [3]u64 = @splat(0),

    /// Opens and shards the loop adapter for T=2; returns null for stock T=0/1.
    pub fn open(
        gpa: std.mem.Allocator,
        io: std.Io,
        d: *const gpu.Driver,
        e: *const prompt.Engine,
        arena: *prompt.Arena,
        base_rings: []const u64,
        streams: usize,
        sp: plan.Split,
        chunk_cap: usize,
    ) !?*State {
        const cfg = EnvConfig.fromEnv();
        if (!cfg.valid) return error.BadLoopConfig;
        if (!cfg.enabled()) return null;
        if (cfg.depth != 2) return error.UnsupportedLoopDepth;
        if (comptime gpu.backend != .hip) return error.UnsupportedLoopBackend;
        if (e.blas.api.hipblasGemmStridedBatchedEx == null) return error.MissingSymbol;
        if (sp.world != 2 or sp.rank >= sp.world or sp.pair != null) return error.Loop2DNotPortedYet;
        const dir = cfg.dir orelse {
            std.log.err("dsv41-loop: LOOP_PASSES={d} requires LOOP_DIR", .{cfg.depth});
            return error.MissingLoopDir;
        };

        const st = try gpa.create(State);
        st.* = .{
            .gpa = gpa,
            .cfg = cfg,
            .core_start = 0,
            .core_end = 0,
            .trained_passes = 0,
            .entry_rank = 0,
            .lora_rank = 0,
            .lora_scale = 2.0,
            .control = false,
        };
        errdefer st.deinit();

        // 1. Validate the export before opening any tensor file.
        var host_arena = std.heap.ArenaAllocator.init(gpa);
        defer host_arena.deinit();
        const inputs = try readAdapterInputs(host_arena.allocator(), io, dir, e.c.layers);
        const obj = inputs.obj;
        st.core_start = inputs.bounds[0];
        st.core_end = inputs.bounds[1];
        st.trained_passes = try metaInt(obj.get("passes"));
        st.entry_rank = try metaInt(obj.get("entry_rank"));
        st.lora_rank = try metaInt(obj.get("lora_rank"));
        const hidden = try metaInt(obj.get("hidden"));
        const hc_mult = try metaInt(obj.get("hc_mult"));
        if (obj.get("lora_scale")) |sv| {
            st.lora_scale = switch (sv) {
                .float => |f| @floatCast(f),
                .integer => |i| @floatFromInt(i),
                else => return error.BadLoopConfig,
            };
        }
        if (obj.get("control")) |cv| {
            if (cv == .bool) st.control = cv.bool;
        }
        if (obj.get("delta_rms_match")) |dv| {
            if (dv == .bool and dv.bool) return error.UnsupportedLoopConfig;
        }
        const c = e.c;
        if (hidden != c.hidden or hc_mult != c.hc or base_rings.len != c.layers or
            sp.woAGroups(c.*)[1] != 4 or c.o_groups != 8 or c.heads % c.o_groups != 0 or c.expert_width % 2 != 0)
            return error.LoopShapeMismatch;
        if (st.trained_passes < cfg.depth or st.trained_passes > max_depth or
            st.entry_rank == 0 or st.entry_rank > c.hidden or st.lora_rank == 0 or st.lora_rank > c.hidden or
            !std.math.isFinite(st.lora_scale)) return error.BadLoopConfig;

        // 2. Load entry.safetensors
        var ef = try core.safetensors.File.open(gpa, io, inputs.entry_path);
        defer ef.close(io);
        var kb: [128]u8 = undefined;
        for (1..cfg.depth) |q| {
            const gs_t = ef.get(try std.fmt.bufPrint(&kb, "entry.p{d}.gs", .{q})) orelse return error.MissingLoopTensor;
            const gm_t = ef.get(try std.fmt.bufPrint(&kb, "entry.p{d}.gm", .{q})) orelse return error.MissingLoopTensor;
            const a_t = ef.get(try std.fmt.bufPrint(&kb, "entry.p{d}.a", .{q})) orelse return error.MissingLoopTensor;
            const b_t = ef.get(try std.fmt.bufPrint(&kb, "entry.p{d}.b", .{q})) orelse return error.MissingLoopTensor;
            if (!gs_t.is(.f32, &.{ c.hc, c.hidden }) or !gm_t.is(.f32, &.{ c.hc, c.hidden }) or
                !a_t.is(.f32, &.{ 2 * c.hidden, st.entry_rank }) or !b_t.is(.f32, &.{ st.entry_rank, c.hidden }))
            {
                return error.LoopShapeMismatch;
            }
            const gs_zero = cfg.zero or isAllZeroF32(gs_t.bytes);
            const gm_zero = cfg.zero or isAllZeroF32(gm_t.bytes);
            st.entries[q] = .{
                .gs = try st.uploadBytes(d, gs_t.bytes, cfg.zero),
                .gm = try st.uploadBytes(d, gm_t.bytes, cfg.zero),
                .a = try st.uploadBytes(d, a_t.bytes, false),
                .b = try st.uploadBytes(d, b_t.bytes, false),
                .rank = @intCast(st.entry_rank),
                .is_zero = gs_zero and gm_zero,
            };
        }

        // 3. Load core & coda LoRA safetensors with TP2 sharding (respecting subset coda layers e.g. v41-000060 L36..37)
        const core_cnt = try st.loadAdapterPart(io, d, inputs.core, c, sp);
        const coda_cnt = try st.loadAdapterPart(io, d, inputs.coda, c, sp);

        // 4. Allocate per-pass SWA window rings for passes 1 .. depth-1
        const rb = e.ringBytes();
        for (0..cfg.depth - 1) |pi| {
            for (0..c.layers) |li| {
                if (li >= st.core_start and li < st.core_end) {
                    const ptr = try arena.take(streams * rb);
                    try gpu.fill8Async(d, e.s.handle, ptr, 0, streams * rb);
                    st.pass_rings[pi][li] = ptr;
                } else {
                    st.pass_rings[pi][li] = base_rings[li];
                }
            }
        }
        st.setFillSlot(0, base_rings, rb);

        // 5. Allocate boundary buffers for the full requested chunk; callers can still cut replay.
        const r_max = e.round_rows;
        const hc_d = c.hc * c.hidden;
        const ch_cap_loop = @max(r_max, chunk_cap);
        st.ch_cap = ch_cap_loop;
        st.rd_anchor_h = try arena.take(r_max * hc_d * 2);
        st.rd_anchor_pre = try arena.take(r_max * c.hc * 4);
        st.ch_anchor_h = try arena.take(ch_cap_loop * hc_d * 2);
        st.ch_anchor_pre = try arena.take(ch_cap_loop * c.hc * 4);
        if (cfg.omega != 0.0) {
            if (cfg.cd_ref == .first) {
                st.rd_s_first = try arena.take(r_max * hc_d * 2);
                st.ch_s_first = try arena.take(ch_cap_loop * hc_d * 2);
            } else {
                st.rd_s_prev = try arena.take(r_max * hc_d * 2);
                st.ch_s_prev = try arena.take(ch_cap_loop * hc_d * 2);
            }
        }

        const wq_b_local_out = e.heads() * c.head_dim;
        st.ws_pair = try arena.take(tile_rows * c.hc * 2 * c.hidden * 4);
        st.ws_shat = try arena.take(tile_rows * hc_d * 4);
        st.ws_mid = try arena.take(tile_rows * c.hc * @max(st.entry_rank, st.lora_rank) * 4);
        if (cfg.fp32_lora) {
            const max_delta_cols = @max(hc_d, wq_b_local_out);
            st.ws_delta = try arena.take(tile_rows * max_delta_cols * 4);
            st.lora_xf = try arena.take(tile_rows * c.hidden * 4);
        } else {
            st.ws_delta = try arena.take(tile_rows * hc_d * 4);
            const max_bf16_batches = @max(@as(usize, 2), c.o_groups / sp.world);
            st.ws_mid_bf16 = try arena.take(tile_rows * max_bf16_batches * st.lora_rank * 2);
        }

        const inter_local = sp.inter(c.*);
        const sh_gu = try arena.take(2 * tile_rows * inter_local * 2);
        st.sh_g = sh_gu;
        st.sh_u = sh_gu + tile_rows * inter_local * 2;
        st.sh_act = try arena.take(tile_rows * inter_local * 2);
        st.sh_d_rd = try arena.take(tile_rows * c.hidden * 4);
        try st.initSharedScratch(e, arena);

        std.log.info(
            "dsv41-loop: rank {d}/{d} loaded {s} (depth={d} core=[{d},{d}) core_lora={d} coda_lora={d} lora_dtype={s} scale={d:.2} omega={d:.3} ref={s} zero={} replay={} ch_cap={d} tile={d} margin_tau={d:.3} adapter={d:.1} MiB)",
            .{ sp.rank, sp.world, dir, cfg.depth, st.core_start, st.core_end, core_cnt, coda_cnt, if (cfg.fp32_lora) "fp32" else "bf16", st.lora_scale, cfg.omega, @tagName(cfg.cd_ref), cfg.zero, cfg.replay, st.ch_cap, tile_rows, cfg.margin_tau, @as(f64, @floatFromInt(st.weight_bytes)) / (1024.0 * 1024.0) },
        );
        return st;
    }

    pub fn deinit(st: *State) void {
        for (st.buffers.items) |*b| b.free();
        st.buffers.deinit(st.gpa);
        const gpa = st.gpa;
        st.* = undefined;
        gpa.destroy(st);
    }

    fn uploadBytes(st: *State, d: *const gpu.Driver, raw: []const u8, zero_out: bool) !u64 {
        const tmp = try st.gpa.alloc(u8, raw.len);
        defer st.gpa.free(tmp);
        if (zero_out) @memset(tmp, 0) else @memcpy(tmp, raw);
        var buf = try gpu.DeviceBuffer.alloc(d, tmp.len);
        errdefer buf.free();
        try buf.upload(0, tmp);
        try st.buffers.append(st.gpa, buf);
        st.weight_bytes += tmp.len;
        return buf.ptr;
    }

    /// Slices columns `[col0, col0 + col_n)` of a row-major f32 `[rows, total_cols]` tensor and uploads it.
    fn uploadColShardF32(st: *State, d: *const gpu.Driver, raw: []const u8, rows: usize, total_cols: usize, col0: usize, col_n: usize, zero_out: bool) !u64 {
        const out_bytes = rows * col_n * 4;
        const tmp = try st.gpa.alloc(u8, out_bytes);
        defer st.gpa.free(tmp);
        if (zero_out) {
            @memset(tmp, 0);
        } else {
            for (0..rows) |r| {
                const src_off = (r * total_cols + col0) * 4;
                const dst_off = r * col_n * 4;
                @memcpy(tmp[dst_off..][0 .. col_n * 4], raw[src_off..][0 .. col_n * 4]);
            }
        }
        var buf = try gpu.DeviceBuffer.alloc(d, tmp.len);
        errdefer buf.free();
        try buf.upload(0, tmp);
        try st.buffers.append(st.gpa, buf);
        st.weight_bytes += tmp.len;
        return buf.ptr;
    }

    /// Slices rows `[row0, row0 + row_n)` of a row-major f32 `[total_rows, cols]` tensor and uploads it.
    fn uploadRowShardF32(st: *State, d: *const gpu.Driver, raw: []const u8, row0: usize, row_n: usize, cols: usize, zero_out: bool) !u64 {
        const start = row0 * cols * 4;
        const len = row_n * cols * 4;
        return st.uploadBytes(d, raw[start..][0..len], zero_out);
    }

    fn uploadRawDevice(st: *State, d: *const gpu.Driver, tmp: []const u8) !u64 {
        var buf = try gpu.DeviceBuffer.alloc(d, tmp.len);
        errdefer buf.free();
        try buf.upload(0, tmp);
        try st.buffers.append(st.gpa, buf);
        st.weight_bytes += tmp.len;
        return buf.ptr;
    }

    /// Converts FP32 `raw` to BF16 (with optional `scale` pre-folded in FP32 before RNE rounding) and uploads it.
    fn uploadBf16Scaled(st: *State, d: *const gpu.Driver, raw: []const u8, scale: f32, zero_out: bool) !u64 {
        const n = raw.len / 4;
        const tmp = try st.gpa.alloc(u8, n * 2);
        defer st.gpa.free(tmp);
        if (zero_out) {
            @memset(tmp, 0);
        } else {
            for (0..n) |i| {
                const v: f32 = @bitCast(std.mem.readInt(u32, raw[i * 4 ..][0..4], .little));
                std.mem.writeInt(u16, tmp[i * 2 ..][0..2], f32ToBf16Bits(v * scale), .little);
            }
        }
        return st.uploadRawDevice(d, tmp);
    }

    /// Concatenates two FP32 `[rows, cols0]` and `[rows, cols1]` matrices horizontally into BF16 `[rows, cols0 + cols1]`.
    fn uploadCatColsBf16(st: *State, d: *const gpu.Driver, raw0: []const u8, cols0: usize, raw1: []const u8, cols1: usize, rows: usize) !u64 {
        const total_cols = cols0 + cols1;
        const tmp = try st.gpa.alloc(u8, rows * total_cols * 2);
        defer st.gpa.free(tmp);
        for (0..rows) |r| {
            const dst_row = r * total_cols;
            for (0..cols0) |c| {
                const v: f32 = @bitCast(std.mem.readInt(u32, raw0[(r * cols0 + c) * 4 ..][0..4], .little));
                std.mem.writeInt(u16, tmp[(dst_row + c) * 2 ..][0..2], f32ToBf16Bits(v), .little);
            }
            for (0..cols1) |c| {
                const v: f32 = @bitCast(std.mem.readInt(u32, raw1[(r * cols1 + c) * 4 ..][0..4], .little));
                std.mem.writeInt(u16, tmp[(dst_row + cols0 + c) * 2 ..][0..2], f32ToBf16Bits(v), .little);
            }
        }
        return st.uploadRawDevice(d, tmp);
    }

    /// Slices columns `[col0, col0 + col_n)` of FP32 `[rows, total_cols]`, scales in FP32, rounds to BF16, and uploads.
    fn uploadColShardBf16Scaled(st: *State, d: *const gpu.Driver, raw: []const u8, rows: usize, total_cols: usize, col0: usize, col_n: usize, scale: f32, zero_out: bool) !u64 {
        const tmp = try st.gpa.alloc(u8, rows * col_n * 2);
        defer st.gpa.free(tmp);
        if (zero_out) {
            @memset(tmp, 0);
        } else {
            for (0..rows) |r| {
                for (0..col_n) |c| {
                    const v: f32 = @bitCast(std.mem.readInt(u32, raw[(r * total_cols + col0 + c) * 4 ..][0..4], .little));
                    std.mem.writeInt(u16, tmp[(r * col_n + c) * 2 ..][0..2], f32ToBf16Bits(v * scale), .little);
                }
            }
        }
        return st.uploadRawDevice(d, tmp);
    }

    fn uploadStackedColShardsBf16Scaled(st: *State, d: *const gpu.Driver, raw0: []const u8, raw1: []const u8, rows: usize, total_cols: usize, col0: usize, col_n: usize, scale: f32, zero_out: bool) !u64 {
        const part_elems = rows * col_n;
        const tmp = try st.gpa.alloc(u8, 2 * part_elems * 2);
        defer st.gpa.free(tmp);
        if (zero_out) {
            @memset(tmp, 0);
        } else {
            for (0..rows) |r| {
                for (0..col_n) |c| {
                    const v0: f32 = @bitCast(std.mem.readInt(u32, raw0[(r * total_cols + col0 + c) * 4 ..][0..4], .little));
                    const v1: f32 = @bitCast(std.mem.readInt(u32, raw1[(r * total_cols + col0 + c) * 4 ..][0..4], .little));
                    std.mem.writeInt(u16, tmp[(r * col_n + c) * 2 ..][0..2], f32ToBf16Bits(v0 * scale), .little);
                    std.mem.writeInt(u16, tmp[(part_elems + r * col_n + c) * 2 ..][0..2], f32ToBf16Bits(v1 * scale), .little);
                }
            }
        }
        return st.uploadRawDevice(d, tmp);
    }

    fn uploadRowShardBf16(st: *State, d: *const gpu.Driver, raw: []const u8, row0: usize, row_n: usize, cols: usize) !u64 {
        const start = row0 * cols * 4;
        const len = row_n * cols * 4;
        return st.uploadBf16Scaled(d, raw[start..][0..len], 1.0, false);
    }

    fn loadAdapterPart(
        st: *State,
        io: std.Io,
        d: *const gpu.Driver,
        part: AdapterPart,
        c: *const Config,
        sp: plan.Split,
    ) !usize {
        const path = part.tensor_path orelse return 0;
        const layer_ids = part.layers;
        var f = try core.safetensors.File.open(st.gpa, io, path);
        defer f.close(io);

        const r = st.lora_rank;
        const wq_b_out_total = c.heads * c.head_dim;
        const q_cols = sp.wqB(c.*);
        const wq_b_out_local = q_cols[1] - q_cols[0];
        const o_groups = sp.woAGroups(c.*);
        const wo_a_g_local = o_groups[1];
        const wo_a_in = (c.heads / c.o_groups) * c.head_dim;
        const wo_b_in_total = c.o_groups * c.o_lora;
        const wo_b_in_local = wo_a_g_local * c.o_lora;
        const inter_total = c.expert_width;
        const shared = sp.expertParts(c.*);
        const inter_local = shared.gu[1] - shared.gu[0];
        const zero_b = st.cfg.zero;
        const scale = st.lora_scale;
        const bf16_fast = !st.cfg.fp32_lora;

        var ka: [160]u8 = undefined;
        var kb: [160]u8 = undefined;
        var ka2: [160]u8 = undefined;
        var kb2: [160]u8 = undefined;
        for (layer_ids) |li| {
            var ll: LayerLora = .{ .wo_a_groups = @intCast(wo_a_g_local) };

            // Replicated: wq_a, wkv (fused A=[wq_a.a | wkv.a] in BF16 mode)
            {
                const ta_qa = f.get(try std.fmt.bufPrint(&ka, "blocks.{d}.attn.linears.wq_a.lora_a", .{li})) orelse return error.MissingLoopTensor;
                const tb_qa = f.get(try std.fmt.bufPrint(&kb, "blocks.{d}.attn.linears.wq_a.lora_b", .{li})) orelse return error.MissingLoopTensor;
                const ta_kv = f.get(try std.fmt.bufPrint(&ka2, "blocks.{d}.attn.linears.wkv.lora_a", .{li})) orelse return error.MissingLoopTensor;
                const tb_kv = f.get(try std.fmt.bufPrint(&kb2, "blocks.{d}.attn.linears.wkv.lora_b", .{li})) orelse return error.MissingLoopTensor;
                if (!ta_qa.is(.f32, &.{ c.hidden, r }) or !tb_qa.is(.f32, &.{ r, c.q_lora })) return error.LoopShapeMismatch;
                if (!ta_kv.is(.f32, &.{ c.hidden, r }) or !tb_kv.is(.f32, &.{ r, c.head_dim })) return error.LoopShapeMismatch;
                if (bf16_fast) {
                    ll.wqa_wkv_a = try st.uploadCatColsBf16(d, ta_qa.bytes, r, ta_kv.bytes, r, c.hidden);
                    ll.wq_a = .{ .a = 0, .b = try st.uploadBf16Scaled(d, tb_qa.bytes, scale, zero_b), .in_dim = @intCast(c.hidden), .out_dim = @intCast(c.q_lora), .rank = @intCast(r) };
                    ll.wkv = .{ .a = 0, .b = try st.uploadBf16Scaled(d, tb_kv.bytes, scale, zero_b), .in_dim = @intCast(c.hidden), .out_dim = @intCast(c.head_dim), .rank = @intCast(r) };
                } else {
                    ll.wq_a = .{ .a = try st.uploadBytes(d, ta_qa.bytes, false), .b = try st.uploadBytes(d, tb_qa.bytes, zero_b), .in_dim = @intCast(c.hidden), .out_dim = @intCast(c.q_lora), .rank = @intCast(r) };
                    ll.wkv = .{ .a = try st.uploadBytes(d, ta_kv.bytes, false), .b = try st.uploadBytes(d, tb_kv.bytes, zero_b), .in_dim = @intCast(c.hidden), .out_dim = @intCast(c.head_dim), .rank = @intCast(r) };
                }
            }

            // Column-sharded: wq_b
            {
                const ta = f.get(try std.fmt.bufPrint(&ka, "blocks.{d}.attn.linears.wq_b.lora_a", .{li})) orelse return error.MissingLoopTensor;
                const tb = f.get(try std.fmt.bufPrint(&kb, "blocks.{d}.attn.linears.wq_b.lora_b", .{li})) orelse return error.MissingLoopTensor;
                if (!ta.is(.f32, &.{ c.q_lora, r }) or !tb.is(.f32, &.{ r, wq_b_out_total })) return error.LoopShapeMismatch;
                if (bf16_fast) {
                    ll.wq_b = .{
                        .a = try st.uploadBf16Scaled(d, ta.bytes, 1.0, false),
                        .b = try st.uploadColShardBf16Scaled(d, tb.bytes, r, wq_b_out_total, q_cols[0], wq_b_out_local, scale, zero_b),
                        .in_dim = @intCast(c.q_lora),
                        .out_dim = @intCast(wq_b_out_local),
                        .rank = @intCast(r),
                    };
                } else {
                    ll.wq_b = .{
                        .a = try st.uploadBytes(d, ta.bytes, false),
                        .b = try st.uploadColShardF32(d, tb.bytes, r, wq_b_out_total, q_cols[0], wq_b_out_local, zero_b),
                        .in_dim = @intCast(c.q_lora),
                        .out_dim = @intCast(wq_b_out_local),
                        .rank = @intCast(r),
                    };
                }
            }

            // Group-sharded: wo_a.g{0..7} (stacked [groups, wo_a_in, r] & [groups, r, o_lora] in BF16 mode)
            if (bf16_fast) {
                const a_elems_g = wo_a_in * r;
                const b_elems_g = r * c.o_lora;
                const a_cat = try st.gpa.alloc(u8, wo_a_g_local * a_elems_g * 2);
                defer st.gpa.free(a_cat);
                const b_cat = try st.gpa.alloc(u8, wo_a_g_local * b_elems_g * 2);
                defer st.gpa.free(b_cat);
                if (zero_b) @memset(b_cat, 0);
                for (0..wo_a_g_local) |lg| {
                    const gg = o_groups[0] + lg;
                    const ta = f.get(try std.fmt.bufPrint(&ka, "blocks.{d}.attn.linears.wo_a.g{d}.lora_a", .{ li, gg })) orelse return error.MissingLoopTensor;
                    const tb = f.get(try std.fmt.bufPrint(&kb, "blocks.{d}.attn.linears.wo_a.g{d}.lora_b", .{ li, gg })) orelse return error.MissingLoopTensor;
                    if (!ta.is(.f32, &.{ wo_a_in, r }) or !tb.is(.f32, &.{ r, c.o_lora })) return error.LoopShapeMismatch;
                    for (0..a_elems_g) |idx| {
                        const v: f32 = @bitCast(std.mem.readInt(u32, ta.bytes[idx * 4 ..][0..4], .little));
                        std.mem.writeInt(u16, a_cat[(lg * a_elems_g + idx) * 2 ..][0..2], f32ToBf16Bits(v), .little);
                    }
                    if (!zero_b) {
                        for (0..b_elems_g) |idx| {
                            const v: f32 = @bitCast(std.mem.readInt(u32, tb.bytes[idx * 4 ..][0..4], .little));
                            std.mem.writeInt(u16, b_cat[(lg * b_elems_g + idx) * 2 ..][0..2], f32ToBf16Bits(v * scale), .little);
                        }
                    }
                }
                ll.wo_a_batched_a = try st.uploadRawDevice(d, a_cat);
                ll.wo_a_batched_b = try st.uploadRawDevice(d, b_cat);
            } else {
                for (0..wo_a_g_local) |lg| {
                    const gg = o_groups[0] + lg;
                    const ta = f.get(try std.fmt.bufPrint(&ka, "blocks.{d}.attn.linears.wo_a.g{d}.lora_a", .{ li, gg })) orelse return error.MissingLoopTensor;
                    const tb = f.get(try std.fmt.bufPrint(&kb, "blocks.{d}.attn.linears.wo_a.g{d}.lora_b", .{ li, gg })) orelse return error.MissingLoopTensor;
                    if (!ta.is(.f32, &.{ wo_a_in, r }) or !tb.is(.f32, &.{ r, c.o_lora })) return error.LoopShapeMismatch;
                    ll.wo_a[lg] = .{
                        .a = try st.uploadBytes(d, ta.bytes, false),
                        .b = try st.uploadBytes(d, tb.bytes, zero_b),
                        .in_dim = @intCast(wo_a_in),
                        .out_dim = @intCast(c.o_lora),
                        .rank = @intCast(r),
                    };
                }
            }

            // Row-sharded: wo_b
            {
                const ta = f.get(try std.fmt.bufPrint(&ka, "blocks.{d}.attn.linears.wo_b.lora_a", .{li})) orelse return error.MissingLoopTensor;
                const tb = f.get(try std.fmt.bufPrint(&kb, "blocks.{d}.attn.linears.wo_b.lora_b", .{li})) orelse return error.MissingLoopTensor;
                if (!ta.is(.f32, &.{ wo_b_in_total, r }) or !tb.is(.f32, &.{ r, c.hidden })) return error.LoopShapeMismatch;
                if (bf16_fast) {
                    ll.wo_b = .{
                        .a = try st.uploadRowShardBf16(d, ta.bytes, o_groups[0] * c.o_lora, wo_b_in_local, r),
                        .b = try st.uploadBf16Scaled(d, tb.bytes, scale, zero_b),
                        .in_dim = @intCast(wo_b_in_local),
                        .out_dim = @intCast(c.hidden),
                        .rank = @intCast(r),
                    };
                } else {
                    ll.wo_b = .{
                        .a = try st.uploadRowShardF32(d, ta.bytes, o_groups[0] * c.o_lora, wo_b_in_local, r, false),
                        .b = try st.uploadBytes(d, tb.bytes, zero_b),
                        .in_dim = @intCast(wo_b_in_local),
                        .out_dim = @intCast(c.hidden),
                        .rank = @intCast(r),
                    };
                }
            }

            // Shared experts: w1/w3 col-sharded (fused A=[w1.a | w3.a] in BF16 mode), w2 row-sharded
            {
                const ta1 = f.get(try std.fmt.bufPrint(&ka, "blocks.{d}.ffn.shared_experts.w1.lora_a", .{li})) orelse return error.MissingLoopTensor;
                const tb1 = f.get(try std.fmt.bufPrint(&kb, "blocks.{d}.ffn.shared_experts.w1.lora_b", .{li})) orelse return error.MissingLoopTensor;
                const ta3 = f.get(try std.fmt.bufPrint(&ka2, "blocks.{d}.ffn.shared_experts.w3.lora_a", .{li})) orelse return error.MissingLoopTensor;
                const tb3 = f.get(try std.fmt.bufPrint(&kb2, "blocks.{d}.ffn.shared_experts.w3.lora_b", .{li})) orelse return error.MissingLoopTensor;
                if (!ta1.is(.f32, &.{ c.hidden, r }) or !tb1.is(.f32, &.{ r, inter_total })) return error.LoopShapeMismatch;
                if (!ta3.is(.f32, &.{ c.hidden, r }) or !tb3.is(.f32, &.{ r, inter_total })) return error.LoopShapeMismatch;
                if (bf16_fast) {
                    ll.w1_w3_a = try st.uploadCatColsBf16(d, ta1.bytes, r, ta3.bytes, r, c.hidden);
                    ll.w1_w3_b = try st.uploadStackedColShardsBf16Scaled(d, tb1.bytes, tb3.bytes, r, inter_total, shared.gu[0], inter_local, scale, zero_b);
                    ll.w1 = .{
                        .a = 0,
                        .b = ll.w1_w3_b,
                        .in_dim = @intCast(c.hidden),
                        .out_dim = @intCast(inter_local),
                        .rank = @intCast(r),
                    };
                    ll.w3 = .{
                        .a = 0,
                        .b = ll.w1_w3_b + r * inter_local * 2,
                        .in_dim = @intCast(c.hidden),
                        .out_dim = @intCast(inter_local),
                        .rank = @intCast(r),
                    };
                } else {
                    ll.w1 = .{
                        .a = try st.uploadBytes(d, ta1.bytes, false),
                        .b = try st.uploadColShardF32(d, tb1.bytes, r, inter_total, shared.gu[0], inter_local, zero_b),
                        .in_dim = @intCast(c.hidden),
                        .out_dim = @intCast(inter_local),
                        .rank = @intCast(r),
                    };
                    ll.w3 = .{
                        .a = try st.uploadBytes(d, ta3.bytes, false),
                        .b = try st.uploadColShardF32(d, tb3.bytes, r, inter_total, shared.gu[0], inter_local, zero_b),
                        .in_dim = @intCast(c.hidden),
                        .out_dim = @intCast(inter_local),
                        .rank = @intCast(r),
                    };
                }
            }
            {
                const ta = f.get(try std.fmt.bufPrint(&ka, "blocks.{d}.ffn.shared_experts.w2.lora_a", .{li})) orelse return error.MissingLoopTensor;
                const tb = f.get(try std.fmt.bufPrint(&kb, "blocks.{d}.ffn.shared_experts.w2.lora_b", .{li})) orelse return error.MissingLoopTensor;
                if (!ta.is(.f32, &.{ inter_total, r }) or !tb.is(.f32, &.{ r, c.hidden })) return error.LoopShapeMismatch;
                if (bf16_fast) {
                    ll.w2 = .{
                        .a = try st.uploadRowShardBf16(d, ta.bytes, shared.half[0], inter_local, r),
                        .b = try st.uploadBf16Scaled(d, tb.bytes, scale, zero_b),
                        .in_dim = @intCast(inter_local),
                        .out_dim = @intCast(c.hidden),
                        .rank = @intCast(r),
                    };
                } else {
                    ll.w2 = .{
                        .a = try st.uploadRowShardF32(d, ta.bytes, shared.half[0], inter_local, r, false),
                        .b = try st.uploadBytes(d, tb.bytes, zero_b),
                        .in_dim = @intCast(inter_local),
                        .out_dim = @intCast(c.hidden),
                        .rank = @intCast(r),
                    };
                }
            }
            st.layers[li] = ll;
        }
        return layer_ids.len;
    }

    pub fn setFillSlot(st: *State, slot: usize, base_rings: []const u64, ring_bytes: usize) void {
        for (0..st.cfg.depth - 1) |pi| {
            for (0..base_rings.len) |li| {
                st.pass_ring_views[pi][li] = st.pass_rings[pi][li] + slot * ring_bytes;
            }
        }
    }

    pub fn ringsForPass(st: *const State, base_rings: []const u64, pass: usize) []const u64 {
        if (pass == 0) return base_rings;
        return st.pass_rings[pass - 1][0..base_rings.len];
    }

    pub fn ringViewForPass(st: *const State, base_view: []const u64, pass: usize) []const u64 {
        if (pass == 0) return base_view;
        return st.pass_ring_views[pass - 1][0..base_view.len];
    }

    pub fn entryForPass(st: *const State, pass: usize) EntryWeights {
        const slot = @min(pass, @min(st.cfg.depth, st.trained_passes) - 1);
        return st.entries[slot];
    }

    pub fn coreLoraActive(st: *const State, pass: usize) bool {
        return pass >= 1 or st.control;
    }

    pub fn codaLoraActive(st: *const State) bool {
        return st.cfg.depth > 1 or st.control;
    }

    pub fn hasLayerLora(st: *const State, li: usize) bool {
        return li < max_layers and st.layers[li] != null;
    }

    pub fn codaLoraActiveForLayer(st: *const State, li: usize) bool {
        return st.codaLoraActive() and st.hasLayerLora(li);
    }

    /// WorkspaceEntry: `out_h = entry_apply(anchor_h, s_curr, entry[min(pass, trained-1)])` over `rows` tokens.
    /// Short-circuits to copy(anchor_h -> out_h) when `ew.is_zero` (zero host syncs, GPU-graph safe).
    pub fn applyWorkspaceEntry(st: *const State, e: *const prompt.Engine, pass: usize, anchor_h: u64, s_curr: u64, out_h: u64, rows: usize) !void {
        if (comptime gpu.backend != .hip) return error.UnsupportedLoopBackend;
        const c = e.c;
        const hc = c.hc;
        const d = c.hidden;
        const row_bytes = hc * d * 2;
        const ew = st.entryForPass(pass);
        if (ew.is_zero) {
            try e.ops.copyRows(e.s, anchor_h, row_bytes, out_h, row_bytes, row_bytes, rows);
            return;
        }
        var r0: usize = 0;
        while (r0 < rows) : (r0 += tile_rows) {
            const m = @min(tile_rows, rows - r0);
            const n_hc = m * hc;
            const a_ptr = anchor_h + r0 * row_bytes;
            const s_ptr = s_curr + r0 * row_bytes;
            const o_ptr = out_h + r0 * row_bytes;
            try e.ops.workspaceEntryPrep(e.s, a_ptr, s_ptr, st.ws_pair, st.ws_shat, n_hc, d, entry_eps);
            try e.blas.sgemm(st.ws_pair, 2 * d, ew.a, ew.rank, st.ws_mid, ew.rank, n_hc, ew.rank, 2 * d, 1.0, 0.0);
            try e.blas.sgemm(st.ws_mid, ew.rank, ew.b, d, st.ws_delta, d, n_hc, d, ew.rank, 1.0, 0.0);
            try e.ops.workspaceEntryMix(e.s, a_ptr, st.ws_shat, st.ws_delta, ew.gs, ew.gm, o_ptr, m, hc, d);
        }
    }

    /// LoopCD-Hidden: `out_h = loop_cd(final_h, ref_h, omega)` over `rows` tokens.
    pub fn applyLoopCd(st: *const State, e: *const prompt.Engine, final_h: u64, ref_h: u64, out_h: u64, rows: usize) !void {
        if (comptime gpu.backend != .hip) return error.UnsupportedLoopBackend;
        if (rows == 0) return;
        const c = e.c;
        if (st.cfg.omega == 0.0) {
            if (out_h != final_h) try gpu.copyD2DAsync(e.d, e.s.handle, out_h, final_h, rows * c.hc * c.hidden * 2);
            return;
        }
        try e.ops.loopCd(e.s, final_h, ref_h, out_h, rows * c.hc, c.hidden, st.cfg.omega, entry_eps);
    }

    /// Computes `dst_bf16 += (x_bf16 @ A_bf16) @ B_scaled_bf16` via 2 Tensor-Core GEMMs (or legacy FP32 sgemm).
    pub fn applyLoraBf16(st: *const State, e: *const prompt.Engine, x_bf16: u64, x_ld: usize, dst_bf16: u64, dst_ld: usize, pair: Pair, rows: usize) !void {
        if (comptime gpu.backend != .hip) return error.UnsupportedLoopBackend;
        const in_d: usize = pair.in_dim;
        const out_d: usize = pair.out_dim;
        const r: usize = pair.rank;
        var r0: usize = 0;
        if (!st.cfg.fp32_lora) {
            while (r0 < rows) : (r0 += tile_rows) {
                const m = @min(tile_rows, rows - r0);
                const xp = x_bf16 + r0 * x_ld * 2;
                const dp = dst_bf16 + r0 * dst_ld * 2;
                try e.blas.gemmBf16NN(xp, x_ld, pair.a, r, st.ws_mid_bf16, r, m, r, in_d, 1.0, 0.0);
                try e.blas.gemmBf16NN(st.ws_mid_bf16, r, pair.b, out_d, dp, dst_ld, m, out_d, r, 1.0, 1.0);
            }
            return;
        }
        while (r0 < rows) : (r0 += tile_rows) {
            const m = @min(tile_rows, rows - r0);
            const xp = x_bf16 + r0 * x_ld * 2;
            const dp = dst_bf16 + r0 * dst_ld * 2;
            if (x_ld == in_d) {
                try e.ops.toF32(e.s, xp, st.lora_xf, m * in_d);
            } else {
                try e.ops.bf16ToF32Strided(e.s, xp, x_ld, st.lora_xf, m, in_d);
            }
            try e.blas.sgemm(st.lora_xf, in_d, pair.a, r, st.ws_mid, r, m, r, in_d, 1.0, 0.0);
            try e.blas.sgemm(st.ws_mid, r, pair.b, out_d, st.ws_delta, out_d, m, out_d, r, st.lora_scale, 0.0);
            try e.ops.loraAddBf16(e.s, dp, dst_ld, st.ws_delta, m, out_d);
        }
    }

    /// Computes `dst_f32 += (x_bf16 @ A_bf16) @ B_scaled_bf16` via Tensor-Core BF16->FP32 beta=1 GEMM (or legacy FP32 sgemm).
    pub fn applyLoraF32Accum(st: *const State, e: *const prompt.Engine, x_bf16: u64, x_ld: usize, dst_f32: u64, pair: Pair, rows: usize) !void {
        if (comptime gpu.backend != .hip) return error.UnsupportedLoopBackend;
        const in_d: usize = pair.in_dim;
        const out_d: usize = pair.out_dim;
        const r: usize = pair.rank;
        var r0: usize = 0;
        if (!st.cfg.fp32_lora) {
            while (r0 < rows) : (r0 += tile_rows) {
                const m = @min(tile_rows, rows - r0);
                const xp = x_bf16 + r0 * x_ld * 2;
                const dp = dst_f32 + r0 * out_d * 4;
                try e.blas.gemmBf16NN(xp, x_ld, pair.a, r, st.ws_mid_bf16, r, m, r, in_d, 1.0, 0.0);
                if (r == 16 and m <= 64) {
                    try e.ops.loraR16Add2F32(e.s, st.ws_mid_bf16, pair.b, 0, dp, m, out_d);
                } else {
                    try e.blas.gemmBf16OutF32(st.ws_mid_bf16, r, pair.b, out_d, dp, out_d, m, out_d, r, 1.0, 1.0);
                }
            }
            return;
        }
        while (r0 < rows) : (r0 += tile_rows) {
            const m = @min(tile_rows, rows - r0);
            const xp = x_bf16 + r0 * x_ld * 2;
            const dp = dst_f32 + r0 * out_d * 4;
            if (x_ld == in_d) {
                try e.ops.toF32(e.s, xp, st.lora_xf, m * in_d);
            } else {
                try e.ops.bf16ToF32Strided(e.s, xp, x_ld, st.lora_xf, m, in_d);
            }
            try e.blas.sgemm(st.lora_xf, in_d, pair.a, r, st.ws_mid, r, m, r, in_d, 1.0, 0.0);
            try e.blas.sgemm(st.ws_mid, r, pair.b, out_d, dp, out_d, m, out_d, r, st.lora_scale, 1.0);
        }
    }

    pub fn applyWqAWkvLora(st: *const State, e: *const prompt.Engine, li: usize, x: u64, qa: u64, ykv: u64, rows: usize) !void {
        if (comptime gpu.backend != .hip) return error.UnsupportedLoopBackend;
        const ll = st.layers[li] orelse return;
        const c = e.c;
        if (!st.cfg.fp32_lora and ll.wqa_wkv_a != 0) {
            const p_qa = ll.wq_a.?;
            const p_kv = ll.wkv.?;
            const r: usize = p_qa.rank;
            const d = c.hidden;
            var r0: usize = 0;
            while (r0 < rows) : (r0 += tile_rows) {
                const m = @min(tile_rows, rows - r0);
                const xp = x + r0 * d * 2;
                const qap = qa + r0 * c.q_lora * 2;
                const kvp = ykv + r0 * c.head_dim * 2;
                try e.blas.gemmBf16NN(xp, d, ll.wqa_wkv_a, 2 * r, st.ws_mid_bf16, 2 * r, m, 2 * r, d, 1.0, 0.0);
                if (r == 16 and m <= 64) {
                    try e.ops.loraR16DualBf16(e.s, st.ws_mid_bf16, p_qa.b, qap, c.q_lora, p_kv.b, kvp, c.head_dim, m);
                } else {
                    try e.blas.gemmBf16NN(st.ws_mid_bf16, 2 * r, p_qa.b, c.q_lora, qap, c.q_lora, m, c.q_lora, r, 1.0, 1.0);
                    try e.blas.gemmBf16NN(st.ws_mid_bf16 + r * 2, 2 * r, p_kv.b, c.head_dim, kvp, c.head_dim, m, c.head_dim, r, 1.0, 1.0);
                }
            }
            return;
        }
        if (ll.wq_a) |p| try st.applyLoraBf16(e, x, c.hidden, qa, c.q_lora, p, rows);
        if (ll.wkv) |p| try st.applyLoraBf16(e, x, c.hidden, ykv, c.head_dim, p, rows);
    }

    pub fn applyWqBLora(st: *const State, e: *const prompt.Engine, li: usize, qr: u64, q: u64, rows: usize) !void {
        const ll = st.layers[li] orelse return;
        const p = ll.wq_b orelse return;
        try st.applyLoraBf16(e, qr, e.c.q_lora, q, p.out_dim, p, rows);
    }

    pub fn applyWoALora(st: *const State, e: *const prompt.Engine, li: usize, o: u64, u: u64, rows: usize) !void {
        if (comptime gpu.backend != .hip) return error.UnsupportedLoopBackend;
        const ll = st.layers[li] orelse return;
        const groups: usize = ll.wo_a_groups;
        const gk = e.heads() * e.c.head_dim / groups;
        const o_ld = e.heads() * e.c.head_dim;
        const u_ld = groups * e.c.o_lora;
        if (!st.cfg.fp32_lora and ll.wo_a_batched_a != 0) {
            const r = st.lora_rank;
            const o_lora = e.c.o_lora;
            var r0: usize = 0;
            while (r0 < rows) : (r0 += tile_rows) {
                const m = @min(tile_rows, rows - r0);
                const op = o + r0 * o_ld * 2;
                const up = u + r0 * u_ld * 2;
                try e.blas.gemmBf16StridedBatched(op, o_ld, gk, ll.wo_a_batched_a, r, gk * r, st.ws_mid_bf16, r, m * r, m, r, gk, groups, 1.0, 0.0);
                try e.blas.gemmBf16StridedBatched(st.ws_mid_bf16, r, m * r, ll.wo_a_batched_b, o_lora, r * o_lora, up, u_ld, o_lora, m, o_lora, r, groups, 1.0, 1.0);
            }
            return;
        }
        for (0..groups) |g| {
            const p = ll.wo_a[g] orelse continue;
            try st.applyLoraBf16(e, o + g * gk * 2, o_ld, u + g * e.c.o_lora * 2, u_ld, p, rows);
        }
    }

    pub fn applyWoBLora(st: *const State, e: *const prompt.Engine, li: usize, u: u64, pa: u64, rows: usize) !void {
        const ll = st.layers[li] orelse return;
        const p = ll.wo_b orelse return;
        try st.applyLoraF32Accum(e, u, p.in_dim, pa, p, rows);
    }

    fn initSharedScratch(st: *State, e: *const prompt.Engine, arena: *prompt.Arena) !void {
        var max_k: usize = 0;
        var max_z: usize = 0;
        var max_n: [3]usize = @splat(0);
        for (st.layers[0..e.c.layers], 0..) |layer, li| {
            if (layer == null) continue;
            const sh = e.w.layers[li].sharedForLoop() orelse return error.MissingSharedLinear;
            const gu = [_]weights.Linear{ sh.w1, sh.w3 };
            max_k = @max(max_k, @as(usize, sh.w1.k) + sh.w3.k);
            max_z = @max(max_z, exl3_linear.zFloats(&gu, tile_rows));
            max_n[0] = @max(max_n[0], sh.w1.n);
            max_n[1] = @max(max_n[1], sh.w3.n);
            if (sh.w2.dense == 0) {
                max_k = @max(max_k, sh.w2.k);
                max_z = @max(max_z, exl3_linear.zFloats(&.{sh.w2}, tile_rows));
                max_n[2] = @max(max_n[2], sh.w2.n);
            }
            if ((sh.edit != null or sh.w2.dense != 0) and e.dk == null) return error.NoDenseKernels;
        }
        st.sh_xh = try arena.take(@max(max_k, 1) * tile_rows * 2);
        st.sh_z = try arena.take(@max(max_z, 1) * 4);
        for (max_n, &st.sh_counters) |n, *p| {
            if (n == 0) continue;
            const bytes = 8 * (n / 128) * 4;
            p.* = try arena.take(bytes);
            try prompt.fill(e, p.*, 0, bytes);
        }
    }

    /// Run the rank-local shared expert with LoRA, then apply the existing output edit before adding it to the routed partial.
    pub fn applySharedExpert(
        st: *const State,
        e: *const prompt.Engine,
        ch: *const prompt.Chunk,
        lay: weights.Layer,
        li: usize,
        x: u64,
        pm: u64,
        rows: usize,
        is_decode: bool,
    ) !void {
        if (comptime gpu.backend != .hip) return error.UnsupportedLoopBackend;
        _ = ch; // Dedicated scratch works even when the stock chunk has no standalone shared strips.
        if (rows > st.ch_cap) return error.ChunkTooLong;
        const sh = lay.sharedForLoop() orelse return error.MissingSharedLinear;
        const ll = st.layers[li] orelse return error.MissingLoopTensor;
        const d = e.c.hidden;
        const inter: usize = sh.w1.n;
        if (sh.w3.n != inter or sh.w2.k != inter or sh.w2.n != d or ll.w1.?.out_dim != inter or ll.w2.?.in_dim != inter)
            return error.LoopShapeMismatch;
        const d_out = st.sh_d_rd;
        var r0: usize = 0;
        while (r0 < rows) : (r0 += tile_rows) {
            const m = @min(tile_rows, rows - r0);
            const xp = x + r0 * d * 2;
            const dst = pm + r0 * d * 4;
            const gu = [_]exl3_linear.Call{
                .{ .layer = sh.w1, .x = xp, .ldx = @intCast(d), .x_dtype = .bf16, .xh = st.sh_xh, .y = st.sh_g, .ldy = @intCast(inter), .y_dtype = .bf16, .counters = st.sh_counters[0] },
                .{ .layer = sh.w3, .x = xp, .ldx = @intCast(d), .x_dtype = .bf16, .xh = st.sh_xh + m * @as(usize, sh.w1.k) * 2, .y = st.sh_u, .ldy = @intCast(inter), .y_dtype = .bf16, .counters = st.sh_counters[1] },
            };
            try exl3_linear.rotMany(e.lin, e.s, &gu, m, false);
            try exl3_linear.glinear(e.lin, e.s, &gu, m, st.sh_z, false, false);
            if (!st.cfg.fp32_lora) {
                const r: usize = ll.w1.?.rank;
                try e.blas.gemmBf16NN(xp, d, ll.w1_w3_a, 2 * r, st.ws_mid_bf16, 2 * r, m, 2 * r, d, 1.0, 0.0);
                try e.blas.gemmBf16StridedBatched(st.ws_mid_bf16, 2 * r, r, ll.w1_w3_b, inter, r * inter, st.sh_g, inter, tile_rows * inter, m, inter, r, 2, 1.0, 1.0);
            } else {
                try st.applyLoraBf16(e, xp, d, st.sh_g, inter, ll.w1.?, m);
                try st.applyLoraBf16(e, xp, d, st.sh_u, inter, ll.w3.?, m);
            }
            try e.ops.swigluLimit(e.s, st.sh_g, st.sh_u, st.sh_act, m * inter, e.c.swiglu_limit);
            if (sh.w2.dense != 0) {
                if (is_decode) {
                    try dense.gemv(e.dk orelse return error.NoDenseKernels, e.s, sh.w2, st.sh_act, inter, d_out, d, m, false);
                } else {
                    try dense.gemm(e.blas, sh.w2, st.sh_act, inter, d_out, d, m, false);
                }
            } else {
                const down = [_]exl3_linear.Call{.{ .layer = sh.w2, .x = st.sh_act, .ldx = @intCast(inter), .x_dtype = .bf16, .xh = st.sh_xh, .y = d_out, .ldy = @intCast(d), .y_dtype = .f32, .counters = st.sh_counters[2] }};
                try exl3_linear.rotMany(e.lin, e.s, &down, m, false);
                try exl3_linear.glinear(e.lin, e.s, &down, m, st.sh_z, false, false);
            }
            const p = ll.w2.?;
            if (sh.edit == null and !st.cfg.fp32_lora and p.rank == 16) {
                try e.blas.gemmBf16NN(st.sh_act, inter, p.a, 16, st.ws_mid_bf16, 16, m, 16, inter, 1.0, 0.0);
                try e.ops.loraR16Add2F32(e.s, st.ws_mid_bf16, p.b, d_out, dst, m, d);
            } else {
                try st.applyLoraF32Accum(e, st.sh_act, inter, d_out, p, m);
                if (sh.edit) |ed| {
                    try dense.edit(e.dk orelse return error.NoDenseKernels, e.s, ed, d_out, d, dst, d, d, m, true);
                } else {
                    try e.ops.addF32(e.s, dst, d_out, m * d);
                }
            }
        }
    }
};

/// Before weights.load, assign this metadata-only mask to weights.loop_shared_layers.
/// OFF never touches the adapter directory. State.open keeps its donor signature.
pub fn sharedLayerMask(gpa: std.mem.Allocator, io: std.Io, n_layers: usize, cfg: EnvConfig) !u64 {
    if (!cfg.valid) return error.BadLoopConfig;
    if (!cfg.enabled()) return 0;
    if (cfg.depth != 2) return error.UnsupportedLoopDepth;
    const dir = cfg.dir orelse return error.MissingLoopDir;
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const inputs = try readAdapterInputs(arena.allocator(), io, dir, n_layers);
    var mask: u64 = 0;
    for (inputs.core.layers) |li| mask |= @as(u64, 1) << @intCast(li);
    for (inputs.coda.layers) |li| mask |= @as(u64, 1) << @intCast(li);
    return mask;
}

const AdapterPart = struct {
    config: ?[]const u8,
    layers: []const usize,
    tensor_path: ?[]const u8,
};

const AdapterInputs = struct {
    text: []const u8,
    obj: std.json.ObjectMap,
    bounds: [2]usize,
    entry_path: []const u8,
    core: AdapterPart,
    coda: AdapterPart,
};

// The mask, handshake and loader resolve the same files. Keep the original
// JSON bytes for the handshake and leave tensor files unopened here.
fn readAdapterInputs(a: std.mem.Allocator, io: std.Io, dir: []const u8, n_layers: usize) !AdapterInputs {
    const path = try std.fs.path.join(a, &.{ dir, "loop.json" });
    const text = try std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(1 << 20));
    const parsed = try std.json.parseFromSliceLeaky(std.json.Value, a, text, .{});
    if (parsed != .object) return error.BadLoopConfig;
    const fmt = parsed.object.get("format") orelse return error.BadLoopConfig;
    if (fmt != .string or !std.mem.eql(u8, fmt.string, "sushi-dsv41-loop-v1")) return error.BadLoopConfig;
    const bounds = try coreBounds(parsed.object, n_layers);
    return .{
        .text = text,
        .obj = parsed.object,
        .bounds = bounds,
        .entry_path = try std.fs.path.join(a, &.{ dir, "entry.safetensors" }),
        .core = try readAdapterPart(a, io, dir, parsed.object, "core", bounds[0], bounds[1]),
        .coda = try readAdapterPart(a, io, dir, parsed.object, "coda", bounds[1], n_layers),
    };
}

fn metaInt(maybe: ?std.json.Value) !usize {
    const v = maybe orelse return error.BadLoopConfig;
    if (v != .integer) return error.BadLoopConfig;
    return std.math.cast(usize, v.integer) orelse error.BadLoopConfig;
}

fn coreBounds(obj: std.json.ObjectMap, n_layers: usize) ![2]usize {
    const v = obj.get("core") orelse return error.BadLoopConfig;
    if (v != .array or v.array.items.len != 2) return error.BadLoopConfig;
    const start = try metaInt(v.array.items[0]);
    const end = try metaInt(v.array.items[1]);
    // fillWhole checks for the core before replayCut, so even a start at the cut skips bounded replay.
    if (start <= n_layers / 2 or start >= end or end > n_layers or n_layers > max_layers) return error.LoopShapeMismatch;
    return .{ start, end };
}

fn readAdapterPart(a: std.mem.Allocator, io: std.Io, dir: []const u8, obj: std.json.ObjectMap, part: []const u8, lo: usize, hi: usize) !AdapterPart {
    const path = try std.fs.path.join(a, &.{ dir, part, "adapter_config.json" });
    const text: ?[]const u8 = std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(1 << 20)) catch |err| switch (err) {
        error.FileNotFound => null,
        else => return err,
    };
    const layers = try parseAdapterLayers(a, obj, text, part, lo, hi);
    return .{
        .config = text,
        .layers = layers,
        .tensor_path = if (layers.len == 0) null else try std.fs.path.join(a, &.{ dir, part, "adapter.safetensors" }),
    };
}

const Sha = std.crypto.hash.sha2.Sha256;

/// Keep the six file hashes in export order. For incomplete exports only,
/// append one byte identifying the omitted slots (two bits per part).
pub fn hashAdapterFiles(gpa: std.mem.Allocator, io: std.Io, dir: []const u8, n_layers: usize, digest: *Sha) !void {
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const inputs = try readAdapterInputs(arena.allocator(), io, dir, n_layers);
    var hash: [Sha.digest_length]u8 = undefined;
    Sha.hash(inputs.text, &hash, .{});
    digest.update(&hash);
    try hashTensor(io, inputs.entry_path, digest);
    var missing: u8 = 0;
    for ([_]AdapterPart{ inputs.core, inputs.coda }) |part| {
        missing <<= 2;
        if (part.config) |text| {
            Sha.hash(text, &hash, .{});
            digest.update(&hash);
        } else missing |= 1;
        if (part.tensor_path) |path| {
            try hashTensor(io, path, digest);
        } else missing |= 2;
    }
    if (missing != 0) digest.update(&.{missing});
}

fn hashTensor(io: std.Io, path: []const u8, digest: *Sha) !void {
    const file = try std.Io.Dir.cwd().openFile(io, path, .{});
    defer file.close(io);
    var buffer: [16384]u8 = undefined;
    var reader = file.readerStreaming(io, &buffer);
    var chunk: [32768]u8 = undefined;
    var h = Sha.init(.{});
    while (true) {
        const n = try reader.interface.readSliceShort(&chunk);
        h.update(chunk[0..n]);
        if (n != chunk.len) break;
    }
    digest.update(&h.finalResult());
}

fn isAllZeroF32(bytes: []const u8) bool {
    for (bytes) |b| if (b != 0) return false;
    return true;
}

/// IEEE-754 round-to-nearest-even (RNE) FP32 -> BF16 conversion, matching PyTorch `.to(torch.bfloat16)` and `__float2bfloat16_rn`.
pub fn f32ToBf16Bits(x: f32) u16 {
    const bits: u32 = @bitCast(x);
    if ((bits & 0x7f80_0000) == 0x7f80_0000 and (bits & 0x007f_ffff) != 0) {
        return @truncate((bits >> 16) | 0x0040);
    }
    const lsb: u32 = (bits >> 16) & 1;
    const rounding_bias: u32 = 0x7fff + lsb;
    return @truncate((bits + rounding_bias) >> 16);
}

/// Resolves the adapted layer IDs for `part` ("core" or "coda") from `<part>/adapter_config.json` (`adapter_layers`),
/// falling back to `loop.json` `adapters.<part>.layers`, or `[l_start, l_end)` when neither is present.
pub fn parseAdapterLayers(
    ha: std.mem.Allocator,
    meta_obj: std.json.ObjectMap,
    cfg_text: ?[]const u8,
    part: []const u8,
    l_start: usize,
    l_end: usize,
) ![]const usize {
    if (cfg_text) |txt| {
        const parsed = try std.json.parseFromSliceLeaky(std.json.Value, ha, txt, .{});
        if (parsed != .object) return error.BadLoopConfig;
        if (parsed.object.get("adapter_layers")) |arr_v| {
            if (arr_v != .array) return error.BadLoopConfig;
            return validateLayerList(ha, arr_v.array.items, l_start, l_end);
        }
    }
    if (meta_obj.get("adapters")) |ad_v| {
        if (ad_v == .object) {
            if (ad_v.object.get(part)) |part_v| {
                if (part_v == .object) {
                    if (part_v.object.get("layers")) |arr_v| {
                        if (arr_v != .array) return error.BadLoopConfig;
                        return validateLayerList(ha, arr_v.array.items, l_start, l_end);
                    }
                }
            }
        }
    }
    const out = try ha.alloc(usize, l_end - l_start);
    for (0..out.len) |i| out[i] = l_start + i;
    return out;
}

fn validateLayerList(ha: std.mem.Allocator, items: []const std.json.Value, l_start: usize, l_end: usize) ![]const usize {
    const out = try ha.alloc(usize, items.len);
    for (items, 0..) |it, idx| {
        if (it != .integer or it.integer < 0) return error.BadLoopConfig;
        const li: usize = @intCast(it.integer);
        if (li < l_start or li >= l_end) return error.LoopShapeMismatch;
        if (idx > 0 and li <= out[idx - 1]) return error.BadLoopConfig;
        out[idx] = li;
    }
    return out;
}

test "loop EnvConfig defaults are disabled (stock)" {
    const cfg: EnvConfig = .{};
    try std.testing.expect(!cfg.enabled());
    try std.testing.expectEqual(@as(usize, 1), cfg.depth);
    try std.testing.expectEqual(@as(f32, 0.0), cfg.omega);
    try std.testing.expectEqual(CdRef.prev, cfg.cd_ref);
    try std.testing.expect(!cfg.zero);
    try std.testing.expect(cfg.replay);
    try std.testing.expectEqual(@as(f32, 0.0), cfg.margin_tau);
    try std.testing.expect(!cfg.fp32_lora);
    try std.testing.expect(cfg.probe_path == null);
}

test "isAllZeroF32 detects zeroed gate tensors" {
    const z = [_]u8{ 0, 0, 0, 0, 0, 0, 0, 0 };
    const nz = [_]u8{ 0, 0, 0, 0, 0, 0, 0x80, 0x3f };
    try std.testing.expect(isAllZeroF32(&z));
    try std.testing.expect(!isAllZeroF32(&nz));
}

test "f32ToBf16Bits matches IEEE-754 RNE rounding" {
    try std.testing.expectEqual(@as(u16, 0x0000), f32ToBf16Bits(0.0));
    try std.testing.expectEqual(@as(u16, 0x3f80), f32ToBf16Bits(1.0));
    try std.testing.expectEqual(@as(u16, 0xc000), f32ToBf16Bits(-2.0));
    // Tie to even: 0x3f80_8000 -> 0x3f80; 0x3f81_8000 -> 0x3f82
    try std.testing.expectEqual(@as(u16, 0x3f80), f32ToBf16Bits(@bitCast(@as(u32, 0x3f80_8000))));
    try std.testing.expectEqual(@as(u16, 0x3f82), f32ToBf16Bits(@bitCast(@as(u32, 0x3f81_8000))));
    // NaN stays NaN
    const nan_bf16 = f32ToBf16Bits(std.math.nan(f32));
    try std.testing.expect((nan_bf16 & 0x7f80) == 0x7f80 and (nan_bf16 & 0x007f) != 0);
}

test "coreBounds requires a nonempty core strictly after the prefill replay cut" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const ha = arena.allocator();
    const cases = [_]struct { start: usize, end: usize, layers: usize = 40, valid: bool = false }{
        .{ .start = 19, .end = 36 },
        .{ .start = 20, .end = 36 },
        .{ .start = 21, .end = 36, .valid = true },
        .{ .start = 24, .end = 36, .valid = true },
        .{ .start = 21, .end = 36, .layers = 42 },
        .{ .start = 24, .end = 40, .valid = true },
        .{ .start = 24, .end = 24 },
        .{ .start = 24, .end = 23 },
        .{ .start = 24, .end = 41 },
        .{ .start = 30, .end = 36, .layers = max_layers + 1 },
    };
    for (cases) |case| {
        const json = try std.fmt.allocPrint(ha, "{{\"core\":[{d},{d}]}}", .{ case.start, case.end });
        const meta = try std.json.parseFromSliceLeaky(std.json.Value, ha, json, .{});
        const bounds = coreBounds(meta.object, case.layers);
        if (case.valid) {
            try std.testing.expectEqual([2]usize{ case.start, case.end }, try bounds);
        } else {
            try std.testing.expectError(error.LoopShapeMismatch, bounds);
        }
    }
}

test "parseAdapterLayers handles v41-000060 subset coda [36, 37] and R5-A full coda [36..39]" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const ha = arena.allocator();

    const meta_v41 = try std.json.parseFromSliceLeaky(std.json.Value, ha,
        \\{"core":[24,36],"coda":[36,37],"adapters":{"coda":{"layers":[36,37]}}}
    , .{});
    const coda_cfg_v41 =
        \\{"rank":16,"adapter_layers":[36,37]}
    ;
    const layers_v41 = try parseAdapterLayers(ha, meta_v41.object, coda_cfg_v41, "coda", 36, 40);
    try std.testing.expectEqualSlices(usize, &.{ 36, 37 }, layers_v41);

    const layers_v41_fallback = try parseAdapterLayers(ha, meta_v41.object, null, "coda", 36, 40);
    try std.testing.expectEqualSlices(usize, &.{ 36, 37 }, layers_v41_fallback);

    const empty_meta = try std.json.parseFromSliceLeaky(std.json.Value, ha, "{}", .{});
    const layers_r5a = try parseAdapterLayers(ha, empty_meta.object, null, "coda", 36, 40);
    try std.testing.expectEqualSlices(usize, &.{ 36, 37, 38, 39 }, layers_r5a);
}
