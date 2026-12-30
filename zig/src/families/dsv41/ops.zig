//! The torch operations of the served forward that only move or widen bytes, on TensorFold's own torch-op kernels
//! (zig/kernels/cuda/torch_ops: pointwise.cu, movement.cu; ours in dsv41_ops.cu) with their development launchers'
//! geometry: `.float()` of bf16 and fp16 (exact), `.to(bf16)` of fp32 (round to nearest even), `.contiguous()` and row
//! copies, row gathers and scatters by index (`t[idx]`, `t[idx] = rows`), and the integer selections of the indexer
//! (torch's top-k of int64 keys, kernels.topk_indices). Their bytes are the same as torch's by construction; the layer
//! gate checks them.
// Loop launchers derived from Mikehutu's Apache-2.0 patches 0069, 0074, 0075; see loop.hip for provenance.
const std = @import("std");
const gpu = @import("gpu");
const loop_kernels = @import("loop_kernels.zig");

/// launch_shape.h's tf_launch_blocks: a block a `threads` elements, at most 65535.
fn blocks(count: usize, threads: usize) u32 {
    return @intCast(@min((count + threads - 1) / threads, 65535));
}

/// tf_ds_l2_prefetch_kernel's argument: up to 16 device ranges; mode 0: plain loads (read on HIP, padding on CUDA).
pub const Prefetch = extern struct { ptr: [16]u64 = @splat(0), bytes: [16]u64 = @splat(0), n: c_int = 0, mode: c_int = 0 };

comptime {
    // both kernels' layouts: 264 bytes with and without the named mode
    std.debug.assert(@sizeOf(Prefetch) == 264 and @offsetOf(Prefetch, "ptr") == 0 and @offsetOf(Prefetch, "bytes") == 128);
    std.debug.assert(@offsetOf(Prefetch, "n") == 256 and @offsetOf(Prefetch, "mode") == 260);
}

pub const Ops = struct {
    pointwise: gpu.Module,
    movement: gpu.Module,
    family: gpu.Module,
    to_f32: gpu.Function,
    f16_to_f32: gpu.Function,
    add2_bf16: gpu.Function,
    topk_i64: gpu.Function,
    topk_indices: gpu.Function,
    scatter: gpu.Function,
    cand_fast: gpu.Function,
    iota_vis: gpu.Function,
    l2_prefetch: ?gpu.Function, // NVIDIA's L2 prefetch (CUDA builds)
    block_max: gpu.Function,
    pool_pick: gpu.Function,
    apply_pool: gpu.Function,
    to_bf16: ?gpu.Function, // loaded on CUDA, never launched by the family
    strided: gpu.Function,
    gather: gpu.Function,
    copy16: gpu.Function,
    argmax_rows: gpu.Function,
    // TF_DS_HEAD_ARGMAX (HIP kit only): a rank's half argmax, (value, local id) a row, and the ranks' merge
    argmax_half: ?gpu.Function = null,
    head_merge: ?gpu.Function = null,
    head_topk: ?gpu.Function = null, // sampled rows: a rank's half's top `want` (value, local id) candidates
    gpu_clock: ?gpu.Function, // profiles only
    /// HIP: nanoseconds a tick of the device's constant wall clock in 32.32 fixed point, glue.clock's last parameter
    /// (CUDA's %globaltimer counts nanoseconds itself).
    clock_ns_q32: u64 = 0,
    /// The functions are the AMD kit's (hip_load.zig): unload leaves its modules alone.
    kit_owned: bool = false,
    loop_module: if (gpu.backend == .hip) ?loop_kernels.Module else void = if (gpu.backend == .hip) null else {},

    /// The three images (cuda.kernels.torch_pointwise, torch_movement and dsv41_ops, or the fatbins' bytes).
    pub fn load(d: *const gpu.Driver, pointwise: []const u8, movement: []const u8, family: []const u8) !Ops {
        var pw = try gpu.Module.load(d, pointwise);
        errdefer pw.unload();
        var mv = try gpu.Module.load(d, movement);
        errdefer mv.unload();
        var fm = try gpu.Module.load(d, family);
        errdefer fm.unload();
        return .{
            .pointwise = pw,
            .movement = mv,
            .family = fm,
            .to_f32 = try pw.function("tf_bf16_to_f32_kernel"),
            .f16_to_f32 = try fm.function("tf_ds_f16_to_f32_kernel"),
            .add2_bf16 = try fm.function("tf_ds_add2_bf16_kernel"),
            .topk_i64 = try fm.function("tf_ds_topk_i64_kernel"),
            .topk_indices = try fm.function("tf_ds_topk_indices_kernel"),
            .scatter = try fm.function("tf_ds_scatter_rows_kernel"),
            .cand_fast = try fm.function("tf_ds_cand_fast_kernel"),
            .iota_vis = try fm.function("tf_ds_iota_vis_kernel"),
            .l2_prefetch = try fm.function("tf_ds_l2_prefetch_kernel"),
            .block_max = try fm.function("tf_ds_block_max_kernel"),
            .pool_pick = try fm.function("tf_ds_pool_pick_kernel"),
            .apply_pool = try fm.function("tf_ds_apply_pool_kernel"),
            .to_bf16 = try pw.function("tf_f32_to_bf16_kernel"),
            .strided = try mv.function("tf_strided_copy_kernel"),
            .gather = try mv.function("tf_gather_rows_kernel"),
            .copy16 = try fm.function("tf_ds_copy_rows16_kernel"),
            .argmax_rows = try fm.function("tf_ds_argmax_rows_kernel"),
            .gpu_clock = try fm.function("tf_ds_clock_kernel"),
        };
    }

    pub fn unload(o: *Ops) void {
        if (!o.kit_owned) {
            o.pointwise.unload();
            o.movement.unload();
            o.family.unload();
        }
        o.* = undefined;
    }

    fn go(f: gpu.Function, s: gpu.Stream, grid: usize, block: u32, args: *gpu.Args) !void {
        try gpu.launch.launch(f, .{ .grid = .{ .x = @intCast(grid) }, .block = .{ .x = block } }, s, args);
    }

    /// Startup only, with the model's HIP context current. Call only when the loop is enabled.
    pub fn loadLoop(o: *Ops, a: std.mem.Allocator, d: *const gpu.Driver, arch: []const u8, image: loop_kernels.Image) !void {
        if (gpu.backend != .hip) return error.UnsupportedBackend;
        if (o.loop_module != null) return error.LoopModuleAlreadyLoaded;
        o.loop_module = try loop_kernels.Module.load(a, d, arch, image);
    }

    /// Also valid on startup rollback before any launch. On close call only after graphs are destroyed
    /// and the stream is successfully drained; on a failed drain leave the code resident.
    pub fn unloadLoop(o: *Ops) void {
        if (gpu.backend == .hip) {
            if (o.loop_module) |*m| m.unload();
            o.loop_module = null;
        }
    }

    fn submitLoop(o: *const Ops, entry: loop_kernels.Entry, s: gpu.Stream, grid: usize, args: *gpu.Args) !void {
        if (gpu.backend != .hip) return error.UnsupportedBackend;
        const m = if (o.loop_module) |*m| m else return error.LoopModuleNotLoaded;
        try m.submit(entry, s, @intCast(grid), args);
    }

    pub fn workspaceEntryPrep(o: *const Ops, s: gpu.Stream, anchor: u64, state: u64, pair: u64, s_hat: u64, n_rows: usize, dim: usize, eps: f32) !void {
        if (n_rows == 0) return;
        var a: gpu.Args = .{};
        a.add(anchor);
        a.add(state);
        a.add(pair);
        a.add(s_hat);
        a.add(@as(c_int, @intCast(dim)));
        a.add(eps);
        try o.submitLoop(.workspace_entry_prep, s, n_rows, &a);
    }

    pub fn workspaceEntryMix(o: *const Ops, s: gpu.Stream, anchor: u64, s_hat: u64, delta: u64, gs: u64, gm: u64, out: u64, rows: usize, hc: usize, dim: usize) !void {
        const total = rows * hc * dim;
        if (total == 0) return;
        const hcD = hc * dim;
        const vec2 = (hcD & 1) == 0 and ((anchor | out) & 3) == 0 and ((s_hat | delta | gs | gm) & 7) == 0;
        const elems = if (vec2) total / 2 else total;
        var a: gpu.Args = .{};
        a.add(anchor);
        a.add(s_hat);
        a.add(delta);
        a.add(gs);
        a.add(gm);
        a.add(out);
        a.add(@as(c_longlong, @intCast(rows)));
        a.add(@as(c_int, @intCast(hc)));
        a.add(@as(c_int, @intCast(dim)));
        try o.submitLoop(.workspace_entry_mix, s, blocks(elems, 256), &a);
    }

    pub fn loopCd(o: *const Ops, s: gpu.Stream, final_s: u64, ref_s: u64, out: u64, n_rows: usize, dim: usize, omega: f32, eps: f32) !void {
        if (n_rows == 0) return;
        var a: gpu.Args = .{};
        a.add(final_s);
        a.add(ref_s);
        a.add(out);
        a.add(@as(c_int, @intCast(dim)));
        a.add(omega);
        a.add(eps);
        try o.submitLoop(.cd, s, n_rows, &a);
    }

    pub fn bf16ToF32Strided(o: *const Ops, s: gpu.Stream, src: u64, src_ld: usize, dst: u64, rows: usize, cols: usize) !void {
        const total = rows * cols;
        if (total == 0) return;
        var a: gpu.Args = .{};
        a.add(src);
        a.add(@as(c_longlong, @intCast(src_ld)));
        a.add(dst);
        a.add(@as(c_int, @intCast(rows)));
        a.add(@as(c_int, @intCast(cols)));
        try o.submitLoop(.bf16_to_f32_strided, s, blocks(total, 256), &a);
    }

    pub fn loraAddBf16(o: *const Ops, s: gpu.Stream, dst: u64, dst_ld: usize, delta: u64, rows: usize, cols: usize) !void {
        const total = rows * cols;
        if (total == 0) return;
        var a: gpu.Args = .{};
        a.add(dst);
        a.add(@as(c_longlong, @intCast(dst_ld)));
        a.add(delta);
        a.add(@as(c_int, @intCast(rows)));
        a.add(@as(c_int, @intCast(cols)));
        try o.submitLoop(.lora_add_bf16, s, blocks(total, 256), &a);
    }

    pub fn addF32(o: *const Ops, s: gpu.Stream, dst: u64, src: u64, count: usize) !void {
        if (count == 0) return;
        const vec4 = (count & 3) == 0 and ((dst | src) & 15) == 0;
        const elems = if (vec4) count / 4 else count;
        var a: gpu.Args = .{};
        a.add(dst);
        a.add(src);
        a.add(@as(u64, count));
        try o.submitLoop(.add_f32, s, blocks(elems, 256), &a);
    }

    pub fn swigluLimit(o: *const Ops, s: gpu.Stream, gate: u64, up: u64, out: u64, count: usize, limit: f32) !void {
        if (count == 0) return;
        const vec2 = (count & 1) == 0 and ((gate | up | out) & 3) == 0;
        const elems = if (vec2) count / 2 else count;
        var a: gpu.Args = .{};
        a.add(gate);
        a.add(up);
        a.add(out);
        a.add(@as(u64, count));
        a.add(limit);
        try o.submitLoop(.swiglu_limit, s, blocks(elems, 256), &a);
    }

    pub fn zeroSlotWt(o: *const Ops, s: gpu.Stream, wts: u64, rows: usize, slots: usize, slot_idx: usize) !void {
        if (rows == 0) return;
        var a: gpu.Args = .{};
        a.add(wts);
        a.add(@as(c_int, @intCast(rows)));
        a.add(@as(c_int, @intCast(slots)));
        a.add(@as(c_int, @intCast(slot_idx)));
        try o.submitLoop(.zero_slot_wt, s, blocks(rows, 256), &a);
    }

    pub fn dropSlot(o: *const Ops, s: gpu.Stream, pick: u64, wts: u64, rows: usize, slots: usize, slot_idx: usize) !void {
        if (rows == 0) return;
        var a: gpu.Args = .{};
        a.add(pick);
        a.add(wts);
        a.add(@as(c_int, @intCast(rows)));
        a.add(@as(c_int, @intCast(slots)));
        a.add(@as(c_int, @intCast(slot_idx)));
        try o.submitLoop(.drop_slot, s, blocks(rows, 256), &a);
    }

    pub fn loraR16Add2F32(o: *const Ops, s: gpu.Stream, mid: u64, b: u64, src: u64, dst: u64, rows: usize, cols: usize) !void {
        if (rows == 0 or cols == 0) return;
        if (rows > 64) return error.LoopLaunchTooManyRows;
        var a: gpu.Args = .{};
        a.add(mid);
        a.add(b);
        a.add(src);
        a.add(dst);
        a.add(@as(c_int, @intCast(rows)));
        a.add(@as(c_int, @intCast(cols)));
        try o.submitLoop(.lora_r16_add2_f32, s, blocks(cols, 128), &a);
    }

    pub fn loraR16DualBf16(o: *const Ops, s: gpu.Stream, mid: u64, b0: u64, out0: u64, cols0: usize, b1: u64, out1: u64, cols1: usize, rows: usize) !void {
        if (rows == 0 or (cols0 == 0 and cols1 == 0)) return;
        if (rows > 64) return error.LoopLaunchTooManyRows;
        const n_blk0 = blocks(cols0, 128);
        const n_blk1 = blocks(cols1, 128);
        var a: gpu.Args = .{};
        a.add(mid);
        a.add(b0);
        a.add(out0);
        a.add(@as(c_int, @intCast(cols0)));
        a.add(b1);
        a.add(out1);
        a.add(@as(c_int, @intCast(cols1)));
        a.add(@as(c_int, @intCast(rows)));
        a.add(@as(c_int, @intCast(n_blk0)));
        try o.submitLoop(.lora_r16_dual_bf16, s, n_blk0 + n_blk1, &a);
    }

    /// `.float()` of `count` bf16 values (exact).
    pub fn toF32(o: *const Ops, s: gpu.Stream, in: u64, out: u64, count: usize) !void {
        if (count == 0) return;
        var a: gpu.Args = .{};
        a.add(in);
        a.add(out);
        a.add(@as(u64, count));
        try go(o.to_f32, s, blocks(count, 256), 256, &a);
    }

    /// `.float()` of `count` fp16 values (exact).
    pub fn f16ToF32(o: *const Ops, s: gpu.Stream, in: u64, out: u64, count: usize) !void {
        if (count == 0) return;
        var a: gpu.Args = .{};
        a.add(in);
        a.add(out);
        a.add(@as(u64, count));
        try go(o.f16_to_f32, s, blocks(count, 256), 256, &a);
    }

    /// Comm.sum of two ranks' fp32 partials then `.to(bf16)`: out = bf16(g0 + g1), one fp32 add in rank order.
    pub fn add2Bf16(o: *const Ops, s: gpu.Stream, g0: u64, g1: u64, out: u64, count: usize) !void {
        if (count == 0) return;
        var a: gpu.Args = .{};
        a.add(g0);
        a.add(g1);
        a.add(out);
        a.add(@as(u64, count));
        try go(o.add2_bf16, s, blocks(count, 256), 256, &a);
    }

    /// keys.topk(k, sorted=False).values of unique int64 keys [rows, n] (row stride ks) into top [rows, k], the set in no
    /// particular order (_topk_finish sorts the indices).
    pub fn topkI64(o: *const Ops, s: gpu.Stream, keys: u64, ks: usize, rows: usize, n: usize, k: usize, top: u64) !void {
        if (rows == 0) return;
        if (k > n) return error.BadTopK;
        var a: gpu.Args = .{};
        a.add(keys);
        a.add(@as(c_longlong, @intCast(ks)));
        a.add(@as(c_int, @intCast(n)));
        a.add(@as(c_int, @intCast(k)));
        a.add(top);
        try gpu.launch.launch(o.topk_i64, .{ .grid = .{ .x = @intCast(rows) }, .block = .{ .x = 1024 } }, s, &a);
    }

    /// kernels.topk_indices(score, k) with torch.where(top < vis, top, -1): each row's k highest fp32 scores' columns
    /// ascending (ties to the lower column), a column at or past vis[r] as -1. score [rows, n] (row stride ss), vis
    /// [rows] int64, out [rows, k] int64.
    pub fn topkIndices(o: *const Ops, s: gpu.Stream, score: u64, ss: usize, rows: usize, n: usize, k: usize, vis: u64, out: u64) !void {
        if (rows == 0) return;
        if (k > n or k > 2048) return error.BadTopK;
        var a: gpu.Args = .{};
        a.add(score);
        a.add(@as(c_longlong, @intCast(ss)));
        a.add(@as(c_int, @intCast(n)));
        a.add(@as(c_int, @intCast(k)));
        a.add(vis);
        a.add(out);
        try gpu.launch.launch(o.topk_indices, .{ .grid = .{ .x = @intCast(rows) }, .block = .{ .x = 1024 } }, s, &a);
    }

    /// dst row idx[i] = src row i (`t[idx] = rows`, distinct int64 indices): `rows` rows of `bytes` bytes, src rows
    /// `src_ld` bytes apart, dst rows `dst_ld`.
    pub fn scatterRows(o: *const Ops, s: gpu.Stream, src: u64, src_ld: usize, idx: u64, dst: u64, dst_ld: usize, bytes: usize, rows: usize) !void {
        if (rows == 0) return;
        var a: gpu.Args = .{};
        a.add(src);
        a.add(@as(c_longlong, @intCast(src_ld)));
        a.add(idx);
        a.add(dst);
        a.add(@as(c_longlong, @intCast(dst_ld)));
        a.add(@as(c_longlong, @intCast(bytes)));
        a.add(@as(c_int, @intCast(rows)));
        try go(o.scatter, s, rows, 256, &a);
    }

    /// rounds.py _candidates_fast's mask when the pool takes every block: out [rows, nb] u8 (row stride os) = the block
    /// of bsize scores (row stride ss) has a maximum above -inf, or is the row's newest, (vis - 1) // bsize.
    pub fn candFast(o: *const Ops, s: gpu.Stream, score: u64, ss: usize, nb: usize, bsize: usize, vis: u64, out: u64, os: usize, rows: usize) !void {
        if (rows == 0) return;
        var a: gpu.Args = .{};
        a.add(score);
        a.add(@as(c_longlong, @intCast(ss)));
        a.add(@as(c_int, @intCast(nb)));
        a.add(@as(c_int, @intCast(bsize)));
        a.add(vis);
        a.add(out);
        a.add(@as(c_longlong, @intCast(os)));
        try gpu.launch.launch(o.cand_fast, .{ .grid = .{ .x = blocks(nb, 256), .y = @intCast(rows) }, .block = .{ .x = 256 } }, s, &a);
    }

    /// Every 128-byte line of `pf`'s ranges touched into L2 (CUDA: one block of 128 threads; HIP: the kit's
    /// exl3.l2_prefetch, 40 blocks of 256, 16-byte loads that allocate in the memory-side cache); writes nothing.
    pub fn l2Prefetch(o: *const Ops, s: gpu.Stream, pf: Prefetch) !void {
        if (pf.n == 0) return;
        // the served decode settings (exl3/prefetch.py): 3 us before the first wave, waves of 128 chunks of 8 KiB
        // at 230 GB/s (TF_EXL3_L2_DELAY_NS, TF_EXL3_L2_RATE_GBPS), one block
        const delay_ns: c_longlong = 3000;
        const wave_ns: c_longlong = @intFromFloat(128.0 * 8192.0 / 230.0);
        var a: gpu.Args = .{};
        a.add(pf);
        a.add(delay_ns);
        a.add(wave_ns);
        const shape: gpu.launch.Config = if (gpu.backend == .hip) .{ .grid = .{ .x = 40 }, .block = .{ .x = 256 } } else .{ .grid = .{ .x = 1 }, .block = .{ .x = 128 } };
        try gpu.launch.launch(o.l2_prefetch orelse return error.NoL2Prefetch, shape, s, &a);
    }

    /// The indexer's selection of every scanned key (its top-k takes all nb): out [rows, nb] int64 = j where j <
    /// vis[r], else -1 (vis [rows] int64), on the device.
    pub fn iotaVis(o: *const Ops, s: gpu.Stream, vis: u64, out: u64, nb: usize, rows: usize) !void {
        if (rows == 0 or nb == 0) return;
        var a: gpu.Args = .{};
        a.add(vis);
        a.add(out);
        a.add(@as(c_int, @intCast(nb)));
        try gpu.launch.launch(o.iota_vis, .{ .grid = .{ .x = blocks(nb, 256), .y = @intCast(rows) }, .block = .{ .x = 256 } }, s, &a);
    }

    /// The candidate pool's block maxima (model.py _candidates, rounds.py _candidate_blocks): out [rows, nb] fp32 (row
    /// stride os, nb = ceil(width / bsize)) = each block's maximum of the scores [rows, width] (row stride ss; the last
    /// block padded with -inf, a NaN wins), the row's newest block (vis - 1) // bsize pinned to +inf.
    pub fn blockMax(o: *const Ops, s: gpu.Stream, score: u64, ss: usize, width: usize, bsize: usize, vis: u64, out: u64, os: usize, rows: usize) !void {
        if (rows == 0) return;
        const nb = (width + bsize - 1) / bsize;
        var a: gpu.Args = .{};
        a.add(score);
        a.add(@as(c_longlong, @intCast(ss)));
        a.add(@as(c_int, @intCast(width)));
        a.add(@as(c_int, @intCast(bsize)));
        a.add(vis);
        a.add(out);
        a.add(@as(c_longlong, @intCast(os)));
        a.add(@as(c_int, @intCast(nb)));
        try gpu.launch.launch(o.block_max, .{ .grid = .{ .x = blocks(nb, 256), .y = @intCast(rows) }, .block = .{ .x = 256 } }, s, &a);
    }

    /// The pool from each row's top blocks idx [rows, k] int64 of the block maxima bmax [rows, nb] (row stride bs):
    /// _candidates' mask u8 [rows, nb] (row stride ms; zeros but the picked blocks above -inf) and/or
    /// _candidate_blocks' list int32 [rows, k] (the block, or -1 when its maximum is not above -inf); 0 leaves one out.
    pub fn poolPick(o: *const Ops, s: gpu.Stream, bmax: u64, bs: usize, nb: usize, idx: u64, k: usize, mask: u64, ms: usize, cblk: u64, rows: usize) !void {
        if (rows == 0) return;
        var a: gpu.Args = .{};
        a.add(bmax);
        a.add(@as(c_longlong, @intCast(bs)));
        a.add(@as(c_int, @intCast(nb)));
        a.add(idx);
        a.add(@as(c_int, @intCast(k)));
        a.add(mask);
        a.add(@as(c_longlong, @intCast(ms)));
        a.add(cblk);
        try gpu.launch.launch(o.pool_pick, .{ .grid = .{ .x = @intCast(rows) }, .block = .{ .x = 1024 } }, s, &a);
    }

    /// model.py apply_candidates, in place: -inf at every column of score [rows, width] (row stride ss) whose block of
    /// bsize the row's pool mask (u8, row stride ms) leaves out.
    pub fn applyPool(o: *const Ops, s: gpu.Stream, score: u64, ss: usize, width: usize, bsize: usize, mask: u64, ms: usize, rows: usize) !void {
        if (rows == 0) return;
        var a: gpu.Args = .{};
        a.add(score);
        a.add(@as(c_longlong, @intCast(ss)));
        a.add(@as(c_int, @intCast(width)));
        a.add(@as(c_int, @intCast(bsize)));
        a.add(mask);
        a.add(@as(c_longlong, @intCast(ms)));
        try gpu.launch.launch(o.apply_pool, .{ .grid = .{ .x = blocks(width, 256), .y = @intCast(rows) }, .block = .{ .x = 256 } }, s, &a);
    }

    /// `.to(torch.bfloat16)` of `count` fp32 values (round to nearest even).
    pub fn toBf16(o: *const Ops, s: gpu.Stream, in: u64, out: u64, count: usize) !void {
        if (count == 0) return;
        var a: gpu.Args = .{};
        a.add(in);
        a.add(out);
        a.add(@as(u64, count));
        try go(o.to_bf16 orelse return error.NoKernel, s, blocks(count, 256), 256, &a);
    }

    /// `rows` rows of `bytes` bytes from src (rows `src_ld` bytes apart) to dst (rows `dst_ld` bytes apart).
    pub fn copyRows(o: *const Ops, s: gpu.Stream, src: u64, src_ld: usize, dst: u64, dst_ld: usize, bytes: usize, rows: usize) !void {
        if (rows == 0) return;
        if (src_ld < bytes or dst_ld < bytes) return error.Overlap;
        if ((src | dst | src_ld | dst_ld | bytes) % 16 == 0 and rows <= 65535) {
            // 16-byte words, a word a thread (the same bytes)
            var w: gpu.Args = .{};
            w.add(src);
            w.add(@as(u64, src_ld / 16));
            w.add(dst);
            w.add(@as(u64, dst_ld / 16));
            w.add(@as(u64, bytes / 16));
            return gpu.launch.launch(o.copy16, .{ .grid = .{ .x = blocks(bytes / 16, 256), .y = @intCast(rows) }, .block = .{ .x = 256 } }, s, &w);
        }
        var a: gpu.Args = .{};
        a.add(src);
        a.add(dst);
        // tf_strided_copy (outer, middle, inner, source_outer, source_middle, destination_outer, destination_middle):
        // a row a block
        for ([_]u64{ rows, 1, bytes, src_ld, bytes, dst_ld, bytes }) |v| a.add(v);
        try go(o.strided, s, rows, 256, &a);
    }

    /// Each row's greedy token (sampling.argmax's: the first largest, a NaN never larger, 0 when the first value is
    /// NaN): out [rows] u32 of logits [rows, n] fp32 (row stride ld floats).
    pub fn argmaxRows(o: *const Ops, s: gpu.Stream, logits: u64, ld: usize, n: usize, rows: usize, out: u64) !void {
        if (rows == 0 or n == 0) return;
        var a: gpu.Args = .{};
        a.add(logits);
        a.add(@as(u64, ld));
        a.add(@as(c_int, @intCast(n)));
        a.add(out);
        try go(o.argmax_rows, s, rows, 1024, &a);
    }

    /// TF_DS_HEAD_ARGMAX: the rank's half argmax as an 8-byte (value f32, local id u32) pair a row into out [rows];
    pub fn argmaxHalf(o: *const Ops, s: gpu.Stream, logits: u64, ld: usize, n: usize, rows: usize, out: u64, first: bool) !void {
        if (rows == 0 or n == 0) return;
        var a: gpu.Args = .{};
        a.add(logits);
        a.add(@as(u64, ld));
        a.add(@as(c_int, @intCast(n)));
        a.add(@as(c_int, @intFromBool(first)));
        a.add(out);
        try go(o.argmax_half orelse return error.NoHeadArgmaxKernel, s, rows, 1024, &a);
    }

    /// TF_DS_HEAD_ARGMAX's merge: the ranks' half pairs [world, rows] into out [rows] u32 -- argmaxRows' choice.
    pub fn headMerge(o: *const Ops, s: gpu.Stream, pairs: u64, rows: usize, world: usize, half: usize, out: u64) !void {
        if (rows == 0) return;
        var a: gpu.Args = .{};
        a.add(pairs);
        a.add(@as(u32, @intCast(rows)));
        a.add(@as(u32, @intCast(world)));
        a.add(@as(u32, @intCast(half)));
        a.add(out);
        try go(o.head_merge orelse return error.NoHeadArgmaxKernel, s, blocks(rows, 32), 32, &a);
    }

    /// TF_DS_HEAD_ARGMAX's sampled rows: each row's `want` largest non-NaN logits of this rank's half as (value, id).
    pub fn headTopk(o: *const Ops, s: gpu.Stream, logits: u64, ld: usize, n: usize, rows: usize, first: bool, want: usize, out: u64, stride: usize) !void {
        if (rows == 0 or n == 0 or want == 0) return;
        var a: gpu.Args = .{};
        a.add(logits);
        a.add(@as(u64, ld));
        a.add(@as(c_int, @intCast(n)));
        a.add(@as(c_int, @intFromBool(first)));
        a.add(@as(c_int, @intCast(want)));
        a.add(out);
        a.add(@as(u64, stride));
        try go(o.head_topk orelse return error.NoHeadTopkKernel, s, rows, 1024, &a);
    }

    /// The GPU clock (ns) into buf[i] when the stream reaches it (a profile; on HIP the wall clock scaled to ns).
    pub fn gpuClock(o: *const Ops, s: gpu.Stream, buf: u64, tag: u32, reset: bool, cap: u32) !void {
        var a: gpu.Args = .{};
        a.add(buf);
        a.add(tag);
        a.add(@as(u32, @intFromBool(reset)));
        a.add(cap);
        if (gpu.backend == .hip) a.add(o.clock_ns_q32);
        try go(o.gpu_clock orelse return error.NoClockKernel, s, 1, 32, &a);
    }

    /// dst row i = src row idx[i] (int64 indices, rows of `bytes` bytes); an index outside [0, src_rows) sets the
    /// caller's zeroed uint32 flag `invalid` and leaves that row as it was.
    pub fn gatherRows(o: *const Ops, s: gpu.Stream, src: u64, src_rows: usize, idx: u64, dst: u64, bytes: usize, rows: usize, invalid: u64) !void {
        if (rows == 0) return;
        var a: gpu.Args = .{};
        a.add(src);
        a.add(dst);
        a.add(idx);
        a.add(@as(u64, rows));
        a.add(@as(u64, src_rows));
        a.add(@as(u64, bytes));
        a.add(invalid);
        try go(o.gather, s, rows, 256, &a);
    }
};

test "launch geometry of the development launchers" {
    try std.testing.expectEqual(@as(u32, 1), blocks(1, 256));
    try std.testing.expectEqual(@as(u32, 2), blocks(257, 256));
    try std.testing.expectEqual(@as(u32, 65535), blocks(1 << 40, 256));
}

test "loop launches use the separate module without bypassing the stock kit hook" {
    if (gpu.backend != .hip) return error.SkipZigTest;
    const fake = struct {
        fn reject(_: gpu.Function, _: gpu.Config, _: *const gpu.Args) gpu.Error!void {
            return error.Unsupported;
        }

        fn get(comptime T: type, p: ?*anyopaque) T {
            return @as(*const T, @ptrCast(@alignCast(p.?))).*;
        }

        fn submit(f: gpu.abi.Function, gx: c_uint, gy: c_uint, gz: c_uint, bx: c_uint, by: c_uint, bz: c_uint, lds: c_uint, s: gpu.abi.Stream, args: gpu.abi.Params, _: gpu.abi.Params) callconv(.c) gpu.abi.Result {
            const a = args.?;
            std.debug.assert(gy == 1 and gz == 1 and by == 1 and bz == 1 and lds == 0 and @intFromPtr(s) == 0x100);
            if (@intFromPtr(f) == 0x10) {
                std.debug.assert(gx == 2 and bx == 256 and get(u64, a[0]) == 16 and get(u64, a[1]) == 32 and get(u64, a[2]) == 2048);
            } else {
                std.debug.assert(@intFromPtr(f) == 0x20 and gx == 5 and bx == 128);
                std.debug.assert(get(u64, a[0]) == 16 and get(u64, a[1]) == 32 and get(u64, a[2]) == 48 and get(c_int, a[3]) == 129);
                std.debug.assert(get(u64, a[4]) == 64 and get(u64, a[5]) == 80 and get(c_int, a[6]) == 257 and get(c_int, a[7]) == 64 and get(c_int, a[8]) == 2);
            }
            return gpu.abi.success;
        }
    };
    var d: gpu.Driver = undefined;
    d.api.hipModuleLaunchKernel = fake.submit;
    const s: gpu.Stream = .{ .d = &d, .handle = @ptrFromInt(0x100) };
    const add: gpu.Function = .{ .d = &d, .handle = @ptrFromInt(0x10) };
    const dual: gpu.Function = .{ .d = &d, .handle = @ptrFromInt(0x20) };
    var o: Ops = undefined;
    o.loop_module = null;
    try std.testing.expectError(error.ModuleNeedsAbsolutePath, loop_kernels.readImage(std.testing.allocator, std.testing.io, "loop.hsaco"));
    try std.testing.expectError(error.UnsupportedArch, o.loadLoop(std.testing.allocator, &d, "gfx1201", &.{}));
    try std.testing.expectError(error.NoKernelImage, o.loadLoop(std.testing.allocator, &d, "gfx1151", &.{}));
    try std.testing.expectError(error.LoopModuleNotLoaded, o.addF32(s, 16, 32, 2048));
    o.loop_module = .{ .module = undefined, .functions = undefined };
    o.loop_module.?.functions.set(.add_f32, add);
    o.loop_module.?.functions.set(.lora_r16_dual_bf16, dual);
    const hook = gpu.launch.before;
    defer gpu.launch.before = hook;
    gpu.launch.before = fake.reject;
    var args: gpu.Args = .{};
    try std.testing.expectError(error.Unsupported, Ops.go(add, s, 2, 256, &args));
    const count = gpu.launch.count;
    try o.addF32(s, 16, 32, 2048);
    try o.loraR16DualBf16(s, 16, 32, 48, 129, 64, 80, 257, 64);
    try std.testing.expectError(error.LoopLaunchTooManyRows, o.loraR16DualBf16(s, 16, 32, 48, 129, 64, 80, 257, 65));
    try std.testing.expectEqual(count + 2, gpu.launch.count);
    o.loop_module = null;
    o.unloadLoop();
}
