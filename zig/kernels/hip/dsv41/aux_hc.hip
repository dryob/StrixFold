/* w-tri: the mHC posted streams and mixes of a prompt chunk for gfx1151, replacing the Triton _hc_mix_pf (kernels.py
 * at 222a9c0b) on the prompt path. ADAPTER.md section 6: group "aux", one by-value struct (tf_ds_aux_hc_mix_args,
 * abi.h), registered in registry.json.
 *
 * What it computes, for each row r < rows (4 streams of D = 5120 columns; 40 mix blocks of 512 columns, block
 * b = 10 s + c holding columns 512 c .. + 512 of stream s):
 *   flags bit 0 (posted): y = bf16(sum_q g[q, r] in q order, fp32); the new streams xo[r, s] = bf16(fma(post[r, s], y,
 *   fma(comb[r, 3, s], x3, fma(comb[r, 2, s], x2, fma(comb[r, 0, s], x0, comb[r, 1, s] x1))))) (_hc_post's
 *   contraction), and the mixes below of xo; without it the mixes of x itself (xo, g, post, comb unused).
 *   part[r, b, m] = sum over the block's columns k in order of fma(xs[r, k], fn[m, 5120 s + k], .) for m < 24;
 *   part[r, b, 24] = the same of fma(xs, xs, .) (slots 25..31 untouched).
 * Work: a workgroup 32 rows x one 512-column chunk c of all four streams (each row's x, g read once), in steps of 8
 * rows x the whole chunk, so a row's 1 KB of a stream is read in one piece (128-column steps of 32 rows read 256-byte
 * pieces and ran at ~60% of a streaming kernel's bandwidth): every thread computes part of the step's streams into LDS
 * (and xo); then thread (s, row, group g) accumulates stream s's mixes 3 g .. 3 g + 2 (and the sum of squares) of the
 * step's row over the chunk's columns in order, in eight 64-column halves whose weights are staged in LDS as
 * wl[s][col][m] (loaded into registers two halves ahead). The next step's inputs load one item at each even half, after
 * the weights of two halves on, so a half's weights never wait on them (loads complete in order). Workgroups run
 * chunk-major (the ten chunks of a row group side by side, for DRAM locality); x, g and xo are streamed
 * non-temporally. A row's results depend on its own inputs only (row invariance), and each sum adds its terms in the
 * same column order as the 128-column version (the same bits).
 * Measured (p-pre2, gfx1151 warmed to ~2.1 GHz, world 2): 1,024 rows 0.66 ms (0.91 for the 128-column version; a
 * streaming kernel moving the same 126 MB takes 0.55 ms), 640 rows 0.43 (0.63), 128 rows 0.10 (0.21). */
#include <hip/hip_runtime.h>
#include <stdint.h>
#include "abi.h"

typedef uint32_t tf_u32x4 __attribute__((ext_vector_type(4)));
typedef uint32_t tf_u32x2 __attribute__((ext_vector_type(2)));
typedef float tf_f32x4 __attribute__((ext_vector_type(4)));
#define TF_GLOBAL __attribute__((address_space(1)))

namespace {
constexpr int D = 5120, HC = 4, WIDE = HC * D, NC = 10, KB = 512, NB = HC * NC, RB = 32;
constexpr int RS = 8, NSTEP = RB / RS, PITCH = KB + 8; // HC_ROWSTEP: a step is 8 rows x the whole 512-column chunk
constexpr int NQ = KB / 4;                             // column quads of a row
constexpr int NI = RS * NQ / 256;                      // a thread's (row, quad) items of a step
constexpr int WP = 25;                                 // a column's 24 weights in wl, padded (bank spread of the stores)

template <class T> __device__ inline TF_GLOBAL T* gp(uint64_t a) { return (TF_GLOBAL T*)a; }

__device__ inline void lds_sync() { asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory"); }

// fp32 -> bf16 bits, round to nearest even; NaN stays NaN
__device__ inline uint32_t bf16_rne(float f) {
    const uint32_t u = __float_as_uint(f);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return (u >> 16) | 0x40u;
    return (u + 0x7FFFu + ((u >> 16) & 1u)) >> 16;
}

__device__ inline float lo_f(uint32_t w) { return __uint_as_float(w << 16); }
__device__ inline float hi_f(uint32_t w) { return __uint_as_float(w & 0xFFFF0000u); }

// One (row, column quad) item of a step: the 4 streams' x and the ranks' partial sums of y
struct Item {
    tf_u32x2 x[HC];
    tf_f32x4 g0, g1;
};
}  // namespace

extern "C" __global__ __launch_bounds__(256) void tf_ds_aux_hc_mix_pf_d5120(tf_ds_aux_hc_mix_args a) {
    __shared__ __attribute__((aligned(16))) uint16_t xs[HC][RS][PITCH];   // a step's streams, bf16 (33 KB)
    __shared__ float pc[RB][20];                                         // comb [j][s] then post [s] of each row
    __shared__ float wl[HC][64][WP];                                     // a 64-column half's weights [s][col][m] (25 KB)

    const int tid = threadIdx.x;
    const int r0 = (blockIdx.x / NC) * RB, c = blockIdx.x % NC, rows = a.rows;
    const bool posted = a.flags & 1;
    const int nsteps = min(NSTEP, (rows - r0 + RS - 1) / RS);   // (uniform: the steps with rows)

    if (posted) {
        for (int i = tid; i < RB * 20; i += 256) {
            const int rl = i / 20, e = i % 20, row = r0 + rl;
            float v = 0.f;
            if (row < rows) v = e < 16 ? gp<const float>(a.comb)[(int64_t)row * 16 + e] : gp<const float>(a.post)[(int64_t)row * 4 + e - 16];
            pc[rl][e] = v;
        }
    }
    // a step's input item k: k * 256 + tid is row r0 + step RS + item / NQ, quad item % NQ (a wave: 128 columns of one
    // row); a row past the end reads the last row (never stored), so every wave issues the same loads (exact waits)
    auto load1 = [&](int step, int k, Item& it) {
        const int item = k * 256 + tid, rl = item / NQ, q = item % NQ, row = min(r0 + step * RS + rl, rows - 1);
        const int col = c * KB + 4 * q;
        const TF_GLOBAL uint16_t* xr = gp<const uint16_t>(a.x) + (int64_t)row * WIDE + col;
#pragma unroll
        for (int j = 0; j < HC; ++j) it.x[j] = __builtin_nontemporal_load(reinterpret_cast<const TF_GLOBAL tf_u32x2*>(xr + j * D));
        if (posted) {
            const TF_GLOBAL float* gr = gp<const float>(a.g) + (int64_t)row * D + col;
            it.g0 = __builtin_nontemporal_load(reinterpret_cast<const TF_GLOBAL tf_f32x4*>(gr));
            if (a.world > 1) it.g1 = __builtin_nontemporal_load(reinterpret_cast<const TF_GLOBAL tf_f32x4*>(gr + a.rs));
        }
    };
    auto load = [&](int step, Item (&it)[NI]) {
#pragma unroll
        for (int k = 0; k < NI; ++k) load1(step, k, it[k]);
    };
    // the step's streams into LDS (posted: computed, and stored to xo)
    auto compute = [&](int step, const Item (&it)[NI]) {
#pragma unroll
        for (int k = 0; k < NI; ++k) {
            const int item = k * 256 + tid, rl = item / NQ, q = item % NQ, rw = step * RS + rl, row = r0 + rw;
            if (row >= rows) continue;
            if (!posted) {
#pragma unroll
                for (int s = 0; s < HC; ++s) *reinterpret_cast<tf_u32x2*>(&xs[s][rl][4 * q]) = it[k].x[s];
                continue;
            }
            const int col = c * KB + 4 * q;
            float y[4] = {it[k].g0.x, it[k].g0.y, it[k].g0.z, it[k].g0.w};
            if (a.world > 1) {
                y[0] = y[0] + it[k].g1.x;
                y[1] = y[1] + it[k].g1.y;
                y[2] = y[2] + it[k].g1.z;
                y[3] = y[3] + it[k].g1.w;
            }
            float xv[HC][4];
#pragma unroll
            for (int j = 0; j < HC; ++j) {
                xv[j][0] = lo_f(it[k].x[j].x);
                xv[j][1] = hi_f(it[k].x[j].x);
                xv[j][2] = lo_f(it[k].x[j].y);
                xv[j][3] = hi_f(it[k].x[j].y);
            }
            TF_GLOBAL uint16_t* xo = gp<uint16_t>(a.xo) + (int64_t)row * WIDE + col;
#pragma unroll
            for (int s = 0; s < HC; ++s) {
                const float c0 = pc[rw][0 * 4 + s], c1 = pc[rw][1 * 4 + s], c2 = pc[rw][2 * 4 + s], c3 = pc[rw][3 * 4 + s];
                const float ps = pc[rw][16 + s];
                uint32_t ob[4];
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const float yb = __uint_as_float(bf16_rne(y[e]) << 16);
                    const float v = fmaf(ps, yb, fmaf(c3, xv[3][e], fmaf(c2, xv[2][e], fmaf(c0, xv[0][e], c1 * xv[1][e]))));
                    ob[e] = bf16_rne(v);
                }
                const tf_u32x2 packed = {ob[0] | (ob[1] << 16), ob[2] | (ob[3] << 16)};
                __builtin_nontemporal_store(packed, reinterpret_cast<TF_GLOBAL tf_u32x2*>(xo + s * D));
                *reinterpret_cast<tf_u32x2*>(&xs[s][rl][4 * q]) = packed;
            }
        }
    };

    // the mixes: thread (s, row rl, group mg) accumulates stream s's mixes 3 mg .. 3 mg + 2 (and its sum of squares) of
    // the step's row rl over the chunk's columns in order; a wave holds one stream's 4 rows x 8 groups
    const int s = tid >> 6, rl = (tid >> 3) & 7, mg = tid & 7;
    float acc[3], ss = 0.f;

    // the weights of one 64-column half (columns 64 hs .. + 64 of every stream), wl[s][col][m]: loaded into registers a
    // half ahead (6 x 16 bytes a thread), stored transposed when the previous half's mixes are done
    tf_f32x4 wr2[2][6];
    auto wload = [&](int hs, tf_f32x4 (&wr)[6]) {
#pragma unroll
        for (int k = 0; k < 6; ++k) {
            const int i = tid + 256 * k, m = i >> 6, s4 = (i >> 4) & 3, j4 = i & 15;
            wr[k] = *reinterpret_cast<const TF_GLOBAL tf_f32x4*>(gp<const float>(a.fn) + (int64_t)m * WIDE + s4 * D + c * KB +
                                                                hs * 64 + 4 * j4);
        }
    };
    auto wstore = [&](const tf_f32x4 (&wr)[6]) {
#pragma unroll
        for (int k = 0; k < 6; ++k) {
            const int i = tid + 256 * k, m = i >> 6, s4 = (i >> 4) & 3, j4 = i & 15;
            wl[s4][4 * j4 + 0][m] = wr[k].x;
            wl[s4][4 * j4 + 1][m] = wr[k].y;
            wl[s4][4 * j4 + 2][m] = wr[k].z;
            wl[s4][4 * j4 + 3][m] = wr[k].w;
        }
    };
    // the mixes over the chunk's columns 64 h .. + 64 (columns in order)
    auto mix_half = [&](int h) {
        const uint16_t* xr = &xs[s][rl][h * 64];
#pragma unroll 2
        for (int d8 = 0; d8 < 8; ++d8) {
            const tf_u32x4 v = *reinterpret_cast<const tf_u32x4*>(xr + d8 * 8);
            const float xv[8] = {lo_f(v.x), hi_f(v.x), lo_f(v.y), hi_f(v.y), lo_f(v.z), hi_f(v.z), lo_f(v.w), hi_f(v.w)};
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float* w = &wl[s][d8 * 8 + j][3 * mg];
                acc[0] = fmaf(xv[j], w[0], acc[0]);
                acc[1] = fmaf(xv[j], w[1], acc[1]);
                acc[2] = fmaf(xv[j], w[2], acc[2]);
                ss = fmaf(xv[j], xv[j], ss);
            }
        }
    };

    // HC_PIPE: the next step's inputs one item at the even halves, the weights two halves ahead (two register sets),
    // so a half's weights never wait on the streaming loads issued after them
    Item cur[NI];
    load(0, cur);
    wload(0, wr2[0]);
    wload(1, wr2[1]);
    lds_sync();
    for (int step = 0; step < nsteps; ++step) {
        compute(step, cur);
        const bool more = step + 1 < nsteps;
        acc[0] = acc[1] = acc[2] = 0.f;
        ss = 0.f;
#pragma unroll
        for (int h = 0; h < KB / 64; ++h) {
            wstore(wr2[h & 1]);
            wload((h + 2) & 7, wr2[h & 1]);   // (past the last step: two halves' weights read for nothing)
            if ((h & 1) == 0 && more) load1(step + 1, h >> 1, cur[h >> 1]);
            lds_sync();
            mix_half(h);
            lds_sync();
        }
        const int row = r0 + step * RS + rl;
        if (row < rows) {
            TF_GLOBAL float* pr = gp<float>(a.part) + ((int64_t)row * NB + s * NC + c) * 32;
            pr[3 * mg + 0] = acc[0];
            pr[3 * mg + 1] = acc[1];
            pr[3 * mg + 2] = acc[2];
            if (mg == 0) pr[24] = ss;
        }
    }
}

// Exact match to Triton's float->bf16 RNE conversion (NaN -> 0x7fff).
__device__ inline uint32_t triton_bf16_rne(float f) {
    if (f != f) return 0x7fffu;
    const uint32_t u = __float_as_uint(f);
    return (u + 0x7fffu + ((u >> 16) & 1u)) >> 16;
}

extern "C" __global__ __launch_bounds__(256) void tf_ds_aux_hc_hot_d5120(tf_ds_aux_hc_hot_args a) {
    __shared__ __attribute__((aligned(16))) uint16_t xs[HC][RS][PITCH];   // a step's streams, bf16 (33 KB)
    __shared__ float pc[RB][24];                                         // comb [16], post [4], pre_in [4] per row
    __shared__ float wl[HC][64][WP];                                     // a 64-column half's weights [s][col][m] (25 KB)

    const int tid = threadIdx.x;
    const int r0 = (blockIdx.x / NC) * RB, c = blockIdx.x % NC, rows = a.rows;
    const bool posted = (a.flags & 1) != 0;
    const bool write_cc = (a.flags & 2) != 0;
    const int nsteps = min(NSTEP, (rows - r0 + RS - 1) / RS);   // (uniform: the steps with rows)

    if (posted || write_cc) {
        for (int i = tid; i < RB * 24; i += 256) {
            const int rl = i / 24, e = i % 24, row = r0 + rl;
            float v = 0.f;
            if (row < rows) {
                if (e < 16) {
                    if (posted) v = gp<const float>(a.comb)[(int64_t)row * 16 + e];
                } else if (e < 20) {
                    if (posted) v = gp<const float>(a.post)[(int64_t)row * 4 + e - 16];
                } else if (write_cc) {
                    v = gp<const float>(a.pre_in)[(int64_t)row * 4 + e - 20];
                }
            }
            pc[rl][e] = v;
        }
    }
    // a step's input item k: k * 256 + tid is row r0 + step RS + item / NQ, quad item % NQ (a wave: 128 columns of one
    // row); a row past the end reads the last row (never stored), so every wave issues the same loads (exact waits)
    auto load1 = [&](int step, int k, Item& it) {
        const int item = k * 256 + tid, rl = item / NQ, q = item % NQ, row = min(r0 + step * RS + rl, rows - 1);
        const int col = c * KB + 4 * q;
        const TF_GLOBAL uint16_t* xr = gp<const uint16_t>(a.x) + (int64_t)row * WIDE + col;
#pragma unroll
        for (int j = 0; j < HC; ++j) it.x[j] = __builtin_nontemporal_load(reinterpret_cast<const TF_GLOBAL tf_u32x2*>(xr + j * D));
        if (posted) {
            const TF_GLOBAL float* gr = gp<const float>(a.g) + (int64_t)row * D + col;
            it.g0 = __builtin_nontemporal_load(reinterpret_cast<const TF_GLOBAL tf_f32x4*>(gr));
            if (a.world > 1) it.g1 = __builtin_nontemporal_load(reinterpret_cast<const TF_GLOBAL tf_f32x4*>(gr + a.rs));
        }
    };
    auto load = [&](int step, Item (&it)[NI]) {
#pragma unroll
        for (int k = 0; k < NI; ++k) load1(step, k, it[k]);
    };
    // the step's streams into LDS (posted: computed, and stored to xo)
    auto compute = [&](int step, const Item (&it)[NI]) {
#pragma unroll
        for (int k = 0; k < NI; ++k) {
            const int item = k * 256 + tid, rl = item / NQ, q = item % NQ, rw = step * RS + rl, row = r0 + rw;
            if (row >= rows) continue;
            const int col = c * KB + 4 * q;
            if (!posted) {
#pragma unroll
                for (int s = 0; s < HC; ++s) *reinterpret_cast<tf_u32x2*>(&xs[s][rl][4 * q]) = it[k].x[s];
                if (write_cc) {
                    const float p0 = pc[rw][20], p1 = pc[rw][21], p2 = pc[rw][22], p3 = pc[rw][23];
                    const tf_u32x2 w0 = it[k].x[0], w1 = it[k].x[1], w2 = it[k].x[2], w3 = it[k].x[3];
                    const float f0 = fmaf(p3, lo_f(w3.x), fmaf(p2, lo_f(w2.x), fmaf(p0, lo_f(w0.x), p1 * lo_f(w1.x))));
                    const float f1 = fmaf(p3, hi_f(w3.x), fmaf(p2, hi_f(w2.x), fmaf(p0, hi_f(w0.x), p1 * hi_f(w1.x))));
                    const float f2 = fmaf(p3, lo_f(w3.y), fmaf(p2, lo_f(w2.y), fmaf(p0, lo_f(w0.y), p1 * lo_f(w1.y))));
                    const float f3 = fmaf(p3, hi_f(w3.y), fmaf(p2, hi_f(w2.y), fmaf(p0, hi_f(w0.y), p1 * hi_f(w1.y))));
                    const tf_u32x2 ccp = {triton_bf16_rne(f0) | (triton_bf16_rne(f1) << 16),
                                          triton_bf16_rne(f2) | (triton_bf16_rne(f3) << 16)};
                    *reinterpret_cast<TF_GLOBAL tf_u32x2*>(gp<uint16_t>(a.out) + (int64_t)row * D + col) = ccp;
                }
                continue;
            }
            float y[4] = {it[k].g0.x, it[k].g0.y, it[k].g0.z, it[k].g0.w};
            if (a.world > 1) {
                y[0] = y[0] + it[k].g1.x;
                y[1] = y[1] + it[k].g1.y;
                y[2] = y[2] + it[k].g1.z;
                y[3] = y[3] + it[k].g1.w;
            }
            float xv[HC][4];
#pragma unroll
            for (int j = 0; j < HC; ++j) {
                xv[j][0] = lo_f(it[k].x[j].x);
                xv[j][1] = hi_f(it[k].x[j].x);
                xv[j][2] = lo_f(it[k].x[j].y);
                xv[j][3] = hi_f(it[k].x[j].y);
            }
            TF_GLOBAL uint16_t* xo = gp<uint16_t>(a.xo) + (int64_t)row * WIDE + col;
            float cc_f[4] = {0.f, 0.f, 0.f, 0.f};
            // Stream order 1, 0, 2, 3 matches exact Triton collapse FMA tree: fma(p3, x3, fma(p2, x2, fma(p0, x0, p1*x1))).
#pragma unroll
            for (int si = 0; si < HC; ++si) {
                const int s = si == 0 ? 1 : (si == 1 ? 0 : si);
                const float c0 = pc[rw][0 * 4 + s], c1 = pc[rw][1 * 4 + s], c2 = pc[rw][2 * 4 + s], c3 = pc[rw][3 * 4 + s];
                const float ps = pc[rw][16 + s];
                const float pcc = write_cc ? pc[rw][20 + s] : 0.f;
                uint32_t ob[4];
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const float yb = __uint_as_float(bf16_rne(y[e]) << 16);
                    const float v = fmaf(ps, yb, fmaf(c3, xv[3][e], fmaf(c2, xv[2][e], fmaf(c0, xv[0][e], c1 * xv[1][e]))));
                    ob[e] = bf16_rne(v);
                    if (write_cc) {
                        const float xb = __uint_as_float(ob[e] << 16);
                        cc_f[e] = (si == 0) ? (pcc * xb) : fmaf(pcc, xb, cc_f[e]);
                    }
                }
                const tf_u32x2 packed = {ob[0] | (ob[1] << 16), ob[2] | (ob[3] << 16)};
                __builtin_nontemporal_store(packed, reinterpret_cast<TF_GLOBAL tf_u32x2*>(xo + s * D));
                *reinterpret_cast<tf_u32x2*>(&xs[s][rl][4 * q]) = packed;
            }
            if (write_cc) {
                const tf_u32x2 ccp = {triton_bf16_rne(cc_f[0]) | (triton_bf16_rne(cc_f[1]) << 16),
                                      triton_bf16_rne(cc_f[2]) | (triton_bf16_rne(cc_f[3]) << 16)};
                *reinterpret_cast<TF_GLOBAL tf_u32x2*>(gp<uint16_t>(a.out) + (int64_t)row * D + col) = ccp;
            }
        }
    };

    // the mixes: thread (s, row rl, group mg) accumulates stream s's mixes 3 mg .. 3 mg + 2 (and its sum of squares) of
    // the step's row rl over the chunk's columns in order; a wave holds one stream's 4 rows x 8 groups
    const int s = tid >> 6, rl = (tid >> 3) & 7, mg = tid & 7;
    float acc[3], ss = 0.f;

    // the weights of one 64-column half (columns 64 hs .. + 64 of every stream), wl[s][col][m]: loaded into registers a
    // half ahead (6 x 16 bytes a thread), stored transposed when the previous half's mixes are done
    tf_f32x4 wr2[2][6];
    auto wload = [&](int hs, tf_f32x4 (&wr)[6]) {
#pragma unroll
        for (int k = 0; k < 6; ++k) {
            const int i = tid + 256 * k, m = i >> 6, s4 = (i >> 4) & 3, j4 = i & 15;
            wr[k] = *reinterpret_cast<const TF_GLOBAL tf_f32x4*>(gp<const float>(a.fn) + (int64_t)m * WIDE + s4 * D + c * KB +
                                                                hs * 64 + 4 * j4);
        }
    };
    auto wstore = [&](const tf_f32x4 (&wr)[6]) {
#pragma unroll
        for (int k = 0; k < 6; ++k) {
            const int i = tid + 256 * k, m = i >> 6, s4 = (i >> 4) & 3, j4 = i & 15;
            wl[s4][4 * j4 + 0][m] = wr[k].x;
            wl[s4][4 * j4 + 1][m] = wr[k].y;
            wl[s4][4 * j4 + 2][m] = wr[k].z;
            wl[s4][4 * j4 + 3][m] = wr[k].w;
        }
    };
    // the mixes over the chunk's columns 64 h .. + 64 (columns in order)
    auto mix_half = [&](int h) {
        const uint16_t* xr = &xs[s][rl][h * 64];
#pragma unroll 2
        for (int d8 = 0; d8 < 8; ++d8) {
            const tf_u32x4 v = *reinterpret_cast<const tf_u32x4*>(xr + d8 * 8);
            const float xv[8] = {lo_f(v.x), hi_f(v.x), lo_f(v.y), hi_f(v.y), lo_f(v.z), hi_f(v.z), lo_f(v.w), hi_f(v.w)};
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float* w = &wl[s][d8 * 8 + j][3 * mg];
                acc[0] = fmaf(xv[j], w[0], acc[0]);
                acc[1] = fmaf(xv[j], w[1], acc[1]);
                acc[2] = fmaf(xv[j], w[2], acc[2]);
                ss = fmaf(xv[j], xv[j], ss);
            }
        }
    };

    // HC_PIPE: the next step's inputs one item at the even halves, the weights two halves ahead (two register sets),
    // so a half's weights never wait on the streaming loads issued after them
    Item cur[NI];
    load(0, cur);
    wload(0, wr2[0]);
    wload(1, wr2[1]);
    lds_sync();
    for (int step = 0; step < nsteps; ++step) {
        compute(step, cur);
        const bool more = step + 1 < nsteps;
        acc[0] = acc[1] = acc[2] = 0.f;
        ss = 0.f;
#pragma unroll
        for (int h = 0; h < KB / 64; ++h) {
            wstore(wr2[h & 1]);
            wload((h + 2) & 7, wr2[h & 1]);   // (past the last step: two halves' weights read for nothing)
            if ((h & 1) == 0 && more) load1(step + 1, h >> 1, cur[h >> 1]);
            lds_sync();
            mix_half(h);
            lds_sync();
        }
        const int row = r0 + step * RS + rl;
        if (row < rows) {
            TF_GLOBAL float* pr = gp<float>(a.part) + ((int64_t)row * NB + s * NC + c) * 32;
            pr[3 * mg + 0] = acc[0];
            pr[3 * mg + 1] = acc[1];
            pr[3 * mg + 2] = acc[2];
            if (mg == 0) pr[24] = ss;
        }
    }
}

namespace {

// Exact match to Triton gfx1151 tl.exp(x): v_exp_f32_e32(fma(x, 0x3fb8aa3b, shift)) * 2^ex.
__device__ inline float triton_exp(float x) {
    const float k = __uint_as_float(0x3fb8aa3bu);
    const bool sub = (k * x) < -126.0f;
    const float shift = sub ? 64.0f : 0.0f;
    const int ex = sub ? -64 : 0;
    float e;
    asm("v_exp_f32_e32 %0, %1" : "=v"(e) : "v"(fmaf(x, k, shift)));
    return __builtin_amdgcn_ldexpf(e, ex);
}

__device__ inline float hw_sqrt(float x) {
    float r;
    asm("v_sqrt_f32_e32 %0, %1" : "=v"(r) : "v"(x));
    return r;
}

template <int M>
__device__ inline float dpp_xor16(float v) {
    return __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x160 | M, 0xF, 0xF, true));
}

template <int S>
__device__ inline float dpp_shr16_add(float v) {
    const float prev = __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x110 | S, 0xF, 0xF, true));
    return prev + v;
}

// Exact match to Triton's 32-lane warp reduction (row_shr:8,4,2,1 + permlanex16); exact on lane 31 without broadcast.
__device__ inline float triton_warp_sum_lane31(float v) {
    v = dpp_shr16_add<8>(v);
    v = dpp_shr16_add<4>(v);
    v = dpp_shr16_add<2>(v);
    v = dpp_shr16_add<1>(v);
    const float other = __shfl_xor(v, 16, 32);
    return v + other;
}

// Exact match to Triton's 32-lane warp reduction with lane 31 broadcast.
__device__ inline float triton_warp_sum(float v) {
    return __shfl(triton_warp_sum_lane31(v), 31, 32);
}

}  // namespace

// Native 0-ULP HIP replacement for Triton _hc_finish (D=5120, NB=40): caches collapsed bf16 cc in 10 VGPRs.
// When flags bit 0 is set, reads MALL-hot pre-collapsed cc directly from OUT (eliminating the 83.9 MB X DRAM read).
extern "C" __global__ __launch_bounds__(256) void tf_ds_aux_hc_finish_d5120(tf_ds_aux_hc_finish_args a) {
    __shared__ float sh_sum[8];

    const int r = (int)blockIdx.x;
    if (r >= a.rows) return;
    const int tid = (int)threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;

    uint32_t cc_pack[5][2];
    float acc0 = 0.f, acc1 = 0.f, acc2 = 0.f, acc3 = 0.f;
    TF_GLOBAL uint16_t* outp = gp<uint16_t>(a.out) + (int64_t)r * D;

    if ((a.flags & 1) != 0) {
        // Fast path: read MALL-hot pre-collapsed bf16 cc directly from OUT (21 MB MALL vs 83.9 MB DRAM).
#pragma unroll
        for (int c = 0; c < 5; ++c) {
            const int d0 = c * 1024 + tid * 4;
            const tf_u32x2 w = *reinterpret_cast<const TF_GLOBAL tf_u32x2*>(outp + d0);
            cc_pack[c][0] = w.x;
            cc_pack[c][1] = w.y;
            const float c0 = lo_f(w.x), c1 = hi_f(w.x), c2 = lo_f(w.y), c3 = hi_f(w.y);
            acc0 = fmaf(c0, c0, acc0);
            acc1 = fmaf(c1, c1, acc1);
            acc2 = fmaf(c2, c2, acc2);
            acc3 = fmaf(c3, c3, acc3);
        }
    } else {
        // Load pre_in[r, 0..3] before anything writes pre_out (even if aliased).
        const TF_GLOBAL float* pre_in_p = gp<const float>(a.pre_in) + (int64_t)r * 4;
        const float p0 = pre_in_p[0];
        const float p1 = pre_in_p[1];
        const float p2 = pre_in_p[2];
        const float p3 = pre_in_p[3];

        // Pass 1: read all 4 streams of X ONCE, compute exact Triton collapse FMA order, cache bf16 cc in 10 VGPRs.
        const TF_GLOBAL uint16_t* xr = gp<const uint16_t>(a.x) + (int64_t)r * WIDE;
#pragma unroll
        for (int c = 0; c < 5; ++c) {
            const int d0 = c * 1024 + tid * 4;
            const tf_u32x2 w0 = __builtin_nontemporal_load(reinterpret_cast<const TF_GLOBAL tf_u32x2*>(xr + 0 * D + d0));
            const tf_u32x2 w1 = __builtin_nontemporal_load(reinterpret_cast<const TF_GLOBAL tf_u32x2*>(xr + 1 * D + d0));
            const tf_u32x2 w2 = __builtin_nontemporal_load(reinterpret_cast<const TF_GLOBAL tf_u32x2*>(xr + 2 * D + d0));
            const tf_u32x2 w3 = __builtin_nontemporal_load(reinterpret_cast<const TF_GLOBAL tf_u32x2*>(xr + 3 * D + d0));

            const float f0 = fmaf(p3, lo_f(w3.x), fmaf(p2, lo_f(w2.x), fmaf(p0, lo_f(w0.x), p1 * lo_f(w1.x))));
            const float f1 = fmaf(p3, hi_f(w3.x), fmaf(p2, hi_f(w2.x), fmaf(p0, hi_f(w0.x), p1 * hi_f(w1.x))));
            const float f2 = fmaf(p3, lo_f(w3.y), fmaf(p2, lo_f(w2.y), fmaf(p0, lo_f(w0.y), p1 * lo_f(w1.y))));
            const float f3 = fmaf(p3, hi_f(w3.y), fmaf(p2, hi_f(w2.y), fmaf(p0, hi_f(w0.y), p1 * hi_f(w1.y))));

            const uint32_t b0 = triton_bf16_rne(f0);
            const uint32_t b1 = triton_bf16_rne(f1);
            const uint32_t b2 = triton_bf16_rne(f2);
            const uint32_t b3 = triton_bf16_rne(f3);
            cc_pack[c][0] = b0 | (b1 << 16);
            cc_pack[c][1] = b2 | (b3 << 16);

            const float c0 = __uint_as_float(b0 << 16);
            const float c1 = __uint_as_float(b1 << 16);
            const float c2 = __uint_as_float(b2 << 16);
            const float c3 = __uint_as_float(b3 << 16);
            acc0 = fmaf(c0, c0, acc0);
            acc1 = fmaf(c1, c1, acc1);
            acc2 = fmaf(c2, c2, acc2);
            acc3 = fmaf(c3, c3, acc3);
        }
    }

    // Exact Triton reduction tree: (acc0+acc1)+(acc2+acc3) -> warp shr:8,4,2,1+permlanex16 -> 8-warp xmask:4,2,1.
    const float wsum = triton_warp_sum_lane31((acc0 + acc1) + (acc2 + acc3));
    if (lane == 31) sh_sum[wave] = wsum;
    lds_sync();

    float bsum = sh_sum[tid & 7];
    bsum = bsum + dpp_xor16<4>(bsum);
    bsum = bsum + dpp_xor16<2>(bsum);
    bsum = bsum + dpp_xor16<1>(bsum);
    const float rinv = 1.0f / hw_sqrt(bsum / (float)D + a.eps);

    // Pass 2: ZERO X DRAM reads; scale register-cached cc by rinv and cached NW, store OUT.
    const TF_GLOBAL uint16_t* nwp = gp<const uint16_t>(a.nw);
#pragma unroll
    for (int c = 0; c < 5; ++c) {
        const int d0 = c * 1024 + tid * 4;
        const tf_u32x2 nw = *reinterpret_cast<const TF_GLOBAL tf_u32x2*>(nwp + d0);
        const uint32_t pk0 = cc_pack[c][0], pk1 = cc_pack[c][1];
        const uint32_t o0 = triton_bf16_rne(lo_f(nw.x) * (lo_f(pk0) * rinv));
        const uint32_t o1 = triton_bf16_rne(hi_f(nw.x) * (hi_f(pk0) * rinv));
        const uint32_t o2 = triton_bf16_rne(lo_f(nw.y) * (lo_f(pk1) * rinv));
        const uint32_t o3 = triton_bf16_rne(hi_f(nw.y) * (hi_f(pk1) * rinv));
        *reinterpret_cast<TF_GLOBAL tf_u32x2*>(outp + d0) = tf_u32x2{o0 | (o1 << 16), o2 | (o3 << 16)};
    }

    // Wave 0 computes exact sequential PART reduction (4-way load unrolled) + 20-iter Sinkhorn.
    if (wave == 0) {
        const TF_GLOBAL float* pr = gp<const float>(a.part) + (int64_t)r * NB * 32;
        const float s0 = gp<const float>(a.scale)[0];
        const float s1 = gp<const float>(a.scale)[1];
        const float s2 = gp<const float>(a.scale)[2];
        const float base_v = lane < 24 ? gp<const float>(a.base)[lane] : 0.f;
        float mix = 0.f, ss = 0.f;
        for (int b = 0; b < NB; b += 4) {
            const float m0 = pr[(b + 0) * 32 + lane], ss0 = pr[(b + 0) * 32 + 24];
            const float m1 = pr[(b + 1) * 32 + lane], ss1 = pr[(b + 1) * 32 + 24];
            const float m2 = pr[(b + 2) * 32 + lane], ss2 = pr[(b + 2) * 32 + 24];
            const float m3 = pr[(b + 3) * 32 + lane], ss3 = pr[(b + 3) * 32 + 24];
            mix = (((mix + m0) + m1) + m2) + m3;
            ss = (((ss + ss0) + ss1) + ss2) + ss3;
        }
        const float inv_rms = 1.0f / hw_sqrt(ss / (float)WIDE + a.eps);
        mix = mix * inv_rms;

        const float pre_l = fmaf(s0, mix, base_v);
        const float post_l = __shfl(fmaf(s1, mix, base_v), lane + 4, 32);
        const float pre_v = 1.0f / (1.0f + triton_exp(-pre_l)) + a.hc_eps;
        const float post_v = 2.0f * (1.0f / (1.0f + triton_exp(-post_l)));
        if (lane < 4) {
            gp<float>(a.pre_out)[(int64_t)r * 4 + lane] = pre_v;
            gp<float>(a.post)[(int64_t)r * 4 + lane] = post_v;
        }

        const float cl = __shfl(fmaf(s2, mix, base_v), (lane & 15) + 8, 32);
        float cmax = fmaxf(cl, dpp_xor16<2>(cl));
        cmax = fmaxf(cmax, dpp_xor16<1>(cmax));
        const float ce = triton_exp(cl - cmax);
        float rsum = ce + dpp_xor16<2>(ce);
        rsum = rsum + dpp_xor16<1>(rsum);
        float comb = ce / rsum + a.hc_eps;
        float csum = comb + dpp_xor16<8>(comb);
        csum = csum + dpp_xor16<4>(csum);
        comb = comb / (csum + a.hc_eps);
        for (int it = 1; it < a.iters; ++it) {
            float rs = comb + dpp_xor16<2>(comb);
            rs = rs + dpp_xor16<1>(rs);
            comb = comb / (rs + a.hc_eps);
            float cs = comb + dpp_xor16<8>(comb);
            cs = cs + dpp_xor16<4>(cs);
            comb = comb / (cs + a.hc_eps);
        }
        if (lane < 16) gp<float>(a.comb)[(int64_t)r * 16 + lane] = comb;
    }
}

// Native 0-ULP row-tiled HIP replacement for Triton _hc_partial (D=5120, NB=40, SUB=128): 32 rows/WG x 1 block b.
// Keeps all 4 rows' 24 accumulators in registers (zero LDS RMW in inner loop) and reuses each FN tile across all 4 rows.
extern "C" __global__ __launch_bounds__(256) void tf_ds_aux_hc_partial_d5120(tf_ds_aux_hc_partial_args a) {
    __shared__ __attribute__((aligned(16))) float fn_s[24][128];
    __shared__ float out_s[8][24];

    const int bid = (int)blockIdx.x;
    const int r0 = (bid / NB) * RB;
    const int b = bid % NB;
    const int tid = (int)threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;

    float acc[4][24];
    float ss0[4] = {0.f, 0.f, 0.f, 0.f};
    float ss1[4] = {0.f, 0.f, 0.f, 0.f};
    float ss2[4] = {0.f, 0.f, 0.f, 0.f};
    float ss3[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int st = 0; st < 4; ++st)
#pragma unroll
        for (int m = 0; m < 24; ++m) acc[st][m] = 0.f;

    const TF_GLOBAL uint16_t* xbase = gp<const uint16_t>(a.x);
    const TF_GLOBAL float* fnbase = gp<const float>(a.fn);

    for (int t = 0; t < 4; ++t) {
        const int col0 = b * KB + t * 128;
#pragma unroll
        for (int k = 0; k < 3; ++k) {
            const int i = tid + k * 256;
            const int m = i >> 5;
            const int q = i & 31;
            *reinterpret_cast<tf_f32x4*>(&fn_s[m][4 * q]) =
                *reinterpret_cast<const TF_GLOBAL tf_f32x4*>(fnbase + (int64_t)m * WIDE + col0 + 4 * q);
        }
        // Preload this wave's 4 rows of X in parallel with FN LDS staging.
        float x0[4], x1[4], x2[4], x3[4];
#pragma unroll
        for (int st = 0; st < 4; ++st) {
            const int row = min(r0 + st * 8 + wave, a.rows - 1);
            const tf_u32x2 xw = __builtin_nontemporal_load(
                reinterpret_cast<const TF_GLOBAL tf_u32x2*>(xbase + (int64_t)row * WIDE + col0 + 4 * lane));
            x0[st] = lo_f(xw.x); x1[st] = hi_f(xw.x); x2[st] = lo_f(xw.y); x3[st] = hi_f(xw.y);
            ss0[st] = fmaf(x0[st], x0[st], ss0[st]);
            ss1[st] = fmaf(x1[st], x1[st], ss1[st]);
            ss2[st] = fmaf(x2[st], x2[st], ss2[st]);
            ss3[st] = fmaf(x3[st], x3[st], ss3[st]);
        }
        lds_sync();

#pragma unroll
        for (int m = 0; m < 24; ++m) {
            const tf_f32x4 w = *reinterpret_cast<const tf_f32x4*>(&fn_s[m][4 * lane]);
#pragma unroll
            for (int st = 0; st < 4; ++st) {
                const float p01 = fmaf(w.x, x0[st], w.y * x1[st]);
                const float p23 = fmaf(w.z, x2[st], w.w * x3[st]);
                acc[st][m] = acc[st][m] + triton_warp_sum_lane31(p01 + p23);
            }
        }
        lds_sync();
    }

    TF_GLOBAL float* part_base = gp<float>(a.part);
#pragma unroll
    for (int st = 0; st < 4; ++st) {
        const int row = r0 + st * 8 + wave;
        if (row >= a.rows) continue;
        // Exact 2-warp Triton _hc_partial ss reduction tree (cols 0..63 + cols 64..127).
        float sa = ss0[st] + ss1[st];
        float sb = ss2[st] + ss3[st];
        sa = dpp_shr16_add<4>(sa); sb = dpp_shr16_add<4>(sb);
        sa = dpp_shr16_add<2>(sa); sb = dpp_shr16_add<2>(sb);
        sa = dpp_shr16_add<1>(sa); sb = dpp_shr16_add<1>(sb);
        const float sp = sa + sb;
        const float sum_w0 = __shfl(sp, 7, 32) + __shfl(sp, 15, 32);
        const float sum_w1 = __shfl(sp, 23, 32) + __shfl(sp, 31, 32);
        if (lane == 31) {
#pragma unroll
            for (int m = 0; m < 24; ++m) out_s[wave][m] = acc[st][m];
        }
        __builtin_amdgcn_wave_barrier();
        TF_GLOBAL float* pr = part_base + ((int64_t)row * NB + b) * 32;
        if (lane < 24) pr[lane] = out_s[wave][lane];
        else if (lane == 24) pr[24] = sum_w0 + sum_w1;
        __builtin_amdgcn_wave_barrier();
    }
}
