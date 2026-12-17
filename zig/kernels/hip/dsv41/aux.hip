/* w-tri's auxiliary dsv41 kernels for HIP (ADAPTER.md section 6: group "aux", abi "params", fixed-width parameters,
 * registered in registry.json). Ported from TensorFold's CUDA sources at strix-port-base (Apache-2.0):
 *   zig/kernels/cuda/dsv41_ops.cu (sha256 728ef4b0784143736945d8ecb44397f6c25af5db3445ab523ee99c0b8946b0a6):
 *     topk_i64, topk_indices, iota_vis, cand_fast, block_max, pool_pick, apply_pool and their score-key helper
 *   zig/kernels/cuda/dsv41_torch.cu (sha256 f212ce75443e414fcc580be56fcc75346d456963fdc246bfd6a1188096ad39bc):
 *     rms_norm, compress2, rope, bf16_scale, hc_mean4
 * Kernel bodies are the CUDA ones; changes: names (tf_ds_<op>_kernel -> tf_ds_aux_<op>), parameter types spelled with
 * fixed widths (long long -> int64_t, int -> int32_t: the same sizes, so ops.zig / exact.zig pack them unchanged),
 * __launch_bounds__ on every kernel (the block its Zig launcher uses, or the bound of its variable block), bf16 as HIP's
 * __hip_bfloat16 (its float conversion rounds to nearest even; __float2bfloat16_rn maps to it), and rms_norm's
 * full-warp __shfl_down_sync as the wave32 __shfl_down. The CUDA build used --fmad=false --ftz=false: the kit's flags
 * are -ffp-contract=off -fdenormal-fp-math=ieee, and every arithmetic operation here is an explicit _rn intrinsic or
 * plain IEEE operation as there. Validated against float64 references by tools/dsv41-hip/tri/t_native.py. */
#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <stdint.h>
#include "abi.h"

typedef __hip_bfloat16 tf_ds_bf16;
#define __float2bfloat16_rn(x) __float2bfloat16(x)

// topk_indices' key of score x at column j as an unsigned integer in the keys' signed order: x's bits (-0 as +0, as
// score + 0.0 makes it), ordered as signed integers, above the inverted column.
__device__ __forceinline__ uint64_t tf_ds_score_key(float x, int32_t j) {
    unsigned int bits = __float_as_uint(x);
    if (bits == 0x80000000u) bits = 0u;                        // + 0.0
    const int sb = (int)bits;
    const int ordered = sb < 0 ? (sb ^ 0x7FFFFFFF) : sb;
    const uint64_t key = ((uint64_t)(int64_t)ordered << 32) | (uint64_t)(0xFFFFFFFFu - (unsigned int)j);
    return key ^ 0x8000000000000000ull;                       // signed order as unsigned
}

// torch's keys.topk(k, sorted=False).values for the indexer's int64 keys, a row a block (1024 threads): the k largest
// values as one multiset in no particular order (_topk_finish sorts their indices). A radix select over the keys in
// signed order, eight 8-bit digits from the top: each digit's 256-bin histogram of the keys still matching the prefix,
// the bin holding the k-th largest found by a wave's suffix sums. It stops at the first digit whose bin holds exactly
// the keys still wanted (the keys are unique: score bits above, inverted index below, so this is the usual case after
// 2-4 digits); then every key above the prefix and every key on it is written. Equal keys (the pruned path's pad tile
// maxima) run to the last digit, and copies of the k-th fill the rest. Rows of at most 32768 keys are held in registers
// across the digits (32 a thread); longer rows are read again each digit. keys [rows, n] (row stride ks).
// (w-tri, 2026-10-19: the CUDA port's thread-0 bin scan and fixed eight digits took 7.5 ms for 2048 rows of 1K keys.)
namespace {
constexpr int TOPK_REG = 32;                                   // keys a thread holds (n <= 32 x 1024)

// the suffix bin of hist [256] holding the want-th largest: wave 0 only; returns (bin, keys above it)
__device__ inline void topk_bin(const unsigned int* hist, int want, int& bin, int& above) {
    const int lane = threadIdx.x & 31;
    unsigned int v[8], s = 0;                                  // lane l: bins 255 - 8 l - j, j = 0..7 (descending)
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        v[j] = hist[255 - 8 * lane - j];
        s += v[j];
    }
    unsigned int incl = s;                                     // inclusive prefix over lanes (lane 0 = the top bins)
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const unsigned int t = __shfl_up(incl, o, 32);
        if (lane >= o) incl += t;
    }
    const unsigned int excl = incl - s;
    const uint64_t hit = __ballot(incl >= (unsigned int)want && excl < (unsigned int)want);
    const int src = __ffsll((unsigned long long)hit) - 1;      // the lane whose bins reach want (exists: n >= k)
    unsigned int c = excl;
    int b = 0;
    if (lane == src) {
        b = 255 - 8 * lane - 7;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            if (c + v[j] >= (unsigned int)want) {
                b = 255 - 8 * lane - j;
                break;
            }
            c += v[j];
        }
    }
    bin = __shfl(b, src, 32);
    above = (int)__shfl(c, src, 32);
}
}  // namespace

extern "C" __global__ void __launch_bounds__(1024) tf_ds_aux_topk_i64(const int64_t* keys, int64_t ks, int32_t n, int32_t k,
                                                                           int64_t* top) {
    __shared__ unsigned int hist[256];
    __shared__ uint64_t prefix_s, mask_s;
    __shared__ int want_s, done_s, count_s;
    const int64_t* row = keys + (int64_t)blockIdx.x * ks;
    int64_t* out = top + (int64_t)blockIdx.x * k;
    const int tid = threadIdx.x;
    const bool regs = n <= TOPK_REG * 1024;
    uint64_t kr[TOPK_REG];
    if (regs) {
#pragma unroll
        for (int j = 0; j < TOPK_REG; ++j) {
            const int i = tid + j * 1024;
            kr[j] = i < n ? ((uint64_t)row[i] ^ 0x8000000000000000ull) : 0;
        }
    }
    if (tid == 0) {
        prefix_s = 0;
        mask_s = 0;
        want_s = k;
        done_s = 0;
        count_s = 0;
    }
    for (int d = 7; d >= 0; --d) {
        if (tid < 256) hist[tid] = 0;
        __syncthreads();
        if (done_s) break;
        const uint64_t prefix = prefix_s, mask = mask_s;
        if (regs) {
#pragma unroll
            for (int j = 0; j < TOPK_REG; ++j)
                if (tid + j * 1024 < n && (kr[j] & mask) == prefix) atomicAdd(&hist[(kr[j] >> (8 * d)) & 0xff], 1u);
        } else {
            for (int i = tid; i < n; i += 1024) {
                const uint64_t u = (uint64_t)row[i] ^ 0x8000000000000000ull;
                if ((u & mask) == prefix) atomicAdd(&hist[(u >> (8 * d)) & 0xff], 1u);
            }
        }
        __syncthreads();
        if (tid < 32) {
            const int want = want_s;
            int b, above;
            topk_bin(hist, want, b, above);
            if (tid == 0) {
                const int rest = want - above;                   // keys wanted from bin b
                want_s = rest;
                prefix_s = prefix | ((uint64_t)b << (8 * d));
                mask_s = mask | (0xffull << (8 * d));
                done_s = (int)hist[b] == rest;                   // bin b holds exactly the keys still wanted
            }
        }
        __syncthreads();
    }
    // every key above the prefix (fewer than k), then the keys on it (exactly the rest, or copies of the k-th)
    const uint64_t prefix = prefix_s, mask = mask_s;
    if (regs) {
#pragma unroll
        for (int j = 0; j < TOPK_REG; ++j)
            if (tid + j * 1024 < n && (kr[j] & mask) > prefix)
                out[atomicAdd(&count_s, 1)] = (int64_t)(kr[j] ^ 0x8000000000000000ull);
    } else {
        for (int i = tid; i < n; i += 1024) {
            const uint64_t u = (uint64_t)row[i] ^ 0x8000000000000000ull;
            if ((u & mask) > prefix) out[atomicAdd(&count_s, 1)] = row[i];
        }
    }
    __syncthreads();
    if (regs) {
#pragma unroll
        for (int j = 0; j < TOPK_REG; ++j)
            if (tid + j * 1024 < n && (kr[j] & mask) == prefix) {
                const int at = atomicAdd(&count_s, 1);
                if (at < k) out[at] = (int64_t)(kr[j] ^ 0x8000000000000000ull);
            }
    } else {
        for (int i = tid; i < n; i += 1024) {
            const uint64_t u = (uint64_t)row[i] ^ 0x8000000000000000ull;
            if ((u & mask) == prefix) {
                const int at = atomicAdd(&count_s, 1);
                if (at < k) out[at] = row[i];
            }
        }
    }
}

// kernels.topk_indices(score, k), then torch.where(top < vis, top, -1) (model.py attention_k, the candidate pool's
// layers), a row a block (1024 threads): each score's int64 key (its bits, -0 as +0 (score + 0.0), ordered as signed
// integers, above the inverted column: a total order, ties to the lower column), the k largest keys by a radix select
// (eight 8-bit digits from the top), their columns ascending (a bitonic sort), a column at or past vis[r] as -1.
// score [rows, n] fp32 (row stride ss), vis [rows] int64, out [rows, k] int64; k <= 2048 and k <= n (the candidate
// pool's top blocks: k = 2048).
extern "C" __global__ void __launch_bounds__(1024) tf_ds_aux_topk_indices(const float* score, int64_t ss, int32_t n,
                                                                              int32_t k, const int64_t* vis,
                                                                              int64_t* out) {
    __shared__ unsigned int hist[256];
    __shared__ uint64_t prefix_s, mask_s;
    __shared__ int want_s, count_s;
    __shared__ int64_t cols[2048];
    const float* row = score + (int64_t)blockIdx.x * ss;
    if (threadIdx.x == 0) {
        prefix_s = 0;
        mask_s = 0;
        want_s = k;
        count_s = 0;
    }
    __syncthreads();
    for (int d = 7; d >= 0; --d) {
        for (int b = threadIdx.x; b < 256; b += blockDim.x) hist[b] = 0;
        __syncthreads();
        const uint64_t prefix = prefix_s, mask = mask_s;
        for (int i = threadIdx.x; i < n; i += blockDim.x) {
            const uint64_t u = tf_ds_score_key(row[i], i);
            if ((u & mask) == prefix) atomicAdd(&hist[(u >> (8 * d)) & 0xff], 1u);
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            int want = want_s;
            int b = 255;
            for (; b > 0; --b) {
                if ((int)hist[b] >= want) break;
                want -= (int)hist[b];
            }
            want_s = want;
            prefix_s = prefix | ((uint64_t)b << (8 * d));
            mask_s = mask | (0xffull << (8 * d));
        }
        __syncthreads();
    }
    const uint64_t kth = prefix_s;   // the keys are unique: exactly k at or above it
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        if (tf_ds_score_key(row[i], i) >= kth) {
            const int at = atomicAdd(&count_s, 1);
            if (at < k) cols[at] = i;
        }
    }
    int p = 1;
    while (p < k) p <<= 1;
    for (int i = k + threadIdx.x; i < p; i += blockDim.x) cols[i] = 0x7FFFFFFFFFFFFFFFll;
    for (int size = 2; size <= p; size <<= 1) {
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            __syncthreads();
            for (int i = threadIdx.x; i < p; i += blockDim.x) {   // (p up to 2048: two elements a thread)
                const int j = i ^ stride;
                if (j > i) {
                    const bool up = (i & size) == 0;
                    const int64_t a = cols[i], b = cols[j];
                    if ((a > b) == up) {
                        cols[i] = b;
                        cols[j] = a;
                    }
                }
            }
        }
    }
    __syncthreads();
    const int64_t v = vis[blockIdx.x];
    int64_t* o = out + (int64_t)blockIdx.x * k;
    for (int i = threadIdx.x; i < k; i += blockDim.x) o[i] = cols[i] < v ? cols[i] : -1;
}

// The indexer's selection when its top-k takes every key it scans (nb <= index_topk): kernels.topk_indices of all nb
// keys is 0 .. nb - 1 whatever the scores, then the visible mask: out[r, j] = j if j < vis[r] else -1. vis [rows] int64,
// out [rows, nb] int64; grid (blocks, rows).
extern "C" __global__ void __launch_bounds__(256) tf_ds_aux_iota_vis(const int64_t* vis, int64_t* out, int32_t nb) {
    const int r = blockIdx.y;
    const int64_t v = vis[r];
    for (int j = blockIdx.x * blockDim.x + threadIdx.x; j < nb; j += gridDim.x * blockDim.x) {
        out[(int64_t)r * nb + j] = j < v ? (int64_t)j : -1;
    }
}

// rounds.py _candidates_fast where the pool takes every block (contexts up to nblocks * bsize keys): a row's block mask
// (torch's bool, as u8) = the block's maximum (amax: a NaN wins) above -inf, or the block is the row's newest,
// (vis - 1) // bsize (floor division). score [rows, nb * bsize] fp32 (row stride ss), vis [rows], out [rows, nb] (row
// stride os); grid (blocks, rows).
extern "C" __global__ void __launch_bounds__(256) tf_ds_aux_cand_fast(const float* score, int64_t ss, int32_t nb, int32_t bsize,
                                                  const int64_t* vis, uint8_t* out, int64_t os) {
    const int r = blockIdx.y;
    const int64_t t = vis[r] - 1;
    const int64_t last = t >= 0 ? t / bsize : -((-t + bsize - 1) / bsize);
    for (int b = blockIdx.x * blockDim.x + threadIdx.x; b < nb; b += gridDim.x * blockDim.x) {
        const float* s = score + (int64_t)r * ss + (int64_t)b * bsize;
        bool nan = false, above = false;
        for (int j = 0; j < bsize; ++j) {
            const float x = s[j];
            if (x != x) nan = true;
            else if (x > -__int_as_float(0x7f800000)) above = true;
        }
        out[(int64_t)r * os + b] = (uint8_t)((!nan && above) || b == last);
    }
}

// model.py _candidates / rounds.py _candidate_blocks, their first step: a row's block maxima of the scores (amax over
// blocks of bsize, the last block padded with -inf, a NaN wins), its newest block, (vis - 1) // bsize (floor
// division), pinned to +inf. score [rows, width] fp32 (row stride ss), vis [rows] int64, out [rows, nb] fp32 (row
// stride os), nb = ceil(width / bsize); grid (blocks, rows).
extern "C" __global__ void __launch_bounds__(256) tf_ds_aux_block_max(const float* score, int64_t ss, int32_t width, int32_t bsize,
                                                  const int64_t* vis, float* out, int64_t os, int32_t nb) {
    const int r = blockIdx.y;
    const int64_t t = vis[r] - 1;
    const int64_t last = t >= 0 ? t / bsize : -((-t + bsize - 1) / bsize);
    const float ninf = -__int_as_float(0x7f800000);
    for (int b = blockIdx.x * blockDim.x + threadIdx.x; b < nb; b += gridDim.x * blockDim.x) {
        const float* s = score + (int64_t)r * ss + (int64_t)b * bsize;
        float m = ninf;
        bool nan = false;
        for (int j = 0; j < bsize && b * bsize + j < width; ++j) {
            const float x = s[j];
            if (x != x) nan = true;
            else if (x > m) m = x;
        }
        float v = nan ? __int_as_float(0x7fc00000) : m;
        if (b == last) v = __int_as_float(0x7f800000);
        out[(int64_t)r * os + b] = v;
    }
}

// The pool from a row's top blocks idx [rows, k] (kernels.topk_indices of the block maxima bmax [rows, nb], row stride
// bs): model.py _candidates' mask (u8 [rows, nb], row stride ms: zeros, then each picked block whose maximum is above
// -inf) and/or rounds.py _candidate_blocks' list (int32 [rows, k]: the block, or -1 when its maximum is not above -inf).
// A row a block of threads.
extern "C" __global__ void __launch_bounds__(1024) tf_ds_aux_pool_pick(const float* bmax, int64_t bs, int32_t nb, const int64_t* idx, int32_t k,
                                                  uint8_t* mask, int64_t ms, int32_t* cblk) {
    const int r = blockIdx.x;
    const float ninf = -__int_as_float(0x7f800000);
    if (mask != nullptr) {
        for (int b = threadIdx.x; b < nb; b += blockDim.x) mask[(int64_t)r * ms + b] = 0;
        __syncthreads();
    }
    for (int j = threadIdx.x; j < k; j += blockDim.x) {
        const int64_t c = idx[(int64_t)r * k + j];
        const bool ok = bmax[(int64_t)r * bs + c] > ninf;
        if (mask != nullptr && ok) mask[(int64_t)r * ms + c] = 1;
        if (cblk != nullptr) cblk[(int64_t)r * k + j] = ok ? (int)c : -1;
    }
}

// model.py apply_candidates: -inf at every position whose block the row's pool leaves out (mask u8 [rows, >= ceil(width
// / bsize)], row stride ms), in place. score [rows, width] fp32 (row stride ss); grid (blocks, rows).
extern "C" __global__ void __launch_bounds__(256) tf_ds_aux_apply_pool(float* score, int64_t ss, int32_t width, int32_t bsize, const uint8_t* mask,
                                                   int64_t ms) {
    const int r = blockIdx.y;
    const float ninf = -__int_as_float(0x7f800000);
    for (int j = blockIdx.x * blockDim.x + threadIdx.x; j < width; j += gridDim.x * blockDim.x) {
        if (!mask[(int64_t)r * ms + j / bsize]) score[(int64_t)r * ss + j] = ninf;
    }
}

// ops.rms_norm(x, w, eps) of rows of D bf16 values (D a multiple of 4, at least 128): out = bf16(w * (x * r)),
// r = rsqrt(mean(x * x) + eps). The mean is torch's reduce_kernel's for a contiguous last dim (Reduce.cuh,
// vectorize_input): lane l of the row's L lanes (blockDim.x) sums the 4-wide vectors l, l + L, ... into four
// accumulators, combined in order; lanes above a warp fold in through shared memory (offsets L/2 .. 32), then a warp
// shuffle with decreasing offsets; times `factor` (torch's float(rows) / (rows * D)). Block (L, H): a row a y.
extern "C" __global__ void __launch_bounds__(512) tf_ds_aux_rms_norm(const tf_ds_bf16* x, int64_t ldx, const tf_ds_bf16* w,
                                                 tf_ds_bf16* out, int64_t ldo, int32_t rows, int32_t D, float factor,
                                                 float eps) {
    extern __shared__ float shared[];   // L * H floats when L > 32
    __shared__ float rs[64];            // each row's r
    const int L = blockDim.x;
    const int lane = threadIdx.x;
    const int row = blockIdx.x * blockDim.y + threadIdx.y;
    const bool live = row < rows;
    const tf_ds_bf16* xr = x + (int64_t)(live ? row : 0) * ldx;
    float acc0 = 0.f, acc1 = 0.f, acc2 = 0.f, acc3 = 0.f;
    if (live) {
        for (int idx = lane; idx * 4 + 3 < D; idx += L) {
            const float a = __bfloat162float(xr[idx * 4 + 0]);
            const float b = __bfloat162float(xr[idx * 4 + 1]);
            const float c = __bfloat162float(xr[idx * 4 + 2]);
            const float d = __bfloat162float(xr[idx * 4 + 3]);
            acc0 = __fadd_rn(acc0, __fmul_rn(a, a));
            acc1 = __fadd_rn(acc1, __fmul_rn(b, b));
            acc2 = __fadd_rn(acc2, __fmul_rn(c, c));
            acc3 = __fadd_rn(acc3, __fmul_rn(d, d));
        }
    }
    float v = __fadd_rn(__fadd_rn(__fadd_rn(acc0, acc1), acc2), acc3);
    int dim_x = L;
    if (L > 32) {
        const int base = threadIdx.x + threadIdx.y * L;
        shared[base] = v;
        for (int offset = L / 2; offset >= 32; offset >>= 1) {
            __syncthreads();
            if (lane < offset && lane + offset < L) {
                v = __fadd_rn(v, shared[base + offset]);
                shared[base] = v;
            }
        }
        dim_x = 32;
    }
    __syncthreads();
    for (int offset = dim_x >> 1; offset > 0; offset >>= 1) v = __fadd_rn(v, __shfl_down(v, offset, 32));
    if (lane == 0) rs[threadIdx.y] = rsqrtf(__fadd_rn(__fmul_rn(v, factor), eps));
    __syncthreads();
    if (!live) return;
    const float r = rs[threadIdx.y];
    tf_ds_bf16* o = out + (int64_t)row * ldo;
    for (int j = lane; j < D; j += L) {
        const float y = __fmul_rn(__bfloat162float(xr[j]), r);
        o[j] = __float2bfloat16_rn(__fmul_rn(__bfloat162float(w[j]), y));
    }
}

// _compress at ratio 2 after its two fp32 projections: kv, score [G, 2, C] -> out bf16 [G, C] =
// bf16((kv * score.softmax(dim=1)).sum(1)) at torch's rounding points: the spatial softmax over the pair (max, the
// sum of exp(s - max) from 0, then exp(s - max) / sum), the products, and the pair's sum as reduce_kernel's
// thread_reduce_impl adds it (four accumulators from 0, two of them used, combined in order).
extern "C" __global__ void __launch_bounds__(256) tf_ds_aux_compress2(const float* kv, const float* score, tf_ds_bf16* out, int32_t G, int32_t C) {
    const int64_t n = (int64_t)G * C;
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t)gridDim.x * blockDim.x) {
        const int64_t g = i / C, c = i % C;
        const float s0 = score[(g * 2) * C + c];
        const float s1 = score[(g * 2 + 1) * C + c];
        float m = -3.402823466e+38f;   // numeric_limits<float>::lowest()
        m = m < s0 ? s0 : m;
        m = m < s1 ? s1 : m;
        float sum = 0.f;
        sum = __fadd_rn(sum, expf(__fsub_rn(s0, m)));
        sum = __fadd_rn(sum, expf(__fsub_rn(s1, m)));
        const float p0 = __fdiv_rn(expf(__fsub_rn(s0, m)), sum);
        const float p1 = __fdiv_rn(expf(__fsub_rn(s1, m)), sum);
        const float y0 = __fmul_rn(kv[(g * 2) * C + c], p0);
        const float y1 = __fmul_rn(kv[(g * 2 + 1) * C + c], p1);
        float t = __fadd_rn(__fadd_rn(0.f, y0), __fadd_rn(0.f, y1));
        t = __fadd_rn(t, 0.f);
        t = __fadd_rn(t, 0.f);
        out[i] = __float2bfloat16_rn(t);
    }
}

// ops.rope_(x[..., off : off + 2 * half], f) of n rows (bf16, row stride ldx), in place: (a + b i)(c + d i), d negated
// for the inverse (f.conj()), each part rounded to bf16. f = complex(cos, sin) at table row pos[r] (fp32 [*, half]).
// torch's complex<float> multiply is a*c - b*d, a*d + b*c, and its CUDA build contracts each into one fused
// multiply-add over the other product: fma(a, c, -(b*d)) and fma(b, c, a*d) (the bytes of torch.mul on GB10, the
// four other roundings of the pair differ: zrec_torchlab.py).
extern "C" __global__ void __launch_bounds__(256) tf_ds_aux_rope(tf_ds_bf16* x, int64_t ldx, int32_t off, const float* cos,
                                             const float* sin, const int64_t* pos, int32_t n, int32_t half, int32_t inverse) {
    const int64_t total = (int64_t)n * half;
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < total; i += (int64_t)gridDim.x * blockDim.x) {
        const int64_t r = i / half, k = i % half;
        tf_ds_bf16* p = x + r * ldx + off + 2 * k;
        const float a = __bfloat162float(p[0]);
        const float b = __bfloat162float(p[1]);
        const int64_t t = pos[r] * half + k;
        const float c = cos[t];
        const float d = inverse ? -sin[t] : sin[t];
        p[0] = __float2bfloat16_rn(__fmaf_rn(a, c, -__fmul_rn(b, d)));
        p[1] = __float2bfloat16_rn(__fmaf_rn(b, c, __fmul_rn(a, d)));
    }
}

// The indexer's head weights (model.py attention_k): wts = wl.to(bf16) * s, wl fp32: rounded to bf16, then times the
// Python scalar as torch's mul with a scalar computes it (fp32 opmath: float(bf16) * float(s)), rounded to bf16 again.
extern "C" __global__ void __launch_bounds__(256) tf_ds_aux_bf16_scale(const float* in, tf_ds_bf16* out, uint64_t count, float s) {
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count; i += uint64_t(gridDim.x) * blockDim.x)
        out[i] = __float2bfloat16_rn(__fmul_rn(__bfloat162float(__float2bfloat16_rn(in[i])), s));
}

// A DSpark tap as the prompt forward takes it, h.to(fp32).mean(1).to(bf16) over the 4 streams: torch's reduce_kernel
// over the middle dim (a thread an output: four accumulators from 0, one value each, combined in order; too few
// values a thread to split them over the block), times MeanOps' factor 0.25, rounded to bf16. h [rows, 4, D] bf16,
// out [rows, D] (row stride os).
extern "C" __global__ void __launch_bounds__(256) tf_ds_aux_hc_mean4(const tf_ds_bf16* h, tf_ds_bf16* out, int64_t os, int32_t rows,
                                                 int32_t D) {
    const int64_t total = (int64_t)rows * D;
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < total; i += (int64_t)gridDim.x * blockDim.x) {
        const int64_t r = i / D, d = i % D;
        const tf_ds_bf16* x = h + r * 4 * D + d;
        const float a0 = __fadd_rn(0.f, __bfloat162float(x[0]));
        const float a1 = __fadd_rn(0.f, __bfloat162float(x[D]));
        const float a2 = __fadd_rn(0.f, __bfloat162float(x[2 * D]));
        const float a3 = __fadd_rn(0.f, __bfloat162float(x[3 * D]));
        const float s = __fadd_rn(__fadd_rn(__fadd_rn(a0, a1), a2), a3);
        out[r * os + d] = __float2bfloat16_rn(__fmul_rn(s, 0.25f));
    }
}

// Fused tile-gather + topk_i64 + finish for topkSelectPruned (k <= 512, 64-key tiles -> <= 32,768 candidates/row).
// Reads keys directly from keys[row, (tpos[row, j] / 64) * 64 + 0..63] into registers (256 B coalesced tile loads),
// runs exact 8-digit radix top-k, bitonic-sorts the k indices ascending, and masks >= vis[row] to -1.
// Eliminates Triton _gather_tiles, bufs.cand DRAM round-trip, and Triton _topk_finish completely (bit-exact int64).
extern "C" __global__ void __launch_bounds__(1024) tf_ds_aux_topk_i64_tiles(tf_ds_aux_topk_tiles_args a) {
    __shared__ unsigned int hist[256];
    __shared__ uint64_t prefix_s, mask_s;
    __shared__ int want_s, done_s, count_s;
    __shared__ int64_t tpos_s[512];
    __shared__ uint32_t cols[512];

    const int r = (int)blockIdx.x;
    if (r >= a.rows) return;
    const int tid = (int)threadIdx.x;
    const int k = a.k;
    const int n = a.n;
    const __attribute__((address_space(1))) int64_t* row =
        (const __attribute__((address_space(1))) int64_t*)a.keys + (int64_t)r * a.ks;
    const __attribute__((address_space(1))) int64_t* tpos_r =
        (const __attribute__((address_space(1))) int64_t*)a.tpos + (int64_t)r * k;

    if (tid < k) tpos_s[tid] = tpos_r[tid];
    if (tid == 0) {
        prefix_s = 0;
        mask_s = 0;
        want_s = k;
        done_s = 0;
        count_s = 0;
    }
    __syncthreads();

    // Coalesced tile loads: 16 groups of 64 threads (2 wave32s per 64-key tile = 256 B coalesced loads).
    const int g = tid >> 6;
    const int off = tid & 63;
    uint64_t kr[TOPK_REG];
#pragma unroll
    for (int j = 0; j < TOPK_REG; ++j) {
        const int tj = j * 16 + g;
        uint64_t u = 0ull;
        if (tj < k) {
            const int64_t pos = tpos_s[tj];
            if (pos >= 0) {
                const int64_t t = (pos >> 6) * 64 + off;
                if (t < n) u = (uint64_t)row[t] ^ 0x8000000000000000ull;
            }
        }
        kr[j] = u;
    }

    for (int d = 7; d >= 0; --d) {
        if (tid < 256) hist[tid] = 0;
        __syncthreads();
        if (done_s) break;
        const uint64_t prefix = prefix_s, mask = mask_s;
#pragma unroll
        for (int j = 0; j < TOPK_REG; ++j) {
            if (j * 16 + g < k && (kr[j] & mask) == prefix) atomicAdd(&hist[(kr[j] >> (8 * d)) & 0xff], 1u);
        }
        __syncthreads();
        if (tid < 32) {
            const int want = want_s;
            int b, above;
            topk_bin(hist, want, b, above);
            if (tid == 0) {
                const int rest = want - above;
                want_s = rest;
                prefix_s = prefix | ((uint64_t)b << (8 * d));
                mask_s = mask | (0xffull << (8 * d));
                done_s = (int)hist[b] == rest;
            }
        }
        __syncthreads();
    }

    const uint64_t prefix = prefix_s, mask = mask_s;
#pragma unroll
    for (int j = 0; j < TOPK_REG; ++j) {
        if (j * 16 + g < k && (kr[j] & mask) > prefix) {
            const int at = atomicAdd(&count_s, 1);
            if (at < k) cols[at] = 0xFFFFFFFFu - (uint32_t)kr[j];
        }
    }
    __syncthreads();
#pragma unroll
    for (int j = 0; j < TOPK_REG; ++j) {
        if (j * 16 + g < k && (kr[j] & mask) == prefix) {
            const int at = atomicAdd(&count_s, 1);
            if (at < k) cols[at] = 0xFFFFFFFFu - (uint32_t)kr[j];
        }
    }

    int p = 1;
    while (p < k) p <<= 1;
    if (tid >= k && tid < p) cols[tid] = 0xFFFFFFFFu;
    for (int size = 2; size <= p; size <<= 1) {
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            __syncthreads();
            if (tid < p) {
                const int j = tid ^ stride;
                if (j > tid) {
                    const bool up = (tid & size) == 0;
                    const uint32_t ca = cols[tid], cb = cols[j];
                    if ((ca > cb) == up) {
                        cols[tid] = cb;
                        cols[j] = ca;
                    }
                }
            }
        }
    }
    __syncthreads();
    const int64_t vis_r = ((const __attribute__((address_space(1))) int64_t*)a.vis)[r];
    __attribute__((address_space(1))) int64_t* out_r =
        (__attribute__((address_space(1))) int64_t*)a.out + (int64_t)r * k;
    if (tid < k) {
        const int64_t c = (int64_t)cols[tid];
        out_r[tid] = c < vis_r ? c : -1;
    }
}

// Cody-Waite exp(x) matching tri_kernels.py _exp_rr bit-for-bit: NaN-preserving clamp [-150, 100], degree-7 Horner
// polynomial on r = x - n*ln2, scaled by ldexpf(p, (int)n) (same OCML ldexpf as Triton libdevice.ldexp). Triton's
// backend fuses x * log2(e) + 0.5 into one fma (AllowFPOpFusion::Fast: an fmul feeding an fadd contracts, the kit's
// disassembly is v_fma_f32 log2e, x, 0.5), so n comes from a single-rounded fma here too: rounding the product first
// moves n by one for about one logit in 10^6 and doubles that expert's score.
__device__ __forceinline__ float tf_ds_exp_rr(float x) {
    if (x == x) {
        if (x < -150.0f) x = -150.0f;
        else if (x > 100.0f) x = 100.0f;
    }
    const float n = floorf(__fmaf_rn(x, (float)1.4426950408889634, 0.5f));
    float r = fmaf(n, -0.693145751953125f, x);
    r = fmaf(n, -1.4286068203094172e-06f, r);
    float p = fmaf(r, (float)(1.0 / 5040.0), (float)(1.0 / 720.0));
    p = fmaf(p, r, (float)(1.0 / 120.0));
    p = fmaf(p, r, (float)(1.0 / 24.0));
    p = fmaf(p, r, (float)(1.0 / 6.0));
    p = fmaf(p, r, 0.5f);
    p = fmaf(p, r, 1.0f);
    p = fmaf(p, r, 1.0f);
    return ldexpf(p, (int)n);
}

// The hardware reciprocal, as llvm.amdgcn.rcp.f32 lowers.
__device__ __forceinline__ float tf_ds_rcp(float x) {
    float r;
    asm("v_rcp_f32 %0, %1" : "=v"(r) : "v"(x));
    return r;
}

// libdevice's log1pf (Triton's libdevice.log1p) as the kit's LLVM IR has it: frexp of s = x + 1 (the exponent from a
// double widening, the mantissa in f32), a double-float argument reduction, a compensated division by a hardware
// reciprocal, the atanh polynomial in r^2 and a final double-float addition -- every operation, constant and order the
// IR's, with the explicit fma's it has. The plain multiply-adds are left for the compiler to fuse, with the same
// contract(fast) policy Triton compiles with (AllowFPOpFusion::Fast): the kit's disassembly shows the backend fusing
// even the multiply of a same-valued operand, e.g. q0 + rcp * rest becomes one v_fmac, and fusing only some of them by
// hand would round differently. HIP's log1pf is OCML's own implementation of the same algorithm with -ffp-contract=off,
// so the two disagree in the last bit for about a third of the inputs.
__device__ __forceinline__ float tf_ds_log1p(float x) {
#pragma clang fp contract(fast)
    const float ln2hi = __uint_as_float(0x3F317218u);
    const float ln2lo = __uint_as_float(0xB102E308u);
    const float s = x + 1.0f;
    const float b = s - 1.0f;
    const float c0 = b - s;
    const float c1 = c0 + 1.0f;
    const float d0 = x - b;
    const float d1 = d0 + c1;
    int e64 = 0;
    const double sd = frexp((double)s, &e64); // only the exponent is used
    (void)sd;
    int e32 = 0;
    const float m = frexpf(s, &e32); // only the mantissa is used
    // the reduced argument lands in [2/3, 4/3): minus one from frexp's exponent when the mantissa is below 2/3 (the
    // kit's code is v_frexp_exp_i32_f64, then v_subrev_co_ci with that comparison as the carry)
    const int e = e64 - ((m < __uint_as_float(0x3F2AAAABu)) ? 1 : 0);
    const float ef = (float)e;
    const float h = ef * ln2hi;
    const float l0 = __fmaf_rn(ef, ln2hi, -h);
    const float l1 = __fmaf_rn(ef, ln2lo, l0);
    const int ne = -e;
    const float y = ldexpf(s, ne);
    const float t1 = y - 1.0f;
    const float dy = ldexpf(d1, ne);
    const float t2 = t1 + 1.0f;
    const float t3 = y - t2;
    const float t4 = dy + t3;
    const float t5 = t1 + t4;
    const float u0 = y + 1.0f;
    const float u1 = u0 - 1.0f;
    const float u2 = y - u1;
    const float u3 = dy + u2;
    const float dn = u0 + u3;
    const float d2 = dn - u0;
    const float d3 = u3 - d2;
    const float rc = tf_ds_rcp(dn);
    const float q0 = t5 * rc;
    const float p0 = dn * q0;
    const float e1 = __fmaf_rn(q0, dn, -p0);
    const float e2 = __fmaf_rn(q0, d3, e1);
    const float p1 = p0 + e2;
    const float f0 = t5 - p1;
    const float f1 = t5 - t1;
    const float f2 = t4 - f1;
    const float f3 = t5 - f0;
    const float f4 = f3 - p1;
    const float f5 = f2 + f4;
    const float f6 = p1 - p0;
    const float f7 = f6 - e2;
    const float f8 = f7 + f5;
    const float f9 = f0 + f8;
    const float q1 = rc * f9;
    const float g0 = q0 + q1;
    const float g1 = g0 - q0;
    const float g2 = q1 - g1;
    const float p2 = dn * q1;
    const float e3 = __fmaf_rn(q1, dn, -p2);
    const float e4 = __fmaf_rn(q1, d3, e3);
    const float p3 = p2 + e4;
    const float h0 = f9 - p3;
    const float h1 = f0 - f9;
    const float h2 = f8 + h1;
    const float h3 = f9 - h0;
    const float h4 = h3 - p3;
    const float h5 = h2 + h4;
    const float h6 = p3 - p2;
    const float h7 = h6 - e4;
    const float h8 = h7 + h5;
    const float r20 = h0 + h8;
    const float w1 = g2 + rc * r20;
    const float r21 = g0 + w1;
    const float r2 = r21 * r21;
    const float pa = fmaf(r2, __uint_as_float(0x3E9B6DACu), __uint_as_float(0x3ECC95A3u));
    const float pb = fmaf(r2, pa, __uint_as_float(0x3F2AAADAu));
    const float r22 = r21 - g0;
    const float r23 = w1 - r22;
    const float m1 = h + l1;
    const float m2 = m1 - h;
    const float m3 = l1 - m2;
    const float r3 = r21 * r2;
    const float q3 = r3 * pb;
    const float a0 = r21 * 2.0f + q3;
    const float a1 = a0 - r21 * 2.0f;
    const float a2 = q3 - a1;
    const float a3 = r23 * 2.0f + a2;
    const float a4 = a0 + a3;
    const float a5 = a4 - a0;
    const float a6 = a3 - a5;
    const float b0 = m1 + a4;
    const float b1 = b0 - m1;
    const float b2 = b0 - b1;
    const float b3 = m1 - b2;
    const float b4 = a4 - b1;
    const float b5 = b4 + b3;
    const float b6 = m3 + a6;
    const float b7 = b6 - m3;
    const float b8 = b6 - b7;
    const float b9 = m3 - b8;
    const float b10 = a6 - b7;
    const float b11 = b10 + b9;
    const float b12 = b6 + b5;
    const float b13 = b0 + b12;
    const float b14 = b13 - b0;
    const float b15 = b12 - b14;
    const float b16 = b11 + b15;
    float res = b13 + b16;
    if (x == __uint_as_float(0x7F800000u)) res = __uint_as_float(0x7F800000u);
    if (x < -1.0f) res = __uint_as_float(0x7FC00000u);
    if (x == -1.0f) res = __uint_as_float(0xFF800000u);
    if (fabsf(x) < __uint_as_float(0x33800000u)) res = x;
    return res;
}

// MoE router score sqrt(softplus(lg)) matching tri_kernels.py _sqrt_softplus bit-for-bit. The square root is OCML's
// sqrtf: Triton's tl.sqrt_rn is LLVM's correctly rounded expansion of llvm.sqrt.f32, and on this target that is
// v_sqrt_f32 followed by a +-1 ulp fixup (the kit's disassembly has v_mul by 2^32 for denormals, v_sqrt_f32, then the
// two v_fma residual tests and cndmasks) -- the same fixup sqrtf applies. sqrtf/OCML's bare v_sqrt_f32 would not.
__device__ __forceinline__ float tf_ds_sqrt_softplus(float lg) {
    if (lg < -16.0f) return tf_ds_exp_rr(__fmul_rn(0.5f, lg));
    if (lg > 20.0f) return sqrtf(lg);
    return sqrtf(tf_ds_log1p(tf_ds_exp_rr(lg)));
}

// Fast bit-exact MoE router replacing Triton _route_parts (kc > 0) and _route (kc == 0) for ne <= 512, slots <= 256.
// One 256-thread (8-wave) workgroup per row: each thread holds up to 2 experts (tid, tid + 256), sums S[(r*kc+t)*ne+e]
// in exact t = 0..kc-1 order from 0.0f, scores via _sqrt_softplus + bias, and runs topk wave-reduced argmax iterations
// (ties -> lowest index) with double-buffered wave winners (1 barrier per topk step, 192 B LDS, zero spills).
extern "C" __global__ void __launch_bounds__(256) tf_ds_aux_route_parts(
        const float* s, const float* bias, int32_t* pick, float* wts,
        float scale, int32_t shared_id, int32_t ne, int32_t topk, int32_t slots, int32_t kc) {
    const int32_t r = (int32_t)blockIdx.x;
    const int32_t tid = (int32_t)threadIdx.x;
    const int32_t lane = tid & 31;
    const int32_t wave = tid >> 5;
    const int32_t e0 = tid;
    const int32_t e1 = tid + 256;
    const bool ok0 = (e0 < ne);
    const bool ok1 = (e1 < ne);
    const float neg_inf = __uint_as_float(0xFF800000u);

    float lg0 = 0.0f, lg1 = 0.0f;
    if (kc > 0) {
        const int64_t rbase = (int64_t)r * kc * ne;
        for (int32_t t = 0; t < kc; ++t) {
            const int64_t row_off = rbase + (int64_t)t * ne;
            if (ok0) lg0 = __fadd_rn(lg0, s[row_off + e0]);
            if (ok1) lg1 = __fadd_rn(lg1, s[row_off + e1]);
        }
    } else {
        const int64_t rbase = (int64_t)r * ne;
        if (ok0) lg0 = s[rbase + e0];
        if (ok1) lg1 = s[rbase + e1];
    }

    float sc0 = 0.0f, sel0 = neg_inf;
    float sc1 = 0.0f, sel1 = neg_inf;
    if (ok0) {
        sc0 = tf_ds_sqrt_softplus(lg0);
        sel0 = __fadd_rn(sc0, bias[e0]);
    }
    if (ok1) {
        sc1 = tf_ds_sqrt_softplus(lg1);
        sel1 = __fadd_rn(sc1, bias[e1]);
    }

    __shared__ float wv[2][8];
    __shared__ float wsc[2][8];
    __shared__ int32_t wi[2][8];

    float tot = 0.0f;
    int32_t my_pick = shared_id;
    float my_w = 0.0f;

    for (int32_t k = 0; k < topk; ++k) {
        float v = sel0, sv = sc0;
        int32_t idx = e0;
        if (sel1 > v) {
            v = sel1;
            sv = sc1;
            idx = e1;
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_down(v, off, 32);
            const float osv = __shfl_down(sv, off, 32);
            const int32_t oi = __shfl_down(idx, off, 32);
            if (ov > v || (ov == v && oi < idx)) {
                v = ov;
                sv = osv;
                idx = oi;
            }
        }
        const int b = k & 1;
        if (lane == 0) {
            wv[b][wave] = v;
            wsc[b][wave] = sv;
            wi[b][wave] = idx;
        }
        __syncthreads();
        float bv = wv[b][0], bsv = wsc[b][0];
        int32_t bi = wi[b][0];
#pragma unroll
        for (int w = 1; w < 8; ++w) {
            const float cv = wv[b][w];
            const int32_t ci = wi[b][w];
            if (cv > bv || (cv == bv && ci < bi)) {
                bv = cv;
                bsv = wsc[b][w];
                bi = ci;
            }
        }
        if (tid == k) {
            my_pick = bi;
            my_w = bsv;
        }
        tot = __fadd_rn(tot, bsv);
        if (e0 == bi) sel0 = neg_inf;
        if (e1 == bi) sel1 = neg_inf;
    }

    if (tid < slots) {
        const int64_t pbase = (int64_t)r * slots;
        pick[pbase + tid] = my_pick;
        wts[pbase + tid] = (tid < topk) ? __fmul_rn(__fdiv_rn(my_w, __fadd_rn(tot, 1e-20f)), scale) : 1.0f;
    }
}
