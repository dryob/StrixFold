// Standalone HIP module for the fixed P14 tail ABI. All launches are 1D, 256 threads.
// Build as a separate HSACO with wave32, -O3 -ffp-contract=off, no fast math.
#if defined(__HIPCC__)
#include <hip/hip_runtime.h>
#endif
#include <math.h>
#include <stdint.h>

namespace {
using bf16 = uint16_t;
constexpr int threads = 256, wave = 32, hidden = 5120, head = 512;
constexpr int ring_rows = 144, history_rows = 127, inner = 1152;
constexpr int experts = 384, topk = 6, group_in = 4096, group_out = 1024, groups = 4;

__device__ inline float widen(bf16 x) { return __uint_as_float(uint32_t(x) << 16); }
__device__ inline bf16 narrow(float x) {
    const uint32_t u = __float_as_uint(x);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (u >> 16) | 0x40u;
    return (u + 0x7fffu + ((u >> 16) & 1u)) >> 16;
}

// From the production Triton port's E4M3FN conversion: RNE, finite saturation, signed zero.
__device__ inline unsigned e4m3_pos(float x) {
    if (x >= 448.f) return 0x7e;
    const uint32_t u = __float_as_uint(x);
    if (x < 0x1p-6f) return __float_as_uint(x + 0x1p14f) - (141u << 23);
    return (u - (120u << 23) + 0x7ffffu + ((u >> 20) & 1u)) >> 20;
}
__device__ inline float e4m3_decode(unsigned x) {
    const unsigned e = x >> 3, m = x & 7;
    return e ? __uint_as_float(((e + 120) << 23) | (m << 20)) : m * 0x1p-9f;
}
// x is positive and normal; return ceil(log2(x)) + 127 without transcendental rounding.
__device__ inline unsigned pow2_ceil_exp(float x) {
    const uint32_t u = __float_as_uint(x);
    return (u >> 23) + ((u & 0x7fffffu) != 0);
}
__device__ inline float round_fp8(float x, float sc) {
    const float a = e4m3_decode(e4m3_pos(fabsf(x) / sc)) * sc;
    return copysignf(a, x);
}
__device__ inline unsigned e2m1(float x) {
    const float a = fabsf(x);
    const unsigned mag = (a > .25f) + (a >= .75f) + (a > 1.25f) + (a >= 1.75f)
                       + (a > 2.5f) + (a >= 3.5f) + (a > 5.f);
    return mag | ((mag != 0 && x < 0.f) ? 8u : 0u);
}
__device__ inline float wave_sum(float x) {
    for (int off = wave / 2; off; off >>= 1) x += __shfl_xor(x, off, wave);
    return x;
}
__device__ inline float group_max(float x, int width) {
    for (int off = width / 2; off; off >>= 1) x = fmaxf(x, __shfl_xor(x, off, wave));
    return x;
}

// Same range reduction / Horner steps as the production AMD Triton router.
__device__ inline float route_exp(float x) {
    x = fminf(fmaxf(x, -150.f), 100.f);
    const float n = floorf(fmaf(x, 1.4426950408889634f, 0.5f));
    float r = fmaf(n, -0.693145751953125f, x);
    r = fmaf(n, -1.4286068203094172e-06f, r);
    float p = fmaf(r, 1.f / 5040.f, 1.f / 720.f);
    p = fmaf(p, r, 1.f / 120.f);
    p = fmaf(p, r, 1.f / 24.f);
    p = fmaf(p, r, 1.f / 6.f);
    p = fmaf(p, r, .5f);
    p = fmaf(p, r, 1.f);
    p = fmaf(p, r, 1.f);
    return ldexpf(p, int(n));
}
__device__ inline float route_score(float x) {
    if (x < -16.f) return route_exp(.5f * x);
    return sqrtf(x > 20.f ? x : log1pf(route_exp(x)));
}
}  // namespace

// gfx1151 Triton sums each 16-lane row first (8,4,2,1), then crosses
// the wave boundary at 16. XOR gives the same finite sum on every lane.
__device__ inline float prompt_sum(float x) {
    for (int off = 8; off; off >>= 1) x += __shfl_xor(x, off, wave);
    return x + __shfl_xor(x, 16, wave);
}
__device__ inline float query_octet(const bf16* p) {
    float pair[4];
    for (int i = 0; i < 4; ++i) {
        const float a = widen(p[2*i]), b = widen(p[2*i+1]);
        pair[i] = fmaf(a, a, b*b);
    }
    return (pair[0] + pair[1]) + (pair[2] + pair[3]);
}

extern "C" __global__ __launch_bounds__(256) void p14_rms(const bf16* x, const bf16* norm, bf16* y, int d, int exact) {
    const int row = blockIdx.x, t = threadIdx.x;
    x += int64_t(row) * d;
    y += int64_t(row) * d;
    __shared__ float a[4], b[4], inv;
    if (exact) {
        // L20 compressor and index use Exact.rmsNorm, not the window norm.
        // At 2048 rows both widths use L=32 and four independent accumulators.
        if (t < wave) {
            float sums[4] = {};
            for (int j = 4*t; j < d; j += 4*wave) {
                for (int u = 0; u < 4; ++u) {
                    const float v = widen(x[j+u]);
                    sums[u] += v*v;
                }
            }
            const float sum = wave_sum(((sums[0]+sums[1])+sums[2])+sums[3]);
            if (t == 0) inv = rsqrtf(sum * (1.f / float(d)) + 1e-20f);
        }
    } else if (t < 128) {
        float s0, s1 = 0.f;
        if (d == head) {
            const float e0 = widen(x[2*t]), e1 = widen(x[256+2*t]);
            const float o0 = widen(x[2*t+1]), o1 = widen(x[257+2*t]);
            s0 = fmaf(e0, e0, e1*e1);
            s1 = prompt_sum(fmaf(o0, o0, o1*o1));
        } else {
            // _rmsnorm vectorizes 8 adjacent BF16, plus a masked second octet.
            s0 = query_octet(x+8*t);
            if (t < 32) s0 += query_octet(x+1024+8*t);
        }
        s0 = prompt_sum(s0);
        if (t % wave == 0) {
            a[t / wave] = s0;
            b[t / wave] = s1;
        }
    }
    __syncthreads();
    if (!exact) {
        if (t == 0) {
            const float sum = ((a[0]+a[2]) + (a[1]+a[3])) + ((b[0]+b[2]) + (b[1]+b[3]));
            const float mean = d == head ? fmaf(sum, 1.f/head, 1e-20f) : __fdiv_rn(sum,1280.f)+1e-20f;
#if defined(__HIP_DEVICE_COMPILE__)
            float root;
            asm("v_sqrt_f32_e32 %0, %1" : "=v"(root) : "v"(mean));
#else
            const float root = sqrtf(mean);
#endif
            inv = __fdiv_rn(1.f,root);
        }
        __syncthreads();
    }
    for (int j = t; j < d; j += threads) y[j] = narrow(widen(norm[j]) * (widen(x[j]) * inv));
}

extern "C" __global__ __launch_bounds__(256) void p14_rope(bf16* x, const float* cos, const float* sin,
                                                         int heads, int d, int inv, int exact) {
    const int h = blockIdx.x, k = threadIdx.x;
    if (k >= 32) return;
    const int64_t p = int64_t(h / heads) * 32 + k;
    bf16* pair = x + int64_t(h) * d + d - 64 + 2*k;
    const float a = widen(pair[0]), b = widen(pair[1]);
    const float c = cos[p], s = inv ? -sin[p] : sin[p];
    pair[0] = narrow(fmaf(a, c, -(b*s)));
    // The one-head L20 cache uses Exact.rope; the attention heads use aux_rope.
    pair[1] = narrow(inv || exact ? fmaf(b, c, a*s) : fmaf(a, s, b*c));
}

extern "C" __global__ __launch_bounds__(256) void p14_window(const bf16* x, const bf16* ring, bf16* window,
                                                           int start, int n) {
    const int row = blockIdx.x, t = threadIdx.x;
    const int prev = start < history_rows ? start : history_rows;
    for (int old = row; old < prev; old += gridDim.x) {
        const bf16* src = ring + ((start - prev + old) % ring_rows) * head;
        for (int j = t; j < head; j += threads) window[old * head + j] = src[j];
    }
    if (row >= n) return;
    const bf16* src = x + int64_t(row) * head;
    bf16* dst = window + int64_t(prev + row) * head;
    for (int j = t; j < head; j += threads) {
        const float v = widen(src[j]);
        const float a = fmaxf(group_max(fabsf(v), wave), 1e-4f);
        const float sc = __uint_as_float(pow2_ceil_exp(a / 448.f) << 23);
        dst[j] = narrow(round_fp8(v, sc));
    }
}

// Run after p14_window on the same stream; no block can overwrite history while it is read.
extern "C" __global__ __launch_bounds__(256) void p14_ring(const bf16* window, bf16* ring, int start, int n) {
    const int prev = start < history_rows ? start : history_rows;
    const int keep = n < ring_rows ? n : ring_rows;
    if (int(blockIdx.x) >= keep) return;
    const int j = n - keep + int(blockIdx.x);
    const bf16* src = window + int64_t(prev + j) * head;
    bf16* dst = ring + ((int64_t(start) + j) % ring_rows) * head;
    for (int t = threadIdx.x; t < head; t += threads) dst[t] = src[t];
}

extern "C" __global__ __launch_bounds__(256) void p14_edit(float* y, const float* r, const float* g,
                                                         const float* alpha) {
    const int t = threadIdx.x;
    y += int64_t(blockIdx.x) * hidden;
    __shared__ float part[threads / wave];
    float acc = 0.f;
    for (int j = t; j < hidden; j += threads) acc = fmaf(r[j], y[j], acc);
    acc = wave_sum(acc);
    if (t % wave == 0) part[t / wave] = acc;
    __syncthreads();
    float dot = part[0];
    for (int w = 1; w < threads / wave; ++w) dot += part[w];
    const float s = *alpha * dot;
    for (int j = t; j < hidden; j += threads) y[j] = g[j] * fmaf(-s, r[j], y[j]);
}

// Same FP32 reduction and fused update order as tf_ds_dense_edit_k. The row
// stays unmodified until all basis dots have been computed from its input.
extern "C" __global__ __launch_bounds__(256) void p14_edit_k(float* y, const float* r, const float* g,
                                                           const float* alpha, uint32_t rank) {
    const int t = threadIdx.x;
    y += int64_t(blockIdx.x) * hidden;
    __shared__ float part[threads / wave];
    HIP_DYNAMIC_SHARED(float, edit_scale);
    for (uint32_t k = 0; k < rank; ++k) {
        const float* rk = r + int64_t(k) * hidden;
        float acc = 0.f;
        for (int j = t; j < hidden; j += threads) acc = fmaf(rk[j], y[j], acc);
        acc = wave_sum(acc);
        if (t % wave == 0) part[t / wave] = acc;
        __syncthreads();
        if (t == 0) {
            float dot = part[0];
            for (int w = 1; w < threads / wave; ++w) dot += part[w];
            edit_scale[k] = *alpha * dot;
        }
        __syncthreads(); // Publish this dot and protect part before the next basis row.
    }
    for (int j = t; j < hidden; j += threads) {
        float v = y[j];
        for (uint32_t k = 0; k < rank; ++k) v = fmaf(-edit_scale[k], r[int64_t(k) * hidden + j], v);
        y[j] = g[j] * v;
    }
}

extern "C" __global__ __launch_bounds__(256) void p14_route(const float* logits, const float* bias,
                                                          int32_t* ids, float* w) {
    __shared__ float score[experts], choice[experts];
    logits += int64_t(blockIdx.x) * experts;
    for (int j = threadIdx.x; j < experts; j += threads) {
        const float value = route_score(logits[j]);
        score[j] = value;
        choice[j] = value + bias[j];
    }
    __syncthreads();
    if (threadIdx.x != 0) return;
    int best[topk];
    int count = 0;
    for (int j = 0; j < experts; ++j) {
        int slot = count < topk ? count : topk - 1;
        if (count == topk && !(choice[j] > choice[best[slot]])) continue;
        while (slot > 0 && choice[j] > choice[best[slot - 1]]) {
            best[slot] = best[slot - 1];
            --slot;
        }
        best[slot] = j;
        if (count < topk) ++count;
    }
    float tot = 0.f;
    for (int s = 0; s < topk; ++s) tot += score[best[s]];
    const int64_t base = int64_t(blockIdx.x) * topk;
    for (int s = 0; s < topk; ++s) {
        ids[base + s] = best[s];
        w[base + s] = (score[best[s]] / (tot + 1e-20f)) * 1.5f;
    }
}

// No n argument: n * 1152 must fill whole blocks (P14 n is always even).
extern "C" __global__ __launch_bounds__(256) void p14_swiglu(const float* a, const float* b, bf16* y) {
    const int64_t i = int64_t(blockIdx.x) * threads + threadIdx.x;
    const float hi = a[i], up = b[i];
    const float v = hi > 10.f ? 10.f : hi;
    const float u = up < -10.f ? -10.f : (up > 10.f ? 10.f : up);
    y[i] = narrow((v / (1.f + expf(-v))) * u);
}

// n * 5120 always fills whole blocks.
extern "C" __global__ __launch_bounds__(256) void p14_add(float* routed, const float* shared) {
    const int64_t i = int64_t(blockIdx.x) * threads + threadIdx.x;
    routed[i] += shared[i];
}

extern "C" __global__ __launch_bounds__(256) void p14_quant(const bf16* x, uint8_t* codes, uint8_t* scales, int d) {
    const int j = threadIdx.x, half = d / 2;
    if (j >= half) return;  // Both live widths contain only whole wave32s.
    const bool e4 = d == head;
    const int width = e4 ? 16 : 32;
    const int64_t row = blockIdx.x;
    x += row*d;
    const float lo = widen(x[j]), hi = widen(x[half + j]);
    const float minmax = e4 ? 6.f * 0x1p-9f : 6.f * 0x1p-126f;
    const float mlo = __fdiv_rn(fmaxf(group_max(fabsf(lo), width), minmax), 6.f);
    const float mhi = __fdiv_rn(fmaxf(group_max(fabsf(hi), width), minmax), 6.f);
    const unsigned clo = e4 ? e4m3_pos(mlo) : pow2_ceil_exp(mlo);
    const unsigned chi = e4 ? e4m3_pos(mhi) : pow2_ceil_exp(mhi);
    const float slo = e4 ? e4m3_decode(clo) : __uint_as_float(clo << 23);
    const float shi = e4 ? e4m3_decode(chi) : __uint_as_float(chi << 23);
    codes[row*half + j] = e2m1(__fdiv_rn(lo, slo)) | (e2m1(__fdiv_rn(hi, shi)) << 4);
    if (j % width == 0) {
        scales[row*(d/width) + j/width] = clo;
        scales[row*(d/width) + (half + j)/width] = chi;
    }
}

extern "C" __global__ __launch_bounds__(256) void p14_widen(const int32_t* idx, int64_t* out) {
    const int64_t base = int64_t(blockIdx.x) * 512;
    for (int j = threadIdx.x; j < 512; j += threads) out[base + j] = idx[base + j];
}

extern "C" __global__ __launch_bounds__(256) void p14_join(const bf16* x, bf16* y, int group) {
    const int64_t row = blockIdx.x;
    for (int j = threadIdx.x; j < group_out; j += threads)
        y[row*(groups*group_out) + group*group_out + j] = x[row*group_out + j];
}

extern "C" __global__ __launch_bounds__(256) void p14_slice(const bf16* x, bf16* y, int group) {
    const int64_t row = blockIdx.x;
    for (int j = threadIdx.x; j < group_in; j += threads)
        y[row*group_in + j] = x[row*(groups*group_in) + group*group_in + j];
}