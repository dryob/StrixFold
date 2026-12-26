// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Mikehutu. Derived from https://github.com/Mikehutu/Looped-DeepSeek-v4.1-Flash-2x-DGX-Sparks
// at 6b2e86ceb6fc0c9afe85043a0b23d76cc61d9507 (patches 0069, 0074, 0075).
// CUDA -> HIP: raw BF16 RNE and wave32 shuffles, with the donor launch shapes.
// Build outside the stock kit:
// hipcc --offload-arch=gfx1151 --offload-device-only --no-gpu-bundle-output -O3 -std=c++20
//       -fno-gpu-rdc -mno-wavefrontsize64 -ffp-contract=off -fno-fast-math -fdenormal-fp-math=ieee
//       -D__HIP_PLATFORM_AMD__ loop.hip -o loop-gfx1151.hsaco
#include <hip/hip_runtime.h>
#include <stdint.h>

using Bf16 = uint16_t;
struct alignas(4) __attribute__((may_alias)) Bf16Pair { Bf16 x, y; };
struct alignas(8) __attribute__((may_alias)) F32Pair { float x, y; };
struct alignas(16) __attribute__((may_alias)) F32Quad { float x, y, z, w; };

static __device__ __forceinline__ float widen(Bf16 v) {
    return __builtin_bit_cast(float, uint32_t(v) << 16);  // bitcast-ok: scalar BF16 bits shifted into a u32, then cast to fp32
}

static __device__ __forceinline__ Bf16 round_bf16(float v) {
    const uint32_t bits = __builtin_bit_cast(uint32_t, v);  // bitcast-ok: scalar fp32 to u32 before BF16 rounding
    // CUDA cvt.rn.bf16.f32 canonicalizes NaN.
    if ((bits & 0x7fffffffu) > 0x7f800000u) return 0x7fffu;
    return Bf16((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
}
// ---- Recurrent-depth loop kernels (sushi-dsv41-loop-v1 / dsv41_loop math_ops.py parity) ----

static __device__ __forceinline__ float tf_ds_block_reduce_sum(float v) {
    __shared__ float smem[32];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    for (int o = 16; o > 0; o >>= 1) v += __shfl_down(v, o, 32);
    if (lane == 0) smem[warp] = v;
    __syncthreads();
    const int nwarps = (blockDim.x + 31) >> 5;
    float total = (threadIdx.x < nwarps) ? smem[threadIdx.x] : 0.0f;
    if (warp == 0) {
        for (int o = 16; o > 0; o >>= 1) total += __shfl_down(total, o, 32);
        if (lane == 0) smem[0] = total;
    }
    __syncthreads();
    const float res = smem[0];
    __syncthreads();
    return res;
}

// WorkspaceEntry prep: for each (token, hc_stream) row i of length D:
//   rms_af = sqrt(mean(af^2) + eps), rms_sf = sqrt(mean(sf^2) + eps)
//   ns = sf / rms_sf, na = af / rms_af
//   pair[i, 0..D) = ns, pair[i, D..2D) = na
//   s_hat[i, 0..D) = ns * (rms_af / sqrt(mean(ns^2) + eps))
// Launch: grid = N (R * hc), block = 256.
// Fast register-cached path for D == 5120 (5120 / 256 = 20 floats/thread) eliminates 2nd/3rd DRAM reads while
// preserving the exact same summation stride order (d = threadIdx.x; d < D; d += blockDim.x).
extern "C" __global__ void __launch_bounds__(256) tf_ds_loop_workspace_entry_prep_v1(
    const Bf16* __restrict__ anchor,
    const Bf16* __restrict__ s,
    float* __restrict__ pair,
    float* __restrict__ s_hat,
    int D, float eps) {
    const long long row = blockIdx.x;
    const Bf16* a_row = anchor + row * D;
    const Bf16* s_row = s + row * D;
    float* p_row = pair + row * (2LL * D);
    float* sh_row = s_hat + row * D;

    const float inv_d = 1.0f / (float)D;
    if (D == 5120 && blockDim.x == 256) {
        float af_reg[20];
        float sf_reg[20];
        float sum_a2 = 0.0f;
        float sum_s2 = 0.0f;
        #pragma unroll
        for (int k = 0; k < 20; ++k) {
            const int d = threadIdx.x + k * 256;
            const float af = widen(a_row[d]);
            const float sf = widen(s_row[d]);
            af_reg[k] = af;
            sf_reg[k] = sf;
            sum_a2 += af * af;
            sum_s2 += sf * sf;
        }
        const float rms_af = sqrtf(tf_ds_block_reduce_sum(sum_a2) * inv_d + eps);
        const float rms_sf = sqrtf(tf_ds_block_reduce_sum(sum_s2) * inv_d + eps);
        const float inv_rms_af = 1.0f / rms_af;
        const float inv_rms_sf = 1.0f / rms_sf;

        float sum_ns2 = 0.0f;
        #pragma unroll
        for (int k = 0; k < 20; ++k) {
            const int d = threadIdx.x + k * 256;
            const float ns = sf_reg[k] * inv_rms_sf;
            const float na = af_reg[k] * inv_rms_af;
            sf_reg[k] = ns;
            p_row[d] = ns;
            p_row[5120 + d] = na;
            sum_ns2 += ns * ns;
        }
        const float rms_ns = sqrtf(tf_ds_block_reduce_sum(sum_ns2) * inv_d + eps);
        const float ratio = rms_af / rms_ns;
        #pragma unroll
        for (int k = 0; k < 20; ++k) {
            const int d = threadIdx.x + k * 256;
            sh_row[d] = sf_reg[k] * ratio;
        }
        return;
    }

    float sum_a2 = 0.0f;
    float sum_s2 = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        const float af = widen(a_row[d]);
        const float sf = widen(s_row[d]);
        sum_a2 += af * af;
        sum_s2 += sf * sf;
    }
    const float rms_af = sqrtf(tf_ds_block_reduce_sum(sum_a2) * inv_d + eps);
    const float rms_sf = sqrtf(tf_ds_block_reduce_sum(sum_s2) * inv_d + eps);
    const float inv_rms_af = 1.0f / rms_af;
    const float inv_rms_sf = 1.0f / rms_sf;

    float sum_ns2 = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        const float af = widen(a_row[d]);
        const float sf = widen(s_row[d]);
        const float ns = sf * inv_rms_sf;
        const float na = af * inv_rms_af;
        p_row[d] = ns;
        p_row[D + d] = na;
        sum_ns2 += ns * ns;
    }
    const float rms_ns = sqrtf(tf_ds_block_reduce_sum(sum_ns2) * inv_d + eps);
    const float ratio = rms_af / rms_ns;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        sh_row[d] = p_row[d] * ratio;
    }
}

// WorkspaceEntry mix: out[r, h, d] = bf16(af + tanh(gs[h, d]) * (s_hat - af) + gm[h, d] * delta).
// Vectorized 2-element path when hcD is even and pointers are 8-byte aligned (always true for D=5120).
extern "C" __global__ void __launch_bounds__(256) tf_ds_loop_workspace_entry_mix_v1(const Bf16* __restrict__ anchor,
                                                            const float* __restrict__ s_hat,
                                                            const float* __restrict__ delta,
                                                            const float* __restrict__ gs,
                                                            const float* __restrict__ gm,
                                                            Bf16* __restrict__ out,
                                                            long long rows, int hc, int D) {
    const long long hcD = (long long)hc * D;
    if ((hcD & 1LL) == 0 &&
        ((((uintptr_t)anchor | (uintptr_t)out) & 3u) == 0) &&
        ((((uintptr_t)s_hat | (uintptr_t)delta | (uintptr_t)gs | (uintptr_t)gm) & 7u) == 0)) {
        const long long hcD2 = hcD >> 1;
        const long long total2 = rows * hcD2;
        const Bf16Pair* a2 = (const Bf16Pair*)anchor;
        const F32Pair* sh2 = (const F32Pair*)s_hat;
        const F32Pair* dl2 = (const F32Pair*)delta;
        const F32Pair* gs2 = (const F32Pair*)gs;
        const F32Pair* gm2 = (const F32Pair*)gm;
        Bf16Pair* o2 = (Bf16Pair*)out;
        for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < total2;
             i += (long long)gridDim.x * blockDim.x) {
            const long long hd_idx = i % hcD2;
            const Bf16Pair av = a2[i];
            const F32Pair shv = sh2[i];
            const F32Pair dlv = dl2[i];
            const F32Pair gsv = gs2[hd_idx];
            const F32Pair gmv = gm2[hd_idx];
            const float af0 = widen(av.x);
            const float af1 = widen(av.y);
            const float v0 = af0 + tanhf(gsv.x) * (shv.x - af0) + gmv.x * dlv.x;
            const float v1 = af1 + tanhf(gsv.y) * (shv.y - af1) + gmv.y * dlv.y;
            o2[i] = Bf16Pair{round_bf16(v0), round_bf16(v1)};
        }
        return;
    }
    const long long total = rows * hcD;
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < total;
         i += (long long)gridDim.x * blockDim.x) {
        const long long hd_idx = i % hcD;
        const float af = widen(anchor[i]);
        const float v = af + tanhf(gs[hd_idx]) * (s_hat[i] - af) + gm[hd_idx] * delta[i];
        out[i] = round_bf16(v);
    }
}

// LoopCD-Hidden (arXiv:2610.02185): per (token, hc_stream) row i of length D:
//   pushed = mf + omega * (mf - rf)
//   out = bf16(pushed * (rms(mf) / rms(pushed)))
// Launch: grid = N (R * hc), block = 256.
// Register-cached path for D == 5120 avoids re-reading final_s/ref_s on pass 2 while preserving exact order.
extern "C" __global__ void __launch_bounds__(256) tf_ds_loop_cd_v1(const Bf16* __restrict__ final_s,
                                                                       const Bf16* __restrict__ ref_s,
                                                                       Bf16* __restrict__ out,
                                                                       int D, float omega, float eps) {
    const long long row = blockIdx.x;
    const Bf16* m_row = final_s + row * D;
    const Bf16* r_row = ref_s + row * D;
    Bf16* o_row = out + row * D;

    const float inv_d = 1.0f / (float)D;
    if (D == 5120 && blockDim.x == 256) {
        float p_reg[20];
        float sum_m2 = 0.0f;
        float sum_p2 = 0.0f;
        #pragma unroll
        for (int k = 0; k < 20; ++k) {
            const int d = threadIdx.x + k * 256;
            const float mf = widen(m_row[d]);
            const float rf = widen(r_row[d]);
            const float pushed = mf + omega * (mf - rf);
            p_reg[k] = pushed;
            sum_m2 += mf * mf;
            sum_p2 += pushed * pushed;
        }
        const float rms_m = sqrtf(tf_ds_block_reduce_sum(sum_m2) * inv_d + eps);
        const float rms_p = sqrtf(tf_ds_block_reduce_sum(sum_p2) * inv_d + eps);
        const float scale = rms_m / rms_p;
        #pragma unroll
        for (int k = 0; k < 20; ++k) {
            const int d = threadIdx.x + k * 256;
            o_row[d] = round_bf16(p_reg[k] * scale);
        }
        return;
    }

    float sum_m2 = 0.0f;
    float sum_p2 = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        const float mf = widen(m_row[d]);
        const float rf = widen(r_row[d]);
        const float pushed = mf + omega * (mf - rf);
        sum_m2 += mf * mf;
        sum_p2 += pushed * pushed;
    }
    const float rms_m = sqrtf(tf_ds_block_reduce_sum(sum_m2) * inv_d + eps);
    const float rms_p = sqrtf(tf_ds_block_reduce_sum(sum_p2) * inv_d + eps);
    const float scale = rms_m / rms_p;

    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        const float mf = widen(m_row[d]);
        const float rf = widen(r_row[d]);
        const float pushed = mf + omega * (mf - rf);
        o_row[d] = round_bf16(pushed * scale);
    }
}

// Strided bf16 [rows, cols] (stride src_ld elements) -> contiguous fp32 [rows, cols].
extern "C" __global__ void __launch_bounds__(256) tf_ds_loop_bf16_to_f32_strided_v1(const Bf16* __restrict__ src,
                                                            long long src_ld,
                                                            float* __restrict__ dst,
                                                            int rows, int cols) {
    const long long total = (long long)rows * cols;
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < total;
         i += (long long)gridDim.x * blockDim.x) {
        const long long r = i / cols;
        const long long c = i % cols;
        dst[i] = widen(src[r * src_ld + c]);
    }
}

// Add fp32 LoRA delta [rows, cols] (already multiplied by lora_scale) into bf16 dst [rows, cols] (stride dst_ld):
// matches PyTorch `out += (z * scale).to(bf16)` bit-for-bit (rounds delta to bf16 before bf16 addition).
extern "C" __global__ void __launch_bounds__(256) tf_ds_loop_lora_add_bf16_v1(Bf16* __restrict__ dst,
                                                      long long dst_ld,
                                                      const float* __restrict__ delta,
                                                      int rows, int cols) {
    const long long total = (long long)rows * cols;
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < total;
         i += (long long)gridDim.x * blockDim.x) {
        const long long r = i / cols;
        const long long c = i % cols;
        const Bf16 d_bf = round_bf16(delta[i]);
        dst[r * dst_ld + c] = round_bf16(widen(dst[r * dst_ld + c]) + widen(d_bf));
    }
}

// Add fp32 src into fp32 dst in place: dst[i] += src[i] (float4 vectorized when 16B aligned).
extern "C" __global__ void __launch_bounds__(256) tf_ds_loop_add_f32_v1(float* __restrict__ dst, const float* __restrict__ src,
                                                unsigned long long count) {
    if ((count & 3ull) == 0 && ((((uintptr_t)dst | (uintptr_t)src) & 15u) == 0)) {
        const unsigned long long n4 = count >> 2;
        F32Quad* d4 = (F32Quad*)dst;
        const F32Quad* s4 = (const F32Quad*)src;
        for (unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x; i < n4;
             i += (unsigned long long)gridDim.x * blockDim.x) {
            F32Quad dv = d4[i];
            const F32Quad sv = s4[i];
            dv.x += sv.x;
            dv.y += sv.y;
            dv.z += sv.z;
            dv.w += sv.w;
            d4[i] = dv;
        }
        return;
    }
    for (unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x; i < count;
         i += (unsigned long long)gridDim.x * blockDim.x) {
        dst[i] += src[i];
    }
}

// Unfused shared-expert SwiGLU with swiglu_limit (matching exl3_mlx/moe.py & exl3_experts ACT_F32=1):
//   g = float(gate[i]), u = float(up[i])
//   if limit > 0: g = min(g, limit); u = clamp(u, -limit, limit)
//   out[i] = bf16((g / (1 + exp(-g))) * u)
// Vectorized bf162 path when even and 4B aligned.
extern "C" __global__ void __launch_bounds__(256) tf_ds_loop_swiglu_limit_v1(const Bf16* __restrict__ gate,
                                                     const Bf16* __restrict__ up,
                                                     Bf16* __restrict__ out,
                                                     unsigned long long count, float limit) {
    if ((count & 1ull) == 0 && ((((uintptr_t)gate | (uintptr_t)up | (uintptr_t)out) & 3u) == 0)) {
        const unsigned long long n2 = count >> 1;
        const Bf16Pair* g2 = (const Bf16Pair*)gate;
        const Bf16Pair* u2 = (const Bf16Pair*)up;
        Bf16Pair* o2 = (Bf16Pair*)out;
        for (unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x; i < n2;
             i += (unsigned long long)gridDim.x * blockDim.x) {
            const Bf16Pair gv = g2[i];
            const Bf16Pair uv = u2[i];
            float gx = widen(gv.x), gy = widen(gv.y);
            float ux = widen(uv.x), uy = widen(uv.y);
            if (limit > 0.0f) {
                gx = fminf(gx, limit);
                gy = fminf(gy, limit);
                ux = fminf(fmaxf(ux, -limit), limit);
                uy = fminf(fmaxf(uy, -limit), limit);
            }
            const Bf16 ox = round_bf16((gx / (1.0f + expf(-gx))) * ux);
            const Bf16 oy = round_bf16((gy / (1.0f + expf(-gy))) * uy);
            o2[i] = Bf16Pair{ox, oy};
        }
        return;
    }
    for (unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x; i < count;
         i += (unsigned long long)gridDim.x * blockDim.x) {
        float g = widen(gate[i]);
        float u = widen(up[i]);
        if (limit > 0.0f) {
            g = fminf(g, limit);
            u = fminf(fmaxf(u, -limit), limit);
        }
        out[i] = round_bf16((g / (1.0f + expf(-g))) * u);
    }
}

// Zero one slot column (the shared expert slot) of MoE routing weights [rows, slots] so routed experts run alone.
extern "C" __global__ void __launch_bounds__(256) tf_ds_loop_zero_slot_wt_v1(float* __restrict__ wts, int rows, int slots, int slot_idx) {
    for (int r = (int)(blockIdx.x * blockDim.x + threadIdx.x); r < rows; r += (int)(gridDim.x * blockDim.x)) {
        wts[(long long)r * slots + slot_idx] = 0.0f;
    }
}

// Drop one slot column (the shared expert slot) on LoRA layers: sets pick = -1 and wts = 0.0 so decode_prep and
// grouped_cp_kernel (with store_y=0) completely skip loading and computing the shared expert's EXL3 weights.
extern "C" __global__ void __launch_bounds__(256) tf_ds_loop_drop_slot_v1(int* __restrict__ pick, float* __restrict__ wts,
                                                  int rows, int slots, int slot_idx) {
    for (int r = (int)(blockIdx.x * blockDim.x + threadIdx.x); r < rows; r += (int)(gridDim.x * blockDim.x)) {
        const long long idx = (long long)r * slots + slot_idx;
        pick[idx] = -1;
        wts[idx] = 0.0f;
    }
}

// Fused rank-16 BF16 LoRA B-projection + optional FP32 residual accumulate:
//   dst[m, col] += (src ? src[m, col] : 0.0f) + sum_{k=0..15} float(mid[m, k]) * float(b[k, col])
// Requires rows <= 64, r == 16. Grid = ceil(cols / 128), Block = 128.
// Cooperatively caches mid[rows, 16] (<= 2 KiB) in shared memory and keeps b[16, col] in 16 registers per thread,
// replacing both the K=16 cuBLAS GEMM launch and the separate tf_ds_add_f32_kernel round-trip over d_out.
extern "C" __global__ void __launch_bounds__(128)
tf_ds_loop_lora_r16_add2_f32_v1(const Bf16* __restrict__ mid,
                               const Bf16* __restrict__ b,
                               const float* __restrict__ src,
                               float* __restrict__ dst,
                               int rows, int cols) {
    __shared__ float smid[64][16];
    const int total_mid = rows * 16;
    for (int idx = (int)threadIdx.x; idx < total_mid; idx += 128) {
        smid[idx >> 4][idx & 15] = widen(mid[idx]);
    }
    __syncthreads();

    const int col = (int)blockIdx.x * 128 + (int)threadIdx.x;
    if (col >= cols) return;

    float wb[16];
    #pragma unroll
    for (int k = 0; k < 16; ++k) {
        wb[k] = widen(b[(long long)k * cols + col]);
    }

    for (int m = 0; m < rows; ++m) {
        float acc = src ? src[(long long)m * cols + col] : 0.0f;
        #pragma unroll
        for (int k = 0; k < 16; ++k) {
            acc = fmaf(smid[m][k], wb[k], acc);
        }
        dst[(long long)m * cols + col] += acc;
    }
}

// Fused dual rank-16 BF16 LoRA B-projections from concatenated mid [rows, 32] (stride 32):
//   out0[m, c0] = bf16(float(out0[m, c0]) + sum_{k=0..15} float(mid[m, k])      * float(b0[k, c0]))
//   out1[m, c1] = bf16(float(out1[m, c1]) + sum_{k=0..15} float(mid[m, 16 + k]) * float(b1[k, c1]))
// Requires rows <= 64, r == 16. Grid = n_blk0 + ceil(cols1 / 128), Block = 128.
extern "C" __global__ void __launch_bounds__(128)
tf_ds_loop_lora_r16_dual_bf16_v1(const Bf16* __restrict__ mid,
                                const Bf16* __restrict__ b0,
                                Bf16* __restrict__ out0, int cols0,
                                const Bf16* __restrict__ b1,
                                Bf16* __restrict__ out1, int cols1,
                                int rows, int n_blk0) {
    __shared__ float smid[64][16];
    const bool is_second = ((int)blockIdx.x >= n_blk0);
    const int mid_col_off = is_second ? 16 : 0;
    const int total_mid = rows * 16;
    for (int idx = (int)threadIdx.x; idx < total_mid; idx += 128) {
        const int r = idx >> 4;
        const int k = idx & 15;
        smid[r][k] = widen(mid[r * 32 + mid_col_off + k]);
    }
    __syncthreads();

    const int cols = is_second ? cols1 : cols0;
    const int blk = is_second ? ((int)blockIdx.x - n_blk0) : (int)blockIdx.x;
    const int col = blk * 128 + (int)threadIdx.x;
    if (col >= cols) return;

    const Bf16* b_ptr = is_second ? b1 : b0;
    Bf16* o_ptr = is_second ? out1 : out0;

    float wb[16];
    #pragma unroll
    for (int k = 0; k < 16; ++k) {
        wb[k] = widen(b_ptr[(long long)k * cols + col]);
    }

    for (int m = 0; m < rows; ++m) {
        Bf16* dst_elem = o_ptr + (long long)m * cols + col;
        float acc = widen(*dst_elem);
        #pragma unroll
        for (int k = 0; k < 16; ++k) {
            acc = fmaf(smid[m][k], wb[k], acc);
        }
        *dst_elem = round_bf16(acc);
    }
}
