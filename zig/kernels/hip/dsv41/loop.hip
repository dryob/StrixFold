/* R5-A loop adapter kernels. A/B and gates are FP32 (loop.zig); activations are BF16 unless noted.
 * A projections and RMS use fixed FP32 trees (see loop_ref.zig); B projections fold in rank order.
 * The kit builds with -ffp-contract=off and -fno-fast-math. No wave-size-dependent reductions. */
#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <stdint.h>
#include "abi.h"

static constexpr int block = TF_DS_LOOP_BLOCK;
static constexpr int lora_rank = TF_DS_LOOP_LORA_RANK;
static constexpr int entry_rank = TF_DS_LOOP_ENTRY_RANK;
static constexpr float rms_eps = 1e-6f;
// Logical partition counts are part of the FP32 reduction order, not launch parameters.
static constexpr int row_partitions = 256;
static constexpr int entry_partitions = 32;

static __device__ inline float from_bf16(uint16_t bits) {
    return __uint_as_float(uint32_t(bits) << 16);
}

static __device__ inline uint16_t to_bf16(float value) {
    return __builtin_bit_cast(uint16_t, __float2bfloat16(value));
}

static __device__ inline float activation(uint16_t x) { return from_bf16(x); }
static __device__ inline float activation(float x) { return x; }

// LDS is [partition][column]. Fold low + high at each level; physical
// threads only schedule those fixed pairs. The first Width entries hold the result.
template <int Width, int Partitions>
static __device__ void sum_tree(float* sums) {
    const int t = threadIdx.x, threads = blockDim.x;
    __syncthreads();
    #pragma unroll
    for (int stride = Width * Partitions / 2; stride >= Width; stride /= 2) {
        for (int i = t; i < stride; i += threads) sums[i] += sums[i + stride];
        __syncthreads();
    }
}

// One logical slot owns all 16 columns for LoRA, or a float4 for entry.
// Keeping each slot's interval of A columns contiguous enables vector loads.
template <int Rank, int Partitions, int Columns, typename X>
static __device__ void project_a(const X* x, const float* a, int32_t k, float* sums) {
    constexpr int vec = 4;
    static_assert(Columns % vec == 0 && Rank % Columns == 0, "A slots must fill float4s");
    constexpr int slots_per_partition = Rank / Columns;
    constexpr int slots = Partitions * slots_per_partition;
    const int t = threadIdx.x, threads = blockDim.x;
    for (int slot = t; slot < slots; slot += threads) {
        const int partition = slot / slots_per_partition;
        const int col = slot % slots_per_partition * Columns;
        float4 acc[Columns / vec] = {};
        for (int i = partition; i < k; i += Partitions) {
            const float v = activation(x[i]);
            #pragma unroll
            for (int r = 0; r < Columns / vec; ++r) {
                float4 weight;
                // A comes from a device allocation, including a float4-aligned group offset.
                const auto* src = a + int64_t(i) * Rank + col + r * vec;
                __builtin_memcpy(&weight, __builtin_assume_aligned(src, alignof(float4)), sizeof(weight));
                acc[r].x += v * weight.x;
                acc[r].y += v * weight.y;
                acc[r].z += v * weight.z;
                acc[r].w += v * weight.w;
            }
        }
        #pragma unroll
        for (int r = 0; r < Columns / vec; ++r) {
            auto* dst = sums + slot * Columns + r * vec;
            __builtin_memcpy(__builtin_assume_aligned(dst, alignof(float4)), &acc[r], sizeof(float4));
        }
    }
    sum_tree<Rank, Partitions>(sums);
}

template <int Rank>
static __device__ float project(const float* mid, const float* b, int32_t width, int32_t col) {
    float sum = 0.0f;
    for (int r = 0; r < Rank; ++r) sum += mid[r] * b[int64_t(r) * width + col];
    return sum;
}

static __device__ void lora_row(const uint16_t* x, const float* a, const float* b,
                                void* y, int32_t k, int32_t n, float scale, int32_t output_f32) {
    alignas(float4) __shared__ float mid[row_partitions * lora_rank];
    project_a<lora_rank, row_partitions, lora_rank>(x, a, k, mid);
    for (int j = threadIdx.x; j < n; j += blockDim.x) {
        const float delta = project<lora_rank>(mid, b, n, j) * scale;
        if (delta == 0.0f) continue; // preserve even -0 and NaN payloads in the base
        if (output_f32) {
            static_cast<float*>(y)[j] += delta;
        } else {
            auto* bits = static_cast<uint16_t*>(y) + j;
            *bits = to_bf16(from_bf16(*bits) + delta);
        }
    }
}

template <bool Grouped>
static __device__ void lora(tf_ds_loop_lora_args p) {
    if (p.scale == 0.0f) return;
    const int64_t row = blockIdx.x;
    const int64_t group = Grouped ? row % p.groups : 0;
    const auto bytes = p.output_f32 ? sizeof(float) : sizeof(uint16_t);
    lora_row(reinterpret_cast<const uint16_t*>(p.x) + row * p.ldx,
             reinterpret_cast<const float*>(p.a) + group * p.k * lora_rank,
             reinterpret_cast<const float*>(p.b) + group * lora_rank * p.n,
             reinterpret_cast<uint8_t*>(p.y) + row * p.ldy * bytes, p.k, p.n, p.scale, p.output_f32);
}

extern "C" __global__ void __launch_bounds__(block) tf_ds_lora_add(tf_ds_loop_lora_args p) {
    lora<false>(p);
}

// One block per (token, local group), flattened token first.
extern "C" __global__ void __launch_bounds__(block) tf_ds_lora_wo_a(tf_ds_loop_lora_args p) {
    lora<true>(p);
}

static __device__ inline float rms(float sum, int32_t dim) {
    return sqrtf(sum / float(dim) + rms_eps);
}

extern "C" __global__ void __launch_bounds__(block) tf_ds_loop_entry(tf_ds_loop_entry_args p) {
    const int t = threadIdx.x, threads = blockDim.x;
    const int32_t d = p.dim;
    const int64_t row = blockIdx.x;
    const int64_t gate = (row % p.hc) * d;
    const auto* anchor = reinterpret_cast<const uint16_t*>(p.anchor) + row * d;
    const auto* state = reinterpret_cast<const uint16_t*>(p.state) + row * d;
    const auto* gs = reinterpret_cast<const float*>(p.gs) + gate;
    const auto* gm = reinterpret_cast<const float*>(p.gm) + gate;
    const auto* a = reinterpret_cast<const float*>(p.a);
    const auto* b = reinterpret_cast<const float*>(p.b);
    auto* out = reinterpret_cast<uint16_t*>(p.out) + row * d;

    __shared__ float anchor_rms, state_rms, state_scale;
    __shared__ float sums[2 * row_partitions];
    __shared__ float pair[2 * TF_DS_LOOP_MAX_DIM];
    alignas(float4) __shared__ float mid[entry_partitions * entry_rank];

    bool active = false;
    for (int j = t; j < d && !active; j += threads) active = gs[j] != 0.0f || gm[j] != 0.0f;
    if (!__syncthreads_or(active)) {
        for (int j = t; j < d; j += threads) out[j] = anchor[j];
        return;
    }
    for (int part = t; part < row_partitions; part += threads) {
        float a2 = 0.0f, s2 = 0.0f;
        for (int j = part; j < d; j += row_partitions) {
            const float av = from_bf16(anchor[j]), sv = from_bf16(state[j]);
            a2 += av * av;
            s2 += sv * sv;
        }
        sums[2 * part] = a2;
        sums[2 * part + 1] = s2;
    }
    sum_tree<2, row_partitions>(sums);
    if (t == 0) {
        anchor_rms = rms(sums[0], d);
        state_rms = rms(sums[1], d);
    }
    __syncthreads();
    for (int part = t; part < row_partitions; part += threads) {
        float sum = 0.0f;
        for (int j = part; j < d; j += row_partitions) {
            const float v = from_bf16(state[j]) / state_rms;
            pair[j] = v;
            pair[d + j] = from_bf16(anchor[j]) / anchor_rms;
            sum += v * v;
        }
        sums[part] = sum;
    }
    sum_tree<1, row_partitions>(sums);
    if (t == 0) state_scale = anchor_rms / rms(sums[0], d);
    project_a<entry_rank, entry_partitions, 8>(pair, a, 2 * d, mid);
    for (int j = t; j < d; j += threads) {
        if (gs[j] == 0.0f && gm[j] == 0.0f) {
            out[j] = anchor[j];
        } else {
            const float av = from_bf16(anchor[j]);
            const float delta = project<entry_rank>(mid, b, d, j);
            out[j] = to_bf16(av + tanhf(gs[j]) * (pair[j] * state_scale - av) + gm[j] * delta);
        }
    }
}

static __device__ inline float contrast(float base, float ref, float omega) {
    return base + omega * (base - ref);
}

extern "C" __global__ void __launch_bounds__(block) tf_ds_loop_cd(tf_ds_loop_cd_args p) {
    const int t = threadIdx.x, threads = blockDim.x;
    const int64_t offset = int64_t(blockIdx.x) * p.dim;
    const auto* base = reinterpret_cast<const uint16_t*>(p.final) + offset;
    const auto* ref = reinterpret_cast<const uint16_t*>(p.ref) + offset;
    auto* out = reinterpret_cast<uint16_t*>(p.out) + offset;
    if (p.omega == 0.0f) {
        for (int j = t; j < p.dim; j += threads) out[j] = base[j];
        return;
    }
    __shared__ float scale;
    __shared__ float sums[2 * row_partitions];
    for (int part = t; part < row_partitions; part += threads) {
        float base_sum = 0.0f, pushed_sum = 0.0f;
        for (int j = part; j < p.dim; j += row_partitions) {
            const float f = from_bf16(base[j]);
            const float v = contrast(f, from_bf16(ref[j]), p.omega);
            base_sum += f * f;
            pushed_sum += v * v;
        }
        sums[2 * part] = base_sum;
        sums[2 * part + 1] = pushed_sum;
    }
    sum_tree<2, row_partitions>(sums);
    if (t == 0) scale = rms(sums[0], p.dim) / rms(sums[1], p.dim);
    __syncthreads();
    for (int j = t; j < p.dim; j += threads) {
        out[j] = to_bf16(contrast(from_bf16(base[j]), from_bf16(ref[j]), p.omega) * scale);
    }
}
