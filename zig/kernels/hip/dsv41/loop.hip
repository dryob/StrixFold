/* R5-A loop adapter kernels. A/B and gates are FP32 (loop.zig); activations are BF16 unless noted.
 * Each dot/RMS folds its terms in ascending index order, without contraction, as in loop_ref.zig.
 * The kit builds with -ffp-contract=off and -fno-fast-math. No wave-size-dependent reductions. */
#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <stdint.h>
#include "abi.h"

static constexpr int block = TF_DS_LOOP_BLOCK;
static constexpr int lora_rank = TF_DS_LOOP_LORA_RANK;
static constexpr int entry_rank = TF_DS_LOOP_ENTRY_RANK;
static constexpr float rms_eps = 1e-6f;

static __device__ inline float from_bf16(uint16_t bits) {
    return __uint_as_float(uint32_t(bits) << 16);
}

static __device__ inline uint16_t to_bf16(float value) {
    return __builtin_bit_cast(uint16_t, __float2bfloat16(value));
}

template <int Rank>
static __device__ float project(const float* mid, const float* b, int32_t width, int32_t col) {
    float sum = 0.0f;
    for (int r = 0; r < Rank; ++r) sum += mid[r] * b[int64_t(r) * width + col];
    return sum;
}

static __device__ void lora_row(const uint16_t* x, const float* a, const float* b,
                                void* y, int32_t k, int32_t n, float scale, int32_t output_f32) {
    __shared__ float mid[lora_rank];
    const int thread = threadIdx.x;
    if (thread < lora_rank) {
        float sum = 0.0f;
        for (int i = 0; i < k; ++i) sum += from_bf16(x[i]) * a[int64_t(i) * lora_rank + thread];
        mid[thread] = sum;
    }
    __syncthreads();
    for (int j = thread; j < n; j += block) {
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
    const int t = threadIdx.x;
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

    __shared__ bool active;
    __shared__ float anchor_rms, state_rms, state_scale;
    __shared__ float pair[2 * TF_DS_LOOP_MAX_DIM];
    __shared__ float mid[entry_rank];
    if (t == 0) {
        active = false;
        for (int j = 0; j < d; ++j) {
            if (gs[j] != 0.0f || gm[j] != 0.0f) {
                active = true;
                break;
            }
        }
    }
    __syncthreads();
    if (!active) {
        for (int j = t; j < d; j += block) out[j] = anchor[j];
        return;
    }
    if (t == 0 || t == 1) {
        const auto* x = t == 0 ? anchor : state;
        float sum = 0.0f;
        for (int j = 0; j < d; ++j) {
            const float v = from_bf16(x[j]);
            sum += v * v;
        }
        if (t == 0) anchor_rms = rms(sum, d);
        else state_rms = rms(sum, d);
    }
    __syncthreads();
    for (int j = t; j < d; j += block) {
        pair[j] = from_bf16(state[j]) / state_rms;
        pair[d + j] = from_bf16(anchor[j]) / anchor_rms;
    }
    __syncthreads();
    if (t == 0) {
        float sum = 0.0f;
        for (int j = 0; j < d; ++j) sum += pair[j] * pair[j];
        state_scale = anchor_rms / rms(sum, d);
    }
    if (t < entry_rank) {
        float sum = 0.0f;
        for (int j = 0; j < 2 * d; ++j) sum += pair[j] * a[int64_t(j) * entry_rank + t];
        mid[t] = sum;
    }
    __syncthreads();
    for (int j = t; j < d; j += block) {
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
    const int t = threadIdx.x;
    const int64_t offset = int64_t(blockIdx.x) * p.dim;
    const auto* base = reinterpret_cast<const uint16_t*>(p.final) + offset;
    const auto* ref = reinterpret_cast<const uint16_t*>(p.ref) + offset;
    auto* out = reinterpret_cast<uint16_t*>(p.out) + offset;
    if (p.omega == 0.0f) {
        for (int j = t; j < p.dim; j += block) out[j] = base[j];
        return;
    }
    __shared__ float scale;
    if (t == 0) {
        float base_sum = 0.0f, pushed_sum = 0.0f;
        for (int j = 0; j < p.dim; ++j) {
            const float f = from_bf16(base[j]);
            const float v = contrast(f, from_bf16(ref[j]), p.omega);
            base_sum += f * f;
            pushed_sum += v * v;
        }
        scale = rms(base_sum, p.dim) / rms(pushed_sum, p.dim);
    }
    __syncthreads();
    for (int j = t; j < p.dim; j += block) {
        out[j] = to_bf16(contrast(from_bf16(base[j]), from_bf16(ref[j]), p.omega) * scale);
    }
}
