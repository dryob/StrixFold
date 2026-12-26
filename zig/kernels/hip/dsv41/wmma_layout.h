#pragma once

#if defined(__HIPCC__)
#define TF_DS_WMMA_INLINE __device__ __forceinline__
#else
#define TF_DS_WMMA_INLINE inline
#endif

namespace tf_ds_wmma {

#if defined(__gfx1200__) || defined(__gfx1201__)
inline constexpr bool rdna4 = true;
#else
inline constexpr bool rdna4 = false;
#endif

// AMD's Matrix Instruction Calculator: wave32 v_wmma_f32_16x16x16_{f16,bf16}.
// RDNA3 interleaves output rows; RDNA4 gives each lane group eight consecutive rows.
template<bool Rdna4 = rdna4>
TF_DS_WMMA_INLINE constexpr int out_row(int lane, int reg) {
    const int group = lane >> 4;
    return Rdna4 ? 8 * group + reg : 2 * reg + group;
}

// Logical K slices are {0..3, 8..11} and {4..7, 12..15}, not two contiguous K8s.
// EXL3's own-first producer puts K8..15 before K0..7 on lanes 16..31 only.
template<class Half8, class Half16>
TF_DS_WMMA_INLINE constexpr Half8 rdna4_slice(const Half16& v, int lane, bool own_first = false) {
    if (!(lane & 16)) return Half8{v[0], v[1], v[2], v[3], v[8], v[9], v[10], v[11]};
    if (own_first) return Half8{v[12], v[13], v[14], v[15], v[4], v[5], v[6], v[7]};
    return Half8{v[4], v[5], v[6], v[7], v[12], v[13], v[14], v[15]};
}

#if defined(__HIPCC__)
template<class Half16, class Float8>
TF_DS_WMMA_INLINE Float8 f16_mma(const Half16& a, const Half16& b, Float8 c, int lane, bool own_first = false) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    using half8 = _Float16 __attribute__((ext_vector_type(8)));
    using half16 = _Float16 __attribute__((ext_vector_type(16)));
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(
        rdna4_slice<half8>(__builtin_bit_cast(half16, a), lane, own_first),  // bitcast-ok: whole f16x16 A to half16 before slicing
        rdna4_slice<half8>(__builtin_bit_cast(half16, b), lane, own_first), c);  // bitcast-ok: whole f16x16 B to half16 before slicing
#else
    (void)lane;
    (void)own_first;
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
#endif
}

template<class Bf16x16, class Float8>
TF_DS_WMMA_INLINE Float8 bf16_mma(Bf16x16 a, Bf16x16 b, Float8 c, int lane) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    using bits8 = short __attribute__((ext_vector_type(8)));
    using bits16 = short __attribute__((ext_vector_type(16)));
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(
        rdna4_slice<bits8>(__builtin_bit_cast(bits16, a), lane),  // bitcast-ok: whole bf16x16 A to bits16 before slicing
        rdna4_slice<bits8>(__builtin_bit_cast(bits16, b), lane), c);  // bitcast-ok: whole bf16x16 B to bits16 before slicing
#else
    (void)lane;
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, c);
#endif
}

// Wait on LDS, not prefetched global loads, before the workgroup rendezvous.
TF_DS_WMMA_INLINE void lds_sync() {
#if defined(__gfx1200__) || defined(__gfx1201__)
    asm volatile("s_wait_dscnt 0\n\ts_barrier_signal -1\n\ts_barrier_wait -1" ::: "memory");
#else
    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
#endif
}
#endif

} // namespace tf_ds_wmma

#undef TF_DS_WMMA_INLINE
