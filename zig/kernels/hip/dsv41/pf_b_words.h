#pragma once
template <int K2>
struct LaneRaw
{
    static constexpr int TW = 4 * K2, TB = 128 * K2;
    uint32_t w[3];       // word offsets in the tile (mod TW)
    int sh;              // the window's alignbit shift
    int row2, colA;      // B slot halves 2 (l % 4), column l / 4
    __device__ __forceinline__ explicit LaneRaw(int lane)
    {
        // the 64-bit window starting at stream bit (8 l + 1) K2 - 16 (tail-biting): words j .. j + 2, j's bit 32 - sh first
        int b = ((8 * lane + 1) * K2 / 2 - 16 + TB) % TB;
        if (b == 0) b = TB;
        const int j = (b - 1) >> 5;
        sh = 32 - (b - 32 * j);
        #pragma unroll
        for (int i = 0; i < 3; ++i) w[i] = (uint32_t) ((j + i) % TW);
        row2 = 2 * (lane & 3);
        colA = lane >> 2;
    }
};

// Only the 16-bit states at offsets floor((i+1)*K2/2) - floor(K2/2) reach dec_pair. The latest
// bit (exclusive) in a lane is ((8*lane+1)*K2/2-16)%32 + ceil(7*K2/2) + 16.
// The maximum is 48/64/64/80 for K2=4/6/8/10. No third dword for K2=4/6/8.
template <int K2> constexpr int window_end() {
    int last = 0;
    for (int l = 0; l < 32; ++l) {
        const int end = ((8*l+1)*K2/2-16+128*K2)%32 + (7*K2+1)/2 + 16;
        if (end > last) last = end;
    }
    return last;
}

template <int K2, bool Pair = false>
struct RawReg
{
    static_assert(!Pair || window_end<K2>() <= 64);
    static constexpr int words = Pair ? 2 : 3;
    uint32_t v[2][words];
    __device__ __forceinline__ void load(const AS1 uint32_t* p, const LaneRaw<K2>& lr)
    {
        constexpr int TW = 4 * K2;
        #pragma unroll
        for (int t = 0; t < 2; ++t)
            #pragma unroll
            for (int i = 0; i < words; ++i) v[t][i] = __builtin_nontemporal_load(p + t * TW + lr.w[i]);
    }
    // decode both tiles into the wave's B slot
    __device__ __forceinline__ void decode_store(const LaneRaw<K2>& lr, BSlot& bd) const
    {
        static_assert(3 * K2 + 32 <= 64, "PF_RAWREG: four pairs' windows within 64 bits");
        #pragma unroll
        for (int t = 0; t < 2; ++t)
        {
            const uint32_t lo = __builtin_amdgcn_alignbit(v[t][0], v[t][1], lr.sh);
            uint32_t hi;
            if constexpr (Pair) hi = v[t][1] << (32 - lr.sh);
            else hi = __builtin_amdgcn_alignbit(v[t][1], v[t][2], lr.sh);
            uint32_t r[4];
            r[0] = lo;
            #pragma unroll
            for (int k = 1; k < 4; ++k) r[k] = __builtin_amdgcn_alignbit(lo, hi, 32 - k * K2);
            #pragma unroll
            for (int k = 0; k < 4; ++k)
                *reinterpret_cast<uint32_t*>(&bd[t][k & 1][lr.colA + 8 * (k >> 1)][lr.row2]) = dec_pair<K2>(r[k]);
        }
    }
};
