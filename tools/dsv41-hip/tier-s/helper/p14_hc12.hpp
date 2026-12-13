#pragma once
// Private to the helper. The Unix socket and rank cache keep their original layout.
#include <stdint.h>
#include <stddef.h>
namespace p14::hc12 {
constexpr unsigned count=2048*4*5120, base=114, payload=count*3/2;
// Bound the second pinned allocation. Overflow simply uses the untouched raw half.
constexpr unsigned limit=131072, capacity=payload+limit*8;
#if defined(__HIPCC__)
#define HC12_HD __host__ __device__
#else
#define HC12_HD
#endif
HC12_HD inline uint16_t decode(uint8_t low,unsigned nibble) {
    return ((low&128u)<<8)|((base+nibble)<<7)|(low&127u);
}
#undef HC12_HD
}
#ifdef __HIP_DEVICE_COMPILE__
namespace p14::hc12 { unsigned encode(const uint8_t*,uint8_t*); }
#else
#include <cstring>
#include <immintrin.h>
namespace p14::hc12 {
__attribute__((target("avx2"))) inline __m256i signfrac(__m256i x) {
    return _mm256_or_si256(_mm256_and_si256(x,_mm256_set1_epi16(127)),
           _mm256_and_si256(_mm256_srli_epi16(x,8),_mm256_set1_epi16(128)));
}
__attribute__((target("avx2"))) inline __m256i exponent(__m256i x) {
    return _mm256_sub_epi16(_mm256_and_si256(_mm256_srli_epi16(x,7),_mm256_set1_epi16(255)),_mm256_set1_epi16(base));
}
// Each group of 32 codes occupies two planes: 32 sign+mantissa bytes,
// then 16 exponent bytes (low nibble lanes 0..15, high lanes 16..31).
// Subtracting the common exponent before the unsigned range test covers
// both tails. Keep the entire original bit pattern for every exception.
__attribute__((target("avx2"))) inline unsigned encode(const uint8_t* raw,uint8_t* dst) {
    auto* ex=dst+payload;
    unsigned used=0;
    for(unsigned i=0;i<count;i+=32) {
        const auto a=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(raw+2*i));
        const auto b=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(raw+2*i+32));
        const auto lo=_mm256_permute4x64_epi64(_mm256_packus_epi16(signfrac(a),signfrac(b)),0xd8);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst+i),lo);
        const auto ea=exponent(a),eb=exponent(b);
        const auto high=_mm256_set1_epi16(-16);
        const auto bad=_mm256_packs_epi16(_mm256_and_si256(ea,high),_mm256_and_si256(eb,high));
        unsigned mask=~unsigned(_mm256_movemask_epi8(_mm256_cmpeq_epi8(_mm256_permute4x64_epi64(bad,0xd8),_mm256_setzero_si256())));
        const auto nibbles=_mm256_and_si256(_mm256_or_si256(_mm256_and_si256(ea,_mm256_set1_epi16(15)),_mm256_slli_epi16(eb,4)),_mm256_set1_epi16(255));
        const auto pair=_mm_packus_epi16(_mm256_castsi256_si128(nibbles),_mm256_extracti128_si256(nibbles,1));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst+count+i/2),pair);
        while(mask) {
            if(used==limit)return limit+1;
            const uint32_t at=i+__builtin_ctz(mask);
            uint16_t bits;std::memcpy(&bits,raw+2*at,2);
            const uint32_t value=bits;
            std::memcpy(ex+8*used,&at,4);std::memcpy(ex+8*used+4,&value,4);
            ++used;mask&=mask-1;
        }
    }
    return used;
}
}
#endif
