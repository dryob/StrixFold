"""CPU-only differential test of both HIP prefill window paths, before MUL1."""
from pathlib import Path
import subprocess
import tempfile

HIP = Path(__file__).resolve().parents[2] / 'zig/kernels/hip/dsv41'
pf = (HIP / 'exl3_pf.hip').read_text()
generic = (HIP / 'exl3.hip').read_text()


def section(src, start, end):
    i = src.index(start)
    return src[i:src.index(end, i)]


def test_pf_decode():
    # Use the actual pair shifts, replacing hash/SAD with identity/packing so
    # even two states that collide in MUL1 cannot conceal a wrong bit.
    src = r'''
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#define __host__
#define __device__
#define __forceinline__ inline
#define AS1
#define __builtin_nontemporal_load(p) (*(p))
#define __builtin_amdgcn_alignbit(a,b,s) uint32_t(((uint64_t(a)<<32)|uint32_t(b))>>((s)&31))
#define __builtin_amdgcn_ubfe(a,s,n) (((a)>>(s))&65535u)
#define __builtin_amdgcn_sad_u8(a,b,c) (a)
#define __builtin_amdgcn_sad_hi_u8(a,b,c) (((a)<<16)|(c))
#define mul1_hi(a) ((a)>>16)
#define mul1_lo(a) ((a)&65535u)
#define mul1_hash(a) (a)
#define mul1_prod(a) (a)
struct u32x4 {uint32_t x,y,z,w;};
''' + section(generic, 'template <int K2>\n__host__ __device__ constexpr int stream_end', '// x * 0x83') + section(generic, 'template <int D>\n__device__ __forceinline__ uint32_t decode_pair', '    h2 hv') + 'return s;}\n' + section(generic, 'template <int K2>\n__device__ __forceinline__ void decode_own', '\n}') + '\n}\n'
    src += section(pf[pf.index('uint32_t mul1_lo'):], 'template <int ', '    h2 hv = __builtin_bit_cast(h2, s);') + 'return s;}\n'
    src += section(pf, '// Per lane (column', '__device__ __forceinline__ f16x16 load_b')
    src += (HIP / 'pf_b_words.h').read_text().removeprefix('#pragma once\n')
    src += r'''
template<int K2> bool check(){
    constexpr int W = 4*K2;
    if (Raw2<K2>::TW != W) {printf("K2=%d expected %d words, got %d\n",K2,W,Raw2<K2>::TW); return false;}
    std::mt19937 rng(1214);
    for(int n=0;n<64*W+128;n++){
        uint32_t data[2*W]={}, stage[Raw2<K2>::ST_W];
        if(n<64*W) data[n/32]=1u<<(n%32); else for(auto &x:data)x=rng();
        alignas(16) BSlot lds={}, reg={}, tw={};
        for(int l=0;l<32;l++){
            Raw2<K2> a; a.load(data,l); a.stage(stage,l);
            if constexpr(K2<=10){LaneRaw<K2> d(l); RawReg<K2> b; static_assert(sizeof(b)==6*sizeof(uint32_t)); b.load(data,d); b.decode_store(d,reg);}
            if constexpr(K2==6){LaneRaw<K2> d(l); RawReg<K2,true> b; static_assert(sizeof(b)==4*sizeof(uint32_t)); b.load(data,d); b.decode_store(d,tw);}
        }
        for(int l=0;l<32;l++){
            LaneDec<K2> d(l); Words<K2> w; w.read(stage,d); w.decode_store(d,lds,l);
            for(int t=0;t<2;t++){
                uint32_t ref[4]; decode_own(data+t*W,LaneWin<K2>(l),ref);
                if(memcmp(ref,lds[t][l/16][l%16],16) || (K2<=10 && memcmp(ref,reg[t][l/16][l%16],16)) || (K2==6 && memcmp(ref,tw[t][l/16][l%16],16))){
                    printf("K2=%d case=%d tile=%d lane=%d mismatch\n",K2,n,t,l);return false;
                }
            }
        }
    }
    printf("K2=%d: %d adjacent tile pairs passed\n",K2,64*W+128); return true;
}
int main(){return !(check<5>() && check<4>() && check<6>() && check<8>() && check<10>() && check<12>());}
'''
    with tempfile.TemporaryDirectory() as tmp:
        exe = Path(tmp) / 'decode'
        for packed in (0, 1):
            print(f'PF_PK16={packed}', flush=True)
            subprocess.run(['g++', '-std=c++17', '-O2', '-fno-strict-aliasing',
                            f'-DPF_PK16={packed}', '-x', 'c++', '-', '-o', exe],
                           input=src, text=True, check=True)
            subprocess.run([exe], check=True)


if __name__ == '__main__':
    test_pf_decode()
