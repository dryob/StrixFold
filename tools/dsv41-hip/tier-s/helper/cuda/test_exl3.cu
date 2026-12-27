// nvcc -std=c++20 -arch=sm_89 -I /path/to/zig/kernels/hip/dsv41 test_exl3.cu -o test_exl3
#include "../p14_backend.hpp"
#include <bit>
#include <cassert>
#include <random>

namespace {
using namespace p14::gpu;

// Read each state one bit at a time from the circular stream. Check every
// coordinate against the actual GPU unpacker, including the K tile stride.
template<int Bits> void exercise(std::mt19937& rng) {
    constexpr int k=32, n=256, words=8*Bits;
    U *w;
    H *out;
    HIP(cudaMallocManaged(&w,k*n/256*words*sizeof(U)));
    HIP(cudaMallocManaged(&out,k*n*sizeof(H)));
    for(int i=0;i<k*n/256*words;i++) w[i]=rng();
    unpack<Bits><<<k*n/(256*8),256>>>(w,reinterpret_cast<U*>(out),k);
    HIP(cudaDeviceSynchronize());
    for(int tile=0;tile<k*n/256;tile++) {
        for(int p=0;p<256;p++) {
            U state=0;
            for(int b=0;b<16;b++) {
                int bit=((p+1)*Bits-16+b+256*Bits)%(256*Bits);
                state=state*2+((w[tile*words+bit/32]>>(31-bit%32))&1);
            }
            U hash=state*0x83dcd12du;
            int sum=0;
            for(int j=0;j<4;j++) sum+=(hash>>(8*j))&255;
            auto f=[](uint16_t bits){return float(std::bit_cast<H>(bits));};
            H expected=__float2half_rn(std::fma(f(0x6400+sum),f(0x1eee),f(0xc931)));
            int l=p/8,j=p%8;
            int row=(tile/8%(k/16))*16+2*(l%4)+(j&1)+8*((j/2)&1);
            int col=tile/(8*(k/16))*128+tile%8*16+l/4+8*(j/4);
            assert(std::bit_cast<uint16_t>(expected)==std::bit_cast<uint16_t>(out[col*k+row]));
        }
    }
    HIP(cudaFree(w)); HIP(cudaFree(out));
    printf("EXL3 K2=%d: %d values matched\n",2*Bits,k*n);
}
}
int main() {
    std::mt19937 rng(4090);
    exercise<2>(rng); exercise<3>(rng); exercise<4>(rng);
    exercise<5>(rng); exercise<6>(rng); exercise<8>(rng);
}
