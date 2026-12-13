// Host roundtrip, including every BF16 encoding, sparse exceptions and raw escape.
#define main p14_math_oracle
#include "test_p14_math.cpp"
#undef main
#include <vector>
#include <cstdio>
#include <chrono>
#include <fstream>
using namespace p14::hc12;
int main(int argc,char** argv) {
    std::vector<uint16_t> raw(count),result(count);
    std::vector<uint8_t> packed(capacity);
    for(unsigned i=0;i<count;i++)raw[i]=uint16_t((i&127)|((base+((i>>7)&15))<<7)|((i&2048)<<4));
    for(unsigned i=0;i<65536;i++)raw[i*631]=uint16_t(i);
    for(int k=0;k<argc;k++) {
        if(k && !std::ifstream(argv[k],std::ios::binary).read(reinterpret_cast<char*>(raw.data()),2*count))return 2;
        auto begin=std::chrono::steady_clock::now();
        unsigned used=encode(reinterpret_cast<const uint8_t*>(raw.data()),packed.data());
        auto end=std::chrono::steady_clock::now();
        if(used>limit)return 3;
        for(unsigned i=0;i<count/2;i++) {
            blockIdx.x=i/256;threadIdx.x=i%256;
            p14_hc12_decode(packed.data(),result.data());
        }
        std::vector<uint32_t> patches(2*used);
        if(used) std::memcpy(patches.data(),packed.data()+payload,used*8);
        for(unsigned j=0;j<used;j++) {
            blockIdx.x=j/256;threadIdx.x=j%256;
            p14_hc12_patch(patches.data(),result.data(),used);
        }
        size_t diff=0;for(unsigned i=0;i<count;i++)diff+=(raw[i]!=result[i]);
        std::printf("half=%d values=%u exceptions=%u h2d=%u encode_ms=%.3f diff=%zu\n",k,count,used,payload+8*used+2048*2208,std::chrono::duration<double,std::milli>(end-begin).count(),diff);
        if(diff)return 4;
    }
    std::fill(raw.begin(),raw.end(),0xffff);
    return encode(reinterpret_cast<const uint8_t*>(raw.data()),packed.data())<=limit;
}
