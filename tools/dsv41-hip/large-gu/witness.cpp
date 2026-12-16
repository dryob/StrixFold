// Finite FP16 model for this EXL3 capture, NOT general-purpose float emulation.
// Arithmetic reference: ROCm/rocm-systems d5e3206b, rocjitsu dot/gfx11_dot2.h,
// dot/dot.h, wmma/{wmma_gfx11.cpp,wmma.cpp}. Reimplementation for direct comparison.
#include <algorithm>
#include <bit>
#include <cstdint>
#include <cmath>
using std::max;
using std::bit_cast;
static inline int exponent(float x){return (bit_cast<unsigned>(x)>>23)&255;}
static inline float scale(int e){return bit_cast<float>(unsigned(e)<<23);}
static inline int grid(float a,float b) {
   return a*b==0 ? 1 : max(exponent(a),113)+max(exponent(b),113)-127-24;
}
static inline int trunc_abs(float x,int g){return int(std::abs(x)*scale(254-g));}
static inline int prod11(float x, int g, int frame){return trunc_abs(x,g) ^ ((int(bit_cast<unsigned>(x)^unsigned(frame)))>>31);}
static inline float d11(float a,float b,float x,float y,float c){
    int g=max(max(grid(a,x),grid(b,y)),exponent(c)-26);
    int frame=bit_cast<int>(c);int u=trunc_abs(c,g)+prod11(a*x,g,frame)+prod11(b*y,g,frame);
    int v=frame<0 ? -u:u;
    return g==1 ? 0.f : float(v)*scale(g);
}
#include <cstring>
#include <vector>
#define __device__
#define __forceinline__ inline
#define AS1

#include <cstdio>
#include <cstdlib>
using BSlot=uint16_t[2][2][16][8];
static inline uint32_t __builtin_nontemporal_load(const uint32_t* p){return *p;}
static inline uint32_t __builtin_amdgcn_alignbit(uint32_t a,uint32_t b,int shift){return uint32_t(((uint64_t(a)<<32)|b)>>(shift&31));}
// Expose the two pre-MUL1 states instead of their half values. Equality here
// is stronger than equality after a non-injective codebook lookup.
template<int K2> inline uint32_t dec_pair(uint32_t r){return (r>>16) | ((r<<((K2+1)/2))&0xffff0000u);}
#include "pf_b_words.h"
constexpr int D=5120,I=1152;
static_assert(window_end<4>()==48 && window_end<6>()==64 && window_end<8>()==64 && window_end<10>()==80);

template<int K,bool Pair>
static inline void tile(const uint32_t *src,BSlot &out){
    for(int lane=0;lane<32;lane++){
        LaneRaw<2*K> lr(lane);RawReg<2*K,Pair> r;
        r.load(src,lr);r.decode_store(lr,out);
    }
}
// Each path is a bit permutation including wraparound. A basis of the full
// two-tile domain tests all bit positions and all 32 lanes, not random hashes.
template<int K> int basis(){
    uint32_t w[16*K]={};
    for(int bit=0;bit<512*K;bit++){
        w[bit/32]=1u<<(bit%32);
        BSlot a={},b={};tile<K,false>(w,a);tile<K,true>(w,b);
        if(memcmp(a,b,sizeof(a)))return 1;
        w[bit/32]=0;
    }
    printf("K2=%d basis=%d states=%d mismatch=0\n",2*K,512*K,512*512*K);return 0;
}
#ifdef BASIS_ONLY
int main(){return basis<2>()||basis<3>()||basis<4>();}
#else
static _Float16 lut[65536];
extern "C" void init_lut(){
    auto half=[](uint16_t x){return (double)bit_cast<_Float16>(x);};
    for(unsigned i=0;i<65536;i++){
        uint32_t v=i*0x83dcd12du;
        unsigned s=(v&255)+((v>>8)&255)+((v>>16)&255)+(v>>24);
        lut[i]=(_Float16)(half(0x6400+s)*half(0x1eee)+half(0xc931));
    }
}
// Compare every routed weight in the chosen expert's gate+up matrices.
template<int K> int check(const uint32_t *w){
    for(int t=0;t<320*72;t+=2){
        const uint32_t *src=w+t*8*K;
        BSlot a,b;tile<K,false>(src,a);tile<K,true>(src,b);
        if(memcmp(a,b,sizeof(a)))return 1;
    }
    return 0;
}
extern "C" int weights(const uint32_t *w,int bits){
    switch(bits){case 2:return check<2>(w);case 3:return check<3>(w);case 4:return check<4>(w);default:return 2;}
}
template<int K,bool Pair> void decode(const uint32_t *w,int strip,float *b){
    for(int kt=0;kt<320;kt++)for(int j=0;j<8;j+=2){
        BSlot v;tile<K,Pair>(w+(kt*72+strip*8+j)*8*K,v);
        for(int t=0;t<2;t++)for(int r=0;r<16;r++)for(int c=0;c<16;c++)
            b[(kt*16+r)*128+(j+t)*16+c]=float(lut[v[t][r/8][c][r%8]]);
    }
}
static void accum(int n,const _Float16 *x,const float *b,float *y){
    std::fill_n(y,n*128,0.f);
    for(int k=0;k<D;k+=2){
        const auto *w=b+k*128;
        for(int r=0;r<n;r++){
            const float a=x[r*D+k],u=x[r*D+k+1];float *v=y+r*128;
            #pragma omp simd
            for(int j=0;j<128;j++)v[j]=d11(a,u,w[j],w[j+128],v[j]);
        }
    }
}
static void fw(float *v){
    for(int step=1;step<128;step*=2)for(int i=0;i<128;i+=2*step)for(int j=i;j<i+step;j++){
        float a=v[j],b=v[j+step];v[j]=a+b;v[j+step]=a-b;
    }
}
static void finish(int n,float *g,float *u,const _Float16 *gv,const _Float16 *uv,const _Float16 *ds,_Float16 *out){
    constexpr float scale=0.088388347648f;
    for(int r=0;r<n;r++,g+=128,u+=128){
        fw(g);fw(u);
        for(int j=0;j<128;j++){
            float a=fminf(g[j]*(scale*float(gv[j])),10.f),b=fminf(fmaxf(u[j]*(scale*float(uv[j])),-10.f),10.f);
            g[j]=(a/(1.f+expf(-a)))*b*float(ds[j]);
        }
        fw(g);
        for(int j=0;j<128;j++)out[r*128+j]=(_Float16)fminf(fmaxf(g[j]*scale,-65504.f),65504.f);
    }
}
extern "C" int compare(int n,int bits,const _Float16 *g,const _Float16 *u,const uint32_t *wg,const uint32_t *wu,
                       const _Float16 *gv,const _Float16 *uv,const _Float16 *ds,const _Float16 *capture,long long *obs){
    // Full K, one 128-column strip per real length. Other strips are
    // covered at the B-state boundary by weights() above.
    std::vector<float> w(D*128),z(D*128),x(n*256),y(n*256);
    std::vector<_Float16> ax(n*128),bx(n*128);
    const int s=(n%9)*128;
    for(int p=0;p<2;p++){
        auto src=p?wu:wg;
        if(bits==2){decode<2,false>(src,s/128,w.data());decode<2,true>(src,s/128,z.data());}
        else if(bits==3){decode<3,false>(src,s/128,w.data());decode<3,true>(src,s/128,z.data());}
        else if(bits==4){decode<4,false>(src,s/128,w.data());decode<4,true>(src,s/128,z.data());}
        else return 1;
        if(memcmp(w.data(),z.data(),w.size()*4))return 2;
        accum(n,p?u:g,w.data(),x.data()+p*n*128);
        accum(n,p?u:g,z.data(),y.data()+p*n*128);
    }
    if(memcmp(x.data(),y.data(),x.size()*4))return 4;
    finish(n,x.data(),x.data()+n*128,gv+s,uv+s,ds+s,ax.data());
    finish(n,y.data(),y.data()+n*128,gv+s,uv+s,ds+s,bx.data());
    if(memcmp(ax.data(),bx.data(),ax.size()*2))return 5;
    if(capture)for(int r=0;r<n;r++)for(int j=0;j<128;j++)*obs+=bit_cast<uint16_t>(ax[r*128+j])!=bit_cast<uint16_t>(capture[r*I+s+j]);
    return 0;
}
#endif
