#pragma once
// P14 EXL3. Dense records are strip-major; routed experts are raw [K/16,N/16].
// Each lane's eight consecutive trellis values are precisely two m16n8k16 B
// fragments. Decode once into registers for every 64-pick job, including tails.
namespace p14::gpu {
using U = unsigned;
using H = __half;
using B = uint16_t;
template<class T> __host__ __device__ T* at(uint64_t a) { return reinterpret_cast<T*>(a); }
constexpr float had = 0.08838834764831845f;

__device__ __forceinline__ void transform(float (&v)[4]) {
    const float a=v[0]+v[1], b=v[0]-v[1], c=v[2]+v[3], d=v[2]-v[3];
    v[0]=a+c; v[1]=b+d; v[2]=a-c; v[3]=b-d;
    #pragma unroll
    for(int m=1;m<32;m*=2) {
        #pragma unroll
        for(int j=0;j<4;j++) {
            float other=__shfl_xor_sync(~0u,v[j],m);
            v[j]=(threadIdx.x&m)?other-v[j]:v[j]+other;
        }
    }
}

// Tail-biting, MSB first. Align a 32-bit window starting at the first
// 16-bit state of each pair, wrapping inside this tile (even K2 only).
template<int Bits> __device__ __forceinline__ uint4 decode(const U* w,int lane) {
    constexpr int words=8*Bits;
    U pairs[4];
    #pragma unroll
    for(int i=0;i<4;i++) {
        int start=((lane*8+2*i+1)*Bits-16+words*32)%(words*32);
        int j=start/32;
        U bits=__funnelshift_l(w[(j+1)%words],w[j],start&31);
        constexpr U hash=0x83dcd12du;
        U lo=__dp4a((bits>>16)*hash,0x01010101u,0x6400u);
        U hi=__dp4a(((bits>>(16-Bits))&0xffffu)*hash,0x01010101u,0x6400u);
        U xy=lo|(hi<<16);
        asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(pairs[i])
            : "r"(xy),"r"(0x1eee1eeeu),"r"(0xc931c931u));
    }
    return {pairs[0],pairs[1],pairs[2],pairs[3]};
}

template<int Bits> __global__ void unpack(const U* words,U* out,int k) {
    const int tile=(blockIdx.x*blockDim.x+threadIdx.x)/32, lane=threadIdx.x%32;
    const int kt=tile/8%(k/16), col=tile/(8*(k/16))*128+tile%8*16+lane/4;
    uint4 v=decode<Bits>(words+tile*(8*Bits),lane);
    U* dst=out+(col*k+kt*16)/2+lane%4;
    dst[0]=v.x; dst[4]=v.y; dst[4*k]=v.z; dst[4*k+4]=v.w;
}

__global__ void rotate(const B* x,const H* sign,H* out,int k) {
    const int i=(blockIdx.x*blockDim.x+threadIdx.x)*4;
    float v[4];
    #pragma unroll
    for(int j=0;j<4;j++) v[j]=widen(x[i+j])*float(sign[i%k+j]);
    transform(v);
    #pragma unroll
    for(int j=0;j<4;j++) out[i+j]=__float2half_rn(v[j]*had);
}
__global__ void finishDense(float* product,const H* sign,void* out,int n,bool fp32) {
    const int i=(blockIdx.x*blockDim.x+threadIdx.x)*4;
    float v[4];
    #pragma unroll
    for(int j=0;j<4;j++) v[j]=product[i+j];
    transform(v);
    #pragma unroll
    for(int j=0;j<4;j++) {
        float f=(v[j]*had)*float(sign[i%n+j]);
        if(fp32) static_cast<float*>(out)[i+j]=f;
        else static_cast<B*>(out)[i+j]=narrow(f);
    }
}

using Args=tf_ds_exl3_pf_args;
struct Job { int expert, first, count; };
constexpr int assignments=nrow*picks;
// Bucket assignments on device. Only the order within an expert varies.
// The final sum is always in the original six-slot order.
__global__ void bucket(Args a) {
    __shared__ int count[experts], cursor[experts];
    int t=threadIdx.x;
    if(t<experts) count[t]=0;
    __syncthreads();
    for(int i=t;i<assignments;i+=blockDim.x) atomicAdd(count+at<int>(a.ids)[i],1);
    __syncthreads();
    if(t==0) {
        int row=0, job=0;
        for(int e=0;e<experts;e++) {
            cursor[e]=row;
            for(int i=0;i<count[e];i+=64)
                at<Job>(a.jobs)[job++]={e,row+i,min(64,count[e]-i)};
            row+=count[e];
        }
        *at<int>(a.meta)=job;
    }
    __syncthreads();
    for(int i=t;i<assignments;i+=blockDim.x)
        at<int>(a.order)[atomicAdd(cursor+at<int>(a.ids)[i],1)]=i;
}
__device__ H sat(float v) { return __float2half_rn(fminf(65504.f,fmaxf(-65504.f,v))); }
__global__ void rotatePicks(Args a) {
    int i=(blockIdx.x*blockDim.x+threadIdx.x)*4;
    int pick=at<int>(a.order)[i/hidden], e=at<int>(a.ids)[pick];
    int col=i%hidden;
    float g[4],u[4];
    #pragma unroll
    for(int j=0;j<4;j++) {
        float x=widen(at<B>(a.x)[pick/picks*hidden+col+j]);
        g[j]=x*float(at<H>(a.suh_g)[e*hidden+col+j]);
        u[j]=x*float(at<H>(a.suh_u)[e*hidden+col+j]);
    }
    transform(g); transform(u);
    #pragma unroll
    for(int j=0;j<4;j++) {
        at<H>(a.xg)[i+j]=sat(g[j]*had);
        at<H>(a.xu)[i+j]=sat(u[j]*had);
    }
}

__device__ __forceinline__ void mma(float4& c,uint4 a,U b0,U b1) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c.x),"+f"(c.y),"+f"(c.z),"+f"(c.w)
        : "r"(a.x),"r"(a.y),"r"(a.z),"r"(a.w),"r"(b0),"r"(b1));
}

template<int Bits,bool Down> __global__ void project(Args a) {
    constexpr int K=Down?width:hidden, N=Down?hidden:width;
    const int tile=blockIdx.x*4+threadIdx.x/32, lane=threadIdx.x%32;
    int job=tile/(N/16);
    if(job>=*at<int>(a.meta)) return;
    Job j=at<Job>(a.jobs)[job];
    if(at<int>(Down?a.down_k2:a.gate_k2)[j.expert]!=2*Bits) return;
    const bool up=blockIdx.y!=0;
    const U* w=at<const U*>(Down?a.down_ptr:up?a.up_ptr:a.gate_ptr)[j.expert];
    const U* x=at<U>(Down?a.xd:up?a.xu:a.xg)+j.first*(K/2);
    int col=tile%(N/16);
    float4 c[4][2]={};
    #pragma unroll 2
    for(int k=0;k<K/16;k++) {
        uint4 b=decode<Bits>(w+(k*(N/16)+col)*(8*Bits),lane);
        #pragma unroll
        for(int r=0;r<4;r++) {
            int row=r*16+lane/4;
            const U* p=x+k*8+lane%4;
            const U* p0=p+min(row,j.count-1)*(K/2);
            const U* p1=p+min(row+8,j.count-1)*(K/2);
            uint4 v={p0[0],p1[0],p0[4],p1[4]};
            mma(c[r][0],v,b.x,b.y);
            mma(c[r][1],v,b.z,b.w);
        }
    }
    float* out=at<float>(a.z)+(j.first+int(up)*assignments)*N+col*16+2*(lane%4);
    #pragma unroll
    for(int r=0;r<4;r++) {
        int row=r*16+lane/4;
        #pragma unroll
        for(int t=0;t<2;t++) {
            float4 f=c[r][t];
            if(row<j.count) *reinterpret_cast<float2*>(out+row*N+8*t)={f.x,f.y};
            if(row+8<j.count) *reinterpret_cast<float2*>(out+(row+8)*N+8*t)={f.z,f.w};
        }
    }
}

template<bool Down> __global__ void finishPicks(Args a) {
    constexpr int N=Down?hidden:width;
    int i=(blockIdx.x*blockDim.x+threadIdx.x)*4;
    int pick=at<int>(a.order)[i/N], s=at<int>(a.ids)[pick]*N+i%N;
    float g[4],u[4];
    #pragma unroll
    for(int j=0;j<4;j++) {
        g[j]=at<float>(a.z)[i+j];
        if(!Down) u[j]=at<float>(a.z)[assignments*N+i+j];
    }
    transform(g);
    if constexpr(Down) {
        // xg and xu are no longer needed. Store two equal-sized halves of
        // the unsorted FP32 result there so combine can read in slot order.
        float* dst=at<float>(pick<assignments/2?a.xg:a.xu)+(pick%(assignments/2))*hidden+i%hidden;
        #pragma unroll
        for(int j=0;j<4;j++) dst[j]=g[j]*(had*float(at<H>(a.svh_d)[s+j]));
    } else {
        transform(u);
        #pragma unroll
        for(int j=0;j<4;j++) {
            float v=fminf(g[j]*(had*float(at<H>(a.svh_g)[s+j])),10.f);
            float b=fminf(fmaxf(u[j]*(had*float(at<H>(a.svh_u)[s+j])),-10.f),10.f);
            g[j]=(v/(1.f+expf(-v)))*b*float(at<H>(a.suh_d)[s+j]);
        }
        transform(g);
        #pragma unroll
        for(int j=0;j<4;j++) at<H>(a.xd)[i+j]=sat(g[j]*had);
    }
}
__global__ void combine(Args a) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    int first=i/hidden*picks;
    float* z=at<float>(first<assignments/2?a.xg:a.xu)+(first%(assignments/2))*hidden+i%hidden;
    float v=0;
    #pragma unroll
    for(int j=0;j<picks;j++) v=fmaf(at<float>(a.wts)[first+j],z[j*hidden],v);
    at<float>(a.out)[i]=v;
}
} // namespace p14::gpu
