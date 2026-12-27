#pragma once
namespace p14::gpu {
// Separate the posted update from the next collapse so replay can cross a
// pack boundary with precisely the same h and pre as a resident run.
__global__ void postHC(const B* h,B* dst,const float* gathered,const float* post,const float* comb) {
    int i=blockIdx.x*blockDim.x+threadIdx.x, row=i/hidden, off=row*4*hidden+i%hidden;
    float y=widen(narrow(gathered[i]+gathered[nrow*hidden+i]));
    float x[4];
    #pragma unroll
    for(int j=0;j<4;j++) x[j]=widen(h[off+j*hidden]);
    #pragma unroll
    for(int j=0;j<4;j++) {
        const float* c=comb+row*16+j;
        float v=fmaf(c[12],x[3],fmaf(c[8],x[2],fmaf(c[0],x[0],c[4]*x[1])));
        dst[off+j*hidden]=narrow(fmaf(post[row*4+j],y,v));
    }
}

__global__ void transposeFn(const float* fn,float* t) {
    int k=blockIdx.x*blockDim.x+threadIdx.x;
    for(int j=0;j<24;j++) t[k*32+j]=fn[j*4*hidden+k];
}
// Same sequential 512 FMA partials and 40-block reduction as aux_hc.hip.
__global__ void mixHC(const B* h,const float* fn,float* part) {
    int i=blockIdx.x*8+threadIdx.x/32, lane=threadIdx.x%32;
    const float* weights=fn+i%40*512*32+lane;
    float sum=0;
    #pragma unroll 16
    for(int k=0;k<512;k++) {
        float v=widen(h[i*512+k]);
        sum=fmaf(v,lane<24?weights[k*32]:v,sum);
    }
    part[i*32+lane]=sum;
}
__device__ float flip(float v,int m) { return __shfl_xor_sync(~0u,v,m); }
__device__ float sum4(float v,int stride) {
    v+=flip(v,2*stride);
    return v+flip(v,stride);
}
__global__ void finishHC(const B* h,const float* part,const float* base,const float* scale,
                         const float* pre,const B* norm,B* out,float* next,float* post,float* comb) {
    int row=blockIdx.x,t=threadIdx.x,lane=t%32;
    h+=row*4*hidden; pre+=row*4;
    __shared__ float sums[8];
    float cc[5][4], ss[4]={};
    #pragma unroll
    for(int i=0;i<5;i++) {
        #pragma unroll
        for(int j=0;j<4;j++) {
            auto p=h+i*1024+t*4+j;
            float v=fmaf(pre[0],widen(p[0]),pre[1]*widen(p[hidden]));
            v=fmaf(pre[2],widen(p[2*hidden]),v);
            v=widen(narrow(fmaf(pre[3],widen(p[3*hidden]),v)));
            ss[j]=fmaf(v,v,ss[j]); cc[i][j]=v;
        }
    }
    float sum=prompt_sum((ss[0]+ss[1])+(ss[2]+ss[3]));
    if(lane==0) sums[t/32]=sum;
    __syncthreads();
    sum=sums[t%8]; sum+=flip(sum,4); sum=sum4(sum,1);
    float inv=1.f/sqrtf(sum/hidden+1e-20f);
    #pragma unroll
    for(int i=0;i<5;i++) {
        #pragma unroll
        for(int j=0;j<4;j++) {
            int k=i*1024+t*4+j;
            out[row*hidden+k]=narrow(widen(norm[k])*(cc[i][j]*inv));
        }
    }
    if(t>=32) return;
    float mix=0;
    for(int b=0;b<40;b++) mix+=part[(row*40+b)*32+t];
    float rms=1.f/sqrtf(__shfl_sync(~0u,mix,24)/(4*hidden)+1e-20f);
    float f=fmaf(scale[t<4?0:t<8?1:2],mix*rms,t<24?base[t]:0.f);
    if(t<4) next[row*4+t]=1.f/(1.f+expf(-f))+1e-6f;
    if(t>=4 && t<8) post[row*4+t-4]=2.f/(1.f+expf(-f));
    float v=__shfl_sync(~0u,f,8+t%16);
    float mx=fmaxf(v,flip(v,2)); mx=fmaxf(mx,flip(mx,1));
    v=expf(v-mx);
    v=v/sum4(v,1)+1e-6f;
    for(int i=0;i<20;i++) {
        if(i) v/=sum4(v,1)+1e-6f;
        v/=sum4(v,4)+1e-6f;
    }
    if(t<16) comb[row*16+t]=v;
}

__global__ void gateInputs(const B* x,float* xf,const H* w,float* wf) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    xf[i]=widen(x[i]);
    if(i<experts*hidden) wf[i]=float(w[i]);
}

// Decode L14 FP4 once per incoming half. Both rank shards and every layer
// reuse this cache. Low and high nibbles are separated by 256 dimensions.
__global__ void expand(const uint8_t* codes,const uint8_t* scales,B* cache) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    U b=codes[i];
    #pragma unroll
    for(int h=0;h<2;h++) {
        int pos=(i/256)*512+i%256+256*h;
        U nib=(b>>(4*h))&15, m=nib&7;
        float v=m<2?m*.5f:__uint_as_float(((m/2+126)<<23)|((m&1)<<22));
        cache[pos]=narrow((nib&8?-v:v)*e4m3_decode(scales[pos/16]));
    }
}
__device__ __forceinline__ void bfMma(float4& c,uint4 a,U b0,U b1) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c.x),"+f"(c.y),"+f"(c.z),"+f"(c.w)
        : "r"(a.x),"r"(a.y),"r"(a.z),"r"(a.w),"r"(b0),"r"(b1));
}
__device__ U pack2(B a,B b) { return U(a)|(U(b)<<16); }

// One block per query position. Four warps per 16 heads, each retaining
// 128 dimensions of Q and PV. As in p14_aux_attn.hip, update online softmax
// in 16-key chunks, rounding probabilities to BF16 only for the PV product.
__global__ void attention(const B* q,const B* win,const B* cache,const int64_t* idx,
                          const float* sink,B* out,int start) {
    __shared__ B key[16][520];
    __shared__ float scores[4][32][16];
    __shared__ U prob[32][8];
    __shared__ float alpha[32],den[32];
    __shared__ int valid[16];
    int row=blockIdx.x,t=threadIdx.x,warp=t/32,lane=t%32;
    int head0=warp/4*16, dim0=warp%4*128, h=head0+lane/4, j=lane%4;
    uint4 query[8];
    float4 acc[16]={};
    #pragma unroll
    for(int u=0;u<8;u++) {
        const U* p=reinterpret_cast<const U*>(q+(row*32+h)*512+dim0+16*u)+j;
        query[u]={p[0],p[2048],p[4],p[2052]};
    }
    float mx=-1e30f,total=0;
    for(int c=0;c<40;c++) {
        int r=t/16, col=t%16;
        int k=c<8?row+min(start,127)-127+16*c+r:int(idx[row*512+(c-8)*16+r]);
        if(col==0) valid[r]=k>=0;
        #pragma unroll
        for(int u=0;u<4;u++) {
            int d=8*col+u*128;
            *reinterpret_cast<uint4*>(key[r]+d)=k<0?uint4{}:
                *reinterpret_cast<const uint4*>((c<8?win:cache)+k*512+d);
        }
        __syncthreads();
        #pragma unroll
        for(int b=0;b<2;b++) {
            float4 s[2]={};
            #pragma unroll
            for(int u=0;u<8;u++) {
                const U* p=reinterpret_cast<const U*>(key[lane/4+8*b]+dim0+16*u)+j;
                bfMma(s[u%2],query[u],p[0],p[4]);
            }
            float (*sp)[16]=scores[warp%4];
            int l=8*b+2*j;
            sp[h][l]=s[0].x+s[1].x; sp[h][l+1]=s[0].y+s[1].y;
            sp[h+8][l]=s[0].z+s[1].z; sp[h+8][l+1]=s[0].w+s[1].w;
        }
        __syncthreads();
        int head=t/8, pair=t%8;
        float old=mx,v[2];
        #pragma unroll
        for(int u=0;u<2;u++) {
            int n=pair*2+u;
            float d=scores[0][head][n]+scores[1][head][n]+scores[2][head][n]+scores[3][head][n];
            v[u]=valid[n]?d*0.04419417382415922f:-INFINITY;
            mx=fmaxf(mx,v[u]);
        }
        for(int m=1;m<=4;m*=2) mx=fmaxf(mx,flip(mx,m));
        float a=expf(old-mx), p0=expf(v[0]-mx), p1=expf(v[1]-mx);
        float sum=p0+p1;
        for(int m=1;m<=4;m*=2) sum+=flip(sum,m);
        total=total*a+sum;
        prob[head][pair]=pack2(narrow(p0),narrow(p1));
        if(pair==0) {
            alpha[head]=a;
            if(c==39) den[head]=total+expf(sink[head]-mx);
        }
        __syncthreads();
        uint4 p={prob[h][j],prob[h+8][j],prob[h][j+4],prob[h+8][j+4]};
        #pragma unroll
        for(int u=0;u<16;u++) {
            int d=dim0+8*u+lane/4;
            auto& z=acc[u];
            z.x*=alpha[h]; z.y*=alpha[h]; z.z*=alpha[h+8]; z.w*=alpha[h+8];
            bfMma(z,p,pack2(key[2*j][d],key[2*j+1][d]),pack2(key[2*j+8][d],key[2*j+9][d]));
        }
        __syncthreads();
    }
    #pragma unroll
    for(int u=0;u<16;u++) {
        U* dst=reinterpret_cast<U*>(out+(row*32+h)*512+dim0+8*u)+j;
        auto z=acc[u];
        dst[0]=pack2(narrow(z.x/den[h]),narrow(z.y/den[h]));
        dst[2048]=pack2(narrow(z.z/den[h+8]),narrow(z.w/den[h+8]));
    }
}
} // namespace p14::gpu
