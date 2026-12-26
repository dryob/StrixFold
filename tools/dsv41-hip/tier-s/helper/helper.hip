#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <immintrin.h>
#include "abi.h"
#include "slab.h"
#include <algorithm>
#include <array>
#include <cerrno>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>
#include <fcntl.h>
#include <sys/file.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

using namespace tier_s;
using U64=uint64_t;
static_assert(__BYTE_ORDER__==__ORDER_LITTLE_ENDIAN__ && __atomic_always_lock_free(8,nullptr));
#define HIP(expr) do { const auto hip_status_=(expr); if(hip_status_!=hipSuccess) throw std::runtime_error(std::string(#expr)+": "+hipGetErrorString(hip_status_)); } while(0)
void require(bool yes,const char* why){if(!yes)throw std::runtime_error(why);}
void sys(bool yes,const char* why){if(!yes)throw std::runtime_error(std::string(why)+": "+strerror(errno));}
template<class T> __device__ T gpu_acquire(T* p){return __hip_atomic_load(p,__ATOMIC_ACQUIRE,__HIP_MEMORY_SCOPE_SYSTEM);}
template<class T> __device__ void gpu_release(T* p,T x){__hip_atomic_store(p,x,__ATOMIC_RELEASE,__HIP_MEMORY_SCOPE_SYSTEM);}
U64 ns(){timespec t{};clock_gettime(CLOCK_MONOTONIC,&t);return U64(t.tv_sec)*1000000000+t.tv_nsec;}
volatile sig_atomic_t stopping=0;
void stop(int){stopping=1;}

struct Mapping {
    int fd;
    Slab *cpu=nullptr,*gpu=nullptr;
    Mapping(const char* path,bool server){
        fd=open(path,O_RDWR|O_NOFOLLOW|O_CLOEXEC|(server?O_CREAT:0),0600);
        sys(fd>=0,"open slab");
        if(server)sys(flock(fd,LOCK_EX|LOCK_NB)==0,"lock slab (another helper?)");
        struct stat st{};sys(fstat(fd,&st)==0,"stat slab");
        require(S_ISREG(st.st_mode),"slab must be a regular tmpfs file");
        if(server && st.st_size==0){sys(ftruncate(fd,sizeof(Slab))==0,"size new slab");st.st_size=sizeof(Slab);}
        require(st.st_size==sizeof(Slab),"bad slab size");
        cpu=static_cast<Slab*>(mmap(nullptr,sizeof(Slab),PROT_READ|PROT_WRITE,MAP_SHARED,fd,0));
        sys(cpu!=MAP_FAILED && mlock(cpu,sizeof(Slab))==0,"map/lock slab");
        HIP(hipHostRegister(cpu,sizeof(Slab),hipHostRegisterMapped));
        HIP(hipHostGetDevicePointer(reinterpret_cast<void**>(&gpu),cpu,0));
    }
    ~Mapping(){hipHostUnregister(cpu);munlock(cpu,sizeof(Slab));munmap(cpu,sizeof(Slab));close(fd);}
};

__global__ void receive(Slab* slab,uint4* x,int count,U64* seq){
    const U64 n=gpu_acquire(&slab->req_seq);
    if(!threadIdx.x)*seq=n;
    const auto* src=reinterpret_cast<const uint4*>(slab->x);
    for(int i=threadIdx.x;i<count;i+=blockDim.x)x[i]=src[i];
}
__global__ void reply(Slab* slab,const float4* y,int count,const U64* seq){
    auto* dst=reinterpret_cast<float4*>(slab->y);
    for(int i=threadIdx.x;i<count;i+=blockDim.x)dst[i]=y[i];
    __threadfence_system();
    __syncthreads();
    if(threadIdx.x==0){
        gpu_release(&slab->status,uint32_t(ok));
        gpu_release(&slab->done_seq,*seq);
    }
}
template<class T> __device__ T ld_sys(const T* p){return __hip_atomic_load(p,__ATOMIC_RELAXED,__HIP_MEMORY_SCOPE_SYSTEM);}
template<class T> __device__ void st_sys(T* p,T x){__hip_atomic_store(p,x,__ATOMIC_RELAXED,__HIP_MEMORY_SCOPE_SYSTEM);}
// GPU wall-clock stamps of the drafter graphs (Engine::stamps, a host-mapped coherent line; the counters read them):
// 0 drx_front starts, 7 its block 0 has its rows, 1 its routing starts, 2 the routing is done, 9 / 10 decode_prep /
// gate-up are done (TF_P5_DRX_STAMPS=1 only: two one-thread kernels more), 3 drx_reply starts, 4 the reply is
// published (done_seq stored), 8 the armed head saw the request; 5 / 6 the experts' trellis bytes and places.
// The armed head's handshake (TF_P5_DRX_ARM=1), in the same host page: the CPU writes expected, clears cancel and
// result, then launches the head; drx_wait answers result 1 (it took request `expected`, the layer and rows its graph
// was captured for) or 2 (another request, or cancelled).
struct Arm {U64 expected; uint32_t cancel, result;};
// The drafter graphs' publication: copies `count` float4 of the reply into the slab (0 with the default direct reply:
// grouped_cp epi2's combine wrote the rows there itself), then publishes status and done_seq. publish (TF_P5_DRX_PUBLISH):
//  0 release (default): status as a relaxed system-scope store, done_seq as a system-scope release store: ONE system
//    release (on gfx12 an L2 writeback at system scope), which orders the reply rows (written by epi2, an earlier
//    kernel of the stream: happens-before by the stream order) and status before done_seq. Formally as strong as 2.
//  1 agent: an agent-scope fence between two relaxed system-scope stores, no system writeback at all. Correct only if
//    the slab is mapped uncached for this GPU (its stores go straight to host memory, in order); the slab is
//    hipHostRegister'ed memory, which ROCm maps fine-grained, but that is to be confirmed by a run (verify mode fills
//    y with NaN first). A stale reply would only cost drafts (rank 0's await refuses non-finite rows, not stale ones).
//  2 fence: cadb5fd's: __threadfence_system, then status and done_seq as system release stores (three writebacks).
__global__ void drx_reply(Slab* slab,const float4* y,int count,const U64* seq,U64* st,const int32_t* uids,const int32_t* ucount,
                          const int32_t* k2g,const int32_t* k2u,const int32_t* k2d,int publish,const int* go){
    if(go&&!*go)return;   // an armed head that did not take the request: no reply
    if(st&&!threadIdx.x)st[3]=wall_clock64();
    if(count||publish==2){
        auto* dst=reinterpret_cast<float4*>(slab->y);
        for(int i=threadIdx.x;i<count;i+=blockDim.x)dst[i]=y[i];
        __threadfence_system();
        __syncthreads();
    }
    if(threadIdx.x)return;
    const U64 q=*seq;
    if(publish==1){st_sys(&slab->status,uint32_t(ok));__threadfence();st_sys(&slab->done_seq,q);}
    else if(publish==2){gpu_release(&slab->status,uint32_t(ok));gpu_release(&slab->done_seq,q);}
    else {st_sys(&slab->status,uint32_t(ok));gpu_release(&slab->done_seq,q);}
    if(!st)return;
    st[4]=wall_clock64();
    // after the publication (off the reply's path): the experts' bytes for the stats
    const int n=*ucount;U64 k2=0;
    for(int u=0;u<n;++u){const int e=uids[u];k2+=U64(k2g[e]+k2u[e]+k2d[e]);}
    st[5]=k2*U64(D)*U64(tier_s::W)/16;st[6]=U64(n);
}
__global__ void drx_stamp(U64* st,int i){st[i]=wall_clock64();}
// The armed head's first kernel (TF_P5_DRX_ARM=1): one lane polls the slab's req_seq (relaxed system-scope loads,
// s_sleep between them: one 8-byte read over the bus a microsecond or so) until request arm->expected is there or
// the CPU cancels (about one poll a microsecond). Then it acquires the request once (system scope), checks its layer
// and rows against the graph's,
// tells drx_front (go, device memory: the next kernel) and the CPU (arm->result). No go: drx_front returns at once
// and the head is done (the CPU launches the request's own graph behind it).
__global__ void __launch_bounds__(32) drx_wait(Slab* slab,Arm* arm,int* go,U64* st,uint32_t layer,uint32_t rows){
    if(threadIdx.x)return;
    const U64 want=ld_sys(&arm->expected);
    for(;;){
        if(ld_sys(&slab->req_seq)>=want){
            const U64 q=gpu_acquire(&slab->req_seq);
            const uint32_t l=ld_sys(&slab->layer),r=ld_sys(&slab->rows);
            const int g=q==want&&l==layer&&r==rows;
            if(g&&st)st[8]=wall_clock64();
            *go=g;
            st_sys(&arm->result,g?1u:2u);
            return;
        }
        if(ld_sys(&arm->cancel)){*go=0;st_sys(&arm->result,2u);return;}
        __builtin_amdgcn_s_sleep(32);   // 32 x 64 clocks: about 1 us between two 8-byte reads over the bus
    }
}
static const char* const DRX_SEG[4]={"in+gate","route","experts","publish"};
static const char* const DRX_FINE[3]={"prep","gate_up","down"};
struct Result {U64 ticks; uint32_t code; U64 publish_ticks;};
// One budget for arming, copy/publication and reply; readiness is never bypassed.
__global__ void request(Slab* slab,const uint4* x,uint32_t layer,uint32_t rows,uint32_t epoch,U64 seq,U64 budget,Result* m){
    __shared__ U64 start,publish;
    __shared__ uint32_t armed,code;
    if(!threadIdx.x){
        start=wall_clock64();armed=0;code=0;
        for(;;){
            if(wall_clock64()-start>=budget){code=3;break;}
            if(gpu_acquire(&slab->magic)==magic){
                if(gpu_acquire(&slab->abi)!=abi){code=6;break;}
                const uint32_t active=gpu_acquire(&slab->epoch);
                if(epoch && active!=epoch){code=4;break;}
                if(active){armed=active;break;}
            }
            __builtin_amdgcn_s_sleep(1);
        }
        if(code)*m={wall_clock64()-start,code,0};
    }
    __syncthreads();
    if(code)return;
    auto* dst=reinterpret_cast<uint4*>(slab->x);
    for(unsigned i=threadIdx.x;i<rows*D/8;i+=blockDim.x)dst[i]=x[i];
    __threadfence_system();
    __syncthreads();
    if(threadIdx.x!=0)return;
    if(gpu_acquire(&slab->epoch)!=armed){*m={wall_clock64()-start,4,0};return;}
    if(wall_clock64()-start>=budget){*m={wall_clock64()-start,3,0};return;}
    slab->layer=layer;slab->rows=rows;
    publish=wall_clock64();
    gpu_release(&slab->req_seq,seq);
    for(;;){
        U64 done=gpu_acquire(&slab->done_seq);
        U64 now=wall_clock64();
        if(gpu_acquire(&slab->epoch)!=armed){*m={now-start,4,now-publish};return;}
        if(now-start>=budget){*m={now-start,3,now-publish};return;}
        if(done==seq){*m={now-start,gpu_acquire(&slab->status),now-publish};return;}
        if(done>seq){*m={now-start,5,now-publish};return;}
        __builtin_amdgcn_s_sleep(1);
    }
}

struct Prep {U64 x;int32_t stride;U64 pick,sg,su,xg,xu;int32_t k,slots,e,r;U64 ids,count,members;int32_t maxm;U64 wts,y,add,out;int32_t d,store_y;U64 epoch;};
struct Group {U64 xa,xb,wa,wb,ka,kb,ids,count,members,z;int32_t k,n,p,sk,maxm,slots;tf_ds_exl3_decode_epi ep;};
struct Swiglu {U64 g,u;int64_t ld;U64 h;int64_t ldh;int32_t rows,width;float limit;};
struct Edit {U64 r,g;float alpha;U64 y;int64_t ldy;U64 out;int64_t ldo;int32_t n,accumulate;};
struct EditK {U64 r,g;float alpha;U64 y;int64_t ldy;U64 out;int64_t ldo;int32_t n,accumulate;uint32_t rank;};
static_assert(offsetof(EditK,rank)==sizeof(Edit));
static_assert(sizeof(Prep)==152 && offsetof(Prep,epoch)==144);
static_assert(sizeof(Group)==248 && offsetof(Group,ep)==104);
static_assert(offsetof(Edit,y)==24 && offsetof(Swiglu,limit)==48);
template<class A> void launch(hipFunction_t f,dim3 g,int t,int l,hipStream_t s,A a){
    size_t n=sizeof(a);void* cfg[]={HIP_LAUNCH_PARAM_BUFFER_POINTER,&a,HIP_LAUNCH_PARAM_BUFFER_SIZE,&n,HIP_LAUNCH_PARAM_END};
    HIP(hipModuleLaunchKernel(f,g.x,g.y,g.z,t,1,1,l,s,nullptr,cfg));
}
template<class T>T* ptr(U64 p){return reinterpret_cast<T*>(p);}

// ---- the DSpark drafter stages' MoE (layers L + j, j < DS; only with a drafter pack) -------------------------------
// draft.zig Drafter.moe for a decode window: the gate's logits x @ gate_w^T in fp32 (rowmm_gate's 256-wide chunk sums,
// added in chunk order), the routing (tri_kernels.py _route_row: score sqrt(softplus(logit)), choice by score + bias,
// top DK with the lowest index among ties, weights score / (sum + 1e-20) * routed_scaling, the shared expert in every
// row's last slot at weight 1), then exl3_experts.decode's three launches (decode_prep, grouped_cp epi1 for gate / up,
// grouped_cp epi2 for down and the slots' combine in slot order) with the WHOLE experts (both ranks' halves at once).
constexpr int DS=3, NE=128, DE=NE+1, DK=3, DSL=DK+1, DI=tier_s::W;   // stages, routed, table (shared last), top-k, slots
// gate / up's K splits: exl3_experts.config(D, I, true)[2] = 4 (cands {8,4,4,1}: 5120 % 256 == 0); TF_P5_DRX_SKG
__device__ __forceinline__ float bf16f(uint16_t b){return __uint_as_float(uint32_t(b)<<16);}
// _sqrt_softplus: F.softplus (threshold 20) then sqrt; below -16 exp(lg / 2) directly
__device__ __forceinline__ float drx_score(float lg){return lg<-16.f?expf(0.5f*lg):sqrtf(lg>20.f?lg:log1pf(expf(lg)));}
__device__ __forceinline__ float ld_agent(const float* p){return __hip_atomic_load(p,__ATOMIC_RELAXED,__HIP_MEMORY_SCOPE_AGENT);}
__device__ __forceinline__ float pick4(const float (&v)[4],int q){return q==0?v[0]:q==1?v[1]:q==2?v[2]:v[3];}
// A drafter stage's first launch: the request's rows in, the gate, the routing (one launch for what were three).
// Block c (KC = D / 256 blocks, FT threads) takes the 256-wide chunk c of K: it reads the rows' chunk from `src` (the
// slab: one round trip over the bus for the whole x, the blocks in parallel) into LDS and, with xdst, into the
// device rows decode_prep reads; then wave w computes experts 4 w .. 4 w + 3 of that chunk for every row (a lane 8
// consecutive k: an fma chain, then the wave's xor-shuffle sum; rowmm_parts' S [rows, KC, NE]) into `part`. The block
// that completes the last chunk (cnt, left zero) routes: wave i row i, the logits the chunk sums added from zero in
// chunk order (_route_parts), then _route_row (score sqrt(softplus), choice by score + bias, top DK by the lowest
// index among ties, weights score / (sum + 1e-20) * routed_scaling, the shared expert NE last at weight 1).
// The arithmetic of every logit, score and weight is the one of the earlier drx_gate / drx_route pair.
constexpr int KC=D/256, FT=1024, FW=FT/32;
static_assert(NE==4*FW && R<=FW && D%256==0, "drx_front: 4 experts a wave, a wave a row");
__global__ void __launch_bounds__(FT) drx_front(const uint4* src,uint4* xdst,const __half* w,float* part,const float* bias,
                                                int32_t* pick,float* wts,float scale,int rows,int* cnt,Slab* slab,U64* seq,U64* st,
                                                const int* go,int acq,int slots){
    __shared__ __attribute__((aligned(16))) uint32_t xs_raw[R*32*4];
    __shared__ int last;
    uint4 (*xs)[32]=reinterpret_cast<uint4 (*)[32]>(xs_raw);
    const int c=blockIdx.x,t=threadIdx.x,wave=t>>5,lane=t&31;
    if(go&&!*go){   // the armed head's drx_wait found another request (or was cancelled): every pick none, so that
        // decode_prep finds no expert and grouped_cp's programs return at once; drx_reply does not publish
        if(!c)for(int i=t;i<rows*slots;i+=FT)pick[i]=-1;
        return;
    }
    if(st&&!c&&!t)st[0]=wall_clock64();
    // the request's rows from the slab (acq, TF_P5_DRX_ACQUIRE): 1 block (default): thread 0 of each block acquires
    // req_seq (system scope: on gfx12 an invalidate at system scope), the barrier orders its waves' loads after it;
    // 2 lane: every lane that loads acquires first (cadb5fd's: rows waves x 20 blocks of system invalidates);
    // 0 relaxed: no acquire, the rows read with relaxed system-scope 8-byte loads (they bypass the GPU's caches; the
    // request was observed before this kernel started: by the CPU before its launch, or by drx_wait, the kernel before)
    if(slab&&acq==1&&!t){const U64 n=gpu_acquire(&slab->req_seq);if(!c)*seq=n;}
    if(slab&&acq==0&&!c&&!t)*seq=ld_sys(&slab->req_seq);
    __syncthreads();
    if(t<rows*32){
        if(slab&&acq==2){const U64 n=gpu_acquire(&slab->req_seq);if(!c&&!t)*seq=n;}
        const size_t at=size_t(wave)*(D/8)+c*32+lane;
        uint4 v;
        if(slab&&acq==0){
            const U64* p=reinterpret_cast<const U64*>(src+at);
            U64* q=reinterpret_cast<U64*>(&v);q[0]=ld_sys(p);q[1]=ld_sys(p+1);
        } else v=src[at];
        xs[wave][lane]=v;
        if(xdst)xdst[at]=v;
    }
    __syncthreads();
    if(st&&!c&&!t)st[7]=wall_clock64();   // block 0 has its rows (the bus round trip of one 256-wide chunk of every row)
#pragma unroll
    for(int a=0;a<4;++a){
        const int e=4*wave+a;
        const uint4 wv=*reinterpret_cast<const uint4*>(w+size_t(e)*D+c*256+8*lane);
        const __half* wh=reinterpret_cast<const __half*>(&wv);
        float wf[8];
#pragma unroll
        for(int j=0;j<8;++j)wf[j]=__half2float(wh[j]);
#pragma unroll
        for(int i=0;i<R;++i){
            if(i<rows){
                const uint4 xv=xs[i][lane];
                const uint16_t* xh=reinterpret_cast<const uint16_t*>(&xv);
                float s=0.f;
#pragma unroll
                for(int j=0;j<8;++j)s=fmaf(wf[j],bf16f(xh[j]),s);
#pragma unroll
                for(int o=16;o;o>>=1)s+=__shfl_xor(s,o,32);
                if(!lane)part[(size_t(i)*KC+c)*NE+e]=s;
            }
        }
    }
    __threadfence();
    __syncthreads();
    if(!t){last=atomicAdd(cnt,1)==KC-1;if(last)*cnt=0;}
    __syncthreads();
    if(!last)return;
    __threadfence();
    if(st&&!t)st[1]=wall_clock64();
    if(wave<rows){
        const int i=wave;
        float sc[4],sel[4];
#pragma unroll
        for(int q=0;q<4;++q){
            const int e=lane+32*q;
            float lg=0.f;
            for(int k=0;k<KC;++k)lg+=ld_agent(part+(size_t(i)*KC+k)*NE+e);
            sc[q]=drx_score(lg);sel[q]=sc[q]+bias[e];
        }
        int id[DK];float v[DK],tot=0.f;
#pragma unroll
        for(int k=0;k<DK;++k){
            float bv=-INFINITY;int bi=NE;
#pragma unroll
            for(int q=0;q<4;++q)if(sel[q]>bv){bv=sel[q];bi=lane+32*q;}   // a lane's lowest index among its ties
#pragma unroll
            for(int o=16;o;o>>=1){
                const float ov=__shfl_xor(bv,o,32);const int oi=__shfl_xor(bi,o,32);
                if(ov>bv||(ov==bv&&oi<bi)){bv=ov;bi=oi;}
            }
            if(bi>=NE)bi=0;
            const float vv=__shfl(pick4(sc,bi>>5),bi&31,32);
            id[k]=bi;v[k]=vv;tot+=vv;
            if(lane==(bi&31)){
#pragma unroll
                for(int q=0;q<4;++q)if(q==(bi>>5))sel[q]=-INFINITY;
            }
        }
        if(!lane){   // slots DSL: the shared expert last at weight 1; slots DK (a routed-only request): no shared slot
            for(int k=0;k<DK;++k){pick[i*slots+k]=id[k];wts[i*slots+k]=v[k]/(tot+1e-20f)*scale;}
            if(slots>DK){pick[i*slots+DK]=NE;wts[i*slots+DK]=1.f;}
        }
    }
    __syncthreads();
    if(st&&!t)st[2]=wall_clock64();
}

struct Engine {
    struct Linear {U64 t,su,sv,tp,kp;int k2;};
    struct Layer {Linear w[3];U64 r=0,g=0;float alpha=0;uint32_t rank=0;};
    // a drafter stage: exl3_experts' tables (weights.zig Experts) of its 129 whole experts, the gate and its bias
    struct Stage {U64 tp[3],k2[3],suh_g,suh_u,svh_g,svh_u,suh_d,svh_d,gate_w,gate_b;};
    hipStream_t stream{};
    hipStream_t dstream{};   // the drafter graphs' (and armed heads') own stream: a head's no-op chain after a request of
                             // another class never sits in front of a shared-expert graph
    hipModule_t ex{},dense{},drx{};
    hipFunction_t prep{},gu{},down{},rot{},gl[2]{},swi{},edit{},edit_k{};
    hipFunction_t dprep{},dgu{},ddown{};
    // drafter options (environment, read at start; the defaults keep cadb5fd's computation):
    //  TF_P5_DRX_SKG (4): gate / up's K splits (4, 8, 16 or 20: 320 k tiles over SKG splits x 4 waves)
    //  TF_P5_DRX_K2 ("2_16"): the grouped_cp instance, "2_16" or "8_12" (needs every expert's K2 in 8..12; drx.hip
    //    instantiates both; 8_12's LDS ring is 6 KiB instead of 8 KiB a block)
    //  TF_P5_DRX_ACQUIRE (1): how drx_front acquires the request (drx_front's comment); TF_P5_DRX_PUBLISH (0): how
    //    drx_reply publishes (its comment); TF_P5_DRX_STAMPS (0): 1 adds two stamp kernels (prep, gate / up done),
    //    off writes no stamp at all (each is a store over the bus that the publication's release waits for)
    //  TF_P5_DRX_ROUTED_ONLY (0): 1 also serves layers L+DS .. L+2DS-1 (43-45): stage j's 3 routed experts only
    //    (no shared slot: the ranks add the stage's shared expert themselves)
    //  TF_P5_DRX_ARM (0): 1 launches the predicted next drafter request's graph ahead (server(): the armed head)
    int skg=4,acq=1,publish=0;bool stamped=true,fine=false,routed_only=false,arm_on=false,k2_812=false;
    std::array<Layer,L> layers{};
    std::array<Stage,DS> stages{};
    bool drafter=false;float dscale=0,dlimit=0;
    // TF_P5_DRX_REPLY=copy: the drafter graphs' combine writes device rows and a kernel copies them into the slab (the
    // first version's path); unset / "direct": epi2's combine writes the reply rows into the slab itself.
    bool drx_direct=true;
    std::vector<void*> memory;
    U64 x,y,xg,xu,xd,z,ids,count,members,epoch,ready,readycnt,gucnt,dcnt,pick;
    U64 g,u,h,raw,counters[3];
    // the drafter's decode scratch (exl3_experts.DecodeScratch at R rows of DSL slots), logits, picks and weights
    U64 dseq,dxr,dyo,dpart,dfcnt,dpick,dmw,dxg,dxu,dxd,dz,dy,dcnt_gu,dcnt_d,depoch,dready,dready_cnt,dids,dcount,dmembers;
    hipGraphExec_t graphs[L][R]{};
    hipGraphExec_t dgraphs[2*DS][R]{};   // [stage][rows]; DS.. : the routed-only requests
    hipGraphExec_t heads[2*DS][R]{};     // the armed heads (TF_P5_DRX_ARM): drx_wait, then the same stage
    Arm* arm=nullptr;Arm* arm_dev=nullptr;U64 go=0;
    Slab* slab;
    U64 request_seq;
    // the drafter graphs' GPU stamps (drx_front, drx_reply): host-mapped, coherent; the server reads them after each graph
    volatile U64* stamps=nullptr;U64* stamps_dev=nullptr;
    int W=tier_s::W;
    U64 edit_id=0;
    bool bound_edit=false;
    U64 alloc(size_t n,const void* p=nullptr){
        void* q;HIP(hipMalloc(&q,n));memory.push_back(q);
        if(p)HIP(hipMemcpy(q,p,n,hipMemcpyHostToDevice));else HIP(hipMemset(q,0,n));
        return U64(q);
    }
    template<class T> U64 upload(const T& v){return alloc(sizeof(T),&v);}
    int layers_served() const {return L+(drafter?DS*(routed_only?2:1):0);}
    Engine(const char* arch,const char* weights,const char* kit,Slab* slab,const char* drafter_pack=nullptr):slab(slab){
        HIP(hipStreamCreateWithFlags(&stream,hipStreamNonBlocking));
        HIP(hipStreamCreateWithFlags(&dstream,hipStreamNonBlocking));
        auto mod=[&](hipModule_t* out,const char* kind){HIP(hipModuleLoad(out,(std::string(kit)+"/"+kind+"-"+arch+".hsaco").c_str()));};
        mod(&ex,"subset");mod(&dense,"dense");
        auto fn=[&](hipFunction_t* f,hipModule_t m,const char* name){HIP(hipModuleGetFunction(f,m,("tf_ds_"+std::string(name)).c_str()));};
        fn(&prep,ex,"exl3_experts_decode_prep");fn(&gu,ex,"exl3_experts_grouped_cp_lo2_hi10_epi1");
        fn(&down,ex,"exl3_experts_grouped_cp_lo2_hi10_epi2");
        fn(&rot,ex,"exl3_rot_many");fn(&gl[0],ex,"exl3_glinear_k8_w4");fn(&gl[1],ex,"exl3_glinear_k10_w4");
        fn(&swi,dense,"dense_swiglu");fn(&edit,dense,"dense_edit");
        std::ifstream f(weights,std::ios::binary);
        auto read=[&](void* to,size_t n){require(bool(f.read(static_cast<char*>(to),n)),"truncated weights");};
        char tag[8];uint32_t dims[4];read(tag,8);read(dims,16);
        const bool v1=!memcmp(tag,"TFP5WG01",8),v2=!memcmp(tag,"TFP5WG02",8);
        require((v1||v2)&&dims[0]==L&&dims[1]==D&&(dims[2]==tier_s::W||(!slab&&dims[2]==tier_s::W/2))&&!dims[3],"wrong weight pack format");
        W=dims[2];
        if(v2){read(&edit_id,8);bound_edit=true;}
        std::vector<char> buf(size_t(D)*W*10/16);
        auto dev=[&](size_t n){if(n>buf.size())buf.resize(n);read(buf.data(),n);return alloc(n,buf.data());};
        for(int l=0;l<L;++l){
            auto& a=layers[l];read(&a.rank,4);
            require(a.rank<=uint32_t(v1?1:D),"invalid shared edit rank");
            if(a.rank>1&&!edit_k)fn(&edit_k,dense,"dense_edit_k");
            for(int j=0;j<3;++j){
                auto& w=a.w[j];read(&w.k2,4);require(w.k2==8||w.k2==10,"invalid K2");
                int k=j==2?W:D,n=j==2?D:W;
                w.t=dev(size_t(k)*n*w.k2/16);w.su=dev(2*k);w.sv=dev(2*n);
                if(!a.rank){w.tp=upload(w.t);w.kp=upload(w.k2);}
            }
            require(a.w[0].k2==a.w[1].k2,"gate/up K2 mismatch");
            if(a.rank){a.r=dev(4*size_t(a.rank)*D);a.g=dev(4*D);read(&a.alpha,4);require(std::isfinite(a.alpha),"nonfinite alpha");}
        }
        require(f.peek()==std::char_traits<char>::eof()&&!f.bad(),"trailing weight data");
        x=alloc(2*R*D);y=alloc(4*R*D);xg=alloc(2*R*D);xu=alloc(2*R*D);xd=alloc(2*R*W);
        z=alloc(4*16*R*W);request_seq=alloc(8);ids=alloc(4);count=alloc(4);members=alloc(4*R);epoch=alloc(4);
        ready=alloc(4);readycnt=alloc(4);gucnt=alloc(4*(W/128));dcnt=alloc(4*R*(D/128));pick=alloc(4*R);
        g=alloc(4*R*W);u=alloc(4*R*W);h=alloc(2*R*W);raw=alloc(4*R*D);
        for(auto& c:counters)c=alloc(4*(D/128));
        if(drafter_pack&&*drafter_pack)load_drafter(arch,drafter_pack,kit);
        {const char* rm=getenv("TF_P5_DRX_REPLY");drx_direct=!rm||!*rm||!strcmp(rm,"direct");
         require(drx_direct||!strcmp(rm,"copy"),"TF_P5_DRX_REPLY: direct or copy");}
        {void* sp;HIP(hipHostMalloc(&sp,4096,hipHostMallocMapped|hipHostMallocCoherent));memset(sp,0,4096);
         stamps=static_cast<volatile U64*>(sp);HIP(hipHostGetDevicePointer(reinterpret_cast<void**>(&stamps_dev),sp,0));}
        // Host->VRAM copies are synchronous; also complete HIP initialization before readiness.
        HIP(hipDeviceSynchronize());
    }
    // The drafter pack (stage_draft.py, tag TFP5DX01; its docstring has the layout) and the drx module's kernels.
    void load_drafter(const char* arch,const char* path,const char* kit){
        HIP(hipModuleLoad(&drx,(std::string(kit)+"/drx-"+arch+".hsaco").c_str()));
        auto fn=[&](hipFunction_t* f,const char* name){HIP(hipModuleGetFunction(f,drx,("tf_ds_"+std::string(name)).c_str()));};
        fn(&dprep,"exl3_experts_decode_prep");
        auto env=[](const char* k,const char* d){const char* v=getenv(k);return std::string(v&&*v?v:d);};
        skg=std::stoi(env("TF_P5_DRX_SKG","4"));require(skg>0&&(D/16)%(4*skg)==0,"TF_P5_DRX_SKG: a divisor of 80 (4, 5, 8, 10, 16, 20)");
        acq=std::stoi(env("TF_P5_DRX_ACQUIRE","1"));require(acq>=0&&acq<=2,"TF_P5_DRX_ACQUIRE: 0, 1 or 2");
        publish=std::stoi(env("TF_P5_DRX_PUBLISH","0"));require(publish>=0&&publish<=2,"TF_P5_DRX_PUBLISH: 0, 1 or 2");
        {const std::string sm=env("TF_P5_DRX_STAMPS","0");require(sm=="0"||sm=="1"||sm=="off","TF_P5_DRX_STAMPS: 0, 1 or off");
         fine=sm=="1";stamped=sm!="off";}routed_only=env("TF_P5_DRX_ROUTED_ONLY","0")=="1";arm_on=env("TF_P5_DRX_ARM","0")=="1";
        const std::string kr=env("TF_P5_DRX_K2","2_16");require(kr=="2_16"||kr=="8_12","TF_P5_DRX_K2: 2_16 or 8_12");k2_812=kr=="8_12";
        const std::string cp=k2_812?"exl3_experts_grouped_cp_lo8_hi12":"exl3_experts_grouped_cp_lo2_hi16";
        fn(&dgu,(cp+"_epi1").c_str());fn(&ddown,(cp+"_epi2").c_str());
        std::ifstream f(path,std::ios::binary);require(bool(f),"cannot open the drafter pack");
        auto read=[&](void* to,size_t n){require(bool(f.read(static_cast<char*>(to),n)),"truncated drafter pack");};
        char tag[8];uint32_t dims[6];float consts[2];read(tag,8);read(dims,24);read(consts,8);
        require(!memcmp(tag,"TFP5DX01",8)&&dims[0]==DS&&dims[1]==D&&dims[2]==DI&&dims[3]==DE&&dims[4]==DK&&!dims[5],"wrong drafter pack format");
        dscale=consts[0];dlimit=consts[1];
        require(std::isfinite(dscale)&&dscale>0&&dlimit==10.f,"bad drafter routing constants");
        std::vector<char> buf(64<<20);
        auto dev=[&](size_t n){require(n<=buf.size(),"drafter table too large");read(buf.data(),n);return alloc(n,buf.data());};
        for(int j=0;j<DS;++j){
            auto& s=stages[j];
            uint32_t idx;read(&idx,4);require(idx==uint32_t(j),"drafter stage out of order");
            std::array<std::array<int32_t,DE>,3> k2;
            for(auto& m:k2){read(m.data(),4*DE);for(int v:m)require(v>=(k2_812?8:2)&&v<=(k2_812?12:16),"drafter K2 outside the grouped_cp instance's range");}
            U64 total;read(&total,8);
            U64 want=0;for(auto& m:k2)for(int v:m)want+=U64(D)*DI*v/16;
            require(total==want,"drafter trellis size mismatch");
            s.gate_w=dev(2*size_t(NE)*D);
            s.gate_b=dev(4*NE);
            s.suh_g=dev(2*size_t(DE)*D);s.suh_u=dev(2*size_t(DE)*D);
            s.svh_g=dev(2*size_t(DE)*DI);s.svh_u=dev(2*size_t(DE)*DI);
            s.suh_d=dev(2*size_t(DE)*DI);s.svh_d=dev(2*size_t(DE)*D);
            // one buffer: gate trellises of every expert, then up, then down (pack_trellises), each 16-byte aligned
            void* base;HIP(hipMalloc(&base,total));memory.push_back(base);
            U64 at=0;
            for(int m=0;m<3;++m){
                std::array<int64_t,DE> ptrs;
                for(int e=0;e<DE;++e){
                    const U64 n=U64(D)*DI*k2[m][e]/16;
                    ptrs[e]=int64_t(U64(base)+at);
                    for(U64 done=0;done<n;){
                        const size_t c=std::min<U64>(buf.size(),n-done);read(buf.data(),c);
                        HIP(hipMemcpy(static_cast<char*>(base)+at+done,buf.data(),c,hipMemcpyHostToDevice));done+=c;
                    }
                    at+=n;
                }
                s.tp[m]=alloc(sizeof(ptrs),ptrs.data());s.k2[m]=alloc(4*DE,k2[m].data());
            }
            require(at==total,"drafter trellis accounting");
        }
        require(f.peek()==std::char_traits<char>::eof()&&!f.bad(),"trailing drafter pack data");
        // DecodeScratch.sizes(R, DSL, D, I, DE): p = R DSL member rows, maxu = min(p, DE) expert places
        constexpr int P=R*DSL, MAXU=P<DE?P:DE;
        dxr=alloc(2*size_t(R)*D);   // the drafter's own copy of the request rows (decode_prep reads it): never the
                                    // shared graphs' x, so a drafter chain on dstream and a shared graph never share a buffer
        dseq=alloc(8);   // the drafter graphs' request sequence (the shared graphs keep request_seq)
        dyo=alloc(4*size_t(R)*D);   // TF_P5_DRX_REPLY=copy: the combine's rows before their copy (not the shared y)
        dpart=alloc(4*size_t(R)*KC*NE);dfcnt=alloc(4);dpick=alloc(4*P);dmw=alloc(4*P);
        dxg=alloc(2*size_t(P)*D);dxu=alloc(2*size_t(P)*D);dxd=alloc(2*size_t(P)*DI);
        dz=alloc(4*size_t(std::max(2*skg*DI,D))*P);dy=alloc(4*size_t(P)*D);
        dcnt_gu=alloc(4*MAXU*(DI/128));dcnt_d=alloc(4*R*(D/128));depoch=alloc(4);
        dready=alloc(4*MAXU);dready_cnt=alloc(4*MAXU);dids=alloc(4*MAXU);dcount=alloc(4);
        dmembers=alloc(4*MAXU*((R+127)/128*128));HIP(hipMemset(ptr<void>(dmembers),0xff,4*MAXU*((R+127)/128*128)));
        go=alloc(4);
        {void* ap;HIP(hipHostMalloc(&ap,4096,hipHostMallocMapped|hipHostMallocCoherent));memset(ap,0,4096);
         arm=static_cast<Arm*>(ap);HIP(hipHostGetDevicePointer(reinterpret_cast<void**>(&arm_dev),ap,0));}
        drafter=true;
    }
    ~Engine(){
        for(auto& per_layer:graphs)for(auto ge:per_layer)if(ge)hipGraphExecDestroy(ge);
        for(auto& per_stage:dgraphs)for(auto ge:per_stage)if(ge)hipGraphExecDestroy(ge);
        for(auto& per_stage:heads)for(auto ge:per_stage)if(ge)hipGraphExecDestroy(ge);
        if(arm)hipHostFree(arm);
        for(auto p:memory)hipFree(p);
        if(stamps)hipHostFree(const_cast<U64*>(stamps));
        if(drx)hipModuleUnload(drx);
        hipModuleUnload(dense);hipModuleUnload(ex);hipStreamDestroy(dstream);hipStreamDestroy(stream);
    }
    // Drafter.moe of stage j for r rows (r < exact_rows: exl3_experts.decode): out = each row's slots weighted, summed.
    // Four launches: drx_front (rows in, gate, routing), then exl3_experts.decode's three (decode_prep, grouped_cp
    // epi1 for gate / up, grouped_cp epi2 for down and the slots' combine into out). src: the rows (the slab's in a
    // graph, x eagerly), copied by drx_front to dxr, which decode_prep reads; out: y, or the slab's y. slots: DSL (the shared expert in
    // the last slot) or DK (routed only). gp: an armed head's go flag (null: always). decode_prep gets no wts: its
    // combine of rows that route no slot never runs on a routed row, and an armed head that did not take the request
    // (every pick -1) must not write out.
    void moe(int j,int r,const void* src,U64 out,Slab* sl=nullptr,U64* st=nullptr,int slots=DSL,U64 gp=0){
        const auto& s=stages[j];
        const int p=r*slots, maxu=std::min(p,DE), mt=(r+15)/16;
        hipLaunchKernelGGL(drx_front,dim3(KC),dim3(FT),0,stream,static_cast<const uint4*>(src),ptr<uint4>(dxr),
                           ptr<const __half>(s.gate_w),ptr<float>(dpart),ptr<const float>(s.gate_b),ptr<int32_t>(dpick),
                           ptr<float>(dmw),dscale,r,ptr<int>(dfcnt),sl,ptr<U64>(dseq),st,ptr<const int>(gp),sl?acq:1,slots);
        Prep pp={dxr,D,dpick,s.suh_g,s.suh_u,dxg,dxu,D,slots,DE,r,dids,dcount,dmembers,r,0,dy,0,out,D,1,depoch};
        Group v={dxg,dxu,s.tp[0],s.tp[1],s.k2[0],s.k2[1],dids,dcount,dmembers,dz,D,DI,p,skg,r,slots,{}};
        v.ep.pick=dpick;v.ep.E=DE;v.ep.svh_g=s.svh_g;v.ep.svh_u=s.svh_u;v.ep.suh_d=s.suh_d;v.ep.xd=dxd;v.ep.limit=dlimit;
        v.ep.act_mode=1;v.ep.store_y=1;v.ep.cnt=dcnt_gu;v.ep.ready=dready;v.ep.ready_cnt=dready_cnt;v.ep.epoch=depoch;
        v.ep.discard=8*skg<=32;
        Group d={dxd,dxd,s.tp[2],s.tp[2],s.k2[2],s.k2[2],dids,dcount,dmembers,dz,DI,D,p,1,r,slots,{}};
        d.ep.pick=dpick;d.ep.E=DE;d.ep.svh_d=s.svh_d;d.ep.y=dy;d.ep.wts=dmw;d.ep.out=out;d.ep.act_mode=1;d.ep.store_y=1;
        d.ep.cnt=dcnt_d;d.ep.ready=dready;d.ep.ready_cnt=dready_cnt;d.ep.epoch=depoch;d.ep.discard=4*slots<=32;
        launch(dprep,dim3(1+(p*(D/128)*2+7)/8),256,2*p*4,stream,pp);
        if(st&&fine)hipLaunchKernelGGL(drx_stamp,dim3(1),dim3(1),0,stream,st,9);
        launch(dgu,dim3(maxu,DI/128,2*skg*mt),128,0,stream,v);
        if(st&&fine)hipLaunchKernelGGL(drx_stamp,dim3(1),dim3(1),0,stream,st,10);
        launch(ddown,dim3(maxu,D/128,mt),128,0,stream,d);
    }
    void plain(const Layer& a,int r){
        // One expert, one weight-1 slot per row. EPI2 writes slot y directly (no combine).
        Prep p={x,D,pick,a.w[0].su,a.w[1].su,xg,xu,D,1,1,r,ids,count,members,r,0,0,0,0,D,0,epoch};
        Group v={xg,xu,a.w[0].tp,a.w[1].tp,a.w[0].kp,a.w[1].kp,ids,count,members,z,D,W,r,4,r,1,{}};
        v.ep.pick=pick;v.ep.E=1;v.ep.svh_g=a.w[0].sv;v.ep.svh_u=a.w[1].sv;v.ep.suh_d=a.w[2].su;
        v.ep.xd=xd;v.ep.limit=10;v.ep.act_mode=1;v.ep.cnt=gucnt;v.ep.ready=ready;v.ep.ready_cnt=readycnt;v.ep.epoch=epoch;v.ep.discard=1;
        Group d={xd,xd,a.w[2].tp,a.w[2].tp,a.w[2].kp,a.w[2].kp,ids,count,members,z,W,D,r,1,r,1,{}};
        d.ep.pick=pick;d.ep.E=1;d.ep.svh_d=a.w[2].sv;d.ep.y=y;d.ep.ready=ready;d.ep.epoch=epoch;
        launch(prep,dim3(1+10*r),256,8*r,stream,p);
        launch(gu,dim3(1,W/128,8),128,0,stream,v);
        launch(down,dim3(1,D/128),128,0,stream,d);
    }
    void linear(int r,const Layer& a,bool is_down){
        // StrixFold exl3_linear.plan: WK=4; down at width 1152 needs SK=2 (72 K tiles).
        int base=is_down?2:0, calls=is_down?1:2, k=is_down?W:D, n=is_down?D:W;
        int sk=is_down?(W==tier_s::W?4:2):8;
        tf_ds_exl3_rargs ra{};tf_ds_exl3_gargs ga{};
        ra.n=ga.n=calls;ra.M=ga.M=r;ga.discard=1;
        for(int j=0;j<calls;++j){
            const auto& w=a.w[base+j];U64 rotated=j?xu:xg;
            ra.l[j]={is_down?h:x,w.su,rotated,k,1,k,j*r*(k/128),0};
            auto& b=ga.l[j];b.xh=rotated;b.T=w.t;b.svh=w.sv;b.y=is_down?raw:(j?u:g);
            b.Z=z+size_t(j)*sk*r*n*4;b.counters=counters[base+j];b.ldx=k;b.ldy=n;
            b.stride_k=32*w.k2;b.stride_nb=(k/16)*b.stride_k;
            b.y_dtype=2;b.K=k;b.N=n;b.SK=sk;b.first=j*(n/128)*sk;
        }
        launch(rot,dim3((calls*r*(k/128)+3)/4),128,0,stream,ra);
        launch(gl[a.w[base].k2==10],dim3(calls*(n/128)*sk),128,4*std::min(r,8)*128*4,stream,ga);
    }
    void compute(int layer,int r){
        const auto& a=layers[layer];
        if(!a.rank){plain(a,r);return;}
        linear(r,a,false);
        launch(swi,dim3((r*W+255)/256),256,0,stream,Swiglu{g,u,W,h,W,r,W,10});
        linear(r,a,true);
        if(a.rank==1)launch(edit,dim3(r),256,0,stream,Edit{a.r,a.g,a.alpha,raw,D,y,D,D,0});
        else launch(edit_k,dim3(r),256,4*a.rank,stream,EditK{a.r,a.g,a.alpha,raw,D,y,D,D,0,a.rank});
    }
    // a request's layer: 0 .. L-1 the target's shared experts (as before), L .. L+DS-1 a drafter stage's whole MoE
    // layers L .. L+DS-1: stage l-L whole; L+DS .. L+2DS-1 (TF_P5_DRX_ROUTED_ONLY): stage l-L-DS, routed slots only
    static int stage_of(int l){return (l-L)%DS;}
    static int slots_of(int l){return l-L<DS?DSL:DK;}
    void run(int l,int r){if(l<L)compute(l,r);else moe(stage_of(l),r,ptr<void>(x),y,nullptr,nullptr,slots_of(l));}
    hipGraphExec_t& graph_of(int l,int r){return l<L?graphs[l][r-1]:dgraphs[l-L][r-1];}
    hipStream_t stream_of(int l){return l<L?stream:dstream;}
    // a drafter request's graph body: the stage, then the publication (head: an armed head's, with drx_wait first)
    void drafter_body(int l,int r,bool head){
        const U64 sx=U64(slab)+offsetof(Slab,x),sy=U64(slab)+offsetof(Slab,y);   // device addresses of the slab's rows
        U64* st=stamped?stamps_dev:nullptr;
        if(head)hipLaunchKernelGGL(drx_wait,dim3(1),dim3(32),0,stream,slab,arm_dev,ptr<int>(go),st,uint32_t(l),uint32_t(r));
        moe(stage_of(l),r,ptr<void>(sx),drx_direct?sy:dyo,slab,st,slots_of(l),head?go:0);
        const auto& sg=stages[stage_of(l)];
        hipLaunchKernelGGL(drx_reply,dim3(1),dim3(256),0,stream,slab,ptr<float4>(dyo),drx_direct?0:r*D/4,ptr<U64>(dseq),st,
                           ptr<const int32_t>(dids),ptr<const int32_t>(dcount),ptr<const int32_t>(sg.k2[0]),ptr<const int32_t>(sg.k2[1]),
                           ptr<const int32_t>(sg.k2[2]),publish,ptr<const int>(head?go:0));
    }
    void capture_head(int l,int r){
        HIP(hipStreamBeginCapture(stream,hipStreamCaptureModeThreadLocal));
        drafter_body(l,r,true);
        hipGraph_t graph{};HIP(hipStreamEndCapture(stream,&graph));
        HIP(hipGraphInstantiate(&heads[l-L][r-1],graph,nullptr,nullptr,0));HIP(hipGraphDestroy(graph));
    }
    void capture(int l,int r){
        HIP(hipStreamBeginCapture(stream,hipStreamCaptureModeThreadLocal));
        if(l>=L){   // a drafter stage: the rows straight from the slab, the reply into it (or through y), the publication
            drafter_body(l,r,false);
        } else {    // layers 0..39: as before
        hipLaunchKernelGGL(receive,dim3(1),dim3(256),0,stream,slab,ptr<uint4>(x),r*D/8,ptr<U64>(request_seq));
        run(l,r);
        hipLaunchKernelGGL(reply,dim3(1),dim3(256),0,stream,slab,ptr<float4>(y),r*D/4,ptr<U64>(request_seq));
        }
        hipGraph_t graph{};HIP(hipStreamEndCapture(stream,&graph));
        HIP(hipGraphInstantiate(&graph_of(l,r),graph,nullptr,nullptr,0));HIP(hipGraphDestroy(graph));
    }
};

// ---- request counters (always on; printed on SIGTERM / SIGINT before exit and, with TF_P5_STATS_EVERY=N, every N
// requests) -----------------------------------------------------------------------------------------------------------
// Per class (0: layers 0..L-1, the target's shared experts; 1: layers L.., the drafter stages) and per rows: requests,
// the time from the request seen by the poll to the graph's completion seen by hipStreamQuery (an upper bound of
// "seen to published": the GPU publishes done_seq inside the graph, before the completion signal), mean / p50 / p99 /
// max (2 us buckets up to 8 ms; p50 / p99 are bucket upper bounds), the CPU time of hipGraphLaunch, and the requests
// that met the sleeping poll (TF_P5_IDLE_SLEEP_US). The drafter graphs add GPU wall-clock stamps (Engine::stamps):
// in+gate (drx_front: the rows over the bus and the gate's chunk sums, up to its last block), route (that block's
// routing), experts (decode_prep, gate / up, down and the combine: writing the reply rows), publish (drx_reply: the
// system fence; with TF_P5_DRX_REPLY=copy the reply's copy too), and "other" = seen-to-done minus the GPU's first-to-last
// stamp (hipGraphLaunch, the first kernel's dispatch, the completion's observation by hipStreamQuery). A request an
// armed head took (TF_P5_DRX_ARM) starts on the GPU before the CPU sees it: its seen->done and other are then smaller
// than the request's real time (rank 0's publish-to-seen is the number to compare); `armed` counts them.
// seen->pub: from the request seen to its done_seq seen in the slab by the CPU's completion loop (the reply's
// publication as rank 0 sees it, within a poll); tail: from there to the graph's completion seen (not on rank 0's
// path, but the helper polls for the next request only after it). For the drafter, pre = seen->pub minus the GPU span
// (stamp 0 to 4): the CPU's hipGraphLaunch, the queue's dispatch of the first kernel and the publication's visibility,
// i.e. what the armed head removes; other = pre + tail.
// Cost: two vDSO clock reads more a request (one before hipGraphLaunch, one after it returns), the rest after the
// completion is seen (the reply is already published by then): a few adds, one histogram line, and for a drafter
// stage five reads of a host-mapped line. No syscall. TF_P5_STATS_EVERY's print is a write() after a request: a request
// arriving during it waits for it (tens of us); keep N large or 0 (the default: off).
struct Hist {
    static constexpr int NB=4096; static constexpr U64 W=2000;   // 2 us buckets, the last one open-ended
    U64 n=0,sum=0,max=0; uint32_t b[NB]{};
    void add(U64 v){++n;sum+=v;max=std::max(max,v);++b[std::min<U64>(v/W,NB-1)];}
    double pct(int p) const {
        U64 want=(n*p+99)/100,acc=0;
        for(int i=0;i<NB;++i){acc+=b[i];if(acc>=want)return i==NB-1?max/1e3:(i+1)*W/1e3;}
        return max/1e3;
    }
};
struct Seg {U64 sum=0,max=0; void add(U64 v){sum+=v;max=std::max(max,v);}};
struct Stats {
    static constexpr int NS=4;
    Hist total[2][R], pub[2][R]; Seg launch[2][R], tail[2][R], pre[R]; U64 slept[2][R]{};
    Seg gpu[R][NS], other[R], rows_in[R], fine[R][3]; U64 gpu_n[R]{},places[R]{},bytes[R]{},fine_n[R]{};
    U64 hit[2*DS][R]{},miss_other[2]{},miss_cancel=0,arm_timeout=0;
    U64 bad=0,since=0,start=ns(); int rate_khz=1;
    U64 finish_5_10ms[2]{},finish_gt10ms[2]{};
    void count_slow_finish(int c, U64 elapsed_ns) {
        if(elapsed_ns>10000000ULL)__atomic_fetch_add(&finish_gt10ms[c],1ULL,__ATOMIC_RELAXED);
        else if(elapsed_ns>=5000000ULL)__atomic_fetch_add(&finish_5_10ms[c],1ULL,__ATOMIC_RELAXED);
    }
    void print(const char* why) const {
        U64 n[2]={0,0};for(int c=0;c<2;++c)for(int r=0;r<R;++r)n[c]+=total[c][r].n;
        printf("STATS %s uptime_s=%.1f shared=%llu drafter=%llu bad=%llu (us; seen->done mean p50 p99 max | launch mean max | slept)\n",why,
               (ns()-start)/1e9,(unsigned long long)n[0],(unsigned long long)n[1],(unsigned long long)bad);
        for(int c=0;c<2;++c)printf("STATS finish %s %s seen_to_done_5_10ms=%llu seen_to_done_gt10ms=%llu\n",why,c?"drafter":"shared",
               (unsigned long long)__atomic_load_n(&finish_5_10ms[c],__ATOMIC_RELAXED),
               (unsigned long long)__atomic_load_n(&finish_gt10ms[c],__ATOMIC_RELAXED));
        for(int c=0;c<2;++c)for(int r=0;r<R;++r){
            const Hist& h=total[c][r];if(!h.n)continue;
            const Hist& q=pub[c][r];
            printf("STATS %s r=%d n=%llu %.1f %.1f %.1f %.1f | %.1f %.1f | %llu | seen->pub %.1f %.1f %.1f %.1f tail %.1f/%.1f",c?"drafter":"shared",r+1,
                   (unsigned long long)h.n,h.sum/1e3/h.n,h.pct(50),h.pct(99),h.max/1e3,launch[c][r].sum/1e3/h.n,launch[c][r].max/1e3,
                   (unsigned long long)slept[c][r],q.sum/1e3/q.n,q.pct(50),q.pct(99),q.max/1e3,tail[c][r].sum/1e3/h.n,tail[c][r].max/1e3);
            if(c&&gpu_n[r]){
                const double k=1e3/rate_khz,g=double(gpu_n[r]);   // ticks -> us
                printf(" | gpu");
                for(int i=0;i<NS;++i)printf(" %s %.1f/%.1f",DRX_SEG[i],gpu[r][i].sum*k/g,gpu[r][i].max*k);
                printf(" | rows_in(block 0) %.1f/%.1f",rows_in[r].sum*k/g,rows_in[r].max*k);
                if(fine_n[r]){printf(" | experts:");for(int i=0;i<3;++i)printf(" %s %.1f/%.1f",DRX_FINE[i],fine[r][i].sum*k/fine_n[r],fine[r][i].max*k);}
                U64 h=0;for(int l=0;l<2*DS;++l)h+=hit[l][r];
                if(h)printf(" | armed %llu",(unsigned long long)h);
                printf(" | pre %.1f/%.1f",pre[r].sum/1e3/g,pre[r].max/1e3);
                printf(" | other %.1f/%.1f | experts %.2f bytes_MB %.2f %.1f GB/s",other[r].sum/1e3/g,other[r].max/1e3,places[r]/g,bytes[r]/g/1e6,
                       gpu[r][2].sum?bytes[r]/(gpu[r][2].sum*k*1e3):0.0);
            }
            printf("\n");
        }
        if(miss_other[0]+miss_other[1]+miss_cancel+arm_timeout)
            printf("STATS %s armed heads not taken: by a shared request %llu, by another drafter request %llu, cancelled %llu, timed out %llu\n",why,
                   (unsigned long long)miss_other[0],(unsigned long long)miss_other[1],(unsigned long long)miss_cancel,(unsigned long long)arm_timeout);
        fflush(stdout);
    }
};
static Stats stats;

#include <memory>
#include "p14_backend.hpp"
#include "p14_server.hpp"

void server(Mapping& m,Engine& e,int rate_khz,const char* kit){
    stats.rate_khz=rate_khz;
    struct AtExit {~AtExit(){stats.print("exit");}} at_exit;   // SIGTERM / SIGINT end the loop below; errors too
    // an armed head must not outlive the loop (an error included): its drx_wait would spin until the next request
    struct Cancel {Engine& e;~Cancel(){if(e.arm){__atomic_store_n(&e.arm->cancel,1u,__ATOMIC_RELEASE);hipStreamSynchronize(e.dstream);}}};
    std::unique_ptr<p14::Backend> tail;
    std::unique_ptr<p14::Server<p14::Backend>> listener;
    Cancel cancel_on_exit{e}; // disarm before a tail destructor can call hipFree
    const char* every_env=getenv("TF_P5_STATS_EVERY");
    const U64 every=every_env?strtoull(every_env,nullptr,10):0;
    // Materialize every graph before announcing a usable epoch. Pre-run against no slab
    // request to initialize HIP dispatch and all launch geometries before taking traffic.
    const int layers=e.layers_served();
    for(int l=0;l<layers;++l)for(int r=1;r<=R;++r)e.capture(l,r);
    const bool arming=e.drafter&&e.arm_on;
    if(arming){
        for(int l=L;l<layers;++l)for(int r=1;r<=R;++r)e.capture_head(l,r);
        // warm the heads up: cancelled before launch, drx_wait returns at once and the rest is the no-op chain
        e.arm->expected=~0ULL;e.arm->cancel=1;
        for(int l=L;l<layers;++l)for(int r=1;r<=R;++r)HIP(hipGraphLaunch(e.heads[l-L][r-1],e.dstream));
        HIP(hipStreamSynchronize(e.dstream));
    }
    for(int l:{0,10,11,29})for(int r=1;r<=R;++r)e.compute(l,r);
    for(int l=L;l<layers;++l)for(int r=1;r<=R;++r)e.run(l,r);
    HIP(hipStreamSynchronize(e.stream));
    // Start only after graph capture has ended. The socket is a second in-process
    // opcode lane, not a second GPU owner. Reverse destruction joins the lane
    // before freeing its resources or returning to the decode engine destructor.
    if(const char* file=getenv("TF_P5_PREFILL_PACK"); file && *file) {
        const char* socket=getenv("TF_P5_PREFILL_SOCKET");
        require(socket && *socket,"missing TF_P5_PREFILL_SOCKET");
        const U64 t0=ns();
        tail=std::make_unique<p14::Backend>(file,std::string(kit)+"/p14");
        listener=std::make_unique<p14::Server<p14::Backend>>(*tail,socket,tail->pack.limit,tail->pack.edit_id);
        struct rusage usage{};
        const long peak=getrusage(RUSAGE_SELF,&usage)==0 ? usage.ru_maxrss : -1;
        printf("P14 same-owner pid=%d capacity=%llu loaded+warm_ms=%.2f\n",getpid(),
               (unsigned long long)tail->pack.limit,double(ns()-t0)/1e6);
        fprintf(stderr,"P14 ready streams=%d peak_rss_kib=%ld\n",tail->mem.copy ? 2 : 1,peak);
    }
    U64 last=start_epoch(*m.cpu,ns(),e.edit_id,e.bound_edit);
    const uint32_t epoch=acquire(&m.cpu->epoch);
    printf("READY pid=%d helper epoch=%u last=%llu graphs=%d\n",getpid(),epoch,(unsigned long long)last,layers*R);fflush(stdout);
    // Idle backoff (helper4): spin only while traffic is recent. After TF_P5_IDLE_SPIN_US (default 30000) without a request the loop
    // sleeps TF_P5_IDLE_SLEEP_US (default 200) between polls, so an idle helper no longer holds a core at 100 % (a few watts of
    // package power, measured with RAPL). The first request after an idle spell waits at most one sleep (+ timer slack) once; the helper spins
    // again right away, so the rest of that round is as before. The heartbeat is still written every ~1 ms. 0 = the old always-spin loop.
    const char* se=getenv("TF_P5_IDLE_SPIN_US"); const char* sl=getenv("TF_P5_IDLE_SLEEP_US");
    const U64 idle_spin_ns=(se?strtoull(se,nullptr,10):30000ULL)*1000ULL;
    const U64 idle_sleep_ns=(sl?strtoull(sl,nullptr,10):200ULL)*1000ULL;
    // Wake latency: spinning, a request is seen within one poll (16 pauses and a vDSO clock read: well under 1 us);
    // sleeping, within TF_P5_IDLE_SLEEP_US + the timer slack (50 us by default): up to ~250 us, ~125 us on average.
    // A drafter pass meets the sleeping poll whenever more than TF_P5_IDLE_SPIN_US passed since the last request: with
    // 4 streams a verify round of more rows than the slab takes runs plain (no request for its ~100 ms), so the next
    // pass's first stage waited for the sleep. TF_P5_IDLE_SPIN_DRAFT_US (default 500000; 0 = as the shared requests):
    // after a drafter request the poll keeps spinning this long, which covers a plain round between two passes; an
    // idle helper still sleeps 0.5 s after the last pass.
    const char* sd=getenv("TF_P5_IDLE_SPIN_DRAFT_US");
    const U64 idle_spin_draft_ns=(sd?strtoull(sd,nullptr,10):500000ULL)*1000ULL;
    U64 last_active=ns(),last_draft=0;
    bool slept=false;
    // The armed head (TF_P5_DRX_ARM=1). After a request, the next one's (layer, rows) is predicted as what followed
    // the same (layer, rows) last time (first guess for a drafter stage: the next stage, same rows); when that is a
    // drafter request, its head graph (drx_wait, then the whole stage and its publication) is launched on dstream at
    // once, with arm.expected = the next sequence. drx_wait (one lane, s_sleep between 8-byte polls of req_seq over
    // the bus) takes the request on the GPU as soon as it is published: the CPU's poll-to-launch, hipGraphLaunch and
    // the first kernel's dispatch leave the critical path. The CPU still sees every request:
    //  - the predicted one: it waits for arm.result (1: the head took it, the CPU waits for dstream as usual);
    //  - any other: it does NOT wait for the head (no latency added to a shared request): its graph runs at once, a
    //    shared one on `stream`, a drafter one on dstream behind the head; the head sees another layer / rows / seq,
    //    and its chain does nothing (drx_front sets every pick to none, the experts find no place, no reply);
    //  - before the poll sleeps, at shutdown and after 2 ms without arm.result: arm.cancel, then dstream is waited
    //    for (a head that took the request just before still publishes its reply; the CPU then counts it as taken).
    // Shared scratch: a head's chain touches only the drafter's buffers (the no-op chain writes none of x / y), so a
    // shared graph on `stream` may run beside it. Cost while armed: one resident wave on one CU, one 8-byte bus read
    // every couple of microseconds; a miss costs the no-op chain on dstream (5 short launches), nothing on `stream`.
    struct Next {int l=-1,r=0;};
    std::vector<std::array<Next,R>> next(layers);
    for(int l=L;l<layers;++l)for(int r=1;r<=R;++r)if(Engine::stage_of(l)+1<DS)next[l][r-1]={l+1,r};
    int armed_l=-1,armed_r=0,prev_l=-1,prev_r=0;
    bool head_took=false;   // a cancelled head had taken the next request after all
    auto disarm=[&](){
        if(armed_l<0)return;
        release(&e.arm->cancel,1u);
        HIP(hipStreamSynchronize(e.dstream));
        if(acquire(&e.arm->result)==1)head_took=true;else ++stats.miss_cancel;
        if(!head_took)armed_l=-1;
    };
    // Retain the last publication until the next completion: a deadline can become visible after the helper
    // has already seen done_seq. Poll once on the existing idle-heartbeat path too; no timer or wait to log it.
    U64 reply_seq=0,reply_mono_ns=0,reply_seen_ns=0;
    auto report_deadline_reply=[&](){
        if(!reply_mono_ns||acquire(&m.cpu->deadline_seq)!=reply_seq)return;
        fprintf(stderr,"r9700: deadline reply epoch=%u seq=%llu reply_observed_mono_ns=%llu helper_seen_to_reply_us=%.3f\n",
                epoch,(unsigned long long)reply_seq,(unsigned long long)reply_mono_ns,(reply_mono_ns-reply_seen_ns)/1e3);
        reply_mono_ns=0; // once, even when offload remains tripped
    };
    // Only the main thread retires the engine: cancel the armed head, join
    // IPC, then destroy pinned slots, captured graphs and the registered slab.
    while(!stopping && !(listener && listener->ended())){
        const U64 until=ns()+1000000;
        U64 seq;
        do {
            seq=acquire(&m.cpu->req_seq);
            if(seq>last || stopping)break;
            bool sleep=false;
            if(idle_sleep_ns && idle_spin_ns){const U64 now=ns();sleep=now-last_active>idle_spin_ns && now-last_draft>=idle_spin_draft_ns;}
            if(sleep){
                if(armed_l>=0&&!head_took){disarm();if(head_took)continue;}   // (the request it took is handled below)
                slept=true;timespec ts{0,long(idle_sleep_ns)};nanosleep(&ts,nullptr);
            }
            else for(int i=0;i<16;++i)_mm_pause();
        } while(ns()<until);
        if(stopping || (listener && listener->ended())){if(!head_took)disarm();report_deadline_reply();break;}
        if(seq<=last){release(&m.cpu->heartbeat_ns,ns());report_deadline_reply();continue;}
        const U64 seen=ns();
        uint32_t l=m.cpu->layer,r=m.cpu->rows;
        U64 launched=seen,published=0;
        const bool good=!(l>=uint32_t(layers) || !r || r>R || seq!=last+1);
        bool took=false;
        if(armed_l>=0){
            if(good&&int(l)==armed_l&&int(r)==armed_r){   // the predicted request: the head answers (it should have)
                if(!head_took){
                    uint32_t res;
                    while(!(res=acquire(&e.arm->result))&&ns()-seen<2000000ULL)_mm_pause();
                    if(!res){++stats.arm_timeout;disarm();}
                    else head_took=res==1;
                }
                took=head_took;
                if(took)++stats.hit[l-L][r-1];
            } else {
                require(!head_took,"a cancelled head took a request it was not armed for");
                ++stats.miss_other[l>=uint32_t(L)];
            }
            armed_l=-1;head_took=false;
        }
        if(!good){
            release(&m.cpu->status,uint32_t(bad_request));release(&m.cpu->done_seq,seq);
        } else {
            try {
                hipStream_t sq=e.stream_of(l);
                if(!took){HIP(hipGraphLaunch(e.graph_of(l,r),sq));launched=ns();}
                // Observe completion on CPU without HIP's implicit blocking wait/scheduler; on the way, the moment the
                // reply's done_seq shows in the slab (what rank 0 waits for; one host-memory load a poll)
                hipError_t rc;
                do {
                    if(!published&&acquire(&m.cpu->done_seq)==seq)published=ns();
                    rc=hipStreamQuery(sq);if(rc==hipErrorNotReady)_mm_pause();
                } while(rc==hipErrorNotReady);
                HIP(rc);
                if(!published)published=ns();
            } catch(...) {
                if(acquire(&m.cpu->done_seq)!=seq){release(&m.cpu->status,uint32_t(hip_failure));release(&m.cpu->done_seq,seq);}
                throw;
            }
        }
        last=seq;
        last_active=ns();
        if(good && l>=uint32_t(L))last_draft=last_active;
        const bool met_sleep=slept;slept=false;
        release(&m.cpu->heartbeat_ns,last_active);
        report_deadline_reply(); // check a marker for the previous reply before replacing it
        reply_seq=seq;
        reply_mono_ns=good?published:last_active;reply_seen_ns=seen;
        report_deadline_reply();
        // the counters: after the reply is published and its completion seen
        if(!good)++stats.bad;
        else {
            const int c=l>=uint32_t(L),k=r-1;
            stats.count_slow_finish(c,last_active-seen);
            stats.total[c][k].add(last_active-seen);stats.launch[c][k].add(launched-seen);stats.slept[c][k]+=met_sleep;
            stats.pub[c][k].add(published-seen);stats.tail[c][k].add(last_active-published);
            if(c&&e.stamped){
                U64 st[Stats::NS+1];for(int i=0;i<=Stats::NS;++i)st[i]=e.stamps[i];
                bool sane=true;for(int i=0;i<Stats::NS;++i)sane&=st[i+1]>=st[i];
                if(sane){
                    for(int i=0;i<Stats::NS;++i)stats.gpu[k][i].add(st[i+1]-st[i]);
                    const U64 span=(st[Stats::NS]-st[0])*1000000ULL/U64(stats.rate_khz),host=last_active-seen;
                    stats.other[k].add(host>span?host-span:0);++stats.gpu_n[k];
                    const U64 to_pub=published-seen;stats.pre[k].add(to_pub>span?to_pub-span:0);
                    stats.places[k]+=e.stamps[6];stats.bytes[k]+=e.stamps[5];
                    const U64 s7=e.stamps[7];if(s7>=st[0]&&s7<=st[1])stats.rows_in[k].add(s7-st[0]);
                    if(e.fine){   // the experts split: decode_prep | gate / up | down (+ a stamp kernel's dispatch each)
                        const U64 s9=e.stamps[9],s10=e.stamps[10];
                        if(st[2]<=s9&&s9<=s10&&s10<=st[3]){
                            stats.fine[k][0].add(s9-st[2]);stats.fine[k][1].add(s10-s9);stats.fine[k][2].add(st[3]-s10);++stats.fine_n[k];
                        }
                    }
                }
            }
            if(every && ++stats.since>=every){stats.since=0;stats.print("every");}
        }
        if(arming&&good){
            if(prev_l>=0)next[prev_l][prev_r-1]={int(l),int(r)};
            prev_l=int(l);prev_r=int(r);
            const Next nx=next[l][r-1];
            if(nx.l>=L&&!stopping){
                // only on an idle dstream (a miss's no-op chain may still run): never wait here, a request may come in
                const hipError_t rc=hipStreamQuery(e.dstream);
                if(rc==hipSuccess){
                    e.arm->expected=seq+1;e.arm->result=0;
                    __atomic_store_n(&e.arm->cancel,0u,__ATOMIC_RELEASE);
                    HIP(hipGraphLaunch(e.heads[nx.l-L][nx.r-1],e.dstream));
                    armed_l=nx.l;armed_r=nx.r;
                } else if(rc!=hipErrorNotReady)HIP(rc);
            }
        }
    }
    if(listener){
        // No new slab graphs from this point. Disarm the pre-launched wait
        // before joining the P14 owner. Never reset a live primary context.
        if(e.arm) release(&e.arm->cancel,1u);
        listener->stop_and_join();
        HIP(hipStreamSynchronize(e.dstream));
        HIP(hipStreamSynchronize(e.stream));
        HIP(hipDeviceSynchronize());
        require(!listener->failed(),"P14 backend or drain failed");
        struct rusage usage{};
        const long peak=getrusage(RUSAGE_SELF,&usage)==0 ? usage.ru_maxrss : -1;
        fprintf(stderr,"P14 drained pid=%d mono_ns=%llu peak_rss_kib=%ld\n",getpid(),(unsigned long long)ns(),peak);
    }
}

struct Sample {double us;uint32_t code;double publish_us;};
struct Client {
    Mapping& m;Engine& e;uint32_t epoch;int rate;
    U64 seq,stats;
    Client(Mapping& m,Engine& e,int rate):m(m),e(e),epoch(acquire(&m.cpu->epoch)),rate(rate),seq(acquire(&m.cpu->req_seq)),stats(e.alloc(sizeof(Result))){
        require(acquire(&m.cpu->magic)==magic&&acquire(&m.cpu->abi)==abi&&epoch,"helper not ready");
    }
    Sample send(unsigned l,unsigned r,int us){
        require(seq<UINT64_MAX,"sequence exhausted");
        hipLaunchKernelGGL(request,dim3(1),dim3(256),0,e.stream,m.gpu,ptr<uint4>(e.x),l,r,epoch,++seq,U64(rate)*us/1000,ptr<Result>(stats));
        HIP(hipGetLastError());HIP(hipStreamSynchronize(e.stream));
        Result out;HIP(hipMemcpy(&out,ptr<void>(stats),sizeof(out),hipMemcpyDeviceToHost));
        return {1000.*out.ticks/rate,out.code,1000.*out.publish_ticks/rate};
    }
};

// The drafter stages (layers L .. L+DS-1): the gate + routing against the host in double precision (each pick must be
// within a near-tie of the host's choice, the weights close), then every row width's reply against the same stage run
// eagerly (1e-6 abs, as the 40 layers), and the reply's timing.
void verify_drafter(Client& c,Mapping& m,Engine& e,std::vector<uint16_t>& x,uint32_t& rng){
    std::vector<uint16_t> gw(size_t(NE)*D);std::vector<float> gb(NE);
    std::vector<int32_t> pk(R*DSL);std::vector<float> mw(R*DSL),ref(R*D);
    auto h2f=[](uint16_t h){   // IEEE fp16 bits -> float (exact)
        const int ex=(h>>10)&31,mant=h&1023;const float sgn=h&0x8000?-1.f:1.f;
        if(ex==31)return mant?NAN:sgn*INFINITY;
        return sgn*(ex?std::ldexp(float(1024+mant),ex-25):std::ldexp(float(mant),-24));
    };
    auto b2f=[](uint16_t b){uint32_t u=uint32_t(b)<<16;float f;memcpy(&f,&u,4);return f;};
    for(int r:{1,2,3,4,8,12,16}){
        for(auto& q:x){rng^=rng<<13;rng^=rng>>17;rng^=rng<<5;q=uint16_t(0x3c80+(rng%640))|uint16_t((rng>>16)&0x8000);}
        HIP(hipMemcpy(ptr<void>(e.x),x.data(),2*x.size(),hipMemcpyHostToDevice));
        std::vector<double> times;double maxerr=0,coldmax=0;size_t over=0;
        for(int l=L;l<e.layers_served();++l){
            const int j=Engine::stage_of(l),sl=Engine::slots_of(l);
            e.run(l,r);HIP(hipStreamSynchronize(e.stream));
            HIP(hipMemcpy(ref.data(),ptr<void>(e.y),size_t(r)*D*4,hipMemcpyDeviceToHost));
            HIP(hipMemcpy(pk.data(),ptr<void>(e.dpick),4*r*sl,hipMemcpyDeviceToHost));
            HIP(hipMemcpy(mw.data(),ptr<void>(e.dmw),4*r*sl,hipMemcpyDeviceToHost));
            HIP(hipMemcpy(gw.data(),ptr<void>(e.stages[j].gate_w),2*gw.size(),hipMemcpyDeviceToHost));
            HIP(hipMemcpy(gb.data(),ptr<void>(e.stages[j].gate_b),4*NE,hipMemcpyDeviceToHost));
            for(int i=0;i<r;++i){
                double sc[NE],sel[NE],tot=0;
                for(int q=0;q<NE;++q){
                    double lg=0;for(int k=0;k<D;++k)lg+=double(h2f(gw[size_t(q)*D+k]))*b2f(x[size_t(i)*D+k]);
                    sc[q]=std::sqrt(lg>20?lg:std::log1p(std::exp(lg)));sel[q]=sc[q]+gb[q];
                }
                if(sl>DK)require(pk[i*sl+DK]==NE && mw[i*sl+DK]==1.f,"drafter shared slot");
                for(int k=0;k<DK;++k){
                    int best=0;for(int q=1;q<NE;++q)if(sel[q]>sel[best])best=q;
                    const int got=pk[i*sl+k];
                    require(got>=0&&got<NE&&(got==best||std::abs(sel[got]-sel[best])<1e-4),"drafter routing pick");
                    tot+=sc[got];sel[got]=-INFINITY;
                }
                for(int k=0;k<DK;++k){
                    const double want=sc[pk[i*sl+k]]/(tot+1e-20)*e.dscale;
                    if(std::abs(want-mw[i*sl+k])>1e-4*std::max(1.0,std::abs(want))){
                        fprintf(stderr,"drafter weight layer=%d row=%d slot=%d want=%.9g got=%.9g\n",l,i,k,want,mw[i*sl+k]);
                        require(false,"drafter routing weight");
                    }
                }
            }
            for(int rep=0;rep<=8;++rep){
                // NaN in the slab's y first: a reply the GPU did not write (the direct reply's visibility) cannot pass
                for(int i=0;i<r*D;++i)m.cpu->y[i]=NAN;
                __atomic_thread_fence(__ATOMIC_SEQ_CST);
                auto q=c.send(l,r,20000);
                if(q.code!=ok){fprintf(stderr,"drafter reply r=%d layer=%d rep=%d code=%u\n",r,l,rep,q.code);require(false,"missing or rejected drafter reply");}
                if(rep){times.push_back(q.us);over+=q.us>=300;}else coldmax=std::max(coldmax,q.us);
                for(int i=0;i<r*D;++i){
                    const float a=ref[i],b=m.cpu->y[i];
                    require(std::isfinite(a)&&std::isfinite(b),"nonfinite drafter output");
                    maxerr=std::max(maxerr,std::abs(double(a)-b));
                    if(std::abs(double(a)-b)>1e-6){fprintf(stderr,"drafter mismatch layer=%d rows=%d element=%d expected=%.9g got=%.9g\n",l,r,i,a,b);require(false,"drafter parity 1e-6 abs exceeded");}
                }
            }
        }
        std::sort(times.begin(),times.end());
        auto pct=[&](int p){return times[(times.size()*p+99)/100-1];};
        printf("PASS drafter r=%d n=%zu p50_us=%.3f p99_us=%.3f max_us=%.3f cold_max_us=%.3f over300=%zu max_abs=%.9g\n",r,times.size(),pct(50),pct(99),times.back(),coldmax,over,maxerr);
        fflush(stdout);
    }
}

void run_client(Mapping& m,Engine& e,int rate,const std::string& mode){
    Client c(m,e,rate);
    printf("READY pid=%d gfx1151 epoch=%u clock=%d\n",getpid(),c.epoch,rate);fflush(stdout);
    if(mode!="verify"){
        auto q=c.send(10,1,300);
        printf("FAULT %s seq=%llu wait_us=%.3f code=%u\n",mode.c_str(),(unsigned long long)c.seq,q.us,q.code);
        require(q.code==3 && q.us>=299 && q.us<=350,"client failed to meet the 300 us fault deadline");
        return;
    }
    auto invalid=c.send(e.layers_served(),1,20000);require(invalid.code==bad_request,"bad layer not rejected");
    invalid=c.send(0,0,20000);require(invalid.code==bad_request,"bad rows not rejected");
    // Each row width is tested across all 40 layers with deterministic BF16 random input.
    // Repeats use a rotating layer order, with first transit excluded from steady-state.
    std::vector<uint16_t> x(R*D);
    std::vector<float> ref(R*D);
    std::vector<std::vector<float>> expected(L);
    uint32_t rng=0xd5419700;
    for(int r:{1,2,4,8,16}){
        std::array<std::vector<double>,2> times;
        std::array<double,2> maxerr{},sse{},coldmax{};
        std::array<size_t,2> count{},over{};
        for(auto& q:x){rng^=rng<<13;rng^=rng>>17;rng^=rng<<5;q=uint16_t(0x3c80+(rng%640))|uint16_t((rng>>16)&0x8000);}
        HIP(hipMemcpy(ptr<void>(e.x),x.data(),2*x.size(),hipMemcpyHostToDevice));
        for(int l=0;l<L;++l){
            e.compute(l,r);HIP(hipStreamSynchronize(e.stream));
            HIP(hipMemcpy(ref.data(),ptr<void>(e.y),size_t(r)*D*4,hipMemcpyDeviceToHost));
            expected[l].assign(ref.begin(),ref.begin()+r*D);
        }
        for(int rep=0;rep<=24;++rep)for(int j=0;j<L;++j){
            int l=(j*17+rep*3)%L, type=e.layers[l].rank!=0;
            auto q=c.send(l,r,20000);
            if(q.code!=ok){fprintf(stderr,"verify reply r=%d layer=%d rep=%d code=%u us=%.2f\n",r,l,rep,q.code,q.us);require(false,"missing or rejected verify reply");}
            if(rep){times[type].push_back(q.us);over[type]+=q.us>=300;}
            else coldmax[type]=std::max(coldmax[type],q.us);
            for(int i=0;i<r*D;++i){
                float a=expected[l][i],b=m.cpu->y[i];
                require(std::isfinite(a)&&std::isfinite(b),"nonfinite shared output");
                double delta=double(a)-b;
                maxerr[type]=std::max(maxerr[type],std::abs(delta));sse[type]+=delta*delta;++count[type];
                if(std::abs(delta)>1e-6){fprintf(stderr,"mismatch layer=%d rows=%d element=%d expected=%.9g got=%.9g\n",l,r,i,a,b);require(false,"parity threshold 1e-6 abs exceeded");}
            }
        }
        for(int t=0;t<2;++t){
            auto& v=times[t];if(v.empty())continue;std::sort(v.begin(),v.end());
            auto pct=[&](int p){return v[(v.size()*p+99)/100-1];};
            printf("PASS %s r=%d n=%zu p50_us=%.3f p99_us=%.3f max_us=%.3f cold_max_us=%.3f over300=%zu max_abs=%.9g rmse=%.9g\n",t?"edited":"plain",r,v.size(),pct(50),pct(99),v.back(),coldmax[t],over[t],maxerr[t],std::sqrt(sse[t]/count[t]));
        }
        fflush(stdout);
    }
    if(e.drafter)verify_drafter(c,m,e,x,rng);
}

int main(int argc,char** argv){try {
    require(argc==4,"usage: helper serve|verify|sigstop|kill WEIGHTS KIT_DIR");
    std::string mode=argv[1];bool serve=mode=="serve";
    require(serve||mode=="verify"||mode=="sigstop"||mode=="kill","bad mode");
    // TF_P5_ARCH: the helper on another architecture (a loopback protocol test on the main GPU: gfx1151)
    const char* arch_env=getenv("TF_P5_ARCH");
    const char* arch=arch_env&&*arch_env?arch_env:(serve?"gfx1201":"gfx1151");
    const bool prefill=serve && getenv("TF_P5_PREFILL_PACK") && *getenv("TF_P5_PREFILL_PACK");
    if(prefill){
        // The production container bind-mounts the host policy read-only.
        // Without that opt-in (manual P14 windows), still require peak.
        std::string policy, level;
        std::ifstream("/etc/tier-s/power") >> policy;
        std::ifstream("/sys/bus/pci/devices/0000:05:00.0/power_dpm_force_performance_level") >> level;
        fprintf(stderr,"P14 boot pid=%d level=%s mono_ns=%llu\n",getpid(),level.empty()?"unavailable":level.c_str(),(unsigned long long)ns());
        if(policy=="auto") require(level=="auto","P14 needs host R9700 auto");
        else require(level=="profile_peak","P14 needs host R9700 profile_peak");
    }
    int num=0,rate=0;hipDeviceProp_t prop{};
    HIP(hipGetDeviceCount(&num));require(num==1,"expected one isolated HIP device");
    HIP(hipSetDevice(0));HIP(hipGetDeviceProperties(&prop,0));
    require(!strncmp(prop.gcnArchName,arch,7),"wrong HIP architecture");
    HIP(hipDeviceGetAttribute(&rate,hipDeviceAttributeWallClockRate,0));require(rate>0,"unavailable wall clock");
    auto path=getenv("TF_DS_R9700_SLAB");
    const char* slab_path=path&&*path?path:"/dev/shm/tf-r9700-slab";
    if (prefill)
        require(!strncmp(prop.gcnArchName,"gfx1201",7) && prop.pciDomainID==0 && prop.pciBusID==5 && prop.pciDeviceID==0,"P14 requires the isolated R9700 at 0000:05:00.0");
    Mapping m(slab_path,serve);
    const bool compute_weights=serve||mode=="verify";
    if(compute_weights){
        // TF_P5_DRAFTER_PACK=PATH (stage_draft.py's TFP5DX01 file): also serve layers L .. L+DS-1 (40-42), the DSpark
        // drafter stages' whole MoE, with KIT_DIR/drx-ARCH.hsaco. Unset or empty: exactly the 40 layers as before.
        const char* pack=getenv("TF_P5_DRAFTER_PACK");
        Engine e(arch,argv[2],argv[3],m.gpu,pack);
        if(serve){signal(SIGTERM,stop);signal(SIGINT,stop);server(m,e,rate,argv[3]);}else run_client(m,e,rate,mode);
    }else{
        auto epoch=acquire(&m.cpu->epoch);require(epoch&&acquire(&m.cpu->magic)==magic,"no previously ready helper");
        hipStream_t s;HIP(hipStreamCreateWithFlags(&s,hipStreamNonBlocking));
        void* x;Result* stats;HIP(hipMalloc(&x,2*D));HIP(hipMemset(x,0,2*D));HIP(hipMalloc(&stats,sizeof(Result)));
        U64 seq=acquire(&m.cpu->req_seq)+1;
        hipLaunchKernelGGL(request,dim3(1),dim3(256),0,s,m.gpu,static_cast<uint4*>(x),10,1,epoch,seq,U64(rate)*300/1000,stats);
        HIP(hipGetLastError());HIP(hipStreamSynchronize(s));Result out;HIP(hipMemcpy(&out,stats,sizeof(out),hipMemcpyDeviceToHost));
        double us=1000.*out.ticks/rate;
        printf("FAULT %s seq=%llu wait_us=%.3f code=%u\n",mode.c_str(),(unsigned long long)seq,us,out.code);fflush(stdout);
        require(out.code==3 && us>=299 && us<=350,"client failed to meet the 300 us fault deadline");
        hipFree(stats);hipFree(x);hipStreamDestroy(s);
    }
    return 0;
} catch(const std::exception& e){fprintf(stderr,"helper: %s\n",e.what());return 1;}}
