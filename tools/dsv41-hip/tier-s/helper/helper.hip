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
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

using namespace tier_s;
using U64=uint64_t;
static_assert(__BYTE_ORDER__==__ORDER_LITTLE_ENDIAN__ && __atomic_always_lock_free(8,nullptr));
#define HIP(expr) do { const auto hip_status_=(expr); if(hip_status_!=hipSuccess) throw std::runtime_error(std::string(#expr)+": "+hipGetErrorString(hip_status_)); } while(0)
void require(bool yes,const char* why){if(!yes)throw std::runtime_error(why);}
void sys(bool yes,const char* why){if(!yes)throw std::runtime_error(std::string(why)+": "+strerror(errno));}
template<class T>T acquire(T* p){return __atomic_load_n(p,__ATOMIC_ACQUIRE);}
template<class T>void release(T* p,T x){__atomic_store_n(p,x,__ATOMIC_RELEASE);}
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
// The drafter graphs' copies: receive / reply as above plus GPU wall-clock stamps into a host-mapped Stamps (the helper's
// counters read them after the graph; 2-3 posted 8-byte writes a request). Layers 0..39 keep receive / reply.
// Stamps: 0 the input copy starts, 1 the gate starts, 2 the gate is done (the routing starts), 3 the experts are done
// (the reply starts), 4 the reply is written and fenced, just before the publication.
__global__ void drx_receive(Slab* slab,uint4* x,int count,U64* seq,U64* st){
    if(!threadIdx.x)st[0]=wall_clock64();
    const U64 n=gpu_acquire(&slab->req_seq);
    if(!threadIdx.x)*seq=n;
    const auto* src=reinterpret_cast<const uint4*>(slab->x);
    for(int i=threadIdx.x;i<count;i+=blockDim.x)x[i]=src[i];
}
__global__ void drx_reply(Slab* slab,const float4* y,int count,const U64* seq,U64* st){
    if(!threadIdx.x)st[3]=wall_clock64();
    auto* dst=reinterpret_cast<float4*>(slab->y);
    for(int i=threadIdx.x;i<count;i+=blockDim.x)dst[i]=y[i];
    __threadfence_system();
    __syncthreads();
    if(threadIdx.x==0){
        st[4]=wall_clock64();
        gpu_release(&slab->status,uint32_t(ok));
        gpu_release(&slab->done_seq,*seq);
    }
}
static const char* const DRX_SEG[4]={"in","gate","route+experts","out"};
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
constexpr int SKG=4;   // exl3_experts.config(D, I, true)[2]: gate / up's K splits (cands {8,4,4,1}: 5120 % 256 == 0)
__device__ __forceinline__ float bf16f(uint16_t b){return __uint_as_float(uint32_t(b)<<16);}
// x bf16 [rows, D] @ gate_w fp16 [NE, D]^T -> lg fp32 [rows, NE]; a wave an expert, the weight row read once for all rows
__global__ void __launch_bounds__(32) drx_gate(const uint16_t* x,const __half* w,float* lg,int rows,U64* st){
    const int e=blockIdx.x,lane=threadIdx.x;
    if(st&&!e&&!lane)st[1]=wall_clock64();
    float acc[R];
#pragma unroll
    for(int i=0;i<R;++i)acc[i]=0.f;
    const __half* we=w+size_t(e)*D;
    for(int c=0;c<D/256;++c){
        const int k=c*256+8*lane;
        const uint4 wv=*reinterpret_cast<const uint4*>(we+k);
        const __half* wh=reinterpret_cast<const __half*>(&wv);
        float wf[8];
#pragma unroll
        for(int j=0;j<8;++j)wf[j]=__half2float(wh[j]);
#pragma unroll
        for(int i=0;i<R;++i){
            if(i<rows){
                const uint4 xv=*reinterpret_cast<const uint4*>(x+size_t(i)*D+k);
                const uint16_t* xh=reinterpret_cast<const uint16_t*>(&xv);
                float s=0.f;
#pragma unroll
                for(int j=0;j<8;++j)s=fmaf(wf[j],bf16f(xh[j]),s);
#pragma unroll
                for(int o=16;o;o>>=1)s+=__shfl_xor(s,o,32);
                acc[i]+=s;   // the chunk sums from zero in chunk order
            }
        }
    }
    if(!lane)
#pragma unroll
        for(int i=0;i<R;++i)if(i<rows)lg[i*NE+e]=acc[i];
}
// _sqrt_softplus: F.softplus (threshold 20) then sqrt; below -16 exp(lg / 2) directly
__device__ __forceinline__ float drx_score(float lg){return lg<-16.f?expf(0.5f*lg):sqrtf(lg>20.f?lg:log1pf(expf(lg)));}
// a block a row: pick int32 / wts fp32 [rows, DSL]
__global__ void __launch_bounds__(NE) drx_route(const float* lg,const float* bias,int32_t* pick,float* wts,float scale,U64* st){
    __shared__ float sc[NE],sel[NE];
    const int r=blockIdx.x,e=threadIdx.x;
    if(st&&!r&&!e)st[2]=wall_clock64();
    const float s=drx_score(lg[r*NE+e]);
    sc[e]=s;sel[e]=s+bias[e];
    __syncthreads();
    if(e)return;
    int id[DK];float v[DK],tot=0.f;
    for(int k=0;k<DK;++k){
        int best=-1;
        for(int i=0;i<NE;++i)if(sel[i]!=-INFINITY&&(best<0||sel[i]>sel[best]))best=i;   // the lowest index among ties
        if(best<0)best=0;
        id[k]=best;v[k]=sc[best];tot+=v[k];sel[best]=-INFINITY;
    }
    for(int k=0;k<DK;++k){pick[r*DSL+k]=id[k];wts[r*DSL+k]=v[k]/(tot+1e-20f)*scale;}
    pick[r*DSL+DK]=NE;wts[r*DSL+DK]=1.f;
}

struct Engine {
    struct Linear {U64 t,su,sv,tp,kp;int k2;};
    struct Layer {Linear w[3];U64 r=0,g=0;float alpha=0;};
    // a drafter stage: exl3_experts' tables (weights.zig Experts) of its 129 whole experts, the gate and its bias
    struct Stage {U64 tp[3],k2[3],suh_g,suh_u,svh_g,svh_u,suh_d,svh_d,gate_w,gate_b;};
    hipStream_t stream{};
    hipModule_t ex{},dense{},drx{};
    hipFunction_t prep{},gu{},down{},rot{},gl[2]{},swi{},edit{};
    hipFunction_t dprep{},dgu{},ddown{};
    std::array<Layer,L> layers{};
    std::array<Stage,DS> stages{};
    bool drafter=false;float dscale=0,dlimit=0;
    std::vector<void*> memory;
    U64 x,y,xg,xu,xd,z,ids,count,members,epoch,ready,readycnt,gucnt,dcnt,pick;
    U64 g,u,h,raw,counters[3];
    // the drafter's decode scratch (exl3_experts.DecodeScratch at R rows of DSL slots), logits, picks and weights
    U64 dlg,dpick,dmw,dxg,dxu,dxd,dz,dy,dcnt_gu,dcnt_d,depoch,dready,dready_cnt,dids,dcount,dmembers;
    hipGraphExec_t graphs[L][R]{};
    hipGraphExec_t dgraphs[DS][R]{};
    Slab* slab;
    U64 request_seq;
    // the drafter graphs' GPU stamps (drx_receive): host-mapped, coherent; the server reads them after each graph
    volatile U64* stamps=nullptr;U64* stamps_dev=nullptr;
    int W=tier_s::W;
    U64 alloc(size_t n,const void* p=nullptr){
        void* q;HIP(hipMalloc(&q,n));memory.push_back(q);
        if(p)HIP(hipMemcpy(q,p,n,hipMemcpyHostToDevice));else HIP(hipMemset(q,0,n));
        return U64(q);
    }
    template<class T> U64 upload(const T& v){return alloc(sizeof(T),&v);}
    int layers_served() const {return L+(drafter?DS:0);}
    Engine(const char* arch,const char* weights,const char* kit,Slab* slab,const char* drafter_pack=nullptr):slab(slab){
        HIP(hipStreamCreateWithFlags(&stream,hipStreamNonBlocking));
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
        require(!memcmp(tag,"TFP5WG01",8)&&dims[0]==L&&dims[1]==D&&(dims[2]==tier_s::W||(!slab&&dims[2]==tier_s::W/2))&&!dims[3],"wrong weight pack format");
        W=dims[2];
        std::vector<char> buf(size_t(D)*W*10/16);
        auto dev=[&](size_t n){read(buf.data(),n);return alloc(n,buf.data());};
        for(int l=0;l<L;++l){
            auto& a=layers[l];uint32_t edited;read(&edited,4);
            require(edited==uint32_t(l>=10 && l<=36),"wrong edit layer set");
            for(int j=0;j<3;++j){
                auto& w=a.w[j];read(&w.k2,4);require(w.k2==8||w.k2==10,"invalid K2");
                int k=j==2?W:D,n=j==2?D:W;
                w.t=dev(size_t(k)*n*w.k2/16);w.su=dev(2*k);w.sv=dev(2*n);
                if(!edited){w.tp=upload(w.t);w.kp=upload(w.k2);}
            }
            require(a.w[0].k2==a.w[1].k2,"gate/up K2 mismatch");
            if(edited){a.r=dev(4*D);a.g=dev(4*D);read(&a.alpha,4);require(std::isfinite(a.alpha),"nonfinite alpha");}
        }
        require(f.peek()==std::char_traits<char>::eof()&&!f.bad(),"trailing weight data");
        x=alloc(2*R*D);y=alloc(4*R*D);xg=alloc(2*R*D);xu=alloc(2*R*D);xd=alloc(2*R*W);
        z=alloc(4*16*R*W);request_seq=alloc(8);ids=alloc(4);count=alloc(4);members=alloc(4*R);epoch=alloc(4);
        ready=alloc(4);readycnt=alloc(4);gucnt=alloc(4*(W/128));dcnt=alloc(4*R*(D/128));pick=alloc(4*R);
        g=alloc(4*R*W);u=alloc(4*R*W);h=alloc(2*R*W);raw=alloc(4*R*D);
        for(auto& c:counters)c=alloc(4*(D/128));
        if(drafter_pack&&*drafter_pack)load_drafter(arch,drafter_pack,kit);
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
        fn(&dgu,"exl3_experts_grouped_cp_lo2_hi16_epi1");fn(&ddown,"exl3_experts_grouped_cp_lo2_hi16_epi2");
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
            for(auto& m:k2){read(m.data(),4*DE);for(int v:m)require(v>=2&&v<=16,"drafter K2 outside the (2, 16) kernels");}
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
        dlg=alloc(4*size_t(R)*NE);dpick=alloc(4*P);dmw=alloc(4*P);
        dxg=alloc(2*size_t(P)*D);dxu=alloc(2*size_t(P)*D);dxd=alloc(2*size_t(P)*DI);
        dz=alloc(4*size_t(std::max(2*SKG*DI,D))*P);dy=alloc(4*size_t(P)*D);
        dcnt_gu=alloc(4*MAXU*(DI/128));dcnt_d=alloc(4*R*(D/128));depoch=alloc(4);
        dready=alloc(4*MAXU);dready_cnt=alloc(4*MAXU);dids=alloc(4*MAXU);dcount=alloc(4);
        dmembers=alloc(4*MAXU*((R+127)/128*128));HIP(hipMemset(ptr<void>(dmembers),0xff,4*MAXU*((R+127)/128*128)));
        drafter=true;
    }
    ~Engine(){
        for(auto& per_layer:graphs)for(auto ge:per_layer)if(ge)hipGraphExecDestroy(ge);
        for(auto& per_stage:dgraphs)for(auto ge:per_stage)if(ge)hipGraphExecDestroy(ge);
        for(auto p:memory)hipFree(p);
        if(stamps)hipHostFree(const_cast<U64*>(stamps));
        if(drx)hipModuleUnload(drx);
        hipModuleUnload(dense);hipModuleUnload(ex);hipStreamDestroy(stream);
    }
    // Drafter.moe of stage j for r rows (r < exact_rows: exl3_experts.decode): y = each row's slots weighted, summed.
    void moe(int j,int r,U64* st=nullptr){
        const auto& s=stages[j];
        const int p=r*DSL, maxu=std::min(p,DE), mt=(r+15)/16;
        hipLaunchKernelGGL(drx_gate,dim3(NE),dim3(32),0,stream,ptr<const uint16_t>(x),ptr<const __half>(s.gate_w),ptr<float>(dlg),r,st);
        hipLaunchKernelGGL(drx_route,dim3(r),dim3(NE),0,stream,ptr<const float>(dlg),ptr<const float>(s.gate_b),ptr<int32_t>(dpick),ptr<float>(dmw),dscale,st);
        // decode_prep: groups the picks, rotates gate / up's input rows; its combine of unrouted rows never runs (every
        // row routes DSL slots)
        Prep pp={x,D,dpick,s.suh_g,s.suh_u,dxg,dxu,D,DSL,DE,r,dids,dcount,dmembers,r,dmw,dy,0,y,D,1,depoch};
        Group v={dxg,dxu,s.tp[0],s.tp[1],s.k2[0],s.k2[1],dids,dcount,dmembers,dz,D,DI,p,SKG,r,DSL,{}};
        v.ep.pick=dpick;v.ep.E=DE;v.ep.svh_g=s.svh_g;v.ep.svh_u=s.svh_u;v.ep.suh_d=s.suh_d;v.ep.xd=dxd;v.ep.limit=dlimit;
        v.ep.act_mode=1;v.ep.store_y=1;v.ep.cnt=dcnt_gu;v.ep.ready=dready;v.ep.ready_cnt=dready_cnt;v.ep.epoch=depoch;
        v.ep.discard=8*SKG<=32;
        Group d={dxd,dxd,s.tp[2],s.tp[2],s.k2[2],s.k2[2],dids,dcount,dmembers,dz,DI,D,p,1,r,DSL,{}};
        d.ep.pick=dpick;d.ep.E=DE;d.ep.svh_d=s.svh_d;d.ep.y=dy;d.ep.wts=dmw;d.ep.out=y;d.ep.act_mode=1;d.ep.store_y=1;
        d.ep.cnt=dcnt_d;d.ep.ready=dready;d.ep.ready_cnt=dready_cnt;d.ep.epoch=depoch;d.ep.discard=4*DSL<=32;
        launch(dprep,dim3(1+(p*(D/128)*2+7)/8),256,2*p*4,stream,pp);
        launch(dgu,dim3(maxu,DI/128,2*SKG*mt),128,0,stream,v);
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
        if(!a.r){plain(a,r);return;}
        linear(r,a,false);
        launch(swi,dim3((r*W+255)/256),256,0,stream,Swiglu{g,u,W,h,W,r,W,10});
        linear(r,a,true);
        launch(edit,dim3(r),256,0,stream,Edit{a.r,a.g,a.alpha,raw,D,y,D,D,0});
    }
    // a request's layer: 0 .. L-1 the target's shared experts (as before), L .. L+DS-1 a drafter stage's whole MoE
    void run(int l,int r){if(l<L)compute(l,r);else moe(l-L,r);}
    hipGraphExec_t& graph_of(int l,int r){return l<L?graphs[l][r-1]:dgraphs[l-L][r-1];}
    void capture(int l,int r){
        HIP(hipStreamBeginCapture(stream,hipStreamCaptureModeThreadLocal));
        if(l>=L){   // a drafter stage: the stamped copies
            hipLaunchKernelGGL(drx_receive,dim3(1),dim3(256),0,stream,slab,ptr<uint4>(x),r*D/8,ptr<U64>(request_seq),stamps_dev);
            moe(l-L,r,stamps_dev);
            hipLaunchKernelGGL(drx_reply,dim3(1),dim3(256),0,stream,slab,ptr<float4>(y),r*D/4,ptr<U64>(request_seq),stamps_dev);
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
// that found the poll sleeping (TF_P5_IDLE_SLEEP_US). The drafter graphs add GPU wall-clock stamps (Engine::stamps):
// their segments (DRX_SEG names them) and "other" = seen-to-done minus the GPU's first-to-last stamp (the launch, the
// dispatch and the completion's observation).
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
    Hist total[2][R]; Seg launch[2][R]; U64 slept[2][R]{};
    Seg gpu[R][NS], other[R]; U64 gpu_n[R]{};
    U64 bad=0,since=0,start=ns(); int rate_khz=1;
    void print(const char* why) const {
        U64 n[2]={0,0};for(int c=0;c<2;++c)for(int r=0;r<R;++r)n[c]+=total[c][r].n;
        printf("STATS %s uptime_s=%.1f shared=%llu drafter=%llu bad=%llu (us; seen->done mean p50 p99 max | launch mean max | slept)\n",why,
               (ns()-start)/1e9,(unsigned long long)n[0],(unsigned long long)n[1],(unsigned long long)bad);
        for(int c=0;c<2;++c)for(int r=0;r<R;++r){
            const Hist& h=total[c][r];if(!h.n)continue;
            printf("STATS %s r=%d n=%llu %.1f %.1f %.1f %.1f | %.1f %.1f | %llu",c?"drafter":"shared",r+1,(unsigned long long)h.n,
                   h.sum/1e3/h.n,h.pct(50),h.pct(99),h.max/1e3,launch[c][r].sum/1e3/h.n,launch[c][r].max/1e3,(unsigned long long)slept[c][r]);
            if(c&&gpu_n[r]){
                const double k=1e3/rate_khz,g=double(gpu_n[r]);   // ticks -> us
                printf(" | gpu");
                for(int i=0;i<NS;++i)printf(" %s %.1f/%.1f",DRX_SEG[i],gpu[r][i].sum*k/g,gpu[r][i].max*k);
                printf(" | other %.1f/%.1f",other[r].sum/1e3/g,other[r].max/1e3);
            }
            printf("\n");
        }
        fflush(stdout);
    }
};
static Stats stats;

void server(Mapping& m,Engine& e,int rate_khz){
    stats.rate_khz=rate_khz;
    struct AtExit {~AtExit(){stats.print("exit");}} at_exit;   // SIGTERM / SIGINT end the loop below; errors too
    const char* every_env=getenv("TF_P5_STATS_EVERY");
    const U64 every=every_env?strtoull(every_env,nullptr,10):0;
    // Materialize every graph before announcing a usable epoch. Pre-run against no slab
    // request to initialize HIP dispatch and all launch geometries before taking traffic.
    const int layers=e.layers_served();
    for(int l=0;l<layers;++l)for(int r=1;r<=R;++r)e.capture(l,r);
    for(int l:{0,10,11,29})for(int r=1;r<=R;++r)e.compute(l,r);
    for(int l=L;l<layers;++l)for(int r=1;r<=R;++r)e.run(l,r);
    HIP(hipStreamSynchronize(e.stream));
    U64 old_magic=acquire(&m.cpu->magic);
    require(old_magic==0 || (old_magic==magic && acquire(&m.cpu->abi)==abi),"slab is not ABI v1");
    uint32_t prev=acquire(&m.cpu->epoch);
    require(prev!=UINT32_MAX,"epoch exhausted: replace slab while clients are stopped");
    require(acquire(&m.cpu->done_seq)<=acquire(&m.cpu->req_seq),"invalid slab sequences");
    U64 last=acquire(&m.cpu->req_seq);
    release(&m.cpu->abi,abi);
    release(&m.cpu->heartbeat_ns,ns());
    release(&m.cpu->epoch,prev+1);
    release(&m.cpu->magic,magic);
    printf("READY pid=%d helper epoch=%u last=%llu graphs=%d\n",getpid(),prev+1,(unsigned long long)last,layers*R);fflush(stdout);
    // Idle backoff (helper4): spin only while traffic is recent. After TF_P5_IDLE_SPIN_US (default 30000) without a request the loop
    // sleeps TF_P5_IDLE_SLEEP_US (default 200) between polls, so an idle helper no longer holds a core at 100 % (a few watts of
    // package power, measured with RAPL). The first request after an idle spell waits at most one sleep (+ timer slack) once; the helper spins
    // again right away, so the rest of that round is as before. The heartbeat is still written every ~1 ms. 0 = the old always-spin loop.
    const char* se=getenv("TF_P5_IDLE_SPIN_US"); const char* sl=getenv("TF_P5_IDLE_SLEEP_US");
    const U64 idle_spin_ns=(se?strtoull(se,nullptr,10):30000ULL)*1000ULL;
    const U64 idle_sleep_ns=(sl?strtoull(sl,nullptr,10):200ULL)*1000ULL;
    U64 last_active=ns();
    while(!stopping){
        const U64 until=ns()+1000000;
        U64 seq;
        bool slept=false;
        do {
            seq=acquire(&m.cpu->req_seq);
            if(seq>last || stopping)break;
            slept=idle_sleep_ns && idle_spin_ns && ns()-last_active>idle_spin_ns;
            if(slept){timespec ts{0,long(idle_sleep_ns)};nanosleep(&ts,nullptr);}
            else for(int i=0;i<16;++i)_mm_pause();
        } while(ns()<until);
        if(stopping)break;
        if(seq<=last){release(&m.cpu->heartbeat_ns,ns());continue;}
        const U64 seen=ns();
        uint32_t l=m.cpu->layer,r=m.cpu->rows;
        U64 launched=seen;
        const bool good=!(l>=uint32_t(layers) || !r || r>R || seq!=last+1);
        if(!good){
            release(&m.cpu->status,uint32_t(bad_request));release(&m.cpu->done_seq,seq);
        } else {
            try {
                HIP(hipGraphLaunch(e.graph_of(l,r),e.stream));
                launched=ns();
                // Observe completion on CPU without HIP's implicit blocking wait/scheduler.
                hipError_t rc;
                do {rc=hipStreamQuery(e.stream);if(rc==hipErrorNotReady)_mm_pause();}while(rc==hipErrorNotReady);
                HIP(rc);
            } catch(...) {
                if(acquire(&m.cpu->done_seq)!=seq){release(&m.cpu->status,uint32_t(hip_failure));release(&m.cpu->done_seq,seq);}
                throw;
            }
        }
        last=seq;
        last_active=ns();
        release(&m.cpu->heartbeat_ns,last_active);
        // the counters: after the reply is published and its completion seen
        if(!good)++stats.bad;
        else {
            const int c=l>=uint32_t(L),k=r-1;
            stats.total[c][k].add(last_active-seen);stats.launch[c][k].add(launched-seen);stats.slept[c][k]+=slept;
            if(c){
                U64 st[Stats::NS+1];for(int i=0;i<=Stats::NS;++i)st[i]=e.stamps[i];
                bool sane=true;for(int i=0;i<Stats::NS;++i)sane&=st[i+1]>=st[i];
                if(sane){
                    for(int i=0;i<Stats::NS;++i)stats.gpu[k][i].add(st[i+1]-st[i]);
                    const U64 span=(st[Stats::NS]-st[0])*1000000ULL/U64(stats.rate_khz),host=last_active-seen;
                    stats.other[k].add(host>span?host-span:0);++stats.gpu_n[k];
                }
            }
            if(every && ++stats.since>=every){stats.since=0;stats.print("every");}
        }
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
        for(int j=0;j<DS;++j){
            const int l=L+j;
            e.run(l,r);HIP(hipStreamSynchronize(e.stream));
            HIP(hipMemcpy(ref.data(),ptr<void>(e.y),size_t(r)*D*4,hipMemcpyDeviceToHost));
            HIP(hipMemcpy(pk.data(),ptr<void>(e.dpick),4*r*DSL,hipMemcpyDeviceToHost));
            HIP(hipMemcpy(mw.data(),ptr<void>(e.dmw),4*r*DSL,hipMemcpyDeviceToHost));
            HIP(hipMemcpy(gw.data(),ptr<void>(e.stages[j].gate_w),2*gw.size(),hipMemcpyDeviceToHost));
            HIP(hipMemcpy(gb.data(),ptr<void>(e.stages[j].gate_b),4*NE,hipMemcpyDeviceToHost));
            for(int i=0;i<r;++i){
                double sc[NE],sel[NE],tot=0;
                for(int q=0;q<NE;++q){
                    double lg=0;for(int k=0;k<D;++k)lg+=double(h2f(gw[size_t(q)*D+k]))*b2f(x[size_t(i)*D+k]);
                    sc[q]=std::sqrt(lg>20?lg:std::log1p(std::exp(lg)));sel[q]=sc[q]+gb[q];
                }
                require(pk[i*DSL+DK]==NE && mw[i*DSL+DK]==1.f,"drafter shared slot");
                for(int k=0;k<DK;++k){
                    int best=0;for(int q=1;q<NE;++q)if(sel[q]>sel[best])best=q;
                    const int got=pk[i*DSL+k];
                    require(got>=0&&got<NE&&(got==best||std::abs(sel[got]-sel[best])<1e-4),"drafter routing pick");
                    tot+=sc[got];sel[got]=-INFINITY;
                }
                for(int k=0;k<DK;++k){
                    const double want=sc[pk[i*DSL+k]]/(tot+1e-20)*e.dscale;
                    if(std::abs(want-mw[i*DSL+k])>1e-4*std::max(1.0,std::abs(want))){
                        fprintf(stderr,"drafter weight layer=%d row=%d slot=%d want=%.9g got=%.9g\n",l,i,k,want,mw[i*DSL+k]);
                        require(false,"drafter routing weight");
                    }
                }
            }
            for(int rep=0;rep<=8;++rep){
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
            int l=(j*17+rep*3)%L, type=l>=10&&l<=36;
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
            auto& v=times[t];std::sort(v.begin(),v.end());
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
    int num=0,rate=0;hipDeviceProp_t prop{};
    HIP(hipGetDeviceCount(&num));require(num==1,"expected one isolated HIP device");
    HIP(hipSetDevice(0));HIP(hipGetDeviceProperties(&prop,0));
    require(!strncmp(prop.gcnArchName,arch,7),"wrong HIP architecture");
    HIP(hipDeviceGetAttribute(&rate,hipDeviceAttributeWallClockRate,0));require(rate>0,"unavailable wall clock");
    auto path=getenv("TF_DS_R9700_SLAB");
    const char* slab_path=path&&*path?path:"/dev/shm/tf-r9700-slab";
    Mapping m(slab_path,serve);
    const bool compute_weights=serve||mode=="verify";
    if(compute_weights){
        // TF_P5_DRAFTER_PACK=PATH (stage_draft.py's TFP5DX01 file): also serve layers L .. L+DS-1 (40-42), the DSpark
        // drafter stages' whole MoE, with KIT_DIR/drx-ARCH.hsaco. Unset or empty: exactly the 40 layers as before.
        const char* pack=getenv("TF_P5_DRAFTER_PACK");
        Engine e(arch,argv[2],argv[3],m.gpu,pack);
        if(serve){signal(SIGTERM,stop);signal(SIGINT,stop);server(m,e,rate);}else run_client(m,e,rate,mode);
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
