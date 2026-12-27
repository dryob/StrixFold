#include <hip/hip_runtime.h>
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

struct Engine {
    struct Linear {U64 t,su,sv,tp,kp;int k2;};
    struct Layer {Linear w[3];U64 r=0,g=0;float alpha=0;};
    hipStream_t stream{};
    hipModule_t ex{},dense{};
    hipFunction_t prep{},gu{},down{},rot{},gl[2]{},swi{},edit{};
    std::array<Layer,L> layers{};
    std::vector<void*> memory;
    U64 x,y,xg,xu,xd,z,ids,count,members,epoch,ready,readycnt,gucnt,dcnt,pick;
    U64 g,u,h,raw,counters[3];
    hipGraphExec_t graphs[L][R]{};
    Slab* slab;
    U64 request_seq;
    int W=tier_s::W;
    U64 alloc(size_t n,const void* p=nullptr){
        void* q;HIP(hipMalloc(&q,n));memory.push_back(q);
        if(p)HIP(hipMemcpy(q,p,n,hipMemcpyHostToDevice));else HIP(hipMemset(q,0,n));
        return U64(q);
    }
    template<class T> U64 upload(const T& v){return alloc(sizeof(T),&v);}
    Engine(const char* arch,const char* weights,const char* kit,Slab* slab):slab(slab){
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
        // Host->VRAM copies are synchronous; also complete HIP initialization before readiness.
        HIP(hipDeviceSynchronize());
    }
    ~Engine(){
        for(auto& per_layer:graphs)for(auto ge:per_layer)if(ge)hipGraphExecDestroy(ge);
        for(auto p:memory)hipFree(p);
        hipModuleUnload(dense);hipModuleUnload(ex);hipStreamDestroy(stream);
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
    void capture(int l,int r){
        HIP(hipStreamBeginCapture(stream,hipStreamCaptureModeThreadLocal));
        hipLaunchKernelGGL(receive,dim3(1),dim3(256),0,stream,slab,ptr<uint4>(x),r*D/8,ptr<U64>(request_seq));
        compute(l,r);
        hipLaunchKernelGGL(reply,dim3(1),dim3(256),0,stream,slab,ptr<float4>(y),r*D/4,ptr<U64>(request_seq));
        hipGraph_t graph{};HIP(hipStreamEndCapture(stream,&graph));
        HIP(hipGraphInstantiate(&graphs[l][r-1],graph,nullptr,nullptr,0));HIP(hipGraphDestroy(graph));
    }
};

void server(Mapping& m,Engine& e){
    // Materialize every graph before announcing a usable epoch. Pre-run against no slab
    // request to initialize HIP dispatch and all launch geometries before taking traffic.
    for(int l=0;l<L;++l)for(int r=1;r<=R;++r)e.capture(l,r);
    for(int l:{0,10,11,29})for(int r=1;r<=R;++r)e.compute(l,r);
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
    printf("READY pid=%d helper epoch=%u last=%llu graphs=%d\n",getpid(),prev+1,(unsigned long long)last,L*R);fflush(stdout);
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
        do {
            seq=acquire(&m.cpu->req_seq);
            if(seq>last || stopping)break;
            if(idle_sleep_ns && idle_spin_ns && ns()-last_active>idle_spin_ns){timespec ts{0,long(idle_sleep_ns)};nanosleep(&ts,nullptr);}
            else for(int i=0;i<16;++i)_mm_pause();
        } while(ns()<until);
        if(stopping)break;
        if(seq<=last){release(&m.cpu->heartbeat_ns,ns());continue;}
        uint32_t l=m.cpu->layer,r=m.cpu->rows;
        if(l>=L || !r || r>R || seq!=last+1){
            release(&m.cpu->status,uint32_t(bad_request));release(&m.cpu->done_seq,seq);
        } else {
            try {
                HIP(hipGraphLaunch(e.graphs[l][r-1],e.stream));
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
        release(&m.cpu->heartbeat_ns,ns());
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

void run_client(Mapping& m,Engine& e,int rate,const std::string& mode){
    Client c(m,e,rate);
    printf("READY pid=%d gfx1151 epoch=%u clock=%d\n",getpid(),c.epoch,rate);fflush(stdout);
    if(mode!="verify"){
        auto q=c.send(10,1,300);
        printf("FAULT %s seq=%llu wait_us=%.3f code=%u\n",mode.c_str(),(unsigned long long)c.seq,q.us,q.code);
        require(q.code==3 && q.us>=299 && q.us<=350,"client failed to meet the 300 us fault deadline");
        return;
    }
    auto invalid=c.send(L,1,20000);require(invalid.code==bad_request,"bad layer not rejected");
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
        Engine e(arch,argv[2],argv[3],m.gpu);
        if(serve){signal(SIGTERM,stop);signal(SIGINT,stop);server(m,e);}else run_client(m,e,rate,mode);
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
