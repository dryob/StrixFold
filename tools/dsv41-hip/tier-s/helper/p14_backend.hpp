#pragma once
// Included by the Tier S helper only. The process has already selected its one GPU.
// No runtime, device selection, primary-context transition or model reader in rank0.
#include "abi.h"
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#include <map>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef __CUDACC__
#include "cuda/runtime.cuh"
#endif

namespace p14 {
using Address = uint64_t;
using std::string;
using std::to_string;
constexpr int nrow=2048, hidden=5120, width=1152, experts=384, picks=6;
// The helper runs layers [first, 20) and the L20 KV source. L15..L19 all read L14's compressed KV and
// selection (the input below), so only the count of returned window rings changes with `first`.
constexpr int last_layer=20, default_first=18, min_first=15, max_layers=last_layer-min_first;
constexpr size_t ring_size=144*512*2, in_half=nrow*(40960+16+2048+144);
constexpr size_t out_half_for(int layers) { return nrow*356+size_t(layers)*ring_size; }
constexpr size_t out_half=out_half_for(last_layer-default_first);
constexpr int jobs=nrow*picks/64+experts;
static_assert(in_half==88408064 && out_half==1024000);
inline void check(bool ok,const string& what) { if (!ok) throw std::runtime_error("P14: "+what); }
inline void* ptr(Address p) { return reinterpret_cast<void*>(p); }

#ifndef __CUDACC__
inline string gpu_bdf(unsigned domain,unsigned bus,unsigned device) {
    char bdf[32];
    std::snprintf(bdf,sizeof(bdf),"%04x:%02x:%02x.0",domain,bus,device);
    return bdf;
}

// Validate before using the address as a sysfs path component, before HIP initialization.
inline string prefill_pci(const char* value) {
    if(!value || !*value) return "0000:05:00.0";
    unsigned domain,bus,device;
    check(std::sscanf(value,"%4x:%2x:%2x",&domain,&bus,&device)==3 && device<32 &&
          gpu_bdf(domain,bus,device)==value,
          "TF_P5_PREFILL_PCI must be a canonical lowercase PCI address for GPU function 0");
    return value;
}

inline void check_prefill_device(const hipDeviceProp_t& prop,const string& expected) {
    const auto actual=gpu_bdf(prop.pciDomainID,prop.pciBusID,prop.pciDeviceID);
    check(actual==expected && !std::strncmp(prop.gcnArchName,"gfx1201",7),
          "expected isolated gfx1201 at "+expected+" (TF_P5_PREFILL_PCI), got "+prop.gcnArchName+" at "+actual);
}

// Keep module ownership explicit: hipErrorNotFound is sticky even if the next
// lookup succeeds. Every kernel is bound exactly once to its defining ELF.
struct Modules {
    std::map<string,hipFunction_t> functions;
    std::vector<hipModule_t> loaded;
    ~Modules() { for(auto m:loaded) hipModuleUnload(m); }
    void load(const string& kit,const string& family,const std::vector<string>& symbols) {
        hipModule_t mod{};
        HIP(hipModuleLoad(&mod,(kit+"/"+family+".hsaco").c_str()));
        loaded.push_back(mod);
        for(const auto& symbol:symbols) {
            hipFunction_t fn{};
            HIP(hipModuleGetFunction(&fn,mod,symbol.c_str()));
            check(functions.emplace(symbol,fn).second,"duplicate symbol "+symbol);
        }
    }
    void init(const string& kit,bool rank_k=false) {
        std::vector<string> mm={"tf_ds_exl3_rot_in"};
        for(int k:{8,10,12,16}) mm.push_back("tf_ds_exl3_gemm_k"+to_string(k)+"_m256");
        load(kit,"exl3",mm);
        std::vector<string> pf;
        const string prefix="tf_ds_exl3_pf_experts_";
        for(auto name:{"count","place","rot_jobs","jm_combine"}) pf.push_back(prefix+name);
        for(int k:{4,6,8,10,12}) for(auto name:{"gu64_k","down64_k"})
            pf.push_back(prefix+(k==12?"":"jm_")+name+to_string(k));
        load(kit,"exl3_pf",pf);
        load(kit,"aux_hc",{"tf_ds_aux_hc_mix_pf_d5120","tf_ds_aux_hc_finish_d5120"});
        load(kit,"aux_attn",{"tf_ds_aux_sparse_attn_h32_d512"});
        load(kit,"aux_gate",{"tf_ds_aux_gate_logits_d5120"});
        std::vector<string> math{"p14_rms","p14_rope","p14_window","p14_ring","p14_edit","p14_route",
              "p14_swiglu","p14_add","p14_quant","p14_widen","p14_slice","p14_join"};
        if(rank_k) math.push_back("p14_edit_k");
        load(kit,"p14_math",math);
    }
};

#endif

struct Resources {
    hipStream_t copy{}, compute{};
    hipEvent_t ready[2]{}, begin{}, computed{}, returned{};
    hipStream_t upload() const { return copy ? copy : compute; }
    std::vector<void*> gpu,host;
#ifdef __CUDACC__
    size_t allocated=0;
#endif
    Address alloc(size_t bytes) {
#ifdef __CUDACC__
        allocated+=bytes;
#endif
        void* p{}; HIP(hipMalloc(&p,bytes)); gpu.push_back(p); return reinterpret_cast<Address>(p);
    }
    uint8_t* pinned(size_t bytes) {
        void* p{}; HIP(hipHostMalloc(&p,bytes,hipHostMallocDefault));host.push_back(p);return static_cast<uint8_t*>(p);
    }
    void init() {
        HIP(hipStreamCreateWithFlags(&compute,hipStreamNonBlocking));
        const char* mode=std::getenv("TF_P5_PREFILL_SINGLE_STREAM");
        check(!mode || !strcmp(mode,"0") || !strcmp(mode,"1"),"single stream flag must be 0 or 1");
        if(!mode || !strcmp(mode,"0")) HIP(hipStreamCreateWithFlags(&copy,hipStreamNonBlocking));
        for(auto* event:{&ready[0],&ready[1],&begin,&computed,&returned})
            HIP(hipEventCreateWithFlags(event,hipEventDefault));
    }
    ~Resources() {
        if(copy) hipStreamSynchronize(copy);
        if(compute) hipStreamSynchronize(compute);
        for(auto event:{ready[0],ready[1],begin,computed,returned}) if(event) hipEventDestroy(event);
        for(auto p:host) hipHostFree(p);
        for(auto p:gpu) hipFree(p);
        if(copy) hipStreamDestroy(copy);
        if(compute) hipStreamDestroy(compute);
    }
};

#ifdef __CUDACC__
} // namespace p14
#include "cuda/streamed_experts.cuh"
namespace p14 {
#endif

struct Edit { Address r=0,g=0,alpha=0; uint32_t rank=0; };

struct Pack {
    struct Record { char name[96]; uint64_t offset,size,k2,reserved; };
    static_assert(sizeof(Record)==128);
    struct Item { Address addr; uint64_t size,k2; };
    std::map<string,Item> items;
#ifdef __CUDACC__
    StreamedExperts streamed;
#endif
    uint64_t limit=0;
    std::optional<uint64_t> edit_id;
    Edit edit(const string& stem) const {
        const auto r=items.find(stem+".r"), g=items.find(stem+".g"), a=items.find(stem+".alpha");
        if(r==items.end() && g==items.end() && a==items.end()) return {};
        check(r!=items.end() && g!=items.end() && a!=items.end(),"incomplete edit "+stem);
        constexpr size_t row=hidden*sizeof(float);
        const auto rank=r->second.size/row;
        check(rank>=1 && rank<=uint64_t(edit_id ? hidden : 1) && r->second.size%row==0 &&
              g->second.size==row && a->second.size==sizeof(float) &&
              r->second.k2==0 && g->second.k2==0 && a->second.k2==0,"edit shape "+stem);
        return {r->second.addr,g->second.addr,a->second.addr,uint32_t(rank)};
    }
    // The first helper layer: the lowest L with "L.am.fn" below L20; every layer from it to L19 must be there.
    int first_layer(int stop=last_layer) const {
        int first=last_layer;
        for(int l=min_first;l<last_layer;l++) if(items.count(to_string(l)+".am.fn")) { first=l; break; }
        check(first<=default_first && first>=min_first,"pack holds no helper layer in 15..18");
        for(int l=first;l<stop;l++) check(items.count(to_string(l)+".am.fn") && items.count(to_string(l)+".fm.fn"),
                                               "pack layers are not contiguous to requested cut");
        check(!items.count(to_string(first-1)+".am.fn"),"pack holds a layer below 15");
        return first;
    }
    Address get(const string& name, size_t bytes) const {
        const auto& item=items.at(name);
        check(item.size==bytes,"weight shape "+name);
        return item.addr;
    }
    void load(Resources& mem,const string& path) {
        // Keep one fd: never reopen a possibly replaced pathname for eviction.
        struct File { int fd; ~File(){ if(fd>=0) ::close(fd); } } f{::open(path.c_str(),O_RDONLY|O_CLOEXEC)};
        struct stat st{};
        check(f.fd>=0 && ::fstat(f.fd,&st)==0 && S_ISREG(st.st_mode) && st.st_size>=24,"missing pack or short header");
        const uint64_t length=st.st_size;
        auto read=[&](void* p,size_t count){
            auto* out=static_cast<uint8_t*>(p);
            while(count) {
                const auto n=::read(f.fd,out,count);
                if(n<0 && errno==EINTR) continue;
                check(n>0,"short pack"); out+=n; count-=size_t(n);
            }
        };
        char magic[8]; uint64_t count;
        read(magic,8); read(&limit,8); read(&count,8);
        const bool bound_edit=!memcmp(magic,"TFP14W02",8);
        check((bound_edit || !memcmp(magic,"TFP14W01",8)) && limit>=4096 && limit<=1048576 && count<=65536 && count>0,"pack header");
        if(bound_edit) read(&edit_id.emplace(),sizeof(uint64_t));
        std::vector<Record> directory(count); read(directory.data(),count*sizeof(Record));
        const uint64_t data=(24+(bound_edit?sizeof(uint64_t):0)+count*sizeof(Record)+255)&~uint64_t(255);
        check(data<uint64_t(length),"missing weights");
        // Keep file offsets until we choose the device layout.
        for(const auto& r:directory) {
            check(memchr(r.name,0,sizeof(r.name)) && r.offset>=data && (r.offset&255)==0 &&
                  r.offset<uint64_t(length) && r.size<=uint64_t(length)-r.offset && r.size,"pack directory");
            check(items.emplace(r.name,Item{r.offset,r.size,r.k2}).second,"duplicate tensor");
        }
        check(::lseek(f.fd,off_t(data),SEEK_SET)==off_t(data),"seek pack");
        // Drop only completed synchronous uploads. Include header/padding in
        // the first aligned range; length zero on the last call includes EOF.
        constexpr size_t block=16u<<20;
        std::vector<uint8_t> buf(block);
        uint64_t dropped=0;
        int advice_error=0;
        uint64_t offset=data;
        auto upload=[&](uint64_t end,Address device,uint8_t* host) {
            const uint64_t start=offset;
            while(offset<end) {
                const size_t size=std::min<uint64_t>(block-offset%block,end-offset);
                if(host) read(host+(offset-start),size);
                else {
                    read(buf.data(),size);
                    HIP(hipMemcpy(ptr(device+(offset-start)),buf.data(),size,hipMemcpyHostToDevice));
                }
                offset+=size;
                if(offset%block && offset!=length) continue;
                const int rc=::posix_fadvise(f.fd,off_t(dropped),offset==length ? 0 : off_t(offset-dropped),POSIX_FADV_DONTNEED);
                if(rc && !advice_error) advice_error=rc;
                dropped=offset;
            }
        };
#ifdef __CUDACC__
        const char* mode=std::getenv("TF_DS_P14_STREAM_EXPERTS");
        check(!mode || !strcmp(mode,"0") || !strcmp(mode,"1"),"TF_DS_P14_STREAM_EXPERTS must be 0 or 1");
        if(mode && !strcmp(mode,"1")) {
            check(first_layer()==min_first,"expert streaming requires a full L15 pack");
            streamed.plan(items,directory);
            streamed.load(mem,items,data,length,upload);
        } else
#endif
        {
            const Address weights=mem.alloc(length-data);
            for(auto& [name,p]:items) p.addr=weights+(p.addr-data);
            upload(length,weights,nullptr);
        }
        std::fprintf(stderr,"P14 pack bytes=%llu staging=%zu dontneed_errno=%d\n",
                     (unsigned long long)length,block,advice_error);
    }
};

struct ExpertSet {
    tf_ds_exl3_pf_args args{};
    std::set<int> gu,down;
    void init(Resources& mem, const Pack& pack, const string& stem) {
        std::array<Address,3> table{},bits{},su{},sv{};
        std::array<int32_t,experts> gate{};
        for(int j=0;j<3;j++) {
            const string name=stem+std::array<const char*,3>{".w1",".w3",".w2"}[j];
            std::array<Address,experts> pointers{}; std::array<int32_t,experts> k2{};
            for(int i=0;i<experts;i++) {
                const auto& p=pack.items.at(name+".tr."+to_string(i));
                check(p.k2>=4 && p.k2<=12 && !(p.k2%2) && p.size==uint64_t(hidden)*width*p.k2/16,"routed trellis");
                pointers[i]=p.addr; k2[i]=int(p.k2);
                (j==2?down:gu).insert(k2[i]);
            }
            if(j==0) gate=k2;
            if(j==1) check(gate==k2,"gate/up K2 mismatch");
            table[j]=mem.alloc(sizeof(pointers)); bits[j]=mem.alloc(sizeof(k2));
            HIP(hipMemcpy(ptr(table[j]),pointers.data(),sizeof(pointers),hipMemcpyHostToDevice));
            HIP(hipMemcpy(ptr(bits[j]),k2.data(),sizeof(k2),hipMemcpyHostToDevice));
            su[j]=pack.get(name+".suh",experts*(j==2?width:hidden)*2);
            sv[j]=pack.get(name+".svh",experts*(j==2?hidden:width)*2);
        }
        args.gate_ptr=table[0];args.up_ptr=table[1];args.down_ptr=table[2];
        args.gate_k2=bits[0];args.up_k2=bits[1];args.down_k2=bits[2];
        args.suh_g=su[0];args.suh_u=su[1];args.svh_g=sv[0];args.svh_u=sv[1];args.suh_d=su[2];args.svh_d=sv[2];
    }
};

#ifdef __CUDACC__
} // namespace p14
#include "cuda/kernels.cuh"
namespace p14 {
#endif

// Only one compute stream accesses the reusable workspace. A and B have separate
// pinned inputs, device destinations and copy events, never a borrowed rank buffer.
struct Backend {
    Modules modules;
    Resources mem;
    Pack pack;
    ExpertSet routed[max_layers][2];
    Edit oe[max_layers][2],se[max_layers][2];
    int first=default_first;
#ifdef __CUDACC__
    // Offline replay may stop at a new cut, emitting h/pre for the next pass.
    int stop=last_layer;
    int layers() const { return stop-first; }
    cudaEvent_t* layer_events=nullptr;
#else
    int layers() const { return last_layer-first; }
#endif
    size_t reply_half() const { return out_half_for(layers()); }
    size_t output_bytes() const { return 2*reply_half(); }
    int first_layer() const { return first; }
    Address input_dev[2]{}, result{}, pos{}, history{}, scales{}, rings{};
    uint8_t *inputs[2]{}, *reply{};
    Address states[2]{}, carry[2]{}, part{}, post{}, comb{}, x{}, gathered{}, rot{}, idx{};
    Address qr{}, kv{}, win{}, q{}, att{}, slice{}, group{}, joined{}, keys{};
    Address logits{}, ids{}, wts{}, shared{}, up{}, gate{}, act{}, xg{}, xu{}, xd{}, z{}, order{}, jobs_buf{}, meta{};
    uint64_t next=0, serial=0;
    bool warming=true;
    static uint64_t mono() {
        timespec t{}; clock_gettime(CLOCK_MONOTONIC,&t);
        return uint64_t(t.tv_sec)*1000000000ULL+t.tv_nsec;
    }

    void allocate() {
        auto a=[&](size_t bytes){return mem.alloc(bytes);};
        for(int i=0;i<2;i++) {
            inputs[i]=mem.pinned(in_half);input_dev[i]=a(in_half);
            states[i]=a(nrow*hidden*4*2);carry[i]=a(nrow*4*4);
        }
        result=a(output_bytes()); reply=mem.pinned(output_bytes());
        rings=a(layers()*ring_size);
#ifndef __CUDACC__
        history=a(pack.limit/2*256);scales=a(pack.limit/2*32);
        std::vector<int64_t> positions(pack.limit);
        for(size_t i=0;i<positions.size();i++) positions[i]=i;
        pos=a(pack.limit*8);HIP(hipMemcpy(ptr(pos),positions.data(),pack.limit*8,hipMemcpyHostToDevice));
#endif
        part=a(nrow*40*32*4); post=a(nrow*4*4);comb=a(nrow*16*4);
        x=a(nrow*hidden*2);gathered=a(2*nrow*hidden*4); rot=a(nrow*hidden*2);idx=a(nrow*512*8);
        qr=a(nrow*1280*2);kv=a(nrow*512*2);win=a((nrow+127)*512*2);
        q=a(nrow*16384*2);att=a(nrow*16384*2);slice=a(nrow*4096*2);group=a(nrow*1024*2);joined=a(nrow*4096*2);keys=a(nrow*128*2);
        logits=a(nrow*experts*4);ids=a(nrow*picks*4); wts=a(nrow*picks*4);
        shared=a(nrow*hidden*4);up=a(nrow*width*4);gate=a(nrow*width*4);act=a(nrow*width*2);
        xg=a(nrow*picks*hidden*2);xu=a(nrow*picks*hidden*2);xd=a(nrow*picks*width*2);z=a(nrow*picks*hidden*4);
        order=a(nrow*picks*4); jobs_buf=a(jobs*3*4);meta=a(2050*4);
    }

    template<class... A> void launchLds(const string& name,int gx,int gy,int threads,unsigned lds,A... args) {
        void* argv[]={static_cast<void*>(&args)...};
#ifdef __CUDACC__
        HIP(cudaLaunchKernel(modules.functions.at(name),dim3(gx,gy),threads,argv,lds,mem.compute));
#else
        HIP(hipModuleLaunchKernel(modules.functions.at(name),gx,gy,1,threads,1,1,lds,mem.compute,argv,nullptr));
#endif
    }
    template<class... A> void launch(const string& name,int gx,int gy,int threads,A... args) {
        launchLds(name,gx,gy,threads,0,args...);
    }
    template<class... A> void math(const string& name,int count,A... args) {launch("p14_"+name,count,1,256,args...);}
    void dense(const string& name,Address in,Address out,int k,int n,bool fp32=false) {
        const auto& tr=pack.items.at(name+".tr");
        const int k2=int(tr.k2);
        check((tr.k2==8||tr.k2==10||tr.k2==12||tr.k2==16) && tr.size==uint64_t(k)*n*k2/16,"linear "+name);
#ifdef __CUDACC__
        modules.dense(k,n,k2,tr.addr,pack.get(name+".suh",k*2),pack.get(name+".svh",n*2),in,out,rot,z,fp32);
#else
        const int64_t stride=32*k2;
        launch("tf_ds_exl3_rot_in",(k+511)/512,nrow,128,in,1,int64_t(k),pack.get(name+".suh",k*2),rot,k);
        launch("tf_ds_exl3_gemm_k"+to_string(k2)+"_m256",n/128*(nrow/256),1,256,
               rot,tr.addr,stride,(k/16)*stride,pack.get(name+".svh",n*2),out,int64_t(n),nrow,k,n,int(fp32));
#endif
    }
    void edit(const Edit& e,Address dst) {
        if(e.rank==1) math("edit",nrow,dst,e.r,e.g,e.alpha);
        if(e.rank>1) launchLds("p14_edit_k",nrow,1,256,e.rank*sizeof(float),dst,e.r,e.g,e.alpha,e.rank);
    }
    void hc(const string& name,Address& h,Address& pre,int step) {
        const bool posted=step!=0;
        Address dst=posted?states[(step-1)&1]:h;
        Address pre_out=carry[step&1];
        tf_ds_aux_hc_mix_args hot{h,dst,gathered,post,comb,pack.get(name+".fn",24*4*hidden*4),part,
            nrow*hidden,nrow,posted?2:1,posted?3:2,0,pre,x};
        tf_ds_aux_hc_finish_args finish{dst,part,pack.get(name+".base",24*4),pack.get(name+".scale",3*4),pre,
            pack.get(name+".norm",hidden*2),x,pre_out,post,comb,1e-20f,1e-6f,nrow,20,1,0};
#ifdef __CUDACC__
        modules.hc(hot,finish,z);
#else
        launch("tf_ds_aux_hc_mix_pf_d5120",10*(nrow/32),1,256,hot);
        launch("tf_ds_aux_hc_finish_d5120",nrow,1,256,finish);
#endif
        h=dst;pre=pre_out;
    }
    void moe(const string& layer,int li) {
        tf_ds_aux_gate_args ga{x,pack.get(layer+".gate.weight",experts*hidden*2),logits,nrow,experts,0,0};
#ifdef __CUDACC__
        modules.gate(ga,z);
#else
        launch("tf_ds_aux_gate_logits_d5120",nrow/128,experts/64,256,ga);
#endif
        math("route",nrow,logits,pack.get(layer+".gate.bias",experts*4),ids,wts);
        for(int r=0;r<2;r++) {
            const string name=layer+".ranks."+to_string(r);
            const auto& set=routed[li][r];
            auto a=set.args;
            a.x=x;a.ids=ids;a.wts=wts;a.xg=xg;a.xu=xu;a.xd=xd;a.z=z;a.order=order;a.jobs=jobs_buf;a.meta=meta;
            a.out=gathered+r*nrow*hidden*4;a.r=nrow;a.slots=picks;a.e=experts;a.d=hidden;a.i=width;
            a.ldx=hidden;a.ldo=hidden;a.maxjobs=jobs;a.nmax=64;a.accumulate=0;a.limit=10.f;a.x_fmt=1;
#ifdef __CUDACC__
            if(r==1) pack.streamed.wait(mem.compute);
            modules.routed(a,set);
#else
            auto pf=[&](const string& sym,int grid,int threads=256){launch("tf_ds_exl3_pf_experts_"+sym,grid,1,threads,a);};
            pf("count",1,1024);pf("place",(experts+7)/8);pf("rot_jobs",jobs*((hidden/128+7)/8));
            for(int k:set.gu) pf(string(k==12?"":"jm_")+"gu64_k"+to_string(k),jobs*(width/128));
            for(int k:set.down) pf(string(k==12?"":"jm_")+"down64_k"+to_string(k),jobs*(hidden/256));
            pf("jm_combine",std::min((nrow*(hidden/4)+255)/256,8192));
#endif
            dense(name+".shared.w1",x,gate,hidden,width,true);
            dense(name+".shared.w3",x,up,hidden,width,true);
            math("swiglu",nrow*width/256,gate,up,act);
            dense(name+".shared.w2",act,shared,width,hidden,true);
            edit(se[li][r],shared);
            math("add",nrow*hidden/256,a.out,shared);
        }
    }
    void half(int i,int start) {
        const Address in=input_dev[i], out=result+i*reply_half();
        Address h=in,pre=in+nrow*40960;
        const Address selection=pre+nrow*16;
        const Address codes=selection+nrow*2048;
        auto copy=[&](Address dst,Address src,size_t bytes){HIP(hipMemcpyAsync(ptr(dst),ptr(src),bytes,hipMemcpyDeviceToDevice,mem.compute));};
#ifdef __CUDACC__
        gpu::expand<<<nrow/2,256,0,mem.compute>>>(gpu::at<uint8_t>(codes),gpu::at<uint8_t>(codes+nrow*128),
            gpu::at<uint16_t>(modules.cache)+start*256);
#else
        copy(history+start*128,codes,nrow*128);
        copy(scales+start*16,codes+nrow*128,nrow*16);
#endif
        math("widen",nrow,selection,idx);
        const Address co=pack.get("cos",pack.limit*128)+start*128, si=pack.get("sin",pack.limit*128)+start*128;
        auto rope=[&](Address p,int heads,int dim,int inv=0,int exact=0){math("rope",nrow*heads,p,co,si,heads,dim,inv,exact);};
        auto rms=[&](Address p,int dim,const string& norm,int exact=0){math("rms",nrow,p,pack.get(norm,dim*2),p,dim,exact);};
        for(int li=0;li<layers();li++) {
#ifdef __CUDACC__
            pack.streamed.prefetch(mem.compute,li);
#endif
            const string layer=to_string(first+li);
            hc(layer+".am",h,pre,li*2);
            dense(layer+".qa",x,qr,hidden,1280);rms(qr,1280,layer+".qn");
            dense(layer+".kv",x,kv,hidden,512);rms(kv,512,layer+".kn");rope(kv,1,512);
            const Address ring=rings+li*ring_size;
            math("window",nrow,kv,ring,win,start,nrow);
            math("ring",144,win,ring,start,nrow);
            for(int r=0;r<2;r++) {
                const string name=layer+".ranks."+to_string(r);
                dense(name+".qb",qr,q,1280,16384);rope(q,32,512);
#ifdef __CUDACC__
                gpu::attention<<<nrow,256,0,mem.compute>>>(gpu::at<uint16_t>(q),gpu::at<uint16_t>(win),
                    gpu::at<uint16_t>(modules.cache),gpu::at<int64_t>(idx),gpu::at<float>(pack.get(name+".sink",32*4)),
                    gpu::at<uint16_t>(att),start);
#else
                tf_ds_aux_attn_args a{q,win,pos+8*std::max(0,start-127),history,scales,idx,pos+8*start,0,0,0,
                    pack.get(name+".sink",32*4),att,0,0,0,512,nrow,32,128,1,14,0,0.04419417382415922f,0};
                launch("tf_ds_aux_sparse_attn_h32_d512",nrow,1,256,a);
#endif
                rope(att,32,512,1);
                for(int g=0;g<4;g++) {
                    math("slice",nrow,att,slice,g);
                    dense(name+".oa."+to_string(g),slice,group,4096,1024);
                    math("join",nrow,group,joined,g);
                }
                const Address partial=gathered+r*nrow*hidden*4;
                dense(name+".ob",joined,partial,4096,hidden,true); edit(oe[li][r],partial);
            }
            hc(layer+".fm",h,pre,li*2+1);
            moe(layer,li);
#ifdef __CUDACC__
            if(layer_events) HIP(cudaEventRecord(layer_events[li],mem.compute));
#endif
        }
#ifdef __CUDACC__
        if(stop!=last_layer) {
            gpu::postHC<<<nrow*hidden/256,256,0,mem.compute>>>(gpu::at<uint16_t>(h),gpu::at<uint16_t>(in),
                gpu::at<float>(gathered),gpu::at<float>(post),gpu::at<float>(comb));
            copy(in+nrow*40960,pre,nrow*16);
            return;
        }
#endif
        hc("20.am",h,pre,2*layers());
        dense("20.comp",x,kv,hidden,512);rms(kv,512,"20.norm",1);
        dense("20.idx",kv,keys,512,128);rms(keys,128,"20.inorm",1);
        rope(kv,1,512,0,1);rope(keys,1,128,0,1);
        math("quant",nrow,kv,out,out+nrow*256,512);
        math("quant",nrow,keys,out+nrow*288,out+nrow*352,128);
        copy(out+nrow*356,rings,layers()*ring_size);
    }
    uint8_t* input(unsigned i) { return inputs[i]; }
    uint8_t* output() { return reply; }
    void reset() {
        next=0;
        // Prefix keys are overwritten before first use; the receiver validates every selection.
        HIP(hipMemsetAsync(ptr(rings),0,layers()*ring_size,mem.compute));
    }
    int stream_count() const {
        int count=mem.copy ? 2 : 1;
#ifdef __CUDACC__
        if(pack.streamed.transfer) count++;
#endif
        return count;
    }
    // A and B own independent host/device slots. Schedule A before the server
    // reads B; its compute stream can execute while B is received and copied.
    void enqueue(unsigned i,uint64_t start) {
        check(i<2 && start==next && start+2*nrow<=pack.limit,"noncontiguous input");
        if(i==0) {
            const auto submit_ns=mono();
            if(!warming) std::fprintf(stderr,"P14 submit batch=%llu start=%llu submit_mono_ns=%llu streams=%d\n",
                (unsigned long long)++serial,(unsigned long long)start,(unsigned long long)submit_ns,stream_count());
            HIP(hipEventRecord(mem.begin,mem.upload()));
        }
        HIP(hipMemcpyAsync(ptr(input_dev[i]),inputs[i],in_half,hipMemcpyHostToDevice,mem.upload()));
        HIP(hipEventRecord(mem.ready[i],mem.upload()));
        if(mem.copy) HIP(hipStreamWaitEvent(mem.compute,mem.ready[i],0));
        // Same compute FIFO for both halves: B cannot race A's ring/history
        // updates or A's snapshot copy even if its upload has already finished.
        half(int(i),int(start)+int(i)*nrow);
    }
    void finish(uint64_t start) {
        check(start==next,"unexpected completion");
        HIP(hipEventRecord(mem.computed,mem.compute));
        HIP(hipMemcpyAsync(reply,ptr(result),output_bytes(),hipMemcpyDeviceToHost,mem.compute));
        HIP(hipEventRecord(mem.returned,mem.compute));
        // All work including D2H has already been queued. Observe each event
        // independently: a later hang must not erase earlier observations.
        auto stamp=[&](hipEvent_t end,const char* phase) {
            HIP(hipEventSynchronize(end));
            const auto observed=mono();
            float ms=0;
            HIP(hipEventElapsedTime(&ms,mem.begin,end));
            if(!warming) std::fprintf(stderr,"P14 %s batch=%llu start=%llu gpu_offset_ms=%.6f observed_mono_ns=%llu\n",
                phase,(unsigned long long)serial,(unsigned long long)start,ms,(unsigned long long)observed);
        };
        stamp(mem.ready[1],"h2d_done");
        stamp(mem.computed,"compute_done");
        stamp(mem.returned,"d2h_done");
        HIP(hipStreamSynchronize(mem.compute));
        next+=2*nrow;
    }
    void drain() {
        auto a=mem.copy ? hipStreamSynchronize(mem.copy) : hipSuccess;
        auto b=hipStreamSynchronize(mem.compute);
#ifdef __CUDACC__
        if(pack.streamed.transfer) HIP(hipStreamSynchronize(pack.streamed.transfer));
#endif
        HIP(a);HIP(b);
    }
    // A default instance is used only by the device-free launch-plan fixture.
    Backend() = default;
    Backend(const Backend&)=delete;
    Backend& operator=(const Backend&)=delete;
#ifdef __CUDACC__
    explicit Backend(const string& path,int end=last_layer) : stop(end) {
        mem.init(); pack.load(mem,path);
        first=pack.first_layer(stop);
        bindEdits(); modules.init(mem,pack.limit);
#else
    Backend(const string& path,const string& kit) {
        mem.init(); pack.load(mem,path); first=pack.first_layer(); modules.init(kit,bindEdits());
#endif
        prepare();
    }
    bool bindEdits() {
        bool rank_k=false;
        for(int li=0;li<layers();li++) for(int r=0;r<2;r++) {
            const string stem=to_string(li+first)+".ranks."+to_string(r);
            oe[li][r]=pack.edit(stem+".oe");
            se[li][r]=pack.edit(stem+".se");
            rank_k=rank_k || oe[li][r].rank>1 || se[li][r].rank>1;
        }
        return rank_k;
    }
    void prepare() {
        allocate();
        for(int li=0;li<layers();li++) for(int r=0;r<2;r++)
            routed[li][r].init(mem,pack,to_string(li+first)+".ranks."+to_string(r)+".experts");
        // Exercise every dispatch and both ring positions before the helper's READY.
        // Warm-up has no socket, is not a serving request and never touches the decode slab.
        reset();
        for(int i=0;i<2;i++) {
            memset(inputs[i],0,in_half);
            memset(inputs[i]+nrow*(40960+16),0xff,nrow*2048);
            enqueue(i,0);
        }
        finish(0);reset();drain();warming=false;
    }
};
} // namespace p14