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
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace p14 {
using Address = uint64_t;
using std::string;
using std::to_string;
constexpr int nrow=2048, hidden=5120, width=1152, experts=384, picks=6;
constexpr size_t ring_size=144*512*2, in_half=nrow*(40960+16+2048+144), out_half=nrow*356+2*ring_size;
constexpr int jobs=nrow*picks/64+experts;
static_assert(in_half==88408064 && out_half==1024000);
inline void check(bool ok,const string& what) { if (!ok) throw std::runtime_error("P14: "+what); }
inline void* ptr(Address p) { return reinterpret_cast<void*>(p); }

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
    void init(const string& kit) {
        std::vector<string> mm={"tf_ds_exl3_rot_in_jm"};
        for(int k:{8,10,12,16}) mm.push_back("tf_ds_exl3_gemm_jm_k"+to_string(k)+"_m256");
        load(kit,"exl3",mm);
        std::vector<string> pf;
        const string prefix="tf_ds_exl3_pf_experts_";
        for(auto name:{"count","place","rot_jobs","jm_combine"}) pf.push_back(prefix+name);
        for(int k:{4,6,8,10,12}) for(auto name:{"gu64_k","down64_k"})
            pf.push_back(prefix+(k==12?"":"jm_")+name+to_string(k));
        load(kit,"exl3_pf",pf);
        load(kit,"aux_hc",{"tf_ds_aux_hc_hot_d5120","tf_ds_aux_hc_finish_d5120"});
        load(kit,"aux_attn",{"tf_ds_aux_sparse_attn_h32_d512"});
        load(kit,"aux_gate",{"tf_ds_aux_gate_logits_d5120"});
        load(kit,"p14_math",{"p14_rms","p14_rope","p14_window","p14_ring","p14_edit","p14_route",
              "p14_swiglu","p14_add","p14_quant","p14_widen","p14_slice","p14_join"});
    }
};

struct Resources {
    hipStream_t copy{}, compute{};
    hipEvent_t ready[2]{}, begin{}, computed{}, returned{};
    hipStream_t upload() const { return copy ? copy : compute; }
    std::vector<void*> gpu,host;
    Address alloc(size_t bytes) {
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

struct Pack {
    struct Record { char name[96]; uint64_t offset,size,k2,reserved; };
    static_assert(sizeof(Record)==128);
    struct Item { Address addr; uint64_t size,k2; };
    std::map<string,Item> items;
    uint64_t limit=0;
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
        check(!memcmp(magic,"TFP14W01",8) && limit>=4096 && limit<=1048576 && count<=65536 && count>0,"pack header");
        std::vector<Record> directory(count); read(directory.data(),count*sizeof(Record));
        const uint64_t data=(24+count*sizeof(Record)+255)&~uint64_t(255);
        check(data<uint64_t(length),"missing weights");
        const Address weights=mem.alloc(uint64_t(length)-data);
        for(const auto& r:directory) {
            check(memchr(r.name,0,sizeof(r.name)) && r.offset>=data && (r.offset&255)==0 &&
                  r.offset<uint64_t(length) && r.size<=uint64_t(length)-r.offset && r.size,"pack directory");
            check(items.emplace(r.name,Item{weights+(r.offset-data),r.size,r.k2}).second,"duplicate tensor");
        }
        check(::lseek(f.fd,off_t(data),SEEK_SET)==off_t(data),"seek pack");
        // Drop only completed synchronous uploads. Include header/padding in
        // the first aligned range; length zero on the last call includes EOF.
        constexpr size_t block=16u<<20;
        std::vector<uint8_t> buf(block);
        uint64_t dropped=0;
        int advice_error=0;
        for(uint64_t offset=data;offset<length;) {
            const size_t size=std::min<uint64_t>(block-offset%block,length-offset);
            read(buf.data(),size); HIP(hipMemcpy(ptr(weights+(offset-data)),buf.data(),size,hipMemcpyHostToDevice));
            offset+=size;
            const int rc=::posix_fadvise(f.fd,off_t(dropped),offset==length ? 0 : off_t(offset-dropped),POSIX_FADV_DONTNEED);
            if(rc && !advice_error) advice_error=rc;
            dropped=offset;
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

// Only one compute stream accesses the reusable workspace. A and B have separate
// pinned inputs, device destinations and copy events, never a borrowed rank buffer.
struct Backend {
    Modules modules;
    Resources mem;
    Pack pack;
    ExpertSet routed[2][2];
    Address input_dev[2]{}, result{}, pos{}, history{}, scales{}, rings{};
    uint8_t *inputs[2]{}, *reply{};
    Address states[2]{}, carry[2]{}, part{}, post{}, comb{}, x{}, gathered{}, rot{}, idx{};
    Address qr{}, kv{}, win{}, q{}, att{}, slice{}, group{}, joined{}, keys{};
    Address logits{}, ids{}, wts{}, shared{}, up{}, gate{}, act{}, xg{}, xu{}, xd{}, z{}, order{}, jobs_buf{}, meta{};
    uint64_t next=0, serial=0;
    bool warming=true;
    // Only armed by the standalone diagnostic after normal warm-up. No live IPC.
    using Tap = void (*)(void*,const string&,Address,size_t);
    Tap trace=nullptr;
    void* trace_ctx=nullptr;
    int trace_start=0;
    void dump(const string& tag,Address addr,size_t bytes,int rank=-1) {
        if(trace) trace(trace_ctx,to_string(trace_start)+"."+tag+(rank<0?"":".r"+to_string(rank)),addr,bytes);
    }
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
        result=a(2*out_half); reply=mem.pinned(2*out_half);
        history=a(pack.limit/2*256);scales=a(pack.limit/2*32);rings=a(2*ring_size);
        std::vector<int64_t> positions(pack.limit);
        for(size_t i=0;i<positions.size();i++) positions[i]=i;
        pos=a(pack.limit*8);HIP(hipMemcpy(ptr(pos),positions.data(),pack.limit*8,hipMemcpyHostToDevice));
        part=a(nrow*40*32*4); post=a(nrow*4*4);comb=a(nrow*16*4);
        x=a(nrow*hidden*2);gathered=a(2*nrow*hidden*4); rot=a(nrow*hidden*2);idx=a(nrow*512*8);
        qr=a(nrow*1280*2);kv=a(nrow*512*2);win=a((nrow+127)*512*2);
        q=a(nrow*16384*2);att=a(nrow*16384*2);slice=a(nrow*4096*2);group=a(nrow*1024*2);joined=a(nrow*4096*2);keys=a(nrow*128*2);
        logits=a(nrow*experts*4);ids=a(nrow*picks*4); wts=a(nrow*picks*4);
        shared=a(nrow*hidden*4);up=a(nrow*width*4);gate=a(nrow*width*4);act=a(nrow*width*2);
        xg=a(nrow*picks*hidden*2);xu=a(nrow*picks*hidden*2);xd=a(nrow*picks*width*2);z=a(nrow*picks*hidden*4);
        order=a(nrow*picks*4); jobs_buf=a(jobs*3*4);meta=a(2050*4);
    }

    template<class... A> void launch(const string& name,int gx,int gy,int threads,A... args) {
        void* argv[]={static_cast<void*>(&args)...};
        HIP(hipModuleLaunchKernel(modules.functions.at(name),gx,gy,1,threads,1,1,0,mem.compute,argv,nullptr));
    }
    template<class... A> void math(const string& name,int count,A... args) {launch("p14_"+name,count,1,256,args...);}
    void dense(const string& name,Address in,Address out,int k,int n,bool fp32=false) {
        const auto& tr=pack.items.at(name+".tr");
        const int k2=int(tr.k2);
        check((tr.k2==8||tr.k2==10||tr.k2==12||tr.k2==16) && tr.size==uint64_t(k)*n*k2/16,"linear "+name);
        const int64_t stride=32*k2;
        launch("tf_ds_exl3_rot_in_jm",(k+511)/512,nrow,128,in,1,int64_t(k),pack.get(name+".suh",k*2),rot,k);
        if(trace && (name.ends_with(".qa") || name.ends_with(".kv"))) dump(name+"_rot",rot,nrow*k*2);
        launch("tf_ds_exl3_gemm_jm_k"+to_string(k2)+"_m256",n/128*(nrow/256),1,256,
               rot,tr.addr,stride,(k/16)*stride,pack.get(name+".svh",n*2),out,int64_t(n),nrow,k,n,int(fp32));
    }
    void edit(const string& name,Address dst) {
        math("edit",nrow,dst,pack.get(name+".r",hidden*4),pack.get(name+".g",hidden*4),pack.get(name+".alpha",4));
    }
    void hc(const string& name,Address& h,Address& pre,int step) {
        const bool posted=step!=0;
        Address dst=posted?states[(step-1)&1]:h;
        Address pre_out=carry[step&1];
        tf_ds_aux_hc_hot_args hot{h,dst,gathered,post,comb,pack.get(name+".fn",24*4*hidden*4),part,
            nrow*hidden,nrow,posted?2:1,posted?3:2,0,pre,x};
        launch("tf_ds_aux_hc_hot_d5120",10*(nrow/32),1,256,hot);
        if(trace) {
            dump(name+".h",dst,nrow*hidden*8);
            dump(name+".cc",x,nrow*hidden*2);
            dump(name+".part",part,nrow*40*32*4);
        }
        tf_ds_aux_hc_finish_args finish{dst,part,pack.get(name+".base",24*4),pack.get(name+".scale",3*4),pre,
            pack.get(name+".norm",hidden*2),x,pre_out,post,comb,1e-20f,1e-6f,nrow,20,1,0};
        launch("tf_ds_aux_hc_finish_d5120",nrow,1,256,finish);
        if(trace) {
            dump(name+".x",x,nrow*hidden*2);
            dump(name+".pre",pre_out,nrow*16);
            dump(name+".post",post,nrow*16);
            dump(name+".comb",comb,nrow*64);
        }
        h=dst;pre=pre_out;
    }
    void moe(const string& layer,int li) {
        tf_ds_aux_gate_args ga{x,pack.get(layer+".gate.weight",experts*hidden*2),logits,nrow,experts,0,0};
        launch("tf_ds_aux_gate_logits_d5120",nrow/128,experts/64,256,ga);
        if(trace) dump(layer+".logits",logits,nrow*experts*4);
        math("route",nrow,logits,pack.get(layer+".gate.bias",experts*4),ids,wts);
        if(trace) {
            dump(layer+".ids",ids,nrow*picks*4);
            dump(layer+".wts",wts,nrow*picks*4);
        }
        for(int r=0;r<2;r++) {
            const string name=layer+".ranks."+to_string(r);
            const auto& set=routed[li][r];
            auto a=set.args;
            a.x=x;a.ids=ids;a.wts=wts;a.xg=xg;a.xu=xu;a.xd=xd;a.z=z;a.order=order;a.jobs=jobs_buf;a.meta=meta;
            a.out=gathered+r*nrow*hidden*4;a.r=nrow;a.slots=picks;a.e=experts;a.d=hidden;a.i=width;
            a.ldx=hidden;a.ldo=hidden;a.maxjobs=jobs;a.nmax=64;a.accumulate=0;a.limit=10.f;a.x_fmt=1;
            auto pf=[&](const string& sym,int grid,int threads=256){launch("tf_ds_exl3_pf_experts_"+sym,grid,1,threads,a);};
            pf("count",1,1024);pf("place",(experts+7)/8);pf("rot_jobs",jobs*((hidden/128+7)/8));
            for(int k:set.gu) pf(string(k==12?"":"jm_")+"gu64_k"+to_string(k),jobs*(width/128));
            for(int k:set.down) pf(string(k==12?"":"jm_")+"down64_k"+to_string(k),jobs*(hidden/256));
            pf("jm_combine",std::min((nrow*(hidden/4)+255)/256,8192));
            if(trace) {
                dump(layer+".order",order,nrow*picks*4,r);
                dump(layer+".xg",xg,nrow*picks*hidden*2,r);
                dump(layer+".xu",xu,nrow*picks*hidden*2,r);
                dump(layer+".xd",xd,nrow*picks*width*2,r);
                dump(layer+".z",z,nrow*picks*hidden*4,r);
                dump(layer+".routed",a.out,nrow*hidden*4,r);
            }
            dense(name+".shared.w1",x,gate,hidden,width,true);
            dense(name+".shared.w3",x,up,hidden,width,true);
            math("swiglu",nrow*width/256,gate,up,act);
            dense(name+".shared.w2",act,shared,width,hidden,true);
            if(trace) {
                dump(layer+".gate",gate,nrow*width*4,r);
                dump(layer+".up",up,nrow*width*4,r);
                dump(layer+".act",act,nrow*width*2,r);
                dump(layer+".down",shared,nrow*hidden*4,r);
            }
            edit(name+".se",shared);
            math("add",nrow*hidden/256,a.out,shared);
            if(trace) dump(layer+".moe",a.out,nrow*hidden*4,r);
        }
    }
    void half(int i,int start) {
        const Address in=input_dev[i], out=result+i*out_half;
        Address h=in,pre=in+nrow*40960;
        const Address selection=pre+nrow*16;
        const Address codes=selection+nrow*2048;
        auto copy=[&](Address dst,Address src,size_t bytes){HIP(hipMemcpyAsync(ptr(dst),ptr(src),bytes,hipMemcpyDeviceToDevice,mem.compute));};
        copy(history+start*128,codes,nrow*128);
        copy(scales+start*16,codes+nrow*128,nrow*16);
        math("widen",nrow,selection,idx);
        if(trace) {
            trace_start=start;
            dump("18.pre_in",pre,nrow*16);
            dump("18.selection",idx,nrow*512*8);
            dump("18.codes14",history+start*128,nrow*128);
            dump("18.scales14",scales+start*16,nrow*16);
        }
        const Address co=pack.get("cos",pack.limit*128)+start*128, si=pack.get("sin",pack.limit*128)+start*128;
        auto rope=[&](Address p,int heads,int dim,int inv=0,int exact=0){math("rope",nrow*heads,p,co,si,heads,dim,inv,exact);};
        auto rms=[&](Address p,int dim,const string& norm,int exact=0){math("rms",nrow,p,pack.get(norm,dim*2),p,dim,exact);};
        for(int li=0;li<2;li++) {
            const string layer=to_string(18+li);
            hc(layer+".am",h,pre,li*2);
            dense(layer+".qa",x,qr,hidden,1280);
            if(trace) dump(layer+".qa",qr,nrow*1280*2);
            rms(qr,1280,layer+".qn");
            dense(layer+".kv",x,kv,hidden,512);
            if(trace) {dump(layer+".kv",kv,nrow*512*2);dump(layer+".qn",qr,nrow*1280*2);}
            rms(kv,512,layer+".kn");rope(kv,1,512);
            const Address ring=rings+li*ring_size;
            math("window",nrow,kv,ring,win,start,nrow);
            math("ring",144,win,ring,start,nrow);
            if(trace) dump(layer+".window",win,(nrow+std::min(start,127))*512*2);
            for(int r=0;r<2;r++) {
                const string name=layer+".ranks."+to_string(r);
                dense(name+".qb",qr,q,1280,16384);
                if(trace) dump(layer+".qb",q,nrow*16384*2,r);
                rope(q,32,512);
                if(trace) dump(layer+".qrope",q,nrow*16384*2,r);
                tf_ds_aux_attn_args a{q,win,pos+8*std::max(0,start-127),history,scales,idx,pos+8*start,0,0,0,
                    pack.get(name+".sink",32*4),att,0,0,0,512,nrow,32,128,1,14,0,0.04419417382415922f,0};
                launch("tf_ds_aux_sparse_attn_h32_d512",nrow,1,256,a);
                if(trace) dump(layer+".att",att,nrow*16384*2,r);
                rope(att,32,512,1);
                if(trace) dump(layer+".inv",att,nrow*16384*2,r);
                for(int g=0;g<4;g++) {
                    math("slice",nrow,att,slice,g);
                    dense(name+".oa."+to_string(g),slice,group,4096,1024);
                    math("join",nrow,group,joined,g);
                }
                const Address partial=gathered+r*nrow*hidden*4;
                dense(name+".ob",joined,partial,4096,hidden,true);
                if(trace) {dump(layer+".oa",joined,nrow*4096*2,r); dump(layer+".ob",partial,nrow*hidden*4,r);}
                edit(name+".oe",partial);
                if(trace) dump(layer+".oe",partial,nrow*hidden*4,r);
            }
            hc(layer+".fm",h,pre,li*2+1);
            moe(layer,li);
        }
        hc("20.am",h,pre,4);
        dense("20.comp",x,kv,hidden,512);
        if(trace) dump("20.comp",kv,nrow*512*2);
        rms(kv,512,"20.norm",1);
        if(trace) dump("20.norm",kv,nrow*512*2);
        dense("20.idx",kv,keys,512,128);
        if(trace) dump("20.idx",keys,nrow*128*2);
        rms(keys,128,"20.inorm",1);
        if(trace) dump("20.inorm",keys,nrow*128*2);
        rope(kv,1,512,0,1);rope(keys,1,128,0,1);
        if(trace) {dump("20.krope",kv,nrow*512*2);dump("20.irope",keys,nrow*128*2);}
        math("quant",nrow,kv,out,out+nrow*256,512);
        math("quant",nrow,keys,out+nrow*288,out+nrow*352,128);
        copy(out+nrow*356,rings,2*ring_size);
    }
    uint8_t* input(unsigned i) { return inputs[i]; }
    uint8_t* output() { return reply; }
    void reset() {
        next=0;
        // Prefix keys are overwritten before first use; the receiver validates every selection.
        HIP(hipMemsetAsync(ptr(rings),0,2*ring_size,mem.compute));
    }
    // A and B own independent host/device slots. Schedule A before the server
    // reads B; its compute stream can execute while B is received and copied.
    void enqueue(unsigned i,uint64_t start) {
        check(i<2 && start==next && start+2*nrow<=pack.limit,"noncontiguous input");
        if(i==0) {
            const auto submit_ns=mono();
            if(!warming) std::fprintf(stderr,"P14 submit batch=%llu start=%llu submit_mono_ns=%llu streams=%d\n",
                (unsigned long long)++serial,(unsigned long long)start,(unsigned long long)submit_ns,mem.copy ? 2 : 1);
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
        HIP(hipMemcpyAsync(reply,ptr(result),2*out_half,hipMemcpyDeviceToHost,mem.compute));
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
        HIP(a);HIP(b);
    }
    // A default instance is used only by the device-free launch-plan fixture.
    Backend() = default;
    Backend(const Backend&)=delete;
    Backend& operator=(const Backend&)=delete;
    Backend(const string& path,const string& kit) {
        mem.init(); modules.init(kit); pack.load(mem,path); prepare();
    }
    void prepare() {
        allocate();
        for(int li=0;li<2;li++) for(int r=0;r<2;r++)
            routed[li][r].init(mem,pack,to_string(li+18)+".ranks."+to_string(r)+".experts");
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
