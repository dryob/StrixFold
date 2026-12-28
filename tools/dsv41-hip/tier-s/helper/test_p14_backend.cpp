// Host-only: exercise the actual launch plan, argument binding, two-event ownership,
// reset and warm-up. No ROCm or model inputs, no claim about device arithmetic.
#include <cstdint>
#include <cstdlib>
#include <map>
#include <vector>
#include <string>
#include <stdexcept>
#include <iostream>
#include <cstring>
#include <filesystem>
#include <cassert>
#include <fstream>
struct hipDeviceProp_t { int pciDomainID,pciBusID,pciDeviceID; char gcnArchName[64]; };
using hipStream_t=int; using hipEvent_t=int; using hipModule_t=int; using hipFunction_t=int;
constexpr int hipSuccess=0,hipEventDefault=0,hipHostMallocDefault=0,hipStreamNonBlocking=1,hipEventDisableTiming=2,hipMemcpyHostToDevice=3,hipMemcpyDeviceToDevice=4,hipMemcpyDeviceToHost=5;
static int handles=0, streams=0;
static std::map<int,int> stamps;
static int hipEventElapsedTime(float* ms,int a,int b){
    if(!stamps.count(a)||!stamps.count(b)) return 1;
    *ms=float(stamps.at(b)-stamps.at(a));return *ms<0;
}
static std::map<int,std::string> names,modules;
static std::map<int,int> event_owner;
static std::vector<std::string> logbook;
struct EditLaunch { uint64_t y,r,g,alpha; unsigned rank; };
static std::vector<EditLaunch> edit_launches;
static uintptr_t cursor=0x100000000ULL;
static int hipMalloc(void** p,size_t n){*p=reinterpret_cast<void*>(cursor);cursor+=(n+255)&~size_t(255);return 0;}
static int hipHostMalloc(void** p,size_t n,int){*p=std::malloc(n);return !*p;}
static int hipModuleLoad(int* m,const char* path){*m=++handles;modules[*m]=std::filesystem::path(path).stem();return 0;}
static int hipModuleGetFunction(int* f,int m,const char* s){
    const std::string name(s);
    const char* expected=name.starts_with("p14_")?"p14_math":name.starts_with("tf_ds_exl3_pf_")?"exl3_pf":name.starts_with("tf_ds_exl3_")?"exl3":name.starts_with("tf_ds_aux_gate")?"aux_gate":name.starts_with("tf_ds_aux_hc")?"aux_hc":"aux_attn";
    if(modules.at(m)!=expected) return 1;
    *f=++handles;names[*f]=s;return 0;
}
static int hipModuleLaunchKernel(int f,int gx,int gy,int gz,int bx,int by,int bz,unsigned lds,int stream,void** args,void*){
    if(!gx || !gy || !bx || stream!=1 || !args) return 1;
    const auto& name=names.at(f);
    if(name=="p14_edit" || name=="p14_edit_k") {
        const bool multi=name=="p14_edit_k";
        const unsigned rank=multi ? *static_cast<const uint32_t*>(args[4]) : 1;
        assert(gx==2048 && gy==1 && gz==1 && bx==256 && by==1 && bz==1);
        assert(multi ? (rank>1 && lds==4*rank) : lds==0);
        edit_launches.push_back({*static_cast<const uint64_t*>(args[0]),*static_cast<const uint64_t*>(args[1]),
                                 *static_cast<const uint64_t*>(args[2]),*static_cast<const uint64_t*>(args[3]),rank});
    }
    logbook.push_back(name);return 0;
}
static int hipStreamCreateWithFlags(int* p,int){streams++;*p=++handles;return 0;}
static int hipEventCreateWithFlags(int* p,int){*p=++handles;return 0;}
static int hipEventRecord(int e,int s){
    event_owner[e]=s;stamps[e]=int(logbook.size());
    logbook.push_back("record"+std::to_string(e-streams));return 0;
}
static int hipStreamWaitEvent(int s,int e,int){logbook.push_back("wait"+std::to_string(e-streams));return s!=1||event_owner.at(e)!=2;}
static int hipEventSynchronize(int e){
    logbook.push_back("observe"+std::to_string(e-streams));return !event_owner.count(e);
}
static int hipStreamSynchronize(int s){logbook.push_back("sync"+std::to_string(s));return 0;}
static size_t expected_return=2048000;
static int hipMemcpyAsync(void*,const void*,size_t n,int kind,int stream){
    if(kind==hipMemcpyHostToDevice) return stream!=streams || n!=88408064;
    if(kind==hipMemcpyDeviceToHost) {logbook.push_back("return");return stream!=1||n!=expected_return;}
    return stream!=1;
}
static int hipMemsetAsync(void*,int,size_t,int s){logbook.push_back("reset");return s!=1;}
static int hipMemcpy(void*,const void*,size_t,int){return 0;}
static void hipFree(void*){} static void hipHostFree(void* p){std::free(p);}
static void hipStreamDestroy(int){} static void hipEventDestroy(int){} static void hipModuleUnload(int){}
#define HIP(x) do {if ((x)!=0) throw std::runtime_error(#x);} while(0)
#include "p14_backend.hpp"
#include "cuda/streamed_experts.cuh"
#include "p14_server.hpp"
static_assert(p14::half_input_bytes == p14::in_half && p14::output_bytes == 2*p14::out_half);
static void device_selection() {
    const auto rejects=[](auto check) {
        try { check(); } catch(const std::runtime_error&) { return; }
        throw std::runtime_error("invalid P14 device admitted");
    };
    const hipDeviceProp_t legacy{0,5,0,"gfx1201"};
    p14::check_prefill_device(legacy,p14::prefill_pci(nullptr));
    p14::check_prefill_device(legacy,p14::prefill_pci(""));
    const auto pci=p14::prefill_pci("000a:bc:1f.0");
    p14::check_prefill_device({10,188,31,"gfx1201:xnack-"},pci);
    rejects([&]{ p14::check_prefill_device(legacy,pci); });
    rejects([&]{ p14::check_prefill_device({10,188,31,"gfx1151"},pci); });
    for(auto bad:{"000a:BC:1f.0","000a:bc:20.0","000a:bc:1f.1","000a:bc:1f.0/..","bc:1f.0","a:bc:1f.0"})
        rejects([&]{ p14::prefill_pci(bad); });
}

// Exercise the CUDA pack layout with tiny stand-ins for the staged trellises.
// The real device copy/event path is covered by replay and the wire client.
static void streamed_layout() {
    using namespace p14;
    Resources mem;
    StreamedExperts stream;
    std::map<string,Pack::Item> items;
    std::vector<Pack::Record> records;
    constexpr uint64_t data=4096;
    uint64_t offset=data;
    auto add=[&](const string& key,uint64_t size) {
        items.emplace(key,Pack::Item{offset,size,0});
        records.push_back({{},offset,size,0,0});
        offset+=size;
    };
    for(int l=min_first;l<last_layer;l++) {
        const string stem=to_string(l)+".ranks.1.experts.";
        add(to_string(l)+".am.fn",256);
        for(int e=0;e<experts/2;e++) for(auto proj:{"w1","w3","w2"})
            add(stem+proj+".tr."+to_string(e),l<18 ? 512 : 256);
        add(stem+"w1.tr.192",256);
    }
    auto reject=[&] {
        try { stream.plan(items,records); }
        catch(const std::runtime_error&) { return; }
        throw std::runtime_error("invalid streaming layout accepted");
    };
    records[1].offset-=256;
    reject();
    records[1].offset+=256;
    auto& third=items.at("15.ranks.1.experts.w2.tr.0");
    third.addr+=256;
    reject();
    third.addr-=256;
    stream.plan(items,records);

    uint64_t at=data, copied=0;
    int count=0;
    Address base=0;
    stream.load(mem,items,data,offset,[&](uint64_t end,Address dst,uint8_t* pinned) {
        assert(at<end && end<=offset);
        if(pinned) {
            const auto& s=stream.spans.at(count++);
            assert(!dst && pinned==s.host && at==s.begin && end==s.end);
        } else {
            if(!base) base=dst;
            assert(dst==base+copied);
            copied+=end-at;
        }
        at=end;
    });
    assert(at==offset && copied==max_layers*512 && count==max_layers);
    for(int i=0;i<max_layers;i++) {
        const string layer=to_string(min_first+i);
        const string stem=layer+".ranks.1.experts.";
        assert(items.at(layer+".am.fn").addr==base+i*512);
        assert(items.at(stem+"w1.tr.0").addr==stream.slot);
        const auto& last=items.at(stem+"w2.tr.191");
        assert(last.addr+last.size==stream.slot+stream.spans[i].size());
        assert(items.at(stem+"w1.tr.192").addr==base+i*512+256);
    }
}

static void pack_io() {
    // A real file and the production directory loader, with only hipMalloc/copy faked.
    char path[]=".p14-pack-test-XXXXXX";
    const int fd=mkstemp(path);
    assert(fd>=0);
    close(fd);
    struct Remove { const char* path; ~Remove(){unlink(path);} } remove{path};
    constexpr uint64_t row=5120*4, limit=4096, count=5, id=0x0807060504030201;
    for(bool bound:{false,true}) {
        const uint64_t rank=bound?2:1;
        constexpr uint64_t start=768;
        const p14::Pack::Record entries[]{
            {"18.ranks.0.oe.r",start,row*rank,0,0},
            {"18.ranks.0.oe.g",start+row*rank,row,0,0},
            {"18.ranks.0.oe.alpha",start+row*(rank+1),4,0,0},
            {"cos",start+row*(rank+1)+256,128,0,0},
            {"sin",start+row*(rank+1)+512,128,0,0},
        };
        {
            std::ofstream f(path,std::ios::binary|std::ios::trunc);
            f.write(bound?"TFP14W02":"TFP14W01",8);
            f.write(reinterpret_cast<const char*>(&limit),8);
            f.write(reinterpret_cast<const char*>(&count),8);
            if(bound) f.write(reinterpret_cast<const char*>(&id),8);
            f.write(reinterpret_cast<const char*>(entries),sizeof(entries));
            f.seekp(entries[4].offset+entries[4].size-1);
            f.put('\0');
            assert(f.good());
        }
        p14::Pack p;
        p14::Resources mem;
        p.load(mem,path);
        assert(p.limit==limit && p.edit_id.has_value()==bound && p.edit_id.value_or(0)==(bound?id:0));
        const auto e=p.edit("18.ranks.0.oe");
        assert(e.rank==rank && e.g==e.r+row*rank && e.alpha==e.g+row);
        assert(!p.edit("18.ranks.0.se").rank);
        const auto rejects=[&](const char* what) {
            try { (void)p.edit("18.ranks.0.oe"); }
            catch(const std::runtime_error& err) { assert(std::string(err.what()).find(what)!=std::string::npos); return; }
            throw std::runtime_error("malformed edit was admitted");
        };
        p.items.at("18.ranks.0.oe.r").size=bound ? row*rank+4 : 2*row;
        rejects("edit shape");
        p.items.erase("18.ranks.0.oe.g");
        rejects("incomplete edit");
    }
}

int main(int argc,char** argv){
    device_selection();
    pack_io();
    streamed_layout();
    const std::string mode=argc>1?argv[1]:"legacy";
    assert(mode=="legacy" || mode=="rank-k" || mode=="plain" || mode=="from15");
    p14::Backend b;
    b.mem.init();b.pack.limit=8192;
    // from15: the helper runs L15..L19 (TF_DS_TAIL_FROM=15) with legacy rank-1 edits on every layer.
    const int first=mode=="from15" ? 15 : 18, layers=20-first;
    if(mode=="rank-k") b.pack.edit_id=0x0807060504030201;
    const bool single=std::getenv("TF_P5_PREFILL_SINGLE_STREAM") && std::string(std::getenv("TF_P5_PREFILL_SINGLE_STREAM"))=="1";
    if(single && b.mem.copy && b.mem.copy!=b.mem.compute) { std::cerr<<"extra copy queue in single-stream mode\n"; return 5; }
    auto add=[&](const std::string& s,size_t bytes,uint64_t k=0){b.pack.items[s]={b.mem.alloc(bytes),bytes,k};};
    auto lin=[&](const std::string& s,int in,int out,int bits=10){add(s+".tr",uint64_t(in)*out*bits/16,bits);add(s+".suh",in*2);add(s+".svh",out*2);};
    add("cos",8192*128);add("sin",8192*128);
    for(int l=first;l<=20;l++) {
        const auto z=std::to_string(l);
        for(auto hc:{z+".am",z+".fm"}) {add(hc+".fn",24*4*5120*4);add(hc+".scale",12);add(hc+".base",96);add(hc+".norm",10240);}
        if(l==20) {lin(z+".idx",512,128);lin(z+".comp",5120,512);add(z+".norm",1024);add(z+".inorm",256);continue;}
        lin(z+".qa",5120,1280);add(z+".qn",2560);lin(z+".kv",5120,512);add(z+".kn",1024);
        add(z+".gate.weight",384*5120*2);add(z+".gate.bias",384*4);
        for(int r:{0,1}) {
            const auto p=z+".ranks."+std::to_string(r);
            add(p+".sink",128);lin(p+".qb",1280,16384);
            for(int g=0;g<4;g++) lin(p+".oa."+std::to_string(g),4096,1024);
            lin(p+".ob",4096,5120);
            for(auto proj:{"oe","se"}) {
                const uint32_t rank=mode=="legacy" || mode=="from15" ? 1 : mode=="plain" ? 0 :
                    l==18 ? 2 : std::string(proj)=="oe" ? 1 : 0;
                if(rank) {
                    const auto e=p+"."+proj;
                    add(e+".g",5120*4);add(e+".r",rank*5120*4);add(e+".alpha",4);
                }
            }
            for(int j:{1,2,3}) {
                int in=j==2?1152:5120,out=j==2?5120:1152;
                const auto e=p+".experts.w"+std::to_string(j);
                lin(p+".shared.w"+std::to_string(j),in,out,12);
                add(e+".suh",384*in*2);add(e+".svh",384*out*2);
                for(int i=0;i<384;i++){int k=4+(i%5)*2;add(e+".tr."+std::to_string(i),size_t(in)*out*k/16,k);}
            }
        }
    }
    b.first=b.pack.first_layer();
    assert(b.first==first && b.layers()==layers && b.output_bytes()==2*(2048*356+size_t(layers)*144*512*2));
    expected_return=b.output_bytes();
    b.modules.init("test",b.bindEdits());
    assert(b.modules.functions.count("p14_edit_k")==size_t(mode=="rank-k"));
    b.prepare();
    auto counts=[](const char* s){return std::count(logbook.begin(),logbook.end(),s);};
    if(b.next || counts("return")!=1 || counts("reset")!=2) return 2;
    logbook.clear();
    edit_launches.clear();
    for(int start:{0,4096}) {
        auto begin=logbook.size();
        b.enqueue(0,start);
        auto a=logbook.begin()+begin;
        // No B upload, host fence or output before the entire A launch sequence.
        if(*a!="record3" || a[1]!="record1" || (!single && a[2]!="wait1") || std::count(a,logbook.end(),"p14_quant")!=2 ||
           std::count(a,logbook.end(),"sync1") || std::count(a,logbook.end(),"return") ||
           std::count(a,logbook.end(),"record2")) return 3;
        auto middle=logbook.size();
        b.enqueue(1,start);
        if(logbook[middle]!="record2" || (!single && logbook[middle+1]!="wait2") || b.next!=uint64_t(start)) return 4;
        b.finish(start);
        const std::vector<std::string> end={"record4","return","record5","observe2","observe4","observe5","sync1"};
        if(logbook.size()<end.size() || !std::equal(end.rbegin(),end.rend(),logbook.rbegin())) return 6;
    }
    assert(counts("p14_edit")== (mode=="legacy"?32:mode=="from15"?16*layers:mode=="rank-k"?8:0));
    assert(counts("p14_edit_k")== (mode=="rank-k"?16:0));
    size_t launch=0;
    for(int half=0;half<4;half++) for(int li=0;li<layers;li++) for(bool attn:{true,false}) for(int r=0;r<2;r++) {
        const auto& e=attn?b.oe[li][r]:b.se[li][r];
        if(!e.rank) continue;
        const auto& x=edit_launches.at(launch++);
        assert(x.y==(attn?b.gathered+r*2048*5120*4:b.shared) && x.r==e.r && x.g==e.g && x.alpha==e.alpha && x.rank==e.rank);
    }
    assert(launch==edit_launches.size());
    std::cout<<mode<<" edits="<<launch<<" two batches: modules="<<modules.size()<<" functions="<<names.size()<<" dispatches="<<logbook.size()<<" HC="<<counts("tf_ds_aux_hc_mix_pf_d5120")<<" return="<<counts("return")<<" end="<<b.next<<'\n';
    return !(b.next==8192 && streams==(single?1:2) && counts("wait1")==(single?0:2) && counts("wait2")== (single?0:2) && counts("return")==2 && counts("tf_ds_aux_hc_mix_pf_d5120")==4*(2*layers+1) && counts("p14_quant")==8 && counts("tf_ds_aux_sparse_attn_h32_d512")==8*layers);
}