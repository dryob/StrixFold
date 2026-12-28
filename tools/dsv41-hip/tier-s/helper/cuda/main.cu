#include "../p14_backend.hpp"
#include "../p14_server.hpp"
#include <filesystem>
#include <fstream>
#include <iostream>

namespace fs=std::filesystem;
namespace p14 {
constexpr size_t hc_bytes=nrow*(40960+16), index_count=nrow*512;
void readHalf(const fs::path& base,int start,uint8_t* dst) {
    auto read=[](std::ifstream& f,void* p,size_t len) {
        check(bool(f.read(static_cast<char*>(p),len)),"short capture");
    };
    if(std::ifstream wire(base.string()+".wire",std::ios::binary);wire) {
        read(wire,dst,in_half);
    } else {
        // TF_DS_TAIL_CAPTURE stores int64 L14 selections. The server uses int32.
        std::ifstream capture(base.string()+".in",std::ios::binary);
        read(capture,dst,hc_bytes);
        std::vector<int64_t> indices(index_count);
        read(capture,indices.data(),index_count*8);
        std::copy(indices.begin(),indices.end(),reinterpret_cast<int32_t*>(dst+hc_bytes));
        read(capture,dst+hc_bytes+index_count*4,nrow*144);
    }
    check(detail::valid_indices(dst,start),"invalid L14 selection");
}
void writeFile(const fs::path& path,const void* p,size_t n) {
    std::ofstream f(path,std::ios::binary);
    f.exceptions(std::ios::failbit|std::ios::badbit);
    f.write(static_cast<const char*>(p),n);
    f.close();
}

// Replay one half at a time. Input, result and timing events share the
// compute FIFO. Expert prefetch, if enabled, overlaps work within a half.
// File I/O and host-side conversion are outside.
void replay(Backend& b,const fs::path& in,const fs::path& out) {
    fs::create_directories(out);
    auto& m=b.mem;
    auto stream=m.compute;
    cudaEvent_t ends[max_layers]{};
    for(int l=0;l<b.layers();l++) HIP(cudaEventCreate(&ends[l]));
    b.layer_events=ends;
    bool prefix=b.stop!=last_layer;
    std::cout<<"start,h2d_ms";
    for(int l=b.first;l<b.stop;l++) std::cout<<",l"<<l<<"_ms";
    std::cout<<(prefix?",post_ms":",l20_ms")<<",compute_ms,d2h_ms,total_ms\n";
    for(int start=0;;start+=nrow) {
        auto stem=to_string(start);
        if(start && !fs::exists(in/(stem+".in")) && !fs::exists(in/(stem+".wire"))) break;
        check(start+nrow<=b.pack.limit,"input exceeds capacity");
        readHalf(in/stem,start,b.input(0));
        HIP(cudaEventRecord(m.begin,stream));
        HIP(cudaMemcpyAsync(ptr(b.input_dev[0]),b.input(0),in_half,cudaMemcpyHostToDevice,stream));
        HIP(cudaEventRecord(m.ready[0],stream));
        b.half(0,start);
        HIP(cudaEventRecord(m.computed,stream));
        if(prefix) {
            HIP(cudaMemcpyAsync(b.input(0),ptr(b.input_dev[0]),hc_bytes,cudaMemcpyDeviceToHost,stream));
            HIP(cudaMemcpyAsync(b.output(),ptr(b.rings),b.layers()*ring_size,cudaMemcpyDeviceToHost,stream));
        } else {
            HIP(cudaMemcpyAsync(b.output(),ptr(b.result),b.reply_half(),cudaMemcpyDeviceToHost,stream));
        }
        HIP(cudaEventRecord(m.returned,stream));
        HIP(cudaEventSynchronize(m.returned));
        auto elapsed=[](cudaEvent_t a,cudaEvent_t z) {
            float ms=0; HIP(cudaEventElapsedTime(&ms,a,z)); return ms;
        };
        std::cout<<start<<','<<elapsed(m.begin,m.ready[0]);
        auto prev=m.ready[0];
        for(int l=0;l<b.layers();l++) {
            std::cout<<','<<elapsed(prev,ends[l]); prev=ends[l];
        }
        std::cout<<','<<elapsed(prev,m.computed)<<','<<elapsed(m.ready[0],m.computed)
                 <<','<<elapsed(m.computed,m.returned)<<','<<elapsed(m.begin,m.returned)<<std::endl;
        if(prefix) {
            writeFile(out/(stem+".wire"),b.input(0),in_half);
            writeFile(out/(stem+".rings"),b.output(),b.layers()*ring_size);
        } else {
            writeFile(out/(stem+".out"),b.output(),b.reply_half());
        }
    }
    b.layer_events=nullptr;
    for(int i=0;i<b.layers();i++) HIP(cudaEventDestroy(ends[i]));
}
} // namespace p14

int main(int argc,char** argv) try {
    if(argc<3) {
        std::cerr<<"p14-cuda warmup PACK | replay PACK INPUT_DIR OUTPUT_DIR [STOP_LAYER] | serve PACK ENDPOINT\n";
        return 2;
    }
    std::string mode=argv[1];
    cudaDeviceProp prop{};
    HIP(cudaGetDeviceProperties(&prop,0));
    size_t free,total;
    HIP(cudaMemGetInfo(&free,&total));
    std::cerr<<prop.name<<" free="<<free<<" total="<<total<<std::endl;
    p14::Backend b(argv[2],mode=="replay" && argc>5?std::stoi(argv[5]):p14::last_layer);
    HIP(cudaMemGetInfo(&free,&total));
    std::cerr<<"warmup ok first="<<b.first<<" stop="<<b.stop<<" allocated="<<b.mem.allocated
             <<" free="<<free<<" total="<<total<<std::endl;
    if(mode=="replay" && argc>=5) p14::replay(b,argv[3],argv[4]);
    else if(mode=="serve" && argc==4) {
        p14::Server server(b,argv[3],b.pack.limit,b.pack.edit_id);
        std::cout<<"READY"<<std::endl;
        server.join();
        return server.failed()?1:0;
    } else if(mode!="warmup") return 2;
} catch(const std::exception& e) { std::cerr<<e.what()<<std::endl; return 1; }
