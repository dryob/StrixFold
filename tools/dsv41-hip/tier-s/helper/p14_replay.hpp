#pragma once
// One private offline batch. Only the native owner may select a device.
#include <fstream>
#include "p14_backend.hpp"
#include "p14_server.hpp"
namespace p14 {
inline void load_half(const string& path, uint8_t* dst, int start) {
    std::ifstream f(path,std::ios::binary);
    constexpr size_t head=nrow*(40960+16), count=nrow*512;
    std::vector<int64_t> wide(count);
    auto read=[&](void* out,size_t size){check(bool(f.read(static_cast<char*>(out),size)),"short capture");};
    read(dst,head);
    read(wide.data(),count*8);
    for(size_t i=0;i<count;i++) {
        check(wide[i]>=-1 && wide[i]<int64_t((start+i/512+1)/2),"invalid capture index");
        int32_t value=int32_t(wide[i]);
        memcpy(dst+head+4*i,&value,4);
    }
    read(dst+head+4*count,nrow*144);
    check(f.peek()==std::char_traits<char>::eof() && !f.bad(),"capture extent");
}
struct Sink {
    Backend& backend;
    string dir;
    std::vector<uint8_t> scratch;
    void save(const string& tag,const void* data,size_t bytes) {
        const auto path=dir+"/"+tag;
        int fd=::open(path.c_str(),O_WRONLY|O_CREAT|O_EXCL|O_CLOEXEC,0600);
        check(fd>=0,"create snapshot "+tag);
        auto* p=static_cast<const uint8_t*>(data);
        while(bytes) {
            auto n=::write(fd,p,bytes);
            if(n<0 && errno==EINTR) continue;
            if(n<=0) {::close(fd);throw std::runtime_error("write snapshot "+tag);}
            p+=n;bytes-=size_t(n);
        }
        // Diagnostic files can exceed the helper cgroup. Reclaim each completed
        // SSD-backed tensor before writing the next; never drop global caches.
        const int rc=::fdatasync(fd);
        const int err=::posix_fadvise(fd,0,0,POSIX_FADV_DONTNEED);
        if(err) std::fprintf(stderr,"optrace advise errno=%d\n",err);
        const int closed=::close(fd);
        check(rc==0 && closed==0,"flush snapshot "+tag);
    }
    static void device(void* ctx,const string& tag,Address addr,size_t bytes) {
        auto& sink=*static_cast<Sink*>(ctx);
        sink.scratch.resize(bytes);
        HIP(hipStreamSynchronize(sink.backend.mem.compute));
        HIP(hipMemcpy(sink.scratch.data(),ptr(addr),bytes,hipMemcpyDeviceToHost));
        sink.save(tag,sink.scratch.data(),bytes);
    }
};
inline void replay(Backend& backend,const string& in,const string& out) {
    Sink sink{backend,out,{}};
    for(int i=0;i<2;i++) load_half(in+"/"+to_string(i*nrow)+".in",backend.input(i),i*nrow);
    backend.trace_ctx=&sink;
    backend.trace=Sink::device;
    backend.reset();
    for(int i=0;i<2;i++) backend.enqueue(i,0);
    backend.finish(0);
    backend.drain();
    backend.trace=nullptr;
    backend.trace_ctx=nullptr;
    for(int i=0;i<2;i++) sink.save(to_string(i*nrow)+".out",backend.output()+i*out_half,out_half);
}
} // namespace p14
