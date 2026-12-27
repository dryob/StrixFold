#include "../p14_backend.hpp"
#include <iostream>
int main(int argc,char** argv) try {
    if(argc!=2) return 2;
    size_t free,total;
    HIP(cudaMemGetInfo(&free,&total));
    std::cerr<<"free="<<free<<" total="<<total<<std::endl;
    p14::Backend b(argv[1],"");
    HIP(cudaMemGetInfo(&free,&total));
    std::cerr<<"warmup ok, free="<<free<<" total="<<total<<std::endl;
} catch(const std::exception& e) { std::cerr<<e.what()<<std::endl; return 1; }
