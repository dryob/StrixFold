#pragma once
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cublas_v2.h>

// Keep the existing pack loader, allocation lifetimes and two-stream FIFO.
namespace p14 {
inline void cudaCheck(cudaError_t rc,const char* what) {
    if(rc!=cudaSuccess) throw std::runtime_error(std::string(what)+": "+cudaGetErrorString(rc));
}
#define HIP(call) ::p14::cudaCheck((call),#call)
using hipStream_t=cudaStream_t;
using hipEvent_t=cudaEvent_t;
#define P14_RUNTIME(name) inline constexpr auto hip##name=cuda##name
P14_RUNTIME(StreamCreateWithFlags);
P14_RUNTIME(StreamNonBlocking);
P14_RUNTIME(StreamDestroy);
P14_RUNTIME(StreamSynchronize);
P14_RUNTIME(StreamWaitEvent);
P14_RUNTIME(EventDefault);
P14_RUNTIME(EventCreateWithFlags);
P14_RUNTIME(EventDestroy);
P14_RUNTIME(EventRecord);
P14_RUNTIME(EventSynchronize);
P14_RUNTIME(EventElapsedTime);
P14_RUNTIME(Memcpy);
P14_RUNTIME(MemcpyAsync);
P14_RUNTIME(MemcpyHostToDevice);
P14_RUNTIME(MemcpyDeviceToDevice);
P14_RUNTIME(MemcpyDeviceToHost);
P14_RUNTIME(MemsetAsync);
P14_RUNTIME(Free);
P14_RUNTIME(Success);
#undef P14_RUNTIME
inline auto hipMalloc(void** p,size_t n) { return cudaMalloc(p,n); }
inline auto hipHostMalloc(void** p,size_t n,unsigned f) { return cudaHostAlloc(p,n,f); }
inline constexpr auto hipHostMallocDefault=cudaHostAllocDefault;
inline constexpr auto hipHostFree=cudaFreeHost;
}

#define __shfl_xor(x,m,w) __shfl_xor_sync(0xffffffffu,x,m,w)
#define HIP_DYNAMIC_SHARED(type,name) extern __shared__ type name[]
#include "../p14_math.hip"
#undef HIP_DYNAMIC_SHARED
#undef __shfl_xor
