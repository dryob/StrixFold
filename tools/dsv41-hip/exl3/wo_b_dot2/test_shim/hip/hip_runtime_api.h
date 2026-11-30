#pragma once

// CPU-only HIP stand-in for the runner's transport-gate regression. Calls complete
// synchronously here; this does not model GPU execution or stream timing.
#include "abi.h"

#include <cstdint>
#include <cstdlib>
#include <cstring>


using hipStream_t = void*;
using hipModule_t = void*;
using hipFunction_t = void*;
enum hipError_t { hipSuccess, hipErrorNotSupported, hipErrorPeerAccessUnsupported,
                  hipErrorPeerAccessAlreadyEnabled, hipErrorOutOfMemory };
enum hipMemcpyKind { hipMemcpyHostToDevice, hipMemcpyDeviceToHost };
constexpr unsigned hipStreamNonBlocking = 1, hipHostMallocPortable = 2;
struct hipDeviceProp_t { char gcnArchName[32]; char name[32]; int warpSize; };

inline const char* hipGetErrorName(hipError_t status) {
    switch (status) {
        case hipSuccess: return "hipSuccess";
        case hipErrorNotSupported: return "hipErrorNotSupported";
        case hipErrorPeerAccessUnsupported: return "hipErrorPeerAccessUnsupported";
        case hipErrorPeerAccessAlreadyEnabled: return "hipErrorPeerAccessAlreadyEnabled";
        case hipErrorOutOfMemory: return "hipErrorOutOfMemory";
    }
    return "unknown HIP status";
}
inline hipError_t hipSetDevice(int) { return hipSuccess; }
inline hipError_t hipGetDeviceProperties(hipDeviceProp_t* prop, int id) {
    std::strcpy(prop->gcnArchName, id == 0 ? "gfx1151" : "gfx1201");
    std::strcpy(prop->name, "synthetic");
    prop->warpSize = 32;
    return hipSuccess;
}
inline hipError_t hipRuntimeGetVersion(int* version) { *version = 0; return hipSuccess; }
inline hipError_t hipStreamCreateWithFlags(hipStream_t* stream, unsigned) { *stream = nullptr; return hipSuccess; }
inline hipError_t hipStreamSynchronize(hipStream_t) { return hipSuccess; }
inline hipError_t hipStreamDestroy(hipStream_t) { return hipSuccess; }
inline hipError_t hipModuleLoad(hipModule_t* module, const char*) { *module = nullptr; return hipSuccess; }
inline hipError_t hipModuleGetFunction(hipFunction_t* fn, hipModule_t, const char*) { *fn = nullptr; return hipSuccess; }
inline hipError_t hipModuleUnload(hipModule_t) { return hipSuccess; }

template <typename T>
inline hipError_t hipMalloc(T** ptr, std::size_t bytes) {
    *ptr = static_cast<T*>(std::malloc(bytes));
    return *ptr ? hipSuccess : hipErrorOutOfMemory;
}
inline hipError_t hipFree(void* ptr) { std::free(ptr); return hipSuccess; }
inline hipError_t hipHostMalloc(void** ptr, std::size_t bytes, unsigned) { return hipMalloc(ptr, bytes); }
inline hipError_t hipHostFree(void* ptr) { return hipFree(ptr); }
inline hipError_t hipMemsetAsync(void* dst, int value, std::size_t bytes, hipStream_t) {
    std::memset(dst, value, bytes);
    return hipSuccess;
}
inline hipError_t hipMemcpy(void* dst, const void* src, std::size_t bytes, hipMemcpyKind) {
    std::memcpy(dst, src, bytes);
    return hipSuccess;
}
inline hipError_t hipMemcpyAsync(void* dst, const void* src, std::size_t bytes, hipMemcpyKind kind, hipStream_t) {
    return hipMemcpy(dst, src, bytes, kind);
}
inline hipError_t hipDeviceCanAccessPeer(int* capable, int, int) { *capable = 1; return hipSuccess; }
inline hipError_t hipDeviceEnablePeerAccess(int, unsigned) { return hipSuccess; }
inline hipError_t hipDeviceDisablePeerAccess(int) { return hipSuccess; }

inline hipError_t hipMemcpyPeerAsync(void* dst, int to, const void* src, int from, std::size_t bytes, hipStream_t) {
    static int returns = 0;
    const int index = from == 1 && to == 0 ? ++returns : 0;
    if (index == 3) return hipErrorNotSupported;
    std::memcpy(dst, src, bytes);
    if (index == 1 && std::getenv("WOB_TEST_CORRUPT_FIRST_RETURN")) static_cast<float*>(dst)[0] += 1.0f;
    return hipSuccess;
}
inline hipError_t hipModuleLaunchKernel(hipFunction_t, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned,
                                       unsigned, hipStream_t, void** params, void**) {
    const auto& arg = *static_cast<const tf_ds_exl3_gargs*>(params[0]);
    const auto& layer = arg.l[0];
    const auto* x = reinterpret_cast<const std::uint16_t*>(layer.xh);
    auto* y = reinterpret_cast<float*>(layer.y);
    for (int row = 0; row < arg.M; ++row) {
        for (int col = 0; col < layer.N; ++col) y[row * layer.ldy + col] = float(x[row * layer.ldx]) + float(col);
    }
    return hipSuccess;
}
