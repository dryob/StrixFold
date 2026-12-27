#pragma once
#include "exl3.cuh"
#include "aux.cuh"

namespace p14 {
struct Modules {
    cublasHandle_t handle{};
    cudaStream_t stream{};
    Address cache{};
    std::map<string,const void*> functions;
    static void blas(cublasStatus_t rc) {
        if(rc!=CUBLAS_STATUS_SUCCESS) throw std::runtime_error(cublasGetStatusString(rc));
    }
    ~Modules() { if(handle) cublasDestroy(handle); }
    void init(Resources& mem,uint64_t limit) {
        stream=mem.compute;
        cache=mem.alloc(limit/2*512*2);
        blas(cublasCreate(&handle));
        blas(cublasSetStream(handle,stream));
        #define P14_BIND(k) functions["p14_" #k]=reinterpret_cast<const void*>(p14_##k)
        P14_BIND(rms); P14_BIND(rope); P14_BIND(window); P14_BIND(ring);
        P14_BIND(edit); P14_BIND(edit_k); P14_BIND(route); P14_BIND(swiglu);
        P14_BIND(add); P14_BIND(quant); P14_BIND(widen); P14_BIND(slice); P14_BIND(join);
        #undef P14_BIND
    }

    // z is idle outside routed experts. It holds the largest decoded dense
    // matrix (5120 x 4096 FP16) and its FP32 product (up to 2048 x 16384).
    void dense(int k,int n,int k2,Address tr,Address su,Address sv,Address in,Address out,
               Address rot,Address scratch,bool fp32) {
        using namespace gpu;
        H* w=at<H>(scratch);
        float* prod=at<float>(scratch+2*k*n);
        rotate<<<nrow*k/1024,256,0,stream>>>(at<B>(in),at<H>(su),at<H>(rot),k);
        auto unpackTiles=[&]<int bits>() {
            unpack<bits><<<k*n/(256*8),256,0,stream>>>(at<U>(tr),at<U>(scratch),k);
        };
        switch(k2) {
            case 8: unpackTiles.operator()<4>(); break;
            case 10: unpackTiles.operator()<5>(); break;
            case 12: unpackTiles.operator()<6>(); break;
            case 16: unpackTiles.operator()<8>(); break;
        }
        const float one=1,zero=0;
        blas(cublasGemmEx(handle,CUBLAS_OP_T,CUBLAS_OP_N,n,nrow,k,&one,w,CUDA_R_16F,k,
             ptr(rot),CUDA_R_16F,k,&zero,prod,CUDA_R_32F,n,CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT));
        finishDense<<<nrow*n/1024,256,0,stream>>>(prod,at<H>(sv),ptr(out),n,fp32);
        HIP(cudaGetLastError());
    }
    void hc(tf_ds_aux_hc_mix_args a,tf_ds_aux_hc_finish_args b,Address scratch) {
        using namespace gpu;
        if(a.flags&1) postHC<<<nrow*hidden/256,256,0,stream>>>(at<B>(a.x),at<B>(a.xo),
            at<float>(a.g),at<float>(a.post),at<float>(a.comb));
        transposeFn<<<4*hidden/256,256,0,stream>>>(at<float>(a.fn),at<float>(scratch));
        mixHC<<<nrow*40/8,256,0,stream>>>(at<B>(a.xo),at<float>(scratch),at<float>(a.part));
        finishHC<<<nrow,256,0,stream>>>(at<B>(a.xo),at<float>(a.part),at<float>(b.base),
            at<float>(b.scale),at<float>(b.pre_in),at<B>(b.nw),at<B>(b.out),
            at<float>(b.pre_out),at<float>(b.post),at<float>(b.comb));
        HIP(cudaGetLastError());
    }
    void gate(tf_ds_aux_gate_args a,Address scratch) {
        using namespace gpu;
        float* xf=at<float>(scratch);
        float* wf=xf+nrow*hidden;
        gateInputs<<<nrow*hidden/256,256,0,stream>>>(at<B>(a.x),xf,at<H>(a.w),wf);
        const float one=1,zero=0;
        blas(cublasSgemm(handle,CUBLAS_OP_T,CUBLAS_OP_N,experts,nrow,hidden,&one,wf,hidden,
                         xf,hidden,&zero,at<float>(a.out),experts));
    }
    template<bool Down> void projections(const gpu::Args& a,const std::set<int>& variants) {
        constexpr int n=Down?hidden:width;
        dim3 grid(jobs*(n/64),Down?1:2);
        for(int k:variants) {
            #define P14_PROJECT(b) case 2*b: gpu::project<b,Down><<<grid,128,0,stream>>>(a); break
            switch(k) {
                P14_PROJECT(2); P14_PROJECT(3); P14_PROJECT(4); P14_PROJECT(5); P14_PROJECT(6);
            }
            #undef P14_PROJECT
        }
        gpu::finishPicks<Down><<<gpu::assignments*n/1024,256,0,stream>>>(a);
    }
    void routed(const gpu::Args& a,const ExpertSet& set) {
        gpu::bucket<<<1,512,0,stream>>>(a);
        gpu::rotatePicks<<<gpu::assignments*hidden/1024,256,0,stream>>>(a);
        projections<false>(a,set.gu); projections<true>(a,set.down);
        gpu::combine<<<nrow*hidden/256,256,0,stream>>>(a);
        HIP(cudaGetLastError());
    }
};
} // namespace p14
