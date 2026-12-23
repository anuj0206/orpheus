// Batch-one microbenchmark. Matrices are row-major, K is a multiple of 128.
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>

template<int bits>
__global__ void project(const void* weights, const float* x, float* y,
                        const float* scale, int k) {
    int row = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    int lane = threadIdx.x % 32;
    float sum = 0;
    for (int tile = 0; tile < k; tile += 128) {
        float subtotal = 0;
        int base = row*k + tile;
        if constexpr (bits == 4) {
            #pragma unroll
            for (int j = lane; j < 64; j += 32) {
                unsigned byte = static_cast<const unsigned char*>(weights)[base/2+j];
                subtotal += (int(byte & 15)-7)*x[tile+2*j];
                subtotal += (int(byte >> 4)-7)*x[tile+2*j+1];
            }
        } else {
            #pragma unroll
            for (int j = lane; j < 128; j += 32) {
                float w;
                if constexpr (bits == 32) w = static_cast<const float*>(weights)[base+j];
                if constexpr (bits == 16) w = __bfloat162float(static_cast<const __nv_bfloat16*>(weights)[base+j]);
                if constexpr (bits == 8) w = static_cast<const signed char*>(weights)[base+j];
                subtotal += w*x[tile+j];
            }
        }
        if constexpr (bits < 16) subtotal *= scale[base/128];
        sum += subtotal;
    }
    for (int i=16; i; i/=2) sum += __shfl_down_sync(0xffffffff, sum, i);
    if (!lane) y[row] = sum;
}

static cublasHandle_t handle;
extern "C" int init(cudaStream_t stream) {
    auto status = cublasCreate(&handle);
    return status ? status : cublasSetStream(handle, stream);
}
extern "C" int finish() { return cublasDestroy(handle); }
extern "C" int version() {
    int v = 0;
    return cublasGetVersion(handle, &v) ? -1 : v;
}
extern "C" int run(int mode, int m, int k, const void* w, const float* x,
                   float* y, const float* scale, cudaStream_t stream) {
    const float one=1, zero=0;
    if (mode == 0)
        return cublasSgemv(handle, CUBLAS_OP_T, k, m, &one, static_cast<const float*>(w),
                           k, x, 1, &zero, y, 1);
    if (mode == 1)
        return cublasGemmEx(handle,CUBLAS_OP_T,CUBLAS_OP_N,m,1,k,&one,
                            w,CUDA_R_16BF,k,x,CUDA_R_16BF,k,&zero,y,CUDA_R_32F,m,
                            CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT);
    if (m%4 || k%128) return -1;
    switch (mode) {
        case 32: project<32><<<m/4,128,0,stream>>>(w,x,y,scale,k); break;
        case 16: project<16><<<m/4,128,0,stream>>>(w,x,y,scale,k); break;
        case 8: project<8><<<m/4,128,0,stream>>>(w,x,y,scale,k); break;
        case 4: project<4><<<m/4,128,0,stream>>>(w,x,y,scale,k); break;
        default: return -2;
    }
    return cudaGetLastError();
}
