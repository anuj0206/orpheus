#include "runtime/device.hpp"
#include <cublas_v2.h>
#include <cufft.h>
#include <iostream>
#include <stdexcept>

__global__ void impulse(float* x) {
    x[threadIdx.x] = threadIdx.x == 0 ? 2.0f : 0.0f;
}

int main() try {
    using orpheus::check;
    const auto gpu = orpheus::current_device();
    std::cout << gpu.name << " SM " << gpu.major << "." << gpu.minor << std::endl;
    constexpr int n = 8;
    float* input{};
    cufftComplex* spectrum{};
    check(cudaMalloc(&input, n * sizeof(float)));
    check(cudaMalloc(&spectrum, (n / 2 + 1) * sizeof(cufftComplex)));
    impulse<<<1, n>>>(input);
    check(cudaGetLastError());

    cublasHandle_t blas{};
    float norm2{};
    if (cublasCreate(&blas) != CUBLAS_STATUS_SUCCESS ||
        cublasSdot(blas, n, input, 1, input, 1, &norm2) != CUBLAS_STATUS_SUCCESS ||
        cublasDestroy(blas) != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error("cuBLAS dot product failed");

    cufftHandle fft{};
    if (cufftPlan1d(&fft, n, CUFFT_R2C, 1) != CUFFT_SUCCESS ||
        cufftExecR2C(fft, input, spectrum) != CUFFT_SUCCESS ||
        cufftDestroy(fft) != CUFFT_SUCCESS)
        throw std::runtime_error("cuFFT impulse transform failed");

    cufftComplex bins[n / 2 + 1]{};
    check(cudaMemcpy(bins, spectrum, sizeof(bins), cudaMemcpyDeviceToHost));
    check(cudaFree(spectrum));
    check(cudaFree(input));
    if (norm2 != 4.0f) throw std::runtime_error("wrong dot product");
    for (const auto bin : bins)
        if (bin.x != 2.0f || bin.y != 0.0f) throw std::runtime_error("wrong FFT bin");
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
