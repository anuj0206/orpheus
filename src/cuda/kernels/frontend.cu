#include "ops/audio.hpp"
#include <math_constants.h>

namespace orpheus::ops::audio_detail {
namespace {
constexpr int threads = 256;
constexpr int groups = feature_count / threads;
static_assert(feature_count % threads == 0);

__global__ void frame_kernel(const float* pcm, const float* window, int n, float* out) {
    const int row = blockIdx.x;
    for (int j = threadIdx.x; j < n; j += threads) {
        int index = row * 160 + j - n / 2;
        if (index < 0) index = -index;
        if (index >= window_samples) index = 2 * (window_samples - 1) - index;
        out[row * n + j] = pcm[index] * window[j];
    }
}

__global__ void power_kernel(const float2* input, int count, float* out) {
    const int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i < count) {
        const auto z = input[i];
        // torchaudio first computes the complex magnitude, then squares it.
        const float magnitude = hypotf(z.x, z.y);
        out[i] = magnitude * magnitude;
    }
}

__device__ float block_max(float x) {
    __shared__ float partial[threads];
    const int t = threadIdx.x;
    partial[t] = x;
    __syncthreads();
    for (int i = threads / 2; i; i /= 2) {
        if (t < i) partial[t] = fmaxf(partial[t], partial[t + i]);
        __syncthreads();
    }
    return partial[0];
}

// The two GEMM results are contiguous time-major matrices. Interleave
// their bands into one time-major representation for both convolutions.
__global__ void log_kernel(const BF* mel, float* out, float* maxima) {
    const int i = blockIdx.x * threads + threadIdx.x;
    const int row = i / bands, m = i % bands;
    const int src = m < 384 ? row * 384 + m : frames * 384 + row * 128 + m - 384;
    const float x = float(mel[src]);
    const float y = isfinite(x) ? log10f(fmaxf(x, float(__float2bfloat16_rn(1e-10f)))) : CUDART_NAN_F;
    out[i] = y;
    const float high = block_max(y);
    if (!threadIdx.x) maxima[blockIdx.x] = high;
}

__global__ void floor_kernel(const float* maxima, float* floor) {
    float high = -CUDART_INF_F;
    for (int i = threadIdx.x; i < groups; i += threads) high = fmaxf(high, maxima[i]);
    high = block_max(high);
    if (!threadIdx.x) *floor = high - 8.f;
}

__global__ void normalize_kernel(float* out, const float* floor) {
    const int i = blockIdx.x * threads + threadIdx.x;
    const float x = out[i];
    out[i] = (x < *floor ? *floor : x) * 0.25f + 1.f;
}
} // namespace

void frame(const float* pcm, const float* window, int length, float* data, const Stream& stream) {
    frame_kernel<<<frames, threads, 0, stream.get()>>>(pcm, window, length, data);
    check(cudaGetLastError());
}

void power(const float* spectrum, int count, float* values, const Stream& stream) {
    power_kernel<<<(count + threads - 1) / threads, threads, 0, stream.get()>>>(
        reinterpret_cast<const float2*>(spectrum), count, values);
    check(cudaGetLastError());
}

void normalize(const BF* mel, float* output, float* partial, const Stream& stream) {
    log_kernel<<<groups, threads, 0, stream.get()>>>(mel, output, partial);
    check(cudaGetLastError());
    floor_kernel<<<1, threads, 0, stream.get()>>>(partial, partial + groups);
    check(cudaGetLastError());
    normalize_kernel<<<groups, threads, 0, stream.get()>>>(output, partial + groups);
    check(cudaGetLastError());
}
} // namespace orpheus::ops::audio_detail
