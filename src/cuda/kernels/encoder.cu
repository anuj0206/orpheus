#include "ops/encoder.hpp"
#include "ops/validate.hpp"

namespace orpheus::ops::audio_detail {
namespace {
constexpr int threads = 256;

template<class T>
__global__ void pack_kernel(const T* input, int width, int stride, BF* out) {
    const int row = blockIdx.x;
    for (int j = threadIdx.x; j < 3 * width; j += threads) {
        const int t = row * stride + j % 3 - 1;
        const float x = t >= 0 && t < frames ? float(input[t * width + j / 3]) : 0.f;
        out[row * 3 * width + j] = __float2bfloat16_rn(x);
    }
}

template<class T>
void pack(Matrix<const T> input, Matrix<BF> out, int width, int stride, const Stream& stream) {
    detail::dense(input);
    detail::dense(out);
    detail::require(input.extent(0) == frames && input.extent(1) == width &&
                    out.extent(0) == frames / stride && out.extent(1) == width * 3,
                    "invalid convolution shape");
    pack_kernel<<<frames / stride, threads, 0, stream.get()>>>(input.data(), width, stride, out.data());
    check(cudaGetLastError());
}

__global__ void bias_kernel(const float* offset, BF* out) {
    const int i = blockIdx.x * threads + threadIdx.x;
    const float b = float(__float2bfloat16_rn(offset[i % audio_width]));
    out[i] = __float2bfloat16_rn(float(out[i]) + b);
}

__global__ void add_kernel(const float* base, const BF* update, float* out) {
    const int i = blockIdx.x * threads + threadIdx.x;
    out[i] = float(__float2bfloat16_rn(base[i] + float(update[i])));
}
static_assert(audio_width % threads == 0);
} // namespace

void patches(Matrix<const float> input, Matrix<BF> out, const Stream& stream) {
    pack(input, out, bands, 1, stream);
}
void patches(Matrix<const BF> input, Matrix<BF> out, const Stream& stream) {
    pack(input, out, audio_width, 2, stream);
}
void bias(Vector offset, Matrix<BF> out, const Stream& stream) {
    detail::dense(out);
    detail::require(out.extent(1) == audio_width && offset.contiguous(), "wrong convolution bias shape");
    bias_kernel<<<int(out.size()) / threads, threads, 0, stream.get()>>>(offset.data(), out.data());
    check(cudaGetLastError());
}

void rounded_add(Matrix<const float> base, Matrix<const BF> update, Matrix<float> out, const Stream& stream) {
    detail::matching(base, out);
    detail::matching(base, update);
    detail::require(out.extent(1) == audio_width, "wrong encoder width");
    add_kernel<<<int(out.size()) / threads, threads, 0, stream.get()>>>(base.data(), update.data(), out.data());
    check(cudaGetLastError());
}
} // namespace orpheus::ops::audio_detail
