#include "ops/validate.hpp"

namespace orpheus::ops {
namespace {
static_assert(group_size == 128);

void validate(Int8Projection p) {
    detail::dense(p.weights);
    detail::dense(p.scales);
    detail::require(p.weights.extent(0) == p.scales.extent(0) &&
                    p.weights.extent(1) == p.scales.extent(1) * group_size,
                    "invalid INT8 scale layout");
}

__global__ void unpack_kernel(const std::int8_t* q, const float* scales, BF* out, int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) out[i] = __float2bfloat16_rn(q[i] * scales[i / group_size]);
}

// Experiment 6 reduction order. A warp owns one output and reads 128 weights
// per scale. Keep activations and the accumulated sum in FP32 until the store.
template<class T>
__global__ void gemv_kernel(const std::int8_t* q, const float* scales, const T* x,
                            BF* out, int rows, int width) {
    const int row = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (row >= rows) return;
    const int lane = threadIdx.x % 32;
    float sum = 0;
    for (int tile = 0; tile < width; tile += group_size) {
        const int base = row * width + tile;
        float subtotal = 0;
        #pragma unroll
        for (int i = lane; i < group_size; i += 32)
            subtotal += float(q[base + i]) * float(x[tile + i]);
        sum += subtotal * scales[base / group_size];
    }
    for (int delta = 16; delta; delta /= 2)
        sum += __shfl_down_sync(0xffffffff, sum, delta);
    if (lane == 0) out[row] = __float2bfloat16_rn(sum);
}

template<class T>
void launch(Int8Projection p, Matrix<const T> x, Matrix<BF> out, const Stream& stream) {
    validate(p);
    detail::dense(x);
    detail::dense(out);
    const int rows = int(p.weights.extent(0)), width = int(p.weights.extent(1));
    detail::require(x.extent(0) == 1 && out.extent(0) == 1 &&
                    x.extent(1) == width && out.extent(1) == rows,
                    "INT8 GEMV requires one matching token");
    gemv_kernel<<<(rows + 3) / 4, 128, 0, stream.get()>>>(
        p.weights.data(), p.scales.data(), x.data(), out.data(), rows, width);
    check(cudaGetLastError());
}
} // namespace

void gemv(Int8Projection p, Matrix<const float> x, Matrix<BF> out, const Stream& stream) {
    launch(p, x, out, stream);
}

void gemv(Int8Projection p, Matrix<const BF> x, Matrix<BF> out, const Stream& stream) {
    launch(p, x, out, stream);
}

void unpack(Int8Projection p, Matrix<BF> out, const Stream& stream) {
    validate(p);
    detail::matching(p.weights, out);
    const int count = int(out.size());
    unpack_kernel<<<(count + 255) / 256, 256, 0, stream.get()>>>(
        p.weights.data(), p.scales.data(), out.data(), count);
    check(cudaGetLastError());
}
} // namespace orpheus::ops
