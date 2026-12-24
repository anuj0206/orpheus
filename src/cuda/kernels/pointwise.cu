#include "ops/validate.hpp"

namespace orpheus::ops {
namespace {
constexpr int threads = 256;

__global__ void embedding_kernel(const int* ids, int first, const float* table,
                                 const float* positions, float* out, const int* position) {
    const int row = blockIdx.x;
    if (position) {
        first = *position;
        if (first < 0 || first >= 4096) {
            for (int c = threadIdx.x; c < 768; c += threads) out[c] = 0.f;
            return;
        }
    }
    const int id = ids[position ? first : row];
    for (int c = threadIdx.x; c < 768; c += threads) {
        // Preserve an invalid device token as a detectable error without an
        // out-of-bounds read or a host round trip.
        out[row * 768 + c] = id >= 0 && id < 3419
            ? table[id * 768 + c] + positions[(row + first) * 768 + c] : nanf("");
    }
}

__global__ void residual_kernel(const float* x, const BF* update, float* out, int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) out[i] = x[i] + __bfloat162float(update[i]);
}

__global__ void gelu_kernel(const BF* x, BF* out, int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) {
        const float a = __bfloat162float(x[i]);
        out[i] = __float2bfloat16_rn(0.5f * a * (1.f + erff(a * 0.7071067811865475f)));
    }
}

__global__ void cast_kernel(const float* x, BF* out, int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) out[i] = __float2bfloat16_rn(x[i]);
}

__device__ float sum_block(float x, float* partial) {
    const int lane = threadIdx.x % 32;
    for (int delta = 16; delta; delta /= 2)
        x += __shfl_down_sync(0xffffffff, x, delta);
    if (!lane) partial[threadIdx.x / 32] = x;
    __syncthreads();
    float total = 0;
    #pragma unroll
    for (int i = 0; i < threads / 32; ++i) total += partial[i];
    __syncthreads();
    return total;
}

// Experimental FP32 LayerNorm. Reduce four adjacent values per thread,
// then combine moments across threads within a warp and across warps.
struct Moments {
    float mean, m2, count;
    __device__ void add(float x) {
        const float d = x - mean;
        count += 1;
        mean += d * (1.f / count);
        m2 += d * (x - mean);
    }
    __device__ void merge(Moments b) {
        const float n = count + b.count;
        if (b.count == 0.f) return;
        const float d = b.mean - mean;
        const float p = b.count / n;
        m2 += b.m2 + d * d * count * p;
        mean += d * p;
        count = n;
    }
};
__global__ void welford_kernel(const float* x, const float* weight, const float* bias, float* out) {
    __shared__ Moments groups[8];
    const int t = threadIdx.x, start = blockIdx.x * 768;
    Moments m{};
    if (t < 192) {
        for (int j = 0; j < 4; ++j) m.add(x[start + t * 4 + j]);
    }
    for (int d = 16; d; d /= 2) {
        const Moments b{__shfl_down_sync(0xffffffff, m.mean, d),
                        __shfl_down_sync(0xffffffff, m.m2, d),
                        __shfl_down_sync(0xffffffff, m.count, d)};
        m.merge(b);
    }
    if (t % 32 == 0) groups[t / 32] = m;
    __syncthreads();
    for (int d = 4; d; d /= 2) {
        if (t < d) groups[t].merge(groups[t + d]);
        __syncthreads();
    }
    const float inv = rsqrtf(groups[0].m2 / 768.f + 1e-5f);
    for (int i = t; i < 768; i += threads)
        out[start + i] = (x[start + i] - groups[0].mean) * inv * weight[i] + bias[i];
}

__global__ void norm_kernel(const float* x, const float* weight, const float* bias, float* out) {
    __shared__ float partial[threads / 32];
    const int start = blockIdx.x * 768 + threadIdx.x;
    float a[3], sum = 0;
    #pragma unroll
    for (int i = 0; i < 3; ++i) {
        a[i] = x[start + i * threads];
        sum += a[i];
    }
    const float mean = sum_block(sum, partial) / 768.f;
    float squares = 0;
    #pragma unroll
    for (int i = 0; i < 3; ++i) {
        a[i] -= mean;
        squares += a[i] * a[i];
    }
    const float inv_std = rsqrtf(sum_block(squares, partial) / 768.f + 1e-5f);
    #pragma unroll
    for (int i = 0; i < 3; ++i) {
        const int c = threadIdx.x + i * threads;
        out[start + i * threads] = a[i] * inv_std * weight[c] + bias[c];
    }
}

int blocks(std::size_t n) { return static_cast<int>((n + threads - 1) / threads); }
} // namespace

void embed(TensorView<const int, std::dynamic_extent> ids, std::size_t first,
           TensorView<const float, 3419, 768> table, TensorView<const float, 4096, 768> positions,
           Matrix<float> out, const Stream& stream, const int* position) {
    detail::dense(out);
    detail::require(ids.contiguous() && table.contiguous() && positions.contiguous() &&
        ids.size() && ids.size() <= 4096 && first <= 4096 - ids.size() && out.extent(1) == 768 &&
        (position ? ids.size() == 4096 && out.extent(0) == 1 : ids.size() == out.extent(0)),
        "invalid embedding layout or position range");
    embedding_kernel<<<int(out.extent(0)), threads, 0, stream.get()>>>(
        ids.data(), int(first), table.data(), positions.data(), out.data(), position);
    check(cudaGetLastError());
}

void residual(Matrix<const float> x, Matrix<const BF> update, Matrix<float> out, const Stream& stream) {
    detail::matching(x, update);
    detail::matching(x, out);
    residual_kernel<<<blocks(x.size()), threads, 0, stream.get()>>>(
        x.data(), update.data(), out.data(), int(x.size()));
    check(cudaGetLastError());
}

void layer_norm(Matrix<const float> x, Vector weight, Vector bias, Matrix<float> out,
                const Stream& stream, bool welford) {
    detail::matching(x, out);
    detail::require(x.extent(1) == 768 && weight.contiguous() && bias.contiguous(),
                    "LayerNorm requires width 768 and contiguous affine parameters");
    auto launch = welford ? welford_kernel : norm_kernel;
    launch<<<int(x.extent(0)), threads, 0, stream.get()>>>(
        x.data(), weight.data(), bias.data(), out.data());
    check(cudaGetLastError());
}

void gelu(Matrix<const BF> x, Matrix<BF> out, const Stream& stream) {
    detail::matching(x, out);
    gelu_kernel<<<blocks(x.size()), threads, 0, stream.get()>>>(x.data(), out.data(), int(x.size()));
    check(cudaGetLastError());
}

void to_bf16(Matrix<const float> x, Matrix<BF> out, const Stream& stream) {
    detail::matching(x, out);
    cast_kernel<<<blocks(x.size()), threads, 0, stream.get()>>>(x.data(), out.data(), int(x.size()));
    check(cudaGetLastError());
}
} // namespace orpheus::ops
