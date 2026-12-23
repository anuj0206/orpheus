#include "ops/validate.hpp"
#include <math_constants.h>

namespace orpheus::ops {
namespace {
constexpr int threads = 256;
constexpr int heads = 12;
constexpr int width = 64;

// Q, K and V may be separate projections or columns of one [rows,2304] matrix.
template<class T>
void validate_rows(Matrix<T> x) {
    detail::require(x.extent(0) > 0 && x.extent(0) <= 4096 && x.extent(1) == heads * width &&
                    x.stride(1) == 1 && x.stride(0) >= heads * width && x.stride(0) <= 2304,
                    "expected 768 projection columns with a supported row stride");
}

template<class T>
void validate_cache(Cache<T> x) {
    detail::require(x.extent(1) && x.extent(1) <= 4096 && x.stride(2) == 1 &&
                    x.stride(1) == width && x.stride(0) >= x.extent(1) * width &&
                    x.stride(0) <= 4096 * width, "invalid KV cache strides or length");
}

__global__ void store_kernel(const BF* k, int kr, const BF* v, int vr,
                             BF* keys, int kh, BF* values, int vh, const int* position, int capacity) {
    const int row = blockIdx.x;
    const int dst = position ? *position : row;
    if (dst < 0 || dst >= capacity) return;
    for (int c = threadIdx.x; c < heads * width; c += threads) {
        const int head = c / width, offset = dst * width + c % width;
        keys[head * kh + offset] = k[row * kr + c];
        values[head * vh + offset] = v[row * vr + c];
    }
}

template<bool maximum>
__device__ float reduce(float val, float* scratch) {
    scratch[threadIdx.x] = val;
    __syncthreads();
    for (int step = threads / 2; step; step /= 2) {
        if (threadIdx.x < step) {
            const float other = scratch[threadIdx.x + step];
            val = maximum ? fmaxf(val, other) : val + other;
            scratch[threadIdx.x] = val;
        }
        __syncthreads();
    }
    const float result = scratch[0];
    __syncthreads();
    return result;
}

// One block per (query, head). Only one score row lives in shared memory.
// The causal query rows are the suffix of the valid prefix, including self.
__global__ void attention_kernel(const BF* q, int qr, const BF* keys, int kh,
                                 const BF* values, int vh, BF* out, int valid, bool causal,
                                 const int* position) {
    extern __shared__ float scores[];
    __shared__ float partial[threads];
    const int row = blockIdx.x, head = blockIdx.y, t = threadIdx.x;
    if (position) {
        const int pos = *position;
        if (pos < 0 || pos >= valid) {
            if (t < width) out[head * width + t] = 0.f;
            return;
        }
        valid = pos + 1;
    }
    const int length = causal ? valid - int(gridDim.x) + row + 1 : valid;
    q += row * qr + head * width;
    keys += head * kh;
    values += head * vh;
    const int lane = t % 32;
    const float q0 = float(q[lane]), q1 = float(q[lane + 32]);
    for (int pos = t / 32; pos < length; pos += threads / 32) {
        const BF* key = keys + pos * width;
        float dot = q0 * float(key[lane]) + q1 * float(key[lane + 32]);
        for (int step = 16; step; step /= 2)
            dot += __shfl_down_sync(0xffffffff, dot, step);
        if (lane == 0) scores[pos] = dot * 0.125f; // 1 / sqrt(64)
    }
    __syncthreads();

    float peak = -CUDART_INF_F;
    for (int pos = t; pos < length; pos += threads) peak = fmaxf(peak, scores[pos]);
    peak = reduce<true>(peak, partial);
    float total = 0;
    for (int pos = t; pos < length; pos += threads) {
        const float value = expf(scores[pos] - peak);
        scores[pos] = value;
        total += value;
    }
    total = reduce<false>(total, partial);

    const int dim = t % width;
    float sum = 0;
    for (int pos = t / width; pos < length; pos += threads / width)
        sum += scores[pos] * float(values[pos * width + dim]);
    partial[t] = sum;
    __syncthreads();
    if (t < width) {
        for (int i = width; i < threads; i += width) sum += partial[t + i];
        out[(row * heads + head) * width + t] = __float2bfloat16_rn(sum / total);
    }
}
} // namespace

void write_kv(Matrix<const BF> k, Matrix<const BF> v, Cache<BF> keys, Cache<BF> values,
              const Stream& stream, const int* position) {
    validate_rows(k);
    validate_rows(v);
    validate_cache(keys);
    validate_cache(values);
    detail::require(k.extent(0) == v.extent(0) && k.extent(0) == (position ? 1 : keys.extent(1)) &&
                    keys.extent(1) == values.extent(1) && keys.data() != values.data(),
                    "KV writes require matching, distinct cache slices");
    store_kernel<<<int(k.extent(0)), threads, 0, stream.get()>>>(
        k.data(), int(k.stride(0)), v.data(), int(v.stride(0)),
        keys.data(), int(keys.stride(0)), values.data(), int(values.stride(0)),
        position, int(keys.extent(1)));
    check(cudaGetLastError());
}

void attention(Attention kind, Matrix<const BF> q, Cache<const BF> keys, Cache<const BF> values,
               Matrix<BF> out, const Stream& stream, const int* position) {
    validate_rows(q);
    validate_cache(keys);
    validate_cache(values);
    detail::dense(out);
    const auto count = keys.extent(1);
    const bool causal = kind == Attention::causal;
    detail::require((!position || (causal && q.extent(0) == 1)) &&
                    count == values.extent(1) && (!causal || q.extent(0) <= count) &&
                    out.extent(0) == q.extent(0) && out.extent(1) == heads * width,
                    "invalid attention lengths or output shape");
    attention_kernel<<<dim3(unsigned(q.extent(0)), heads), threads, count * sizeof(float), stream.get()>>>(
        q.data(), int(q.stride(0)), keys.data(), int(keys.stride(0)),
        values.data(), int(values.stride(0)), out.data(), int(count), causal, position);
    check(cudaGetLastError());
}
} // namespace orpheus::ops
