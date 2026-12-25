#include "ops/validate.hpp"
#include <math_constants.h>
#include <cstdint>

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
template<Rounding mode>
__global__ void attention_kernel(const BF* q, int qr, const BF* keys, int kh,
                                 const BF* values, int vh, BF* out, int valid, bool causal,
                                 const int* position) {
    constexpr bool scaled = mode == Rounding::scaled || mode == Rounding::scaled_normalized;
    constexpr bool tiled = mode == Rounding::tiled_prefill;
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
        constexpr float factor = scaled ? 0.3535533905932738f : 1.f;
        float dot = (factor * q0) * (factor * float(key[lane])) + (factor * q1) * (factor * float(key[lane + 32]));
        for (int step = 16; step; step /= 2)
            dot += __shfl_down_sync(0xffffffff, dot, step);
        if (lane == 0) scores[pos] = dot * (scaled ? 1.f : 0.125f);
    }
    __syncthreads();

    float peak = -CUDART_INF_F;
    for (int pos = t; pos < length; pos += threads) peak = fmaxf(peak, scores[pos]);
    peak = reduce<true>(peak, partial);
    // Single-query prefill on the reference GPU groups two 256-key
    // tiles per split, visiting the right tile first. Round only the
    // numerator at the running maximum, then restore the global scale.
    constexpr bool encoder = mode == Rounding::encoder_128;
    __shared__ float maxima[encoder ? 12 : 6];
    if constexpr (encoder) {
        // Diagnostic only. Approximate BF16 rounding at the running maximum
        // of reverse-order 128-key tiles, retaining the FP32 denominator.
        float running = -CUDART_INF_F;
        for (int tile = 11; tile >= 0; --tile) {
            const int pos = tile * 128 + t;
            const float x = t < 128 && pos < length ? scores[pos] : -CUDART_INF_F;
            running = fmaxf(running, reduce<true>(x, partial));
            if (!t) maxima[tile] = running;
        }
        __syncthreads();
    }
    if constexpr (tiled) {
        for (int begin = 0; begin < length; begin += threads) {
            const float x = begin + t < length ? scores[begin + t] : -CUDART_INF_F;
            const float m = reduce<true>(x, partial);
            if (t == 0) maxima[begin / threads] = m;
        }
        __syncthreads();
    }
    float total = 0;
    for (int pos = t; pos < length; pos += threads) {
        const float value = expf(scores[pos] - peak);
        if constexpr (tiled || encoder) {
            const int tile = pos / (encoder ? 128 : threads);
            const float local = encoder ? maxima[tile] : fmaxf(maxima[tile], maxima[tile | 1]);
            scores[pos] = float(__float2bfloat16_rn(expf(scores[pos] - local))) * expf(local - peak);
        } else {
            scores[pos] = value;
        }
        total += value;
    }
    total = reduce<false>(total, partial);
    if constexpr (mode == Rounding::normalized || mode == Rounding::scaled_normalized) {
        for (int pos = t; pos < length; pos += threads) scores[pos] /= total;
        __syncthreads();
        total = 1.f;
    }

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

// A warp owns one position at a time. Each lane reads two of its 64 channels.
__device__ float2 pair_at(const BF* p) {
    return __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(p));
}

__device__ float warp_sum(float x) {
    for (int offset = 16; offset; offset >>= 1)
        x += __shfl_down_sync(0xffffffff, x, offset);
    return x;
}

__device__ int visible(int capacity, const int* position) {
    if (!position) return capacity;
    const int pos = *position;
    return pos >= 0 && pos < capacity ? pos + 1 : 0;
}

// Split independent dot products only. Each output slot has exactly one
// writer. Preserve the reference lane pairing unless running the dot probe.
template<bool paired>
__global__ void score_kernel(const BF* q, const BF* keys, int kh, int capacity,
                             const int* position, float* scores) {
    const int n = visible(capacity, position);
    if (!n) return;
    const int head = blockIdx.y, lane = threadIdx.x % 32;
    const int a = paired ? 2 * lane : lane, b = a + (paired ? 1 : 32);
    q += head * width;
    keys += head * kh;
    scores += head * capacity;
    const float x = float(q[a]), y = float(q[b]);
    const int first = (blockIdx.x * threads + threadIdx.x) / 32;
    const int stride = gridDim.x * (threads / 32);
    #pragma unroll 4
    for (int i = first; i < n; i += stride) {
        const BF* k = keys + i * width;
        const float dot = warp_sum(x * float(k[a]) + y * float(k[b]));
        if (!lane) scores[i] = dot * 0.125f;
    }
}

template<AttentionMath mode>
__global__ void finish_kernel(const float* input, const BF* values, int vh, BF* out,
                              int capacity, const int* position) {
    extern __shared__ float scores[];
    __shared__ float partial[threads];
    const int t = threadIdx.x, head = blockIdx.x, n = visible(capacity, position);
    out += head * width;
    if (!n) {
        if (t < width) out[t] = 0.f;
        return;
    }
    input += head * capacity;
    values += head * vh;
    float peak = -CUDART_INF_F;
    for (int i = t; i < n; i += threads) {
        scores[i] = input[i];
        peak = fmaxf(peak, scores[i]);
    }
    peak = reduce<true>(peak, partial);
    float total = 0.f;
    for (int i = t; i < n; i += threads) {
        const float w = expf(scores[i] - peak);
        scores[i] = w;
        total += w;
    }
    if constexpr (mode == AttentionMath::warp_mass) {
        total = warp_sum(total);
        if (t % 32 == 0) partial[t / 32] = total;
        __syncthreads();
        total = partial[0];
        for (int i = 1; i < threads / 32; ++i) total += partial[i];
        __syncthreads();
    } else {
        total = reduce<false>(total, partial);
    }

    // Four serial FP32 chains per channel, joined in the original order.
    // Unroll to expose independent loads without regrouping the additions.
    constexpr int columns = mode == AttentionMath::eight_stripes ? 32 : width;
    #pragma unroll
    for (int offset = 0; offset < width; offset += columns) {
        float sum = 0.f;
        const int dim = offset + t % columns;
        #pragma unroll 8
        for (int i = t / columns; i < n; i += threads / columns)
            sum += scores[i] * float(values[i * width + dim]);
        partial[t] = sum;
        __syncthreads();
        if (t < columns) {
            for (int i = columns; i < threads; i += columns) sum += partial[t + i];
            out[dim] = __float2bfloat16_rn(sum / total);
        }
        if constexpr (columns != width) __syncthreads();
    }
}

template<AttentionMath mode>
void ordered_attention(Matrix<const BF> q, Cache<const BF> k, Cache<const BF> v, Matrix<BF> out,
                       const Stream& stream, const int* position, float* scores) {
    const int n = int(k.extent(1));
    score_kernel<mode == AttentionMath::paired_dot><<<dim3(8, heads), threads, 0, stream.get()>>>(
        q.data(), k.data(), int(k.stride(0)), n, position, scores);
    check(cudaGetLastError());
    finish_kernel<mode><<<heads, threads, n * sizeof(float), stream.get()>>>(
        scores, v.data(), int(v.stride(0)), out.data(), n, position);
    check(cudaGetLastError());
}

// Scratch planes are [head, split, 64] weighted sums, then peak and mass
// for each chunk. Idle chunks have zero mass and cannot affect the merge.
template<int block, bool split>
__global__ void decode_kernel(const BF* q, const BF* keys, int kh, const BF* values, int vh,
                              BF* out, int capacity, const int* position, float* scratch) {
    constexpr int warps = block / 32;
    extern __shared__ float scores[];
    __shared__ float peaks[warps], weights[warps], sums[warps][width];
    const int t = threadIdx.x, lane = t % 32, warp = t / 32;
    const int head = blockIdx.y, part = blockIdx.x, parts = gridDim.x;
    const int slot = head * parts + part, slots = heads * parts;
    int valid = capacity;
    if (position) {
        const int pos = *position;
        valid = pos >= 0 && pos < capacity ? pos + 1 : 0;
    }
    const int first = valid * part / parts;
    const int n = valid * (part + 1) / parts - first;
    if (!n) {
        if constexpr (split) {
            if (!t) {
                scratch[slots * width + slot] = -CUDART_INF_F;
                scratch[slots * (width + 1) + slot] = 0;
            }
        } else if (t < width) out[head * width + t] = 0.f;
        return;
    }
    const int dim = 2 * lane;
    const float2 query = pair_at(q + head * width + dim);
    keys += head * kh + first * width + dim;
    values += head * vh + first * width + dim;
    float peak = -CUDART_INF_F;
    for (int i = warp; i < n; i += warps) {
        const auto key = pair_at(keys + i * width);
        const float score = warp_sum(query.x * key.x + query.y * key.y) * 0.125f;
        if (!lane) {
            scores[i] = score;
            peak = fmaxf(peak, score);
        }
    }
    if (!lane) peaks[warp] = peak;
    __syncthreads();
    peak = peaks[0];
    #pragma unroll
    for (int w = 1; w < warps; ++w) peak = fmaxf(peak, peaks[w]);

    float mass = 0.f;
    for (int i = t; i < n; i += block) {
        const float weight = expf(scores[i] - peak);
        scores[i] = weight;
        mass += weight;
    }
    mass = warp_sum(mass);
    if (!lane) weights[warp] = mass;
    __syncthreads();
    float x = 0.f, y = 0.f;
    for (int i = warp; i < n; i += warps) {
        const auto value = pair_at(values + i * width);
        x += scores[i] * value.x;
        y += scores[i] * value.y;
    }
    sums[warp][dim] = x;
    sums[warp][dim + 1] = y;
    __syncthreads();
    if (t < width) {
        float sum = sums[0][t];
        mass = weights[0];
        #pragma unroll
        for (int w = 1; w < warps; ++w) {
            sum += sums[w][t];
            mass += weights[w];
        }
        if constexpr (split) {
            scratch[slot * width + t] = sum;
            if (!t) {
                scratch[slots * width + slot] = peak;
                scratch[slots * (width + 1) + slot] = mass;
            }
        } else out[head * width + t] = __float2bfloat16_rn(sum / mass);
    }
}

// One warp per head. Rescale the unnormalized sums to a common peak before
// division. Never read an empty chunk's vector or subtract two infinities.
__global__ void merge_kernel(const float* scratch, BF* out, int parts) {
    const int head = blockIdx.x, lane = threadIdx.x, slots = heads * parts;
    const float* peak = scratch + slots * width + head * parts;
    const float* mass = peak + slots;
    const int dim = 2 * lane;
    float high = -CUDART_INF_F;
    for (int i = 0; i < parts; ++i) high = fmaxf(high, peak[i]);
    float total = 0.f, x = 0.f, y = 0.f;
    for (int i = 0; i < parts; ++i) {
        if (mass[i] == 0.f) continue;
        const float scale = expf(peak[i] - high);
        const float* v = scratch + (head * parts + i) * width + dim;
        total += mass[i] * scale;
        x += v[0] * scale;
        y += v[1] * scale;
    }
    out[head * width + dim] = __float2bfloat16_rn(total == 0.f ? 0.f : x / total);
    out[head * width + dim + 1] = __float2bfloat16_rn(total == 0.f ? 0.f : y / total);
}

template<int block, bool split>
void launch_decode(Matrix<const BF> q, Cache<const BF> k, Cache<const BF> v, Matrix<BF> out,
                   const Stream& stream, const int* pos, int parts, float* scratch) {
    const int n = int(k.extent(1));
    const int chunk = (n + parts - 1) / parts;
    decode_kernel<block, split><<<dim3(parts, heads), block, chunk * sizeof(float), stream.get()>>>(
        q.data(), k.data(), int(k.stride(0)), v.data(), int(v.stride(0)), out.data(), n, pos, scratch);
    check(cudaGetLastError());
    if constexpr (split) {
        merge_kernel<<<heads, 32, 0, stream.get()>>>(scratch, out.data(), parts);
        check(cudaGetLastError());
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
               Matrix<BF> out, const Stream& stream, const int* position,
               AttentionConfig config, std::span<float> scratch, Rounding rounding, MultiRow multi) {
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
    detail::require(config.valid() && scratch.size() >= config.scratch_floats(count),
                    "invalid attention launch or insufficient split storage");
    if (multi != MultiRow::reference && q.extent(0) > 1 && rounding == Rounding::standard) {
        detail::require(multi == MultiRow::simt || multi == MultiRow::tensor ||
                        multi == MultiRow::compensated || multi == MultiRow::ordered, "invalid multi-row mode");
        auto aligned = [](const BF* p) { return std::uintptr_t(p) % 16 == 0; };
        if (!(causal && multi == MultiRow::simt) &&
            (causal || multi != MultiRow::ordered || count <= 1500) &&
            aligned(keys.data()) && aligned(values.data()) && aligned(q.data()) &&
            q.stride(0) % 8 == 0 && keys.stride(0) % 8 == 0 && values.stride(0) % 8 == 0 &&
            detail::try_tiled_attention(multi, causal, q, keys, values, out, stream))
            return;
    }
    if (rounding == Rounding::encoder_128) {
        detail::require(!causal && count == 1500 && q.extent(0) == count && !config.threads,
                        "expected full encoder attention for rounding probe");
        attention_kernel<Rounding::encoder_128><<<dim3(int(count), heads), threads, count * sizeof(float), stream.get()>>>(
            q.data(), int(q.stride(0)), keys.data(), int(keys.stride(0)),
            values.data(), int(values.stride(0)), out.data(), int(count), false, nullptr);
        check(cudaGetLastError());
        return;
    }
    if (rounding != Rounding::standard) {
        detail::require(q.extent(0) == 1 && !config.threads &&
                        (rounding != Rounding::tiled_prefill || (!causal && count == 1500)),
                        "invalid attention rounding probe");
        auto fn = rounding == Rounding::tiled_prefill ? attention_kernel<Rounding::tiled_prefill> :
                  rounding == Rounding::scaled ? attention_kernel<Rounding::scaled> :
                  rounding == Rounding::normalized ? attention_kernel<Rounding::normalized> :
                  attention_kernel<Rounding::scaled_normalized>;
        fn<<<dim3(1, heads), threads, count * sizeof(float), stream.get()>>>(
            q.data(), int(q.stride(0)), keys.data(), int(keys.stride(0)),
            values.data(), int(values.stride(0)), out.data(), int(count), causal, position);
        check(cudaGetLastError());
        return;
    }
    if (config.math != AttentionMath::regular && q.extent(0) == 1) {
        using M = AttentionMath;
        auto launch = config.math == M::paired_dot ? ordered_attention<M::paired_dot> :
                      config.math == M::warp_mass ? ordered_attention<M::warp_mass> :
                      config.math == M::eight_stripes ? ordered_attention<M::eight_stripes> :
                      ordered_attention<M::ordered>;
        return launch(q, keys, values, out, stream, position, scratch.data());
    }
    auto paired = [](const BF* x) { return std::uintptr_t(x) % alignof(__nv_bfloat162) == 0; };
    if (config.threads && q.extent(0) == 1 && paired(q.data()) && paired(keys.data()) &&
        paired(values.data()) && keys.stride(0) % 2 == 0 && values.stride(0) % 2 == 0) {
        const bool split = config.splits > 1;
        auto launch = config.threads == 128
            ? (split ? launch_decode<128, true> : launch_decode<128, false>)
            : (split ? launch_decode<256, true> : launch_decode<256, false>);
        return launch(q, keys, values, out, stream, position, config.splits, scratch.data());
    }
    attention_kernel<Rounding::standard><<<dim3(unsigned(q.extent(0)), heads), threads, count * sizeof(float), stream.get()>>>(
        q.data(), int(q.stride(0)), keys.data(), int(keys.stride(0)),
        values.data(), int(values.stride(0)), out.data(), int(count), causal, position);
    check(cudaGetLastError());
}
} // namespace orpheus::ops
