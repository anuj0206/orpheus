// Multi-row attention for the fixed 64-channel Aria heads. Each block owns
// its query rows for the entire K/V sweep. Only the final result goes to VRAM.
#include "ops/validate.hpp"
#include <math_constants.h>

namespace orpheus::ops::detail {
namespace {
constexpr int rows = 64, tile = 64, width = 64, channels = 12 * width;
using U = unsigned;

struct Input {
    const BF *q, *k, *v;
    BF* out;
    int nq, nk, qr, kh, vh;

    // Causal queries are the last nq positions of a valid nk-position cache.
    // Clamp padded rows so every participating warp has a finite first score.
    template<bool causal>
    __device__ int visible(int row) const {
        if constexpr (causal) return min(nk, nk - nq + row + 1);
        return nk;
    }
};

// One thread per output row, using ordinary FP32 operations throughout.
// All lanes in a warp read the same K or V coordinate (shared broadcast).
__global__ void simt_attention(Input x) {
    __shared__ float k[tile][width], v[tile][width];
    __shared__ float scores[tile][rows];
    const int t = threadIdx.x, row = blockIdx.x * rows + t, h = blockIdx.y;
    float query[width], value[width]{};
    #pragma unroll
    for (int i = 0; i < width; ++i)
        query[i] = row < x.nq ? float(x.q[row*x.qr + h*width + i]) : 0.f;
    float peak = -CUDART_INF_F, total = 0;
    for (int base = 0; base < x.nk; base += tile) {
        // Invalid query threads still participate in loading and both barriers.
        #pragma unroll 4
        for (int j = 0; j < tile; ++j) {
            k[j][t] = base+j < x.nk ? float(x.k[h*x.kh + (base+j)*width + t]) : 0.f;
            v[j][t] = base+j < x.nk ? float(x.v[h*x.vh + (base+j)*width + t]) : 0.f;
        }
        __syncthreads();
        float next = peak;
        #pragma unroll 4
        for (int j = 0; j < tile; ++j) {
            float dot = 0;
            #pragma unroll
            for (int d = 0; d < width; ++d) dot += query[d] * k[j][d];
            const float score = base+j < x.nk ? dot * 0.125f : -CUDART_INF_F;
            scores[j][t] = score;
            next = fmaxf(next, score);
        }
        const float scale = expf(peak - next);
        peak = next;
        total *= scale;
        #pragma unroll
        for (int d = 0; d < width; ++d) value[d] *= scale;
        #pragma unroll 4
        for (int j = 0; j < tile; ++j) {
            const float p = expf(scores[j][t] - peak);
            total += p;
            #pragma unroll
            for (int d = 0; d < width; ++d) value[d] += p * v[j][d];
        }
        __syncthreads();
    }
    if (row < x.nq) {
        #pragma unroll
        for (int d = 0; d < width; ++d)
            x.out[row*channels + h*width + d] = __float2bfloat16_rn(value[d] / total);
    }
}

// Parity path. Keep four full score rows on chip, so the softmax can use
// the global peak from the start. Match the original 256-way reduction
// tree, finishing its last five levels with one warp per query.
template<bool maximum>
__device__ void ordered_reduce(float (&s)[4][256], float (&a)[4]) {
    const int t = threadIdx.x;
    #pragma unroll
    for (int i = 0; i < 4; ++i) s[i][t] = a[i];
    __syncthreads();
    if (t < 128) {
        const int r = t/32, l = t%32;
        float part[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) part[i] = s[r][l + 32*i];
        #pragma unroll
        for (int step = 4; step; step >>= 1) {
            #pragma unroll
            for (int i = 0; i < step; ++i)
                part[i] = maximum ? fmaxf(part[i],part[i+step]) : part[i] + part[i+step];
        }
        float v = part[0];
        #pragma unroll
        for (int step = 16; step; step >>= 1) {
            const float other = __shfl_down_sync(0xffffffff, v, step);
            v = maximum ? fmaxf(v,other) : v + other;
        }
        if (!l) s[r][0] = v;
    }
    __syncthreads();
    #pragma unroll
    for (int i = 0; i < 4; ++i) a[i] = s[i][0];
    __syncthreads();
}

union Staging {
    float key[width][tile+1];
    float partial[4][256];
};

template<bool causal>
__global__ void ordered_rows(Input x) {
    extern __shared__ float scores[];
    __shared__ Staging sm;
    const int t = threadIdx.x, h = blockIdx.y, start = 4*blockIdx.x;
    const int r = t/width, col = t%width;
    const int end = x.visible<causal>(start+3);
    const int limit = x.visible<causal>(start+r);
    float query[width];
    #pragma unroll
    for (int i = 0; i < width; ++i)
        query[i] = start+r < x.nq ? float(x.q[(start+r)*x.qr + h*width+i]) : 0.f;
    for (int base = 0; base < end; base += tile) {
        // Transpose a tile once. Adjacent threads now own adjacent scores.
        #pragma unroll
        for (int i = 0; i < tile; i += 4) {
            const int pos = base+i+r;
            sm.key[col][i+r] = pos < end ? float(x.k[h*x.kh + pos*width + col]) : 0.f;
        }
        __syncthreads();
        float a[32];
        #pragma unroll
        for (int i = 0; i < 32; ++i)
            a[i] = query[i]*sm.key[i][col] + query[i+32]*sm.key[i+32][col];
        #pragma unroll
        for (int step = 16; step; step >>= 1) {
            #pragma unroll
            for (int i = 0; i < step; ++i) a[i] += a[i+step];
        }
        if (base+col < end)
            scores[r*x.nk+base+col] = base+col < limit ? a[0]*0.125f : -CUDART_INF_F;
        __syncthreads();
    }
    float peak[4], total[4]{};
    #pragma unroll
    for (int i = 0; i < 4; ++i) peak[i] = -CUDART_INF_F;
    for (int j = t; j < end; j += 256) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) peak[i] = fmaxf(peak[i],scores[i*x.nk+j]);
    }
    ordered_reduce<true>(sm.partial,peak);
    for (int j = t; j < end; j += 256) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float p = expf(scores[i*x.nk+j]-peak[i]);
            scores[i*x.nk+j] = p;
            total[i] += p;
        }
    }
    ordered_reduce<false>(sm.partial,total);
    float sums[4]{};
    #pragma unroll 4
    for (int j = r; j < end; j += 4) {
        const float v = float(x.v[h*x.vh + j*width + col]);
        #pragma unroll
        for (int i = 0; i < 4; ++i) sums[i] += scores[i*x.nk+j]*v;
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) sm.partial[i][t] = sums[i];
    __syncthreads();
    if (start+r < x.nq) {
        float sum = sm.partial[r][col];
        #pragma unroll
        for (int j = 1; j < 4; ++j) sum += sm.partial[r][j*width+col];
        x.out[(start+r)*channels+h*width+col] = __float2bfloat16_rn(sum/total[r]);
    }
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
// Warp MMA m16n8k16. Each lane owns two adjacent columns in two rows
// separated by eight. Keep the four FP32 accumulators in this layout.
struct Fragment { float z[2][2]; };

__device__ __forceinline__ void mma(Fragment& c, const U (&a)[4], const uint2& b) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c.z[0][0]), "+f"(c.z[0][1]), "+f"(c.z[1][0]), "+f"(c.z[1][1])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b.x), "r"(b.y));
}

template<bool transpose>
__device__ __forceinline__ uint2 fragment_b(const BF* p) {
    const U address = U(__cvta_generic_to_shared(p));
    uint2 b;
    if constexpr (transpose)
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];"
                     : "=r"(b.x), "=r"(b.y) : "r"(address) : "memory");
    else
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
                     : "=r"(b.x), "=r"(b.y) : "r"(address) : "memory");
    return b;
}

__device__ __forceinline__ U pair(float a, float b) {
    return U(__bfloat16_as_ushort(__float2bfloat16_rn(a))) |
           (U(__bfloat16_as_ushort(__float2bfloat16_rn(b))) << 16);
}
#endif

template<bool compensate, bool causal>
__global__ void tensor_attention(Input x) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int pitch = width + 8; // rotate the eight 16-byte groups across banks
    __shared__ __align__(16) unsigned short storage[2 * tile * pitch];
    BF* k = reinterpret_cast<BF*>(storage);
    BF* v = k + tile*pitch;
    const int t = threadIdx.x, lane = t % 32, h = blockIdx.y;
    const int row = blockIdx.x * rows + (t / 32)*16 + lane/4, col = (lane%4)*2;
    U query[4][4]{};
    #pragma unroll
    for (int d = 0; d < 4; ++d) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int r = row + (i%2)*8;
            if (r < x.nq)
                query[d][i] = *reinterpret_cast<const U*>(x.q + r*x.qr + h*width + 16*d + (i/2)*8 + col);
        }
    }
    Fragment out[8]{};
    float peak[2] = {-CUDART_INF_F, -CUDART_INF_F}, mass[2]{};
    // Skip tiles wholly in the future. In boundary tiles mask each fragment
    // before the online maximum, including when the suffix is not tile-aligned.
    const int end = x.visible<causal>((blockIdx.x+1)*rows-1);
    for (int base = 0; base < end; base += tile) {
        #pragma unroll
        for (int u = 0; u < tile*8; u += 128) {
            const int j = (t+u)/8, d = t%8*8;
            const int index = (base+j)*width+d;
            *reinterpret_cast<uint4*>(k+j*pitch+d) = base+j < end ?
                *reinterpret_cast<const uint4*>(x.k+h*x.kh+index) : uint4{};
            *reinterpret_cast<uint4*>(v+j*pitch+d) = base+j < end ?
                *reinterpret_cast<const uint4*>(x.v+h*x.vh+index) : uint4{};
        }
        __syncthreads();
        Fragment s[8]{};
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            #pragma unroll
            for (int d = 0; d < 4; ++d)
                mma(s[j], query[d], fragment_b<false>(k+(8*j+lane%8)*pitch + d*16 + (lane/8%2)*8));
        }
        // The four lanes for one row share a maximum. They can keep separate
        // pieces of the denominator until the end of the entire sweep.
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            float next = peak[r];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                #pragma unroll
                for (int i = 0; i < 2; ++i) {
                    float& a = s[j].z[r][i];
                    a = base + j*8 + col+i < x.visible<causal>(row+8*r) ? a*0.125f : -CUDART_INF_F;
                    next = fmaxf(next, a);
                }
            }
            next = fmaxf(next, __shfl_xor_sync(0xffffffff, next, 2));
            next = fmaxf(next, __shfl_xor_sync(0xffffffff, next, 1));
            const float scale = expf(peak[r]-next);
            peak[r] = next;
            mass[r] *= scale;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                #pragma unroll
                for (int i = 0; i < 2; ++i) {
                    out[j].z[r][i] *= scale;
                    float& a = s[j].z[r][i];
                    a = expf(a-next);
                    mass[r] += a;
                }
            }
        }
        // The score fragments already have A's register layout. In the
        // compensated variant, also multiply the BF16 residual of each weight.
        // Avoid repeatedly accumulating small corrections into an already
        // large MMA accumulator. Merge a tile into the running FP32 sum once.
        Fragment subtotal[8]{};
        #pragma unroll
        for (int d = 0; d < 4; ++d) {
            U high[4], low[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float* p = s[2*d+i/2].z[i%2];
                high[i] = pair(p[0],p[1]);
                if constexpr (compensate)
                    low[i] = pair(p[0]-float(__float2bfloat16_rn(p[0])),
                                  p[1]-float(__float2bfloat16_rn(p[1])));
            }
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const auto b = fragment_b<true>(v+(16*d+lane%16)*pitch + j*8);
                if constexpr (compensate) {
                    mma(subtotal[j], high, b);
                    mma(subtotal[j], low, b);
                } else mma(out[j], high, b);
            }
        }
        if constexpr (compensate) {
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                #pragma unroll
                for (int r = 0; r < 2; ++r) {
                    #pragma unroll
                    for (int i = 0; i < 2; ++i) out[j].z[r][i] += subtotal[j].z[r][i];
                }
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (int r = 0; r < 2; ++r) {
        mass[r] += __shfl_xor_sync(0xffffffff, mass[r], 2);
        mass[r] += __shfl_xor_sync(0xffffffff, mass[r], 1);
        if (row + 8*r < x.nq) {
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                #pragma unroll
                for (int i = 0; i < 2; ++i)
                    x.out[(row+8*r)*channels+h*width+8*j+col+i] =
                        __float2bfloat16_rn(out[j].z[r][i]/mass[r]);
            }
        }
    }
#else
    asm volatile("trap;");
#endif
}
} // namespace

bool try_tiled_attention(MultiRow mode, bool causal, Matrix<const BF> q, Cache<const BF> keys,
                     Cache<const BF> values, Matrix<BF> out, const Stream& stream) {
    const Input x{q.data(),keys.data(),values.data(),out.data(),int(q.extent(0)),int(keys.extent(1)),
                  int(q.stride(0)),int(keys.stride(0)),int(values.stride(0))};
    const dim3 grid((x.nq + rows-1)/rows, 12);
    if (mode == MultiRow::ordered) {
        auto kernel = causal ? ordered_rows<true> : ordered_rows<false>;
        const int bytes = 4*x.nk*sizeof(float);
        // Long prompts can require more than 48 KiB per block. Keep the
        // reference path on devices without enough opt-in shared memory.
        if (bytes + sizeof(Staging) > 48*1024) {
            int device{}, available{};
            check(cudaGetDevice(&device));
            check(cudaDeviceGetAttribute(&available, cudaDevAttrMaxSharedMemoryPerBlockOptin, device));
            const int limit = available - int(sizeof(Staging));
            if (bytes > limit) return false;
            check(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, limit));
        }
        kernel<<<dim3((x.nq+3)/4,12),256,bytes,stream.get()>>>(x);
    } else if (mode == MultiRow::simt) {
        simt_attention<<<grid,rows,0,stream.get()>>>(x);
    } else {
        cudaFuncAttributes attr{};
        auto kernel = mode == MultiRow::tensor
            ? (causal ? tensor_attention<false,true> : tensor_attention<false,false>)
            : (causal ? tensor_attention<true,true> : tensor_attention<true,false>);
        check(cudaFuncGetAttributes(&attr, kernel));
        require(attr.binaryVersion >= 80 && attr.ptxVersion >= 80, "BF16 MMA needs an SM80+ build and GPU");
        kernel<<<grid,128,0,stream.get()>>>(x);
    }
    check(cudaGetLastError());
    return true;
}
} // namespace orpheus::ops::detail
