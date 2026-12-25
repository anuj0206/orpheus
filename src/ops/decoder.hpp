#pragma once

#include "model/model.hpp"
#include <cublas_v2.h>

namespace orpheus::ops {
using BF = __nv_bfloat16;
template<class T> using Matrix = TensorView<T, std::dynamic_extent, std::dynamic_extent>;
template<class T> using Cache = TensorView<T, 12, std::dynamic_extent, 64>;
using Vector = TensorView<const float, 768>;

// Device views, batch one. All calls enqueue work on the supplied stream.
// Matrices are row-major. Unless specified, destinations must be disjoint.
void embed(TensorView<const int, std::dynamic_extent> ids, std::size_t first_position,
           TensorView<const float, 3419, 768> table, TensorView<const float, 4096, 768> positions,
           Matrix<float> out, const Stream& stream, const int* device_position = nullptr);
void residual(Matrix<const float> x, Matrix<const BF> update, Matrix<float> out,
              const Stream& stream); // out may equal x
void layer_norm(Matrix<const float> x, Vector weight, Vector bias, Matrix<float> out,
                const Stream& stream, bool welford = false);
void gelu(Matrix<const BF> x, Matrix<BF> out, const Stream& stream); // in-place allowed
void to_bf16(Matrix<const float> x, Matrix<BF> out, const Stream& stream);
void unpack(Int8Projection projection, Matrix<BF> out, const Stream& stream);

// Single-token projections use FP32 normalized inputs or BF16 GELU outputs.
void gemv(Int8Projection projection, Matrix<const float> x, Matrix<BF> out, const Stream& stream);
void gemv(Int8Projection projection, Matrix<const BF> x, Matrix<BF> out, const Stream& stream);

// The stream and workspace must outlive this handle and its last operation.
class Linear {
public:
    static constexpr std::size_t workspace_bytes = 4 * 1024 * 1024;
    Linear(const Stream& stream, std::span<std::byte> workspace);
    ~Linear();
    Linear(const Linear&) = delete;
    Linear& operator=(const Linear&) = delete;
    // [tokens, in] times [out, in] transposed, including the 3419-row vocabulary head.
    void project(Matrix<const BF> weights, Matrix<const BF> x, Matrix<BF> out) const;

private:
    cublasHandle_t handle_{};
};

// Cache views carry the physical head stride even on a subrange. Slice the
// destination to the new positions for writes and the valid prefix for reads.
// For a single queued decode step, pass full token/cache views and a device
// position instead. Negative means stopped and suppresses persistent writes.
void write_kv(Matrix<const BF> k, Matrix<const BF> v, Cache<BF> keys, Cache<BF> values,
              const Stream& stream, const int* device_position = nullptr);
enum class Attention { causal, cross };

// Ordered writes scores in parallel and preserves the reference reduction order.
// The last three modes each change one operation in Ordered for diagnosis.
enum class AttentionMath { regular, ordered, paired_dot, warp_mass, eight_stripes };

// Zero threads selects the original general-purpose implementation.
struct AttentionConfig {
    int threads = 0;
    int splits = 1;
    AttentionMath math = AttentionMath::regular;
    static constexpr AttentionConfig ordered(AttentionMath mode = AttentionMath::ordered) {
        return {256, 8, mode};
    }
    constexpr bool valid() const {
        if (math != AttentionMath::regular)
            return threads == 256 && splits == 8 && math >= AttentionMath::ordered &&
                   math <= AttentionMath::eight_stripes;
        if (!threads) return splits == 1;
        return (threads == 128 || threads == 256) &&
               (splits == 1 || splits == 2 || splits == 4 || splits == 8 || splits == 16);
    }
    constexpr std::size_t scratch_floats(std::size_t positions = 4096) const {
        if (math != AttentionMath::regular) return 12 * positions;
        return splits > 1 ? 12 * 66 * std::size_t(splits) : 0;
    }
};
// Numerical probes only. encoder_128 is restricted to full unmasked encoder inputs.
enum class Rounding { standard, tiled_prefill, scaled, normalized, scaled_normalized, encoder_128 };
// Opt-in for multi-row attention. SIMT is unmasked only. Single-token plans stay independent.
enum class MultiRow { reference, simt, tensor, compensated, ordered };

void attention(Attention kind, Matrix<const BF> q, Cache<const BF> keys, Cache<const BF> values,
               Matrix<BF> out, const Stream& stream, const int* device_position = nullptr,
               AttentionConfig config = {}, std::span<float> scratch = {},
               Rounding rounding = Rounding::standard, MultiRow multi = MultiRow::reference);

namespace detail {
bool try_tiled_attention(MultiRow mode, bool causal, Matrix<const BF> q, Cache<const BF> keys,
                     Cache<const BF> values, Matrix<BF> out, const Stream& stream);
}
} // namespace orpheus::ops
