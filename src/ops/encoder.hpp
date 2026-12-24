#pragma once

#include "ops/audio.hpp"

namespace orpheus::ops {
// Internal numerical diagnostics. Production always uses the empty configuration.
struct EncoderProbe {
    bool reverse_tiles = false;
    bool welford = false;
    CudaEvent* convolved{};
    MultiRow attention = MultiRow::reference;
};

// Views borrow the model. The caller owns one stream, cuBLAS and scratch.
class Encoder {
public:
    explicit Encoder(const Model& model);
    ~Encoder();
    static constexpr std::size_t scratch_bytes =
        audio_rows * audio_width * (14 * sizeof(BF) + sizeof(float)) + 256;
    void run(Matrix<const float> features, Matrix<float> embeddings, const Linear& linear,
             ScratchArena& scratch, const Stream& stream, const AudioTrace& trace = {},
             EncoderProbe probe = {}) const;
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

namespace audio_detail {
void patches(Matrix<const float> input, Matrix<BF> out, const Stream& stream);
void patches(Matrix<const BF> input, Matrix<BF> out, const Stream& stream);
void bias(Vector offset, Matrix<BF> out, const Stream& stream);
void rounded_add(Matrix<const float> base, Matrix<const BF> update, Matrix<float> out, const Stream& stream);
} // namespace audio_detail
} // namespace orpheus::ops
