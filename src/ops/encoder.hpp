#pragma once

#include "ops/audio.hpp"

namespace orpheus::ops {
// Optional plan for the encoder's dense operations. Return false to
// run the normal path. A handled expansion must include the activation.
struct EncoderGemm {
    enum class Op { qkv, output, expand, contract };
    virtual bool run(Op op, int block, Matrix<const BF> input, Matrix<BF> output,
                     const Stream& stream) = 0;
    virtual ~EncoderGemm() = default;
};

// The plan borrows the immutable model and returns null on an unsupported layout or library.
std::unique_ptr<EncoderGemm> make_tuned_encoder_gemm(const Model& model);

// Internal diagnostics and per-request operation selection.
struct EncoderProbe {
    bool reverse_tiles = false;
    bool welford = false;
    CudaEvent* convolved{};
    MultiRow attention = MultiRow::reference;
    EncoderGemm* gemm{};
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
