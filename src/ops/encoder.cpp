#include "ops/encoder.hpp"
#include "ops/validate.hpp"

namespace orpheus::ops {
namespace {
using Weight = Matrix<const BF>;
constexpr std::size_t plane = audio_rows * audio_width;

struct Norm { Vector weight, bias; };
struct Block {
    Norm attention, mlp;
    Weight query, key, value, out, up, down;
    std::string label;
};

Norm norm(const Model& model, const std::string& name) {
    return {model.tensor<float, audio_width>(name + ".weight"),
            model.tensor<float, audio_width>(name + ".bias")};
}

template<std::size_t Channels>
Weight kernel(const Model& model, const char* name) {
    auto w = model.tensor<BF, audio_width, Channels, 3>(name);
    return Weight({w.data(), w.size()}, {audio_width, Channels * 3});
}
} // namespace

struct Encoder::Impl {
    Weight conv1, conv2;
    Vector bias1, bias2;
    Matrix<const float> position;
    Norm final_norm;
    std::vector<Block> blocks;

    explicit Impl(const Model& model)
        : conv1(kernel<bands>(model, "encoder.conv1.weight")),
          conv2(kernel<audio_width>(model, "encoder.conv2.weight")),
          bias1(model.tensor<float, audio_width>("encoder.conv1.bias")),
          bias2(model.tensor<float, audio_width>("encoder.conv2.bias")),
          position(model.tensor<float, audio_rows, audio_width>("encoder.positional_embedding")),
          final_norm(norm(model, "encoder.ln_post")) {
        for (int i = 0; i < 6; ++i) {
            const auto base = "encoder.blocks." + std::to_string(i) + ".";
            auto w = [&](const char* suffix) {
                return model.tensor<BF, std::dynamic_extent, std::dynamic_extent>(base + suffix + ".weight");
            };
            blocks.push_back({norm(model, base + "attn_ln"), norm(model, base + "mlp_ln"),
                              w("attn.query"), w("attn.key"), w("attn.value"), w("attn.out"),
                              w("mlp.0"), w("mlp.2"), "block" + std::to_string(i)});
        }
    }
};

Encoder::Encoder(const Model& model) : impl_(std::make_unique<Impl>(model)) {}
Encoder::~Encoder() = default;

void Encoder::run(Matrix<const float> features, Matrix<float> x, const Linear& linear,
                  ScratchArena& scratch, const Stream& stream, const AudioTrace& trace,
                  EncoderProbe probe) const {
    using namespace audio_detail;
    detail::dense(features);
    detail::dense(x);
    detail::require(features.extent(0) == frames && features.extent(1) == bands &&
                    x.extent(0) == audio_rows && x.extent(1) == audio_width, "wrong encoder shape");
    auto temp = scratch.reserve<float>(plane, 256);
    auto large = scratch.reserve<BF>(4 * plane, 256);
    auto matrix = [&] { return Matrix<BF>(scratch.reserve<BF>(plane, 256), {audio_rows, audio_width}); };
    Matrix<BF> first(scratch.reserve<BF>(2 * plane, 256), {frames, audio_width});
    auto second = matrix();
    auto conv = [&](auto input, Weight weight, Vector offset, Matrix<BF> y, const char* label) {
        Matrix<BF> packed(large, {y.extent(0), weight.extent(1)});
        patches(input, packed, stream);
        // Aria rounds the convolution before adding its BF16 bias.
        linear.project(weight, packed, y);
        bias(offset, y, stream);
        snapshot(trace, stream, label, y);
        gelu(y, y, stream);
    };
    const auto& w = *impl_;
    conv(features, w.conv1, w.bias1, first, "conv1");
    conv(first, w.conv2, w.bias2, second, "conv2");
    if (probe.convolved) probe.convolved->record(stream);
    rounded_add(w.position, second, x, stream);
    snapshot(trace, stream, "position", x);

    Matrix<float> normalized(temp, {audio_rows, audio_width});
    Matrix<BF> hidden(large, {audio_rows, 4 * audio_width});
    auto input = matrix(), q = matrix(), k = matrix(), v = matrix(), context = matrix();
    Cache<BF> keys(scratch.reserve<BF>(plane, 256), {12, audio_rows, 64});
    Cache<BF> values(scratch.reserve<BF>(plane, 256), {12, audio_rows, 64});
    auto normalize = [&](Norm n) {
        layer_norm(x, n.weight, n.bias, normalized, stream, probe.welford);
        to_bf16(normalized, input, stream);
    };
    // The MLP scratch is free during attention. A combined projection
    // can expose its three column slices directly to the strided kernels.
    Matrix<BF> packed_qkv(large, {audio_rows, 3 * audio_width});
    using Op = EncoderGemm::Op;
    for (int i = 0; i < int(w.blocks.size()); ++i) {
        const auto& block = w.blocks[i];
        auto planned = [&](Op op, Weight in, Matrix<BF> out) {
            return probe.gemm && probe.gemm->run(op, i, in, out, stream);
        };
        normalize(block.attention);
        auto query = q;
        if (planned(Op::qkv, input, packed_qkv)) {
            query = packed_qkv.slice<1>(0, audio_width);
            write_kv(packed_qkv.slice<1>(audio_width, audio_width),
                     packed_qkv.slice<1>(2*audio_width, audio_width), keys, values, stream);
        } else {
            linear.project(block.query, input, q);
            linear.project(block.key, input, k);
            linear.project(block.value, input, v);
            write_kv(k, v, keys, values, stream);
        }
        // The cross mode is the general unmasked multi-query kernel.
        attention(Attention::cross, query, keys, values, context, stream, nullptr, {}, {},
                  probe.reverse_tiles ? Rounding::encoder_128 : Rounding::standard, probe.attention);
        if (&block == &w.blocks.front()) snapshot(trace, stream, "attention", context);
        if (!planned(Op::output, context, q)) linear.project(block.out, context, q);
        rounded_add(x, q, x, stream);
        normalize(block.mlp);
        if (!planned(Op::expand, input, hidden)) {
            linear.project(block.up, input, hidden);
            gelu(hidden, hidden, stream);
        }
        if (!planned(Op::contract, hidden, q)) linear.project(block.down, hidden, q);
        rounded_add(x, q, x, stream);
        snapshot(trace, stream, block.label, x);
    }
    layer_norm(x, w.final_norm.weight, w.final_norm.bias, normalized, stream, probe.welford);
    check(cudaMemcpyAsync(x.data(), normalized.data(), plane * sizeof(float), cudaMemcpyDeviceToDevice, stream.get()));
    snapshot(trace, stream, "encoder", x);
}
} // namespace orpheus::ops
