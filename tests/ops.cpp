#include "check.hpp"
#include "../benchmarks/native/ops.hpp"
#include "core/scratch_arena.hpp"
#include "ops/decoder.hpp"

#include <cmath>
#include <iostream>
#include <vector>

using namespace orpheus;
using namespace orpheus::ops;

namespace {
template<class T>
std::vector<T> read(const DeviceBuffer<T>& buf, const Stream& s) {
    std::vector<T> result(buf.size());
    buf.download(result, s);
    s.synchronize();
    return result;
}

void pointwise(const Stream& s) {
    DeviceBuffer<float> table(3419 * 768), pos(4096 * 768), x(2 * 768), affine(768);
    DeviceBuffer<int> ids(2);
    DeviceBuffer<BF> b(2 * 768);
    Matrix<float> h(x.span(), {2, 768});
    Matrix<BF> y(b.span(), {2, 768});
    const std::vector<int> tokens{3418, 0};
    std::vector<float> row(768, 1.f);
    ids.upload(tokens, s);
    table.upload(row, s, 3418 * 768);
    table.upload(row, s, 0);
    pos.upload(row, s, 4094 * 768);
    pos.upload(row, s, 4095 * 768);
    affine.upload(row, s);
    auto lookup = [&](std::size_t start) {
        embed(TensorView<const int, 2>(ids.span()), start,
              TensorView<float, 3419, 768>(table.span()), TensorView<float, 4096, 768>(pos.span()), h, s);
    };
    lookup(4094);
    to_bf16(h, y, s);
    residual(h, y, h, s);
    for (float v : read(x, s)) REQUIRE(v == 4);
    Vector param(affine.span());
    layer_norm(h, param, param, h, s);
    for (float v : read(x, s)) REQUIRE(v == 1);
    std::vector<float> varied(2 * 768, 7.f);
    for (int i = 0; i < 768; ++i) varied[i] = float(i % 8);
    x.upload(varied, s);
    layer_norm(h, param, param, h, s, true);
    const auto normalized = read(x, s);
    for (int i = 0; i < 768; ++i) {
        const double expected = 1. + (varied[i] - 3.5) / std::sqrt(5.25 + 1e-5);
        REQUIRE(std::abs(expected - normalized[i]) < 2e-6);
        REQUIRE(normalized[768 + i] == 1.f);
    }
    gelu(y, y, s);
    for (auto v : read(b, s)) REQUIRE(std::abs(float(v) - 1.9545f) < .005f);
    expect_error<std::invalid_argument>([&] { lookup(4095); });
    expect_error<std::invalid_argument>([&] { gelu(y.slice<1>(0, 100), y, s); });
    const std::vector<int> invalid{-1, 3419};
    ids.upload(invalid, s);
    lookup(0);
    for (float v : read(x, s)) REQUIRE(std::isnan(v));
}

void projection(const Stream& s) {
    // A non-multiple of four rows exercises the last partially used thread block.
    DeviceBuffer<std::int8_t> q(5 * 256);
    DeviceBuffer<float> scales(5 * 2), x(256);
    DeviceBuffer<BF> w(q.size()), input(256), out(5);
    std::vector<std::int8_t> weights(q.size(), 1);
    std::vector<float> scale(scales.size()), row(256, 0.5f);
    for (int i = 0; i < 10; ++i) scale[i] = float(i + 1) / 64;
    q.upload(weights, s);
    scales.upload(scale, s);
    x.upload(row, s);
    const Int8Projection p{Matrix<const std::int8_t>(q.span(), {5, 256}),
                           Matrix<const float>(scales.span(), {5, 2})};
    Matrix<BF> y(out.span(), {1, 5}), bx(input.span(), {1, 256}), bw(w.span(), {5, 256});
    Matrix<float> fx(x.span(), {1, 256});
    auto verify = [&] {
        const auto result = read(out, s);
        for (int i = 0; i < 5; ++i) REQUIRE(float(result[i]) == 4 * i + 3);
    };
    gemv(p, fx, y, s);
    verify();
    to_bf16(fx, bx, s);
    gemv(p, bx, y, s);
    verify();
    unpack(p, bw, s);
    ScratchArena arena(Linear::workspace_bytes);
    Linear linear(s, arena.reserve<std::byte>(Linear::workspace_bytes, 256));
    linear.project(bw, bx, y);
    verify();
    expect_error<std::invalid_argument>([&] { linear.project(bw, bx, bx); });
    expect_error<std::invalid_argument>([&] { gemv(p, fx, bx, s); });
}

void cache(const Stream& s) {
    constexpr int capacity = 4096;
    DeviceBuffer<BF> kb(capacity * 768), vb(capacity * 768), qkv(4 * 2304), output(4 * 768);
    Cache<BF> keys(kb.span(), {12, capacity, 64}), values(vb.span(), {12, capacity, 64});
    Matrix<BF> packed(qkv.span(), {4, 2304}), out(output.span(), {4, 768});
    auto q = packed.slice<1>(0, 768), k = packed.slice<1>(768, 768), v = packed.slice<1>(1536, 768);
    // Poison unused capacity. A wrong stride or an unmasked read produces NaNs.
    check(cudaMemsetAsync(kb.data(), 0xff, kb.span().size_bytes(), s.get()));
    check(cudaMemsetAsync(vb.data(), 0xff, vb.span().size_bytes(), s.get()));
    std::vector<BF> packed_host(qkv.size(), BF(32.f));
    for (int row = 0; row < 4; ++row)
        for (int c = 0; c < 768; ++c)
            packed_host[row * 2304 + 1536 + c] = BF(float(2 * row + c / 64));
    qkv.upload(packed_host, s);
    // All valid logits equal 8192, so stable softmax should compute a mean.
    write_kv(k.slice<0>(0, 2), v.slice<0>(0, 2), keys.slice<1>(0, 2), values.slice<1>(0, 2), s);
    write_kv(k.slice<0>(2, 2), v.slice<0>(2, 2), keys.slice<1>(2, 2), values.slice<1>(2, 2), s);
    const auto kp = keys.slice<1>(0, 4), vp = values.slice<1>(0, 4);
    attention(Attention::causal, q, kp, vp, out, s);
    attention(Attention::causal, q.slice<0>(2, 2), kp, vp, out.slice<0>(2, 2), s);
    const auto result = read(output, s);
    for (int i = 0; i < 4 * 768; ++i) REQUIRE(float(result[i]) == i / 768 + (i % 768) / 64);
    attention(Attention::cross, q, kp, vp, out, s);
    const auto cross = read(output, s);
    for (int i = 0; i < 4 * 768; ++i) REQUIRE(float(cross[i]) == 3 + (i % 768) / 64);
    expect_error<std::invalid_argument>([&] { attention(Attention::causal, q, kp, vp.slice<1>(0,3), out, s); });
    expect_error<std::invalid_argument>([&] { write_kv(k, v, kp, kp, s); });
    check(cudaMemsetAsync(kb.data(), 0, kb.span().size_bytes(), s.get()));
    check(cudaMemsetAsync(vb.data(), 0, vb.span().size_bytes(), s.get()));
    write_kv(k.slice<0>(3, 1), v.slice<0>(3, 1), keys.slice<1>(4095, 1), values.slice<1>(4095, 1), s);
    attention(Attention::causal, q.slice<0>(3, 1), keys, values, out.slice<0>(0, 1), s);
    const auto last = read(output, s);
    for (int i = 0; i < 768; ++i) REQUIRE(float(last[i]) == 6 + i / 64);
}
} // namespace

int main(int argc, char** argv) try {
    if (argc == 4) {
        run_ops(argv[1], argv[2], argv[3], false);
        return 0;
    }
    REQUIRE(argc == 1);
    Stream stream;
    pointwise(stream);
    projection(stream);
    cache(stream);
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
