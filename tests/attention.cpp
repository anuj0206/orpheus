#include "check.hpp"
#include "ops/decoder.hpp"

#include <cmath>
#include <cstring>
#include <iostream>
#include <random>

using namespace orpheus;
using namespace orpheus::ops;

namespace {
constexpr int capacity = 4096, width = 64, channels = 768, packed = 3 * channels;
constexpr int positions[] = {1, 2, 7, 8, 9, 31, 32, 33, 63, 64, 65, 127, 128, 129,
                             255, 256, 257, 439, 511, 512, 513, 1023, 1024, 1025,
                             1499, 1500, 1501, 2047, 2048, 2049, 4095, 4096};

constexpr AttentionConfig variants[]{
    {128, 1}, {128, 2}, {128, 4}, {128, 8}, {128, 16},
    {256, 1}, {256, 2}, {256, 4}, {256, 8}, {256, 16}, AttentionConfig::ordered()
};
constexpr auto scratch_size = AttentionConfig::ordered().scratch_floats();

struct Reference {
    // Independent source layout. Compute from the original packed rows, never
    // from the device cache or its strides. Each head uses FP64 throughout.
    const BF* rows;
    int checked = 0;
    int raw_checked = 0, raw_over_limit = 0;
    double worst = 0;

    // All variants on the same input share one FP64 calculation.
    void verify(int query, int visible, const BF* actual, int count = 1, bool raw_bf16 = false) {
        std::vector<double> scores(visible);
        for (int head = 0; head < channels; head += width) {
            const auto* q = rows + query * packed + head;
            for (int i = 0; i < visible; ++i) {
                const auto* k = rows + i * packed + channels + head;
                double dot = 0;
                for (int j = 0; j < width; ++j) dot += double(float(q[j])) * float(k[j]);
                scores[i] = dot / std::sqrt(double(width));
            }
            const double peak = *std::max_element(scores.begin(), scores.end());
            double sum = 0, output[width]{}, magnitude[width]{};
            for (int i = 0; i < visible; ++i) {
                const auto* v = rows + i * packed + 2 * channels + head;
                const double weight = std::exp(scores[i] - peak);
                sum += weight;
                for (int j = 0; j < width; ++j) {
                    output[j] += weight * float(v[j]);
                    if (raw_bf16) magnitude[j] += weight * std::abs(float(v[j]));
                }
            }
            for (int j = 0; j < width; ++j) {
                const double expected = output[j] / sum;
                for (int row = 0; row < count; ++row) {
                    const double result = float(actual[row * channels + head + j]);
                    const double error = std::abs(expected - result);
                    // One BF16 rounding plus a small FP32 reduction allowance.
                    const double limit = 1e-5 + 0.004 * std::abs(expected);
                    if (raw_bf16) {
                        // Include one extra BF16 rounding of the unnormalized
                        // weights (unit roundoff 1/256) before final rounding.
                        const double bound = limit + 1.004 * magnitude[j] / (256 * sum);
                        REQUIRE(std::isfinite(result) && error <= bound);
                        ++raw_checked;
                        raw_over_limit += error > limit;
                        continue;
                    }
                    if (!std::isfinite(result) || error > limit) {
                        std::cerr << "query=" << query << " visible=" << visible << " row=" << row
                                  << " channel=" << head + j << " expected=" << expected
                                  << " got=" << result << '\n';
                        throw std::runtime_error("attention differs from FP64");
                    }
                    worst = std::max(worst, error);
                    ++checked;
                }
            }
        }
    }
};

void replay(const char* path) {
    SafeFile file(path);
    Stream stream;
    DeviceBuffer<float> scratch(scratch_size);
    DeviceBuffer<BF> keys(capacity * channels), values(capacity * channels);
    DeviceBuffer<BF> k(capacity * channels), v(capacity * channels), q(channels), y(channels);
    DeviceBuffer<int> position(1);
    std::vector<BF> actual(channels);
    auto read = [&](const std::string& name, std::size_t n) {
        const auto& item = file.index().tensors.at(name);
        REQUIRE((item.spec == TensorSpec{DType::bf16, {n, channels}}));
        std::vector<BF> data(n * channels);
        file.read(item.offset, std::as_writable_bytes(std::span(data)));
        return data;
    };
    int checked = 0;
    constexpr AttentionConfig controls[]{
        AttentionConfig::ordered(), AttentionConfig::ordered(AttentionMath::paired_dot),
        AttentionConfig::ordered(AttentionMath::warp_mass), AttentionConfig::ordered(AttentionMath::eight_stripes),
        {256, 8}
    };
    int different[std::size(controls)]{};
    for (const auto& [name, item] : file.index().tensors) {
        if (!name.ends_with(".q")) continue;
        const auto base = name.substr(0, name.size() - 1);
        const bool self = base.ends_with(".self.");
        REQUIRE(self || base.ends_with(".cross."));
        const auto n = file.index().tensors.at(base + "k").spec.shape.at(0);
        REQUIRE(n > 0 && n <= capacity && (self || n == 1500));
        const auto query = read(name, 1), key = read(base + "k", n);
        const auto value = read(base + "v", n), expected = read(base + "out", 1);
        const int last = int(n - 1);
        q.upload(query, stream);
        k.upload(key, stream);
        v.upload(value, stream);
        position.upload({&last, 1}, stream);
        const std::size_t length = self ? capacity : n;
        Cache<BF> kc(keys.span(), {12, length, width}), vc(values.span(), {12, length, width});
        check(cudaMemsetAsync(keys.data(), 0xff, keys.span().size_bytes(), stream.get()));
        check(cudaMemsetAsync(values.data(), 0xff, values.span().size_bytes(), stream.get()));
        write_kv(Matrix<BF>(k.span(), {n, channels}), Matrix<BF>(v.span(), {n, channels}),
                 kc.slice<1>(0, n), vc.slice<1>(0, n), stream);
        auto verify = [&](AttentionConfig config) {
            attention(self ? Attention::causal : Attention::cross, Matrix<BF>(q.span(), {1, channels}),
                      kc, vc, Matrix<BF>(y.span(), {1, channels}), stream, self ? position.data() : nullptr,
                      config, scratch.span());
            y.download(actual, stream);
            stream.synchronize();
            int changed = 0;
            float peak = 0;
            for (int i = 0; i < channels; ++i) {
                const float reference = float(expected[i]);
                const float delta = std::abs(float(actual[i]) - reference);
                REQUIRE(std::isfinite(delta) && delta <= 1e-4f + .008f * std::abs(reference));
                peak = std::max(peak, delta);
                changed += delta != 0;
            }
            if (!config.threads)
                std::cout << base << " n=" << n << " changed=" << changed << " max_abs=" << peak << '\n';
        };
        verify({});
        const auto original = actual;
        for (auto config : variants) verify(config);
        for (int j = 0; j < std::size(controls); ++j) {
            verify(controls[j]);
            for (int i = 0; i < channels; ++i)
                different[j] += std::memcmp(&original[i], &actual[i], sizeof(BF)) != 0;
        }
        ++checked;
    }
    REQUIRE(checked == 4 * 6 * 2);
    std::cout << "Differences vs native reference in " << checked * channels
              << " values (ordered, paired-dot, warp-mass, eight-stripes, split)";
    for (int n : different) std::cout << " " << n;
    std::cout << '\n';
    REQUIRE(different[0] == 0);
}
} // namespace

int main(int argc, char** argv) try {
    if (argc == 2) {
        replay(argv[1]);
        return 0;
    }
    REQUIRE(argc == 1);
    Stream stream;
    std::mt19937 rng(42);
    std::vector<BF> input(capacity * packed);
    for (auto& x : input) x = BF(float(int(rng() % 193) - 96) / 64.f);
    Reference ref{input.data()};
    DeviceBuffer<BF> data(input.size()), kb(capacity * channels), vb(capacity * channels);
    DeviceBuffer<BF> y(439 * channels);
    DeviceBuffer<int> index(1);
    DeviceBuffer<float> scratch(scratch_size);
    data.upload(input, stream);
    Matrix<BF> rows(data.span(), {capacity, packed}), out(y.span(), {439, channels});
    auto q = rows.slice<1>(0, channels), k = rows.slice<1>(channels, channels);
    auto v = rows.slice<1>(2 * channels, channels);
    Cache<BF> keys(kb.span(), {12, capacity, width}), values(vb.span(), {12, capacity, width});
    std::vector<BF> result(y.size());
    auto read = [&](int n) {
        y.download(std::span(result).first(n * channels), stream);
        stream.synchronize();
    };
    auto poison = [&](DeviceBuffer<BF>& buf) {
        check(cudaMemsetAsync(buf.data(), 0xff, buf.span().size_bytes(), stream.get()));
    };
    poison(kb);
    poison(vb);
    // Padded cache strides, ragged key/query tiles and changing online maxima.
    // Use the original FP64 limits for every candidate eligible for parity.
    for (const int n : {1, 15, 63, 64, 65, 129, 1500}) {
        const auto kc = keys.slice<1>(0, n), vc = values.slice<1>(0, n);
        write_kv(k.slice<0>(0, n), v.slice<0>(0, n), kc, vc, stream);
        const int m = n == 1 ? 2 : 67;
        attention(Attention::cross, q.slice<0>(0, m), kc, vc, out.slice<0>(0, m), stream);
        read(m);
        const auto native = result;
        for (auto mode : {MultiRow::simt, MultiRow::compensated, MultiRow::ordered}) {
            if (mode == MultiRow::compensated && !device_profile().native_bf16()) continue;
            poison(y);
            attention(Attention::cross, q.slice<0>(0, m), kc, vc, out.slice<0>(0, m),
                      stream, nullptr, {}, {}, Rounding::standard, mode);
            read(m);
            if (mode == MultiRow::ordered)
                REQUIRE(!std::memcmp(result.data(), native.data(), m*channels*sizeof(BF)));
            for (int i = 0; i < m; ++i) ref.verify(i, n, result.data()+i*channels);
        }
        if (device_profile().native_bf16()) {
            // A raw BF16 probability can change the weighted average even
            // with perfect dot products. Audit the additional rounding with
            // a separate mathematical control, keeping the strict tests above.
            poison(y);
            attention(Attention::cross, q.slice<0>(0, m), kc, vc, out.slice<0>(0, m),
                      stream, nullptr, {}, {}, Rounding::standard, MultiRow::tensor);
            read(m);
            for (int i = 0; i < m; ++i) ref.verify(i, n, result.data()+i*channels, 1, true);
        }
    }
    poison(kb);
    poison(vb);
    int filled = 0;
    for (int n : positions) {
        // Fill the gap in bulk, then append just the last key using a device
        // position. Unused slots are NaN, so even a zero-weight read fails.
        const int last = n - 1;
        if (last > filled) {
            const auto gap = last - filled;
            write_kv(k.slice<0>(filled, gap), v.slice<0>(filled, gap),
                     keys.slice<1>(filled, gap), values.slice<1>(filled, gap), stream);
        }
        index.upload({&last, 1}, stream);
        write_kv(k.slice<0>(last, 1), v.slice<0>(last, 1), keys, values, stream, index.data());
        const auto query = q.slice<0>(last, 1);
        attention(Attention::causal, query, keys, values, out.slice<0>(0, 1), stream, index.data());
        attention(Attention::causal, query, keys.slice<1>(0, n), values.slice<1>(0, n),
                  out.slice<0>(1, 1), stream);
        int count = 2;
        for (auto config : variants)
            attention(Attention::causal, query, keys, values, out.slice<0>(count++, 1), stream,
                      index.data(), config, scratch.span());
        read(count);
        ref.verify(last, n, result.data(), count);
        REQUIRE(std::memcmp(result.data(), result.data() + (count - 1) * channels,
                            channels * sizeof(BF)) == 0);
        for (int i = 0; i < channels; ++i) REQUIRE(float(result[i]) == float(result[i + channels]));
        filled = n;
    }

    // A full cache may contain valid-looking leftovers from a longer request.
    // Rewind the logical prefix and compare every prefill row to cached decode.
    constexpr int prompt = 439;
    attention(Attention::causal, q.slice<0>(0, prompt), keys.slice<1>(0, prompt),
              values.slice<1>(0, prompt), out, stream);
    read(prompt);
    const auto prefill = result;
    std::vector<int> indices(prompt);
    for (int i = 0; i < prompt; ++i) {
        indices[i] = i;
        index.upload({&indices[i], 1}, stream);
        attention(Attention::causal, q.slice<0>(i, 1), keys, values,
                  out.slice<0>(i, 1), stream, index.data());
    }
    read(prompt);
    for (int i = 0; i < prompt * channels; ++i) REQUIRE(float(result[i]) == float(prefill[i]));

    // Include partial tiles, suffixes whose causal diagonal crosses a tile
    // boundary, and the ordered kernel's opt-in shared memory threshold.
    for (const auto [n, m] : {std::pair{2,2}, {15,15}, {63,63}, {64,64}, {65,65},
                              {129,67}, {257,257}, {439,439}, {1501,17}, {2032,4},
                              {2033,5}, {4096,67}}) {
        auto query = q.slice<0>(n-m, m), dest = out.slice<0>(0, m);
        auto kc = keys.slice<1>(0, n), vc = values.slice<1>(0, n);
        attention(Attention::causal, query, kc, vc, dest, stream);
        read(m);
        const auto native = result;
        for (auto mode : {MultiRow::ordered, MultiRow::tensor, MultiRow::compensated}) {
            if (mode != MultiRow::ordered && !device_profile().native_bf16()) continue;
            poison(y);
            attention(Attention::causal, query, kc, vc, dest, stream, nullptr, {}, {},
                      Rounding::standard, mode);
            read(m);
            if (mode == MultiRow::ordered)
                REQUIRE(!std::memcmp(result.data(), native.data(), m*channels*sizeof(BF)));
            for (int i = 0; i < m; ++i)
                ref.verify(n-m+i, n-m+i+1, result.data()+i*channels, 1, mode == MultiRow::tensor);
        }
    }

    for (int i = 0; i < std::size(variants); ++i)
        attention(Attention::causal, q.slice<0>(prompt - 1, 1), keys, values, out.slice<0>(i, 1),
                  stream, index.data(), variants[i], scratch.span());
    read(std::size(variants));
    ref.verify(prompt - 1, prompt, result.data(), std::size(variants));

    // Multi-query suffix after a long prefix, ending at the final physical slot.
    constexpr int suffix = 5;
    attention(Attention::causal, q.slice<0>(capacity - suffix, suffix), keys, values,
              out.slice<0>(0, suffix), stream);
    read(suffix);
    for (int i = 0; i < suffix; ++i) {
        const int pos = capacity - suffix + i;
        ref.verify(pos, pos + 1, result.data() + i * channels);
    }

    // Deliberately different head strides, as can occur with separate views.
    const auto cross_k = keys.slice<1>(0, 1500);
    Cache<BF> cross_v(vb.span(), {12, 1500, width});
    write_kv(k.slice<0>(0, 1500), v.slice<0>(0, 1500), cross_k, cross_v, stream);
    attention(Attention::cross, q.slice<0>(0, prompt), cross_k, cross_v, out, stream);
    read(prompt);
    for (int i : {0, 1, 127, 256, 438}) ref.verify(i, 1500, result.data() + i * channels);
    const auto cross_reference = result;
    attention(Attention::cross, q.slice<0>(0, prompt), cross_k, cross_v, out, stream,
              nullptr, {}, {}, Rounding::standard, MultiRow::ordered);
    read(prompt);
    REQUIRE(!std::memcmp(result.data(), cross_reference.data(), y.size()*sizeof(BF)));

    auto query = q.slice<0>(0, 1), dest = out.slice<0>(0, 1);
    for (int i = 0; i < std::size(variants); ++i)
        attention(Attention::cross, query, cross_k, cross_v, out.slice<0>(i, 1), stream,
                  nullptr, variants[i], scratch.span());
    read(std::size(variants));
    ref.verify(0, 1500, result.data(), std::size(variants));
    const auto ordered = result.data() + (std::size(variants) - 1) * channels;
    attention(Attention::cross, query, cross_k, cross_v, dest, stream);
    read(1);
    REQUIRE(std::memcmp(result.data(), ordered, channels * sizeof(BF)) == 0);
    for (auto mode : {Rounding::scaled, Rounding::normalized, Rounding::scaled_normalized}) {
        attention(Attention::cross, query, cross_k, cross_v, dest, stream, nullptr, {}, {}, mode);
        read(1);
        ref.verify(0, 1500, result.data());
    }
    expect_error<std::invalid_argument>([&] {
        attention(Attention::cross, query, cross_k.slice<1>(0, 1499), cross_v.slice<1>(0, 1499),
                  dest, stream, nullptr, {}, {}, Rounding::tiled_prefill);
    });
    expect_error<std::invalid_argument>([&] {
        attention(Attention::cross, query, cross_k, cross_v, dest, stream, nullptr, {}, {}, Rounding::encoder_128);
    });
    // A misaligned query must fall back without violating the paired-load contract.
    DeviceBuffer<BF> shifted(channels + 1);
    shifted.upload(std::span(input).first(channels), stream, 1);
    attention(Attention::cross, Matrix<BF>(shifted.span().subspan(1), {1, channels}),
              cross_k, cross_v, dest, stream, nullptr, {256, 16}, scratch.span());
    read(1);
    ref.verify(0, 1500, result.data());
    expect_error<std::invalid_argument>([&] {
        attention(Attention::cross, query, cross_k, cross_v, dest, stream, nullptr, {256, 16},
                  scratch.span().first(AttentionConfig{256,16}.scratch_floats() - 1));
    });
    expect_error<std::invalid_argument>([&] {
        attention(Attention::cross, query, cross_k, cross_v, dest, stream, nullptr, AttentionConfig::ordered(),
                  scratch.span().first(12 * 1500 - 1));
    });
    expect_error<std::invalid_argument>([&] {
        attention(Attention::cross, query, cross_k, cross_v, dest, stream, nullptr, {128, 3}, scratch.span());
    });
    for (int inactive : {-1, capacity}) {
        poison(y);
        index.upload({&inactive, 1}, stream);
        write_kv(k.slice<0>(0, 1), v.slice<0>(0, 1), keys, values, stream, index.data());
        attention(Attention::causal, query, keys, values, dest, stream, index.data());
        int count = 1;
        for (auto config : variants)
            attention(Attention::causal, query, keys, values, out.slice<0>(count++, 1), stream,
                      index.data(), config, scratch.span());
        read(count);
        for (int c = 0; c < count * channels; ++c) REQUIRE(float(result[c]) == 0);
    }
    expect_error<std::invalid_argument>([&] {
        attention(Attention::cross, query, cross_k, cross_v, dest, stream, index.data());
    });
    expect_error<std::invalid_argument>([&] {
        attention(Attention::causal, q.slice<0>(0, prompt), keys, values, out, stream, index.data());
    });
    // Alternating score tiles with unequal local peaks. Only the lower-score
    // tiles contribute to the numerator. The last tile has just 220 keys.
    std::fill(input.begin(), input.end(), BF(0.f));
    for (int head = 0; head < channels; head += width) input[head] = BF(8.f);
    for (int i = 0; i < 1500; ++i) {
        const bool high = (i / 256) % 2 != 0;
        for (int head = 0; head < channels; head += width)
            input[i * packed + channels + head] = BF(high ? 1.f : 0.f);
        for (int c = 0; c < channels; ++c)
            input[i * packed + 2 * channels + c] = BF(high ? 0.f : 1.f);
    }
    data.upload(input, stream);
    write_kv(k.slice<0>(0, 1500), v.slice<0>(0, 1500), cross_k, cross_v, stream);
    attention(Attention::cross, query, cross_k, cross_v, dest, stream, nullptr, {}, {}, Rounding::tiled_prefill);
    read(1);
    const float numerator = 768 * float(BF(std::exp(-1.f)));
    const float expected = float(BF(numerator / (732 + 768 * std::exp(-1.f))));
    for (int c = 0; c < channels; ++c) REQUIRE(float(result[c]) == expected);

    // Encoder rounding diagnostic. The final partial tile sets the running
    // peak to 1 for every tile except the first, whose maximum is 2.
    for (int i = 0; i < 1500; ++i) {
        const float score = i < 126 ? 2.f : (i < 128 || i == 1499 ? 1.f : 0.f);
        for (int h = 0; h < channels; h += width) {
            input[i * packed + h] = BF(8.f);
            input[i * packed + channels + h] = BF(score);
        }
        for (int c = 0; c < channels; ++c)
            input[i * packed + 2 * channels + c] = BF(i >= 126 && i < 1499 ? 1.f : 0.f);
    }
    data.upload(input, stream);
    write_kv(k.slice<0>(0, 1500), v.slice<0>(0, 1500), cross_k, cross_v, stream);
    DeviceBuffer<BF> full(1500 * channels);
    attention(Attention::cross, q.slice<0>(0, 1500), cross_k, cross_v,
              Matrix<BF>(full.span(), {1500, channels}), stream, nullptr, {}, {}, Rounding::encoder_128);
    std::vector<BF> observed(full.size());
    full.download(observed, stream);
    stream.synchronize();
    const float e = std::exp(-1.f);
    const float rounded = float(BF(float(BF(e)) * (2 + 1371 * e) / (126 + 3 * e + 1371 * e * e)));
    for (auto value : observed) REQUIRE(float(value) == rounded);

    std::cout << ref.checked << " outputs checked against FP64, max abs error " << ref.worst
              << ", " << prefill.size() << " prefill/decode outputs identical\n";
    std::cout << "Raw probability diagnostic above native FP64 tolerance: "
              << ref.raw_over_limit << "/" << ref.raw_checked << '\n';
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
