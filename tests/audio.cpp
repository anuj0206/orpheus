#include "check.hpp"
#include "decoder_fixture.hpp"
#include "ops/encoder.hpp"
#include <cstring>
#include <iostream>
#include <set>

using namespace orpheus;
using namespace orpheus::ops;
using namespace orpheus::inference;

int main(int argc, char** argv) try {
    REQUIRE(argc == 3);
    const auto model = Model::load(argv[2]);
    Encoder encoder(model);
    const auto live = DecoderOptions::live_preview(device_profile());
    auto tuned = live.tuned_encoder ? make_tuned_encoder_gemm(model) : nullptr;
    DeviceBuffer<float> output(audio_rows * audio_width);
    Stream stream;
    Frontend frontend(stream);
    ScratchArena scratch(Linear::workspace_bytes + std::max(frontend.scratch_bytes(), Encoder::scratch_bytes));
    Linear linear(stream, scratch.reserve<std::byte>(Linear::workspace_bytes, 256));
    DeviceBuffer<float> features(feature_count);
    Matrix<float> mel(features.span(), {frames, bands});
    expect_error<std::invalid_argument>([&] { frontend.run({}, mel, linear, scratch); });
    std::vector<float> first;
    bool passed = true;
    for (std::string name : {"short-0", "long-1", "left", "right", "silence-0", "short-0"}) {
        SafeFile file(std::filesystem::path(argv[1]) / (name + ".safetensors"));
        const auto pcm = fixture::read<float>(file, "pcm", {window_samples});
        std::set<std::string> seen;
        auto compare = [&](std::string_view key, std::span<const float> x) {
            const std::string stage(key);
            REQUIRE(seen.emplace(stage).second);
            auto shape = file.index().tensors.at(stage).spec.shape;
            const auto ref = fixture::read<float>(file, stage.c_str(), shape);
            const bool power = key.starts_with("spec_");
            REQUIRE(x.size() == ref.size() - (power ? shape.at(1) : 0));
            double square = 0, high = 0, total = 0, peak = 0;
            for (std::size_t i = 0; i < x.size(); ++i) {
                REQUIRE(std::isfinite(x[i]) && std::isfinite(ref[i]));
                const double err = std::abs(double(x[i]) - ref[i]);
                high = std::max(high, err);
                square += err * err;
                total += double(ref[i]) * ref[i];
                peak = std::max(peak, std::abs(double(ref[i])));
            }
            const auto rmse = std::sqrt(square / x.size());
            const auto relative = total ? std::sqrt(square / total) : rmse;
            std::cout << name << ' ' << key << " max=" << high << " rmse=" << rmse
                      << " relative=" << relative << " peak=" << peak << '\n';
            if (key == "mel") {
                passed &= high < 0.005 && rmse < 0.0002;
                if (name == "silence-0") REQUIRE(high < 1e-6);
                if (name == "short-0") {
                    if (first.empty()) first.assign(x.begin(), x.end());
                    else REQUIRE(std::equal(first.begin(), first.end(), x.begin()));
                }
            } else if (power) passed &= high <= 1e-5 * peak && relative < 1e-5;
            else if (key.starts_with("mel_")) passed &= high <= 0.01 * peak && relative < 0.002;
            else if (key.starts_with("conv") || key == "position")
                passed &= high <= 0.01 * peak && relative < 0.0005;
            else if (key == "attention") passed &= high <= 0.032 && relative < 0.002;
            else if (key == "encoder") passed &= high < 0.11 && rmse < 0.012 && relative < 0.022;
            else passed &= high < 0.55 && relative < 0.016;
        };
        scratch.rewind();
        scratch.reserve<std::byte>(Linear::workspace_bytes, 256);
        frontend.run(pcm, mel, linear, scratch, compare);
        scratch.rewind();
        scratch.reserve<std::byte>(Linear::workspace_bytes, 256);
        encoder.run(mel, Matrix<float>(output.span(), {audio_rows, audio_width}), linear, scratch, stream, compare);
        REQUIRE(seen.size() == 16);
        if (tuned) {
            // Compare the live encoder on identical mel frames, including silence.
            auto render = [&](EncoderGemm* plan) {
                scratch.rewind();
                scratch.reserve<std::byte>(Linear::workspace_bytes, 256);
                encoder.run(mel, Matrix<float>(output.span(), {audio_rows, audio_width}),
                            linear, scratch, stream, {}, {.attention = live.encoder_attention, .gemm = plan});
                std::vector<float> values(output.size());
                output.download(values, stream);
                stream.synchronize();
                return values;
            };
            const auto reference = render(nullptr);
            const auto actual = render(tuned.get());
            REQUIRE(std::memcmp(reference.data(), actual.data(), actual.size()*sizeof(float)) == 0);
        }
    }
    std::cout << "tables=" << frontend.table_bytes() << " peak=" << scratch.peak_bytes()
              << " tuned=" << bool(tuned) << '\n';
    REQUIRE(passed);
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
