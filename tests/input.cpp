#include "check.hpp"
#include "orpheus/audio.hpp"
#include "orpheus/window.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iostream>
#include <string_view>

using namespace orpheus;
namespace {
std::vector<float> load(const std::filesystem::path& path, AudioOptions options) {
    std::vector<float> out;
    auto metadata = read_audio(path, options, [&](auto part) {
        out.insert(out.end(), part.begin(), part.end());
        return true;
    });
    REQUIRE(metadata.samples == out.size());
    return out;
}

void wav(const std::filesystem::path& path, unsigned rate, unsigned frames) {
    std::ofstream f(path, std::ios::binary);
    auto word = [&](unsigned n, int width = 4) { f.write(reinterpret_cast<const char*>(&n), width); };
    f << "RIFF";
    word(36 + frames * 4);
    f << "WAVEfmt ";
    word(16); word(1, 2); word(2, 2); word(rate); word(rate*4); word(4, 2); word(16, 2);
    f << "data";
    word(frames*4);
    for (unsigned i = 0; i < frames; ++i) {
        word(i == 4096 ? 16384 : 0, 2);
        word(i == 4096 ? 8192 : 0, 2);
    }
    REQUIRE(f.good());
}
} // namespace

int main(int argc, char** argv) try {
    if (argc == 5) {
        // Local reference check. Write only to a disposable test directory.
        const auto begin = std::chrono::steady_clock::now();
        auto out = load(argv[1], {Channel::average, std::string_view(argv[2]) == "sinc" ?
                                 Resampler::sinc : Resampler::linear});
        std::cout << std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - begin).count() << '\n';
        REQUIRE(std::string_view(argv[3]) == "--dump");
        std::ofstream file(argv[4], std::ios::binary);
        file.write(reinterpret_cast<const char*>(out.data()), out.size() * sizeof(float));
        REQUIRE(file.good());
        return 0;
    }
    REQUIRE(argc == 1);
    const auto path = std::filesystem::temp_directory_path() /
        ("orpheus-audio-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) + ".wav");
    for (unsigned rate : {16000, 22050, 32000, 44100, 48000, 96000}) {
        constexpr unsigned n = 16387;
        wav(path, rate, n);
        const auto samples = load(path, {});
        REQUIRE(samples.size() == (n * sample_rate + rate - 1) / rate);
        const auto peak = std::max_element(samples.begin(), samples.end()) - samples.begin();
        REQUIRE(std::abs(peak - 4096.0 * sample_rate / rate) < 1);
        if (rate == sample_rate) {
            REQUIRE(samples[4096] == 0.375f);
            REQUIRE(load(path, {Channel::left})[4096] == 0.5f);
            REQUIRE(load(path, {Channel::right})[4096] == 0.25f);
        }
    }
    wav(path, 48000, 1);
    REQUIRE(load(path, {}).size() == 1);
    wav(path, 8000, 20);
    expect_error<std::invalid_argument>([&] { load(path, {}); });
    wav(path, 16000, 0);
    expect_error<std::invalid_argument>([&] { load(path, {}); });
    std::filesystem::remove(path);
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
