#include "orpheus/audio.hpp"
#include "orpheus/window.hpp"
#include "audio/miniaudio.hpp"
#include "audio/sinc.hpp"
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace orpheus {
namespace {
struct Decoder {
    ma_decoder value{};
    Decoder(const std::filesystem::path& path, bool linear) {
        const auto config = ma_decoder_config_init(ma_format_f32, 0, linear ? sample_rate : 0);
#ifdef _WIN32
        const auto status = ma_decoder_init_file_w(path.c_str(), &config, &value);
#else
        const auto status = ma_decoder_init_file(path.c_str(), &config, &value);
#endif
        if (status != MA_SUCCESS) throw std::runtime_error("cannot decode WAV, FLAC or MP3 input");
    }
    ~Decoder() { ma_decoder_uninit(&value); }
    Decoder(const Decoder&) = delete;
    Decoder& operator=(const Decoder&) = delete;
};
} // namespace

AudioInfo read_audio(const std::filesystem::path& file, AudioOptions options, const AudioSink& sink) {
    const bool linear = options.resampler == Resampler::linear;
    Decoder input(file, linear);
    auto& decoder = input.value;
    AudioInfo info;
    if (ma_data_source_get_data_format(decoder.pBackend, nullptr, &info.channels, &info.rate, nullptr, 0)
            != MA_SUCCESS || info.channels < 1 || info.channels > 2 ||
            info.rate < sample_rate || info.rate > 96000)
        throw std::invalid_argument("expected mono or stereo input at 16 to 96 kHz");
    if (info.channels == 1 && options.channel == Channel::right)
        throw std::invalid_argument("mono input has no right channel");

    constexpr int block = 4096;
    std::vector<float> data(block * info.channels), converted;
    std::optional<audio::Sinc> filter;
    if (!linear && info.rate != sample_rate) filter.emplace(info.rate);
    for (;;) {
        ma_uint64 n{};
        const auto status = ma_decoder_read_pcm_frames(&decoder, data.data(), block, &n);
        if (status != MA_SUCCESS && status != MA_AT_END)
            throw std::runtime_error("audio decoding failed");
        const bool eof = status == MA_AT_END || n == 0;
        for (std::size_t i = 0; i < n; ++i) {
            const float left = data[i * info.channels];
            const float right = data[i * info.channels + info.channels - 1];
            if (!std::isfinite(left) || !std::isfinite(right))
                throw std::invalid_argument("nonfinite audio sample");
            data[i] = options.channel == Channel::left || info.channels == 1 ? left :
                      options.channel == Channel::right ? right : left * 0.5f + right * 0.5f;
        }
        std::span<const float> output(data.data(), std::size_t(n));
        if (filter) {
            filter->convert(output, eof, converted);
            output = converted;
        }
        info.samples += std::int64_t(output.size());
        if (!output.empty() && !sink(output)) break;
        if (eof) break;
    }
    if (!info.samples) throw std::invalid_argument("empty recording");
    return info;
}
} // namespace orpheus
