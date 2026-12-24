#include "orpheus/audio.hpp"
#include "orpheus/window.hpp"
#include "audio/miniaudio.hpp"
#include <algorithm>
#include <cmath>
#include <numbers>
#include <numeric>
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

// Hann-windowed sinc with the reference's six lobes and 0.99 rolloff.
// Advance the center on an integer clock so neither block boundaries nor long
// recordings introduce drift. Only the next filter's left wing must be kept.
class Sinc {
    int step_, phases_, radius_, phase_ = 0;
    std::int64_t center_ = 0, base_ = 0;
    std::vector<float> weights_, history_;
public:
    explicit Sinc(int rate) {
        const int gcd = std::gcd(rate, sample_rate);
        step_ = rate / gcd;
        phases_ = sample_rate / gcd;
        const double cutoff = 0.99 * sample_rate / rate;
        radius_ = int(std::ceil(6 / cutoff));
        for (int p = 0; p < phases_; ++p) {
            for (int j = -radius_; j <= radius_; ++j) {
                const double x = (j - double(p) / phases_) * cutoff;
                const double t = std::numbers::pi * x;
                const double win = std::cos(t / 12);
                weights_.push_back(std::abs(x) >= 6 ? 0.f :
                    float(cutoff * win * win * (t == 0 ? 1 : std::sin(t) / t)));
            }
        }
    }

    void convert(std::span<const float> input, bool eof, std::vector<float>& out) {
        history_.insert(history_.end(), input.begin(), input.end());
        const auto end = base_ + std::int64_t(history_.size());
        out.clear();
        while (center_ < end - (eof ? 0 : radius_)) {
            const auto first = center_ - radius_;
            const auto* w = weights_.data() + phase_ * (2 * radius_ + 1);
            double sum = 0;
            for (auto i = std::max(base_, first); i <= std::min(end - 1, center_ + radius_); ++i)
                sum += double(history_[i - base_]) * w[i - first];
            out.push_back(float(sum));
            phase_ += step_;
            center_ += phase_ / phases_;
            phase_ %= phases_;
        }
        const auto next = std::clamp(center_ - radius_, base_, end);
        history_.erase(history_.begin(), history_.begin() + (next - base_));
        base_ = next;
    }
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
    std::optional<Sinc> filter;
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
