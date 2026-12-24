#pragma once

#include <cstdint>
#include <filesystem>
#include <functional>
#include <span>

namespace orpheus {
enum class Channel { average, left, right };
enum class Resampler { sinc, linear };

struct AudioOptions {
    Channel channel = Channel::average;
    Resampler resampler = Resampler::sinc;
};

struct AudioInfo {
    unsigned rate{}, channels{};
    std::int64_t samples{}; // delivered mono 16 kHz frames
};

// The span is borrowed for the duration of the call. Return false to stop reading.
using AudioSink = std::function<bool(std::span<const float>)>;
AudioInfo read_audio(const std::filesystem::path& file, AudioOptions options, const AudioSink& sink);
} // namespace orpheus
