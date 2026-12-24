#pragma once

#include "core/scratch_arena.hpp"
#include "ops/decoder.hpp"
#include <functional>
#include <memory>
#include <string_view>

namespace orpheus::ops {
inline constexpr int window_samples = 480000, frames = 3000, bands = 512;
inline constexpr int audio_rows = 1500, audio_width = 768;
inline constexpr int feature_count = frames * bands;

// Test-only, synchronous readback. The span expires on return.
using AudioTrace = std::function<void(std::string_view, std::span<const float>)>;

class Frontend {
public:
    explicit Frontend(const Stream& stream);
    ~Frontend();
    std::size_t scratch_bytes() const;
    std::size_t table_bytes() const;
    void run(std::span<const float> pcm, Matrix<float> features, const Linear& linear,
             ScratchArena& scratch, const AudioTrace& trace = {}) const;
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

namespace audio_detail {
void snapshot(const AudioTrace& trace, const Stream& stream, std::string_view key, Matrix<const float> value);
void snapshot(const AudioTrace& trace, const Stream& stream, std::string_view key, Matrix<const BF> value);
void frame(const float* pcm, const float* window, int length, float* data, const Stream& stream);
void power(const float* spectrum, int count, float* values, const Stream& stream);
void normalize(const BF* mel, float* output, float* partial, const Stream& stream);
} // namespace audio_detail
} // namespace orpheus::ops
