#pragma once

#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <stop_token>
#include <vector>

namespace orpheus {
inline constexpr int sample_rate = 16000;
inline constexpr int window_size = 30 * sample_rate;
inline constexpr int output_limit = 20 * sample_rate;

// Half-open sample intervals. Request intervals are local, results absolute.
struct SampleRange {
    std::int64_t begin, end;
    bool operator==(const SampleRange&) const = default;
};

struct WindowRequest {
    std::span<const float> pcm;          // mono at sample_rate, up to window_size
    std::span<const int> prompt{};       // empty means BOS, otherwise a full Aria prompt
    std::int64_t origin = 0;             // absolute sample corresponding to pcm[0]
    std::optional<SampleRange> valid{};  // defaults to all supplied samples
    SampleRange requested{0, output_limit};
    int budget = 4096;
    std::stop_token cancel{};
};

enum class WindowStop { running, eos, window, budget, context, nonfinite, cancelled, repetition };
const char* stop_name(WindowStop reason);

struct TimedEvent {
    enum class Kind { note_on, note_end, pedal_up, pedal_down };
    Kind kind;
    std::int64_t sample; // absolute sample, note_end is the sustained ending
    int pitch;           // -1 for pedal
    int velocity;        // 0 unless note_on
    bool operator==(const TimedEvent&) const = default;
};

struct WindowResult {
    std::vector<int> tokens;  // raw continuation, before interval filtering
    int complete_tokens;      // usable prefix, excluding EOS and partial events
    WindowStop stop;
    bool complete;            // reached end or boundary with a well-formed continuation
    SampleRange covered;      // partial output extends at most through the last usable event
    std::vector<TimedEvent> events;
};

// Synchronous, reusable, single caller. Keep the same CUDA device current.
class WindowTranscriber {
public:
    explicit WindowTranscriber(const std::filesystem::path& prepared_model);
    ~WindowTranscriber();
    WindowResult transcribe(const WindowRequest& request);
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// Little-endian RIFF, PCM16 or IEEE float32. Does not resample or truncate.
std::vector<float> read_window_wav(const std::filesystem::path& path);
} // namespace orpheus
