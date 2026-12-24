#pragma once
#include "orpheus/transcription.hpp"
#include <array>
#include <random>

namespace orpheus::offline {
using Sample = std::int64_t;
using Kind = TimedEvent::Kind;
inline constexpr int stride = 10 * sample_rate;
inline constexpr int tick = sample_rate / 100;

// A prompt owns only the most recent interval. Held state advances through the
// finalized timeline once as the scheduler moves the left edge of the window.
class Timeline {
public:
    Timeline(Transcript& output, const Options& options);
    bool idle() const;
    std::vector<int> prompt(Sample origin, Sample cursor, bool shorten);
    // A streaming caller may release events already folded into the held state.
    void discard_past();
    void accept(const WindowResult& result, Sample origin, SampleRange range, std::span<const float> owned);
    void close(Sample at, Reason reason);
private:
    struct Note { std::uint64_t id{}; Sample start{}; };
    Transcript& out;
    const Options& opt;
    std::array<Note, 128> notes{};
    bool pedal{};
    std::uint64_t next_note = 1, next_event = 1;
    Sample zeros{};
    std::size_t history_start{};
    std::array<bool, 128> held{};
    bool held_pedal{};
    std::mt19937 random;
    std::vector<int> shifted;

    void emit(TimedEvent e, Reason why, std::uint64_t id = 0);
    void end(int pitch, Sample at, Reason why);
    void advance(std::span<const float> audio, Sample start);
    void predict(TimedEvent e, Sample interval_start);
};
} // namespace orpheus::offline
