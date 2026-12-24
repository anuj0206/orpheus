#pragma once

#include "orpheus/audio.hpp"
#include "orpheus/window.hpp"
#include <string>

namespace orpheus {
enum class Schedule { first_twenty, centered };
enum class PromptMode { timeline, tokens };
enum class SilenceMode { off, exact, fixed, adaptive };
enum class Reason { predicted, retrigger, timeout, silence, gap, eof };
const char* reason_name(Reason reason);

struct Event {
    TimedEvent value;
    std::uint64_t id;
    std::uint64_t note_id; // shared by a strike and its ending, zero for pedal
    Reason reason;
    bool operator==(const Event&) const = default;
};

struct Gap {
    SampleRange interval;
    WindowStop stop;
    std::vector<TimedEvent> partial; // diagnostic only
};

struct Statistics {
    std::int64_t intervals{}, calls{}, retries{}, skipped{}, adaptive_candidates{};
    std::int64_t duplicates{}, orphan_ends{}, close_strikes{}, shortened_prompts{};
    double inference_ms{}, prompt_ms{};
};

struct Transcript {
    std::int64_t samples{};
    std::vector<Event> events;
    std::vector<Gap> gaps;
    Statistics stats;
    bool cancelled{};
    std::string error;
    bool complete() const { return !cancelled && error.empty() && gaps.empty(); }
};

struct Options {
    Schedule schedule = Schedule::first_twenty;
    PromptMode prompt = PromptMode::timeline;
    SilenceMode silence = SilenceMode::exact;
    bool strict = false;
    int budget = 4096;
    int timeout_ms = 35000;
    int silence_note_ms = 0;  // optional exact-zero recovery, zero disables
    int silence_pedal_ms = 0;
    std::optional<unsigned> shuffle_seed;
    std::stop_token cancel;
    std::function<void(std::int64_t, const Statistics&)> progress;
    // Optional diagnostics. Borrowed spans expire when the callback returns.
    std::function<void(const WindowRequest&, const WindowResult&)> trace;
};

using WindowRunner = std::function<WindowResult(const WindowRequest&)>;

// One synchronous recording. The transcriber must outlive the session.
class Session {
public:
    explicit Session(WindowTranscriber& engine, Options options = {});
    explicit Session(WindowRunner runner, Options options = {});
    ~Session();
    bool push(std::span<const float> mono_16khz);
    const Transcript& finish();
    Transcript take_result() &&;
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

Transcript transcribe_file(WindowTranscriber& engine, const std::filesystem::path& path,
                           Options options = {}, AudioOptions audio = {});
void write_midi(const std::filesystem::path& path, const Transcript& result, bool allow_partial = false);
} // namespace orpheus
