#include "orpheus/window.hpp"
#include <nlohmann/json.hpp>
#include <iostream>

namespace {
const char* label(orpheus::TimedEvent::Kind kind) {
    using Kind = orpheus::TimedEvent::Kind;
    switch (kind) {
        case Kind::note_on: return "note_on";
        case Kind::note_end: return "note_end";
        case Kind::pedal_down: return "pedal_down";
        case Kind::pedal_up: return "pedal_up";
    }
    throw std::logic_error("unknown event kind");
}
}

int main(int argc, char** argv) try {
    using namespace orpheus;
    using nlohmann::json;
    if (argc != 3) throw std::invalid_argument("usage: orpheus-window PREPARED_MODEL MONO_16KHZ.wav");
    const auto pcm = read_window_wav(argv[2]);
    WindowTranscriber engine(argv[1]);
    const auto result = engine.transcribe({pcm});
    json events = json::array();
    for (const auto& e : result.events) {
        json event{{"kind", label(e.kind)}, {"sample", e.sample}, {"time_ms", e.sample * 1000 / sample_rate}};
        if (e.pitch >= 0) event["pitch"] = e.pitch;
        if (e.kind == TimedEvent::Kind::note_on) event["velocity"] = e.velocity;
        events.push_back(std::move(event));
    }
    std::cout << json{{"sample_rate", sample_rate}, {"input_samples", pcm.size()},
                      {"covered_samples", {result.covered.begin, result.covered.end}},
                      {"stop", stop_name(result.stop)}, {"complete", result.complete},
                      {"complete_tokens", result.complete_tokens}, {"tokens", result.tokens},
                      {"events", std::move(events)}}.dump() << '\n';
    return result.complete ? 0 : 2;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
