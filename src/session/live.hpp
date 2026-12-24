#pragma once
#include "session/timeline.hpp"

namespace orpheus::live {
inline constexpr int step = sample_rate / 20;
using Sample = std::int64_t;

struct Update {
    Sample begin, end, received;
    std::span<const Event> events; // new provisional events, valid only in the callback
    float peak;
    double inference_ms;
    bool final;
    bool truncated;
};
using Publish = std::function<void(const Update&)>;

// This session consumes contiguous mono PCM on the inference thread. The audio
// callback writes to a separate queue. Nothing here runs on the device thread.
class Preview {
public:
    Preview(WindowRunner run, Publish publish, int lookahead_ms);
    Preview(const Preview&) = delete;
    Preview& operator=(const Preview&) = delete;
    void push(std::span<const float> pcm);
    void finish();
    Sample received() const { return total; }
private:
    WindowRunner run;
    Publish publish;
    int lookahead;
    Sample cursor{}, total{};
    bool finished{};
    Options options;
    Transcript output;
    offline::Timeline timeline;
    std::vector<float> window = std::vector<float>(window_size);
    void process(Sample end, bool final);
};

// Load and prime one decoder before starting the capture clock.
WindowRunner preview_decoder(const std::filesystem::path& model);
} // namespace orpheus::live
