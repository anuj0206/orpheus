#include "inference/window.hpp"
#include "ops/audio.hpp"
#include <algorithm>
#include <limits>

namespace orpheus {
const char* stop_name(WindowStop reason) { return inference::name(reason); }

namespace inference {
SampleRange output_range(const WindowRequest& request) {
    static_assert(window_size == ops::window_samples && output_limit == (boundary - 418) * 160);
    if (request.pcm.empty() || request.pcm.size() > window_size)
        throw std::invalid_argument("expected 1 to 480000 PCM samples");
    const auto count = std::int64_t(request.pcm.size());
    auto valid = request.valid.value_or(SampleRange{0, count});
    auto wanted = request.requested;
    if (valid.begin < 0 || valid.end < valid.begin || valid.end > count ||
        wanted.begin < 0 || wanted.end < wanted.begin || wanted.end > window_size)
        throw std::invalid_argument("invalid window sample range");
    auto end = std::min({wanted.end, valid.end, std::int64_t(output_limit)});
    auto begin = std::min(end, std::max(valid.begin, wanted.begin));
    if (request.origin > (std::numeric_limits<std::int64_t>::max)() - end)
        throw std::overflow_error("absolute sample index overflow");
    return {begin, end};
}

WindowResult window_result(Result result, SampleRange range, std::int64_t origin) {
    const auto events = parse_events(std::span(result.tokens).first(result.complete));
    const auto stop = result.stop;
    const bool complete = (stop == Stop::window || stop == Stop::eos) &&
        result.complete + (stop == Stop::eos) == result.tokens.size();
    WindowResult output{std::move(result.tokens), result.complete, stop, complete,
                        {origin + range.begin, origin + range.begin}, {}};
    if (complete) output.covered.end = origin + range.end;
    for (const auto& event : events) {
        const auto offset = std::int64_t(event.time_ms) * (sample_rate / 1000);
        if (offset < range.begin || offset >= range.end) continue;
        output.events.push_back({event.kind, origin + offset, event.pitch, event.velocity});
        if (!complete) output.covered.end = std::max(output.covered.end, origin + offset + 1);
    }
    return output;
}
} // namespace inference

struct WindowTranscriber::Impl {
    inference::Decoder decoder;
    std::vector<float> padded = std::vector<float>(window_size);
    explicit Impl(const std::filesystem::path& path)
        : decoder(std::make_shared<Model>(Model::load(path)),
                  inference::DecoderOptions::offline_window(device_profile())) {}
};

WindowTranscriber::WindowTranscriber(const std::filesystem::path& path)
    : impl_(std::make_unique<Impl>(path)) {}
WindowTranscriber::~WindowTranscriber() = default;

WindowResult WindowTranscriber::transcribe(const WindowRequest& request) {
    const auto range = inference::output_range(request);
    const int bos[] = {0};
    auto prompt = request.prompt.empty() ? std::span<const int>(bos) : request.prompt;
    auto r = inference::Request::bulk({}, prompt, inference::Workload::offline);
    r.cancel = request.cancel;
    r.budget = request.budget;
    auto pcm = request.pcm;
    if (pcm.size() < window_size) {
        auto& buffer = impl_->padded;
        auto tail = std::copy(pcm.begin(), pcm.end(), buffer.begin());
        std::fill(tail, buffer.end(), 0.f);
        pcm = buffer;
    }
    return inference::window_result(impl_->decoder.generate_audio(r, pcm), range, request.origin);
}
} // namespace orpheus
