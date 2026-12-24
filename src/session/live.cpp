#include "session/live.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace orpheus::live {
using offline::stride;
Preview::Preview(WindowRunner runner, Publish callback, int ms)
    : run(std::move(runner)), publish(std::move(callback)), lookahead(0),
      timeline(output, options) {
    if (!run || !publish || ms < 0 || ms > 2000)
        throw std::invalid_argument("expected a live runner and 0 to 2000 ms of lookahead");
    lookahead = ms * (sample_rate/1000);
    options.silence_note_ms = 400;
    options.silence_pedal_ms = 700;
}

void Preview::push(std::span<const float> pcm) {
    if (finished) throw std::logic_error("preview already finished");
    while (!pcm.empty()) {
        // A late worker catches up in a single contiguous interval. Bound the
        // size of each catch-up so the decoder always has space for its tail.
        const auto n = std::min<std::size_t>(pcm.size(), sample_rate/2);
        const auto part = pcm.first(n);
        if (!std::ranges::all_of(part, [](float x) { return std::isfinite(x); }))
            throw std::invalid_argument("nonfinite live input");
        std::copy(part.begin(), part.end(), window.begin()+stride+(total-cursor));
        total += n;
        pcm = pcm.subspan(n);
        const auto ready = total - lookahead;
        if (ready >= cursor + step) process(ready / step * step, false);
    }
}

void Preview::process(Sample end, bool final) {
    using Clock = std::chrono::steady_clock;
    const auto count = end-cursor;
    const Sample origin = cursor-stride;
    const auto used = stride+total-cursor;
    const auto owned = std::span<const float>(window).subspan(stride, count);
    float peak = 0;
    for (float x : owned) peak = std::max(peak, std::abs(x));
    // Advance held notes/pedal before retiring old events. Timestamps are
    // relative to the new origin, even when that origin predates sample zero.
    auto prompt = timeline.prompt(origin, cursor, false);
    timeline.discard_past();
    const auto first = output.events.size();
    WindowResult result{};
    double ms = 0;
    if (count && (!timeline.idle() || std::any_of(window.begin(), window.begin()+used,
                                                   [](float x) { return x != 0; }))) {
        const bool shorten = prompt.size() > 4095-128;
        if (shorten) prompt = timeline.prompt(origin, cursor, true);
        const auto left = shorten ? cursor : origin;
        WindowRequest request{.pcm = std::span<const float>(window).subspan(shorten ? stride : 0),
                              .prompt = prompt, .origin = left,
                              .valid = SampleRange{std::max<Sample>(0,-left), total-left},
                              .requested = {cursor-left, end-left}};
        const auto start = Clock::now();
        result = run(request);
        ms = std::chrono::duration<double, std::milli>(Clock::now()-start).count();
        if (result.stop == WindowStop::nonfinite || result.stop == WindowStop::cancelled)
            throw std::runtime_error("live inference failed");
    }
    timeline.accept(result, origin, {cursor,end}, owned);
    if (final) timeline.close(end, Reason::eof);
    publish({cursor, end, total, std::span<const Event>(output.events).subspan(first),
             peak, ms, final, result.stop == WindowStop::repetition || result.stop == WindowStop::context});

    // At the next update, the cursor is again at exactly ten seconds. Startup
    // has a zero-filled left context and the unused future stays zero-filled.
    if (!final) {
        std::memmove(window.data(), window.data()+count, (used-count)*sizeof(float));
        std::fill(window.begin()+used-count, window.begin()+used, 0.f);
    }
    cursor = end;
}

void Preview::finish() {
    if (finished) return;
    finished = true;
    process(total, true);
}
} // namespace orpheus::live
