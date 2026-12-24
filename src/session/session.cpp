#include "session/timeline.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <stdexcept>

namespace orpheus {
namespace offline {
using Clock = std::chrono::steady_clock;
double elapsed(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

struct Activity {
    int count{};
    double power{}, floor = 1e-5, peak{};
    Sample last_exact = -1, last_fixed = -1, last_adaptive = -1;

    void observe(std::span<const float> data, Sample at) {
        for (double x : data) {
            if (x != 0) last_exact = at;
            power += x*x;
            peak = std::max(peak, std::abs(x));
            if (++count == tick) {
                const double rms = std::sqrt(power / tick);
                // Conservative startup. Only update from low-energy frames.
                if (rms > 0.0003 || peak > 0.001) last_fixed = at;
                const bool quiet = rms < 0.001 && peak < 0.003;
                if (!quiet || at < sample_rate || rms > floor*2.5 || peak > floor*7)
                    last_adaptive = at;
                if (quiet && (at < sample_rate || rms <= floor*2.5))
                    floor += (std::max(rms, 1e-6) - floor) * (rms < floor ? 0.1 : 0.02);
                count = 0;
                peak = power = 0;
            }
            ++at;
        }
    }
};

// The mirrored ring makes every 30 s request contiguous, including when the
// centered schedule starts in the zero-filled region before sample zero.
class AudioHistory {
    std::vector<float> ring = std::vector<float>(2 * window_size);
public:
    void write(Sample at, std::span<const float> input) {
        while (!input.empty()) {
            const auto pos = std::size_t(at % window_size);
            const auto size = std::min(input.size(), window_size - pos);
            std::copy_n(input.data(), size, ring.data() + pos);
            std::copy_n(input.data(), size, ring.data() + pos + window_size);
            input = input.subspan(size);
            at += Sample(size);
        }
    }
    std::span<const float> window(Sample origin) const {
        const auto start = (origin % window_size + window_size) % window_size;
        return {ring.data() + start, window_size};
    }
};

struct Scheduler {
    Sample origin, cursor{};
    explicit Scheduler(Schedule s) : origin(s == Schedule::first_twenty ? 0 : -stride) {}
    Sample due() const { return origin + window_size; }
    SampleRange interval(Sample received) const {
        return {cursor, std::min(received, origin + output_limit)};
    }
    void advance(Sample end) { cursor = end; origin += stride; }
};
} // namespace offline

using namespace offline;
struct Session::Impl {
    WindowRunner run;
    Options opt;
    Transcript out;
    Timeline timeline;
    Scheduler scheduler;
    AudioHistory history;
    Activity activity;
    bool halted{}, finished{}, unresolved{};

    Impl(WindowRunner runner, Options options) : run(std::move(runner)), opt(std::move(options)),
        timeline(out, opt), scheduler(opt.schedule) {
        if (!run || opt.budget < 1 || opt.budget > 4096 || opt.timeout_ms <= 0 ||
            opt.silence_note_ms < 0 || opt.silence_pedal_ms < 0)
            throw std::invalid_argument("invalid session options");
    }

    bool stopped() {
        if (opt.cancel.stop_requested()) out.cancelled = halted = true;
        return halted;
    }

    bool skip(Sample left) {
        // Failed intervals are recorded as gaps. Their diagnostic events are
        // never pending work for a later interval.
        if (!timeline.idle()) return false;
        const bool exact = activity.last_exact < left;
        const bool adaptive = !activity.count && activity.last_adaptive < left;
        if (!exact && adaptive) ++out.stats.adaptive_candidates;
        return opt.silence != SilenceMode::off && (exact ||
            (opt.silence == SilenceMode::adaptive && adaptive) ||
            (opt.silence == SilenceMode::fixed && !activity.count && activity.last_fixed < left));
    }

    WindowResult launch(const WindowRequest& request) {
        ++out.stats.calls;
        const auto begin = Clock::now();
        auto result = run(request);
        out.stats.inference_ms += elapsed(begin);
        if (opt.trace) opt.trace(request, result);
        return result;
    }

    void process() {
        const auto range = scheduler.interval(out.samples);
        const auto origin = scheduler.origin;
        const auto local = SampleRange{range.begin-origin, range.end-origin};
        const auto valid = SampleRange{std::max<Sample>(0, -origin),
                                       std::min<Sample>(window_size, out.samples-origin)};
        const auto pcm = history.window(origin);
        const auto owned = pcm.subspan(local.begin, local.end-local.begin);
        ++out.stats.intervals;
        if (skip(origin + valid.begin)) {
            ++out.stats.skipped;
            timeline.accept({}, origin, range, owned);
        } else {
            WindowRequest request{pcm, {}, origin, valid, local, opt.budget, opt.cancel};
            std::vector<int> ids;
            auto build = [&](bool shorten) {
                const auto start = Clock::now();
                ids = timeline.prompt(origin, range.begin, shorten);
                if (shorten) {
                    ++out.stats.shortened_prompts;
                    // Move time zero to the uncommitted interval. The window
                    // interface pads the shorter view on the right.
                    request.origin = range.begin;
                    request.pcm = pcm.subspan(local.begin);
                    request.requested = {0, range.end-range.begin};
                    request.valid = SampleRange{0, valid.end-local.begin};
                }
                request.prompt = ids;
                out.stats.prompt_ms += elapsed(start);
            };
            // Never ask the decoder to treat a failed interval as a known
            // ten seconds of empty history.
            build(unresolved);
            if (ids.size() >= 4095) build(true);
            auto result = launch(request);
            auto actual_origin = request.origin;
            auto fatal = [&](WindowStop stop) {
                if (stop == WindowStop::cancelled) out.cancelled = halted = true;
                if (stop == WindowStop::nonfinite) {
                    out.error = "nonfinite decoder output";
                    halted = true;
                }
                return stopped();
            };
            if (fatal(result.stop)) return;
            if (!result.complete) {
                bool changed = false;
                if (result.stop == WindowStop::budget && request.budget < 4096) {
                    request.budget = 4096;
                    changed = true;
                } else if (request.origin < range.begin) {
                    build(true);
                    changed = true;
                } else if (request.valid->end > request.requested.end &&
                           result.stop != WindowStop::context) {
                    request.pcm = request.pcm.first(request.requested.end);
                    request.valid->end = request.requested.end;
                    changed = true;
                }
                if (changed && result.stop == WindowStop::repetition &&
                    request.origin == range.begin && opt.silence != SilenceMode::off &&
                    activity.last_exact < request.origin && timeline.idle()) {
                    // The original window can contain a filter tail in its
                    // history. Recheck the entire realigned input before
                    // retrying a decoder known to loop on digital zero.
                    ++out.stats.skipped;
                    result = {{}, 0, WindowStop::eos, true, range, {}};
                    actual_origin = request.origin;
                } else if (changed) {
                    ++out.stats.retries;
                    auto retry = launch(request);
                    if (fatal(retry.stop)) return;
                    if (retry.complete || retry.covered.end > result.covered.end) {
                        actual_origin = request.origin;
                        result = std::move(retry);
                    }
                }
            }
            // At EOF both the full history and a cold restart can loop on
            // room noise. Retain half the history and rebase the prompt and
            // audio together. Never infer silence from a failed decode.
            if (!result.complete && result.stop == WindowStop::repetition &&
                finished && range.end == out.samples && local.begin == stride &&
                range.begin >= stride && !unresolved && opt.prompt == PromptMode::timeline) {
                const auto left = range.begin - stride/2;
                const auto start = Clock::now();
                ids = timeline.prompt(left, range.begin, false);
                out.stats.prompt_ms += elapsed(start);
                if (ids.size() < 4095) {
                    const SampleRange tail{stride/2, range.end-left};
                    ++out.stats.retries;
                    auto retry = launch({pcm.subspan(left-origin), ids, left,
                                         SampleRange{0, tail.end}, tail, 4096, opt.cancel});
                    if (fatal(retry.stop)) return;
                    if (retry.complete || retry.covered.end > result.covered.end) {
                        actual_origin = left;
                        result = std::move(retry);
                    }
                }
            }
            if (result.complete && result.covered == range) {
                timeline.accept(result, actual_origin, range, owned);
                unresolved = false;
            } else {
                out.gaps.push_back({range, result.stop, std::move(result.events)});
                timeline.close(range.begin, Reason::gap);
                unresolved = true;
                halted = opt.strict;
            }
        }
        scheduler.advance(range.end);
        if (opt.progress) opt.progress(range.end, out.stats);
    }

    bool push(std::span<const float> data) {
        if (stopped()) return false;
        if (std::any_of(data.begin(), data.end(), [](float x) { return !std::isfinite(x); }))
            throw std::invalid_argument("nonfinite PCM");
        while (!data.empty() && !stopped()) {
            const auto n = std::min(data.size(), std::size_t(scheduler.due() - out.samples));
            history.write(out.samples, data.first(n));
            activity.observe(data.first(n), out.samples);
            out.samples += Sample(n);
            data = data.subspan(n);
            if (out.samples == scheduler.due()) process();
        }
        return !halted;
    }

    void finish() {
        if (finished) return;
        finished = true;
        if (stopped()) return;
        if (!out.samples) throw std::invalid_argument("empty recording");
        Sample padded = out.samples;
        constexpr std::array<float, 4096> zero{};
        while (scheduler.cursor < out.samples && !stopped()) {
            while (padded < scheduler.due()) {
                const auto n = std::min<Sample>(scheduler.due() - padded, zero.size());
                history.write(padded, std::span(zero).first(n));
                padded += n;
            }
            process();
        }
        if (!stopped()) timeline.close(out.samples, Reason::eof);
    }
};

Session::Session(WindowTranscriber& engine, Options options) :
    Session([&engine](const WindowRequest& r) { return engine.transcribe(r); }, std::move(options)) {}
Session::Session(WindowRunner runner, Options options)
    : impl_(std::make_unique<Impl>(std::move(runner), std::move(options))) {}
Session::~Session() = default;

bool Session::push(std::span<const float> data) {
    if (impl_->finished) throw std::logic_error("session is already finished");
    try { return impl_->push(data); }
    catch (const std::exception& e) {
        impl_->out.error = e.what();
        impl_->halted = true;
        return false;
    }
}
const Transcript& Session::finish() {
    try { impl_->finish(); }
    catch (const std::exception& e) { impl_->out.error = e.what(); }
    return impl_->out;
}
Transcript Session::take_result() && {
    finish();
    return std::move(impl_->out);
}

Transcript transcribe_file(WindowTranscriber& engine, const std::filesystem::path& path,
                           Options options, AudioOptions audio) {
    Session session(engine, std::move(options));
    read_audio(path, audio, [&](auto chunk) { return session.push(chunk); });
    return std::move(session).take_result();
}
} // namespace orpheus
