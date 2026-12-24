#include "check.hpp"
#include "orpheus/transcription.hpp"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>

using namespace orpheus;
using Kind = TimedEvent::Kind;
namespace {
constexpr auto s = sample_rate;
using Events = std::vector<TimedEvent>;

WindowResult ok(const WindowRequest& r, Events events = {}) {
    return {{}, 0, WindowStop::eos, true,
            {r.origin+r.requested.begin, r.origin+r.requested.end}, std::move(events)};
}

void scheduling() {
    std::vector<float> pcm(73*s+3);
    for (int i = 0; i < pcm.size(); ++i) pcm[i] = float((i%113)+1);
    for (auto policy : {Schedule::first_twenty, Schedule::centered}) {
        for (int n : {1, 10*s-1, 10*s, 10*s+1, 20*s-1, 20*s, 20*s+1, 25*s,
                      30*s-1, 30*s, 30*s+1, 73*s+3}) {
            for (int step : {7013, int(pcm.size())}) {
                std::int64_t cursor = 0;
                Session session([&](const WindowRequest& r) {
                    REQUIRE(r.origin + r.requested.begin == cursor);
                    REQUIRE(r.requested.end > r.requested.begin);
                    REQUIRE(r.pcm.size() == window_size);
                    for (int i = 0; i < window_size; ++i) {
                        const auto at = r.origin+i;
                        REQUIRE(r.pcm[i] == (at < 0 || at >= n ? 0 : pcm[at]));
                    }
                    cursor = r.origin + r.requested.end;
                    return ok(r);
                }, {.schedule = policy});
                for (int i = 0; i < n; i += step)
                    REQUIRE(session.push(std::span(pcm).subspan(i, std::min(n-i, step))));
                const auto& result = session.finish();
                REQUIRE(result.complete() && cursor == n);
                const int count = (n+10*s-1)/(10*s);
                REQUIRE(result.stats.calls == (policy == Schedule::centered ? count : std::max(1,count-1)));
                REQUIRE(&session.finish() == &result);
                expect_error<std::logic_error>([&] { session.push({}); });
            }
        }
    }
}

Transcript playing() {
    std::vector<float> pcm(61*s, 0.25f);
    Session session([](const WindowRequest& r) {
        if (!r.origin) return ok(r, {
            {Kind::note_on, 2*s, 61, 70}, {Kind::note_on, 2*s, 61, 70},
            {Kind::pedal_down, 4*s, -1, 0}, {Kind::note_on, 16*s, 60, 80},
            {Kind::note_on, 18*s, 62, 55}});
        if (r.origin == 10*s) {
            const std::vector<int> expected{66, 391, 0, 193, 1018, 408, 195, 1218, 403};
            REQUIRE(std::ranges::equal(r.prompt, expected));
            return ok(r, {{Kind::note_on, 20*s, 60, 90}, {Kind::note_end, 20*s, 60, 0},
                          {Kind::pedal_down, 21*s, -1, 0}, {Kind::note_on, 22*s, 60, 85},
                          {Kind::note_end, 23*s, 62, 0}, {Kind::note_end, 24*s, 62, 0}});
        }
        return ok(r);
    });
    REQUIRE(session.push(pcm));
    auto result = std::move(session).take_result();
    REQUIRE(result.complete() && result.stats.duplicates == 2 && result.stats.orphan_ends == 1);
    REQUIRE(result.events.size() == 12);
    const auto& e = result.events;
    REQUIRE(e[4].note_id == e[2].note_id && e[4].value.kind == Kind::note_end);
    REQUIRE(e[5].note_id != e[4].note_id && e[5].value.kind == Kind::note_on);
    REQUIRE(e[6].reason == Reason::retrigger && e[6].note_id == e[5].note_id);
    REQUIRE(e[9].reason == Reason::timeout && e[9].value.sample == 37*s);
    REQUIRE(e[11].value.kind == Kind::pedal_up && e[11].reason == Reason::eof);
    return result;
}

void failures() {
    const std::vector<float> pcm(45*s, 0.1f);
    // A padded final window loops with ten seconds of history and again
    // without history. The midpoint retry must preserve held state and time.
    Session tail([](const WindowRequest& r) {
        if (r.origin == 0) return ok(r);
        if (r.origin == 10*s)
            return ok(r, {{Kind::note_on,24*s,60,75}, {Kind::pedal_down,26*s,-1,0}});
        if (r.origin == 20*s || r.origin == 30*s)
            return WindowResult{{}, 0, WindowStop::repetition};
        REQUIRE(r.origin == 25*s && r.requested.begin == 5*s && r.requested.end == 9*s);
        REQUIRE(r.valid && r.valid->begin == 0 && r.valid->end == 9*s);
        REQUIRE(std::ranges::equal(r.prompt, std::vector<int>{65,0,390,518}));
        REQUIRE(r.pcm[9*s-1] != 0 && r.pcm[9*s] == 0);
        return ok(r, {{Kind::pedal_up,31*s,-1,0}, {Kind::note_end,32*s,60,0}});
    });
    REQUIRE(tail.push(std::span(pcm).first(34*s)));
    const auto& recovered = tail.finish();
    REQUIRE(recovered.complete() && recovered.stats.retries == 2);
    REQUIRE(recovered.events.size() == 4 && recovered.events.back().value.sample == 32*s);
    for (bool strict : {false, true}) {
        Session session([](const WindowRequest& r) {
            if (r.origin+r.requested.begin == 20*s) {
                WindowResult partial{};
                partial.stop = WindowStop::repetition;
                partial.events.push_back({Kind::pedal_down, 21*s, -1, 0});
                return partial;
            }
            if (r.origin+r.requested.begin == 30*s) {
                REQUIRE(r.origin == 30*s && r.requested.begin == 0);
                REQUIRE(r.prompt.size() == 1 && r.prompt[0] == 0);
            }
            return ok(r);
        }, {.strict = strict});
        REQUIRE(session.push(pcm) != strict);
        auto& result = session.finish();
        REQUIRE(!result.complete() && result.gaps.size() == 1 && result.stats.retries == 1);
        REQUIRE(result.events.empty() && result.gaps.front().partial.size() == 1);
        REQUIRE((result.gaps[0].interval == SampleRange{20*s,30*s}));
        REQUIRE(result.stats.calls == (strict ? 3 : 5));
        expect_error<std::invalid_argument>([&] { write_midi({}, result); });
    }
    Session retry([](const WindowRequest& r) {
        if (r.budget < 4096) return WindowResult{{}, 0, WindowStop::budget};
        return ok(r, {{Kind::note_on, 0, 64, 60}});
    }, {.budget = 1});
    REQUIRE(retry.push(std::span(pcm).first(s)));
    REQUIRE(retry.finish().complete() && retry.finish().events.size() == 2);
    REQUIRE(retry.finish().stats.retries == 1);

    Session dense([](const WindowRequest& r) {
        if (r.origin == 0) {
            WindowResult result = ok(r);
            for (int i = 0; i < 900; ++i)
                result.events.push_back({Kind::note_on, 10*s+i*160, 65, 70});
            return result;
        }
        REQUIRE(r.origin == 20*s && r.requested.begin == 0);
        REQUIRE(r.prompt.size() == 2 && r.prompt[0] == 70 && r.prompt[1] == 0);
        return ok(r);
    });
    REQUIRE(dense.push(std::span(pcm).first(25*s)));
    REQUIRE(dense.finish().complete() && dense.finish().stats.shortened_prompts == 1);

    Session invalid([](const WindowRequest&) { return WindowResult{{}, 0, WindowStop::nonfinite}; });
    REQUIRE(!invalid.push(pcm) && !invalid.finish().complete());
    Session failing([](const WindowRequest& r) {
        if (r.origin) throw std::runtime_error("device failure");
        return ok(r, {{Kind::note_on, 0, 64, 60}});
    });
    REQUIRE(!failing.push(pcm));
    REQUIRE(failing.finish().events.size() == 1 && failing.finish().error == "device failure");
    std::stop_source stop;
    stop.request_stop();
    Session cancelled([](const WindowRequest& r) { return ok(r); }, {.cancel = stop.get_token()});
    REQUIRE(!cancelled.push(pcm) && cancelled.finish().cancelled);
}

void silence() {
    std::vector<float> pcm(53*s);
    auto run = [](const WindowRequest& r) { return ok(r); };
    Session idle(run);
    REQUIRE(idle.push(pcm));
    REQUIRE(idle.finish().complete() && idle.finish().stats.calls == 0);
    pcm[1] = 1e-6f;
    Session soft(run);
    REQUIRE(soft.push(pcm));
    REQUIRE(soft.finish().stats.calls == 1);
    Session held([](const WindowRequest& r) {
        if (r.origin == 0) return ok(r, {{Kind::pedal_down, 0, -1, 0}, {Kind::note_on, 0, 62, 90}});
        return ok(r);
    }, {.silence_note_ms = 1500});
    REQUIRE(held.push(pcm));
    REQUIRE(held.finish().stats.calls == 5);
    REQUIRE(held.finish().events.at(2).reason == Reason::silence);
    REQUIRE(held.finish().events.at(3).reason == Reason::eof);
    // A real release exactly at the next window's left boundary beats repair.
    Session tie([](const WindowRequest& r) {
        if (r.origin == 0) return ok(r, {{Kind::note_on, 19*s, 62, 90}});
        return ok(r, {{Kind::note_end, 20*s, 62, 0}});
    }, {.silence_note_ms = 1000});
    REQUIRE(tie.push(std::span(pcm).first(25*s)));
    REQUIRE(tie.finish().events.at(1).reason == Reason::predicted);

    std::vector<float> background(45*s, 0.0001f);
    Session adaptive(run, {.silence = SilenceMode::adaptive});
    for (std::size_t pos = 0; pos < background.size(); pos += 937)
        REQUIRE(adaptive.push(std::span(background).subspan(pos, std::min<std::size_t>(937, background.size()-pos))));
    REQUIRE(adaptive.finish().stats.calls == 1 && adaptive.finish().stats.skipped == 3);
    background[36*s] = 0.01f;
    Session wake(run, {.silence = SilenceMode::adaptive});
    REQUIRE(wake.push(background));
    REQUIRE(wake.finish().stats.calls == 4);
    // A tiny filter tail is audible to the exact-zero check in the history.
    // Once a retry discards that history, its entire input is digital zero.
    std::vector<float> tail(82*s);
    tail[40*s+2] = 1e-7f;
    auto repeated = [](const WindowRequest& r) {
        if (r.origin >= 40*s) return WindowResult{{}, 0, WindowStop::repetition};
        return ok(r);
    };
    Session padded(repeated);
    REQUIRE(padded.push(tail));
    REQUIRE(padded.finish().complete() && padded.finish().stats.retries == 0);
    tail[59*s] = 1e-7f;
    Session music(repeated);
    REQUIRE(music.push(tail));
    REQUIRE(!music.finish().complete() && music.finish().stats.retries > 0);
    Session empty(run);
    REQUIRE(!empty.finish().complete());
    Session nan(run);
    pcm.front() = std::numeric_limits<float>::quiet_NaN();
    REQUIRE(!nan.push(pcm) && !nan.finish().complete());
}
} // namespace

int main() try {
    scheduling();
    playing();
    failures();
    silence();
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
