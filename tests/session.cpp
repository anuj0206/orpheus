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
    for (bool strict : {false, true}) {
        Session session([](const WindowRequest& r) {
            if (r.origin+r.requested.begin == 20*s) {
                WindowResult partial{};
                partial.stop = WindowStop::repetition;
                partial.events.push_back({Kind::pedal_down, 21*s, -1, 0});
                return partial;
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
