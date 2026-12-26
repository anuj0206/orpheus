#include "check.hpp"
#include "session/live.hpp"
#include "../tools/live_display.hpp"
#include <algorithm>
#include <iostream>
#include <limits>

using namespace orpheus;
using live::step;
using Kind = TimedEvent::Kind;
using Sample = std::int64_t;

int main() try {
    constexpr Sample history = 10*sample_rate;
    const auto level = [](Sample i) { return float(i%32767+1) / 32768; };
    Sample left = 0;
    int calls = 0, closed = 0;
    std::vector<Event> events;
    live::Preview stream([&](const WindowRequest& w) {
        REQUIRE(w.requested.begin == history);
        REQUIRE(w.origin == left-history);
        REQUIRE(w.pcm.size() == window_size);
        REQUIRE(w.valid && w.valid->begin == std::max<Sample>(0,-w.origin));
        REQUIRE(w.pcm[history] == level(left));
        REQUIRE(w.pcm[w.valid->end-1] == level(w.origin+w.valid->end-1));
        REQUIRE(w.pcm[w.valid->end] == 0 && w.pcm.back() == 0);
        if (w.origin < 0) REQUIRE(w.pcm[0] == 0);
        else REQUIRE(w.pcm[0] == level(w.origin));
        WindowResult out{};
        out.stop = WindowStop::budget;
        out.events.push_back({Kind::note_on,left-1,10,90});
        out.events.push_back({Kind::note_on,w.origin+w.requested.end,11,100});
        if (!calls) {
            REQUIRE(w.prompt.size() == 1 && w.prompt[0] == 0);
            out.events.push_back({Kind::note_on,0,60,75});
            out.events.push_back({Kind::note_on,0,60,75});
            out.events.push_back({Kind::pedal_down,0,-1,0});
        } else if (calls == 1) {
            const std::vector<int> expected{0,390,1413,193,1413,407};
            REQUIRE(std::ranges::equal(w.prompt, expected));
        } else if (w.origin > 0) {
            const std::vector<int> held{65,391,0};
            REQUIRE(std::ranges::equal(w.prompt, held));
        }
        ++calls;
        return out;
    }, [&](const live::Update& u) {
        REQUIRE(u.begin == left);
        if (!u.final) REQUIRE(u.received-u.end == 2*step);
        else ++closed;
        events.insert(events.end(), u.events.begin(), u.events.end());
        left = u.end;
    }, 100);
    std::vector<float> data(12*sample_rate+123);
    for (Sample i = 0; i < data.size(); ++i) data[i] = level(i);
    for (int i = 0; i < 240; ++i) {
        stream.push(std::span(data).subspan(i*step, step));
        if (i == 1) REQUIRE(calls == 0);
        if (i == 2) REQUIRE(calls == 1);
    }
    stream.push(std::span(data).last(123));
    stream.finish();
    stream.finish();
    REQUIRE(closed == 1 && left == data.size() && calls == 239);
    REQUIRE(events.size() == 4 && events[0].value.kind == Kind::pedal_down);
    REQUIRE(events[1].value.kind == Kind::note_on && events[2].value.kind == Kind::pedal_up);
    REQUIRE(events[3].value.kind == Kind::note_end && events[3].value.sample == left);
    REQUIRE(events[1].note_id == events[3].note_id && events[3].id == 4);
    expect_error<std::logic_error>([&] { stream.push(data); });

    Sample covered = 0;
    int updates = 0;
    live::Preview quiet([](const WindowRequest&) -> WindowResult {
        throw std::runtime_error("silent input reached GPU");
    }, [&](const live::Update& u) {
        REQUIRE(u.begin == covered && u.events.empty());
        covered = u.end;
        ++updates;
    }, 0);
    std::vector<float> silence(3*sample_rate+15);
    quiet.push(silence);
    const float nan[]{std::numeric_limits<float>::quiet_NaN()};
    expect_error<std::invalid_argument>([&] { quiet.push(nan); });
    quiet.finish();
    REQUIRE(covered == silence.size() && updates == 7);

    // The first dashboard draw has no audio and must not count as an update.
    terminal::Display ui(true, 100, "Replay");
    ui.interactive = true;
    auto screen = [&](terminal::Size size = {}) {
        std::string text;
        const auto lines = ui.render(size);
        REQUIRE(lines.size() == size.height);
        for (const auto& line : lines) text += line+'\n';
        return text;
    };
    REQUIRE(screen().find("READY") != std::string::npos);
    ui.state = terminal::State::recording;
    ui.update({});
    ui.update({0,step,3*step,std::span(events).first(2),0.5f,28.0,false,false});
    const auto captured = screen();
    const auto initial = ui.coalesced;
    ui.update({step,4*step,6*step,std::span(events).last(2),0.25f,30.0,false,false});
    REQUIRE(initial == 0 && ui.updates == 2 && ui.coalesced == 2);
    REQUIRE(ui.notes == 1 && !ui.pedal && ui.velocity[60] < 0);
    REQUIRE(captured.find("C4") != std::string::npos);
    REQUIRE(captured.find("DOWN") != std::string::npos);
    REQUIRE(captured.find("held") != std::string::npos);
    REQUIRE(captured.find("-6 dBFS") != std::string::npos);
    REQUIRE(ui.history.size() == 3 && ui.history[1].end == left);
    ui.state = terminal::State::review;
    REQUIRE(screen().find("Save MIDI") != std::string::npos);
    REQUIRE(screen().find("C4") != std::string::npos);
    REQUIRE(screen().find("held") == std::string::npos);
    for (int i=0;i<150;++i) ui.event({{Kind::note_on, left+i*step, 61, 80}, 7, 9, Reason::predicted});
    REQUIRE(screen().find("C#4") != std::string::npos);
    ui.navigate(terminal::Key::home,{});
    REQUIRE(screen().find("C4") != std::string::npos);
    ui.navigate(terminal::Key::down,{});
    REQUIRE(ui.scroll == int(ui.history.size())-ui.visible_rows({})-1);
    ui.navigate(terminal::Key::end,{});
    REQUIRE(ui.scroll == 0);
    for (auto size : {terminal::Size{24,7}, {39,10}, {52,16}, {80,24}, {120,36}}) {
        REQUIRE(!screen(size).empty());
        REQUIRE(terminal::intro(size,20).size() == size.height);
    }
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
