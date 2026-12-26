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
    auto staff_rows = [](const terminal::Display& display) {
        const auto page = display.render({90,24});
        std::vector<std::size_t> rows;
        for (std::size_t i=0; i<page.size(); ++i)
            if (page[i].find("─")!=std::string::npos) rows.push_back(i);
        return rows;
    };
    ui.state = terminal::State::review;
    REQUIRE(staff_rows(ui).size()==5);
    REQUIRE(screen().find("No notes detected")!=std::string::npos);
    ui.state = terminal::State::recording;
    ui.update({});
    const auto listening = staff_rows(ui);
    REQUIRE(listening.size()==5);
    REQUIRE(screen().find("Listening for notes")!=std::string::npos);
    auto pedal_only = ui;
    pedal_only.event({{Kind::pedal_down,0,-1,0},1,0,Reason::predicted});
    REQUIRE(staff_rows(pedal_only)==listening);
    ui.update({0,step,3*step,std::span(events).first(2),0.5f,28.0,false,false});
    REQUIRE(staff_rows(ui)==listening);
    const auto captured = screen();
    const auto initial = ui.coalesced;
    ui.update({step,4*step,6*step,std::span(events).last(2),0.25f,30.0,false,false});
    REQUIRE(initial == 0 && ui.updates == 2 && ui.coalesced == 2);
    REQUIRE(ui.notes == 1 && !ui.pedal && ui.velocity[60] < 0);
    REQUIRE(staff_rows(ui)==listening);
    REQUIRE(captured.find("C4") != std::string::npos);
    REQUIRE(captured.find("DOWN") != std::string::npos);
    REQUIRE(captured.find("held") != std::string::npos);
    REQUIRE(captured.find("-6 dBFS") != std::string::npos);
    REQUIRE(ui.score.history.size() == 3 && ui.score.history[1].end == left);
    ui.state = terminal::State::review;
    REQUIRE(screen().find("Save MIDI") != std::string::npos);
    REQUIRE(screen().find("C4") != std::string::npos);
    REQUIRE(screen().find("held") == std::string::npos);
    for (int i=0;i<150;++i) ui.event({{Kind::note_on, left+i*step, 61, 80}, 7, 9, Reason::predicted});
    REQUIRE(screen().find("C#4") != std::string::npos);
    ui.navigate(terminal::Key::home,{});
    REQUIRE(screen().find("C4") != std::string::npos);
    ui.navigate(terminal::Key::newer,{});
    REQUIRE(ui.score.anchor == 1);
    ui.navigate(terminal::Key::page_next,{});
    REQUIRE(ui.score.anchor == 1+ui.columns(79));
    ui.navigate(terminal::Key::page_back,{});
    REQUIRE(ui.score.anchor == 1);
    // Keep the same page even as new events arrive. All attacks are accessible.
    ui.state = terminal::State::recording;
    ui.event({{Kind::note_on,left+156*step,88,71},200,150,Reason::predicted});
    REQUIRE(ui.score.history.size()==154 && ui.score.first(5)==1);
    ui.state = terminal::State::review;
    ui.navigate(terminal::Key::end,{});
    REQUIRE(!ui.score.anchor && screen().find("E6")!=std::string::npos);
    ui.navigate(terminal::Key::older,{});
    REQUIRE(ui.score.first(5) == 148);
    for (auto size : {terminal::Size{24,7}, {39,10}, {52,16}, {80,24}, {120,36}}) {
        REQUIRE(!screen(size).empty());
        REQUIRE(terminal::intro(size,20).size() == size.height);
    }

    // Start a chord just before a 50 ms update boundary and finish it in
    // the next callback. An intervening pedal change stays independently visible.
    ui = terminal::Display(true,100,"Replay");
    ui.state = terminal::State::recording;
    ui.interactive = true;
    const Event start[]{{{Kind::note_on,640,60,90},1,1,Reason::predicted}};
    const Event rest[]{{{Kind::pedal_down,800,-1,0},2,0,Reason::predicted},
                       {{Kind::note_on,960,64,65},3,2,Reason::predicted},
                       {{Kind::note_on,1440,67,85},4,3,Reason::predicted}};
    ui.update({0,step,3*step,start,0.5f,21.0,false,false});
    ui.update({step,2*step,4*step,rest,0.5f,21.0,false,false});
    REQUIRE(ui.notes==3 && ui.score.count()==2 && ui.score.history.size()==4);
    REQUIRE(ui.score.grouped.front().chord=="C major");
    REQUIRE(ui.score.sounding_chord()=="C major");
    REQUIRE(screen().find("C major")!=std::string::npos);
    REQUIRE(screen().find("Pedal")!=std::string::npos);
    ui.event({{Kind::note_end,3200,60,0},5,1,Reason::predicted});
    REQUIRE(ui.score.history.front().end==3200 && ui.score.history.back().held());
    REQUIRE(ui.score.sounding_chord().empty());
    ui.navigate(terminal::Key::chords,{});
    REQUIRE(ui.score.count()==4 && screen().find("C major")==std::string::npos);
    ui.navigate(terminal::Key::chords,{});
    REQUIRE(ui.score.count()==2 && ui.score.history.front().end==3200);
    ui.event({{Kind::note_on,4800,72,90},6,4,Reason::predicted});
    const auto page = ui.render({90,24});
    const auto music = std::ranges::find_if(page,[](const auto& row) {
        return row.find("MUSIC")!=std::string::npos;
    });
    REQUIRE(music!=page.end());
    REQUIRE(music->find("C major")<music->find("Pedal") && music->find("Pedal")<music->find("C5"));
    REQUIRE(music->find("C5")!=std::string::npos);
    REQUIRE(staff_rows(ui)==listening);
    REQUIRE(std::ranges::count_if(page,[](const auto& row) {
        return row.find("─")<row.find("●") && row.rfind("─")>row.find("━") &&
               row.find("━")!=std::string::npos;
    })==4);
    for (const auto& row : page) REQUIRE(row.find("\033[2K")==std::string::npos);
    REQUIRE(screen().find("██")!=std::string::npos);

    auto group = [](std::initializer_list<int> notes, Sample spacing=160) {
        terminal::Score score;
        Sample at = 0;
        for (int n : notes) {
            score.add({at,-1,n,80,1});
            at += spacing;
        }
        return score;
    };
    REQUIRE(group({57,60,64,69}).column(0).chord=="A minor");
    REQUIRE(group({52,55,60}).column(0).chord=="C/E");
    REQUIRE(group({55,59,62,65}).column(0).chord=="G7");
    REQUIRE(group({60,64,67},480).count()==1);
    REQUIRE(group({60,64,67},640).count()==3);
    REQUIRE(group({60,60,60}).count()==3);
    REQUIRE(group({60,61,62}).count()==3);
    auto separated = group({60,64});
    separated.end(60,1,240);
    separated.add({320,-1,67,85,2});
    REQUIRE(separated.count()==3);
    auto extended = group({60,64,67,70});
    REQUIRE(extended.count()==1 && extended.column(0).chord=="C7");
    extended.add({800,-1,61,80,5});
    REQUIRE(extended.count()==5);
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
