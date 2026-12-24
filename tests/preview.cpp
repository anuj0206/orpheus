#include "check.hpp"
#include "decoder_fixture.hpp"
#include <algorithm>
#include <iostream>

using namespace orpheus;
using namespace orpheus::inference;
using Kind = WindowEvent::Kind;
using Snapshot = std::vector<WindowEvent>;

int main(int argc, char** argv) try {
    REQUIRE(argc == 3);
    Decoder decoder(std::make_shared<Model>(Model::load(argv[1])));
    SafeFile file(argv[2]);
    const auto encoder = fixture::read<float>(file, "encoder", {1500, 768});
    const auto prompt = fixture::ids(file, "prompt");
    const auto offline = Request::bulk(encoder, prompt, Workload::offline);
    REQUIRE(!offline.on_preview);
    const auto reference = decoder.generate(offline);
    REQUIRE(reference.stop == Stop::eos && reference.complete > 0);

    std::vector<Snapshot> updates;
    auto live = Request::live(encoder, prompt, [&](std::span<const WindowEvent> events) {
        updates.emplace_back(events.begin(), events.end());
    });
    // Independent round trip from the final snapshot to the offline usable IDs.
    for (int poll : poll_intervals) {
        live.poll = poll;
        updates.clear();
        const auto result = decoder.generate(live);
        fixture::matching(reference, result);
        REQUIRE(!updates.empty() && updates.size() <= result.polls);
        Snapshot previous;
        for (const auto& snapshot : updates) {
            REQUIRE(snapshot.size() > previous.size());
            REQUIRE(std::equal(previous.begin(), previous.end(), snapshot.begin()));
            previous = snapshot;
        }
        std::vector<int> tokens;
        for (auto e : updates.back()) {
            REQUIRE(e.time_ms % 10 == 0);
            switch (e.kind) {
                case Kind::note_on: tokens.push_back(133 + e.pitch); break;
                case Kind::note_end: tokens.push_back(261 + e.pitch); break;
                case Kind::pedal_up: tokens.push_back(389); break;
                case Kind::pedal_down: tokens.push_back(390); break;
            }
            tokens.push_back(418 + e.time_ms / 10);
            if (e.kind == Kind::note_on) tokens.push_back(392 + e.velocity / 5);
        }
        REQUIRE(tokens.size() == reference.complete);
        REQUIRE(std::equal(tokens.begin(), tokens.end(), reference.tokens.begin()));
    }

    // Replay controlled token prefixes to place event boundaries exactly at polls.
    auto replay = [&](std::span<const int> ids, int poll) {
        updates.clear();
        live.poll = poll;
        live.budget = int(ids.size());
        return decoder.generate(live, nullptr, ids);
    };
    const int ids[]{193, 428, 405, 390, 430, 321, 528, 389, 530, 1};
    const Snapshot events{{Kind::note_on, 100, 60, 65}, {Kind::pedal_down, 120},
                          {Kind::note_end, 1100, 60}, {Kind::pedal_up, 1120}};
    const auto result = replay(ids, 4);
    REQUIRE(result.stop == Stop::eos && result.complete == 9 && result.polls == 3);
    REQUIRE(updates.size() == 3 && updates[0] == Snapshot{events[0]});
    REQUIRE(updates[1] == Snapshot(events.begin(), events.begin() + 3));
    REQUIRE(updates[2] == events);
    REQUIRE(replay(std::span(ids).first(2), 1).stop == Stop::budget && updates.empty());
    const int edge[]{193, 428, 405, 321, boundary};
    const auto trimmed = replay(edge, 4);
    REQUIRE(trimmed.stop == Stop::window && trimmed.complete == 3 && trimmed.tokens.size() == 3);
    REQUIRE(updates.size() == 1 && updates.front() == Snapshot{events.front()});

    // Timestamp alone cannot complete a note. Extra choices count from the
    // completed crossing, even when it falls in the middle of a poll.
    live.preview_limit = PreviewLimit{100};
    const auto one = replay(ids, 1);
    REQUIRE(one.preview_limited && one.stop == Stop::budget && one.steps == 3 && one.complete == 3);
    const auto four = replay(ids, 4);
    REQUIRE(four.preview_limited && four.steps == 4 && four.complete == 3);
    live.preview_limit = PreviewLimit{100, 4};
    const auto grace = replay(ids, 4);
    REQUIRE(grace.preview_limited && grace.steps == 8 && grace.complete == 7);
    live.preview_limit = PreviewLimit{1121};
    REQUIRE(replay(ids, 4).stop == Stop::eos);
    live.preview_limit = PreviewLimit{0};
    expect_error<std::invalid_argument>([&] { replay(ids, 1); });
    live.preview_limit = PreviewLimit{100, -1};
    expect_error<std::invalid_argument>([&] { replay(ids, 1); });
    auto invalid = offline;
    invalid.preview_limit = PreviewLimit{100};
    expect_error<std::invalid_argument>([&] { decoder.generate(invalid); });
    live.preview_limit.reset();

    // A repetition stop must retract the suspect suffix, even to an empty view.
    std::vector<int> loop;
    for (int i = 0; i < 16; ++i) {
        loop.push_back(390 - i % 2);
        loop.push_back(430 + i);
    }
    REQUIRE(replay(loop, 4).stop == Stop::repetition);
    REQUIRE(updates.size() == 8 && updates[6].size() == 14 && updates.back().empty());
    loop.insert(loop.begin(), ids, ids + 3);
    const auto guarded = replay(loop, 8);
    REQUIRE(guarded.stop == Stop::repetition && guarded.complete == 3);
    REQUIRE(updates.size() == 5 && updates.back() == Snapshot{events.front()});

    // Cancellation requested by a subscriber takes effect before the next group.
    std::stop_source source;
    live.cancel = source.get_token();
    live.on_preview = [&](std::span<const WindowEvent>) { source.request_stop(); };
    const auto cancelled = replay(ids, 4);
    REQUIRE(cancelled.stop == Stop::cancelled && cancelled.polls == 1);
    REQUIRE(cancelled.steps == 4 && cancelled.complete == 3);
    REQUIRE(replay(ids, 4).polls == 0);
    live.cancel = {};
    struct SubscriberError {};
    live.on_preview = [&](std::span<const WindowEvent>) {
        expect_error<std::logic_error>([&] { decoder.generate(offline); });
        expect_error<std::logic_error>([&] { decoder.warmup(); });
        throw SubscriberError{};
    };
    expect_error<SubscriberError>([&] { replay(ids, 4); });
    fixture::matching(reference, decoder.generate(offline));
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
