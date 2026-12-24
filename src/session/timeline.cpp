#include "session/timeline.hpp"
#include <algorithm>
#include <stdexcept>

namespace orpheus {
const char* reason_name(Reason reason) {
    switch (reason) {
    case Reason::predicted: return "predicted";
    case Reason::retrigger: return "retrigger";
    case Reason::timeout: return "timeout";
    case Reason::silence: return "silence";
    case Reason::gap: return "gap";
    case Reason::eof: return "eof";
    }
    return "unknown";
}

namespace offline {
namespace {
int priority(Kind kind) {
    if (kind == Kind::note_on) return 2;
    if (kind == Kind::note_end) return 1;
    return 0;
}

bool earlier(const TimedEvent& a, const TimedEvent& b) {
    return a.sample != b.sample ? a.sample < b.sample : priority(a.kind) < priority(b.kind);
}

void append(std::vector<int>& ids, const TimedEvent& e, Sample origin) {
    const auto t = int((e.sample - origin + tick / 2) / tick);
    switch (e.kind) {
    case Kind::note_on: ids.push_back(133 + e.pitch); break;
    case Kind::note_end: ids.push_back(261 + e.pitch); break;
    case Kind::pedal_up: ids.push_back(389); break;
    case Kind::pedal_down: ids.push_back(390); break;
    }
    ids.push_back(418 + t);
    if (e.kind == Kind::note_on) ids.push_back(392 + e.velocity / 5);
}
} // namespace

Timeline::Timeline(Transcript& output, const Options& options)
    : out(output), opt(options), random(options.shuffle_seed.value_or(0)) {}

bool Timeline::idle() const {
    return !pedal && std::none_of(notes.begin(), notes.end(), [](auto n) { return n.id != 0; });
}

std::vector<int> Timeline::prompt(Sample origin, Sample cursor, bool shorten) {
    // Shortening drops all timed history. The caller also shifts the audio so
    // the new held state and the first uncommitted sample share time zero.
    const auto left = shorten ? cursor : origin;
    auto index = history_start;
    auto keys = held;
    auto down = held_pedal;
    while (index < out.events.size() && out.events[index].value.sample < left) {
        const auto& e = out.events[index++].value;
        if (e.pitch >= 0) keys[e.pitch] = e.kind == Kind::note_on;
        else down = e.kind == Kind::pedal_down;
    }
    if (!shorten) {
        held = keys;
        held_pedal = down;
        history_start = index;
    }
    std::vector<int> ids;
    for (int i = 0; i < 128; ++i) if (keys[i]) ids.push_back(5+i);
    if (down) ids.push_back(391);
    if (opt.shuffle_seed) std::shuffle(ids.begin(), ids.end(), random);
    ids.push_back(0);
    if (shorten || cursor <= origin) return ids;
    if (opt.prompt == PromptMode::tokens) {
        ids.insert(ids.end(), shifted.begin(), shifted.end());
    } else {
        std::vector<TimedEvent> history;
        for (; index < out.events.size(); ++index) {
            const auto& e = out.events[index].value;
            if (e.sample >= cursor) break;
            history.push_back(e);
        }
        std::stable_sort(history.begin(), history.end(), earlier);
        for (const auto& e : history) append(ids, e, origin);
    }
    return ids;
}

void Timeline::discard_past() {
    out.events.erase(out.events.begin(), out.events.begin()+history_start);
    history_start = 0;
}

void Timeline::emit(TimedEvent e, Reason why, std::uint64_t id) {
    out.events.push_back({e, next_event++, id, why});
}

void Timeline::end(int pitch, Sample at, Reason why) {
    auto& n = notes[pitch];
    if (!n.id) return;
    emit({Kind::note_end, at, pitch, 0}, why, n.id);
    n = {};
}

void Timeline::close(Sample at, Reason reason) {
    if (pedal) emit({Kind::pedal_up, at, -1, 0}, reason);
    pedal = false;
    for (int i = 0; i < 128; ++i) end(i, at, reason);
    zeros = 0;
    shifted.clear();
}

// Process the span before the next event. Leave a deadline at the right
// boundary to the next event so a real ending wins a tie.
void Timeline::advance(std::span<const float> audio, Sample start) {
    if (audio.empty()) return;
    const auto limit = start + Sample(audio.size());
    struct Repair { Sample at; int pitch; Reason why; };
    std::vector<Repair> repairs;
    const auto duration = Sample(opt.timeout_ms) * 16;
    for (int i = 0; i < 128; ++i) {
        if (notes[i].id && notes[i].start + duration < limit)
            repairs.push_back({std::max(start, notes[i].start + duration), i, Reason::timeout});
    }
    if (opt.silence_note_ms || opt.silence_pedal_ms) {
        auto time = start;
        for (float x : audio) {
            // Inspect elapsed silence before consuming this sample. A deadline
            // at the next event or interval boundary is handled after that event.
            if (opt.silence_note_ms && zeros == Sample(opt.silence_note_ms)*16) {
                for (int i = 0; i < 128; ++i)
                    if (notes[i].id) repairs.push_back({time, i, Reason::silence});
            }
            if (opt.silence_pedal_ms && pedal && zeros == Sample(opt.silence_pedal_ms)*16)
                repairs.push_back({time, -1, Reason::silence});
            zeros = x == 0 ? zeros+1 : 0;
            ++time;
        }
    }
    std::stable_sort(repairs.begin(), repairs.end(), [](auto a, auto b) { return a.at < b.at; });
    for (auto r : repairs) {
        if (r.pitch >= 0) end(r.pitch, r.at, r.why);
        else if (pedal) {
            emit({Kind::pedal_up, r.at, -1, 0}, r.why);
            pedal = false;
        }
    }
}

void Timeline::predict(TimedEvent e, Sample interval_start) {
    if (e.kind == Kind::pedal_down || e.kind == Kind::pedal_up) {
        if (pedal == (e.kind == Kind::pedal_down)) { ++out.stats.duplicates; return; }
        pedal = !pedal;
        if (pedal) zeros = 0;
        emit(e, Reason::predicted);
        return;
    }
    if (e.pitch < 0 || e.pitch > 127) throw std::invalid_argument("invalid pitch");
    auto& n = notes[e.pitch];
    if (e.kind == Kind::note_end) {
        if (!n.id) ++out.stats.orphan_ends;
        end(e.pitch, e.sample, Reason::predicted);
        return;
    }
    if (n.id && n.start == e.sample) { ++out.stats.duplicates; return; }
    if (n.id && n.start < interval_start && e.sample - n.start <= 5*tick)
        ++out.stats.close_strikes;
    end(e.pitch, e.sample, Reason::retrigger);
    zeros = 0;
    n = {next_note++, e.sample};
    emit(e, Reason::predicted, n.id);
}

void Timeline::accept(const WindowResult& result, Sample origin, SampleRange range,
                      std::span<const float> owned) {
    auto ordered = result.events;
    std::stable_sort(ordered.begin(), ordered.end(), earlier);
    auto cursor = range.begin;
    for (const auto& e : ordered) {
        if (e.sample < range.begin || e.sample >= range.end) continue;
        advance(owned.subspan(cursor-range.begin, e.sample-cursor), cursor);
        predict(e, range.begin);
        cursor = e.sample;
    }
    advance(owned.subspan(cursor-range.begin), cursor);

    shifted.clear();
    if (opt.prompt == PromptMode::tokens) {
        // Comparison B keeps raw complete tokens, including redundant events.
        // State at the left boundary still comes from the committed timeline.
        const auto next_origin = range.end - stride;
        for (int i = 0; i < result.complete_tokens;) {
            const int op = result.tokens.at(i++);
            const auto at = origin + (result.tokens.at(i++)-418)*Sample(tick);
            const bool attack = op >= 133 && op <= 260;
            if (at >= std::max(next_origin, range.begin) && at < range.end) {
                shifted.push_back(op);
                shifted.push_back(418 + int((at-next_origin)/tick));
                if (attack) shifted.push_back(result.tokens.at(i));
            }
            if (attack) ++i;
        }
    }
}
} // namespace offline
} // namespace orpheus
