#include "orpheus/transcription.hpp"
#include <algorithm>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <unordered_map>

namespace orpheus {
namespace {
using Bytes = std::vector<unsigned char>;
void variable(Bytes& dest, std::uint32_t delta) {
    unsigned char data[4]{};
    int n = 0;
    data[n++] = delta & 127;
    while ((delta >>= 7)) data[n++] = (delta & 127) | 128;
    while (n) dest.push_back(data[--n]);
}

struct Message {
    std::int64_t ms;
    bool on;
    int pitch, velocity;
};
} // namespace

void write_midi(const std::filesystem::path& path, const Transcript& result, bool allow_partial) {
    if (!result.complete() && !allow_partial)
        throw std::invalid_argument("partial MIDI export requires opt-in");
    // Collect only closed pairs. An interruption can leave a finalized onset
    // without a known ending. Never turn that into a hanging MIDI key.
    std::unordered_map<std::uint64_t, TimedEvent> active;
    std::vector<Message> messages;
    using Kind = TimedEvent::Kind;
    for (const auto& event : result.events) {
        const auto& e = event.value;
        if (e.kind == Kind::note_on) {
            if (!event.note_id || e.pitch < 0 || e.pitch > 127 || e.sample < 0 ||
                !active.emplace(event.note_id, e).second)
                throw std::invalid_argument("invalid MIDI onset");
        } else if (e.kind == Kind::note_end) {
            const auto it = active.find(event.note_id);
            if (it == active.end() || it->second.pitch != e.pitch ||
                e.sample < it->second.sample || e.sample > result.samples)
                throw std::invalid_argument("invalid MIDI ending");
            const auto& start = it->second;
            const auto ms = (start.sample+8)/16;
            messages.push_back({ms, true, e.pitch, std::clamp(start.velocity, 1, 127)});
            messages.push_back({std::max(ms+1, (e.sample+8)/16), false, e.pitch, 0});
            active.erase(it);
        }
    }
    if (!active.empty() && result.complete()) throw std::invalid_argument("missing MIDI ending");
    std::stable_sort(messages.begin(), messages.end(), [](const auto& a, const auto& b) {
        return a.ms != b.ms ? a.ms < b.ms : a.on < b.on;
    });
    // 500 ticks/beat at 500,000 microseconds/beat gives one millisecond per tick.
    Bytes track{0, 0xff, 0x51, 3, 0x07, 0xa1, 0x20};
    std::int64_t last = 0;
    auto advance = [&](std::int64_t at) {
        constexpr int maximum = 0x0fffffff;
        while (at - last > maximum) {
            variable(track, maximum);
            track.insert(track.end(), {0xff, 0x01, 0}); // empty text between very long rests
            last += maximum;
        }
        variable(track, std::uint32_t(at - last));
        last = at;
    };
    for (const auto& msg : messages) {
        advance(msg.ms);
        track.push_back(msg.on ? 0x90 : 0x80);
        track.push_back(static_cast<unsigned char>(msg.pitch));
        track.push_back(static_cast<unsigned char>(msg.velocity));
    }
    advance(std::max(last, (result.samples+8)/16));
    track.insert(track.end(), {0xff, 0x2f, 0});
    if (track.size() > std::numeric_limits<std::uint32_t>::max())
        throw std::length_error("MIDI track exceeds 32-bit size");
    std::ofstream file;
    file.exceptions(std::ios::badbit | std::ios::failbit);
    file.open(path, std::ios::binary);
    file.write("MThd\0\0\0\6\0\0\0\1\x01\xf4MTrk", 18);
    for (int shift : {24, 16, 8, 0}) file.put(char(track.size() >> shift));
    file.write(reinterpret_cast<const char*>(track.data()), std::streamsize(track.size()));
    file.close();
}
} // namespace orpheus
