#pragma once

#include "session/live.hpp"
#include <algorithm>
#include <array>
#include <bit>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace terminal {
using namespace orpheus;
using Sample = std::int64_t;
inline constexpr const char* names[]{"C","C#","D","D#","E","F","F#","G","G#","A","A#","B"};

inline std::string pitch(int n) {
    return std::string(names[n%12]) + std::to_string(n/12-1);
}

struct Strike {
    Sample start, end;
    int note, velocity;
    std::uint64_t id;
    bool held() const { return end < 0; }
};

constexpr unsigned tones(std::initializer_list<int> intervals) {
    unsigned mask = 0;
    for (auto i : intervals) mask |= 1u << i;
    return mask;
}

// Match the complete set of pitch classes. Prefer a root in the bass when
// two interpretations fit, e.g. a suspended chord or an augmented triad.
inline std::string chord_name(unsigned classes, int bass) {
    struct Shape { unsigned mask; const char* name; const char* inversion; };
    static constexpr Shape shapes[]{
        {tones({0,4,7})," major",""},
        {tones({0,3,7})," minor","m"},
        {tones({0,3,6}),"dim","dim"},
        {tones({0,4,8}),"aug","aug"},
        {tones({0,2,7}),"sus2","sus2"},
        {tones({0,5,7}),"sus4","sus4"},
        {tones({0,4,7,10}),"7","7"},
        {tones({0,4,7,11}),"maj7","maj7"},
        {tones({0,3,7,10}),"m7","m7"},
        {tones({0,3,7,11}),"mMaj7","mMaj7"},
        {tones({0,3,6,10}),"m7b5","m7b5"},
        {tones({0,3,6,9}),"dim7","dim7"},
        {tones({0,4,7,9}),"6","6"},
        {tones({0,3,7,9}),"m6","m6"},
        {tones({0,2,4,7}),"add9","add9"},
        {tones({0,2,3,7}),"madd9","madd9"},
        {tones({0,2,4,7,10}),"9","9"},
        {tones({0,2,4,7,11}),"maj9","maj9"},
        {tones({0,2,3,7,10}),"m9","m9"},
    };
    if (std::popcount(classes)<3) return {};
    for (int i=0; i<12; ++i) {
        const int root = (bass+i)%12;
        const unsigned mask = ((classes | classes<<12)>>root) & 0xfff;
        if (!(mask & 1)) continue;
        for (const auto& shape : shapes) if (mask==shape.mask) {
            std::string label = names[root];
            if (!i) return label + shape.name;
            return label + shape.inversion + "/" + names[bass%12];
        }
    }
    return {};
}

// Index into the unmodified attack/pedal history. Endings update the original
// strikes, so changing the display mode never loses timing or velocity.
struct Column {
    std::size_t begin, end;
    std::string chord;
};

struct Score {
    std::vector<Strike> history;
    std::vector<Column> grouped;
    bool chords = true;
    // The first visible column stays fixed while new notes arrive.
    std::optional<std::size_t> anchor;
    static constexpr Sample chord_window = sample_rate * 60 / 1000;

    std::size_t count() const { return chords ? grouped.size() : history.size(); }
    std::string_view sounding_chord() const {
        if (!chords || checkpoint>=grouped.size()) return {};
        const auto& col = grouped[checkpoint];
        if (col.chord.empty()) return {};
        for (auto i=col.begin;i<col.end;++i)
            if (history[i].note>=0 && !history[i].held()) return {};
        return col.chord;
    }
    Column column(std::size_t i) const {
        return chords ? grouped[i] : Column{i,i+1,{}};
    }
    std::size_t first(std::size_t capacity) const {
        const auto latest = count() > capacity ? count()-capacity : 0;
        return std::min(anchor.value_or(latest),latest);
    }
    void toggle_chords() {
        if (anchor && *anchor < count()) {
            if (chords) anchor = grouped[*anchor].begin;
            else {
                // A pedal entry can be interleaved with members of the chord.
                const auto index = *anchor;
                auto found = std::upper_bound(grouped.begin(),grouped.end(),index,
                    [](std::size_t n, const Column& c) { return n < c.begin; });
                if (history[index].note>=0)
                    while (found!=grouped.begin() && history[(found-1)->begin].note<0) --found;
                anchor = std::size_t(found-grouped.begin()-1);
            }
        }
        chords = !chords;
    }

    void add(Strike s) {
        const auto index = history.size();
        history.push_back(s);
        const auto single = [&](std::size_t i) { grouped.push_back({i,i+1,{}}); };
        if (s.note<0) {
            single(index);
            return;
        }
        // Only reconsider the open attack cluster, including across GPU updates.
        // The window is measured from the first strike, never extended by a chain.
        if (index==0 || history[cluster].note<0 || s.start-history[cluster].start>chord_window ||
            s.start<history[cluster].start || !overlaps(index)) {
            cluster = index;
            checkpoint = grouped.size();
        }
        unsigned mask = 0;
        int bass = 128;
        for (auto i=cluster; i<=index; ++i) {
            const int n = history[i].note;
            if (n<0) continue;
            mask |= 1u << (n%12);
            bass = std::min(bass,n);
        }
        auto label = chord_name(mask,bass);
        grouped.resize(checkpoint);
        const bool match = !label.empty();
        if (match) grouped.push_back({cluster,index+1,std::move(label)});
        for (auto i=cluster; i<=index; ++i)
            if (!match || history[i].note<0) single(i);
    }

    void end(int note, std::uint64_t id, Sample at) {
        for (auto it=history.rbegin(); it!=history.rend(); ++it)
            if (it->note==note && it->id==id && it->held()) {
                it->end = at;
                break;
            }
    }

private:
    std::size_t cluster{}, checkpoint{};
    bool overlaps(std::size_t index) const {
        for (auto i=cluster; i<index; ++i) {
            const auto& s = history[i];
            if (s.note>=0 && (s.note==history[index].note || (!s.held() && s.end<=history[index].start)))
                return false;
        }
        return true;
    }
};
} // namespace terminal
