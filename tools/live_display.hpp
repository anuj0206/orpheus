#pragma once

#include "live_console.hpp"
#include "live_score.hpp"
#include <array>
#include <cmath>
#include <iomanip>
#include <sstream>

namespace terminal {
using namespace orpheus;
using Kind = TimedEvent::Kind;
using Color = const char*;
inline constexpr Color bg = "\033[48;2;15;18;31m", panel = "\033[48;2;26;31;50m",
    ink = "\033[38;2;236;238;253m", muted = "\033[38;2;151;163;193m",
    rule = "\033[38;2;62;71;101m", mint = "\033[38;2;102;235;201m",
    lilac = "\033[38;2;188;166;255m", amber = "\033[38;2;255;197;119m",
    rose = "\033[38;2;255;117;151m", dark = "\033[38;2;20;25;40m";

inline std::string stamp(Sample n) {
    std::ostringstream s;
    s << std::setfill('0') << std::setw(2) << n/(60*sample_rate) << ':' << std::setw(2)
      << n/sample_rate%60 << '.' << std::setw(2) << n%(sample_rate)/(sample_rate/100);
    return s.str();
}
inline std::string decimal(double n, int places = 1) {
    std::ostringstream out;
    out << std::fixed << std::setprecision(places) << n;
    return out.str();
}

// UI glyphs use one terminal cell. Keep escape sequences separate from text.
struct Line {
    std::string data;
    int width, used = 0;
    explicit Line(int w, Color background = bg) : data(background), width(w) {}
    Line& text(Color color, std::string_view s, int limit = 10000) {
        if (used >= width || limit <= 0) return *this;
        data += color;
        for (std::size_t i = 0; i < s.size() && used < width && limit-- > 0; ++used) {
            const unsigned char c = s[i];
            const auto len = c < 128 ? 1 : c < 224 ? 2 : c < 240 ? 3 : 4;
            if (i + len > s.size()) break;
            if (c < 32 || c == 127) data += ' ';
            else data.append(s.substr(i,len));
            i += len;
        }
        return *this;
    }
    Line& fill(Color color, std::string_view glyph, int count) {
        if (count > 0) data += color;
        for (int i=0; i<count && used<width; ++i,++used) data += glyph;
        return *this;
    }
    Line& to(int column) { return fill("", " ", column-used); }
    Line& staff_to(int column) { return fill(rule, "─", column-used); }
};

struct Frame {
    int width, height;
    std::vector<std::string> lines;
    explicit Frame(Size s) : width(std::clamp(s.width-1,1,112)), height(std::clamp(s.height,1,48)) {}
    void add(Line line) {
        if (int(lines.size()) < height) lines.push_back(std::move(line.to(width).data));
    }
    void empty() { add(Line(width)); }
    std::vector<std::string> finish(Size s) {
        while (int(lines.size()) < height) empty();
        // Fill the margins so the dashboard is legible on light terminals, too.
        const int left = std::max(0,(s.width-width-1)/2);
        // Each line already covers the viewport. Erasing before repainting
        // made a blank stripe visible during rapid keyboard highlights.
        const std::string prefix = std::string(bg) + std::string(left,' ');
        const std::string suffix = std::string(bg) + std::string(std::max(0,s.width-width-left-1),' ');
        for (auto& line : lines) {
            line.insert(0,prefix);
            line += suffix;
        }
        return std::move(lines);
    }
};

inline void wordmark(Frame& f, int tick) {
    constexpr const char* letters[][5] = {
        {" ### ","#   #","#   #","#   #"," ### "},
        {"#### ","#   #","#### ","#  # ","#   #"},
        {"#### ","#   #","#### ","#    ","#    "},
        {"#   #","#   #","#####","#   #","#   #"},
        {"#####","#    ","#### ","#    ","#####"},
        {"#   #","#   #","#   #","#   #"," ### "},
        {" ####","#    "," ### ","    #","#### "}
    };
    constexpr Color gradient[]{mint,"\033[38;2;122;222;222m","\033[38;2;144;204;246m",
                               "\033[38;2;166;184;255m",lilac};
    const int w = f.width, scale = w >= 84 ? 2 : 1;
    const int left = (w-41*scale)/2;
    if (w >= 41 && f.height >= 9) {
        for (int y=0; y<5; ++y) {
            Line line(w);
            for (int i=0; i<7; ++i) {
                line.to(left+6*scale*i);
                const int age = tick-2*i;
                for (int x=0; x<5; ++x) {
                    const bool visible = letters[i][y][x]=='#' && age >= (4-y)/2;
                    line.fill(age < 4 ? ink : gradient[y], visible ? "█" : " ", scale);
                }
            }
            f.add(std::move(line));
        }
    } else f.add(Line(w).to((w-13)/2).text(mint,"O R P H E U S"));
}

inline std::vector<std::string> intro(Size size, int tick) {
    Frame f(size);
    const int w = f.width;
    for (int i=0; i<(f.height-9)/2; ++i) f.empty();
    wordmark(f,tick);
    f.empty();
    f.add(Line(w).to((w-23)/2).text(ink,"L I V E   •   P I A N O"));
    f.empty();
    Line loading(w);
    loading.to((w-24)/2);
    constexpr const char* wave[]{"▁","▃","▅","▇","▅","▃"};
    for (int i=0; i<5; ++i) loading.text(mint, wave[(tick+i)%6]);
    loading.text(muted,"   Warming up GPU");
    f.add(std::move(loading));
    return f.finish(size);
}

enum class State { ready, recording, review, saving };

struct Display {
    bool dashboard;
    int lookahead;
    std::string source;
    bool interactive = false;
    State state = State::ready;
    int take = 1;
    std::string notice;
    bool warning = false;
    std::array<int,128> velocity{};
    bool pedal{};
    Sample received{};
    float peak{};
    std::int64_t notes{}, updates{}, coalesced{}, truncated{}, calls{};
    double inference_total{}, slowest{}, last_ms{};
    Score score;
    int last_pitch = 60;

    Display(bool dashboard, int lookahead, std::string source) :
        dashboard(dashboard), lookahead(lookahead), source(std::move(source)) {
        velocity.fill(-1);
    }

    void event(const Event& e) {
        const auto& v = e.value;
        if (v.kind == Kind::note_on) {
            ++notes;
            last_pitch = v.pitch;
            velocity[v.pitch] = v.velocity;
            if (dashboard) score.add({v.sample,-1,v.pitch,v.velocity,e.note_id});
        } else if (v.kind == Kind::note_end) {
            velocity[v.pitch] = -1;
            if (dashboard) score.end(v.pitch,e.note_id,v.sample);
        } else {
            pedal = v.kind == Kind::pedal_down;
            if (dashboard) score.add({v.sample,v.sample,-1,pedal,0});
        }
        if (dashboard) return;
        std::ostringstream line;
        line << std::fixed << std::setprecision(3) << v.sample/double(sample_rate) << "s  ";
        if (v.kind == Kind::note_on) line << "ON     " << pitch(v.pitch) << "  velocity " << v.velocity;
        else if (v.kind == Kind::note_end) line << "END    " << pitch(v.pitch);
        else line << "PEDAL  " << (pedal ? "down" : "up");
        if (e.reason != Reason::predicted) line << "  [" << reason_name(e.reason) << "]";
        std::cout << line.str() << '\n';
    }

    void update(const live::Update& u) {
        received = u.received;
        peak = u.peak;
        if (u.end > u.begin) ++updates;
        if (!u.final && u.end-u.begin > live::step) coalesced += (u.end-u.begin)/live::step - 1;
        if (u.truncated) ++truncated;
        if (u.inference_ms > 0) {
            ++calls;
            inference_total += u.inference_ms;
            slowest = std::max(slowest,u.inference_ms);
            last_ms = u.inference_ms;
        }
        for (const auto& e : u.events) event(e);
        if (!dashboard && !u.events.empty()) std::cout.flush();
    }

    void summary(Sample samples) const {
        std::cerr << std::fixed << std::setprecision(2)
                  << "Preview: " << samples/double(sample_rate) << " s, " << notes
                  << " attacks, " << updates << " updates, " << coalesced << " merged, "
                  << truncated << " limited by repetition or context.\n";
        if (calls) std::cerr << "Inference: " << inference_total/calls << " ms mean, "
                             << slowest << " ms max over " << calls << " calls.\n";
    }

    void keyboard(Frame& f) const {
        constexpr int whites[]{0,2,4,5,7,9,11};
        constexpr Color ivory = "\033[38;2;209;215;236m", black = "\033[38;2;35;39;62m",
                        label = "\033[48;2;209;215;236m", active = "\033[48;2;102;235;201m";
        const int count = (f.width-4)/21;
        // Prefer the middle octaves whenever the last strike is visible there.
        const int base = std::clamp(5-count/2,0,10-count);
        const int low = std::clamp(base,last_pitch/12-count+1,last_pitch/12);
        for (int row=0; row<3; ++row) {
            Line line(f.width);
            line.to((f.width-21*count)/2);
            for (int i=0; i<count*7; ++i) {
                const int n = (low+i/7)*12+whites[i%7];
                const bool down = n < 128 && velocity[n] >= 0;
                const bool has_sharp = n%12 != 4 && n%12 != 11;
                const bool raised = has_sharp && n+1<128 && velocity[n+1]>=0;
                const auto white = down ? mint : ivory;
                if (row==2) {
                    if (n%12==0 || down) {
                        line.data += down ? active : label;
                        line.text(dark,n%12==0 ? pitch(n) : "● ",2).text(bg," ");
                    } else line.text(ivory,"██ ");
                } else {
                    const bool previous = n%12!=0 && n%12!=5;
                    const bool before = previous && n-1<128 && velocity[n-1]>=0;
                    line.text(previous ? (before ? lilac : black) : white,"█");
                    line.text(white,"█").text(raised ? lilac : black,has_sharp ? "█" : " ");
                }
            }
            line.data += bg;
            f.add(std::move(line));
        }
    }

    void meter(Frame& f) const {
        const int db = int(std::round(20*std::log10(std::max(peak,1e-6f))));
        const int length = std::clamp(f.width/3,8,36);
        const int lit = int(std::round(std::clamp((db+60)/60.f,0.f,1.f)*length));
        Line line(f.width);
        line.text(muted,"  IN  ");
        for (int i=0;i<length;++i)
            line.text(i >= lit ? rule : i*10 >= length*9 ? rose : i*4 >= length*3 ? amber : mint,
                      i < lit ? "▰" : "▱");
        line.text(peak>=1 ? rose : ink, "  " + (peak > 0 ? std::to_string(db) : std::string("--")) + " dBFS");
        if (peak>=1) line.text(rose,"  CLIP");
        if (f.width >= 56) line.to(length+25).text(muted,source,f.width-length-27);
        f.add(std::move(line));
    }

    static int columns(int width) {
        return std::max(1,(width-10)/12);
    }

    void navigate(Key key, Size size) {
        const auto capacity = std::size_t(columns(std::min(112,size.width-1)));
        const auto first = score.first(capacity);
        const auto latest = score.count()>capacity ? score.count()-capacity : 0;
        const auto jump = key==Key::page_back || key==Key::page_next ? capacity : 1;
        if (key==Key::chords) score.toggle_chords();
        if (key==Key::home && score.count()) score.anchor = 0;
        if (key==Key::end) score.anchor.reset();
        if ((key==Key::older || key==Key::page_back) && first)
            score.anchor = first>jump ? first-jump : 0;
        if (key==Key::newer || key==Key::page_next) {
            if (first+jump>=latest) score.anchor.reset();
            else score.anchor = first+jump;
        }
    }

    // One equal-width column per onset or named chord. The timestamp gives
    // actual timing, so even rapid repeats have separate, legible columns.
    void transcript(Frame& f, int rows) const {
        const int w=f.width, capacity=columns(w), stride=(w-10)/capacity;
        const auto first=score.first(capacity);
        const int count=int(std::min<std::size_t>(capacity,score.count()-first));
        const int left=w-1-count*stride;
        const bool browsing=score.anchor.has_value();
        Line caption(w);
        caption.text(lilac,"  TRANSCRIPT").text(muted,"  "+std::to_string(notes)+" notes");
        if (count) {
            const auto range = std::to_string(first+1)+"-"+std::to_string(first+count)+"/"+
                               std::to_string(score.count());
            if (w>=64) caption.text(muted,browsing ? "    End Latest" : "    ← → Scroll");
            if (w>=52) caption.text(muted,score.chords ? "   C Notes" : "   C Chords");
            caption.to(w-2-int(range.size()));
            caption.text(browsing ? amber : mint,range);
        }
        if (rows>=6) { f.add(std::move(caption)); --rows; }
        if (!count) {
            for (int i=0; i<rows; ++i) {
                Line msg(w);
                if (i==rows/2) {
                    if (state==State::ready) msg.text(muted,"  Press Space to start a take.");
                    else if (state==State::recording) msg.text(muted,"  Listening for notes…");
                    else msg.text(muted,"  No notes detected in this take.");
                }
                f.add(std::move(msg));
            }
            return;
        }

        const bool details = rows>=5;
        const int lanes=rows-2-(details ? 2 : 0);
        Line times(w,panel), labels(w,panel), velocities(w), lengths(w);
        times.text(muted,"  TIME");
        labels.text(muted,score.chords ? "  MUSIC" : "  NOTES");
        velocities.text(muted,"  VEL");
        lengths.text(muted,"  LENGTH");
        std::vector<Line> roll(lanes,Line(w));
        std::array<bool,128> visible{};
        for (int i=0;i<count;++i) {
            const auto col=score.column(first+i);
            for (auto j=col.begin; j<col.end; ++j)
                if (const auto n=score.history[j].note; n>=0) visible[n]=true;
        }
        // On a dense page, stack each chord locally. Never drop a pitch
        // silently: C switches to individual events, even in compact mode.
        const int pitches=int(std::count(visible.begin(),visible.end(),true));
        const bool dense=pitches>lanes;
        std::array<int,128> lane{};
        int next=(lanes-pitches)/2;
        if (!dense) for (int n=127; n>=0; --n) if (visible[n]) {
            lane[n]=next;
            roll[next++].text(muted,"  "+pitch(n));
        }
        // Center five lines when space permits, extending the staff for
        // additional pitches. Keep the pitch labels in the left margin.
        const int staff_rows=pitches ? std::min(lanes,std::max(5,pitches)) : 0;
        const int top=(lanes-staff_rows)/2;
        for (int i=0;i<staff_rows;++i) roll[top+i].to(7);
        for (int i=0;i<count;++i) {
            const auto col=score.column(first+i);
            const auto& lead=score.history[col.begin];
            const int x=left+i*stride;
            times.to(x).text(muted,stamp(lead.start),stride-1);
            if (lead.note<0) {
                labels.to(x).text(amber,lead.velocity ? "Pedal ↓" : "Pedal ↑");
                continue;
            }

            std::vector<const Strike*> members;
            bool held=false;
            int high=0,low=127;
            auto end=lead.start;
            for (auto j=col.begin;j<col.end;++j) {
                const auto& e=score.history[j];
                if (e.note<0) continue;
                members.push_back(&e);
                high=std::max(high,e.velocity);
                low=std::min(low,e.velocity);
                end=std::max(end,e.end);
                held=held || e.held();
            }
            labels.to(x).text(held ? mint : col.chord.empty() ? ink : lilac,
                              col.chord.empty() ? pitch(lead.note) : col.chord,stride-1);
            velocities.to(x).text(ink,low==high ? std::to_string(low) :
                std::to_string(low)+"–"+std::to_string(high));
            lengths.to(x).text(held ? mint : muted,held ? "held" :
                decimal((end-lead.start)/double(sample_rate),2)+" s",stride-1);

            std::ranges::sort(members,[](auto a,auto b) { return a->note>b->note; });
            for (int j=0;j<int(members.size());++j) {
                const auto& e=*members[j];
                const int y=dense ? std::max(0,(lanes-int(members.size()))/2)+j : lane[e.note];
                auto& row=roll[y];
                row.staff_to(dense ? x-1 : x);
                if (dense && y==lanes-1 && int(members.size())>lanes) {
                    row.to(x).text(lilac,"+"+std::to_string(members.size()-j)+" more");
                    break;
                }
                if (dense) row.to(x).text(ink,pitch(e.note)).to(x+4);
                const Color color=e.held() ? mint : lilac;
                const int width=stride-(dense ? 7 : 3);
                row.text(color,"●").fill(color,"━",(e.velocity*width+126)/127);
            }
        }
        f.add(std::move(times));
        f.add(std::move(labels));
        for (int i=0;i<lanes;++i) {
            if (i>=top && i<top+staff_rows) roll[i].staff_to(w-1);
            f.add(std::move(roll[i]));
        }
        if (details) {
            f.add(std::move(velocities));
            f.add(std::move(lengths));
        }
    }

    std::vector<std::string> render(Size size) const {
        Frame f(size);
        const int w=f.width;
        const bool rec=state==State::recording, review=state==State::review;
        const bool saving=state==State::saving;
        const auto status = rec ? "● REC" : review ? "REVIEW" : saving ? "SAVING" : "READY";
        if (f.height < 10 || w < 37) {
            f.add(Line(w).text(lilac,"ORPHEUS  ").text(rec ? rose : mint,status));
            f.add(Line(w).text(ink,"Space start/stop   Q quit"));
            if (review) f.add(Line(w).text(muted,"S MIDI   W WAV"));
            f.add(Line(w).text(amber,notice.empty() ? "Resize for transcript" : notice));
            return f.finish(size);
        }
        Line title(w,panel);
        title.text(mint,"  ▂▅▇▃ ").text(ink,"ORPHEUS");
        if (w>=69) title.text(muted,"   /   Piano transcription");
        if (w>=55) title.to(w-33).text(lilac,"TAKE "+std::string(take<10 ? "0" : "")+std::to_string(take));
        title.to(w-21).text(rec ? rose : review ? lilac : mint,status)
             .to(w-11).text(ink,stamp(received));
        f.add(std::move(title));
        if (f.height>=22) f.empty();
        meter(f);
        if (w>=49 && f.height>=19) {
            if (f.height>=22) f.empty();
            keyboard(f);
        }
        Line now(w);
        now.text(muted,"  NOW  ");
        if (const auto name=score.sounding_chord(); !name.empty())
            now.text(lilac,name).text(rule,"  /  ");
        int extra = 0;
        for (int n=0;n<128;++n) if (velocity[n]>=0) {
            if (now.used>w-27) ++extra;
            else now.text(mint,pitch(n)+"  ");
        }
        if (extra) now.text(lilac,"+"+std::to_string(extra));
        if (now.used==7) now.text(rule,"—");
        now.to(w-15).text(muted,"PEDAL  ").text(pedal ? amber : ink,pedal ? "DOWN" : "UP");
        f.add(std::move(now));
        if (f.height>=19) f.empty();
        const bool stats = f.height>=13;
        const bool info = !notice.empty() || review;
        if (state==State::ready && f.height>=19 && w>=41) {
            const int remaining = f.height-int(f.lines.size())-int(stats)-int(info)-1;
            for (int i=0; i<(remaining-8)/2; ++i) f.empty();
            wordmark(f,20);
            if (remaining>=8) f.empty();
            f.add(Line(w).to((w-30)/2).text(mint,"[ SPACE ]").text(ink,"   Start a new take"));
            if (remaining>=9)
                f.add(Line(w).to((w-33)/2).text(muted,"Save MIDI or WAV after you stop."));
            while (int(f.lines.size())<f.height-int(stats)-int(info)-1) f.empty();
        } else transcript(f,f.height-int(f.lines.size())-int(stats)-int(info)-1);
        if (stats) {
            Line timing(w);
            timing.text(muted,"  Inference ").text(ink,(calls ? decimal(last_ms) : "--")+" ms");
            timing.text(muted,"   Lookahead ").text(ink,std::to_string(lookahead)+" ms");
            if (w>=60) timing.text(muted,"   Update ").text(ink,"50 ms");
            if (truncated) timing.text(amber,"   Limited "+std::to_string(truncated));
            else if (w>=75) timing.text(muted,"   Merged "+std::to_string(coalesced));
            f.add(std::move(timing));
        }
        if (info) f.add(Line(w).text(warning ? rose : mint,"  "+(notice.empty() ?
            std::string("Unsaved take. A new recording replaces it.") : notice)));
        Line nav(w,panel);
        auto shortcut = [&](std::string key, std::string label) {
            nav.text(lilac,w<56 ? " " : "  ").text(lilac,key).text(ink," "+label);
        };
        if (saving) nav.text(amber,"  Please wait…");
        else {
            shortcut("Space",rec ? "Stop" : review ? "New" : "Record");
            if (review) {
                shortcut("S",w>=60 ? "Save MIDI" : "MIDI");
                shortcut("W",w>=60 ? "Save WAV" : "WAV");
            }
            if (!rec) shortcut("Q","Quit");
            else if (interactive && w>=50) nav.text(muted,"    Stop to review and save");
            else if (!interactive) shortcut("Q","Stop");
            if ((review || rec) && w>=72) shortcut("Home/End","Jump");
            if ((review || rec) && w<64) shortcut("←→","Scroll");
        }
        f.add(std::move(nav));
        return f.finish(size);
    }

    void draw(Console& console) const {
        if (!dashboard) return;
        const auto size = console.size();
        console.draw(size,render(size));
    }
};
} // namespace terminal
