#pragma once

#include "live_console.hpp"
#include "session/live.hpp"
#include <array>
#include <cmath>
#include <deque>
#include <iomanip>
#include <sstream>

namespace terminal {
using namespace orpheus;
using Sample = std::int64_t;
using Kind = TimedEvent::Kind;
using Color = const char*;
inline constexpr Color bg = "\033[48;2;15;18;31m", panel = "\033[48;2;26;31;50m",
    ink = "\033[38;2;236;238;253m", muted = "\033[38;2;151;163;193m",
    rule = "\033[38;2;62;71;101m", mint = "\033[38;2;102;235;201m",
    lilac = "\033[38;2;188;166;255m", amber = "\033[38;2;255;197;119m",
    rose = "\033[38;2;255;117;151m", dark = "\033[38;2;20;25;40m";

inline std::string pitch(int n) {
    constexpr const char* names[]{"C","C#","D","D#","E","F","F#","G","G#","A","A#","B"};
    return std::string(names[n%12]) + std::to_string(n/12-1);
}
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
        const std::string prefix = std::string(bg) + "\033[2K" + std::string(left,' ');
        for (auto& line : lines) line.insert(0,prefix);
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

struct Strike {
    Sample start, end;
    int note, velocity;
    std::uint64_t id;
    bool held() const { return end < 0; }
};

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
    std::deque<Strike> history;
    int scroll = 0;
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
            if (dashboard) history.push_back({v.sample,-1,v.pitch,v.velocity,e.note_id});
        } else if (v.kind == Kind::note_end) {
            velocity[v.pitch] = -1;
            for (auto it=history.rbegin(); it!=history.rend(); ++it)
                if (it->note==v.pitch && it->id==e.note_id && it->held()) {
                    it->end = v.sample;
                    break;
                }
        } else {
            pedal = v.kind == Kind::pedal_down;
            if (dashboard) history.push_back({v.sample,v.sample,-1,pedal,0});
        }
        if (dashboard) {
            if (!interactive && history.size() > 128) history.pop_front();
            return;
        }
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
        constexpr Color ivory = "\033[48;2;209;215;236m", black = "\033[48;2;35;39;62m",
                        active = "\033[48;2;102;235;201m", sharp = "\033[48;2;188;166;255m";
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
                const auto white = down ? active : ivory;
                if (row==2) {
                    line.data += white;
                    line.text(dark,n%12==0 ? pitch(n) : down ? "● " : "  ",2).text(bg," ");
                } else {
                    const bool previous = n%12!=0 && n%12!=5;
                    const bool before = previous && n-1<128 && velocity[n-1]>=0;
                    line.text(previous ? (before ? sharp : black) : white," ");
                    line.text(white," ").text(has_sharp ? (raised ? sharp : black) : bg," ");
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

    int visible_rows(Size size) const {
        const int h = std::min(48,size.height);
        const int space = (h>=22 ? 1 : 0) + (h>=19 ? 1 : 0);
        const int keys = size.width>=50 && h>=19 ? 3+(h>=22) : 0;
        return std::max(1,h-5-space-keys-(h>=15)-(h>=13)-(!notice.empty() || state==State::review));
    }

    void navigate(Key key, Size size) {
        const int limit = std::max(0,int(history.size())-visible_rows(size));
        scroll = std::clamp(scroll,0,limit);
        if (key==Key::up && scroll<limit) ++scroll;
        if (key==Key::down && scroll>0) --scroll;
        if (key==Key::home) scroll = limit;
        if (key==Key::end) scroll = 0;
    }

    void transcript(Frame& f, int rows) const {
        const int w = f.width;
        const bool graph = w >= 74;
        const int start = 48;
        const int length = w-start-2;
        const int first = std::min(scroll,std::max(0,int(history.size())-rows));
        const Sample now = first ? history[history.size()-1-first].start : received;
        if (f.height>=15) {
            Line caption(w);
            caption.text(lilac,"  TRANSCRIPT").text(muted,"   "+std::to_string(notes)+" notes");
            if (first) caption.text(amber,"    ↑ "+std::to_string(first)+" newer");
            else if (w>=60) caption.to(w-19).text(muted,"most recent first");
            f.add(std::move(caption));
        }
        Line head(w,panel);
        head.text(muted,"  TIME").to(14).text(muted,"NOTE").to(22).text(muted,w>=48 ? "VELOCITY" : "VEL");
        head.to(w>=48 ? 37 : 28).text(muted,"LENGTH");
        if (graph) head.to(start).text(muted,"-6 s").to(w-5).text(muted,first ? " +0" : "now");
        f.add(std::move(head));
        for (int i=0; i<rows; ++i) {
            Line row(w);
            if (i+first < int(history.size())) {
                const auto& e = history[history.size()-1-i-first];
                const Color color = e.note<0 ? amber : e.held() ? mint : lilac;
                row.text(muted,"  "+stamp(e.start)).to(14);
                if (e.note < 0) {
                    row.text(amber,e.velocity ? "Pedal   DOWN" : "Pedal   UP");
                } else {
                    row.text(color,pitch(e.note)).to(22);
                    if (w>=48) {
                        const int n = std::clamp((e.velocity*8+126)/127,0,8);
                        row.fill(color,"━",n).fill(rule,"─",8-n).text(ink," ");
                    }
                    row.text(ink,std::to_string(e.velocity)).to(w>=48 ? 37 : 28);
                    if (e.held()) row.text(mint,"held");
                    else row.text(ink,decimal((e.end-e.start)/double(sample_rate),2)+" s");
                }
                if (graph) {
                    const auto column = [&](Sample time) {
                        return std::clamp(int(std::floor((time-now)*double(length)/(6*sample_rate)))+length-1,
                                          -1,length-1);
                    };
                    const int a = std::max(0,column(e.start)), b = column(e.held() ? now : e.end);
                    row.to(start);
                    for (int t=0; t<length; ++t) {
                        if (a<=t && t<=b) row.text(color,e.note<0 ? "◆" : "━");
                        else row.text(rule,(t*6)%length<6 || t==length-1 ? "·" : " ");
                    }
                }
            } else if (history.empty() && i==std::min(1,rows-1)) {
                if (state==State::ready) row.text(muted,"  Press Space to start your first take.");
                else if (state==State::recording) row.text(muted,"  Listening for notes…");
                else row.text(muted,"  No notes detected in this take.");
            }
            f.add(std::move(row));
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
        } else transcript(f,visible_rows(size));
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
            if (review && w>=68) shortcut("↑↓","History");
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
