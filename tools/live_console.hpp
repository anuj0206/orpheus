#pragma once

#include "session/live.hpp"
#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <csignal>
#include <iomanip>
#include <iostream>
#include <sstream>

#ifdef _WIN32
#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <conio.h>
#include <io.h>
#else
#include <unistd.h>
#endif

namespace terminal {
using namespace orpheus;
inline std::atomic<bool> interrupted{};
static_assert(std::atomic<bool>::is_always_lock_free);
#ifdef _WIN32
inline BOOL WINAPI interrupt(DWORD code) {
    if (code != CTRL_C_EVENT && code != CTRL_BREAK_EVENT) return FALSE;
    interrupted.store(true);
    return TRUE;
}
#endif

class Console {
#ifdef _WIN32
    HANDLE output = GetStdHandle(STD_OUTPUT_HANDLE);
    DWORD old_mode{};
    bool keyboard = _isatty(_fileno(stdin)) != 0;
#else
    using Handler = void(*)(int);
    Handler previous{};
#endif
    bool screen{};
public:
    explicit Console(bool events) {
#ifdef _WIN32
        if (!SetConsoleCtrlHandler(interrupt, TRUE))
            throw std::runtime_error("cannot install Ctrl+C handler");
        screen = !events && GetConsoleMode(output, &old_mode) &&
            SetConsoleMode(output, old_mode | ENABLE_VIRTUAL_TERMINAL_PROCESSING);
#else
        previous = std::signal(SIGINT, [](int) { interrupted.store(true); });
        screen = !events && isatty(STDOUT_FILENO);
#endif
        if (screen) std::cout << "\033[?1049h\033[?25l\033[2J" << std::flush;
    }
    Console(const Console&) = delete;
    ~Console() {
        if (screen) std::cout << "\033[0m\033[?25h\033[?1049l" << std::flush;
#ifdef _WIN32
        if (screen) SetConsoleMode(output, old_mode);
        SetConsoleCtrlHandler(interrupt, FALSE);
#else
        std::signal(SIGINT, previous);
#endif
    }
    bool dashboard() const { return screen; }
    bool stop() const {
#ifdef _WIN32
        while (keyboard && _kbhit()) {
            const int c = _getch();
            if (c == 'q' || c == 'Q' || c == '\r') interrupted.store(true);
        }
#endif
        return interrupted.load();
    }
};

inline std::string pitch(int n) {
    constexpr const char* names[]{"C","C#","D","D#","E","F","F#","G","G#","A","A#","B"};
    return std::string(names[n%12]) + std::to_string(n/12-1);
}

inline std::string bar(float level, int width) {
    const auto n = int(std::round(std::clamp(level,0.f,1.f)*width));
    return "\033[36m"+std::string(n,'#')+"\033[90m"+std::string(width-n,'-')+"\033[0m";
}

struct Display {
    bool dashboard;
    int lookahead;
    std::string source;
    std::array<int,128> velocity{};
    bool pedal{};
    std::int64_t notes{}, updates{}, coalesced{}, truncated{}, calls{};
    double inference_total{}, slowest{};
    std::string recent = "Listening";
    Display(bool dashboard, int lookahead, std::string source) :
        dashboard(dashboard), lookahead(lookahead), source(std::move(source)) {
        velocity.fill(-1);
        for (auto& c : this->source) if (static_cast<unsigned char>(c) < 32) c = ' ';
    }
    void event(const Event& e) {
        using Kind = TimedEvent::Kind;
        const auto& v = e.value;
        std::ostringstream line;
        line << std::fixed << std::setprecision(3) << v.sample/double(sample_rate) << "s  ";
        if (v.kind == Kind::note_on) {
            ++notes;
            velocity[v.pitch] = v.velocity;
            line << "ON     " << pitch(v.pitch) << "  velocity " << v.velocity;
        } else if (v.kind == Kind::note_end) {
            velocity[v.pitch] = -1;
            line << "END    " << pitch(v.pitch);
        } else {
            pedal = v.kind == Kind::pedal_down;
            line << "PEDAL  " << (pedal ? "down" : "up");
        }
        if (e.reason != Reason::predicted) line << "  [" << reason_name(e.reason) << "]";
        recent = line.str();
        if (!dashboard) std::cout << recent << '\n';
    }
    void update(const live::Update& u) {
        if (u.end > u.begin) ++updates;
        if (!u.final && u.end-u.begin > live::step) coalesced += (u.end-u.begin)/live::step - 1;
        if (u.truncated) ++truncated;
        if (u.inference_ms > 0) {
            ++calls;
            inference_total += u.inference_ms;
            slowest = std::max(slowest,u.inference_ms);
        }
        for (const auto& e : u.events) event(e);
        if (!dashboard) {
            if (!u.events.empty()) std::cout.flush();
            return;
        }

        const auto seconds = u.received/sample_rate;
        const float db = 20*std::log10(std::max(u.peak,1e-6f));
        std::ostringstream frame;
        frame << "\033[H\033[1;36m  ORPHEUS\033[0m    LIVE PREVIEW       "
              << std::setfill('0') << std::setw(2) << seconds/60 << ':' << std::setw(2) << seconds%60
              << std::setfill(' ') << "\033[K\n"
              << "  " << source.substr(0,64) << "\033[K\n\033[K\n"
              << "  Input     " << bar((db+60)/60,24) << "  " << int(std::round(db)) << " dBFS"
              << (u.peak >= 1 ? "  CLIP" : "") << "\033[K\n"
              << "  Inference " << std::fixed << std::setprecision(1) << u.inference_ms
              << " ms     Lookahead " << lookahead << " ms     Update 50 ms\033[K\n"
              << "  Attacks   " << notes << "     Pedal " << (pedal ? "\033[1;33mDOWN" : "up")
              << "\033[0m     Merged updates " << coalesced << "\033[K\n"
              << "  Latest    " << recent << "\033[K\n\033[K\n"
              << "  \033[1mACTIVE    VELOCITY\033[0m\033[K\n";
        int rows = 0;
        for (int n = 127; n >= 0; --n) {
            if (velocity[n] < 0 || ++rows > 10) continue;
            frame << "  " << std::left << std::setw(10) << pitch(n)
                  << bar(velocity[n]/127.f,24) << "  " << velocity[n] << "\033[K\n";
        }
        if (!rows) frame << "  Waiting for notes\033[K\n";
        if (rows > 10) frame << "  + " << rows-10 << " more held notes\033[K\n";
        frame << "\033[K\n  \033[90mCtrl+C to stop"
#ifdef _WIN32
              << "   /   Enter or Q to stop"
#endif
              << "\033[0m\033[K\033[J";
        std::cout << frame.str() << std::flush;
    }
    void summary(std::int64_t samples) const {
        std::cerr << std::fixed << std::setprecision(2)
                  << "Preview: " << samples/double(sample_rate) << " s, " << notes
                  << " attacks, " << updates << " updates, " << coalesced << " merged, "
                  << truncated << " limited by repetition or context.\n";
        if (calls) std::cerr << "Inference: " << inference_total/calls << " ms mean, "
                             << slowest << " ms max over " << calls << " calls.\n";
    }
};
} // namespace terminal
