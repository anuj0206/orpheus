#pragma once

#include <algorithm>
#include <atomic>
#include <csignal>
#include <iostream>
#include <string>
#include <vector>

#ifdef _WIN32
#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <io.h>
#else
#include <poll.h>
#include <sys/ioctl.h>
#include <termios.h>
#include <unistd.h>
#endif

namespace terminal {
inline std::atomic<bool> interrupted{};
static_assert(std::atomic<bool>::is_always_lock_free);
#ifdef _WIN32
inline BOOL WINAPI interrupt(DWORD code) {
    if (code != CTRL_C_EVENT && code != CTRL_BREAK_EVENT) return FALSE;
    interrupted.store(true);
    return TRUE;
}
#endif

struct Size {
    int width = 80, height = 24;
    bool operator==(const Size&) const = default;
};
enum class Key { none, toggle, quit, save, wav, older, newer, page_back, page_next,
                 home, end, chords, interrupt };

inline bool tty() {
#ifdef _WIN32
    DWORD mode;
    return GetConsoleMode(GetStdHandle(STD_INPUT_HANDLE), &mode) &&
           GetConsoleMode(GetStdHandle(STD_OUTPUT_HANDLE), &mode);
#else
    return isatty(STDIN_FILENO) && isatty(STDOUT_FILENO);
#endif
}

class Console {
#ifdef _WIN32
    HANDLE output = GetStdHandle(STD_OUTPUT_HANDLE);
    HANDLE input = GetStdHandle(STD_INPUT_HANDLE);
    DWORD old_mode{}, old_input{};
    UINT old_cp{};
    bool pressed[256]{};
#else
    using Handler = void(*)(int);
    Handler previous{};
    termios original{};
#endif
    bool screen{}, keyboard{};
    Size previous_size{};
    std::vector<std::string> previous_lines;
public:
    explicit Console(bool events) {
        interrupted = false;
#ifdef _WIN32
        if (!SetConsoleCtrlHandler(interrupt, TRUE))
            throw std::runtime_error("cannot install Ctrl+C handler");
        screen = !events && GetConsoleMode(output, &old_mode) &&
            SetConsoleMode(output, old_mode | ENABLE_VIRTUAL_TERMINAL_PROCESSING);
        if (screen) {
            old_cp = GetConsoleOutputCP();
            SetConsoleOutputCP(CP_UTF8);
        }
        keyboard = GetConsoleMode(input, &old_input) &&
            SetConsoleMode(input, (old_input | ENABLE_EXTENDED_FLAGS | (screen ? ENABLE_MOUSE_INPUT : 0)) &
                           ~(ENABLE_ECHO_INPUT | ENABLE_LINE_INPUT | ENABLE_QUICK_EDIT_MODE |
                             ENABLE_VIRTUAL_TERMINAL_INPUT));
#else
        previous = std::signal(SIGINT, [](int) { interrupted.store(true); });
        screen = !events && isatty(STDOUT_FILENO);
        if (tcgetattr(STDIN_FILENO, &original) == 0) {
            auto raw = original;
            raw.c_lflag &= ~(ICANON | ECHO);
            keyboard = tcsetattr(STDIN_FILENO, TCSANOW, &raw) == 0;
        }
#endif
        if (screen) std::cout << "\033[?1049h\033[?25l\033[2J" << std::flush;
    }
    Console(const Console&) = delete;
    ~Console() {
        if (screen) std::cout << "\033[0m\033[?25h\033[?1049l" << std::flush;
#ifdef _WIN32
        if (screen) {
            SetConsoleOutputCP(old_cp);
            SetConsoleMode(output, old_mode);
        }
        if (keyboard) SetConsoleMode(input, old_input);
        SetConsoleCtrlHandler(interrupt, FALSE);
#else
        if (keyboard) tcsetattr(STDIN_FILENO, TCSANOW, &original);
        std::signal(SIGINT, previous);
#endif
    }
    bool dashboard() const { return screen; }
    bool interactive() const { return screen && keyboard; }

    Size size() const {
#ifdef _WIN32
        CONSOLE_SCREEN_BUFFER_INFO info{};
        if (GetConsoleScreenBufferInfo(output, &info))
            return {info.srWindow.Right-info.srWindow.Left+1, info.srWindow.Bottom-info.srWindow.Top+1};
#else
        winsize ws{};
        if (ioctl(STDOUT_FILENO, TIOCGWINSZ, &ws) == 0 && ws.ws_col && ws.ws_row)
            return {ws.ws_col, ws.ws_row};
#endif
        return {};
    }

    // Write only changed rows, in one flush. Never scroll the alternate screen.
    void draw(Size dimensions, std::vector<std::string> lines) {
        std::string frame;
        if (dimensions != previous_size || lines.size() != previous_lines.size()) {
            previous_lines.clear();
            frame = "\033[2J";
        }
        for (std::size_t i = 0; i < lines.size(); ++i) {
            if (i < previous_lines.size() && previous_lines[i] == lines[i]) continue;
            frame += "\033[" + std::to_string(i+1) + ";1H" + lines[i] + "\033[0m";
        }
        if (!frame.empty()) {
#ifdef _WIN32
            // A single wide write keeps UTF-8 glyphs and their colors together.
            const auto count = MultiByteToWideChar(CP_UTF8,0,frame.data(),int(frame.size()),nullptr,0);
            std::wstring wide(count,L' ');
            MultiByteToWideChar(CP_UTF8,0,frame.data(),int(frame.size()),wide.data(),count);
            DWORD written{};
            if (!count || !WriteConsoleW(output,wide.data(),DWORD(count),&written,nullptr) || written!=count) {
                previous_lines.clear();
                return;
            }
#else
            std::cout << frame << std::flush;
#endif
        }
        previous_size = dimensions;
        previous_lines = std::move(lines);
    }

    Key key() {
        if (interrupted.exchange(false)) return Key::interrupt;
        if (!keyboard) return Key::none;
        for (;;) {
#ifdef _WIN32
            DWORD count{};
            INPUT_RECORD record{};
            if (!GetNumberOfConsoleInputEvents(input, &count)) return Key::interrupt;
            if (!count) return Key::none;
            if (!ReadConsoleInputW(input, &record, 1, &count)) return Key::interrupt;
            if (record.EventType == MOUSE_EVENT && (record.Event.MouseEvent.dwEventFlags & MOUSE_WHEELED))
                return SHORT(HIWORD(record.Event.MouseEvent.dwButtonState))>0 ? Key::older : Key::newer;
            if (record.EventType != KEY_EVENT) continue;
            const auto& e = record.Event.KeyEvent;
            const auto vk = e.wVirtualKeyCode;
            if (vk < 256) {
                const bool was_down = pressed[vk];
                pressed[vk] = e.bKeyDown != 0;
                if (!e.bKeyDown || (was_down && (vk < VK_PRIOR || vk > VK_DOWN))) continue;
            }
            if (vk == VK_UP || vk == VK_LEFT) return Key::older;
            if (vk == VK_DOWN || vk == VK_RIGHT) return Key::newer;
            if (vk == VK_PRIOR) return Key::page_back;
            if (vk == VK_NEXT) return Key::page_next;
            if (vk == VK_HOME) return Key::home;
            if (vk == VK_END) return Key::end;
            const auto c = e.uChar.UnicodeChar;
#else
            pollfd fd{STDIN_FILENO, POLLIN, 0};
            if (poll(&fd, 1, 0) <= 0) return Key::none;
            char c{};
            if (read(STDIN_FILENO, &c, 1) != 1) return Key::interrupt;
            if (c == 27) {
                if (poll(&fd, 1, 10) <= 0 || read(STDIN_FILENO, &c, 1) != 1 || c != '[') continue;
                if (poll(&fd, 1, 10) <= 0 || read(STDIN_FILENO, &c, 1) != 1) continue;
                if (c == 'A' || c == 'D') return Key::older;
                if (c == 'B' || c == 'C') return Key::newer;
                if (c=='5' || c=='6') {
                    char tail{};
                    if (poll(&fd, 1, 10)>0 && read(STDIN_FILENO,&tail,1)==1 && tail=='~')
                        return c=='5' ? Key::page_back : Key::page_next;
                    continue;
                }
                if (c == 'H') return Key::home;
                if (c == 'F') return Key::end;
                continue;
            }
#endif
            switch (c) {
            case 3: return Key::interrupt;
            case ' ': case '\r': case '\n': case 'r': case 'R': return Key::toggle;
            case 'q': case 'Q': return Key::quit;
            case 's': case 'S': return Key::save;
            case 'w': case 'W': return Key::wav;
            case 'k': case 'K': return Key::older;
            case 'j': case 'J': return Key::newer;
            case 'c': case 'C': return Key::chords;
            }
        }
    }
};
} // namespace terminal
