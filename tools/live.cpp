#include "audio/capture.hpp"
#include "live_display.hpp"
#include <charconv>
#include <chrono>
#include <cstdlib>
#include <ctime>
#include <fstream>
#include <limits>
#include <thread>

namespace {
using namespace orpheus;
using Path = std::filesystem::path;
using Clock = std::chrono::steady_clock;

constexpr auto help = R"(Usage: orpheus
       orpheus live [--device N | --replay FILE] [options]
       orpheus live --list-devices

  Space starts and stops a take. Review with Up and Down, S saves refined MIDI,
  W saves WAV and Q quits. Starting again replaces the take in memory.

  --device N          Capture from the numbered microphone (default: system input)
  --replay FILE       Feed WAV, FLAC or MP3 at real speed instead of opening a mic
  --interactive       Use the recorder even with replay or a duration limit
  --lookahead MS      Future audio for each 50 ms update (default 100, range 0-2000)
  --events            Print timestamped events instead of the dashboard
  --duration SECONDS  Stop automatically after a positive whole number of seconds
  -o FILE.mid         Refine the performance offline after stopping and export MIDI
  --save-wav FILE     Keep the 16 kHz mono float recording
  --model PATH        Prepared model (default ORPHEUS_MODEL or build/piano-int8.safetensors)
  --force             Replace existing outputs

Replay, duration, named outputs and event logs default to a single automatic take.
Press Ctrl+C, Enter or Q to stop it. Redirected stdout uses event mode.
)";

struct Settings {
    bool list{}, events{}, force{}, interactive{};
    int lookahead = 100;
    std::optional<unsigned> device;
    std::int64_t limit = std::numeric_limits<std::int64_t>::max();
    Path model, replay, midi, wav;
};

bool same_path(const Path& a, const Path& b) {
    if (a.empty() || b.empty()) return false;
    if (std::filesystem::exists(a) && std::filesystem::exists(b)) return std::filesystem::equivalent(a,b);
    auto x = std::filesystem::weakly_canonical(std::filesystem::absolute(a));
    auto y = std::filesystem::weakly_canonical(std::filesystem::absolute(b));
#ifdef _WIN32
    return _wcsicmp(x.c_str(), y.c_str()) == 0;
#else
    return x == y;
#endif
}

void check_outputs(const Settings& s) {
    if (same_path(s.wav,s.midi)) throw std::invalid_argument("WAV and MIDI require separate paths");
    for (const auto& p : {s.wav,s.midi}) {
        if (p.empty()) continue;
        if (same_path(p,s.model) || same_path(p,s.replay))
            throw std::invalid_argument("cannot overwrite the model or input recording");
        if (!p.has_filename() || (p.has_parent_path() && !std::filesystem::is_directory(p.parent_path())))
            throw std::invalid_argument("missing output directory or filename");
        if (std::filesystem::exists(p) && (!s.force || !std::filesystem::is_regular_file(p)))
            throw std::invalid_argument("output exists, use --force to replace a regular file");
    }
}

Settings parse_live(int argc, char** argv) {
    Settings s;
    auto* env = std::getenv("ORPHEUS_MODEL");
    s.model = env ? Path(env) : Path("build/piano-int8.safetensors");
    for (int i = 2; i < argc; ++i) {
        std::string_view key(argv[i]);
        auto value = [&]() -> std::string_view {
            if (++i >= argc || !*argv[i]) throw std::invalid_argument("missing value for " + std::string(key));
            return argv[i];
        };
        auto number = [&]() {
            auto text = value();
            int v{};
            const auto end = text.data()+text.size();
            auto [p,ec] = std::from_chars(text.data(),end,v);
            if (ec != std::errc{} || p != end || v < 0)
                throw std::invalid_argument("invalid number for " + std::string(key));
            return v;
        };
        if (key == "--list-devices") s.list = true;
        else if (key == "--device") s.device = unsigned(number());
        else if (key == "--replay") s.replay = std::filesystem::u8path(value());
        else if (key == "--events") s.events = true;
        else if (key == "--interactive") s.interactive = true;
        else if (key == "--force") s.force = true;
        else if (key == "--model") s.model = std::filesystem::u8path(value());
        else if (key == "--save-wav") s.wav = std::filesystem::u8path(value());
        else if (key == "-o" || key == "--output") s.midi = std::filesystem::u8path(value());
        else if (key == "--lookahead") s.lookahead = number();
        else if (key == "--duration") {
            s.limit = std::int64_t(number()) * sample_rate;
            if (!s.limit) throw std::invalid_argument("duration must be positive");
        } else throw std::invalid_argument("unknown live option " + std::string(key));
    }
    if (s.list && argc != 3) throw std::invalid_argument("use live --list-devices by itself");
    if (s.device && !s.replay.empty()) throw std::invalid_argument("choose either --device or --replay");
    if (s.interactive && (s.events || !s.wav.empty() || !s.midi.empty()))
        throw std::invalid_argument("interactive mode uses the dashboard and manual saves, omit --events, -o and --save-wav");
    if (s.lookahead > 2000) throw std::invalid_argument("lookahead must be between 0 and 2000 ms");
    if (!s.replay.empty() && !std::filesystem::is_regular_file(s.replay))
        throw std::invalid_argument("missing replay file");
    check_outputs(s);
    return s;
}

void save_wav(const Path& path, std::span<const float> pcm) {
    if (pcm.size_bytes() > std::numeric_limits<std::uint32_t>::max()-36)
        throw std::length_error("recording exceeds WAV size limit");
    std::ofstream out;
    out.exceptions(std::ios::badbit | std::ios::failbit);
    out.open(path, std::ios::binary);
    auto word = [&](std::uint32_t n, int width=4) {
        out.write(reinterpret_cast<const char*>(&n), width);
    };
    const auto size = std::uint32_t(pcm.size_bytes());
    out << "RIFF";
    word(size+36);
    out << "WAVEfmt ";
    word(16); word(3,2); word(1,2); word(sample_rate); word(sample_rate*4); word(4,2); word(32,2);
    out << "data";
    word(size);
    out.write(reinterpret_cast<const char*>(pcm.data()), size);
    out.close();
}

// Replay shares the preview session and output path with microphone capture.
// Anchor the clock once, so inference time never adds to the next release time.
void replay(const Settings& s, const std::function<bool()>& stop,
            const std::function<void(std::span<const float>)>& consume) {
    std::array<float, live::step> pending{};
    std::size_t used = 0;
    std::int64_t released = 0;
    auto start = Clock::now();
    auto send = [&] {
        released += used;
        std::this_thread::sleep_until(start+std::chrono::microseconds(released*1000000/sample_rate));
        if (!stop()) consume(std::span(pending).first(used));
        used = 0;
    };
    read_audio(s.replay, {}, [&](auto input) {
        while (!input.empty() && !stop()) {
            const auto n = std::min(input.size(), pending.size()-used);
            std::copy_n(input.begin(), n, pending.begin()+used);
            used += n;
            input = input.subspan(n);
            if (used == pending.size()) send();
        }
        return !stop();
    });
    if (used && !stop()) send();
}

void export_take(const Settings& s, const std::vector<float>& recording, bool interactive) {
    if (recording.empty()) throw std::runtime_error("no audio captured");
    check_outputs(s);
    if (!s.wav.empty()) {
        save_wav(s.wav,recording);
        if (!interactive) std::cerr << "WAV written to " << s.wav << '\n';
    }
    if (s.midi.empty()) return;
    if (!interactive) std::cerr << "Refining captured audio with offline transcription...\n";
    WindowTranscriber engine(s.model);
    auto refine = [&](Schedule schedule) {
        Session session(engine, Options{.schedule = schedule});
        session.push(recording);
        return std::move(session).take_result();
    };
    auto result = refine(Schedule::first_twenty);
    if (!result.gaps.empty() && !result.cancelled && result.error.empty()) {
        if (!interactive) std::cerr << "Retrying offline refinement with centered windows.\n";
        result = refine(Schedule::centered);
    }
    if (!result.complete()) {
        if (!interactive)
            for (const auto& gap : result.gaps)
                std::cerr << "Gap at " << gap.interval.begin/double(sample_rate)
                          << " s (" << stop_name(gap.stop) << ")\n";
        throw std::runtime_error("Offline refinement incomplete. MIDI not written. "+result.error);
    }
    if (interactive) check_outputs(s);
    write_midi(s.midi,result);
    if (!interactive) std::cerr << "MIDI written to " << s.midi << '\n';
}

using terminal::Key;
using terminal::State;
using terminal::Console;
using terminal::Display;

std::string source_name(const Settings& s) {
    if (s.replay.empty())
        return s.device ? "Microphone "+std::to_string(*s.device) : "Default microphone";
    auto name = s.replay.filename().u8string();
    return "Replay  " + std::string(name.begin(), name.end());
}

// The GPU remains on the inference thread. Only the splash writes to the
// terminal while the model is loading, and it joins before the first draw.
WindowRunner warmup(const Settings& s, Console& console) {
    if (!console.dashboard()) {
        std::cerr << "Loading Orpheus and warming up the GPU...\n";
        return live::preview_decoder(s.model);
    }
    std::jthread splash([&](std::stop_token stop) {
        for (int tick=0; tick<20 || !stop.stop_requested(); ++tick) {
            const auto size = console.size();
            console.draw(size,terminal::intro(size,tick));
            std::this_thread::sleep_for(std::chrono::milliseconds(45));
        }
    });
    return live::preview_decoder(s.model);
}

void record(const Settings& s, Console& console, const WindowRunner& runner, Display& display,
            std::vector<float>* recording, std::unique_ptr<audio::Capture> mic) {
    if (mic) display.source = mic->name() + "  " + std::to_string(mic->rate()) + " Hz";
    if (!display.dashboard)
        std::cerr << display.source << "  |  50 ms updates, " << s.lookahead
                  << " ms lookahead. Ctrl+C to stop.\n";
    display.state = State::recording;
    display.draw(console);
    live::Preview preview(runner, [&](const auto& u) {
        display.update(u);
        display.draw(console);
    }, s.lookahead);
    bool stopped = false;
    auto stop = [&] {
        if (stopped || preview.received() >= s.limit) return true;
        const auto key = console.key();
        stopped = key == Key::toggle || key == Key::quit || key == Key::interrupt;
        if (!stopped && key!=Key::none && display.dashboard) {
            display.navigate(key,console.size());
            display.draw(console);
        }
        return stopped;
    };
    auto consume = [&](std::span<const float> input) {
        input = input.first(std::min<std::int64_t>(input.size(),s.limit-preview.received()));
        if (recording) recording->insert(recording->end(),input.begin(),input.end());
        preview.push(input);
    };
    if (mic) mic->run(stop,consume);
    else replay(s,stop,consume);
    preview.finish();
}

std::string unused_name() {
    const auto now = std::time(nullptr);
    std::ostringstream name;
    name << "orpheus-" << std::put_time(std::localtime(&now),"%Y%m%d-%H%M%S");
    for (int i=0;;++i) {
        auto stem = name.str() + (i ? "-"+std::to_string(i) : "");
        if (!std::filesystem::exists(stem+".mid") && !std::filesystem::exists(stem+".wav"))
            return stem;
    }
}

void studio(const Settings& s, Console& console, WindowRunner runner, std::vector<Path>& exports) {
    Display display(true,s.lookahead,source_name(s));
    display.interactive = true;
    std::vector<float> recording;
    std::string stem;
    int takes = 0;
    bool midi_saved = false, wav_saved = false;
    auto refresh = [&] {
        display.draw(console);
    };
    auto message = [&](std::string text, bool error=false) {
        display.notice = std::move(text);
        display.warning = error;
        refresh();
    };
    refresh();
    auto dimensions = console.size();
    for (;;) {
        const Key key = console.key();
        if (key==Key::quit || key==Key::interrupt) break;
        if (key==Key::none) {
            std::this_thread::sleep_for(std::chrono::milliseconds(30));
            if (dimensions != console.size()) {
                dimensions = console.size();
                refresh();
            }
            continue;
        }
        if (key==Key::toggle) {
            try {
                // Establish the input before discarding the preceding take.
                if (!runner) {
                    message("Warming up the live decoder…");
                    runner = live::preview_decoder(s.model);
                }
                std::unique_ptr<audio::Capture> mic;
                if (s.replay.empty()) mic = std::make_unique<audio::Capture>(s.device);
                display = Display(true,s.lookahead,source_name(s));
                display.interactive = true;
                display.take = ++takes;
                recording.clear();
                stem.clear();
                midi_saved = wav_saved = false;
                record(s,console,runner,display,&recording,std::move(mic));
                display.state = recording.empty() ? State::ready : State::review;
                if (recording.empty()) message("No audio received. Press Space to try again.",true);
                else refresh();
            } catch (const std::exception& e) {
                display.state = recording.empty() ? State::ready : State::review;
                message(e.what(),true);
            }
            continue;
        }
        if (display.state != State::review) continue;
        if (key==Key::save || key==Key::wav) {
            const bool midi = key==Key::save;
            auto& saved = midi ? midi_saved : wav_saved;
            if (saved) {
                message("Already saved  "+stem+(midi ? ".mid" : ".wav"));
                continue;
            }
            try {
                if (stem.empty()) stem = unused_name();
                auto dest = s;
                dest.force = false;
                auto& path = midi ? dest.midi : dest.wav;
                path = stem+(midi ? ".mid" : ".wav");
                display.state = State::saving;
                message(midi ? "Refining this take for MIDI…" : "Writing audio…");
                // As in one-shot mode, only one GPU workspace is resident.
                if (midi) runner = {};
                export_take(dest,recording,true);
                saved = true;
                exports.push_back(path);
                display.state = State::review;
                message("Saved  "+path.string());
            } catch (const std::exception& e) {
                display.state = State::review;
                message(e.what(),true);
            }
        } else {
            display.navigate(key,console.size());
            refresh();
        }
    }
}
} // namespace

int live_command(int argc, char** argv) {
    if (argc == 1 && !terminal::tty()) { std::cout << help; return 0; }
    if (argc == 3 && std::string_view(argv[2]) == "--help") {
        std::cout << help;
        return 0;
    }
    const auto s = parse_live(argc,argv);
    if (s.list) {
        const auto inputs = audio::microphones();
        if (inputs.empty()) std::cout << "No microphones available. Use --replay FILE to test.\n";
        for (std::size_t i = 0; i < inputs.size(); ++i)
            std::cout << i << "  " << inputs[i].name << (inputs[i].is_default ? "  (default)" : "") << '\n';
        return 0;
    }

    std::vector<float> recording;
    const bool retain = !s.wav.empty() || !s.midi.empty();
    const bool automatic = retain || !s.replay.empty() || s.limit != std::numeric_limits<std::int64_t>::max();
    Display display(false,s.lookahead,source_name(s));
    std::vector<Path> exports;
    bool recorder = false;
    {
        Console console(s.events);
        if ((s.interactive || argc==1) && !console.interactive())
            throw std::runtime_error("interactive mode requires a terminal with keyboard input and ANSI support");
        recorder = console.interactive() && (s.interactive || !automatic);
        auto runner = warmup(s,console);
        if (recorder) studio(s,console,std::move(runner),exports);
        else {
            display.dashboard = console.dashboard();
            std::unique_ptr<audio::Capture> mic;
            if (s.replay.empty()) mic = std::make_unique<audio::Capture>(s.device);
            record(s,console,runner,display,retain ? &recording : nullptr,std::move(mic));
        }
    }
    if (recorder) {
        for (const auto& path : exports) std::cerr << "Saved " << std::filesystem::absolute(path) << '\n';
    } else {
        display.summary(display.received);
        if (retain) export_take(s,recording,false);
    }
    return 0;
}
