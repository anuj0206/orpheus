#include "audio/capture.hpp"
#include "live_console.hpp"
#include <charconv>
#include <chrono>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <thread>

namespace {
using namespace orpheus;
using Path = std::filesystem::path;
using Clock = std::chrono::steady_clock;

constexpr auto help = R"(Usage: orpheus live [--device N | --replay FILE] [options]
       orpheus live --list-devices

  --device N          Capture from the numbered microphone (default: system input)
  --replay FILE       Feed WAV, FLAC or MP3 at real speed instead of opening a mic
  --lookahead MS      Future audio for each 50 ms update (default 100, range 0-2000)
  --events            Print timestamped events instead of the dashboard
  --duration SECONDS  Stop automatically after a positive whole number of seconds
  -o FILE.mid         Refine the performance offline after stopping and export MIDI
  --save-wav FILE     Keep the 16 kHz mono float recording
  --model PATH        Prepared model (default ORPHEUS_MODEL or build/piano-int8.safetensors)
  --force             Replace existing outputs

Press Ctrl+C to stop. On Windows, Enter or Q also stops the preview.
Without output options, the preview saves no files. Redirected stdout uses event mode.
)";

struct Settings {
    bool list{}, events{}, force{};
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
} // namespace

int live_command(int argc, char** argv) {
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
    {
        std::unique_ptr<audio::Capture> mic;
        std::string source;
        if (s.replay.empty()) {
            mic = std::make_unique<audio::Capture>(s.device);
            source = mic->name() + "  " + std::to_string(mic->rate()) + " Hz";
        } else {
            auto name = s.replay.filename().u8string();
            source = "Replay  " + std::string(name.begin(), name.end());
        }
        std::cerr << "Loading Orpheus and warming up the GPU...\n";
        auto runner = live::preview_decoder(s.model);
        terminal::Display display(false, s.lookahead, source);
        live::Preview preview(std::move(runner), [&](const auto& u) { display.update(u); }, s.lookahead);
        {
            terminal::Console console(s.events);
            display.dashboard = console.dashboard();
            if (!display.dashboard) std::cerr << source << "  |  50 ms updates, " << s.lookahead
                                              << " ms lookahead. Ctrl+C to stop.\n";
            else display.update({});
            auto stop = [&] { return console.stop() || preview.received() >= s.limit; };
            auto consume = [&](std::span<const float> input) {
                input = input.first(std::min<std::int64_t>(input.size(), s.limit-preview.received()));
                if (retain) recording.insert(recording.end(), input.begin(), input.end());
                preview.push(input);
            };
            if (mic) mic->run(stop,consume);
            else replay(s, stop,consume);
            preview.finish();
        }
        display.summary(preview.received());
    } // release the preview decoder before creating the offline workspace

    if (!retain) return 0;
    if (recording.empty()) throw std::runtime_error("no audio captured");
    check_outputs(s);
    if (!s.wav.empty()) {
        save_wav(s.wav,recording);
        std::cerr << "WAV written to " << s.wav << '\n';
    }
    if (!s.midi.empty()) {
        std::cerr << "Refining captured audio with offline transcription...\n";
        WindowTranscriber engine(s.model);
        auto refine = [&](Schedule schedule) {
            Session session(engine, Options{.schedule = schedule});
            session.push(recording);
            return std::move(session).take_result();
        };
        auto result = refine(Schedule::first_twenty);
        if (!result.gaps.empty() && !result.cancelled && result.error.empty()) {
            // Very short takes can loop in the padded region. Change the
            // context, keeping the original sample clock and the same GPU model.
            std::cerr << "Retrying offline refinement with centered windows.\n";
            result = refine(Schedule::centered);
        }
        if (!result.complete()) {
            for (const auto& gap : result.gaps)
                std::cerr << "Gap at " << gap.interval.begin/double(sample_rate)
                          << " s (" << stop_name(gap.stop) << ")\n";
            throw std::runtime_error("offline refinement incomplete, MIDI not written. "+result.error);
        }
        write_midi(s.midi,result);
        std::cerr << "MIDI written to " << s.midi << '\n';
    }
    return 0;
}
