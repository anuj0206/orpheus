#include "orpheus/transcription.hpp"
#include <nlohmann/json.hpp>
#include <charconv>
#include <chrono>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string_view>

int live_command(int argc, char** argv);

namespace {
using namespace orpheus;
using json = nlohmann::json;
using Path = std::filesystem::path;
using Clock = std::chrono::steady_clock;

const char* usage = R"(Usage: orpheus                    Open the interactive piano recorder
       orpheus live [--device N | --replay FILE] [-o OUTPUT.mid] [options]
       orpheus live --help
       orpheus transcribe INPUT [-o OUTPUT.mid] [options]

File transcription options
  --model PATH            Prepared model (default ORPHEUS_MODEL or build/piano-int8.safetensors)
  --json PATH             Save timed events, diagnostics and coverage
  --channel average|left|right
  --resampler sinc|linear
  --schedule first|centered
  --prompt timeline|tokens
  --silence exact|adaptive|fixed|off
  --timeout-ms N          Unresolved note timeout (default 35000)
  --silence-note-ms N     Infer endings after digital silence (0 disables)
  --silence-pedal-ms N    Independently infer pedal up (0 disables)
  --strict                Stop after an unrecovered interval
  --allow-partial         Export finalized pairs from incomplete runs
  --quiet                 Suppress progress
  --force                 Replace existing output files
)";

struct Settings {
    Path input, output, model, report;
    Options options;
    AudioOptions audio;
    bool partial{}, quiet{}, force{};
};

bool same(const Path& a, const Path& b) {
    return std::filesystem::absolute(a).lexically_normal() == std::filesystem::absolute(b).lexically_normal()
        || (std::filesystem::exists(a) && std::filesystem::exists(b) && std::filesystem::equivalent(a,b));
}

Settings parse(int argc, char** argv) {
    Settings cfg;
    if (argc < 3 || std::string_view(argv[1]) != "transcribe") throw std::invalid_argument(usage);
    cfg.input = std::filesystem::u8path(argv[2]);
    cfg.output = cfg.input;
    cfg.output.replace_extension(".mid");
    const auto env = std::getenv("ORPHEUS_MODEL");
    cfg.model = env ? Path(env) : Path("build/piano-int8.safetensors");
    for (int i = 3; i < argc; ++i) {
        const std::string_view key(argv[i]);
        auto value = [&]() -> std::string_view {
            if (++i == argc) throw std::invalid_argument("missing value for " + std::string(key));
            return argv[i];
        };
        auto number = [&]() {
            const auto v = value();
            int n{};
            auto [end, ec] = std::from_chars(v.data(), v.data()+v.size(), n);
            if (ec != std::errc{} || end != v.data()+v.size() || n < 0)
                throw std::invalid_argument("invalid duration");
            return n;
        };
        if (key == "-o" || key == "--output") cfg.output = std::filesystem::u8path(value());
        else if (key == "--model") cfg.model = std::filesystem::u8path(value());
        else if (key == "--json") cfg.report = std::filesystem::u8path(value());
        else if (key == "--strict") cfg.options.strict = true;
        else if (key == "--allow-partial") cfg.partial = true;
        else if (key == "--quiet") cfg.quiet = true;
        else if (key == "--force") cfg.force = true;
        else if (key == "--timeout-ms") cfg.options.timeout_ms = number();
        else if (key == "--silence-note-ms") cfg.options.silence_note_ms = number();
        else if (key == "--silence-pedal-ms") cfg.options.silence_pedal_ms = number();
        else if (key == "--channel") {
            auto v = value();
            if (v == "left") cfg.audio.channel = Channel::left;
            else if (v == "right") cfg.audio.channel = Channel::right;
            else if (v != "average") throw std::invalid_argument("invalid channel");
        } else if (key == "--resampler") {
            auto v = value();
            if (v == "linear") cfg.audio.resampler = Resampler::linear;
            else if (v != "sinc") throw std::invalid_argument("invalid resampler");
        } else if (key == "--schedule") {
            auto v = value();
            if (v == "centered") cfg.options.schedule = Schedule::centered;
            else if (v != "first") throw std::invalid_argument("invalid schedule");
        } else if (key == "--prompt") {
            auto v = value();
            if (v == "tokens") cfg.options.prompt = PromptMode::tokens;
            else if (v != "timeline") throw std::invalid_argument("invalid prompt");
        } else if (key == "--silence") {
            auto v = value();
            if (v == "off") cfg.options.silence = SilenceMode::off;
            else if (v == "fixed") cfg.options.silence = SilenceMode::fixed;
            else if (v == "adaptive") cfg.options.silence = SilenceMode::adaptive;
            else if (v != "exact") throw std::invalid_argument("invalid silence mode");
        } else throw std::invalid_argument("unknown option " + std::string(key));
    }
    if (!std::filesystem::is_regular_file(cfg.input)) throw std::invalid_argument("missing input file");
    if (cfg.output.empty() || (!cfg.report.empty() && same(cfg.report, cfg.output)))
        throw std::invalid_argument("expected distinct MIDI and JSON paths");
    for (const auto& path : {cfg.output, cfg.report}) {
        if (path.empty()) continue;
        if (same(path, cfg.input) || same(path, cfg.model))
            throw std::invalid_argument("cannot overwrite input or model");
        if (std::filesystem::exists(path) && (!cfg.force || !std::filesystem::is_regular_file(path)))
            throw std::invalid_argument("output exists, use --force to replace a regular file");
    }
    return cfg;
}

json describe(const TimedEvent& e) {
    using Kind = TimedEvent::Kind;
    const char* kind = e.kind == Kind::note_on ? "note_on" : e.kind == Kind::note_end ? "note_end" :
                       e.kind == Kind::pedal_up ? "pedal_up" : "pedal_down";
    json item{{"kind",kind}, {"sample",e.sample}, {"time_ms",e.sample / 16.0}};
    if (e.pitch >= 0) item["pitch"] = e.pitch;
    if (e.kind == Kind::note_on) item["velocity"] = e.velocity;
    return item;
}

void report(const Path& path, const Transcript& r, double load, double ms, bool exported) {
    const auto& s = r.stats;
    json j{{"sample_rate",sample_rate}, {"samples",r.samples}, {"complete",r.complete()},
           {"error",r.error}, {"cancelled",r.cancelled}, {"midi_written",exported},
           {"load_ms",load}, {"transcription_ms",ms}, {"inference_ms",s.inference_ms},
           {"prompt_ms",s.prompt_ms}, {"realtime_factor",r.samples ? ms*16/r.samples : 0},
           {"intervals",s.intervals}, {"calls",s.calls}, {"retries",s.retries}, {"skipped",s.skipped},
           {"adaptive_candidates",s.adaptive_candidates}, {"duplicates",s.duplicates},
           {"close_strikes",s.close_strikes}, {"orphan_ends",s.orphan_ends},
           {"shortened_prompts",s.shortened_prompts}, {"gaps",json::array()}, {"events",json::array()}};
    for (const auto& gap : r.gaps) {
        json item{{"begin",gap.interval.begin}, {"end",gap.interval.end},
                  {"stop",stop_name(gap.stop)}, {"partial",json::array()}};
        for (const auto& e : gap.partial) item["partial"].push_back(describe(e));
        j["gaps"].push_back(std::move(item));
    }
    for (const auto& e : r.events) {
        auto item = describe(e.value);
        item["id"] = e.id;
        if (e.note_id) item["note_id"] = e.note_id;
        item["reason"] = reason_name(e.reason);
        j["events"].push_back(std::move(item));
    }
    std::ofstream file;
    file.exceptions(std::ios::failbit | std::ios::badbit);
    file.open(path);
    file << j.dump(2) << '\n';
    file.close();
}
} // namespace

int run(int argc, char** argv) try {
    if (argc == 1) return live_command(argc, argv);
    if (argc >= 2 && std::string_view(argv[1]) == "live") return live_command(argc, argv);
    if ((argc == 2 && std::string_view(argv[1]) == "--help") ||
        (argc == 3 && std::string_view(argv[1]) == "transcribe" && std::string_view(argv[2]) == "--help")) {
        std::cout << usage;
        return 0;
    }
    auto cfg = parse(argc, argv);
    if (!cfg.quiet) cfg.options.progress = [](std::int64_t at, const Statistics& s) {
        std::cerr << "\rProcessed " << double(at)/sample_rate << " s, "
                  << s.calls << " calls, " << s.skipped << " skipped" << std::flush;
    };
    const auto start = Clock::now();
    WindowTranscriber engine(cfg.model);
    const auto ready = Clock::now();
    const auto result = transcribe_file(engine, cfg.input, cfg.options, cfg.audio);
    const double ms = std::chrono::duration<double, std::milli>(Clock::now()-ready).count();
    const double load = std::chrono::duration<double, std::milli>(ready-start).count();
    if (!cfg.quiet) std::cerr << '\n';
    for (const auto& gap : result.gaps)
        std::cerr << "Incomplete samples [" << gap.interval.begin << ", " << gap.interval.end
                  << ") " << stop_name(gap.stop) << '\n';
    if (!result.error.empty()) std::cerr << result.error << '\n';
    const bool write = result.complete() || (cfg.partial && !result.events.empty());
    if (write) write_midi(cfg.output, result, cfg.partial);
    if (!cfg.report.empty()) report(cfg.report, result, load, ms, write);
    std::cout << (result.complete() ? "Complete" : "Incomplete") << ", " << std::fixed << std::setprecision(2)
              << result.samples / double(sample_rate) << " s read, " << load/1000 << " s load, "
              << ms/1000 << " s transcription, " << result.stats.inference_ms/1000 << " s inference, "
              << result.samples / (16*ms) << "x real time, "
              << (write ? "MIDI written" : "no MIDI written") << '\n';
    return result.complete() ? 0 : result.error.empty() ? 2 : 1;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}

#ifdef _WIN32
int wmain(int argc, wchar_t** argv) {
    std::vector<std::u8string> args;
    std::vector<char*> pointers;
    args.reserve(argc);
    for (int i = 0; i < argc; ++i) {
        args.push_back(Path(argv[i]).u8string());
        pointers.push_back(reinterpret_cast<char*>(args.back().data()));
    }
    return run(argc, pointers.data());
}
#else
int main(int argc, char** argv) { return run(argc, argv); }
#endif
