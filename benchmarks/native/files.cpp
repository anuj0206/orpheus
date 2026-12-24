// Write raw traces only to the ignored build tree. Audio stays local.
#include "orpheus/transcription.hpp"
#include <nlohmann/json.hpp>
#include <chrono>
#include <fstream>
#include <iostream>

using namespace orpheus;
using nlohmann::json;
using Clock = std::chrono::steady_clock;

namespace {
double elapsed(Clock::time_point t) {
    return std::chrono::duration<double, std::milli>(Clock::now()-t).count();
}
} // namespace

int main(int argc, char** argv) try {
    if (argc < 5) throw std::invalid_argument("usage: orpheus-files MODEL DIR MODE WAV [WAV...]");
    const std::filesystem::path dir(argv[2]);
    const std::string mode(argv[3]);
    std::filesystem::create_directories(dir);
    const auto startup = Clock::now();
    WindowTranscriber engine(argv[1]);
    const double load = elapsed(startup);
    for (int i = 4; i < argc; ++i) {
        const std::string key = std::filesystem::path(argv[i]).stem().string();
        const auto path = dir / (key + "-" + mode);
        Options options;
        AudioOptions audio;
        std::vector<int> reference;
        if (mode == "tokens") options.prompt = PromptMode::tokens;
        else if (mode == "centered") options.schedule = Schedule::centered;
        else if (mode == "linear") audio.resampler = Resampler::linear;
        else if (mode == "shuffle") options.shuffle_seed = 42;
        else if (mode == "reference") {
            std::ifstream in(dir / (key+"-prompt.json"));
            reference = json::parse(in).get<std::vector<int>>();
        } else if (mode != "timeline") throw std::invalid_argument("invalid mode");
        std::vector<std::vector<int>> prompts, raw;
        std::vector<int> complete;
        Session session([&](WindowRequest request) {
            if (!reference.empty() && request.origin == 10*sample_rate)
                request.prompt = reference;
            auto result = engine.transcribe(request);
            prompts.emplace_back(request.prompt.begin(), request.prompt.end());
            raw.push_back(result.tokens);
            complete.push_back(result.complete_tokens);
            return result;
        }, options);
        const auto start = Clock::now();
        read_audio(argv[i], audio, [&](auto part) { return session.push(part); });
        const auto& result = session.finish();
        if (!result.complete()) throw std::runtime_error("incomplete " + key + " " + result.error);
        write_midi(path.string()+".mid", result);
        const auto ms = elapsed(start);
        json row{{"window",key}, {"mode",mode}, {"load_ms",load}, {"ms",ms},
                 {"inference_ms",result.stats.inference_ms}, {"prompt_ms",result.stats.prompt_ms},
                 {"retries",result.stats.retries}, {"calls",result.stats.calls}, {"samples",result.samples}};
        std::cout << row.dump() << std::endl;
        row["prompts"] = prompts;
        row["raw"] = raw;
        row["complete_tokens"] = complete;
        row["events"] = json::array();
        for (const auto& e : result.events)
            row["events"].push_back({int(e.value.kind), e.value.sample, e.value.pitch, e.value.velocity,
                                     e.note_id, reason_name(e.reason)});
        std::ofstream out(path.string()+".json");
        out.exceptions(std::ios::badbit | std::ios::failbit);
        out << row.dump();
    }
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
