// M7 planning probe. Keep raw token traces in the ignored build directory.
#include "decoder_fixture.hpp"
#include "inference/window.hpp"
#include <nlohmann/json.hpp>
#include <algorithm>
#include <chrono>
#include <iostream>

using namespace orpheus;
using namespace orpheus::inference;
using namespace orpheus::inference::fixture;
using nlohmann::json;
using Clock = std::chrono::steady_clock;

namespace {
struct Trial {
    Result result;
    double wall_ms;
    json timing() const {
        return {{"wall_ms", wall_ms}, {"audio_prefill_ms", result.prefill_ms},
                {"decode_ms", result.decode_ms}, {"steps", result.steps}, {"stop", name(result.stop)}};
    }
};

// Rebuild from the interrupted call alone. Only a budget stop can be remedied
// by extending the budget without changing the audio or shortening history.
bool resumable(std::size_t prompt, const Result& partial) {
    return partial.stop == Stop::budget && partial.complete > 0 &&
           prompt + partial.complete < sequence_limit;
}

Trial run(Decoder& decoder, std::span<const float> pcm, std::span<const int> prompt,
          int budget, const Result* partial = nullptr) {
    const auto begin = Clock::now();
    std::vector<int> rebuilt;
    if (partial) {
        require(resumable(prompt.size(), *partial), "no safe budget restart");
        rebuilt.assign(prompt.begin(), prompt.end());
        rebuilt.insert(rebuilt.end(), partial->tokens.begin(), partial->tokens.begin() + partial->complete);
        prompt = rebuilt;
    }
    auto request = Request::bulk({}, prompt, Workload::offline);
    request.budget = budget;
    auto result = decoder.generate_audio(request, pcm);
    if (partial) {
        result.tokens.insert(result.tokens.begin(), partial->tokens.begin(),
                             partial->tokens.begin() + partial->complete);
        result.complete += partial->complete;
    }
    const auto ms = std::chrono::duration<double, std::milli>(Clock::now() - begin).count();
    return {std::move(result), ms};
}

bool complete(const Result& result) {
    return window_result(result, {0, output_limit}, 0).complete;
}
} // namespace

int main(int argc, char** argv) try {
    require(argc >= 6, "usage: orpheus-recovery MODEL REPEATS SILENCE_PCM PROMPT_DIR PCM [PCM ...]");
    const int repeats = std::stoi(argv[2]);
    require(repeats > 0, "invalid repeat count");
    auto model = std::make_shared<Model>(Model::load(argv[1]));
    const std::string mode = precision_name(model->precision());
    Decoder decoder(model, {.audio_input = true});
    int driver{}, runtime{};
    check(cudaDriverGetVersion(&driver));
    check(cudaRuntimeGetVersion(&runtime));
    const std::vector<int> bos{0};
    SafeFile silence(argv[3]);
    const auto quiet = read<float>(silence, "pcm", {window_size});
    const auto loop = run(decoder, quiet, bos, capacity).result;
    require(loop.stop == Stop::repetition && !loop.complete && !resumable(1, loop),
            "repetition should yield no restart");
    std::cout << json{{"device", current_device().name}, {"driver_api", driver}, {"runtime", runtime},
                      {"mode", mode}, {"repeats", repeats}, {"warmups_per_input", 1},
                      {"samples", window_size}, {"silence_stop", name(loop.stop)},
                      {"silence_steps", loop.steps}}.dump() << std::endl;

    int order = 0;
    for (int i = 5; i < argc; ++i) {
        const auto key = std::filesystem::path(argv[i]).stem().string();
        SafeFile audio(argv[i]);
        SafeFile fixture_file(std::filesystem::path(argv[4]) / (mode + "-" + key + ".safetensors"));
        const auto pcm = read<float>(audio, "pcm", {window_size});
        const auto prompt = ids(fixture_file, "prompt");
        const auto full = run(decoder, pcm, prompt, capacity).result;
        require(complete(full), "reference did not finish");
        if (i == 5) {
            auto first = run(decoder, pcm, prompt, 1).result;
            require(first.stop == Stop::budget && !resumable(prompt.size(), first), "partial opener");
        }
        for (int quarter : {1, 2, 3}) {
            const int cut = full.steps * quarter / 4;
            for (int rep = 0; rep < repeats; ++rep) {
                const auto initial = run(decoder, pcm, prompt, cut);
                const auto& prefix = initial.result;
                require(resumable(prompt.size(), prefix), "missing prefix");
                require(!resumable(sequence_limit - prefix.complete, prefix), "capacity guard");
                require(std::ranges::equal(prefix.tokens, std::span(full.tokens).first(cut)),
                        "interrupted generation differs from control");
                const bool d_first = order++ % 2 != 0;
                auto a = run(decoder, pcm, prompt, capacity, d_first ? &prefix : nullptr);
                auto b = run(decoder, pcm, prompt, capacity, d_first ? nullptr : &prefix);
                const auto& c = d_first ? b : a;
                const auto& d = d_first ? a : b;
                matching(full, c.result);
                const bool exact = d.result.tokens == full.tokens && d.result.stop == full.stop;
                json row{{"window", key}, {"cut_pct", quarter * 25}, {"repeat", rep}, {"d_first", d_first},
                         {"prompt", prompt.size()}, {"kept", prefix.complete}, {"cut", cut},
                         {"initial", initial.timing()}, {"C", c.timing()}, {"D", d.timing()},
                         {"d_complete", complete(d.result)}, {"d_exact", exact}};
                if (!exact || !rep) {
                    row["reference"] = full.tokens;
                    row["recovered"] = d.result.tokens;
                    row["usable"] = d.result.complete;
                }
                std::cout << row.dump() << std::endl;
            }
        }
    }
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
