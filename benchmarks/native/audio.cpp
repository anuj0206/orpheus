// Local diagnostic only. Redirect raw JSONL to an ignored directory.
#include "decoder_fixture.hpp"
#include "ops/audio.hpp"
#include <nlohmann/json.hpp>
#include <iostream>

using namespace orpheus;
using namespace orpheus::inference;
using namespace orpheus::inference::fixture;
using nlohmann::json;

int main(int argc, char** argv) try {
    require(argc >= 5, "usage: orpheus-audio-check MODEL ARIA_TRACE_DIR PCM_FIXTURE [PCM_FIXTURE ...]");
    auto model = std::make_shared<Model>(Model::load(argv[1]));
    const std::string mode = precision_name(model->precision());
    Decoder decoder(model, {.audio_input = true});
    std::vector<float> embedding(ops::audio_rows * ops::audio_width);
    for (int i = 3; i < argc; ++i) {
        const auto key = std::filesystem::path(argv[i]).stem().string();
        SafeFile audio(argv[i]);
        SafeFile aria(std::filesystem::path(argv[2]) / (mode + "-" + key + ".safetensors"));
        auto pcm = read<float>(audio, "pcm", {ops::window_samples});
        auto saved = read<float>(aria, "encoder", {ops::audio_rows, ops::audio_width});
        auto prompt = ids(aria, "prompt"), reference = ids(aria, "ids");
        require(!reference.empty(), "missing reference choices");
        auto request = Request::bulk({}, prompt, Workload::offline);
        const auto native = decoder.generate_audio(request, pcm, embedding);
        request.encoder = embedding;
        matching(native, decoder.generate(request));
        request.encoder = saved;
        const auto baseline = decoder.generate(request);

        // Compare the two inputs on exactly the same prior Aria decisions,
        // including all steps after the first free-running disagreement.
        auto probe = [&](std::span<const float> input) {
            Trace trace;
            Request forced{input, prompt, int(reference.size())};
            const auto result = decoder.generate(forced, &trace, reference);
            require(result.steps == reference.size(), "early forced stop");
            return std::pair(result, choices(trace));
        };
        auto [target, prior] = probe(saved);
        auto [replay, current] = probe(embedding);
        matching(target, replay);
        double square = 0, high = 0;
        for (std::size_t j = 0; j < saved.size(); ++j) {
            const auto error = std::abs(double(saved[j]) - embedding[j]);
            require(std::isfinite(error), "nonfinite embedding");
            square += error * error;
            high = std::max(high, error);
        }
        json changes = json::array();
        for (std::size_t j = 0; j < reference.size(); ++j) {
            if (prior[j] != reference[j] || current[j] != reference[j])
                changes.push_back({{"step", j}, {"aria", reference[j]}, {"saved", prior[j]}, {"pcm", current[j]}});
        }
        std::cout << json{{"window", key}, {"precision", mode}, {"steps", native.steps},
                          {"stop", name(native.stop)}, {"complete", native.complete}, {"tokens", native.tokens},
                          {"saved", baseline.tokens}, {"saved_stop", name(baseline.stop)},
                          {"aria", target.tokens}, {"aria_stop", name(target.stop)},
                          {"matched_steps", reference.size()}, {"changes", changes},
                          {"embedding_rmse", std::sqrt(square / saved.size())}, {"embedding_max", high},
                          {"workspace_bytes", decoder.workspace_bytes()}}.dump() << std::endl;
    }
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
