#include "decoder_fixture.hpp"
#include <nlohmann/json.hpp>
#include <algorithm>
#include <chrono>
#include <cstring>
#include <iostream>

namespace {
using namespace orpheus;
using namespace orpheus::inference;
using fixture::matching;
using fixture::require;
using Clock = std::chrono::steady_clock;
using json = nlohmann::json;

struct Window {
    std::vector<float> encoder;
    std::vector<int> prompt;

    Window(const std::filesystem::path& dir, const std::string& mode, const std::string& key) {
        SafeFile file(dir / (mode + "-" + key + ".safetensors"));
        encoder = fixture::read<float>(file, "encoder", {1500, 768});
        prompt = fixture::ids(file, "prompt");
    }
    Request bulk() const { return Request::bulk(encoder, prompt); }
};

struct Decoders {
    Decoder eager, single, bucketed;
    explicit Decoders(const std::shared_ptr<const Model>& model)
        : eager(model, {.preparation = GraphPreparation::disabled}),
          single(model, {.layout = GraphLayout::single}), bucketed(model) {}
};

// Independent schedule oracle. The prompt produces choice zero, then
// step i attends over prompt + i positions including its own key.
void schedule(const Result& result, int prompt, int poll, int forced, int variant) {
    decltype(result.replays) expected{};
    for (int i = std::max(1, forced); variant && i < result.scheduled; ++i) {
        const int n = prompt + i;
        const int index = variant == 1 ? 5 : n <= 128 ? 0 : n <= 256 ? 1 :
                          n <= 512 ? 2 : n <= 1024 ? 3 : n <= 2048 ? 4 : 5;
        ++expected[index];
    }
    require(result.replays == expected && result.polls == (result.steps + poll - 1) / poll,
            "incorrect graph or poll schedule");
}

void compare(Decoders& d, const Request& request, std::span<const int> prefix = {}, int steps = 0) {
    Trace reference;
    const auto expected = d.eager.generate(request, &reference, prefix);
    require(!steps || expected.steps == steps, "boundary probe stopped early");
    schedule(expected, int(request.prompt.size()), request.poll, int(prefix.size()), 0);
    for (int variant : {1, 2}) {
        auto& engine = variant == 1 ? d.single : d.bucketed;
        Trace trace;
        const auto result = engine.generate(request, &trace, prefix);
        matching(expected, result);
        require(expected.scheduled == result.scheduled, "extra work changed");
        schedule(result, int(request.prompt.size()), request.poll, int(prefix.size()), variant);
        require(reference.logits.size() == trace.logits.size() &&
                std::memcmp(reference.logits.data(), trace.logits.data(),
                            trace.logits.size() * sizeof(ops::BF)) == 0, "graph changed logits");
    }
}

void verify(const std::shared_ptr<const Model>& model, const std::filesystem::path& dir) {
    const std::string mode = precision_name(model->precision());
    Decoders d(model);
    require(d.eager.prepared_graphs() == 0 && d.single.prepared_graphs() == 1 &&
            d.bucketed.prepared_graphs() == 4, "incorrect automatic graph preparation");
    const Window short_clip(dir, mode, "short-0"), long_clip(dir, mode, "long-1"), silence(dir, mode, "silence-0");
    for (const auto* window : {&short_clip, &long_clip, &silence}) {
        auto request = window->bulk();
        for (int poll : {1, 4, 8}) {
            request.poll = poll;
            compare(d, request);
        }
    }
    require(d.bucketed.prepared_graphs() == 4, "unexpected long-context graph");
    const auto first = d.eager.generate(short_clip.bulk()).tokens.at(0);
    // Synthetic held-pedal padding isolates the cache length from musical content.
    // Force the prefill choice only. Three actual replays span n-1, n and n+1.
    for (int n : {128, 256, 512, 1024, 2048}) {
        std::vector<int> prompt(n - 2, 391);
        prompt.back() = 0;
        compare(d, {short_clip.encoder, prompt, 4, 4}, {&first, 1}, 4);
    }
    require(d.bucketed.prepared_graphs() == 6, "missing on-demand graph");
    std::vector<int> tail(sequence_limit - 4, 391);
    tail.back() = 0;
    compare(d, {short_clip.encoder, tail, 8, 8}, {&first, 1}, 4);

    // Stop at length 128. Two queued launches in the next bucket must be inert.
    std::vector<int> edge(127, 391);
    edge.back() = 0;
    const int stop[] = {first, 1};
    compare(d, {short_clip.encoder, edge, 4, 4}, stop, 2);
    compare(d, short_clip.bulk());
    for (auto policy : {GraphPreparation::lazy, GraphPreparation::full}) {
        Decoder other(model, {.preparation = policy});
        const bool full = policy == GraphPreparation::full;
        require(other.prepared_graphs() == (full ? 6 : 0), "incorrect initial graph count");
        const auto request = long_clip.bulk();
        const auto expected = d.eager.generate(request);
        matching(expected, other.generate(request));
        require(other.prepared_graphs() == (full ? 6 : 2), "unexpected graph creation");
        other.warmup();
        other.warmup();
        require(other.prepared_graphs() == 6, "warmup incomplete");
        matching(expected, other.generate(request));
    }
    std::cout << mode << " eager, C1 and C2 agree across polls and boundaries\n";
}

} // namespace

int main(int argc, char** argv) try {
    if (argc != 4 || std::string_view(argv[1]) != "--verify")
        throw std::invalid_argument("usage: orpheus-graphs --verify MODEL FIXTURE_DIR");
    auto model = std::make_shared<Model>(Model::load(argv[2]));
    verify(model, argv[3]);
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
