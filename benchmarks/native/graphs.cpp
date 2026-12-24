#include "decoder_fixture.hpp"
#include <nlohmann/json.hpp>
#include <algorithm>
#include <chrono>
#include <cstring>
#include <iostream>
#include <numeric>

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
    explicit Decoders(const std::shared_ptr<const Model>& model, std::optional<AttentionPlan> plan = {})
        : eager(model, {.preparation = GraphPreparation::disabled, .attention = plan}),
          single(model, {.layout = GraphLayout::single, .attention = plan}),
          bucketed(model, {.attention = plan}) {}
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
            d.bucketed.prepared_graphs() == graph_capacities.size(), "default must prepare every graph");
    const Window short_clip(dir, mode, "short-0"), long_clip(dir, mode, "long-1"), silence(dir, mode, "silence-0");
    for (const auto* window : {&short_clip, &long_clip, &silence}) {
        auto request = window->bulk();
        for (int poll : poll_intervals) {
            request.poll = poll;
            compare(d, request);
        }
    }
    require(d.bucketed.prepared_graphs() == graph_capacities.size(), "default graph set changed");
    const auto first = d.eager.generate(short_clip.bulk()).tokens.at(0);
    // Synthetic held-pedal padding isolates the cache length from musical content.
    // Force the prefill choice only. Three actual replays span n-1, n and n+1.
    for (int n : {128, 256, 512, 1024, 2048}) {
        std::vector<int> prompt(n - 2, 391);
        prompt.back() = 0;
        compare(d, {short_clip.encoder, prompt, 4, 4}, {&first, 1}, 4);
    }
    require(d.bucketed.prepared_graphs() == graph_capacities.size(), "missing long-context graph");
    std::vector<int> tail(sequence_limit - 4, 391);
    tail.back() = 0;
    compare(d, {short_clip.encoder, tail, 8, 8}, {&first, 1}, 4);

    // Stop at length 128. Two queued launches in the next bucket must be inert.
    std::vector<int> edge(127, 391);
    edge.back() = 0;
    const int stop[] = {first, 1};
    compare(d, {short_clip.encoder, edge, 4, 4}, stop, 2);
    compare(d, short_clip.bulk());
    for (auto policy : {GraphPreparation::lazy, GraphPreparation::automatic}) {
        Decoder other(model, {.preparation = policy});
        const bool hybrid = policy == GraphPreparation::automatic;
        require(other.prepared_graphs() == (hybrid ? 4 : 0), "incorrect initial graph count");
        const auto request = long_clip.bulk();
        const auto expected = d.eager.generate(request);
        matching(expected, other.generate(request));
        require(other.prepared_graphs() == (hybrid ? 4 : 2), "unexpected graph creation");
        other.warmup();
        other.warmup();
        require(other.prepared_graphs() == 6, "warmup incomplete");
        matching(expected, other.generate(request));
    }
    std::cout << mode << " eager, C1 and C2 agree across polls and boundaries\n";
}

void verify_attention(const std::shared_ptr<const Model>& model, const std::filesystem::path& dir) {
    const std::string mode = precision_name(model->precision());
    const Window clip(dir, mode, "short-0");
    AttentionPlan plan;
    {
        // Compare both sides of a graph transition, including the first
        // decode after a reference prefill and the single-query prompt.
        auto ordered = ops::AttentionConfig::ordered();
        plan.cross = ordered;
        for (std::size_t i = 1; i < plan.self.size(); ++i) plan.self[i] = ordered;
        require(plan.scratch_floats() == 12 * capacity, "wrong ordered workspace");
        Decoder original(model, {.attention = AttentionPlan{}});
        Decoder optimized(model, {.attention = plan});
        for (int length : {1, 126, 254, 510, 1022, 2046}) {
            std::vector<int> prompt(length, 391);
            prompt.back() = 0;
            const int prefix[]{193};
            const Request r{clip.encoder, prompt, 5, 4};
            Trace base, changed;
            const auto ref = original.generate(r, &base, prefix);
            const auto test = optimized.generate(r, &changed, prefix);
            matching(ref, test);
            require(ref.replays == test.replays && base.logits.size() == changed.logits.size() &&
                    std::memcmp(base.logits.data(), changed.logits.data(),
                                base.logits.size() * sizeof(ops::BF)) == 0, "ordered logits drifted");
        }
    }
    plan.cross = {256, 8};
    plan.self.fill({128, 16});
    require(plan.scratch_floats() == 12 * 16 * 66, "wrong split workspace");
    {
        // Compare layouts using identical math. Prefill still uses the reference.
        Decoders d(model, plan);
        auto r = clip.bulk();
        r.budget = 32;
        compare(d, r);
        const int eos = 1;
        compare(d, r, {&eos, 1}, 1);
    }
    // The scheduled key count crosses 128 within a poll. Eager must choose
    // the same per-bucket implementation as C2 even on a forced prefix.
    plan.self[0] = {256, 1};
    plan.self[1] = {128, 4};
    Decoder eager(model, {.preparation = GraphPreparation::disabled, .attention = plan});
    Decoder c2(model, {.attention = plan});
    std::vector<int> prompt(126, 391);
    prompt.back() = 0;
    const int prefix[]{193, 428, 405};
    const Request r{clip.encoder, prompt, 8, 8};
    Trace reference, actual;
    const auto expected = eager.generate(r, &reference, prefix);
    const auto result = c2.generate(r, &actual, prefix);
    matching(expected, result);
    require(result.replays[1] > 0 && reference.logits.size() == actual.logits.size() &&
            std::memcmp(reference.logits.data(), actual.logits.data(),
                        actual.logits.size() * sizeof(ops::BF)) == 0, "split attention changed on replay");
}

double elapsed(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

// Time the complete preparation with a resident model, including the first
// replay of each graph. Rotate policies so each occupies each slot equally.
void preparation(const std::shared_ptr<const Model>& model) {
    constexpr DecoderOptions policies[] = {
        {.preparation = GraphPreparation::disabled},
        {.layout = GraphLayout::single, .preparation = GraphPreparation::automatic},
        {.preparation = GraphPreparation::automatic},
        {.preparation = GraphPreparation::full, .attention = AttentionPlan{}},
        {.preparation = GraphPreparation::lazy}
    };
    constexpr const char* names[] = {"eager", "c1", "c2", "c2-full", "c2-lazy"};
    for (int round = -1; round < 10; ++round) {
        for (int i = 0; i < 5; ++i) {
            const int j = (i + round + 1) % 5;
            const auto start = Clock::now();
            Decoder decoder(model, policies[j]);
            const double ready = elapsed(start);
            const auto count = decoder.prepared_graphs();
            const auto warm = Clock::now();
            decoder.warmup();
            const double extra = elapsed(warm);
            if (round < 0) continue;
            std::cout << json{{"benchmark", "startup"}, {"precision", precision_name(model->precision())},
                {"round", round}, {"mode", names[j]}, {"initial_graphs", count}, {"ready_ms", ready},
                {"remaining_ms", extra}, {"total_graphs", decoder.prepared_graphs()}}.dump() << '\n';
        }
    }
}

constexpr std::array<DecoderOptions, 3> variants{{
    {.attention = AttentionPlan{}}, {.replay = GraphReplay::unrolled}, {.replay = GraphReplay::bounded}
}};
constexpr std::array replay_names{"A", "B", "C"};

int launches(const Result& result) {
    return std::accumulate(result.replays.begin(), result.replays.end(), 0);
}

void check_replay(const std::shared_ptr<const Model>& model, const std::filesystem::path& dir) {
    Decoder a(model, variants[0]), b(model, variants[1]), c(model, variants[2]);
    require(a.prepared_graphs() == 6 && b.prepared_graphs() == 12 && c.prepared_graphs() == 12,
            "missing group graphs");
    const std::string mode = precision_name(model->precision());
    auto compare_group = [&](Request r, std::span<const int> prefix = {}) {
        const auto ref = a.generate(r, nullptr, prefix);
        const auto unrolled = b.generate(r, nullptr, prefix);
        const auto bounded = c.generate(r, nullptr, prefix);
        for (const auto* result : {&unrolled, &bounded}) {
            matching(ref, *result);
            require(result->polls == ref.polls && result->scheduled == ref.scheduled &&
                    launches(*result) + 3 * result->grouped_launches == launches(ref),
                    "incorrect grouped step count");
        }
        require(unrolled.replays == bounded.replays, "group schedules differ");
        return bounded;
    };
    for (const std::string key : {"short-0", "long-1", "silence-0"}) {
        const Window clip(dir, mode, key);
        auto r = clip.bulk();
        for (int poll : poll_intervals) {
            r.poll = poll;
            r.budget = poll < replay_group ? 8 : capacity;
            const auto result = compare_group(r);
            require((result.grouped_launches > 0) == (poll >= replay_group),
                    "incorrect grouped replay for polling interval");
        }
        r.poll = 4;
        r.budget = 11;
        require(compare_group(r).grouped_launches == 1, "incorrect budget tail");
    }
    const Window clip(dir, mode, "short-0");
    const auto prefix = a.generate(clip.bulk()).tokens;
    for (int n : {128, 256, 512, 1024, 2048}) {
        std::vector<int> prompt(n - 5, 391);
        prompt.back() = 0;
        // Choices 4 through 7 span the boundary. Only 8 through 11 fit.
        const auto result = compare_group({clip.encoder, prompt, 12, 4}, std::span(prefix).first(4));
        require(result.grouped_launches == 1 && result.steps == 12, "group crossed a bucket");
    }
    std::cout << mode << " A/B/C match through stops, tails, polls and bucket switches\n";
}

constexpr std::array<DecoderOptions, 3> final_plans{{
    {.preparation = GraphPreparation::disabled, .attention = AttentionPlan{}},
    {.attention = AttentionPlan{}}, {}
}};
constexpr std::array final_names{"eager", "graphs", "default"};

// Fresh-process benchmark. The parent measures launch to the ready marker.
void cold(const char* weights, const char* directory, int variant) {
    require(variant >= 0 && variant < 3, "expected cold mode 0, 1 or 2");
    auto start = Clock::now();
    const auto initial = device_profile();
    const double context_ms = elapsed(start);
    start = Clock::now();
    auto model = std::make_shared<Model>(Model::load(weights));
    const double model_ms = elapsed(start);
    const auto mode = precision_name(model->precision());
    const auto after_model = device_profile();
    start = Clock::now();
    Decoder decoder(model, final_plans[variant]);
    const double prepare_ms = elapsed(start);
    std::cout << "ready" << std::endl;
    const auto prepared = device_profile();
    const auto graphs = decoder.prepared_graphs();
    require(graphs == (variant ? graph_capacities.size() : 0), "incorrect preparation");
    start = Clock::now();
    Window short_window(directory, mode, "short-0"), long_window(directory, mode, "long-1");
    const double inputs_ms = elapsed(start);
    std::array<Result, 3> results;
    std::array<double, 3> ms;
    for (int i = 0; i < 3; ++i) {
        auto request = (i == 1 ? long_window : short_window).bulk();
        start = Clock::now();
        results[i] = decoder.generate(request);
        ms[i] = elapsed(start);
        require(graphs == decoder.prepared_graphs(), "captured during playback");
        schedule(results[i], int(request.prompt.size()), request.poll, 0, variant ? 2 : 0);
    }
    const auto after = device_profile();
    matching(results[0], results[2]);
    json outputs = json::array();
    for (const auto& r : results)
        outputs.push_back({r.tokens, r.steps, r.last, name(r.stop), r.complete, r.scheduled});
    auto used = [&](const DeviceProfile& d) {
        return std::int64_t(initial.free_bytes) - std::int64_t(d.free_bytes);
    };
    std::cout << json{{"precision",mode},{"mode",final_names[variant]},{"gpu",initial.properties.name},
                      {"context_ms",context_ms},{"model_ms",model_ms},{"prepare_ms",prepare_ms},
                      {"inputs_ms",inputs_ms},{"windows_ms",ms},{"graphs",graphs},{"outputs",outputs},
                      {"model_bytes",model->payload().size()},{"workspace_bytes",decoder.workspace_bytes()},
                      {"device_delta_bytes",{used(after_model),used(prepared),used(after)}}}.dump() << '\n';
}

void benchmark(const std::shared_ptr<const Model>& model, const std::filesystem::path& dir,
               bool replay, bool final_run = false) {
    const std::string mode = precision_name(model->precision());
    constexpr std::array<DecoderOptions, 3> layouts{{
        // Keep graph timing comparisons on identical reference attention.
        {.preparation = GraphPreparation::disabled}, {.layout = GraphLayout::single},
        {.attention = AttentionPlan{}}
    }};
    const auto names = final_run ? final_names : replay ? replay_names : std::array{"eager", "c1", "c2"};
    const auto& configs = final_run ? final_plans : replay ? variants : layouts;
    std::array<std::unique_ptr<Decoder>, 3> engines;
    if (replay) {
        for (int round = -1; round < 9; ++round) {
            for (int i = 0; i < 3; ++i) {
                const int j = (i + round + 1) % 3;
                const auto start = Clock::now();
                Decoder decoder(model, configs[j]);
                const double ready = elapsed(start);
                if (round < 0) continue;
                std::cout << json{{"benchmark", "startup"}, {"precision", mode}, {"mode", names[j]},
                                  {"round", round}, {"ready_ms", ready},
                                  {"initial_graphs", decoder.prepared_graphs()}}.dump() << '\n';
            }
        }
    }
    for (int i = 0; i < 3; ++i) engines[i] = std::make_unique<Decoder>(model, configs[i]);
    // All permutations, twice. Counterbalance ordering across warmed runs.
    constexpr int orders[][3] = {{0,1,2}, {1,2,0}, {2,0,1}, {2,1,0}, {1,0,2}, {0,2,1}};
    for (const std::string key : {"short-0", "long-1"}) {
        Window clip(dir, mode, key);
        for (bool fixed : {true, false}) {
            auto request = clip.bulk();
            if (fixed) request.budget = 64;
            const auto expected = engines[0]->generate(request);
            require(expected.stop == (fixed ? Stop::budget : key == "short-0" ? Stop::eos : Stop::window),
                    "unexpected benchmark stop");
            for (const auto& engine : engines) matching(expected, engine->generate(request));
            for (int round = 0; round < 12; ++round) {
                for (int j : orders[round % 6]) {
                    const auto prepared = engines[j]->prepared_graphs();
                    const auto start = Clock::now();
                    const auto result = engines[j]->generate(request);
                    const double wall = elapsed(start);
                    matching(expected, result);
                    if (replay) {
                        require(result.polls == expected.polls &&
                                launches(result) + 3 * result.grouped_launches == launches(expected) &&
                                (j == 0 || result.grouped_launches > 0), "unexpected replay schedule");
                    } else {
                        schedule(result, int(request.prompt.size()), request.poll, 0, final_run && j ? 2 : j);
                    }
                    require(prepared == engines[j]->prepared_graphs() && result.scheduled == expected.scheduled,
                            "benchmark not warmed or unequal step count");
                    std::cout << json{{"benchmark", fixed ? "fixed64" : "window"}, {"case", key},
                        {"precision", mode}, {"mode", names[j]}, {"round", round}, {"steps", result.steps},
                        {"scheduled", result.scheduled}, {"poll", request.poll}, {"polls", result.polls},
                        {"stop", name(result.stop)}, {"wall_ms", wall}, {"replays", result.replays},
                        {"grouped_launches", result.grouped_launches},
                        {"prefill_ms", result.prefill_ms}, {"decode_ms", result.decode_ms}}.dump() << '\n';
                }
            }
        }
    }
}

} // namespace

int main(int argc, char** argv) try {
    const std::string_view action = argc > 1 ? argv[1] : "";
    if (argc == 5 && action == "--cold") {
        cold(argv[2], argv[3], std::stoi(argv[4]));
        return 0;
    }
    if (!(argc == 4 && (action == "--verify" || action == "--bench" || action == "--final" ||
                         action == "--verify-replay" || action == "--replay")) &&
        !(argc == 3 && action == "--startup"))
        throw std::invalid_argument("usage: orpheus-graphs --verify|--bench|--final|--verify-replay|--replay MODEL FIXTURE_DIR or --startup MODEL or --cold MODEL FIXTURE_DIR INDEX");
    auto model = std::make_shared<Model>(Model::load(argv[2]));
    if (action == "--startup") preparation(model);
    else if (action == "--bench" || action == "--replay" || action == "--final")
        benchmark(model, argv[3], action == "--replay", action == "--final");
    else if (action == "--verify-replay") check_replay(model, argv[3]);
    else {
        verify(model, argv[3]);
        verify_attention(model, argv[3]);
    }
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
