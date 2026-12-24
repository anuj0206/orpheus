#include "attention_plan.hpp"
#include "decoder_fixture.hpp"
#include "runtime/graph.hpp"
#include <nlohmann/json.hpp>
#include <algorithm>
#include <chrono>
#include <iostream>
#include <random>

namespace {
using namespace orpheus;
using namespace orpheus::inference;
using ops::BF;
using json = nlohmann::json;
using Clock = std::chrono::steady_clock;
using fixture::require;

// Cycle through six different layer caches. Time the whole operation including
// the second launch. Each graph captures six calls and a sample replays it four times.
void sweep(bool self) {
    constexpr int channels = 768, layers = 6, repeats = 4;
    constexpr ops::AttentionConfig choices[] = {
        {}, {128,1}, {256,1}, {128,2}, {256,2}, {128,4}, {256,4},
        {128,8}, {256,8}, {128,16}, {256,16}
    };
    constexpr int count = std::size(choices);
    Stream stream;
    Event start, end;
    const int stride = self ? capacity : 1500;
    const int plane = stride * channels;
    DeviceBuffer<BF> q(layers * channels), k(layers * plane), v(layers * plane), y(layers * channels);
    DeviceBuffer<int> pos(1);
    DeviceBuffer<float> scratch(ops::AttentionConfig{256,16}.scratch_floats());
    std::mt19937 rng(42);
    auto populate = [&](DeviceBuffer<BF>& buffer) {
        std::vector<BF> data(buffer.size());
        for (auto& x : data) x = BF(float(int(rng() % 193) - 96) / 64.f);
        buffer.upload(data, stream);
        stream.synchronize();
    };
    populate(q);
    populate(k);
    populate(v);
    std::vector<int> lengths{1500};
    if (self) lengths = {1, 32, 64, 128, 129, 192, 256, 257, 439, 512, 513, 688, 937, 1024,
                         1025, 1500, 2048, 2049, 3072, 4096};
    for (int n : lengths) {
        const int last = n - 1;
        const int bucket = self ? *std::lower_bound(graph_capacities.begin(), graph_capacities.end(), n) : n;
        pos.upload({&last, 1}, stream);
        stream.synchronize();
        Graph graphs[count];
        std::vector<BF> actual(y.size()), reference;
        for (int i = 0; i < count; ++i) {
            graphs[i].capture(stream, [&] {
                for (int l = 0; l < layers; ++l) {
                    auto cache = [&](DeviceBuffer<BF>& data) {
                        return ops::Cache<BF>(data.span().subspan(l * plane), {12, std::size_t(stride), 64})
                            .slice<1>(0, bucket);
                    };
                    ops::attention(self ? ops::Attention::causal : ops::Attention::cross,
                        ops::Matrix<BF>(q.span().subspan(l * channels), {1, channels}),
                        cache(k), cache(v), ops::Matrix<BF>(y.span().subspan(l * channels), {1, channels}),
                        stream, self ? pos.data() : nullptr, choices[i], scratch.span());
                }
            });
            graphs[i].launch(stream);
            y.download(actual, stream);
            stream.synchronize();
            if (!i) reference = actual;
            for (int j = 0; j < int(actual.size()); ++j)
                require(std::abs(float(actual[j]) - float(reference[j])) <=
                        1e-4f + 0.008f * std::abs(float(reference[j])), "bad sweep output");
        }
        for (int round = -1; round < count; ++round) {
            for (int j = 0; j < count; ++j) {
                const int i = (j + round + 1) % count;
                start.record(stream);
                for (int r = 0; r < repeats; ++r) graphs[i].launch(stream);
                end.record(stream);
                const double us = end.milliseconds_since(start) * 1000. / (layers * repeats);
                if (round >= 0)
                    std::cout << json{{"case", self ? "self" : "cross"}, {"length", n}, {"bucket", bucket},
                        {"threads", choices[i].threads}, {"splits", choices[i].splits}, {"round", round},
                        {"us", us}}.dump() << '\n';
            }
        }
    }
}

// Apply the production selection reduction to isolated rows, including
// decisions after a hypothetical early stop on the forced reference path.
std::vector<int> choices(const Trace& trace) {
    const auto count = trace.logits.size() / vocabulary;
    std::vector<State> host(count, start(1, 1));
    Stream stream;
    DeviceBuffer<State> states(count);
    DeviceBuffer<BF> scores(trace.logits.size());
    DeviceBuffer<int> ids(2);
    states.upload(host, stream);
    scores.upload(trace.logits, stream);
    for (std::size_t i = 0; i < count; ++i)
        select(ops::Matrix<const BF>(scores.span().subspan(i * vocabulary), {1, vocabulary}),
               states.data() + i, ids.data(), stream);
    states.download(host, stream);
    stream.synchronize();
    std::vector<int> result;
    for (const auto& s : host) {
        require(s.steps == 1 && s.last >= 0, "invalid GPU selection");
        result.push_back(s.last);
    }
    return result;
}

int top_id(std::span<const BF> row) {
    int best = 0;
    auto score = [&](int k) {
        return k == 389 ? float(__float2bfloat16_rn(float(row[k]) * 1.05f)) : float(row[k]);
    };
    for (int i = 1; i < vocabulary; ++i)
        if (score(i) > score(best)) best = i;
    return best;
}

// Compare every selection on the same native history. A single early fork
// may otherwise look like many independent token-policy disagreements.
void audit(int argc, char** argv) {
    const auto model = std::make_shared<Model>(Model::load(argv[2]));
    Decoder reference(model), candidate(model, {.attention = fixture::parse_plan(argv[3])});
    for (int j = 4; j < argc; ++j) {
        SafeFile file(argv[j]);
        const auto encoder = fixture::read<float>(file, "encoder", {1500, 768});
        const auto prompt = fixture::ids(file, "prompt");
        auto r = Request::bulk(encoder, prompt);
        Trace base, replay;
        auto logits = [](const Trace& t, int i) {
            return std::span(t.logits).subspan(i * vocabulary, vocabulary);
        };
        const auto expected = reference.generate(r, &base);
        const auto path = choices(base);
        require(!path.empty() && path.back() == expected.last &&
                path.size() >= expected.tokens.size() &&
                std::equal(expected.tokens.begin(), expected.tokens.end(), path.begin()), "invalid policy oracle");
        // The full path also retains the opener and timestamp trimmed at a boundary.
        fixture::matching(expected, candidate.generate(r, &replay, path));
        const auto free = candidate.generate(r);
        const auto predicted = choices(replay);
        json forks = json::array(), oracle_differences = json::array();
        float peak = 0;
        double squared = 0;
        for (int i = 0; i < expected.steps; ++i) {
            auto a = logits(base, i), b = logits(replay, i);
            float delta = 0;
            for (int k = 0; k < vocabulary; ++k) {
                const float d = std::abs(float(a[k]) - float(b[k]));
                require(std::isfinite(d), "invalid logits during audit");
                delta = std::max(delta, d);
                squared += double(d) * d;
            }
            peak = std::max(peak, delta);
            const int id = predicted[i];
            const int cpu_a = choose_cpu(a), cpu_b = choose_cpu(b);
            if (cpu_a != path[i] || cpu_b != id)
                oracle_differences.push_back({{"step",i},{"base_delta",cpu_a - path[i]},
                                              {"candidate_delta",cpu_b - id}});
            if (id != path[i]) {
                if (forks.empty() && i < int(free.tokens.size()))
                    require(free.tokens[i] == id, "forced and free forks disagree");
                auto kind = [](int token) {
                    return token >= 418 ? "timestamp" : token >= 392 ? "velocity" :
                           token >= 389 ? "pedal" : token >= 261 ? "ending" :
                           token >= 133 ? "onset" : "special";
                };
                forks.push_back({{"step",i},{"from",kind(path[i])},{"to",kind(id)},
                                 {"max_abs",delta},{"same_argmax",top_id(a) == top_id(b)}});
            }
        }
        if (forks.empty()) fixture::matching(expected, free);
        std::cout << json{{"window",std::filesystem::path(argv[j]).stem().string()},
                          {"precision",precision_name(model->precision())},{"plan",argv[3]},
                          {"steps",expected.steps},{"max_abs",peak},{"forks",forks},
                          {"cpu_gpu_differences",oracle_differences},
                          {"rmse",std::sqrt(squared / base.logits.size())}}.dump() << '\n';
    }
}

void windows(int argc, char** argv) {
    const auto model = std::make_shared<Model>(Model::load(argv[2]));
    const std::string mode = precision_name(model->precision());
    const int rounds = std::stoi(argv[4]);
    std::vector<std::unique_ptr<Decoder>> engines;
    for (int i = 5; i < argc; ++i) {
        DecoderOptions options;
        options.attention = fixture::parse_plan(argv[i]);
        engines.push_back(std::make_unique<Decoder>(model, options));
    }
    const int count = int(engines.size());
    require(rounds > 0 && rounds % count == 0 && std::string_view(argv[5]) == "ref",
            "supply reference first and balanced rounds");
    for (const std::string key : {"short-0", "long-1"}) {
        SafeFile file(std::filesystem::path(argv[3]) / (mode + "-" + key + ".safetensors"));
        const auto encoder = fixture::read<float>(file, "encoder", {1500, 768});
        const auto prompt = fixture::ids(file, "prompt");
        for (bool fixed : {true, false}) {
            auto request = Request::bulk(encoder, prompt);
            if (fixed) request.budget = 64;
            std::vector<Result> warm;
            for (auto& engine : engines) warm.push_back(engine->generate(request));
            const auto& ref = warm.front();
            require(ref.stop == (fixed ? Stop::budget : key == "short-0" ? Stop::eos : Stop::window),
                    "unexpected reference stop");
            for (int round = 0; round < rounds; ++round) {
                for (int j = 0; j < count; ++j) {
                    const int i = (j + round) % count;
                    const auto before = Clock::now();
                    const auto result = engines[i]->generate(request);
                    const auto wall = std::chrono::duration<double, std::milli>(Clock::now() - before).count();
                    fixture::matching(warm[i], result);
                    const bool same = result.tokens == ref.tokens && result.last == ref.last &&
                                      result.stop == ref.stop && result.complete == ref.complete;
                    const bool work = result.steps == ref.steps && result.scheduled == ref.scheduled &&
                                      result.polls == ref.polls && result.replays == ref.replays;
                    require(engines[i]->prepared_graphs() == graph_capacities.size(), "changed graphs");
                    std::cout << json{{"case",key},{"precision",mode},{"fixed",fixed},{"round",round},
                        {"plan",argv[5+i]},{"match",same},{"equal_work",work},{"steps",result.steps},
                        {"workspace",engines[i]->workspace_bytes()},{"wall_ms",wall},
                        {"decode_ms",result.decode_ms},{"prefill_ms",result.prefill_ms}}.dump() << '\n';
                }
            }
        }
    }
}
} // namespace

int main(int argc, char** argv) try {
    const std::string_view command = argc > 1 ? argv[1] : "";
    if (argc == 2 && (command == "--self" || command == "--cross")) sweep(command == "--self");
    else if (command == "--windows" && argc >= 7) windows(argc, argv);
    else if (command == "--audit" && argc >= 5) audit(argc, argv);
    else throw std::invalid_argument("expected --cross, --self, --audit MODEL PLAN WINDOW ... "
                                     "or --windows MODEL DIR ROUNDS ref PLAN ...");
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
