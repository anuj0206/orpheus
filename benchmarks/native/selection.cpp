#include "decoder_fixture.hpp"
#include <nlohmann/json.hpp>
#include <array>
#include <cmath>
#include <fstream>
#include <iostream>
#include <random>

namespace {
using namespace orpheus;
using namespace orpheus::inference;
using ops::BF;
using fixture::require;
using json = nlohmann::json;

// Hold host exp and the local adjustment rule fixed. Cross the two summation
// orders with separate multiply/add vs fused multiply-add on identical rows.
struct Comparison {
    int top = 0;
    float serial = 0, tree = 0;
    std::array<float, 4> mean{};
    double fp64 = 0;
};

Comparison compare(std::span<const BF> row) {
    Comparison r;
    float scores[vocabulary], weights[vocabulary], lanes[selection_threads]{};
    for (int i = 0; i < vocabulary; ++i) {
        scores[i] = float(row[i]);
        if (i == 389) scores[i] = float(BF(scores[i] * 1.05f));
        if (scores[i] > scores[r.top]) r.top = i;
    }
    double total64 = 0;
    for (int i = 0; i < vocabulary; ++i) {
        weights[i] = std::exp(scores[i] - scores[r.top]);
        lanes[i % selection_threads] += weights[i];
        r.serial += weights[i];
        total64 += std::exp(double(scores[i]) - scores[r.top]);
    }
    for (int d = selection_threads / 2; d; d /= 2)
        for (int t = 0; t < d; ++t) lanes[t] += lanes[t + d];
    r.tree = lanes[0];
    double den64 = 0, num64 = 0;
    float den[2]{};
    for (int i = std::max(0, r.top - 2); i <= std::min(vocabulary - 1, r.top + 2); ++i) {
        if (i < 392 && i != r.top) continue;
        const double p64 = std::exp(double(scores[i]) - scores[r.top]) / total64;
        den64 += p64;
        num64 += i * p64;
        for (int j = 0; j < 2; ++j) {
            float p = weights[i] / (j ? r.tree : r.serial);
            den[j] += p;
            volatile float product = p * i;
            r.mean[2*j] += product;
            r.mean[2*j+1] = std::fma(p, float(i), r.mean[2*j+1]);
        }
    }
    for (int j = 0; j < 4; ++j) r.mean[j] /= den[j/2] + 1e-9f;
    r.fp64 = num64 / (den64 + 1e-9);
    return r;
}

void measure(const Trace& trace, const std::string& key, const std::filesystem::path& folder,
             const Result* live, SelectionMath math) {
    const auto gpu = fixture::choices(trace, math);
    if (live) require(gpu.size() == live->steps && gpu.back() == live->last &&
                      live->tokens.size() <= gpu.size() &&
                      std::equal(live->tokens.begin(), live->tokens.end(), gpu.begin()), "production mismatch");
    std::array<int, 4> misses{};
    int current = 0, fp64 = 0;
    json examples = json::array();
    for (std::size_t i = 0; i < gpu.size(); ++i) {
        const auto row = std::span(trace.logits).subspan(i * vocabulary, vocabulary);
        const auto test = compare(row);
        for (int j = 0; j < 4; ++j) misses[j] += int(std::nearbyint(test.mean[j])) != gpu[i];
        const auto cpu = choose_cpu(row, math);
        current += cpu != gpu[i];
        fp64 += int(std::nearbyint(test.fp64)) != gpu[i];
        if ((int(std::nearbyint(test.mean[0])) != gpu[i] || cpu != gpu[i] ||
             int(std::nearbyint(test.fp64)) != gpu[i]) && examples.size() < 4)
            examples.push_back({{"step",i},{"gpu",gpu[i]},{"cpu",cpu},{"top",test.top},
                                {"serial",test.serial},{"tree",test.tree},{"means",test.mean},
                                {"fp64",test.fp64}});
    }
    // Local binary traces let the upstream PyTorch policy see identical BF16 inputs.
    auto write = [&](const char* ext, const auto& data) {
        std::ofstream file(folder / (key + ext), std::ios::binary);
        file.exceptions(std::ios::failbit | std::ios::badbit);
        file.write(reinterpret_cast<const char*>(data.data()), data.size() * sizeof(data[0]));
    };
    write(".bf16", trace.logits);
    write(".i32", gpu);
    std::cout << json{{"case",key},{"rows",gpu.size()},{"misses",misses},{"cpu",current},
                      {"double",fp64},{"examples",examples}}.dump() << std::endl;
}

// Replace a single observed choice, then let normal greedy decoding resume.
// First verify that forcing the unedited prefix is a neutral intervention.
void branch(const char* weights, const char* window, int step, int replacement, SelectionMath math) {
    Decoder decoder(std::make_shared<Model>(Model::load(weights)), {.attention = AttentionPlan{}, .selection = math});
    SafeFile file(window);
    const auto encoder = fixture::read<float>(file, "encoder", {1500,768});
    const auto prompt = fixture::ids(file, "prompt");
    const auto r = Request::bulk(encoder, prompt);
    const auto base = decoder.generate(r);
    require(step >= 0 && step < base.complete && replacement != base.tokens[step],
            "expected a different token in the complete prefix");
    std::vector<int> prefix(base.tokens.begin(), base.tokens.begin() + step + 1);
    fixture::matching(base, decoder.generate(r, nullptr, prefix));
    prefix.back() = replacement;
    const auto edited = decoder.generate(r, nullptr, prefix);
    require(edited.tokens.size() >= prefix.size() &&
            std::equal(prefix.begin(), prefix.end(), edited.tokens.begin()), "prefix was trimmed");
    for (const auto* result : {&base, &edited}) {
        std::cout << json{{"step",step},{"choice",result->tokens[step]},{"steps",result->steps},
                          {"complete",result->complete},{"stop",name(result->stop)},{"last",result->last},
                          {"tokens",result->tokens}}.dump() << std::endl;
    }
}

void stress(const std::filesystem::path& folder, SelectionMath math) {
    std::mt19937 rng(87);
    Trace trace;
    for (int j = 0; j < 4096; ++j) {
        const int top = 392 + rng() % 2025;
        std::vector<BF> row(vocabulary, BF(-30.f));
        // Equal peaks and diffuse low probabilities deliberately stress half-ID rounding.
        for (auto& x : row) x = BF(-12.f - float(rng() % 128) / 8.f);
        row[top] = row[top + 1] = BF(0.f);
        trace.logits.insert(trace.logits.end(), row.begin(), row.end());
    }
    measure(trace, "ties", folder, nullptr, math);
}
} // namespace

int main(int argc, char** argv) try {
    if (argc == 4 && std::string_view(argv[1]) == "--replay-aria") {
        namespace fs = std::filesystem;
        fs::create_directories(argv[3]);
        require(!fs::equivalent(argv[2], argv[3]), "use a new directory for replay");
        int count = 0;
        for (const auto& entry : fs::directory_iterator(argv[2])) {
            if (entry.path().extension() != ".bf16") continue;
            const auto bytes = entry.file_size();
            require(bytes && bytes % (vocabulary * sizeof(BF)) == 0 &&
                    bytes <= capacity * vocabulary * sizeof(BF), "invalid trace size");
            Trace trace;
            trace.logits.resize(bytes / sizeof(BF));
            std::ifstream input(entry.path(), std::ios::binary);
            input.exceptions(std::ios::failbit | std::ios::badbit);
            input.read(reinterpret_cast<char*>(trace.logits.data()), bytes);
            measure(trace, entry.path().stem().string(), argv[3], nullptr, SelectionMath::aria);
            ++count;
        }
        require(count > 0, "no input traces");
        return 0;
    }
    auto math = default_selection;
    if (argc > 1 && std::string_view(argv[1]) == "--fused-selection") {
        math = SelectionMath::fused;
        --argc;
        ++argv;
    }
    if (argc == 6 && std::string_view(argv[1]) == "--branch") {
        branch(argv[2], argv[3], std::stoi(argv[4]), std::stoi(argv[5]), math);
        return 0;
    }
    if (argc == 3 && std::string_view(argv[1]) == "--stress") {
        stress(argv[2], math);
        return 0;
    }
    require(argc >= 4 && !std::string_view(argv[1]).starts_with("--"),
            "expected [--fused-selection] MODEL DIRECTORY WINDOW ... or --stress DIRECTORY"
            " or --branch MODEL WINDOW STEP ID or --replay-aria SOURCE DIRECTORY");
    const auto model = std::make_shared<Model>(Model::load(argv[1]));
    Decoder decoder(model, {.attention = AttentionPlan{}, .selection = math});
    for (int i = 3; i < argc; ++i) {
        SafeFile file(argv[i]);
        const auto encoder = fixture::read<float>(file, "encoder", {1500,768});
        const auto prompt = fixture::ids(file, "prompt");
        Trace trace;
        const auto result = decoder.generate(Request::bulk(encoder, prompt), &trace);
        const std::string key = std::string(precision_name(model->precision())) + "-" +
                                std::filesystem::path(argv[i]).stem().string();
        measure(trace, key, argv[2], &result, math);
    }
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
