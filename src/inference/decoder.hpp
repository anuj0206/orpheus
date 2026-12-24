#pragma once

#include "inference/policy.hpp"
#include <array>
#include <memory>
#include <stdexcept>
#include <stop_token>

namespace orpheus::inference {
// C1 uses just the largest C2 capacity. The KV allocation is always full-size.
inline constexpr std::array graph_capacities{128, 256, 512, 1024, 2048, capacity};
enum class GraphLayout { bucketed, single };
enum class GraphPreparation { automatic, full, lazy, disabled };
// Opt-in four-step trials use the single-step graphs for tails and boundaries.
enum class GraphReplay { single, unrolled, bounded };
struct DecoderOptions {
    GraphLayout layout = GraphLayout::bucketed;
    GraphPreparation preparation = GraphPreparation::full;
    GraphReplay replay = GraphReplay::single;
};

// Host status checks only. GPU selection still checks for a stop on every choice.
enum class Workload { diagnostic, interactive, delayed, offline };
inline constexpr std::array poll_intervals{1, 2, 4, 8, 16, 32};

constexpr int poll_interval(Workload workload) {
    switch (workload) {
    case Workload::diagnostic: return 1;
    case Workload::interactive: return 4;
    case Workload::delayed: return 8;
    case Workload::offline: return 16;
    }
    throw std::invalid_argument("unknown decoder workload");
}

// One synchronous window. Spans refer to host memory.
struct Request {
    std::span<const float> encoder; // [1500,768]
    std::span<const int> prompt;    // held notes/pedal, BOS, musical history
    int budget = capacity;
    int poll = poll_interval(Workload::diagnostic);
    std::stop_token cancel{};
    bool guard_repetition = false; // preserve unmodified reference traces by default

    static Request bulk(std::span<const float> encoder, std::span<const int> prompt,
                        Workload workload = Workload::interactive) {
        return {.encoder = encoder, .prompt = prompt, .poll = poll_interval(workload),
                .guard_repetition = true};
    }
};

struct Result {
    std::vector<int> tokens; // continuation only, EOS retained, boundary event excluded
    int complete{};          // leading complete events in tokens, excluding EOS and suspect repetitions
    Stop stop{};
    int steps{}, last{}, polls{}, scheduled{};
    float prefill_ms{}, decode_ms{};
    // Counts scheduled graph launches, including any already queued at stop.
    std::array<int, graph_capacities.size()> replays{};
    int grouped_launches{}; // subset of replays, each covering four scheduled choices
};

// Diagnostic copies perturb timing. One row of raw logits per attempted choice.
struct Trace {
    std::vector<float> blocks;
    std::vector<ops::BF> logits;
};

// Reusable, single-caller workspace. Keep the model's device current.
class Decoder {
public:
    explicit Decoder(std::shared_ptr<const Model> model, DecoderOptions options = {});
    ~Decoder();
    void warmup(); // Prepare any remaining graphs between requests.
    std::size_t prepared_graphs() const;
    // Diagnostic replay forces the first forced.size() choices, then resumes normal selection.
    Result generate(const Request& request, Trace* trace = nullptr,
                    std::span<const int> forced = {});
    std::size_t workspace_bytes() const;
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
} // namespace orpheus::inference
