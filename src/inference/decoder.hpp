#pragma once

#include "inference/policy.hpp"
#include <memory>
#include <stop_token>

namespace orpheus::inference {
// One synchronous window. Spans refer to host memory.
struct Request {
    std::span<const float> encoder; // [1500,768]
    std::span<const int> prompt;    // held notes/pedal, BOS, musical history
    int budget = capacity;
    int poll = 1;
    std::stop_token cancel{};
    bool guard_repetition = false; // preserve unmodified reference traces by default

    static Request bulk(std::span<const float> encoder, std::span<const int> prompt) {
        return {.encoder = encoder, .prompt = prompt, .poll = 4, .guard_repetition = true};
    }
};

struct Result {
    std::vector<int> tokens; // continuation only, EOS retained, boundary event excluded
    int complete{};          // leading complete events in tokens, excluding EOS and suspect repetitions
    Stop stop{};
    int steps{}, last{}, polls{}, scheduled{};
    float prefill_ms{}, decode_ms{};
};

// Diagnostic copies perturb timing. One row of raw logits per attempted choice.
struct Trace {
    std::vector<float> blocks;
    std::vector<ops::BF> logits;
};

// Reusable, single-caller workspace. Keep the model's device current.
class Decoder {
public:
    explicit Decoder(std::shared_ptr<const Model> model);
    ~Decoder();
    // Diagnostic replay forces the first forced.size() choices, then resumes normal selection.
    Result generate(const Request& request, Trace* trace = nullptr,
                    std::span<const int> forced = {});
    std::size_t workspace_bytes() const;
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
} // namespace orpheus::inference
