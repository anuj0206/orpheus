#pragma once

#include "ops/decoder.hpp"

namespace orpheus::inference {
constexpr int vocabulary = 3419, capacity = 4096, boundary = 2418;
constexpr int sequence_limit = capacity - 1; // Aria reserves the last slot for padding.
enum class Stop { running, eos, window, budget, context, nonfinite, cancelled };
const char* name(Stop reason);

struct State {
    int position; // Input index and valid self KV length before a step. -1 on stop.
    int prompt, length, budget;
    int steps = 0; // Includes a boundary choice even when two tokens are trimmed.
    int last = -1;
    Stop stop = Stop::running;
};

State start(int prompt, int budget);
int choose_cpu(std::span<const ops::BF> scores); // -1 for nonfinite logits
void advance_cpu(State& state, std::span<int> sequence, int token);

// Device addresses. Forced choices are only used in diagnostic replay.
void select(ops::Matrix<const ops::BF> scores, State* state, int* sequence,
            const Stream& stream, const int* forced = nullptr);
} // namespace orpheus::inference
