#pragma once

#include "ops/decoder.hpp"

namespace orpheus::inference {
constexpr int vocabulary = 3419, capacity = 4096, boundary = 2418;
constexpr int sequence_limit = capacity - 1; // Aria reserves the last slot for padding.
inline constexpr int selection_threads = 256;
static_assert((selection_threads & (selection_threads - 1)) == 0 && selection_threads <= vocabulary);
enum class Stop { running, eos, window, budget, context, nonfinite, cancelled, repetition };
const char* name(Stop reason);

struct State {
    int position; // Input index and valid self KV length before a step. -1 on stop.
    int prompt, length, budget;
    int steps = 0; // Includes a boundary choice even when two tokens are trimmed.
    int last = -1;
    Stop stop = Stop::running;
    bool guard_repetition = false;
    int suspect = 0; // trailing IDs withheld from the usable prefix on a repetition stop
};

State start(int prompt, int budget, bool guard_repetition = false);

// The loop counter is independent of token progression and reset per launch.
inline constexpr int replay_group = 4;
void loop_condition(cudaGraphConditionalHandle handle, bool initialize, int* iterations,
                    const State* state, int bucket, const Stream& stream);

// Inspect only this continuation. Never count a held pedal or earlier prompt
// events toward a loop. Keep the suspect IDs for diagnosis and recovery.
#ifdef __CUDACC__
__host__ __device__
#endif
inline int pedal_loop(const int* ids, int n) {
    constexpr int malformed = 8, pairs = 16, span_ticks = 250;
    if (n < malformed) return 0;
    const int last = ids[n - 1];
    if (last == 389 || last == 390) {
        // A pedal opener must be followed by a timestamp.
        for (int i = n - malformed; i < n; ++i)
            if (ids[i] != 389 && ids[i] != 390) return 0;
        return malformed;
    }
    if (n < 2 * pairs || last < 418) return 0;
    int low = last, high = last;
    for (int i = n - 2; i >= n - 2 * pairs; i -= 2) {
        const int op = ids[i], time = ids[i + 1];
        if ((op != 389 && op != 390) || time < 418 || time >= boundary) return 0;
        if (time < low) low = time;
        if (time > high) high = time;
    }
    return high - low <= span_ticks ? 2 * pairs : 0;
}
// Match warmed, batch-one Aria by default. Preserve fused for comparisons.
enum class SelectionMath { fused, aria };
inline constexpr SelectionMath default_selection = SelectionMath::aria;
inline constexpr int aria_lanes = 1024;
int choose_cpu(std::span<const ops::BF> scores, SelectionMath math = default_selection); // -1 if nonfinite
void advance_cpu(State& state, std::span<int> sequence, int token);

// Device addresses. Forced choices are only used in diagnostic replay.
void select(ops::Matrix<const ops::BF> scores, State* state, int* sequence,
            const Stream& stream, const int* forced = nullptr, SelectionMath math = default_selection);
} // namespace orpheus::inference
