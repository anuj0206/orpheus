#include "inference/policy.hpp"
#include "ops/validate.hpp"

namespace orpheus::inference {
namespace {
constexpr int threads = selection_threads;

__global__ void condition_kernel(cudaGraphConditionalHandle handle, bool initialize,
                                 int* iterations, const State* state, int bucket) {
    // One thread, ordered after selection, even if selection returned early.
    // A stalled decoder still consumes one iteration on every pass.
    const int count = initialize ? 0 : *iterations + 1;
    *iterations = count;
    const bool more = count < replay_group && state->stop == Stop::running &&
                      state->steps < state->budget && state->position >= 0 &&
                      state->position < bucket && state->length < sequence_limit;
    cudaGraphSetConditional(handle, more ? 1u : 0u);
}

__device__ float warp_sum(float x) {
    for (int d = 16; d; d /= 2) x += __shfl_down_sync(0xffffffff, x, d);
    return x;
}

template<bool aria>
__global__ void select_kernel(const ops::BF* scores, State* state, int* ids, const int* forced) {
    if (state->stop != Stop::running) return;
    __shared__ float values[vocabulary];
    __shared__ int top[threads];
    __shared__ float sums[threads];
    const int t = threadIdx.x;
    int best = t;
    bool bad = false;
    for (int i = t; i < vocabulary; i += threads) {
        float x = float(scores[i]);
        if (i == 389) x = float(__float2bfloat16_rn(x * 1.05f));
        values[i] = x;
        bad |= !isfinite(x);
        if (x > values[best]) best = i;
    }
    if (__syncthreads_or(bad)) {
        if (!t) {
            state->last = -1;
            state->position = -1;
            state->stop = Stop::nonfinite;
        }
        return;
    }
    top[t] = best;
    __syncthreads();
    for (int delta = threads / 2; delta; delta /= 2) {
        if (t < delta) {
            const int other = top[t + delta];
            if (values[other] > values[best] ||
                (values[other] == values[best] && other < best)) best = other;
            top[t] = best;
        }
        __syncthreads();
    }
    best = top[0];
    const float peak = values[best];
    __syncthreads();
    int choice;
    if constexpr (aria) {
        // Reproduce the batch-one FP32 softmax tree with 256 physical threads.
        // Each warp produces one partial per 256-lane pass.
        static_assert(aria_lanes == 32 * 32 && aria_lanes % threads == 0);
        for (int lane = t; lane < aria_lanes; lane += threads) {
            float subtotal = 0.f;
            for (int i = lane; i < vocabulary; i += aria_lanes) {
                values[i] = expf(values[i] - peak);
                subtotal += values[i];
            }
            subtotal = warp_sum(subtotal);
            if (lane % 32 == 0) sums[lane / 32] = subtotal;
        }
        __syncthreads();
        if (t >= 32) return;
        const float total = warp_sum(sums[t]);
        if (t) return;
        float mass[2]{}, weighted[2]{};
        const int first = max(0, best - 2);
        for (int i = first; i <= min(vocabulary - 1, best + 2); ++i) {
            if (i != best && i < 392) continue;
            const int group = i / 4 - first / 4;
            const float p = values[i] / total;
            mass[group] += p;
            weighted[group] = __fadd_rn(weighted[group], __fmul_rn(p, float(i)));
        }
        choice = int(roundf((weighted[0] + weighted[1]) / (mass[0] + mass[1] + 1e-9f)));
    } else {
        float total = 0;
        for (int i = t; i < vocabulary; i += threads) {
            values[i] = expf(values[i] - peak);
            total += values[i];
        }
        sums[t] = total;
        __syncthreads();
        for (int delta = threads / 2; delta; delta /= 2) {
            if (t < delta) sums[t] += sums[t + delta];
            __syncthreads();
        }
        if (t) return;
        float sum = 0, weighted = 0;
        for (int i = max(0, best - 2); i <= min(vocabulary - 1, best + 2); ++i) {
            if (i != best && i < 392) continue;
            const float p = values[i] / sums[0];
            sum += p;
            weighted = __fmaf_rn(p, float(i), weighted);
        }
        choice = __float2int_rn(weighted / (sum + 1e-9f));
    }
    const int token = forced ? forced[state->steps] : choice;
    state->last = token;
    ++state->steps;
    if (token >= boundary) {
        state->length = max(state->prompt, state->length - 1);
        state->stop = Stop::window;
    } else {
        ids[state->length++] = token;
        if (state->guard_repetition)
            state->suspect = pedal_loop(ids + state->prompt, state->length - state->prompt);
        if (state->suspect) state->stop = Stop::repetition;
        else if (token == 1) state->stop = Stop::eos;
        else if (state->length == sequence_limit) state->stop = Stop::context;
        else if (state->steps >= state->budget) state->stop = Stop::budget;
    }
    state->position = state->stop == Stop::running ? state->length - 1 : -1;
}
} // namespace

void loop_condition(cudaGraphConditionalHandle handle, bool initialize, int* iterations,
                    const State* state, int bucket, const Stream& stream) {
    condition_kernel<<<1, 1, 0, stream.get()>>>(handle, initialize, iterations, state, bucket);
    check(cudaGetLastError());
}

void select(ops::Matrix<const ops::BF> scores, State* state, int* sequence,
            const Stream& stream, const int* forced, SelectionMath math) {
    ops::detail::dense(scores);
    ops::detail::require(scores.size() == vocabulary && scores.extent(0) == 1 &&
                         state && sequence, "invalid selection input");
    if (math == SelectionMath::aria)
        select_kernel<true><<<1, threads, 0, stream.get()>>>(scores.data(), state, sequence, forced);
    else
        select_kernel<false><<<1, threads, 0, stream.get()>>>(scores.data(), state, sequence, forced);
    check(cudaGetLastError());
}
} // namespace orpheus::inference
