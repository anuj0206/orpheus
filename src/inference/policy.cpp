#include "inference/policy.hpp"
#include <algorithm>
#include <cmath>

namespace orpheus::inference {
const char* name(Stop reason) {
    switch (reason) {
        case Stop::running: return "running";
        case Stop::eos: return "eos";
        case Stop::window: return "window";
        case Stop::budget: return "budget";
        case Stop::context: return "context";
        case Stop::nonfinite: return "nonfinite";
        case Stop::cancelled: return "cancelled";
        case Stop::repetition: return "repetition";
    }
    throw std::logic_error("unknown decoder stop");
}

State start(int prompt, int budget, bool guard_repetition) {
    if (prompt <= 0 || prompt >= sequence_limit || budget <= 0 || budget > capacity)
        throw std::invalid_argument("invalid prompt length or generation budget");
    State state{prompt - 1, prompt, prompt, budget};
    state.guard_repetition = guard_repetition;
    return state;
}

int choose_cpu(std::span<const ops::BF> scores, SelectionMath math) {
    if (scores.size() != vocabulary) throw std::invalid_argument("expected 3419 logits");
    float values[vocabulary];
    int best = 0;
    for (int i = 0; i < vocabulary; ++i) {
        values[i] = float(scores[i]);
        if (i == 389) values[i] = float(__float2bfloat16_rn(values[i] * 1.05f));
        if (!std::isfinite(values[i])) return -1;
        if (values[i] > values[best]) best = i;
    }
    const float peak = values[best];
    // Mirror select_kernel's per-thread sums, tree and weighted sum.
    // Reordering either reduction can move a near-half ID across a rounding boundary.
    const bool aria = math == SelectionMath::aria;
    const int lanes = aria ? aria_lanes : selection_threads;
    float totals[aria_lanes]{};
    for (int i = 0; i < vocabulary; ++i) {
        values[i] = std::exp(values[i] - peak);
        totals[i % lanes] += values[i];
    }
    auto reduce = [](float* x, int n) {
        for (int d = n / 2; d; d /= 2)
            for (int t = 0; t < d; ++t) x[t] += x[t + d];
    };
    if (aria) {
        for (int i = 0; i < aria_lanes; i += 32) {
            reduce(totals + i, 32);
            totals[i / 32] = totals[i];
        }
        reduce(totals, 32);
        // A five-ID interval intersects at most two aligned groups of four.
        float mass[2]{}, weighted[2]{};
        const int first = std::max(0, best - 2);
        for (int i = first; i <= std::min(vocabulary - 1, best + 2); ++i) {
            if (i != best && i < 392) continue;
            const int group = i / 4 - first / 4;
            const float p = values[i] / totals[0];
            volatile float product = p * float(i);
            mass[group] += p;
            weighted[group] += product;
        }
        return int(std::round((weighted[0] + weighted[1]) / (mass[0] + mass[1] + 1e-9f)));
    }
    reduce(totals, lanes);

    float sum = 0, weighted = 0;
    for (int i = std::max(0, best - 2); i <= std::min(vocabulary - 1, best + 2); ++i) {
        if (i != best && i < 392) continue;
        const float p = values[i] / totals[0];
        sum += p;
        weighted = std::fma(p, float(i), weighted);
    }
    return int(std::nearbyint(weighted / (sum + 1e-9f)));
}

void advance_cpu(State& s, std::span<int> seq, int token) {
    if (s.stop != Stop::running) return;
    if (seq.size() != capacity || token < -1 || token >= vocabulary)
        throw std::invalid_argument("bad decoder state or choice");
    s.last = token;
    if (token < 0) {
        s.stop = Stop::nonfinite;
    } else {
        ++s.steps;
        if (token >= boundary) {
            s.length = std::max(s.prompt, s.length - 1);
            s.stop = Stop::window;
        } else {
            seq[s.length++] = token;
            if (s.guard_repetition)
                s.suspect = pedal_loop(seq.data() + s.prompt, s.length - s.prompt);
            if (s.suspect) s.stop = Stop::repetition;
            else if (token == 1) s.stop = Stop::eos;
            else if (s.length == sequence_limit) s.stop = Stop::context;
            else if (s.steps == s.budget) s.stop = Stop::budget;
        }
    }
    s.position = s.stop == Stop::running ? s.length - 1 : -1;
}
} // namespace orpheus::inference
