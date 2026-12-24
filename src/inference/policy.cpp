#include "inference/policy.hpp"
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

int choose_cpu(std::span<const ops::BF> scores) {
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
    float total = 0;
    for (auto& value : values) {
        value = std::exp(value - peak);
        total += value;
    }
    float sum = 0, weighted = 0;
    for (int i = 0; i < vocabulary; ++i) {
        if (i != best && (i < 392 || std::abs(i - best) > 2)) continue;
        const float p = values[i] / total;
        sum += p;
        weighted += p * i;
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
