#pragma once
#include "orpheus/window.hpp"
#include <algorithm>
#include <cmath>
#include <numbers>
#include <numeric>

namespace orpheus::audio {
// Hann-windowed sinc with the reference's six lobes and 0.99 rolloff.
// Advance the center on an integer clock so neither block boundaries nor long
// recordings introduce drift. Only the next filter's left wing must be kept.
class Sinc {
    int step_, phases_, radius_, phase_ = 0;
    std::int64_t center_ = 0, base_ = 0;
    std::vector<float> weights_, history_;
public:
    explicit Sinc(int rate) {
        const int gcd = std::gcd(rate, sample_rate);
        step_ = rate / gcd;
        phases_ = sample_rate / gcd;
        const double cutoff = 0.99 * sample_rate / rate;
        radius_ = int(std::ceil(6 / cutoff));
        for (int p = 0; p < phases_; ++p) {
            for (int j = -radius_; j <= radius_; ++j) {
                const double x = (j - double(p) / phases_) * cutoff;
                const double t = std::numbers::pi * x;
                const double win = std::cos(t / 12);
                weights_.push_back(std::abs(x) >= 6 ? 0.f :
                    float(cutoff * win * win * (t == 0 ? 1 : std::sin(t) / t)));
            }
        }
    }

    void convert(std::span<const float> input, bool eof, std::vector<float>& out) {
        history_.insert(history_.end(), input.begin(), input.end());
        const auto end = base_ + std::int64_t(history_.size());
        out.clear();
        while (center_ < end - (eof ? 0 : radius_)) {
            const auto first = center_ - radius_;
            const auto* w = weights_.data() + phase_ * (2 * radius_ + 1);
            double sum = 0;
            for (auto i = std::max(base_, first); i <= std::min(end - 1, center_ + radius_); ++i)
                sum += double(history_[i - base_]) * w[i - first];
            out.push_back(float(sum));
            phase_ += step_;
            center_ += phase_ / phases_;
            phase_ %= phases_;
        }
        const auto next = std::clamp(center_ - radius_, base_, end);
        history_.erase(history_.begin(), history_.begin() + (next - base_));
        base_ = next;
    }
};
} // namespace orpheus::audio
