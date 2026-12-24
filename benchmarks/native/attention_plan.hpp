#pragma once

#include "inference/decoder.hpp"
#include <string>
#include <string_view>

namespace orpheus::inference::fixture {
// A cross configuration alone leaves self-attention on the reference.
// An optional list specifies all six self buckets in increasing order.
inline AttentionPlan parse_plan(std::string_view spec) {
    auto next = [&]() -> ops::AttentionConfig {
        const auto end = spec.find(',');
        const auto part = spec.substr(0, end);
        spec = end == spec.npos ? std::string_view{} : spec.substr(end + 1);
        if (end != spec.npos && spec.empty()) throw std::invalid_argument("empty attention setting");
        if (part == "ref") return {};
        using Math = ops::AttentionMath;
        if (part == "ordered") return ops::AttentionConfig::ordered();
        if (part == "paired-dot") return ops::AttentionConfig::ordered(Math::paired_dot);
        if (part == "warp-mass") return ops::AttentionConfig::ordered(Math::warp_mass);
        if (part == "eight-stripes") return ops::AttentionConfig::ordered(Math::eight_stripes);
        for (int threads : {128, 256})
            for (int splits : {1, 2, 4, 8, 16})
                if (part == std::to_string(threads) + "x" + std::to_string(splits))
                    return {threads, splits};
        throw std::invalid_argument("expected ref, ordered, diagnostic mode or THREADSxSPLITS");
    };
    AttentionPlan plan;
    plan.cross = next();
    if (!spec.empty())
        for (auto& self : plan.self) self = next();
    if (!spec.empty()) throw std::invalid_argument("too many attention settings");
    return plan;
}
} // namespace orpheus::inference::fixture
