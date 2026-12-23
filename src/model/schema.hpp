#pragma once

#include "model/safetensors.hpp"

namespace orpheus {
enum class Precision { int8, bf16 };
constexpr std::size_t group_size = 128;
const char* precision_name(Precision precision);

// Each output has either one source tensor or three consecutive Q/K/V inputs.
struct WeightPlan {
    std::string name;
    std::vector<std::string> inputs;
    TensorSpec shape_fp32;
    bool project;
};
const std::vector<WeightPlan>& weight_plan();
Index source_schema();
Index normalized_source(const Index& source);
Index prepared_schema(Precision precision);
Precision validate_prepared(const Index& index);
void validate_payload(const Index& index, std::span<const std::byte> bytes);
std::string scale_name(const std::string& weight);
} // namespace orpheus
