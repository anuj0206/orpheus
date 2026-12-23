#pragma once

#include "model/schema.hpp"
#include <cstdint>

namespace orpheus {
void quantize(std::span<const float> values, std::span<std::int8_t> quantized,
              std::span<float> scales);
std::uint16_t bf16_bits(float value);
void convert(const std::filesystem::path& source, const std::filesystem::path& output,
             Precision precision);
} // namespace orpheus
