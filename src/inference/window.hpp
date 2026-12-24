#pragma once

#include "inference/decoder.hpp"

namespace orpheus::inference {
SampleRange output_range(const WindowRequest& request);
WindowResult window_result(Result result, SampleRange range, std::int64_t origin);
} // namespace orpheus::inference
