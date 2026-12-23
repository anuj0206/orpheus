#pragma once

#include <cuda_runtime_api.h>
#include <source_location>

namespace orpheus {
void check(cudaError_t status,
           std::source_location where = std::source_location::current());
cudaDeviceProp current_device();
} // namespace orpheus
