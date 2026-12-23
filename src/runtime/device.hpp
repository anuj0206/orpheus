#pragma once

#include <cuda_runtime_api.h>
#include <cstddef>
#include <source_location>

namespace orpheus {
void check(cudaError_t status,
           std::source_location where = std::source_location::current());
cudaDeviceProp current_device();

struct DeviceProfile {
    int ordinal;
    cudaDeviceProp properties;
    std::size_t free_bytes;
    std::size_t total_bytes;
    int compute_capability() const { return properties.major * 10 + properties.minor; }
    bool native_bf16() const { return compute_capability() >= 80; }
};

DeviceProfile device_profile();
} // namespace orpheus
