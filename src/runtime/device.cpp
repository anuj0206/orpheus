#include "runtime/device.hpp"

#include <stdexcept>
#include <string>

namespace orpheus {
void check(cudaError_t status, std::source_location where) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(where.file_name()) + ":" +
            std::to_string(where.line()) + " " + cudaGetErrorName(status) +
            " - " + cudaGetErrorString(status));
    }
}

cudaDeviceProp current_device() {
    int id{};
    check(cudaGetDevice(&id));
    cudaDeviceProp props{};
    check(cudaGetDeviceProperties(&props, id));
    return props;
}
} // namespace orpheus
