#include "runtime/device.hpp"

#include <algorithm>
#include <array>
#include <iostream>
#include <stdexcept>
#include <vector>

int main() try {
    using orpheus::check;
    const auto gpu = orpheus::current_device();
    constexpr size_t bytes = 16 * 1024 * 1024;
    constexpr int warmup = 10;
    std::array<float, 101> samples{};
    void* data{};
    cudaStream_t stream{};
    cudaEvent_t start{}, end{};
    check(cudaMalloc(&data, bytes));
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    check(cudaEventCreate(&start));
    check(cudaEventCreate(&end));
    auto run = [&] { check(cudaMemsetAsync(data, 42, bytes, stream)); };
    for (int i = 0; i < warmup; ++i) run();
    for (float& ms : samples) {
        check(cudaEventRecord(start, stream));
        run();
        check(cudaEventRecord(end, stream));
        check(cudaEventSynchronize(end));
        check(cudaEventElapsedTime(&ms, start, end));
    }
    std::vector<unsigned char> result(bytes);
    check(cudaMemcpy(result.data(), data, bytes, cudaMemcpyDeviceToHost));
    check(cudaEventDestroy(start));
    check(cudaEventDestroy(end));
    check(cudaStreamDestroy(stream));
    check(cudaFree(data));
    if (!std::all_of(result.begin(), result.end(), [](auto x) { return x == 42; }))
        throw std::runtime_error("memset validation failed");

    int driver{}, runtime{};
    check(cudaDriverGetVersion(&driver));
    check(cudaRuntimeGetVersion(&runtime));
    std::sort(samples.begin(), samples.end());
    std::cout << R"({"benchmark":"device_memset","gpu":")" << gpu.name
              << R"(","driver_api":)" << driver << R"(,"runtime":)" << runtime
              << R"(,"bytes":)" << bytes << R"(,"warmup":)" << warmup
              << R"(,"samples":)" << samples.size()
              << R"(,"gpu_p50_ms":)" << samples[samples.size() / 2]
              << R"(,"gpu_p95_ms":)" << samples[samples.size() * 95 / 100] << "}\n";
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
