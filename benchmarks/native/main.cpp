#include "core/device_buffer.hpp"
#include "ops.hpp"

#include <algorithm>
#include <array>
#include <iostream>
#include <stdexcept>
#include <string_view>
#include <vector>

void benchmark_load(const char* path);

int main(int argc, char** argv) try {
    if (argc == 5 && std::string_view(argv[1]) == "--ops") {
        run_ops(argv[2], argv[3], argv[4], true);
        return 0;
    }
    if (argc == 3 && std::string_view(argv[1]) == "--load") {
        benchmark_load(argv[2]);
        return 0;
    }
    if (argc != 1) {
        std::cerr << "usage: orpheus-bench [--load MODEL | --ops INT8 BF16 FIXTURE]\n";
        return 2;
    }
    using orpheus::check;
    const auto gpu = orpheus::current_device();
    constexpr size_t bytes = 16 * 1024 * 1024;
    constexpr int warmup = 10;
    std::array<float, 101> samples{};
    orpheus::DeviceBuffer<unsigned char> data(bytes);
    orpheus::Stream stream;
    orpheus::CudaEvent start, end;
    auto run = [&] { check(cudaMemsetAsync(data.data(), 42, bytes, stream.get())); };
    for (int i = 0; i < warmup; ++i) run();
    for (float& ms : samples) {
        start.record(stream);
        run();
        end.record(stream);
        ms = end.milliseconds_since(start);
    }
    std::vector<unsigned char> result(bytes);
    data.download(result, stream);
    stream.synchronize();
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
