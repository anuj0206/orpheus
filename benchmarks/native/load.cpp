#include "model/model.hpp"
#include <algorithm>
#include <array>
#include <chrono>
#include <iostream>

#ifdef _WIN32
#include <windows.h>
#include <psapi.h>
#endif

namespace {
struct Sample {
    orpheus::LoadTimings steps;
    double total;
};

void report(const char* kind, const Sample& sample) {
    const auto& s = sample.steps;
    std::cout << R"({"phase":")" << kind << R"(","header_ms":)" << s.header_ms
              << R"(,"read_ms":)" << s.read_ms << R"(,"validate_and_pack_ms":)" << s.validate_ms
              << R"(,"device_setup_ms":)" << s.device_ms << R"(,"upload_ms":)" << s.upload_ms
              << R"(,"total_ms":)" << sample.total << "}\n";
}
} // namespace

// Run one precision per process to isolate context creation and memory peaks.
void benchmark_load(const char* path) {
    using namespace orpheus;
    using Clock = std::chrono::steady_clock;
    std::array<double, 11> warm{};
    for (std::size_t i = 0; i <= warm.size(); ++i) {
        Sample trial{};
        const auto start = Clock::now();
        const auto model = Model::load(path, &trial.steps);
        trial.total = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
        if (i == 0) {
            int driver{}, runtime{};
            check(cudaDriverGetVersion(&driver));
            check(cudaRuntimeGetVersion(&runtime));
            std::cout << R"({"benchmark":"load","gpu":")" << current_device().name
                      << R"(","driver_api":)" << driver << R"(,"runtime":)" << runtime
                      << R"(,"precision":")" << precision_name(model.precision())
                      << R"(","device_weight_bytes":)" << model.payload().size()
                      << R"(,"host_staging_bytes":)" << trial.steps.staging_bytes << "}\n";
        } else {
            warm[i - 1] = trial.total;
        }
        report(i ? "warm" : "first", trial);
    }
    std::sort(warm.begin(), warm.end());
    std::cout << R"({"warm_samples":)" << warm.size()
              << R"(,"warm_p50_ms":)" << warm[warm.size() / 2]
              << R"(,"warm_p95_ms":)" << warm[warm.size() * 95 / 100];
#ifdef _WIN32
    PROCESS_MEMORY_COUNTERS memory{};
    if (GetProcessMemoryInfo(GetCurrentProcess(), &memory, sizeof(memory)))
        std::cout << R"(,"peak_process_working_set_bytes":)" << memory.PeakWorkingSetSize;
#endif
    std::cout << "}\n";
}
