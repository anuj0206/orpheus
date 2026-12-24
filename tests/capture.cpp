#include "audio/capture.hpp"
#include "check.hpp"
#include <algorithm>
#include <chrono>
#include <iostream>

using namespace orpheus::audio;

int main() try {
    SampleQueue queue(5);
    std::vector<float> out;
    const float part[]{1, 2, 3};
    REQUIRE(!queue.drain(out));
    queue.push(part);
    REQUIRE(queue.drain(out) && out == std::vector<float>({1,2,3}));
    queue.push(part);
    queue.push(std::span(part).first(2));
    REQUIRE(queue.drain(out) && out == std::vector<float>({1,2,3,1,2}));
    queue.push(part);
    queue.push(part);
    expect_error<std::runtime_error>([&] { queue.drain(out); });

    // Exercise the real callback, resampler and shutdown without accessing a mic.
    Capture source({}, Capture::Backend::test_silence);
    REQUIRE(source.rate() == 48000);
    using Clock = std::chrono::steady_clock;
    auto start = Clock::now();
    std::size_t received = 0;
    source.run([&] { return received >= 1600 || Clock::now()-start > std::chrono::seconds(3); },
               [&](std::span<const float> data) {
                   REQUIRE(std::ranges::all_of(data, [](float x) { return x == 0; }));
                   received += data.size();
               });
    REQUIRE(received >= 1600);
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
