#include "check.hpp"
#include "inference/policy.hpp"
#include <iostream>
#include <limits>

using namespace orpheus;
using namespace orpheus::inference;
using namespace orpheus::ops;

int main() try {
    Stream stream;
    DeviceBuffer<BF> logits(vocabulary);
    DeviceBuffer<State> state(1);
    DeviceBuffer<int> ids(capacity);
    std::vector<int> initial(capacity, -7), actual(capacity);
    std::vector<BF> scores(vocabulary);
    auto run = [&](int prompt, int budget, std::initializer_list<std::pair<int, float>> peaks,
                   int expected, Stop stop) {
        std::fill(scores.begin(), scores.end(), BF(-30.f));
        for (auto [i, value] : peaks) scores[i] = value;
        REQUIRE(choose_cpu(scores) == expected);
        auto cpu = start(prompt, budget);
        auto tokens = initial;
        state.upload({&cpu, 1}, stream);
        ids.upload(initial, stream);
        logits.upload(scores, stream);
        stream.synchronize();
        for (int i = 0; i < 8; ++i) {
            advance_cpu(cpu, tokens, expected);
            select(Matrix<const BF>(logits.span(), {1, vocabulary}), state.data(), ids.data(), stream);
        }
        State result{};
        state.download({&result, 1}, stream);
        ids.download(actual, stream);
        stream.synchronize();
        REQUIRE(cpu.stop == stop && result.stop == stop);
        REQUIRE(result.length == cpu.length && result.steps == cpu.steps && result.last == cpu.last);
        REQUIRE(result.position == -1 && tokens == actual);
        return result;
    };
    run(1, 8, {{1, 10.f}, {256, 10.f}}, 1, Stop::eos);
    run(1, 1, {{389, 10.f}, {390, 10.25f}}, 389, Stop::budget);
    run(1, 1, {{392, 9.9f}, {393, 10.f}, {391, 9.8f}, {394, 9.9f}}, 393, Stop::budget);
    run(1, 1, {{410, 10.f}, {411, 9.9f}, {412, 9.9f}}, 411, Stop::budget);
    run(1, 1, {{3418, 10.f}}, 3418, Stop::window);
    run(4, 1, {{2417, 10.f}}, 2417, Stop::budget);
    REQUIRE(run(4, 1, {{2418, 10.f}}, 2418, Stop::window).length == 4);
    run(1, 8, {{16, std::numeric_limits<float>::quiet_NaN()}}, -1, Stop::nonfinite);
    run(1, 8, {{3418, std::numeric_limits<float>::infinity()}}, -1, Stop::nonfinite);
    REQUIRE(run(4094, 8, {{390, 10.f}}, 390, Stop::context).length == 4095);
    expect_error<std::invalid_argument>([] { start(4095, 1); });
    expect_error<std::invalid_argument>([] { start(0, 1); });
    expect_error<std::invalid_argument>([] { start(1, 0); });

    // A queued write after a stop must leave even an unwritten slot unchanged.
    DeviceBuffer<BF> cache(2 * 768 * capacity), source(768);
    Cache<BF> keys(cache.span(), {12, capacity, 64});
    Cache<BF> values(cache.span().subspan(768 * capacity), {12, capacity, 64});
    Matrix<BF> x(source.span(), {1, 768});
    std::vector<BF> ones(768, BF(1.f));
    source.upload(ones, stream);
    check(cudaMemsetAsync(cache.data(), 0, cache.span().size_bytes(), stream.get()));
    int final = capacity - 1;
    DeviceBuffer<int> index(1);
    index.upload({&final, 1}, stream);
    write_kv(x, x, keys, values, stream, index.data());
    check(cudaMemsetAsync(source.data(), 0, source.span().size_bytes(), stream.get()));
    write_kv(x, x, keys, values, stream, &state.data()->position);
    std::vector<BF> host(cache.size());
    cache.download(host, stream);
    stream.synchronize();
    for (std::size_t i = 0; i < host.size(); ++i)
        REQUIRE(float(host[i]) == (i / 64 % capacity == capacity - 1 ? 1.f : 0.f));
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
