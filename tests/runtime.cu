#include "check.hpp"
#include "core/scratch_arena.hpp"
#include "core/tensor_view.hpp"
#include "runtime/graph.hpp"

#include <array>
#include <cstdint>
#include <iostream>

__global__ void copy_prefix(const int* cache, int* output, int stride) {
    const int head = blockIdx.x;
    output[head * blockDim.x + threadIdx.x] = cache[head * stride + threadIdx.x];
}

int main() try {
    using namespace orpheus;
    const auto gpu = device_profile();
    REQUIRE(gpu.compute_capability() > 0 && gpu.properties.multiProcessorCount > 0);
    REQUIRE(gpu.free_bytes <= gpu.total_bytes && gpu.total_bytes > 0);
    std::cout << gpu.properties.name << " compute " << gpu.compute_capability()
              << " native BF16 " << gpu.native_bf16() << '\n';

    static_assert(!std::is_copy_constructible_v<DeviceBuffer<int>>);
    static_assert(std::is_nothrow_move_constructible_v<DeviceBuffer<int>>);
    expect_error<std::invalid_argument>([] { DeviceBuffer<int> invalid(0); });
    expect_error<std::overflow_error>([] { DeviceBuffer<int> invalid(std::dynamic_extent); });
    Stream producer, consumer;
    CudaEvent ready, done;
    expect_error<std::logic_error>([&] { ready.wait_on(consumer); });
    DeviceBuffer<int> input(8);
    auto* base = input.data();
    auto moved = std::move(input);
    REQUIRE(input.size() == 0 && !input.data());
    DeviceBuffer<int> buffer(4);
    buffer = std::move(moved);
    REQUIRE(!moved.data() && buffer.data() == base && buffer.size() == 8);
    std::array<int, 8> values{1,2,3,4,5,6,7,8}, roundtrip{};
    buffer.upload(values, producer);
    std::array<int, 2> patch{21,22};
    buffer.upload(patch, producer, 4);
    expect_error<std::out_of_range>([&] { buffer.upload(values, producer, 1); });
    expect_error<std::out_of_range>([&] { buffer.download(roundtrip, producer, std::dynamic_extent); });

    ScratchArena scratch(512);
    auto first = scratch.reserve<int>(4);
    auto second = scratch.reserve<double>(32, 256);
    REQUIRE(reinterpret_cast<std::uintptr_t>(second.data()) % 256 == 0);
    REQUIRE(scratch.used_bytes() == 512 && scratch.peak_bytes() == 512);
    expect_error<std::out_of_range>([&] { scratch.reserve<int>(1); });
    expect_error<std::invalid_argument>([&] { scratch.reserve<int>(1, 3); });
    expect_error<std::overflow_error>([&] { scratch.reserve<int>(std::dynamic_extent); });

    TensorView<int, 2, 4> cache(buffer.span());
    auto prefix = cache.slice<1>(0, 2);
    copy_prefix<<<2, 2, 0, producer.get()>>>(prefix.data(), first.data(), int(prefix.stride(0)));
    check(cudaGetLastError());
    ready.record(producer);
    ready.wait_on(consumer);
    std::array<int, 4> output{};
    check(cudaMemcpyAsync(output.data(), first.data(), first.size_bytes(),
                          cudaMemcpyDeviceToHost, consumer.get()));
    scratch.rewind();
    auto reused = scratch.reserve<int>(4);
    REQUIRE(first.data() == reused.data() && scratch.peak_bytes() == 512);
    check(cudaMemsetAsync(reused.data(), 0, reused.size_bytes(), consumer.get()));
    std::array<int, 4> cleared{1,1,1,1};
    check(cudaMemcpyAsync(cleared.data(), reused.data(), reused.size_bytes(),
                          cudaMemcpyDeviceToHost, consumer.get()));
    buffer.download(roundtrip, consumer);
    done.record(consumer);
    consumer.synchronize();
    REQUIRE(done.milliseconds_since(ready) >= 0);
    REQUIRE((output == std::array<int, 4>{1,2,21,22}));
    REQUIRE((cleared == std::array<int, 4>{}));
    REQUIRE((roundtrip == std::array<int, 8>{1,2,3,4,21,22,7,8}));

    // A failed capture must give the stream back. Replays must see new inputs
    // at the original addresses, including after the host has changed them.
    Graph graph;
    static_assert(!std::is_copy_constructible_v<Graph>);
    expect_error<std::logic_error>([&] { graph.launch(producer); });
    auto enqueue = [&] {
        copy_prefix<<<2, 2, 0, producer.get()>>>(prefix.data(), first.data(), int(prefix.stride(0)));
        check(cudaGetLastError());
    };
    expect_error<std::runtime_error>([&] {
        graph.capture(producer, [&] {
            enqueue();
            throw std::runtime_error("injected capture failure");
        });
    });
    REQUIRE(!graph.ready());
    graph.capture(producer, enqueue);
    REQUIRE(graph.ready());
    expect_error<std::logic_error>([&] { graph.capture(producer, enqueue); });
    for (int value : {42, 73}) {
        values[0] = value;
        buffer.upload(values, producer);
        graph.launch(producer);
        check(cudaMemcpyAsync(output.data(), first.data(), first.size_bytes(),
                              cudaMemcpyDeviceToHost, producer.get()));
        producer.synchronize();
        REQUIRE((output == std::array<int, 4>{value,2,5,6}));
    }
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
