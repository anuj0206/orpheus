#include "../check.hpp"
#include "core/tensor_view.hpp"

#include <iostream>
#include <type_traits>
#include <vector>

int main() try {
    using namespace orpheus;
    using Cache = TensorView<float, 12, 4096, 64>;
    std::vector<float> data(12 * 4096 * 64);
    Cache cache(data);
    auto prefix = cache.slice<1>(0, 512);
    using ReadView = TensorView<const float, 12, std::dynamic_extent, 64>;
    static_assert(std::is_convertible_v<Cache, ReadView>);
    static_assert(!std::is_convertible_v<ReadView, Cache>);
    static_assert(!std::is_convertible_v<Cache, TensorView<const float, 12, 512, 64>>);
    ReadView borrowed = prefix;
    REQUIRE(borrowed.data() == cache.data() && borrowed.stride(0) == 262144);
    static_assert(std::is_same_v<decltype(prefix), TensorView<float, 12, std::dynamic_extent, 64>>);
    REQUIRE(prefix.size() == 12 * 512 * 64);
    REQUIRE(prefix.stride(0) == 262144);
    REQUIRE(prefix.stride(1) == 64);
    REQUIRE(!prefix.contiguous());
    REQUIRE(prefix.slice<0>(2, 1).slice<1>(3, 4).data() == data.data() + 2 * 262144 + 192);
    REQUIRE(cache.slice<1>(4096, 0).size() == 0);
    REQUIRE(cache.slice<1>(0, 0).slice<0>(1, 1).size() == 0);
    auto flat = cache.reshape<12, std::dynamic_extent>({12, 262144});
    REQUIRE(flat.contiguous() && flat.data() == cache.data());
    expect_error<std::invalid_argument>([&] { prefix.reshape<12, 32768>(); });
    expect_error<std::invalid_argument>([&] { cache.reshape<32>(); });
    expect_error<std::out_of_range>([&] { prefix.slice<1>(512, 1); });
    expect_error<std::out_of_range>([&] { cache.slice<1>(1, std::dynamic_extent); });
    expect_error<std::invalid_argument>([&] { Cache bad(data, {11, 4096, 64}); });
    expect_error<std::out_of_range>([&] { Cache bad(std::span<float>(data).first(12)); });
    expect_error<std::out_of_range>([&] { Cache bad(data, Cache::fixed, {262145, 64, 1}); });
    expect_error<std::overflow_error>([&] {
        TensorView<float, 2> bad(data, {2}, {std::dynamic_extent});
    });
    expect_error<std::overflow_error>([&] {
        TensorView<float, std::dynamic_extent, 3> bad(data, {std::dynamic_extent - 1, 3});
    });
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
