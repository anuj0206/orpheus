#include "model/model.hpp"
#include <chrono>
#include <memory>

namespace orpheus {
namespace {
using Clock = std::chrono::steady_clock;

double elapsed(Clock::time_point from, Clock::time_point to) {
    return std::chrono::duration<double, std::milli>(to - from).count();
}
} // namespace

Model Model::load(const std::filesystem::path& path, LoadTimings* timings) {
    const auto start = Clock::now();
    SafeFile input(path);
    const auto& index = input.index();
    const auto mode = validate_prepared(index);
    const auto indexed = Clock::now();

    auto host = std::make_unique_for_overwrite<std::byte[]>(index.bytes);
    std::span<std::byte> bytes(host.get(), index.bytes);
    input.read(0, bytes);
    const auto read = Clock::now();
    validate_payload(index, bytes);
    const auto validated = Clock::now();

    const auto profile = device_profile();
    if (profile.free_bytes < index.bytes)
        throw std::runtime_error("insufficient free GPU memory for model weights");
    Stream stream;
    DeviceBuffer<std::byte> storage(index.bytes);
    const auto allocated = Clock::now();
    storage.upload(bytes, stream);
    stream.synchronize();
    if (timings) {
        *timings = {elapsed(start, indexed), elapsed(indexed, read), elapsed(read, validated),
                    elapsed(validated, allocated), elapsed(allocated, Clock::now())};
    }
    return Model(mode, profile.ordinal, index, std::move(storage));
}
} // namespace orpheus
