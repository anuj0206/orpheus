#include "model/model.hpp"
#include "model/convert.hpp"
#include <chrono>
#include <cstring>
#include <memory>

namespace orpheus {
namespace {
using Clock = std::chrono::steady_clock;

double elapsed(Clock::time_point from, Clock::time_point to) {
    return std::chrono::duration<double, std::milli>(to - from).count();
}

// Compact in increasing file offset order. The write cursor can only lag
// the read cursor, even if another writer reordered the tensor directory.
Index execution_layout(const Index& input, std::span<std::byte> bytes) {
    std::vector<const decltype(input.tensors)::value_type*> entries;
    for (const auto& entry : input.tensors) entries.push_back(&entry);
    std::sort(entries.begin(), entries.end(), [](const auto* a, const auto* b) {
        return a->second.offset < b->second.offset;
    });
    Index result;
    result.metadata = input.metadata;
    for (const auto* entry : entries) {
        const auto& [name, tensor] = *entry;
        auto spec = tensor.spec;
        const auto n = spec.bytes();
        auto* src = bytes.data() + tensor.offset;
        auto* dst = bytes.data() + result.bytes;
        if (spec.type == DType::f32 && (name == "decoder.output.weight" ||
            (name.starts_with("encoder.") && name.ends_with(".weight") && spec.shape.size() >= 2) ||
            (name.starts_with("decoder.blocks.") && name.find("attn.") != std::string::npos &&
             name.ends_with(".weight")))) {
            for (std::size_t i = 0; i < n; i += sizeof(float)) {
                float x;
                std::memcpy(&x, src + i, sizeof(x));
                const auto bits = bf16_bits(x);
                std::memcpy(dst + i / 2, &bits, sizeof(bits));
            }
            spec.type = DType::bf16;
        } else {
            std::memmove(dst, src, n);
        }
        result.append(name, std::move(spec));
    }
    return result;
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
    auto layout = execution_layout(index, bytes);
    const auto validated = Clock::now();

    const auto profile = device_profile();
    if (profile.free_bytes < layout.bytes)
        throw std::runtime_error("insufficient free GPU memory for model weights");
    Stream stream;
    DeviceBuffer<std::byte> storage(layout.bytes);
    const auto allocated = Clock::now();
    storage.upload(bytes.first(layout.bytes), stream);
    stream.synchronize();
    if (timings) {
        *timings = {elapsed(start, indexed), elapsed(indexed, read), elapsed(read, validated),
                    elapsed(validated, allocated), elapsed(allocated, Clock::now()), index.bytes};
    }
    return Model(mode, profile.ordinal, std::move(layout), std::move(storage));
}
} // namespace orpheus
