#pragma once

#include "core/device_buffer.hpp"
#include "core/tensor_view.hpp"
#include "model/schema.hpp"
#include <cuda_bf16.h>
#include <algorithm>
#include <cstdint>

namespace orpheus {
struct LoadTimings {
    double header_ms{}, read_ms{}, validate_ms{}, device_ms{}, upload_ms{};
    std::size_t staging_bytes{};
};

struct Int8Projection {
    TensorView<const std::int8_t, std::dynamic_extent, std::dynamic_extent> weights;
    TensorView<const float, std::dynamic_extent, std::dynamic_extent> scales;
};

// One immutable allocation on the current device. Views borrow that allocation.
class Model {
public:
    static Model load(const std::filesystem::path& path, LoadTimings* timings = nullptr);
    Precision precision() const noexcept { return precision_; }
    int device() const noexcept { return device_; }
    const Index& index() const noexcept { return index_; }
    std::span<const std::byte> payload() const noexcept { return storage_.span(); }

    template<class T, std::size_t... Dims>
    TensorView<const T, Dims...> tensor(const std::string& name) const {
        static_assert(std::is_same_v<T, float> || std::is_same_v<T, std::int8_t> ||
                      std::is_same_v<T, __nv_bfloat16>);
        constexpr auto type = std::is_same_v<T, float> ? DType::f32 :
                              std::is_same_v<T, std::int8_t> ? DType::i8 : DType::bf16;
        const auto& entry = index_.tensors.at(name);
        if (entry.spec.type != type || entry.spec.shape.size() != sizeof...(Dims))
            throw std::invalid_argument("wrong type or rank for " + name);
        using View = TensorView<const T, Dims...>;
        typename View::Shape shape{};
        std::copy(entry.spec.shape.begin(), entry.spec.shape.end(), shape.begin());
        const auto* ptr = reinterpret_cast<const T*>(storage_.data() + entry.offset);
        return View({ptr, entry.spec.bytes() / sizeof(T)}, shape);
    }

    Int8Projection projection(const std::string& weight) const {
        return {tensor<std::int8_t, std::dynamic_extent, std::dynamic_extent>(weight),
                tensor<float, std::dynamic_extent, std::dynamic_extent>(scale_name(weight))};
    }

private:
    Model(Precision precision, int device, Index index, DeviceBuffer<std::byte> storage)
        : precision_(precision), device_(device), index_(std::move(index)), storage_(std::move(storage)) {}

    Precision precision_;
    int device_;
    Index index_;
    DeviceBuffer<std::byte> storage_;
};
} // namespace orpheus
