#pragma once

#include "core/size.hpp"
#include <array>
#include <span>
#include <type_traits>
#include <utility>

namespace orpheus {

// Host-side metadata. The borrowed storage may live on the CPU or GPU.
// All strides, offsets and extents count elements, never bytes.
template<class T, std::size_t... Extents>
class TensorView {
    template<class, std::size_t...> friend class TensorView;
public:
    static constexpr std::size_t rank = sizeof...(Extents);
    static_assert(rank > 0);
    using Shape = std::array<std::size_t, rank>;
    static constexpr Shape fixed{Extents...};

    // Ops may borrow mutable views as read-only inputs and relax fixed axes.
    // Never discard constness or assume a dynamic extent has a fixed value.
    template<class U, std::size_t... Other>
        requires (sizeof...(Other) == rank && std::is_convertible_v<U(*)[], T(*)[]> &&
                  ((Extents == std::dynamic_extent || Extents == Other) && ...))
    TensorView(const TensorView<U, Other...>& other) noexcept
        : storage_(other.storage_), shape_(other.shape_), strides_(other.strides_), count_(other.count_) {}

    explicit TensorView(std::span<T> storage, Shape shape = fixed)
        : TensorView(storage, shape, dense_strides(shape)) {}

    TensorView(std::span<T> storage, Shape shape, Shape strides)
        : storage_(storage), shape_(shape), strides_(strides) {
        for (std::size_t i = 0; i < rank; ++i) {
            if (shape[i] == std::dynamic_extent ||
                (fixed[i] != std::dynamic_extent && shape[i] != fixed[i]))
                throw std::invalid_argument("invalid tensor extent");
            count_ = checked_mul(count_, shape[i]);
        }
        if (!count_) return;
        std::size_t required = 1;
        for (std::size_t i = 0; i < rank; ++i)
            required = checked_add(required, checked_mul(shape[i] - 1, strides[i]));
        if (required > storage.size()) throw std::out_of_range("tensor exceeds storage");
        storage_ = storage.first(required);
    }

    T* data() const noexcept { return storage_.data(); }
    std::size_t size() const noexcept { return count_; }
    std::size_t extent(std::size_t axis) const { return shape_.at(axis); }
    std::size_t stride(std::size_t axis) const { return strides_.at(axis); }

    bool contiguous() const noexcept {
        if (!count_) return true;
        std::size_t step = 1;
        for (std::size_t i = rank; i-- > 0;) {
            if (shape_[i] > 1 && strides_[i] != step) return false;
            step *= shape_[i];
        }
        return true;
    }

    template<std::size_t Axis>
    auto slice(std::size_t first, std::size_t length) const {
        static_assert(Axis < rank);
        if (first > shape_[Axis] || length > shape_[Axis] - first)
            throw std::out_of_range("invalid tensor slice");
        auto shape = shape_;
        shape[Axis] = length;
        // An empty slice has no addressable elements, even at a strided end.
        auto sub = length && count_ ? storage_.subspan(first * strides_[Axis])
                                   : storage_.first(0);
        return [&]<std::size_t... I>(std::index_sequence<I...>) {
            using Result = TensorView<T, (I == Axis ? std::dynamic_extent : fixed[I])...>;
            return Result(sub, shape, strides_);
        }(std::make_index_sequence<rank>{});
    }

    template<std::size_t... Dims>
    auto reshape(typename TensorView<T, Dims...>::Shape shape = {Dims...}) const {
        if (!contiguous()) throw std::invalid_argument("reshape needs contiguous storage");
        TensorView<T, Dims...> result(storage_, shape);
        if (result.size() != count_) throw std::invalid_argument("reshape changes element count");
        return result;
    }

private:
    static Shape dense_strides(Shape shape) {
        Shape strides{};
        std::size_t step = 1;
        for (std::size_t i = rank; i-- > 0;) {
            strides[i] = step;
            step = checked_mul(step, shape[i]);
        }
        return strides;
    }

    std::span<T> storage_;
    Shape shape_, strides_;
    std::size_t count_ = 1;
};
} // namespace orpheus
