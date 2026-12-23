#pragma once

#include "core/device_buffer.hpp"
#include <algorithm>
#include <bit>

namespace orpheus {
// A phase can reuse storage after the last user is ordered before its next
// write. Rewind changes only the cursor, with no allocation or GPU work.
class ScratchArena {
public:
    explicit ScratchArena(std::size_t bytes) : storage_(bytes) {}
    ScratchArena(const ScratchArena&) = delete;
    ScratchArena& operator=(const ScratchArena&) = delete;

    template<class T>
    std::span<T> reserve(std::size_t count, std::size_t alignment = alignof(T)) {
        static_assert(std::is_trivially_copyable_v<T>);
        if (!count || !std::has_single_bit(alignment) || alignment < alignof(T) || alignment > 256)
            throw std::invalid_argument("invalid scratch reservation");
        const auto offset = checked_add(used_, alignment - 1) & ~(alignment - 1);
        const auto end = checked_add(offset, checked_mul(count, sizeof(T)));
        if (end > storage_.size()) throw std::out_of_range("scratch capacity exceeded");
        used_ = end;
        peak_ = std::max(peak_, end);
        return {reinterpret_cast<T*>(storage_.data() + offset), count};
    }

    void rewind() noexcept { used_ = 0; }
    std::size_t used_bytes() const noexcept { return used_; }
    std::size_t peak_bytes() const noexcept { return peak_; }
    std::size_t capacity_bytes() const noexcept { return storage_.size(); }

private:
    DeviceBuffer<std::byte> storage_;
    std::size_t used_{}, peak_{};
};
} // namespace orpheus
