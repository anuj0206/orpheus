#pragma once

#include <cstddef>
#include <limits>
#include <stdexcept>

namespace orpheus {
inline std::size_t checked_mul(std::size_t a, std::size_t b) {
    if (a && b > std::numeric_limits<std::size_t>::max() / a)
        throw std::overflow_error("size product overflow");
    return a * b;
}

inline std::size_t checked_add(std::size_t a, std::size_t b) {
    if (b > std::numeric_limits<std::size_t>::max() - a)
        throw std::overflow_error("size sum overflow");
    return a + b;
}
} // namespace orpheus
