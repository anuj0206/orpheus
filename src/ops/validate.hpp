#pragma once

#include "ops/decoder.hpp"

namespace orpheus::ops::detail {
inline void require(bool ok, const char* message) {
    if (!ok) throw std::invalid_argument(message);
}

// Aria's largest matrix axis is the 4096-token context. Bound launch sizes
// and device indexing before narrowing dimensions to int.
template<class T>
void dense(Matrix<T> x) {
    require(x.size() && x.extent(0) <= 4096 && x.extent(1) <= 4096 && x.contiguous(),
            "expected a nonempty contiguous Aria matrix");
}

template<class T, class U>
void matching(Matrix<T> x, Matrix<U> y) {
    dense(x);
    dense(y);
    require(x.extent(0) == y.extent(0) && x.extent(1) == y.extent(1), "matrix shapes differ");
}
} // namespace orpheus::ops::detail
