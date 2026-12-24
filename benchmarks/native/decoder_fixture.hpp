#pragma once

#include "inference/decoder.hpp"
#include <cmath>

namespace orpheus::inference::fixture {
inline void require(bool pass, const char* message) {
    if (!pass) throw std::runtime_error(message);
}

template<class T>
std::vector<T> read(SafeFile& file, const char* key, std::vector<std::size_t> shape) {
    const auto& entry = file.index().tensors.at(key);
    const auto type = std::is_same_v<T, float> ? DType::f32 : DType::bf16;
    require(entry.spec == TensorSpec{type, shape}, "invalid reference tensor");
    std::vector<T> data(entry.spec.bytes() / sizeof(T));
    file.read(entry.offset, std::as_writable_bytes(std::span(data)));
    return data;
}

inline std::vector<int> ids(SafeFile& file, const char* key) {
    const auto n = file.index().tensors.at(key).spec.shape.at(0);
    require(n <= capacity, "reference sequence too long");
    const auto data = read<float>(file, key, {n});
    std::vector<int> result;
    for (float x : data) {
        require(x >= 0 && x < vocabulary && std::trunc(x) == x, "invalid reference ID");
        result.push_back(int(x));
    }
    return result;
}

inline void matching(const Result& a, const Result& b) {
    require(a.tokens == b.tokens && a.steps == b.steps && a.last == b.last &&
            a.complete == b.complete && a.stop == b.stop, "unstable free generation");
}
} // namespace orpheus::inference::fixture
