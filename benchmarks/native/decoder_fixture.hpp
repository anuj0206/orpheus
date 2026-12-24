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

// Apply the production selection reduction to isolated rows, including
// decisions after a hypothetical early stop on the forced reference path.
inline std::vector<int> choices(const Trace& trace, SelectionMath math = SelectionMath::fused) {
    const auto count = trace.logits.size() / vocabulary;
    std::vector<State> host(count, start(1, 1));
    Stream stream;
    DeviceBuffer<State> states(count);
    DeviceBuffer<ops::BF> scores(trace.logits.size());
    DeviceBuffer<int> ids(2);
    states.upload(host, stream);
    scores.upload(trace.logits, stream);
    for (std::size_t i = 0; i < count; ++i)
        select(ops::Matrix<const ops::BF>(scores.span().subspan(i * vocabulary), {1, vocabulary}),
               states.data() + i, ids.data(), stream, nullptr, math);
    states.download(host, stream);
    stream.synchronize();
    std::vector<int> result;
    for (const auto& s : host) {
        require(s.steps == 1 && s.last >= 0, "invalid GPU selection");
        result.push_back(s.last);
    }
    return result;
}
} // namespace orpheus::inference::fixture
