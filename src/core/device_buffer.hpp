#pragma once

#include "core/size.hpp"
#include "runtime/stream.hpp"
#include <span>
#include <type_traits>
#include <utility>

namespace orpheus {
template<class T>
class DeviceBuffer {
    static_assert(std::is_trivially_copyable_v<T> && alignof(T) <= 256);
public:
    explicit DeviceBuffer(std::size_t count) : count_(count) {
        if (!count) throw std::invalid_argument("empty device allocation");
        void* ptr{};
        check(cudaMalloc(&ptr, checked_mul(count, sizeof(T))));
        data_ = static_cast<T*>(ptr);
    }
    ~DeviceBuffer() { if (data_) cudaFree(data_); }

    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
    DeviceBuffer(DeviceBuffer&& other) noexcept
        : data_(std::exchange(other.data_, nullptr)), count_(std::exchange(other.count_, 0)) {}
    DeviceBuffer& operator=(DeviceBuffer&& other) noexcept {
        if (this != &other) {
            DeviceBuffer previous(std::move(*this));
            data_ = std::exchange(other.data_, nullptr);
            count_ = std::exchange(other.count_, 0);
        }
        return *this;
    }

    std::size_t size() const noexcept { return count_; }
    T* data() noexcept { return data_; }
    const T* data() const noexcept { return data_; }
    // Device spans describe ranges only. Never dereference on the host.
    std::span<T> span() noexcept { return {data_, count_}; }
    std::span<const T> span() const noexcept { return {data_, count_}; }

    // Caller keeps both ends alive until stream completion.
    void upload(std::span<const T> source, const Stream& stream, std::size_t offset = 0) {
        validate(offset, source.size());
        if (!source.empty())
            check(cudaMemcpyAsync(data_ + offset, source.data(), source.size_bytes(),
                                  cudaMemcpyHostToDevice, stream.get()));
    }
    void download(std::span<T> dest, const Stream& stream, std::size_t offset = 0) const {
        validate(offset, dest.size());
        if (!dest.empty())
            check(cudaMemcpyAsync(dest.data(), data_ + offset, dest.size_bytes(),
                                  cudaMemcpyDeviceToHost, stream.get()));
    }

private:
    void validate(std::size_t offset, std::size_t length) const {
        if (offset > count_ || length > count_ - offset)
            throw std::out_of_range("device copy exceeds buffer");
    }
    T* data_{};
    std::size_t count_{};
};
} // namespace orpheus
