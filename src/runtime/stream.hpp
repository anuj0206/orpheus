#pragma once

#include "runtime/device.hpp"
#include <stdexcept>

namespace orpheus {
// Keep the owning CUDA device current for the entire resource lifetime.
class Stream {
public:
    Stream() { check(cudaStreamCreateWithFlags(&handle_, cudaStreamNonBlocking)); }
    ~Stream() { cudaStreamDestroy(handle_); }
    Stream(const Stream&) = delete;
    Stream& operator=(const Stream&) = delete;
    cudaStream_t get() const noexcept { return handle_; }
    void synchronize() const { check(cudaStreamSynchronize(handle_)); }

private:
    cudaStream_t handle_{};
};

class CudaEvent {
public:
    CudaEvent() { check(cudaEventCreate(&handle_)); }
    ~CudaEvent() { cudaEventDestroy(handle_); }
    CudaEvent(const CudaEvent&) = delete;
    CudaEvent& operator=(const CudaEvent&) = delete;

    void record(const Stream& stream) {
        check(cudaEventRecord(handle_, stream.get()));
        recorded_ = true;
    }
    void wait_on(const Stream& stream) const {
        require_recorded();
        check(cudaStreamWaitEvent(stream.get(), handle_, 0));
    }
    float milliseconds_since(const CudaEvent& start) const {
        require_recorded();
        start.require_recorded();
        check(cudaEventSynchronize(handle_));
        float elapsed{};
        check(cudaEventElapsedTime(&elapsed, start.handle_, handle_));
        return elapsed;
    }

private:
    void require_recorded() const {
        if (!recorded_) throw std::logic_error("event has not been recorded");
    }
    cudaEvent_t handle_{};
    bool recorded_{};
};
} // namespace orpheus
