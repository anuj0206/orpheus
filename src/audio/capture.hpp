#pragma once

#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace orpheus::audio {
// Single-producer, single-consumer. Only the capture callback writes. Report
// overflow rather than joining non-contiguous audio under one sample clock.
class SampleQueue {
    std::vector<float> ring;
    std::atomic<std::uint64_t> read{}, written{};
    std::atomic<bool> overflow{};
public:
    explicit SampleQueue(std::size_t capacity);
    void push(std::span<const float> samples) noexcept;
    bool drain(std::vector<float>& samples);
};

struct Device {
    std::string name;
    bool is_default;
};
std::vector<Device> microphones();

class Capture {
    struct Impl;
    std::unique_ptr<Impl> impl;
public:
    enum class Backend { system, test_silence };
    explicit Capture(std::optional<unsigned> index, Backend backend = Backend::system);
    ~Capture();
    std::string name() const;
    unsigned rate() const;
    // Sink receives contiguous 16 kHz mono PCM on the caller thread.
    void run(const std::function<bool()>& stop, const std::function<void(std::span<const float>)>& sink);
};
} // namespace orpheus::audio
