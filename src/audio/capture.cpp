#include "audio/capture.hpp"
#include "audio/miniaudio.hpp"
#include "audio/sinc.hpp"
#include <chrono>
#include <stdexcept>
#include <thread>

namespace orpheus::audio {
static_assert(std::atomic<std::uint64_t>::is_always_lock_free);

SampleQueue::SampleQueue(std::size_t capacity) : ring(capacity) {
    if (!capacity) throw std::invalid_argument("empty microphone queue");
}

void SampleQueue::push(std::span<const float> input) noexcept {
    const auto head = written.load(std::memory_order_relaxed);
    const auto used = head - read.load(std::memory_order_acquire);
    if (input.size() > ring.size() - used) {
        overflow.store(true, std::memory_order_release);
        return;
    }
    const auto pos = head % ring.size();
    const auto first = std::min(input.size(), ring.size() - pos);
    std::copy_n(input.begin(), first, ring.begin()+pos);
    std::copy(input.begin()+first, input.end(), ring.begin());
    written.store(head + input.size(), std::memory_order_release);
}

bool SampleQueue::drain(std::vector<float>& samples) {
    if (overflow.load(std::memory_order_acquire))
        throw std::runtime_error("microphone buffer overrun, interrupted to avoid losing time alignment");
    const auto tail = read.load(std::memory_order_relaxed);
    const auto n = written.load(std::memory_order_acquire) - tail;
    samples.resize(n);
    if (!n) return false;
    const auto pos = tail % ring.size();
    const auto first = std::min(samples.size(), ring.size() - pos);
    std::copy_n(ring.begin()+pos, first, samples.begin());
    std::copy_n(ring.begin(), n-first, samples.begin()+first);
    read.store(tail+n, std::memory_order_release);
    return true;
}

namespace {
void checked(ma_result status, const char* action) {
    if (status != MA_SUCCESS)
        throw std::runtime_error(std::string(action) + " (" + ma_result_description(status) + ")");
}

struct Context {
    ma_context value{};
    explicit Context(bool test = false) {
        const ma_backend silent = ma_backend_null;
        checked(ma_context_init(test ? &silent : nullptr, test ? 1 : 0, nullptr, &value),
                "cannot initialize audio devices");
        if (!test && value.backend == ma_backend_null) {
            ma_context_uninit(&value);
            throw std::runtime_error("no system audio backend available");
        }
    }
    Context(const Context&) = delete;
    ~Context() { ma_context_uninit(&value); }
    std::span<ma_device_info> inputs() {
        ma_device_info* list{};
        ma_uint32 count{};
        checked(ma_context_get_devices(&value, nullptr, nullptr, &list, &count),
                "cannot enumerate microphones");
        return {list, count};
    }
};
} // namespace

std::vector<Device> microphones() {
    Context context;
    std::vector<Device> devices;
    for (const auto& info : context.inputs()) devices.push_back({info.name, info.isDefault != 0});
    return devices;
}

struct Capture::Impl {
    Context context;
    ma_device device{};
    SampleQueue queue{2 * 96000};
    bool used{};
    explicit Impl(std::optional<unsigned> index, bool test) : context(test) {
        auto config = ma_device_config_init(ma_device_type_capture);
        config.capture.format = ma_format_f32;
        config.capture.channels = 1;
        config.sampleRate = test ? 48000 : 0; // physical device rate, resample on the consumer
        config.periodSizeInMilliseconds = 10;
        if (index) {
            const auto list = context.inputs();
            if (*index >= list.size()) throw std::invalid_argument("unknown microphone, try live --list-devices");
            config.capture.pDeviceID = &list[*index].id;
        }
        config.pUserData = this;
        config.dataCallback = [](ma_device* d, void*, const void* data, ma_uint32 n) {
            if (data && n) static_cast<Impl*>(d->pUserData)->queue.push({static_cast<const float*>(data), n});
        };
        checked(ma_device_init(&context.value, &config, &device),
                "cannot open microphone, check input selection and microphone permissions");
    }
    ~Impl() { ma_device_uninit(&device); }
};

Capture::Capture(std::optional<unsigned> index, Backend backend) :
    impl(std::make_unique<Impl>(index, backend == Backend::test_silence)) {
    if (rate() < sample_rate || rate() > 96000)
        throw std::invalid_argument("expected microphone sample rate between 16 and 96 kHz");
}
Capture::~Capture() = default;
std::string Capture::name() const { return impl->device.capture.name; }
unsigned Capture::rate() const { return impl->device.sampleRate; }

void Capture::run(const std::function<bool()>& stop, const std::function<void(std::span<const float>)>& sink) {
    if (impl->used) throw std::logic_error("capture already started");
    impl->used = true;
    Sinc filter(rate());
    std::vector<float> input, output;
    auto drain = [&](bool eof) {
        if (!impl->queue.drain(input) && !eof) return false;
        filter.convert(input, eof, output);
        if (!output.empty()) sink(output);
        return true;
    };
    auto* device = &impl->device;
    checked(ma_device_start(device), "cannot start microphone");
    try {
        while (!stop()) {
            if (!ma_device_is_started(device)) throw std::runtime_error("microphone disconnected");
            if (!drain(false)) std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
    } catch (...) {
        ma_device_stop(device);
        throw;
    }
    checked(ma_device_stop(device), "cannot stop microphone");
    drain(true);
}
} // namespace orpheus::audio
