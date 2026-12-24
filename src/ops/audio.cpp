#include "ops/audio.hpp"
#include "ops/validate.hpp"
#include <cufft.h>
#include <bit>

namespace orpheus::ops {
namespace {
struct Coefficient { std::size_t index; std::uint32_t bits; };
#include "audio_tables.inc"

void fft_check(cufftResult result) {
    if (result != CUFFT_SUCCESS)
        throw std::runtime_error("cuFFT error " + std::to_string(int(result)));
}

struct Transform {
    int length, bins, channels;
    DeviceBuffer<float> window;
    DeviceBuffer<BF> filters;
    cufftHandle handle{};
    std::size_t work{};

    Transform(const Stream& stream, std::span<const std::uint32_t> hann,
              std::span<const Coefficient> coefficients, int count)
        : length(int(hann.size())), bins(length / 2 + 1), channels(count),
          window(length), filters(bins * channels) {
        std::vector<BF> dense(filters.size(), __float2bfloat16_rn(0.f));
        for (auto [index, bits] : coefficients)
            dense.at(index) = __float2bfloat16_rn(std::bit_cast<float>(bits));
        check(cudaMemcpyAsync(window.data(), hann.data(), hann.size_bytes(), cudaMemcpyHostToDevice, stream.get()));
        filters.upload(dense, stream);
        stream.synchronize();
        fft_check(cufftCreate(&handle));
        try {
            fft_check(cufftSetAutoAllocation(handle, 0));
            fft_check(cufftMakePlan1d(handle, length, CUFFT_R2C, frames, &work));
            fft_check(cufftSetStream(handle, stream.get()));
        } catch (...) {
            cufftDestroy(handle);
            throw;
        }
    }
    ~Transform() { cufftDestroy(handle); }
    Transform(const Transform&) = delete;
    Transform& operator=(const Transform&) = delete;
};

template<class T>
void readback(const AudioTrace& trace, const Stream& stream, std::string_view key, Matrix<const T> value) {
    if (!trace) return;
    std::vector<T> host(value.size());
    check(cudaMemcpyAsync(host.data(), value.data(), value.size() * sizeof(T), cudaMemcpyDeviceToHost, stream.get()));
    stream.synchronize();
    if constexpr (std::is_same_v<T, float>) trace(key, host);
    else trace(key, std::vector<float>(host.begin(), host.end()));
}
} // namespace

void audio_detail::snapshot(const AudioTrace& trace, const Stream& stream, std::string_view key, Matrix<const float> x) {
    readback(trace, stream, key, x);
}
void audio_detail::snapshot(const AudioTrace& trace, const Stream& stream, std::string_view key, Matrix<const BF> x) {
    readback(trace, stream, key, x);
}

struct Frontend::Impl {
    const Stream& stream;
    Transform large{stream, large_window, large_filters, 384};
    Transform small{stream, small_window, small_filters, 128};
    std::size_t work = std::max(large.work, small.work);
    explicit Impl(const Stream& s) : stream(s) {}
};

Frontend::Frontend(const Stream& stream) : impl_(std::make_unique<Impl>(stream)) {}
Frontend::~Frontend() = default;

std::size_t Frontend::scratch_bytes() const {
    return checked_add(impl_->work, 6 * 256 + (window_samples + frames * 2048) * sizeof(float) +
        frames * 1025 * (sizeof(cufftComplex) + sizeof(BF)) + feature_count * sizeof(BF));
}

std::size_t Frontend::table_bytes() const {
    return (2048 + 800) * sizeof(float) + (384 * 1025 + 128 * 401) * sizeof(BF);
}

void Frontend::run(std::span<const float> pcm, Matrix<float> features, const Linear& linear,
                   ScratchArena& scratch, const AudioTrace& trace) const {
    detail::dense(features);
    detail::require(pcm.size() == window_samples && features.extent(0) == frames &&
                    features.extent(1) == bands, "wrong audio window or feature shape");
    const auto& stream = impl_->stream;
    auto samples = scratch.reserve<float>(window_samples, 256);
    auto time = scratch.reserve<float>(frames * 2048, 256);
    auto freq = scratch.reserve<cufftComplex>(frames * 1025, 256);
    auto power_bf = scratch.reserve<BF>(frames * 1025, 256);
    auto mel = scratch.reserve<BF>(feature_count, 256);
    auto* work = impl_->work ? scratch.reserve<std::byte>(impl_->work, 256).data() : nullptr;
    check(cudaMemcpyAsync(samples.data(), pcm.data(), pcm.size_bytes(), cudaMemcpyHostToDevice, stream.get()));
    auto branch = [&](const Transform& plan, std::size_t start, const char* spectrum, const char* projected) {
        const std::size_t bins = plan.bins, channels = plan.channels;
        audio_detail::frame(samples.data(), plan.window.data(), plan.length, time.data(), stream);
        if (plan.work) fft_check(cufftSetWorkArea(plan.handle, work));
        fft_check(cufftExecR2C(plan.handle, time.data(), freq.data()));
        // The FFT has finished reading time. Reuse it for power, then normalization.
        audio_detail::power(reinterpret_cast<float*>(freq.data()), frames * plan.bins, time.data(), stream);
        Matrix<float> power(time, {frames, bins});
        audio_detail::snapshot(trace, stream, spectrum, power);
        Matrix<BF> values(power_bf, {frames, bins}), result(mel.subspan(start), {frames, channels});
        to_bf16(power, values, stream);
        linear.project(Matrix<const BF>(plan.filters.span(), {channels, bins}), values, result);
        audio_detail::snapshot(trace, stream, projected, result);
    };
    branch(impl_->large, 0, "spec_large", "mel_large");
    branch(impl_->small, frames * 384, "spec_small", "mel_small");
    audio_detail::normalize(mel.data(), features.data(), time.data(), stream);
    audio_detail::snapshot(trace, stream, "mel", features);
}
} // namespace orpheus::ops
