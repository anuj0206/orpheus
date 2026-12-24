#include "inference/window.hpp"
#include "session/live.hpp"
#include <algorithm>

namespace orpheus::live {
using namespace inference;

WindowRunner preview_decoder(const std::filesystem::path& path) {
    const auto device = device_profile();
    const auto kernel = device.native_bf16() ? ops::MultiRow::compensated : ops::MultiRow::reference;
    auto decoder = std::make_shared<Decoder>(std::make_shared<Model>(Model::load(path)),
        DecoderOptions{.audio_input = true, .encoder_attention = kernel, .prompt_cross = kernel});
    // Prime the audio frontend and both single- and multi-token prompt paths.
    std::vector<float> padded(window_size);
    auto discard = [](std::span<const WindowEvent>) {};
    const int bos[]{0};
    const int held[]{391, 0};
    for (auto prompt : {std::span<const int>(bos), std::span<const int>(held)}) {
        auto warmup = Request::live({}, prompt, discard);
        warmup.budget = 1;
        if (decoder->generate_audio(warmup, padded).stop == Stop::nonfinite)
            throw std::runtime_error("nonfinite live warmup");
    }

    return [decoder, discard, padded=std::move(padded)](const WindowRequest& w) mutable {
        const auto range = output_range(w);
        auto request = Request::live({}, w.prompt, discard);
        request.preview_limit = PreviewLimit{int((range.end+15)/16)};
        request.cancel = w.cancel;
        request.budget = w.budget;
        auto pcm = w.pcm;
        if (pcm.size() < window_size) {
            std::copy(pcm.begin(), pcm.end(), padded.begin());
            std::fill(padded.begin()+pcm.size(), padded.end(), 0.f);
            pcm = padded;
        }
        // Consume only the complete events remaining after the repetition
        // guard. A time-limited preview never becomes a finalized MIDI window.
        return window_result(decoder->generate_audio(request, pcm), range, w.origin);
    };
}
} // namespace orpheus::live
