#pragma once

#include "inference/policy.hpp"
#include <array>
#include <functional>
#include <memory>
#include <optional>
#include <stdexcept>
#include <stop_token>
#include <utility>

namespace orpheus::ops { struct EncoderGemm; }

namespace orpheus::inference {
// C1 uses just the largest C2 capacity. The KV allocation is always full-size.
inline constexpr std::array graph_capacities{128, 256, 512, 1024, 2048, capacity};
enum class GraphLayout { bucketed, single };
enum class GraphPreparation { automatic, full, lazy, disabled };
// Opt-in four-step trials use the single-step graphs for tails and boundaries.
enum class GraphReplay { single, unrolled, bounded };
struct AttentionPlan {
    ops::AttentionConfig cross{};
    std::array<ops::AttentionConfig, graph_capacities.size()> self{};
    std::size_t scratch_floats() const;
};
struct DecoderOptions {
    GraphLayout layout = GraphLayout::bucketed;
    GraphPreparation preparation = GraphPreparation::full;
    GraphReplay replay = GraphReplay::single;
    // Omitted selects the measured device default. AttentionPlan{} pins the reference.
    std::optional<AttentionPlan> attention{};
    SelectionMath selection = default_selection;
    // Independent numerical diagnostics, disabled in normal inference.
    bool welford = false;
    bool tile_prefill = false;
    ops::Rounding step_rounding = ops::Rounding::standard;
    bool audio_input = false;
    ops::MultiRow encoder_attention = ops::MultiRow::reference;
    ops::MultiRow prompt_cross = ops::MultiRow::reference;
    ops::MultiRow prompt_self = ops::MultiRow::reference;
    bool tuned_encoder = false;
    ops::EncoderGemm* encoder_gemm{}; // Benchmark override, must outlive the decoder.
    // Production policies. Default-constructed options keep the diagnostic reference.
    static DecoderOptions offline_window(const DeviceProfile& device);
    static DecoderOptions live_preview(const DeviceProfile& device);
    AttentionPlan resolve_attention(const DeviceProfile& device) const;
};

// Host status checks only. GPU selection still checks for a stop on every choice.
enum class Workload { diagnostic, interactive, delayed, offline };
inline constexpr std::array poll_intervals{1, 2, 4, 8, 16, 32};

constexpr int poll_interval(Workload workload) {
    switch (workload) {
    case Workload::diagnostic: return 1;
    case Workload::interactive: return 4;
    case Workload::delayed: return 8;
    case Workload::offline: return 16;
    }
    throw std::invalid_argument("unknown decoder workload");
}

struct WindowEvent {
    using Kind = TimedEvent::Kind;
    Kind kind;
    int time_ms;       // relative to the current window
    int pitch = -1;    // pedal events have no pitch
    int velocity = 0;  // only used for note_on
    bool operator==(const WindowEvent&) const = default;
};

std::vector<WindowEvent> parse_events(std::span<const int> complete);

// Replace the previous provisional window, including on shrink or clear.
// The view is valid only during this synchronous callback.
using PreviewCallback = std::function<void(std::span<const WindowEvent>)>;

// Optional, caller-owned events. Resolve only after the normal final transfer.
struct AudioProfile {
    CudaEvent features, convolved, encoded, cross_kv;
    float frontend_ms{}, convolution_ms{}, encoder_blocks_ms{}, cross_kv_ms{}, prompt_ms{};
};

// End a provisional decode at the first poll after a complete event reaches
// end_ms, optionally allowing extra choices for out-of-order corrections.
struct PreviewLimit {
    int end_ms;
    int extra_choices = 0;
};

// One synchronous window. Spans refer to host memory.
struct Request {
    std::span<const float> encoder; // [1500,768]
    std::span<const int> prompt;    // held notes/pedal, BOS, musical history
    int budget = capacity;
    int poll = poll_interval(Workload::diagnostic);
    std::stop_token cancel{};
    bool guard_repetition = false; // preserve unmodified reference traces by default
    PreviewCallback on_preview{}; // empty for final-only output
    AudioProfile* profile{}; // diagnostic PCM requests only
    std::optional<PreviewLimit> preview_limit{};

    static Request bulk(std::span<const float> encoder, std::span<const int> prompt,
                        Workload workload = Workload::interactive) {
        return {.encoder = encoder, .prompt = prompt, .poll = poll_interval(workload),
                .guard_repetition = true};
    }

    static Request live(std::span<const float> encoder, std::span<const int> prompt,
                        PreviewCallback publish) {
        if (!publish) throw std::invalid_argument("live request needs a preview callback");
        auto request = bulk(encoder, prompt);
        request.on_preview = std::move(publish);
        return request;
    }
};

struct Result {
    std::vector<int> tokens; // continuation only, EOS retained, boundary event excluded
    int complete{};          // leading complete events in tokens, excluding EOS and suspect repetitions
    Stop stop{};
    int steps{}, last{}, polls{}, scheduled{};
    float prefill_ms{}, decode_ms{};
    // Counts scheduled graph launches, including any already queued at stop.
    std::array<int, graph_capacities.size()> replays{};
    int grouped_launches{}; // subset of replays, each covering four scheduled choices
    bool preview_limited{}; // a live time boundary exhausted the budget, not a finalized window
};

// Diagnostic copies perturb timing. One row of raw logits per attempted choice.
struct Trace {
    std::vector<float> blocks;
    std::vector<ops::BF> logits;
    // Optional caller-owned [layers, prompt, 3*hidden] diagnostic destination.
    std::span<ops::BF> prompt_qkv{};
};

// Reusable, single-caller workspace. Keep the model's device current.
class Decoder {
public:
    explicit Decoder(std::shared_ptr<const Model> model, DecoderOptions options = {});
    ~Decoder();
    void warmup(); // Prepare any remaining graphs between requests.
    std::size_t prepared_graphs() const;
    bool uses_tuned_encoder() const;
    // Diagnostic replay forces the first forced.size() choices, then resumes normal selection.
    Result generate(const Request& request, Trace* trace = nullptr,
                    std::span<const int> forced = {});
    // Audio mode uses the same workspace. Leave request.encoder empty.
    // Optional host readback is for numerical tests only.
    Result generate_audio(const Request& request, std::span<const float> pcm,
                          std::span<float> readback = {});
    std::size_t workspace_bytes() const;
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
} // namespace orpheus::inference
