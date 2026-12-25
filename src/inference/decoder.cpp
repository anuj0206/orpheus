#include "inference/decoder.hpp"
#include "core/scratch_arena.hpp"
#include "runtime/graph.hpp"
#include "ops/encoder.hpp"
#include <cmath>
#include <algorithm>
#include <optional>
#include <string_view>
#include <variant>

namespace orpheus::inference {
namespace {
using namespace ops;
constexpr std::size_t hidden = 768, audio = 1500, layers = 6;
bool tested_4050_laptop(const DeviceProfile& device) {
    return device.compute_capability() == 89 &&
           std::string_view(device.properties.name) == "NVIDIA GeForce RTX 4050 Laptop GPU";
}

constexpr std::size_t plane = capacity * hidden;
using Weight = Matrix<const BF>;
using Projection = std::variant<Weight, Int8Projection>;

struct Norm {
    Vector weight, bias;
};

struct Block {
    Norm self, cross, mlp;
    Projection qkv, up, down;
    Weight out, query, key, value, cross_out;
    Cache<BF> self_k, self_v, cross_k, cross_v;
};

Norm norm(const Model& model, const std::string& stem) {
    return {model.tensor<float, hidden>(stem + ".weight"), model.tensor<float, hidden>(stem + ".bias")};
}

Block bind_block(const Model& model, int layer, std::span<BF> cache) {
    const std::string base = "decoder.blocks." + std::to_string(layer) + ".";
    auto weight = [&](const char* part) {
        return model.tensor<BF, std::dynamic_extent, std::dynamic_extent>(base + part + ".weight");
    };
    auto projection = [&](const char* part) -> Projection {
        if (model.precision() == Precision::int8) return model.projection(base + part + ".weight");
        return weight(part);
    };
    auto kv = [&](std::size_t count) {
        Cache<BF> view(cache, {12, count, 64});
        cache = cache.subspan(view.size());
        return view;
    };
    return {norm(model, base + "attn_ln"), norm(model, base + "cross_attn_ln"),
            norm(model, base + "mlp_ln"), projection("attn.combined_qkv"), projection("mlp.0"),
            projection("mlp.2"), weight("attn.out"), weight("cross_attn.query"),
            weight("cross_attn.key"), weight("cross_attn.value"), weight("cross_attn.out"),
            kv(capacity), kv(capacity), kv(audio), kv(audio)};
}

// Return the usable token count, optionally decoding newly completed events.
int complete_events(std::span<const int> tokens, std::vector<WindowEvent>* events = nullptr) {
    using Kind = WindowEvent::Kind;
    std::size_t i = 0;
    while (i + 1 < tokens.size()) {
        const int opener = tokens[i], time = tokens[i + 1];
        if (opener < 133 || opener > 390 || time < 418 || time >= vocabulary) break;
        const int ms = (time - 418) * 10;
        if (opener <= 260) {
            if (i + 2 == tokens.size() || tokens[i + 2] < 392 || tokens[i + 2] >= 418) break;
            if (events) events->push_back({Kind::note_on, ms, opener - 133, (tokens[i + 2] - 392) * 5});
            ++i;
        } else if (events) {
            if (opener <= 388) events->push_back({Kind::note_end, ms, opener - 261});
            else events->push_back({opener == 389 ? Kind::pedal_up : Kind::pedal_down, ms});
        }
        i += 2;
    }
    return int(i);
}

bool update_preview(Result& result, int usable, std::vector<WindowEvent>& events) {
    const int previous = result.complete;
    // Usually only the unfinished tail and the new tokens need parsing.
    // A repetition stop can withdraw even previously complete pedal pairs.
    if (usable < previous) {
        events.clear();
        result.complete = 0;
    }
    const auto prefix = std::span(result.tokens).first(usable);
    result.complete += complete_events(prefix.subspan(result.complete), &events);
    return result.complete != previous;
}

void validate(const Request& r, std::span<const int> forced, bool from_pcm) {
    if (r.encoder.size() != (from_pcm ? 0 : audio * hidden) || r.prompt.empty() || r.prompt.size() >= sequence_limit)
        throw std::invalid_argument("invalid encoder or prompt length");
    if (std::ranges::find(poll_intervals, r.poll) == poll_intervals.end())
        throw std::invalid_argument("invalid polling interval");
    if (const auto& p = r.preview_limit; p && (!r.on_preview || p->end_ms <= 0 ||
        p->end_ms > output_limit / (sample_rate / 1000) || p->extra_choices < 0 || p->extra_choices > capacity))
        throw std::invalid_argument("invalid live preview limit");
    auto p = r.prompt;
    while (!p.empty() && ((p.front() >= 5 && p.front() <= 132) || p.front() == 391))
        p = p.subspan(1);
    if (p.empty() || p.front() != 0 || complete_events(p.subspan(1)) != int(p.size() - 1))
        throw std::invalid_argument("expected held tokens, BOS and complete history");
    if (!forced.empty() && (r.budget < 1 || forced.size() > std::size_t(r.budget) ||
        std::any_of(forced.begin(), forced.end(), [](int id) { return id < 0 || id >= vocabulary; })))
        throw std::invalid_argument("invalid forced prefix or prefix exceeds budget");
}
} // namespace

std::vector<WindowEvent> parse_events(std::span<const int> complete) {
    std::vector<WindowEvent> events;
    if (complete_events(complete, &events) != complete.size())
        throw std::invalid_argument("incomplete event sequence");
    return events;
}

std::size_t AttentionPlan::scratch_floats() const {
    if (!cross.valid()) throw std::invalid_argument("invalid cross-attention plan");
    auto size = cross.scratch_floats(audio);
    for (std::size_t i = 0; i < self.size(); ++i) {
        if (!self[i].valid()) throw std::invalid_argument("invalid self-attention plan");
        size = std::max(size, self[i].scratch_floats(graph_capacities[i]));
    }
    return size;
}

DecoderOptions DecoderOptions::offline_window(const DeviceProfile& device) {
    DecoderOptions config{.audio_input = true};
    if (tested_4050_laptop(device)) {
        config.encoder_attention = MultiRow::ordered;
        config.prompt_cross = MultiRow::ordered;
        config.prompt_self = MultiRow::ordered;
    }
    return config;
}

DecoderOptions DecoderOptions::live_preview(const DeviceProfile& device) {
    DecoderOptions config{.audio_input = true};
    if (device.native_bf16()) {
        config.encoder_attention = MultiRow::compensated;
        config.prompt_cross = MultiRow::compensated;
    }
    if (tested_4050_laptop(device)) {
        config.prompt_self = MultiRow::compensated;
        config.tuned_encoder = true;
    }
    return config;
}

AttentionPlan DecoderOptions::resolve_attention(const DeviceProfile& device) const {
    if (step_rounding != Rounding::standard) {
        if (attention || step_rounding == Rounding::tiled_prefill || step_rounding == Rounding::encoder_128)
            throw std::invalid_argument("step rounding requires reference attention");
        return {};
    }
    if (attention) return *attention;
    AttentionPlan plan;
    // M5.4 validated this GPU and execution mode. Keep the other layouts
    // and eager profiler controls on the original arithmetic and launches.
    if (layout == GraphLayout::bucketed && preparation == GraphPreparation::full &&
        replay == GraphReplay::single && tested_4050_laptop(device)) {
        plan.cross = AttentionConfig::ordered();
        for (std::size_t i = 0; i < graph_capacities.size(); ++i)
            if (graph_capacities[i] >= 256) plan.self[i] = AttentionConfig::ordered();
    }
    return plan;
}

struct Decoder::Impl {
    static constexpr std::size_t cache_elements = 2 * (capacity + audio) * hidden;
    static constexpr std::size_t scratch_bytes = Linear::workspace_bytes +
        2 * plane * sizeof(float) + (6 * plane + 4 * hidden * hidden + vocabulary) * sizeof(BF);
    static std::size_t arena_bytes(const AttentionPlan& plan) {
        const auto count = plan.scratch_floats();
        if (!count) return scratch_bytes;
        // The final BF16 logits have an odd width. Align the following FP32 plane.
        constexpr auto aligned = (scratch_bytes + alignof(float) - 1) & ~(alignof(float) - 1);
        return aligned + count * sizeof(float);
    }

    std::shared_ptr<const Model> model;
    Stream stream;
    CudaEvent begin, prefilled, end;
    DeviceBuffer<State> state{1};
    DeviceBuffer<int> ids{capacity}, forced_ids{capacity};
    DeviceBuffer<BF> cache{layers * cache_elements};
    const AttentionPlan attention_plan;
    struct Audio {
        Frontend frontend;
        Encoder encoder;
        std::unique_ptr<EncoderGemm> tuned;
        Audio(const Stream& stream, const Model& model, const DecoderOptions& config)
            : frontend(stream), encoder(model),
              tuned(config.tuned_encoder && !config.encoder_gemm ? make_tuned_encoder_gemm(model) : nullptr) {}
        std::size_t bytes() const {
            constexpr auto prefix = Linear::workspace_bytes + (audio * hidden + feature_count) * sizeof(float);
            static_assert(prefix % 256 == 0 && audio <= capacity);
            return checked_add(prefix, std::max(frontend.scratch_bytes(), Encoder::scratch_bytes));
        }
    };
    std::unique_ptr<Audio> input_stage;
    ScratchArena arena;
    Linear linear{stream, arena.reserve<std::byte>(Linear::workspace_bytes, 256)};
    std::span<float> residuals = arena.reserve<float>(plane, 256);
    std::span<float> normalized = arena.reserve<float>(plane, 256);
    std::span<BF> wide = arena.reserve<BF>(4 * plane, 256);
    std::span<BF> a = arena.reserve<BF>(plane, 256);
    std::span<BF> b = arena.reserve<BF>(plane, 256);
    std::span<BF> unpacked = arena.reserve<BF>(4 * hidden * hidden, 256);
    std::span<float> attention_scratch;
    Matrix<BF> logits{arena.reserve<BF>(vocabulary, 256), {1, vocabulary}};
    TensorView<const float, vocabulary, hidden> table =
        model->tensor<float, vocabulary, hidden>("decoder.token_embedding.weight");
    TensorView<const float, capacity, hidden> positions =
        model->tensor<float, capacity, hidden>("decoder.positional_embedding");
    Norm final_norm = norm(*model, "decoder.ln");
    Weight head = model->tensor<BF, vocabulary, hidden>("decoder.output.weight");
    std::vector<Block> blocks;
    bool publishing = false;

    // Declare last so the graphs release their references before the workspace.
    const DecoderOptions options;
    std::optional<DeviceBuffer<int>> iterations;
    std::array<Graph, graph_capacities.size()> graphs, groups;

    Impl(std::shared_ptr<const Model> owner, DecoderOptions config, const DeviceProfile& device)
        : model(std::move(owner)), attention_plan(config.resolve_attention(device)),
          input_stage(config.audio_input ? std::make_unique<Audio>(stream, *model, config) : nullptr),
          arena(std::max(arena_bytes(attention_plan), input_stage ? input_stage->bytes() : std::size_t(0))),
          options(config) {
        if (const auto count = attention_plan.scratch_floats())
            attention_scratch = arena.reserve<float>(count);
        if (options.replay != GraphReplay::single && options.preparation != GraphPreparation::full)
            throw std::invalid_argument("grouped replay trials require full preparation");
        if (options.replay == GraphReplay::bounded) iterations.emplace(1);
        for (int i = 0; i < layers; ++i)
            blocks.push_back(bind_block(*model, i, cache.span().subspan(i * cache_elements, cache_elements)));
        if (options.preparation == GraphPreparation::full) prepare(capacity);
        if (options.preparation == GraphPreparation::automatic)
            prepare(options.layout == GraphLayout::single ? capacity : 1024);
    }

    // Stream order makes the same unpack buffer reusable across all 18 projections.
    template<class T>
    void project(const Projection& projection, Matrix<T> input, Matrix<BF> out) {
        const auto* packed = std::get_if<Int8Projection>(&projection);
        if (packed && input.extent(0) == 1) {
            gemv(*packed, input, out, stream);
            return;
        }
        auto dense = [&]() -> Weight {
            if (!packed) return std::get<Weight>(projection);
            Matrix<BF> w(unpacked, {out.extent(1), input.extent(1)});
            unpack(*packed, w, stream);
            return w;
        };
        if constexpr (std::is_same_v<T, float>) {
            Matrix<BF> cast(a, {input.extent(0), hidden});
            to_bf16(input, cast, stream);
            linear.project(dense(), cast, out);
        } else {
            linear.project(dense(), input, out);
        }
    }

    // The first decoder residual plane stays live through cross-KV preparation.
    // Other captured addresses may be overwritten, never moved. The single
    // stream orders each phase before the next one reuses its temporary bytes.
    void encode(std::span<const float> pcm, std::span<float> readback, AudioProfile* profile) {
        auto phase = [&] {
            arena.rewind();
            arena.reserve<std::byte>(Linear::workspace_bytes, 256);
            auto dst = arena.reserve<float>(audio * hidden, 256);
            if (dst.data() != residuals.data()) throw std::logic_error("embedding handoff layout");
            return Matrix<float>(arena.reserve<float>(feature_count, 256), {frames, bands});
        };
        input_stage->frontend.run(pcm, phase(), linear, arena);
        if (profile) profile->features.record(stream);
        input_stage->encoder.run(phase(), Matrix<float>(residuals, {audio, hidden}), linear, arena, stream,
                                 {}, {.convolved = profile ? &profile->convolved : nullptr,
                                      .attention = options.encoder_attention,
                                      .gemm = options.encoder_gemm ? options.encoder_gemm : input_stage->tuned.get()});
        if (profile) profile->encoded.record(stream);
        if (!readback.empty())
            check(cudaMemcpyAsync(readback.data(), residuals.data(), readback.size_bytes(),
                                  cudaMemcpyDeviceToHost, stream.get()));
    }

    void prepare_audio(std::span<const float> encoder, std::span<const float> pcm, std::span<float> readback,
                       AudioProfile* profile) {
        if (!pcm.empty()) encode(pcm, readback, profile);
        else check(cudaMemcpyAsync(residuals.data(), encoder.data(), encoder.size_bytes(),
                                   cudaMemcpyHostToDevice, stream.get()));
        Matrix<BF> input(wide, {audio, hidden}), k(a, {audio, hidden}), v(b, {audio, hidden});
        to_bf16(Matrix<const float>(residuals, {audio, hidden}), input, stream);
        for (const auto& layer : blocks) {
            linear.project(layer.key, input, k);
            linear.project(layer.value, input, v);
            write_kv(k, v, layer.cross_k, layer.cross_v, stream);
        }
    }

    void block(const Block& layer, Matrix<float> x, const int* position, std::size_t attention_capacity,
               AttentionConfig self, BF* snapshot) {
        const auto n = x.extent(0);
        Matrix<float> z(normalized, {n, hidden});
        Matrix<BF> temp(a, {n, hidden}), attended(b, {n, hidden});
        Matrix<BF> qkv(wide, {n, 3 * hidden});
        layer_norm(x, layer.self.weight, layer.self.bias, z, stream, options.welford);
        project(layer.qkv, z, qkv);
        if (snapshot)
            check(cudaMemcpyAsync(snapshot, qkv.data(), qkv.size() * sizeof(BF),
                                  cudaMemcpyDeviceToHost, stream.get()));
        const auto length = position ? attention_capacity : n;
        auto k = layer.self_k.slice<1>(0, length), v = layer.self_v.slice<1>(0, length);
        write_kv(qkv.slice<1>(hidden, hidden), qkv.slice<1>(2 * hidden, hidden),
                 k, v, stream, position);
        attention(Attention::causal, qkv.slice<1>(0, hidden), k, v, attended, stream, position,
                  self, attention_scratch, position ? options.step_rounding : Rounding::standard,
                  options.prompt_self);
        linear.project(layer.out, attended, temp);
        residual(x, temp, x, stream);

        layer_norm(x, layer.cross.weight, layer.cross.bias, z, stream, options.welford);
        Matrix<BF> query(wide, {n, hidden});
        to_bf16(z, temp, stream);
        linear.project(layer.query, temp, query);
        attention(Attention::cross, query, layer.cross_k, layer.cross_v, attended, stream, nullptr,
                  position ? attention_plan.cross : AttentionConfig{}, attention_scratch,
                  !position && n == 1 && options.tile_prefill ? Rounding::tiled_prefill :
                  n == 1 ? options.step_rounding : Rounding::standard, options.prompt_cross);
        linear.project(layer.cross_out, attended, temp);
        residual(x, temp, x, stream);

        layer_norm(x, layer.mlp.weight, layer.mlp.bias, z, stream, options.welford);
        Matrix<BF> mlp(wide, {n, 4 * hidden});
        project(layer.up, z, mlp);
        gelu(mlp, mlp, stream);
        project(layer.down, mlp, temp);
        residual(x, temp, x, stream);
    }

    void step(std::size_t prompt, int scheduled, Trace* trace, const int* forced,
              std::size_t attention_capacity = 0) {
        const int* position = scheduled ? &state.data()->position : nullptr;
        // Eager and forced steps select the same plan using the scheduled length.
        // Keep the historical full cache view for the eager reference.
        AttentionConfig self{};
        if (position) {
            const auto index = bucket(int(attention_capacity ? attention_capacity : prompt + scheduled));
            self = attention_plan.self[index];
            if (!attention_capacity) attention_capacity = self.threads ? graph_capacities[index] : capacity;
        }
        const auto n = scheduled ? 1 : prompt;
        Matrix<float> x(residuals, {n, hidden});
        TensorView<const int, std::dynamic_extent> tokens(ids.span(), {scheduled ? capacity : prompt});
        embed(tokens, 0, table, positions, x, stream, position);
        for (std::size_t i = 0; i < layers; ++i) {
            auto* snapshot = trace && !scheduled && !trace->prompt_qkv.empty()
                ? trace->prompt_qkv.data() + i * 3 * x.size() : nullptr;
            block(blocks[i], x, position, attention_capacity, self, snapshot);
            if (trace && !scheduled)
                check(cudaMemcpyAsync(trace->blocks.data() + i * x.size(), x.data(),
                                      x.size() * sizeof(float), cudaMemcpyDeviceToHost, stream.get()));
        }
        Matrix<float> last(normalized, {1, hidden});
        Matrix<BF> cast(a, {1, hidden});
        layer_norm(x.slice<0>(n - 1, 1), final_norm.weight, final_norm.bias, last, stream, options.welford);
        to_bf16(last, cast, stream);
        linear.project(head, cast, logits);
        select(logits, state.data(), ids.data(), stream, forced, options.selection);
    }

    std::size_t bucket(int valid) const {
        if (options.layout == GraphLayout::single) return graphs.size() - 1;
        const auto it = std::lower_bound(graph_capacities.begin(), graph_capacities.end(), valid);
        if (it == graph_capacities.end()) throw std::logic_error("decode exceeds graph capacity");
        return std::size_t(it - graph_capacities.begin());
    }

    void replay(std::size_t index) {
        auto& graph = graphs[index];
        if (!graph.ready()) {
            // For a single-token step the current position and ID always come
            // from the device. No host prompt or trace addresses are captured.
            graph.capture(stream, [&] { step(1, 1, nullptr, nullptr, graph_capacities[index]); });
        }
        graph.launch(stream);
    }

    void prepare_group(std::size_t index) {
        auto& graph = groups[index];
        const int limit = graph_capacities[index];
        auto body = [&] { step(1, 1, nullptr, nullptr, limit); };
        if (options.replay == GraphReplay::unrolled) {
            graph.capture(stream, [&] {
                for (int i = 0; i < replay_group; ++i) body();
            });
        } else {
            graph.capture_while(stream, [&](cudaGraphConditionalHandle handle, bool reset) {
                loop_condition(handle, reset, iterations->data(), state.data(), limit, stream);
            }, body);
        }
        graph.launch(stream);
    }

    void prepare(int through) {
        if (publishing) throw std::logic_error("cannot warm up during a preview callback");
        if (options.preparation == GraphPreparation::disabled) return;
        const auto last = bucket(through);
        const auto first = bucket(1);
        const auto pending = std::find_if(graphs.begin() + first, graphs.begin() + last + 1,
                                          [](const Graph& g) { return !g.ready(); });
        if (pending == graphs.begin() + last + 1) return;

        // Warm the same projections and attention on a private one-token
        // request. Each replay writes position 0 before reading self KV.
        const State initial = start(1, 1);
        const State grouped = start(1, replay_group);
        const int bos = 0;
        try {
            check(cudaMemsetAsync(cache.data(), 0, cache.span().size_bytes(), stream.get()));
            ids.upload({&bos, 1}, stream);
            state.upload({&initial, 1}, stream);
            step(1, 1, nullptr, nullptr);
            stream.synchronize();
            for (auto i = first; i <= last; ++i) {
                if (graphs[i].ready()) continue;
                state.upload({&initial, 1}, stream);
                replay(i);
                if (options.replay != GraphReplay::single) {
                    state.upload({&grouped, 1}, stream);
                    prepare_group(i);
                }
            }
            state.upload({&initial, 1}, stream);
            stream.synchronize();
        } catch (...) {
            cudaStreamSynchronize(stream.get());
            throw;
        }
    }

    Result run(const Request& r, Trace* trace, std::span<const int> forced,
               std::span<const float> pcm = {}, std::span<float> readback = {}) {
        if (publishing) throw std::logic_error("cannot reenter decoder during a preview callback");
        validate(r, forced, !pcm.empty());
        if (r.profile && (pcm.empty() || !readback.empty()))
            throw std::invalid_argument("audio profiling needs PCM without diagnostic readback");
        const int prompt = int(r.prompt.size());
        State host = start(prompt, r.budget, r.guard_repetition);
        const int limit = std::min(r.budget, sequence_limit - prompt);
        Result result{};
        if (trace) {
            if (!trace->prompt_qkv.empty() && trace->prompt_qkv.size() != layers * prompt * 3 * hidden)
                throw std::invalid_argument("invalid prompt QKV trace size");
            trace->blocks.clear();
            trace->logits.clear();
        }
        if (r.cancel.stop_requested()) {
            result.stop = Stop::cancelled;
            return result;
        }
        if (trace) {
            trace->blocks.resize(layers * prompt * hidden);
            trace->logits.resize(limit * vocabulary);
        }
        std::vector<WindowEvent> events;
        int preview_budget = 0;
        if (r.on_preview) {
            result.tokens.resize(limit);
            events.reserve(limit / 2);
        }
        try {
            // Early stops can leave unused slots in the last live transfer.
            if (r.on_preview)
                check(cudaMemsetAsync(ids.data() + prompt, 0, limit * sizeof(int), stream.get()));
            state.upload({&host, 1}, stream);
            ids.upload(r.prompt, stream);
            if (!forced.empty()) forced_ids.upload(forced, stream);
            begin.record(stream);
            prepare_audio(r.encoder, pcm, readback, r.profile);
            if (r.profile) r.profile->cross_kv.record(stream);
            while (host.stop == Stop::running) {
                const int first = result.scheduled;
                const int until = std::min(limit, first + r.poll);
                for (; result.scheduled < until; ++result.scheduled) {
                    const auto* prefix = std::size_t(result.scheduled) < forced.size() ? forced_ids.data() : nullptr;
                    if (!result.scheduled || prefix || options.preparation == GraphPreparation::disabled) {
                        step(prompt, result.scheduled, trace, prefix);
                    } else {
                        // Prefill produced choice 0. Each scheduled decode adds
                        // one key. A stopped GPU suppresses later queued writes.
                        const int valid = prompt + result.scheduled;
                        const auto index = bucket(valid);
                        // Keep poll boundaries, trace copies and capacity changes
                        // identical across strategies. A partial group uses A.
                        if (options.replay != GraphReplay::single && !trace &&
                            until - result.scheduled >= replay_group &&
                            valid + replay_group - 1 <= graph_capacities[index]) {
                            groups[index].launch(stream);
                            ++result.grouped_launches;
                            result.scheduled += replay_group - 1;
                        } else {
                            replay(index);
                        }
                        ++result.replays[index];
                    }
                    // Selection only reads logits. Keep host copies out of capture.
                    if (trace)
                        check(cudaMemcpyAsync(trace->logits.data() + result.scheduled * vocabulary,
                                              logits.data(), vocabulary * sizeof(BF),
                                              cudaMemcpyDeviceToHost, stream.get()));
                    if (!result.scheduled) prefilled.record(stream);
                }
                end.record(stream);
                // Copy just this poll's slots before the existing status wait.
                if (r.on_preview)
                    ids.download(std::span(result.tokens).subspan(first, until - first), stream, prompt + first);
                state.download({&host, 1}, stream);
                stream.synchronize();
                ++result.polls;
                if (host.stop == Stop::running && host.steps != result.scheduled)
                    throw std::logic_error("decoder failed to advance through scheduled choices");
                const auto previous_events = events.size();
                const int previous_complete = result.complete;
                if (r.on_preview && update_preview(result, host.length - prompt - host.suspect, events)) {
                    if (r.preview_limit && host.stop == Stop::running && !preview_budget) {
                        int choices = previous_complete;
                        for (auto i = previous_events; i < events.size(); ++i) {
                            choices += events[i].kind == WindowEvent::Kind::note_on ? 3 : 2;
                            if (events[i].time_ms >= r.preview_limit->end_ms) {
                                preview_budget = choices + r.preview_limit->extra_choices;
                                break;
                            }
                        }
                    }
                    publishing = true;
                    r.on_preview(events);
                    publishing = false;
                }
                if (host.stop == Stop::running && r.cancel.stop_requested()) host.stop = Stop::cancelled;
                if (host.stop == Stop::running && preview_budget && host.steps >= preview_budget) {
                    result.preview_limited = true;
                    host.stop = Stop::budget;
                }
                if (host.stop == Stop::running && result.scheduled == limit)
                    throw std::logic_error("decoder overran step budget");
            }
            result.tokens.resize(host.length - prompt);
            if (!r.on_preview) {
                ids.download(result.tokens, stream, prompt);
                stream.synchronize();
                result.complete = complete_events(std::span(result.tokens).first(result.tokens.size() - host.suspect));
            }
        } catch (...) {
            publishing = false;
            cudaStreamSynchronize(stream.get()); // drain borrowed inputs and trace destinations
            throw;
        }
        result.stop = host.stop;
        result.steps = host.steps;
        result.last = host.last;
        result.prefill_ms = prefilled.milliseconds_since(begin);
        result.decode_ms = end.milliseconds_since(prefilled);
        if (auto* p = r.profile) {
            p->frontend_ms = p->features.milliseconds_since(begin);
            p->convolution_ms = p->convolved.milliseconds_since(p->features);
            p->encoder_blocks_ms = p->encoded.milliseconds_since(p->convolved);
            p->cross_kv_ms = p->cross_kv.milliseconds_since(p->encoded);
            p->prompt_ms = prefilled.milliseconds_since(p->cross_kv);
        }
        if (trace) trace->logits.resize(host.steps * vocabulary);
        return result;
    }
};

Decoder::Decoder(std::shared_ptr<const Model> model, DecoderOptions options) {
    const auto device = device_profile();
    if (!model || model->device() != device.ordinal)
        throw std::invalid_argument("expected a model on the current GPU");
    impl_ = std::make_unique<Impl>(std::move(model), options, device);
}

Decoder::~Decoder() = default;

void Decoder::warmup() { impl_->prepare(capacity); }

std::size_t Decoder::prepared_graphs() const {
    auto ready = [](const Graph& graph) { return graph.ready(); };
    return std::count_if(impl_->graphs.begin(), impl_->graphs.end(), ready) +
           std::count_if(impl_->groups.begin(), impl_->groups.end(), ready);
}

Result Decoder::generate(const Request& r, Trace* trace, std::span<const int> forced) {
    return impl_->run(r, trace, forced);
}

Result Decoder::generate_audio(const Request& r, std::span<const float> pcm, std::span<float> readback) {
    if (!impl_->input_stage) throw std::logic_error("audio input is disabled");
    if (pcm.size() != window_samples || (!readback.empty() && readback.size() != audio * hidden) ||
        !std::ranges::all_of(pcm, [](float x) { return std::isfinite(x); }))
        throw std::invalid_argument("invalid PCM or embedding buffer");
    return impl_->run(r, nullptr, {}, pcm, readback);
}

bool Decoder::uses_tuned_encoder() const {
    return impl_->input_stage && impl_->input_stage->tuned;
}

std::size_t Decoder::workspace_bytes() const {
    return (impl_->input_stage ? impl_->input_stage->frontend.table_bytes() : 0) +
           impl_->arena.capacity_bytes() + impl_->cache.size() * sizeof(BF) +
           2 * capacity * sizeof(int) + sizeof(State) + (impl_->iterations ? sizeof(int) : 0);
}
} // namespace orpheus::inference
