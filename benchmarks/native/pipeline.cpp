// M8.0. Use the native PCM path, including the production graph and polling policies.
#include "decoder_fixture.hpp"
#include "inference/window.hpp"
#include "orpheus/transcription.hpp"
#include <nlohmann/json.hpp>
#include <cublasLt.h>
#include <cufft.h>
#ifdef ORPHEUS_PROFILE_DECODER
#include <cuda_profiler_api.h>
#include <nvtx3/nvToolsExt.h>
#endif
#include <algorithm>
#include <chrono>
#include <fstream>
#include <iostream>
#include <thread>

using namespace orpheus;
using namespace orpheus::inference;
using namespace orpheus::inference::fixture;
using nlohmann::json;

namespace {
using Clock = std::chrono::steady_clock;
using Path = std::filesystem::path;

double elapsed(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

struct Input {
    std::string key;
    std::vector<float> pcm;
    std::vector<int> prompt;
    int budget = capacity;
    bool live = false;
    std::optional<PreviewLimit> limit{};
};

Input fixture_input(const std::string& key, const std::string& precision) {
    SafeFile sound(Path("build/m6") / (key + ".safetensors"));
    SafeFile trace(Path("build/m4") / (precision + "-" + key + ".safetensors"));
    return {key, read<float>(sound, "pcm", {window_size}), ids(trace, "prompt")};
}

Input prefix(const std::string& key, int budget) {
    // Prefixes have been cut before resampling. The fixed prompt uses only the first 10 seconds.
    SafeFile data(Path("build/m8") / (key + ".safetensors"));
    return {key, read<float>(data, "pcm", {window_size}), ids(data, "prompt"), budget, true};
}

struct Pass {
    Result answer;
    double wall_ms{}, preview_ms = -1;
    int previews{};
    json describe() const {
        return {{"wall", wall_ms}, {"prefill_total", answer.prefill_ms}, {"decode", answer.decode_ms},
                {"polls", answer.polls}, {"steps", answer.steps}, {"scheduled", answer.scheduled},
                {"stop", name(answer.stop)}, {"preview", preview_ms}, {"previews", previews}};
    }
};

Pass run(Decoder& decoder, const Input& in, AudioProfile* profile = nullptr, bool trace = false) {
    Pass pass;
    std::vector<WindowEvent> snapshot;
    auto request = Request::bulk({}, in.prompt, Workload::offline);
    Clock::time_point start;
    if (in.live) request = Request::live({}, in.prompt, [&](std::span<const WindowEvent> updates) {
        snapshot.assign(updates.begin(), updates.end());
        if (!pass.previews++ && !snapshot.empty()) pass.preview_ms = elapsed(start);
    });
    request.budget = in.budget;
    request.preview_limit = in.limit;
    request.profile = profile;
#ifdef ORPHEUS_PROFILE_DECODER
    if (trace) {
        check(cudaProfilerStart());
        nvtxRangePushA("orpheus.window");
    }
#else
    require(!trace, "configure ORPHEUS_PROFILE_DECODER for tracing");
#endif
    start = Clock::now();
    pass.answer = decoder.generate_audio(request, in.pcm);
    pass.wall_ms = elapsed(start);
#ifdef ORPHEUS_PROFILE_DECODER
    if (trace) {
        nvtxRangePop();
        check(cudaProfilerStop());
    }
#endif
    if (in.live) require(snapshot == parse_events(std::span(pass.answer.tokens).first(pass.answer.complete)),
                         "last preview disagrees with usable output");
    return pass;
}

json split(const AudioProfile& p) {
    return {{"frontend", p.frontend_ms}, {"conv", p.convolution_ms}, {"blocks", p.encoder_blocks_ms},
            {"cross_kv", p.cross_kv_ms}, {"prompt", p.prompt_ms}};
}

// M8.2 uses a fixed 30 s origin. Feed back only interval events from the
// preceding update. Never use the full-context transcript to build a prompt.
std::vector<int> interval(const Result& r, int begin, int end) {
    const auto events = parse_events(std::span(r.tokens).first(r.complete));
    std::vector<int> ids;
    auto pos = r.tokens.begin();
    for (const auto& e : events) {
        auto next = pos + (e.kind == WindowEvent::Kind::note_on ? 3 : 2);
        if (begin <= e.time_ms && e.time_ms < end) ids.insert(ids.end(), pos, next);
        pos = next;
    }
    return ids;
}

void set_limit(Input& in, char mode, int end, int lookahead) {
    in.budget = capacity;
    in.limit.reset();
    switch (mode) {
    case 'R': break;
    case 'A': in.limit = PreviewLimit{end}; break;
    case 'B': in.limit = PreviewLimit{end + lookahead}; break;
    case 'C': in.limit = PreviewLimit{end, 4}; break;
    case 'D': in.budget = 16; break;
    default: throw std::invalid_argument("unknown preview rule");
    }
}

void rolling(Decoder& decoder, const std::string& id, int lookahead, int count,
             const std::string& rules, const std::string& action, int offset,
             std::span<Decoder*> variants = {}) {
    // M8.3 rotates the four prefill kernels on identical PCM and reference
    // histories. Keep A's requested-end stop and all other kernels fixed.
    const bool causal = !variants.empty();
    const bool trace = action == "capture", profile = action == "profile", paced = action == "paced";
    require(count >= 1 && count <= 200 && (lookahead == 100 || lookahead == 150), "invalid update grid");
    const bool frozen = action == "frozen";
    require(!rules.empty() && (frozen || rules.size() == 1 || rules[0] == 'R'), "expected reference first");
    require(action == "screen" || frozen || causal || rules.size() == 1, "profile one rule at a time");
    // Reuse the exact same unrestricted histories for additional candidates.
    // Avoid regenerating long runs of tokens in zero padding on every pass.
    std::vector<std::vector<int>> history;
    if (frozen) {
        std::ifstream source("build/m82/check-" + std::to_string(lookahead) + ".jsonl");
        std::string line;
        while (std::getline(source, line)) {
            const auto row = json::parse(line);
            if (row.value("id","") != id || row.at("rule") != "R") continue;
            const int end = row.at("end");
            require(end == 10050+50*history.size() && row.at("lookahead") == lookahead,
                    "inconsistent audio history");
            Result ref;
            ref.tokens = row.at("tokens").get<std::vector<int>>();
            ref.complete = row.at("complete");
            require(ref.complete >= 0 && std::size_t(ref.complete) <= ref.tokens.size(), "bad reference");
            history.push_back(interval(ref, end-50, end));
        }
        require(history.size() == count, "missing reference histories");
    }
    SafeFile data(Path("build/m82") / (id + ".safetensors"));
    Input in{id, read<float>(data,"initial",{10100*16}), ids(data,"prompt"), capacity, true};
    in.pcm.resize(window_size);
    const auto chunks = read<float>(data,"chunks",{201,808});
    auto append = [&](int j) {
        std::copy_n(chunks.begin()+j*808, 808, in.pcm.begin()+(10150+j*50)*16-808);
    };
    if (lookahead == 150) append(0);
    if (!offset) {
        append(int(lookahead == 150));
        set_limit(in, causal ? 'A' : rules[0], 10050, lookahead);
        for (int j = 0; j < 3; ++j) {
            if (causal) for (auto* d : variants) run(*d, in);
            else run(decoder, in);
        }
    }
    AudioProfile markers;
    const auto origin = Clock::now();
    for (int i = 0; i < count; ++i) {
        const int end = 10050+i*50;
        const auto release = origin + std::chrono::milliseconds(50*i);
        if (paced) std::this_thread::sleep_until(release);
        const auto begin = Clock::now();
        const auto wait_ms = std::chrono::duration<double, std::milli>(begin-release).count();
        append(i+int(lookahead == 150));
        const auto input_ms = elapsed(begin);
        std::vector<Pass> passes(rules.size());
        for (std::size_t j = 0; j < rules.size(); ++j) {
            const auto k = (i+offset+j)%rules.size();
            set_limit(in, causal ? 'A' : rules[k], end, lookahead);
            passes[k] = run(causal ? *variants[k] : decoder, in, nullptr, trace);
        }
        const auto prompt_size = in.prompt.size();
        const auto merge = Clock::now();
        auto update = frozen ? history[i] : interval(passes.front().answer, end-50, end);
        const auto merge_ms = elapsed(merge);
        // Keep timing passes free of extra markers. Profile the selected policy
        // on a second pass with exactly the same audio and history.
        json stages;
        if (profile) {
            const auto measured = run(decoder, in, &markers);
            matching(passes.front().answer, measured.answer);
            stages = split(markers);
            stages["decode"] = measured.answer.decode_ms;
            stages["wall"] = measured.wall_ms;
        }
        const auto feed = Clock::now();
        in.prompt.insert(in.prompt.end(), update.begin(), update.end());
        const auto history_ms = merge_ms + elapsed(feed);
        const auto ready_ms = elapsed(release);
        for (std::size_t j = 0; j < rules.size(); ++j) {
            const auto& p = passes[j];
            const auto& r = p.answer;
            require(r.stop != Stop::nonfinite && r.stop != Stop::context, "unexpected decoder failure");
            if (action == "gemm" && j) {
                const auto& ref = passes.front().answer;
                matching(ref, r);
                require(ref.scheduled == r.scheduled && ref.complete == r.complete &&
                        ref.steps == r.steps && ref.polls == r.polls, "GEMM replay diverged");
            }
            auto row = p.describe();
            row.update({{"id",id},{"end",end},{"lookahead",lookahead},{"rule",rules.substr(j,1)},
                        {"prompt_tokens",prompt_size},{"limited",r.preview_limited},
                        {"complete",r.complete},{"tokens",r.tokens}});
            if (causal) {
                row["rule"] = "A";
                row["kernel"] = rules.substr(j,1);
            }
            if (profile) row.update({{"stages",stages},{"input",input_ms},{"history",history_ms}});
            if (paced) row.update({{"wait",wait_ms},{"ready",ready_ms}});
            std::cout << row.dump() << std::endl;
        }
    }
}

void window(Decoder& decoder, const Input& in, int repeats, bool trace) {
    const auto baseline = run(decoder, in);
    const auto check_run = [&](const Pass& p) {
        matching(baseline.answer, p.answer);
        require(p.previews == baseline.previews && p.answer.polls == baseline.answer.polls &&
                p.answer.scheduled == baseline.answer.scheduled, "unstable scheduling");
    };
    check_run(run(decoder, in));
    AudioProfile markers;
    for (int i = 0; i < repeats; ++i) {
        Pass plain, measured;
        if (!trace && i%2) measured = run(decoder, in, &markers);
        plain = run(decoder, in, nullptr, trace);
        if (!trace && !(i%2)) measured = run(decoder, in, &markers);
        check_run(plain);
        auto row = plain.describe();
        if (!trace) {
            check_run(measured);
            const double sum = markers.frontend_ms + markers.convolution_ms + markers.encoder_blocks_ms +
                               markers.cross_kv_ms + markers.prompt_ms;
            require(std::abs(sum - measured.answer.prefill_ms) < 0.1, "stage timer mismatch");
            row["instrumented"] = measured.describe();
            row["stages"] = split(markers);
        }
        row.update({{"case", in.key}, {"iteration", i}, {"budget", in.budget}, {"live", in.live},
                    {"prompt_tokens", in.prompt.size()}, {"trace", trace}});
        std::cout << row.dump() << std::endl;
    }
}

// Count how much work went past each relevant boundary. Replay separately
// to keep even the analysis of the timestamps out of the benchmark.
void audit(Decoder& decoder, const Input& in) {
    const auto first = run(decoder, in);
    const auto repeat = run(decoder, in);
    matching(first.answer, repeat.answer);
    const auto& result = first.answer;
    const auto events = parse_events(std::span(result.tokens).first(result.complete));
    auto counts = [&](int cutoff_ms) {
        int choices = 0, after = 0, returned = 0, crossed = 0;
        for (const auto& event : events) {
            if (event.time_ms >= cutoff_ms) {
                if (!crossed) crossed = choices + 2; // opener and timestamp
                ++after;
            } else if (crossed) ++returned;
            choices += event.kind == WindowEvent::Kind::note_on ? 3 : 2;
        }
        require(choices == result.complete, "inconsistent event lengths");
        return json{{"events_after", after}, {"returned_before", returned},
                    {"steps_after_first_crossing", crossed ? result.steps - crossed : 0}};
    };
    const int lookahead = std::stoi(in.key.substr(in.key.rfind('-')+1));
    require(lookahead == 100 || lookahead == 150, "unknown prefix lookahead");
    std::cout << json{{"case", in.key}, {"steps", result.steps}, {"stop", name(result.stop)},
                      {"events", events.size()}, {"update_end", counts(10050)},
                      {"audio_end", counts(10050+lookahead)}}.dump() << std::endl;
}

// Compare dispatch choices on one physical device. The candidate rows are
// measurements only. They do not change how another GPU is dispatched.
void hardware(const std::shared_ptr<const Model>& model, bool live, int repeats,
              std::span<char*> fixtures, const LoadTimings& load, double context) {
    using namespace ops;
    const auto device = device_profile();
    const auto& gpu = device.properties;
    int driver{}, runtime{}, fft{};
    check(cudaDriverGetVersion(&driver));
    check(cudaRuntimeGetVersion(&runtime));
    require(cufftGetVersion(&fft) == CUFFT_SUCCESS, "failed to query cuFFT");
    auto policy = live ? DecoderOptions::live_preview : DecoderOptions::offline_window;
    auto generic = device;
    generic.properties.name[0] = 0;
    auto base = policy(generic);
    base.attention = base.resolve_attention(generic);
    auto steps = base;
    steps.attention->cross = AttentionConfig::ordered();
    for (std::size_t i = 0; i < graph_capacities.size(); ++i)
        if (graph_capacities[i] >= 256) steps.attention->self[i] = AttentionConfig::ordered();
    auto multi = steps;
    multi.encoder_attention = multi.prompt_cross = multi.prompt_self =
        live ? MultiRow::compensated : MultiRow::ordered;
    const auto production = policy(device);
    const auto precision = precision_name(model->precision());
    const auto step = production.resolve_attention(device);
    std::cout << json{{"device",gpu.name},{"cc",device.compute_capability()},{"sms",gpu.multiProcessorCount},
        {"warp",gpu.warpSize},{"threads_sm",gpu.maxThreadsPerMultiProcessor},
        {"blocks_sm",gpu.maxBlocksPerMultiProcessor},{"regs_sm",gpu.regsPerMultiprocessor},
        {"shared_sm",gpu.sharedMemPerMultiprocessor},{"shared_optin",gpu.sharedMemPerBlockOptin},
        {"l2",gpu.l2CacheSize},{"bus_bits",gpu.memoryBusWidth},{"vram",device.total_bytes},
        {"driver_api",driver},{"runtime",runtime},{"cublaslt",cublasLtGetVersion()},{"cufft",fft},
        {"precision",precision},{"live",live},{"model",model->payload().size()},{"repeats",repeats},
        {"context_ms",context},{"read_ms",load.read_ms},{"validate_ms",load.validate_ms},
        {"upload_ms",load.upload_ms},{"ordered_step",step.cross.math==AttentionMath::ordered},
        {"optimized_prompt",production.prompt_self!=MultiRow::reference}}.dump() << std::endl;
    constexpr std::array names{"generic","steps","multi","production"};
    std::vector<std::unique_ptr<Decoder>> decoders;
    for (const auto& config : {base,steps,multi,production}) {
        const auto start = Clock::now();
        const auto& d = decoders.emplace_back(std::make_unique<Decoder>(model, config));
        const auto setup = elapsed(start);
        std::cout << json{{"plan",names[decoders.size()-1]},{"setup_ms",setup},
            {"workspace",d->workspace_bytes()},{"graphs",d->prepared_graphs()},
            {"tuned_gemm",d->uses_tuned_encoder()}}.dump() << std::endl;
    }
    AudioProfile markers;
    int offset = 0;
    for (const auto key : fixtures) {
        auto in = live ? prefix("prefix-" + std::string(key) + "-100", capacity) : fixture_input(key, precision);
        if (live) set_limit(in, 'A', 10050, 100);
        std::vector<Result> reference;
        for (auto& d : decoders) reference.push_back(run(*d, in).answer);
        for (int i = 0; i < repeats; ++i) {
            for (std::size_t j = 0; j < decoders.size(); ++j) {
                auto k = (i+offset+j)%decoders.size();
                auto& decoder = *decoders[k];
                const auto plain = run(decoder, in);
                const auto marked = run(decoder, in, &markers);
                const auto& r = plain.answer;
                require(r.stop != Stop::nonfinite && r.stop != Stop::context, "incomplete profile");
                matching(reference[k], r);
                matching(r, marked.answer);
                const auto& ref = reference.front();
                auto stages = split(markers);
                stages["decode"] = marked.answer.decode_ms;
                std::cout << json{{"plan",names[k]},{"case",key},{"iteration",i},{"stages",stages},
                    {"wall",plain.wall_ms},{"steps",r.steps},{"scheduled",r.scheduled},
                    {"prompt_tokens",in.prompt.size()},{"same_as_generic",r.tokens==ref.tokens &&
                      r.complete==ref.complete && r.stop==ref.stop && r.scheduled==ref.scheduled},
                    {"same_as_multi",r.tokens==reference[2].tokens && r.complete==reference[2].complete &&
                      r.stop==reference[2].stop && r.scheduled==reference[2].scheduled}}.dump() << '\n';
            }
        }
        ++offset;
        std::cout << std::flush;
    }
}

// Time the actual session, including host input work. Separate the push callbacks
// from file read/conversion so the same wall time isn't charged to two stages.
void file(Decoder& decoder, const Path& input, AudioProfile* markers, const Path& midi) {
    std::vector<json> windows;
    Session session([&](const WindowRequest& w) {
        const auto range = output_range(w);
        auto request = Request::bulk({}, w.prompt, Workload::offline);
        request.budget = w.budget;
        request.profile = markers;
        auto pcm = w.pcm;
        std::vector<float> pad;
        if (pcm.size() < window_size) {
            pad.assign(pcm.begin(), pcm.end());
            pad.resize(window_size);
            pcm = pad;
        }
        Pass p;
        const auto start = Clock::now();
        p.answer = decoder.generate_audio(request, pcm);
        p.wall_ms = elapsed(start);
        auto row = p.describe();
        row["prompt_tokens"] = w.prompt.size();
        if (markers) row["stages"] = split(*markers);
        windows.push_back(std::move(row));
        return window_result(std::move(p.answer), range, w.origin);
    });
    const auto begin = Clock::now();
    double pushed = 0;
    read_audio(input, {}, [&](auto part) {
        const auto start = Clock::now();
        const bool ok = session.push(part);
        pushed += elapsed(start);
        return ok;
    });
    const double read = elapsed(begin) - pushed;
    const auto& out = session.finish();
    require(out.complete() && !out.stats.retries, "incomplete file or unexpected retry");
    const auto export_begin = Clock::now();
    write_midi(midi, out);
    const auto export_ms = elapsed(export_begin);
    const auto wall = elapsed(begin);
    const auto key = input.stem().string();
    // Independent M7 output including note identities and repair reasons.
    const Path path = Path("build/m7/files") / (key + "-timeline.json");
    std::ifstream ref(path);
    const auto original = json::parse(ref);
    json events = json::array();
    for (const auto& e : out.events)
        events.push_back({int(e.value.kind), e.value.sample, e.value.pitch, e.value.velocity,
                          e.note_id, reason_name(e.reason)});
    require(original.at("events") == events && original.at("samples") == out.samples, "M7 event mismatch");
    std::cout << json{{"file",key}, {"wall",wall}, {"input",read}, {"midi",export_ms},
                      {"prompt_build",out.stats.prompt_ms}, {"windows",windows},
                      {"instrumented",markers != nullptr}}.dump() << std::endl;
}
} // namespace

int main(int argc, char** argv) try {
    require(argc >= 4, "usage: orpheus-pipeline MODEL full|lazy|eager startup|bench|trace|files|ordered-files|ordered-self-files|audit|screen|profile|paced|capture|causal|feedback|gemm|hardware|production-trace [args]");
    const std::string policy(argv[2]), action(argv[3]);
    const bool causal = action == "causal";
    const bool feedback = action == "feedback";
    require(policy == "full" || policy == "lazy" || policy == "eager", "bad graph policy");
    const auto start = Clock::now();
    check(cudaFree(nullptr));
    const double context = elapsed(start);
    LoadTimings timing;
    auto model = std::make_shared<Model>(Model::load(argv[1], &timing));
    const double loaded = elapsed(start);
    if (action == "hardware") {
        require(policy == "full" && argc >= 7, "expected full hardware live|offline repeats fixtures...");
        const std::string_view kind(argv[4]);
        const int repeats = std::stoi(argv[5]);
        require((kind == "live" || kind == "offline") && repeats > 0, "invalid hardware profile");
        hardware(model, kind == "live", repeats, {argv+6, std::size_t(argc-6)}, timing, context);
        return 0;
    }
    if (action == "production-trace") {
        require(policy == "full" && argc == 5, "expected full production-trace fixture");
        const std::string key(argv[4]);
        auto in = key.starts_with("prefix-") ? prefix(key, capacity) : fixture_input(key, precision_name(model->precision()));
        if (in.live) {
            require(key.ends_with("-100"), "expected a 100 ms prefix");
            set_limit(in, 'A', 10050, 100);
        }
        const auto profile = device_profile();
        Decoder active(model, in.live ? DecoderOptions::live_preview(profile) : DecoderOptions::offline_window(profile));
        window(active, in, 1, true);
        return 0;
    }
    DecoderOptions options;
    options.audio_input = true;
    const bool gemm = action == "gemm";
    const bool updates = causal || feedback || gemm || action == "screen" || action == "frozen" || action == "profile" ||
                         action == "capture" || action == "paced";
    if (updates) {
        require(argc >= 8, "expected rules, updates, lookahead and recording IDs");
        options.encoder_attention = options.prompt_cross = ops::MultiRow::compensated;
    }
    if (action == "ordered-files" || action == "ordered-self-files")
        options = DecoderOptions::offline_window(device_profile());
    if (gemm) {
        require(policy == "full" && std::string_view(argv[4]) == "RG", "expected full gemm RG");
        options = DecoderOptions::live_preview(device_profile());
        options.tuned_encoder = false;
    }
    // Keep the M8.2 offline baseline distinct after M8.3 adoption.
    if (action == "ordered-files") options.prompt_self = ops::MultiRow::reference;
    if (action == "ordered-self-files") options.prompt_self = ops::MultiRow::ordered;
    if (feedback) {
        const std::string_view kernel(argv[4]);
        require(kernel == "T" || kernel == "C", "expected feedback T or C");
        options.prompt_self = kernel == "T" ? ops::MultiRow::tensor : ops::MultiRow::compensated;
    }
    // Keep the measured Full C2 attention plan even for startup controls.
    // Otherwise eager and explicit warmup also switch attention kernels.
    if (policy != "full") options.attention = options.resolve_attention(device_profile());
    if (policy == "lazy") options.preparation = GraphPreparation::lazy;
    if (policy == "eager") options.preparation = GraphPreparation::disabled;
    Decoder decoder(model, options);
    const double built = elapsed(start);
    if (policy == "lazy") decoder.warmup();
    const double ready = elapsed(start);
    int driver{}, runtime{};
    check(cudaDriverGetVersion(&driver));
    check(cudaRuntimeGetVersion(&runtime));
    const std::string mode = precision_name(model->precision());
    std::cout << json{{"device", current_device().name}, {"driver_api",driver}, {"runtime",runtime},
                      {"precision",mode}, {"policy",policy}, {"context",context}, {"load",loaded-context},
                      {"read",timing.read_ms}, {"validate",timing.validate_ms}, {"upload",timing.upload_ms},
                      {"setup",built-loaded}, {"warmup",ready-built}, {"ready",ready},
                      {"graphs",decoder.prepared_graphs()}, {"workspace",decoder.workspace_bytes()},
                      {"model",model->payload().size()}}.dump() << std::endl;
    if (updates) {
        const bool trace = action == "capture";
        require(!trace || (argc == 8 && std::string(argv[5]) == "1"), "capture one update");
        std::vector<std::unique_ptr<Decoder>> extra;
        std::vector<Decoder*> variants;
        if (gemm) {
            extra.push_back(std::make_unique<Decoder>(model, DecoderOptions::live_preview(device_profile())));
            require(!decoder.uses_tuned_encoder() && extra.back()->uses_tuned_encoder(),
                    "tuned encoder unavailable on this configuration");
            require(decoder.workspace_bytes() == extra.back()->workspace_bytes(), "GEMM workspace changed");
            variants = {&decoder, extra.back().get()};
        }
        if (causal) {
            require(std::string_view(argv[4]) == "ROTC", "expected causal ROTC");
            variants.push_back(&decoder);
            for (auto kernel : {ops::MultiRow::ordered, ops::MultiRow::tensor, ops::MultiRow::compensated}) {
                options.prompt_self = kernel;
                extra.push_back(std::make_unique<Decoder>(model, options));
                variants.push_back(extra.back().get());
            }
        }
        for (int i = 7; i < argc; ++i)
            rolling(decoder, argv[i], std::stoi(argv[6]), std::stoi(argv[5]),
                    feedback ? "A" : argv[4], action, i-7, variants);
    } else if (action == "startup") {
        for (auto key : {"short-0","long-1"}) {
            const auto in = fixture_input(key, mode);
            auto row = run(decoder, in).describe();
            row["case"] = key;
            std::cout << row.dump() << std::endl;
        }
    } else if (action == "audit") {
        require(argc >= 5, "supply prefix cases");
        for (int i = 4; i < argc; ++i) audit(decoder, prefix(argv[i], capacity));
    } else if (action == "files" || action == "ordered-files" || action == "ordered-self-files") {
        require(argc >= 5, "supply files");
        AudioProfile markers;
        const auto midi = Path(action == "ordered-self-files" ? "build/m83/check.mid" :
                               action == "files" ? "build/m8/check.mid" : "build/m82/check.mid");
        for (int i = 4; i < argc; ++i) {
            file(decoder, argv[i], i%2 ? &markers : nullptr, midi);
            file(decoder, argv[i], i%2 ? nullptr : &markers, midi);
        }
    } else {
        const bool trace = action == "trace";
        require((trace || action == "bench") && argc >= 7, "expected repeats, budget and fixture(s)");
        const int repeats = std::stoi(argv[4]), budget = std::stoi(argv[5]);
        require(repeats > 0 && (!trace || (repeats == 1 && argc == 7)), "invalid repeat count");
        for (int i = 6; i < argc; ++i) {
            const std::string key(argv[i]);
            auto in = key.starts_with("prefix-") ? prefix(key, budget) : fixture_input(key, mode);
            in.budget = budget;
            window(decoder, in, repeats, trace);
        }
    }
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
