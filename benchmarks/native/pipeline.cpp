// M8.0. Use the native PCM path, including the production graph and polling policies.
#include "decoder_fixture.hpp"
#include "inference/window.hpp"
#include "orpheus/transcription.hpp"
#include <nlohmann/json.hpp>
#ifdef ORPHEUS_PROFILE_DECODER
#include <cuda_profiler_api.h>
#include <nvtx3/nvToolsExt.h>
#endif
#include <algorithm>
#include <chrono>
#include <fstream>
#include <iostream>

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
    require(argc >= 4, "usage: orpheus-pipeline MODEL full|lazy|eager startup|bench|trace|files|audit [args]");
    const std::string policy(argv[2]), action(argv[3]);
    require(policy == "full" || policy == "lazy" || policy == "eager", "bad graph policy");
    const auto start = Clock::now();
    check(cudaFree(nullptr));
    const double context = elapsed(start);
    LoadTimings timing;
    auto model = std::make_shared<Model>(Model::load(argv[1], &timing));
    const double loaded = elapsed(start);
    DecoderOptions options;
    options.audio_input = true;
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
    if (action == "startup") {
        for (auto key : {"short-0","long-1"}) {
            const auto in = fixture_input(key, mode);
            auto row = run(decoder, in).describe();
            row["case"] = key;
            std::cout << row.dump() << std::endl;
        }
    } else if (action == "audit") {
        require(argc >= 5, "supply prefix cases");
        for (int i = 4; i < argc; ++i) audit(decoder, prefix(argv[i], capacity));
    } else if (action == "files") {
        require(argc >= 5, "supply files");
        AudioProfile markers;
        const auto midi = Path("build/m8/check.mid");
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
