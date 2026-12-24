#include "decoder_fixture.hpp"
#include "attention_plan.hpp"
#include <nlohmann/json.hpp>
#include <chrono>
#include <cmath>
#include <iostream>
#include <optional>
#ifdef ORPHEUS_PROFILE_DECODER
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <cuda_profiler_api.h>
#include <nvtx3/nvToolsExt.h>
#endif

namespace {
using namespace orpheus;
using namespace orpheus::inference;
using ops::BF;
using json = nlohmann::json;
using Clock = std::chrono::steady_clock;

using fixture::ids;
using fixture::read;
using fixture::require;
using fixture::matching;

int parse_poll(std::string_view value) {
    if (value == "diagnostic") return poll_interval(Workload::diagnostic);
    if (value == "interactive") return poll_interval(Workload::interactive);
    if (value == "delayed") return poll_interval(Workload::delayed);
    if (value == "offline") return poll_interval(Workload::offline);
    for (int interval : poll_intervals)
        if (value == std::to_string(interval)) return interval;
    throw std::invalid_argument("expected diagnostic|interactive|delayed|offline or 1|2|4|8|16|32");
}

template<class T>
json errors(std::span<const T> expected, std::span<const T> actual) {
    require(expected.size() == actual.size(), "trace size mismatch");
    double peak = 0, squared = 0;
    for (std::size_t i = 0; i < actual.size(); ++i) {
        const double d = double(float(actual[i])) - float(expected[i]);
        require(std::isfinite(d), "nonfinite trace");
        peak = std::max(peak, std::abs(d));
        squared += d * d;
    }
    return {{"max_abs", peak}, {"rmse", std::sqrt(squared / actual.size())}};
}

auto row(std::span<const BF> values, int i) {
    return values.subspan(i * vocabulary, vocabulary);
}

json ranks(std::span<const BF> values, int ref, int native) {
    auto score = [&](int i) {
        return i == 389 ? float(__float2bfloat16_rn(float(values[i]) * 1.05f)) : float(values[i]);
    };
    int top = 0, second = 1;
    if (score(1) > score(0)) std::swap(top, second);
    for (int i = 2; i < vocabulary; ++i) {
        if (score(i) > score(top)) {
            second = top;
            top = i;
        } else if (score(i) > score(second)) second = i;
    }
    return {{"top", top}, {"second", second}, {"margin", score(top) - score(second)},
            {"ref_score", score(ref)}, {"native_score", score(native)}};
}

// Replay reference logits directly on both policy implementations. Check
// each raw decision, including the choice that is trimmed at a window edge.
std::vector<int> verify_policy(std::span<const BF> scores, const std::vector<int>& choices,
                               const std::vector<int>& prompt, Stop stop, SelectionMath math) {
    Stream stream;
    DeviceBuffer<BF> logits(scores.size());
    DeviceBuffer<State> state(1);
    DeviceBuffer<int> seq(capacity);
    std::vector<int> expected(capacity), host(capacity);
    std::copy(prompt.begin(), prompt.end(), expected.begin());
    State cpu = start(int(prompt.size()), int(choices.size()));
    state.upload({&cpu, 1}, stream);
    logits.upload(scores, stream);
    seq.upload(expected, stream);
    stream.synchronize();
    std::vector<State> states(choices.size());
    for (int i = 0; i < int(choices.size()); ++i) {
        const int token = choose_cpu(row(scores, i), math);
        require(token == choices[i], "CPU selection differs from reference");
        advance_cpu(cpu, expected, token);
        select(ops::Matrix<const BF>(logits.span().subspan(i * vocabulary), {1, vocabulary}),
               state.data(), seq.data(), stream, nullptr, math);
        state.download({&states[i], 1}, stream);
    }
    seq.download(host, stream);
    stream.synchronize();
    for (int i = 0; i < int(choices.size()); ++i)
        require(states[i].last == choices[i] && states[i].steps == i + 1, "GPU selection mismatch");
    require(host == expected && cpu.stop == stop && states.back().stop == stop &&
            states.back().length == cpu.length, "GPU stopping mismatch");
    return {host.begin() + prompt.size(), host.begin() + cpu.length};
}

// Match by event kind, pitch (or pedal direction), and ordinal within
// that group. This preserves repeated strikes through same-time reordering.
struct MusicalEvent {
    int time, velocity, ordinal;
};
using Events = std::map<std::pair<int, int>, MusicalEvent>;

Events parse(std::span<const int> sequence) {
    Events events;
    std::map<int, int> occurrences;
    if (!sequence.empty() && sequence.back() == 1) sequence = sequence.first(sequence.size() - 1);
    while (!sequence.empty()) {
        const int op = sequence.front();
        const bool on = op <= 260;
        require(op >= 133 && op <= 390 && sequence.size() >= (on ? 3 : 2) &&
                sequence[1] >= 418 && sequence[1] < boundary, "malformed generated event");
        const int velocity = on ? (sequence[2] - 392) * 5 : 0;
        require(velocity >= 0 && velocity <= 125, "invalid velocity");
        events.emplace(std::pair{op, ++occurrences[op]},
                       MusicalEvent{(sequence[1] - 418) * 10, velocity, int(events.size())});
        sequence = sequence.subspan(on ? 3 : 2);
    }
    return events;
}

json compare_events(const std::vector<int>& reference, const std::vector<int>& native) {
    const auto ref = parse(reference), actual = parse(native);
    int on = 0, off = 0, pedal = 0, missing = 0, reordered = 0;
    json differences = json::array();
    for (const auto& [id, a] : ref) {
        const auto [op, count] = id;
        if (op <= 260) ++on;
        else if (op <= 388) ++off;
        else ++pedal;
        if (!actual.contains(id)) {
            ++missing;
            continue;
        }
        const auto b = actual.at(id);
        if (b.ordinal != a.ordinal) ++reordered;
        if (a.time == b.time && a.velocity == b.velocity) continue;
        json change{{"occurrence", count}, {"reference_ms", a.time}, {"delta_ms", b.time - a.time}};
        if (op <= 260) {
            change.update({{"kind", "on"}, {"pitch", op - 133}, {"velocity", a.velocity},
                           {"delta_velocity", b.velocity - a.velocity}});
        } else if (op <= 388) {
            change.update({{"kind", "off"}, {"pitch", op - 261}});
        } else {
            change["kind"] = op == 389 ? "pedal_up" : "pedal_down";
        }
        differences.push_back(std::move(change));
    }
    return {{"on", on}, {"off", off}, {"pedal", pedal}, {"missing", missing},
            {"extra", int(actual.size()) - int(ref.size()) + missing},
            {"reordered", reordered}, {"changes", differences}};
}

void check_errors(const json& error, double max_abs, double rmse) {
    require(error.at("max_abs") <= max_abs && error.at("rmse") <= rmse, "numerical regression");
}

// Compare adjacent interventions on the same reference history. Between
// disagreements, greedy native decoding already follows the reference.
json interventions(Decoder& decoder, const Request& request, std::span<const int> choices,
                   std::span<const BF> scores, const Trace& trace, const Result& free,
                   const Result& forced, SelectionMath math) {
    json runs = json::array();
    Result previous = free;
    for (int i = 0; i < int(choices.size()); ++i) {
        const auto actual = row(trace.logits, i), ref = row(scores, i);
        const int token = choose_cpu(actual, math);
        require(token >= 0, "nonfinite replay");
        if (token == choices[i]) continue;
        const auto prefix = choices.first(i + 1);
        auto next = decoder.generate(request, nullptr, prefix);
        // Only complete music probes with visible (untrimmed) forks.
        require(previous.tokens.size() >= prefix.size() && next.tokens.size() >= prefix.size() &&
                std::equal(choices.begin(), choices.begin() + i, previous.tokens.begin()) &&
                previous.tokens[i] == token && std::equal(prefix.begin(), prefix.end(), next.tokens.begin()),
                "unexpected branch or trimmed fork");
        require(next.stop == forced.stop && next.complete + (next.stop == Stop::eos) == int(next.tokens.size()),
                "incomplete branch");
        runs.push_back({{"step", i}, {"reference", choices[i]}, {"native", token},
                        {"ref_ranks", ranks(ref, choices[i], token)}, {"native_ranks", ranks(actual, choices[i], token)},
                        {"logits", errors<BF>(ref, actual)}, {"tokens", next.tokens}});
        previous = std::move(next);
    }
    matching(previous, forced);
    return runs;
}

bool verify(Decoder& decoder, SafeFile& file, const std::string& key, json report, SelectionMath math,
            bool probe = false,
            bool diagnose = false) {
    auto encoder = read<float>(file, "encoder", {1500, 768});
    const auto prompt = ids(file, "prompt"), choices = ids(file, "ids");
    const auto blocks = read<float>(file, "blocks", {6, prompt.size(), 768});
    const auto scores = read<BF>(file, "logits", {choices.size(), vocabulary});
    const bool silence = key == "silence-0";
    const Stop stop = probe ? (choices.back() == 1 ? Stop::eos : Stop::window)
                            : silence ? Stop::budget : key == "short-0" ? Stop::eos : Stop::window;
    const auto expected = verify_policy(scores, choices, prompt, stop, math);

    Request r{encoder, prompt, int(choices.size())};
    Trace trace;
    auto forced = decoder.generate(r, &trace, choices);
    require(forced.tokens == expected && forced.stop == stop &&
            forced.steps == int(choices.size()), "forced replay failed");
    const auto count = prompt.size() * 768;
    for (int layer = 0; layer < 6; ++layer)
        report["blocks"].push_back(errors<float>(std::span(blocks).subspan(layer * count, count),
                                                std::span(trace.blocks).subspan(layer * count, count)));
    report["logits"] = errors<BF>(scores, trace.logits);
    report["first_logits"] = errors<BF>(row(scores, 0), row(trace.logits, 0));
    int mismatches = 0;
    for (int i = 0; i < int(choices.size()); ++i) {
        const auto ref = row(scores, i), actual = row(trace.logits, i);
        const int token = choose_cpu(actual, math);
        if (token == choices[i]) continue;
        if (!mismatches++) {
            report["first_difference"] = {{"step", i}, {"reference", choices[i]}, {"native", token},
                {"ref_ranks", ranks(ref, choices[i], token)}, {"native_ranks", ranks(actual, choices[i], token)},
                {"logits", errors<BF>(ref, actual)}};
        }
    }
    report["forced_differences"] = mismatches;
    r.budget = probe ? capacity : silence ? 64 : key == "short-0" ? 256 : 1024;
    Trace native;
    const auto free = decoder.generate(r, diagnose ? &native : nullptr);
    if (diagnose) {
        // Retain the leading scores for the reverse (native-history) control.
        for (int i = 0; i < free.steps; ++i) {
            const auto values = row(native.logits, i);
            const int token = choose_cpu(values, math);
            require(token >= 0 && (i >= int(free.tokens.size()) || token == free.tokens[i]),
                    "free trace disagrees with selection");
            const auto top = ranks(values, token, token);
            report["free_ranks"].push_back({token, top["top"], top["second"], top["margin"]});
        }
        double peak = -1;
        for (std::size_t j = 0; j < scores.size(); ++j) {
            const double delta = std::abs(float(scores[j]) - float(trace.logits[j]));
            if (delta <= peak) continue;
            peak = delta;
            report["peak"] = {{"step", j / vocabulary}, {"id", j % vocabulary},
                              {"reference", float(scores[j])}, {"native", float(trace.logits[j])}};
        }
    }
    if (!probe) {
        for (int poll : poll_intervals) {
            r.poll = poll;
            const auto raw = poll == 1 ? free : decoder.generate(r);
            matching(free, raw);
            require(raw.polls == (raw.steps + poll - 1) / poll &&
                    raw.scheduled == std::min(r.budget, raw.polls * poll), "polling schedule mismatch");
            auto bulk = Request::bulk(encoder, prompt);
            bulk.poll = poll;
            bulk.budget = r.budget;
            const auto guarded = decoder.generate(bulk);
            if (silence) {
                require(guarded.stop == Stop::repetition && guarded.steps == 32 &&
                        guarded.complete == 0 && guarded.tokens.size() == 32 && free.tokens.size() >= 32 &&
                        std::equal(guarded.tokens.begin(), guarded.tokens.end(), free.tokens.begin()),
                        "silence guard failed");
            } else {
                matching(free, guarded);
            }
        }
    }
    if (diagnose) report["branches"] = interventions(decoder, r, choices, scores, trace, free, forced, math);
    report["prompt"] = prompt.size();
    report["reference_steps"] = choices.size();
    report["steps"] = free.steps;
    report["stop"] = name(free.stop);
    report["last"] = free.last;
    report["complete"] = free.complete;
    const bool exact = free.tokens == expected && free.stop == stop && free.last == choices.back()
                       && free.steps == int(choices.size()) && mismatches == 0;
    report["exact"] = exact;
    report["events"] = compare_events(expected, free.tokens);
    report["reference"] = expected;
    report["native"] = free.tokens;
    std::cout << report.dump() << std::endl;
    require(free.stop == stop, "unexpected free stop");
    require(free.complete + (stop == Stop::eos) == int(free.tokens.size()), "incomplete event");
    if (!exact) {
        const auto [a, b] = std::mismatch(expected.begin(), expected.end(),
                                          free.tokens.begin(), free.tokens.end());
        if (a != expected.end() && b != free.tokens.end()) {
            require(report.at("first_difference").at("step") == a - expected.begin() &&
                    report.at("first_difference").at("native") == *b, "unexplained free divergence");
        }
    }
    if (probe) return exact;
    // Regression checks for these fixed traces. Exact parity is a separate gate.
    require(free.steps == int(choices.size()), "unexpected choice count");
    check_errors(report["blocks"][0], 0.025, 0.0015);
    for (const auto& layer : report["blocks"]) check_errors(layer, 0.25, 0.012);
    check_errors(report["first_logits"], 0.30, 0.03);
    check_errors(report["logits"], 0.75, 0.025);
    require(report["events"]["missing"] == 0 && report["events"]["extra"] == 0,
            "missing or extra event");
    if (!silence) {
        require(mismatches <= 2, "more forced choices changed");
        for (const auto& delta : report["events"]["changes"])
            require(std::abs(delta.at("delta_ms").get<int>()) <= 50 &&
                    std::abs(delta.value("delta_velocity", 0)) <= 5, "event regression");
    }
    if (key == "short-0") {
        require(exact, "short reference must match exactly");
        for (auto invalid : {std::vector<int>{-1}, {0, 3419}, {0, 133, 418}, {0, 0}}) {
            bool rejected = false;
            try { decoder.generate({encoder, invalid, 1}); }
            catch (const std::invalid_argument&) { rejected = true; }
            require(rejected, "invalid prompt accepted");
        }
        for (int invalid : {-1, 0, 3, 33}) {
            bool rejected = false;
            try { decoder.generate({encoder, prompt, 1, invalid}); }
            catch (const std::invalid_argument&) { rejected = true; }
            require(rejected, "invalid polling interval accepted");
        }
        // Resume native selection inside a polling group and across a poll.
        auto guarded = Request::bulk(encoder, prompt);
        matching(free, decoder.generate(guarded, nullptr, std::span(choices).first(5)));
        // Override a genuine choice, then check that the next ID comes from
        // the fresh logits even though the forced buffer still contains old IDs.
        const int override_id = free.tokens[0] == 389 ? 390 : 389;
        Trace resumed;
        const auto fork = decoder.generate({encoder, prompt, 2, 4}, &resumed, {&override_id, 1});
        require(fork.steps == 2 && fork.tokens.size() == 2 && fork.tokens[0] == override_id &&
                fork.tokens[1] == choose_cpu(row(resumed.logits, 1), math), "failed to resume greedy decoding");
        for (auto invalid : {std::vector<int>{-1}, {vocabulary}, {193, 428, 405}}) {
            bool rejected = false;
            try { decoder.generate({encoder, prompt, 2}, nullptr, invalid); }
            catch (const std::invalid_argument&) { rejected = true; }
            require(rejected, "invalid replay prefix accepted");
        }
        // Preserve a complete note event before the suspect suffix. A fresh
        // request must ignore all old KV and repetition state.
        std::vector<int> repeated{193, 428, 405};
        repeated.resize(20, 389);
        guarded.budget = int(repeated.size());
        const auto loop = decoder.generate(guarded, nullptr, repeated);
        require(loop.stop == Stop::repetition && loop.complete == 3 && loop.steps == 11 &&
                loop.scheduled == 12 && loop.tokens.size() == 11, "bad guarded prefix");
        // A large poll may queue the entire budget but must preserve the same usable prefix.
        guarded.poll = 32;
        const auto queued = decoder.generate(guarded, nullptr, repeated);
        matching(loop, queued);
        require(queued.polls == 1 && queued.scheduled == guarded.budget, "poll exceeded budget");
        matching(free, decoder.generate(Request::bulk(encoder, prompt)));
        std::stop_source source;
        source.request_stop();
        r.cancel = source.get_token();
        require(decoder.generate(r).stop == Stop::cancelled, "missed cancellation");
        r.cancel = {};
        r.budget = 2;
        const auto partial = decoder.generate(r);
        require(partial.stop == Stop::budget && !partial.complete && partial.steps == 2,
                "published unfinished event");
        const float saved = encoder[0];
        encoder[0] = std::numeric_limits<float>::quiet_NaN();
        require(decoder.generate(r).stop == Stop::nonfinite, "missed invalid features");
        encoder[0] = saved;
        r.budget = 256;
        matching(free, decoder.generate(r)); // including after poisoned KV
    }
    return exact;
}

#ifdef ORPHEUS_PROFILE_DECODER
void profile(Decoder& decoder, const std::string& mode, const char* path, int poll) {
    SafeFile file(path);
    const auto encoder = read<float>(file, "encoder", {1500, 768});
    const auto prompt = ids(file, "prompt");
    auto r = Request::bulk(encoder, prompt);
    r.poll = poll;
    const auto expected = decoder.generate(r);
    require(expected.stop == Stop::eos || expected.stop == Stop::window, "incomplete profile window");
    // Warm cuBLAS, the allocator, and NVTX injection before capture.
    nvtxRangePushA("warmup");
    matching(expected, decoder.generate(r));
    nvtxRangePop();
    check(cudaProfilerStart());
    nvtxRangePushA("orpheus.generate");
    const auto start = Clock::now();
    const auto result = decoder.generate(r);
    const double ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
    nvtxRangePop();
    check(cudaProfilerStop());
    matching(expected, result);
    const json output{{"case", std::filesystem::path(path).stem().string()}, {"precision", mode},
                      {"gpu", current_device().name}, {"prompt", prompt.size()}, {"poll", poll},
                      {"polls", result.polls}, {"steps", result.steps}, {"scheduled", result.scheduled},
                      {"stop", name(result.stop)}, {"wall_ms", ms},
                      {"prefill_ms", result.prefill_ms}, {"decode_ms", result.decode_ms}};
    std::cout << output.dump() << std::endl;
}
#endif

void measure(Decoder& decoder, SafeFile& file, const std::string& key, const json& base, bool bulk) {
    const auto encoder = read<float>(file, "encoder", {1500, 768});
    const auto prompt = ids(file, "prompt");
    Request r{encoder, prompt, key == "short-0" ? 256 : 1024};
    r.guard_repetition = bulk;
    const auto reference = decoder.generate(r);
    require(reference.stop == (key == "short-0" ? Stop::eos : Stop::window), "unexpected stop");
    constexpr int samples = 5;
    struct Timing {
        std::vector<double> wall, prefill, decode;
        int scheduled{}, polls{};
    };
    std::map<int, Timing> data;
    // Rotate the first interval each round to reduce ordering bias.
    constexpr int intervals[] = {1, 4, 8};
    for (int i = -1; i < samples; ++i) {
        for (int j = 0; j < 3; ++j) {
            r.poll = intervals[(i + j + 1) % 3];
            const auto start = Clock::now();
            const auto result = decoder.generate(r);
            const double ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
            matching(reference, result);
            if (i < 0) continue;
            auto& d = data[r.poll];
            d.wall.push_back(ms);
            d.prefill.push_back(result.prefill_ms);
            d.decode.push_back(result.decode_ms);
            d.scheduled = result.scheduled;
            d.polls = result.polls;
        }
    }
    for (auto& [poll, d] : data) {
        json report = base;
        report.update({{"benchmark", "decoder"}, {"guard", bulk}, {"prompt", prompt.size()}, {"poll", poll},
                       {"steps", reference.steps}, {"scheduled", d.scheduled}, {"polls", d.polls},
                       {"stop", name(reference.stop)}, {"warmup", 1}, {"samples", samples}});
        auto summarize = [&](std::string stage, std::vector<double>& v) {
            std::sort(v.begin(), v.end());
            report[stage + "_p50_ms"] = v[samples / 2];
            report[stage + "_p95_ms"] = v[samples * 95 / 100];
        };
        summarize("wall", d.wall);
        summarize("gpu_prefill", d.prefill);
        summarize("gpu_decode", d.decode);
        report["per_step_ms"] = d.decode[samples / 2] / (reference.steps - 1);
        std::cout << report.dump() << std::endl;
    }
}
} // namespace

int main(int argc, char** argv) try {
    DecoderOptions options;
    while (argc > 1) {
        const std::string_view flag(argv[1]);
        if (flag == "--aria-selection") options.selection = SelectionMath::aria;
        else if (flag == "--fused-selection") options.selection = SelectionMath::fused;
        else if (flag == "--tile-prefill") options.tile_prefill = true;
        else if (flag == "--welford") options.welford = true;
        else if (flag == "--scaled") options.step_rounding = ops::Rounding::scaled;
        else if (flag == "--normalized") options.step_rounding = ops::Rounding::normalized;
        else if (flag == "--scaled-normalized") options.step_rounding = ops::Rounding::scaled_normalized;
        else break;
        --argc;
        ++argv;
    }
    if (argc >= 3 && std::string_view(argv[1]) == "--attention") {
        options.attention = fixture::parse_plan(argv[2]);
        argc -= 2;
        argv += 2;
    }
    const std::string_view action = argc > 1 ? argv[1] : "";
    const bool diagnose = action == "--diagnose";
    const bool windows = action == "--generate" || action == "--compare" || diagnose;
    const bool bench = action == "--bench" || action == "--bench-bulk";
    const bool suite = action == "--verify" || action == "--strict" || bench;
#ifdef ORPHEUS_PROFILE_DECODER
    if (action == "--profile") {
        if (argc != 5)
            throw std::invalid_argument("usage: orpheus-decoder --profile MODEL WINDOW POLL");
        const int poll = parse_poll(argv[4]);
        auto model = std::make_shared<Model>(Model::load(argv[2]));
        options.preparation = GraphPreparation::disabled;
        Decoder decoder(model, options);
        profile(decoder, precision_name(model->precision()), argv[3], poll);
        return 0;
    }
#endif
    if (!(windows && argc >= 4) && !(suite && argc == 4))
        throw std::invalid_argument("usage: orpheus-decoder [--aria-selection|--fused-selection] [--welford] [--tile-prefill]"
                                    " [--scaled|--normalized|--scaled-normalized] --verify|--strict|--bench|--bench-bulk MODEL FIXTURE_DIR"
                                    " or --generate MODEL [--poll POLL] WINDOW [WINDOW ...]"
                                    " or --compare|--diagnose MODEL WINDOW [WINDOW ...]");
    int first_window = 3;
    std::optional<int> poll;
    if (action == "--generate" && std::string_view(argv[3]) == "--poll") {
        if (argc < 6) throw std::invalid_argument("expected --poll POLL WINDOW [WINDOW ...]");
        poll = parse_poll(argv[4]);
        first_window = 5;
    }
    bool exact = true;
    auto model = std::make_shared<Model>(Model::load(argv[2]));
    const std::string mode = precision_name(model->precision());
    // Preserve the historical eager benchmark, diagnostic and profiler controls.
    if (bench || diagnose || action == "--compare") options.preparation = GraphPreparation::disabled;
    Decoder decoder(model, options);
    if (windows) {
        bool incomplete = false;
        for (int i = first_window; i < argc; ++i) {
            const auto key = std::filesystem::path(argv[i]).stem().string();
            SafeFile file(argv[i]);
            if (action == "--compare" || diagnose) {
                if (!verify(decoder, file, key, {{"case", key}, {"precision", mode}}, options.selection, true, diagnose))
                    exact = false;
                continue;
            }
            const auto encoder = read<float>(file, "encoder", {1500, 768});
            const auto prompt = ids(file, "prompt");
            auto request = Request::bulk(encoder, prompt);
            if (poll) request.poll = *poll;
            const auto result = decoder.generate(request);
            const json output{{"window", key},
                              {"precision", mode}, {"steps", result.steps}, {"stop", name(result.stop)},
                              {"complete", result.complete}, {"tokens", result.tokens}};
            std::cout << output.dump() << std::endl;
            if (result.stop == Stop::nonfinite) return 1;
            if (result.stop != Stop::eos && result.stop != Stop::window) incomplete = true;
        }
        if (incomplete) return 3;
        return exact ? 0 : 2;
    }
    int driver{}, runtime{};
    check(cudaDriverGetVersion(&driver));
    check(cudaRuntimeGetVersion(&runtime));
    for (std::string key : {"short-0", "long-1", "silence-0"}) {
        if (bench && key == "silence-0") continue;
        const auto path = std::filesystem::path(argv[3]) / (mode + "-" + key + ".safetensors");
        SafeFile file(path);
        json base{{"precision", mode}, {"case", key}, {"gpu", current_device().name},
                  {"driver_api", driver}, {"runtime", runtime}, {"model_bytes", model->payload().size()},
                  {"workspace_bytes", decoder.workspace_bytes()}};
        if (bench) measure(decoder, file, key, base, action == "--bench-bulk");
        else if (!verify(decoder, file, key, base, options.selection)) exact = false;
    }
    if (!exact) {
        std::cerr << mode << " has reference differences. Review event deltas before release.\n";
        if (action == "--strict") return 2;
    }
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
