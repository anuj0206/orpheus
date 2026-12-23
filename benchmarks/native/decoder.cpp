#include "inference/decoder.hpp"
#include <nlohmann/json.hpp>
#include <chrono>
#include <cmath>
#include <iostream>

namespace {
using namespace orpheus;
using namespace orpheus::inference;
using ops::BF;
using json = nlohmann::json;
using Clock = std::chrono::steady_clock;

void require(bool pass, const char* message) {
    if (!pass) throw std::runtime_error(message);
}

template<class T>
std::vector<T> read(SafeFile& file, const char* key, std::vector<std::size_t> shape) {
    const auto& entry = file.index().tensors.at(key);
    const auto type = std::is_same_v<T, float> ? DType::f32 : DType::bf16;
    require(entry.spec == TensorSpec{type, shape}, "invalid reference tensor");
    std::vector<T> data(entry.spec.bytes() / sizeof(T));
    file.read(entry.offset, std::as_writable_bytes(std::span(data)));
    return data;
}

std::vector<int> ids(SafeFile& file, const char* key) {
    const auto n = file.index().tensors.at(key).spec.shape.at(0);
    require(n <= capacity, "reference sequence too long");
    const auto data = read<float>(file, key, {n});
    std::vector<int> result;
    for (float x : data) {
        require(x >= 0 && x < vocabulary && std::trunc(x) == x, "invalid reference ID");
        result.push_back(int(x));
    }
    return result;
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
                               const std::vector<int>& prompt, Stop stop) {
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
        const int token = choose_cpu(row(scores, i));
        require(token == choices[i], "CPU selection differs from reference");
        advance_cpu(cpu, expected, token);
        select(ops::Matrix<const BF>(logits.span().subspan(i * vocabulary), {1, vocabulary}),
               state.data(), seq.data(), stream);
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

void matching(const Result& a, const Result& b) {
    require(a.tokens == b.tokens && a.steps == b.steps && a.last == b.last &&
            a.complete == b.complete && a.stop == b.stop, "unstable free generation");
}

void verify(Decoder& decoder, SafeFile& file, const std::string& key, json report) {
    auto encoder = read<float>(file, "encoder", {1500, 768});
    const auto prompt = ids(file, "prompt"), choices = ids(file, "ids");
    const auto blocks = read<float>(file, "blocks", {6, prompt.size(), 768});
    const auto scores = read<BF>(file, "logits", {choices.size(), vocabulary});
    const bool silence = key == "silence-0";
    const Stop stop = silence ? Stop::budget : key == "short-0" ? Stop::eos : Stop::window;
    const auto expected = verify_policy(scores, choices, prompt, stop);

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
        const int token = choose_cpu(actual);
        if (token == choices[i]) continue;
        if (!mismatches++) {
            report["first_difference"] = {{"step", i}, {"reference", choices[i]}, {"native", token},
                {"ref_ranks", ranks(ref, choices[i], token)}, {"native_ranks", ranks(actual, choices[i], token)},
                {"logits", errors<BF>(ref, actual)}};
        }
    }
    report["forced_differences"] = mismatches;
    r.budget = silence ? 64 : key == "short-0" ? 256 : 1024;
    const auto free = decoder.generate(r);
    for (int poll : {4, 8}) {
        r.poll = poll;
        matching(free, decoder.generate(r));
    }
    report["prompt"] = prompt.size();
    report["reference_steps"] = choices.size();
    report["steps"] = free.steps;
    report["stop"] = name(free.stop);
    report["last"] = free.last;
    report["complete"] = free.complete;
    report["exact"] = free.tokens == expected && free.stop == stop && free.last == choices.back();
    report["reference"] = expected;
    report["native"] = free.tokens;
    std::cout << report.dump() << std::endl;
    require(free.stop == stop, "unexpected free stop");
    if (key == "short-0") {
        std::stop_source source;
        source.request_stop();
        r.cancel = source.get_token();
        require(decoder.generate(r).stop == Stop::cancelled, "missed cancellation");
        r.cancel = {};
        r.budget = 2;
        const auto partial = decoder.generate(r);
        require(partial.stop == Stop::budget && !partial.complete && partial.steps == 2,
                "published unfinished event");
        encoder[0] = std::numeric_limits<float>::quiet_NaN();
        require(decoder.generate(r).stop == Stop::nonfinite, "missed invalid features");
    }
}

void measure(Decoder& decoder, SafeFile& file, const std::string& key, const json& base) {
    const auto encoder = read<float>(file, "encoder", {1500, 768});
    const auto prompt = ids(file, "prompt");
    Request r{encoder, prompt, key == "short-0" ? 256 : 1024};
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
        report.update({{"benchmark", "decoder"}, {"prompt", prompt.size()}, {"poll", poll},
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
    if (argc != 4 || (std::string_view(argv[1]) != "--verify" && std::string_view(argv[1]) != "--bench"))
        throw std::invalid_argument("usage: orpheus-decoder --verify|--bench MODEL FIXTURE_DIR");
    const bool bench = std::string_view(argv[1]) == "--bench";
    auto model = std::make_shared<Model>(Model::load(argv[2]));
    const std::string mode = precision_name(model->precision());
    Decoder decoder(model);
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
        if (bench) measure(decoder, file, key, base);
        else verify(decoder, file, key, base);
    }
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
