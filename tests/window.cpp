#include "check.hpp"
#include "decoder_fixture.hpp"
#include "inference/window.hpp"
#include <bit>
#include <chrono>
#include <fstream>
#include <iostream>
#include <limits>

using namespace orpheus;
using namespace orpheus::inference;

namespace {
void contract() {
    std::vector<float> pcm(window_size);
    WindowRequest request{pcm};
    REQUIRE((output_range(request) == SampleRange{0, output_limit}));
    request.requested = {160, window_size};
    request.valid = SampleRange{80, 640};
    request.origin = -320;
    const auto range = output_range(request);
    REQUIRE((range == SampleRange{160, 640}));
    // Use only pedal changes to check interval inclusion and an unfinished event.
    Result result{{390, 418, 389, 419, 390, 421, 389, 422, 1}, 8, Stop::eos};
    auto out = window_result(result, range, request.origin);
    REQUIRE(out.complete && out.complete_tokens == 8 && out.events.size() == 2);
    REQUIRE((out.covered == SampleRange{-160, 320}));
    REQUIRE(out.events.front().sample == -160 && out.events.back().sample == 160);
    REQUIRE(out.events.front().kind == TimedEvent::Kind::pedal_up);
    result = {{389, 419, 390}, 2, Stop::budget};
    out = window_result(result, range, request.origin);
    REQUIRE(!out.complete && out.events.size() == 1 && out.covered.end == -159);
    result = {{390, 1}, 0, Stop::eos};
    REQUIRE(!window_result(result, range, 0).complete);
    expect_error<std::invalid_argument>([&] { parse_events(result.tokens); });
    request.origin = (std::numeric_limits<std::int64_t>::max)();
    expect_error<std::overflow_error>([&] { output_range(request); });
    request.origin = 0;
    request.valid = SampleRange{11, 10};
    expect_error<std::invalid_argument>([&] { output_range(request); });
    request.valid.reset();
    request.requested = {-1, 0};
    expect_error<std::invalid_argument>([&] { output_range(request); });
    expect_error<std::invalid_argument>([] { output_range({}); });
    pcm.push_back(0);
    expect_error<std::invalid_argument>([&] { output_range({pcm}); });
}

void wav() {
    namespace fs = std::filesystem;
    const auto path = fs::temp_directory_path() /
        ("orpheus-window-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) + ".wav");
    struct Remove {
        fs::path path;
        ~Remove() { std::error_code ec; fs::remove(path, ec); }
    } cleanup{path};
    auto word = [](std::uint32_t x, int bytes = 4) {
        std::string s;
        for (int i = 0; i < bytes; ++i) s += char(x >> (i * 8));
        return s;
    };
    auto chunk = [&](const std::string& id, const std::string& payload) {
        return id + word(std::uint32_t(payload.size())) + payload + (payload.size() % 2 ? "x" : "");
    };
    auto format = [&](int type, int width, int rate = sample_rate, int channels = 1) {
        return chunk("fmt ", word(type, 2) + word(channels, 2) + word(rate) + word(rate * width) +
                     word(width, 2) + word(width * 8, 2));
    };
    auto read = [&](const std::string& body, int extra = 0) {
        auto bytes = "RIFF" + word(std::uint32_t(body.size()) + 4 + extra) + "WAVE" + body;
        std::ofstream(path, std::ios::binary).write(bytes.data(), bytes.size());
        return read_window_wav(path);
    };
    const auto pcm = format(1, 2), ieee = format(3, 4);
    const auto data = chunk("data", word(0x8000, 2) + word(0x7fff, 2));
    REQUIRE((read(chunk("JUNK", "a") + pcm + data) == std::vector<float>{-1.f, 32767.f / 32768.f}));
    REQUIRE(read(ieee + chunk("data", word(std::bit_cast<std::uint32_t>(0.25f))))[0] == 0.25f);
    for (const auto& body : {pcm, data, format(1, 2, 44100) + data, format(1, 2, 16000, 2) + data,
                             pcm + pcm + data, pcm + data + data, format(1, 4) + data, pcm + chunk("data", ""),
                             pcm + chunk("data", "x"), ieee + chunk("data", word(0x7fc00000)),
                             pcm + chunk("data", std::string(window_size * 2 + 2, 0)),
                             pcm + data + "JUNK" + word(0xffffffff), pcm + data + "x"})
        expect_error<std::invalid_argument>([&] { read(body); });
    expect_error<std::invalid_argument>([&] { read(pcm + data, 1); });
}

void gpu(char** argv) {
    const auto audio_path = std::filesystem::path(argv[2]);
    const auto traces = std::filesystem::path(argv[3]);
    const std::string mode(argv[4]);
    SafeFile file(audio_path / "short-0.safetensors");
    auto short_pcm = fixture::read<float>(file, "pcm", {window_size});
    Result short_result, long_result;
    {
        Decoder decoder(std::make_shared<Model>(Model::load(argv[1])), {.audio_input = true});
        const auto bytes = decoder.workspace_bytes(), graphs = decoder.prepared_graphs();
        REQUIRE(graphs == graph_capacities.size());
        std::vector<float> embedding(1500 * 768);
        for (std::string key : {"short-0", "long-1", "short-0", "silence-0", "short-0"}) {
            SafeFile samples(audio_path / (key + ".safetensors"));
            SafeFile history(traces / (mode + "-" + key + ".safetensors"));
            const auto pcm = fixture::read<float>(samples, "pcm", {window_size});
            const auto prompt = fixture::ids(history, "prompt");
            auto request = Request::bulk({}, prompt, Workload::offline);
            auto result = decoder.generate_audio(request, pcm, embedding);
            REQUIRE(result.stop != Stop::nonfinite);
            request.encoder = embedding;
            fixture::matching(result, decoder.generate(request));
            REQUIRE(decoder.workspace_bytes() == bytes && decoder.prepared_graphs() == graphs);
            if (key == "short-0") {
                REQUIRE(result.stop == Stop::eos && result.complete > 0);
                if (!short_result.steps) short_result = result;
                else fixture::matching(short_result, result);
            }
            if (key == "long-1") {
                REQUIRE(prompt.size() > 1 && result.stop == Stop::window);
                long_result = result;
            }
            std::cout << mode << ' ' << key << ' ' << name(result.stop) << " steps=" << result.steps
                      << " complete=" << result.complete << '\n';
        }
    }
    WindowTranscriber engine(argv[1]);
    // Exercise the offline default with both encoder and multi-row prompt attention.
    SafeFile continuation(audio_path / "long-1.safetensors");
    SafeFile history(traces / (mode + "-long-1.safetensors"));
    auto long_pcm = fixture::read<float>(continuation, "pcm", {window_size});
    auto long_prompt = fixture::ids(history, "prompt");
    const auto resumed = engine.transcribe({.pcm = long_pcm, .prompt = long_prompt});
    REQUIRE(resumed.stop == long_result.stop && resumed.tokens == long_result.tokens);
    REQUIRE(resumed.complete && resumed.complete_tokens == long_result.complete);
    std::stop_source cancel;
    cancel.request_stop();
    auto cancelled = engine.transcribe({.pcm = short_pcm, .cancel = cancel.get_token()});
    REQUIRE(cancelled.stop == Stop::cancelled && !cancelled.complete && cancelled.tokens.empty());
    REQUIRE(cancelled.covered.begin == cancelled.covered.end);
    std::vector<float> zeros(123);
    const int held[] = {5, 391, 0};
    auto limited = engine.transcribe({.pcm = zeros, .prompt = held, .budget = 1});
    REQUIRE(limited.stop == Stop::budget || limited.stop == Stop::eos || limited.stop == Stop::window);
    REQUIRE(limited.events.empty() && limited.covered.end <= 123);
    const auto complete = engine.transcribe({.pcm = short_pcm, .origin = -16000});
    REQUIRE(complete.complete && complete.tokens == short_result.tokens && !complete.events.empty());
    REQUIRE((complete.covered == SampleRange{-16000, output_limit - 16000}));
    const auto t = complete.events.front().sample + 16000;
    const auto clipped = engine.transcribe({.pcm = short_pcm, .valid = SampleRange{0, t + 1},
                                           .requested = {t, window_size}});
    REQUIRE(clipped.tokens == complete.tokens && !clipped.events.empty());
    REQUIRE((clipped.covered == SampleRange{t, t + 1}));
    for (const auto& e : clipped.events) REQUIRE(e.sample == t);
    auto padded = engine.transcribe({zeros});
    REQUIRE(padded.covered.end <= 123);
    zeros.resize(window_size);
    auto full = engine.transcribe({zeros});
    REQUIRE(full.stop == padded.stop && full.tokens == padded.tokens);
    zeros[0] = std::numeric_limits<float>::infinity();
    expect_error<std::invalid_argument>([&] { engine.transcribe({zeros}); });
    REQUIRE(engine.transcribe({short_pcm}).tokens == complete.tokens);
}
} // namespace

int main(int argc, char** argv) try {
    if (argc == 1) {
        contract();
        wav();
    } else {
        REQUIRE(argc == 5);
        gpu(argv);
    }
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
