#include "check.hpp"
#include "inference/decoder.hpp"
#include "runtime/graph.hpp"
#include <iostream>
#include <limits>

using namespace orpheus;
using namespace orpheus::inference;
using namespace orpheus::ops;

int main() try {
    DeviceProfile device{};
    device.properties.major = 8;
    device.properties.minor = 9;
    constexpr char laptop[] = "NVIDIA GeForce RTX 4050 Laptop GPU";
    std::copy_n(laptop, sizeof(laptop), device.properties.name);
    DecoderOptions config;
    REQUIRE(config.encoder_attention == MultiRow::reference && config.prompt_cross == MultiRow::reference);
    REQUIRE(config.prompt_self == MultiRow::reference);
    REQUIRE(!config.tuned_encoder);
    auto check_audio = [&](MultiRow expected, MultiRow live_self) {
        const auto options = DecoderOptions::offline_window(device);
        REQUIRE(options.audio_input && options.encoder_attention == expected && options.prompt_cross == expected);
        REQUIRE(options.prompt_self == expected);
        REQUIRE(!options.tuned_encoder);
        const auto preview = DecoderOptions::live_preview(device);
        const auto kernel = device.native_bf16() ? MultiRow::compensated : MultiRow::reference;
        REQUIRE(preview.audio_input && preview.encoder_attention == kernel && preview.prompt_cross == kernel);
        REQUIRE(preview.prompt_self == live_self);
        REQUIRE(preview.tuned_encoder == (live_self == MultiRow::compensated));
    };
    check_audio(MultiRow::ordered, MultiRow::compensated);
    REQUIRE(config.selection == SelectionMath::aria);
    config.step_rounding = Rounding::encoder_128;
    expect_error<std::invalid_argument>([&] { config.resolve_attention(device); });
    config.step_rounding = Rounding::standard;
    const auto measured = config.resolve_attention(device);
    REQUIRE(measured.cross.math == AttentionMath::ordered);
    REQUIRE(measured.scratch_floats() == 12 * capacity);
    for (int i = 0; i < graph_capacities.size(); ++i)
        REQUIRE((measured.self[i].math == AttentionMath::ordered) == (i >= 1));
    config.attention = AttentionPlan{};
    REQUIRE(config.resolve_attention(device).scratch_floats() == 0);
    config.attention.reset();
    config.layout = GraphLayout::single;
    REQUIRE(config.resolve_attention(device).scratch_floats() == 0);
    config.layout = GraphLayout::bucketed;
    config.replay = GraphReplay::bounded;
    REQUIRE(config.resolve_attention(device).scratch_floats() == 0);
    config.replay = GraphReplay::single;
    config.preparation = GraphPreparation::disabled;
    REQUIRE(config.resolve_attention(device).scratch_floats() == 0);
    config.preparation = GraphPreparation::full;
    device.properties.minor = 6;
    check_audio(MultiRow::reference, MultiRow::reference);
    REQUIRE(config.resolve_attention(device).scratch_floats() == 0);
    device.properties.minor = 9;
    device.properties.name[0] = 'X';
    check_audio(MultiRow::reference, MultiRow::reference);
    REQUIRE(config.resolve_attention(device).scratch_floats() == 0);
    device.properties.major = 7;
    check_audio(MultiRow::reference, MultiRow::reference);

    const Request raw{};
    REQUIRE(raw.poll == 1 && !raw.guard_repetition);
    const auto bulk = Request::bulk({}, {});
    REQUIRE(bulk.poll == 4 && bulk.guard_repetition && !bulk.on_preview);
    const auto live = Request::live({}, {}, [](std::span<const WindowEvent>) {});
    REQUIRE(live.poll == 4 && live.guard_repetition && live.on_preview);
    expect_error<std::invalid_argument>([] { Request::live({}, {}, {}); });
    for (auto [workload, interval] : {std::pair{Workload::diagnostic, 1}, {Workload::interactive, 4},
                                      {Workload::delayed, 8}, {Workload::offline, 16}}) {
        const auto request = Request::bulk({}, {}, workload);
        REQUIRE(request.poll == interval && request.guard_repetition && !request.on_preview);
    }
    expect_error<std::invalid_argument>([] { poll_interval(static_cast<Workload>(-1)); });

    Stream stream;
    DeviceBuffer<BF> logits(vocabulary);
    DeviceBuffer<State> state(1);
    // Match Decoder::Impl's bounded replay lifetime. Allocate graph state
    // up front, before the first decoder kernel runs on this stream.
    DeviceBuffer<int> iterations(1);
    DeviceBuffer<int> ids(capacity);
    std::vector<int> initial(capacity, -7), actual(capacity);
    std::vector<BF> scores(vocabulary);
    auto run = [&](int prompt, int budget, std::initializer_list<std::pair<int, float>> peaks,
                   int expected, Stop stop, float floor = -30.f,
                   std::optional<SelectionMath> math = std::nullopt) {
        std::fill(scores.begin(), scores.end(), BF(floor));
        for (auto [i, value] : peaks) scores[i] = value;
        REQUIRE((math ? choose_cpu(scores, *math) : choose_cpu(scores)) == expected);
        auto cpu = start(prompt, budget);
        auto tokens = initial;
        state.upload({&cpu, 1}, stream);
        ids.upload(initial, stream);
        logits.upload(scores, stream);
        stream.synchronize();
        for (int i = 0; i < 8; ++i) {
            advance_cpu(cpu, tokens, expected);
            Matrix<const BF> matrix(logits.span(), {1, vocabulary});
            if (math) select(matrix, state.data(), ids.data(), stream, nullptr, *math);
            else select(matrix, state.data(), ids.data(), stream);
        }
        State result{};
        state.download({&result, 1}, stream);
        ids.download(actual, stream);
        stream.synchronize();
        REQUIRE(cpu.stop == stop && result.stop == stop);
        REQUIRE(result.length == cpu.length && result.steps == cpu.steps && result.last == cpu.last);
        REQUIRE(result.position == -1 && tokens == actual);
        return result;
    };
    run(1, 8, {{1, 10.f}, {256, 10.f}}, 1, Stop::eos);
    run(1, 1, {{389, 10.f}, {390, 10.25f}}, 389, Stop::budget);
    run(1, 1, {{392, 9.9f}, {393, 10.f}, {391, 9.8f}, {394, 9.9f}}, 393, Stop::budget);
    run(1, 1, {{410, 10.f}, {411, 9.9f}, {412, 9.9f}}, 411, Stop::budget);
    // Equal peaks with a diffuse tail exercise tree order, FMA and both together.
    run(1, 1, {{404, 0.f}, {405, 0.f}}, 405, Stop::budget, -14.f, SelectionMath::fused);
    run(1, 1, {{409, 0.f}, {410, 0.f}}, 410, Stop::budget, -15.f, SelectionMath::fused);
    run(1, 1, {{1976, 0.f}, {1977, 0.f}}, 1977, Stop::budget, -14.f, SelectionMath::fused);
    run(1, 1, {{409, 0.f}, {410, 0.f}}, 409, Stop::budget, -15.f);
    run(1, 1, {{1976, 0.f}, {1977, 0.f}}, 1977, Stop::budget, -14.f);
    run(1, 1, {{404, 0.f}, {405, 0.f}}, 404, Stop::budget, -100.f, SelectionMath::fused);
    run(1, 1, {{404, 0.f}, {405, 0.f}}, 405, Stop::budget, -100.f);
    run(1, 1, {{3418, 10.f}}, 3418, Stop::window);
    run(4, 1, {{2417, 10.f}}, 2417, Stop::budget);
    REQUIRE(run(4, 1, {{2418, 10.f}}, 2418, Stop::window).length == 4);
    run(1, 8, {{16, std::numeric_limits<float>::quiet_NaN()}}, -1, Stop::nonfinite);
    run(1, 8, {{3418, std::numeric_limits<float>::infinity()}}, -1, Stop::nonfinite);
    REQUIRE(run(4094, 8, {{390, 10.f}}, 390, Stop::context).length == 4095);
    expect_error<std::invalid_argument>([] { start(4095, 1); });
    expect_error<std::invalid_argument>([] { start(0, 1); });
    expect_error<std::invalid_argument>([] { start(1, 0); });

    // Exercise the loop guard independently of the transformer. An empty
    // body deliberately leaves all token counters unchanged.
    {
        Graph stalled, decoding;
        auto control = [&](cudaGraphConditionalHandle handle, bool reset) {
            loop_condition(handle, reset, iterations.data(), state.data(), 128, stream);
        };
        stalled.capture_while(stream, control, [] {});
        decoding.capture_while(stream, control, [&] {
            select(Matrix<const BF>(logits.span(), {1, vocabulary}), state.data(), ids.data(), stream);
        });
        auto check_loop = [&](Graph& graph, State input, int count, Stop stop, int token) {
            std::fill(scores.begin(), scores.end(), BF(-30.f));
            if (token < 0) scores[0] = std::numeric_limits<float>::quiet_NaN();
            else scores[token] = 20.f;
            logits.upload(scores, stream);
            state.upload({&input, 1}, stream);
            // Every launch must reset the counter, even with a stale value.
            check(cudaMemsetAsync(iterations.data(), 0xff, sizeof(int), stream.get()));
            graph.launch(stream);
            State result{};
            int passes{};
            iterations.download({&passes, 1}, stream);
            state.download({&result, 1}, stream);
            stream.synchronize();
            REQUIRE(passes == count && result.stop == stop);
            REQUIRE(result.steps == (&graph == &stalled || token < 0 ? 0 : count));
        };
        check_loop(stalled, start(1, 100), 4, Stop::running, 390);
        check_loop(decoding, start(1, 100), 1, Stop::eos, 1);
        check_loop(decoding, start(1, 100), 1, Stop::nonfinite, -1);
        check_loop(decoding, start(1, 100), 4, Stop::running, 390);
        check_loop(decoding, start(1, 2), 2, Stop::budget, 390);
        check_loop(decoding, start(128, 100), 1, Stop::running, 390);
        check_loop(decoding, start(129, 100), 0, Stop::running, 390);
        auto stopped = start(1, 100);
        stopped.stop = Stop::cancelled;
        check_loop(decoding, stopped, 0, Stop::cancelled, 390);
    }

    // Queue beyond the stop so the GPU must preserve the state and suffix.
    // The supplied expected stop and count are independent of the host policy.
    auto replay = [&](std::vector<int> choices, int prompt, bool guard,
                      Stop stop, int steps, int suspect) {
        State cpu = start(prompt, int(choices.size()), guard), gpu{};
        auto expected = initial;
        std::fill_n(expected.begin(), prompt, 389); // history cannot count toward a run
        DeviceBuffer<int> forced(choices.size());
        state.upload({&cpu, 1}, stream);
        ids.upload(expected, stream);
        forced.upload(choices, stream);
        stream.synchronize();
        for (int token : choices) {
            advance_cpu(cpu, expected, token);
            select(Matrix<const BF>(logits.span(), {1, vocabulary}), state.data(), ids.data(),
                   stream, forced.data());
        }
        state.download({&gpu, 1}, stream);
        ids.download(actual, stream);
        stream.synchronize();
        REQUIRE(cpu.stop == stop && gpu.stop == stop && gpu.position == -1);
        REQUIRE(cpu.steps == steps && gpu.steps == steps && gpu.last == choices[steps - 1]);
        REQUIRE(gpu.length == cpu.length && gpu.suspect == suspect && cpu.suspect == suspect);
        REQUIRE(actual == expected);
    };
    replay(std::vector<int>(16, 389), 8, true, Stop::repetition, 8, 8);
    replay(std::vector<int>(16, 389), 8, false, Stop::budget, 16, 0);
    auto pedals = [](int spacing) {
        std::vector<int> sequence{193, 428, 405};
        for (int i = 0; i < 20; ++i) {
            sequence.push_back(390 - i % 2);
            sequence.push_back(430 + spacing * i);
        }
        sequence.push_back(1);
        return sequence;
    };
    replay(pedals(0), 1, true, Stop::repetition, 35, 32);
    replay(pedals(16), 1, true, Stop::repetition, 35, 32);
    replay(pedals(17), 1, true, Stop::eos, 44, 0);
    replay(pedals(0), 1, false, Stop::eos, 44, 0);
    auto mixed = pedals(10);
    mixed.insert(mixed.begin() + 23, {321, 528}); // a real ending breaks the run
    replay(mixed, 1, true, Stop::eos, 46, 0);
    replay({193, 428, 405, 321, 2418, 390, 1}, 4, true, Stop::window, 5, 0);
    REQUIRE(actual[6] == 405 && actual[8] == -7);

    // A queued write after a stop must leave even an unwritten slot unchanged.
    DeviceBuffer<BF> cache(2 * 768 * capacity), source(768);
    Cache<BF> keys(cache.span(), {12, capacity, 64});
    Cache<BF> values(cache.span().subspan(768 * capacity), {12, capacity, 64});
    Matrix<BF> x(source.span(), {1, 768});
    std::vector<BF> ones(768, BF(1.f));
    source.upload(ones, stream);
    check(cudaMemsetAsync(cache.data(), 0, cache.span().size_bytes(), stream.get()));
    int final = capacity - 1;
    DeviceBuffer<int> index(1);
    index.upload({&final, 1}, stream);
    write_kv(x, x, keys, values, stream, index.data());
    check(cudaMemsetAsync(source.data(), 0, source.span().size_bytes(), stream.get()));
    write_kv(x, x, keys, values, stream, &state.data()->position);
    std::vector<BF> host(cache.size());
    cache.download(host, stream);
    stream.synchronize();
    for (std::size_t i = 0; i < host.size(); ++i)
        REQUIRE(float(host[i]) == (i / 64 % capacity == capacity - 1 ? 1.f : 0.f));
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
