#include "ops.hpp"
#include "core/scratch_arena.hpp"
#include "ops/decoder.hpp"

#include <array>
#include <cmath>
#include <iostream>
#include <vector>

namespace {
using namespace orpheus;
using namespace orpheus::ops;
constexpr std::size_t rows = 439;
constexpr int warmup = 10;
constexpr int samples = 101;

struct Tolerance { float absolute, relative; };
constexpr Tolerance exact{0, 0}, norm_tol{1e-5f, 1e-4f}, bf_tol{1e-4f, .008f},
                    gemv_tol{1e-4f, .004f};

struct Checks {
    SafeFile file;
    bool measure;
    Stream stream;
    Event start, end;
    ScratchArena arena{96 * 1024 * 1024};
    Linear linear{stream, arena.reserve<std::byte>(Linear::workspace_bytes, 256)};

    Checks(const char* fixture, bool timing) : file(fixture), measure(timing) {}

    template<class T>
    Matrix<T> matrix(std::size_t n, std::size_t width) {
        return Matrix<T>(arena.reserve<T>(n * width, 256), {n, width});
    }

    template<class T>
    std::vector<T> host(const std::string& name) {
        const auto& entry = file.index().tensors.at(name);
        const DType type = std::is_same_v<T, BF> ? DType::bf16 : DType::f32;
        if (entry.spec.type != type) throw std::runtime_error("fixture dtype: " + name);
        std::vector<T> values(entry.spec.bytes() / sizeof(T));
        file.read(entry.offset, std::as_writable_bytes(std::span(values)));
        return values;
    }

    template<class T>
    Matrix<T> input(const std::string& name) {
        const auto& dims = file.index().tensors.at(name).spec.shape;
        if (dims.size() != 2) throw std::runtime_error("expected matrix " + name);
        auto values = host<T>(name);
        auto result = matrix<T>(dims[0], dims[1]);
        check(cudaMemcpyAsync(result.data(), values.data(), values.size() * sizeof(T),
                              cudaMemcpyHostToDevice, stream.get()));
        stream.synchronize();
        return result;
    }

    template<class T, class F>
    void run(const std::string& label, const std::string& expected, Matrix<T> out, Tolerance tol, F op) {
        const auto& spec = file.index().tensors.at(expected).spec;
        // Single-token checks use the last query of the corresponding prefill.
        if (!out.contiguous() || spec.shape.size() != 2 || out.extent(1) != spec.shape[1] ||
            (out.extent(0) != spec.shape[0] && out.extent(0) != 1))
            throw std::runtime_error("fixture shape: " + expected);
        std::vector<float> ref;
        if (spec.type == DType::bf16) {
            const auto bf = host<BF>(expected);
            ref.assign(bf.end() - out.size(), bf.end());
        } else {
            ref = host<float>(expected);
            ref.erase(ref.begin(), ref.end() - out.size());
        }

        // Synchronizing after every tiny launch makes Windows driver scheduling
        // visible in the measurement. Amortize across repeated identical work.
        const int repeats = out.size() <= 4096 ? 32 : 4;
        std::array<float, samples> times{};
        if (measure) {
            for (int i = 0; i < warmup; ++i) op();
            for (float& t : times) {
                start.record(stream);
                for (int i = 0; i < repeats; ++i) op();
                end.record(stream);
                t = end.milliseconds_since(start) / repeats;
            }
            std::sort(times.begin(), times.end());
        } else {
            op();
        }

        std::vector<T> actual(out.size());
        check(cudaMemcpyAsync(actual.data(), out.data(), out.size() * sizeof(T),
                              cudaMemcpyDeviceToHost, stream.get()));
        stream.synchronize();
        float max_abs = 0;
        double sum_sq = 0;
        std::size_t bad = 0, first = 0;
        for (std::size_t i = 0; i < actual.size(); ++i) {
            const float diff = std::abs(float(actual[i]) - ref[i]);
            if (!std::isfinite(diff) || diff > tol.absolute + tol.relative * std::abs(ref[i])) {
                if (bad == 0) first = i;
                ++bad;
            }
            max_abs = std::max(diff, max_abs);
            sum_sq += double(diff) * diff;
        }
        if (bad) {
            std::cerr << label << ": " << bad << " errors, max abs " << max_abs
                      << ", first at " << first << " expected " << ref[first]
                      << " got " << float(actual[first]) << '\n';
            throw std::runtime_error("reference comparison failed");
        }
        std::cout << R"({"op":")" << label << R"(","rows":)" << out.extent(0)
                  << R"(,"width":)" << out.extent(1) << R"(,"max_abs":)" << max_abs
                  << R"(,"rmse":)" << std::sqrt(sum_sq / actual.size());
        if (measure)
            std::cout << R"(,"repeats":)" << repeats
                      << R"(,"gpu_p50_ms":)" << times[samples / 2]
                      << R"(,"gpu_p95_ms":)" << times[samples * 95 / 100];
        std::cout << "}\n";
    }
};

void pointwise(Checks& c, const Model& model) {
    const auto ids = c.host<float>("ids");
    if (ids.size() != rows) throw std::runtime_error("wrong prompt length");
    std::vector<int> tokens;
    for (float id : ids) {
        if (!(id >= 0 && id < 3419 && std::trunc(id) == id))
            throw std::runtime_error("invalid token in reference prompt");
        tokens.push_back(static_cast<int>(id));
    }
    DeviceBuffer<int> input(rows);
    input.upload(tokens, c.stream);
    auto y = c.matrix<float>(rows, 768);
    auto table = model.tensor<float,3419,768>("decoder.token_embedding.weight");
    auto pos = model.tensor<float,4096,768>("decoder.positional_embedding");
    TensorView<const int,rows> prompt(input.span());
    auto x = c.input<float>("embed");
    auto add = c.input<BF>("self");
    auto norm = c.input<float>("norm");
    auto w = model.tensor<float,768>("decoder.blocks.0.attn_ln.weight");
    auto b = model.tensor<float,768>("decoder.blocks.0.attn_ln.bias");
    auto cast = c.matrix<BF>(rows, 768);
    auto mlp = c.input<BF>("mlp");
    auto activated = c.matrix<BF>(rows, 3072);
    for (auto n : {rows, std::size_t{1}}) {
        const auto i = rows - n;
        auto dst = y.slice<0>(i,n);
        auto bf = cast.slice<0>(i,n);
        auto acts = activated.slice<0>(i,n);
        c.run("embed", "embed", dst, exact,
              [&] { embed(prompt.slice<0>(i,n), i, table, pos, dst, c.stream); });
        c.run("residual", "residual", dst, exact,
              [&] { residual(x.slice<0>(i,n), add.slice<0>(i,n), dst, c.stream); });
        c.run("layer_norm", "norm", dst, norm_tol,
              [&] { layer_norm(x.slice<0>(i,n), w, b, dst, c.stream); });
        c.run("to_bf16", "cast", bf, exact,
              [&] { to_bf16(norm.slice<0>(i,n), bf, c.stream); });
        c.run("gelu", "gelu", acts, bf_tol,
              [&] { gelu(mlp.slice<0>(i,n), acts, c.stream); });
    }
}

void projections(Checks& c, const Model& model) {
    auto x = c.input<float>("norm").slice<0>(rows-1, 1);
    auto cast = c.input<BF>("cast");
    auto activated = c.input<BF>("gelu").slice<0>(rows-1, 1);
    auto tmp = c.matrix<BF>(1, 3072);
    for (const auto& item : weight_plan()) {
        if (!item.project) continue;
        const auto name = std::string(precision_name(model.precision())) + "." +
                          item.name.substr(0, item.name.rfind('.'));
        auto y = tmp.slice<1>(0, item.shape_fp32.shape[0]);
        const bool down = item.shape_fp32.shape[1] == 3072;
        if (model.precision() == Precision::int8) {
            const auto p = model.projection(item.name);
            c.run(name, name, y, gemv_tol, [&] {
                if (down) gemv(p, activated, y, c.stream);
                else gemv(p, x, y, c.stream);
            });
        } else {
            const auto w = model.tensor<BF, std::dynamic_extent, std::dynamic_extent>(item.name);
            const auto row = down ? activated : cast.slice<0>(rows-1, 1);
            c.run(name, name, y, bf_tol, [&] { c.linear.project(w, row, y); });
        }
    }
    if (model.precision() != Precision::int8) return;
    const auto temp = c.arena.reserve<BF>(3072 * 768, 256);
    auto outputs = c.arena.reserve<BF>(rows * 3072, 256);
    auto gelu_input = c.input<BF>("gelu");
    auto prefill = [&](std::string label, const std::string& suffix, Matrix<BF> input) {
        const auto packed = model.projection("decoder.blocks.0." + suffix + ".weight");
        const auto width = packed.weights.extent(0);
        Matrix<BF> unpacked(temp, {width, input.extent(1)});
        Matrix<BF> result(outputs, {rows, width});
        if (label == "qkv")
            c.run("unpack_qkv", "unpacked", unpacked, exact, [&] { unpack(packed, unpacked, c.stream); });
        else
            unpack(packed, unpacked, c.stream);
        c.run("prefill_" + label, label, result, bf_tol,
              [&] { c.linear.project(unpacked, input, result); });
        c.run("unpack_prefill_" + label, label, result, bf_tol, [&] {
            unpack(packed, unpacked, c.stream);
            c.linear.project(unpacked, input, result);
        });
    };
    prefill("qkv", "attn.combined_qkv", cast);
    prefill("mlp", "mlp.0", cast);
    prefill("down", "mlp.2", gelu_input);

    auto audio = c.input<BF>("encoder");
    auto cross_key = model.tensor<float,768,768>("decoder.blocks.0.cross_attn.key.weight");
    Matrix<BF> wk(temp, {768,768});
    to_bf16(cross_key, wk, c.stream);
    auto key = c.matrix<BF>(1500,768);
    c.run("cross_key", "cross_k", key, bf_tol, [&] { c.linear.project(wk, audio, key); });
    auto head = model.tensor<float,3419,768>("decoder.output.weight");
    auto weight = c.matrix<BF>(3419,768);
    to_bf16(head, weight, c.stream);
    auto logits = c.matrix<BF>(1,3419);
    auto last = cast.slice<0>(rows-1,1);
    c.run("vocab", "vocab", logits, bf_tol, [&] { c.linear.project(weight, last, logits); });
    c.run("cast_vocab", "vocab", logits, bf_tol, [&] {
        to_bf16(head, weight, c.stream);
        c.linear.project(weight, last, logits);
    });
}

void attentions(Checks& c) {
    const auto qkv = c.input<BF>("qkv");
    const auto q = qkv.slice<1>(0, 768);
    const auto k = qkv.slice<1>(768, 768);
    const auto v = qkv.slice<1>(1536, 768);
    auto y = c.matrix<BF>(rows, 768);
    auto kv = c.arena.reserve<BF>(2 * 12 * 1500 * 64, 256);
    Cache<BF> one_key(kv, {12, 1, 64}), one_value(kv.subspan(768), {12, 1, 64});
    auto last = Matrix<BF>(kv, {24, 64});
    c.run("write_kv_last", "kv_last", last, exact, [&] {
        write_kv(k.slice<0>(rows-1, 1), v.slice<0>(rows-1, 1), one_key, one_value, c.stream);
    });
    auto keys = Cache<BF>(kv, {12, rows, 64});
    auto values = Cache<BF>(kv.subspan(768 * rows), {12, rows, 64});
    auto both = Matrix<BF>(kv, {24, rows * 64});
    c.run("write_kv", "kv", both, exact, [&] { write_kv(k, v, keys, values, c.stream); });
    auto check_attention = [&](Attention kind, const std::string& ref, Matrix<const BF> queries) {
        for (auto n : {rows, std::size_t{1}}) {
            const auto part = queries.slice<0>(rows - n,n);
            auto dest = y.slice<0>(rows - n,n);
            c.run(ref, ref, dest, bf_tol,
                  [&] { attention(kind, part, keys, values, dest, c.stream); });
        }
    };
    check_attention(Attention::causal, "self", q);
    keys = Cache<BF>(kv, {12, 1500, 64});
    values = Cache<BF>(kv.subspan(768 * 1500), {12, 1500, 64});
    write_kv(c.input<BF>("cross_k"), c.input<BF>("cross_v"), keys, values, c.stream);
    check_attention(Attention::cross, "cross", c.input<BF>("cross_q"));
}
} // namespace

void run_ops(const char* int8, const char* bf16, const char* fixture, bool measure) {
    Checks c(fixture, measure);
    int driver{}, runtime{};
    check(cudaDriverGetVersion(&driver));
    check(cudaRuntimeGetVersion(&runtime));
    std::cout << R"({"benchmark":"ops","gpu":")" << current_device().name
              << R"(","driver_api":)" << driver << R"(,"runtime":)" << runtime
              << R"(,"warmup":)" << (measure ? warmup : 0)
              << R"(,"samples":)" << (measure ? samples : 0) << "}\n";
    {
        const auto model = Model::load(int8);
        if (model.precision() != Precision::int8) throw std::invalid_argument("expected INT8 first");
        pointwise(c, model);
        projections(c, model);
        attentions(c);
    }
    const auto reference = Model::load(bf16);
    if (reference.precision() != Precision::bf16) throw std::invalid_argument("expected BF16 second");
    projections(c, reference);
}
