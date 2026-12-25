// M8.1 and M8.3. Raw JSONL can include local continuations, keep under build/.
#include "decoder_fixture.hpp"
#include "ops/encoder.hpp"
#include <nlohmann/json.hpp>
#include <algorithm>
#include <chrono>
#include <cstring>
#include <iostream>
#include <random>

using namespace orpheus;
using namespace orpheus::inference;
using namespace orpheus::inference::fixture;
using namespace orpheus::ops;
using nlohmann::json;
namespace {
constexpr int width = 768, plane = 1500*width;
struct Trial {
    const char* name;
    MultiRow mode;
};
constexpr Trial trials[] = {{"reference",MultiRow::reference}, {"simt",MultiRow::simt},
                            {"tensor",MultiRow::tensor}, {"compensated",MultiRow::compensated},
                            {"ordered",MultiRow::ordered}};
constexpr int count = int(std::size(trials));

template<class T>
json compare(const std::vector<T>& actual, const std::vector<T>& expected) {
    require(actual.size() == expected.size(), "shape mismatch");
    int changed = 0;
    double square = 0, high = 0;
    for (std::size_t j = 0; j < actual.size(); ++j) {
        const double diff = std::abs(double(float(actual[j])) - float(expected[j]));
        require(std::isfinite(diff), "nonfinite result");
        changed += diff != 0;
        square += diff*diff;
        high = std::max(diff, high);
    }
    return {{"changed",changed},{"count",actual.size()},{"max",high},{"rmse",std::sqrt(square/actual.size())}};
}

void isolated(const std::string& id, int n, int samples) {
    SafeFile ref("build/m6/review/" + id + ".safetensors");
    Stream stream;
    DeviceBuffer<BF> q(plane), k(plane), v(plane), keys(plane), values(plane), out(n*width);
    auto put = [&](const char* key, DeviceBuffer<BF>& target) {
        auto input = read<BF>(ref,key,{1500,width});
        target.upload(input,stream);
        stream.synchronize();
        return Matrix<const BF>(target.span(),{1500,width});
    };
    auto query = put("query",q).slice<0>(0,n);
    auto expected = read<BF>(ref,"attention",{1500,width});
    expected.resize(n*width);
    Cache<BF> kc(keys.span(),{12,1500,64}), vc(values.span(),{12,1500,64});
    write_kv(put("key",k),put("value",v),kc,vc,stream);
    Matrix<BF> result(out.span(),{std::size_t(n),width});
    std::array<std::vector<BF>,count> outputs;
    CudaEvent a,b;
    for (int r = -2; r < samples; ++r) {
        for (int j = 0; j < count; ++j) {
            const int i = (j+r+count)%count;
            a.record(stream);
            attention(Attention::cross,query,kc,vc,result,stream,nullptr,{},{},Rounding::standard,trials[i].mode);
            b.record(stream);
            const auto ms = b.milliseconds_since(a);
            if (r == -2 || r == samples-1) {
                std::vector<BF> actual(n*width);
                out.download(actual,stream);
                stream.synchronize();
                if (r == -2) outputs[i] = std::move(actual);
                else require(!compare(actual,outputs[i]).at("changed").get<int>(), "unstable attention");
            }
            if (r >= 0) {
                json row{{"id",id},{"rows",n},{"kernel",trials[i].name},{"ms",ms},{"iteration",r}};
                if (!r) {
                    row["native"] = compare(outputs[i],outputs[0]);
                    row["aria"] = compare(outputs[i],expected);
                }
                std::cout << row.dump() << std::endl;
            }
        }
    }
}

// M8.3. Independent CPU audit of roughly sixteen evenly spaced causal rows
// in each captured layer. Check every head and channel on those rows.
template<std::size_t N>
std::array<json, N> audit_rows(std::span<const BF> packed, const std::array<std::vector<BF>,N>& outputs) {
    const int n = int(packed.size()/(3*width));
    std::array<double,N> square{}, high{};
    std::array<int,N> over{};
    int checked = 0;
    std::vector<double> scores(n);
    for (int row = n-1; row >= 0; row -= (n+15)/16) {
        for (int h = 0; h < width; h += 64) {
            const auto* query = packed.data()+row*3*width+h;
            for (int j = 0; j <= row; ++j) {
                const auto* key = packed.data()+j*3*width+width+h;
                double dot = 0;
                for (int d = 0; d < 64; ++d) dot += double(float(query[d])) * float(key[d]);
                scores[j] = dot / 8;
            }
            const double peak = *std::max_element(scores.begin(),scores.begin()+row+1);
            double total = 0, sum[64]{};
            for (int j = 0; j <= row; ++j) {
                const auto* v = packed.data()+j*3*width+2*width+h;
                const double w = std::exp(scores[j]-peak);
                total += w;
                for (int d = 0; d < 64; ++d) sum[d] += w * float(v[d]);
            }
            for (int d = 0; d < 64; ++d) {
                const double exact = sum[d]/total;
                ++checked;
                for (std::size_t i = 0; i < N; ++i) {
                    const double err = std::abs(float(outputs[i][row*width+h+d])-exact);
                    require(std::isfinite(err), "nonfinite attention error");
                    square[i] += err*err;
                    high[i] = std::max(high[i],err);
                    over[i] += err > 1e-5 + 0.004*std::abs(exact);
                }
            }
        }
    }
    std::array<json,N> stats;
    for (std::size_t i = 0; i < N; ++i)
        stats[i] = {{"count",checked},{"over",over[i]},{"square",square[i]},{"max",high[i]}};
    return stats;
}

// Use the real packed projection stride and the full cache head stride.
// Capture inputs once on the reference trajectory, then hold them fixed.
void causal(const json& source, std::span<const BF> inputs, int samples) {
    constexpr Trial kernels[] = {{"reference", MultiRow::reference}, {"ordered", MultiRow::ordered},
                                 {"tensor", MultiRow::tensor}, {"compensated", MultiRow::compensated}};
    constexpr int modes = int(std::size(kernels));
    const auto n = inputs.size() / (3*width);
    Stream stream;
    DeviceBuffer<BF> projection(inputs.size()), k(capacity*width), v(capacity*width), out(n*width);
    projection.upload(inputs, stream);
    Matrix<const BF> qkv(projection.span(), {n,3*width});
    auto cache = [](DeviceBuffer<BF>& b) { return Cache<BF>(b.span(), {12,capacity,64}); };
    auto kc = cache(k).slice<1>(0,n), vc = cache(v).slice<1>(0,n);
    write_kv(qkv.slice<1>(width,width),qkv.slice<1>(2*width,width),kc,vc,stream);
    Matrix<BF> result(out.span(), {n,width});
    std::array<std::vector<BF>,modes> outputs;
    std::array<json,modes> audit;
    CudaEvent start, stop;
    const int launches = n <= 128 ? 16 : n <= 600 ? 4 : 1;
    for (int r = -3; r < samples; ++r) {
        if (samples == 1 && !r) audit = audit_rows(inputs,outputs);
        for (int j = 0; j < modes; ++j) {
            const auto i = (j+r+modes)%modes;
            start.record(stream);
            for (int step = 0; step < launches; ++step)
                attention(Attention::causal,qkv.slice<1>(0,width),kc,vc,result,stream,
                          nullptr,{},{},Rounding::standard,kernels[i].mode);
            stop.record(stream);
            const auto ms = stop.milliseconds_since(start)/launches;
            if (r == -3 || r == samples-1) {
                std::vector<BF> actual(out.size());
                out.download(actual,stream);
                stream.synchronize();
                if (r < 0) outputs[i] = std::move(actual);
                else require(!std::memcmp(actual.data(),outputs[i].data(),actual.size()*sizeof(BF)),
                             "unstable causal attention");
            }
            if (r < 0) continue;
            auto row = source;
            row.update({{"rows",n},{"kernel",kernels[i].name},{"ms",ms},
                        {"launches",launches},{"iteration",r}});
            if (!r) {
                row["native"] = compare(outputs[i],outputs[0]);
                if (samples == 1) row["fp64"] = audit[i];
                if (kernels[i].mode == MultiRow::ordered)
                    require(!std::memcmp(outputs[i].data(),outputs[0].data(),n*width*sizeof(BF)),
                            "ordered causal output changed");
            }
            std::cout << row.dump() << '\n';
        }
    }
}

void prompts(const char* path, int samples, char** first, char** last) {
    if (std::string_view(path) == "shapes") {
        std::mt19937 rng(83);
        std::vector<BF> input(capacity*3*width);
        for (auto& x : input) x = BF(float(int(rng()%193)-96)/64.f);
        for (int n : {2,16,64,128,256,475,512,548,1024,2048,4096})
            causal({{"id","synthetic"}}, std::span(input).first(n*3*width), samples);
        return;
    }
    auto model = std::make_shared<Model>(Model::load(path));
    Decoder decoder(model, {.audio_input=true,.encoder_attention=MultiRow::compensated,
                            .prompt_cross=MultiRow::compensated});
    constexpr int layers = 6;
    for (auto it = first; it != last; ++it) {
        const std::string id(*it);
        SafeFile file("build/m8/prefix-" + id + "-100.safetensors");
        const auto prompt = ids(file,"prompt");
        const auto pcm = read<float>(file,"pcm",{window_samples});
        std::vector<float> embedding(plane);
        auto req = Request::bulk({},prompt);
        req.budget = 1;
        const auto ref = decoder.generate_audio(req,pcm,embedding);
        const auto size = prompt.size()*3*width;
        std::vector<BF> rows(layers*size);
        Trace trace{.prompt_qkv=rows};
        req.encoder = embedding;
        matching(ref,decoder.generate(req,&trace));
        for (int layer = 0; layer < layers; ++layer)
            causal({{"id",id},{"layer",layer},{"precision",precision_name(model->precision())}},
                   std::span(rows).subspan(layer*size,size), samples);
    }
}

void windows(const char* path, int samples, char** first, char** last, bool normal) {
    auto model = std::make_shared<Model>(Model::load(path));
    const std::string precision = precision_name(model->precision());
    std::array<std::unique_ptr<Decoder>,count> decoders;
    for (int i = 0; i < count; ++i) {
        const auto mode = trials[i].mode;
        decoders[i] = std::make_unique<Decoder>(model,DecoderOptions{
            .audio_input = true,.encoder_attention = mode,.prompt_cross = mode});
    }
    for (auto it = first; it != last; ++it) {
        const std::string id(*it);
        const bool prefix = id.starts_with("prefix-");
        const bool labeled = id.find_first_not_of("0123456789") == std::string::npos;
        SafeFile data((prefix ? "build/m8/" : "build/m6/") + id + ".safetensors");
        auto pcm = read<float>(data,"pcm",{window_samples});
        std::vector<int> prompt;
        if (prefix) prompt = ids(data,"prompt");
        else {
            SafeFile trace((labeled ? "build/m56/all/" : "build/m4/")+precision+"-"+id+".safetensors");
            prompt = ids(trace,"prompt");
        }
        std::vector<WindowEvent> snapshot;
        auto req = prefix ? Request::live({},prompt,[&](std::span<const WindowEvent> events){
            snapshot.assign(events.begin(),events.end());
        }) : Request::bulk({},prompt,Workload::offline);
        if (prefix && !normal) req.budget = 16;
        std::array<Result,count> answers;
        std::vector<float> native(plane), current(plane);
        for (int r = samples > 1 ? -2 : 0; r < samples; ++r) {
            for (int j = 0; j < count; ++j) {
                const int i = (j + (r < 0 ? 0 : r)) % count;
                const bool audit = samples == 1;
                snapshot.clear();
                const auto begin = std::chrono::steady_clock::now();
                auto answer = decoders[i]->generate_audio(req,pcm,audit ? std::span(current) : std::span<float>{});
                const auto ms = std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-begin).count();
                if (prefix) require(snapshot == parse_events(std::span(answer.tokens).first(answer.complete)),
                                    "preview mismatch");
                if (audit || r == -2) answers[i] = answer;
                else matching(answers[i],answer);
                if (r < 0) continue;
                json row{{"id",id},{"precision",precision},{"kernel",trials[i].name},{"prompt",prompt.size()},
                         {"iteration",r},{"steps",answer.steps},{"scheduled",answer.scheduled},
                         {"stop",name(answer.stop)},{"complete",answer.complete}};
                if (audit) {
                    if (i == 0) native = current;
                    row["embedding"] = compare(current,native);
                } else {
                    row["wall"] = ms;
                    row["first"] = answer.prefill_ms;
                    row["decode"] = answer.decode_ms;
                }
                if (!r) row["tokens"] = answer.tokens;
                std::cout << row.dump() << std::endl;
            }
        }
    }
}
} // namespace

int main(int argc, char** argv) try {
    require(argc >= 4,"usage: orpheus-tiled kernel|MODEL SAMPLES [--normal] ID ... or causal SAMPLES shapes|MODEL [ID ...]");
    const int n = std::stoi(argv[2]);
    require(n > 0, "positive sample count expected");
    if (std::string_view(argv[1]) == "causal") {
        require(argc > 4 || std::string_view(argv[3]) == "shapes", "missing prompt IDs");
        prompts(argv[3],n,argv+4,argv+argc);
    } else if (std::string_view(argv[1]) == "kernel") {
        for (int i = 3; i < argc; ++i)
            for (int rows : {1500,475}) isolated(argv[i],rows,n);
    } else {
        const bool normal = std::string_view(argv[3]) == "--normal";
        require(!normal || argc > 4, "missing prefix fixtures");
        windows(argv[1],n,argv+3+int(normal),argv+argc,normal);
    }
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
