// M8.1. Raw JSONL includes local continuations, keep under build/.
#include "decoder_fixture.hpp"
#include "ops/encoder.hpp"
#include <nlohmann/json.hpp>
#include <algorithm>
#include <chrono>
#include <iostream>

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
    require(argc >= 4,"usage: orpheus-tiled kernel|MODEL SAMPLES [--normal] ID ... (one sample audits embeddings)");
    const int n = std::stoi(argv[2]);
    require(n > 0, "positive sample count expected");
    if (std::string_view(argv[1]) == "kernel") {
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
