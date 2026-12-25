// M8.4. Experiments are isolated from the production projection defaults.
#include "decoder_fixture.hpp"
#include "ops/encoder.hpp"
#include <cublasLt.h>
#include <nlohmann/json.hpp>
#include <algorithm>
#include <array>
#include <chrono>
#include <cstring>
#include <iostream>
#include <numeric>
#include <random>

using namespace orpheus;
using namespace orpheus::ops;
using namespace orpheus::inference;
using namespace orpheus::inference::fixture;
using nlohmann::json;

#ifdef ORPHEUS_BENCH_CUTLASS
void cutlass_gelu(int id, const void* x, const void* w, void* y, cudaStream_t stream);
#endif

namespace {
using Op = EncoderGemm::Op;
using Clock = std::chrono::steady_clock;
constexpr int rows = audio_rows, width = audio_width, layers = 6;
constexpr std::size_t plane = rows*width, square = width*width, max_bytes = 32*1024*1024;
constexpr const char* names[] = {"qkv","output","expand","contract"};
constexpr Op ops_list[] = {Op::qkv, Op::output, Op::expand, Op::contract};
int in_dim(Op op) { return op == Op::contract ? 4*width : width; }
int out_dim(Op op) { return op == Op::expand ? 4*width : op == Op::qkv ? 3*width : width; }
double elapsed(Clock::time_point t) {
    return std::chrono::duration<double,std::milli>(Clock::now()-t).count();
}
void lt(cublasStatus_t status) {
    if (status != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error(std::string("cuBLASLt: ")+cublasGetStatusString(status));
}

template<class T, auto Destroy>
struct Handle {
    T value{};
    Handle() = default;
    Handle(const Handle&) = delete;
    ~Handle() { if (value) Destroy(value); }
};

struct Plan {
    Handle<cublasLtMatmulDesc_t,cublasLtMatmulDescDestroy> desc;
    Handle<cublasLtMatrixLayout_t,cublasLtMatrixLayoutDestroy> a, b, c;
    Plan(Op op, bool gelu) {
        const int k = in_dim(op), n = out_dim(op);
        lt(cublasLtMatmulDescCreate(&desc.value,CUBLAS_COMPUTE_32F,CUDA_R_32F));
        const auto trans = CUBLAS_OP_T;
        lt(cublasLtMatmulDescSetAttribute(desc.value,CUBLASLT_MATMUL_DESC_TRANSA,&trans,sizeof(trans)));
        if (gelu) {
            const auto ep = CUBLASLT_EPILOGUE_GELU;
            lt(cublasLtMatmulDescSetAttribute(desc.value,CUBLASLT_MATMUL_DESC_EPILOGUE,&ep,sizeof(ep)));
        }
        // Same column-major interpretation as Linear::project.
        lt(cublasLtMatrixLayoutCreate(&a.value,CUDA_R_16BF,k,n,k));
        lt(cublasLtMatrixLayoutCreate(&b.value,CUDA_R_16BF,k,rows,k));
        lt(cublasLtMatrixLayoutCreate(&c.value,CUDA_R_16BF,n,rows,n));
    }
};

struct Candidate {
    std::string name;
    Plan* plan{};
    cublasLtMatmulHeuristicResult_t result{};
    int cutlass = -1;
    std::size_t bytes() const { return result.workspaceSize; }
    unsigned config(cublasLtMatmulAlgoConfigAttributes_t attr) const {
        unsigned v{};
        lt(cublasLtMatmulAlgoConfigGetAttribute(&result.algo,attr,&v,sizeof(v),nullptr));
        return v;
    }
    json describe() const {
        json row{{"kernel",name},{"workspace",bytes()}};
        if (plan) row.update({{"algo",config(CUBLASLT_ALGO_CONFIG_ID)},
            {"tile",config(CUBLASLT_ALGO_CONFIG_TILE_ID)},{"stages",config(CUBLASLT_ALGO_CONFIG_STAGES_ID)},
            {"swizzle",config(CUBLASLT_ALGO_CONFIG_CTA_SWIZZLING)},{"custom",config(CUBLASLT_ALGO_CONFIG_CUSTOM_OPTION)},
            {"split",config(CUBLASLT_ALGO_CONFIG_SPLITK_NUM)},
            {"reduction",config(CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME)}});
        return row;
    }
};

struct Shape {
    Op op;
    Plan plain;
    std::unique_ptr<Plan> fused;
    std::vector<Candidate> choices{{"native"}};
    DeviceBuffer<BF> captured;
    std::vector<Matrix<const BF>> weights;
    Shape(Op op, cublasLtHandle_t handle)
        : op(op), plain(op,false), captured(layers*rows*in_dim(op)) {
        auto search = [&](Plan& p, const char* prefix) {
            Handle<cublasLtMatmulPreference_t,cublasLtMatmulPreferenceDestroy> pref;
            lt(cublasLtMatmulPreferenceCreate(&pref.value));
            const std::uint32_t reductions = CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE;
            lt(cublasLtMatmulPreferenceSetAttribute(pref.value,CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK,
                                                   &reductions,sizeof(reductions)));
            for (std::uint64_t cap : {Linear::workspace_bytes,max_bytes}) {
                lt(cublasLtMatmulPreferenceSetAttribute(pref.value,CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,&cap,sizeof(cap)));
                cublasLtMatmulHeuristicResult_t results[16]{};
                int found{};
                lt(cublasLtMatmulAlgoGetHeuristic(handle,p.desc.value,p.a.value,p.b.value,p.c.value,
                    p.c.value,pref.value,16,results,&found));
                for (int i=0;i<found;++i) {
                    auto& r = results[i];
                    if (r.state != CUBLAS_STATUS_SUCCESS || r.workspaceSize > cap) continue;
                    if (std::ranges::any_of(choices,[&](auto& c){
                        return c.plan == &p && !std::memcmp(&r.algo,&c.result.algo,sizeof(r.algo));
                    })) continue;
                    choices.push_back({std::string(prefix)+std::to_string(choices.size()),&p,r});
                }
            }
        };
        search(plain,"lt-");
        if (op == Op::qkv) choices.push_back({"packed-cuBLAS"});
        if (op == Op::expand) {
            fused = std::make_unique<Plan>(op,true);
            search(*fused,"gelu-");
#ifdef ORPHEUS_BENCH_CUTLASS
            constexpr std::array tiles{"128x128","64x128","128x64"};
            for (int i=0;i<int(tiles.size());++i)
                choices.push_back({std::string("cutlass-")+tiles[i],nullptr,{},i});
#endif
        }
    }
};

// One resident experimental plan. The normal model still owns the separate
// Q/K/V tensors. Pack copies once, outside all steady-state measurements.
struct Study : EncoderGemm {
    Handle<cublasLtHandle_t,cublasLtDestroy> handle;
    DeviceBuffer<std::byte> space{max_bytes};
    DeviceBuffer<BF> packed{layers*3*square};
    std::array<std::unique_ptr<Shape>,4> cases;
    std::array<int,4> selection{};
    bool capture = false;

    Study(const Model& model, const Stream& stream) {
        lt(cublasLtCreate(&handle.value));
        for (auto op : ops_list) cases[int(op)] = std::make_unique<Shape>(op,handle.value);
        for (int i=0; i<layers; ++i) {
            const auto prefix = "encoder.blocks."+std::to_string(i)+".";
            auto get = [&](const char* key) {
                return model.tensor<BF,std::dynamic_extent,std::dynamic_extent>(prefix+key+".weight");
            };
            auto target = packed.span().subspan(i*3*square,3*square);
            std::size_t offset = 0;
            for (auto suffix : {"attn.query","attn.key","attn.value"}) {
                auto w = get(suffix);
                require(w.extent(0)==width && w.extent(1)==width,"unexpected QKV dimensions");
                check(cudaMemcpyAsync(target.data()+offset,w.data(),square*sizeof(BF),
                                      cudaMemcpyDeviceToDevice,stream.get()));
                offset += square;
            }
            cases[int(Op::qkv)]->weights.emplace_back(target,Matrix<const BF>::Shape{3*width,width});
            cases[int(Op::output)]->weights.push_back(get("attn.out"));
            cases[int(Op::expand)]->weights.push_back(get("mlp.0"));
            cases[int(Op::contract)]->weights.push_back(get("mlp.2"));
        }
        stream.synchronize();
    }

    void launch(const Shape& s, const Candidate& c, int layer, Matrix<const BF> input,
                Matrix<BF> output, const Stream& stream) {
        const auto weight = s.weights[layer];
#ifdef ORPHEUS_BENCH_CUTLASS
        if (c.cutlass >= 0) {
            cutlass_gelu(c.cutlass,input.data(),weight.data(),output.data(),stream.get());
            return;
        }
#endif
        const auto& p = *c.plan;
        const float one = 1, zero = 0;
        lt(cublasLtMatmul(handle.value,p.desc.value,&one,weight.data(),p.a.value,input.data(),p.b.value,
            &zero,output.data(),p.c.value,output.data(),p.c.value,&c.result.algo,
            space.data(),c.bytes(),stream.get()));
        if (s.op == Op::expand && c.plan != s.fused.get()) gelu(output,output,stream);
    }

    bool run(Op op, int layer, Matrix<const BF> input, Matrix<BF> output, const Stream& stream) override {
        const int index = selection[int(op)];
        if (!capture && !index) return false;
        auto& s = *cases[int(op)];
        const auto w = s.weights.at(layer);
        require(input.extent(0)==rows && input.extent(1)==in_dim(op) && output.extent(0)==rows &&
                output.extent(1)==out_dim(op) && w.extent(0)==out_dim(op) && w.extent(1)==in_dim(op) &&
                input.contiguous() && output.contiguous() && w.contiguous(),"invalid encoder GEMM shape");
        if (capture)
            check(cudaMemcpyAsync(s.captured.data()+layer*input.size(),input.data(),input.size()*sizeof(BF),
                                  cudaMemcpyDeviceToDevice,stream.get()));
        if (!index) return false;
        launch(s,s.choices.at(index),layer,input,output,stream);
        return true;
    }
};

// Run all six real layers back to back. Each sees the same native inputs,
// even for an algorithm that would change an earlier layer.
template<class T>
json compare(const std::vector<T>& actual, const std::vector<T>& expected) {
    require(actual.size()==expected.size() && !actual.empty(),"invalid audit size");
    std::size_t changed = 0;
    double peak=0, sum=0;
    for (std::size_t i=0;i<actual.size();++i) {
        const double d=std::abs(double(float(actual[i]))-float(expected[i]));
        require(std::isfinite(d),"nonfinite GEMM output");
        changed += d != 0;
        sum += d*d;
        peak = std::max(peak,d);
    }
    return {{"count",actual.size()},{"changed",changed},{"max",peak},{"rmse",std::sqrt(sum/actual.size())},
            {"exact",!std::memcmp(actual.data(),expected.data(),actual.size()*sizeof(T))}};
}

double median(std::vector<float> times) {
    std::ranges::sort(times);
    return (times[times.size()/2]+times[(times.size()-1)/2])*0.5;
}

struct Winners {
    int exact=0, plain=0, gelu=0, cutlass=0;
};

Winners screen(Study& bench, Shape& s, const Linear& linear, const Stream& stream, int repeats) {
    const int n = out_dim(s.op), k = in_dim(s.op);
    DeviceBuffer<BF> output(layers*rows*n);
    auto invoke = [&](int id) {
        for (int l=0;l<layers;++l) {
            Matrix<const BF> x(s.captured.span().subspan(l*rows*k),{rows,std::size_t(k)});
            auto dst = output.span().subspan(l*rows*n);
            Matrix<BF> y(dst,{rows,std::size_t(n)});
            if (s.choices[id].name == "packed-cuBLAS") {
                linear.project(s.weights[l],x,y);
            } else if (id) {
                bench.launch(s,s.choices[id],l,x,y,stream);
            } else if (s.op==Op::qkv) {
                // Baseline is three dense calls. Reorder only on host during audit.
                for (int i=0;i<3;++i)
                    linear.project(s.weights[l].slice<0>(i*width,width),x,
                                   Matrix<BF>(dst.subspan(i*plane),{rows,width}));
            } else {
                linear.project(s.weights[l],x,y);
                if (s.op==Op::expand) gelu(y,y,stream);
            }
        }
    };
    std::vector<BF> reference(output.size()), actual(output.size());
    invoke(0);
    output.download(actual,stream);
    stream.synchronize();
    if (s.op==Op::qkv) {
        for (int l=0;l<layers;++l)
            for (int r=0;r<rows;++r)
                for (int i=0;i<3;++i)
                    std::copy_n(actual.data()+(3*l+i)*plane+r*width,width,
                                reference.data()+((l*rows+r)*3+i)*width);
    } else reference = actual;
    // All host reads, checks and shuffling are outside the CUDA event pairs.
    const int size = int(s.choices.size());
    std::vector<int> order(size);
    std::iota(order.begin(),order.end(),0);
    std::mt19937 generator(84);
    std::vector<std::vector<float>> times(size);
    CudaEvent a,b;
    for (int r=-3;r<repeats;++r) {
        std::shuffle(order.begin(),order.end(),generator);
        for (int i: order) {
            a.record(stream);
            invoke(i);
            b.record(stream);
            const float ms=b.milliseconds_since(a);
            if (r>=0) times[i].push_back(ms);
        }
    }
    Winners best;
    for (int i=0;i<size;++i) {
        auto& c=s.choices[i];
        auto row=c.describe();
        row.update({{"op",names[int(s.op)]},{"ms",times[i]},{"index",i}});
        bool exact=true;
        if (i) {
            check(cudaMemsetAsync(output.data(),0xff,output.size()*sizeof(BF),stream.get()));
            invoke(i);
            output.download(actual,stream);
            stream.synchronize();
            auto stats=compare(actual,reference);
            exact=stats["exact"].get<bool>();
            row["diff"]=stats;
        }
        auto pick=[&](int& winner, bool force=false) {
            if ((force && !winner) || median(times[i]) < median(times[winner])) winner=i;
        };
        // The packed cuBLAS call is a control for distinguishing the effect
        // of packing from the algorithm choice, not a deployment candidate.
        if (c.name != "packed-cuBLAS" && exact) pick(best.exact);
        if (c.plan == &s.plain && exact) pick(best.plain);
        if (c.plan && c.plan==s.fused.get()) pick(best.gelu,true);
        if (c.cutlass>=0) pick(best.cutlass,true);
        std::cout << row.dump() << '\n';
    }
    std::cout << std::flush;
    return best;
}

struct Input {
    std::string id;
    std::vector<float> pcm;
    std::vector<int> prompt;
    explicit Input(const std::string& key) : id(key) {
        SafeFile f("build/m8/prefix-"+key+"-100.safetensors");
        pcm=read<float>(f,"pcm",{window_samples});
        prompt=ids(f,"prompt");
    }
    Result run(Decoder& decoder, std::span<float> readback={}, int end=10050) const {
        auto req=Request::live({},prompt,[](auto){});
        req.preview_limit=PreviewLimit{end};
        return decoder.generate_audio(req,pcm,readback);
    }
};

using Choice = std::array<int,4>;
struct Trial {
    std::string name;
    Choice ids;
};

// Repeat the two close QKV choices from the RTX 4050 screen with the
// other shapes fixed. Heuristic ordering can vary, so match the actual
// configurations and fail explicitly when this experiment is unavailable.
std::vector<Trial> paired_trials(const Study& study) {
    auto find = [&](Op op, unsigned algo, unsigned tile, unsigned stages) {
        const auto& s = *study.cases[int(op)];
        for (int i=1; i<int(s.choices.size()); ++i) {
            const auto& c = s.choices[i];
            if (c.plan == &s.plain && !c.bytes() &&
                c.config(CUBLASLT_ALGO_CONFIG_ID) == algo &&
                c.config(CUBLASLT_ALGO_CONFIG_TILE_ID) == tile &&
                c.config(CUBLASLT_ALGO_CONFIG_STAGES_ID) == stages &&
                c.config(CUBLASLT_ALGO_CONFIG_SPLITK_NUM) == 1 &&
                !c.config(CUBLASLT_ALGO_CONFIG_CTA_SWIZZLING) &&
                !c.config(CUBLASLT_ALGO_CONFIG_CUSTOM_OPTION)) return i;
        }
        throw std::runtime_error("paired cuBLASLt configuration unavailable");
    };
    Choice plain{find(Op::qkv,21,15,12),find(Op::output,21,15,12),find(Op::expand,21,15,12),0};
    auto alternate=plain, fused=plain;
    alternate[0]=find(Op::qkv,5,20,0);
    const auto& expansion=study.cases[int(Op::expand)]->choices;
    const auto tile=std::ranges::find(expansion,"cutlass-64x128",&Candidate::name);
    require(tile!=expansion.end(),"paired comparison requires CUTLASS");
    fused[2]=int(tile-expansion.begin());
    return {{"native",{}},{"plain",plain},{"alternate-qkv",alternate},{"exact",fused}};
}

void validate(Study& study, Decoder& decoder, const std::vector<Trial>& trials, const Input& in, int repeats) {
    const int size = int(trials.size());
    std::vector<Result> results(size);
    std::vector<float> baseline(plane), embedding(plane);
    for (int i=0;i<size;++i) {
        study.selection=trials[i].ids;
        auto& r=results[i];
        r=in.run(decoder,embedding);
        if (!i) baseline=embedding;
        const auto& ref=results[0];
        require(r.stop!=Stop::nonfinite && r.stop!=Stop::context,"decode failed");
        auto published=[](const Result& x) {
            auto all=parse_events(std::span(x.tokens).first(x.complete));
            std::erase_if(all,[](auto e){return e.time_ms<10000 || e.time_ms>=10050;});
            return all;
        };
        auto diff=compare(embedding,baseline);
        const bool same = r.tokens==ref.tokens && r.complete==ref.complete && r.stop==ref.stop &&
                          r.steps==ref.steps && r.scheduled==ref.scheduled;
        std::cout << json{{"stage","audit"},{"trial",trials[i].name},{"id",in.id},
            {"ids",trials[i].ids},{"embedding",diff},{"tokens_same",same},
            {"published_same",published(r)==published(ref)},{"steps",r.steps}}.dump() << '\n';
    }
    AudioProfile profile;
    for (int pass=-2;pass<repeats;++pass) {
        for (int j=0;j<size;++j) {
            const int i=(j+pass+size)%size;
            study.selection=trials[i].ids;
            auto req=Request::live({},in.prompt,[](auto){});
            req.preview_limit=PreviewLimit{10050};
            auto start=Clock::now();
            auto r=decoder.generate_audio(req,in.pcm);
            const double wall=elapsed(start);
            matching(results[i],r);
            if (pass<0) continue;
            req.profile=&profile;
            auto measured=decoder.generate_audio(req,in.pcm);
            matching(r,measured);
            std::cout << json{{"stage","timing"},{"trial",trials[i].name},{"id",in.id},
                              {"iteration",pass},{"wall",wall},{"prefill",r.prefill_ms},
                              {"blocks",profile.encoder_blocks_ms},{"scheduled",r.scheduled}}.dump() << '\n';
        }
    }
    std::cout << std::flush;
}
// Each candidate feeds its own 50 ms interval into the following prompt.
// As in M8.2 keep the audio origin fixed. Raw output remains local.
void rolling(Study& study, Decoder& decoder, const std::vector<Trial>& trials,
             const std::string& id, int offset) {
    SafeFile f("build/m82/"+id+".safetensors");
    const auto chunks=read<float>(f,"chunks",{201,808});
    Input in(id);
    const int size=int(trials.size());
    std::vector<std::vector<int>> history(size,in.prompt);
    for (int j=0;j<60;++j) {
        const int end=10050+50*j;
        std::copy_n(chunks.begin()+808*j,808,in.pcm.begin()+(end+100)*16-808);
        for (int trial=0;trial<size;++trial) {
            const int t=(j+trial+offset)%size;
            study.selection=trials[t].ids;
            in.prompt=history[t];
            const auto begin=Clock::now();
            const auto r=in.run(decoder,{},end);
            const double ms=elapsed(begin);
            require(r.stop!=Stop::nonfinite && r.stop!=Stop::context,"rolling decode failed");
            auto pos=r.tokens.begin();
            for (const auto& e:parse_events(std::span(r.tokens).first(r.complete))) {
                auto next=pos+(e.kind==WindowEvent::Kind::note_on ? 3 : 2);
                if (e.time_ms>=end-50 && e.time_ms<end)
                    history[t].insert(history[t].end(),pos,next);
                pos=next;
            }
            std::cout << json{{"stage","rolling"},{"id",id},{"end",end},{"lookahead",100},
                {"trial",trials[t].name},{"wall",ms},{"prompt_tokens",in.prompt.size()},
                {"steps",r.steps},{"scheduled",r.scheduled},{"complete",r.complete},
                {"stop",name(r.stop)},{"tokens",r.tokens}}.dump() << '\n';
        }
    }
    std::cout << std::flush;
}
} // namespace

int main(int argc,char** argv) try {
    require(argc>=5,"usage: orpheus-gemm MODEL SCREEN_REPEATS LIVE_REPEATS [--rolling|--paired] ID ...");
    int repeats=std::stoi(argv[2]), live=std::stoi(argv[3]);
    require(repeats>=3 && live>0,"invalid repeats");
    const bool paired=std::string_view(argv[4])=="--paired";
    const bool feedback=paired || std::string_view(argv[4])=="--rolling";
    const int first=feedback ? 5 : 4;
    require(argc>first,"missing fixture");
    Stream stream;
    auto model=std::make_shared<Model>(Model::load(argv[1]));
    const auto begin=Clock::now();
    Study study(*model,stream);
    const double setup=elapsed(begin);
    auto options=DecoderOptions::live_preview(device_profile());
    options.tuned_encoder = false; // Pin the original M8.3 baseline for this sweep.
    options.encoder_gemm=&study;
    Decoder decoder(model,options);
    DeviceBuffer<std::byte> workspace(Linear::workspace_bytes);
    Linear linear(stream,workspace.span());
    int driver{},runtime{};
    check(cudaDriverGetVersion(&driver));
    check(cudaRuntimeGetVersion(&runtime));
    std::cout << json{{"stage","config"},{"device",current_device().name},{"driver_api",driver},
        {"runtime",runtime},{"cublas",cublasLtGetVersion()},{"precision",precision_name(model->precision())},
        {"screen_repeats",repeats},{"live_repeats",live},{"setup_ms",setup},
        {"packed_bytes",study.packed.size()*sizeof(BF)},{"source",argv[first]}}.dump() << std::endl;
    Input calibration(argv[first]);
    study.capture=true;
    calibration.run(decoder);
    study.capture=false;
    std::array<Winners,4> winners;
    for (auto op:ops_list) winners[int(op)]=screen(study,*study.cases[int(op)],linear,stream,repeats);
    Choice exact{}, plain{};
    for (int i=0;i<4;++i) {
        exact[i]=winners[i].exact;
        plain[i]=winners[i].plain;
    }
    std::vector<Trial> trials{{"native",{}},{"exact",exact},{"plain",plain},
                              {"qkv",{plain[0],0,0,0}}};
    if (winners[2].gelu) trials.push_back({"lt-gelu",{0,0,winners[2].gelu,0}});
    if (winners[2].cutlass) trials.push_back({"cutlass",{0,0,winners[2].cutlass,0}});
    if (paired) trials=paired_trials(study);
    for (int i=first;i<argc;++i) validate(study,decoder,trials,Input(argv[i]),live);
    if (feedback) {
        if (!paired) std::erase_if(trials,[](const Trial& t) {
            return t.name!="native" && t.name!="exact" && t.name!="lt-gelu";
        });
        for (int i=first;i<argc;++i) rolling(study,decoder,trials,argv[i],i-first);
    }
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
