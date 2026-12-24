// Numerical probes, never used for timing. All tensor dumps stay local.
#include "decoder_fixture.hpp"
#include "ops/encoder.hpp"
#include <fstream>
#include <iostream>

using namespace orpheus;
using namespace orpheus::ops;
using namespace orpheus::inference::fixture;
namespace fs = std::filesystem;

namespace {
constexpr std::size_t plane = audio_rows * audio_width;

template<class T>
void compare(const std::string& id, std::string_view stage, std::span<const T> actual,
             const std::vector<T>& expected) {
    require(actual.size() == expected.size(), "shape mismatch");
    double high = 0, square = 0;
    std::size_t changed = 0;
    for (std::size_t i = 0; i < actual.size(); ++i) {
        const double error = std::abs(double(float(actual[i])) - float(expected[i]));
        require(std::isfinite(error), "nonfinite numerical probe");
        high = std::max(high, error);
        square += error * error;
        changed += error != 0;
    }
    std::cout << id << ',' << stage << ',' << changed << ',' << actual.size() << ','
              << high << ',' << std::sqrt(square / actual.size()) << '\n';
}

void save(const fs::path& path, std::span<const float> data) {
    std::ofstream file(path, std::ios::binary);
    file.exceptions(std::ios::failbit | std::ios::badbit);
    file.write(reinterpret_cast<const char*>(data.data()), data.size_bytes());
    file.close();
}

void isolate(const std::string& key, SafeFile& ref, const Stream& stream) {
    DeviceBuffer<BF> q(plane), k(plane), v(plane), keys(plane), values(plane), out(plane);
    auto upload = [&](const char* name, DeviceBuffer<BF>& device) {
        const auto data = read<BF>(ref, name, {audio_rows, audio_width});
        device.upload(data, stream);
        stream.synchronize();
        return Matrix<const BF>(device.span(), {audio_rows, audio_width});
    };
    const auto query = upload("query", q), key_rows = upload("key", k), value_rows = upload("value", v);
    const auto expected = read<BF>(ref, "attention", {audio_rows, audio_width});
    Cache<BF> kc(keys.span(), {12, audio_rows, 64}), vc(values.span(), {12, audio_rows, 64});
    write_kv(key_rows, value_rows, kc, vc, stream);
    for (auto mode : {Rounding::standard, Rounding::encoder_128}) {
        attention(Attention::cross, query, kc, vc, Matrix<BF>(out.span(), {audio_rows, audio_width}),
                  stream, nullptr, {}, {}, mode);
        std::vector<BF> host(plane);
        out.download(host, stream);
        stream.synchronize();
        compare<BF>(key, mode == Rounding::standard ? "attention" : "attention128", host, expected);
    }
}
} // namespace

int main(int argc, char** argv) try {
    require(argc >= 5, "usage: orpheus-encoder-review MODEL PCM_DIR REFERENCE_DIR ID ...");
    const auto model = Model::load(argv[1]);
    Stream stream;
    Frontend frontend(stream);
    Encoder encoder(model);
    ScratchArena scratch(Linear::workspace_bytes + std::max(frontend.scratch_bytes(), Encoder::scratch_bytes));
    Linear linear(stream, scratch.reserve<std::byte>(Linear::workspace_bytes, 256));
    DeviceBuffer<float> features(feature_count), output(plane);
    Matrix<float> mel(features.span(), {frames, bands}), embeddings(output.span(), {audio_rows, audio_width});
    auto rewind = [&] {
        scratch.rewind();
        scratch.reserve<std::byte>(Linear::workspace_bytes, 256);
    };
    const fs::path root(argv[3]);
    std::cout << "id,stage,changed,count,max_abs,rmse\n";
    for (int j = 4; j < argc; ++j) {
        const std::string key(argv[j]);
        require(!key.empty() && key.find_first_not_of("0123456789") == std::string::npos, "invalid ID");
        SafeFile samples(fs::path(argv[2]) / (key + ".safetensors"));
        SafeFile ref(root / (key + ".safetensors"));
        const auto pcm = read<float>(samples, "pcm", {window_samples});
        const auto expected = read<float>(ref, "encoder", {audio_rows, audio_width});
        auto record = [&](std::string_view stage, std::span<const float> x) {
            if (stage == "mel") compare(key, stage, x, read<float>(ref, "mel", {frames, bands}));
            if (stage == "position") {
                compare(key, stage, x, read<float>(ref, "position", {audio_rows, audio_width}));
                save(root / (key + "-position.f32"), x);
            }
        };
        isolate(key, ref, stream);
        rewind();
        frontend.run(pcm, mel, linear, scratch, record);
        for (int flags = 0; flags < 4; ++flags) {
            const EncoderProbe probe{bool(flags & 1), bool(flags & 2)};
            const char* name = std::array{"native", "reverse", "welford", "both"}[flags];
            rewind();
            encoder.run(mel, embeddings, linear, scratch, stream, flags ? AudioTrace{} : AudioTrace(record), probe);
            std::vector<float> host(plane);
            output.download(host, stream);
            stream.synchronize();
            compare<float>(key, name, host, expected);
            save(root / (key + "-" + name + ".f32"), host);
        }
    }
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
