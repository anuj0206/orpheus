#include "check.hpp"
#include "model/model.hpp"
#include <cstring>
#include <iostream>

int main(int argc, char** argv) try {
    using namespace orpheus;
    REQUIRE(argc == 3);
    const auto model = Model::load(argv[1]);
    REQUIRE(std::string(argv[2]) == precision_name(model.precision()));
    REQUIRE(model.device() == device_profile().ordinal);
    SafeFile input(argv[1]);
    REQUIRE(model.index().bytes == model.payload().size());
    REQUIRE(input.index().bytes - model.payload().size() ==
            (30 * 768 * 768 + 3419 * 768 + 6 * 12 * 768 * 768 + 3 * (512 + 768) * 768) * 2);
    int converted = 0;
    std::vector<std::byte> expected, result;
    for (const auto& [name, entry] : input.index().tensors) {
        expected.resize(entry.spec.bytes());
        input.read(entry.offset, expected);
        const auto& gpu = model.index().tensors.at(name);
        REQUIRE(gpu.spec.shape == entry.spec.shape);
        REQUIRE(gpu.offset % 256 == 0);
        if (gpu.spec.type != entry.spec.type) {
            REQUIRE(entry.spec.type == DType::f32 && gpu.spec.type == DType::bf16);
            REQUIRE(name.starts_with("decoder.") || (name.starts_with("encoder.") &&
                    name.ends_with(".weight") && entry.spec.shape.size() >= 2));
            ++converted;
            for (std::size_t i = 0; i < expected.size(); i += 4) {
                float x;
                std::memcpy(&x, expected.data() + i, sizeof(x));
                const auto rounded = __float2bfloat16_rn(x);
                std::memcpy(expected.data() + i/2, &rounded, 2);
            }
            expected.resize(gpu.spec.bytes());
        }
        result.resize(expected.size());
        check(cudaMemcpy(result.data(), model.payload().data() + model.index().tensors.at(name).offset,
                         result.size(), cudaMemcpyDeviceToHost));
        if (expected != result) throw std::runtime_error("GPU copy mismatch: " + name);
    }

    REQUIRE(converted == 69);
    const std::string weight = "decoder.blocks.0.attn.combined_qkv.weight";
    const auto position = model.tensor<float, 4096, 768>("decoder.positional_embedding");
    REQUIRE(position.stride(0) == 768);
    expect_error<std::invalid_argument>([&] { model.tensor<float, 768, 4096>("decoder.positional_embedding"); });
    expect_error<std::invalid_argument>([&] { model.tensor<float, 2304, 768>(weight); });
    if (model.precision() == Precision::int8) {
        for (const auto& item : weight_plan()) {
            if (!item.project) continue;
            const auto q = model.projection(item.name);
            REQUIRE(q.scales.extent(0) == q.weights.extent(0));
            REQUIRE(q.scales.extent(1) * group_size == q.weights.extent(1));
            const auto* ptr = reinterpret_cast<const std::byte*>(q.scales.data());
            REQUIRE(ptr == model.payload().data() + model.index().tensors.at(scale_name(item.name)).offset);
        }
    } else {
        const auto qkv = model.tensor<__nv_bfloat16, 2304, 768>(weight);
        REQUIRE(qkv.stride(0) == 768);
        expect_error<std::invalid_argument>([&] { model.projection(weight); });
    }
    std::cout << model.index().tensors.size() << " tensors verified, " << model.payload().size()
              << " bytes identical after GPU round trip\n";
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
