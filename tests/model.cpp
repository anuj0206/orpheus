#include "check.hpp"
#include "model/model.hpp"
#include <iostream>

int main(int argc, char** argv) try {
    using namespace orpheus;
    REQUIRE(argc == 3);
    const auto model = Model::load(argv[1]);
    REQUIRE(std::string(argv[2]) == precision_name(model.precision()));
    REQUIRE(model.device() == device_profile().ordinal);
    SafeFile input(argv[1]);
    REQUIRE(input.index().bytes == model.payload().size());
    std::vector<std::byte> expected, result;
    for (const auto& [name, entry] : input.index().tensors) {
        expected.resize(entry.spec.bytes());
        result.resize(expected.size());
        input.read(entry.offset, expected);
        check(cudaMemcpy(result.data(), model.payload().data() + model.index().tensors.at(name).offset,
                         result.size(), cudaMemcpyDeviceToHost));
        if (expected != result) throw std::runtime_error("GPU copy mismatch: " + name);
    }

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
            REQUIRE(ptr == model.payload().data() + input.index().tensors.at(scale_name(item.name)).offset);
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
