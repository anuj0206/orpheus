#include "model/schema.hpp"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string_view>

namespace orpheus {
namespace {
using Shape = std::vector<std::size_t>;

std::vector<WeightPlan> make_plan() {
    std::vector<WeightPlan> result;
    auto add = [&](const std::string& name, Shape shape, bool project = false) {
        result.push_back({name, {name}, {DType::f32, std::move(shape)}, project});
    };
    auto norm = [&](const std::string& stem) {
        add(stem + ".weight", {768});
        add(stem + ".bias", {768});
    };
    auto qkv = [&](const std::string& stem) {
        for (auto part : {"query", "key", "value"}) add(stem + part + ".weight", {768, 768});
    };
    add("encoder.conv1.weight", {768, 512, 3});
    add("encoder.conv1.bias", {768});
    add("encoder.conv2.weight", {768, 768, 3});
    add("encoder.conv2.bias", {768});
    add("encoder.positional_embedding", {1500, 768});
    norm("encoder.ln_post");
    add("decoder.positional_embedding", {4096, 768});
    add("decoder.token_embedding.weight", {3419, 768});
    add("decoder.output.weight", {3419, 768});
    norm("decoder.ln");
    for (bool decoder : {false, true}) {
        for (int i = 0; i < 6; ++i) {
            const auto base = (decoder ? "decoder.blocks." : "encoder.blocks.") +
                              std::to_string(i) + ".";
            const auto attn = base + "attn.";
            norm(base + "attn_ln");
            if (decoder) {
                result.push_back({attn + "combined_qkv.weight",
                    {attn + "query.weight", attn + "key.weight", attn + "value.weight"},
                    {DType::f32, {2304, 768}}, true});
                norm(base + "cross_attn_ln");
                qkv(base + "cross_attn.");
                add(base + "cross_attn.out.weight", {768, 768});
            } else {
                qkv(attn);
            }
            add(attn + "out.weight", {768, 768});
            norm(base + "mlp_ln");
            add(base + "mlp.0.weight", {3072, 768}, decoder);
            add(base + "mlp.2.weight", {768, 3072}, decoder);
        }
    }
    return result;
}

void match(const Index& actual, const Index& expected) {
    for (const auto& [name, tensor] : expected.tensors) {
        const auto it = actual.tensors.find(name);
        if (it == actual.tensors.end()) throw std::runtime_error("missing tensor " + name);
        if (it->second.spec != tensor.spec)
            throw std::runtime_error("wrong shape or dtype for " + name);
    }
    if (actual.tensors.size() != expected.tensors.size())
        throw std::runtime_error("unexpected tensors in model");
}
} // namespace

const char* precision_name(Precision precision) {
    return precision == Precision::int8 ? "int8" : "bf16";
}

const std::vector<WeightPlan>& weight_plan() {
    static const auto plan = make_plan();
    return plan;
}

std::string scale_name(const std::string& weight) {
    return weight.substr(0, weight.rfind('.')) + ".scales";
}

Index source_schema() {
    Index source;
    for (const auto& item : weight_plan()) {
        auto spec = item.shape_fp32;
        spec.shape[0] /= item.inputs.size();
        for (const auto& key : item.inputs) source.append(key, spec);
    }
    return source;
}

Index normalized_source(const Index& source) {
    constexpr std::string_view prefix = "_orig_mod.";
    Index result;
    result.bytes = source.bytes;
    for (const auto& [key, tensor] : source.tensors) {
        const auto name = key.starts_with(prefix) ? key.substr(prefix.size()) : key;
        if (!result.tensors.emplace(name, tensor).second)
            throw std::runtime_error("collision after prefix removal: " + name);
    }
    match(result, source_schema());
    return result;
}

Index prepared_schema(Precision precision) {
    const bool quantized = precision == Precision::int8;
    Index out;
    out.metadata = {{"orpheus_version", "1"}, {"architecture", "aria-amt/piano-medium-double-1.0"},
                    {"layout", "row-major"}, {"precision", precision_name(precision)},
                    {"quantization", quantized ? "symmetric-int8" : "none"},
                    {"group_size", quantized ? std::to_string(group_size) : "0"}};
    for (const auto& item : weight_plan()) {
        auto spec = item.shape_fp32;
        if (item.project) spec.type = quantized ? DType::i8 : DType::bf16;
        out.append(item.name, spec);
        if (spec.type == DType::i8)
            out.append(scale_name(item.name), {DType::f32, {spec.shape[0], spec.shape[1] / group_size}});
    }
    return out;
}

Precision validate_prepared(const Index& index) {
    if (!index.metadata.contains("orpheus_version"))
        throw std::runtime_error("expected prepared weights, run orpheus-convert on the Aria checkpoint");
    const auto mode = index.metadata.find("precision");
    if (mode == index.metadata.end() || (mode->second != "int8" && mode->second != "bf16"))
        throw std::runtime_error("missing or unsupported precision");
    const auto precision = mode->second == "int8" ? Precision::int8 : Precision::bf16;
    const auto expected = prepared_schema(precision);
    for (const auto& [key, value] : expected.metadata) {
        if (!index.metadata.contains(key) || index.metadata.at(key) != value)
            throw std::runtime_error("incompatible Orpheus metadata: " + key);
    }
    match(index, expected);
    return precision;
}

void validate_payload(const Index& index, std::span<const std::byte> bytes) {
    if (bytes.size() != index.bytes) throw std::invalid_argument("incomplete model data");
    for (const auto& [name, entry] : index.tensors) {
        const auto size = entry.spec.bytes();
        if (entry.offset > bytes.size() || size > bytes.size() - entry.offset)
            throw std::runtime_error("truncated tensor " + name);
        const auto region = bytes.subspan(entry.offset, size);
        const auto scale = name.ends_with(".scales");
        switch (entry.spec.type) {
        case DType::f32:
            for (std::size_t i = 0; i < size; i += 4) {
                float x;
                std::memcpy(&x, region.data() + i, sizeof(x));
                if (!std::isfinite(x) || (scale && x <= 0))
                    throw std::runtime_error("invalid float or scale in " + name);
            }
            break;
        case DType::bf16:
            for (std::size_t i = 0; i < size; i += 2) {
                std::uint16_t bits;
                std::memcpy(&bits, region.data() + i, sizeof(bits));
                if ((bits & 0x7f80u) == 0x7f80u)
                    throw std::runtime_error("nonfinite BF16 in " + name);
            }
            break;
        case DType::i8:
            for (auto value : region)
                if (value == std::byte{0x80})
                    throw std::runtime_error("INT8 value outside symmetric range in " + name);
            break;
        }
    }
}
} // namespace orpheus
