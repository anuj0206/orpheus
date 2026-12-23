#include "model/convert.hpp"

#include <algorithm>
#include <bit>
#include <cfenv>
#include <cmath>
#include <stdexcept>

namespace orpheus {
namespace fs = std::filesystem;

void quantize(std::span<const float> values, std::span<std::int8_t> quantized,
              std::span<float> scales) {
    if (values.size() != quantized.size() || values.size() % group_size ||
        scales.size() != values.size() / group_size)
        throw std::invalid_argument("invalid quantization group sizes");
    if (std::fegetround() != FE_TONEAREST)
        throw std::runtime_error("INT8 conversion requires round-to-nearest-even");
    for (std::size_t i = 0; i < values.size(); i += group_size) {
        float peak = 1e-12f;
        for (float x : values.subspan(i, group_size)) {
            if (!std::isfinite(x)) throw std::runtime_error("nonfinite projection weight");
            peak = std::max(peak, std::abs(x));
        }
        // Match torch's CUDA division by a scalar (FP32 reciprocal multiply).
        const float scale = peak * (1.0f / 127.0f);
        scales[i / group_size] = scale;
        for (std::size_t j = i; j < i + group_size; ++j) {
            const auto rounded = std::nearbyint(values[j] / scale);
            quantized[j] = static_cast<std::int8_t>(std::clamp(rounded, -127.f, 127.f));
        }
    }
}

std::uint16_t bf16_bits(float value) {
    if (!std::isfinite(value)) throw std::runtime_error("nonfinite BF16 input");
    const auto bits = std::bit_cast<std::uint32_t>(value);
    // At a tie only an odd retained mantissa rounds up.
    const auto rounded = (bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16;
    if ((rounded & 0x7f80u) == 0x7f80u) throw std::overflow_error("BF16 weight overflow");
    return static_cast<std::uint16_t>(rounded);
}

namespace {
template<class T>
void write(std::ostream& out, const std::vector<T>& data) {
    out.write(reinterpret_cast<const char*>(data.data()), data.size() * sizeof(T));
}

void prepare(SafeFile& file, const Index& source, const Index& target, std::ostream& out) {
    write_header(out, target);
    const auto start = out.tellp();
    for (const auto& item : weight_plan()) {
        std::vector<float> values(item.shape_fp32.bytes() / sizeof(float));
        auto remaining = std::as_writable_bytes(std::span(values));
        for (const auto& name : item.inputs) {
            const auto& input = source.tensors.at(name);
            const auto n = input.spec.bytes();
            file.read(input.offset, remaining.first(n));
            remaining = remaining.subspan(n);
        }
        const auto& entry = target.tensors.at(item.name);
        if (!remaining.empty() || out.tellp() - start != static_cast<std::streamoff>(entry.offset))
            throw std::logic_error("conversion layout mismatch for " + item.name);
        switch (entry.spec.type) {
        case DType::f32:
            for (float x : values)
                if (!std::isfinite(x)) throw std::runtime_error("nonfinite weight " + item.name);
            write(out, values);
            break;
        case DType::i8: {
            std::vector<std::int8_t> q(values.size());
            std::vector<float> scales(values.size() / group_size);
            quantize(values, q, scales);
            write(out, q);
            write(out, scales);
            break;
        }
        case DType::bf16: {
            std::vector<std::uint16_t> packed(values.size());
            std::transform(values.begin(), values.end(), packed.begin(), bf16_bits);
            write(out, packed);
            break;
        }
        }
    }
    if (out.tellp() - start != static_cast<std::streamoff>(target.bytes))
        throw std::logic_error("prepared payload size mismatch");
}
} // namespace

void convert(const fs::path& source, const fs::path& output, Precision precision) {
    if (fs::exists(output)) throw std::runtime_error("output already exists: " + output.string());
    SafeFile input(source);
    const auto normalized = normalized_source(input.index());
    const auto directory = fs::path(output).concat(".partial");
    const auto temporary = directory / "weights";
    if (!fs::create_directory(directory))
        throw std::runtime_error("conversion in progress or stale .partial directory");
    try {
        std::ofstream out;
        out.exceptions(std::ios::badbit | std::ios::failbit);
        out.open(temporary, std::ios::binary);
        prepare(input, normalized, prepared_schema(precision), out);
        out.close();
        fs::rename(temporary, output);
    } catch (...) {
        std::error_code ignored;
        fs::remove(temporary, ignored);
        fs::remove(directory, ignored);
        throw;
    }
    fs::remove(directory);
}
} // namespace orpheus
