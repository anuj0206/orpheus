#include "model/safetensors.hpp"
#include "core/size.hpp"

#include <algorithm>
#include <bit>
#include <cstdint>
#include <stdexcept>
#include <unordered_set>
#include <nlohmann/json.hpp>

namespace orpheus {
namespace {
using Json = nlohmann::json;
using Event = Json::parse_event_t;
static_assert(std::endian::native == std::endian::little && sizeof(std::size_t) == 8);

void require(bool ok, const std::string& message) {
    if (!ok) throw std::runtime_error("safetensors: " + message);
}

std::size_t number(const Json& value) {
    require(value.is_number_unsigned(), "expected a nonnegative integer");
    return value.get<std::size_t>();
}

// Adapted from the neural audio engine. Reject duplicate keys before the DOM
// can silently replace a tensor, metadata value or descriptor field.
Json parse_header(const std::string& header) {
    require(header.starts_with('{') && header.find('\0') == std::string::npos,
            "invalid header text");
    std::vector<std::unordered_set<std::string>> keys;
    return Json::parse(header, [&](int depth, Event event, Json& value) {
        require(depth <= 3, "unexpected nesting");
        if (event == Event::object_start) keys.emplace_back();
        if (event == Event::key)
            require(keys.back().insert(value.get<std::string>()).second, "duplicate key");
        if (event == Event::object_end) keys.pop_back();
        return true;
    });
}

DType parse_type(const std::string& name) {
    for (auto type : {DType::f32, DType::bf16, DType::i8})
        if (name == type_name(type)) return type;
    throw std::runtime_error("safetensors: unsupported dtype " + name);
}
} // namespace

const char* type_name(DType type) {
    switch (type) {
    case DType::f32: return "F32";
    case DType::bf16: return "BF16";
    case DType::i8: return "I8";
    }
    throw std::invalid_argument("unknown dtype");
}

std::size_t TensorSpec::bytes() const {
    std::size_t size = type == DType::f32 ? 4 : type == DType::bf16 ? 2 : 1;
    for (auto n : shape) {
        require(n > 0, "empty dimension");
        size = checked_mul(size, n);
    }
    return size;
}

void Index::append(const std::string& name, TensorSpec spec) {
    const auto next = checked_add(bytes, spec.bytes());
    require(tensors.emplace(name, TensorEntry{std::move(spec), bytes}).second,
            "duplicate tensor " + name);
    bytes = next;
}

SafeFile::SafeFile(const std::filesystem::path& path)
    : file_(path, std::ios::binary | std::ios::ate) {
    if (!file_) throw std::runtime_error("cannot open " + path.string());
    const std::streamoff length = file_.tellg();
    require(length >= 8, "missing header length");
    file_.exceptions(std::ios::badbit | std::ios::failbit);
    file_.seekg(0);
    std::uint64_t size{};
    file_.read(reinterpret_cast<char*>(&size), sizeof(size));
    require(size <= 1'048'576 && size <= static_cast<std::size_t>(length - 8),
            "invalid model header length");
    payload_ = 8 + size;
    index_.bytes = static_cast<std::size_t>(length) - payload_;
    std::string header(size, '\0');
    file_.read(header.data(), size);
    std::vector<std::pair<std::size_t, std::size_t>> ranges;
    try {
        const auto json = parse_header(header);
        for (const auto& [name, entry] : json.items()) {
            if (name == "__metadata__") {
                require(entry.is_object(), "expected metadata dictionary");
                index_.metadata = entry.get<decltype(index_.metadata)>();
                continue;
            }
            const auto& dims = entry.at("shape");
            const auto& offsets = entry.at("data_offsets");
            require(dims.is_array() && offsets.is_array() && offsets.size() == 2,
                    "invalid descriptor for " + name);
            TensorSpec spec{parse_type(entry.at("dtype").get<std::string>()), {}};
            for (const auto& dim : dims) spec.shape.push_back(number(dim));
            const auto begin = number(offsets[0]), end = number(offsets[1]);
            require(begin <= end && end <= index_.bytes && end - begin == spec.bytes(),
                    "invalid byte range for " + name);
            ranges.emplace_back(begin, end);
            index_.tensors.emplace(name, TensorEntry{std::move(spec), begin});
        }
    } catch (const Json::exception& e) {
        throw std::runtime_error(std::string("safetensors: invalid header: ") + e.what());
    }
    std::sort(ranges.begin(), ranges.end());
    std::size_t cursor = 0;
    for (const auto& [begin, end] : ranges) {
        require(begin == cursor, "gap or overlap in tensor data");
        cursor = end;
    }
    require(cursor == index_.bytes, "trailing payload");
}

void SafeFile::read(std::size_t offset, std::span<std::byte> destination) {
    require(offset <= index_.bytes && destination.size() <= index_.bytes - offset,
            "read exceeds payload");
    file_.seekg(static_cast<std::streamoff>(payload_ + offset));
    file_.read(reinterpret_cast<char*>(destination.data()), destination.size());
}

void write_header(std::ostream& output, const Index& index) {
    Json header;
    header["__metadata__"] = index.metadata;
    for (const auto& [name, tensor] : index.tensors) {
        header[name] = {{"dtype", type_name(tensor.spec.type)}, {"shape", tensor.spec.shape},
                        {"data_offsets", {tensor.offset, tensor.offset + tensor.spec.bytes()}}};
    }
    auto text = header.dump();
    while (text.size() % 8) text.push_back(' ');
    const std::uint64_t size = text.size();
    output.write(reinterpret_cast<const char*>(&size), sizeof(size));
    output.write(text.data(), size);
}
} // namespace orpheus
