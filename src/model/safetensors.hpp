#pragma once

#include <cstddef>
#include <filesystem>
#include <fstream>
#include <map>
#include <span>
#include <string>
#include <vector>

namespace orpheus {
enum class DType { f32, bf16, i8 };
const char* type_name(DType type);

struct TensorSpec {
    DType type;
    std::vector<std::size_t> shape;
    std::size_t bytes() const;
    bool operator==(const TensorSpec&) const = default;
};

struct TensorEntry {
    TensorSpec spec;
    std::size_t offset;  // Bytes from start of payload.
};

struct Index {
    std::map<std::string, std::string> metadata;
    std::map<std::string, TensorEntry> tensors;
    std::size_t bytes{};
    void append(const std::string& name, TensorSpec spec);
};

// The model uses only nonempty F32, BF16 and I8 tensors.
class SafeFile {
public:
    explicit SafeFile(const std::filesystem::path& path);
    const Index& index() const noexcept { return index_; }
    void read(std::size_t offset, std::span<std::byte> destination);

private:
    std::ifstream file_;
    std::size_t payload_{};
    Index index_;
};

void write_header(std::ostream& output, const Index& index);
} // namespace orpheus
