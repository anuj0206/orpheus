#include "../check.hpp"
#include "model/convert.hpp"

#include <array>
#include <bit>
#include <iostream>
#include <limits>

using namespace orpheus;
namespace {
void malformed(const std::string& header, std::size_t bytes) {
    const auto path = "bad-format.safetensors";
    REQUIRE(!std::filesystem::exists(path));
    std::ofstream file(path, std::ios::binary);
    const std::uint64_t length = header.size();
    file.write(reinterpret_cast<const char*>(&length), 8);
    file << header << std::string(bytes, 'x');
    file.close();
    REQUIRE(file.good());
    expect_error<std::runtime_error>([&] { SafeFile invalid(path); });
    std::filesystem::remove(path);
}

void test_format() {
    const std::string tensor = R"({"dtype":"F32","shape":[1],"data_offsets":[0,4]})";
    malformed("", 0);
    malformed("{", 0);
    malformed("{}" + std::string(1'048'575, ' '), 0); // one byte above the header limit
    malformed(std::string("{}\0", 3), 0);
    malformed(R"({"x":{"dtype":"F32","shape":[0],"data_offsets":[0,0]}})", 0);
    malformed(R"({"x":{"dtype":"F16","shape":[2],"data_offsets":[0,4]}})", 4);
    malformed(R"({"x":{"dtype":"I8","shape":[1],"data_offsets":[2,1]}})", 2);
    malformed("{\"x\":" + tensor + "}", 3);
    malformed("{\"x\":" + tensor + "}", 5);
    malformed("{\"x\":" + tensor + ",\"x\":" + tensor + "}", 4);
    malformed("{\"x\":" + tensor + ",\"y\":" + tensor + "}", 8);
    malformed(R"({"x":{"dtype":"I8","shape":[1],"data_offsets":[1,2]}})", 2);
    malformed(R"({"x":{"dtype":"I8","shape":[-1],"data_offsets":[0,1]}})", 1);
    malformed(R"({"x":{"dtype":"F32","shape":[4611686018427387904],"data_offsets":[0,4]}})", 4);
    malformed(R"({"__metadata__":{"precision":1}})", 0);
    malformed(R"({"x":{"dtype":"BF16","dtype":"I8","shape":[1],"data_offsets":[0,1]}})", 1);
}

void test_round_trip() {
    // File order differs from map order. A reader must use the stored offsets.
    const auto path = "test-format-round-trip.safetensors";
    REQUIRE(!std::filesystem::exists(path));
    Index index;
    index.metadata["purpose"] = "test";
    index.append("z", {DType::i8, {2}});
    index.append("a", {DType::bf16, {1, 2}});
    {
        std::ofstream out(path, std::ios::binary);
        write_header(out, index);
        out.write("ABCDEF", 6);
        out.close();
        REQUIRE(out.good());
    }
    {
        SafeFile input(path);
        REQUIRE(input.index().metadata == index.metadata && input.index().bytes == 6);
        const auto& entry = input.index().tensors.at("a");
        REQUIRE(entry.spec == index.tensors.at("a").spec && entry.offset == 2);
        std::array<char, 4> actual{};
        input.read(entry.offset, std::as_writable_bytes(std::span(actual)));
        REQUIRE((actual == std::array{'C', 'D', 'E', 'F'}));
        expect_error<std::runtime_error>([&] {
            input.read(3, std::as_writable_bytes(std::span(actual)));
        });
        expect_error<std::runtime_error>([&] { input.read(std::dynamic_extent, {}); });
    }
    REQUIRE(std::filesystem::remove(path));
}

void test_schema() {
    auto source = source_schema();
    REQUIRE(source.tensors.size() == 168);
    REQUIRE(normalized_source(source).bytes == source.bytes);
    Index prefixed;
    for (const auto& [name, entry] : source.tensors)
        prefixed.append("_orig_mod." + name, entry.spec);
    REQUIRE(normalized_source(prefixed).tensors.size() == 168);
    expect_error<std::runtime_error>([&] { validate_prepared(source); });
    source.tensors.emplace("_orig_mod.encoder.conv1.weight", source.tensors.at("encoder.conv1.weight"));
    expect_error<std::runtime_error>([&] { normalized_source(source); });
    for (const auto mode : {Precision::int8, Precision::bf16}) {
        auto index = prepared_schema(mode);
        REQUIRE(index.tensors.size() == (mode == Precision::int8 ? 174 : 156));
        REQUIRE(validate_prepared(index) == mode);
        for (auto& [key, value] : index.metadata) {
            const auto old = value;
            value = "unknown";
            expect_error<std::runtime_error>([&] { validate_prepared(index); });
            value = old;
        }
        auto& spec = index.tensors.at("encoder.conv1.weight").spec;
        spec.type = DType::bf16;
        expect_error<std::runtime_error>([&] { validate_prepared(index); });
        spec.type = DType::f32;
        std::swap(spec.shape[0], spec.shape[1]);
        expect_error<std::runtime_error>([&] { validate_prepared(index); });
        index.tensors.erase("encoder.conv1.weight");
        expect_error<std::runtime_error>([&] { validate_prepared(index); });
    }
}

void test_quantization() {
    std::array<float, 256> x{127, -127, 0.5f, 1.5f, -1.5f, -2.5f};
    std::array<std::int8_t, 256> q{};
    std::array<float, 2> scales{};
    quantize(x, q, scales);
    REQUIRE(scales[0] == 1 && scales[1] == 1e-12f * (1.f / 127.f));
    REQUIRE(q[0] == 127 && q[1] == -127 && q[2] == 0 && q[3] == 2);
    REQUIRE(q[4] == -2 && q[5] == -2 && q[255] == 0);
    REQUIRE(bf16_bits(std::bit_cast<float>(0x3f808000u)) == 0x3f80);
    REQUIRE(bf16_bits(std::bit_cast<float>(0xbf818000u)) == 0xbf82);
    expect_error<std::invalid_argument>([&] { quantize(x, q, {}); });
    x[1] = std::numeric_limits<float>::quiet_NaN();
    expect_error<std::runtime_error>([&] { quantize(x, q, scales); });
    expect_error<std::runtime_error>([&] { bf16_bits(x[1]); });
    REQUIRE(bf16_bits(-0.f) == 0x8000);
    expect_error<std::overflow_error>([] { bf16_bits(std::numeric_limits<float>::max()); });
}

void test_payload() {
    Index index;
    index.append("projection.scales", {DType::f32, {1}});
    index.append("bf", {DType::bf16, {1}});
    index.append("quant", {DType::i8, {1}});
    std::array<std::byte, 7> bytes{};
    // A positive unit scale, one BF16 zero and one INT8 zero.
    bytes[2] = std::byte{0x80};
    bytes[3] = std::byte{0x3f};
    validate_payload(index, bytes);
    expect_error<std::invalid_argument>([&] { validate_payload(index, {}); });
    auto bad = bytes;
    bad[3] = std::byte{0xbf}; // -1 scale
    expect_error<std::runtime_error>([&] { validate_payload(index, bad); });
    bad = bytes;
    bad[4] = bad[5] = std::byte{0xff}; // BF16 NaN
    expect_error<std::runtime_error>([&] { validate_payload(index, bad); });
    bad = bytes;
    bad[6] = std::byte{0x80}; // reserved -128
    expect_error<std::runtime_error>([&] { validate_payload(index, bad); });
}
} // namespace

int main() try {
    test_format();
    test_round_trip();
    test_schema();
    test_quantization();
    test_payload();
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
