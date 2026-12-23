#include "model/convert.hpp"

#include <chrono>
#include <iostream>
#include <string_view>

int main(int argc, char** argv) try {
    using namespace orpheus;
    if (argc != 5 || std::string_view(argv[3]) != "--precision" ||
        (std::string_view(argv[4]) != "int8" && std::string_view(argv[4]) != "bf16")) {
        std::cerr << "usage: orpheus-convert INPUT OUTPUT --precision int8|bf16\n";
        return 2;
    }
    const auto precision = std::string_view(argv[4]) == "int8" ? Precision::int8 : Precision::bf16;
    const auto start = std::chrono::steady_clock::now();
    convert(argv[1], argv[2], precision);
    const std::chrono::duration<double, std::milli> elapsed = std::chrono::steady_clock::now() - start;
    std::cout << R"({"precision":")" << precision_name(precision)
              << R"(","file_bytes":)" << std::filesystem::file_size(argv[2])
              << R"(,"conversion_ms":)" << elapsed.count() << "}\n";
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
