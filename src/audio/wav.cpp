#include "orpheus/window.hpp"
#include <array>
#include <bit>
#include <cmath>
#include <fstream>
#include <stdexcept>
#include <string_view>

namespace orpheus {
namespace {
void require(bool ok, const char* message) {
    if (!ok) throw std::invalid_argument(message);
}

std::uint16_t u16(const char* p) {
    return std::uint8_t(p[0]) | (std::uint16_t(std::uint8_t(p[1])) << 8);
}
std::uint32_t u32(const char* p) {
    return u16(p) | (std::uint32_t(u16(p + 2)) << 16);
}
} // namespace

std::vector<float> read_window_wav(const std::filesystem::path& path) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file) throw std::runtime_error("cannot open WAV file");
    const auto size = std::streamoff(file.tellg());
    require(size >= 12, "missing WAV header");
    auto read = [&](std::streamoff offset, char* dest, std::streamsize count) {
        if (!file.seekg(offset).read(dest, count)) throw std::invalid_argument("truncated WAV");
    };
    char header[16];
    read(0, header, 12);
    require(std::string_view(header, 4) == "RIFF" && std::string_view(header + 8, 4) == "WAVE" &&
            std::streamoff(u32(header + 4)) + 8 == size, "invalid RIFF/WAVE or size");

    std::streamoff data = 0;
    std::uint32_t bytes = 0, width = 0;
    for (std::streamoff pos = 12; pos < size;) {
        require(size - pos >= 8, "partial WAV chunk header");
        read(pos, header, 8);
        pos += 8;
        const std::string_view id(header, 4);
        const auto n = u32(header + 4);
        const auto padded = std::streamoff(n) + (n & 1u);
        require(padded <= size - pos, "WAV chunk exceeds RIFF size");
        if (id == "fmt ") {
            require(!width && n >= 16, "invalid or duplicate WAV format");
            read(pos, header, 16);
            const auto format = u16(header), bits = u16(header + 14);
            require((format == 1 && bits == 16) || (format == 3 && bits == 32),
                    "expected PCM16 or IEEE float32 WAV");
            width = bits / 8;
            require(u16(header + 2) == 1 && u32(header + 4) == sample_rate &&
                    u32(header + 8) == sample_rate * width && u16(header + 12) == width,
                    "expected mono 16 kHz WAV with consistent byte rate and alignment");
            if (n > 16) {
                require(n >= 18, "short WAV format extension");
                read(pos + 16, header, 2);
                require(u16(header) == n - 18, "bad WAV format extension size");
            }
        } else if (id == "data") {
            require(!data && n, "empty or duplicate WAV data");
            data = pos;
            bytes = n;
        }
        pos += padded;
    }
    require(width && data && bytes % width == 0, "missing format or incomplete WAV data");
    require(bytes / width <= window_size, "WAV exceeds one 30-second window");
    std::vector<char> raw(bytes);
    read(data, raw.data(), bytes);
    std::vector<float> result(bytes / width);
    for (std::size_t i = 0; i < result.size(); ++i) {
        const auto* p = raw.data() + i * width;
        result[i] = width == 2 ? std::bit_cast<std::int16_t>(u16(p)) / 32768.f
                               : std::bit_cast<float>(u32(p));
        require(std::isfinite(result[i]), "nonfinite WAV sample");
    }
    return result;
}
} // namespace orpheus
