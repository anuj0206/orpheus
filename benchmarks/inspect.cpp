#include <nae/weights.hpp>
#include <iostream>
#include <stdexcept>

int main(int argc, char** argv) try {
    nae::Weights weights(argc > 1 ? argv[1] : "piano.safetensors");
    if (weights.size() != 168) throw std::runtime_error("Unexpected tensor count");
    auto check = [&](const std::string& key, std::vector<std::size_t> shape) {
        const auto name = "_orig_mod." + key;
        const auto& info = weights.at(name);
        if (info.shape != shape || weights.read(name).size() != info.bytes)
            throw std::runtime_error("Invalid tensor " + name);
        std::cout << key << " " << info.bytes << " bytes\n";
    };
    check("encoder.conv1.weight", {768,512,3});
    check("encoder.positional_embedding", {1500,768});
    check("decoder.token_embedding.weight", {3419,768});
    check("decoder.positional_embedding", {4096,768});
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
