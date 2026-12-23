#include "model/schema.hpp"

#include <iostream>
#include <string_view>

int main(int argc, char** argv) try {
    using namespace orpheus;
    if (argc < 2 || argc > 3 || (argc == 3 && std::string_view(argv[2]) != "--list")) {
        std::cerr << "usage: orpheus-inspect MODEL [--list]\n";
        return 2;
    }
    SafeFile file(argv[1]);
    const auto& index = file.index();
    if (index.metadata.contains("orpheus_version")) {
        validate_prepared(index);
        for (const auto& [key, value] : index.metadata) std::cout << key << " = " << value << '\n';
    } else {
        normalized_source(index);
        std::cout << "Aria-AMT source checkpoint (use orpheus-convert before loading)\n";
    }
    std::cout << index.tensors.size() << " tensors, " << index.bytes << " payload bytes\n";
    if (argc == 3) {
        for (const auto& [name, tensor] : index.tensors) {
            std::cout << name << " " << type_name(tensor.spec.type) << " [";
            for (std::size_t i = 0; i < tensor.spec.shape.size(); ++i)
                std::cout << (i ? ", " : "") << tensor.spec.shape[i];
            std::cout << "] offset=" << tensor.offset << " bytes=" << tensor.spec.bytes() << '\n';
        }
    }
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
