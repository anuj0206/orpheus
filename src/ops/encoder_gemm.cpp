#include "ops/encoder.hpp"
#include "ops/validate.hpp"
#include <cublasLt.h>
#include <array>
#include <cstdint>

namespace orpheus::ops {
namespace {
// Measured in the fixed M8.4 replay. cuBLASLt algorithm IDs are version-specific.
constexpr std::size_t tested_version = 130800;
constexpr int layers = 6;
constexpr int widths[] = {3 * audio_width, audio_width, 4 * audio_width};

template<class T, auto Destroy>
struct Handle {
    T value{};
    Handle() = default;
    Handle(const Handle&) = delete;
    ~Handle() { if (value) Destroy(value); }
};
using Layout = Handle<cublasLtMatrixLayout_t, cublasLtMatrixLayoutDestroy>;

struct Projection {
    Layout weight, result;
    std::array<const BF*, layers> weights{};
};

class Tuned final : public EncoderGemm {
    Handle<cublasLtHandle_t, cublasLtDestroy> handle;
    Handle<cublasLtMatmulDesc_t, cublasLtMatmulDescDestroy> desc;
    Layout input;
    cublasLtMatmulAlgo_t algo{};
    std::array<Projection, 3> projections;

    bool bind(const Model& model) {
        for (int i = 0; i < layers; ++i) {
            const auto base = "encoder.blocks." + std::to_string(i) + ".";
            auto weight = [&](const char* part) {
                return model.tensor<BF, std::dynamic_extent, audio_width>(base + part + ".weight");
            };
            const auto q = weight("attn.query"), k = weight("attn.key"), v = weight("attn.value");
            // The standard converter already writes Q, K and V consecutively.
            // Other valid safetensors layouts can put them in a different order.
            if (q.data() + q.size() != k.data() || k.data() + k.size() != v.data()) return false;
            projections[int(Op::qkv)].weights[i] = q.data();
            projections[int(Op::output)].weights[i] = weight("attn.out").data();
            projections[int(Op::expand)].weights[i] = weight("mlp.0").data();
            for (const auto& p : projections)
                if (reinterpret_cast<std::uintptr_t>(p.weights[i]) % 256) return false;
        }
        return true;
    }

public:
    bool prepare(const Model& model) {
        if (!bind(model) || cublasLtCreate(&handle.value) != CUBLAS_STATUS_SUCCESS) return false;
        const auto trans = CUBLAS_OP_T;
        if (cublasLtMatmulDescCreate(&desc.value, CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS ||
            cublasLtMatmulDescSetAttribute(desc.value, CUBLASLT_MATMUL_DESC_TRANSA, &trans, sizeof(trans))
                != CUBLAS_STATUS_SUCCESS ||
            cublasLtMatmulAlgoInit(handle.value, CUBLAS_COMPUTE_32F, CUDA_R_32F, CUDA_R_16BF, CUDA_R_16BF,
                                   CUDA_R_16BF, CUDA_R_16BF, 21, &algo) != CUBLAS_STATUS_SUCCESS) return false;
        auto set = [&](cublasLtMatmulAlgoConfigAttributes_t key, std::uint32_t value) {
            return cublasLtMatmulAlgoConfigSetAttribute(&algo, key, &value, sizeof(value)) == CUBLAS_STATUS_SUCCESS;
        };
        if (!set(CUBLASLT_ALGO_CONFIG_TILE_ID, CUBLASLT_MATMUL_TILE_64x64) ||
            !set(CUBLASLT_ALGO_CONFIG_STAGES_ID, CUBLASLT_MATMUL_STAGES_32x6) ||
            !set(CUBLASLT_ALGO_CONFIG_SPLITK_NUM, 1)) return false;

        auto matrix = [](Layout& layout, int rows, int columns) {
            return cublasLtMatrixLayoutCreate(&layout.value, CUDA_R_16BF, rows, columns, rows)
                == CUBLAS_STATUS_SUCCESS;
        };
        // Column-major view of Y^T = W X^T. Verify the full plan before the first update.
        if (!matrix(input, audio_width, audio_rows)) return false;
        for (std::size_t i = 0; i < projections.size(); ++i) {
            auto& p = projections[i];
            if (!matrix(p.weight, audio_width, widths[i]) || !matrix(p.result, widths[i], audio_rows))
                return false;
            cublasLtMatmulHeuristicResult_t checked{};
            if (cublasLtMatmulAlgoCheck(handle.value, desc.value, p.weight.value, input.value,
                    p.result.value, p.result.value, &algo, &checked) != CUBLAS_STATUS_SUCCESS ||
                checked.state != CUBLAS_STATUS_SUCCESS || checked.workspaceSize != 0) return false;
        }
        return true;
    }

    bool run(Op op, int block, Matrix<const BF> x, Matrix<BF> y, const Stream& stream) override {
        if (op == Op::contract) return false;
        const auto& p = projections.at(int(op));
        detail::require(x.contiguous() && y.contiguous() && x.extent(0) == audio_rows &&
                        y.extent(0) == audio_rows && x.extent(1) == audio_width && y.extent(1) == widths[int(op)],
                        "invalid tuned encoder shape");
        const float one = 1, zero = 0;
        const auto status = cublasLtMatmul(handle.value, desc.value, &one, p.weights.at(block), p.weight.value,
            x.data(), input.value, &zero, y.data(), p.result.value, y.data(), p.result.value,
            &algo, nullptr, 0, stream.get());
        if (status == CUBLAS_STATUS_NOT_SUPPORTED) return false;
        if (status != CUBLAS_STATUS_SUCCESS)
            throw std::runtime_error(std::string("cuBLASLt encoder: ") + cublasGetStatusString(status));
        if (op == Op::expand) gelu(y, y, stream);
        return true;
    }
};
} // namespace

std::unique_ptr<EncoderGemm> make_tuned_encoder_gemm(const Model& model) {
    if (cublasLtGetVersion() != tested_version) return {};
    auto plan = std::make_unique<Tuned>();
    if (!plan->prepare(model)) return {};
    return plan;
}
} // namespace orpheus::ops
