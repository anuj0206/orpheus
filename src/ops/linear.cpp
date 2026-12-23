#include "ops/validate.hpp"

namespace orpheus::ops {
namespace {
void blas_check(cublasStatus_t status) {
    if (status != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error(std::string("cuBLAS: ") + cublasGetStatusString(status));
}
} // namespace

Linear::Linear(const Stream& stream, std::span<std::byte> workspace) {
    detail::require(workspace.size() >= workspace_bytes &&
                    reinterpret_cast<std::uintptr_t>(workspace.data()) % 256 == 0,
                    "cuBLAS requires the reserved aligned workspace");
    if (!device_profile().native_bf16())
        throw std::runtime_error("Orpheus BF16 projections require compute capability 8.0+");
    blas_check(cublasCreate(&handle_));
    try {
        blas_check(cublasSetStream(handle_, stream.get()));
        blas_check(cublasSetWorkspace(handle_, workspace.data(), workspace.size()));
        blas_check(cublasSetMathMode(handle_, CUBLAS_MATH_DISALLOW_REDUCED_PRECISION_REDUCTION));
    } catch (...) {
        cublasDestroy(handle_);
        throw;
    }
}

Linear::~Linear() { cublasDestroy(handle_); }

void Linear::project(Matrix<const BF> weights, Matrix<const BF> x, Matrix<BF> out) const {
    detail::dense(weights);
    detail::dense(x);
    detail::dense(out);
    const int n = int(weights.extent(0)), k = int(weights.extent(1)), rows = int(x.extent(0));
    detail::require(x.extent(1) == k && out.extent(0) == rows && out.extent(1) == n,
                    "invalid BF16 projection shape");
    const float one = 1, zero = 0;
    // Row-major Y = X W^T is column-major Y^T = W X^T.
    blas_check(cublasGemmEx(handle_, CUBLAS_OP_T, CUBLAS_OP_N, n, rows, k,
        &one, weights.data(), CUDA_R_16BF, k, x.data(), CUDA_R_16BF, k,
        &zero, out.data(), CUDA_R_16BF, n, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
}
} // namespace orpheus::ops
