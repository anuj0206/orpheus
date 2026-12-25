// M8.4 optional precision control. Match the two BF16 rounding points
// in the native projection + erf GELU, without materializing the first.
#include <cuda_bf16.h>
#include <cutlass/gemm/device/gemm.h>
#include <cutlass/epilogue/thread/linear_combination_generic.h>
#include <stdexcept>

namespace {
template<class T>
struct RoundedGelu {
    CUTLASS_HOST_DEVICE T operator()(T x) const {
        #pragma unroll
        for (int i = 0; i < T::kElements; ++i) {
            const float a = float(cutlass::bfloat16_t(x[i]));
            x[i] = 0.5f*a*(1.f+erff(a*0.7071067811865475f));
        }
        return x;
    }
};

template<int M, int N>
void expand(const void* x, const void* w, void* y, cudaStream_t stream) {
    using namespace cutlass;
    using BF = bfloat16_t;
    using Epilogue = epilogue::thread::LinearCombinationGeneric<RoundedGelu, BF, 8, float, float,
        epilogue::thread::ScaleType::Nothing, FloatRoundStyle::round_to_nearest, true>;
    using Kernel = gemm::device::Gemm<BF, layout::RowMajor, BF, layout::ColumnMajor,
        BF, layout::RowMajor, float, arch::OpClassTensorOp, arch::Sm80,
        gemm::GemmShape<M,N,32>, gemm::GemmShape<M/2,N/2,32>, gemm::GemmShape<16,8,16>,
        Epilogue, gemm::threadblock::GemmIdentityThreadblockSwizzle<>, 3>;
    typename Kernel::Arguments args({1500,3072,768},
        {static_cast<const BF*>(x),768}, {static_cast<const BF*>(w),768},
        {static_cast<const BF*>(y),3072}, {static_cast<BF*>(y),3072}, {1.f,0.f});
    Kernel kernel;
    if (kernel(args, nullptr, stream) != Status::kSuccess)
        throw std::runtime_error("CUTLASS encoder expansion failed");
}
} // namespace

void cutlass_gelu(int id, const void* x, const void* w, void* y, cudaStream_t stream) {
    if (id == 0) expand<128,128>(x,w,y,stream);
    else if (id == 1) expand<64,128>(x,w,y,stream);
    else if (id == 2) expand<128,64>(x,w,y,stream);
    else throw std::invalid_argument("unknown CUTLASS tile");
}
