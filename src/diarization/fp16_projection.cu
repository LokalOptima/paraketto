#include "fp16_projection.h"
#include "../cutlass_nt.cuh"
#include <stdexcept>

namespace paraketto::diarization {
namespace {
struct Q8Block { half scale; int8_t coefficients[32]; };
static_assert(sizeof(Q8Block) == 34);

__global__ void expand(const Q8Block* input, half* output, int size) {
    const int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i < size) {
        const auto& block = input[i / 32];
        output[i] = __float2half(__half2float(block.scale) * block.coefficients[i % 32]);
    }
}
__global__ void to_half(const float* input, half* output, int size) {
    const int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i < size) output[i] = __float2half(input[i]);
}
__global__ void from_half(const half* input, const float* bias, float* output, int width, int size) {
    const int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i < size) output[i] = __half2float(input[i]) + (bias ? bias[i % width] : 0.0f);
}
} // namespace

void expand_q8_projection(const void* blocks, half* weights, int count, cudaStream_t stream) {
    expand<<<(count+255)/256,256,0,stream>>>(static_cast<const Q8Block*>(blocks), weights, count);
}

void fp16_projection(const float* input, const half* weights, const float* bias, float* output,
                     int rows, int k, int n, half* x, half* y, cudaStream_t stream) {
    to_half<<<(rows*k+255)/256,256,0,stream>>>(input, x, rows*k);
    using H = cutlass::half_t;
    GemmTN_64x64_64_s6 gemm;
    const GemmTN_64x64_64_s6::Arguments args({n,rows,k},
        {reinterpret_cast<const H*>(weights),k}, {reinterpret_cast<const H*>(x),k},
        {reinterpret_cast<H*>(y),n}, {reinterpret_cast<H*>(y),n}, {H(1),H(0)});
    if (gemm.can_implement(args) != cutlass::Status::kSuccess ||
        gemm(args,nullptr,stream) != cutlass::Status::kSuccess)
        throw std::runtime_error("Sortformer CUTLASS FP16 projection failed");
    from_half<<<(rows*n+255)/256,256,0,stream>>>(y, bias, output, n, rows*n);
}
} // namespace paraketto::diarization
