#include <cuda_fp16.h>
#include <cuda_runtime.h>

// The file stores standard GGUF block_q8_0 (one FP16 scale and 32 signed
// coefficients). Expand the SAME trained coefficients used by the Q8 model.
struct Q8Block { half scale; signed char q[32]; };
static_assert(sizeof(Q8Block) == 34);
__global__ void expand_weights(const Q8Block* input, half* output, int size) {
    int i=blockDim.x*blockIdx.x+threadIdx.x;
    if (i<size) output[i]=__float2half(__half2float(input[i/32].scale)*input[i/32].q[i%32]);
}
extern "C" void projection_expand(const void* input, half* output, int size, cudaStream_t stream) {
    expand_weights<<<(size+255)/256,256,0,stream>>>(static_cast<const Q8Block*>(input),output,size);
}
__global__ void float_input(const float* input, half* output, int size) {
    int i=blockDim.x*blockIdx.x+threadIdx.x;
    if (i<size) output[i]=__float2half(input[i]);
}
extern "C" void projection_input(const float* input, half* output, int size, cudaStream_t stream) {
    float_input<<<(size+255)/256,256,0,stream>>>(input,output,size);
}
__global__ void float_output(const half* input, const float* bias, float* output, int width, int size) {
    int i=blockDim.x*blockIdx.x+threadIdx.x;
    if (i<size) output[i]=__half2float(input[i])+(bias?bias[i%width]:0.0f);
}
extern "C" void projection_output(const half* input, const float* bias, float* output,
                                 int width, int size, cudaStream_t stream) {
    float_output<<<(size+255)/256,256,0,stream>>>(input,bias,output,width,size);
}

#include <cutlass/cutlass.h>
#include <cutlass/gemm/device/gemm.h>
#include <stdexcept>

// Same SM80 64x64x64 Tensor Core tile as the engine's transposed-weight
// path. This control uses FP32 accumulators with FP16 operands and output.
extern "C" void projection_wide(const half* x, const half* w, half* y,
                               int rows, int k, int n, cudaStream_t stream) {
    using H = cutlass::half_t;
    using Op = cutlass::gemm::device::Gemm<
        H, cutlass::layout::RowMajor, H, cutlass::layout::ColumnMajor,
        H, cutlass::layout::RowMajor, float, cutlass::arch::OpClassTensorOp, cutlass::arch::Sm80,
        cutlass::gemm::GemmShape<64,64,64>, cutlass::gemm::GemmShape<32,32,64>,
        cutlass::gemm::GemmShape<16,8,16>,
        cutlass::epilogue::thread::LinearCombination<H,8,float,float>,
        cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>,6>;
    Op op;
    Op::Arguments args({rows,n,k}, {reinterpret_cast<const H*>(x), k},
                       {reinterpret_cast<const H*>(w), k},
                       {reinterpret_cast<H*>(y), n}, {reinterpret_cast<H*>(y), n}, {1.0f,0.0f});
    if (op.can_implement(args)!=cutlass::Status::kSuccess ||
        op(args,nullptr,stream)!=cutlass::Status::kSuccess)
        throw std::runtime_error("CUTLASS FP32 accumulate failed");
}
