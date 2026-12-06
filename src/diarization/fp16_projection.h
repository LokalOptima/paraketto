#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime_api.h>

namespace paraketto::diarization {

// Standard interleaved GGUF Q8_0 blocks (FP16 scale, then 32 signed bytes).
void expand_q8_projection(const void* blocks, half* weights, int count, cudaStream_t stream);

// Uses private scratch, requires no BLAS handle and accepts any positive row count.
// Both scratch buffers have rows * max(input_width, output_width) FP16 elements.
void fp16_projection(const float* input, const half* weights, const float* bias, float* output,
                     int rows, int input_width, int output_width, half* input_scratch,
                     half* output_scratch, cudaStream_t stream);

} // namespace paraketto::diarization
