// Four adjacent samples per lane, eight lanes per SDK Q8 scale.
static __global__ void quantize_four(const float4* input, char4* output, float* scales,
                                     int blocks_per_col, int columns) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    const int group = index / 8;
    const int lane = threadIdx.x % 8;
    if (group >= ((columns + 7) / 8 * 8) * blocks_per_col) return;
    if (group >= columns * blocks_per_col) {
        if (lane == 0) scales[group] = 0;
        return;
    }
    const float4 v = input[index];
    float peak = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
    // Every lane in this group owns four values of the same valid Q8 block.
    const unsigned lanes = 0xffu << (threadIdx.x % 32 - lane);
#pragma unroll
    for (int step = 4; step; step /= 2)
        peak = fmaxf(peak, __shfl_xor_sync(lanes, peak, step, 8));
    const float scale = peak / 127.0f;
    const float inv = scale > 0 ? 1.0f / scale : 0.0f;
    output[index] = make_char4(roundf(v.x * inv), roundf(v.y * inv),
                               roundf(v.z * inv), roundf(v.w * inv));
    if (lane == 0) scales[group] = scale;
}

// All four values keep the released kernel's order of floating-point additions.
template<int planes>
static __global__ void reduce_four(const float4* partials, float4* dst, int64_t vectors) {
    int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= vectors) return;
    float4 v = partials[i];
#pragma unroll
    for (int j = 1; j < planes; ++j) {
        float4 p = partials[j * vectors + i];
        v.x += p.x;
        v.y += p.y;
        v.z += p.z;
        v.w += p.w;
    }
    dst[i] = v;
}
