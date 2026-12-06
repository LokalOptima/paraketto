// Fixed 64-wide, bidirectional Sortformer attention on SM80+. The numerical
// ordering follows ggml's v0.3.1 backend: 64-key tiles, FP32 QK dot products,
// FP16 unnormalized probability/value accumulation and reverse-order FP32
// combination of stream-K partitions. No ggml runtime dependency.
struct AttentionPartition {
    int tiles, active, slots;
    __host__ __device__ int work() const {
        return heads * tiles * tiles;
    }
    __device__ int owner(int key_tile) const {
        return (int64_t(key_tile + 1) * active - 1) / work();
    }
};

// The reference flash kernel runs two resident blocks per SM on the validated
// RTX 5070 Ti. Rounding the resident grid only when it costs <=5% reproduces
// the checkpoint runtime's partition boundaries and FP16 accumulation order.
inline AttentionPartition partition(int rows, int resident_blocks) {
    const int tiles = (rows + 63) / 64, dest = heads * tiles;
    const int raw = std::min(resident_blocks, dest * tiles);
    const int rounded = (raw / dest) * dest;
    const int active = rounded && 100 * (raw - rounded) / raw <= 5 ? rounded : raw;
    return {tiles, active, std::min(tiles, (active + dest - 1) / dest + 1)};
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ void qk_mma(float (&c)[4], const unsigned (&a)[4], unsigned b0, unsigned b1) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void pv_mma(unsigned (&c)[2], const unsigned (&a)[4], unsigned b0, unsigned b1) {
    asm("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1},{%2,%3,%4,%5},{%6,%7},{%0,%1};"
        : "+r"(c[0]), "+r"(c[1])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ unsigned pack(half a, half b) {
    return __half_as_ushort(a) | unsigned(__half_as_ushort(b)) << 16;
}
__device__ __forceinline__ unsigned scale_pair(unsigned pair, float s) {
    const half2 h = __hmul2(*reinterpret_cast<const half2 *>(&pair), __float2half2_rn(s));
    return *reinterpret_cast<const unsigned *>(&h);
}
__device__ __forceinline__ unsigned read_pair(const half *p) {
    return *reinterpret_cast<const unsigned *>(p);
}
#endif

// For D=64 an entire query, all logits of a 64-key tile and the FP16 value
// accumulator fit in warp registers. Each group of four lanes owns two queries.
__global__ void flash_parts(const half *query, const half *key, const half *value, float *parts,
                            float2 *exponents, int rows, int padded, AttentionPartition layout) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int head = blockIdx.y, qtile = blockIdx.x, group = blockIdx.z;
    const int offset = (head * layout.tiles + qtile) * layout.tiles;
    const int first = layout.owner(offset), last = layout.owner(offset + layout.tiles - 1);
    const int block = first + group;
    if (block > last)
        return;
    const int start = max(0, int(int64_t(block) * layout.work() / layout.active) - offset);
    const int end = min(layout.tiles, int(int64_t(block + 1) * layout.work() / layout.active) - offset);
    const int row0 = qtile * 64 + (threadIdx.x / 32) * 16;
    const int lane = threadIdx.x % 32, group8 = lane / 4, pair = 2 * (lane % 4);
    query += (head * padded + row0 + group8) * 64;
    key += head * padded * 64;
    value += head * padded * 64;

    unsigned q[4][4];
#pragma unroll
    for (int k = 0; k < 4; k++) {
        q[k][0] = read_pair(query + 16 * k + pair);
        q[k][1] = read_pair(query + 8 * 64 + 16 * k + pair);
        q[k][2] = read_pair(query + 16 * k + pair + 8);
        q[k][3] = read_pair(query + 8 * 64 + 16 * k + pair + 8);
    }
    unsigned values[8][2]{};
    float high[2]{-CUDART_INF_F, -CUDART_INF_F}, denominator[2]{};
    for (int tile = start; tile < end; tile++) {
        float logits[8][4]{};
#pragma unroll
        for (int k = 0; k < 4; k++) {
#pragma unroll
            for (int j = 0; j < 8; j++) {
                const half *b = key + (tile * 64 + j * 8 + group8) * 64 + 16 * k + pair;
                qk_mma(logits[j], q[k], read_pair(b), read_pair(b + 8));
            }
        }
        unsigned prob[4][4];
#pragma unroll
        for (int r = 0; r < 2; r++) {
            float next = high[r];
#pragma unroll
            for (int j = 0; j < 8; j++) {
                const int token = tile * 64 + j * 8 + pair;
                if (token < rows)
                    next = fmaxf(next, logits[j][r * 2] + 3.0f * .6931f);
                if (token + 1 < rows)
                    next = fmaxf(next, logits[j][r * 2 + 1] + 3.0f * .6931f);
            }
            next = fmaxf(next, __shfl_xor_sync(0xffffffff, next, 2));
            next = fmaxf(next, __shfl_xor_sync(0xffffffff, next, 1));
            const float diff = high[r] - next, multiplier = diff >= -20 ? __expf(diff) : 0.0f;
            float local = 0;
#pragma unroll
            for (int j = 0; j < 8; j++) {
                const int token = tile * 64 + j * 8 + pair;
                const float a = token < rows ? __expf(logits[j][2 * r] - next) : 0.f;
                const float b = token + 1 < rows ? __expf(logits[j][2 * r + 1] - next) : 0.f;
                local += a;
                local += b;
                prob[j / 2][(j % 2) * 2 + r] = pack(__float2half(a), __float2half(b));
            }
            denominator[r] = fmaf(multiplier, denominator[r], local);
            high[r] = next;
#pragma unroll
            for (int d = 0; d < 8; d++)
                values[d][r] = scale_pair(values[d][r], multiplier);
        }
#pragma unroll
        for (int k = 0; k < 4; k++) {
#pragma unroll
            for (int d = 0; d < 8; d++) {
                const half *v = value + (tile * 64 + k * 16 + pair) * 64 + d * 8 + group8;
                pv_mma(values[d], prob[k], pack(v[0], v[64]), pack(v[8 * 64], v[9 * 64]));
            }
        }
    }
#pragma unroll
    for (int r = 0; r < 2; r++) {
        const int row = row0 + group8 + 8 * r;
        denominator[r] += __shfl_xor_sync(0xffffffff, denominator[r], 2);
        denominator[r] += __shfl_xor_sync(0xffffffff, denominator[r], 1);
        const int partial = (head * padded + row) * layout.slots + group;
        if (!pair)
            exponents[partial] = make_float2(high[r], denominator[r]);
#pragma unroll
        for (int d = 0; d < 8; d++) {
            const half2 packed = *reinterpret_cast<const half2 *>(&values[d][r]);
            reinterpret_cast<float2 *>(parts + partial * 64)[(8 * d + pair) / 2] = __half22float2(packed);
        }
    }
#endif
}

__global__ void merge_parts(const float *parts, const float2 *exponents, float *out, int rows, int padded,
                            AttentionPartition layout) {
    const int row = blockIdx.x * 4 + threadIdx.x / 64, head = blockIdx.y, d = threadIdx.x % 64;
    if (row >= rows)
        return;
    const int offset = (head * layout.tiles + row / 64) * layout.tiles;
    const int last = layout.owner(offset + layout.tiles - 1) - layout.owner(offset);
    const int base = (head * padded + row) * layout.slots;
    float2 s = exponents[base + last];
    float sum = parts[(base + last) * 64 + d];
    for (int g = last - 1; g >= 0; --g) {
        const float2 add = exponents[base + g];
        const float next = fmaxf(s.x, add.x);
        const float da = s.x - next, db = add.x - next;
        const float a = da >= -20.0f ? __expf(da) : 0.0f, b = db >= -20.0f ? __expf(db) : 0.0f;
        sum = a * sum + b * parts[(base + g) * 64 + d];
        s.y = a * s.y + b * add.y;
        s.x = next;
    }
    out[(row * heads + head) * 64 + d] = __fdividef(sum, s.y);
}
