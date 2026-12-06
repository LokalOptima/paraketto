// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// License text: licenses/NVIDIA-NeMo-Speech.txt
// CUDA kernels adapted from NeMo-Speech.cpp v0.3.1, patched llama.cpp
// ggml/src/ggml-cuda/skinny-q8.cu. Host tensor/allocator interfaces omitted.
// Immutable planar Q8_0 weights are prepared by the native model loader.

#define SKQ8_WARPS 8
#define SKQ8_ROWS 32    // rows per block (2 warp row-halves x 16); M % 32 == 0
#define SKQ8_NPAD 64    // max padded cols (4 warp col-quarters x 2 n-tiles x 8)
#define SKQ8_KSTEP 128  // k bytes staged per pipeline stage; K % KSTEP == 0
#define SKQ8_KTB (SKQ8_KSTEP / 32)  // q8 blocks per stage
#define SKQ8_STAGES 2
// Shared-memory strides (bytes). KSTEP + 16 keeps the 16B cp.async stores
// aligned while breaking the power-of-two bank pattern on fragment loads.
#define SKQ8_SW (SKQ8_KSTEP + 16)
#define SKQ8_SA (SKQ8_KSTEP + 16)
// Per-stage layout: W tile | A tile | W scales (half) | A scales (float).
// The A tile + A scales are sized for NPAD but only ncols (= n-tiles actually
// used, host-padded to 8) are staged/consumed.
#define SKQ8_STAGE_W (SKQ8_ROWS * SKQ8_SW)
#define SKQ8_STAGE_A (SKQ8_NPAD * SKQ8_SA)
#define SKQ8_STAGE_DW (SKQ8_ROWS * SKQ8_KTB * 2)
#define SKQ8_STAGE_DA (SKQ8_NPAD * SKQ8_KTB * 4)
#define SKQ8_STAGE_BYTES (SKQ8_STAGE_W + SKQ8_STAGE_A + SKQ8_STAGE_DW + SKQ8_STAGE_DA)

// ---------------------------------------------------------------------------
// Quantize F32 activations [K, N] (col-contiguous) into a zero-padded
// SKQ8_NPAD-column buffer: int8[NPAD][K] + d float[NPAD][K/32].
// Four adjacent samples per lane, eight lanes per SDK Q8 scale.
template<bool Aligned>
static __global__ void skq8_quantize_four(const float* input, char4* output, float* scales,
                                     int blocks_per_col, int columns) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    const int group = index / 8;
    const int lane = threadIdx.x % 8;
    if (group >= ((columns + 7) / 8 * 8) * blocks_per_col) return;
    if (group >= columns * blocks_per_col) {
        if (lane == 0) scales[group] = 0;
        return;
    }
    float4 v;
    if constexpr (Aligned) {
        v = reinterpret_cast<const float4*>(input)[index];
    } else {
        const float* p = input + 4 * index;
        v = make_float4(p[0], p[1], p[2], p[3]);
    }
    float peak = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
    // Every lane in this group owns four values of the same valid Q8 block.
    const unsigned lanes = 0xffu << (threadIdx.x % 32 - lane);
#pragma unroll
    for (int step = 4; step; step /= 2)
        peak = fmaxf(peak, __shfl_xor_sync(lanes, peak, step, 8));
    const float scale = __fdividef(peak, 127.0f);
    const float inv = scale > 0 ? __fdividef(1.0f, scale) : 0.0f;
    output[index] = make_char4(roundf(v.x * inv), roundf(v.y * inv),
                               roundf(v.z * inv), roundf(v.w * inv));
    if (lane == 0) scales[group] = scale;
}

// ---------------------------------------------------------------------------
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
static __device__ __forceinline__ void skq8_cp16(void * dst, const void * src) {
    const unsigned s = (unsigned) __cvta_generic_to_shared(dst);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(s), "l"(src));
}
static __device__ __forceinline__ void skq8_cp8(void * dst, const void * src) {
    const unsigned s = (unsigned) __cvta_generic_to_shared(dst);
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8;" ::"r"(s), "l"(src));
}
static __device__ __forceinline__ void skq8_cp4(void * dst, const void * src) {
    const unsigned s = (unsigned) __cvta_generic_to_shared(dst);
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" ::"r"(s), "l"(src));
}
static __device__ __forceinline__ void skq8_commit() {
    asm volatile("cp.async.commit_group;");
}
template <int n> static __device__ __forceinline__ void skq8_wait() {
    asm volatile("cp.async.wait_group %0;" ::"n"(n));
}
static __device__ __forceinline__ void skq8_mma(
    int & d0, int & d1, int & d2, int & d3, int a0, int a1, int a2, int a3, int b0, int b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
#endif

// Each block owns a complete 32-output by 64-time tile. Its registers hold
// the same logical K intervals and FP32 addition order as the released split-K GEMM.
static __global__ __launch_bounds__(SKQ8_WARPS * 32, 5) void skq8_gemm_local(
    const int8_t * __restrict__ Wq, const half * __restrict__ Wd, const int8_t * __restrict__ Aq,
    const float * __restrict__ Ad, const float * __restrict__ bias, float * __restrict__ C,
    const int M, const int N_total, const int K, const int ncols_total, const int logical_splits) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int KB   = K / 32;
    const int warp = threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    const int gid  = lane >> 2;  // mma group id (0..7)
    const int tid4 = lane & 3;   // mma thread-in-group (0..3)

    const int cbase = (int) blockIdx.z * SKQ8_NPAD;
    const int ncols = min(SKQ8_NPAD, ncols_total - cbase);
    const int N     = min(SKQ8_NPAD, N_total - cbase);
    Aq += (size_t) cbase * K;
    Ad += (size_t) cbase * KB;
    C += (size_t) cbase * M;

    const int row_blk = blockIdx.x * SKQ8_ROWS;
    const int mhalf   = warp / 4;        // which 16-row half
    const int nt0     = (warp % 4) * 2;  // first of this warp's two 8-col n-tiles

    extern __shared__ char smem[];
    char * stage[SKQ8_STAGES];
#pragma unroll
    for (int s = 0; s < SKQ8_STAGES; s++) {
        stage[s] = smem + (size_t) s * SKQ8_STAGE_BYTES;
    }

    const int nsteps = K / SKQ8_KSTEP;

    // Stage `ks` of this block's k-range into buffer ks % STAGES.
    auto issue = [&](int ks) {
        char * buf  = stage[ks % SKQ8_STAGES];
        char * s_w  = buf;
        char * s_a  = buf + SKQ8_STAGE_W;
        char * s_dw = s_a + SKQ8_STAGE_A;
        char * s_da = s_dw + SKQ8_STAGE_DW;
        const int kbyte = ks * SKQ8_KSTEP;   // k offset in elements (== bytes for s8)
        const int kbb   = kbyte / 32;             // k offset in q8 blocks
        constexpr int vw = SKQ8_KSTEP / 16;       // 16B vectors per row per stage
        // W tile: ROWS x vw x 16B
        for (int it = threadIdx.x; it < SKQ8_ROWS * vw; it += blockDim.x) {
            const int r = it / vw, v = it % vw;
            skq8_cp16(
                s_w + r * SKQ8_SW + v * 16, Wq + (size_t) (row_blk + r) * K + kbyte + v * 16);
        }
        // A tile: ncols x vw x 16B (only the active column tiles)
        for (int it = threadIdx.x; it < ncols * vw; it += blockDim.x) {
            const int c = it / vw, v = it % vw;
            skq8_cp16(s_a + c * SKQ8_SA + v * 16, Aq + (size_t) c * K + kbyte + v * 16);
        }
        // scales: dw ROWS x KTB half (KTB*2 bytes/row), da ncols x KTB float
        // (KTB*4 bytes/col); copy width follows KTB.
        if (threadIdx.x < SKQ8_ROWS) {
            if (SKQ8_KTB * 2 == 16) {
                skq8_cp16(
                    s_dw + threadIdx.x * (SKQ8_KTB * 2),
                    Wd + (size_t) (row_blk + threadIdx.x) * KB + kbb);
            } else if (SKQ8_KTB * 2 == 8) {
                skq8_cp8(
                    s_dw + threadIdx.x * (SKQ8_KTB * 2),
                    Wd + (size_t) (row_blk + threadIdx.x) * KB + kbb);
            } else {
                skq8_cp4(
                    s_dw + threadIdx.x * (SKQ8_KTB * 2),
                    Wd + (size_t) (row_blk + threadIdx.x) * KB + kbb);
            }
        }
        constexpr int da_vec = SKQ8_KTB * 4 / 16;  // 16B vectors per col
        if constexpr (da_vec > 0) {
            for (int it = threadIdx.x; it < ncols * da_vec; it += blockDim.x) {
                const int c = it / da_vec, h = it % da_vec;
                skq8_cp16(
                    s_da + c * (SKQ8_KTB * 4) + h * 16, Ad + (size_t) c * KB + kbb + h * 4);
            }
        } else if (threadIdx.x < ncols) {
            skq8_cp8(
                s_da + threadIdx.x * (SKQ8_KTB * 4),
                Ad + (size_t) threadIdx.x * KB + kbb);
        }
        skq8_commit();
    };

    float facc[2][4] = { { 0.0f } };

    float merged[2][4] = {};
    const int steps_per_split = nsteps / logical_splits;
    int steps_left = steps_per_split;
    issue(0);

    for (int ks = 0; ks < nsteps; ks++) {
        // The next stage is issued after the current buffer is ready and before
        // its MMA loop. This preserves compute/copy overlap with two buffers;
        // the trailing barrier makes reusing the just-consumed buffer safe.
        skq8_wait<0>();
        __syncthreads();

        if (ks + 1 < nsteps) {
            issue(ks + 1);
        }

        const char * buf  = stage[ks % SKQ8_STAGES];
        const char * s_w  = buf;
        const char * s_a  = buf + SKQ8_STAGE_W;
        const half * s_dw = (const half *) (buf + SKQ8_STAGE_W + SKQ8_STAGE_A);
        const float * s_da =
            (const float *) (buf + SKQ8_STAGE_W + SKQ8_STAGE_A + SKQ8_STAGE_DW);

#pragma unroll
        for (int kb = 0; kb < SKQ8_KSTEP / 32; kb++) {
            // W fragment for this warp's 16 rows (rows mhalf*16 + gid, +8).
            const char * wbase = s_w + (mhalf * 16 + gid) * SKQ8_SW + kb * 32 + tid4 * 4;
            const int    a0    = *(const int *) (wbase);
            const int    a1    = *(const int *) (wbase + 8 * SKQ8_SW);
            const int    a2    = *(const int *) (wbase + 16);
            const int    a3    = *(const int *) (wbase + 8 * SKQ8_SW + 16);
            const float  dw0   = __half2float(s_dw[(mhalf * 16 + gid) * SKQ8_KTB + kb]);
            const float  dw1   = __half2float(s_dw[(mhalf * 16 + gid + 8) * SKQ8_KTB + kb]);
#pragma unroll
            for (int t = 0; t < 2; t++) {
                const int nt = nt0 + t;
                if (nt * 8 >= ncols) {
                    continue;  // dead column tile (N padded to ncols < NPAD)
                }
                const char * bbase = s_a + (nt * 8 + gid) * SKQ8_SA + kb * 32 + tid4 * 4;
                const int    b0    = *(const int *) (bbase);
                const int    b1    = *(const int *) (bbase + 16);
                int          d0 = 0, d1 = 0, d2 = 0, d3 = 0;
                skq8_mma(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
                const int   c0  = nt * 8 + tid4 * 2;
                const float da0 = s_da[c0 * SKQ8_KTB + kb];
                const float da1 = s_da[(c0 + 1) * SKQ8_KTB + kb];
                facc[t][0] += dw0 * da0 * (float) d0;
                facc[t][1] += dw0 * da1 * (float) d1;
                facc[t][2] += dw1 * da0 * (float) d2;
                facc[t][3] += dw1 * da1 * (float) d3;
            }
        }
        // Finish the same logical K intervals as the SDK. Keep each partial
        // and its ordered FP32 reduction in the owner of the output tile.
        if (--steps_left == 0) {
            const bool first = ks + 1 == steps_per_split;
            const int row = row_blk + mhalf * 16 + gid;
#pragma unroll
            for (int t = 0; t < 2; ++t) {
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float b = first && bias ? bias[row + 8 * (i / 2)] : 0.0f;
                    const float partial = __fadd_rn(facc[t][i], b);
                    merged[t][i] = first ? partial : __fadd_rn(merged[t][i], partial);
                    facc[t][i] = 0;
                }
            }
            steps_left = steps_per_split;
        }
        __syncthreads();
    }

    const int row0 = row_blk + mhalf * 16 + gid;
#pragma unroll
    for (int t = 0; t < 2; ++t) {
        const int c0 = (nt0 + t) * 8 + tid4 * 2;
        if (c0 < N) {
            C[row0 + (size_t)c0 * M] = merged[t][0];
            C[row0 + 8 + (size_t)c0 * M] = merged[t][2];
        }
        if (c0 + 1 < N) {
            C[row0 + (size_t)(c0 + 1) * M] = merged[t][1];
            C[row0 + 8 + (size_t)(c0 + 1) * M] = merged[t][3];
        }
    }
#else
    asm("trap;");
#endif
}
