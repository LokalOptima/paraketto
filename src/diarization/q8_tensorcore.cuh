// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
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
static __global__ void skq8_quantize(
    const float * __restrict__ X, int8_t * __restrict__ Aq, float * __restrict__ Ad,
    const int K, const int N) {
    // One WARP per (col, q8-block): lane j owns element j, so the 32-float
    // read is one coalesced 128B transaction and the int8 store one 32B
    // transaction (a thread-per-block version did 32 scalar strided loads and
    // cost 5x the GEMM quantize budget).
    const int KB   = K / 32;
    const int wid  = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    const int lane = threadIdx.x % 32;
    const int ncols = (N + 7) / 8 * 8;  // active column tiles only
    if (wid >= ncols * KB) {
        return;
    }
    const int n = wid / KB, kb = wid % KB;
    int8_t *  q = Aq + (size_t) n * K + kb * 32;
    if (n >= N) {
        // Pad columns: only the scale must be zeroed — the GEMM multiplies the
        // integer MMA result by da, and int math on stale qs bytes is finite,
        // so da == 0 makes the contribution exactly 0.
        if (lane == 0) {
            Ad[(size_t) n * KB + kb] = 0.0f;
        }
        return;
    }
    const float x    = X[(size_t) n * K + kb * 32 + lane];
    float       amax = fabsf(x);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, off));
    }
    const float dv = __fdividef(amax, 127.0f);
    const float id = dv > 0.0f ? __fdividef(1.0f, dv) : 0.0f;
    q[lane]        = (int8_t) roundf(x * id);
    if (lane == 0) {
        Ad[(size_t) n * KB + kb] = dv;
    }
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

// C[M,N] (F32, col stride M) = Wq8 x A. Small-M GEMMs split K over
// blockIdx.y (gridDim.y k-ranges, scales already folded per range); each
// split writes a private plane for deterministic reduction afterward.
static __global__ __launch_bounds__(SKQ8_WARPS * 32, 5) void skq8_gemm(
    const int8_t * __restrict__ Wq, const half * __restrict__ Wd, const int8_t * __restrict__ Aq,
    const float * __restrict__ Ad, const float * __restrict__ bias, float * __restrict__ C,
    const int M, const int N_total, const int K, const int ncols_total /* N padded to 8 */) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int KB   = K / 32;
    const int warp = threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    const int gid  = lane >> 2;  // mma group id (0..7)
    const int tid4 = lane & 3;   // mma thread-in-group (0..3)

    const int k_len = K / gridDim.y;       // multiple of SKQ8_KSTEP (host-enforced)
    const int k0    = blockIdx.y * k_len;

    // grid.z carries independent 64-column output tiles. Keeping them in one
    // launch is essential on high-SM-count GPUs: a typical encoder projection
    // has only 128 row/K-split CTAs and can underfill the device. The old host
    // loop repeated that underfilled launch per tile and serialized the
    // entire outer batch. Pointer rebasing keeps all inner indexing unchanged,
    // including the per-q8-block FP32 accumulation order.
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

    const int nsteps = k_len / SKQ8_KSTEP;

    // Stage `ks` of this block's k-range into buffer ks % STAGES.
    auto issue = [&](int ks) {
        char * buf  = stage[ks % SKQ8_STAGES];
        char * s_w  = buf;
        char * s_a  = buf + SKQ8_STAGE_W;
        char * s_dw = s_a + SKQ8_STAGE_A;
        char * s_da = s_dw + SKQ8_STAGE_DW;
        const int kbyte = k0 + ks * SKQ8_KSTEP;   // k offset in elements (== bytes for s8)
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
        __syncthreads();
    }

    // Write back: C rows mhalf*16 + gid (+8), cols nt*8 + tid4*2 (+1).
    // With a K-split grid, each split writes a private output plane. A
    // follow-up kernel reduces those planes in a fixed order, avoiding the
    // run-to-run numerical drift caused by unordered FP32 atomic additions.
    const int   row0 = row_blk + mhalf * 16 + gid;
    const float b0   = (bias != nullptr && blockIdx.y == 0) ? bias[row0] : 0.0f;
    const float b1   = (bias != nullptr && blockIdx.y == 0) ? bias[row0 + 8] : 0.0f;
#pragma unroll
    for (int t = 0; t < 2; t++) {
        facc[t][0] += b0;
        facc[t][1] += b0;
        facc[t][2] += b1;
        facc[t][3] += b1;
    }
#pragma unroll
    for (int t = 0; t < 2; t++) {
        const int c0 = (nt0 + t) * 8 + tid4 * 2;
        if (gridDim.y > 1) {
            // Plane stride covers the full logical output. `N` is only this
            // grid.z tile's width (<= SKQ8_NPAD), so using it here aliases the
            // next tile whenever N_total > SKQ8_NPAD.
            const size_t split_base = (size_t) blockIdx.y * M * N_total;
            if (c0 < N) {
                C[split_base + row0 + (size_t) c0 * M]     = facc[t][0];
                C[split_base + row0 + 8 + (size_t) c0 * M] = facc[t][2];
            }
            if (c0 + 1 < N) {
                C[split_base + row0 + (size_t) (c0 + 1) * M]     = facc[t][1];
                C[split_base + row0 + 8 + (size_t) (c0 + 1) * M] = facc[t][3];
            }
        } else {
            if (c0 < N) {
                C[row0 + (size_t) c0 * M]     = facc[t][0];
                C[row0 + 8 + (size_t) c0 * M] = facc[t][2];
            }
            if (c0 + 1 < N) {
                C[row0 + (size_t) (c0 + 1) * M]     = facc[t][1];
                C[row0 + 8 + (size_t) (c0 + 1) * M] = facc[t][3];
            }
        }
    }
#else
    asm("trap;");
#endif
}

static __global__ void skq8_reduce_splitk(
    const float * __restrict__ partials, float * __restrict__ dst,
    const int64_t count, const int ksplit) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) {
        return;
    }
    float sum = partials[i];
    for (int split = 1; split < ksplit; ++split) {
        sum += partials[(int64_t) split * count + i];
    }
    dst[i] = sum;
}
