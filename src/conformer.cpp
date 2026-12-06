// conformer.cpp — FP16 inference using the GEMM backend selected at link time

#include "conformer.h"
#include "common.h"
#include "kernels.h"
#include "gemm.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <utility>

using namespace paraketto;

// ---------------------------------------------------------------------------
// Inference buffer pool
//
// Layout: [aliased region | persistent region | mel_fp32 | argmax | QKV weights]
//
// Subsampling buffers (sub_buf, mel_fp16) are only used at the start of
// encode_gpu(). Conformer buffers (scores, ff_mid, etc.) are only used in the
// subsequent conformer loop. Since their lifetimes don't overlap, they share
// the same GPU memory region ("aliased region"):
//   aliased    = max(subsampling_phase, conformer_phase)
//   persistent = x, pos_enc, decoder/LSTM buffers, mel_fp32
// ---------------------------------------------------------------------------

namespace {

constexpr size_t ALIGN = 256;

// Aligned total bytes for an array of half-element counts
size_t region_bytes(const size_t* sizes, int n) {
    size_t off = 0;
    for (int i = 0; i < n; i++) {
        off = (off + ALIGN - 1) & ~(ALIGN - 1);
        off += sizes[i] * sizeof(half);
    }
    return (off + ALIGN - 1) & ~(ALIGN - 1);
}

struct BufferSizes {
    size_t sub[3];       // subsampling-only buffers (dead after subsampling)
    size_t conf[16];     // conformer-only buffers (unused during subsampling)
    size_t persist[20];  // span both phases or used in decoder
    size_t mel_fp32_elems;
    size_t aliased_bytes;
    size_t persist_bytes;
};

BufferSizes compute_sizes(int max_mel_frames, int T_max, int d_output) {
    // Intermediate spatial dims for the subsampling conv chain:
    // conv.0: stride-2 on (max_mel_frames, 128) → (H2, W2)
    // conv.2: stride-2 on (H2, W2) → (H3, W3)
    int H2 = (max_mel_frames + 2 - 3) / 2 + 1;
    int W2 = (128             + 2 - 3) / 2 + 1;  // 64
    int H3 = (H2              + 2 - 3) / 2 + 1;
    int W3 = (W2              + 2 - 3) / 2 + 1;  // 32

    BufferSizes s;
    size_t sub[3] = {
        (size_t)(SUB_CHANNELS * H3 * W3),       // sub_buf[0]: peak at conv.2 output
        (size_t)(SUB_CHANNELS * H2 * W2),       // sub_buf[1]: peak at conv.0 output
        (size_t)(128 * max_mel_frames),         // mel_fp16
    };
    size_t conf[16] = {
        (size_t)(T_max * D_MODEL),              // ln_out
        (size_t)(T_max * D_FF),                 // ff_mid
        (size_t)(T_max * D_MODEL),              // ff_out
        (size_t)(T_max * 3 * D_MODEL),          // qkv
        (size_t)(N_HEADS * T_max * HEAD_DIM),   // k
        (size_t)(N_HEADS * T_max * HEAD_DIM),   // v
        (size_t)((2 * T_max) * D_MODEL),        // pos_proj
        (size_t)(N_HEADS * T_max * HEAD_DIM),   // q_u
        (size_t)(N_HEADS * T_max * HEAD_DIM),   // q_v_buf
        (size_t)(N_HEADS * T_max * T_max),      // scores
        (size_t)(N_HEADS * T_max * (2*T_max)),  // pos_scores
        (size_t)(N_HEADS * T_max * HEAD_DIM),   // attn_out
        (size_t)(T_max * D_MODEL),              // mhsa_out
        (size_t)(T_max * D_CONV_PW),            // conv_mid
        (size_t)(T_max * D_MODEL),              // conv_glu
        (size_t)(T_max * D_MODEL),              // conv_dw
    };
    size_t persist[20] = {
        (size_t)(T_max * D_MODEL),              // x
        (size_t)((2 * T_max) * D_MODEL),        // pos_enc
        (size_t)(2 * D_PRED),                   // lstm_input
        (size_t)(4 * D_PRED),                   // lstm_gates
        (size_t)D_PRED, (size_t)D_PRED,         // lstm_h[0], lstm_h[1]
        (size_t)D_PRED, (size_t)D_PRED,         // lstm_c[0], lstm_c[1]
        (size_t)D_PRED, (size_t)D_PRED,         // lstm_h_out[0], lstm_h_out[1]
        (size_t)D_PRED, (size_t)D_PRED,         // lstm_c_out[0], lstm_c_out[1]
        (size_t)(T_max * D_JOINT),              // enc_proj_all
        (size_t)D_JOINT, (size_t)D_JOINT,       // dec_proj_buf, joint_act
        (size_t)d_output,                       // joint_out
        (size_t)(4 * D_PRED * 2 * D_PRED),     // lstm_combined_w[0]
        (size_t)(4 * D_PRED * 2 * D_PRED),     // lstm_combined_w[1]
        (size_t)(4 * D_PRED),                   // lstm_combined_bias[0]
        (size_t)(4 * D_PRED),                   // lstm_combined_bias[1]
    };
    std::copy(sub, sub + 3, s.sub);
    std::copy(conf, conf + 16, s.conf);
    std::copy(persist, persist + 20, s.persist);
    s.mel_fp32_elems = (size_t)128 * max_mel_frames;
    s.aliased_bytes  = std::max(region_bytes(s.sub, 3), region_bytes(s.conf, 16));
    s.persist_bytes  = region_bytes(s.persist, 20);
    return s;
}

half* take(char*& cursor, size_t n) {
    cursor = (char*)(((uintptr_t)cursor + ALIGN - 1) & ~(ALIGN - 1));
    half* r = (half*)cursor;
    cursor += n * sizeof(half);
    return r;
}

} // namespace

void CudaModel::allocate_buffers(int max_mel_frames) {
    BufferSizes s = compute_sizes(max_mel_frames, T_max, w->config.d_output);
    constexpr size_t qkv_elements = (size_t)D_MODEL * 3 * D_MODEL;
    size_t pool_bytes = s.aliased_bytes + s.persist_bytes
        + ALIGN + s.mel_fp32_elems * sizeof(float)
        + ALIGN + 2 * sizeof(int)
        + ALIGN + N_BLOCKS * qkv_elements * sizeof(half);
    char* pool;
    CUDA_CHECK(cudaMalloc(&pool, pool_bytes));
    gpu_pool = pool;

    // Aliased region: subsampling buffers and conformer scratch buffers share
    // the same base address. Safe because subsampling runs first, and once x
    // is written to the persistent region the subsampling buffers are never
    // touched again.
    char* sub_cur = pool;
    sub_buf[0] = take(sub_cur, s.sub[0]);
    sub_buf[1] = take(sub_cur, s.sub[1]);
    mel_fp16   = take(sub_cur, s.sub[2]);

    char* conf_cur = pool;  // same base address — intentionally aliased
    ln_out     = take(conf_cur, s.conf[0]);
    ff_mid     = take(conf_cur, s.conf[1]);
    ff_out     = take(conf_cur, s.conf[2]);
    qkv        = take(conf_cur, s.conf[3]);
    k          = take(conf_cur, s.conf[4]);
    v          = take(conf_cur, s.conf[5]);
    pos_proj   = take(conf_cur, s.conf[6]);
    q_u        = take(conf_cur, s.conf[7]);
    q_v_buf    = take(conf_cur, s.conf[8]);
    scores     = take(conf_cur, s.conf[9]);
    pos_scores = take(conf_cur, s.conf[10]);
    attn_out   = take(conf_cur, s.conf[11]);
    mhsa_out   = take(conf_cur, s.conf[12]);
    conv_mid   = take(conf_cur, s.conf[13]);
    conv_glu   = take(conf_cur, s.conf[14]);
    conv_dw    = take(conf_cur, s.conf[15]);

    // Persistent region (after aliased region)
    char* pers_cur = pool + s.aliased_bytes;
    x              = take(pers_cur, s.persist[0]);
    pos_enc        = take(pers_cur, s.persist[1]);
    lstm_input     = take(pers_cur, s.persist[2]);
    lstm_gates     = take(pers_cur, s.persist[3]);
    lstm_h[0]      = take(pers_cur, s.persist[4]);
    lstm_h[1]      = take(pers_cur, s.persist[5]);
    lstm_c[0]      = take(pers_cur, s.persist[6]);
    lstm_c[1]      = take(pers_cur, s.persist[7]);
    lstm_h_out[0]  = take(pers_cur, s.persist[8]);
    lstm_h_out[1]  = take(pers_cur, s.persist[9]);
    lstm_c_out[0]  = take(pers_cur, s.persist[10]);
    lstm_c_out[1]  = take(pers_cur, s.persist[11]);
    enc_proj_all   = take(pers_cur, s.persist[12]);
    dec_proj_buf   = take(pers_cur, s.persist[13]);
    joint_act      = take(pers_cur, s.persist[14]);
    joint_out      = take(pers_cur, s.persist[15]);
    lstm_combined_w[0]    = take(pers_cur, s.persist[16]);
    lstm_combined_w[1]    = take(pers_cur, s.persist[17]);
    lstm_combined_bias[0] = take(pers_cur, s.persist[18]);
    lstm_combined_bias[1] = take(pers_cur, s.persist[19]);

    // mel_fp32 (float, not half) — persistent
    pers_cur = (char*)(((uintptr_t)pers_cur + ALIGN - 1) & ~(ALIGN - 1));
    mel_fp32 = (float*)pers_cur;
    pers_cur += s.mel_fp32_elems * sizeof(float);

    // argmax_out (int[2]) — persistent
    pers_cur = (char*)(((uintptr_t)pers_cur + ALIGN - 1) & ~(ALIGN - 1));
    argmax_out = (int*)pers_cur;
    pers_cur += 2 * sizeof(int);

    // QKV weights remain live throughout encoder inference.
    for (int b = 0; b < N_BLOCKS; b++)
        qkv_w[b] = take(pers_cur, qkv_elements);
    assert(pers_cur <= pool + pool_bytes);
}

void CudaModel::init(const Weights& weights, cudaStream_t s, int max_mel_frames) {
    w = &weights;
    stream = s;
    T_max = max_mel_frames / 8 + 10;  // encoder frames after 8x downsampling

    gemm_init(stream);
    allocate_buffers(max_mel_frames);

    // Pre-concatenate QKV weights using cudaMemcpy2D (72 calls vs 73K row-by-row)
    for (int b = 0; b < N_BLOCKS; b++) {
        size_t dst_pitch = 3 * D_MODEL * sizeof(half);
        size_t src_pitch = D_MODEL * sizeof(half);
        size_t width = D_MODEL * sizeof(half);
        CUDA_CHECK(cudaMemcpy2DAsync(
            qkv_w[b], dst_pitch,
            weights.blocks[b].q_w, src_pitch,
            width, D_MODEL, cudaMemcpyDeviceToDevice, stream));
        CUDA_CHECK(cudaMemcpy2DAsync(
            qkv_w[b] + D_MODEL, dst_pitch,
            weights.blocks[b].k_w, src_pitch,
            width, D_MODEL, cudaMemcpyDeviceToDevice, stream));
        CUDA_CHECK(cudaMemcpy2DAsync(
            qkv_w[b] + 2 * D_MODEL, dst_pitch,
            weights.blocks[b].v_w, src_pitch,
            width, D_MODEL, cudaMemcpyDeviceToDevice, stream));
    }

    // Pre-combine LSTM weights: W_combined[4*D, 2*D] = [W_ih | W_hh] per layer
    // Same cudaMemcpy2D pattern as QKV concatenation above.
    {
        const half* w_ih[2] = { weights.lstm0_w_ih, weights.lstm1_w_ih };
        const half* w_hh[2] = { weights.lstm0_w_hh, weights.lstm1_w_hh };
        const half* bias[2] = { weights.lstm0_bias, weights.lstm1_bias };
        size_t dst_pitch = 2 * D_PRED * sizeof(half);
        size_t src_pitch = D_PRED * sizeof(half);
        size_t width = D_PRED * sizeof(half);
        for (int layer = 0; layer < 2; layer++) {
            // Left half: W_ih
            CUDA_CHECK(cudaMemcpy2DAsync(
                lstm_combined_w[layer], dst_pitch,
                w_ih[layer], src_pitch,
                width, 4 * D_PRED, cudaMemcpyDeviceToDevice, stream));
            // Right half: W_hh
            CUDA_CHECK(cudaMemcpy2DAsync(
                lstm_combined_w[layer] + D_PRED, dst_pitch,
                w_hh[layer], src_pitch,
                width, 4 * D_PRED, cudaMemcpyDeviceToDevice, stream));
            // Pre-add biases: combined_bias = b_ih + b_hh
            residual_add_fp16(bias[layer], bias[layer] + 4 * D_PRED,
                              lstm_combined_bias[layer], 4 * D_PRED, 1.0f, stream);
        }
    }

    CUDA_CHECK(cudaStreamSynchronize(stream));

    // Pre-compute position encoding for T_max (reused via offset for any T <= T_max)
    generate_pos_encoding_gpu(pos_enc, T_max, D_MODEL, stream);

    CUDA_CHECK(cudaStreamSynchronize(stream));
}

// ---------------------------------------------------------------------------
// CudaModel::free
// ---------------------------------------------------------------------------

void CudaModel::free() {
    for (auto& graph : step_graph) {
        if (graph) cudaGraphExecDestroy(graph);
        graph = nullptr;
    }
    if (host_command) cudaFreeHost(host_command);
    if (host_result) cudaFreeHost(host_result);
    if (graph_rows) cudaFree(graph_rows);
    host_command = device_command = host_result = nullptr;
    graph_rows = nullptr;
    first_lstm_state = nullptr;
    gemm_free();
    // All inference buffers are carved from a single pooled allocation
    if (gpu_pool) { cudaFree(gpu_pool); gpu_pool = nullptr; }
}

// GEMM calls use gemm.h interface directly — backend selected at link time.

int CudaModel::encode_gpu(int T_mel) {
    // Local GEMM helpers that capture stream
    auto gnn = [&](const half* X, int m, int k, const half* W, int n, half* Y) {
        gemm_nn(stream, X, m, k, W, n, Y);
    };
    auto gnt = [&](const half* X, int m, int k, const half* W, int n, half* Y) {
        gemm_nt(stream, X, m, k, W, n, Y);
    };
    auto gnn_bias = [&](const half* X, int m, int k, const half* W, int n, const half* bias, half* Y) {
        gemm_nn_bias(stream, X, m, k, W, n, bias, Y);
    };

    // 1. Cast mel to FP16, then transpose
    //    mel_fp32 is [128, T_mel] on GPU
    //    ONNX model transposes to [T_mel, 128] before conv2d
    cast_fp32_to_fp16(mel_fp32, mel_fp16, 128 * T_mel, stream);

    // Transpose mel from [128, T_mel] to [T_mel, 128]
    transpose_fp16(mel_fp16, sub_buf[0], 128, T_mel, stream);
    // sub_buf[0] is now [T_mel, 128] which acts as [C_in=1, H=T_mel, W=128] for conv2d

    // 2. Subsampling: [1, T_mel, 128] → [T', 1024]
    //    conv.0 (1→256, 3x3, s=2) → bias+ReLU
    int H = T_mel, W = 128;
    int H2 = (H + 2 * 1 - 3) / 2 + 1;
    int W2 = (W + 2 * 1 - 3) / 2 + 1;  // 64
    conv2d_fp16(sub_buf[0], w->sub_conv[0].weight, nullptr,
                sub_buf[1], 1, H, W, SUB_CHANNELS, 3, 3, 2, 1, 1, stream);
    bias_relu_nchw_fp16(sub_buf[1], w->sub_conv[0].bias, SUB_CHANNELS, H2 * W2, stream);
    H = H2; W = W2;

    //    conv.2 (depthwise 256, 3x3, s=2) → conv.3 (pointwise 256→256, 1x1) → bias+ReLU
    conv2d_fp16(sub_buf[1], w->sub_conv[2].weight, w->sub_conv[2].bias,
                sub_buf[0], SUB_CHANNELS, H, W, SUB_CHANNELS, 3, 3, 2, 1, SUB_CHANNELS, stream);
    H = (H + 2 * 1 - 3) / 2 + 1;
    W = (W + 2 * 1 - 3) / 2 + 1;   // 32
    // Pointwise 1x1 conv = GEMM: out[256, H*W] = weight[256, 256] @ in[256, H*W]
    gnn(/*X=*/w->sub_conv[3].weight, SUB_CHANNELS, SUB_CHANNELS,
        /*W=*/sub_buf[0], H * W, /*Y=*/sub_buf[1]);
    bias_relu_nchw_fp16(sub_buf[1], w->sub_conv[3].bias, SUB_CHANNELS, H * W, stream);

    //    conv.5 (depthwise 256, 3x3, s=2) → conv.6 (pointwise 256→256, 1x1) → bias+ReLU
    conv2d_fp16(sub_buf[1], w->sub_conv[5].weight, w->sub_conv[5].bias,
                sub_buf[0], SUB_CHANNELS, H, W, SUB_CHANNELS, 3, 3, 2, 1, SUB_CHANNELS, stream);
    H = (H + 2 * 1 - 3) / 2 + 1;   // T' (encoder frames)
    W = (W + 2 * 1 - 3) / 2 + 1;   // 16
    // Pointwise 1x1 conv = GEMM: out[256, H*W] = weight[256, 256] @ in[256, H*W]
    gnn(/*X=*/w->sub_conv[6].weight, SUB_CHANNELS, SUB_CHANNELS,
        /*W=*/sub_buf[0], H * W, /*Y=*/sub_buf[1]);
    bias_relu_nchw_fp16(sub_buf[1], w->sub_conv[6].bias, SUB_CHANNELS, H * W, stream);

    // Reshape [256, H, 16] → [H, 256*16] = [T', 4096] then linear → [T', 1024]
    // This is [C, H, W] → [H, C*W] (permute(1,0,2) + flatten)
    int T = H;  // encoder frames = time dim after 3x stride-2
    reshape_chw_to_hcw_fp16(sub_buf[1], sub_buf[0], SUB_CHANNELS, T, W, stream);
    // sub_buf[0] is now [T, 4096]
    if (w->sub_out_b)
        gnn_bias(sub_buf[0], T, SUB_CHANNELS * W, w->sub_out_w, D_MODEL, w->sub_out_b, x);
    else
        gnn(sub_buf[0], T, SUB_CHANNELS * W, w->sub_out_w, D_MODEL, x);

    // 3. Position encoding: slice from pre-computed T_max encoding
    //    pos_enc for T is at offset (T_max - T) * D_MODEL in the T_max encoding
    half* pos_enc_T = pos_enc + (T_max - T) * D_MODEL;
    int pos_len = 2 * T - 1;

    // 4. Conformer blocks
    for (int blk = 0; blk < N_BLOCKS; blk++) {
        auto& b = w->blocks[blk];

        // --- FF1 (half-step residual) ---
        layer_norm_fp16(x, b.ff1_ln_w, b.ff1_ln_b, ln_out, T, D_MODEL, NORM_EPS, stream);

        // FF1 linear1 + SiLU: [T,1024] × [1024,4096] → [T,4096]
        gnn(ln_out, T, D_MODEL, b.ff1_w1, D_FF, ff_mid);
        silu_inplace_fp16(ff_mid, T * D_FF, stream);

        gnn(ff_mid, T, D_FF, b.ff1_w2, D_MODEL, ff_out);
        residual_add_layer_norm_fp16(x, ff_out, 0.5f,
            b.mhsa_ln_w, b.mhsa_ln_b, ln_out, T, D_MODEL, NORM_EPS, stream);

        {
            // Fused QKV projection: [T, D] × [D, 3D] → [T, 3D]
            gnn(ln_out, T, D_MODEL, qkv_w[blk], 3 * D_MODEL, qkv);

            // Fused split+transpose+bias: [T, 3D] → q_u, q_v (with bias), K, V
            half* K_h = k;
            half* V_h = v;
            split_transpose_qkv_bias_fp16(qkv, b.pos_bias_u, b.pos_bias_v,
                                           q_u, q_v_buf, K_h, V_h,
                                           T, N_HEADS, HEAD_DIM, stream);

            // Position encoding projection
            half* pos_temp = pos_proj;
            gnn(pos_enc_T, pos_len, D_MODEL, b.pos_w, D_MODEL, pos_temp);

            // Position scores via strided batched GEMM
            // Row-major NT: pos_scores[h,T,pos_len] = q_v[h,T,HEAD_DIM] @ pos[h,pos_len,HEAD_DIM]^T
            // pos_temp has non-standard ld=D_MODEL (interleaved heads), stride=HEAD_DIM between heads
            batched_gemm_nt_ex(stream,
                q_v_buf, HEAD_DIM, (long long)T * HEAD_DIM,        // A: [T, HEAD_DIM] per head
                pos_temp, D_MODEL, (long long)HEAD_DIM,            // B: [pos_len, HEAD_DIM] ld=D_MODEL
                pos_scores, pos_len, (long long)T * pos_len,       // C: [T, pos_len] per head
                N_HEADS, T, pos_len, HEAD_DIM);

            float scale = 1.0f / sqrtf((float)HEAD_DIM);

            // Content attention scores: [8, T, T] = q_u @ K^T
            batched_gemm_nt(stream, q_u, K_h, scores,
                            N_HEADS, T, T, HEAD_DIM,
                            (long long)T * HEAD_DIM, (long long)T * HEAD_DIM, (long long)T * T);
            // Fused: (content + pos_skew) * scale + softmax
            fused_score_softmax_fp16(scores, pos_scores, scores,
                                      N_HEADS, T, scale, stream);
            // Weighted sum: [8, T, 128] = scores @ V
            batched_gemm_nn(stream, scores, V_h, attn_out,
                            N_HEADS, T, HEAD_DIM, T,
                            (long long)T * T, (long long)T * HEAD_DIM, (long long)T * HEAD_DIM);
            // Transpose [8, T, 128] → [T, 8, 128] = [T, 1024]
            transpose_0213_fp16(attn_out, ff_out, N_HEADS, T, HEAD_DIM, stream);

            // Output projection
            gnn(ff_out, T, D_MODEL, b.out_w, D_MODEL, mhsa_out);
        }

        // Fused: x += mhsa_out, then ln_out = LN(x)
        residual_add_layer_norm_fp16(x, mhsa_out, 1.0f,
            b.conv_ln_w, b.conv_ln_b, ln_out, T, D_MODEL, NORM_EPS, stream);

        // Pointwise conv1 + GLU
        gnt(ln_out, T, D_MODEL, b.conv_pw1_w, D_CONV_PW, conv_mid);
        glu_fp16(conv_mid, conv_glu, T, D_MODEL, stream);

        // Fused depthwise conv 1D k=9 + SiLU
        depthwise_conv1d_k9_silu_fp16(conv_glu, b.conv_dw_w, b.conv_dw_b,
                                       conv_dw, T, D_MODEL, stream);

        // Pointwise conv2
        gnt(conv_dw, T, D_MODEL, b.conv_pw2_w, D_MODEL, mhsa_out);

        // Fused: x += conv_out, then ln_out = LN(x)
        residual_add_layer_norm_fp16(x, mhsa_out, 1.0f,
            b.ff2_ln_w, b.ff2_ln_b, ln_out, T, D_MODEL, NORM_EPS, stream);

        // FF2 linear1 + SiLU
        gnn(ln_out, T, D_MODEL, b.ff2_w1, D_FF, ff_mid);
        silu_inplace_fp16(ff_mid, T * D_FF, stream);

        gnn(ff_mid, T, D_FF, b.ff2_w2, D_MODEL, ff_out);
        residual_add_layer_norm_fp16(x, ff_out, 0.5f,
            b.final_ln_w, b.final_ln_b, x, T, D_MODEL, NORM_EPS, stream);
    }

    // x now holds encoder output [T, D_MODEL] in FP16

    // Precompute encoder projections for all T frames (used by fused joint kernel)
    gnn_bias(x, T, D_MODEL, w->enc_proj_w, D_JOINT, w->enc_proj_b, enc_proj_all);

    return T;
}

// ---------------------------------------------------------------------------
// TDT decoder — LSTM prediction network + joint network (FP16)
// ---------------------------------------------------------------------------

void CudaModel::decoder_reset() {
    prediction_valid = false;
    CUDA_CHECK(cudaMemsetAsync(lstm_h[0], 0, D_PRED * sizeof(half), stream));
    CUDA_CHECK(cudaMemsetAsync(lstm_c[0], 0, D_PRED * sizeof(half), stream));
    CUDA_CHECK(cudaMemsetAsync(lstm_h[1], 0, D_PRED * sizeof(half), stream));
    CUDA_CHECK(cudaMemsetAsync(lstm_c[1], 0, D_PRED * sizeof(half), stream));
}

half* CudaModel::decode_step(int enc_frame_idx, int prev_token) {
    run_decoder(w->embed_w, prev_token, enc_proj_all + enc_frame_idx * D_JOINT,
                !reuse_prediction_after_blank || !prediction_valid);
    prediction_valid = true;
    return joint_out;
}

void CudaModel::run_decoder(const half* embeddings, int token, const half* encoder_row, bool predict) {
    auto gnn_b = [&](const half* X, int m, int k, const half* W, int n, const half* bias, half* Y) {
        gemm_nn_bias(stream, X, m, k, W, n, bias, Y);
    };
    auto gnt_b = [&](const half* X, int m, int k, const half* W, int n, const half* bias, half* Y) {
        gemm_nt_bias(stream, X, m, k, W, n, bias, Y);
    };

    if (predict) {
        // 1. Embed + concat with h[0] for LSTM0 input: lstm_input = [embed; h[0]]
        embed_concat_fp16(embeddings, token, lstm_h[0], lstm_input, D_PRED, stream);

        // 2. LSTM layer 0 — single GEMM with combined [W_ih|W_hh] weights
        gnt_b(lstm_input, 1, 2 * D_PRED, lstm_combined_w[0], 4 * D_PRED, lstm_combined_bias[0], lstm_gates);
        lstm_cell_fp16(lstm_gates, lstm_c[0], lstm_h_out[0], lstm_c_out[0], D_PRED, stream);

        // 3. Concat h_out[0] with h[1] for LSTM1 input: lstm_input = [h_out[0]; h[1]]
        concat_vectors_fp16(lstm_h_out[0], lstm_h[1], lstm_input, D_PRED, stream);

        // 4. LSTM layer 1 — single GEMM with combined weights
        gnt_b(lstm_input, 1, 2 * D_PRED, lstm_combined_w[1], 4 * D_PRED, lstm_combined_bias[1], lstm_gates);
        lstm_cell_fp16(lstm_gates, lstm_c[1], lstm_h_out[1], lstm_c_out[1], D_PRED, stream);

        // 5. Joint network — GEMMs for dec_proj + out_proj (multi-SM beats single-SM for 2MB weights)
        gnn_b(lstm_h_out[1], 1, D_PRED, w->dec_proj_w, D_JOINT, w->dec_proj_b, dec_proj_buf);
    }
    add_relu_fp16(encoder_row, dec_proj_buf, joint_act, D_JOINT, stream);
    gnn_b(joint_act, 1, D_JOINT, w->out_proj_w, w->config.d_output, w->out_proj_b, joint_out);

}

// Capture a graph per recurrent-buffer parity and predictor-cache state.
// Only the frame and token indices change between replays of a variant.
const int* CudaModel::replay_step(int frame, int token) {
    if (!host_command) {
        CUDA_CHECK(cudaHostAlloc(&host_command, 2 * sizeof(int), cudaHostAllocMapped));
    }
    if (!device_command) CUDA_CHECK(cudaHostGetDevicePointer(&device_command, host_command, 0));
    if (!host_result) CUDA_CHECK(cudaMallocHost(&host_result, 2 * sizeof(int)));
    if (!graph_rows) CUDA_CHECK(cudaMalloc(&graph_rows, (D_JOINT + D_PRED) * sizeof(half)));
    if (!first_lstm_state) first_lstm_state = lstm_h[0];

    bool predict = !reuse_prediction_after_blank || !prediction_valid;
    int variant = 2 * (first_lstm_state != lstm_h[0]) + int(predict);
    if (!step_graph[variant]) {
        cudaGraph_t graph = nullptr;
        CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        try {
            gather_graph_inputs(device_command, enc_proj_all, w->embed_w, graph_rows,
                                graph_rows + D_JOINT, D_JOINT, D_PRED, predict, stream);
            run_decoder(graph_rows + D_JOINT, 0, graph_rows, predict);
            dual_argmax_fp16(joint_out, argmax_out, w->config.n_vocab, w->config.d_output, stream);
            CUDA_CHECK(cudaMemcpyAsync(host_result, argmax_out, 2 * sizeof(int), cudaMemcpyDeviceToHost, stream));
        } catch (...) {
            cudaStreamEndCapture(stream, &graph);
            if (graph) cudaGraphDestroy(graph);
            throw;
        }
        CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
        auto status = cudaGraphInstantiate(&step_graph[variant], graph, 0);
        cudaGraphDestroy(graph);
        CUDA_CHECK(status);
    }
    host_command[0] = frame;
    host_command[1] = token;
    CUDA_CHECK(cudaGraphLaunch(step_graph[variant], stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    prediction_valid = true;
    return host_result;
}

// Swap LSTM state after non-blank token
void CudaModel::decoder_commit() {
    prediction_valid = false;
    std::swap(lstm_h[0], lstm_h_out[0]);
    std::swap(lstm_c[0], lstm_c_out[0]);
    std::swap(lstm_h[1], lstm_h_out[1]);
    std::swap(lstm_c[1], lstm_c_out[1]);
}
