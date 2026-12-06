// Included by the benchmark copy of kernels.cu. The row-wise LSTM and argmax
// wrappers below use the same device kernels as the scalar decoder.
#include "chunk_decoder.h"
namespace paraketto {
__global__ void prepare_chunk_rows(const RowCommand* commands, const half* table,
                                   const half* encoder, int stride, RecurrentBuffers s,
                                   half* frame_rows, half* concat, bool predict) {
    int r = blockIdx.x;
    RowCommand cmd = commands[r];
    for (int i = threadIdx.x; i < D_PRED; i += blockDim.x) {
        const int ri = r * D_PRED + i;
        if (cmd.commit) {
#pragma unroll
            for (int l = 0; l < 2; ++l) {
                s.h[l][ri] = s.next_h[l][ri];
                s.c[l][ri] = s.next_c[l][ri];
            }
        }
        if (predict) {
            concat[r * 2 * D_PRED + i] = table[cmd.token * D_PRED + i];
            concat[r * 2 * D_PRED + D_PRED + i] = s.h[0][ri];
        }
    }
    for (int i = threadIdx.x; i < D_JOINT; i += blockDim.x) {
        frame_rows[r * D_JOINT + i] = encoder[(size_t(r) * stride + cmd.frame) * D_JOINT + i];
    }
}
void prepare_rows(const RowCommand* cmd, const CudaModel& m, const half* enc,
                  RecurrentBuffers s, half* rows, half* concat, int n, bool predict) {
    prepare_chunk_rows<<<n,256,0,m.stream>>>(cmd,m.w->embed_w,enc,m.T_max,s,rows,concat,predict);
}
void chunk_lstm(const half* gates, const half* c, half* h_out, half* c_out, int n, cudaStream_t stream) {
    lstm_cell_kernel<<<dim3((D_PRED+255)/256,n),256,0,stream>>>(gates,c,h_out,c_out,D_PRED);
}
void chunk_concat(const half* a, const half* b, half* out, int n, cudaStream_t stream) {
    concat_vectors_kernel<<<n,256,0,stream>>>(a,b,out,D_PRED);
}
void chunk_argmax(const half* logits, int2* out, int n, const ModelConfig& cfg, cudaStream_t stream) {
    dual_argmax_kernel<<<n,256,0,stream>>>(logits,reinterpret_cast<int*>(out),cfg.n_vocab,cfg.d_output);
}
}
