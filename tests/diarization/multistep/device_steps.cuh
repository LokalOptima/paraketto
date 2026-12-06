#include "device_steps.h"

namespace paraketto {
__global__ static void reset_cursor(DecoderCursor* cursor, int frames, int blank) {
    *cursor = {0, blank, 0, frames};
}
void reset_decoder_cursor(DecoderCursor* cursor, int frames, int blank, cudaStream_t stream) {
    reset_cursor<<<1, 1, 0, stream>>>(cursor, frames, blank);
}

__global__ static void gather_input_rows(const DecoderCursor* cursor, const half* encoder,
                                         const half* embeddings, half* rows, bool predict) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    // The final group can run past the end. Such slots produce no decision.
    int frame = min(cursor->frame, cursor->limit - 1);
    if (i < D_JOINT) rows[i] = encoder[frame * D_JOINT + i];
    if (predict && i < D_PRED) rows[D_JOINT + i] = embeddings[cursor->token * D_PRED + i];
}
void gather_decoder_inputs(const DecoderCursor* cursor, const half* encoder, const half* embeddings,
                           half* rows, bool predict, cudaStream_t stream) {
    constexpr int width = D_JOINT > D_PRED ? D_JOINT : D_PRED;
    gather_input_rows<<<(width + 255) / 256, 256, 0, stream>>>(cursor, encoder, embeddings, rows, predict);
}

// The whole block participates: the first thread updates the cursor, then
// the block commits both candidate LSTM states if a token was emitted.
__device__ static bool apply_decision(DecoderCursor* cursor, const int* argmax, DecoderDecision* decision,
                                     int blank, half* h0, half* c0, half* h1, half* c1,
                                     const half* next_h0, const half* next_c0, const half* next_h1,
                                     const half* next_c1, cudaGraphConditionalHandle next) {
    __shared__ int commit;
    if (threadIdx.x == 0) {
        int frame = cursor->frame;
        int token = argmax[0], duration = argmax[1];
        commit = frame < cursor->limit && token != blank;
        if (frame >= cursor->limit) {
            *decision = {frame, -1, 0, 0};
        } else {
            if (commit) {
                cursor->token = token;
                ++cursor->emitted;
            }
            int advance = duration;
            if (duration == 0 && (token == blank || cursor->emitted >= 2)) advance = 1;
            if (advance) cursor->emitted = 0;
            cursor->frame += advance;
            *decision = {frame, token, duration, advance};
        }
        if (next) cudaGraphSetConditional(next, commit && cursor->frame < cursor->limit);
    }
    __syncthreads();
    if (commit) {
        for (int i = threadIdx.x; i < D_PRED; i += blockDim.x) {
            h0[i] = next_h0[i]; c0[i] = next_c0[i];
            h1[i] = next_h1[i]; c1[i] = next_c1[i];
        }
    }
    return commit;
}
__global__ static void finish_decision(DecoderCursor* cursor, const int* argmax, DecoderDecision* decision,
                                       int blank, half* h0, half* c0, half* h1, half* c1,
                                       const half* next_h0, const half* next_c0,
                                       const half* next_h1, const half* next_c1, cudaGraphConditionalHandle next) {
    apply_decision(cursor, argmax, decision, blank, h0, c0, h1, c1, next_h0, next_c0, next_h1, next_c1, next);
}
void finish_decoder_decision(DecoderCursor* cursor, const int* argmax, DecoderDecision* decision,
                             int blank, half* h0, half* c0, half* h1, half* c1,
                             const half* next_h0, const half* next_c0,
                             const half* next_h1, const half* next_c1, cudaGraphConditionalHandle next, cudaStream_t stream) {
    finish_decision<<<1, 256, 0, stream>>>(cursor, argmax, decision, blank, h0, c0, h1, c1,
                                            next_h0, next_c0, next_h1, next_c1, next);
}
__global__ static void select_and_advance_kernel(DecoderCursor* cursor, const half* logits, int vocab_size,
    int total, DecoderDecision* decision, const half* encoder, const half* embeddings, half* rows,
    int blank, half* h0, half* c0, half* h1, half* c1, const half* next_h0, const half* next_c0,
    const half* next_h1, const half* next_c1, cudaGraphConditionalHandle next) {
    __shared__ int out[2];
    dual_argmax_block(logits, out, vocab_size, total);
    __syncthreads();
    bool commit = apply_decision(cursor, out, decision, blank, h0, c0, h1, c1,
                                 next_h0, next_c0, next_h1, next_c1, next);
    if (cursor->frame < cursor->limit) {
        for (int i = threadIdx.x; i < D_JOINT; i += blockDim.x)
            rows[i] = encoder[cursor->frame * D_JOINT + i];
        if (commit) {
            for (int i = threadIdx.x; i < D_PRED; i += blockDim.x)
                rows[D_JOINT + i] = embeddings[cursor->token * D_PRED + i];
        }
    }
}

void select_and_advance(DecoderCursor* cursor, const half* logits, int vocab, int total, DecoderDecision* decision,
                        const half* encoder, const half* embeddings, half* rows,
                        int blank, half* h0, half* c0, half* h1, half* c1,
                        const half* next_h0, const half* next_c0, const half* next_h1, const half* next_c1,
                        cudaGraphConditionalHandle next, cudaStream_t stream) {
    select_and_advance_kernel<<<1, 256, 0, stream>>>(cursor, logits, vocab, total, decision,
        encoder, embeddings, rows, blank, h0, c0, h1, c1, next_h0, next_c0, next_h1, next_c1, next);
}

} // namespace paraketto
