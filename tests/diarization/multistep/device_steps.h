#pragma once
#include "model_defs.h"

namespace paraketto {
struct DecoderCursor {
    int frame, token, emitted, limit;
};
struct DecoderDecision {
    int frame, token, duration, advance;
};

void reset_decoder_cursor(DecoderCursor* cursor, int frames, int blank, cudaStream_t stream);
void gather_decoder_inputs(const DecoderCursor* cursor, const half* encoder, const half* embeddings,
                           half* rows, bool predict, cudaStream_t stream);
void finish_decoder_decision(DecoderCursor* cursor, const int* argmax, DecoderDecision* decision,
                             int blank, half* h0, half* c0, half* h1, half* c1,
                             const half* next_h0, const half* next_c0,
                             const half* next_h1, const half* next_c1, cudaGraphConditionalHandle next, cudaStream_t stream);
void select_and_advance(DecoderCursor* cursor, const half* logits, int vocab, int total, DecoderDecision* decision,
                        const half* encoder, const half* embeddings, half* rows,
                        int blank, half* h0, half* c0, half* h1, half* c1,
                        const half* next_h0, const half* next_c0, const half* next_h1, const half* next_c1,
                        cudaGraphConditionalHandle next, cudaStream_t stream);
}
