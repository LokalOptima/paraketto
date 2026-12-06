#pragma once
#include <cstddef>

void diar_frontend_workers(int count);

// Scoped to one diarizer thread and its open SDK stream. The PCM must remain
// immutable until the guard is destroyed, including when a stream push fails.
struct DiarFrontendLookahead {
    DiarFrontendLookahead(const float* pcm, std::size_t samples, std::size_t block, bool verify);
    ~DiarFrontendLookahead();
    DiarFrontendLookahead(const DiarFrontendLookahead&) = delete;
    DiarFrontendLookahead& operator=(const DiarFrontendLookahead&) = delete;
};
