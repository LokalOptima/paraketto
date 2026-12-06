// Arrival-order speaker-cache scoring follows NVIDIA NeMo-Speech.cpp v0.3.1.
#include "speaker_cache.h"
#include "common.h"
#include <cub/block/block_radix_sort.cuh>
#include <math_constants.h>
#include <cub/device/device_radix_sort.cuh>
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace paraketto::diarization {
namespace {
constexpr int capacity = 264;
constexpr int speakers = 8;
constexpr int dimensions = 512;
constexpr int max_rows = 2 * capacity;
constexpr int max_candidates = (max_rows + capacity / speakers) * speakers;

struct Buffers {
    float cache[2][capacity][dimensions];
    float probabilities[2][capacity][speakers];
    float joined[max_rows][speakers];
    float scores[max_rows][speakers];
    float keys[2][max_candidates];
    int ids[2][max_candidates];
    int selected[capacity];
};

__global__ void assemble(float* joined, const float* old, const float* native,
                         int rows, int cached, int left, bool seeded) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * speakers) return;
    int row = i / speakers;
    if (row < cached && seeded) {
        joined[i] = old[i];
        return;
    }
    int native_row = row < cached ? row : row + left;
    float value = 0.0f;
    for (int j = 0; j < 8; ++j)
        value += native[(native_row * 8 + j) * speakers + i % speakers];
    joined[i] = value * 0.125f;
}

__global__ void score_rows(const float* probabilities, float* scores, int rows, float floor) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;
    float complement[speakers];
    float sum = 0;
    for (int s = 0; s < speakers; ++s) {
        float p = probabilities[row * speakers + s];
        complement[s] = logf(fmaxf(1.0f - p, floor));
        sum += complement[s];
    }
    for (int s = 0; s < speakers; ++s) {
        float p = probabilities[row * speakers + s];
        scores[row * speakers + s] = p > 0.5f
            ? logf(fmaxf(p, floor)) - complement[s] + sum - logf(0.5f) : -CUDART_INF_F;
    }
}

// Stable descending sorts retain lower frame indices on a score tie.
__global__ void boost_speakers(const float* scores, float* keys, int* ids,
                               int rows, int padding, int min_positive,
                               int strong, int weak, float latest_boost) {
    constexpr int per_thread = 5;
    using Sort = cub::BlockRadixSort<float,128,per_thread,int>;
    __shared__ typename Sort::TempStorage storage;
    __shared__ int positive;
    if (!threadIdx.x) positive = 0;
    __syncthreads();
    int local_count = 0;
    float values[per_thread];
    int indices[per_thread];
    for (int j = 0; j < per_thread; ++j) {
        int f = threadIdx.x * per_thread + j;
        indices[j] = f;
        values[j] = f < rows ? scores[f * speakers + blockIdx.x] : -CUDART_INF_F;
        local_count += values[j] > 0.f;
    }
    atomicAdd(&positive, local_count);
    __syncthreads();
    for (int j = 0; j < per_thread; ++j) {
        if (positive >= min_positive && values[j] <= 0.f) values[j] = -CUDART_INF_F;
        if (indices[j] >= capacity) values[j] += latest_boost;
    }
    Sort(storage).SortDescending(values, indices);
    // Boosting the first k frames preserves their order and the top-k prefix.
    int base = blockIdx.x * (rows + padding);
    for (int j = 0; j < per_thread; ++j) {
        int f = indices[j];
        if (f >= rows) continue;
        int rank = threadIdx.x * per_thread + j;
        if (rank < strong) values[j] -= 2.f * logf(0.5f);
        if (rank < weak) values[j] -= logf(0.5f);
        keys[base + f] = values[j];
        ids[base + f] = base + f;
    }
    if (int(threadIdx.x) < padding) {
        int id = base + rows + threadIdx.x;
        keys[id] = CUDART_INF_F;
        ids[id] = id;
    }
}

__global__ void order_selection(const float* scores, const int* ids, int* selected) {
    using Sort = cub::BlockRadixSort<int,128,3>;
    __shared__ typename Sort::TempStorage storage;
    int keys[3];
    for (int j = 0; j < 3; ++j) {
        int i = 3 * threadIdx.x + j;
        keys[j] = i < capacity && scores[i] != -CUDART_INF_F ? ids[i] : INT_MAX;
    }
    Sort(storage).Sort(keys);
    for (int j = 0; j < 3; ++j) {
        int i = 3 * threadIdx.x + j;
        if (i < capacity) selected[i] = keys[j];
    }
}

__global__ void gather_cache(const int* selected, const float* old, const float* fresh,
                             const float* joined, const float* silence, float* result,
                             float* result_probs, int rows, int cached, int padded_rows) {
    int output = blockIdx.x;
    int flat = selected[output];
    int src = flat == INT_MAX ? rows : flat % padded_rows;
    const float* emb = silence;
    if (src < rows) emb = src < cached ? old + src * dimensions : fresh + (src - cached) * dimensions;
    for (int d = threadIdx.x; d < dimensions; d += blockDim.x)
        result[output * dimensions + d] = emb[d];
    if (threadIdx.x < speakers)
        result_probs[output * speakers + threadIdx.x] = src < rows ? joined[src * speakers + threadIdx.x] : 0.f;
}
}

struct SpeakerCache::Impl {
    CacheScoring scoring;
    Buffers* device = nullptr;
    void* temporary = nullptr;
    size_t temporary_bytes = 0;
    int rows = 0, slot = 0;
    bool seeded = false;
    ~Impl() { if (temporary) cudaFree(temporary); if (device) cudaFree(device); }
};

SpeakerCache::SpeakerCache(CacheScoring scoring) : impl_(std::make_unique<Impl>()) {
    if (scoring.silence_rows_per_speaker < 0 || scoring.silence_rows_per_speaker >= capacity / speakers ||
        !(scoring.probability_floor > 0.f && scoring.probability_floor <= 1.f) ||
        !std::isfinite(scoring.latest_boost) || !std::isfinite(scoring.strong_rate) ||
        !std::isfinite(scoring.weak_rate) || !std::isfinite(scoring.min_positive_rate) ||
        scoring.strong_rate < 0 || scoring.strong_rate > speakers || scoring.weak_rate < 0 ||
        scoring.weak_rate > speakers || scoring.min_positive_rate < 0 || scoring.min_positive_rate > speakers)
        throw std::invalid_argument("invalid Sortformer speaker cache scoring");
    auto& x = *impl_;
    x.scoring = scoring;
    CUDA_CHECK(cudaMalloc(&x.device,sizeof(Buffers)));
    auto* b = x.device;
    CUDA_CHECK(cub::DeviceRadixSort::SortPairsDescending(nullptr,x.temporary_bytes,
        b->keys[0],b->keys[1],b->ids[0],b->ids[1],max_candidates));
    CUDA_CHECK(cudaMalloc(&x.temporary,x.temporary_bytes));
}
SpeakerCache::~SpeakerCache() = default;
void SpeakerCache::reset() { impl_->rows = 0; impl_->slot = 0; impl_->seeded = false; }
int SpeakerCache::frames() const { return impl_->rows; }
const float* SpeakerCache::embeddings() const { return &impl_->device->cache[impl_->slot][0][0]; }

void SpeakerCache::update(const float* embeddings, const float* native, const float* silence,
                          int window, int left, int right, cudaStream_t stream) {
    if (left < 0 || left > 1 || right < 0 || right > 1 || window < left + right ||
        window > capacity + left + right || !embeddings || !native || !silence)
        throw std::invalid_argument("invalid Sortformer cache window");
    int emitted = window - left - right;
    if (!emitted) return;
    auto& x = *impl_;
    auto* b = x.device;
    int rows = x.rows + emitted;
    const float* fresh = embeddings + left * dimensions;
    if (rows <= capacity) {
        CUDA_CHECK(cudaMemcpyAsync(b->cache[x.slot][x.rows],fresh,emitted * dimensions * sizeof(float),
                                   cudaMemcpyDeviceToDevice, stream));
        x.rows = rows;
        return;
    }
    assemble<<<(rows * speakers + 127)/128,128,0,stream>>>(
        &b->joined[0][0], &b->probabilities[x.slot][0][0],native,rows,x.rows,left,x.seeded);
    score_rows<<<(rows+127)/128,128,0,stream>>>(&b->joined[0][0],&b->scores[0][0],rows,x.scoring.probability_floor);
    const auto& sc = x.scoring;
    int padding = sc.silence_rows_per_speaker;
    int available = capacity / speakers - padding;
    boost_speakers<<<speakers,128,0,stream>>>(&b->scores[0][0],b->keys[0],b->ids[0],rows,padding,
        int(available * sc.min_positive_rate),int(available * sc.strong_rate),
        int(available * sc.weak_rate),std::max(0.f,sc.latest_boost));
    int count = speakers * (rows + padding);
    CUDA_CHECK(cub::DeviceRadixSort::SortPairsDescending(x.temporary,x.temporary_bytes,
        b->keys[0],b->keys[1],b->ids[0],b->ids[1],count,0,32,stream));
    order_selection<<<1,128,0,stream>>>(b->keys[1],b->ids[1],b->selected);
    int target = 1 - x.slot;
    gather_cache<<<capacity,256,0,stream>>>(b->selected,&b->cache[x.slot][0][0],fresh,&b->joined[0][0],
        silence,&b->cache[target][0][0],&b->probabilities[target][0][0],rows,x.rows,rows+padding);
    CUDA_CHECK(cudaGetLastError());
    x.slot = target;
    x.rows = capacity;
    x.seeded = true;
}
}
