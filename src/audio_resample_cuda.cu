#include "audio_resample.h"
#include "common.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>

namespace paraketto {
namespace {

constexpr size_t BLOCK_OUTPUT = 1 << 20;

template<typename T>
__global__ void decode_pcm(const T* input, float* output, int frames, int channels) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= frames * channels) return;
    float value = float(input[i]);
    if (sizeof(T) == 2) value *= 1.0f / 32768.0f;
    output[i] = value;
}

template<int STEP, int PHASES, int TAPS, int LANES, bool FUSED>
__global__ void resample(const float* input, size_t input_start, size_t total_frames, int channels,
                         float* output, int output_count, size_t output_start,
                         const float* filter) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= output_count) return;
    uint64_t position = uint64_t(output_start + i) * STEP;
    int phase = position % PHASES;
    int64_t first = int64_t(position / PHASES) - (TAPS - 1) / 2;
    float sums[LANES] = {};
    float right[LANES] = {};
    #pragma unroll
    for (int tap = 0; tap < TAPS; ++tap) {
        int64_t index = first + tap;
        if (index < 0) index = -index;
        if (index >= int64_t(total_frames)) index = 2 * int64_t(total_frames) - 1 - index;
        float x = input[(index - int64_t(input_start)) * channels];
        float coefficient = filter[tap * PHASES + phase];
        if (FUSED) sums[tap % LANES] = __fmaf_rn(x, coefficient, sums[tap % LANES]);
        else sums[tap % LANES] = __fadd_rn(sums[tap % LANES], __fmul_rn(x, coefficient));
        if (channels == 2) {
            float y = input[(index - int64_t(input_start)) * channels + 1];
            if (FUSED) right[tap % LANES] = __fmaf_rn(y, coefficient, right[tap % LANES]);
            else right[tap % LANES] = __fadd_rn(right[tap % LANES], __fmul_rn(y, coefficient));
        }
    }
    if (LANES == 8) {
        #pragma unroll
        for (int lane = 0; lane < 4; ++lane) {
            sums[lane] = __fadd_rn(sums[lane], sums[lane + 4]);
            right[lane] = __fadd_rn(right[lane], right[lane + 4]);
        }
    }
    if (LANES >= 4) {
        sums[0] = __fadd_rn(sums[0], sums[2]);
        sums[1] = __fadd_rn(sums[1], sums[3]);
        right[0] = __fadd_rn(right[0], right[2]);
        right[1] = __fadd_rn(right[1], right[3]);
    }
    float value = __fadd_rn(sums[0], sums[1]);
    if (channels == 2) value = __fadd_rn(__fmul_rn(value, 0.5f),
                                        __fmul_rn(__fadd_rn(right[0], right[1]), 0.5f));
    int rounded = __float2int_rn(value * 32768.0f);
    rounded = max(-32768, min(32767, rounded));
    output[i] = rounded / 32768.0f;
}

struct Buffers {
    void* raw = nullptr;
    float* decoded = nullptr;
    float* output = nullptr;
    float* filter = nullptr;
    cudaStream_t stream = nullptr;
    ~Buffers() {
        // Synchronize even on a failed transfer/launch before freeing storage.
        if (stream) cudaStreamSynchronize(stream);
        cudaFree(raw);
        cudaFree(decoded);
        cudaFree(output);
        cudaFree(filter);
        if (stream) cudaStreamDestroy(stream);
    }
};

} // namespace

template<int STEP, int PHASES, int TAPS>
static std::vector<float> convert_gpu(const void* pcm, size_t frames, int rate,
                                     int channels, bool float32) {
    if (channels != 1 && channels != 2) fail("Need mono or stereo PCM");
    if (!frames) return {};
    if (frames < 128) fail("Forced CUDA resampling needs at least 128 frames");
    if (!pcm || frames > size_t(std::numeric_limits<int>::max()))
        fail("Audio is too long or has no samples");
    const size_t frame_bytes = channels * (float32 ? sizeof(float) : sizeof(int16_t));
    // Query the reference's exact flush length at a phase-aligned tail. Only
    // this small suffix is processed on the CPU; every output sample is GPU-filtered.
    size_t tail_start = frames > 4096 ? ((frames - 4096) / STEP) * STEP : 0;
    auto tail = resample_to_16k_cpu(static_cast<const char*>(pcm) + tail_start * frame_bytes,
                                       frames - tail_start, rate, channels, float32);
    const size_t output_count = tail_start * PHASES / STEP + tail.size();
    std::vector<float> output(output_count);
    const size_t block_output = std::min(output_count, BLOCK_OUTPUT);
    const size_t max_input = (block_output * STEP + PHASES - 1) / PHASES + 2 * TAPS;
    // Immutable host coefficients are shared safely; device storage remains
    // per conversion so threads/devices cannot invalidate each other's state.
    const auto& reference = ffmpeg_audio_filter(rate);
    const auto& filter = reference.coefficients;
    Buffers buffers;
    CUDA_CHECK(cudaStreamCreateWithFlags(&buffers.stream, cudaStreamNonBlocking));
    CUDA_CHECK(cudaMalloc(&buffers.raw, max_input * frame_bytes));
    CUDA_CHECK(cudaMalloc(&buffers.decoded, max_input * channels * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&buffers.output, block_output * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&buffers.filter, TAPS * PHASES * sizeof(float)));
    CUDA_CHECK(cudaMemcpyAsync(buffers.filter, filter.data(), filter.size() * sizeof(float),
                               cudaMemcpyHostToDevice, buffers.stream));
    for (size_t pos = 0; pos < output_count; pos += block_output) {
        int count = int(std::min(block_output, output_count - pos));
        size_t center = uint64_t(pos) * STEP / PHASES;
        size_t begin = center > TAPS ? center - TAPS : 0;
        size_t end = std::min(frames, uint64_t(pos + count - 1) * STEP / PHASES + TAPS);
        int input_count = int(end - begin);
        CUDA_CHECK(cudaMemcpyAsync(buffers.raw, static_cast<const char*>(pcm) + begin * frame_bytes,
                                   size_t(input_count) * frame_bytes, cudaMemcpyHostToDevice, buffers.stream));
        if (float32)
            decode_pcm<<<(input_count * channels + 255) / 256, 256, 0, buffers.stream>>>(
                static_cast<const float*>(buffers.raw), buffers.decoded, input_count, channels);
        else
            decode_pcm<<<(input_count * channels + 255) / 256, 256, 0, buffers.stream>>>(
                static_cast<const int16_t*>(buffers.raw), buffers.decoded, input_count, channels);
        CUDA_CHECK(cudaGetLastError());
        if (reference.lanes == 8 && reference.fused)
            resample<STEP, PHASES, TAPS, 8, true><<<(count + 255) / 256, 256, 0, buffers.stream>>>(buffers.decoded, begin, frames, channels, buffers.output, count, pos, buffers.filter);
        else if (reference.lanes == 8)
            resample<STEP, PHASES, TAPS, 8, false><<<(count + 255) / 256, 256, 0, buffers.stream>>>(buffers.decoded, begin, frames, channels, buffers.output, count, pos, buffers.filter);
        else if (reference.lanes == 4 && reference.fused)
            resample<STEP, PHASES, TAPS, 4, true><<<(count + 255) / 256, 256, 0, buffers.stream>>>(buffers.decoded, begin, frames, channels, buffers.output, count, pos, buffers.filter);
        else if (reference.lanes == 4)
            resample<STEP, PHASES, TAPS, 4, false><<<(count + 255) / 256, 256, 0, buffers.stream>>>(buffers.decoded, begin, frames, channels, buffers.output, count, pos, buffers.filter);
        else
            resample<STEP, PHASES, TAPS, 2, false><<<(count + 255) / 256, 256, 0, buffers.stream>>>(buffers.decoded, begin, frames, channels, buffers.output, count, pos, buffers.filter);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaMemcpyAsync(output.data() + pos, buffers.output, size_t(count) * sizeof(float),
                                   cudaMemcpyDeviceToHost, buffers.stream));
        CUDA_CHECK(cudaStreamSynchronize(buffers.stream));
    }
    return output;
}

std::vector<float> resample_to_16k_gpu(const void* pcm, size_t frames, int rate,
                                      int channels, bool float32) {
    if (rate == 24000) return convert_gpu<3, 2, 50>(pcm, frames, rate, channels, float32);
    if (rate == 44100) return convert_gpu<441, 160, 92>(pcm, frames, rate, channels, float32);
    if (rate == 48000) return convert_gpu<3, 1, 100>(pcm, frames, rate, channels, float32);
    fail("Need 24, 44.1 or 48 kHz PCM");
}

} // namespace paraketto
