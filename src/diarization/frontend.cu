#include "frontend.h"
#include "frontend_log.cuh"

#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <new>

namespace paraketto::diarization {
namespace {
constexpr int fft = 512;
constexpr int window = 400;
constexpr int window_start = (fft - window) / 2;
constexpr float pi = 3.14159265358979323846f;
constexpr float guard = 1.0f / 16777216.0f;

struct Filterbank {
    uint16_t first[Frontend::bins]{};
    uint16_t length[Frontend::bins]{};
    // Adjacent lanes evaluate adjacent mel bands, each in increasing FFT-bin order.
    float weights[Frontend::fft_bins][Frontend::bins]{};
};
struct FftTables {
    float hann[window];
    float2 twiddle[fft - 1];
};

__device__ int bank_index(int i) {
    return i ^ (i >> 5);
}

__device__ float window_sample(const float *pcm, int64_t samples, int64_t center, int index,
                               const float *hann) {
    const int w = index - window_start;
    const int64_t pos = center + index - fft / 2;
    if (w < 0 || w >= window || pos < 0 || pos >= samples)
        return 0.f;
    float sample = pcm[pos];
    if (pos > 0)
        sample -= __fmul_rn(0.97f, pcm[pos - 1]);
    return sample * hann[w];
}

__device__ float project(const Filterbank &bank, const float *power, int mel) {
    float sum = 0.f;
    const int first = bank.first[mel];
    for (int k = 0; k < bank.length[mel]; ++k)
        sum += __fmul_rn(power[bank_index(first + k)], bank.weights[k][mel]);
    // The CPU oracle uses logf with a 2^-24 additive guard.
    return reference_log(sum + guard);
}

template <bool dual>
__global__ void extract(const float *pcm, int64_t samples, int64_t first_center,
                        const FftTables *tables, const Filterbank *bank, float *output,
                        const Filterbank *second, float *second_output) {
    const int t = threadIdx.x;
    const int64_t center = first_center + int64_t(blockIdx.x) * Frontend::hop;
    __shared__ float real[fft], imag[fft];
    for (int n = t; n < fft; n += fft / 2) {
        const int reversed = bank_index(__brev(n) >> 23);
        real[reversed] = window_sample(pcm, samples, center, n, tables->hann);
        imag[reversed] = 0.f;
    }
    __syncthreads();
#pragma unroll
    for (int half = 1; half < fft; half *= 2) {
        const int j = t & (half - 1);
        const int a = bank_index(2 * (t - j) + j);
        const int b = bank_index(2 * (t - j) + j + half);
        const float2 w = tables->twiddle[half - 1 + j];
        const float br = real[b], bi = imag[b], ar = real[a], ai = imag[a];
        const float tr = __fmul_rn(w.x, br) - __fmul_rn(w.y, bi);
        const float ti = __fmul_rn(w.x, bi) + __fmul_rn(w.y, br);
        real[a] = ar + tr;
        imag[a] = ai + ti;
        real[b] = ar - tr;
        imag[b] = ai - ti;
        __syncthreads();
    }
    for (int n = t; n < Frontend::fft_bins; n += fft / 2) {
        int i = bank_index(n);
        real[i] = __fmul_rn(real[i], real[i]) + __fmul_rn(imag[i], imag[i]);
    }
    __syncthreads();
    const int mel = t & (Frontend::bins - 1);
    const int64_t offset = int64_t(blockIdx.x) * Frontend::bins + mel;
    if (t < Frontend::bins)
        output[offset] = project(*bank, real, mel);
    else if (dual)
        second_output[offset] = project(*second, real, mel);
}
} // namespace

struct Frontend::Tables {
    FftTables fft;
    Filterbank bank;
};

Frontend::~Frontend() {
    if (tables_)
        cudaFree(tables_);
}

cudaError_t Frontend::init(const float *filterbank) {
    if (!filterbank || tables_)
        return cudaErrorInvalidValue;
    std::unique_ptr<Tables> host(new (std::nothrow) Tables{});
    if (!host)
        return cudaErrorMemoryAllocation;
    for (int i = 0; i < window; ++i)
        host->fft.hann[i] = .5f * (1.f - std::cos(2.f * pi * i / (window - 1)));
    // Match the shipped SDK's float recurrence, including roundoff, rather than
    // evaluating each phase independently. Avoid contraction on host and device.
    for (int half = 1; half < fft; half *= 2) {
        const float angle = -pi / half;
        const float wr = std::cos(angle), wi = std::sin(angle);
        float re = 1.f, im = 0.f;
        for (int k = 0; k < half; ++k) {
            host->fft.twiddle[half - 1 + k] = make_float2(re, im);
            volatile float rr = re * wr, ii = im * wi, ri = re * wi, ir = im * wr;
            re = rr - ii;
            im = ri + ir;
        }
    }
    for (int m = 0; m < bins; ++m) {
        const float *row = filterbank + m * fft_bins;
        int first = 0, end = fft_bins;
        while (first < end && row[first] == 0.f)
            ++first;
        while (end > first && row[end - 1] == 0.f)
            --end;
        host->bank.first[m] = first;
        host->bank.length[m] = end - first;
        for (int k = first; k < end; ++k) {
            if (!(row[k] >= 0.f) || !std::isfinite(row[k]))
                return cudaErrorInvalidValue;
            host->bank.weights[k - first][m] = row[k];
        }
    }
    Tables *device = nullptr;
    cudaError_t status = cudaMalloc(&device, sizeof(Tables));
    if (status != cudaSuccess)
        return status;
    status = cudaMemcpy(device, host.get(), sizeof(Tables), cudaMemcpyHostToDevice);
    if (status == cudaSuccess)
        tables_ = device;
    else
        cudaFree(device);
    return status;
}

cudaError_t Frontend::compute(const float *pcm, int64_t samples, int64_t first_center, int frames,
                              float *mel, cudaStream_t stream, const Frontend *second,
                              float *second_mel) const {
    if (!tables_ || samples < 0 || first_center < 0 || frames < 0 ||
        (second != nullptr) != (second_mel != nullptr) ||
        (second && (!second->tables_ || second_mel == mel)))
        return cudaErrorInvalidValue;
    if (!frames)
        return cudaSuccess;
    if (!pcm || !mel || !samples || first_center > samples ||
        int64_t(frames - 1) * hop > samples - first_center ||
        samples > std::numeric_limits<int64_t>::max() - fft)
        return cudaErrorInvalidValue;
    if (second) {
        extract<true><<<frames, fft / 2, 0, stream>>>(pcm, samples, first_center, &tables_->fft,
                                                      &tables_->bank, mel, &second->tables_->bank,
                                                      second_mel);
    } else {
        extract<false><<<frames, fft / 2, 0, stream>>>(pcm, samples, first_center, &tables_->fft,
                                                       &tables_->bank, mel, nullptr, nullptr);
    }
    return cudaGetLastError();
}
} // namespace paraketto::diarization
