// paraketto.h — Public API for paraketto STT library
//
// Usage:
//   #include "paraketto.h"
//   paraketto::Pipeline stt;
//   auto w = paraketto::Weights::prefetch("/path/to/paraketto-fp16.bin");
//   stt.init(std::move(w));
//   std::string text = stt.transcribe(samples, n_samples);
//
// Failures are thrown as paraketto::Error (common.h), never ended with exit().

#pragma once

#include "chunk_decoder.h"
#include "conformer.h"      // CudaModel, Weights, model constants
#include "common.h"      // CUDA_CHECK, mel constants
#include "wav.h"         // read_wav, WavData
#include "mel.h"         // MelSpec
#include "vocab.h"       // VOCAB_V2, VOCAB_V3, detokenize

#include <chrono>
#include <cerrno>
#include <functional>
#include <future>
#include <string>
#include <vector>

#include <sys/stat.h>
#include <unistd.h>
#include <sys/wait.h>

namespace paraketto {

// ---------------------------------------------------------------------------
// Auto-download helpers
// ---------------------------------------------------------------------------

static inline std::string cache_dir() {
    const char* xdg = getenv("XDG_CACHE_HOME");
    if (xdg && xdg[0]) return std::string(xdg) + "/paraketto";
    const char* home = getenv("HOME");
    if (home && home[0]) return std::string(home) + "/.cache/paraketto";
    return ".";
}

static inline void mkdirs(const std::string& path) {
    std::string cur;
    for (size_t i = 0; i < path.size(); i++) {
        cur += path[i];
        if (path[i] == '/')
            mkdir(cur.c_str(), 0755);
    }
    if (!cur.empty() && cur.back() != '/')
        mkdir(cur.c_str(), 0755);
}

static inline void ensure_file(const std::string& path, const char* url,
                               const std::function<void(const std::string&)>& verify = {}) {
    if (access(path.c_str(), F_OK) == 0) return;
    std::string dir = path.substr(0, path.rfind('/'));
    if (dir != path && !dir.empty()) mkdirs(dir);
    std::string temporary = path + ".part.XXXXXX";
    int fd = mkstemp(temporary.data());
    if (fd < 0) throw Error("Cannot create download beside " + path);
    close(fd);
    struct RemoveTemporary {
        const std::string& path;
        ~RemoveTemporary() { unlink(path.c_str()); }
    } cleanup{temporary};
    fprintf(stderr, "Downloading %s\n", path.c_str());
    pid_t pid = fork();
    if (pid < 0) throw Error("Cannot start curl to download " + path);
    if (pid == 0) {
        execlp("curl", "curl", "-#", "-fL", "-o", temporary.c_str(), url, nullptr);
        _exit(127);
    }
    int status;
    pid_t waited;
    do { waited = waitpid(pid, &status, 0); } while (waited < 0 && errno == EINTR);
    if (waited < 0 || !WIFEXITED(status) || WEXITSTATUS(status) != 0)
        throw Error(std::string("Download failed: ") + url);
    if (verify) verify(temporary);
    if (rename(temporary.c_str(), path.c_str()) != 0)
        throw Error("Cannot install downloaded weights at " + path);
}

// ---------------------------------------------------------------------------
// Inference pipeline (CUDA backend)
// ---------------------------------------------------------------------------

struct Pipeline {
    Pipeline() = default;
    Pipeline(const Pipeline&) = delete;
    Pipeline& operator=(const Pipeline&) = delete;

    ChunkDecoder batch;
    int source_chunk = 0;
    Weights weights;
    CudaModel cuda_model;
    MelSpec mel;
    cudaStream_t stream = nullptr;

    // Loads the model onto the GPU. Call once per Pipeline. Throws
    // paraketto::Error when the weights are not this model's or a CUDA call
    // fails; the Pipeline is then only good for destroying, which gives back
    // whatever was allocated, and a new Pipeline may be loaded afterwards.
    void init(Weights&& prefetched) {
        // Taken first, so that the mapping is released whatever fails below.
        weights = prefetched;
        prefetched.mmap_ptr  = nullptr;
        prefetched.mmap_size = 0;

        CUDA_CHECK(cudaStreamCreate(&stream));

        weights.upload(stream);

        mel.init();

        cuda_model.init(weights, stream, MAX_MEL_FRAMES);
    }

    ~Pipeline() {
        cuda_model.free();
        weights.free();
        if (stream) cudaStreamDestroy(stream);
    }

    double last_mel_ms = 0, last_enc_ms = 0, last_dec_ms = 0;

    enum class Phase { preprocessing, encoding, decoding, idle };
    void (*on_phase)(Phase) = nullptr;
    TimestampDiagnostics last_timestamps;

    bool prepare_next_chunk = true;
    using ChunkCallback = std::function<void(int, int)>;

    // Throws paraketto::Error when a CUDA call fails. The Pipeline stays safe
    // to destroy, and to use again if the failure was a passing one such as a
    // full GPU (Error::cuda == cudaErrorMemoryAllocation).
    std::string transcribe(const float* samples, int num_samples,
                           ChunkCallback on_chunk = nullptr, bool timestamp_diagnostics = false) {
        if (batch.width < 1 || batch.width > 64) throw Error("decoder batch width must be 1 through 64");
        batch.reset();
        source_chunk = 0;
        last_timestamps.reset(timestamp_diagnostics,num_samples);
        const int max_chunk_samples = MAX_MEL_FRAMES * HOP;
        if (num_samples <= max_chunk_samples)
            return transcribe_single(samples, num_samples, 0);

        auto splits = find_silence_splits(samples, num_samples);

        std::string result;
        double mel_ms = 0, enc_ms = 0, dec_ms = 0;
        int pos = 0;
        std::future<PreparedChunk> pending;
        int n_chunks = (int)splits.size() + 1;

        batch.collecting = batch.width > 1;
        if (batch.collecting) batch.reserve(cuda_model, std::min(n_chunks,batch.width));
        int published = 0;
        for (int i = 0; i < n_chunks; i++) {
            source_chunk = i;
            int end = (i < (int)splits.size()) ? splits[i] : num_samples;
            int len = end - pos;
            if (len <= 0) { pos = end; continue; }

            int next_end = i + 1 < int(splits.size()) ? splits[i+1] : num_samples;
            std::string chunk_text = transcribe_single(samples + pos, len, pos,
                prepare_next_chunk ? &pending : nullptr, next_end - end);
            mel_ms += last_mel_ms;
            enc_ms += last_enc_ms;
            dec_ms += last_dec_ms;

            bool publish = !batch.collecting || (i+1) % batch.width == 0 || i+1 == n_chunks;
            if (batch.collecting && publish) {
                if (on_phase) on_phase(Phase::decoding);
                auto begin = std::chrono::steady_clock::now();
                chunk_text = batch.decode(cuda_model,last_timestamps);
                dec_ms += std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-begin).count();
                if (on_phase) on_phase(Phase::idle);
            }
            if (!chunk_text.empty()) {
                if (!result.empty()) result += ' ';
                result += chunk_text;
            }
            if (publish && on_chunk) {
                for (; published <= i; ++published) on_chunk(published, n_chunks);
            }
            pos = end;
        }

        last_mel_ms = mel_ms;
        last_enc_ms = enc_ms;
        last_dec_ms = dec_ms;
        fprintf(stderr, "chunked: %d chunks from %.1fs audio\n",
                n_chunks, (double)num_samples / 16000.0);
        return result;
    }

private:
    std::vector<int> find_silence_splits(const float* samples, int num_samples) {
        const int max_chunk    = MAX_MEL_FRAMES * HOP;
        const int target_chunk = 16000 * 100;
        const int search_radius = 16000 * 15;
        const int min_chunk    = 16000 * 20;
        const int energy_win   = 800;

        std::vector<int> splits;
        int pos = 0;

        while (num_samples - pos > max_chunk) {
            int target = pos + target_chunk;
            int lo = std::max(pos + min_chunk, target - search_radius);
            int hi = std::min(num_samples - min_chunk, target + search_radius);
            hi = std::min(hi, pos + max_chunk - energy_win);

            if (lo >= hi) {
                splits.push_back(pos + max_chunk);
                pos += max_chunk;
                continue;
            }

            float min_energy = 1e30f;
            int best = target;
            for (int i = lo; i + energy_win <= hi; i += energy_win / 2) {
                float e = 0;
                for (int j = 0; j < energy_win; j++)
                    e += samples[i + j] * samples[i + j];
                if (e < min_energy) {
                    min_energy = e;
                    best = i + energy_win / 2;
                }
            }
            splits.push_back(best);
            pos = best;
        }
        return splits;
    }

    struct PreparedChunk {
        int frames = 0, valid = 0;
        MelSourceMap source_map;
    };

    PreparedChunk prepare_audio(const float* samples, int count, bool timestamps) {
        PreparedChunk chunk;
        mel.prepare(samples, count, chunk.frames, chunk.valid,
                    timestamps ? &chunk.source_map : nullptr);
        return chunk;
    }

    std::string transcribe_single(const float* samples, int num_samples, int source_offset,
                                  std::future<PreparedChunk>* pending = nullptr, int next_count = 0) {
        last_mel_ms = last_enc_ms = last_dec_ms = 0;
        if (num_samples < HOP * 10) return "";

        auto t_start = std::chrono::high_resolution_clock::now();
        if (on_phase) on_phase(Phase::preprocessing);
        bool timestamps = last_timestamps.enabled;
        PreparedChunk prepared = pending && pending->valid()
            ? pending->get() : prepare_audio(samples, num_samples, timestamps);
        mel.upload(cuda_model.mel_fp32, prepared.frames, prepared.valid, stream);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        auto t_mel = std::chrono::high_resolution_clock::now();

        // The current upload has consumed the host frame buffer. The CPU may
        // now refill it while this stream encodes and decodes the current chunk.
        if (pending && next_count >= HOP * 10) {
            *pending = std::async(std::launch::async,
                [this, next = samples + num_samples, next_count, timestamps] {
                    return prepare_audio(next, next_count, timestamps);
                });
        }
        if (on_phase) on_phase(Phase::encoding);
        int T = cuda_model.encode_gpu(prepared.valid);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        auto t_enc = std::chrono::high_resolution_clock::now();

        if (on_phase && !batch.collecting) on_phase(Phase::decoding);
        int chunk = last_timestamps.enabled ? int(last_timestamps.chunks.size()) : source_chunk;
        if (last_timestamps.enabled)
            last_timestamps.chunks.push_back({chunk,T,source_offset,int64_t(source_offset)+num_samples,std::move(prepared.source_map)});
        std::string text;
        if (batch.collecting) batch.retain(cuda_model,T,chunk);
        else text = decode(T,chunk);
        if (on_phase) on_phase(Phase::idle);
        auto t_dec = std::chrono::high_resolution_clock::now();

        last_mel_ms = std::chrono::duration<double, std::milli>(t_mel - t_start).count();
        last_enc_ms = std::chrono::duration<double, std::milli>(t_enc - t_mel).count();
        last_dec_ms = std::chrono::duration<double, std::milli>(t_dec - t_enc).count();
        return text;
    }

    std::string decode(int enc_len, int chunk) {
        cuda_model.decoder_reset();

        const int blank_id = weights.config.blank_id;
        const int n_vocab  = weights.config.n_vocab;
        const int d_output = weights.config.d_output;
        const char* const* vocab = (weights.config.version == 3) ? VOCAB_V3 : VOCAB_V2;

        std::vector<int> tokens;
        int last_token = blank_id;
        int t = 0, emitted = 0;

        int argmax_host[2];

        while (t < enc_len) {
            if (cuda_model.use_step_graph) {
                const int* result = cuda_model.replay_step(t, last_token);
                argmax_host[0] = result[0];
                argmax_host[1] = result[1];
            } else {
                half* joint_out = cuda_model.decode_step(t, last_token);

                dual_argmax_fp16(joint_out, cuda_model.argmax_out,
                                  n_vocab, d_output, stream);
                CUDA_CHECK(cudaMemcpyAsync(argmax_host, cuda_model.argmax_out,
                                            2 * sizeof(int),
                                            cudaMemcpyDeviceToHost, stream));
                CUDA_CHECK(cudaStreamSynchronize(stream));
            }

            int token = argmax_host[0];
            int step = argmax_host[1];

            if (token != blank_id) {
                cuda_model.decoder_commit();
                tokens.push_back(token);
                last_token = token;
                emitted++;
            }

            int frame = t;
            if (step > 0) { t += step; emitted = 0; }
            else if (token == blank_id || emitted >= 2) { t++; emitted = 0; }
            if (batch.trace_decisions) {
                ++batch.iterations;
                batch.record(chunk,frame,token,step,t-frame);
            }
            if (last_timestamps.enabled && token != blank_id)
                last_timestamps.token(token,vocab[token],chunk,frame,step,t-frame);
        }

        return detokenize(tokens, vocab, weights.config.n_vocab);
    }
};

} // namespace paraketto
