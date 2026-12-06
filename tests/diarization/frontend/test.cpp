#include "diarization/frontend.h"
#include "fe.h" // NeMo-Speech.cpp v0.3.1 reference oracle
#include "gguf.h"
#include "mel.h" // Paraketto model's other projection
#include <nemo_speech/diar.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <random>
#include <sstream>
#include <stdexcept>
#include <tuple>
#include <vector>

using Frontend = paraketto::diarization::Frontend;
using Clock = std::chrono::steady_clock;
static void check(cudaError_t s) {
    if (s != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(s));
}
static void check(nemo_speech_asr_status s) {
    if (s != 0)
        throw std::runtime_error(nemo_speech_asr_last_error());
}
static std::vector<float> load_bank(const char *path) {
    std::unique_ptr<gguf_context, decltype(&gguf_free)> gguf(
        gguf_init_from_file(path, {true, nullptr}), gguf_free);
    if (!gguf)
        throw std::runtime_error("cannot open model");
    const auto t = gguf_find_tensor(gguf.get(), "preprocessor.fb");
    std::vector<float> bank(128 * 257);
    if (t < 0 || gguf_get_tensor_type(gguf.get(), t) != GGML_TYPE_F32 ||
        gguf_get_tensor_size(gguf.get(), t) != bank.size() * sizeof(float))
        throw std::runtime_error("unexpected checkpoint filterbank");
    std::ifstream in(path, std::ios::binary);
    in.exceptions(std::ios::badbit | std::ios::failbit);
    in.seekg(gguf_get_data_offset(gguf.get()) + gguf_get_tensor_offset(gguf.get(), t));
    in.read(reinterpret_cast<char *>(bank.data()), bank.size() * sizeof(float));
    return bank;
}
struct Buffer {
    float *data = nullptr;
    size_t size = 0;
    void reserve(size_t n) {
        if (n > size) {
            if (data)
                check(cudaFree(data));
            data = nullptr;
            size = 0;
            check(cudaMalloc(&data, n * sizeof(float)));
            size = n;
        }
    }
    ~Buffer() {
        if (data)
            cudaFree(data);
    }
};

struct Error {
    size_t n = 0, changed = 0;
    double squared = 0;
    float maximum = 0;
    void compare(const std::vector<float> &ref, const std::vector<float> &actual) {
        if (ref.size() != actual.size())
            throw std::runtime_error("shape differs");
        for (size_t i = 0; i < ref.size(); ++i) {
            float err = std::abs(ref[i] - actual[i]);
            if (!std::isfinite(err))
                throw std::runtime_error("nonfinite mel");
            changed += err != 0;
            squared += double(err) * err;
            maximum = std::max(maximum, err);
        }
        n += ref.size();
    }
    void report(const char *name) const {
        std::cout << name << " values=" << n << " changed=" << changed << " max_abs=" << maximum
                  << " rms=" << (n ? std::sqrt(squared / n) : 0) << "\n";
    }
};
struct Gpu {
    Frontend diar, asr;
    Buffer pcm, mel, secondary;
    cudaStream_t stream{};
    explicit Gpu(const std::vector<float> &bank) {
        check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        check(diar.init(bank.data()));
        std::vector<float> second(128 * 257);
        for (auto e : paraketto::MEL_FILTERBANK)
            second[e.mel * 257 + e.freq] = e.weight;
        check(asr.init(second.data()));
    }
    ~Gpu() {
        cudaStreamDestroy(stream);
    }
    void upload(const float *src, size_t n, int frames) {
        pcm.reserve(n);
        mel.reserve(size_t(frames) * 128);
        check(cudaMemcpyAsync(pcm.data, src, n * sizeof(float), cudaMemcpyHostToDevice, stream));
    }
    std::vector<float> download(Buffer &b, int frames) {
        std::vector<float> out(size_t(frames) * 128);
        check(cudaMemcpyAsync(out.data(), b.data, out.size() * sizeof(float),
                              cudaMemcpyDeviceToHost, stream));
        check(cudaStreamSynchronize(stream));
        return out;
    }
};
static Gpu *active = nullptr;
static Error *verify_stream = nullptr;
static int hook_calls = 0;

// This test-only hook feeds our mel tensor through the real SDK's encoder and
// cache state. Production callers keep mel on device. Return only ready frames.
int produce_new_mel_frames(MelSpectrogramExtractor &fe, const std::vector<float> &audio,
                           size_t base, int64_t first, std::vector<float> &out) {
    using Fn = int (*)(MelSpectrogramExtractor &, const std::vector<float> &, size_t, int64_t,
                       std::vector<float> &);
    static auto ref = reinterpret_cast<Fn>(
        dlsym(RTLD_NEXT,
              "_Z22produce_new_mel_framesR23MelSpectrogramExtractorRKSt6vectorIfSaIfEEmlRS3_"));
    if (!ref)
        throw std::runtime_error("SDK produce_new_mel_frames symbol missing");
    if (!active)
        return ref(fe, audio, base, first, out);
    ++hook_calls;
    const int64_t end = base + audio.size();
    const int64_t limit = end < 256 ? 0 : (end - 256) / 160 + 1;
    if (limit <= first) {
        out.clear();
        return 0;
    }
    const int frames = int(limit - first);
    const int64_t lower = std::max<int64_t>(0, first * 160 - 256);
    if (lower < int64_t(base))
        throw std::runtime_error("audio history missing");
    const size_t n = end - lower;
    active->upload(audio.data() + (lower - base), n, frames);
    check(active->diar.compute(active->pcm.data, n, first * 160 - lower, frames, active->mel.data,
                               active->stream));
    out = active->download(active->mel, frames);
    if (verify_stream) {
        std::vector<float> expected;
        if (ref(fe, audio, base, first, expected) != frames)
            throw std::runtime_error("streaming release count differs");
        verify_stream->compare(expected, out);
    }
    return frames;
}

static void check_case(Gpu &g, MelSpectrogramExtractor &oracle, const std::vector<float> &pcm,
                       Error &errors) {
    int frames;
    std::vector<float> ref;
    oracle.compute(pcm.data(), pcm.size(), ref, frames, true, false);
    g.upload(pcm.data(), pcm.size(), frames);
    check(g.diar.compute(g.pcm.data, pcm.size(), 0, frames, g.mel.data, g.stream));
    errors.compare(ref, g.download(g.mel, frames));
}

struct Event {
    cudaEvent_t value{};
    Event() {
        check(cudaEventCreate(&value));
    }
    ~Event() {
        cudaEventDestroy(value);
    }
};

static void compare_share(Gpu &g, const std::vector<float> &pcm) {
    int n = std::min<int>(pcm.size(), 16000 * 60);
    int nf = n / 160 + 1;
    g.upload(pcm.data(), n, nf);
    g.secondary.reserve(nf * 128);
    auto run = [&](bool dual) {
        if (dual)
            check(g.diar.compute(g.pcm.data, n, 0, nf, g.mel.data, g.stream, &g.asr,
                                 g.secondary.data));
        else {
            check(g.diar.compute(g.pcm.data, n, 0, nf, g.mel.data, g.stream));
            check(g.asr.compute(g.pcm.data, n, 0, nf, g.secondary.data, g.stream));
        }
    };
    run(false);
    auto expected_diar = g.download(g.mel, nf), expected_asr = g.download(g.secondary, nf);
    run(true);
    if (expected_diar != g.download(g.mel, nf) || expected_asr != g.download(g.secondary, nf))
        throw std::runtime_error("dual projection differs from the two independent native passes");
    // Compare the second projection with Paraketto's existing FFT arithmetic on explicitly
    // retained matching frames. Its native per-chunk normalization follows this raw tensor.
    paraketto::MelSpec asr_reference;
    asr_reference.init();
    Buffer normalized;
    normalized.reserve(nf * 128);
    int retained, valid;
    paraketto::MelSourceMap map;
    asr_reference.compute(pcm.data(), n, normalized.data, retained, valid, g.stream, &map);
    std::vector<float> raw(retained * 128);
    check(cudaMemcpyAsync(raw.data(), asr_reference.d_mel, raw.size() * sizeof(float),
                          cudaMemcpyDeviceToHost, g.stream));
    check(cudaStreamSynchronize(g.stream));
    std::vector<float> mapped;
    for (const auto &r : map.keeps) {
        auto begin = expected_asr.begin() + r.source_start_frame * 128;
        mapped.insert(mapped.end(), begin, begin + r.frame_count * 128);
    }
    raw.resize(mapped.size());
    Error shared;
    shared.compare(raw, mapped);
    shared.report("shared_fft_vs_current_asr");
    std::vector<double> times[2];
    Event a, b;
    for (int round = 0; round < 8; ++round)
        for (int mode = 0; mode < 2; ++mode) {
            bool dual = bool(mode ^ (round % 2));
            check(cudaEventRecord(a.value, g.stream));
            for (int i = 0; i < 20; ++i)
                run(dual);
            check(cudaEventRecord(b.value, g.stream));
            check(cudaEventSynchronize(b.value));
            float ms;
            check(cudaEventElapsedTime(&ms, a.value, b.value));
            times[dual].push_back(ms / 20);
        }
    for (int m = 0; m < 2; ++m) {
        std::sort(times[m].begin(), times[m].end());
        std::cout << (m ? "dual" : "independent") << " aligned_frames=" << nf
                  << " kernel_ms=" << .5 * (times[m][3] + times[m][4]) << "\n";
    }
}

using Turn = std::tuple<int, double, double>;
static std::vector<Turn> diarize(nemo_speech_diar_model *model, const std::vector<float> &audio,
                                 int block) {
    nemo_speech_diar_stream *s;
    check(nemo_speech_diar_stream_open(model, &s));
    std::unique_ptr<nemo_speech_diar_stream, decltype(&nemo_speech_diar_stream_close)> guard(
        s, nemo_speech_diar_stream_close);
    for (size_t i = 0; i < audio.size(); i += block)
        check(nemo_speech_diar_stream_push_f32(s, audio.data() + i,
                                               std::min<size_t>(block, audio.size() - i), 16000));
    check(nemo_speech_diar_stream_finish(s));
    size_t count;
    check(nemo_speech_diar_segments(s, nullptr, nullptr, 0, &count));
    std::vector<nemo_speech_diar_segment> seg(count);
    check(nemo_speech_diar_segments(s, nullptr, seg.data(), count, &count));
    std::vector<Turn> out;
    for (auto v : seg)
        out.emplace_back(v.speaker, v.start_time, v.end_time);
    return out;
}
static void compare_session(Gpu &gpu, const char *path, const std::vector<float> &audio) {
    nemo_speech_diar_model_config cfg{};
    cfg.size = sizeof(cfg);
    cfg.model_path = path;
    cfg.gpu = 0;
    cfg.preset = "v3-offline";
    cfg.left_context_frames = -1;
    nemo_speech_diar_model *model;
    check(nemo_speech_diar_create(&cfg, &model));
    std::unique_ptr<nemo_speech_diar_model, decltype(&nemo_speech_diar_destroy)> guard(
        model, nemo_speech_diar_destroy);
    constexpr int block = 16000 * 64 + 13; // deliberately not aligned to either time grid
    auto baseline = diarize(model, audio, block);
    active = &gpu;
    Error e;
    verify_stream = &e;
    auto verified = diarize(model, audio, block);
    verify_stream = nullptr;
    active = nullptr;
    e.report("streamed_meeting");
    std::cout << "speaker_turns reference=" << baseline.size() << " gpu=" << verified.size()
              << " identical=" << (baseline == verified) << " bridge_calls=" << hook_calls << "\n";
    if (!hook_calls || !e.n || e.changed != 0)
        throw std::runtime_error("SDK bridge feature parity failed");
    for (bool native : {false, true, true, false}) {
        active = native ? &gpu : nullptr;
        auto t = Clock::now();
        auto turns = diarize(model, audio, block);
        double seconds = std::chrono::duration<double>(Clock::now() - t).count();
        if (turns != (native ? verified : baseline))
            throw std::runtime_error("speaker turns changed between repetitions");
        std::cout << (native ? "gpu_fe" : "sdk_fe") << " diar_s=" << seconds
                  << " matches_own=" << (turns == (native ? verified : baseline)) << "\n";
    }
    active = nullptr;
    if (baseline != verified)
        throw std::runtime_error("speaker turns changed with GPU frontend");
}
int main(int argc, char **argv) try {
    if (argc != 3) {
        std::cerr << "usage: test_frontend model.gguf 16k.wav\n";
        return 1;
    }
    auto bank = load_bank(argv[1]);
    Gpu gpu(bank);
    MelSpecConfig cfg;
    cfg.n_mels = 128;
    cfg.hann_periodic = false;
    cfg.stft_center_window = true;
    cfg.normalize_per_feature = false;
    MelSpectrogramExtractor oracle(cfg);
    oracle.set_mel_basis(bank.data(), 128, 257);
    Error synthetic;
    std::mt19937 rng(13);
    std::uniform_real_distribution<float> noise(-.5f, .5f);
    for (int n : {1, 159, 160, 161, 255, 256, 257, 511, 512, 513, 128003}) {
        std::vector<float> silence(n);
        check_case(gpu, oracle, silence, synthetic);
        for (int k : {0, n / 2, n - 1}) {
            std::vector<float> impulse(n);
            impulse[k] = .75f;
            check_case(gpu, oracle, impulse, synthetic);
        }
        std::vector<float> random(n);
        for (float &x : random)
            x = noise(rng);
        check_case(gpu, oracle, random, synthetic);
    }
    synthetic.report("synthetic");
    if (synthetic.changed != 0)
        throw std::runtime_error("synthetic mel differs from the SDK");
    std::vector<float> pcm;
    int sr;
    if (!read_wav_mono_16k(argv[2], pcm, sr) || sr != 16000 || pcm.empty())
        throw std::runtime_error("expected nonempty 16 kHz audio");
    compare_share(gpu, pcm);
    compare_session(gpu, argv[1], pcm);
} catch (const std::exception &e) {
    std::cerr << e.what() << "\n";
    return 1;
}
