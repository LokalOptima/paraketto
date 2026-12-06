// paraketto_cuda.cpp — CUDA runtime for Parakeet V2, V3, and Ultra
//
// Build: make paraketto.cuda
// Usage: ./paraketto.cuda [--weights FILE] audio.wav

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <functional>
#include <string>
#include <thread>
#include <vector>

#include <fcntl.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

#include <cuda_runtime.h>
#include <cuda_fp16.h>
extern "C" {
#include <libavutil/file.h>
#include <libavutil/hash.h>
}
#include "paraketto.h"
#include "diarization.h"
#include "server.h"
#include "gpu_status.h"
#include "model_selection.h"


using namespace paraketto;

// Compute backend name, injected per-binary by the Makefile link recipe
// (CUTLASS FP16 / cuBLAS FP16). Falls back for ad-hoc builds.
#ifndef BACKEND_NAME
#define BACKEND_NAME "unknown backend"
#endif

static void verify_diarizer_download(const std::string& path) {
    AVHashContext* hash = nullptr;
    if (av_hash_alloc(&hash, "sha256") < 0) throw Error("Cannot initialize SHA-256");
    uint8_t* data = nullptr;
    size_t size = 0;
    if (av_file_map(path.c_str(), &data, &size, 0, nullptr) < 0) {
        av_hash_freep(&hash);
        throw Error("Cannot read downloaded diarization weights: " + path);
    }
    av_hash_init(hash);
    av_hash_update(hash, data, size);
    uint8_t digest[65];
    av_hash_final_hex(hash, digest, sizeof(digest));
    av_file_unmap(data, size);
    av_hash_freep(&hash);
    if (std::string(reinterpret_cast<const char*>(digest)) != models::diarizer_sha256)
        throw Error("SHA-256 mismatch for downloaded Nemotron diarization weights");
}

// ---------------------------------------------------------------------------
// main
// ---------------------------------------------------------------------------

static int run(int argc, char** argv) {
    auto usage = [&]() {
        fprintf(stderr,
            "Usage: %s [OPTIONS] <wav_file>...\n"
            "\n"
            "Speech-to-text using Paraketto (CUDA/cuBLAS backend).\n"
            "Accepts 16/24/44.1/48 kHz mono or stereo WAV files (int16 or float32).\n"
            "24/44.1/48 kHz conversion selects CPU or CUDA by duration; both match FFmpeg.\n"
            "Files over 120s split near silence and use batched decoding automatically.\n"
            "Ultra weights need one-time conversion. V2, V3 and diarization weights download on first use.\n"
            "\n"
            "Options:\n"
            "  --model v2|v3|ultra        Model preset [default: ultra]\n"
            "                             v3 and ultra are multilingual (V3 architecture)\n"
            "  --weights FILE             Explicit weights; without --model, detect architecture\n"
            "                             Default: beside executable, then ~/.cache/paraketto/\n"
            "  --diarize                  Print one line per speaker turn (S1, S2, ...)\n"
            "  --jsonl                    With --diarize, write one JSON object per WAV with turns and word timings\n"
            "  --diarization-weights FILE Use a local Nemotron GGUF with --diarize\n"
            "  --diarization-precision q8|fp16   Projection precision for --diarize\n"
            "  --server [[host]:port]     Start HTTP server [default: 0.0.0.0:8080]\n"
            "  -h, --help                 Show this help\n",
            argv[0]);
    };

    if (argc < 2) { usage(); return 1; }

    std::string dir = cache_dir();
    DiarizationOptions diarization_options;
    bool diarize = false;
    bool jsonl = false;
    bool precision_set = false;
    bool custom_weights = false;
    bool explicit_model = false;
    const models::Preset* selected_model = &models::preset("ultra");
    std::string weights_path, diarizer_path;
    std::vector<std::string> wav_files;
    bool server_mode = false;
    bool warmup = false;
    std::string server_host = "0.0.0.0";
    int server_port = 8080;

    for (int i = 1; i < argc; i++) {
        std::string arg = argv[i];
        if (arg == "--help" || arg == "-h") { usage(); return 0; }
        if (arg == "--model") {
            if (i + 1 >= argc || argv[i + 1][0] == '-') {
                fprintf(stderr, "--model requires v2, v3, or ultra.\n");
                return 1;
            }
            try { selected_model = &models::preset(argv[++i]); }
            catch (const std::exception& e) { fprintf(stderr, "%s\n", e.what()); return 1; }
            explicit_model = true;
        } else if (arg == "--weights") {
            if (i + 1 >= argc || !argv[i + 1][0] || argv[i + 1][0] == '-') {
                fprintf(stderr, "--weights requires a file path.\n");
                return 1;
            }
            weights_path = argv[++i];
            custom_weights = true;
        } else if (arg == "--diarize") {
            diarize = true;
        } else if (arg == "--jsonl") {
            jsonl = true;
        } else if (arg == "--diarization-weights") {
            if (i + 1 >= argc || !argv[i+1][0] || argv[i+1][0] == '-')
                throw Error("--diarization-weights requires a file path");
            diarizer_path = argv[++i];
        } else if (arg == "--diarization-precision") {
            std::string precision = i + 1 < argc ? argv[++i] : "";
            if (precision == "q8") diarization_options.precision = DiarizationPrecision::q8;
            else if (precision == "fp16") diarization_options.precision = DiarizationPrecision::fp16;
            else throw Error("--diarization-precision requires q8 or fp16");
            precision_set = true;
        } else if (arg == "--warmup") {
            warmup = true;
        } else if (arg == "--server") {
            server_mode = true;
            if (i + 1 < argc && argv[i + 1][0] != '-') {
                std::string addr = argv[++i];
                auto colon = addr.rfind(':');
                if (colon != std::string::npos) {
                    if (colon > 0) server_host = addr.substr(0, colon);
                    server_port = std::stoi(addr.substr(colon + 1));
                }
            }
        } else if (!arg.empty() && arg[0] == '-') {
            fprintf(stderr, "Unknown option: %s\n", arg.c_str());
            return 1;
        } else {
            wav_files.push_back(arg);
        }
    }

    if (jsonl && !diarize) throw Error("--jsonl requires --diarize");
    if (precision_set && !diarize) throw Error("--diarization-precision requires --diarize");
    if (!diarizer_path.empty() && !diarize) throw Error("--diarization-weights requires --diarize");
    if (server_mode && diarize) {
        fprintf(stderr, "--diarize accepts WAV files in command-line mode.\n");
        return 1;
    }
    if (!server_mode && wav_files.empty()) {
        fprintf(stderr, "No WAV files specified.\n");
        return 1;
    }

    // Custom weights alone declare no checkpoint identity. V3 and Ultra have
    // the same header; only an explicit preset can distinguish their labels.
    if (custom_weights && !explicit_model) selected_model = nullptr;
    std::error_code error;
    auto executable = std::filesystem::read_symlink("/proc/self/exe", error);
    if (error) executable = std::filesystem::absolute(argv[0]);
    auto executable_dir = executable.parent_path().string();
    if (selected_model)
        weights_path = models::weights_path(*selected_model,
            executable_dir, dir, weights_path);

    using clk = std::chrono::high_resolution_clock;
    auto t_main_start = clk::now();

    // Explicit weights are never downloaded or replaced.
    if (!custom_weights) {
        if (selected_model->download_url[0]) {
            ensure_file(weights_path, selected_model->download_url);
        } else if (access(weights_path.c_str(), F_OK) != 0) {
            fprintf(stderr,
                "Ultra weights were not found at %s. No converted Ultra download is published.\n"
                "Prepare them once from the repository:\n"
                "  uvx hf download moondream/parakeet-ultra --revision "
                "73175eb7aeb0d82f1e2a6b53b3aabc10a90bcd0b --local-dir scratch/parakeet-ultra\n"
                "  uv run python scripts/export_ultra_weights.py scratch/parakeet-ultra\n"
                "Place paraketto-ultra-fp16.bin beside this executable or at the path above,\n"
                "or supply --model ultra --weights FILE.\n", weights_path.c_str());
            return 1;
        }
    }
    // Reject bad files and architecture mismatches before any CUDA context or
    // background prefetch starts, including when --weights precedes --model.
    try {
        const int actual = models::read_architecture(weights_path);
        if (selected_model) models::validate_architecture(*selected_model, actual);
    } catch (const std::exception& e) {
        fprintf(stderr, "%s\n", e.what());
        return 1;
    }

    if (diarize) {
        if (diarizer_path.empty()) {
            diarizer_path = models::weights_path(models::diarizer_filename, executable_dir, dir);
            ensure_file(diarizer_path, models::diarizer_url, verify_diarizer_download);
        }
        if (!std::filesystem::is_regular_file(diarizer_path))
            throw Error("Cannot open diarization weights: " + diarizer_path);
    }

    Weights prefetched;
    std::exception_ptr prefetch_error;
    // Prefetch in background while CUDA context inits. An exception must not
    // leave the thread: it is thrown again below, once the thread has ended.
    std::thread prefetch_thread([&]() {
        try { prefetched = Weights::prefetch(weights_path); }
        catch (const Error&) { prefetch_error = std::current_exception(); }
    });

    // Force eager CUDA context initialization (overlaps with weight prefetch)
    cudaFree(0);
    auto t_cuda_init = clk::now();

    if (!server_mode) {
        int wav_fd = open(wav_files[0].c_str(), O_RDONLY);
        if (wav_fd >= 0) { posix_fadvise(wav_fd, 0, 0, POSIX_FADV_WILLNEED); close(wav_fd); }
    }

    prefetch_thread.join();
    if (prefetch_error) std::rethrow_exception(prefetch_error);

    // Validate the file actually mapped by prefetch as well, in case it was
    // replaced between the small header read and the mapping.
    if (selected_model) {
        try { models::validate_architecture(*selected_model, prefetched.config.version); }
        catch (const std::exception& e) { fprintf(stderr, "%s\n", e.what()); return 1; }
    }

    auto t_prefetch = clk::now();

    Pipeline pipeline;
    pipeline.init(std::move(prefetched));
    // Pipeline::transcribe bypasses the batch workspace for single-chunk files.
    if (!server_mode) pipeline.batch.width = MeetingOptions{}.decoder_batch_width;
    std::unique_ptr<Diarizer> diarizer;
    if (diarize) diarizer = std::make_unique<Diarizer>(diarizer_path, diarization_options);
    auto t_init_done = clk::now();


    // Warmup: trigger cublasLt lazy init before timed inference
    {
        std::vector<float> silence(16000, 0.0f);
        pipeline.transcribe(silence.data(), silence.size());
    }

    if (warmup && !server_mode) {
        WavData warmup_wav = read_wav(wav_files[0]);
        if (diarizer) transcribe_meeting(pipeline,*diarizer,warmup_wav.samples.data(),warmup_wav.samples.size());
        else pipeline.transcribe(warmup_wav.samples.data(), warmup_wav.samples.size());
    }

    if (server_mode) {
        auto t_warmup_done = clk::now();

        auto ms = [](auto a, auto b) { return std::chrono::duration<double,std::milli>(b-a).count(); };

        cudaDeviceProp prop;
        cudaGetDeviceProperties(&prop, 0);
        size_t vram_free, vram_total;
        cudaMemGetInfo(&vram_free, &vram_total);

        auto file_size_mb = [](const std::string& path) -> double {
            struct stat st;
            return (stat(path.c_str(), &st) == 0) ? st.st_size / (1024.0 * 1024.0) : 0;
        };
        double weights_mb = file_size_mb(weights_path);
        int    version    = pipeline.weights.config.version;
        const std::string model_label = models::label(selected_model, version);
        double startup_ms = ms(t_main_start, t_warmup_done);
        double vram_total_mb = vram_total / (1024.0 * 1024.0);
        double vram_free_mb  = vram_free  / (1024.0 * 1024.0);

        fprintf(stderr, "\n");
        fprintf(stderr, "model:     %s (architecture v%d)  ·  %s\n",
                model_label.c_str(), version, BACKEND_NAME);
        fprintf(stderr, "weights:   %s (%.0f MB)\n", weights_path.c_str(), weights_mb);
        fprintf(stderr, "device:    %s (compute %d.%d, %.0f MB VRAM, %.0f MB free)\n",
                prop.name, prop.major, prop.minor, vram_total_mb, vram_free_mb);
        fprintf(stderr, "startup:   %.0f ms (cuda=%.0f prefetch=%.0f load=%.0f warmup=%.0f)\n",
                startup_ms, ms(t_main_start, t_cuda_init), ms(t_main_start, t_prefetch),
                ms(t_prefetch, t_init_done), ms(t_init_done, t_warmup_done));
        fprintf(stderr, "endpoints: GET /health | GET /info | POST /transcribe\n");
        fprintf(stderr, "\n");

        // Build the JSON served at GET /info so the web UI (and any client) can
        // show exactly which model version and backend are running.
        char nb[64];
        std::string info = "{";
        info += "\"model\":\"" + json_escape(model_label) + "\",";
        info += "\"model_preset\":\"" + std::string(selected_model ? selected_model->key : "custom") + "\",";
        info += "\"model_architecture\":\"v" + std::to_string(version) + "\",";
        info += "\"version\":" + std::to_string(version) + ",";
        info += "\"backend\":\"" + json_escape(BACKEND_NAME) + "\",";
        info += "\"weights\":\"" + json_escape(weights_path) + "\",";
        snprintf(nb, sizeof nb, "%.0f", weights_mb);      info += "\"weights_mb\":" + std::string(nb) + ",";
        info += "\"device\":\"" + json_escape(prop.name) + "\",";
        info += "\"compute\":\"" + std::to_string(prop.major) + "." + std::to_string(prop.minor) + "\",";
        snprintf(nb, sizeof nb, "%.0f", vram_total_mb);   info += "\"vram_total_mb\":" + std::string(nb) + ",";
        snprintf(nb, sizeof nb, "%.0f", vram_free_mb);    info += "\"vram_free_mb\":" + std::string(nb) + ",";
        snprintf(nb, sizeof nb, "%.0f", startup_ms);      info += "\"startup_ms\":" + std::string(nb);
        info += "}";

        GpuStatus gpu_status;
        auto live_status = [&gpu_status] { return gpu_status.json(); };
        run_server(pipeline, info, server_host, server_port, live_status);
        return 0;
    }

    auto t_ready = clk::now();

    auto ms = [](auto a, auto b) { return std::chrono::duration<double,std::milli>(b-a).count(); };
    fprintf(stderr, "startup: %.0fms (cuda=%.0f prefetch=%.0f load=%.0f)\n",
            ms(t_main_start, t_ready), ms(t_main_start, t_cuda_init),
            ms(t_main_start, t_prefetch),
            ms(t_prefetch, t_init_done));

    // Process all files
    for (size_t fi = 0; fi < wav_files.size(); fi++) {
        auto t_load = clk::now();
        WavData wav = read_wav(wav_files[fi]);
        auto t_loaded = clk::now();
        fprintf(stderr, "audio load/convert: %.1fms\n", ms(t_load, t_loaded));
        double audio_dur = (double)wav.samples.size() / wav.sample_rate;

        auto t0 = clk::now();
        auto progress = [](int i, int n) {
            int w = 30;
            int filled = (i + 1) * w / n;
            fprintf(stderr, "\r  [");
            for (int j = 0; j < w; j++) fputc(j < filled ? '#' : '.', stderr);
            fprintf(stderr, "] %d/%d", i + 1, n);
            if (i + 1 == n) fputc('\n', stderr);
        };
        std::string text;
        if (diarizer) {
            auto meeting = transcribe_meeting(pipeline, *diarizer, wav.samples.data(), wav.samples.size(), progress);
            text = jsonl ? meeting.json() : meeting.speaker_text();
        } else {
            text = pipeline.transcribe(wav.samples.data(), wav.samples.size(), progress);
        }
        auto t1 = clk::now();
        double elapsed = std::chrono::duration<double>(t1 - t0).count();

        {
            if (diarizer && !jsonl && fi > 0) putchar('\n');
            printf("%s\n", text.c_str());
            fprintf(stderr, "%.1fs audio, %.1fms (mel=%.1f enc=%.1f dec=%.1f), %.0fx RTFx\n",
                    audio_dur, elapsed * 1000,
                    pipeline.last_mel_ms, pipeline.last_enc_ms, pipeline.last_dec_ms,
                    audio_dur / elapsed);
        }
    }

    return 0;
}

// The library reports a file it cannot use or a failed GPU call by throwing.
// For the command line that is the end: print the reason and exit 1.
int main(int argc, char** argv) {
    try {
        return run(argc, argv);
    } catch (const std::exception& e) {
        fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
