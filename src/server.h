// server.h — HTTP server for Parakeet backends (header-only, templated)
//
// PipelineT must expose:
//   std::string transcribe(const float* samples, int num_samples)
//   double last_mel_ms, last_enc_ms, last_dec_ms
#pragma once

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <mutex>
#include <string>
#include <unistd.h>

#include "cpp-httplib/httplib.h"
#include "wav.h"
#include "web_ui.h"

using namespace paraketto;


static inline std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (unsigned char c : s) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b";  break;
            case '\f': out += "\\f";  break;
            case '\n': out += "\\n";  break;
            case '\r': out += "\\r";  break;
            case '\t': out += "\\t";  break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    snprintf(buf, sizeof(buf), "\\u%04x", c);
                    out += buf;
                } else {
                    out += (char)c;
                }
        }
    }
    return out;
}

static thread_local std::string t_log_detail;

static inline void log_request(const httplib::Request& req, const httplib::Response& res) {
    auto now = std::chrono::system_clock::now();
    auto tt = std::chrono::system_clock::to_time_t(now);
    struct tm tm;
    localtime_r(&tt, &tm);
    char ts[20];
    strftime(ts, sizeof(ts), "%H:%M:%S", &tm);

    fprintf(stderr, "%s  %s %s  %d\n", ts, req.method.c_str(), req.path.c_str(), res.status);

    if (!t_log_detail.empty()) {
        fprintf(stderr, "         %s\n", t_log_detail.c_str());
        t_log_detail.clear();
    }
}

template<typename PipelineT>
static void run_server(PipelineT& pipeline,
                       const std::string& info_json, const std::string& host, int port,
                       const std::function<std::string()>& status = {}) {
    httplib::Server svr;
    std::mutex mtx;

    svr.set_logger(log_request);

    svr.Get("/health", [](const httplib::Request&, httplib::Response& res) {
        res.set_content("{\"status\":\"ok\"}", "application/json");
    });

    // Model/backend/device info — lets clients (and the web UI) show exactly
    // what is running, so model and backend mix-ups are visible at a glance.
    svr.Get("/info", [info_json](const httplib::Request&, httplib::Response& res) {
        res.set_content(info_json, "application/json");
    });

    svr.Get("/status", [status](const httplib::Request&, httplib::Response& res) {
        res.set_content(status ? status() : "{\"status\":\"ready\"}", "application/json");
    });

    svr.Post("/shutdown", [&svr](const httplib::Request&, httplib::Response& res) {
        res.set_content("{\"status\":\"shutting down\"}", "application/json");
        svr.stop();
    });

    svr.Get("/", [](const httplib::Request&, httplib::Response& res) {
        res.set_content(web_ui, "text/html");
    });

    svr.Post("/transcribe", [&](const httplib::Request& req, httplib::Response& res) {
        if (!req.has_file("file")) {
            res.status = 400;
            res.set_content("{\"error\":\"missing 'file' field\"}", "application/json");
            return;
        }
        const auto& file = req.get_file_value("file");
        // Bound concurrent conversion buffers and keep each response's stage
        // timings associated with its own inference before unlocking.
        std::lock_guard<std::mutex> lock(mtx);
        WavData wav;
        auto t_load = std::chrono::high_resolution_clock::now();
        try {
            wav = read_wav_from_memory(file.content.data(), file.content.size());
        } catch (const Error& e) {
            res.status = 500;
            res.set_content("{\"error\":\"" + json_escape(e.what()) + "\"}", "application/json");
            return;
        }
        auto t_loaded = std::chrono::high_resolution_clock::now();
        if (wav.samples.empty()) {
            res.status = 400;
            res.set_content("{\"error\":\"invalid WAV (need 16/24/44.1/48 kHz mono or stereo, int16/float32)\"}", "application/json");
            return;
        }

        double audio_dur = (double)wav.samples.size() / wav.sample_rate;
        auto t0 = std::chrono::high_resolution_clock::now();
        std::string text;
        try {
            text = pipeline.transcribe(wav.samples.data(), wav.samples.size());
        } catch (const Error& e) {
            // The server has one model and no way to carry on without it:
            // as before the library threw, say why and end.
            fprintf(stderr, "%s\n", e.what());
            std::exit(1);
        }
        auto t1 = std::chrono::high_resolution_clock::now();
        double elapsed = std::chrono::duration<double>(t1 - t0).count();

        // Stash detail for the logger callback (same thread)
        char detail[256];
        snprintf(detail, sizeof(detail), "audio=%.1fs  inference=%.0fms  RTFx=%.0fx",
                 audio_dur, elapsed * 1000, audio_dur / elapsed);
        t_log_detail = detail;

        std::string body = "{\"text\":\"" + json_escape(text) + "\"";
        body += ",\"audio_duration_s\":" + std::to_string(audio_dur) +
            ",\"inference_time_s\":" + std::to_string(elapsed) +
            ",\"audio_load_time_s\":" + std::to_string(std::chrono::duration<double>(t_loaded - t_load).count()) +
            ",\"mel_ms\":" + std::to_string(pipeline.last_mel_ms) +
            ",\"enc_ms\":" + std::to_string(pipeline.last_enc_ms) +
            ",\"dec_ms\":" + std::to_string(pipeline.last_dec_ms);
        body += "}";
        res.set_content(body, "application/json");
    });

    // Port zero lets a supervising desktop app request a private, unused port.
    if (port == 0) port = svr.bind_to_any_port(host);
    else if (!svr.bind_to_port(host, port)) port = -1;
    if (port < 0) {
        fprintf(stderr, "failed to bind server on %s\n", host.c_str());
        std::exit(1);
    }
    const char* display_host = (host == "0.0.0.0") ? "localhost" : host.c_str();
    fprintf(stderr, "listening on http://%s:%d\n", display_host, port);
    fprintf(stderr, "\n");
    printf("{\"event\":\"ready\",\"port\":%d,\"pid\":%ld}\n", port, static_cast<long>(getpid()));
    fflush(stdout);
    if (!svr.listen_after_bind()) {
        fprintf(stderr, "failed to bind %s:%d\n", host.c_str(), port);
        std::exit(1);
    }
}
