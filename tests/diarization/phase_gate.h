#pragma once
#include <chrono>
#include <vector>


enum Phase { other, mel, enc, dec, drained, nphases };
inline int bit(Phase p) { return 1 << static_cast<int>(p); }
struct PhaseStats {
    double seconds[nphases]{};
    unsigned starts[nphases]{};
    double boundary_wait_s=0;
};
constexpr int allow_window_to_finish = 1 << nphases;
extern "C" void phase_reset(int mask);
void limit_decoder_windows(int count);
extern "C" void phase_set(Phase next);
extern "C" PhaseStats phase_stats();

struct WindowTiming {
    std::chrono::steady_clock::time_point start, end;
    double encoder_s = 0, decoder_s = 0;
};
void record_windows(unsigned count, unsigned first_capture_window = 0, unsigned capture_count = 0);
std::vector<WindowTiming> take_window_timings();
