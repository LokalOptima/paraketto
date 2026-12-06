#pragma once


enum Phase { other, mel, enc, dec, drained, nphases };
inline int bit(Phase p) { return 1 << static_cast<int>(p); }
struct PhaseStats {
    double seconds[nphases]{};
    unsigned starts[nphases]{};
    double boundary_wait_s=0;
};
void diar_frontend_workers(int count);
constexpr int allow_window_to_finish = 1 << nphases;
extern "C" void phase_reset(int mask);
extern "C" void phase_set(Phase next);
extern "C" PhaseStats phase_stats();
