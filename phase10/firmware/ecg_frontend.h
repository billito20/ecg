#ifndef ECG_FRONTEND_H
#define ECG_FRONTEND_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define ECG_FS 360
#define ECG_WARMUP (2 * ECG_FS)
#define ECG_INTEGRATION 54
#define ECG_CONFIRMATION 36
#define ECG_HISTORY 128

typedef struct {
    double b0, b1, b2, a1, a2;
} EcgBiquad;

typedef struct {
    int64_t sample;
    int64_t decision;
} EcgPeak;

typedef struct {
    int64_t index, fiducial;
    double energy, slope;
} EcgCandidate;

typedef struct {
    EcgBiquad notch;
    double notch_state[2], morphology_state[2][2], qrs_state[2][2];
    double narrow[8], derivative[ECG_HISTORY], integrated[ECG_HISTORY];
    double morphology[ECG_HISTORY], raw[ECG_FS];
    double energy_sum, raw_sum, raw_squared_sum, warm_max, warm_sum;
    double signal_peak, noise_peak, last_slope;
    int64_t sample, last_candidate, last_qrs, last_fiducial;
    int64_t rr[8];
    unsigned clean, rr_count, rr_next;
    EcgCandidate searchback;
} EcgFrontend;

/* mains_hz accepts 50, 60 or 0 (bypass for comparison). */
void ecg_init(EcgFrontend *state, unsigned mains_hz);
size_t ecg_state_size(void);

/* Advance by one calibrated mV sample. Returns zero, one, or two announced peaks. */
unsigned ecg_step(EcgFrontend *state, float mv, uint8_t lead_off,
                  float *filtered, uint8_t *unreliable, EcgPeak peaks[2]);

/* Convenience entry point for the host. All filter and detector state is shared with ecg_step. */
size_t ecg_process(EcgFrontend *state, const float *mv, const uint8_t *lead_off, size_t count,
                   float *filtered, uint8_t *unreliable, EcgPeak *peaks);

#ifdef __cplusplus
}
#endif

#endif
