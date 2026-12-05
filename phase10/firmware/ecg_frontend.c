#include "ecg_frontend.h"

#include <math.h>
#include <string.h>

/* Second-order Butterworth bandpass sections at 360 Hz. */
static const EcgBiquad morphology_band[2] = {
    {0.078762353294933599, 0.1575247065898672, 0.078762353294933599, -1.0670924286357559, 0.38423424744145035},
    {1, -2, 1, -1.9876642211058113, 0.98774172100945645}
};
static const EcgBiquad qrs_band[2] = {
    {0.0067654132571125444, 0.013530826514225089, 0.0067654132571125444, -1.7919338331533654, 0.84122205760775526},
    {1, -2, 1, -1.9193726170801984, 0.92874464520573263}
};

static double filter(EcgBiquad coefficients, double delay[2], double input, int initialize)
{
    if (initialize) {
        double output = input * (coefficients.b0 + coefficients.b1 + coefficients.b2) /
                        (1 + coefficients.a1 + coefficients.a2);
        delay[0] = output - coefficients.b0 * input;
        delay[1] = coefficients.b2 * input - coefficients.a2 * output;
    }
    double output = coefficients.b0 * input + delay[0];
    delay[0] = coefficients.b1 * input - coefficients.a1 * output + delay[1];
    delay[1] = coefficients.b2 * input - coefficients.a2 * output;
    return output;
}

static void reset(EcgFrontend *state)
{
    EcgBiquad notch = state->notch;
    int64_t sample = state->sample;
    memset(state, 0, sizeof(*state));
    state->notch = notch;
    state->sample = sample;
    state->last_candidate = state->last_qrs = state->last_fiducial = -1;
    state->searchback.index = -1;
}

void ecg_init(EcgFrontend *state, unsigned mains_hz)
{
    const double pi = 3.14159265358979323846;
    memset(state, 0, sizeof(*state));
    state->notch.b0 = 1;
    state->sample = -1;
    if (mains_hz == 50 || mains_hz == 60) {
        double angle = 2 * pi * mains_hz / ECG_FS;
        double gain = 1 / (1 + tan(angle / 60)); /* Q = 30 */
        state->notch = (EcgBiquad){gain, -2 * gain * cos(angle), gain,
                                   -2 * gain * cos(angle), 2 * gain - 1};
    }
    reset(state);
}

size_t ecg_state_size(void)
{
    return sizeof(EcgFrontend);
}

static unsigned slot(int64_t sample)
{
    return (unsigned)((uint64_t)sample % ECG_HISTORY);
}

static EcgCandidate localize(const EcgFrontend *state, int64_t index)
{
    EcgCandidate candidate = {index, index, state->integrated[slot(index)], 0};
    double maximum = -1;
    for (int64_t i = index - 90; i <= index; ++i) {
        double amplitude = fabs(state->morphology[slot(i)]);
        if (amplitude > maximum) {
            maximum = amplitude;
            candidate.fiducial = i - 2; /* Same fiducial convention as the Phase 8 detector. */
        }
        if (i >= index - ECG_INTEGRATION) {
            candidate.slope = fmax(candidate.slope, fabs(state->derivative[slot(i)]));
        }
    }
    return candidate;
}

static unsigned accept(EcgFrontend *state, EcgCandidate candidate, int searchback, EcgPeak *out)
{
    const int refractory = ECG_FS / 5;
    if (state->last_qrs >= 0) {
        state->rr[state->rr_next] = candidate.index - state->last_qrs;
        state->rr_next = (state->rr_next + 1) % 8;
        if (state->rr_count < 8) {
            ++state->rr_count;
        }
    }
    state->last_qrs = candidate.index;
    state->last_slope = candidate.slope;
    double rate = searchback ? 0.25 : 0.125;
    state->signal_peak += rate * (candidate.energy - state->signal_peak);
    if (state->last_fiducial >= 0 && candidate.fiducial - state->last_fiducial <= refractory) {
        return 0;
    }
    state->last_fiducial = candidate.fiducial;
    *out = (EcgPeak){candidate.fiducial, state->sample};
    return 1;
}

static unsigned decide(EcgFrontend *state, EcgCandidate candidate, EcgPeak peaks[2])
{
    const int refractory = ECG_FS / 5;
    const int t_wave = 129; /* 360 ms rounded down at 360 Hz */
    double threshold = state->noise_peak + 0.25 * (state->signal_peak - state->noise_peak);
    unsigned count = 0;
    if (state->searchback.index >= 0 && state->rr_count > 0) {
        int64_t sum = 0;
        for (unsigned i = 0; i < state->rr_count; ++i) {
            sum += state->rr[i];
        }
        if (candidate.index - state->last_qrs > 1.66 * sum / state->rr_count &&
            state->searchback.energy > 0.5 * threshold) {
            count += accept(state, state->searchback, 1, peaks);
            state->searchback.index = -1;
        }
    }
    int64_t since_qrs = candidate.index - state->last_qrs;
    if (state->last_qrs >= 0 && since_qrs < refractory) {
        return count;
    }
    int likely_t = state->last_qrs >= 0 && since_qrs < t_wave &&
                   candidate.slope < 0.5 * state->last_slope;
    if (candidate.energy > threshold && !likely_t) {
        count += accept(state, candidate, 0, peaks + count);
        state->searchback.index = -1;
    } else {
        state->noise_peak += 0.125 * (candidate.energy - state->noise_peak);
        if (since_qrs > refractory &&
            (state->searchback.index < 0 || candidate.energy > state->searchback.energy)) {
            state->searchback = candidate;
        }
    }
    return count;
}

unsigned ecg_step(EcgFrontend *state, float mv, uint8_t lead_off,
                  float *filtered, uint8_t *unreliable, EcgPeak peaks[2])
{
    int64_t n = ++state->sample;
    if (lead_off || !isfinite(mv) || fabsf(mv) >= 5.0f) {
        if (state->clean) {
            reset(state);
        }
        *filtered = 0;
        *unreliable = 1;
        return 0;
    }
    if (state->clean < ECG_WARMUP + ECG_CONFIRMATION + 1) {
        ++state->clean;
    }
    int first = state->clean == 1;
    double input = filter(state->notch, state->notch_state, mv, first);
    double broad = filter(morphology_band[0], state->morphology_state[0], input, first);
    broad = filter(morphology_band[1], state->morphology_state[1], broad, first);
    double narrow = filter(qrs_band[0], state->qrs_state[0], input, first);
    narrow = filter(qrs_band[1], state->qrs_state[1], narrow, first);
    state->morphology[slot(n)] = broad;
    *filtered = (float)broad;

    unsigned raw_slot = (unsigned)(n % ECG_FS);
    double previous = state->raw[raw_slot];
    state->raw[raw_slot] = mv;
    state->raw_sum += mv - previous;
    state->raw_squared_sum += (double)mv * mv - previous * previous;
    double mean = state->raw_sum / ECG_FS;
    double variance = state->raw_squared_sum / ECG_FS - mean * mean;
    *unreliable = state->clean <= ECG_WARMUP || variance < 0.02 * 0.02;

    state->narrow[n & 7] = narrow;
    double slope = 0;
    if (state->clean >= 5) {
        slope = (2 * narrow + state->narrow[(n - 1) & 7] -
                 state->narrow[(n - 3) & 7] - 2 * state->narrow[(n - 4) & 7]) / 8;
    }
    double old = state->clean > ECG_INTEGRATION ? state->derivative[slot(n - ECG_INTEGRATION)] : 0;
    state->derivative[slot(n)] = slope;
    state->energy_sum += slope * slope - old * old;
    double energy = fmax(0, state->energy_sum) / ECG_INTEGRATION;
    state->integrated[slot(n)] = energy;
    if (state->clean <= ECG_WARMUP) {
        state->warm_sum += energy;
        state->warm_max = fmax(state->warm_max, energy);
        if (state->clean == ECG_WARMUP) {
            state->signal_peak = 0.25 * state->warm_max;
            state->noise_peak = 0.5 * state->warm_sum / ECG_WARMUP;
        }
    }
    if (state->clean <= ECG_WARMUP + ECG_CONFIRMATION) {
        return 0;
    }

    int64_t center = n - ECG_CONFIRMATION;
    double height = state->integrated[slot(center)];
    if (height <= 0 || (state->last_candidate >= 0 && center - state->last_candidate <= ECG_CONFIRMATION) ||
        height <= state->integrated[slot(center - 1)] || height < state->integrated[slot(center + 1)]) {
        return 0;
    }
    for (int64_t i = center - ECG_CONFIRMATION; i <= n; ++i) {
        if (state->integrated[slot(i)] > height) {
            return 0;
        }
    }
    state->last_candidate = center;
    return decide(state, localize(state, center), peaks);
}

size_t ecg_process(EcgFrontend *state, const float *mv, const uint8_t *lead_off, size_t count,
                   float *filtered, uint8_t *unreliable, EcgPeak *peaks)
{
    size_t total = 0;
    for (size_t i = 0; i < count; ++i) {
        total += ecg_step(state, mv[i], lead_off[i], filtered + i, unreliable + i, peaks + total);
    }
    return total;
}
