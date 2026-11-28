/* FB-RR research inference in portable C99 (no malloc). Research prototype - NOT a medical device.
 *
 * Two networks:
 *   fbrr_cnn_forward : one P6-T2 member. Input = 216-sample (beat - own template) z-scored window + 28 raw side
 *                      features (standardised inside). The template/morphology features are computed on the PC
 *                      in this release (see README).
 *   fbrr_mlp_forward : one causal RR-only member. Input = 14 raw RR features from fbrr_rr_push().
 * fbrr_rr_push computes the 14 causal RR features incrementally, one beat at a time (samples at 360 Hz).
 */
#ifndef FBRR_INFER_H
#define FBRR_INFER_H
#include <stdint.h>

#define FBRR_WIN 216
#define FBRR_T2_SIDE 28
#define FBRR_RR_SIDE 14
#define FBRR_FS 360.0

typedef struct { const float *c0w, *c0b, *c1w, *c1b, *c2w, *c2b, *l1w, *l1b, *l2w, *l2b, *mean, *std; } fbrr_cnn;
typedef struct { const float *l1w, *l1b, *l2w, *l2b, *mean, *std; } fbrr_mlp;

void fbrr_cnn_forward(const fbrr_cnn *m, const float beat[FBRR_WIN], const float side_raw[FBRR_T2_SIDE], float prob[5]);
void fbrr_mlp_forward(const fbrr_mlp *m, const float feat_raw[FBRR_RR_SIDE], float prob[5]);

#define FBRR_RR_HIST 2048   /* beats kept for the 300 s average (enough up to ~400 bpm) */
typedef struct { int64_t s[FBRR_RR_HIST]; long n; } fbrr_rr_state;
void fbrr_rr_reset(fbrr_rr_state *st);
/* Push the next beat position (sample index). Writes the 14 features; undefined values (first beat) are NaN.
 * Returns 1 when every feature is defined. Uses only this and earlier beats. */
int fbrr_rr_push(fbrr_rr_state *st, int64_t sample, float out[FBRR_RR_SIDE]);
#endif
