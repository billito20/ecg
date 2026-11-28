# Phase 8 — pre-registered protocol (written 2026-11-18, before any Phase-8 result)

Amendments after results are appended with a date, never edited in place.

## Scope, data and protections
- **Development research only.** The 22 MIT-BIH development patients (53,111 evaluation beats, 23 records) and the
  same 5 patient-grouped folds. These patients have been used for model selection since Phase 2; nothing here is
  independent validation.
- **Never read:**
  - the frozen MIT-BIH test partition;
  - INCART and anything derived from it;
  - the reserved MIT-BIH Supraventricular database (`phase7/results/RESERVED_EXTERNAL_DATASET.json`).
  No external evaluation is run in Phase 8.
- **Rollback baseline.** `phase7/final/FB-RR` (FB-RR + gain clamp). It is never modified. Its development numbers
  were reproduced exactly from the saved predictions (`phase8/results/phase7_reproduction.json`): confirmation-seed
  supported macro F1 0.5089, macro F1 N,S,V 0.6665.
- **Seeds:** 42/1/2 = selection, 3/4/5 = confirmation (headline). The confirmation seeds re-use the same patients.
- **Patient independence.** Every number is out of fold: each record is processed only by fold models that never saw
  its patient. Detector, quality and noise parameters below are fixed a priori, not tuned.

## Targets
The requested targets (supported macro F1 ≥ 0.80, S precision ≥ 0.70, and so on) are treated as aspirational. Phase 7
evidence makes most of them unattainable on these data:
- F is not learnable (one patient holds 90 % of F beats);
- the 95 % patient-level interval of the current model is ±0.07;
- the morphology contributions vary in sign across patients.

Results are reported against the targets without changing any definition.

## Part 1 — causal real-time pipeline and QRS detector (fixed design, literature parameters)

**Signal and preprocessing.** 360 Hz, calibrated mV. The same causal 0.5–40 Hz filter as training.

**Detector** (Pan–Tompkins family; all filters causal):
- band-pass 5–15 Hz (2nd-order Butterworth, `sosfilt`);
- 5-point causal derivative, squaring, 150 ms moving-window integration;
- **peak picking:** a local maximum of the integrated signal is confirmed 100 ms after it if no larger value occurs
  within ±100 ms (decision delay 100 ms);
- **thresholds:** SPKI/NPKI updated with factor 0.125; threshold 1 = NPKI + 0.25 (SPKI − NPKI); threshold 2 =
  0.5 × threshold 1; learning phase = the first 2 s;
- **refractory period:** 200 ms. In the 200–360 ms window a candidate whose maximum slope is < 50 % of the previous
  QRS's slope is a T wave;
- **search-back:** when no QRS for 1.66 × the mean of the last 8 RR intervals, the largest stored candidate above
  threshold 2 is accepted (reported late; causal);
- **fiducial:** the sample of maximum |0.5–40 Hz filtered signal| in the 150 ms before the integrated peak, minus the
  2-sample filter delay already compensated by the classifier windows.

**Detector evaluation** (ANSI/AAMI EC57-style): a detection matches an annotated beat within ±150 ms. Report
sensitivity, positive predictivity and timing error, per record and pooled, over the 23 development records.

**End-to-end evaluation** (out of fold): detected beats → causal features → fold models → FB-RR decision.
- **Classes:** a matched detection takes its annotated class. An unmatched detection is a **false beat**: any non-N
  prediction on it is a false alarm. An annotated beat with no detection is **missed** (a miss for its class's
  recall; never an alarm).
- **Scope:** only annotated beats in the 53,111-beat evaluation set are scored, so the expert-position run is directly
  comparable.
- **Reported:** class metrics, N→S/N→V/N→F, **false alarms per hour** (non-N output on true-N or false beats ÷
  recording hours), the difference between expert and detected positions, and latency.

**Signal quality and lead-off** (fixed rules, label-free, causal). A beat is "unreliable" and the system abstains (and
keeps it in every denominator) when its window or the preceding 2 s contains any of:
- a flat line (standard deviation < 0.02 mV over 1 s, i.e. lead-off or disconnection);
- saturation (≥ 20 samples at the same extreme value);
- amplitude out of range (window peak-to-peak > 8 mV).

**Noise stress** (seeded synthetic noise, added to the raw mV signal; physiologically plausible orders of magnitude):
- **BW:** baseline wander, 0.25 Hz sinusoid + random walk, 1 mV;
- **MAINS:** 50 Hz, 0.2 mV;
- **EMG:** band-limited (20–150 Hz) Gaussian noise at 6 dB SNR relative to QRS amplitude;
- **MOTION:** random steps (± 1–3 mV, 1 per 20 s) and spikes;
- **LEADOFF:** 5 s of flat signal every 60 s.

Each condition is evaluated with and without the quality rule. Synthetic noise is never treated as new patients.

## Part 2 — bounded improvement loop (≤ 12 rounds; stop rules below)

**Reference:** the Phase-7 FB-RR + gain on matching seeds; expert beat positions for model rounds.

**Candidate pool,** fixed now. A round picks the next candidate whose motivating evidence is present in the results so
far; the selection reason is logged.

| ID | Hypothesis (evidence) | Change | Training |
|---|---|---|---|
| C1 GATE-AVG | the RR-only model is right on most of P6-T2's worst errors (207 S, 230 false V; Phase 7 D) | on valid-template beats p = ½ p(P6-T2) + ½ p(RR-only); invalid → RR-only | none |
| C2 CAL | probabilities are uncalibrated | temperature scaling per path, fitted on the 4 training folds' out-of-fold scores (nested), argmax unchanged unless combined | none |
| C3 UNSUP-ABST | F and Q predictions are almost always wrong (F precision ≈ 0.03) | F or Q output → "unsupported / uncertain" (abstain) | none |
| C4 NOISE-AUG | only if the noise stress shows large degradation | P6-T2 retrained with BW + MAINS + EMG augmentation | 6 seeds |
| C5 DETECTOR-AWARE | only if detected positions degrade classification markedly (> 0.03 macro F1 N,S,V) | P6-T2 and RR-only retrained with ±fiducial jitter matching the measured detector timing error | 6 seeds |

**Promotion of a model change** (C1, C2, C4, C5) requires all of:
- G3–G8 of Phase 6 vs the reference, on the selection AND, separately, the confirmation seeds;
- a confirmation-seed 95 % patient-bootstrap interval for Δ supported macro F1 excluding 0;
- Holm-adjusted exact patient permutation p < 0.05 within the round family;
- **safety:** V recall not lower by > 0.01, and false alarms per hour (detected positions, clean signal) not higher.

**Output policies** (C3 and quality abstention) are judged on full denominators. Adopted only if:
- they lower alarms per hour; and
- they do not reduce S or V recall by more than 0.01 on clean expert-position data.

**Outcomes:** promoted / retained as experimental (positive on both seed groups, gates not met) / rejected.

**Stop rules:**
1. 12 rounds;
2. compute limits;
3. no remaining evidence-supported candidate;
4. a data-integrity or protocol issue.

## Part 3 — ESP32 deployment package

- Export the model weights to C arrays.
- Write a portable C inference implementation, verified against PyTorch on PC (MSVC) on development beats:
  argmax agreement and max |Δ| reported.
- Analyse memory and compute for 1-, 3- and 6-member variants against ESP32 resources.
- Write an Arduino-style firmware example: AD8232 sampling at 360 Hz, ring buffer, lead-off pins, serial export.
- Add a host-side real-time replay of a development record.

**No ESP32 is attached:** no device latency, RAM or power figure is claimed. Simulation and hardware results are kept
separate.
