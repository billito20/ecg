# Phase 4 — Selected candidate: E602 (frozen, not externally evaluated)

## What it is
| Item | Value |
|---|---|
| Experiment ID | **E602** (config `phase4/configs/E602.json` over `_defaults.json`) |
| Model | Compact 1D CNN (3 conv blocks 16/32/64, BatchNorm, ReLU, max-pool, adaptive pool 8, 64-unit head, dropout 0.3); **48,085 parameters**, 201 kB checkpoint |
| Waveform input | **Only `beat − template`**: the z-scored beat minus the patient's own running template v2, built from earlier beats of the same recording (no absolute waveform) |
| Side inputs (standardised on training beats) | pre-RR, local and average RR and their ratios (timing_v1, no post-RR); rr_v2 (slow robust RR baseline from the previous 32 intervals, RR z-score, previous-interval ratios, irregularity, premature-run count); template-v2 comparison and confidence features (12); two amplitude values (mV) |
| Preprocessing | Causal Butterworth 0.5–40 Hz order 2 (`sosfilt`), 2-sample delay compensation, window [−250, +350] ms, per-beat z-score |
| Future information | **None.** Inputs depend only on samples up to +350 ms after the beat and on earlier beats; no next-beat timing |
| Patient history | Yes: RR history (previous 32 intervals) and morphology history (template of earlier admitted beats); reset per recording |
| Decision latency (input definition) | ≈ 356 ms after the beat annotation (+350 ms window + 2 samples); no real-time system built |
| Training | Weighted cross-entropy (training-only class weights, cap 10), Adam 1e-3, wd 1e-4, batch 256, 12 epochs, noise/drift augmentation, GPU; seeds 42, 1, 2 |
| Final models | Retrained on all 22 development patients: `phase4/final/E602/s{42,1,2}.pt` (+ `.json` metadata); reload in a fresh process reproduces predictions (max \|Δ\| 1.2e-7, argmax agreement 1.0) |
| Frozen for external use | `phase4/FROZEN_CANDIDATE.json` (10 SHA-256 checksums incl. protocol and evaluation script); decision rule = argmax of the mean of the three seeds' softmax |
| Cost (per fold) | Training 35 s on an RTX 3050 Ti; inference 0.067 ms per beat |

## Development performance (5-fold patient-grouped CV, 22 patients, out-of-fold; mean ± SD over 3 seeds)
| Metric | R-NC (non-causal original) | R-C1 (Phase-3 causal combined) | E201 (best template model) | **E602** | E602, 6 seeds |
|---|---:|---:|---:|---:|---:|
| 5-class macro F1 | 0.328 | 0.350 | 0.380 | **0.383** | 0.385 |
| Supported macro F1 (N, S, V, F) | 0.410 ± 0.023 | 0.429 ± 0.005 | 0.475 ± 0.023 | **0.479 ± 0.010** | 0.482 ± 0.008 |
| Supported balanced accuracy | 0.564 | 0.546 | 0.587 | 0.581 | 0.579 |
| S precision / recall / F1 | 0.133 / 0.545 / 0.212 | 0.096 / 0.360 / 0.151 | 0.165 / 0.478 / 0.240 | **0.177 / 0.545 / 0.267** | 0.189 / 0.528 / 0.277 |
| S beats called N | 148 | 340 | 217 | 199 | — |
| N→S rate | 0.078 | 0.067 | 0.052 | **0.046** | 0.039 |
| N false-positive rate | 0.221 | 0.163 | 0.129 | **0.104** | — |
| N F1 | 0.870 | 0.906 | 0.926 | **0.941** | 0.944 |
| V precision / recall / F1 | 0.393 / **0.910** / 0.549 | 0.474 / 0.900 / 0.621 | 0.564 / 0.894 / 0.691 | 0.575 / **0.825** / 0.677 | — / — / 0.671 |
| F recall: 208 held out / other patients | 0.001 / 0.217 | 0.065 / 0.264 | 0.080 / 0.310 | 0.03 / 0.29 | — |
| Q (8 beats) | 0 correct | 0 | 0 | 0 | — |
Seed ensemble (the frozen decision rule), out of fold: supported macro F1 0.481, S recall 0.548, N→S 0.044, V recall 0.830.

## Why it was selected (pre-registered gates, `phase4/PREREGISTRATION.md`)
- Against the primary causal reference R-C1, E602 passes every gate. Paired supported macro F1 +0.029, better in
  4 of 5 folds. It is not worse on any seed. S recall +0.185. N→S −0.021. No blocking F1 regression.
- It is an **S-recovery** result against E201 and E103. With causal inputs it matches the non-causal S recall
  (0.545) with fewer false S alarms.
- Its seed-to-seed SD is about half that of E201.
- Alternatives with better pooled numbers (L602, X701) fail the fold-consistency gate against R-C1 or E602, or add
  complexity without consistent benefit.

## What it does NOT do (read before using it)
- **It is not a uniform improvement.**
  - Against E201, macro F1 is equal (six-seed paired Δ −0.002; better in 2 of 5 folds).
  - Gains concentrate in folds 1–3: patients 207, 115, 118, 223 and 220. Folds 4–5 lose S: patients 209 and 201/202.
- **V sensitivity drops.** Pooled V recall falls from 0.894–0.900 to 0.825.
  - The losses are in patients 207 (0.84 → 0.13, 210 V beats), 118 (0.98 → 0.21) and 215 (0.75 → 0.30).
  - The pre-registered gates did not protect V recall (Amendment 1), so this regression was not blocked.
- **F is not detected.** Recall on held-out patient 208 is 0.03. **Q is unsupported.**
- **Beat positions are expert annotations.** There is no R-peak detector; this is not an end-to-end system.
- **Scores are uncalibrated.**
- **It is not validated** on any external data, hardware or population, and is not a medical device.
