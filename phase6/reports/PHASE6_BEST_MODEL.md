# Phase 6 — Best development model: P6-T2 (E602 + quarantine template)

## What changed from E602 (exactly one thing)
- The patient's running template uses **quarantine admission**: a beat that passes the v2 gates (timing near the slow
  RR baseline, correlation ≥ 0.95 with the template) is held until the **next** beat arrives.
- It is admitted only if that next interval is 0.85–1.2 × the baseline (no compensatory pause) and the next beat
  correlates ≥ 0.9 with it.
- The template used for any beat contains only beats admitted *before* that beat is processed. It is causal (tested
  on a truncated real record) and uses no labels.
- Everything else is identical to E602: the beat − template waveform channel, causal RR features, the template
  comparison features (computed from the quarantined template), architecture, training and preprocessing.
- Config: `phase6/configs/P6-T2.json`. Code: `src/ecgml/p6template.py`.

## Development results (5 patient-grouped folds, out of fold)
| Metric | E602 (P6-R0), 3 seeds | **P6-T2, 3 seeds** | E602, 6 seeds | **P6-T2, 6 seeds** |
|---|---:|---:|---:|---:|
| Supported macro F1 (N, S, V, F) | 0.479 ± 0.010 | **0.496 ± 0.003** | 0.482 ± 0.008 | **0.493 ± 0.006** |
| 5-class macro F1 | 0.383 | 0.397 | — | — |
| Balanced accuracy (supported / 5-class) | 0.581 / 0.465 | 0.605 / 0.484 | — | — |
| N precision / recall / F1 | 0.992 / 0.896 / 0.941 | 0.992 / 0.896 / 0.942 | — | — |
| S precision / recall / F1 | 0.177 / 0.545 / 0.267 | 0.205 / 0.565 / 0.301 | — / 0.528 / — | — / 0.546 / — |
| V precision / recall / F1 | 0.575 / 0.825 / 0.677 | 0.587 / **0.874** / 0.702 | — / 0.814 / — | — / **0.863** / — |
| F precision / recall | 0.019 / 0.059 | 0.025 / 0.085 | 0.023 / — | 0.026 / — |
| N false-positive rate | 0.104 | 0.104 | — | — |
| N→S / N→V / N→F | 0.046 / 0.037 / 0.022 | 0.040 / 0.038 / 0.026 | 0.039 / 0.037 / 0.022 | 0.036 / 0.041 / 0.023 |
| Q correct (of 8) | 0 | 0 | — | — |
| Per-fold supported macro F1 | 0.47 / 0.63 / 0.63 / 0.66 / 0.64 | 0.50 / 0.67 / 0.65 / 0.67 / 0.64 | — | — |
| V share of admitted template beats | 0.39 % | **0.14 %** | | |
| Record 208: V admitted into the template | 62 | **0** | | |
| Valid-template coverage | 92.3 % | 87.6 % | | |

**Gates** (Phase-6 pre-registration; vs E602 on seeds 42, 1, 2): all pass.
- Paired +0.020, better in 5/5 folds and 3/3 seeds.
- S recall +0.019; N→S −0.006.
- V recall +0.050; N→V +0.001.
- No per-class F1 drop; no patient loses > 0.15.

**Six seeds:** paired +0.014 (4/5 folds), 5/6 seeds not worse, N→V +0.004; all gates still pass.

**Fresh seeds 3–5 alone:** the improvement is smaller (+0.008, 4/5 folds) and N→V rises by +0.007. On those seeds
alone the macro-F1 and V gates are not met. **The gain is real but modest.**

## Per patient (seed-averaged recall, E602 → P6-T2)
- **Gains:** 215 V 0.30 → 0.67 (six seeds 0.31 → 0.74); 208 V 0.92 → 0.99; 208 N 0.71 → 0.81; 106 V 0.87 → 0.95;
  207 V 0.13 → 0.23; 209 S 0.46 → 0.51.
- **Losses** (all < 0.15): 207 S 0.47 → 0.36; 118 V 0.21 → 0.10 (16 beats); 223 V 0.66 → 0.62.
- **Unchanged weaknesses:**
  - 207 V (0.23): bundle-branch rhythm;
  - 201/202 S (0.30): atrial fibrillation/flutter;
  - 230 N (0.65);
  - F;
  - Q.

## Artefacts
- **Final models:** `phase6/final/P6-T2/s{42,1,2}.pt` + `.json`, trained on all 22 development patients; 48,085
  parameters; 201 kB each.
- **Reload:** in a fresh process, predictions are reproduced (max |Δ| 1.2e-7, argmax agreement 1.0;
  `reload_verification.json`).
- **Per-fold checkpoints:** `phase6/runs/P6-T2/checkpoints/` and `phase6/runs/P6-T2R/checkpoints/`.
- **Cost:** training 40 s per fold on an RTX 3050 Ti; inference 0.12 ms per beat.

## Limitations
- **Development evidence only.** INCART has been used, so no untouched external evaluation exists for this model; it
  has not been externally validated.
- **Template dependence:** the model performs poorly without a valid template (supported macro F1 0.26 with history
  removed). Quarantine makes the template invalid slightly more often (12.4 % vs 7.7 % of beats).
- **Unsupported classes:** F is not learnable from these data; Q is unsupported.
- **Uncalibrated scores; expert beat positions; not a medical device.**
