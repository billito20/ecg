# Phase 3 — Generalisation improvement: comparison report

**Scope and rules.** Every experiment below uses only the 22 MIT-BIH **development** patients (53,111 beats) in the
existing 5-fold patient-grouped cross-validation. Each patient is held out exactly once, and every row uses identical
beats, labels and folds. The **frozen MIT-BIH test result (phase 1) is unchanged and was not reused**. **INCART was not
used to train, select or tune anything**; only its coverage was inspected. Beats are taken at reference annotation
locations, and scores are uncalibrated. Nothing here supports a medical or real-time readiness claim.

Configuration: [`configs/phase3.json`](../../configs/phase3.json) (version phase3-v2; v1 kept as `phase3_v1.json`).
All thresholds were fixed before any result. Full tables, generated from saved metrics: [PHASE3_TABLES.md](PHASE3_TABLES.md).
Machine-readable: `phase3_summary.json`. Per-experiment metrics, out-of-fold predictions, confusion matrices and logs:
`reports/phase3/cv/<experiment>/`. Per-fold checkpoints: `models/phase3/<experiment>/`.

**Models.**
- Logistic regression: CPU, deterministic, one run per configuration.
- Compact CNN: 3 seeds (42, 1, 2), reported as mean ± SD, all trained on the GPU (RTX 3050 Ti). The original
  configuration was re-run on the GPU so every CNN comparison uses one device.
- Device check: GPU − CPU on the original configuration = −0.005 supported macro F1 (paired per fold, within seed noise).
  Nine phase-3 CPU runs that completed before the switch agree with the GPU runs within 0.006.

**Metrics.** The "5-class" values average all present classes (Q has only 8 beats). "Supported" values cover N, S, V
and F; they are supplementary and always shown next to the 5-class values. "Paired Δ" compares the same held-out
patients fold by fold; for the CNN, results are averaged over seeds first.

## Summary

| Configuration | CNN 5-class macro F1 | CNN supported macro F1 | CNN supported bal. acc. | CNN S recall | LR supported macro F1 | LR S recall |
|---|---:|---:|---:|---:|---:|---:|
| 1. Original | 0.328 ± 0.019 | 0.410 ± 0.023 | 0.564 ± 0.011 | 0.545 ± 0.026 | 0.409 | 0.530 |
| 2. + patient-relative | **0.363 ± 0.023** | **0.454 ± 0.029** | 0.553 ± 0.016 | 0.408 ± 0.035 | 0.407 | 0.396 |
| 3a. Window +350 ms | 0.324 ± 0.024 | 0.405 ± 0.030 | 0.537 ± 0.015 | 0.447 ± 0.038 | 0.398 | 0.433 |
| 3b. + no post-RR | 0.310 ± 0.005 | 0.388 ± 0.006 | 0.529 ± 0.022 | 0.424 ± 0.091 | 0.381 | 0.411 |
| 3c. + causal filter (= fully causal) | 0.305 ± 0.011 | 0.382 ± 0.013 | 0.519 ± 0.020 | 0.421 ± 0.054 | 0.392 | 0.439 |
| 4. Combined: causal + patient-relative | 0.350 ± 0.008 | 0.429 ± 0.005 | 0.546 ± 0.009 | 0.360 ± 0.018 | 0.428 | 0.441 |

**Overall answer.**
- **Patient-relative features improved macro F1 for the CNN**, consistently across held-out patient groups.
- **They did not improve balanced accuracy**, and they **lowered S (supraventricular) recall**.
- **The gain is fewer false alarms, not more detected arrhythmias.** N and V precision rise, which cuts false V and
  false S calls on normal beats, while S sensitivity falls.
- **Making the inputs causal costs a little performance.** This is the expected price of not using future information.
- **F and Q remain unsupported.**

## 1. Original baseline

- **Inputs:** zero-phase filter, window [−250, +461) ms, and post-RR (the interval to the *next* beat). Both the filter
  and post-RR use future information.
- **CNN (GPU, 3 seeds):** 5-class macro F1 0.328 ± 0.019, supported 0.410 ± 0.023, balanced accuracy 0.564.
  S recall is 0.545 but S precision only 0.133; V recall is 0.910 with precision 0.393.
- **Logistic regression:** supported 0.409, balanced accuracy 0.553.

## 2. Patient-relative feature experiment

**Method** (`src/ecgml/patient_relative.py`): a running template of each patient's own dominant beat.
- **Construction:** for each beat, the template is the element-wise median of up to 20 *earlier* beats from the same
  record.
- **Acceptance gate:** a beat enters the template only if its RR ratio is between 0.85 and 1.2 (not premature, not after
  a pause) and its correlation with the current template is ≥ 0.9. The history resets after 50 consecutive rejections.
- **Inputs it adds:** the CNN gets the template as a second input channel plus 8 comparison features (correlation, RMS
  and regional differences, amplitude and width ratios, a readiness flag). Logistic regression gets those 8 features
  plus a 16-point difference waveform.

**Leakage checks** (`tests/test_phase3.py`, all pass):
- **No future beats:** templates are bit-identical when later beats are altered or the record is truncated (real
  record 208).
- **No labels:** the template function takes no labels.
- **Gate behaviour:** misshapen or premature beats are rejected.
- **Contamination audit:** labels were used only after the fact, to measure how many abnormal beats slipped into
  templates: 1.4 % overall (1.7 % causal). The exception is record 208 at 36.5 % (28.7 % causal), whose frequent fusion
  and V beats in pattern pass the gate.

**Result (vs original):**

| Model | Paired Δ supported macro F1 | Folds better | Δ 5-class macro F1 | Balanced acc. | Main per-class change |
|---|---:|---:|---:|---|---|
| CNN | **+0.037** | 4/5 | +0.035 | 0.564 → 0.553 | N F1 0.870 → 0.929; V precision 0.39 → 0.52; S recall 0.545 → 0.408 |
| Logistic regression | −0.009 | 3/5 | −0.002 | 0.553 → 0.543 | S F1 0.190 → 0.119; F F1 0.041 → 0.161 |

**Verdict:**
- The CNN gains macro F1 by recognising each patient's own normal beats, but detects fewer S beats.
- Logistic regression does not benefit when the inputs are non-causal.
- The targeted failure is largely **not** fixed. Record 207's bundle-branch normal beats reach only 0.29 N recall
  (from 0.05), and drop back to 0.05 in the combined configuration.

## 3. Shorter-window and causal-input experiments

Each change was isolated on the same folds (paired Δ supported macro F1):

| Change | CNN Δ (folds better) | LR Δ (folds better) | Interpretation |
|---|---:|---:|---|
| Window +461 → +350 ms | −0.024 (1/5) | +0.002 (1/5) | Removes next-beat content from the window; costs the CNN mainly S recall (0.545 → 0.447) |
| Remove post-RR (no next-beat timing) | −0.013 (2/5) | −0.020 (0/5) | Post-RR was real future information, and it helped |
| Causal filter instead of zero-phase | +0.005 (4/5) | +0.012 (3/5) | No measurable cost |
| All three (fully causal) vs original | **−0.031 (1/5)** | −0.006 (1/5) | The price of using no future information |

**RR inspection:**
- pre-RR, local RR and average RR use only the current and earlier beats.
- post-RR needs the next beat. In the no-post-RR variants it is removed from the features and zeroed in the stored
  inputs, and a test confirms the inputs ignore it.

**Latency:** the causal configuration needs about 356 ms after each beat (window end at +350 ms plus 2 samples of filter
delay compensation), not one full RR interval. This is a property of the input definition only; no real-time system
was built or tested.

**Side effect:** patient 115, who has only normal beats, is increasingly labelled S. Its normal beats called S rise from
605–1,035 of 1,951 (original inputs, 3 seeds) to 1,345–1,947 with causal inputs. Without post-RR, the model cannot
see that a shortish interval is not followed by a pause.

## 4. Combined improvements (causal + patient-relative)

| Model | Paired Δ vs causal-only | Paired Δ vs original | Δ 5-class vs original | Balanced acc. vs original |
|---|---|---|---:|---|
| CNN | **+0.068, 5/5 folds** | **+0.036, 4/5 folds** | +0.022 | 0.564 → 0.546 |
| Logistic regression | +0.021, 3/5 folds | +0.015, 4/5 folds | +0.015 | 0.553 → 0.554 |

**What improves:**
- With causal inputs, patient-relative features are the most consistent effect in this study: better in every fold.
- The combined CNN beats the original on macro F1 in 4 of 5 folds.
- It is far more stable across seeds (SD 0.005 vs 0.023).
- N F1 rises 0.870 → 0.906 and V F1 0.549 → 0.621.

**What gets worse:**
- **S recall drops from 0.545 to 0.360** (S F1 0.212 → 0.151); the share of S beats called N rises from 15 % to 34 %
  (`confusion_matrices.png`).
- Balanced accuracy is lower than the original.
- The losing fold (patients 112, 124, 203 and 209; −0.040) is driven by patient 209, whose S recall falls from 0.90 to 0.34.

**Per patient** (CNN, seed-averaged; full table in PHASE3_TABLES.md):

| Change | Patients |
|---|---|
| N recall improved | 109 (0.59 → 0.95), 118 (0.29 → 0.64), 122 (0.84 → 1.00), 201/202 (0.67 → 0.89), 203 (0.37 → 0.51) |
| S recall improved | 223 (0.29 → 0.93) |
| N recall worse | 115 (0.61 → 0.15, from the causal inputs), 208 (0.96 → 0.68), 230 (0.96 → 0.75) |
| S recall worse | 209 (0.90 → 0.34), 220 (0.88 → 0.67) |
| Unchanged | 207 N recall (0.05) |

**Unsupported classes.**
- **F:** recall stays ≤ 0.09 (CNN combined 0.086 ± 0.044). With 373 of 415 F beats from one patient (208), F cannot be
  learned here.
- **Q:** 8 beats. One seed of the combined CNN classified one Q beat correctly (mean recall 0.042 ± 0.072); this is
  noise, not performance.

## 5. INCART patient and abnormal-beat coverage (`reports/incart/coverage.md`)

- **Data integrity:** 75 records and 32 patients (IDs from the headers). All 230 files are verified against the
  official checksums.
- **Format:** lead II in every record, in mV, at 257 Hz. It must be resampled to 360 Hz (`resample_poly(360/257)`).
  After resampling and filtering, the lead-II peak lies a median of 5.6 ms from the annotation, with 88 % of beats within 10 ms.

| Class | Beats | Patients ≥1 | Patients ≥10 | Patients ≥50 | Largest single-patient share |
|---|---:|---:|---:|---:|---:|
| N | 153,671 | 32 | 32 | 32 | 6 % |
| S | 1,960 | 19 | 10 | 4 | 57 % |
| V | 20,011 | 31 | 28 | 22 | 15 % |
| F | 219 | 14 | 6 | 2 | 26 % |
| Q | 6 | 4 | 0 | 0 | 33 % |

**Compared with MIT-BIH** (development side: F 97 % from one patient, S from 8 patients with ≥10 beats):
- INCART covers **F across 14 patients**, with no patient above 26 %.
- **S coverage is similar** (10 patients with ≥10 beats) but dominated by one patient (57 %).
- **V has wide coverage** (28 patients with ≥10 beats).
- **Q is unsupported.**

**Protocol decisions still needed before any INCART evaluation** (deliberately left open; none has been used):
- **Annotation mapping:** whether to map `n` (32 beats) and `B` (1 beat) to N.
- **Fiducial alignment:** INCART annotations are mid-QRS from all 12 leads and were not manually corrected; MIT-BIH
  annotations mark the R peak.
- **Lead difference:** INCART uses standard limb lead II, MIT-BIH a modified lead II.
- **Invalid annotations:** 7 annotations sit before the start of their records and are excluded.

## 6. Remaining limitations and recommended next steps

**Limitations**
1. **The improvement is a trade-off, not a general gain.** Patient-relative features raise macro F1 by cutting false
   alarms on N/V while lowering S recall and balanced accuracy. Whether that is better depends on the intended use.
   For arrhythmia screening, lost S sensitivity matters.
2. **Results rest on a few patients.** There are 22 development patients in 5 folds. Several effects are driven by single
   patients (115, 207, 208, 209), and per-fold differences span roughly ±0.17.
3. **Causal ≠ real-time ready.** Inputs no longer use future samples or beats, but:
   - beat locations still come from expert annotations;
   - no R-peak detector, buffering or on-device test exists;
   - the template needs a few beats to warm up.
4. **F and Q cannot be learned or evaluated** from MIT-BIH development data.
5. **GPU runs are seeded but not guaranteed bit-identical.** Adaptive average pooling has no deterministic CUDA kernel.
   A repeated 2-epoch test was bit-identical, and the CPU path is fully deterministic.
6. **Single dataset.** All conclusions are from MIT-BIH; INCART has not yet been used to test anything.

**Recommended next steps**
1. **Freeze one configuration before any external test.** The combined CNN suits a causal target; the original CNN or
   logistic regression suits S sensitivity. Then fix the INCART protocol (the decisions in section 5) and evaluate once
   on INCART, per patient.
2. **Address the S recall loss.** For example, add features relating each beat's RR to the template beats' own RR, or
   keep raw RR prominence when the template correlation is high. Judge any change with the same folds and seeds.
3. **Patient 115-type false S.** Add causal measures of RR irregularity (e.g. variability over the last N beats) so that
   sinus arrhythmia is not read as prematurity.
4. **F.** Fusion beats from more patients are needed. INCART's 14 F patients must stay external; a third database would
   be needed for training.
5. **R-peak detection.** Add a detector and evaluate end to end before making any deployment claim.
