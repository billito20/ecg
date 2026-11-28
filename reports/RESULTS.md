# Results — ECG beat classification on MIT-BIH (patient-disjoint)

All numbers below come from actual runs on 2026-11-17 (logs in `logs/`, machine-readable files cited per section).
Data: original MIT-BIH Arrhythmia Database v1.0.0, lead MLII, 360 Hz. Task: AAMI N/S/V/F/Q **beat** classification.

> **Evaluation conditions.** Beats are segmented at the **reference (expert-annotated) beat locations**. These results do
> **not** measure an end-to-end system with R-peak detection. Model scores are **uncalibrated**. This is beat
> classification, not arrhythmia diagnosis, and it has no clinical validation.

## 1. Partitions (`reports/data/partition_summary.json`, `data/splits/split_manifest.json`)

| Partition | Subjects | Records | Beats | N | S | V | F | Q |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| train | 17 | 18 | 42,358 | 38,173 | 800 | 2,993 | 384 | 8 |
| validation | 5 | 5 | 10,753 | 9,710 | 198 | 814 | 31 | **0** |
| test | 21 | 21 | 47,534 | 42,159 | 1,781 | 3,200 | 387 | 7 |

- Train records: 101 106 109 112 115 116 118 119 122 124 201 202 203 208 209 215 220 230 (201+202 = one subject).
- Validation: 108 114 205 207 223. Test (DS2 without 202): 100 103 105 111 113 117 121 123 200 210 212 213 214 219 221 222 228 231 232 233 234.
- No subject appears in more than one partition (asserted in code and tests).
- **Excluded records:** 102, 104, 107, 217 (paced).
- **Excluded annotations:** non-beats (`+` 1,173; `~` 573; `"` 437; `x` 193; `|` 131; `[`/`]` 6 each); 472 `!` ventricular
  flutter waves in record 207. Beats whose window crosses the record boundary: 39. Beats without a previous/next beat
  (RR undefined): 49. No non-finite samples were found.
- **Insufficient support (< 50 beats):** Q in all partitions (8 / 0 / 7) and F in validation (31). F in training comes
  from 7 records, but **373 of its 384 beats are from a single patient (record 208)**.

## 2. Validation results and model selection (`reports/selection.json`)

Primary metric (fixed before training): macro F1 over the classes present in validation (N, S, V, F; Q has no validation beats).

| Model | Macro F1 | Balanced acc. | Accuracy | F1 N | F1 S | F1 V | F1 F |
|---|---:|---:|---:|---:|---:|---:|---:|
| Logistic-regression baseline (C = 0.1) | 0.350 | 0.351 | 0.731 | 0.850 | 0.028 | 0.521 | 0.000 |
| **Compact 1D CNN (epoch 13 of 21)** | **0.416** | **0.556** | 0.775 | 0.872 | 0.213 | 0.562 | 0.018 |

**Selected: CNN** (higher validation macro F1). The test set was not read for this decision.

Revision history (validation only): the first run used class weights capped at 100. With only 8 Q training beats, both
models then assigned many validation beats to Q (the CNN 1,191 beats, almost all record 207's normal beats; the baseline 66).
The cap was lowered to 10 for both models, one change only (archived in `reports/revisions/v1_weight_cap_100/`).
The first run had slightly *higher* validation macro F1 (CNN 0.427, baseline 0.366). It was dropped because of the
design flaw, not because of its score.

Learning curves (`reports/cnn/learning_curves.png`): training macro F1 climbs to about 0.8 while validation macro F1
stays between 0.34 and 0.42 from epoch to epoch and validation loss rises. This is a large **inter-patient
generalization gap**, and with only 5 validation subjects the checkpoint choice is itself noisy.

## 3. Held-out test results — selected CNN (`reports/test/metrics.json`)

Evaluated once. Primary: **macro F1 = 0.408** (5 present classes). **Balanced accuracy = 0.466.** Accuracy = 0.813 (secondary,
mostly reflects the N class: 89 % of beats).
Secondary summary over N, S, V, F (Q has only 7 beats): macro F1 = 0.505, balanced accuracy = 0.547.

| Class | Support | Predicted | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|
| N | 42,159 | 36,314 | 0.962 | 0.829 | 0.891 |
| S | 1,781 | 2,744 | 0.230 | 0.354 | 0.278 |
| V | 3,200 | 4,080 | 0.751 | 0.957 | 0.841 |
| F | 387 | 4,305 | 0.004 | 0.047 | 0.008 |
| Q | 7 (insufficient) | 91 | 0.011 | 0.143 | 0.020 |

Confusion matrix (rows = reference, columns = predicted; `reports/test/confusion_counts.csv`, figure `confusion_matrix.png`):

| | N | S | V | F | Q |
|---|---:|---:|---:|---:|---:|
| **N** | 34,949 | 2,042 | 838 | 4,242 | 88 |
| **S** | 1,055 | 630 | 88 | 7 | 1 |
| **V** | 29 | 71 | 3,063 | 36 | 1 |
| **F** | 279 | 1 | 89 | 18 | 0 |
| **Q** | 2 | 0 | 2 | 2 | 1 |

Per-beat predictions with record, subject, reference sample position, reference symbol and all five scores:
`reports/test/per_beat_predictions.csv`. Per-record recall: `metrics.json → per_record`. Misclassified examples:
`reports/test/misclassified_examples.png` (+ `.json`).

## 4. Error analysis

- **V generalizes well** (recall 0.96, precision 0.75).
- **F fails.** It is the main error: 4,242 N beats are called F, concentrated in a few patients (233: 1,231; 117: 894;
  234: 878; 231: 777 right-bundle-branch beats; 214: 247 left-bundle-branch beats). Meanwhile 279 of the 387 true F beats
  (almost all record 213) are called N. Training F is essentially one patient (208), so the model learned that
  patient's beat shape, not "fusion". F results here should be treated as **no usable F detection**.
- **S is weak** (recall 0.35, precision 0.23). 1,012 of the 1,151 missed S beats are in record 232 (942 called N,
  70 called V): atrial premature beats during sinus bradycardia with long pauses, where the RR ratios used to
  recognise prematurity are less informative. 2,042 N beats are called S, mostly in 222 (817, a record with
  atrial flutter/fibrillation episodes and irregular RR) and 111 (511).
- **N recall varies strongly by patient**: from 0.42 (117), 0.44 (233) and 0.48 (231) up to 0.99 elsewhere, because
  bundle-branch-block and unusual normal morphologies resemble the training F/S/V examples.
- **Q:** 7 test beats, 8 training beats — no meaningful estimate. 91 beats were predicted Q.
- **Validation vs test:** the test macro F1 (0.408) is close to validation (0.416), but per-class behaviour differs:
  F precision collapses on test and S is better on test than validation. With 5 validation subjects and minority
  classes concentrated in a few patients, per-class estimates are unstable. No confidence intervals are claimed:
  beats from the same patient are not independent.

## 5. Limitations

1. Reference beat locations are used. A real system's R-peak detector would add missed and false beats and shift the
   windows and RR features. This is not measured here.
2. The post-RR feature needs the next beat, so classification has about one RR interval of latency. The zero-phase filter
   is offline and non-causal. A real-time version needs a causal filter and must be re-validated.
3. There are few subjects (17 training, 5 validation) and minority classes are concentrated in a few patients. F and Q
   cannot be learned reliably from MIT-BIH under a patient-disjoint split.
4. The data are one database of historical Holter recordings, lead MLII only. Nothing here supports other leads,
   sampling rates, sensors (e.g. AD8232 front ends) or populations without new validation. **PPG is not supported.**
5. Scores are uncalibrated. No alarm thresholds, calibration or clinical validation were done.
6. These results are not directly comparable with published DS1/DS2 results. Here the training data are 17 subjects
   (not 22, because 5 are held out for validation), and record 202 is moved out of the test set to remove the
   201/202 same-subject leak.
7. A previous prototype in this workspace, built on a different random split, had already reported test results on other
   patients. This pipeline's design follows the published inter-patient method, not those results.
   This pipeline's test set was evaluated once.

## 6. Generalization analysis on the development data (phase 2)

The held-out test set was **not** used in this phase. It has already been evaluated once, so it cannot fairly
judge variants designed afterwards. Everything below uses the 22 development subjects (training plus validation,
53,111 beats) in **5-fold patient-grouped cross-validation**. Each subject is held out exactly once
(`data/splits/cv_folds.json`). The CNN trains for a fixed 12 epochs per fold, and logistic regression uses C = 0.1.
Full tables: [cv/summary.md](cv/summary.md). F audit: [audit/f_audit.md](audit/f_audit.md).

Metrics: the "5-class" macro F1 averages all classes present (Q has 8 beats). The "supported" values (N, S, V, F) are
supplementary and are always shown next to it.

### 6.1 Reference configurations (pooled out-of-fold)

| Configuration | 5-class macro F1 | Supported macro F1 | Supported bal. acc. | F1 S | F1 V | F1 F |
|---|---:|---:|---:|---:|---:|---:|
| Logistic regression, waveform+RR | 0.327 | 0.409 | 0.553 | 0.190 | 0.518 | 0.041 |
| CNN, waveform+RR, 3 seeds (mean ± sd) | 0.323 ± 0.014 | 0.404 ± 0.018 | 0.533–0.570 | 0.188 ± 0.049 | 0.562 ± 0.015 | 0.008 ± 0.005 |

- **CNN vs logistic regression:** the paired per-fold difference in supported macro F1 is +0.017 (CNN better in 3 of 5
  folds, range −0.016 to +0.058). The CNN's advantage on the single 5-patient validation split (0.416 vs 0.350) is
  **not confirmed**: under cross-validation the two models are practically equivalent.
- **Seed variation alone** (same data, same folds) moves CNN S F1 between 0.150 and 0.243, and the number of
  F predictions between 1,293 and 5,438. A single training run is not a reliable basis for choosing between models.

### 6.2 Controlled feature comparison

Supported macro F1, each variant minus its reference, same held-out patients (paired per fold):

| Variant | Mean difference | Folds better | Per-fold range |
|---|---:|---:|---|
| Logistic regression: waveform only | −0.119 | 0/5 | −0.205 … −0.071 |
| Logistic regression: RR only | −0.010 | 3/5 | −0.269 … +0.193 |
| CNN: waveform only | −0.103 | 0/5 | −0.220 … −0.028 |
| CNN: RR only (MLP) | +0.001 | 3/5 | −0.255 … +0.241 |
| CNN: waveform+RR without the two mV amplitude features | +0.002 | 3/5 | −0.083 … +0.081 |

- **Timing features clearly help.** Removing them is worse in every fold for both model types.
- **Timing alone is not enough.** RR-only models match the macro F1 on average, but only by trading S for N.
  Their S recall is about 0.25 instead of 0.53, their supported balanced accuracy is 0.44 instead of 0.55, and their
  result depends strongly on which patients are held out (±0.25 per fold).
- **S detection needs both input groups.** Pooled S recall is 0.33 (logistic regression) / 0.46 (CNN) with waveform
  only, 0.26 / 0.25 with RR only, and 0.53 / 0.53 with both.
- **The amplitude features** make no measurable difference.

**Does the CNN rely too heavily on RR?** A permutation test answers this: one input group is shuffled across the
held-out beats while the trained model stays unchanged (reference CNN, seed 42):

| Shuffled input | Supported macro F1 | Recall S | Recall V |
|---|---:|---:|---:|
| none | 0.385 | 0.531 | 0.860 |
| RR timing | 0.354 | 0.254 | 0.795 |
| waveform (+ amplitude) | 0.259 | 0.395 | 0.204 |

The CNN depends **more on the waveform than on RR overall**. V detection is almost entirely waveform-based. S detection
depends on RR: shuffling timing halves S recall. The CNN keeps some S recall from morphology, whereas logistic
regression falls to 0.11. The CNN does not over-rely on RR; it uses timing for exactly the class where timing is
physiologically informative.

### 6.3 F audit

- **Label mapping is correct.** Only `F` maps to F, and paced fusion `f` maps to Q.
- **Preprocessing is correct.** It is label-independent, and windows are finite and centred.
- **Root cause: patient concentration on both sides of the split.** 97 % of training F comes from record 208 and
  94 % of test F from record 213.
- **Record 208 brings its own rhythm cue.** For 50 % of its F beats the next beat starts inside the 461 ms window,
  compared with 2–8 % for every other group. In this data, "F" is largely "that patient's beat followed quickly by
  another".
- **With patient 208 held out, F recall on it is ≤ 0.051 in every configuration** (CNN ≤ 0.003). The model has not
  learned fusion.
- **False F is patient-specific and unstable.** With the seed-42 reference CNN, 2,250 of patient 122's 2,474 normal
  beats are called F, driven mainly by waveform shape: shuffling waveforms cuts this to 567. With other seeds the
  false F moves to other patients.
- **Lower F weights** (computed on training/validation only) remove false F but do not create detection:

| Logistic regression, F weight | F predicted | F recall | Supported macro F1 |
|---|---:|---:|---:|
| 10 (used) | 1,041 | 0.072 | 0.409 |
| 3 | 379 | 0.014 | 0.402 |
| 1 | 231 | 0.000 | 0.397 |
| = N weight (0.22) | 154 | 0.000 | 0.397 |

  The CNN behaves the same way: with F weight 3 or 1, F recall is ≤ 0.010 and the macro F1 change is within seed noise.

**Conclusion:** F cannot be learned or evaluated reliably from MIT-BIH under a patient-disjoint split. The right
treatment is to report it like Q, as inadequately supported, and not to tune its weight further. Fixing F needs fusion
beats from many more patients.

### 6.4 Variation between patients (out-of-fold, per-subject recall)

- **N:** median about 0.9, but **0.05 for patient 207** (bundle-branch-block beats) in every configuration that uses the
  waveform. The RR-only models get 0.84–0.95 on the same beats: 207's normal beats have a normal rhythm, but their
  shape is unlike anything in the training patients.
- **S** (8 subjects with ≥ 10 S beats): from **0.00 (118, 207)** to 0.85–0.92 (209, 220). Patients 118 and 124 stay
  at ≤ 0.03 in every configuration (118 reaches 0.27 only with the RR-only CNN).
- **V** (15 subjects): reference CNN median 0.82 (range 0.47–1.00).

The pooled numbers hide this spread. Results are driven by which patients are in each group.

### 6.5 Q

There are 8 development beats (subjects 101, 203, 208), 0 validation beats and 7 test beats. **No configuration
classified a single development Q beat correctly** (recall 0 everywhere; 0–49 beats predicted Q). Eight training and
seven test examples cannot establish any Q performance. Q counts and metrics stay in every table; the supported-class
metrics are reported in addition to the 5-class results, never instead of them.

### 6.6 Implications

- **The frozen test result (section 3) stays the official held-out result.** None of these variants has been tested.
  Picking one now and scoring it on the same test set would be optimistic, because the test set was seen before
  this analysis.
- **Model choice:** under cross-validation the simpler logistic-regression baseline is as good as the CNN. A future
  final model should be chosen by patient-grouped CV, not one small validation split, and tested on an independent
  dataset.
- **Inputs:** keep waveform + RR. Do not drop timing: S needs it. Do not rely on timing alone either.

## 7. Saved-model inference check (`reports/inference_verification.json`)

Each saved model (baseline, CNN, selected) was reloaded in a **fresh Python process** via `scripts/predict.py`. All
10,753 validation predictions matched the in-memory predictions made before saving: argmax agreement 1.0; maximum
score difference 0 for the baseline and 1.8e-7 for the CNN. Wrong shapes, 1-D input, mismatched timing, NaN/Inf,
non-positive RR values and empty batches are all rejected with explicit errors. The weights file's SHA-256 is checked
on load.

## 8. Phase 3 — patient-relative features, shorter window, causal inputs, INCART coverage

See [phase3/PHASE3_REPORT.md](phase3/PHASE3_REPORT.md) (development-patient cross-validation only; the frozen test
result in section 3 is unchanged and was not reused; INCART was inspected for coverage only).
