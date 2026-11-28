# Phase 7 — data requirements (F class and future external evaluation)

**Status:** planning document. No new dataset was downloaded and no annotation file of any new dataset was read.
Metadata comes only from the official PhysioNet landing pages, read 2026-11-18. Facts the pages do not state are
marked "not stated" and must be verified from record headers (`.hea`, metadata only) before any use.

## 1. Why F needs new data

**F-class performance is not demonstrable from the available development data because the training examples are
overwhelmingly concentrated in one patient.**

- **The concentration.** 372 of the 415 development F beats (90 %) belong to patient 208. The other 43 are spread
  over 9 patients, at most 14 each.
- **The fold structure.** In four of five folds, 90–93 % of the training F beats come from 208. When 208 is held out,
  39 training F beats from 8 patients must predict 376.
- **Re-weighting cannot fix this.** Class weights, patient caps (P6-F1) and focal loss redistribute weight among
  the same few patients; they cannot create patient diversity. P6-F1 passed the general gates but left F unchanged.
- **Planning objective:** at least **10 independent patients with at least 20 F beats each**, patient-grouped, never
  split across training and test. This is a planning target, not a demonstrated sufficiency threshold: fusion
  morphology depends on each patient's own ectopic focus.

## 2. Candidate databases (landing-page metadata only)

| Database | Subjects / records | Duration | Sampling | Leads | Beat reference annotations | F defined? | Licence / access | Version, DOI |
|---|---|---|---|---|---|---|---|---|
| European ST-T (edb) | 79 subjects, 90 excerpts | 2 h | 250 Hz, 12-bit | 2 per record; names not stated | QRS detector, then two cardiologists corrected independently; a third resolved disagreements | yes ("Fusion of ventricular and normal beat", F) | ODC-By 1.0; open | 1.0.0; 10.13026/C2D59Z |
| Long-Term ST (ltstdb) | 80 subjects, 86 records | 21–24 h | 250 Hz, 12-bit | 2–3 per record; names not stated | `.ari` automatic; `.atr` manually corrected | not stated on the page | ODC-By 1.0; open | 1.0.0; 10.13026/C2G01T |
| MIT-BIH Supraventricular (svdb) | 78 recordings; subjects not stated | 30 min | not stated | not stated | `.atr` present; method not stated | not stated | ODC-By 1.0; open | 1.0.0; 10.13026/C2V30W |
| MIT-BIH Long-Term (ltdb) | 7 recordings | 14–22 h | not stated | not stated | "manually reviewed" | not stated | ODC-By 1.0; open | 1.0.0; 10.13026/C2KS3F |
| Sudden Cardiac Death Holter (sddb) | 23 patients | ≈ 4–25 h | not stated | not stated | `.ari` unaudited for all; `.atr` audited for 12 records only; some records paced | not stated | ODC-By 1.0; open | 1.0.0; 10.13026/C2W306 |

**Consumed or frozen, not candidates:**
- INCART: consumed as the Phase-5 external evaluation.
- The MIT-BIH test partition: frozen.

**Compatibility issues known before opening any data:**
- **Sampling.** The model is trained at 360 Hz. EDB and LTST are 250 Hz; the others' rates are not stated. Any use
  needs a validated anti-aliased resampler, evaluated separately.
- **Leads.** Lead names are not given on the landing pages. Phase 7 showed that a lead mismatch costs 0.07–0.10 macro
  F1 (MLII-trained model on V1). Records must be selected or stratified by lead from the headers.
- **Overlap.** About 10 LTST records overlap EDB subjects (LTST page). EDB and LTST must be treated as **one patient
  pool**, with overlapping subjects grouped and never split.
- **Annotation definitions.** Only EDB's page documents the F code. LTST, SVDB, LTDB and SDDB must be checked
  against the WFDB annotation-code table before their labels are mapped to AAMI classes.
- **Annotation quality.** SDDB has audited labels for only 12 of 23 records. LTST's automatic `.ari` files must not
  be used as reference.

## 3. Recommended plan

1. **Reserve now, before any label is seen:** **MIT-BIH Supraventricular (svdb)** as the next untouched external
   test, written into `phase7/results/RESERVED_EXTERNAL_DATASET.json`.
   - Its 78 recordings make it the largest unopened set aimed at S beats, the class this project most needs to
     generalise.
   - It must not be used for training, tuning, feature design or any look at its labels until a frozen protocol
     exists. Header-only checks (sampling rate, lead names) are allowed and needed.
2. **F training pool: EDB + LTST** (one grouped pool).
   - Read headers first; keep records with a lead compatible with the target placement (an MLII-like limb lead).
     Each kept lead is a separate, declared domain.
   - Only then count F beats per subject from the manually corrected annotations (EDB `.atr` corrected; LTST `.atr`).
   - Proceed only if ≥ 10 subjects have ≥ 20 F beats in compatible leads.
3. **Pre-register before training on any new data:** patient-grouped folds across the combined pool (MIT-BIH
   development + new subjects); the F criterion (held-out recall and precision across *several* patients, not
   patient 208); and a frozen model before the reserved set is opened once.
4. **Small or partly audited sets** (LTDB with 7 patients; SDDB with 12 audited records and paced beats) are not
   recommended for F training.
5. **Device data from ESP32 + AD8232 recordings** become a separate future test domain under their own protocol
   (`PHASE7_REPORT.md` §8). They cannot supply F examples without independent expert labels.

## 4. What remains unknown

- Whether EDB + LTST actually contain ≥ 10 subjects with ≥ 20 F beats in compatible leads. That requires counting
  their annotations, which has not been done.
- The sampling rate and leads of SVDB, LTDB and SDDB.
- Whether fusion morphology learned from 250 Hz Holter data transfers to MLII at 360 Hz or to an AD8232 placement.
