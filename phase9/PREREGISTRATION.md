# Phase 9 — pre-registered external evaluation protocol

Written 2026-11-18, after the download and the header-only inspection, **before any SVDB annotation was read and
before any model output on SVDB existed**. This is the one-time opening of the dataset reserved in
`phase7/results/RESERVED_EXTERNAL_DATASET.json`. Amendments are appended with a date, never edited in place.

## What is already known (headers and PhysioNet metadata only)

- **Data:** MIT-BIH Supraventricular Arrhythmia Database 1.0.0 (doi 10.13026/C2V30W, ODC-By 1.0). 78 records
  (800–894), each 30 min (230,400 samples) at **128 Hz**, two channels named only `ECG1` / `ECG2` (actual lead not
  documented), units mV.
- **Integrity:** all 416 files match the official SHA256SUMS.txt (`results/DOWNLOAD_CHECKSUMS.json`).
- **Subject identity is not documented.** There are no header comments and no demographics; the landing page gives
  recordings, not subjects. **Independent patient identity therefore cannot be verified.** Results will be described
  as "recordings (presumed distinct subjects, not verified)", never as "20 independently validated patients".

## Frozen model and pipeline (no adaptation to SVDB)

- **Model.** The Phase-7 FB-RR package, `phase7/final/FB-RR/manifest.json`, with checksums verified before and
  after: P6-T2 ×3 when the quarantine template is valid, RR-only ×3 otherwise, packaged gain clamp, argmax over N, S,
  V, F, Q. No retraining, fine-tuning, recalibration or threshold change.
- **Sampling rate.** The model accepts 360 Hz only. Each 128 Hz channel is converted once with
  `scipy.signal.resample_poly(x, 45, 16)`: polyphase FIR, Kaiser anti-alias window, linear phase, zero net delay.
  360/128 = 45/16 exactly. This is signal-preserving: the 0.5–40 Hz band the model uses lies inside the 64 Hz Nyquist
  band. It is an offline step emulating acquisition at 360 Hz; it looks ahead by the FIR half-length (about 10 input
  samples, ≈ 80 ms), which is stated as a deviation from strict streaming causality.
- **Annotation positions:** round(sample × 45/16).
- **Primary evaluation (A), end to end.** Raw ECG → resample → causal 0.5–40 Hz filter → Phase-8 causal QRS detector
  (`src/ecgml/p8qrs.py`, unchanged) → features → FB-RR.
  - **Matching** (EC57-style ±150 ms): a matched detection takes the reference class; an unmatched detection is a
    false beat; an unmatched reference beat is missed. Missed beats count as misses in recall and are never alarms.
- **Diagnostic evaluation (B), oracle beats.** Reference beat positions → features → FB-RR. It never replaces A.
- **Lead.** Primary = `ECG1` for every record, fixed before any look. `ECG2` is evaluated as a secondary,
  per-lead robustness analysis.
- **Classes.** AAMI mapping from `configs/labels.json`, unchanged. Unmapped symbols are excluded and reported. A class
  absent from the reference is reported as **not evaluable**, never as correct.
- **Scored beats.** Reference beats from 2 s after the record start to 0.35 s before its end (detector warm-up and
  window); the same set for A and B.

## Eligibility and selection (deterministic; no random component)

**A record is eligible if all hold:**
1. Its .hea/.dat/.atr files match the official checksums.
2. Duration is 30 min.
3. It has ≥ 500 mapped reference beats.
4. Signal quality on ECG1: < 10 % of 1-s windows flat (std < 0.02 mV after the causal filter) or saturated.
5. It is not flagged as a duplicate.

**Duplicate and same-subject screening** (label-free):
- (a) identical .dat checksums;
- (b) overlapping excerpts: any pair of records whose RR-interval sequences from the detector share a run of ≥ 20
  consecutive intervals agreeing within ±8 ms;
- (c) possible same subject: a median-beat correlation ≥ 0.995 on ECG1 AND ECG2 between two records AND median RR
  within 5 %.
- For any flagged pair, the higher-numbered record is excluded.
- **Screening against MIT-BIH.** The 22 development records are screened with (b). The frozen MIT-BIH test records
  **cannot** be screened without opening frozen data, which is forbidden; that limitation is stated.

**Selection:** rank the eligible records by their number of mapped S + V reference beats (descending; ties by record
number ascending) and select the **top 20** (priority to under-represented classes, as requested). If fewer than 20
are eligible, all are used and the shortfall is reported.

**Secondary:** all eligible records are also evaluated, to show how the selection affects the result.

## Metrics and statistics

- **Pooled beat-level metrics,** with definitions identical to Phases 7 and 8:
  - macro F1 over N, S, V, and supported macro F1 over N, S, V, F (classes with ≥ 50 reference beats);
  - per-class precision, recall and F1; confusion matrix;
  - accuracy, balanced accuracy, weighted F1;
  - N→S, N→V, N→F rates;
  - **false alarms per hour** (non-N outputs on reference-N beats + non-N outputs on false detections, divided by
    scored hours).
- **Patient-level (record-equal):** per-record metrics, with the mean and median across records, so that longer or
  denser records do not dominate. Reported next to the pooled numbers.
- **Detection:** sensitivity, PPV, missed beats, false detections, timing error.
- **Uncertainty:** record-cluster bootstrap. The record is the unit (recordings are not verified to be distinct
  people). 20,000 replicates, seed 20261118, percentile 95 % intervals.
- **Robustness (secondary):**
  - per lead (ECG2);
  - per quality stratum;
  - Phase-8 output policies (F/Q → "uncertain", quality rule → "unreliable");
  - Phase-8 noise generators BW and EMG on the selected records;
  - oracle vs detected beats.

## Gates and decision (targets unchanged, not relaxed)

| Metric (primary: A, pooled, ECG1) | Target |
|---|---:|
| Supported macro F1 (N, S, V, F) | ≥ 0.80 |
| V recall | ≥ 0.90 |
| V precision | ≥ 0.80 |
| S recall | ≥ 0.80 |
| S precision | ≥ 0.70 |

- **PASS:** every gate met (point estimates) **and** 20 eligible records **and** independent subject identity
  established.
- **FAIL:** any gate not met. Performance failures are informative even when subject independence is uncertain.
- **INCONCLUSIVE:** all gates met but subject independence or the record count cannot be established, or the data are
  unusable.
- **PARTIAL:** gates met but a non-performance requirement (detection, completeness) is not.

**After this evaluation:** SVDB is consumed for external testing. It must not be used to train, tune or select any
model, and must not be described as untouched again.

## Amendment 1 — 2026-11-18, after the audit (`scripts/phase9_audit.py`), before any model output on SVDB

1. **Screen (b) has a high false-positive rate.** It flagged 19 record pairs and excluded 13 records.
   `results/DUPLICATE_FLAG_DIAGNOSTIC.json` shows every flagged pair shares only a 20–40-interval run, with a mean
   difference of 2–3.5 ms and RR variability within the run of 3–8 ms. These are chance matches in low-variability
   rhythm at similar heart rates; a copied excerpt would agree over hundreds of beats with ≈ 0 ms difference.
   - **The primary selection is unchanged** (pre-registered rule applied as written; the exclusion is label-free and
     conservative).
   - **Added secondary sensitivity analysis "S-noB":** the top 20 by S + V among records that pass every criterion
     except screen (b). It does not enter the decision.
   - Screen (c) (829/877, median-beat correlation 0.9985 / 0.9995) is kept as a real possible same-subject pair.
2. **End-to-end accounting** follows Phase 8 exactly:
   - scored hours = first to last scored reference beat;
   - false detections = unmatched detections within that span ± 150 ms;
   - false alarms = non-N outputs on matched reference-N beats + non-N outputs on false detections;
   - missed reference beats sit in the "missed/abstained" column (never alarms).
   - Under the Phase-8 policies, F/Q outputs and quality-flagged beats move to that column and are not alarms.
3. **Record-level (record-equal) statistics** use, per record, only classes with ≥ 10 reference beats (the Phase-6/7
   G8 rule).
4. **Model provenance.** Phase 9 runs the frozen deployable package (`phase7/final/FB-RR`: members trained on all 22
   development patients). The Phase 7/8 comparators are out-of-fold development estimates (seeds 3/4/5).
5. **Sampling-rate control (development data only; no SVDB, no tuning).** Each development record goes 360 → 128 →
   360 Hz with the same polyphase filters and is run through the Phase-8 out-of-fold pipeline (seeds 3/4/5, CLEAN,
   expert and detected beats). This separates the cost of 128 Hz acquisition from the cost of new subjects.
