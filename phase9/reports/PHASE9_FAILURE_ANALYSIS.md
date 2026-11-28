# Phase 9 — failure analysis (diagnostic; nothing here was used to change the model)

- **Primary setting:** detected beats, ECG1, 20 recordings.
- **Source:** the `failure` block of `results/PHASE9_METRICS.json` and the recording-level table.
- **Use of these findings:** they describe *why* the frozen model fails. They are hypotheses for future work on
  *new* data. SVDB is consumed and cannot be used to test fixes.

## 1. Where the ectopic beats go

| Reference | → N | → S | → V | → F | → Q | missed |
|---|---:|---:|---:|---:|---:|---:|
| S | 1,618 | 3,857 | 1,377 | 157 | 0 | 6 |
| V | 534 | 578 | 4,417 | 224 | 0 | 39 |

- **S beats:** 23 % are called N and 20 % V. S/V confusion is substantial in both directions.
- **V beats:** 10 % are called S and 9 % N.

## 2. Template path vs RR-only fallback

| Path | Beats | N recall | S recall | V recall | N called non-N |
|---|---:|---:|---:|---:|---:|
| Template (P6-T2) | 42,949 | 0.923 | 0.663 (n 5,784) | 0.653 (n 3,527) | 7.7 % |
| RR-only fallback | 10,002 | 0.741 | 0.020 (n 1,225) | 0.950 (n 2,226) | 25.9 % |

- **The fallback runs more often here:** 19 % of beats vs 13 % in development.
  It is triggered when the quarantine template is not valid, typically in dense ectopy (e.g. 860: 11 % template).
- **On fallback beats the model almost never outputs S** (S recall 0.02), and calls 26 % of N beats ectopic.
- **Alarm beats by path:** about 2,586 N beats called ectopic on the template path and
  1,699 on the fallback path, which carries far fewer beats.
  - The fallback dominates the alarm bursts of recordings where the template is rarely valid: 860 (11 % template), 866 (42 % template).
  - Other high-alarm recordings run almost entirely on the template path: 859 (99 % template, N→S 12.4 %), 880 (100 % template, N→S 1.1 %).
- **The fallback catches V well** (recall 0.95), at the price of those alarms.

## 3. S beats that are not premature

| RR ratio (RR before beat / mean of previous 8) | S beats | S recall | Called N |
|---|---:|---:|---:|
| <0.80 | 4,325 | 0.663 | 7 % |
| 0.80-0.90 | 1,657 | 0.529 | 30 % |
| >=0.90 | 1,013 | 0.112 | 78 % |

- **1,013 reference S beats (14 %) are not premature** by this measure.
  The model finds only 11 % of them. For comparison, 4.7 % of N beats are "premature" by the same measure.
- **Possible reasons:** S beats inside a stable SVT run, or a different labelling convention. Either way, the timing
  information the model relies on is absent. This is a structural limit of an RR-dominated classifier, not something
  a threshold could fix.

## 4. Ectopic context

| Beat type | n | Recall | Called N |
|---|---:|---:|---:|
| S isolated | 6,105 | 0.550 | 23 % |
| S couplet | 598 | 0.594 | 20 % |
| S run >= 3 | 312 | 0.455 | 29 % |
| V isolated | 5,018 | 0.785 | 9 % |
| V couplet | 588 | 0.639 | 9 % |
| V run >= 3 | 186 | 0.548 | 15 % |

- **Runs are recognised worse than isolated beats,** for V especially. Inside a run the "previous RR" baseline is
  itself ectopic.
- **SVDB has no rhythm annotations** (only `(N`), so SVTA / AF episodes cannot be analysed separately.

## 5. Recording-specific V failures

| Rec. | V beats | V recall (detected / oracle) | ECG1 ptp (mV) | Gain clamp active | Template path |
|---|---:|---|---:|---:|---:|
| 868 | 555 | 0.06 / 0.11 | 4.32 | 99 % | 96 % |
| 880 | 141 | 0.13 / 0.29 | 4.72 | 100 % | 100 % |
| 869 | 22 | 0.36 / 0.36 | 2.95 | 25 % | 93 % |

- **These recordings fail with oracle positions too,** so the errors are in classification, not detection.
- **Amplitude:** 868, 880 have ECG1 amplitude above the 3.11 mV
  training range, so the gain clamp is active, and almost all their beats use the template path.
- **The mechanism is not established.** Candidates are lead morphology the model never saw, and the gain clamp itself.
  Distinguishing them would need experiments on SVDB, which is no longer allowed.
- **This repeats the Phase 7/8 finding:** V protection fails patient by patient (124 and 215 in development).

## 6. False-alarm sources

- **Normal beats called F:** 2,126 (5.3 % of N), although F does not occur in these recordings.
  The Phase-8 C3 policy (F/Q → "uncertain") removes them: false alarms 441 → 228 per hour.
- **Normal beats called S:** 1,577; called V: 581.
- **False detections called non-N:** 119. The detector contributes little.
- **Concentration:** 860 1523/h, 866 1038/h, 880 881/h, 859 797/h, 868 695/h, 854 635/h. The top 6 recordings carry most of the burden.

## 7. Detection, lead, noise and sampling

- **Detection is a minor factor.** Detected vs oracle: macro F1 +0.014 [-0.002, +0.029]; V recall -0.043 [-0.071, -0.013] (39 V beats missed by the detector).
- **Annotation fiducial.** The detector sits a median +16.7 ms after the SVDB marks (MIT-BIH: +2.8 ms).
  The oracle windows therefore differ from the training alignment by about 15 ms. That plausibly explains why
  oracle positions do not beat detected ones here. It was not tested (no SVDB-driven re-alignment).
- **ECG2 does not help:** macro F1 -0.026 [-0.067, +0.015].
- **Noise:** EMG removes most S detection (S recall 0.13); baseline wander costs less.
- **Sampling rate:** 128 Hz costs ≈ 0 on development data (validation report §6).

## 8. What this implies (for future work on new data, not tested here)

1. **The RR-only fallback** is a major alarm source when ectopy is dense. Any future fix must be developed on
   development data and confirmed on a *new* external set, not on SVDB.
2. **S detection needs morphology (P wave / QRS)** beyond RR prematurity. About 1 in 7 SVDB S beats are not premature.
3. **Unsupported F outputs** should stay suppressed (C3 policy), as already adopted in Phase 8.
4. **Lead and annotation-convention shift** is real. An AD8232 deployment would face the same kind of shift.
   Labelled device recordings are required before any accuracy claim.
