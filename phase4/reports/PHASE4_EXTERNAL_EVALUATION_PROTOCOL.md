# Phase 4 — External evaluation protocol (INCART), frozen before any use of INCART labels or signals

Status: **prepared and frozen; NOT executed.** Script: `scripts/phase4_external_eval.py`.
It refuses to run unless `phase4/FROZEN_CANDIDATE.json` exists, every checksum in it matches (model weights, model
metadata, this protocol, the script, `configs/external/incart.json`, `configs/labels.json`, `configs/preprocess.json`),
and `--execute` is passed. It writes `phase4/external/incart_results.json` once and refuses a second run.
Nothing is trained, tuned, calibrated, thresholded or selected on INCART.

## 1. Candidate and decision rule
- Candidate **E602**: causal compact CNN whose waveform input is only the beat minus the patient's own running
  template v2, plus side features: RR timing (no next-beat information), rr_v2, template-v2 comparison features and
  two amplitude features.
- Final models: E602's configuration retrained on all 22 MIT-BIH development patients (training + validation
  partitions), with seeds 42, 1 and 2 and 12 epochs (`phase4/final/E602/`). The reload check passed (max |Δscore|
  1.2e-7, argmax agreement 1.0).
- **Decision rule:** argmax of the mean softmax of the three seed models. No class-specific thresholds.
  The development estimate for this rule (seed ensemble, out of fold) is: supported macro F1 0.481, 5-class macro F1
  0.385, S recall 0.548, S precision 0.182, N→S rate 0.044, V recall 0.830.

## 2. Class mapping
- The AAMI mapping of `configs/labels.json` (de Chazal et al. 2004) is used unchanged.
- Two INCART symbols that do not occur in MIT-BIH have a standard AAMI EC57 class and are mapped to N: `n`
  (supraventricular escape, 32 beats) and `B` (bundle branch block, unspecified, 1 beat).
- Non-beat annotations (e.g. `+`) are excluded and counted. No other symbol may be remapped.
- **Supplementary analysis:** the same metrics excluding the `n`/`B` beats.

## 3. Lead and signal
- **Lead:** lead II, the closest available to MIT-BIH MLII, with no substitution and no amplitude or polarity
  adaptation. INCART lead II is a standard limb lead from a 12-lead Holter; MLII is a modified lead with torso
  placement. This mismatch is a known source of domain shift and is part of what the evaluation measures.
- **Units:** mV, as provided in the headers (gains 250–1100 adu/mV).

## 4. Sampling-rate conversion
- Each whole record's lead II is resampled from 257 Hz to 360 Hz with `scipy.signal.resample_poly(x, 360, 257)`,
  before filtering.
- Annotation positions are rescaled as `round(sample × 360 / 257)`.

## 5. Annotation alignment
- **Primary and only analysis:** annotation positions are used as provided, after rescaling, with no realignment.
- INCART annotations mark the middle of the QRS from all 12 leads and were not manually position-corrected. MIT-BIH
  marks the R peak.
- Coverage inspection measured a median offset of 5.6 ms to the lead-II peak, with 88 % of beats within 10 ms
  (the model window was trained around MIT-BIH annotations).
- No alternative alignment is run, so there is no choice between analyses after seeing results.

## 6. Annotations outside the record and beat inclusion
- Annotations at negative sample index (7, one in each of I04, I17, I35, I44, I57, I72 and I74) or beyond the signal
  are excluded and counted.
- **Beat inclusion (causal candidate):** the beat must have a previous beat (pre-RR defined) and a complete window
  [−90, +126) samples after the 2-sample delay compensation.
- **Difference from development:** no next beat is required. In development the beat set came from the phase-1 rule,
  which also required a next beat, so the last beat of each record was excluded there.

## 7. Preprocessing (identical to development; verified by `tests/test_phase4_external.py`)
- **Filter:** causal Butterworth band-pass, 0.5–40 Hz, order 2 (`sosfilt`, initial state = `sosfilt_zi` × first sample).
- **Window:** [−250, +350] ms, with 2-sample group-delay compensation.
- **Normalisation:** per-beat z-score.
- **Rhythm features:** pre-RR, local and average RR, and rr_v2, all built from previous beats only.
- **Template:** template v2, built from earlier beats of the same record only.
- **Histories:** RR baselines and templates restart at the start of every record, as in development. Records of the
  same patient are not chained.
- Expert labels are used only to score predictions.

## 8. Reporting (primary and supplementary, fixed in advance)
- **Primary metrics:** 5-class macro F1 (all classes present), supported macro F1 (classes with ≥ 50 beats; expected
  N, S, V and F), balanced accuracy, accuracy (secondary), per-class precision/recall/F1 and the confusion matrix.
- **S scorecard:** S→N count, N→S rate and N false-positive rate.
- **Per-patient metrics** for all 32 patients (records pooled per patient, using patient IDs from the headers).
- **Patient-level bootstrap** (1,000 resamples of patients, seed 0): 95 % intervals for supported macro F1, supported
  balanced accuracy, S recall and V recall.
- **Q** (6 beats): reported, explicitly unsupported.
- **F** (219 beats, 14 patients): reported per patient. This is the first test of F on a patient population not
  dominated by one person.
- **Supplementary:** results excluding `n`/`B` beats.

## 9. Interpretation rules, fixed before seeing results
- **Selection bias:** INCART results are expected to be lower than development estimates, because about 25 Phase-4
  experiments were compared on the same 22 development patients.
- **No re-tuning:** no model, feature or threshold will be changed in response to INCART results within this
  protocol. Any later change needs a new protocol and new external data.
- **What counts as a generalisation claim:** S recall and supported macro F1 whose bootstrap intervals overlap the
  development estimates. Other outcomes will be reported as degraded generalisation.
- **Status:** this is research evaluation, not clinical validation.
