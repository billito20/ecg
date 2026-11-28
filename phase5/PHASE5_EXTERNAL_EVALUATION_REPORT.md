# Phase 5 — External evaluation of the frozen E602 on INCART

**Decision: B — partial generalisation.** E602 transfers to a different database and population for normal,
supraventricular and ventricular beats. Its fusion (F) output is unusable, it produces F and V false alarms on normal
beats in some patients, and Q cannot be assessed. This is a research measurement on 32 external patients, **not
clinical validation**.

## 1. What was evaluated, and how the evaluation was protected
- **Candidate:** E602, frozen in Phase 4. It is a causal compact CNN whose waveform input is only *beat − the patient's
  own running template*, plus causal RR features. There are three final models (seeds 42, 1, 2), trained on the 22
  MIT-BIH development patients; the decision rule is the argmax of their mean softmax.
- **Pre-execution checks** (`pre_execution_checks.json`, written before any result existed):
  - all 10 frozen SHA-256 checksums matched (weights, metadata, protocol, evaluation script, configs);
  - the protocol hash matched;
  - the fresh-process reload check had passed;
  - the guard refused to run without `--execute`;
  - INCART: 230/230 files matched the official checksums; 75 records, 32 patients, 257 Hz, 12 leads, lead II in all;
  - pipeline-equivalence tests passed (16/16).
- **Execution:** once, with the frozen command `.venv-ml\Scripts\python.exe scripts\phase4_external_eval.py --execute`
  (2 min 57 s, CPU). The output `phase4/external/incart_results.json` has SHA-256 `cd98cbc5…a3cacc`. A second
  `--execute` was refused.
- **Nothing was changed** in the model, preprocessing, class mapping or decision rule, before or after seeing results.
  The MIT-BIH test set was not loaded.
- **Post-hoc analysis** (per record, V investigation): per-beat predictions were rebuilt with the frozen script's own
  functions and asserted **identical** to the official pooled and per-patient confusion matrices before any further
  analysis (`scripts/phase5_analysis.py`).

## 2. Data coverage (evaluated beats)
- **Evaluated:** 175,804 beats from 32 patients and 75 records.
- **Excluded:** 7 annotations before the record start; 96 beats without a previous beat or a complete window;
  12 non-beat `+` annotations.
- **Mapping additions per protocol:** `n` → N (32 beats) and `B` → N (1 beat). The supplementary analysis without
  them gives identical results to 4 decimals.

| Class | Beats | Patients with ≥ 1 | ≥ 10 | ≥ 50 | Largest single-patient share |
|---|---:|---:|---:|---:|---:|
| N | 153,614 | 32 | 32 | 32 | 6 % |
| S | 1,959 | 19 | 10 | 4 | 57 % (patient 15) |
| V | 20,006 | 31 | 28 | 22 | 15 % |
| F | 219 | 14 | 6 | 2 | 26 % |
| Q | 6 | 4 | 0 | 0 | 33 % — **unsupported** |

## 3. External results (pooled; 95 % intervals from a patient-level bootstrap, 1,000 resamples)
| Metric | Value |
|---|---|
| **Supported macro F1** (N, S, V, F) | **0.520** [0.448, 0.586] |
| 5-class macro F1 (all present classes, incl. Q) | 0.416 |
| Balanced accuracy, 5-class | 0.636 |
| Balanced accuracy, supported classes | 0.795 [0.742, 0.842] |
| Accuracy (secondary; dominated by N) | 0.878 |

| Class | Precision [95 % CI] | Recall [95 % CI] | F1 | One-vs-rest false-positive rate | Predicted |
|---|---|---|---:|---:|---:|
| N | 0.996 [0.989, 0.999] | 0.882 [0.840, 0.919] | 0.935 | 0.025 | 135,968 |
| S | 0.199 [0.031, 0.391] | **0.880** [0.742, 0.919] | 0.325 | **0.040** | 8,653 |
| V | 0.728 [0.541, 0.879] | **0.855** [0.774, 0.939] | 0.786 | **0.041** | 23,505 |
| F | **0.016** [0.005, 0.033] | 0.562 [0.401, 0.716] | 0.031 | 0.043 | 7,672 |
| Q | 0.000 | 0.000 (0 of 6) | 0.000 | 0.00003 | 6 |
The class CIs other than the four bootstrapped in the frozen script were computed post hoc with the same procedure.

**Confusion matrix** (rows = reference, columns = predicted; `PHASE5_CONFUSION_MATRIX.csv`):
| | N | S | V | F | Q |
|---|---:|---:|---:|---:|---:|
| **N** | 135,420 | 6,402 | 6,146 | 5,640 | 6 |
| **S** | 53 | 1,724 | 176 | 6 | 0 |
| **V** | 473 | 521 | 17,110 | 1,902 | 0 |
| **F** | 22 | 6 | 68 | 123 | 0 |
| **Q** | 0 | 0 | 5 | 1 | 0 |

**S scorecard:**
- Only 53 S beats (2.7 %) are called N.
- N→S rate is 4.2 % (6,402 normal beats).
- The N false-positive rate (N called anything else) is 11.8 %: 4.2 % → S, 4.0 % → V, 3.7 % → F.

## 4. Per-patient and per-record results (`PHASE5_PER_PATIENT_RESULTS.csv`, `PHASE5_PER_RECORD_RESULTS.csv`)
- **Overall:** per-patient macro F1 (present classes) has median 0.55, range 0.27–0.90. Per-patient N recall has
  median 0.93, minimum 0.62.
- **V** (28 patients with ≥ 10 V beats):
  - 20 patients ≥ 0.9; only patient 27 below 0.5 (0.38);
  - also low: 10 (0.52), 24 (0.63), 19 (0.65), 16 (0.72);
  - three patients (19, 27, 14) hold 70 % of the 2,896 missed V beats.
- **S** (10 patients with ≥ 10 S beats): recall 0.55–1.00; lowest are 28 (0.55), 18 (0.64), 27 (0.70) and 30 (0.71).
- **N recall below 0.8 in 5 patients:**
  - 1 (0.62, 22 % called V);
  - 5 (0.63, 28 % called V);
  - 9 (0.78, mostly F and S);
  - 14 (0.78);
  - 22 (0.80, 20 % called S).
- **F** (14 patients): per-patient recall 0.0–1.0 on very small counts. Patients 9 (56 beats) 0.71, 32 (55) 0.42,
  16 (30) 0.87, 2 (26) 0.42, 27 (23) 0.30.

## 5. Comparison with earlier evidence — different populations, not interchangeable
| Evaluation | Population | Model | Supported macro F1 | 5-class macro F1 | S recall (precision) | V recall (precision) | N→S |
|---|---|---|---:|---:|---|---|---:|
| **Training fit** (in-sample) | 22 MIT-BIH development patients, the same beats the final models were trained on | E602 final models | 0.754 | 0.727 | 0.956 (0.439) | 0.957 (0.830) | — |
| **Development cross-validation** | 22 MIT-BIH development patients, each held out once | Phase-3 combined (R-C1) | 0.429 | 0.350 | 0.360 (0.096) | 0.900 (0.474) | 0.067 |
| **Development cross-validation** | same | **E602**, 3 seeds (seed ensemble) | 0.479 (0.481) | 0.383 (0.385) | 0.545 (0.177) | 0.825 (0.575) | 0.046 |
| **Frozen internal test** (Phase 1) | 21 MIT-BIH test patients (DS2 minus 202) | Phase-1 selected CNN (non-causal, different model) | 0.505 | 0.408 | 0.354 (0.230) | 0.957 (0.751) | 0.048 |
| **External evaluation** (Phase 5) | 32 INCART patients, other database/lead/hardware | **E602** frozen | **0.520** [0.448, 0.586] | 0.416 | **0.880** (0.199) | **0.855** (0.728) | 0.042 |

Reading the table:
- **The training fit (0.754) is far above every held-out measurement.** That gap is the patient-generalisation gap.
- **The external supported macro F1 lies inside its interval around the development estimate**, so it is not degraded.
- **External S recall (0.88) is *higher* than development (0.55)**, so its interval does not contain the development
  estimate. The protocol's "overlap" wording assumed degradation. The difference is explained by population: only
  **4.8 %** of INCART S beats follow another S beat, against **46.8 %** in MIT-BIH development, where S runs (patient
  209) and atrial fibrillation (201/202) caused most S failures. External S recall stays 0.866 without the patient who
  contributes 57 % of S beats.
- **The Phase-1 test row is a different model on different patients.** It is shown only as context.

## 6. The main risk: V recall
- **V recall did not collapse:** pooled 0.855 [0.774, 0.939], against 0.825 in development.
- **The failures are concentrated:** 70 % of misses come from patients 19, 27 and 14.
- **Where missed V go:** **F (1,902, 66 %)**, S (521) and N (473).
- **Mechanism 1, template contamination.** In patient 19, **59 % of the beats admitted into the "normal" template were
  V beats** (patient 27: 9 %), so V looked normal relative to the template. One-third of missed V with a valid template
  correlate ≥ 0.9 with it, against 1 % of detected V.
- **Mechanism 2, non-premature or template-like V.** Among valid-template beats, missed V are barely premature
  (RR / baseline 0.95 vs 0.68 for detected V) and more template-like (median correlation 0.64 vs 0.30). Without
  prematurity or a clear shape difference, the relative-only model calls them F.
- **Lost absolute morphology is weakly supported.** Missed V are not wider than detected V (median QRS 42 vs 50 ms).
  The failures are better explained by contamination and by V beats that resemble the patient's own dominant beat.
  Details and hypotheses: `PHASE5_FAILURE_ANALYSIS.md`. None of these were tested on INCART.

## 7. Strongest evidence, biggest failure, limitations, next bottleneck
**Strongest evidence**
- On 32 unseen patients from another database, lead and recorder, supported macro F1 was 0.520 [0.448, 0.586].
  This is consistent with development, not degraded.
- S recall 0.88 with only 53 S→N errors, and V recall 0.855 with 20 of 28 V patients ≥ 0.9.
- All with causal inputs and no INCART tuning.

**Biggest failure: F.**
- 7,672 beats were predicted F at **1.6 % precision**: 5,640 normal beats and 1,902 V beats were called F.
- Recall on the 219 true F beats is 0.56. That is not usable.
- Together with N→V (4.0 %) and N→S (4.2 %), it gives an N false-positive rate of 11.8 %.

**Limitations**
- **Population.** 32 patients (17 M, 15 F) tested for coronary artery disease; one database.
- **Signal differences.** INCART lead II is a standard limb lead, not MIT-BIH's modified MLII. Annotations are
  mid-QRS and not position-corrected.
- **Expert beat positions.** No R-peak detector was used.
- **Class coverage.** S is dominated by one patient (57 %). Q has 6 beats. F has 219 beats, 2 patients with ≥ 50.
- **Uncalibrated scores.**
- **Dependence between beats.** The patient bootstrap is the only defensible interval method here; beats within a
  patient are not independent.
- **Not clinical validation.**

**Next research bottleneck**
1. **F: data, not modelling.** Training F from more patients is required; the model's F output currently acts as a
   catch-all for ambiguous beats.
2. **Template integrity.** V beats can enter the patient's normal template (patient 19). The next development phase
   should test contamination detection on MIT-BIH development data only. INCART is now used and can no longer serve as
   an untouched test.
3. **N-specificity in some patients.** N→V in patients 1 and 5, N→S in patient 22.
4. **A new untouched external dataset** is needed for any re-evaluation after further development.
