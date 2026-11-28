# Phase 5 — Failure analysis (measurement only; E602 not modified, nothing tested on INCART)

Source: `phase5_analysis.json` and `per_beat_predictions.npz`. These were rebuilt from the frozen script's functions
and members, and verified identical to the official result.

## 1. V (the main Phase-4 risk)
| Quantity | Value |
|---|---|
| V beats / detected / missed | 20,006 / 17,110 / 2,896 (recall 0.855) |
| Missed V predicted as | **F 1,902**, S 521, N 473 |
| Patients with ≥ 10 V | 28; 20 have recall ≥ 0.9; 1 below 0.5 (patient 27: 0.38) |
| Patients holding most misses | 19 (944), 27 (588), 14 (504), 16 (384), 10 (145), 2 (99); the top 3 hold 70 % |
| V recall when the template was valid / not valid | 0.825 / 0.893 (56 % of V beats had a valid template) |
| Missed V with an invalid template | 939, of which 848 → F |

**Detected vs missed V** (valid-template beats only; with an invalid template the template equals the beat, so
similarity is 1 by construction):
| | Detected V (9,249) | Missed V (1,957) |
|---|---:|---:|
| Median correlation with the patient's template | 0.30 | **0.64** |
| Median RMS difference from the template (z units) | 1.17 | 0.85 |
| Share with correlation ≥ 0.9 | 1 % | **33 %** |
| Median pre-RR / slow baseline | 0.68 | **0.95** |
| Median absolute QRS width (ms) | 50 | 42 |
| Median template QRS width (ms) | 22 | 25 |

**Template contamination** (labels used only after the fact): over all INCART records 0.76 % of admitted template
beats were V. The exceptions are **patient 19, where 58.6 % of admitted beats were V**, and patient 27 (8.8 %).
Patient 19 has 1,216 V beats against 3,874 N (frequent, regularly timed V). These pass the RR gate and,
once in the template, make V the "normal" reference.

**Interpretation and hypotheses for the next development phase** (to be tested on MIT-BIH development data only):
- **H1 Template contamination guard.** Reject admission of beats that are wide or deviate strongly from a long-term
  median, or keep two templates and track which one dominates. Prediction: fixes patient-19-type misses.
- **H2 Non-premature V.** A V beat with no prematurity and a template-like shape is the relative-only model's blind
  spot. Prediction: a small absolute-morphology pathway (QRS width/energy relative to population norms, not the full
  waveform), restricted to beats with no prematurity, would recover these without losing E602's patient-relative
  benefits. E601 (full absolute channel) lost them.
- **H3 F as a catch-all.** Most missed V become F. Removing or merging F (V+F) during training, or reporting F
  separately, would show how much of the V error is F confusion.

**Is absolute morphology lost?** Only weakly supported: missed V are not wider than detected V. The evidence points to
template contamination and non-premature, template-like V rather than to a general loss of width information.

## 2. F
- **219 F beats from 14 patients** (largest share 26 %), the first test of F on a diverse population.
- **Recall 0.562 [0.40, 0.72], but precision 0.016:** 7,672 F predictions.
- **Where the false F come from:** 5,640 normal beats, concentrated in patients 20 (877), 16 (822), 1 (582), 13 (521)
  and 5 (465); and 1,902 V beats, mainly patients 19 (848), 16 (380) and 14 (339).
- **Conclusion:** the model has some F signal across databases, but its F output acts as a catch-all for ambiguous
  beats. F remains **not usable**. Training data with F from many patients is required.

## 3. S
- **Recall 0.880, with only 53 S→N.** Precision is 0.199 because of 6,402 N→S, concentrated in patients 22 (1,013),
  16 (775), 6 (412), 10 (399), 28 (381) and 5 (361).
- **Per-patient recall (≥ 10 S beats):** 0.55–1.00.
- **The external S population is easier than development:** 4.8 % of S beats follow another S, against 46.8 % in
  MIT-BIH development. The development S failures (runs in 209, AF in 201/202) are rare in INCART. The INCART S result
  therefore says little about S inside runs or AF.

## 4. N specificity
- **N recall 0.882;** 11.8 % of N beats are called something else (S 4.2 %, V 4.0 %, F 3.7 %).
- **Patients with N recall < 0.8:**
  - 1: 0.62, 22 % → V;
  - 5: 0.63, 28 % → V;
  - 9: 0.78;
  - 14: 0.78;
  - 22: 0.80, 20 % → S.
- These are the external counterpart of MIT-BIH patients 115 and 230. Possible causes, untested: unusual dominant
  morphology at the start of a recording before the template is valid, or a lead-II morphology that differs from MLII.

## 5. Q
- **6 beats in 4 patients;** 5 predicted V and 1 F, none correct.
- Q remains unsupported; no conclusion is possible.

## 6. Seed agreement
- All three frozen members agree on 89.6 % of beats.
- The decision rule (mean softmax) was fixed before evaluation.
