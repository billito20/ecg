# Phase 7 — pre-registered protocol (written 2026-11-18, before any Phase-7 result)

Amendments after results must be appended with a date, never edited in place.

## Scope
Machine-learning pipeline only (no firmware). MIT-BIH development patients only: 22 patients, 53,111 beats, the
same 5 patient-grouped folds (`data/splits/cv_folds.json`), the same beats, labels and order as Phases 1–6.
**Never read:** the frozen MIT-BIH test partition, INCART (consumed in Phase 5), and any INCART-derived result.
No claim of external generalisation is possible: no untouched external ECG dataset is approved and available.

## Reference
**P6-T2** (E602 + quarantine template). Saved runs: `phase6/runs/P6-T2` (seeds 42, 1, 2) and `phase6/runs/P6-T2R`
(seeds 3, 4, 5). Phase-6 files are read, never written.

## Seeds and the decision rule (stricter than Phase 6; fixed now, before results)
- Selection seeds 42, 1, 2 for every CNN experiment; confirmation seeds 3, 4, 5 for any candidate considered for
  promotion.
- The Phase-6 gates G3–G8 are applied **unchanged** (thresholds as in `phase6/PREREGISTRATION.md`), against P6-T2 on
  matching seeds.
- **Promotion requires passing G3–G8 on the selection seeds AND, separately, on the confirmation seeds.** The six-seed
  pool is reported as secondary only. (Phase 6.1 showed that pooling six seeds after the fact hid two gate failures on
  the confirmation seeds.)
- Every comparison also reports a paired patient-cluster bootstrap 95 % interval for the supported-macro-F1
  difference (patient = resampling unit, 20,000 replicates, seed 20261118). A "demonstrated improvement" claim
  additionally requires the confirmation-seed interval to exclude zero. The interval is reported, not used to weaken
  any gate.

## Experiments (hypothesis and exact change, one change each)
| ID | Question | Exact change vs reference | Training |
|---|---|---|---|
| P7-R0 | Does the Phase-7 harness reproduce P6-T2? | none (P6-T2 config in the phase7 root) | seed 42 only; must be bit-identical to `phase6/runs/P6-T2/oof_s42.npz` |
| P7-H0 | Template-free fallback model | inputs = z-scored beat + timing_v1 + amplitude + rr_v2 (= Phase-4 E101; no morphology template; RR history retained) | seeds 42, 1, 2 (must reproduce Phase-4 E101 bit-for-bit) and 3, 4, 5 |
| P7-SW | Causal validity switch | per beat: P6-T2 scores if the quarantine template is valid at prediction time (`t3_valid`, computed from earlier beats only), else P7-H0 scores; no tuned parameter | none (combination of saved out-of-fold scores; seed s of P6-T2 paired with seed s of P7-H0) |
| P7-L1 | Lead sensitivity of the trained model | P6-T2 fold models (trained on MLII) scored out of fold on the second channel (V1; V5 in 114; V4 in 124) | none (inference only) |
| P7-L2 | Polarity and gain robustness | P6-T2 fold models scored on −1 × MLII, 0.5 × MLII and 2 × MLII | none (inference only) |
| P7-C2 | Can the pipeline learn from the second channel? | P6-T2 pipeline trained and tested on the second channel (`data.channel = "second"`) | seeds 42, 1, 2 (3, 4, 5 if considered for anything beyond characterisation) |

**Hypotheses.**
- **P7-SW:** the template-free model is better than P6-T2 on beats whose template is invalid (12.4 % of beats, where
  P6-T2 sees neutral template inputs). The switch then raises supported macro F1 and V recall without changing
  any valid-template prediction. Risk: more N→S on invalid beats, because E101 had a higher N→S rate.
- **P7-L1/L2:** a model trained on MLII loses performance on a different lead or inverted polarity. The relative
  (beat − own template) representation may lose less than absolute features. Only the mV amplitude features are
  gain-dependent, so gain errors should matter less than lead or polarity changes.
- **P7-C2:** the MIT-BIH second channel (mostly V1) is a different lead geometry. A model trained on it is expected to
  differ from MLII. It is characterisation, not a promotion candidate: the deployment lead is decided by electrode
  placement, not by score.

**Not a database-to-device equivalence.** MLII and V1 are modified Holter leads of 1975–79 recordings. An AD8232
placement can at best approximate one of them. None of these experiments validates the AD8232.

## Measurements for every experiment
- Supported macro F1; per-class precision/recall; confusion matrix; N→S, N→V and N→F rates; per-patient results.
- Paired fold, seed and patient-bootstrap comparisons against P6-T2.
- Gates G3–G8.
- Coverage and recovery where a template is involved; runtime and model size.

## Rhythm-context analysis (D)
S and V errors of P6-T2 by patient and by MIT-BIH rhythm annotation, with labels and rhythm annotations used only
after the fact. This analysis is **exploratory**. Any model change motivated by it must be pre-registered as a dated
amendment before it is trained. F is treated as unresolved unless several patients support an improvement.

## Budget
At most ~6 trained configurations. Negative results are reported.

## Amendment 1 (2026-11-18; written after the D analysis and the P7-SW/P7-L/P7-C2 results, before P7-D1 was trained)
**Evidence (exploratory, P6-T2, confirmation seeds):**
- 52 % of missed S beats are *not premature* against the slow RR baseline (S recall 0.25 for these beats vs 0.67
  for premature S beats), and 58 % of misses are inside runs of ≥ 3 S beats.
- In patient 209 (SVTA), S beats at positions 0–9 of a run have pre-RR/baseline 0.62–0.78 and recall 0.36–0.81. From
  position 10 on, the ratio is 0.96 and recall 0.20: the 32-interval median baseline has adapted to the tachycardia.
- Patient 207's 20+-beat SVTA run shows the same pattern (baseline 0.50 s).

**P7-D1 — one change vs P6-T2:** add a side block `rr_ref` with 2 causal features, computed per record from beat
times only (no labels, no morphology):
1. `rrref_pre_over_ref` = current pre-RR / reference baseline, where the reference baseline is the median of the last
   32 *reference* intervals. An interval is a reference interval if it is ≥ 0.85 × the reference baseline in force
   when it occurred, i.e. not abruptly premature. The first 4 intervals of a record are accepted unconditionally. A
   gradual rate change keeps updating the baseline; an abrupt premature run does not.
2. `rrref_since_ref` = number of consecutive non-reference intervals up to and including the current one, capped at
   64, divided by 64.

**Release rule:** after 64 consecutive non-reference intervals, the reference history is replaced by the last 8
intervals, so that a sustained new rhythm is eventually accepted.

All parameters are fixed here: 32, 0.85, 4, 64, 8, and a default of 0.8 s before any interval exists. The
template, rr_v2 and every other input are unchanged.

**Hypothesis:** S recall rises inside sustained SVT runs (209, 207) without breaking the S protection gate.
**Risk:** in atrial fibrillation/flutter (201/202, 203), short irregular intervals are excluded from the reference,
which biases it upwards. That could raise N→S, which is already the main false-S source. The G5 N→S margin (+0.005)
tests exactly this.

**Seeds and decision:** selection seeds 42, 1, 2 first. Confirmation seeds 3, 4, 5 only if all gates pass on the
selection seeds (a candidate that fails there cannot be promoted under the rule above). Gates and decision rule
unchanged.

## Amendment 2 — Phase 7 round 2 protocol (2026-11-18; written before any round-2 model was trained or any round-2 analysis was run)

### Status of the evidence (stated first)
- **This remains development research.** The same 22 MIT-BIH development patients have been used for model
  selection since Phase 2. Seeds 3/4/5 re-use those patients: they test robustness to training randomness, not
  generalisation to new patients. Nothing in round 2 is external or confirmatory in the population sense.
- **Already seen in round 1 (not new evidence):** out-of-fold results of E602 (P6-R0/R0R), P6-T2 (P6-T2/T2R), the
  RR+waveform template-free model P7-H0 (= Phase-4 E101 inputs), the validity switch P7-SW, P7-D1, and the
  rhythm-context error analysis. Round-2 comparisons that involve only these are reported for completeness and
  labelled "previously seen".
- **New in round 2:** the causal RR-only models (A), the waveform-only CNN (B), the new fallback/abstention strategies
  (C) and the error-attribution analysis (D).
- **Never read:** the frozen MIT-BIH test partition, INCART and anything derived from it. Patient partitions, labels,
  beat order, preprocessing and the supported-class definition are unchanged.

### Research questions
- **RQ1 (A):** what do causal RR features alone achieve?
- **RQ2 (B):** what is the incremental contribution of waveform morphology, and of patient-relative template
  history, over causal RR?
- **RQ3 (C):** when is patient-relative information unsafe (template invalid), and how should the system behave
  then: fallback, blend or abstain?
- **RQ4 (D):** what causes the residual errors in patients 209, 201/202, 124, 207 and 230? Analysis only: no
  targeted model is trained in round 2.

### Exact experiments
All use the 5 patient-grouped folds of `data/splits/cv_folds.json`, data cache 7cf4b3cadb53 or c182a65af0b3 (both
byte-identical to Phase 6), 12 epochs, Adam 1e-3, weight decay 1e-4, batch 256, class-weight cap 10.

| ID | Inputs (all causal at the beat) | Model | Seeds |
|---|---|---|---|
| A1 | pre-RR (interval ending at the current beat) | logistic regression, C = 0.1, balanced class weights capped at 10, scaler fitted on training folds | deterministic |
| A2 | A1 + causal baselines and ratios: local_rr, avg_rr, rr2_base_s, pre/local, pre/avg, rr2_pre_over_base | as A1 | deterministic |
| A3 | all causal RR features: timing_v1 (5) + rr_v2 (9) | as A1 | deterministic |
| **P7-RR** | as A3 (timing_v1 + rr_v2); no waveform, no template, no amplitude | the CNN's head without the convolutional branch (dropout 0.3, hidden 64) | 42,1,2 + 3,4,5 |
| **P7-WF** | z-scored beat window + 2 amplitude features; no RR timing, no template | the compact CNN (as E602) | 42,1,2 + 3,4,5 |

**Ladder (B):** P7-RR → P7-WF → P7-H0 (RR + waveform; previously seen) → E602 (+ patient-relative template v2;
previously seen) → P6-T2 (+ quarantine; previously seen). All CNN models share the architecture; P7-RR uses the same
head.

**Fallbacks on P6-T2 (C).** Template validity `t3_valid` and confidence `t3_extra[:, 4]` (0 when invalid) are
computed from earlier beats only. Combinations use saved out-of-fold scores, seed s with seed s.

| ID | Rule |
|---|---|
| FB-WF | P6-T2 if template valid, else P7-WF |
| FB-RR | P6-T2 if template valid, else P7-RR |
| FB-RRWF | = P7-SW (P6-T2 if valid, else P7-H0); previously seen |
| FB-CONF | every beat: c·p(P6-T2) + (1 − c)·p(P7-H0), with c = template confidence; no tuned parameter |
| ABST-1 | P6-T2 if valid, else **abstain** |
| ABST-2 | P6-T2 if valid; else P7-H0 unless its maximum softmax < 0.5 (fixed now), then **abstain** |
| FB-E602 | secondary: E602 if its v2 template is valid (`t2_valid`), else P7-H0 |

**Reliability measures (C).**
- Validity rate; time to the first valid template (beats and seconds); invalid-stretch lengths after the first valid
  beat (pooled distribution); recovery.
- Performance in three windows around every stretch: the 10 valid beats before it, the stretch itself, and the first
  10 valid beats after it.
- All reported by patient.

**Error attribution (D),** operational criteria fixed now, applied to P6-T2 errors on the confirmation seeds:
- **rhythm adaptation:** missed S beat with rr_v2 pre/baseline ≥ 0.85 but `rr_ref` ratio < 0.85;
- **not premature at all:** both ratios ≥ 0.85;
- **morphology similarity:** correlation of the z-scored beat with its valid template ≥ 0.95 (missed V or S), or
  < 0.80 (N→V);
- **template contamination:** ≥ 1 non-N beat among the last 20 admitted template beats;
- **template invalid** at the beat;
- **patient distribution shift:** the patient's median N-beat QRS width, amplitude and RR outside the 5th–95th
  percentile of the other patients' medians;
- **alignment:** the patient's median R-peak offset from the window centre outside the other patients' 5th–95th
  percentile.
- The causal RR-only model's recall on the same beats measures whether rhythm features are informative there.

### Outcomes
- **Primary (unchanged definition):** pooled out-of-fold supported macro F1 (N, S, V, F), seed mean, **confirmation
  seeds**.
- **Key secondary:** macro F1 over N, S, V (F is not learnable).
- **Other secondary:**
  - per-class precision/recall/F1;
  - N→S, N→V, N→F;
  - per-patient macro recall (classes with ≥ 10 beats in the patient) and its paired differences;
  - coverage and abstention rate;
  - N→V on template-invalid beats.
- **Abstention scoring:** an abstained beat stays in every denominator. It counts as a miss for its class's recall
  and is neither a correct N nor a false alarm. Coverage = share of beats answered.

### Statistics and multiplicity
- Paired patient-cluster bootstrap (patient = resampling unit; 20,000 replicates; seed 20261118; the same resample
  for both models and all seeds of a group).
- Exact within-patient permutation test (2²² swaps).
- Per-patient paired differences: the number of patients better, worse and unchanged (|Δ| < 0.01), with median and
  interquartile range.
- **Holm correction within each family:**
  - **B family** (4 new-information comparisons): P7-WF vs P7-RR; P7-H0 vs P7-RR (waveform adds to RR); P7-H0 vs
    P7-WF (RR adds to waveform); E602 vs P7-H0 (patient-relative template adds). P6-T2 vs E602 is not re-tested; it
    is Phase 6.1's result.
  - **C family:** FB-WF, FB-RR and FB-CONF vs P6-T2.
  - Families are tested separately on the selection and the confirmation seeds. Confirmation-seed adjusted p-values
    are primary.

### Decisions (fixed now)
- **Promote** (fallback strategies only): passes G3–G8 vs P6-T2 on the selection AND, separately, the confirmation
  seeds; AND the confirmation-seed 95 % interval excludes 0; AND Holm-adjusted confirmation p < 0.05.
- **Retain as experimental:** positive point estimate on both seed groups without meeting the promotion rule.
- **Reject:** otherwise.
- **Abstention strategies** cannot pass recall-based gates by construction, because abstentions count as misses.
  They are judged descriptively on the coverage/error trade-off and are not promoted in round 2.
- **Ladder steps:** a contribution is "supported" if its Holm-adjusted confirmation p < 0.05 and the interval
  excludes 0; otherwise "not demonstrated".
- No round-2 result may be used to tune any rule above. A failed or negative result is reported as such.

## Amendment 3 — final FB-RR model and label-free wearer adaptation (2026-11-18; written before any adaptation result)

**User decisions (2026-11-18):**
- Final model = FB-RR (P6-T2; causal RR-only model when the quarantine template is invalid).
- "Testing" = patient-grouped development cross-validation plus integrity tests. No frozen test set, no INCART, and the
  reserved SVDB stays closed.
- "Self-improvement" = label-free adaptation to each wearer at prediction time: no retraining, no labels.

**Already in the model (unchanged):** the per-wearer RR baseline (rr_v2) and the per-wearer morphology template. Both
adapt from the wearer's own earlier beats.

**Design observation, made before this amendment:** in MLII the template's dominant QRS deflection is negative for a
large share of valid beats in patients 207 (95 %), 118 (71 %), 108 (53 %) and 230 (13 %). Polarity cannot be inferred
safely from QRS sign alone; the POL variant below is tested to quantify that harm.

**Adaptation variants.** Inference only, applied to the P6-T2 inputs; the RR-only fallback is unaffected by
amplitude and polarity.
- **Per-beat factor.** s_i is computed from the template state *before* beat i: `t3_ptp`, `t3_z` and `t3_valid` at
  beat i. The last factor is held while the template is invalid; s = 1 before the first valid template.
- **Applying it.** windows × s, template z × sign(s), template ptp × |s|. Template admission is invariant to s, so
  validity is unchanged.
- **GAIN:** |s| = clip(template ptp, p5, p95) / template ptp. p5 and p95 are the 5th/95th percentiles of the
  training patients' median valid-template ptp, computed **from the training folds only** (all 22 patients for the
  final model).
- **POL:** sign(s) = sign of the template's dominant deflection in −60…+100 ms.
- **GAIN+POL:** both.

**Conditions:** nominal MLII (NOM), −1 × MLII (INV), 0.5 × MLII (G05), 2 × MLII (G2). Data caches from round 1;
P6-T2 fold models; P7-RR out-of-fold predictions. Seeds 42/1/2 and 3/4/5.

**Adoption rule** (into the packaged model; otherwise packaged but disabled). A variant is adopted only if:
1. on NOM vs unadapted FB-RR it passes G5–G8 on both seed groups, and its confirmation 95 % interval for Δ macro F1
   over N, S, V has a lower bound ≥ −0.01; **and**
2. on at least one stress condition its confirmation Δ macro F1 over N, S, V vs unadapted FB-RR has a 95 % interval
   excluding 0.

Results are reported for every variant and condition, failures included.
