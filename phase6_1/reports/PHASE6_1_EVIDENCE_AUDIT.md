# Phase 6.1 — Independent evidence audit of Phase 6

**Scope.** This is a read-only statistical and editorial audit of Phase 6. No model was trained and no checkpoint was
changed. Every number below was recomputed from the saved out-of-fold (OOF) predictions and data caches by
`scripts/phase6_1_audit.py` (claims check: `scripts/phase6_1_claims.py`; tables: `scripts/phase6_1_tables.py`).

**Bottom line.**
- On the fresh **confirmation seeds (3, 4, 5)**, P6-T2 beats E602 (P6-R0) by **+0.0048** supported macro F1.
- The paired patient-cluster bootstrap gives a 95 % interval of **[−0.0100, +0.0209]**; the exact patient-level
  permutation test gives **p = 0.54**.
- On those seeds P6-T2 **fails two pre-registered promotion gates** (G3, and G6 on N→V).
- The larger Phase-6 headline gains came from the seeds used to *select* P6-T2, or from pooling those seeds with the
  fresh ones.
- The template-contamination reduction is real and deterministic. A performance improvement is **not demonstrated**.

## 1. Protection of existing research

- **Snapshot.** Before the audit, `scripts/phase6_1_protect.py` hashed **1,476** earlier-phase files (phase4 except
  `external/`, phase6, src, scripts, tests, configs, splits, development beat files).
- **Never-read paths.** Phase 5, INCART, the frozen MIT-BIH test partition and the test-record raw files were
  recorded by file metadata only. Their contents were never opened.
- **Raw data.** All 69 development raw files (23 records) match PhysioNet's official SHA-256.
- **Frozen E602.** 9 of the 10 checksums match. The 10th entry, `configs/external/incart.json`, is an INCART path
  and was deliberately not read.
- **Phase-6 caches.** All 6 data caches match the SHA-256 stored in their specs.
- **After the audit.** `phase6_1_protect.py verify` recomputes the snapshot. Its result is in
  `phase6_1/protection/verification_after.json`.
- **Nothing written.** Nothing under `phase4/`, `phase5/` or `phase6/` was written. The original Phase 6 reports are
  unchanged.

## 2. Reproduction from raw artefacts

| Check | Result |
|---|---|
| 33 saved Phase-6 metric files (11 runs × 3 seeds) recomputed from the OOF scores | confusion matrices identical; max \|Δ supported macro F1\| 1.1e-16 |
| 11 saved Phase-6 gate files re-derived by an independent re-implementation of `phase6_compare.py` | all gates, fold deltas and V deltas identical |
| P6-R0 vs Phase-4 E602, P6-R0R vs E602R | OOF scores bit-identical |
| All runs use the same 53,111 beats, labels, order, folds | asserted for every OOF file used |

## 3. Metric definitions (the source of most apparent inconsistencies)

- **Supported macro F1 (pooled OOF).**
  - The 5 folds' out-of-fold predictions are pooled (53,111 beats) and the F1 of N, S, V and F is averaged; these are
    the classes with ≥ 50 beats. Q (8 beats) is excluded.
  - Each seed gives one value. The headline is the mean ± SD over the seeds of a group.
  - F1 for F is about 0.03–0.04 for every model, so this four-class average sits near 0.49. Over N, S and V only it is
    about 0.64.
- **Fold-mean paired Δ (the G3 statistic).** Supported macro F1 is computed inside each fold, averaged over seeds,
  then the differences are averaged over the 5 folds.
  - F has ≥ 50 beats only in fold 1 (patient 208), so fold 1 averages four classes and folds 2–5 average **three**
    (N, S, V).
  - Fold values are therefore about 0.6 and the fold-mean Δ is not the same quantity as the pooled Δ.
  - Phase 6 reported the fold-mean Δ as "paired supported macro F1" without saying so.
- **Seed groups.**
  - **Selection** = 42, 1, 2: used to choose P6-T2 among 7 candidates.
  - **Confirmation** = 3, 4, 5: fresh seeds, run only after selection. This is the **headline** evidence.
  - **Pooled** = all six: secondary/exploratory.
  - Pairing is by seed number (seed s of P6-T2 vs seed s of the reference), on the same folds and patients.

## 4. The conflicting figures, resolved

Every Phase-6 figure below is arithmetically correct for *some* seed set and statistic. The problem was that the
seed set and statistic were not stated, and the most favourable versions led the summary.

| Figure in the Phase-6 reports | Recomputed | Seed set | Statistic | Baseline | Status |
|---|---:|---|---|---|---|
| P6-T2 supported macro F1 **0.496** | 0.4959 ± 0.0026 | selection 42/1/2 | pooled OOF, seed mean | — | correct; selection seeds |
| P6-T2 supported macro F1 **0.493** | 0.4929 ± 0.0060 | all six | pooled OOF, seed mean | — | correct; pooled (exploratory) |
| P6-T2R supported macro F1 **0.490** | 0.4899 ± 0.0075 | confirmation 3/4/5 | pooled OOF, seed mean | — | correct; **headline** |
| S recall **0.564** / **0.565** | 0.5645 | selection | pooled, seed mean | — | 0.564 correct; 0.565 (best-model report) a rounding slip |
| S recall **0.546** | 0.5464 | all six | pooled, seed mean | — | correct |
| S recall (fresh) **0.528** | 0.5284 | confirmation | pooled, seed mean | — | correct; **headline** |
| V recall **0.874** / **0.863** / **0.852** | 0.8744 / 0.8630 / 0.8516 | selection / six / confirmation | pooled, seed mean | — | all correct |
| Paired gain **+0.020** | +0.0204 (5/5 folds) | selection | fold-mean (G3) | P6-R0 | correct; selection seeds |
| Paired gain **+0.014** | +0.0140 (4/5) | all six | fold-mean (G3) | P6-R0 + P6-R0R | correct; statistic not stated |
| Fresh-seed gain **+0.008** | +0.0076 (4/5) | confirmation | fold-mean (G3) | P6-R0R | correct |
| *(not reported)* pooled paired Δ | +0.0174 / +0.0111 / **+0.0048** | selection / six / confirmation | pooled OOF, seed mean | matching seeds | the like-for-like pooled differences |

**Corrected P6-T2 headline (confirmation seeds 3/4/5, vs P6-R0R on matching seeds):**
- Supported macro F1 0.4899 ± 0.0075 vs 0.4851 ± 0.0061: **Δ +0.0048**. Per-seed Δ: −0.0003, +0.0030, +0.0117. Fold-mean
  Δ +0.0076 (4/5 folds).
- S recall 0.528 vs 0.511 (+0.017). V recall 0.852 vs 0.804 (+0.048).
- N→S 0.0318 vs 0.0329 (−0.0012). N→V 0.0438 vs 0.0370 (**+0.0068**).

## 5. Selection versus confirmation: why the gain shrank

| | Selection 42/1/2 | Confirmation 3/4/5 |
|---|---:|---:|
| P6-R0 supported macro F1 | 0.4785 | 0.4851 |
| P6-T2 supported macro F1 | 0.4959 | 0.4899 |
| Pooled paired Δ | +0.0174 | +0.0048 |
| Per-class F1 Δ, N / S / V / F | +0.000 / +0.034 / +0.025 / +0.010 | −0.002 / +0.020 / +0.004 / −0.003 |

- **Arithmetic.** The drop of 0.0126 splits into two nearly equal parts:
  - the reference ran **0.0066 lower** on the selection seeds (seed 2 gave 0.468, the lowest of all six reference
    runs);
  - P6-T2 ran **0.0060 higher** on them.
- **Seed noise.**
  - The per-seed paired Δ has SD 0.0098 over the six seeds. A three-seed mean therefore has SE ≈ 0.0057, and the
    difference between two three-seed means has SE ≈ 0.0080.
  - The observed drop is about 1.6 such SEs: ordinary training-seed noise, before any selection effect.
- **Winner's curse.**
  - P6-T2 ranked **1st of 7** candidates on the selection seeds. For 7 equally good candidates, the best one's noise
    is inflated by about 1.35 × SE ≈ +0.008 on average.
  - The selected candidate is therefore expected to regress on fresh seeds, and it did.
- **Shared reference.** All seven candidates were compared with the same three reference runs, which happened to be
  low. That inflated every candidate's apparent gain: 6 of 7 looked better than P6-R0 on the selection seeds.
- **Class mechanism.**
  - The V-recall gain persisted (+0.050 → +0.048), but N→V rose (+0.0014 → +0.0068), so V precision fell
    (0.587 → 0.551 for P6-T2R vs 0.567 for P6-R0R). The V-F1 gain almost vanished (+0.025 → +0.004).
  - The S-F1 gain shrank (+0.034 → +0.020).
- **Fresh seeds remove seed selection, not patient selection.** The same 22 patients chose P6-T2 and then
  "confirmed" it. Patient-specific advantages, such as 215's V recall 0.32 → 0.81, recur on any seed. This
  **patient-level winner's curse cannot be removed without new patients.**

## 6. Patient-level uncertainty

**Method.**
- **Resampling.** Paired patient-cluster bootstrap with **B = 20,000** replicates and NumPy `default_rng(20261118)`.
  - The patient is the resampling unit: 22 draws with replacement, keeping all beats of each drawn patient.
  - One resample matrix is applied to P6-T2 and the reference, and to every seed of the group, so the pairing is
    preserved.
  - The statistic is the seed-averaged difference in pooled supported macro F1.
- **Primary analysis:** confirmation seeds. Selection seeds and the six-seed pool are reported separately.
- **Supported class set.**
  - Primary: fixed N, S, V, F. A resample missing one of them would be invalid; none occurred (20,000/20,000 valid).
  - Sensitivity 1: the engine's rule (classes with ≥ 50 beats in each resample). F stays supported in 77 % of
    resamples.
  - Sensitivity 2: macro F1 over N, S, V only.
- **Further intervals:** BCa (jackknife acceleration) and a leave-one-patient-out jackknife-t interval (21 df).
- **Exact permutation test.** All 2²² = 4,194,304 within-patient swaps of the two models' predictions (all seeds of a
  patient swapped together); two-sided p.

**Results** (generated table; `PHASE6_1_PATIENT_BOOTSTRAP.csv`, figure `figures/PHASE6_1_bootstrap_T2_vs_R0.png`):

| Seed group | Observed Δ | Boot mean / median | Percentile 95 % | BCa 95 % | Jackknife-t 95 % | Share Δ ≤ 0 | Exact permutation p |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Confirmation 3/4/5 (primary)** | **+0.0048** | +0.0051 / +0.0049 | **[−0.0100, +0.0209]** | [−0.0106, +0.0201] | [−0.0143, +0.0239] | 0.27 | **0.542** |
| Selection 42/1/2 | +0.0174 | +0.0169 / +0.0166 | [−0.0011, +0.0370] | [+0.0000, +0.0389] | [−0.0074, +0.0422] | 0.036 | 0.155 |
| All six (exploratory) | +0.0111 | +0.0110 / +0.0108 | [−0.0052, +0.0284] | [−0.0050, +0.0287] | [−0.0105, +0.0328] | 0.106 | 0.254 |

Secondary metrics on the confirmation seeds (95 % patient-bootstrap intervals):

| Metric | P6-R0R | P6-T2R | Δ | 95 % interval |
|---|---:|---:|---:|---:|
| Macro F1 over N, S, V | 0.6333 | 0.6406 | +0.0073 | [−0.0114, +0.0256] (permutation p = 0.48) |
| S recall | 0.5114 | 0.5284 | +0.0170 | [−0.0273, +0.0369] |
| V recall | 0.8036 | 0.8516 | +0.0480 | [−0.0066, +0.1109] |
| N→S rate | 0.0329 | 0.0318 | −0.0012 | [−0.0065, +0.0029] |
| N→V rate | 0.0370 | 0.0438 | +0.0068 | [−0.0023, +0.0191] |

**Interpretation.**
- **No demonstrated improvement.** On the primary analysis every interval includes zero, and the permutation test is
  far from significance. The data are compatible with no improvement, a small loss of about 0.01, or a gain of about
  0.02.
- **The only consistent direction is V recall.** It rises by about 0.05 in every seed group. The interval excludes
  zero on the selection seeds and the six-seed pool, but not on the confirmation seeds. The gain is paid for with
  more N→V false alarms.
- **The intervals are probably too narrow, not too wide.**
  - With only 22 clusters, percentile bootstrap intervals tend to under-cover.
  - The patients are highly heterogeneous: patient 208 carries 90 % of F beats; 209 and 201/202 carry 57 % of S
    beats; 207, 223 and 106 account for 85 % of P6-T2's missed V beats (confirmation seeds).
  - The jackknife-t intervals are wider. On the selection seeds the percentile interval almost excludes zero, yet the
    exact permutation p is 0.155: method choice matters at this sample size.
- **No statistical significance is claimed for any analysis.**

**What population the interval describes.**
- It describes variability from **sampling patients** like these 22 MIT-BIH development patients: Holter recordings
  from 1975–79, MLII lead, arrhythmia-rich by design, many on antiarrhythmic drugs. Each patient is scored by a
  fold model that never saw them.
- It **holds fixed**: which patients were available for training in each fold (the bootstrap does not retrain), the
  three seeds, the expert beat positions and the reference annotations.

**What it cannot establish.**
- Performance on other databases, other leads, the AD8232 front end, or real-time beat detection.
- Freedom from selection bias: the same patients selected P6-T2.
- Clinical usefulness.

**What the permutation test establishes.** It is valid, conditional on these patients and seeds, for the sharp null
"the two models' predictions are exchangeable within every patient". It says nothing about new patients.

## 7. Errors found in the original reports

All **167** quantitative claims in the Phase-6 research, best-model, template and F reports were checked against
recomputed values (`PHASE6_1_CLAIM_CHECK.csv`). **151 are correct.** The other 16:

| Kind | Claim | Finding |
|---|---|---|
| unsupported wording | best-model report: "the gain is real but modest" | fresh-seed Δ +0.0048, interval includes zero; "real" is not demonstrated |
| definition | "median recovery 4 → 8.5 beats" | a median over records of per-record medians in which records with no invalid stretch count as 0. Pooled over all stretches the median is 25.5 → 26 beats (≈ 20 s); the mean 52 → 72 beats; beats inside invalid stretches rose 3,744 → 6,103 (+63 %) |
| definition | "six-seed paired supported macro F1 +0.014" | the fold-mean (G3) statistic; the pooled difference on the same seeds is +0.011 |
| incomplete | P6-M1 "rejected (S, per-patient)" | M1 also failed G3 (fold-mean +0.0085 < +0.010) |
| incomplete | "48,085 parameters (48,725 for M1)" | P6-T5 has 48,149 (one extra side feature) |
| count | F analysis: "42 F beats spread over 9 others" | 43 (415 total; 372 in patient 208; the Phase-4 report says 373) |
| rounding | "64 %" V-contamination reduction; strict admission "V −10 %"; "−4.7 pp" coverage; P6-R0 "0.479"; six-seed S precision "0.18"; best-model S recall "0.565"; two per-fold values; inference "0.11–0.14 ms" | 64.8 % (65 %); −11.0 %; −4.62 pp (computed from rounded coverages); 0.4785 (double rounding); 0.19; 0.564; 0.62 and 0.66; 0.08–0.14 ms |

No calculation error changes a gate verdict. The substantive problems are presentational: unstated seed sets and
statistics, the most favourable seed set leading the summary, and "real" for an effect whose interval includes zero.

## 8. Template contamination: denominators, benefit and cost

- **Denominator.**
  - Admitted template beats, i.e. beats that entered a patient's running template, over all **53,157** annotated
    beats of the 23 development records.
  - Labels are used only after the fact, to audit what was admitted.
  - Restricting to the 53,111 evaluation beats gives the same V share (0.393 % → 0.138 %).
- **Benefit (deterministic; no seed involved):**
  - V share of admitted beats **0.393 % → 0.138 %**: −0.255 percentage points absolute, **−64.8 % relative**
    (145 → 48 beats).
  - Record 208: 62 → 0 V. Record 223: 24 → 4. Record 106: 11 → 0.
  - Overall abnormal share 0.837 % → 0.553 % (−34 %). S contamination is essentially unchanged (0.398 % → 0.386 %).
- **Costs:**
  - **Valid-template coverage** 92.26 % → 87.65 % (−4.62 pp). The loss is concentrated: record 203 66.5 % → 29.6 %,
    208 71.1 % → 50.5 %, 119 98.2 % → 89.6 %.
  - **Recovery** (correctly defined above): beats inside invalid stretches +63 %; mean stretch 52 → 72 beats.
  - **Invalid-template beats are a liability.** On them, P6-T2 calls **31 %** of normal beats V (confirmation seeds;
    0.27 for E602), against 1.7 % on valid-template beats. Losing coverage converts directly into false V alarms:
    203's N→V rose 0.20 → 0.30, the largest negative patient influence on the gain.
- **Not eliminated.** Record 207 (bundle-branch rhythm) still admits 44 V beats (48 under v2). Its non-premature V
  beats resemble its wide normal beats.

## 9. F class (wording to be used everywhere)

> "F-class performance is not demonstrable from the available development data because the training examples are
> overwhelmingly concentrated in one patient."

- **The confound.** 372 of the 415 F beats (90 %) belong to patient 208; the other 43 are spread over 9 patients
  (at most 14 each).
  - In four of the five folds, 90–93 % of the training F beats come from 208.
  - In the fold that holds 208 out, the model trains on 39 F beats and must recognise 376.
  - Any F "learning" is therefore learning patient 208's own mixture of its V and N morphology.
- **This is not evidence that fusion beats cannot be classified.**
- **What would be needed:** F beats from many independent patients, e.g. ≥ 10 patients with ≥ 20 F beats each
  (a planning figure, not a validated requirement), with patient-grouped training. Plus a separate, untouched
  external dataset for testing.

## 10. Evidence grading

| Demonstrated | Promising (hypothesis-generating) | Unknown |
|---|---|---|
| All Phase-6 numbers reproduce from the saved predictions; references are bit-identical | V recall +0.05 with P6-T2 in every seed group (interval excludes 0 on selection and six seeds) | Whether P6-T2 improves overall performance at all (confirmation Δ +0.005, interval −0.010 to +0.021) |
| Quarantine cuts V template contamination by 65 % (208: 100 %) | | Behaviour on any other patients, database, lead or device |
| Quarantine costs 4.6 pp coverage and creates longer invalid stretches, which feed false V | | F-class learnability with more patients |
| On the confirmation seeds P6-T2 fails pre-registered gates G3 and G6 (N→V +0.0068 > +0.005) | | |

## 11. Files

`phase6_1/reports/`:
- `PHASE6_1_PATIENT_BOOTSTRAP.csv`, `PHASE6_1_BOOTSTRAP_QUANTILES.csv`, `PHASE6_1_SEED_COMPARISON.csv`,
  `PHASE6_1_LEADERBOARD.csv` (+ `_APPENDIX.csv`).
- `PHASE6_1_GATE_RECOMPUTATION.csv`, `PHASE6_1_ABSOLUTE_CONTEXT.csv`, `PHASE6_1_PATIENT_RESULTS.csv`/`.md`.
- `PHASE6_1_CLAIM_CHECK.csv`, `PHASE6_1_HEADLINE_NUMBERS.csv`, `PHASE6_1_MULTIPLE_COMPARISONS.md`,
  `PHASE6_1_GATE_AUDIT.md`, `PHASE6_REVISED_RESEARCH_REPORT.md`.

`phase6_1/data/`: `audit_results.json`, `bootstrap_replicates.npz`, `bootstrap_patient_multiplicities.npy`,
`tables.md`.

Commands are in the reproducibility appendix of the revised report.
