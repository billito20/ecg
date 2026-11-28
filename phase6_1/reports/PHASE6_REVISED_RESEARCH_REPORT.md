# Phase 6 research report (revised in Phase 6.1) — template integrity and minority-class learning

This revision replaces the presentation of `phase6/reports/PHASE6_RESEARCH_REPORT.md`; that file is preserved
unchanged. Every number here was recomputed from the saved out-of-fold predictions by `scripts/phase6_1_audit.py`.
Each figure names its seed group and reference.

## 1. Executive summary

- **What was tested.**
  - Five pre-registered ways of keeping abnormal beats out of the patient's running template, plus two F-class
    interventions and one post-hoc combination.
  - All were measured on MIT-BIH development patients (22 patients, 5 patient-grouped folds) against E602 (P6-R0).
  - Quarantine admission (P6-T2) was selected.
- **Primary result** (fresh confirmation seeds 3/4/5, vs E602 on matching seeds):
  - Supported macro F1 **0.4899 vs 0.4851, Δ +0.0048**.
  - Paired patient-cluster bootstrap 95 % interval **[−0.0100, +0.0209]**; exact patient-level permutation
    **p = 0.54**.
  - P6-T2 fails pre-registered gates G3 (gain below +0.010) and G6 (N→V +0.0068 > +0.005) on these seeds.
- **Main engineering benefit.** Ventricular contamination of the template fell from 0.393 % to 0.138 % of admitted
  beats (−65 % relative). Record 208: 62 → 0 V beats admitted.
- **Main performance cost.**
  - Valid-template coverage fell 92.3 % → 87.6 % (−4.6 pp), and beats inside invalid-template stretches rose 63 %.
  - On those beats the model calls 31 % of normal beats V, so false V alarms rise (N→V 0.0370 → 0.0438).
- **What cannot be claimed.**
  - An overall performance improvement: the interval includes zero.
  - Anything about F-class performance.
  - External generalisation: INCART was consumed in Phase 5, so no untouched external data exist.
  - Anything clinical.

## 2. Research question and pre-registration

- **Questions:**
  1. Can template admission be made robust to the contamination mechanism found in Phase 5 (non-premature,
     template-like V beats entering the template)?
  2. Does a cleaner template improve S/V classification without harming either class?
  3. Is the F class learnable from the development data?
- **Pre-registration** (`phase6/PREREGISTRATION.md`, written before any result) fixed:
  - the five template methods and their parameters;
  - the contamination criterion: V share −50 % overall and in 208, with coverage loss ≤ 10 pp;
  - the F-learnability criterion;
  - the promotion gates G1–G9 (definitions in `PHASE6_1_GATE_AUDIT.md`);
  - seeds 42/1/2 for every experiment, plus 3/4/5 for selection candidates.
- **Not pre-registered:**
  - a statistical test or estimand;
  - how the fresh seeds enter the decision;
  - how to choose between several promotable candidates;
  - the post-hoc combination P6-C1.

## 3. Experimental design

- **Data.**
  - 53,111 beats from 22 development patients, with the same beats, labels, order and 5 patient-grouped folds as
    Phases 1–5.
  - Inputs are fully causal: causal filter, no next-beat information, template built only from earlier beats.
  - Expert beat positions. The MIT-BIH test set and INCART were never read.
- **Model.** E602 architecture: compact 1-D CNN on the beat-minus-template waveform plus causal RR and template
  comparison features; 48,085 parameters; 12 epochs; GPU.
- **Reference.** P6-R0 = E602 re-run, bit-identical to Phase 4 (seeds 42/1/2; P6-R0R = seeds 3/4/5).
- **Evaluation.**
  - Pooled out-of-fold supported macro F1 over N, S, V, F (each class ≥ 50 beats; Q has 8). Each seed gives one
    value; groups report the mean ± SD.
  - Macro F1 over N, S, V is reported alongside, because F1 for F is about 0.03 for every model.
  - Paired comparisons use matching seeds, folds and patients.
- **Seed groups:** selection 42/1/2 (model choice); **confirmation 3/4/5 (headline)**; pooled six seeds (exploratory).
- **Uncertainty.**
  - Paired patient-cluster bootstrap (patient = resampling unit, 20,000 replicates, seed 20261118).
  - Exact paired patient-level permutation test (2²² within-patient swaps).
- **Integrity.**
  - 8 causality tests pass.
  - The saved metrics and gate files reproduce exactly from the out-of-fold predictions.
  - The final models reload with identical predictions.

## 4. Primary confirmation-seed results (seeds 3/4/5)

| Metric | E602 (P6-R0R) | P6-T2 (P6-T2R) | Δ | Patient-bootstrap 95 % CI |
|---|---:|---:|---:|---:|
| **Supported macro F1 (N, S, V, F)** | 0.4851 ± 0.0061 | 0.4899 ± 0.0075 | **+0.0048** | **[−0.0100, +0.0209]** |
| Macro F1 over N, S, V | 0.6333 | 0.6406 | +0.0073 | [−0.0114, +0.0256] |
| S recall | 0.511 | 0.528 | +0.017 | [−0.027, +0.037] |
| V recall | 0.804 | 0.852 | +0.048 | [−0.007, +0.111] |
| N→S rate | 0.0329 | 0.0318 | −0.0012 | [−0.0065, +0.0029] |
| N→V rate | 0.0370 | 0.0438 | +0.0068 | [−0.0023, +0.0191] |
| S precision / V precision | 0.200 / 0.567 | 0.218 / 0.551 | | |

- **Per seed:** Δ = −0.0003, +0.0030, +0.0117. P6-T2 is not worse on 2 of 3 seeds.
- **Fold-mean Δ (the G3 statistic):** +0.0076, better in 4/5 folds.
- **Gates on these seeds:**
  - G3 ✗ (+0.0076 < +0.010);
  - G4 ✓ (2/3);
  - G5 ✓;
  - **G6 ✗** (V recall +0.048 passes, but N→V +0.0068 > +0.005);
  - G7 ✓;
  - G8 ✓ (largest patient loss: 207 S −0.06).

## 5. Patient-level uncertainty

| Seed group | Δ supported macro F1 | Percentile 95 % | BCa 95 % | Jackknife-t 95 % | Exact permutation p |
|---|---:|---:|---:|---:|---:|
| **Confirmation 3/4/5 (primary)** | +0.0048 | [−0.0100, +0.0209] | [−0.0106, +0.0201] | [−0.0143, +0.0239] | 0.542 |
| Selection 42/1/2 | +0.0174 | [−0.0011, +0.0370] | [+0.0000, +0.0389] | [−0.0074, +0.0422] | 0.155 |
| All six (exploratory) | +0.0111 | [−0.0052, +0.0284] | [−0.0050, +0.0287] | [−0.0105, +0.0328] | 0.254 |

- **Validity.** All 20,000 replicates were valid: no resample lacked N, S, V or F. Re-determining the supported
  classes in each resample (F supported in 77 % of them) gives the same conclusions.
- **Primary conclusion.** The primary interval is compatible with a small loss, no change or a small gain. **No
  statistical significance is claimed for any analysis.**
- **Reliability caveat.** With 22 heterogeneous clusters (208 holds 90 % of F; 209 and 201/202 hold 57 % of S),
  percentile intervals probably under-cover. The wider jackknife-t interval and the permutation p-values should be
  read alongside them.
- **What the interval describes.** Variability from sampling patients like these 22 MIT-BIH development patients,
  with training-fold composition, seeds and expert beat positions held fixed.
- **What it cannot establish.** Performance on other databases, leads or devices; freedom from selection bias (the
  same patients selected P6-T2); clinical value.
- Full details: `PHASE6_1_EVIDENCE_AUDIT.md` §6, `PHASE6_1_PATIENT_BOOTSTRAP.csv`,
  `figures/PHASE6_1_bootstrap_T2_vs_R0.png`.

## 6. Secondary results: selection seeds and the six-seed pool

| Experiment | Change vs E602 | Seed group | Supported macro F1 | S recall | V recall | Paired Δ: pooled / fold-mean (folds) | Patient-bootstrap 95 % CI; exact p | Decision |
|---|---|---|---:|---:|---:|---:|---:|---|
| P6-R0 | reference | selection | 0.4785 ± 0.010 | 0.545 | 0.825 | — | — | reference |
| P6-T1 | strict admission | selection | 0.4784 ± 0.005 | 0.553 | 0.843 | −0.0001 / −0.0031 (2/5) | [−0.0188, +0.0200]; p = 0.994 | rejected: G3, G6 (N→V) |
| P6-T2 | quarantine | selection | 0.4959 ± 0.003 | 0.564 | 0.874 | +0.0174 / +0.0204 (5/5) | [−0.0011, +0.0370]; p = 0.155 | selected (all gates) |
| P6-T3 | multiple clusters | selection | 0.4919 ± 0.008 | 0.635 | 0.804 | +0.0134 / +0.0073 (3/5) | [−0.0168, +0.0410]; p = 0.383 | rejected: G3, G6 (V recall) |
| P6-T4 | drift rollback | — | — | — | — | — | — | null: never triggered; not trained |
| P6-T5 | confidence weighting | selection | 0.4901 ± 0.013 | 0.546 | 0.822 | +0.0116 / +0.0077 (3/5) | [−0.0067, +0.0291]; p = 0.355 | rejected: G3 |
| P6-M1 | absolute QRS summary | selection | 0.4915 ± 0.006 | 0.526 | 0.865 | +0.0131 / +0.0085 (4/5) | [−0.0286, +0.0455]; p = 0.538 | rejected: G3, G5, G8 (207 S) |
| P6-F1 | F weight cap 50 %/patient | selection | 0.4928 ± 0.016 | 0.565 | 0.824 | +0.0143 / +0.0117 (5/5) | [+0.0001, +0.0308]; p = 0.074 | passed all gates; not selected; no fresh seeds |
| P6-C1 | quarantine + F cap | selection | 0.4908 ± 0.002 | 0.584 | 0.856 | +0.0123 / +0.0117 (4/5) | [−0.0083, +0.0350]; p = 0.328 | rejected vs P6-T2: G3, G4, G6 |
| P6-R0R | reference | **confirmation** | 0.4851 ± 0.006 | 0.511 | 0.804 | — | — | reference |
| P6-T2R | quarantine | **confirmation** | 0.4899 ± 0.008 | 0.528 | 0.852 | +0.0048 / +0.0076 (4/5) | [−0.0100, +0.0209]; p = 0.542 | fails G3, G6 |
| P6-C1R | quarantine + F cap | **confirmation** | 0.4942 ± 0.009 | 0.541 | 0.825 | +0.0091 / +0.0092 (2/5) | [−0.0125, +0.0329]; p = 0.485 | fails G3, G6 |
| P6-T2+T2R | quarantine | pooled (exploratory) | 0.4929 ± 0.006 | 0.546 | 0.863 | +0.0111 / +0.0140 (4/5) | [−0.0052, +0.0284]; p = 0.254 | gates pass only when pooled (rule chosen post hoc) |

N→S, N→V, N→F, F precision and per-class F1 for every row: appendix A.

- **Why the selection-seed gain was larger.** The selection seeds gave +0.0174; the confirmation seeds +0.0048.
  - The reference ran 0.0066 lower on the selection seeds, and P6-T2 ran 0.0060 higher.
  - Seed noise alone (per-seed Δ SD 0.0098) makes such a difference unremarkable.
  - P6-T2 was the best of 7 candidates on those seeds, so a winner's-curse inflation of roughly +0.008 is expected.
  - After Holm correction across the 8 selection-seed comparisons, no comparison is close to significance (P6-T2:
    p = 0.93).
  - See `PHASE6_1_MULTIPLE_COMPARISONS.md`.

## 7. Absolute performance against earlier phases

All rows use the same 22 patients, 53,111 beats and 5 patient-grouped folds, out of fold. Intervals are
patient-bootstrap 95 % intervals of the level.

| Model | Inputs | Seeds | Supported macro F1 | 95 % CI | S recall | V recall | N→S / N→V |
|---|---|---|---:|---:|---:|---:|---:|
| Phase 2 logistic regression | non-causal | — | 0.409 | [0.318, 0.509] | 0.530 | 0.798 | 0.077 / 0.095 |
| Phase 2 RR-only logistic regression | non-causal (uses the next beat) | — | 0.419 | [0.359, 0.480] | 0.259 | 0.600 | 0.028 / 0.021 |
| Phase 2 RR-only CNN/MLP | non-causal (uses the next beat) | 42 | 0.429 | [0.373, 0.506] | 0.246 | 0.650 | 0.019 / 0.024 |
| Phase 3 causal CNN (R-C0) | causal; no template | 42/1/2 | 0.382 ± 0.013 | [0.297, 0.479] | 0.421 | 0.874 | 0.071 / 0.124 |
| Phase 3 causal combined CNN (R-C1) | causal; template v1 | 42/1/2 | 0.429 ± 0.005 | [0.351, 0.517] | 0.360 | 0.900 | 0.067 / 0.068 |
| Phase 4 E602 = P6-R0 | causal; template v2 | 42/1/2 | 0.478 ± 0.010 | [0.412, 0.547] | 0.545 | 0.825 | 0.046 / 0.037 |
| Phase 4 E602R = P6-R0R | causal; template v2 | 3/4/5 | 0.485 ± 0.006 | [0.415, 0.551] | 0.511 | 0.804 | 0.033 / 0.037 |
| Phase 6 P6-T2 | causal; quarantine | 42/1/2 | 0.496 ± 0.003 | [0.423, 0.567] | 0.564 | 0.874 | 0.040 / 0.038 |
| Phase 6 P6-T2R | causal; quarantine | 3/4/5 | 0.490 ± 0.008 | [0.417, 0.559] | 0.528 | 0.852 | 0.032 / 0.044 |
| Causal RR-only baseline | — | — | **missing** | — | — | — | — |

- **Large but uncertain gains over the causal baselines.** Patient-relative causal models (E602, P6-T2) are about
  0.05–0.11 above the Phase-3 causal models. The level intervals are wide (±0.07) because performance varies strongly
  by patient.
- **RR alone does surprisingly well.** A non-causal RR-only model already reaches 0.42–0.43, but with low S and V
  recall.
- **A causal RR-only baseline does not exist.** It was not trained in Phase 6.1 (no authorisation) and is
  recommended as the next controlled baseline: it shows how much the waveform adds.
- **Not comparable.** The frozen Phase-1 MIT-BIH test result (21 different patients, non-causal model, evaluated
  once) is a different evaluation and is not compared with these development numbers.

## 8. Template integrity findings and trade-offs

Denominator: beats admitted into the template, out of all 53,157 annotated beats of the 23 development records.
Labels are used only after the fact.

| Quantity | v2 (E602) | Quarantine (P6-T2) | Change |
|---|---:|---:|---:|
| V share of admitted beats | 0.393 % (145 beats) | 0.138 % (48) | −0.255 pp; **−65 % relative** |
| Abnormal share of admitted beats | 0.837 % | 0.553 % | −34 % relative |
| S share of admitted beats | 0.398 % | 0.386 % | −3 % (unchanged) |
| Valid-template coverage | 92.26 % | 87.65 % | **−4.6 pp** |
| Beats inside invalid stretches | 3,744 | 6,103 | **+63 %** |
| Invalid-stretch length: median / mean / 90th percentile | 25.5 / 52 / 129 beats | 26 / 72 / 184 beats | longer tail |
| Phase-6 "median recovery" (median of per-record medians; records without stretches = 0) | 4 beats | 8.5 beats | misleading; superseded by the row above |

- **The pre-registered contamination criterion is met**: V −65 % overall and −100 % in 208, at −4.6 pp coverage.
- **Contamination is not eliminated.** Record 207 (bundle-branch rhythm) still admits 44 V beats (48 under v2).
- **The cost is concentrated** in records where quarantine rarely completes:
  - 203 coverage 66.5 % → 29.6 %;
  - 208 71.1 % → 50.5 %;
  - 119 98.2 % → 89.6 %.
- **Why the cost matters.** When the template is invalid, the model calls 31 % of normal beats V (1.7 % when valid).
  Lower coverage therefore becomes false V alarms; in 203, N→V rose 0.20 → 0.30.
- **Other methods:**
  - strict admission: V −11 %, criterion not met;
  - multiple clusters: V −97 % but S contamination +60 % and coverage −8.9 pp;
  - rollback: never triggered;
  - confidence weighting: template unchanged.

## 9. F-class data limitations

**F-class performance is not demonstrable from the available development data because the training examples are
overwhelmingly concentrated in one patient.**

- **The concentration.** 372 of 415 F beats (90 %) belong to patient 208; the other 43 are spread over 9 patients
  (at most 14 each).
- **The fold structure.** In four folds, 90–93 % of the training F beats come from 208. When 208 is held out, the
  model trains on 39 F beats from 8 patients and must find 376.
- **The pre-registered criterion fails for every model.** The criterion was held-out 208 recall ≥ 0.30, other
  patients ≥ 0.30, and precision ≥ 0.20.
  - A dedicated F-vs-rest classifier reached 0.32 on 208 but 0.07 on the others, at precision 0.16.
- **What the confound means.** What separates F within 208 is 208's own mix of its V and N morphology. These data
  cannot show whether fusion beats are classifiable in general; they do **not** show that F is impossible.
- **What is needed.** F beats from many independent patients (a planning target of ≥ 10 patients with ≥ 20 F beats
  each), from databases whose provenance, licence, lead and sampling rate are checked first. One dataset must be
  reserved, before it is opened, as an untouched external test.

## 10. Failure analysis

**Patients driving the comparison** (confirmation seeds; full table in `PHASE6_1_PATIENT_RESULTS.md`).
- **Gains:**
  - 208: V contamination removed; V recall 0.93 → 0.99; false V 0.139 → 0.089;
  - 215: V recall 0.32 → 0.81;
  - 106: V 0.65 → 0.75;
  - 209: S 0.41 → 0.45.
- **Losses:**
  - 203: N→V 0.20 → 0.30 (coverage collapse);
  - 223: V 0.70 → 0.64;
  - 119: N→V 0.005 → 0.018;
  - 201/202: more false V and S.
- The same patients drive the result on both seed groups.

**Weaknesses unchanged by any Phase-6 method:**
- 207 V recall ≈ 0.1 (bundle-branch block and idioventricular rhythm);
- 201/202 S recall ≈ 0.3 (AF/flutter, aberrant S);
- 209 S ≈ 0.45 (S beats deep in SVTA runs: the RR baseline adapts to the run; analysed in Phase 7);
- 124 S ≈ 0.06 (junctional S in a nodal rhythm);
- 230 N→V ≈ 0.27 (pre-excitation);
- F and Q.

**Rejected methods and why:**
- **Strict admission** (G3; G6 through N→V +0.0092): it rejected normal beats too, so the template was invalid more
  often and false V rose.
- **Multiple clusters** (G3; V recall −0.020): the "narrowest" cluster was sometimes S or noise.
- **Confidence weighting** (G3): almost no change.
- **Absolute QRS summary** (G3, G5, G8): it re-introduced the absolute-width failure for 207's S beats (0.47 → 0.01).
- **The quarantine + F-cap combination** (worse than quarantine on 0/5 folds).

**Template dependence.**
- With the template removed, every patient-relative model collapses (supported macro F1 0.26).
- There is no safe fallback in Phase 6. Phase 7 tests one.

## 11. Limitations

- **Development evidence only.** 22 patients from one database of 1975–79 Holter recordings (MLII), re-used for
  model selection across Phases 2–6. INCART was consumed in Phase 5. No untouched external data exist.
- **Selection effects.** 8 comparisons on the selection seeds, with forking paths (selection between two promotable
  candidates, a post-hoc combination, post-hoc pooling). Fresh seeds re-use the same patients.
- **Statistics.** No pre-specified test; only 22 patient clusters (intervals probably too narrow); the headline
  metric includes an essentially unlearnable class (F), whose noise can move the four-class score.
- **Inputs.** Expert beat positions (no detector); one lead (MLII); 360 Hz; uncalibrated scores.
- **Classes.** F and Q unsupported.
- **Not a medical device;** no clinical claim.

## 12. Final recommendation

**C — No demonstrated performance improvement; the template-contamination reduction is the supported engineering
result.**

- On the pre-specified headline evidence (confirmation seeds), P6-T2's gain over E602 is +0.0048, with a
  patient-level 95 % interval of [−0.0100, +0.0209] and permutation p = 0.54. It fails gates G3 and G6.
- The larger selection-seed and six-seed gains are consistent with seed noise, selection of the best of 7 candidates,
  and a reference that happened to run low.
- What is demonstrated is deterministic: 65 % less ventricular contamination of the template, at the cost of 4.6 pp
  coverage and longer invalid stretches.
- P6-T2 may stay the working reference because it is no worse and its template is cleaner. Its claimed performance
  gain is withdrawn.
- **Next confirmatory step:** one pre-registered comparison on patients that played no part in selection.

## 13. Reproducibility appendix

```powershell
# Phase 6 runs (original; unchanged)
.\.venv-ml\Scripts\python.exe scripts\phase6.py build P6-T2
.\.venv-gpu\Scripts\python.exe scripts\phase6.py run P6-T2 --seed 42            # 1 and 2 likewise; P6-T2R: 3/4/5
.\.venv-ml\Scripts\python.exe scripts\phase6.py aggregate P6-T2
.\.venv-ml\Scripts\python.exe scripts\phase6_compare.py P6-T2
.\.venv-ml\Scripts\python.exe scripts\phase6_template_audit.py; .\.venv-ml\Scripts\python.exe scripts\phase6_f_analysis.py
# Phase 6.1 audit (read-only)
.\.venv-ml\Scripts\python.exe scripts\phase6_1_protect.py snapshot             # before; 'verify' afterwards
.\.venv-ml\Scripts\python.exe scripts\phase6_1_audit.py                         # ~8 min (exact permutation tests)
.\.venv-ml\Scripts\python.exe scripts\phase6_1_claims.py
.\.venv-ml\Scripts\python.exe scripts\phase6_1_tables.py
.\.venv-ml\Scripts\python.exe -m pytest tests\test_phase6_1.py tests\test_phase6.py -q
```

- **Phase 6 artefacts:**
  - configs `phase6/configs/`;
  - runs `phase6/runs/<ID>/` (out-of-fold predictions `oof_s<seed>.npz`, `metrics_s<seed>.json`, per-fold
    checkpoints, gate files);
  - data caches `phase6/data/<id>/`;
  - final models `phase6/final/P6-T2/`;
  - logs `phase6/logs/`.
- **Phase 6.1 outputs:** `phase6_1/reports/`, `phase6_1/data/`, `phase6_1/protection/`.

### Appendix A — false alarms, precision and per-class F1 (seed means)

| Experiment | Seed group | N→S | N→V | N→F | F precision | S precision | V precision | N F1 | S F1 | V F1 | F F1 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| P6-R0 | selection | 0.0456 | 0.0367 | 0.0216 | 0.019 | 0.177 | 0.575 | 0.941 | 0.267 | 0.677 | 0.029 |
| P6-T1 | selection | 0.0407 | 0.0459 | 0.0273 | 0.020 | 0.197 | 0.537 | 0.935 | 0.291 | 0.656 | 0.032 |
| P6-T2 | selection | 0.0396 | 0.0381 | 0.0258 | 0.025 | 0.205 | 0.587 | 0.942 | 0.301 | 0.702 | 0.039 |
| P6-T3 | selection | 0.0405 | 0.0338 | 0.0181 | 0.018 | 0.208 | 0.590 | 0.948 | 0.313 | 0.681 | 0.026 |
| P6-T5 | selection | 0.0438 | 0.0350 | 0.0201 | 0.039 | 0.185 | 0.585 | 0.944 | 0.275 | 0.684 | 0.058 |
| P6-M1 | selection | 0.0436 | 0.0410 | 0.0173 | 0.042 | 0.187 | 0.573 | 0.942 | 0.276 | 0.689 | 0.061 |
| P6-F1 | selection | 0.0412 | 0.0336 | 0.0215 | 0.032 | 0.195 | 0.593 | 0.946 | 0.289 | 0.689 | 0.047 |
| P6-C1 | selection | 0.0432 | 0.0393 | 0.0277 | 0.025 | 0.199 | 0.576 | 0.938 | 0.297 | 0.689 | 0.040 |
| P6-R0R | confirmation | 0.0329 | 0.0370 | 0.0222 | 0.027 | 0.200 | 0.567 | 0.947 | 0.288 | 0.665 | 0.040 |
| P6-T2R | confirmation | 0.0318 | 0.0438 | 0.0193 | 0.026 | 0.218 | 0.551 | 0.945 | 0.308 | 0.669 | 0.038 |
| P6-C1R | confirmation | 0.0314 | 0.0444 | 0.0207 | 0.039 | 0.224 | 0.545 | 0.945 | 0.317 | 0.656 | 0.059 |
| P6-R0+R0R | pooled | 0.0392 | 0.0368 | 0.0219 | 0.023 | 0.189 | 0.571 | 0.944 | 0.277 | 0.671 | 0.035 |
| P6-T2+T2R | pooled | 0.0357 | 0.0409 | 0.0226 | 0.026 | 0.211 | 0.569 | 0.943 | 0.304 | 0.685 | 0.038 |
| P6-C1+C1R | pooled | 0.0373 | 0.0419 | 0.0242 | 0.032 | 0.212 | 0.560 | 0.942 | 0.307 | 0.672 | 0.049 |

Model size and speed are nearly identical across the CNN variants: 48,085 parameters (48,149 for T5, 48,725 for M1),
training 35–42 s per fold on the GPU, inference 0.08–0.14 ms per beat (desktop CPU, batched).
