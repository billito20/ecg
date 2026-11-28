# Phase 6.1 — Multiple comparisons and selection effects

**Conclusion:** the Phase-6 performance evidence for P6-T2 is **hypothesis-generating, not confirmatory**. No
comparison survives a multiplicity correction, the fresh-seed confirmation re-used the selecting patients, and no
external confirmation is possible yet.

## 1. What was investigated

| ID | Change vs E602 | Pre-registered? | Trained seeds | Role |
|---|---|---|---|---|
| P6-R0 / P6-R0R | none (E602 reproduction) | yes (reference) | 42/1/2 and 3/4/5 | reference |
| P6-T1 | strict admission (method B) | yes | 42/1/2 | candidate |
| P6-T2 | quarantine (method C) | yes | 42/1/2 | candidate → selected |
| P6-T3 | multiple clusters (method D) | yes | 42/1/2 | candidate |
| P6-T4 | drift rollback (method F) | yes | — (never triggered; not trained) | null |
| P6-T5 | confidence weighting (method E) | yes | 42/1/2 | candidate |
| P6-M1 | absolute QRS summary (F investigation) | yes | 42/1/2 | candidate |
| P6-F1 | patient-capped F weighting (F investigation) | yes | 42/1/2 | candidate (passed every gate) |
| P6-C1 | quarantine + F-cap | **no** (post-hoc cycle-2 combination) | 42/1/2 | candidate |
| P6-T2R, P6-C1R | fresh-seed repeats | requirement yes; decision rule **not specified** | 3/4/5 | confirmation |

- **Comparisons on the selection seeds:** 8 (7 candidates vs P6-R0, plus C1 vs T2), each judged on 6 gates and
  reported with many secondary metrics.
- **Before Phase 6.** The reference E602 was itself chosen from about **25 Phase-4 experiments** on the same 22
  patients. P6-R0 is already a "winner".

## 2. How P6-T2 was selected

1. **Gates on the selection seeds.** Each candidate was compared with P6-R0 on seeds 42/1/2 using G3–G8. Two
   candidates passed every gate: P6-T2 (+0.0204, 5/5 folds) and P6-F1 (+0.0117, 5/5).
   - **No pre-registered rule said how to choose between two promotable candidates.** P6-T2 had the larger gain.
2. **A post-hoc combination.** C1 (T2 + F-cap) was built and rejected against P6-T2.
3. **Fresh seeds.** Seeds 3/4/5 were run for P6-T2, P6-C1 and the reference, but **not for P6-F1**, although F1 had
   passed every gate.
4. **Six-seed pooling.**
   - On the fresh seeds alone, P6-T2 failed G3 and G6.
   - Phase 6 then applied the gates to the six-seed pool, where they pass. That rule was chosen after the fresh-seed
     results were known.

**Selection problems:**
- **Winner's curse.** P6-T2 was the best of 7 on the selection seeds. The fresh-seed gain was +0.0048, about a
  quarter of the selection-seed +0.0174.
- **Forking paths.** The selection rule, the combination step and the pooling rule were all decided after seeing
  results.
- **Shared reference noise.** The three reference runs on the selection seeds were low (0.4785 vs 0.4851 on the fresh
  seeds), so 6 of 7 candidates appeared better than P6-R0.
- **Same patients throughout.** Every step used the same 22 patients. Fresh seeds remove training-seed noise only, not
  the patient sampling that selection exploited.

## 3. Multiplicity-aware re-analysis (post hoc)

**Tests.** Exact paired patient-level permutation tests (2²² within-patient swaps; supported macro F1 over N, S, V,
F; two-sided) for the selection-seed family:

| Comparison | Pooled Δ | Raw p | Holm-adjusted | Benjamini–Hochberg |
|---|---:|---:|---:|---:|
| T2 vs R0 | +0.0174 | 0.155 | 0.929 | 0.413 |
| T1 vs R0 | −0.0001 | 0.994 | 1.000 | 0.994 |
| T3 vs R0 | +0.0134 | 0.383 | 1.000 | 0.510 |
| T5 vs R0 | +0.0116 | 0.355 | 1.000 | 0.510 |
| M1 vs R0 | +0.0131 | 0.538 | 1.000 | 0.615 |
| F1 vs R0 | +0.0143 | 0.074 | 0.591 | 0.413 |
| C1 vs R0 | +0.0123 | 0.328 | 1.000 | 0.510 |
| C1 vs T2 | −0.0052 | 0.132 | 0.922 | 0.413 |

**Results.**
- **No comparison is significant even before correction.** The smallest raw p is P6-F1's (0.074), not P6-T2's.
- After correcting for 8 comparisons, nothing comes near any conventional threshold.
- The patient-bootstrap 95 % intervals (in `PHASE6_1_LEADERBOARD.csv`) include zero for every candidate except P6-F1,
  whose lower bound is +0.0001. A Bonferroni-adjusted (simultaneous) interval would be wider still.

**What the correction does not do.**
- A correction applied after the experiments **does not turn exploratory selection into confirmation**. It only shows
  that, even judged generously, the selection-seed results are compatible with chance.
- The correct sequence is: select on one set of evidence, then confirm on evidence that played no part in the
  selection.

## 4. Four kinds of evidence, kept apart

| Layer | What Phase 6 had | Status |
|---|---|---|
| **Pre-registered hypothesis testing** | Pre-registered methods, thresholds and gates; **no** pre-specified statistical test, estimand or significance level; no rule for fresh seeds or ties | gates are decision rules, not tests |
| **Exploratory model selection** | 8 comparisons on seeds 42/1/2 and the same 22 patients; P6-T2 chosen as best | exploratory; subject to winner's curse |
| **Fresh-seed confirmation** | Seeds 3/4/5 on the **same patients**: Δ +0.0048 [−0.0100, +0.0209], p = 0.54; gates G3 and G6 fail | robustness to training randomness only; **does not confirm** an improvement |
| **External confirmation** | none possible: INCART was consumed in Phase 5 and the MIT-BIH test set is frozen | future; requires an untouched dataset and a pre-registered single comparison |

## 5. What would make the next result confirmatory

1. **Pre-register before results:** one primary comparison, one estimand (e.g. pooled supported macro F1 *and* N/S/V
   macro F1, both reported), the decision rule for the confirmation seeds, and the uncertainty method (the patient
   bootstrap here).
2. **Keep fresh seeds as a separate gate.** Never pool them with the selection seeds after the fact. (Adopted in
   `phase7/PREREGISTRATION.md`.)
3. **Confirm on new patients.** For example: data from a new, untouched database, decided *before* it is opened; or
   data recorded with the target device (ESP32 + AD8232) under a written protocol, with independent beat labels.
