# Phase 6 — Template integrity report

MIT-BIH development patients only (22 patients, 53,111 beats, 5 patient-grouped folds). INCART was not read. The
Phase-5 patient-19 finding (59 % V among admitted template beats) is used only as the reported summary. The mechanism
is studied on development patients. Labels are used **only after the fact**, to audit which beats entered the
template. Source: `template_integrity.json`, produced by `scripts/phase6_template_audit.py`.

## 1. Why V beats enter the template (template v2, development data)
- 145 V beats were admitted into v2 templates, all in four records: 208 (62), 207 (48), 223 (24) and 106 (11).
- Compared with admitted normal beats, they look like this:

| | Admitted N (36,585) | **Admitted V (145)** | Rejected V (3,662) |
|---|---:|---:|---:|
| Pre-RR / slow baseline (median) | 1.00 | **0.94** | 0.74 |
| Previous RR / baseline | 1.00 | 1.00 | 1.03 |
| Correlation with the current template | 0.994 | **0.994** | 0.49 |
| QRS width (median, ms) | 33 | **78** | 69 |

- **Mechanism.** The v2 gate tests *timing* (current and previous interval near the slow baseline) and *similarity to
  the current template*. Two things defeat it:
  - V beats that are not premature (late-coupled, or in rhythms where the slow baseline already contains ectopic
    intervals) pass the timing gate;
  - once a few such beats are in, the template drifts toward them and further V beats pass the similarity gate
    (correlation 0.994).
- **What the gate never checks:** whether the admitted morphology is plausible as a *conducted* beat. Admitted V
  beats are 2.4× wider than admitted N beats. This matches the Phase-5 description of patient 19 (frequent, regularly
  timed V).

## 2. Methods compared (data level; one change each vs v2; parameters fixed in PREREGISTRATION.md)
| Method | Admitted | Abnormal % | **V %** | S % | F % | Valid coverage | Never valid | First valid beat (median) | Invalid stretches | Recovery median / max (beats) | 208: V (abnormal %) | 207 V | 223 V |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---:|---:|
| A v2 (E602) | 36,900 | 0.84 | 0.39 | 0.40 | 0.05 | 92.3 % | 0 | 10 | 72 | 4 / 349 | 62 (15.1) | 48 | 24 |
| B strict admission | 32,582 | 0.73 | 0.35 | 0.36 | 0.02 | 86.8 % | 0 | 10 | 145 | 22 / 349 | 47 (20.7) | 40 | 17 |
| **C quarantine** | 34,720 | **0.55** | **0.14** | 0.39 | 0.03 | 87.6 % | 0 | 11 | 86 | 8.5 / 471 | **0 (0.0)** | 44 | **4** |
| D multiple clusters | 26,079 | 0.67 | **0.01** | **0.64** | 0.03 | 83.3 % | 0 | 10 | 132 | 16.5 / 1,051 | 2 (1.8) | 0 | 1 |
| E confidence weighting | template = v2 | 0.84 | 0.39 | 0.40 | 0.05 | 92.3 % | 0 | 10 | 72 | 4 / 349 | 62 (15.1) | 48 | 24 |
| F drift rollback | identical to v2 | 0.84 | 0.39 | 0.40 | 0.05 | 92.3 % | 0 | 10 | 72 | 4 / 349 | 62 (15.1) | 48 | 24 |

**Mechanism counters**
- B: 4,257 strict rejections, 98 resets.
- C: 2,331 quarantine rejections, 48 resets.
- D: 1,430 clusters created.
- F: **0 drift events.** The template never drifts from its anchor by more than the fixed threshold (correlation < 0.85),
  because contamination happens gradually. The rollback mechanism therefore never acted, and its inputs are
  bit-identical to v2. It was not trained (the result would equal the reference). This is a null result for the
  pre-registered thresholds, not evidence that rollback cannot work.

## 3. Verdict against the pre-registered criterion
The criterion: V share −50 % overall AND in record 208, with valid coverage reduced by ≤ 10 percentage points.

| Method | V share change | Record 208 V change | Coverage change | Criterion |
|---|---:|---:|---:|---|
| B strict | −10 % | −24 % | −5.5 pp | **not met.** Its share of abnormal beats in 208 *rose* (15 % → 21 %) because it rejects more normal beats too |
| **C quarantine** | **−64 %** | **−100 %** | −4.7 pp | **met** |
| D multi-cluster | −97 % | −97 % | −9.0 pp | **met.** But S contamination rises +60 % (narrow S beats join the "narrowest" cluster) and recovery is much slower (max 1,051 beats) |
| F rollback | 0 | 0 | 0 | not met (never triggered) |

**Template contamination has been meaningfully reduced** by quarantine and by multiple clusters.
- **Quarantine:** a candidate is admitted only after the next beat shows no compensatory pause and a similar shape.
  It removes almost all ventricular contamination, including all of record 208's, with the smallest coverage cost.
- **What remains:** record 207 (bundle-branch rhythm) still admits 44 V beats under quarantine. Its V beats are not
  followed by a pause and resemble the wide normal beats.
- **The cost:** slower recovery after the template becomes invalid (median 8.5 beats instead of 4).

## 4. Effect on classification (CNN, E602 architecture; 5 folds × 3 seeds; full numbers in the research report)
| Method | Supported macro F1 | S recall | **V recall** | N→V | Paired Δ vs E602 (folds) | Phase-6 gates |
|---|---:|---:|---:|---:|---|---|
| A v2 = E602 (P6-R0) | 0.479 ± 0.010 | 0.545 | 0.825 | 0.037 | — | reference |
| B strict (P6-T1) | 0.478 ± 0.005 | 0.553 | 0.843 | 0.046 | −0.003 (2/5) | fails G3 and the V gate (N→V +0.009) |
| **C quarantine (P6-T2)** | **0.496 ± 0.003** | 0.564 | **0.874** | 0.038 | **+0.020 (5/5)** | **all pass** |
| D multi-cluster (P6-T3) | 0.492 ± 0.008 | **0.635** | 0.804 | 0.034 | +0.007 (3/5) | fails G3 and the V gate; S-recovery |
| E confidence (P6-T5) | 0.490 ± 0.013 | 0.546 | 0.822 | 0.035 | +0.008 (3/5) | fails G3 |
Six seeds (42, 1, 2, 3, 4, 5), quarantine vs E602:
- **Macro F1:** 0.493 ± 0.006 vs 0.482 ± 0.008; paired +0.014 (4/5 folds); 5 of 6 seeds not worse.
- **V recall:** 0.863 vs 0.814. **S recall:** 0.546 vs 0.528.
- **False alarms:** N→V +0.004 (within the gate).
- **Per patient:** no patient loses > 0.15.
- **Fresh seeds alone (3–5):** the gain is smaller (+0.008) and N→V rises by +0.007, so the improvement is modest.

## 5. Behaviour with no or weak patient history
- **Template forced invalid** ("no history"): supported macro F1 drops to 0.26 (E602) and 0.26 (quarantine), against
  0.39 for multi-cluster and for the absolute-QRS variant.
- **Beats whose template is genuinely invalid:**
  - E602: 0.37 on 4,089 such beats, against 0.49 on valid-template beats;
  - quarantine: 0.35 on 6,541 such beats, against 0.53.
- **Conclusion:** every patient-relative model depends heavily on a valid template. There is no safe fallback yet.
  The first ~10 beats of a recording, and every reset, are handled poorly. This is the main remaining integrity risk,
  and quarantine slightly increases how often the template is invalid.
