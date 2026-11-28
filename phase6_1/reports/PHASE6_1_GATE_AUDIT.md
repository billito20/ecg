# Phase 6.1 — Promotion-gate audit

**Sources.**
- Pre-registration: `phase6/PREREGISTRATION.md`, "Promotion gates".
- Implementation: `scripts/phase6_compare.py` (G6–G8) and `src/ecgml/p4report.py::compare` (G3–G5).
- Integrity checks: engine assertions in `src/ecgml/p4engine.py::run_seed`, causality tests in
  `tests/test_phase6.py` (re-run 2026-11-18: 8 passed), reload check in `scripts/phase4_freeze.py verify`.
- Every value below was recomputed from the out-of-fold predictions by `scripts/phase6_1_audit.py`, and the
  recomputation reproduces all 11 saved `gates_vs_*.json` files exactly.

## 1. Gate definitions

Throughout, X is the candidate and R the reference (P6-R0 unless stated). "Seed mean" is the mean over the seeds of
the pooled out-of-fold metric.

| Gate | Pre-registered criterion | Exactly as implemented | Kind |
|---|---|---|---|
| **G1** Patient separation | patient separation and identical beat set | engine assertions: every fold's patients are disjoint and cover the 22 development patients; beats asserted identical to Phases 1–5 at data build | integrity |
| **G2** Causality | new template code passes no-future tests | `tests/test_phase6.py`: perturbing beats ≥ k leaves every template output before k unchanged, for all mechanisms | integrity |
| **G3** Paired macro F1 | paired supported macro F1 (seed-averaged per fold): mean Δ ≥ +0.010 **and** ≥ 4/5 folds better | supported macro F1 computed **inside each fold** (classes with ≥ 50 beats *in that fold*: N,S,V,F in fold 1; N,S,V in folds 2–5), averaged over seeds; Δ per fold; pass if mean Δ ≥ 0.010 and Δ > 0 in ≥ 4 folds | performance (point-estimate threshold + fold consistency; not a statistical test) |
| **G4** Seed consistency | X ≥ R in ≥ 2 of 3 seeds | pooled supported macro F1 of seed s of X ≥ that of seed s of R, counted over paired seeds; pass if count ≥ **min(2, number of seeds)** | robustness to training randomness |
| **G5** S protection | S recall ≥ R − 0.01 and N→S ≤ R + 0.005 | seed means of pooled S recall and N→S rate | safety / class protection |
| **G6** V protection (new in Phase 6) | V recall ≥ R − 0.01 and N→V ≤ R + 0.005 | seed means of pooled V recall and N→V rate; **both** parts must hold | safety / class protection |
| **G7** Per-class F1 | no per-class F1 drop > 0.05 for N, S or V | seed means of pooled per-class F1; pass if every change > −0.05 | safety / regression |
| **G8** Per-patient (new) | no patient with ≥ 10 S or V beats loses > 0.30 recall in that class (seed-averaged); losses > 0.15 listed | per-patient recall averaged over seeds; fail if any eligible change < −0.30 | safety / regression |
| **G9** Reload | reload reproduces predictions | fresh-process reload of the final models: `phase6/final/P6-T2/reload_verification.json` (max \|Δ\| 1.2e-7, argmax agreement 1.0) | integrity |

**None of the gates is a statistical test.** G3 is a point-estimate threshold with a fold-consistency count. Phase 6
had no pre-specified significance test or interval.

**Differences between the code and the pre-registration** (found in this audit; none changes a Phase-6 decision):
1. **G4 with six seeds.** The code needs `min(2, n)` seeds, i.e. 2 of 6. The pre-registered "2 of 3" implies 4 of 6.
   - P6-T2's six-seed result (5/6) passes either way.
   - C1 vs T2 on six seeds (2/6) passes only under the code's rule. It fails other gates anyway.
2. **G3's statistic mixes class sets.** Fold 1 averages four classes; folds 2–5 average three. The fold-mean Δ is
   therefore a different quantity from the pooled Δ shown in the leaderboards. G3 decisions are internally consistent,
   but the number should not be quoted as "the" macro-F1 gain.
3. **Use of the fresh seeds was not pre-registered.**
   - The pre-registration says seeds 3/4/5 "are added for any candidate considered for selection". It does not say
     whether the gates must then pass on those seeds alone, on the six-seed pool, or not at all.
   - Phase 6 applied the gates to the six-seed pool after the fact.

## 2. All comparisons (generated from the recomputation)

✓ = pass, ✗ = fail. ΔX = X − R on matching seeds.

| Comparison | Seeds | G3 fold-mean Δ ≥ +0.010 and ≥ 4/5 folds | G4 seeds not worse | G5 ΔS recall ≥ −0.01 / ΔN→S ≤ +0.005 | G6 ΔV recall ≥ −0.01 / ΔN→V ≤ +0.005 | G7 ΔF1 N / S / V > −0.05 | G8 worst patient S/V recall change (≥ −0.30) | Promotable |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| T1 vs R0 | selection | -0.0031 (2/5) ✗ | 2/3 ✓ | +0.0083 / -0.0048 ✓ | +0.0186 / +0.0092 ✗ | -0.006 / +0.024 / -0.021 ✓ | 207 S 0.465->0.358 (-0.107, n=106) ✓ | no (G3 G6) |
| T2 vs R0 | selection | +0.0204 (5/5) ✓ | 3/3 ✓ | +0.0194 / -0.0060 ✓ | +0.0496 / +0.0014 ✓ | +0.000 / +0.034 / +0.025 ✓ | 118 V 0.208->0.104 (-0.104, n=16) ✓ | yes |
| T3 vs R0 | selection | +0.0073 (3/5) ✗ | 2/3 ✓ | +0.0895 / -0.0050 ✓ | -0.0205 / -0.0029 ✗ | +0.007 / +0.047 / +0.003 ✓ | 108 V 0.549->0.255 (-0.294, n=17) ✓ | no (G3 G6) |
| T5 vs R0 | selection | +0.0077 (3/5) ✗ | 3/3 ✓ | +0.0007 / -0.0018 ✓ | -0.0030 / -0.0017 ✓ | +0.002 / +0.008 / +0.006 ✓ | 207 S 0.465->0.179 (-0.286, n=106) ✓ | no (G3) |
| M1 vs R0 | selection | +0.0085 (4/5) ✗ | 3/3 ✓ | -0.0194 / -0.0020 ✗ | +0.0406 / +0.0043 ✓ | +0.000 / +0.009 / +0.011 ✓ | 207 S 0.465->0.006 (-0.459, n=106) ✗ | no (G3 G5 G8) |
| F1 vs R0 | selection | +0.0117 (5/5) ✓ | 3/3 ✓ | +0.0204 / -0.0043 ✓ | -0.0004 / -0.0031 ✓ | +0.004 / +0.022 / +0.012 ✓ | 205 V 0.991->0.808 (-0.183, n=71) ✓ | yes |
| C1 vs R0 | selection | +0.0117 (4/5) ✓ | 3/3 ✓ | +0.0391 / -0.0024 ✓ | +0.0312 / +0.0026 ✓ | -0.003 / +0.030 / +0.011 ✓ | 205 V 0.991->0.840 (-0.150, n=71) ✓ | yes |
| C1 vs T2 | selection | -0.0087 (0/5) ✗ | 0/3 ✗ | +0.0197 / +0.0036 ✓ | -0.0185 / +0.0013 ✗ | -0.003 / -0.004 / -0.014 ✓ | 205 V 1.000->0.840 (-0.160, n=71) ✓ | no (G3 G4 G6) |
| **T2 vs R0** | **confirmation** | **+0.0076 (4/5) ✗** | 2/3 ✓ | +0.0170 / -0.0012 ✓ | **+0.0480 / +0.0068 ✗** | -0.002 / +0.020 / +0.004 ✓ | 207 S 0.381->0.321 (-0.060, n=106) ✓ | **no (G3 G6)** |
| T2 vs R0 | pooled | +0.0140 (4/5) ✓ | 5/6 ✓ | +0.0182 / -0.0036 ✓ | +0.0488 / +0.0041 ✓ | -0.001 / +0.027 / +0.014 ✓ | 207 S 0.423->0.343 (-0.080, n=106) ✓ | yes |
| C1 vs R0 | confirmation | +0.0092 (2/5) ✗ | 3/3 ✓ | +0.0294 / -0.0015 ✓ | +0.0216 / +0.0074 ✗ | -0.002 / +0.029 / -0.009 ✓ | 223 V 0.703->0.547 (-0.156, n=473) ✓ | no (G3 G6) |
| C1 vs R0 | pooled | +0.0105 (3/5) ✗ | 6/6 ✓ | +0.0342 / -0.0020 ✓ | +0.0264 / +0.0050 ✗ | -0.003 / +0.030 / +0.001 ✓ | 205 V 0.920->0.791 (-0.129, n=71) ✓ | no (G3 G6) |
| C1 vs T2 | confirmation | +0.0016 (2/5) ✗ | 2/3 ✓ | +0.0124 / -0.0003 ✓ | -0.0264 / +0.0006 ✗ | -0.000 / +0.009 / -0.013 ✓ | 215 V 0.807->0.634 (-0.173, n=164) ✓ | no (G3 G6) |
| C1 vs T2 | pooled | -0.0035 (2/5) ✗ | 2/6 ✓ | +0.0160 / +0.0016 ✓ | -0.0224 / +0.0009 ✗ | -0.002 / +0.002 / -0.013 ✓ | 205 V 0.953->0.791 (-0.162, n=71) ✓ | no (G3 G6) |

(C1 vs R0, pooled: ΔN→V = +0.00504, just above the +0.005 margin.)

## 3. Every rejected experiment: the exact failing criterion

| Experiment | Failed criterion | Threshold | Measured (candidate) | Reference | Kind of failure |
|---|---|---|---|---|---|
| **P6-T1** strict admission | G3 | fold-mean Δ ≥ +0.010 and ≥ 4/5 folds | −0.0031, 2/5 folds | P6-R0 | performance |
| | **G6, N→V part** | N→V ≤ R + 0.005 | 0.0459 (Δ +0.0092) | 0.0367 | safety (false-V alarms) |
| P6-T3 multi-cluster | G3 | as above | +0.0073, 3/5 | P6-R0 | performance |
| | G6, V-recall part | V recall ≥ R − 0.01 | 0.8042 (Δ −0.0205) | 0.8247 | safety (V sensitivity) |
| P6-T5 confidence | G3 | as above | +0.0077, 3/5 | P6-R0 | performance |
| P6-M1 absolute QRS | G3 (magnitude only; 4/5 folds met) | as above | +0.0085, 4/5 | P6-R0 | performance |
| | G5, S-recall part | S recall ≥ R − 0.01 | 0.5257 (Δ −0.0194) | 0.5451 | safety (S sensitivity) |
| | G8 | no patient loss < −0.30 | patient 207 S 0.006 (Δ −0.459, 106 beats) | 0.465 | per-patient regression |
| P6-C1 quarantine + F-cap (vs P6-T2) | G3 | as above | −0.0087, 0/5 | P6-T2 | performance |
| | G4 | ≥ 2 of 3 seeds | 0/3 | P6-T2 | robustness |
| | G6, V-recall part | V recall ≥ R − 0.01 | 0.8559 (Δ −0.0185) | 0.8744 | safety (V sensitivity) |
| P6-T4 rollback | — | — | never triggered; inputs identical to E602 | — | not trained (null) |
| P6-F1 F-cap | none (passed every gate vs P6-R0) | — | +0.0117, 5/5; F unchanged | P6-R0 | not rejected. Not selected, and never run on fresh seeds |
| **P6-T2R** (fresh seeds of the selected model) | **G3** (magnitude; 4/5 folds met) | as above | +0.0076, 4/5 | P6-R0R | performance |
| | **G6, N→V part** | N→V ≤ R + 0.005 | 0.0438 (Δ +0.0068) | 0.0370 | safety (false-V alarms) |

No failure in Phase 6 is "statistical" in the hypothesis-testing sense, because no gate is a test.

## 4. The P6-T1 "inconsistency"

- P6-T1's V recall *rose* (0.843 vs 0.825), yet it failed the V gate.
- **This is not an error.** Derived from `phase6_compare.py` line 27 and the pre-registration, G6 has two
  conjunctive parts:
  - V recall ≥ R − 0.01: T1 +0.0186, **passes**;
  - **N→V ≤ R + 0.005**: T1 0.0459 vs 0.0367 (Δ +0.0092), **fails**.
- Strict admission rejected many normal beats, so the template was invalid more often. Coverage fell 5.5 pp and the
  invalid stretches doubled (145 vs 72).
- Normal beats with an invalid template are often called V (see the evidence audit, section 8). T1 detected more V
  by also raising false V alarms on normal beats by 25 % relative.
- The original table's label "V gate" was correct but did not say which part failed.

## 5. Confirmation-seed status of the selected model

- On the confirmation seeds alone, **P6-T2 would not have been promoted**:
  - G3 fails on magnitude (+0.0076 < +0.010);
  - G6 fails on false alarms (N→V +0.0068 > +0.005).
- The Phase-6 reports acknowledged both. They then relied on the six-seed pool, where every gate passes, including
  G6 with N→V +0.0041 against a margin of +0.005.
- **The pooling rule was chosen after the fresh-seed results were known**, so it cannot serve as a pre-registered
  decision. Phase 7 fixes this before its own results: promotion requires the gates on the selection seeds *and*,
  separately, on the confirmation seeds (`phase7/PREREGISTRATION.md`).
