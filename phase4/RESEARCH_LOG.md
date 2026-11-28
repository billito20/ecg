# Phase 4 research log (chronological; every experiment, including failures)

Protocol and gates: [PREREGISTRATION.md](PREREGISTRATION.md). Engine: `scripts/phase4.py`, `src/ecgml/p4engine.py`,
`src/ecgml/p4report.py`, features `src/ecgml/p4features.py`. Configs: `phase4/configs/<ID>.json` over `_defaults.json`.

## Cycle 0 — audit, diagnosis, reproduction
**Diagnosis (Phase-3 out-of-fold predictions, development data):**
- Patient 209: 66 % of its 383 S beats directly follow another S beat (runs). The phase-1 "local RR" mean adapts
  inside runs (median pre/local of S beats 0.90 vs 1.01 for N), and template v1 admitted **51 % of 209's S beats**
  (33 % for 223) into the "normal" template. Combined CNN: 761/1,148 S beats of 209 → N (3 seeds), vs 118/1,149 for
  the non-causal original.
- Patient 115 (all N, pre/local 10–90 % range 0.92–1.09): false S 2,264/5,853 (original), 5,224/5,853 (causal),
  4,990/5,853 (combined). Removing post-RR is what makes it worse.

**Engine reproduction (gate):** R-NC, R-C0, R-C1 (3 GPU seeds each) and R-LR-NC, R-LR-C1 re-run through the
Phase-4 engine are **bit-identical** to the Phase-2/3 out-of-fold predictions (`phase4/logs/reproduce.log`).
Two engine bugs were found and fixed before this: (1) float32 RR timing changed one template-gate decision in
record 203 (Phase 3 gated on float64) → gating now uses float64; (2) a shell here-document truncated an append to
`p4engine.py` → code moved into `p4report.py`.

| Reference | Supported macro F1 | 5-class | S recall | N→S rate | V F1 |
|---|---:|---:|---:|---:|---:|
| R-NC (non-causal CNN) | 0.410 ± 0.023 | 0.328 | 0.545 | 0.078 | 0.549 |
| R-C0 (causal CNN) | 0.382 ± 0.013 | 0.305 | 0.421 | 0.071 | 0.493 |
| R-C1 (causal CNN + template v1) | 0.429 ± 0.005 | 0.350 | 0.360 | 0.067 | 0.621 |
| R-LR-NC | 0.409 | 0.328 | 0.530 | 0.077 | 0.518 |
| R-LR-C0 | 0.393 | 0.314 | 0.439 | 0.095 | 0.546 |
| R-LR-C1 | 0.428 | 0.342 | 0.441 | 0.090 | 0.591 |

## Cycle 1 — causal RR intelligence (rr_v2)
Hypothesis: a slow robust RR baseline from previous intervals only (median of last 32, excluding the current one),
RR z-score vs the patient's own variability, previous-interval ratios, irregularity and a premature-run counter make
S runs visible again and calibrate "premature" per patient.

## Cycle 2 — safer template (template_v2)
Hypothesis: stricter admission (current AND previous interval near the slow baseline, correlation ≥ 0.95), consensus
initialisation and confidence/staleness disabling keep S runs out of the template.
Contamination (post-hoc label audit, causal data): abnormal share of admitted beats v1 1.71 % → v2 0.84 %;
record 209 7.3 % → 2.4 %; 223 6.4 % → 2.5 %; 208 28.7 % → 15.1 %. Template v2 is valid for 62–100 % of beats per record
(lowest: 106 62 %, 203 67 %, 208 71 %: patients with frequent ectopy, where the template is disabled more often).

### Cycle 1–2 results (CNN 3 seeds; LR deterministic)
| ID | Change (parent) | Supported macro F1 | S recall | N→S | V F1 | Paired Δ vs parent (folds) | Decision |
|---|---|---:|---:|---:|---:|---|---|
| E101 | + rr_v2 (R-C0) | 0.419 ± 0.007 | 0.453 | 0.049 | 0.541 | +0.039 (5/5) | **Promoted over R-C0** (S +0.03, N→S −0.021) |
| E102 | rr_v2 replaces timing_v1 (R-C0) | 0.393 ± 0.017 | 0.438 | 0.076 | 0.520 | +0.028 (4/5) | Rejected: N→S +0.005 (G5) — keep both RR sets |
| E103 | R-C1 + rr_v2 | 0.466 ± 0.012 | 0.439 | 0.063 | 0.697 | +0.039 (5/5) | **Promoted over R-C1; S-recovery** (S +0.079) |
| E201 | template v2 + rr_v2 (E103) | 0.475 ± 0.023 | 0.478 | 0.052 | 0.691 | +0.000 (3/5) vs E103; +0.039 (3/5) vs R-C1 | Not promoted (G3: folds); best causal S recall; S-recovery vs R-C1 |
| L101 | LR R-LR-C1 + rr_v2 | 0.448 | 0.510 | 0.076 | 0.590 | +0.017 (4/5) | **Promoted; S-recovery** |
| L201 | LR template v2 + rr_v2 (L101) | 0.457 | 0.510 | 0.059 | 0.565 | +0.012 (4/5) | **Promoted over L101** (N→S −0.018) |

Note: E103 and E201 have equal mean fold scores to 4 decimals (0.61474 vs 0.61475) by coincidence; their predictions
and per-fold values differ (E201 − E103 per fold: +0.017, +0.049, −0.074, +0.032, −0.024).
Per patient (S recall): 209 0.34 (R-C1) → 0.49 (E103) → 0.60 (E201) (non-causal 0.90); 220 0.67 → 0.90 (E201);
223 stays high (0.84–0.93); 118 CNN 0.00–0.08 but LR L201 0.85; 207 S ≈ 0 everywhere. Patient 115 false S:
1,663 (R-C1) → 1,019 (E201) → 625 (L201). Patient 207 N recall stays 0.05–0.07 in every waveform model.

### Cycle 4 (run early, from saved OOF) — model combinations
| ID | Change | Supported macro F1 | S recall | N→S | Decision |
|---|---|---:|---:|---:|---|
| X601 | 50/50 E201 + L201 | 0.480 ± 0.014 | 0.488 | 0.052 | Rejected: −0.005 vs E201 (2/5 folds); complementary per-patient strengths did not add up |
| X602 | X601 + S multiplier chosen on the other 4 folds | 0.500 ± 0.018 | 0.401 | 0.026 | **Blocked by G5**: every fold chose ×0.5 (suppress S); +0.017 macro F1 bought with −0.076 S recall |
Finding: because S precision is low (0.1–0.15), maximising macro F1 rewards calling fewer beats S. The pre-registered
S-protection gate correctly blocks this.

## Cycle 3 — representation and learning variations on E201 (each one change)
| ID | Change | Supported macro F1 | S recall | N→S | Paired Δ vs E201 (folds) | Decision |
|---|---|---:|---:|---:|---|---|
| E301 | wider causal window [−700, +350] ms | 0.433 ± 0.010 | 0.427 | 0.082 | −0.036 (0/5) | Rejected: worse everywhere (S −0.05, N→S +0.03) |
| E401 | patient-class balanced weighting (α 0.5) | 0.462 ± 0.022 | 0.490 | 0.053 | −0.020 (0/5) | Rejected |
| E402 | focal loss γ 2 | 0.464 ± 0.025 | 0.495 | 0.059 | −0.004 (3/5) | Rejected: N→S +0.007 (G5) |
| E501 | residual multi-scale CNN (62 k params, 2.7× train time) | 0.476 ± 0.020 | 0.486 | 0.047 | −0.010 (1/5) | Rejected: complexity not justified |
Conclusion: the template-v2 family had plateaued; neither more context, capacity, re-weighting nor focal loss helped.

## Cycle 5 — patient-relative representation and augmentation
| ID | Change | Supported macro F1 | S recall | N→S | Paired Δ vs E201 (folds) | Decision |
|---|---|---:|---:|---:|---|---|
| E601 | channels [beat, beat − template] | 0.471 ± 0.010 | 0.462 | 0.052 | −0.004 (2/5) | Rejected |
| **E602** | **channel = beat − template only (no absolute waveform)** | **0.479 ± 0.010** | **0.545** | **0.046** | −0.010 (2/5); vs R-C1 **+0.029 (4/5), all gates pass** | **Promoted vs R-C1; S-recovery vs E201 and E103** |
| E603 | time-stretch augmentation ±10 % | 0.459 ± 0.008 | 0.416 | 0.049 | −0.021 (0/5) | Rejected |
E602 per patient: 207 N recall 0.06 → 0.94, 115 N 0.48 → 0.98, 118 S 0.08 → 0.96; but 209 S 0.60 → 0.46, 201/202 S 0.34
→ 0.26, 208 N 0.88 → 0.71. Per-fold S recall [0.92, 0.90, 0.70, 0.43, 0.28] vs E201 [0.16, 0.84, 0.44, 0.57, 0.35]:
large gains in folds 1–3, losses in folds 4–5. Adding the absolute waveform back (E601) removes the benefit.

## Cycle 6 — replication of the relative-only principle
| ID | Change | Supported macro F1 | S P/R/F1 | N→S | V F1 | Comparison | Decision |
|---|---|---:|---|---:|---:|---|---|
| L602 | LR without absolute morphology/amplitude (RR + template-v2 comparison + beat−template difference) | 0.500 | 0.243 / 0.581 / 0.343 | 0.031 | 0.656 | vs R-LR-C1 +0.091 (4/5) promoted; vs L201 +0.062 (3/5); vs R-C1 +0.057 (3/5, G3 fails); vs E602 +0.029 (3/5) | Strongest pooled metrics; fails the fold-consistency gate vs R-C1 |
The relative-only principle replicates across model families: dropping absolute morphology improved both the CNN and
logistic regression, mainly through patients with unusual normal morphology (207, 115, 118, 223), at the cost of S in
patients 209 (SVTA runs) and 201/202 (atrial fibrillation/flutter episodes).

### Cycle 6 — robustness on fresh seeds and final combination
- E602R / E201R (seeds 3, 4, 5): supported macro F1 0.485 vs 0.476; S recall 0.511 vs 0.488; N→S 0.033 vs 0.043;
  paired +0.007 (2/5 folds). Six seeds per model: E602 0.482 ± 0.008 vs E201 0.475 ± 0.016 (paired −0.002, 2/5);
  S recall 0.528 vs 0.483; N→S 0.039 vs 0.047. The S benefit replicates; there is no macro-F1 gain over E201; the fold
  pattern (gain in folds 1–3, loss in 4–5) replicates.
- X701 (E602 + L602, 50/50, pre-specified): 0.498 ± 0.004, S 0.575, N→S 0.035, V recall 0.786. Promoted vs R-C1
  (+0.051, 4/5); vs E602 +0.022 (3/5) → G3 fails; not promoted.
- Post-hoc finding: V recall E602 0.825 vs E201 0.894 (patients 207, 118, 215). The gates did not cover V recall →
  Amendment 1 in PREREGISTRATION.md. The decision is unchanged and the regression is reported.

## Final decision
Selected and frozen: **E602** (passes every registered gate vs R-C1; S-recovery vs E201/E103; lowest seed variance among
CNNs). Final models trained on all 22 development patients (`phase4/final/E602`); fresh-process reload reproduces
predictions; `phase4/FROZEN_CANDIDATE.json` written with 10 checksums. External evaluation prepared and **not executed**.
Stopping reason: the remaining weaknesses (V/S trade-off in bundle-branch and SVTA/AF patients, F, Q) need either new
data or a new representation idea, not another variation of the explored axes (capacity, loss, weighting, context,
augmentation and averaging were all negative).
