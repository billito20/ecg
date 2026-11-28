# Phase 4 — pre-registered protocol (written before any Phase-4 result)

Date: 2026-11-17. Changes to this file after results exist must be appended as dated amendments, never edited in place.

## Data and evaluation (fixed for every Phase-4 experiment)
- Development data only: MIT-BIH train + validation partitions, 22 patients, 53,111 beats (identical beat set,
  labels and order as phases 1–3). The frozen MIT-BIH test partition is never loaded. INCART is not loaded by any
  Phase-4 training or analysis code; only `scripts/phase4_external_eval.py` may read it, and only after the
  candidate and protocol are frozen (see PHASE4_EXTERNAL_EVALUATION_PROTOCOL.md).
- Folds: `data/splits/cv_folds.json` (5 patient-grouped folds, every patient held out exactly once).
- Seeds: 42, 1, 2 for every CNN experiment (no single-seed screening). Logistic regression is deterministic.
- CNN training: 12 fixed epochs per fold (as phases 2–3), Adam lr 1e-3, weight decay 1e-4, batch 256,
  augmentation as `configs/cnn.json`, GPU (`.venv-gpu`). No early stopping on held-out patients.
- Metrics from pooled out-of-fold predictions and per fold; CNN results averaged over seeds.

## Reference baselines (re-run through the Phase-4 engine; must reproduce Phase 3 exactly)
- **R-NC** — original non-causal CNN (zero-phase filter, +461 ms window, post-RR). Upper reference for S sensitivity.
- **R-C0** — causal CNN without template (causal filter, [−250, +350] ms, no post-RR).
- **R-C1** — causal CNN + patient-relative template v1 (Phase-3 "combined"). **Primary reference for causal candidates.**
- **R-LR** — logistic regression versions of the same configurations.

## Scorecard (every experiment)
5-class macro F1; supported macro F1 (N, S, V, F); balanced accuracy (5-class and supported); per-class
precision/recall/F1; confusion matrix; per-patient metrics; fold mean ± SD; per-seed values; training and inference
time; parameter count and checkpoint size; causal / non-causal; uses patient history; uses future information.
**S scorecard:** S precision, recall, F1; S→N count; S recall per patient with ≥ 10 S beats; N false-positive rate
(N predicted as any other class); N→S rate; S recall per fold.
**F scorecard:** F recall on patient 208 (held out) vs on the other 9 F patients (43 beats); F predicted count.
**Q:** support 8; reported, never used for selection.

## Promotion gates (candidate X vs reference R; all must hold)
1. Patient separation verified (fold assertion) and identical data/beat set (data hash recorded).
2. Causal candidates: every input passes the no-future tests (truncation / perturbation tests).
3. Paired supported macro F1 (seed-averaged per fold): mean Δ ≥ +0.010 and X better in ≥ 4 of 5 folds.
4. Seed consistency: paired by seed, X ≥ R in ≥ 2 of 3 seeds (pooled supported macro F1).
5. S protection: S recall(X) ≥ S recall(R) − 0.01 **and** N→S rate(X) ≤ N→S rate(R) + 0.005.
6. No silent regressions: any per-class F1 drop > 0.02 (N, S, V) is listed; a drop > 0.05 in S or V blocks promotion.
7. Template methods: contamination (abnormal share of admitted beats, overall and for 208/209/223) and
   initialisation behaviour are measured.
8. The promoted model reloads in a fresh process and reproduces its predictions.

An **S-recovery** result (S recall +≥ 0.05 vs R with supported macro F1 not lower by > 0.005 and N→S rate not higher
by > 0.005) is reported separately even if gate 3 fails. Macro F1 gains bought with a large S loss are not promotions.

## Budget
At most ~30 experiments (each × 3 CNN seeds). Experiments that cannot answer a stated question are not run.
A negative or null result is reported as such.

---
## Amendment 1 (2026-11-17, after cycle 6; does not change any Phase-4 decision)
The gates protect S recall explicitly but protect V only through V F1 (gate 6). Post-hoc inspection showed that the
relative-only models raise V precision while lowering V recall (E602 0.825 vs E201 0.894 / R-C1 0.900; concentrated in
patients 118, 207, 215), so V F1 hides a loss of ventricular sensitivity. Recommended for future phases: an explicit
V-protection gate analogous to G5 (V recall ≥ reference − 0.01) and a per-patient regression gate. Phase-4 selections
were made with the gates as originally registered; this gap is reported, not retro-fitted.
