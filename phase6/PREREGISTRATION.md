# Phase 6 — pre-registered protocol (written 2026-11-18, before any Phase-6 result)

Amendments after results must be appended with a date, never edited in place.

## Data, folds, seeds
- **Data:** MIT-BIH development patients only (22 patients, 53,111 beats; same beats, labels and order as phases 1–5).
- **Folds:** `data/splits/cv_folds.json` (5 patient-grouped folds).
- **Never read:** INCART (consumed in Phase 5) and the MIT-BIH test partition are never read by Phase-6 code.
  The Phase-5 finding about INCART patient 19 is used only as the summary already reported. The contamination
  mechanism is studied on development patients (208, 207, 223, 106).
- **Seeds:** 42, 1, 2 for every CNN experiment; seeds 3, 4, 5 are added for any candidate considered for selection.
- **Training:** as E602 (12 epochs, Adam 1e-3, wd 1e-4, batch 256, class-weight cap 10, GPU).
- **Engine:** the Phase-4 engine with root `phase6/` (`scripts/phase6.py`).
- **Reference:** **P6-R0 = E602 re-run**, which must reproduce Phase-4 E602 exactly.

## Template methods (one change each vs template v2 / E602)
| ID | Method | Fixed parameters |
|---|---|---|
| A | template v2 (E602) | as Phase 4 |
| B | strict admission | correlation ≥ 0.97; the last 3 intervals within ±12 % of the slow RR baseline; QRS width ≤ 1.25 × template width + 1 sample; peak-to-peak ratio within [0.7, 1.4] |
| C | quarantine | a candidate passing the v2 gates is admitted only when the NEXT beat arrives AND that next interval is within [0.85, 1.2] × baseline (no compensatory pause) AND the next beat correlates ≥ 0.9 with the candidate. The template used for beat j contains only beats admitted before j is processed. |
| D | multiple morphology clusters | up to 3 candidate-normal clusters (correlation ≥ 0.95 to the cluster median); reference = among clusters with ≥ 5 members, the **narrowest median QRS** (physiological prior: conducted beats are narrower than ectopic beats in the same patient), ties → more members |
| E | confidence-weighted template | confidence = fill × consistency × (1 − staleness), in [0, 1]; the difference channel is multiplied by confidence; confidence is added as a side feature. v2 template otherwise. |
| F | drift rollback | an anchor template refreshed only while consistency ≥ 0.95 and correlation(current, anchor) ≥ 0.95; if correlation(current, anchor) < 0.85, the template is invalid until it returns or is re-initialised by consensus |

## Contamination metrics (labels used only after the fact)
- Share of admitted beats that are abnormal; V, S and F share.
- Per-record values for 208, 207, 223, 106, 209.
- Valid-template coverage.
- Initialisation failures: records never valid, and the first valid beat.
- Resets.
- Recovery time: median length of invalid stretches after the first valid beat.
- Model performance with no patient history: scored with the template forced invalid (neutral) and with each beat's
  template state.

**"Contamination meaningfully reduced"** means V share of admitted beats reduced by ≥ 50 % relative to v2, overall
AND in record 208, with valid-template coverage reduced by ≤ 10 percentage points.

## F investigation
- **Analyses:** per-patient F counts per fold, F morphology similarity within and across patients, F↔V/N confusions,
  and an F-vs-rest research classifier (logistic regression, leave-fold-out).
- **CNN changes:** patient-capped F weighting (no patient contributes > 50 % of the F training weight in a fold), and
  absolute QRS summary features.
- **"F learnable from development data"** requires, out of fold, all three: F recall on held-out patient 208 ≥ 0.30,
  F recall on the other F patients ≥ 0.30, AND pooled F precision ≥ 0.20. Otherwise F is declared not learnable from
  the available data.

## Promotion gates (candidate X vs reference R = P6-R0 unless stated)
1. Patient separation and identical beat set (engine assertions).
2. Causality: new template code passes no-future tests.
3. Paired supported macro F1 (seed-averaged per fold): mean Δ ≥ +0.010 and ≥ 4/5 folds better.
4. Seed consistency: X ≥ R in ≥ 2 of 3 seeds.
5. S protection: S recall ≥ R − 0.01 and N→S ≤ R + 0.005.
6. **V protection (new):** V recall ≥ R − 0.01 and N→V ≤ R + 0.005.
7. No per-class F1 drop > 0.05 for N, S or V.
8. **Per-patient (new):** no patient with ≥ 10 beats of S or V loses more than 0.30 recall in that class (seed-averaged);
   losses > 0.15 are listed.
9. Reload reproduces predictions (for any selected model).

An F claim additionally needs the F criterion above.

## Budget
At most ~12 experiments. Each must answer a stated question. Negative results are reported.
