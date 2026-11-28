# Phase 6 — Failure analysis (every rejected idea and every remaining weakness)

## 1. Rejected or null experiments
| ID | Change vs E602 | Result | Why it failed (observed; *likely* = interpretation) |
|---|---|---|---|
| P6-T1 | strict admission | −0.003 (2/5 folds); V recall +0.019 but N→V +0.009 → **V gate fails** | Observed: strictness removed normal beats as well (coverage −5.5 pp, 145 invalid stretches vs 72, median recovery 22 beats vs 4). In 208 the abnormal share of admitted beats *rose* (15 % → 21 %). *Likely*: the extra criteria (width, amplitude, rhythm stability) are relative to an already-contaminated template, so they do not remove contamination |
| P6-T3 | multiple clusters (narrowest reference) | +0.007 (3/5); **S +0.090** but V −0.020 → V gate fails | Observed: V contamination almost eliminated (0.01 %), but S contamination rose to 0.64 % (narrow S beats join the "narrowest" cluster). Patient losses: 108 V 0.55 → 0.25, 118 S 0.96 → 0.80, 215 V 0.30 → 0.11. The narrowest cluster is sometimes an S or noise cluster, not the dominant normal rhythm |
| P6-T4 | drift rollback | not trained | Data-level null: 0 drift events, inputs bit-identical to E602. Contamination is gradual, so the pre-registered threshold (correlation < 0.85 to the anchor) was never crossed |
| P6-T5 | confidence weighting | +0.008 (3/5) → G3 fails | Observed: almost no change in any class. *Likely*: the binary validity flag of v2 already captures most of the confidence information |
| P6-M1 | absolute QRS summary features | +0.009 (4/5) but S −0.019 and **patient 207 S 0.47 → 0.01** → S and per-patient gates fail | Observed: V recall +0.041 and no-history robustness 0.26 → 0.39, but absolute shape re-introduced the Phase-4 failure mode: 207's bundle-branch beats are wide in absolute terms, so its S beats are called V/N again |
| P6-F1 | F weight cap 50 % per patient | passes the general gates (+0.012, 5/5) but F unchanged (208 recall 0.06, precision 0.032) | The gain came from S (+0.020) and lower N→S/N→V, not from F. *Likely*: down-weighting 208's F reduced F over-prediction elsewhere. It cannot create F diversity |
| P6-C1 | quarantine + F cap | vs quarantine: −0.009 (0/5), V −0.018 → rejected | The two promoted changes do not add up. The F cap mainly moved errors between V and F |

## 2. Remaining weaknesses of the best model (P6-T2)
- **Record 207 (bundle-branch rhythm with V and S).**
  - V recall is 0.23 and S recall fell to 0.36.
  - Quarantine still admits 44 of its V beats: they are not followed by a pause and resemble the wide normal beats.
  - No Phase-6 mechanism separated V from wide normal beats in this patient. Absolute width (M1) helps V but destroys S.
- **201/202 S (0.30):** S beats inside atrial fibrillation/flutter are not premature against any stable baseline.
  This is unchanged since Phase 4.
- **209 S (0.51):** SVTA runs; improved slightly but well below non-causal models (0.90).
- **118 V (0.10, 16 beats)** and **230 N (0.65).**
- **Template dependence.** Without a valid template, performance collapses (supported macro F1 0.26 with history
  removed; 0.35 on beats whose template is genuinely invalid, about 12 % of beats under quarantine). There is no safe
  fallback. A history-free fallback model exists in principle: the no-history robustness of M1 and T3 (0.39) shows that
  absolute or alternative signals help when the template is absent. It was not built in this phase.
- **F:** not learnable from these data (see the F analysis). **Q:** 8 beats, never correct.

## 3. Methodological caveats
- **Improvement size:** the selected improvement is modest. Six-seed paired +0.014. On fresh seeds alone the gain is
  +0.008 and N→V rises by 0.007, failing two gates on those seeds.
- **Multiple comparisons:** 11 experiments were compared on the same 22 patients (plus about 25 in Phase 4). Selection
  bias inflates development estimates.
- **No new external evaluation is possible:** INCART is consumed. Improvements in Phase 6 are development-only claims.
