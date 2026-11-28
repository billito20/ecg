# Phase 4 — Failure analysis

All numbers are out of fold on the 22 MIT-BIH development patients (5 patient-grouped folds, CNN mean over 3 seeds).
Tables: `PHASE4_PER_PATIENT.md`, `PHASE4_PER_CLASS_AND_S_SCORECARD.md`, `per_patient/*.csv`.

## 1. Rejected experiments and why
| ID | Idea | Outcome | Why it failed (observed result; explanation marked *likely* where not directly tested) |
|---|---|---|---|
| E102 | rr_v2 replaces the phase-1 timing features | +0.028 vs R-C0 but N→S +0.005 | The local-mean ratios carry complementary information; removing them raised false S |
| X601 | 50/50 CNN E201 + LR L201 | −0.005 vs E201 (2/5 folds) | *Likely*: the models' strengths are patient-specific and partly cancel; averaging diluted E201's V performance |
| X602 | S multiplier chosen on the other folds | Macro F1 +0.017 but S recall −0.076 | Every fold chose ×0.5 (suppress S). With S precision at 0.1–0.15, maximising macro F1 rewards calling fewer beats S. **Blocked by the S-protection gate**, as intended |
| E301 | wider causal context [−700, +350] ms | −0.036 (0/5 folds); S −0.05; N→S +0.03 | *Likely*: more context adds patient-specific detail (previous beat, T wave) and more ways to overfit the training patients |
| E401 | patient-class balanced weights | −0.020 (0/5) | *Likely*: down-weighting large patient groups (209's S, 208's F) removed useful signal that the few remaining patients cannot replace |
| E402 | focal loss γ 2 | −0.004; N→S +0.007 | Observed: N→S rose 0.052 → 0.059 while S recall rose only 0.017 |
| E501 | residual multi-scale CNN | −0.010 (1/5), 2.7× training time | *Likely*: capacity is not the bottleneck (the compact CNN already fits training patients); patient diversity is |
| E601 | [beat, beat − template] | −0.004 (2/5) | Giving back the absolute waveform cancels the relative-only benefit (see §3) |
| E603 | time-stretch augmentation | −0.021 (0/5); S −0.06 | *Likely*: stretching distorts the RR/morphology relation that defines prematurity |

## 2. Supraventricular (S) beats
- **Root cause of the phase-3 S loss** (diagnosed before any Phase-4 experiment):
  - In patient 209, 66 % of S beats come in runs. The local RR mean adapts inside runs (S beats median pre/local 0.90).
  - Template v1 admitted **51 % of 209's S beats** (33 % of 223's), so S beats looked "normal".
- **Fixes and their effect:**
  - rr_v2 (slow baseline excluding the current interval, premature-run counter) and template v2 (current *and* previous
    interval gate, correlation ≥ 0.95) cut template contamination from 1.71 % to 0.84 % (209: 7.3 % → 2.4 %).
  - 209's S recall rose 0.34 → 0.60 (E201).
- **Still failing:**
  - **209 (SVTA runs):** 0.44–0.60 in causal models vs 0.90 non-causal. In long runs no beat has a clear compensatory
    pause and each S beat resembles the previous one. The non-causal model used the *next* interval, which causal
    inputs cannot.
  - **201/202 (atrial fibrillation/flutter episodes):** 0.26–0.41 everywhere. S beats inside irregular rhythms are not
    premature relative to a meaningful baseline, and the AAMI S label in AF context is itself ambiguous.
  - **124 (31 S):** ≤ 0.23 in every model.
- **Solved in the relative-only models:**
  - **118:** 0.00–0.08 → 0.96. Its S beats have the patient's bundle-branch morphology, which in absolute terms looked
    like N training beats.
  - **207:** ≈ 0 → 0.47 (E602) / 0.75 (L602).
- **False S on normal beats (patient 115):**
  - Calls fell from 1,663 (R-C1) → 1,019 (E201) → **39** (E602).
  - 115's normal beats have an unusual absolute shape (sinus rhythm with mild variability). Once the waveform is
    relative to the patient's own template, they look normal.
- **Persistent false S:** in 201/202 (530–640 N→S beats in the relative models) and 215 (463 in E602).

## 3. The central finding and its cost: absolute morphology vs patient-relative morphology
- **The benefit.** Removing the absolute waveform (CNN E602, LR L602) produced the largest patient-level gains of the
  study, replicated in both model families and on 3 fresh CNN seeds:
  - 207 N recall 0.06 → 0.94;
  - 115 N 0.48 → 0.98;
  - 118 S 0.08 → 0.96;
  - 207 S → 0.47–0.75.
  The model learns "how does this beat differ from this person's usual beat", which transfers across people.
- **The cost.** The same change makes **ventricular beats that resemble the patient's own dominant beat** hard to see:
  - 207 V recall 0.84 → 0.13 (bundle-branch patient: V and N beats are both wide);
  - 118 V 0.98 → 0.21;
  - 215 V 0.75 → 0.30;
  - pooled V recall 0.894 → 0.825 (L602 0.751).
- **Hypothesis for future work, not tested:** combine both views with an explicit
  "is the template itself abnormal / wide" signal, or keep a low-weight absolute pathway. E601 (both channels equally)
  did not achieve this.

## 4. F (fusion) beats — not learnable from the development data
- **Concentration:** 373 of 415 development F beats are from patient 208; the other 42 are spread over 9 patients
  (max 14 beats).
- **No CNN learned general fusion morphology.** With 208 held out, every CNN's recall on 208 is 0.00–0.12. When 208
  is in training, F recall on the other patients' 43 beats is 0.16–0.36, with precision ≤ 0.04 (1,100–2,900 F
  predictions per run, mostly on 203, 201/202 and 205; the false-F patients change with the seed).
- **The logistic-regression exception is not usable.** L201 (template v2 + rr_v2) recalled 45 % of 208's F beats
  without seeing 208, but at precision 0.075 (2,478 F predictions). Relative features carry some fusion signal; it is
  not a detector.
- **Conclusion: F is not genuinely learnable from these 22 patients.** External training data with diverse F patients
  will be required. INCART has F in 14 patients, but it is reserved as the external test set; a third database would
  be needed for training.

## 5. Q
- Eight development beats (patients 101, 203, 208). No experiment classified more than one of them correctly in any
  seed; the mean is ≤ 0.04 recall.
- Q stays explicitly unsupported. It is never used for selection and always shown.

## 6. Patients that remain difficult (any model)
| Patient | Problem | Best causal result |
|---|---|---|
| 209 | S in SVTA runs | 0.60 (E201) vs 0.90 non-causal |
| 201/202 | S inside AF/flutter; false S on N; L602 V recall 0.50 | S ≤ 0.41 |
| 207 | Bundle-branch rhythm: N vs V trade-off (absolute vs relative view) | N 0.94 or V 0.84, never both |
| 208 | F concentration; template contamination 15 % even with v2 | F ≈ 0 when held out |
| 203 | Multiform V, noisy: N recall 0.30–0.60, F false alarms | — |
| 230 | N recall dropped with templates (0.96 → 0.64–0.83) | 0.96 non-causal |
| 124 | S ≤ 0.23 | — |

## 7. Methodological caveats
- **Selection bias.** About 25 experiments were compared on the same 22 patients. Expect external results below the
  development estimates.
- **Gate gap.** The gates did not include V recall (Amendment 1).
- **Fold heterogeneity.** Per-fold differences span ±0.1 or more; with 4–5 patients per fold, one patient (209, 207,
  201/202) can decide a fold.
