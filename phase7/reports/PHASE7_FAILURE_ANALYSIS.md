# Phase 7 (round 2) — rhythm-context failure analysis

**Method** (pre-registered criteria, `phase7/PREREGISTRATION.md` Amendment 2):
- Every error of P6-T2 on the confirmation seeds 3/4/5 in patients 209, 201/202, 124, 207 and 230 was tagged with
  causal attributes:
  - RR timing against the adaptive baseline (rr_v2) and against a run-resistant reference (`rr_ref`);
  - template validity;
  - correlation with the patient's template;
  - non-N beats among the last 20 admitted template beats;
  - the patient's N-beat QRS width, amplitude, RR and R-peak alignment against the other 21 patients.
- **Enrichment.** Each attribute's share among the errors is compared with its share among correctly handled beats of
  the same class. An attribute counts as an explanation only if it is enriched among the errors.
- **Is rhythm information present?** For each error set, the share that the causal RR-only model (P7-RR) gets right
  is reported.
- Labels are used after the fact only. Tables: `phase7/results/round2_attribution.csv` and `round2_patient_shift.csv`.

## 1. Findings by patient

| Patient | Main error (per seed) | Dominant cause (share among errors vs among correct) | RR-only right on these errors | Classification |
|---|---|---|---:|---|
| **209** (SVTA) | missed S: 209 of 383 | **baseline adapted to the run**: 58 % vs 4 %. Also S beats in the template: 56 % vs 20 %. Premature vs baseline only 30 % vs 93 % | 2 % | **rhythm adaptation** + template contamination by S |
| **201/202** (AF/flutter) | false S: 548 of 3,692 N | N beats premature against the baseline in irregular rhythm: 51 % vs 3 %; morphology normal (94 % vs 89 %) | 6 % | **rhythm irregularity** (AF), not morphology |
| | missed S: 128 of 183 | template invalid 42 % vs 0 %; morphology unlike template 53 % vs 1 %; prematurity not discriminating (95 % vs 83 %) | 8 % | **aberrant morphology** (S beats that look like V) + invalid template |
| | false V: 148 | template invalid 96 % vs 9 % | 21 % | **invalid-template context** (see the template reliability report) |
| **124** (nodal rhythm) | missed S: 29 of 31 | not premature 69 % vs 50 %; morphology like template 100 % vs 100 %; junctional beats inside the template 59 % vs 0 % | 8 % | **indistinguishable by timing and template morphology**; junctional beats enter the template |
| **207** (bundle-branch block, idioventricular rhythm) | missed V: 186 of 210 | template invalid 57 % vs 34 %; V beats look like the template 25 % vs 0 % | 28 % | **morphology similarity** to a contaminated template |
| | missed S: 72 of 106 | none of the template attributes discriminates (template always contaminated) | **100 %** | **morphology overrides informative timing** |
| | false V: 48 | rhythm adaptation 62 % vs 6 %; template invalid 63 % vs 5 % | 67 % | rhythm context + invalid template |
| **230** (intermittent pre-excitation) | false V: 622 of 2,253 N | morphology **unlike** template 65 % vs 6 %; template mostly valid (invalid 22 %) | **99 %** | **bimodal normal morphology**: pre-excited and normally conducted beats alternate |
| | false S: 206 | unlike template 72 % vs 6 % | 86 % | same |

**Patient-level shift and alignment** (N beats vs the other 21 patients' medians, 5th–95th percentile):
- **Rate is the only shift outside the range:** 209 has a fast median rate (pre-RR 0.63 s vs 0.65–1.03 s) and 124 a
  slow one (1.13 s).
- QRS width and amplitude are inside the other patients' range for all five patients. The crude half-maximum width
  measure does not separate 207's bundle-branch morphology.
- **Alignment is not a cause.** The median R-peak offset from the window centre is within ±1 sample (2.8 ms) for every
  patient, and the five weak patients are not unusual.

## 2. What the attribution establishes

1. **Rhythm adaptation is real and causal, but specific to 209-type sustained runs.**
   - 58 % of 209's missed S beats are premature against a run-resistant reference but not against the adaptive
     baseline.
   - The RR-only model also misses them (2 % right), so the existing RR features do *not* carry this information.
   - Round-1 P7-D1 added a run-resistant reference and recovered some of these beats (0.29 → 0.38 of deep-run S beats),
     but created false S in atrial flutter (0.06 → 0.13).
2. **In atrial fibrillation/flutter the S/N distinction is a rhythm problem, not a beat-morphology problem.** False S
   in 201/202 are normal-looking beats with irregular, premature intervals. Beat-level S labels inside AF are close to
   unidentifiable from RR timing.
3. **Morphology can override good timing evidence.**
   - In 207 the RR-only model is right on every one of the S beats that P6-T2 misses (72 per seed).
   - In 230 it is right on 99 % of the 622 false V.
   - **The best morphology model and the RR-only model fail on largely different beats.**
4. **Template contamination remains a cause** in 209 (S beats admitted) and 124 (junctional beats admitted), and in
   207 (V admitted), which quarantine does not remove.
5. **124's junctional S beats** are not separable by any causal feature available here: not premature, and template-like.

## 3. Proposed targeted methods (not trained in round 2; each needs its own pre-registration)

| Problem | Evidence that the needed information exists causally | Proposed method | Main risk |
|---|---|---|---|
| Morphology overriding timing (207 S, 230 false V) | RR-only is right on 99–100 % of these errors | **Reliability-gated combination of P6-T2 and the RR-only model**: a causal gate from template contamination, consistency and the morphology–timing disagreement. A generalisation of FB-RR from "invalid" to "unreliable" | Learning the gate on 22 patients over-fits; it must be fixed or very simple and pre-registered |
| Sustained SVT runs (209) | the run-resistant reference separates 58 % of the misses; RR-only cannot | Run-resistant reference **gated by an irregularity (AF) indicator**, so it does not act in AF | Only if the irregularity indicator separates AF from SVTA in development data. Check that first, as an analysis, before any model |
| AF/flutter false S (201/202) | timing irregularity is the cause | Report a **rhythm-level "irregular rhythm" state** instead of beat-level S during AF; evaluate separately | A design change to the outputs; AAMI beat-level S metrics no longer apply within AF |
| Junctional S (124) | none found | Atrial-activity (P-wave) features from the pre-QRS window | P-wave detection on a single AD8232 lead is unreliable; low priority (31 beats, one patient) |
| Bimodal normal morphology (230) | RR-only right; morphology unlike template | Covered by the gated combination; a multi-cluster template restricted to timing-normal beats is the alternative | The multi-cluster template (P6-T3) previously failed V protection |

**Recommended order:** (1) reliability-gated RR/morphology combination; (2) irregularity check for SVTA vs AF, as
analysis first. No complex rhythm model is justified before (2) shows the irregularity feature separates the two
contexts.

## 4. Limitations

- **Only a few patients.** Each weakness rests on one or two patients; a method that fixes it may simply fit those
  patients.
- **Approximate attributes.** The contamination count treats quarantine bootstrap admissions like ordinary ones; the
  QRS-width measure is crude.
- **Rhythm annotations** come from MIT-BIH and are not available on a device.
- **F was not analysed** (see `PHASE7_DATA_REQUIREMENTS.md`).
