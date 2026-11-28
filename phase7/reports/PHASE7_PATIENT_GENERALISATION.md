# Phase 7 (round 2) — patient-level generalisation

**What can and cannot be learnt from 22 patients.**
- Every result here is out of fold: each patient is scored only by models that never saw that patient. The statistics
  treat the patient as the unit.
- These are still development patients, used for model selection since Phase 2. Nothing here is external validation.
- Per-patient metric: **macro recall over the classes with ≥ 10 beats in that patient** (seed mean). "Better" or
  "worse" means a change of more than 0.01.
- Tables: `phase7/results/round2_per_patient_differences.csv`, `round2_*_comparisons.csv`.

## 1. Spread of per-patient performance (confirmation seeds)

| Model | Supported macro F1 (pooled) [95 % CI] | Per-patient macro recall: median [IQR] | Worst patient |
|---|---:|---:|---:|
| P7-RR: causal RR only | 0.445 [0.372, 0.520] | 0.637 [0.516, 0.929] | 0.361 |
| P7-WF: waveform only | 0.325 [0.248, 0.415] | 0.621 [0.517, 0.825] | 0.047 |
| P7-H0: RR + waveform | 0.430 [0.343, 0.529] | 0.830 [0.596, 0.972] | 0.219 |
| E602: + patient-relative template | 0.485 [0.416, 0.551] | 0.791 [0.679, 0.948] | 0.479 |
| P6-T2: + quarantine | 0.490 [0.417, 0.559] | 0.835 [0.685, 0.955] | 0.459 |
| FB-RR: P6-T2 + RR-only fallback | 0.508 [0.438, 0.577] | 0.836 [0.690, 0.958] | 0.550 |

- **Uncertainty swamps the differences.** The level intervals are about ±0.07 wide, larger than any difference
  between the best four models.
- **Patient-relative models mainly protect the worst patients.** The worst-patient value rises from 0.22 (RR +
  waveform) to 0.46–0.55. The median moves much less.

## 2. Contributions are patient-specific and often opposite in sign

Per-patient differences on the confirmation seeds. Only patients with a change > 0.1 in at least one column are
listed.

| Patient | Waveform added to RR (RR+WF − RR) | Template added (E602 − RR+WF) | Full stack vs RR-only (P6-T2 − RR) |
|---|---:|---:|---:|
| 215 | +0.22 | +0.04 | +0.49 |
| 116 | +0.46 | −0.05 | +0.44 |
| 109 | +0.41 | +0.00 | +0.42 |
| 205 | **+0.54** | −0.14 | +0.41 |
| 124 | +0.12 | +0.13 | +0.26 |
| 114 | +0.28 | −0.06 | +0.23 |
| 201/202 | +0.20 | +0.01 | +0.22 |
| 209 | +0.25 | −0.07 | +0.20 |
| 118 | −0.25 | +0.35 | +0.14 |
| 119 | +0.15 | −0.01 | +0.10 |
| 223 | +0.02 | +0.14 | +0.10 |
| 203 | −0.02 | +0.16 | +0.09 |
| 115 | **−0.51** | **+0.52** | +0.00 |
| 106 | +0.00 | −0.14 | −0.08 |
| 207 | **−0.53** | +0.26 | **−0.29** |
| 230 | +0.00 | **−0.36** | **−0.35** |

Full stack vs RR-only, over all 22 patients: 14 better, 4 worse, 4 unchanged (`round2_secondary_comparisons.csv`).

- **Adding waveform to RR helps 12 patients and hurts 6.** The net effect is not demonstrated: −0.015
  [−0.128, +0.102].
  - It strongly hurts the patients whose *normal* beats look abnormal in absolute terms: 115, 207, 118.
  - It strongly helps the patients whose V or S beats are morphologically distinct but not premature: 205, 116, 109.
- **The patient-relative template** repairs exactly the absolute-morphology failures (115 +0.52, 118 +0.35,
  207 +0.26). It creates new failures where the patient's own normal morphology is bimodal or contaminated (230
  −0.36, 205 and 106 −0.14).
- **With large, opposite patient effects, the pooled mean is fragile.** One or two patients more or fewer could flip
  the sign of most ladder steps. This is the main reason no morphology contribution reaches statistical support.

## 3. How many patients would be needed?

- **Interval half-widths now.** For the ladder steps the patient-bootstrap 95 % half-width is about ±0.11–0.15, and
  for the fallbacks ±0.015–0.03.
- **A rough sample size.** Half-width scales roughly with 1/√(patients) for independent, similarly heterogeneous
  patients. Detecting a waveform contribution of +0.05 would need about (0.11 / 0.05)² × 22 ≈ **100 patients**.
- This is a planning estimate, not a power calculation. The new patients would also need the same lead and class mix.

## 4. Implications

- **No model can be claimed to generalise to new patients.** The evidence is internal, and the per-patient effects
  disagree.
- **Report by patient.** Every future comparison should report per-patient changes and the worst patient, not only
  pooled F1.
- **The next decisive evidence must come from new patients:** the reserved MIT-BIH Supraventricular database (opened
  once under a frozen protocol), or prospectively recorded ESP32 + AD8232 data with independent labels.
