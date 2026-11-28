# Phase 6.1 — Per-patient results (P6-R0 → P6-T2)

**Source and definitions.**
- Data: `PHASE6_1_PATIENT_RESULTS.csv`, recomputed from the out-of-fold predictions. Every patient is scored only by
  the fold model that never saw them.
- Values are seed means. "conf." = confirmation seeds 3/4/5 (headline); "sel." = selection seeds 42/1/2.
- **Influence** = paired Δ supported macro F1 with all 22 patients − Δ with the patient left out (leave-one-patient-out,
  seed-averaged). Positive means the patient contributes to P6-T2's gain.
- Patients are ordered by confirmation-seed influence.

| Patient | Fold | N | S | V | F | Influence (conf.) | Influence (sel.) | S recall (conf.) | V recall (conf.) | N→V (conf.) | S recall (sel.) | V recall (sel.) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 208 | 1 | 1585 | 2 | 992 | 372 | +0.0044 | +0.0067 | 1.00 → 0.67 | 0.93 → 0.99 | 0.139 → 0.089 | 1.00 → 1.00 | 0.92 → 0.99 |
| 106 | 3 | 1505 | 0 | 520 | 0 | +0.0025 | +0.0005 | — | 0.65 → 0.75 | 0.003 → 0.007 | — | 0.87 → 0.95 |
| 209 | 4 | 2619 | 383 | 1 | 0 | +0.0024 | +0.0030 | 0.41 → 0.45 | 1.00 → 1.00 | 0.004 → 0.007 | 0.46 → 0.51 | 1.00 → 1.00 |
| 215 | 2 | 3193 | 3 | 164 | 1 | +0.0023 | +0.0048 | 1.00 → 1.00 | 0.32 → 0.81 | 0.001 → 0.001 | 1.00 → 1.00 | 0.30 → 0.67 |
| 109 | 2 | 2490 | 0 | 38 | 2 | +0.0011 | +0.0013 | — | 0.89 → 0.86 | 0.010 → 0.005 | — | 0.91 → 0.89 |
| 116 | 2 | 2300 | 1 | 109 | 0 | +0.0005 | −0.0001 | 1.00 → 1.00 | 0.95 → 0.98 | 0.003 → 0.003 | 1.00 → 1.00 | 0.91 → 0.97 |
| 230 | 1 | 2253 | 0 | 1 | 0 | +0.0005 | −0.0008 | — | 1.00 → 1.00 | 0.272 → 0.276 | — | 1.00 → 1.00 |
| 118 | 1 | 2164 | 96 | 16 | 0 | +0.0004 | +0.0005 | 0.96 → 0.97 | 0.42 → 0.52 | 0.004 → 0.004 | 0.96 → 0.98 | 0.21 → 0.10 |
| 205 | 5 | 2569 | 3 | 71 | 11 | +0.0003 | −0.0000 | 0.89 → 0.89 | 0.85 → 0.91 | 0.001 → 0.000 | 0.78 → 0.78 | 0.99 → 1.00 |
| 112 | 4 | 2535 | 2 | 0 | 0 | +0.0000 | +0.0000 | 0.50 → 0.67 | — | 0.001 → 0.002 | 0.83 → 1.00 | — |
| 122 | 3 | 2474 | 0 | 0 | 0 | +0.0000 | −0.0001 | — | — | 0.000 → 0.001 | — | — |
| 114 | 1 | 1818 | 12 | 43 | 4 | −0.0000 | +0.0001 | 0.53 → 0.56 | 0.98 → 0.98 | 0.002 → 0.003 | 0.58 → 0.69 | 0.98 → 0.98 |
| 115 | 2 | 1951 | 0 | 0 | 0 | −0.0001 | +0.0001 | — | — | 0.001 → 0.002 | — | — |
| 124 | 4 | 1534 | 31 | 47 | 5 | −0.0001 | −0.0003 | 0.05 → 0.06 | 0.97 → 0.98 | 0.000 → 0.001 | 0.06 → 0.06 | 0.96 → 0.99 |
| 101 | 5 | 1858 | 3 | 0 | 0 | −0.0001 | +0.0000 | 1.00 → 1.00 | — | 0.000 → 0.000 | 1.00 → 1.00 | — |
| 220 | 3 | 1952 | 94 | 0 | 0 | −0.0001 | +0.0004 | 0.90 → 0.89 | — | 0.000 → 0.001 | 0.95 → 0.95 | — |
| 207 | 3 | 1542 | 106 | 210 | 0 | −0.0010 | −0.0012 | 0.38 → 0.32 | 0.10 → 0.11 | 0.025 → 0.031 | 0.47 → 0.36 | 0.13 → 0.23 |
| 108 | 3 | 1738 | 4 | 17 | 2 | −0.0012 | −0.0007 | 0.92 → 0.75 | 0.53 → 0.51 | 0.104 → 0.157 | 1.00 → 0.42 | 0.55 → 0.55 |
| 119 | 5 | 1541 | 0 | 444 | 0 | −0.0021 | −0.0020 | — | 1.00 → 1.00 | 0.005 → 0.018 | — | 1.00 → 1.00 |
| 201/202 | 5 | 3692 | 183 | 217 | 3 | −0.0022 | −0.0018 | 0.26 → 0.30 | 0.99 → 0.98 | 0.032 → 0.040 | 0.26 → 0.30 | 0.98 → 0.98 |
| 223 | 2 | 2043 | 73 | 473 | 14 | −0.0026 | −0.0026 | 0.88 → 0.87 | 0.70 → 0.64 | 0.006 → 0.001 | 0.90 → 0.89 | 0.66 → 0.62 |
| 203 | 4 | 2527 | 2 | 444 | 1 | −0.0056 | −0.0073 | 0.00 → 0.00 | 0.98 → 0.98 | 0.201 → 0.299 | 0.00 → 0.00 | 0.95 → 0.98 |

Recalls on fewer than 10 beats (for example the S recall of 208, 108 and 112) are shown for completeness only; they
are not interpretable.

## What the table shows

- **The gain rests on four patients:**
  - **208**: zero V contamination, V recall 0.93 → 0.99, fewer false V;
  - **215**: V recall 0.32 → 0.81, the single largest per-patient change;
  - **106**: V recall 0.65 → 0.75;
  - **209**: S recall 0.41 → 0.45.
  - These are the patients whose templates v2 contaminated, which is the mechanism quarantine targets.
- **It is offset by four others:**
  - **203**: N→V 0.20 → 0.30. Quarantine cut 203's template coverage from 66.5 % to 29.6 % (AF/flutter with
    multiform PVCs); normal beats without a valid template are called V.
  - **223**: V recall 0.70 → 0.64.
  - **119**: N→V 0.005 → 0.018 (bigeminy; coverage 98.2 % → 89.6 %).
  - **201/202**: more false V and S.
- **Same direction on both seed groups.** Every patient with \|influence\| > 0.001 has the same sign in both groups.
  The patient-level pattern is stable across seeds; this is why fresh seeds cannot remove patient-level selection
  bias.
- **No patient with ≥ 10 S or V beats loses more than 0.15 recall** in any seed group. The largest losses are 118 V
  −0.104 (16 beats) and 207 S −0.101 on the selection seeds, and 207 S −0.060 on the confirmation seeds. The G8
  per-patient gate is comfortably met.
- **Unchanged weaknesses** (all seeds, both models):
  - 207 V recall ≈ 0.1 (bundle-branch block and idioventricular rhythm);
  - 124 S recall ≈ 0.06 (junctional S beats inside a nodal rhythm);
  - 203 S recall 0 (2 beats);
  - 230 N→V ≈ 0.27 (pre-excitation: wide normal beats);
  - 201/202 S recall ≈ 0.3 (S beats with aberrant conduction and in AF/flutter);
  - 209 S recall ≈ 0.45 (S beats deep inside SVTA runs; see `phase7/reports/PHASE7_REPORT.md`, D).
