# Phase 9 vs Phase 7 / Phase 8

- **Comparators:** Phase 7/8 rows are **out-of-fold development** estimates on 22 MIT-BIH patients (seeds 3/4/5), read
  from `phase8/results/rounds_C1_C3.json`.
- **Phase 9 rows** are the frozen final package on **new SVDB recordings**.
- **The two are not directly comparable:**
  - different people, leads, sampling rate, annotation convention and class mix;
  - the final package was trained on all 22 development patients, whereas the out-of-fold models each saw 4/5 of them.

| Evaluation | Supported macro F1 | Macro F1 N,S,V | S P / R | V P / R | N→S | N→V | False alarms/h |
|---|---:|---:|---|---|---:|---:|---:|
| Phase 7 FB-RR, MIT-BIH dev OOF, expert beats (seeds 3/4/5) | 0.509 | 0.666 | 0.230 / 0.540 | 0.631 / 0.859 | 0.032 | 0.031 | 352 |
| Phase 8 FB-RR, MIT-BIH dev OOF, detected beats | 0.496 | 0.651 | 0.217 / 0.460 | 0.618 / 0.840 | 0.031 | 0.033 | 395 |
| Phase 8 FB-RR + C3 policy, detected beats | 0.488 | 0.651 | 0.217 / 0.460 | 0.618 / 0.840 | 0.031 | 0.033 | 293 |
| **Phase 9 SVDB, detected (primary)** | 0.745 | 0.745 | 0.640 / 0.550 | 0.692 / 0.763 | 0.039 | 0.014 | 441 |
| Phase 9 SVDB, oracle beats | 0.731 | 0.731 | 0.610 / 0.546 | 0.626 / 0.805 | 0.047 | 0.024 | 507 |
| Phase 9 SVDB, detected + Phase-8 policies | 0.745 | 0.745 | 0.640 / 0.550 | 0.692 / 0.761 | 0.039 | 0.014 | 228 |
| Phase 9 SVDB, all 65 eligible, detected | 0.713 | 0.713 | 0.421 / 0.616 | 0.645 / 0.773 | 0.055 | 0.014 | 430 |

**Prevalence.**
- S is 13.2 % and V 10.9 % of the selected SVDB beats,
  vs 1.9 % and 7.2 % in development.
- Precision rises with prevalence even when the model is no better.
- Applying the SVDB per-class error rates to the development class mix gives S precision **0.195** and V precision
  **0.767** (development, detected: 0.217 and 0.618).

## Reading the comparison

- **S recall** is higher on SVDB (0.550 vs 0.460),
  but still far below 0.80.
- **V recall** is lower on SVDB (0.763 vs 0.840).
  Ventricular protection does not transfer.
- **False alarms** remain in the hundreds per hour in both (441 vs 395). With the Phase-8 policies:
  228 vs 293.
- **Detection:** 99.87 % / 99.76 % on SVDB vs 99.54 % / 99.23 % on development. It transfers.
- **Gates:** no gate was met in Phase 7, Phase 8 or Phase 9. The Phase 9 result is consistent with the development
  conclusion that the targets are unmet. It is now confirmed on new recordings.
