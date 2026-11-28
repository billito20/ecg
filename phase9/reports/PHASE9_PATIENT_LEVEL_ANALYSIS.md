# Phase 9 — recording-level (patient-level) analysis

One row per selected SVDB recording (primary: detected beats, ECG1). "Patient" means "recording". Identity is not
documented, so each row is presumed to be a different person, not verified.
- **Classes:** class metrics are shown only where the recording has ≥ 10 reference beats of that class (Amendment 1.3);
  "—" means not evaluable.
- **Source:** `results/PHASE9_PATIENT_LEVEL_METRICS.csv`.

| Rec. | N | S | V | Det. Se | Det. +P | Macro F1 | S P / R | V P / R | Oracle S R | Oracle V R | False alarms/h | Template path | Gain clamp active |
|---|---:|---:|---:|---:|---:|---:|---|---|---:|---:|---:|---:|---:|
| 892 | 1,740 | 523 | 577 | 0.9982 | 0.9996 | 0.76 | 0.77 / 0.56 | 0.69 / 0.72 | 0.52 | 0.80 | 389 | 70 % | 37 % |
| 854 | 1,789 | 460 | 477 | 0.9974 | 0.9909 | 0.70 | 0.57 / 0.49 | 0.64 / 0.75 | 0.32 | 0.85 | 635 | 58 % | 0 % |
| 881 | 1,323 | 627 | 307 | 0.9947 | 0.9991 | 0.49 | 0.48 / 0.07 | 0.36 / 0.79 | 0.15 | 0.90 | 545 | 52 % | 0 % |
| 870 | 1,784 | 454 | 438 | 0.9955 | 1.0000 | 0.79 | 0.70 / 0.68 | 0.75 / 0.70 | 0.53 | 0.79 | 256 | 88 % | 38 % |
| 868 | 2,550 | 227 | 555 | 0.9988 | 0.9997 | 0.42 | 0.22 / 0.51 | 0.49 / 0.06 | 0.65 | 0.11 | 695 | 96 % | 99 % |
| 860 | 1,671 | 17 | 727 | 1.0000 | 0.9679 | 0.58 | — / 0.00 | 0.98 / 1.00 | 0.12 | 1.00 | 1523 | 11 % | 94 % |
| 822 | 1,672 | 658 | 1 | 1.0000 | 0.9991 | 0.46 | 0.63 / 0.04 | — / — | 0.08 | — | 40 | 99 % | 99 % |
| 869 | 1,504 | 632 | 22 | 1.0000 | 1.0000 | 0.65 | 0.96 / 0.66 | 0.16 / 0.36 | 0.69 | 0.36 | 6 | 93 % | 25 % |
| 821 | 2,478 | 614 | 36 | 0.9997 | 0.9997 | 0.84 | 0.82 / 0.98 | 0.77 / 0.56 | 0.93 | 0.72 | 260 | 100 % | 100 % |
| 866 | 2,049 | 167 | 447 | 0.9989 | 0.9977 | 0.61 | 0.27 / 0.40 | 0.52 / 0.87 | 0.38 | 0.82 | 1038 | 42 % | 0 % |
| 861 | 1,873 | 569 | 27 | 0.9988 | 0.9996 | 0.62 | 0.86 / 0.65 | 0.10 / 0.96 | 0.66 | 0.26 | 395 | 89 % | 77 % |
| 879 | 1,470 | 48 | 542 | 1.0000 | 1.0000 | 0.78 | 0.68 / 0.27 | 0.94 / 1.00 | 0.54 | 0.99 | 52 | 46 % | 0 % |
| 863 | 2,559 | 321 | 240 | 1.0000 | 1.0000 | 0.94 | 0.79 / 0.97 | 0.98 / 0.99 | 0.91 | 1.00 | 349 | 99 % | 0 % |
| 859 | 3,003 | 69 | 464 | 0.9941 | 0.9997 | 0.67 | 0.09 / 0.57 | 0.98 / 0.89 | 0.90 | 0.93 | 797 | 99 % | 99 % |
| 855 | 2,033 | 225 | 276 | 1.0000 | 1.0000 | 0.77 | 0.50 / 0.60 | 0.79 / 0.86 | 0.33 | 0.96 | 439 | 90 % | 11 % |
| 891 | 2,119 | 277 | 207 | 1.0000 | 1.0000 | 0.81 | 0.91 / 0.67 | 0.59 / 0.87 | 0.84 | 0.96 | 236 | 99 % | 99 % |
| 885 | 1,504 | 399 | 54 | 0.9990 | 0.9954 | 0.78 | 0.94 / 0.60 | 0.53 / 0.93 | 0.60 | 0.93 | 64 | 87 % | 0 % |
| 823 | 2,476 | 382 | 0 | 1.0000 | 1.0000 | 0.88 | 0.88 / 0.72 | — / — | 0.82 | — | 72 | 100 % | 0 % |
| 880 | 3,101 | 240 | 141 | 1.0000 | 1.0000 | 0.57 | 0.54 / 0.60 | 0.95 / 0.13 | 0.63 | 0.29 | 881 | 100 % | 100 % |
| 841 | 1,489 | 106 | 254 | 1.0000 | 1.0000 | 0.68 | 0.24 / 0.32 | 0.74 / 0.85 | 0.28 | 0.85 | 150 | 67 % | 94 % |

## Record-equal summary (each recording weighted equally)

| Metric | Mean [95 % CI, record bootstrap] | Median | Worst | Recordings evaluable |
|---|---|---:|---:|---:|
| Macro F1 (classes ≥ 10 beats) | 0.690 [0.624, 0.750] | 0.691 | 0.415 | 20 |
| N recall | 0.893 [0.850, 0.931] | 0.910 | 0.592 | 20 |
| S recall | 0.519 [0.400, 0.628] | 0.580 | 0.000 | 20 |
| V recall | 0.738 [0.602, 0.852] | 0.856 | 0.056 | 18 |
| S precision | 0.624 [0.513, 0.741] | 0.684 | 0.092 | 19 |
| V precision | 0.666 [0.537, 0.781] | 0.718 | 0.102 | 18 |
| S F1 | 0.511 [0.393, 0.629] | 0.557 | 0.000 | 20 |
| V F1 | 0.641 [0.511, 0.761] | 0.696 | 0.100 | 18 |
| False alarms per hour | 441 [281, 626] | 369 | 1523 | 20 |
| Detector sensitivity | 0.999 [0.998, 0.999] | 1.000 | 0.994 | 20 |
| Detector +P | 0.997 [0.994, 1.000] | 1.000 | 0.968 | 20 |

## What the table shows

- **Pooled numbers hide large between-recording differences.** The record-equal macro F1 (0.690) is below the pooled value (0.745).
- **Worst V recall:** 868 (0.06 on 555 V), 880 (0.13 on 141 V), 869 (0.36 on 22 V), 821 (0.56 on 36 V).
  Oracle beat positions do not rescue them (oracle V recall: 868 0.11, 880 0.29, 869 0.36, 821 0.72), so they are mainly classification errors, not detection errors.
- **Worst S recall:** 860 (0.00 on 17 S), 822 (0.04 on 658 S), 881 (0.07 on 627 S), 879 (0.27 on 48 S).
- **False alarms range** from 6 to 1523 per hour. Some of the worst run mostly on the RR-only fallback
  (860, 866). Others run almost entirely on the template path (859, 880). See the failure analysis.
- **Gates met per recording:** V recall ≥ 0.90 in 5 of 18 recordings with ≥ 10 V; S recall ≥ 0.80 in 2 of 20 with ≥ 10 S.

## Signal characteristics per recording (label-free)

| Rec. | ECG1 QRS polarity | ECG1 median-beat peak-to-peak (mV) | ECG2 QRS polarity | ECG2 ptp (mV) | Median RR (ms) | Detector timing offset (ms) |
|---|---|---:|---|---:|---:|---:|
| 892 | + | 3.00 | + | 1.20 | 642 | +19.4 |
| 854 | + | 2.35 | - | 3.31 | 658 | +11.1 |
| 881 | + | 2.37 | - | 1.64 | 775 | +19.4 |
| 870 | + | 2.89 | - | 1.17 | 656 | +22.2 |
| 868 | + | 4.32 | - | 2.15 | 544 | +25.0 |
| 860 | - | 0.90 | - | 1.46 | 758 | +2.8 |
| 822 | + | 0.91 | - | 0.82 | 750 | +16.7 |
| 869 | + | 2.95 | + | 0.87 | 914 | +22.2 |
| 821 | - | 0.67 | + | 0.97 | 578 | +16.7 |
| 866 | - | 1.19 | - | 1.12 | 733 | -8.3 |
| 861 | + | 4.65 | - | 3.00 | 725 | +16.7 |
| 879 | - | 2.62 | - | 2.16 | 883 | +8.3 |
| 863 | + | 2.10 | - | 0.92 | 581 | +19.4 |
| 859 | + | 3.23 | - | 1.97 | 500 | +19.4 |
| 855 | + | 1.27 | - | 0.83 | 719 | +11.1 |
| 891 | + | 3.03 | - | 1.48 | 694 | +22.2 |
| 885 | + | 2.20 | - | 2.36 | 936 | +16.7 |
| 823 | + | 1.95 | + | 1.79 | 650 | +19.4 |
| 880 | + | 4.72 | - | 3.81 | 522 | +30.6 |
| 841 | - | 1.12 | - | 2.82 | 1022 | +2.8 |

- **ECG1 polarity:** negative-dominant QRS in 5 recordings (860, 821, 866, 879, 841). ECG2 is mostly negative-dominant.
  The model expects an MLII-like upright QRS.
- **The training reference range is 1.22–3.11 mV.** 4 recordings exceed it
  on ECG1, and the gain clamp then rescales their template-path inputs.
