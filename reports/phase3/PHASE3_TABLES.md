# Phase 3 — generalisation experiments (development patients, 5-fold patient-grouped CV)

All numbers are pooled out-of-fold predictions on the 22 MIT-BIH development patients (53,111 beats; identical beats, labels and folds in every row). The frozen MIT-BIH test result is unchanged and was not re-used. INCART was not used for any experiment. Reference beat locations; uncalibrated scores; not a medical device, not validated for real-time use.

Config version phase3-v2. CNN rows: mean ± SD over 3 seeds (42, 1, 2), trained on the CUDA (all CNN rows on the same device). Logistic regression (CPU) is deterministic (one run; SD 0 by construction). "5-class" averages all classes present (Q: 8 beats). "Supported" (N, S, V, F) is supplementary.

## Logistic regression

| Configuration | 5-class macro F1 | 5-class bal. acc. | Supported macro F1 | Supported bal. acc. | Accuracy |
|---|---:|---:|---:|---:|---:|
| Original (zero-phase, +461 ms, post-RR) | 0.327 | 0.442 | 0.409 | 0.553 | 0.798 |
| Original + patient-relative | 0.326 | 0.435 | 0.407 | 0.543 | 0.775 |
| Window +350 ms | 0.319 | 0.447 | 0.398 | 0.559 | 0.747 |
| Window +350 ms, no post-RR | 0.304 | 0.441 | 0.381 | 0.551 | 0.721 |
| Causal (causal filter, +350 ms, no post-RR) | 0.314 | 0.451 | 0.392 | 0.563 | 0.725 |
| Combined: causal + patient-relative | 0.342 | 0.443 | 0.428 | 0.554 | 0.811 |

Per-class precision / recall / F1 (Logistic regression); support N 47,883, S 998, V 3,807, F 415, Q 8:

| Configuration | Class | Precision | Recall | F1 | Predicted |
|---|---|---:|---:|---:|---:|
| Original (zero-phase, +461 ms, post-RR) | N | 0.981 | 0.810 | 0.887 | 39553 |
|  | S | 0.116 | 0.530 | 0.190 | 4559 |
|  | V | 0.384 | 0.798 | 0.518 | 7916 |
|  | F | 0.029 | 0.072 | 0.041 | 1041 |
|  | Q | 0.000 | 0.000 | 0.000 | 42 |
| Original + patient-relative | N | 0.981 | 0.791 | 0.876 | 38601 |
|  | S | 0.070 | 0.396 | 0.119 | 5660 |
|  | V | 0.351 | 0.726 | 0.473 | 7878 |
|  | F | 0.117 | 0.260 | 0.161 | 927 |
|  | Q | 0.000 | 0.000 | 0.000 | 45 |
| Window +350 ms | N | 0.978 | 0.754 | 0.852 | 36916 |
|  | S | 0.066 | 0.433 | 0.115 | 6504 |
|  | V | 0.429 | 0.791 | 0.556 | 7028 |
|  | F | 0.041 | 0.258 | 0.070 | 2637 |
|  | Q | 0.000 | 0.000 | 0.000 | 26 |
| Window +350 ms, no post-RR | N | 0.977 | 0.728 | 0.834 | 35695 |
|  | S | 0.060 | 0.411 | 0.105 | 6829 |
|  | V | 0.382 | 0.760 | 0.508 | 7574 |
|  | F | 0.043 | 0.306 | 0.075 | 2986 |
|  | Q | 0.000 | 0.000 | 0.000 | 27 |
| Causal (causal filter, +350 ms, no post-RR) | N | 0.978 | 0.732 | 0.837 | 35830 |
|  | S | 0.083 | 0.439 | 0.139 | 5306 |
|  | V | 0.424 | 0.769 | 0.546 | 6913 |
|  | F | 0.026 | 0.313 | 0.048 | 5024 |
|  | Q | 0.000 | 0.000 | 0.000 | 38 |
| Combined: causal + patient-relative | N | 0.984 | 0.828 | 0.900 | 40296 |
|  | S | 0.086 | 0.441 | 0.144 | 5131 |
|  | V | 0.482 | 0.766 | 0.591 | 6051 |
|  | F | 0.049 | 0.181 | 0.077 | 1539 |
|  | Q | 0.000 | 0.000 | 0.000 | 94 |

Paired per-fold differences (Logistic regression; supported macro F1, same held-out patients; CNN seed-averaged per fold):

| Change | Compared with | Mean Δ | Folds better | Per-fold Δ | Δ 5-class macro F1 (pooled) |
|---|---|---:|---:|---|---:|
| Patient-relative features (non-causal inputs) | Original (zero-phase, +461 ms, post-RR) | -0.009 | 3/5 | +0.046, -0.003, +0.004, -0.132, +0.039 | -0.002 |
| Shorter window (+461 → +350 ms) | Original (zero-phase, +461 ms, post-RR) | +0.002 | 1/5 | +0.106, -0.039, -0.007, -0.009, -0.039 | -0.009 |
| Remove post-RR (next-beat timing) | Window +350 ms | -0.020 | 0/5 | -0.014, -0.062, -0.011, -0.012, -0.002 | -0.014 |
| Causal filter instead of zero-phase | Window +350 ms, no post-RR | +0.012 | 3/5 | +0.082, -0.035, +0.002, +0.017, -0.006 | +0.010 |
| All causal changes together | Original (zero-phase, +461 ms, post-RR) | -0.006 | 1/5 | +0.174, -0.137, -0.016, -0.003, -0.048 | -0.013 |
| Patient-relative features (causal inputs) | Causal (causal filter, +350 ms, no post-RR) | +0.021 | 3/5 | -0.052, +0.144, +0.060, -0.171, +0.123 | +0.028 |
| Combined vs original | Original (zero-phase, +461 ms, post-RR) | +0.015 | 4/5 | +0.122, +0.008, +0.044, -0.174, +0.075 | +0.015 |

## Compact CNN

| Configuration | 5-class macro F1 | 5-class bal. acc. | Supported macro F1 | Supported bal. acc. | Accuracy |
|---|---:|---:|---:|---:|---:|
| Original (zero-phase, +461 ms, post-RR) | 0.328 ± 0.019 | 0.452 ± 0.009 | 0.410 ± 0.023 | 0.564 ± 0.011 | 0.778 ± 0.048 |
| Original + patient-relative | 0.363 ± 0.023 | 0.443 ± 0.013 | 0.454 ± 0.029 | 0.553 ± 0.016 | 0.863 ± 0.020 |
| Window +350 ms | 0.324 ± 0.024 | 0.430 ± 0.012 | 0.405 ± 0.030 | 0.537 ± 0.015 | 0.778 ± 0.061 |
| Window +350 ms, no post-RR | 0.310 ± 0.005 | 0.423 ± 0.018 | 0.388 ± 0.006 | 0.529 ± 0.022 | 0.768 ± 0.005 |
| Causal (causal filter, +350 ms, no post-RR) | 0.305 ± 0.011 | 0.415 ± 0.016 | 0.382 ± 0.013 | 0.519 ± 0.020 | 0.758 ± 0.029 |
| Combined: causal + patient-relative | 0.350 ± 0.008 | 0.445 ± 0.015 | 0.429 ± 0.005 | 0.546 ± 0.009 | 0.827 ± 0.003 |

Per-class precision / recall / F1 (Compact CNN); support N 47,883, S 998, V 3,807, F 415, Q 8:

| Configuration | Class | Precision | Recall | F1 | Predicted |
|---|---|---:|---:|---:|---:|
| Original (zero-phase, +461 ms, post-RR) | N | 0.986 ± 0.002 | 0.779 ± 0.055 | 0.870 ± 0.035 | 37828 ± 2719 |
|  | S | 0.133 ± 0.041 | 0.545 ± 0.026 | 0.212 ± 0.053 | 4352 ± 1344 |
|  | V | 0.393 ± 0.030 | 0.910 ± 0.021 | 0.549 ± 0.027 | 8849 ± 785 |
|  | F | 0.006 ± 0.005 | 0.023 ± 0.013 | 0.009 ± 0.007 | 2038 ± 916 |
|  | Q | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 45 ± 19 |
| Original + patient-relative | N | 0.987 ± 0.003 | 0.878 ± 0.020 | 0.929 ± 0.012 | 42583 ± 881 |
|  | S | 0.145 ± 0.005 | 0.408 ± 0.035 | 0.214 ± 0.009 | 2806 ± 181 |
|  | V | 0.516 ± 0.130 | 0.895 ± 0.033 | 0.649 ± 0.107 | 6844 ± 1406 |
|  | F | 0.018 ± 0.007 | 0.031 ± 0.011 | 0.022 ± 0.006 | 856 ± 644 |
|  | Q | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 22 ± 7 |
| Window +350 ms | N | 0.982 ± 0.002 | 0.784 ± 0.069 | 0.871 ± 0.042 | 38248 ± 3375 |
|  | S | 0.123 ± 0.029 | 0.447 ± 0.038 | 0.190 ± 0.032 | 3824 ± 1216 |
|  | V | 0.398 ± 0.081 | 0.871 ± 0.016 | 0.543 ± 0.076 | 8550 ± 1583 |
|  | F | 0.011 ± 0.007 | 0.047 ± 0.017 | 0.016 ± 0.007 | 2439 ± 1576 |
|  | Q | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 50 ± 18 |
| Window +350 ms, no post-RR | N | 0.981 ± 0.003 | 0.773 ± 0.006 | 0.864 ± 0.003 | 37709 ± 349 |
|  | S | 0.119 ± 0.028 | 0.424 ± 0.091 | 0.186 ± 0.041 | 3589 ± 741 |
|  | V | 0.337 ± 0.019 | 0.879 ± 0.030 | 0.487 ± 0.016 | 9963 ± 920 |
|  | F | 0.009 ± 0.001 | 0.040 ± 0.014 | 0.015 ± 0.002 | 1828 ± 463 |
|  | Q | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 22 ± 2 |
| Causal (causal filter, +350 ms, no post-RR) | N | 0.979 ± 0.003 | 0.762 ± 0.033 | 0.857 ± 0.020 | 37258 ± 1694 |
|  | S | 0.109 ± 0.026 | 0.421 ± 0.054 | 0.172 ± 0.036 | 3951 ± 609 |
|  | V | 0.345 ± 0.034 | 0.874 ± 0.044 | 0.493 ± 0.029 | 9744 ± 1363 |
|  | F | 0.003 ± 0.000 | 0.017 ± 0.010 | 0.005 ± 0.001 | 2126 ± 995 |
|  | Q | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 32 ± 11 |
| Combined: causal + patient-relative | N | 0.986 ± 0.002 | 0.837 ± 0.003 | 0.906 ± 0.002 | 40652 ± 177 |
|  | S | 0.096 ± 0.009 | 0.360 ± 0.018 | 0.151 ± 0.010 | 3779 ± 501 |
|  | V | 0.474 ± 0.007 | 0.900 ± 0.022 | 0.621 ± 0.007 | 7234 ± 234 |
|  | F | 0.027 ± 0.012 | 0.086 ± 0.044 | 0.040 ± 0.018 | 1439 ± 707 |
|  | Q | 0.026 ± 0.044 | 0.042 ± 0.072 | 0.032 ± 0.055 | 8 ± 5 |

Paired per-fold differences (Compact CNN; supported macro F1, same held-out patients; CNN seed-averaged per fold):

| Change | Compared with | Mean Δ | Folds better | Per-fold Δ | Δ 5-class macro F1 (pooled) |
|---|---|---:|---:|---|---:|
| Patient-relative features (non-causal inputs) | Original (zero-phase, +461 ms, post-RR) | +0.037 | 4/5 | +0.067, +0.097, +0.050, -0.066, +0.036 | +0.035 |
| Shorter window (+461 → +350 ms) | Original (zero-phase, +461 ms, post-RR) | -0.024 | 1/5 | -0.011, +0.007, -0.024, -0.081, -0.010 | -0.004 |
| Remove post-RR (next-beat timing) | Window +350 ms | -0.013 | 2/5 | -0.001, -0.079, +0.017, -0.012, +0.011 | -0.014 |
| Causal filter instead of zero-phase | Window +350 ms, no post-RR | +0.005 | 4/5 | +0.000, +0.006, +0.011, +0.013, -0.003 | -0.005 |
| All causal changes together | Original (zero-phase, +461 ms, post-RR) | -0.031 | 1/5 | -0.012, -0.066, +0.003, -0.080, -0.002 | -0.023 |
| Patient-relative features (causal inputs) | Causal (causal filter, +350 ms, no post-RR) | +0.068 | 5/5 | +0.044, +0.130, +0.062, +0.040, +0.062 | +0.044 |
| Combined vs original | Original (zero-phase, +461 ms, post-RR) | +0.036 | 4/5 | +0.032, +0.065, +0.065, -0.040, +0.060 | +0.022 |

## Device effect (original configuration, CNN, same seeds/folds/data)

| Device | 5-class macro F1 | Supported macro F1 | Supported bal. acc. | F1 S | F1 V |
|---|---:|---:|---:|---:|---:|
| CPU (phase 2, deterministic) | 0.323 ± 0.014 | 0.404 ± 0.018 | 0.557 ± 0.020 | 0.188 ± 0.049 | 0.562 ± 0.015 |
| GPU (phase 3) | 0.328 ± 0.019 | 0.410 ± 0.023 | 0.564 ± 0.011 | 0.212 ± 0.053 | 0.549 ± 0.027 |

Paired per-fold difference GPU − CPU (supported macro F1, seed-averaged): -0.005 (-0.012, +0.002, +0.008, -0.025, -0.000). All CNN comparisons above use GPU runs only.

## Per-patient results (out-of-fold, CNN seed-averaged)

Recall per patient for classes with ≥ 10 beats in that patient; class counts in brackets.

| Patient | N | S | V | F | Q | N recall: original / +PR / combined | S recall: original / +PR / combined | V recall: original / +PR / combined | macro F1: original / combined |
|---|---:|---:|---:|---:|---:|---|---|---|---|
| 101 | 1858 | 3 | 0 | 0 | 2 | 1.00 / 0.99 / 1.00 | n/a / n/a / n/a | n/a / n/a / n/a | 0.56 / 0.65 |
| 106 | 1505 | 0 | 520 | 0 | 0 | 0.99 / 1.00 / 1.00 | n/a / n/a / n/a | 0.93 / 0.94 / 0.94 | 0.98 / 0.98 |
| 108 | 1738 | 4 | 17 | 2 | 0 | 0.53 / 0.65 / 0.67 | n/a / n/a / n/a | 0.47 / 0.55 / 0.55 | 0.22 / 0.24 |
| 109 | 2490 | 0 | 38 | 2 | 0 | 0.59 / 0.83 / 0.95 | n/a / n/a / n/a | 0.89 / 0.95 / 0.93 | 0.27 / 0.51 |
| 112 | 2535 | 2 | 0 | 0 | 0 | 1.00 / 0.70 / 0.93 | n/a / n/a / n/a | n/a / n/a / n/a | 0.83 / 0.52 |
| 114 | 1818 | 12 | 43 | 4 | 0 | 0.87 / 0.90 / 0.96 | 0.56 / 0.86 / 0.56 | 0.99 / 0.99 / 1.00 | 0.48 / 0.54 |
| 115 | 1951 | 0 | 0 | 0 | 0 | 0.61 / 1.00 / 0.15 | n/a / n/a / n/a | n/a / n/a / n/a | 0.76 / 0.25 |
| 116 | 2300 | 1 | 109 | 0 | 0 | 0.93 / 0.99 / 0.98 | n/a / n/a / n/a | 0.99 / 0.94 / 0.98 | 0.65 / 0.68 |
| 118 | 2164 | 96 | 16 | 0 | 0 | 0.29 / 0.92 / 0.64 | 0.00 / 0.00 / 0.00 | 0.88 / 0.88 / 1.00 | 0.14 / 0.27 |
| 119 | 1541 | 0 | 444 | 0 | 0 | 1.00 / 1.00 / 0.99 | n/a / n/a / n/a | 1.00 / 1.00 / 1.00 | 1.00 / 1.00 |
| 122 | 2474 | 0 | 0 | 0 | 0 | 0.84 / 1.00 / 1.00 | n/a / n/a / n/a | n/a / n/a / n/a | 0.91 / 1.00 |
| 124 | 1534 | 31 | 47 | 5 | 0 | 0.88 / 1.00 / 1.00 | 0.03 / 0.06 / 0.09 | 0.77 / 0.89 / 0.86 | 0.49 / 0.50 |
| 201_202 | 3692 | 183 | 217 | 3 | 0 | 0.67 / 0.87 / 0.89 | 0.41 / 0.40 / 0.39 | 1.00 / 1.00 / 1.00 | 0.45 / 0.51 |
| 203 | 2527 | 2 | 444 | 1 | 4 | 0.37 / 0.75 / 0.51 | n/a / n/a / n/a | 0.93 / 0.87 / 0.90 | 0.20 / 0.29 |
| 205 | 2569 | 3 | 71 | 11 | 0 | 0.94 / 1.00 / 1.00 | n/a / n/a / n/a | 0.99 / 0.99 / 0.92 | 0.60 / 0.78 |
| 207 | 1542 | 106 | 210 | 0 | 0 | 0.05 / 0.29 / 0.05 | 0.00 / 0.01 / 0.06 | 0.88 / 0.63 / 0.88 | 0.10 / 0.13 |
| 208 | 1585 | 2 | 992 | 372 | 2 | 0.96 / 0.77 / 0.68 | n/a / n/a / n/a | 1.00 / 1.00 / 1.00 | 0.37 / 0.35 |
| 209 | 2619 | 383 | 1 | 0 | 0 | 0.92 / 0.99 / 0.99 | 0.90 / 0.47 / 0.34 | n/a / n/a / n/a | 0.80 / 0.67 |
| 215 | 3193 | 3 | 164 | 1 | 0 | 0.79 / 0.83 / 0.98 | n/a / n/a / n/a | 0.39 / 0.66 / 0.53 | 0.35 / 0.43 |
| 220 | 1952 | 94 | 0 | 0 | 0 | 1.00 / 1.00 / 1.00 | 0.88 / 0.79 / 0.67 | n/a / n/a / n/a | 0.95 / 0.89 |
| 223 | 2043 | 73 | 473 | 14 | 0 | 0.99 / 0.98 / 0.97 | 0.29 / 0.69 / 0.93 | 0.74 / 0.68 / 0.62 | 0.58 / 0.58 |
| 230 | 2253 | 0 | 1 | 0 | 0 | 0.96 / 0.78 / 0.75 | n/a / n/a / n/a | n/a / n/a / n/a | 0.52 / 0.43 |

## Unsupported classes

- **F**: 415 development beats, 373 from one patient (208). F results below are reported but cannot establish fusion-beat detection.
- **Q**: 8 development beats. No Q performance can be established.

| Model | Configuration | F precision | F recall | F predicted | Q recall | Q predicted |
|---|---|---:|---:|---:|---:|---:|
| logreg | Original (zero-phase, +461 ms, post-RR) | 0.029 | 0.072 | 1041 | 0.000 | 42 |
| logreg | Original + patient-relative | 0.117 | 0.260 | 927 | 0.000 | 45 |
| logreg | Window +350 ms | 0.041 | 0.258 | 2637 | 0.000 | 26 |
| logreg | Window +350 ms, no post-RR | 0.043 | 0.306 | 2986 | 0.000 | 27 |
| logreg | Causal (causal filter, +350 ms, no post-RR) | 0.026 | 0.313 | 5024 | 0.000 | 38 |
| logreg | Combined: causal + patient-relative | 0.049 | 0.181 | 1539 | 0.000 | 94 |
| cnn | Original (zero-phase, +461 ms, post-RR) | 0.006 ± 0.005 | 0.023 ± 0.013 | 2038 ± 916 | 0.000 ± 0.000 | 45 ± 19 |
| cnn | Original + patient-relative | 0.018 ± 0.007 | 0.031 ± 0.011 | 856 ± 644 | 0.000 ± 0.000 | 22 ± 7 |
| cnn | Window +350 ms | 0.011 ± 0.007 | 0.047 ± 0.017 | 2439 ± 1576 | 0.000 ± 0.000 | 50 ± 18 |
| cnn | Window +350 ms, no post-RR | 0.009 ± 0.001 | 0.040 ± 0.014 | 1828 ± 463 | 0.000 ± 0.000 | 22 ± 2 |
| cnn | Causal (causal filter, +350 ms, no post-RR) | 0.003 ± 0.000 | 0.017 ± 0.010 | 2126 ± 995 | 0.000 ± 0.000 | 32 ± 11 |
| cnn | Combined: causal + patient-relative | 0.027 ± 0.012 | 0.086 ± 0.044 | 1439 ± 707 | 0.042 ± 0.072 | 8 ± 5 |

## INCART external dataset (coverage only; no model evaluated)

75 records from 32 patients. Details: [incart/coverage.md](../incart/coverage.md).

| Class | Beats | Patients ≥1 | ≥10 | ≥50 | Largest single-patient share |
|---|---:|---:|---:|---:|---:|
| N | 153671 | 32 | 32 | 32 | 6% |
| S | 1960 | 19 | 10 | 4 | 57% |
| V | 20011 | 31 | 28 | 22 | 15% |
| F | 219 | 14 | 6 | 2 | 26% |
| Q | 6 | 4 | 0 | 0 | 33% |

