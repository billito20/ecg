# Development-set patient-grouped cross-validation

Development subjects only (train + validation partitions, 22 subjects, 53,111 beats); 5 folds, each subject held out exactly once (`data/splits/cv_folds.json`). **The held-out test set is not used here.** Reference beat locations; uncalibrated scores.

"5-class" values average over all classes present in the reference (N, S, V, F and Q; Q has only 8 beats in the whole development set). "Supported" values (N, S, V, F: classes with >= 50 beats) are supplementary and always shown next to the 5-class values. Q per-class results are listed separately in section 5.

## 1. Pooled out-of-fold results

| Experiment | Model | Inputs | F weight | 5-class macro F1 | 5-class bal. acc. | Supported macro F1 | Supported bal. acc. | Fold macro F1 (mean ± sd) | F1 N | F1 S | F1 V | F1 F | Recall S | Recall V | Recall F |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| lr_waveform+rr | logreg | waveform+rr | 10.00 | 0.327 | 0.442 | 0.409 | 0.553 | 0.363 ± 0.053 | 0.887 | 0.190 | 0.518 | 0.041 | 0.530 | 0.798 | 0.072 |
| lr_waveform | logreg | waveform | 10.00 | 0.254 | 0.360 | 0.317 | 0.450 | 0.281 ± 0.039 | 0.740 | 0.050 | 0.438 | 0.041 | 0.333 | 0.792 | 0.077 |
| lr_rr | logreg | rr | 10.00 | 0.335 | 0.348 | 0.419 | 0.435 | 0.364 ± 0.087 | 0.923 | 0.150 | 0.602 | 0.001 | 0.259 | 0.600 | 0.005 |
| lr_waveform+rr_Fw3 | logreg | waveform+rr | 3.00 | 0.321 | 0.431 | 0.402 | 0.539 | 0.360 ± 0.061 | 0.892 | 0.187 | 0.513 | 0.015 | 0.520 | 0.801 | 0.014 |
| lr_waveform+rr_Fw1 | logreg | waveform+rr | 1.00 | 0.318 | 0.428 | 0.397 | 0.535 | 0.356 ± 0.059 | 0.891 | 0.185 | 0.512 | 0.000 | 0.518 | 0.802 | 0.000 |
| lr_waveform+rr_FwN | logreg | waveform+rr | 0.22 | 0.317 | 0.428 | 0.397 | 0.534 | 0.355 ± 0.059 | 0.892 | 0.185 | 0.509 | 0.000 | 0.517 | 0.801 | 0.000 |
| cnn_waveform+rr | cnn | waveform+rr | 10.00 | 0.308 | 0.427 | 0.385 | 0.533 | 0.357 ± 0.039 | 0.815 | 0.150 | 0.569 | 0.006 | 0.531 | 0.860 | 0.046 |
| cnn_waveform | cnn | waveform | 10.00 | 0.274 | 0.411 | 0.342 | 0.514 | 0.304 ± 0.061 | 0.778 | 0.119 | 0.470 | 0.002 | 0.461 | 0.941 | 0.012 |
| cnn_rr | cnn | rr | 10.00 | 0.344 | 0.358 | 0.429 | 0.447 | 0.384 ± 0.112 | 0.932 | 0.168 | 0.617 | 0.001 | 0.246 | 0.650 | 0.002 |
| cnn_waveform+rr_noamp | cnn | waveform+rr_no_amplitude | 10.00 | 0.342 | 0.451 | 0.428 | 0.563 | 0.375 ± 0.065 | 0.857 | 0.303 | 0.549 | 0.004 | 0.534 | 0.941 | 0.022 |
| cnn_waveform+rr_Fw3 | cnn | waveform+rr | 3.00 | 0.329 | 0.429 | 0.411 | 0.537 | 0.375 ± 0.036 | 0.861 | 0.167 | 0.615 | 0.002 | 0.503 | 0.867 | 0.010 |
| cnn_waveform+rr_Fw1 | cnn | waveform+rr | 1.00 | 0.328 | 0.439 | 0.410 | 0.549 | 0.378 ± 0.026 | 0.874 | 0.188 | 0.577 | 0.001 | 0.528 | 0.875 | 0.002 |
| cnn_waveform+rr_seed1 | cnn | waveform+rr | 10.00 | 0.325 | 0.456 | 0.407 | 0.570 | 0.389 ± 0.057 | 0.872 | 0.170 | 0.571 | 0.014 | 0.562 | 0.910 | 0.029 |
| cnn_waveform+rr_seed2 | cnn | waveform+rr | 10.00 | 0.337 | 0.453 | 0.421 | 0.566 | 0.382 ± 0.064 | 0.891 | 0.243 | 0.545 | 0.005 | 0.514 | 0.931 | 0.010 |

F weight shown for fold 1 (weights are recomputed from each fold's training subjects; N weight ≈ 0.22).

**Seed variation** (CNN waveform+rr, seeds 42/1/2, identical folds and data): macro_f1_5class 0.323 ± 0.014 (range 0.308–0.337); macro_f1_supported 0.404 ± 0.018 (range 0.385–0.421); f1_N 0.859 ± 0.039 (range 0.815–0.891); f1_S 0.188 ± 0.049 (range 0.150–0.243); f1_V 0.562 ± 0.015 (range 0.545–0.571); f1_F 0.008 ± 0.005 (range 0.005–0.014). Differences between CNN variants smaller than this seed spread are not meaningful.

**Paired per-fold comparison** (same held-out patients). Each variant minus the reference; reference = mean of the 3 waveform+rr seeds for CNN variants, lr_waveform+rr for logistic-regression variants. Supported-class (N,S,V,F) macro F1 per fold.

| Variant | Reference | Mean difference | Folds better / 5 | Per-fold differences |
|---|---|---:|---:|---|
| lr_waveform | lr_waveform+rr | -0.119 | 0 | -0.077, -0.161, -0.080, -0.205, -0.071 |
| lr_rr | lr_waveform+rr | -0.010 | 3 | +0.060, +0.060, +0.193, -0.269, -0.096 |
| lr_waveform+rr_Fw3 | lr_waveform+rr | -0.004 | 2 | -0.022, +0.007, -0.004, -0.002, +0.001 |
| lr_waveform+rr_Fw1 | lr_waveform+rr | -0.005 | 2 | -0.024, +0.007, -0.006, -0.002, +0.000 |
| lr_waveform+rr_FwN | lr_waveform+rr | -0.006 | 1 | -0.024, +0.006, -0.006, -0.003, -0.002 |
| cnn_waveform | cnn_waveform+rr (mean of 3 seeds) | -0.103 | 0 | -0.084, -0.075, -0.108, -0.220, -0.028 |
| cnn_rr | cnn_waveform+rr (mean of 3 seeds) | +0.001 | 3 | +0.057, +0.092, +0.241, -0.255, -0.134 |
| cnn_waveform+rr_noamp | cnn_waveform+rr (mean of 3 seeds) | +0.002 | 3 | -0.028, +0.081, +0.015, -0.083, +0.023 |
| cnn_waveform+rr_Fw3 | cnn_waveform+rr (mean of 3 seeds) | -0.002 | 1 | +0.092, -0.024, -0.060, -0.003, -0.015 |
| cnn_waveform+rr_Fw1 | cnn_waveform+rr (mean of 3 seeds) | +0.006 | 2 | +0.100, -0.024, -0.024, -0.029, +0.004 |
| cnn_waveform+rr (mean of 3 seeds) | lr_waveform+rr | +0.017 | 3 | +0.007, -0.002, +0.039, -0.016, +0.058 |

## 2. Variation between patients (per-subject recall, out-of-fold)

Subjects with at least 10 beats of the class. Median [min – max] (number of subjects).

| Experiment | N | S | V | F |
|---|---|---|---|---|
| lr_waveform+rr | 0.92 [0.05 – 1.00] (22) | 0.37 [0.02 – 0.89] (8) | 0.71 [0.25 – 1.00] (15) | 0.09 [0.04 – 0.93] (3) |
| lr_waveform | 0.71 [0.00 – 1.00] (22) | 0.04 [0.00 – 0.60] (8) | 0.82 [0.25 – 1.00] (15) | 0.09 [0.05 – 0.71] (3) |
| lr_rr | 0.97 [0.37 – 1.00] (22) | 0.14 [0.01 – 1.00] (8) | 0.62 [0.09 – 0.98] (15) | 0.00 [0.00 – 0.09] (3) |
| lr_waveform+rr_Fw3 | 0.94 [0.05 – 1.00] (22) | 0.38 [0.02 – 0.89] (8) | 0.74 [0.25 – 1.00] (15) | 0.09 [0.00 – 0.29] (3) |
| lr_waveform+rr_Fw1 | 0.95 [0.05 – 1.00] (22) | 0.38 [0.02 – 0.90] (8) | 0.71 [0.25 – 1.00] (15) | 0.00 [0.00 – 0.00] (3) |
| lr_waveform+rr_FwN | 0.95 [0.05 – 1.00] (22) | 0.38 [0.02 – 0.90] (8) | 0.71 [0.25 – 1.00] (15) | 0.00 [0.00 – 0.00] (3) |
| cnn_waveform+rr | 0.84 [0.05 – 1.00] (22) | 0.42 [0.00 – 0.85] (8) | 0.82 [0.47 – 1.00] (15) | 0.57 [0.00 – 0.73] (3) |
| cnn_waveform | 0.82 [0.00 – 1.00] (22) | 0.27 [0.00 – 0.88] (8) | 0.95 [0.50 – 1.00] (15) | 0.00 [0.00 – 0.29] (3) |
| cnn_rr | 0.99 [0.39 – 1.00] (22) | 0.23 [0.00 – 1.00] (8) | 0.74 [0.16 – 0.99] (15) | 0.00 [0.00 – 0.00] (3) |
| cnn_waveform+rr_noamp | 0.95 [0.05 – 1.00] (22) | 0.25 [0.00 – 0.93] (8) | 0.94 [0.47 – 1.00] (15) | 0.00 [0.00 – 0.73] (3) |
| cnn_waveform+rr_Fw3 | 0.94 [0.05 – 1.00] (22) | 0.35 [0.00 – 0.82] (8) | 0.94 [0.35 – 1.00] (15) | 0.00 [0.00 – 0.14] (3) |
| cnn_waveform+rr_Fw1 | 0.97 [0.02 – 1.00] (22) | 0.31 [0.00 – 0.89] (8) | 0.96 [0.40 – 1.00] (15) | 0.00 [0.00 – 0.00] (3) |
| cnn_waveform+rr_seed1 | 0.94 [0.05 – 1.00] (22) | 0.43 [0.00 – 0.92] (8) | 0.96 [0.33 – 1.00] (15) | 0.18 [0.00 – 0.50] (3) |
| cnn_waveform+rr_seed2 | 0.98 [0.05 – 1.00] (22) | 0.22 [0.00 – 0.91] (8) | 0.94 [0.49 – 1.00] (15) | 0.07 [0.00 – 0.18] (3) |

## 3. Reliance on timing vs waveform (permutation within each held-out fold)

Timing features (or waveform + amplitude features) are shuffled across held-out beats; the trained model is unchanged.

| Experiment | Variant | 5-class macro F1 | Supported macro F1 | Recall N | Recall S | Recall V | Recall F |
|---|---|---:|---:|---:|---:|---:|---:|
| lr_waveform+rr | intact | 0.327 | 0.409 | 0.810 | 0.530 | 0.798 | 0.072 |
| lr_waveform+rr | timing_permuted | 0.258 | 0.323 | 0.739 | 0.114 | 0.597 | 0.053 |
| lr_waveform+rr | waveform_permuted | 0.237 | 0.296 | 0.757 | 0.579 | 0.251 | 0.027 |
| cnn_waveform+rr | intact | 0.308 | 0.385 | 0.696 | 0.531 | 0.860 | 0.046 |
| cnn_waveform+rr | timing_permuted | 0.284 | 0.354 | 0.696 | 0.254 | 0.795 | 0.039 |
| cnn_waveform+rr | waveform_permuted | 0.207 | 0.259 | 0.685 | 0.395 | 0.204 | 0.007 |
| cnn_waveform+rr_noamp | intact | 0.342 | 0.428 | 0.756 | 0.534 | 0.941 | 0.022 |
| cnn_waveform+rr_noamp | timing_permuted | 0.297 | 0.371 | 0.726 | 0.367 | 0.886 | 0.017 |
| cnn_waveform+rr_noamp | waveform_permuted | 0.223 | 0.279 | 0.712 | 0.416 | 0.251 | 0.000 |

## 4. F class audit across folds

Subject 208 holds 373 of the 415 development F beats; when it is held out, the model sees only ~42 F beats from other subjects.

| Experiment | F support | F predicted | F precision | F recall | F recall, subject 208 held out | F recall, other subjects | Largest false-F sources (subject: beats) |
|---|---:|---:|---:|---:|---:|---:|---|
| lr_waveform+rr | 415 | 1041 | 0.029 | 0.072 | 0.040 | 0.349 (n=43) | 116: 177, 201_202: 177, 203: 157 |
| lr_waveform | 415 | 1147 | 0.028 | 0.077 | 0.051 | 0.302 (n=43) | 201_202: 253, 116: 246, 109: 231 |
| lr_rr | 415 | 3868 | 0.001 | 0.005 | 0.000 | 0.047 (n=43) | 215: 2026, 203: 741, 209: 471 |
| lr_waveform+rr_Fw3 | 415 | 379 | 0.016 | 0.014 | 0.000 | 0.140 (n=43) | 201_202: 141, 116: 66, 223: 63 |
| lr_waveform+rr_Fw1 | 415 | 231 | 0.000 | 0.000 | 0.000 | 0.000 (n=43) | 201_202: 136, 116: 49, 203: 20 |
| lr_waveform+rr_FwN | 415 | 154 | 0.000 | 0.000 | 0.000 | 0.000 (n=43) | 201_202: 110, 116: 34, 203: 10 |
| cnn_waveform+rr | 415 | 5438 | 0.003 | 0.046 | 0.003 | 0.419 (n=43) | 122: 2250, 124: 1124, 201_202: 1072 |
| cnn_waveform | 415 | 3634 | 0.001 | 0.012 | 0.000 | 0.116 (n=43) | 122: 1760, 124: 620, 201_202: 422 |
| cnn_rr | 415 | 3420 | 0.000 | 0.002 | 0.000 | 0.023 (n=43) | 215: 1968, 203: 648, 209: 368 |
| cnn_waveform+rr_noamp | 415 | 4692 | 0.002 | 0.022 | 0.000 | 0.209 (n=43) | 122: 2173, 201_202: 898, 207: 697 |
| cnn_waveform+rr_Fw3 | 415 | 3627 | 0.001 | 0.010 | 0.000 | 0.093 (n=43) | 122: 2335, 201_202: 502, 203: 419 |
| cnn_waveform+rr_Fw1 | 415 | 2232 | 0.000 | 0.002 | 0.000 | 0.023 (n=43) | 122: 1692, 203: 279, 201_202: 255 |
| cnn_waveform+rr_seed1 | 415 | 1293 | 0.009 | 0.029 | 0.000 | 0.279 (n=43) | 201_202: 547, 203: 232, 122: 183 |
| cnn_waveform+rr_seed2 | 415 | 1341 | 0.003 | 0.010 | 0.000 | 0.093 (n=43) | 203: 596, 201_202: 485, 124: 141 |

## 5. Q (inadequately supported)

The development set has 8 Q beats (subjects 101, 203, 208). No reliable Q performance can be established; counts are shown so that Q is not hidden.

| Experiment | Q support | Q predicted | Q precision | Q recall | Q F1 |
|---|---:|---:|---:|---:|---:|
| lr_waveform+rr | 8 | 42 | 0.000 | 0.000 | 0.000 |
| lr_waveform | 8 | 46 | 0.000 | 0.000 | 0.000 |
| lr_rr | 8 | 13 | 0.000 | 0.000 | 0.000 |
| lr_waveform+rr_Fw3 | 8 | 41 | 0.000 | 0.000 | 0.000 |
| lr_waveform+rr_Fw1 | 8 | 37 | 0.000 | 0.000 | 0.000 |
| lr_waveform+rr_FwN | 8 | 37 | 0.000 | 0.000 | 0.000 |
| cnn_waveform+rr | 8 | 17 | 0.000 | 0.000 | 0.000 |
| cnn_waveform | 8 | 29 | 0.000 | 0.000 | 0.000 |
| cnn_rr | 8 | 0 | undef. | 0.000 | 0.000 |
| cnn_waveform+rr_noamp | 8 | 21 | 0.000 | 0.000 | 0.000 |
| cnn_waveform+rr_Fw3 | 8 | 27 | 0.000 | 0.000 | 0.000 |
| cnn_waveform+rr_Fw1 | 8 | 13 | 0.000 | 0.000 | 0.000 |
| cnn_waveform+rr_seed1 | 8 | 49 | 0.000 | 0.000 | 0.000 |
| cnn_waveform+rr_seed2 | 8 | 41 | 0.000 | 0.000 | 0.000 |
