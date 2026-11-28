# F (fusion) class audit

## 1. Label mapping

Only symbol `F` (fusion of ventricular and normal beat) maps to class F: ['F']. Symbol `f` (fusion of paced and normal) maps to Q, as in de Chazal et al. (2004) Table I. This matches the configuration and the unit test `test_exact_aami_mapping`.

## 2. Patient concentration (annotation counts)

| Partition | F annotations | Records with F | Largest record | Its share |
|---|---:|---:|---|---:|
| train | 385 | 7 | 208 | 97% |
| validation | 31 | 4 | 223 | 45% |
| test | 387 | 6 | 213 | 94% |

F is dominated by a single patient on **both** sides of the split: record 208 in training and record 213 in the test set. The effective number of independent F "examples" is about one patient per side, so neither training nor evaluation of F generalization is well supported by MIT-BIH under a patient-disjoint split.

## 3. Preprocessing checks (development beats)

Offset of the largest absolute filtered sample within ±150 ms of the annotation, and peak-to-peak amplitude.

| Group | Beats | Median peak offset (ms) [IQR] | Median peak-to-peak (mV) | Median post-RR (s) | Next beat inside window |
|---|---:|---|---:|---:|---:|
| F, record 208 | 372 | 2.8 [2.8, 11.1] | 2.54 | 0.460 | 50% |
| F, other development records | 43 | 0.0 [0.0, 0.0] | 1.98 | 0.703 | 5% |
| N, record 208 | 1585 | 0.0 [0.0, 0.0] | 1.71 | 0.567 | 2% |
| N, all development records | 47883 | 2.8 [0.0, 2.8] | 1.96 | 0.739 | 3% |
| V, all development records | 3807 | 2.8 [0.0, 8.3] | 2.22 | 0.861 | 8% |

The 256-sample window ends 461 ms after the beat. When the next beat comes sooner, part of it is inside the window (see `f_templates_development.png`: the record-208 F template rises again near +420 ms). The window therefore also carries patient-specific rhythm context, not only the fusion morphology.

All windows are finite. Peaks lie within a few samples of the annotation in every group; record 208's F beats sit slightly later (median 2.8 ms, upper quartile 11.1 ms; 1 sample = 2.8 ms), a small patient-specific difference rather than a preprocessing fault. The same filter and window are applied to every class and record; nothing in preprocessing depends on the label.

## 4. Class weights (training partition)

Uncapped balanced weights: N 0.22, S 10.59, V 2.83, F 22.06, Q 1058.95. Used (cap 10): N 0.22, S 10.00, V 2.83, F 10.00, Q 10.00. Each F beat therefore counts 45× an N beat, and almost all of that weight lands on one patient's beats (208). Lower F weights are compared in the development cross-validation (section 6).

## 5. Selected CNN on the validation partition

F predicted 1096 times for 31 reference F beats (10 correct). False-F sources (record: reference symbol → beats): 207:L → 906, 108:N → 76, 114:N → 49, 223:V → 37, 223:N → 16, 205:V → 1.
Bundle-branch-block beats (`L`, `R`) and normal beats of patients whose QRS looks unlike the training N beats are pushed into F, the class with the largest weight per beat and the least patient diversity. The same pattern appeared on the held-out test set (233, 117, 234, 231 `R`, 214 `L`; see reports/RESULTS.md).

## 6. Lower F weights — development cross-validation (each subject held out once)

| Experiment | F weight | F predicted | F precision | F recall | F recall, 208 held out | 5-class macro F1 | Supported macro F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| lr_waveform+rr | 10.00 | 1041 | 0.029 | 0.072 | 0.040 | 0.327 | 0.409 |
| lr_waveform | 10.00 | 1147 | 0.028 | 0.077 | 0.051 | 0.254 | 0.317 |
| lr_rr | 10.00 | 3868 | 0.001 | 0.005 | 0.000 | 0.335 | 0.419 |
| lr_waveform+rr_Fw3 | 3.00 | 379 | 0.016 | 0.014 | 0.000 | 0.321 | 0.402 |
| lr_waveform+rr_Fw1 | 1.00 | 231 | 0.000 | 0.000 | 0.000 | 0.318 | 0.397 |
| lr_waveform+rr_FwN | 0.22 | 154 | 0.000 | 0.000 | 0.000 | 0.317 | 0.397 |
| cnn_waveform+rr | 10.00 | 5438 | 0.003 | 0.046 | 0.003 | 0.308 | 0.385 |
| cnn_waveform | 10.00 | 3634 | 0.001 | 0.012 | 0.000 | 0.274 | 0.342 |
| cnn_rr | 10.00 | 3420 | 0.000 | 0.002 | 0.000 | 0.344 | 0.429 |
| cnn_waveform+rr_noamp | 10.00 | 4692 | 0.002 | 0.022 | 0.000 | 0.342 | 0.428 |
| cnn_waveform+rr_Fw3 | 3.00 | 3627 | 0.001 | 0.010 | 0.000 | 0.329 | 0.411 |
| cnn_waveform+rr_Fw1 | 1.00 | 2232 | 0.000 | 0.002 | 0.000 | 0.328 | 0.410 |
| cnn_waveform+rr_seed1 | 10.00 | 1293 | 0.009 | 0.029 | 0.000 | 0.325 | 0.407 |
| cnn_waveform+rr_seed2 | 10.00 | 1341 | 0.003 | 0.010 | 0.000 | 0.337 | 0.421 |

Largest false-F source for the reference CNN (waveform+rr) in CV: subject_122 — 2250 of 2474 beats called F (reference classes {'N': 2474}). With timing permuted the model still calls 898 of them F; with waveforms permuted, 567. The false F is driven mainly by this patient's waveform shape (see the record-122 N template in `f_templates_development.png`), i.e. the learned "F" is a patient-specific morphology, not fusion.
