# Measured experiment results

These results come from original MIT-BIH v1.0.0 ECG, not synthetic data. This is a single fixed patient-disjoint academic experiment, not clinical validation.

## Split and support

| Partition | Patients | Records | Beats | N | S | V | F | Q |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| test | 9 | 9 | 19592 | 17019 | 1568 | 994 | 11 | 0 |
| validation | 9 | 10 | 22218 | 19808 | 605 | 1784 | 19 | 2 |
| train | 25 | 25 | 58790 | 53176 | 608 | 4222 | 771 | 13 |

Records 201 and 202 share one patient ID. The split is created before beat extraction; patient sets are asserted disjoint. No test information selects the model.

Excluded records: 102: Paced record excluded from entire experiment; 104: Paced record excluded from entire experiment; 107: Paced record excluded from entire experiment; 217: Paced record excluded from entire experiment.

## Validation-only model selection

| Model | Macro F1 (five classes) | Balanced accuracy | Accuracy |
|---|---:|---:|---:|
| ExtraTrees baseline | 0.3702 | 0.3832 | 0.9437 |
| Compact 1D CNN | 0.4326 | 0.4636 | 0.8778 |

Selected model: **cnn**, using validation macro F1 only. CNN ran 16 epochs; best checkpoint epoch 12. CPU training; 15,037 CNN parameters.

## A. Held-out classification at reference locations

Macro F1: **0.2761**. Balanced accuracy: **0.4353**. Accuracy: **0.7386**.

This experiment assumes expert beat locations and is not end-to-end performance.

| Class | Support | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| N | 17019 | 0.9047 | 0.7941 | 0.8458 |
| S | 1568 | 0.0231 | 0.0236 | 0.0234 |
| V | 994 | 0.3536 | 0.9235 | 0.5114 |
| F | 11 | 0.0000 | 0.0000 | 0.0000 |
| Q | 0 | 0.0000 | 0.0000 | 0.0000 |

Held-out representation by class:

| Class | Records with class | Patients with class |
|---|---:|---:|
| N | 9 | 9 |
| S | 5 | 5 |
| V | 7 | 7 |
| F | 2 | 2 |
| Q | 0 | 0 |

Largest reference-location classification confusions (true → predicted): N → V: 1,538; N → S: 1,529; S → N: 1,386; N → F: 422.

Generalization is weak: S recall is 2.36%; V recall is 92.35%, but V precision is only 35.36%. Neither F nor Q has established detection performance. The validation score did not transfer reliably to unseen test patients.

![Reference classification confusion matrices](artifacts/plots/selected_test_reference_confusion.png)

## B. Detected peaks and end-to-end classification

Peak detector: 19,454 matches / 19,592 reference beats and 27,009 detections. Precision **0.7203**, recall **0.9930**, F1 **0.8349** using a permissive ±150 ms tolerance. Median absolute matched timing error: 8.333333333333334 ms.

The detector missed 138 reference beats and added 7,555 spurious peaks. These false detections can distort BPM and cause extra class alerts.

Full end-to-end macro F1: **0.2014**. Balanced recall over all five classes: **0.3412**. Correct class and detected beat as a fraction of reference beats: **0.6941**. Missed beats contribute FN; spurious peaks contribute FP.

| Class | Reference support | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| N | 17019 | 0.8476 | 0.7419 | 0.7912 |
| S | 1568 | 0.0222 | 0.0236 | 0.0229 |
| V | 994 | 0.1076 | 0.9406 | 0.1931 |
| F | 11 | 0.0000 | 0.0000 | 0.0000 |
| Q | 0 | 0.0000 | 0.0000 | 0.0000 |

![End-to-end confusion matrices](artifacts/plots/end_to_end_confusion.png)

Matched-detections-only classification is saved separately in `artifacts/metrics/test_detected_matched_only.json`; it omits detector misses and is not the full pipeline result.

## Interpretation and limitations

- The majority N class can dominate accuracy. Macro F1 and per-class recall expose minority errors; N also includes bundle-branch and escape beats. It does not mean a healthy patient.
- The Q group after paced-record exclusions has very few examples. The five-class task is implemented, but Q performance is not established. Zero-support classes receive zero F1; absent-class recall is undefined in substance even when shown as zero.
- Test classes below 30 beats: F, Q. The threshold is a descriptive flag, not a statistical guarantee.
- Some minority labels are concentrated in only a few patients. One patient-disjoint split does not establish stable generalization or confidence intervals; no independent-beat confidence claim is made.
- The simple causal detector has fixed heuristics and can confuse T waves, noise or wide/low-amplitude QRS complexes. Its detected centers differ from reference centers, changing morphology windows and past-RR features.
- The 250 ms refractory interval limits detection of closely spaced beats. The permissive matching tolerance can overstate timing usefulness; inspect per-record peak results and timing errors.
- No model score calibration or clinical alarm validation was performed. The rate-rule thresholds in the demo are illustrative and independent of ML.
- The dataset contains historical Holter ECG with different lead configurations and noise from future AD8232 hardware. No hardware or PPG transfer claim is supported.
- There is no atrial-fibrillation detector, diagnostic rhythm classifier, noise/lead-off model or prospective clinical validation.

## Portability and cost

CNN checkpoint: 63,941 bytes. Baseline checkpoint: 16,846,580 bytes. Selected-model CPU batch-one median 167.695 ms, p95 182.515 ms on this i7-12700H; preprocessing/detection excluded.

ONNX export status: **verified**.
Compared 128 validation windows; maximum logit error 2.8610229e-06, argmax agreement 1.0000. ONNX size 62,425 bytes.

The exported artifact is the CNN candidate. If the baseline was selected, the ONNX CNN is not the selected final model. ONNX parity is desktop portability, not ESP32-S3 compatibility. MCU operator support, activation/scratch RAM, quantization, firmware, on-device latency and AD8232 validation remain unfinished. See `HARDWARE.md`.

## Saved evidence

Raw and row-normalized matrices, per-class reports, patient/record counts, peak results, per-record test metrics, learning history, model selection, provenance, and preprocessing metadata are saved in `artifacts/`. Exact setup and commands are in `README.md`; execution history and failures are in `PROGRESS.md`.
