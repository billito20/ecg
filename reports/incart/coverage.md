# INCART external dataset — coverage and compatibility

**Role:** EXTERNAL EVALUATION ONLY. Never used for training, feature selection, hyper-parameter tuning or model selection.

75 records, 32 patients (patient IDs from the record headers). Header validation failures: none.
Annotations outside the signal (negative sample index, i.e. before the record starts) were excluded from all counts: 7 in 7 records (I04: [(-11, 'N')], I17: [(-17, 'R')], I35: [(-15, 'V')], I44: [(-10, 'V')], I57: [(-8, 'N')], I72: [(-12, 'N')], I74: [(-14, 'N')]).

## Class coverage (MIT-BIH/AAMI mapping of configs/labels.json)

| Class | Beats | Patients with ≥1 | ≥10 | ≥50 | Largest single-patient share |
|---|---:|---:|---:|---:|---:|
| N | 153671 | 32 | 32 | 32 | 6% |
| S | 1960 | 19 | 10 | 4 | 57% |
| V | 20011 | 31 | 28 | 22 | 15% |
| F | 219 | 14 | 6 | 2 | 26% |
| Q | 6 | 4 | 0 | 0 | 33% |

**Symbols outside the MIT-BIH mapping that have a standard AAMI class** (not counted above; the external protocol must decide explicitly whether to include them): `n` supraventricular escape beat → N: 32, `B` bundle branch block beat (unspecified) → N: 1.
Other unmapped symbols: none. Excluded non-beat symbols: {'+': 12}.

## Lead and sampling compatibility

- Lead II present in 75/75 records; units ['mV'].
- INCART is sampled at 257 Hz; the models expect 360 Hz. Resampling: scipy.signal.resample_poly(x, 360, 257); annotation samples scaled by 360/257.
- After resampling + the pipeline's band-pass filter, the largest |sample| within ±150 ms lies a median 5.6 ms from the annotation; per record, a median 88% of beats have it within 10 ms.
- Median beat peak-to-peak amplitude 1.61 mV (MIT-BIH development N beats: 1.96 mV).
- Non-finite samples: 0.
- INCART lead II is a standard limb lead II recorded by a 12-lead Holter; MIT-BIH uses a modified lead II (MLII) with torso electrode placement. Similar axis, not identical: morphology and amplitude can differ.
- Annotation fiducial: Beat annotations were produced automatically and corrected manually; locations are placed in the middle of the QRS from all 12 leads and were NOT manually corrected (README). MIT-BIH annotations mark the R peak. A fiducial-alignment policy must be fixed before any external evaluation.
- Population: 32 patients (17 M, 15 F, 18–80 y) undergoing tests for coronary artery disease; no pacemakers (dataset README). Licence ODC-By 1.0, DOI 10.13026/C2V88N.

## Per-patient counts (N, S, V, F, Q)

| Patient | Records | Age/Sex | N | S | V | F | Q | Extra AAMI symbols |
|---|---|---|---:|---:|---:|---:|---:|---|
| 1 | I01 I02 | 65/F | 4858 | 0 | 573 | 0 | 0 |  |
| 2 | I03 I04 I05 | 59/M | 6114 | 18 | 493 | 26 | 0 |  |
| 3 | I06 I07 | 80/M | 5076 | 113 | 10 | 0 | 0 |  |
| 4 | I08 | 51/F | 1777 | 2 | 351 | 0 | 1 |  |
| 5 | I09 I10 I11 | 68/M | 8625 | 0 | 128 | 0 | 0 | {'n': 32} |
| 6 | I12 I13 I14 | 39/F | 6395 | 1 | 300 | 2 | 0 |  |
| 7 | I15 | 57/M | 2632 | 0 | 3 | 0 | 0 |  |
| 8 | I16 I17 | 64/M | 3165 | 0 | 29 | 0 | 0 |  |
| 9 | I18 I19 | 18/F | 3874 | 0 | 1216 | 56 | 0 | {'B': 1} |
| 10 | I20 I21 I22 | 59/F | 7249 | 407 | 304 | 2 | 0 |  |
| 11 | I23 I24 | 52/M | 4757 | 0 | 19 | 0 | 0 |  |
| 12 | I25 I26 | 66/F | 3203 | 9 | 9 | 0 | 0 |  |
| 13 | I27 I28 | 60/M | 3598 | 0 | 724 | 0 | 0 |  |
| 14 | I29 I30 I31 I32 | 41/F | 6949 | 0 | 2961 | 0 | 2 |  |
| 15 | I33 I34 | 40/M | 2674 | 1127 | 1 | 0 | 0 |  |
| 16 | I35 I36 I37 | 38/F | 8658 | 0 | 1359 | 30 | 0 |  |
| 17 | I38 I39 | 60/F | 3615 | 0 | 858 | 0 | 1 |  |
| 18 | I40 I41 | 66/M | 4192 | 11 | 93 | 0 | 0 |  |
| 19 | I42 I43 | 19/M | 2633 | 0 | 2674 | 11 | 0 |  |
| 20 | I44 I45 I46 | 53/F | 5472 | 9 | 1596 | 3 | 0 |  |
| 21 | I47 I48 | 68/F | 3978 | 3 | 328 | 1 | 0 |  |
| 22 | I49 I50 | 70/M | 5114 | 0 | 31 | 0 | 0 |  |
| 23 | I51 I52 I53 | 56/M | 4731 | 3 | 2051 | 1 | 0 |  |
| 24 | I54 I55 I56 | 74/M | 6160 | 28 | 46 | 0 | 0 |  |
| 25 | I57 I58 | 45/F | 5154 | 3 | 33 | 3 | 2 |  |
| 26 | I59 I60 I61 | 49/F | 5995 | 1 | 81 | 0 | 0 |  |
| 27 | I62 I63 I64 | 58/M | 5187 | 10 | 956 | 23 | 0 |  |
| 28 | I65 I66 I67 | 58/F | 6850 | 11 | 1113 | 5 | 0 |  |
| 29 | I68 I69 | 62/M | 4481 | 3 | 328 | 1 | 0 |  |
| 30 | I70 I71 | 64/M | 3175 | 161 | 0 | 0 | 0 |  |
| 31 | I72 I73 | 73/M | 3765 | 40 | 456 | 0 | 0 |  |
| 32 | I74 I75 | 66/M | 3565 | 0 | 887 | 55 | 0 |  |
