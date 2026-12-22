# Smart ECG Monitoring and Arrhythmia Detection System — ECG beat-classification ML pipeline

For the proposal-aligned NSR, PVC and AFib pipeline, see [Phase 10](phase10/README.md).
The [mobile replay fixture](phase10/app_data/reference_replay.ndjson) contains annotated ECG waveforms,
PVC markers, rhythm labels and HRV examples.

This repository part trains and evaluates **ECG heartbeat classifiers** (AAMI classes N, S, V, F, Q) on the original
**MIT-BIH Arrhythmia Database v1.0.0** (PhysioNet). It is the machine-learning component of a graduation project.

**What this is not.** It is *beat classification* only — not a comprehensive arrhythmia diagnosis, not a rhythm
classifier, not clinically validated. Beats are segmented at **reference (expert-annotated) beat locations**; the
evaluation does **not** measure an end-to-end system with R-peak detection, which is outside the current scope.
The model is for single-lead ECG (MLII, 360 Hz) and does **not** support optical PPG signals.
No dashboard, hardware, serial, firmware or embedded export is included in this phase.

Measured results: see [reports/RESULTS.md](reports/RESULTS.md). Work log: [PROGRESS.md](PROGRESS.md).

## Layout

```
configs/    JSON configs: data source, label mapping, split, preprocessing, baseline, CNN
src/ecgml/  library: data download/validation, labels, split, preprocessing, features, CNN, metrics, inference
scripts/    runnable pipeline stages (below)
tests/      focused checks (pytest)
data/       raw/ (original MIT-BIH files), splits/split_manifest.json, beats/{train,validation,test}.npz, provenance.json
models/     baseline/, cnn/, cnn_smoke/ (smoke-test only), selected/ (weights + model_card.json with all preprocessing metadata)
reports/    data audit, validation reports, selection, held-out test results, figures, inference verification
logs/       console output of the training runs
legacy_prototype/  earlier broader prototype documents (not part of this pipeline)
firmware/   ESP32 / ESP32-S3 + AD8232 acquisition firmware (buzzer alarms, 360 Hz JSON-lines stream for ecg.serial_adapter) — see firmware/README.md
```

## Commands (Windows PowerShell; on Linux/macOS use `python3 -m venv` and `.venv-ml/bin/python`)

```powershell
# 1. Environment (Python 3.13)
py -3.13 -m venv .venv-ml
.\.venv-ml\Scripts\python.exe -m pip install -r requirements.txt   # exact versions: requirements-lock.txt

# 2. Dataset download (WFDB, cached; only missing/corrupt files are fetched) + validation
.\.venv-ml\Scripts\python.exe scripts\download_data.py

# 3. Patient-level split (before beat extraction) + preprocessing/segmentation
.\.venv-ml\Scripts\python.exe scripts\prepare_data.py

# 4. Baseline training (train + validation only)
.\.venv-ml\Scripts\python.exe scripts\train_baseline.py

# 5. CNN: smoke test, then full training (train + validation only)
.\.venv-ml\Scripts\python.exe scripts\train_cnn.py --smoke
.\.venv-ml\Scripts\python.exe scripts\train_cnn.py

# 6. Model selection on validation, then ONE-TIME held-out test evaluation
.\.venv-ml\Scripts\python.exe scripts\select_model.py
.\.venv-ml\Scripts\python.exe scripts\evaluate_test.py        # refuses to run twice (use --rerun-identical only to reproduce)

# 7. Saved-model inference and fresh-process verification
.\.venv-ml\Scripts\python.exe scripts\predict.py --record 100 --out reports\predictions_100.csv
.\.venv-ml\Scripts\python.exe scripts\predict.py --npz my_beats.npz --out preds.csv
.\.venv-ml\Scripts\python.exe scripts\verify_inference.py

# 8. Development-only generalization analysis (never reads the test partition)
.\.venv-ml\Scripts\python.exe scripts\run_cv.py              # 5-fold patient-grouped CV, 14 experiments (configs\cv.json); resumable
.\.venv-ml\Scripts\python.exe scripts\cv_progress.py --watch 30   # progress bars while it runs
.\.venv-ml\Scripts\python.exe scripts\summarize_cv.py        # reports\cv\summary.md
.\.venv-ml\Scripts\python.exe scripts\audit_f.py             # reports\audit\f_audit.md

# 9. Focused checks
.\.venv-ml\Scripts\python.exe -m pytest -q
```

Python API:

```python
import sys; sys.path.insert(0, 'src')
from ecgml.inference import BeatClassifier
clf = BeatClassifier.load('models/selected')
scores = clf.scores(windows_mv, timing)   # (n,5) uncalibrated scores for N,S,V,F,Q
labels = clf.predict_labels(windows_mv, timing)
```

## Data and provenance

- Source: https://physionet.org/content/mitdb/1.0.0/ (DOI 10.13026/C2F305), Open Data Commons Attribution License v1.0.
- Downloaded with `wfdb.dl_database`; every `.hea/.dat/.atr` file is checked against the official `SHA256SUMS.txt`.
  The script refuses to download if PhysioNet's current version differs from the pinned 1.0.0.
- Validation (`reports/data/data_audit.json`): 48 records, 360 Hz, 650,000 samples, 2 channels, mV units, finite samples,
  annotations in range; leads, header comments and ADC-limit sample counts recorded per record.
- Please cite: Moody GB, Mark RG. The impact of the MIT-BIH Arrhythmia Database. IEEE Eng Med Biol 20(3):45-50 (2001);
  Goldberger AL et al. PhysioBank, PhysioToolkit, and PhysioNet. Circulation 101(23):e215-e220 (2000);
  and the dataset DOI above. Full text in `data/provenance.json`.

## Classification task

`configs/labels.json` — AAMI EC57 groups as applied to MIT-BIH symbols by de Chazal et al., IEEE TBME 51(7) 2004, Table I;
symbol meanings verified against PhysioNet's annotation table.

| Class | MIT-BIH symbols |
|---|---|
| N  non-ectopic | N, L, R, e, j |
| S  supraventricular ectopic | A, a, J, S |
| V  ventricular ectopic | V, E |
| F  fusion | F |
| Q  unknown | /, f, Q |

- Non-beat annotations (`+ ~ | x " [ ] !` …) are excluded and counted per partition. `!` (ventricular flutter wave) is
  listed by PhysioNet as a non-beat; some papers put it in V — here it is excluded (472 annotations, all in record 207).
- Any symbol in neither list would be reported as "unmapped" (none occur).
- **Paced records 102, 104, 107, 217 are excluded entirely** (AAMI recommendation). Consequently Q has almost no data
  (8 training, 0 validation, 7 test beats): Q performance cannot be established.
- Classes with < 50 reference beats in a partition are flagged as insufficient support.

## Leakage controls

- **Patient-level split before beat extraction** (`data/splits/split_manifest.json`).
  Test = the standard inter-patient DS2 set of de Chazal et al. *minus record 202*: PhysioNet states records 201 and 202
  come from the same subject, and the classic DS1/DS2 split puts them on opposite sides. 202 is moved to the development
  side, so 201/202 are together (asserted in tests).
- Validation = 5 development subjects chosen by an exhaustive deterministic search using development-side label counts
  only (each of S/V/F present, ≥ 60 % of each class left for training, class shares close to 20 %).
- `assert_patient_disjoint` runs when the split is made and in tests; beat files are checked to contain only their
  partition's records. Beats are never split randomly.
- Learned preprocessing (baseline `StandardScaler`, CNN side-feature mean/std), class weights and augmentation use
  training beats only. Filtering and per-beat z-scoring are parameter-free.
- The test partition can only be loaded through `load_partition('test', allow_test=True)`, used solely by
  `evaluate_test.py`, which refuses a second run.

## Preprocessing (`configs/preprocess.json`)

- Lead: MLII only (by name; channel 2 in record 114). No lead substitution.
- Invalid samples: non-finite values are linearly interpolated before filtering; beats whose window touches them are excluded
  (none occur in MIT-BIH). Samples at ADC limits are reported in the audit, not removed.
- Filter: zero-phase (forward-backward) Butterworth band-pass 0.5–40 Hz, order 2, applied to the whole record.
  This is **offline / non-causal**; a real-time device would need a causal filter and the model would need re-validation.
- Segmentation: window **[beat − 90, beat + 166) samples = [−250 ms, +461 ms)**, 256 samples, centred on the reference
  annotation sample. Beats whose window crosses the record boundary are excluded and counted.
- Normalization: per-beat z-score (window mean/std, std floor 1e-3 mV, clip ±10).
- Timing features from reference beat positions (any beat class; labels never used as inputs):
  pre-RR, post-RR, local RR (mean of last 10 pre-RR), average RR (preceding 300 s), and their ratios.
  Beats without both a previous and next beat are excluded.
  **Latency:** post-RR needs the *next* beat, so a beat can only be classified one RR interval later
  (≈ 0.6–1.2 s at normal rates; longer during pauses), and at least 461 ms after the beat for the window.
  `rr.use_post_rr=false` removes this dependency (not evaluated here).
- Two amplitude values (peak-to-peak and centre amplitude, mV) are also used; they depend on lead and device gain.

## Models

- **Baseline** (`configs/baseline.json`): multinomial logistic regression on 52 hand-crafted features (32-point z-scored
  morphology, QRS/P/T-region statistics, RR timing + ratios, amplitudes); standardized; capped balanced class weights;
  C ∈ {0.01, 0.1, 1} chosen on validation macro F1.
- **Compact 1D CNN** (`configs/cnn.json`): 3 conv blocks (16/32/64 channels, kernels 7/5/5, BatchNorm, ReLU, max-pool),
  adaptive average pooling to 8 steps, concatenated with the 10 standardized timing/amplitude features, 64-unit hidden
  layer, dropout 0.3 — 46,933 parameters. Adam (lr 1e-3, weight decay 1e-4), batch 256, ≤ 40 epochs, early stopping
  on validation macro F1 (patience 8), best checkpoint kept. Capped balanced class weights; training-only augmentation
  (Gaussian noise, linear baseline drift). Fixed seeds, deterministic PyTorch algorithms.
- **Selection rule:** highest validation macro F1 over classes present in validation (tie → baseline). Test data is not read.

## Metrics conventions

Macro F1 = mean F1 over classes **present in the reference** of that partition; a 5-class zero-filled macro F1 is also
reported. Precision is *undefined* when a class is never predicted; recall and F1 are *undefined* when a class has no
reference beats. Balanced accuracy = mean recall over present classes. Overall accuracy is secondary and is dominated by N.
Model outputs are softmax / predict_proba **scores, not calibrated probabilities** (calibration not evaluated).

## Results (actual runs, 2026-11-17 — details in reports/RESULTS.md)

| | Validation macro F1 | Validation balanced acc. |
|---|---:|---:|
| Logistic-regression baseline | 0.350 | 0.351 |
| Compact 1D CNN (selected) | 0.416 | 0.556 |

Held-out test (21 patients, 47,534 beats), selected CNN, evaluated once:
macro F1 0.408 (5 classes present), balanced accuracy 0.466, accuracy 0.813 (secondary).
Per-class F1: N 0.891, S 0.278, V 0.841, F 0.008, Q 0.020 (7 beats, insufficient).

V beats generalize well across patients. S is weak and F detection fails: training F comes almost entirely
from one patient. Q cannot be evaluated. Overall accuracy is dominated by N and hides these failures.
Saved models reload in a fresh process with identical predictions (`reports/inference_verification.json`).
Supplementary (not a replacement): macro F1 over the supported classes N, S, V, F = 0.505.

Development-only generalization analysis (5-fold patient-grouped CV on the 22 development subjects; test set not
reused; reports/RESULTS.md section 6):
- The CNN and logistic regression are practically equivalent (paired fold difference +0.017 supported macro F1,
  3/5 folds); the CNN's validation-split advantage is not confirmed.
- RR timing is required: waveform-only is worse in 5/5 folds. RR alone matches macro F1 only by trading S recall
  (0.25 vs 0.53). S detection depends on timing; V on waveform.
- F cannot be learned or evaluated: 97 % of training F and 94 % of test F come from one patient each. Lower F
  weights remove false F but give zero F recall. F is reported as inadequately supported, like Q.

## Phase 3 — generalisation experiments (development data only; see reports/phase3/PHASE3_REPORT.md)

```powershell
.\.venv-ml\Scripts\python.exe scripts\download_incart.py      # INCART (external, evaluation-only), checksum-verified
.\.venv-ml\Scripts\python.exe scripts\inspect_incart.py       # coverage / compatibility, no model used
.\.venv-ml\Scripts\python.exe scripts\prepare_phase3.py       # input variants on the identical development beats
.\.venv-ml\Scripts\python.exe scripts\run_phase3.py --experiments lr_causal lr_causal_patient_relative   # CPU
.\.venv-gpu\Scripts\python.exe scripts\run_phase3.py          # all experiments; CNN on the GPU (configs\phase3.json)
.\.venv-ml\Scripts\python.exe scripts\cv_progress.py --phase3 --watch 30
.\.venv-ml\Scripts\python.exe scripts\report_phase3.py        # reports\phase3\PHASE3_TABLES.md
```
GPU environment (optional): `py -3.13 -m venv .venv-gpu`, `pip install -r requirements-gpu.txt`, then
`pip install torch==2.12.0 --index-url https://download.pytorch.org/whl/cu130` (lock: requirements-gpu-lock.txt).

Phase-3 result in one line: patient-relative template features raise CNN macro F1 (combined with causal inputs:
supported 0.429 ± 0.005 vs 0.410 ± 0.023, better in 4/5 folds) by reducing false alarms, but lower S recall
(0.545 → 0.360) and balanced accuracy; fully causal inputs cost about −0.03 macro F1. F and Q remain unsupported.
INCART was inspected only (32 patients; F in 14 patients) and has not been used to evaluate any model.

## Phase 4 — patient-independent causal research (development data only; see phase4/reports/PHASE4_RESEARCH_REPORT.md)
```powershell
.\.venv-ml\Scripts\python.exe scripts\phase4.py reproduce                 # engine reproduces Phase 3 exactly
.\.venv-gpu\Scripts\python.exe scripts\phase4.py run E602 --seed 42       # one experiment/seed (configs in phase4\configs)
.\.venv-ml\Scripts\python.exe scripts\phase4.py aggregate E602; .\.venv-ml\Scripts\python.exe scripts\phase4.py compare E602 --ref R-C1
.\.venv-ml\Scripts\python.exe scripts\phase4.py leaderboard; .\.venv-ml\Scripts\python.exe scripts\phase4_tables.py
.\.venv-gpu\Scripts\python.exe scripts\phase4_freeze.py train|verify|freeze E602
.\.venv-ml\Scripts\python.exe scripts\phase4_external_eval.py [--execute]   # ONE-TIME INCART evaluation (not yet run)
```
Selected and frozen candidate: E602 (causal CNN on beat-minus-own-template + causal RR features). Development:
supported macro F1 0.479, S recall 0.545, N->S 0.046, V recall 0.825 (a documented regression). F/Q unsupported.

## Phase 5 — external evaluation (INCART, one-time; see phase5/PHASE5_EXTERNAL_EVALUATION_REPORT.md)
Frozen E602 on 32 INCART patients: supported macro F1 0.520 [0.448, 0.586], S recall 0.88, V recall 0.855, F unusable
(precision 0.016), Q unsupported. Decision: partial generalisation. Not clinical validation. INCART is now used.

## Phase 6 — template integrity and F (development only; see phase6/reports/PHASE6_RESEARCH_REPORT.md)
Quarantine template admission (P6-T2) cut ventricular template contamination by 64 % and raised V recall
0.814 -> 0.863 (six seeds) with S protected; F is not learnable from the 22 development patients. Recommendation: PARTIAL.
No external claim (INCART already used).
