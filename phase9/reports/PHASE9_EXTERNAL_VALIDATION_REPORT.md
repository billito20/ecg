# Phase 9 — external validation of the frozen Phase-7 FB-RR model on SVDB

Research prototype for an ESP32 + AD8232 student project. **Not a medical device; no clinical claim.**

- **Protocol:** `phase9/PREREGISTRATION.md`, written before any SVDB annotation was read, plus Amendment 1,
  written after the audit and before any model output.
- **Model:** frozen, unchanged (checksums equal before and after; no training, tuning, calibration or threshold change).
- **Provenance:** every number below is generated from `phase9/results/` by `phase9/scripts/phase9_report.py`.

## 1. Executive summary

- **Decision: FAIL.** 5 of the 5 unchanged promotion gates are not met on
  the primary analysis: automatic beat detection, 20 SVDB recordings, ECG1, pooled.
  - For V recall and S recall, even the upper end of the 95 % CI is below the target.
- **Data:** 20 recordings, **presumed distinct people but not verified.** SVDB documents no subject identity, so
  this is not "20 independently validated patients".
  - 53,021 scored reference beats: N 40,187, S 7,015, V 5,792, F 0, Q 27.
  - 9.98 h of ECG; all 20 recordings evaluated.
- **Automatic beat detection worked:** sensitivity 99.87 %, positive predictivity 99.76 % (70 missed, 129 false).
  - It did not lower macro F1 (detected − oracle N,S,V +0.014 [-0.002, +0.029]).
  - It did lower V recall (Δ -0.043 [-0.071, -0.013]): 39 V beats were missed by the detector.
- **Headline classification** (pooled, primary):
  - supported macro F1 (= macro F1 over N, S, V, since F is absent and Q has < 50 beats) **0.745** [0.673, 0.806];
  - S precision / recall 0.640 / 0.550;
  - V precision / recall 0.692 / 0.763;
  - **false alarms 441 per hour** [284, 619].
- **Record-equal view:** mean per-recording macro F1 0.690 (median 0.691, worst 0.415).
  Performance is very uneven: per-recording V recall ranges from 0.06 to 1.00, S recall from 0.00 to 0.98.
- **The higher macro F1 is not evidence of better generalisation.**
  - The macro F1 is higher than the Phase-8 development estimate (0.651).
    That is mostly because the 20 recordings were chosen for ectopy: S is 13.2 % of beats here
    vs 1.9 % in development, which inflates precision.
  - At the development class mix, the same per-class error rates give S precision 0.195 (development 0.217).
  - V precision at that mix would be 0.767 (development 0.618): higher, because fewer S beats are there to be called V.
  - On all 65 eligible recordings, S precision is 0.421.
  - V recall (0.763) is *lower* than in development (0.840).
- **128 Hz is not the cause.** On development data, 360 → 128 → 360 Hz changes macro F1 N,S,V by +0.0008 [-0.0024, +0.0040] (detected beats).
- **Hardware:**
  - The C implementation reproduces PyTorch on SVDB-derived inputs (PC check, passed).
  - ESP32 compilation, ESP32 execution and AD8232 acquisition were **not** done.

## 2. Data and selection

- **Dataset:** MIT-BIH Supraventricular Arrhythmia Database 1.0.0, 78 recordings of 30 min.
  - 128 Hz, two channels named only `ECG1` / `ECG2` (`DATASET_PROVENANCE.md`).
  - All 416 files match the official checksums.
- **Eligibility:** 65 of 78 recordings. The 13 exclusions all come from the pre-registered duplicate screens.
  - 12 come from an RR-overlap screen shown afterwards to give chance matches.
  - 1 (877) comes from a possible same-subject match with 829.
  - See `SVDB_DATASET_AUDIT.md`.
- **Selection:** the top 20 eligible recordings by S + V count: 892, 854, 881, 870, 868, 860, 822, 869, 821, 866, 861, 879, 863, 859, 855, 891, 885, 823, 880, 841.
  Deterministic; fixed before annotations were read.
- **Not screened:** the frozen MIT-BIH test records could not be checked for overlap (opening them is forbidden).
  No overlap with the 22 development records was found (0 flags).
- **Scored beats:** reference beats from 2 s after the start to 0.35 s before the end, with the same set for oracle
  and detected beats.

## 3. Primary result (A: detected beats, ECG1, raw FB-RR output, pooled over 20 recordings)

| Reference \ output | N | S | V | F | Q | missed |
|---|---:|---:|---:|---:|---:|---:|
| N (40,187) | 35,882 | 1,577 | 581 | 2,126 | 1 | 20 |
| S (7,015) | 1,618 | 3,857 | 1,377 | 157 | 0 | 6 |
| V (5,792) | 534 | 578 | 4,417 | 224 | 0 | 39 |
| F (0) | not evaluable: no reference beats | | | | | |
| Q (27) | 7 | 11 | 4 | 0 | 0 | 5 |
| false detections (129) | — | — | — | — | — | — |

| Class | Precision [95 % CI] | Recall [95 % CI] | F1 [95 % CI] |
|---|---|---|---|
| N | 0.943 [0.906, 0.973] | 0.893 [0.853, 0.928] | 0.917 [0.892, 0.940] |
| S | 0.640 [0.487, 0.768] | 0.550 [0.392, 0.698] | 0.592 [0.456, 0.703] |
| V | 0.692 [0.561, 0.819] | 0.763 [0.582, 0.893] | 0.726 [0.595, 0.831] |
| F | 0.000 (2,507 F outputs, none correct) | not evaluable (0 reference beats) | not evaluable |
| Q | 0.000 | 0.000 (27 beats; unsupported, < 50) | 0.000 |

- **Macro F1:** supported 0.745 [0.673, 0.806]; N,S,V 0.745.
- **Accuracy:** 0.833; balanced accuracy 0.551 (present classes N, S, V, Q); weighted F1 0.853.
- **Normal beats called ectopic:** N→S 3.92 %, N→V 1.45 %, N→F 5.29 %.
- **False alarms:** 441 per hour [284, 619]; V alarms 69 per hour.
  - Breakdown: 2,126 N beats called F, 1,577 called S, 581 called V, and 119 false detections called non-N.

### Gates and decision (targets unchanged)

| Gate | Target | SVDB (primary) | 95 % CI (record bootstrap) | Met? |
|---|---:|---:|---|---|
| Supported macro F1 | ≥ 0.80 | 0.745 | [0.673, 0.806] | **no** |
| V recall | ≥ 0.90 | 0.763 | [0.582, 0.893] | **no** |
| V precision | ≥ 0.80 | 0.692 | [0.561, 0.819] | **no** |
| S recall | ≥ 0.80 | 0.550 | [0.392, 0.698] | **no** |
| S precision | ≥ 0.70 | 0.640 | [0.487, 0.768] | **no** |

**FAIL** under the pre-registered rule: any gate not met → FAIL. Subject independence is also not established,
so even passing gates could only have given INCONCLUSIVE.

## 4. Automatic beat detection (Phase-8 detector, unchanged)

| Measure | SVDB, selected 20 (ECG1) | Phase-8 development reference |
|---|---:|---:|
| Sensitivity | 99.87 % | 99.54 % |
| Positive predictivity | 99.76 % | 99.23 % |
| Missed / false detections | 70 / 129 | — |
| Missed by class | V 39, N 20, Q 5, S 6 | — |
| Timing vs annotation: median / 95th pct abs | +16.7 ms / 30.6 ms | +2.8 ms / 30.6 ms |
| Decision delay median / p95 | 231 / 247 ms | 233 ms median |

- **Detection itself worked.** Per-recording sensitivity was ≥ 0.9941 and positive predictivity ≥ 0.9679.
- **Fiducial offset.** The detector fiducial sits a median 16.7 ms after the SVDB reference mark, vs +2.8 ms on MIT-BIH.
  SVDB marks beats at a different point of the QRS. This is harmless for ±150 ms matching.
  It means the *oracle* windows are shifted relative to the training convention, which is consistent with oracle
  beats doing no better than detected beats here (§5).

## 5. Oracle beats (diagnostic only) and robustness

| Setting | Records | Macro F1 N,S,V [95 % CI] | S P / R | V P / R | False alarms/h |
|---|---:|---|---|---|---:|
| **PRIMARY A: selected 20, ECG1, detected beats, raw FB-RR** | 20 | 0.745 [0.673, 0.806] | 0.640 / 0.550 | 0.692 / 0.763 | 441 |
| B oracle: selected 20, ECG1, reference beats | 20 | 0.731 [0.667, 0.789] | 0.610 / 0.546 | 0.626 / 0.805 | 507 |
| A + Phase-8 policies (F/Q uncertain, quality unreliable) | 20 | 0.745 [0.673, 0.806] | 0.640 / 0.550 | 0.692 / 0.761 | 228 |
| A on ECG2 | 20 | 0.718 [0.649, 0.786] | 0.549 / 0.570 | 0.648 / 0.727 | 521 |
| B oracle on ECG2 | 20 | 0.714 [0.650, 0.778] | 0.568 / 0.484 | 0.605 / 0.840 | 506 |
| A with baseline wander (BW) | 20 | 0.715 [0.649, 0.774] | 0.612 / 0.509 | 0.635 / 0.767 | 610 |
| A with EMG 6 dB | 20 | 0.534 [0.484, 0.588] | 0.548 / 0.131 | 0.401 / 0.812 | 950 |
| B oracle with BW | 20 | 0.718 [0.657, 0.775] | 0.605 / 0.523 | 0.595 / 0.805 | 535 |
| B oracle with EMG | 20 | 0.541 [0.490, 0.595] | 0.540 / 0.147 | 0.404 / 0.800 | 927 |
| A on all 65 eligible records | 65 | 0.713 [0.656, 0.766] | 0.421 / 0.616 | 0.645 / 0.773 | 430 |
| B oracle on all 65 eligible records | 65 | 0.690 [0.637, 0.739] | 0.439 / 0.576 | 0.538 / 0.815 | 531 |
| A on S-noB selection (sensitivity) | 20 | 0.734 [0.662, 0.804] | 0.646 / 0.466 | 0.722 / 0.798 | 430 |
| A on all 78 records (incl. excluded) | 78 | 0.716 [0.667, 0.763] | 0.425 / 0.564 | 0.677 / 0.782 | 402 |

**Paired differences** (same 20 recordings; record-cluster bootstrap, 20,000 replicates):

| Comparison | Macro F1 N,S,V | S recall | V recall | S precision | V precision | False alarms/h |
|---|---|---|---|---|---|---|
| detected - oracle (ECG1) | +0.014 [-0.002, +0.029] | +0.004 [-0.040, +0.051] | -0.043 [-0.071, -0.013] | +0.030 [-0.024, +0.069] | +0.066 [+0.037, +0.105] | -66 [-143, +8] |
| ECG2 - ECG1 (detected) | -0.026 [-0.067, +0.015] | +0.021 [-0.089, +0.126] | -0.036 [-0.181, +0.067] | -0.092 [-0.146, -0.023] | -0.044 [-0.122, +0.032] | +80 [-61, +245] |
| BW - clean (detected) | -0.030 [-0.057, -0.008] | -0.041 [-0.092, -0.001] | +0.004 [-0.009, +0.020] | -0.029 [-0.082, +0.012] | -0.057 [-0.110, -0.021] | +169 [+54, +306] |
| EMG - clean (detected) | -0.211 [-0.276, -0.145] | -0.419 [-0.553, -0.283] | +0.049 [-0.063, +0.191] | -0.092 [-0.196, +0.008] | -0.291 [-0.405, -0.196] | +509 [+207, +864] |

- **Phase-8 output policies** (F/Q → "uncertain", quality → "unreliable"):
  - false alarms 441 → 228 per hour, by removing the N→F outputs;
  - S/V metrics essentially unchanged (V recall 0.763 → 0.761: 7 quality-flagged V beats);
  - the gate decision is the same.
- **ECG2:** no better than ECG1 (S precision lower, CI excludes 0). Neither SVDB channel matches the training lead (MLII).
- **Noise:**
  - baseline wander costs -0.030 macro F1;
  - EMG costs -0.211, with S recall collapsing to 0.131 and false alarms reaching 950/h.
- **Selection effect:**
  - On all 65 eligible recordings: macro F1 0.713, S precision 0.421.
  - On all 78 recordings: macro F1 0.716.
  - The S-noB sensitivity selection (adds 851, 865, 884; drops 823, 841, 880) gives 0.734.
  - None of these alternatives passes any gate.

## 6. Is 128 Hz the problem? (Amendment 1.5, development data only)

| Development records (out-of-fold) | Macro F1 N,S,V | S recall | V recall | S precision | V precision |
|---|---:|---:|---:|---:|---:|
| 360 Hz, expert beats | 0.6728 | 0.545 | 0.864 | 0.238 | 0.640 |
| 128 Hz, expert beats | 0.6723 | 0.543 | 0.863 | 0.237 | 0.640 |
| 360 Hz, detected beats | 0.6537 | 0.443 | 0.848 | 0.226 | 0.618 |
| 128 Hz, detected beats | 0.6545 | 0.448 | 0.847 | 0.227 | 0.619 |
| Δ 128 − 360, expert | -0.0005 [-0.0012, +0.0001] | -0.002 [-0.006, +0.000] | -0.000 [-0.001, +0.000] | -0.001 [-0.003, +0.000] | +0.000 [-0.001, +0.001] |
| Δ 128 − 360, detected | +0.0008 [-0.0024, +0.0040] | +0.005 [-0.010, +0.015] | -0.002 [-0.005, -0.000] | +0.001 [-0.005, +0.007] | +0.002 [-0.002, +0.005] |

- **Acquisition at 128 Hz** (after polyphase resampling) costs essentially nothing on the same patients.
- **The external gap is about new people, leads and annotation conventions,** not the sampling rate. See
  `PHASE9_FAILURE_ANALYSIS.md`.

## 7. Hardware compatibility (detail in `PHASE9_HARDWARE_COMPATIBILITY.md`)

| Level | Status |
|---|---|
| Python simulation | done (this report) |
| C implementation verified on PC (MSVC) | done, passed on 600 SVDB-derived beats and 2,837 RR feature rows (max \|Δp\| < 6e-7) |
| ESP32 compilation | not done (toolchain not installed) |
| ESP32 execution | not done (no board) |
| AD8232 acquisition | not done (no hardware, no labelled recordings) |

## 8. Integrity

- **Frozen package:** SHA-256 equal before and after the evaluation (13 files); training calls: 0. The automated tests check this and grep the Phase-9 code for training or calibration calls.
- **No SVDB result was used** to choose a threshold, policy, lead, record or model.
- **The only post-hoc change, Amendment 1,** was written before any model output. It added sensitivity analyses
  without altering the primary.
- **Data not touched:** the frozen MIT-BIH test set and INCART were not opened.
- **SVDB is now consumed** for external testing.

## 9. Limitations

- **Subject identity unknown.** The record is the bootstrap unit. If two recordings came from one person, the CIs are
  too narrow. 829/877 is the only flagged possible pair; 877 was excluded.
- **One database, one annotation convention.** SVDB has no rhythm labels, almost no F beats and few Q beats, so F is
  not evaluable.
- **Leads undocumented**, and probably not MLII.
- **Offline resampling** from 128 Hz (≈ 80 ms look-ahead).
- **The selection deliberately over-represents ectopy;** precision depends on prevalence (§1).
- **First-beat NaN.** The frozen predictor returns NaN probabilities for the first beat of a recording (no previous RR
  interval); `argmax` turns this into "N". It affects 16 scored primary beats
  (N 14, V 1, S 1).
  Treating them as abstentions changes supported macro F1 to 0.7449
  and no gate. It is reported, not fixed: the model code is frozen. A device port should emit "no output" for the
  first beat.
- **The noise is synthetic**, not AD8232.
- **No hardware measurement.**

## 10. Reproduction

```powershell
.\.venv-ml\Scripts\python.exe phase9\scripts\download_svdb.py      # download + official checksum verification
.\.venv-ml\Scripts\python.exe phase9\scripts\phase9_audit.py       # audit, duplicate screens, selection
.\.venv-ml\Scripts\python.exe phase9\scripts\phase9_dupdiag.py     # screen (b) diagnostic
.\.venv-ml\Scripts\python.exe phase9\scripts\phase9_eval.py        # frozen model on SVDB (~25 min)
.\.venv-ml\Scripts\python.exe phase9\scripts\phase9_eval.py devcontrol
.\.venv-ml\Scripts\python.exe phase9\scripts\phase9_metrics.py
.\.venv-ml\Scripts\python.exe phase9\scripts\phase9_cverify.py     # C vs PyTorch on SVDB inputs (MSVC)
.\.venv-ml\Scripts\python.exe phase9\scripts\phase9_report.py
.\.venv-ml\Scripts\python.exe -m pytest tests phase9\tests -q
```

Artefacts:
- `results/PHASE9_METRICS.json` (all metrics, CIs, gates)
- `results/PHASE9_PATIENT_LEVEL_METRICS.csv`
- `results/BEAT_PREDICTIONS_PRIMARY.csv` (every scored beat and false detection, traceable to recording, sample, time
  and reference symbol)
- `results/CONFUSION_MATRICES.csv`
- `results/SELECTION_MANIFEST.json`
- `results/REPRODUCIBILITY_MANIFEST.json`
- `results/DOWNLOAD_CHECKSUMS.json`
- `logs/test_execution.log`
