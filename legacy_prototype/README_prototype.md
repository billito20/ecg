# Smart ECG Monitoring and Arrhythmia Detection System

Local, CPU-based academic research prototype for **ECG beat classification**, using original MIT-BIH Arrhythmia Database v1.0.0 waveforms and annotations. Optical PPG is unsupported. Beat labels do not diagnose all arrhythmias, atrial fibrillation, or patient health.

## Windows setup

Run PowerShell in `E:\ecg`. Python 3.13 is selected explicitly because the bare `python` command on this computer opens the Store alias.

```powershell
Set-Location E:\ecg
py -3.13 -m venv .venv313
.\.venv313\Scripts\python.exe -m pip install --timeout 120 --retries 3 -r requirements-lock.txt
```

`requirements-lock.txt` captures the actual successful environment after installation. For a fresh dependency resolution instead, use `-r requirements.txt`. Activation is unnecessary. This project runs on CPU; CUDA is not required. Four CPU threads are configured to avoid oversubscription. No cloud training or paid service is used.

## Reproduce the experiment

Execute in order. Downloads are cached; interrupted `.part` files resume using HTTP Range when supported. Official SHA256 checksums verify all waveform/header/annotation files. A failed command must be fixed before proceeding.

```powershell
.\.venv313\Scripts\python.exe -m ecg.download
.\.venv313\Scripts\python.exe -m ecg.prepare
.\.venv313\Scripts\python.exe -m ecg.train --model baseline
.\.venv313\Scripts\python.exe -m ecg.train --model cnn
.\.venv313\Scripts\python.exe -m ecg.evaluate
.\.venv313\Scripts\python.exe -m ecg.export
.\.venv313\Scripts\python.exe -m ecg.report
.\.venv313\Scripts\python.exe -m pytest -q
.\.venv313\Scripts\python.exe -m streamlit run demo.py --server.address 127.0.0.1 --server.port 8501
```

Open <http://127.0.0.1:8501>. Select a held-out record, press Resume, pause, jump in time, or change playback speed. The displayed data is a **replayed dataset signal**, not a connected sensor. Waveform markers and scores come from detected peaks. BPM comes separately from recent detected RR intervals. The 50–120 BPM rule is a demonstration threshold, not a validated medical alert. Inference failures show an error, never a substituted normal prediction. Selecting PPG is explicitly rejected.

The fixed experiment has no repeated test-based tuning. Model selection uses validation macro F1; the final test script only loads the selected checkpoint. Re-running test evaluation reproduces the frozen experiment, and must not be used to select new settings. To train both models together use `python -m ecg.train --model all` with the virtual-environment interpreter.

After setup, `.\run_pipeline.ps1` runs the same stages with explicit exit-code checks where local PowerShell script execution is enabled. The individual commands above work without activating the environment or changing execution policy.

## Dataset and protocol

- Source: [official MIT-BIH v1.0.0](https://physionet.org/content/mitdb/1.0.0/), original `.dat`, `.hea`, `.atr` files. All 48 records are downloaded and WFDB validates length, rates, leads, units and annotation counts. No synthetic training data or preprocessed CSV is used.
- Paced records 102, 104, 107 and 217 are excluded as entire records. A strict MLII policy excludes records without MLII (including 114's channel order reversal being handled by name). The exact exclusions are saved, not inferred from a channel number. Every included channel must be in mV at 360 Hz.
- Records 201 and 202 are assigned the same patient ID. The [official record directory](https://physionet.org/files/mitdb/1.0.0/mitdbdir/records.htm) identifies them as excerpts of the same analog tape. All other record IDs identify distinct subjects in the published 48-record/47-subject database.
- A seed-42 permutation of patient IDs creates approximately 60/20/20 train/validation/test partitions **before segmentation**. This is a custom patient-disjoint split, not the conventional DS1/DS2 split. No label-based split search, beat-random splitting, or patient adaptation is performed.
- The annotation mapping follows de Chazal et al. (2004), Table I: N = `N L R e j`; S = `A a J S`; V = `V E`; F = `F`; Q = `/ f Q`. N includes bundle-branch and escape beats and must not be called a healthy-patient label. Q includes unknown/paced beats, but paced records are excluded; its remaining sample size is inadequate for strong claims. Every unmapped annotation is excluded and counted, including rhythm changes `+`, signal quality `~`, artifacts `|`, flutter markers and blocked beats `x`. No rhythm annotation is fed to the model.
- Exact mapping, patient IDs, exclusions, per-partition support, source checksums and provenance are under `artifacts/`.

## Preprocessing and experiments

One MLII channel in physical mV is filtered by a third-order Butterworth bandpass (0.5–40 Hz) represented as SOS, with `sosfilt`, zero initial state and a two-second warmup. There is no zero-phase filtering. A beat window contains 90 samples before and 126 samples from/after a peak: 216 samples, spanning [-250 ms,+350 ms). Incomplete edge windows and warmup peaks are dropped. Each completed window is centered, divided by its own standard deviation (floor 1e-5) and clipped to [-6,6]. This normalization needs only the buffered window and has no population fitting. Raw/filtered plots are saved.

RR inputs are the previous RR and its ratio to the mean of preceding up to eight intervals. A fixed one-second startup prior avoids reading future beats. No following RR or annotation label is an input. In the reference experiment RR comes from reference beat locations; in detected-peak inference it comes exclusively from detected peaks.

The baseline is a seeded, balanced-class-weight ExtraTrees classifier over 54 morphology samples, four descriptive features and two past-RR features. It uses 160 trees, depth at most 22, minimum leaf size two. The CNN has three small convolution layers, pooling and a compact dense head with past-RR input. Training uses Adam, square-root inverse-frequency **training-only** loss weighting, a maximum of 16 epochs, checkpointing and four-epoch early-stopping patience. The highest validation macro F1 checkpoint is selected. Neither model resamples validation/test beats. No learned population preprocessing is needed.

**Experiment A** uses annotation beat locations to measure classification. Its test metrics are `selected_test_reference.json`. **Experiment B** applies a separate causal, heuristic absolute-amplitude detector, adaptive threshold from the trailing two seconds updated once per second, 250 ms refractory spacing and at least 80 ms peak confirmation. It is deliberately simple and can miss low-amplitude or closely spaced beats, detect T waves, or fail in noise. Its constants are fixed in source before held-out evaluation.

Detector events are matched one-to-one to reference beats with a permissive ±150 ms tolerance. Peak precision/recall/F1, matched-only classification and full end-to-end results are separate. Full end-to-end confusion matrices include a missed-beat column and spurious-peak row; misses are FN and spurious detections FP. This full result is the relevant replay-pipeline measurement. It must not be substituted with reference-location accuracy.

The replay computes the same causal operations in advance for responsive UI, but only reveals a prediction after both peak confirmation and the right window are available. The right-window buffering floor is about 350 ms; actual latency also includes detector confirmation when longer, filter group delay, scheduling and inference. UI refresh is 500 ms. Two seconds of startup are unavailable. No fixed end-to-end latency on ESP32 is claimed.

## Results and files

See `RESULTS.md`, generated from real artifacts after evaluation. Macro F1 always averages the predefined five classes, with unsupported classes assigned zero; balanced accuracy in reference metrics averages true-present classes. Full end-to-end balanced accuracy explicitly averages all five. Undefined per-class precision/recall are reported as zero. Low support is flagged; one split provides no reliable uncertainty estimate. Per-record metrics expose variation between recordings. Model scores are not calibrated probabilities.

```text
config.json                  Fixed protocol and training settings
ecg/download.py              Resumable original downloads + WFDB audit
ecg/prepare.py               Patient split, lead selection, preprocessing
ecg/core.py                  Mapping, shared causal filter/windows/detector
ecg/train.py                 Baseline/CNN training + validation selection
ecg/models.py                Model definition and checkpoint loading
ecg/evaluate.py              Reference, detector and end-to-end evaluation
ecg/export.py                CPU inference benchmark + ONNX parity check
ecg/report.py                Artifact-driven readable report
ecg/serial_adapter.py        Serial contract validation stub
demo.py                      Local Streamlit waveform replay
tests/                       Focused consistency and leakage checks
data/raw/                    Original cached PhysioNet files
data/processed/              Partition-specific beat arrays
artifacts/                   Checkpoints, manifests, metrics and plots
PROGRESS.md                  Commands, real outcomes and failures
```

## Future ESP32-S3 / AD8232 work

See [HARDWARE.md](HARDWARE.md). The serial tool is a contract validator, not a completed live inference adapter. ONNX export, when verified, establishes desktop portability only. An ESP32 firmware/runtime, MCU RAM measurement, quantization and live sensor validation remain separate work. MIT-BIH performance does not establish performance on AD8232 ECG. An optical pulse sensor produces PPG and cannot be connected to this ECG model.

## Attribution

Moody G, Mark R. MIT-BIH Arrhythmia Database (v1.0.0), PhysioNet, 2005. DOI [10.13026/C2F305](https://doi.org/10.13026/C2F305). Licensed under [Open Data Commons Attribution v1.0](https://physionet.org/content/mitdb/view-license/1.0.0/).

Moody GB, Mark RG. The impact of the MIT-BIH Arrhythmia Database. IEEE Engineering in Medicine and Biology Magazine 20(3):45–50, 2001.

Goldberger AL et al. PhysioBank, PhysioToolkit, and PhysioNet. Circulation 101(23):e215–e220, 2000. The current dataset page additionally requests: Pollard T et al. PhysioNet as a global platform for biomedical research. Nature Health, 2026. DOI 10.1038/s44360-026-00096-z.

de Chazal P, O'Dwyer M, Reilly RB. Automatic classification of heartbeats using ECG morphology and heartbeat interval features. IEEE TBME 51(7):1196–1206, 2004. DOI [10.1109/TBME.2004.827359](https://doi.org/10.1109/TBME.2004.827359). This implementation is an academic five-class grouping experiment, not certification against a clinical standard.

