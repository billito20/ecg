# Progress

## Initial inspection — 2026-11-17
- Workspace E:\ecg was empty; no existing source or Git repository to overwrite.
- Python launcher finds 3.11 and 3.13; bare `python` is a Windows Store alias and failed.
- Selected Python 3.11. Created `.venv`; CPU dependency installation in progress.
- Computer: i7-12700H, 20 logical processors, approximately 32 GB RAM.
- Read official PhysioNet database, record directory, and annotation documentation.
- Defined an MLII-only, paced-record-excluded experiment and fixed five-class mapping.
- Next: complete installation; download and checksum all 48 original records; audit metadata.

Commands and subsequent real outcomes are appended after each milestone.

## Download milestone and setup recovery
- `py -3.11 -m ecg.download --download-only`: succeeded. All 48 original records and their .hea/.dat/.atr files downloaded from PhysioNet and verified against official SHA256SUMS.txt; see `download.log`.
- First pip upgrade/download failed with `ReadTimeoutError` from files.pythonhosted.org. Restarted with `--timeout 120 --retries 3` and requirements constraints; stopped the original pip process explicitly.
- Second installation reached the uncached 126.7 MB Python 3.11 PyTorch wheel but progressed too slowly. Stopped it; this was a performance recovery, not a successful install.
- Inspected Python 3.13 packages and cache: torch 2.12.0 and matching scientific wheels already available. Created independent `.venv313` (no system-site-packages), switched to compatible cached versions. The abandoned `.venv` is preserved and unused.
- `py -3.11 -m compileall -q ecg demo.py tests` found a duplicated tail causing `IndentationError` in models.py. Removed duplicate; compile check now passes. Three failed patch applications were atomic context/duplicate-target errors; inspected the actual file and applied a corrected single-file patch.
- Implemented training, validation-only selection, reference/detected/end-to-end evaluation, causal replay, strict PPG rejection, serial validator, export assessment and report generator. These are not yet claimed trained or verified.
- Next: finish `.venv313` install, run WFDB audit and patient split, train both models.

## Original-data validation and split completed
- Staged installation to avoid blocking training on UI dependencies: stopped the full Python 3.13 pip download before its PyArrow wheel finished; installed core scientific packages first with cached-version constraints. See `install-core.log` (Successfully installed). PowerShell rendered pip's upgrade notice as NativeCommandError text, but pip installation itself succeeded; imports and subsequent commands work.
- Final environment is isolated `.venv313`, Python 3.13.12, CPU PyTorch 2.12.0. `include-system-site-packages = false`. UI/export dependencies now installing separately (`install-demo.log`).
- `.\.venv313\Scripts\python.exe -m ecg.download`: passed, 48 complete records parsed and validated; `audit.log`, `artifacts/data_audit.json`, `artifacts/provenance.json`.
- `.\.venv313\Scripts\python.exe -m ecg.prepare`: generated manifests, real beat arrays and raw/filtered plots; `prepare.log`.
- Training: 25 records / 25 patients / 58,790 beats. Validation: 10 records / 9 patients / 22,218 beats. Test: 9 records / 9 patients / 19,592 beats.
- 201/202 share a single validation patient. Four paced records excluded. No extra lead exclusions were needed after paced-record removal; record 114 uses its MLII channel by name.
- Class support train N/S/V/F/Q = 53,176 / 608 / 4,222 / 771 / 13; validation = 19,808 / 605 / 1,784 / 19 / 2; test = 17,019 / 1,568 / 994 / 11 / 0. F/Q evaluation is severely limited; no partition is changed to improve these numbers.
- Started `.\.venv313\Scripts\python.exe -m ecg.train --model all` with PYTHONHASHSEED=42; real baseline and CNN results will be recorded when complete.
- Next: inspect training output, freeze validation selection, then run held-out evaluation once for the selected model.

## Baseline and data checks completed
- `ecg.train --model all` baseline actually trained on 58,790 training beats; saved `artifacts/baseline.joblib` (16,846,580 bytes). Validation macro F1 = 0.3702; baseline stage took 9.5 seconds. No test evaluation has run yet.
- `.\.venv313\Scripts\python.exe -m pytest -q tests/test_pipeline.py -k 'not saved_model'`: **5 passed, 2 deselected** in 2.66 seconds (`checks-data.log`).
- Checks cover the exact label mapping, 201/202 patient identity and partition disjointness, real-record causal filtering/detector chunk and prefix invariance, segmentation/normalization/past-RR consistency, and strict serial packet validation.
- Visually inspected `artifacts/plots/test_waveform.png`: original MLII waveform, causal filtered waveform and reference markers render correctly.
- CNN epochs are running on CPU with actual validation results logged after every epoch in `train.log` and `artifacts/training_history.json`.
- Next: finish early-stopping run, compare the two validation scores, evaluate only the selected model on test.

## CNN training and validation selection completed
- `ecg.train --model all` completed successfully (exit 0). CNN ran 16 CPU epochs with a maximum 16 epochs and patience 4; epoch 12 was best. Best CNN validation macro F1 **0.4325959425**, baseline **0.3701779724**. Selected **CNN** based only on validation.
- Actual CNN checkpoint, history, class counts, parameter count and selection saved under `artifacts/`; no accuracy target or held-out tuning used.
- Started `ecg.evaluate` for the frozen selected model and `pytest -q tests/test_pipeline.py -k saved_model` for checkpoint reload checks.
- UI installation was further constrained to compatible cached PyArrow 23.0.1 and Plotly 5.24.1 after discovering cached wheel tags. Cancelled uncached PyArrow 26 download; `install-ui-export.log` is the active installation log. These changes affect dependencies, not the experiment settings or data.
- Next: inspect held-out results and checkpoint checks; verify export and local demo when optional dependencies finish.

## Frozen held-out evaluation completed
- `ecg.evaluate` completed with real selected-CNN predictions. Reference-location macro F1 **0.2761138874**, balanced accuracy over present classes **0.4353126622**, accuracy **0.7385667619**.
- Full end-to-end macro F1 **0.2014493888**. Peak precision **0.7202784257**, recall **0.9929563087**, F1 **0.8349177056** at +/-150 ms. 19,454 matched / 19,592 reference beats; 27,009 detections, 138 missed beats and 7,555 spurious detections.
- Reference-location S recall only **0.0235969388**; V recall **0.9235412475**, precision **0.3536209553**. F recall zero on 11 test beats; Q has no test support. Performance is weak and not suitable for reliable use. No hyperparameters, split or detector thresholds changed after seeing test outcomes.
- Raw/normalized confusion plots and machine-readable reference, matched-only, full-pipeline, peak and per-record metrics saved.
- `pytest -q tests/test_pipeline.py -k saved_model`: **2 passed, 5 deselected** in 6.83 seconds (`checks-models.log`). Both baseline and CNN reload reproducibly, emit finite normalized scores and reject PPG/nonfinite input.
- Next: complete UI/export dependencies, verify ONNX parity on validation data, exercise local demo and produce final report.

## Desktop acceptance completed — 2026-11-17
- UI/export dependencies installed successfully into isolated `.venv313`; see `install-ui-export.log`. All installed package versions frozen to `requirements-lock.txt`; `pip check`: **No broken requirements found**.
- `ecg.export`: succeeded. CNN has **15,037 parameters**, checkpoint **63,941 bytes**, ONNX **62,425 bytes**. Exported logits compared against PyTorch on 128 validation windows; maximum absolute error **2.86102294921875e-06**, argmax agreement **1.0**. No test data used for export parity.
- Actual measured selected-model CPU batch-one latency: median **167.6951 ms**, p95 **182.5151 ms** on this run, including Predictor wrapper and excluding signal acquisition/filtering/detection. These are host measurements, not ESP32 estimates. The legacy ONNX exporter emits a deprecation warning to stderr; PowerShell formats that warning as NativeCommandError, but export status is verified and process exited 0 (`export.log`).
- `ecg.report`: succeeded; generated `RESULTS.md` from measured artifacts, plus `artifacts/plots/training_curves.png`. Visually inspected raw/filtered waveform, validation confusion and end-to-end confusion plots.
- `.\.venv313\Scripts\python.exe -m pytest -q`: **8 passed in 13.42 seconds** (`checks-final.log`). This includes real held-out waveform rendering, populated score table, pause/resume, record change, explicit PPG rejection, both model reloads and all data/preprocessing checks.
- Started the local Streamlit server with the README command (`demo-server.log`). `GET http://127.0.0.1:8501/_stcore/health`: **HTTP 200, ok**. Server URL: http://127.0.0.1:8501. Use Ctrl+C in its terminal or stop the associated Streamlit process when finished.
- Attempted browser screenshot inspection through the computer-use browser tool. Exact response: **The browser access host is unavailable**. No browser visual test is claimed. Streamlit AppTest renders the waveform and exercises the real app; saved scientific figures were inspected visually.
- README contains exact Python 3.13 Windows setup, ordered commands, dependency lock, scope, mapping, split, filtering/latency, metrics conventions and attribution. HARDWARE.md documents JSON serial contract and future sensor/runtime work. The serial adapter is a working contract validator, not live classifier firmware.
- Desktop acceptance criteria met. **Incomplete:** real ESP32-S3/AD8232 acquisition, live serial-to-classifier bridge, sampling-rate conversion, MCU runtime/operator validation, activation/scratch RAM measurement, quantization, firmware deployment and independent hardware-data validation. The ONNX file alone does not establish MCU compatibility. PPG remains unsupported.
- **Research conclusion:** the complete pipeline works technically, but held-out discrimination and false-peak performance are weak. Keep this frozen test result; future improvements must use training/validation data and a new independent evaluation protocol, not optimize against this held-out result.
- Next action for the user: open the running local demo, review RESULTS.md, and use README.md to reproduce. Hardware work is explicitly deferred pending the actual board/sensor and separate validation data.
