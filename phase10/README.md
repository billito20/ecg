# Phase 10 ECG pipeline and app data

Phase 10 estimates NSR and AFib from recent rhythm history and identifies PVCs at individual beats. A PVC marker can appear while the rhythm field shows NSR or AFib. The pipeline is a research prototype. See the [evaluation report](results/REPORT.md) for the held-out results and the deployment status.

## Mobile app replay

- [Annotated NSR, PVC and AFib replay](app_data/reference_replay.ndjson) contains three 30-second clips of real, calibrated MLII ECG. The NSR clip includes HRV calculated from the preceding five minutes of reference normal beats.
- [Model replay of record 122](app_data/model_replay_122.ndjson) contains 370 seconds processed by the validation-selected CNN. It exercises waveform streaming, rhythm warm-up, heart rate and HRV.

Both files use UTF-8 JSON Lines, with one object per line. Each `session` starts a new timeline. The `source.mode` of `reference`, `replay` or `serial` identifies expert-annotated examples, model estimates from a recording, and model estimates from live input, respectively. Sample positions in a session are at 360 Hz. Divide a sample position by 360 for seconds and use the session header to identify the source.

| Message type | Fields to use |
|---|---|
| `session` | Schema version, source, first sample, sampling rate, signal type and units |
| `samples` | `first_sample`, `sample_values_mv` and `lead_off` as zero-based offsets within the packet. Invalid sample values are `null`. |
| `beat` | `peak_sample`, `available_sample`, `status` and `label` of `PVC` or `null` |
| `status` | `sample`, `rhythm` of `NSR`, `AFib` or `null`, `signal_quality`, `heart_rate_bpm` and the `hrv` object |
| `alert` | `label`, `sample` and `state` of `occurrence` for PVC, or `start` and `end` for AFib. These are research alert outputs. A PVC cluster notifies once, at its first confident flag or its second flag. A low-confidence isolated PVC keeps its `beat` marker without an alert. AFib starts after four confirming windows and ends after 60 s of non-AFib windows. Unavailable windows hold the AFib state for up to 120 s. See the [alert policy pre-registration](ALERT_POLICY_PREREGISTRATION.md). |
| `stream_state` | Sequence gap, malformed input or serial timeout. Clear stale values and wait for the following session. |

The HRV object reports `rmssd_ms`, `sdnn_ms`, `pnn50_pct`, a 300-second window, an NN interval count and a successive-pair count. Show an unavailable state when an HRV value is `null`. The runtime requires adequate signal and five minutes of eligible NSR status updates before it estimates HRV.

## Run the host pipeline

Use the repository's Python environment with WFDB, SciPy, scikit-learn and PyTorch installed. The Windows commands below use the GPU environment and an installed Visual Studio C compiler. On Linux or macOS, use the local Python executable and omit `-A x64`.

```powershell
.\.venv-gpu\Scripts\python.exe -m pip install -r phase10\requirements.txt
cmake -S phase10/firmware -B phase10/data/host -A x64
cmake --build phase10/data/host --config Release
.\.venv-gpu\Scripts\python.exe scripts\phase10_app.py --reference --out phase10/app_data/reference_replay.ndjson
.\.venv-gpu\Scripts\python.exe scripts\phase10_app.py --record 122 --out phase10/app_data/model_replay_122.ndjson
.\.venv-gpu\Scripts\python.exe scripts\phase10_verify.py
```

The [firmware sketch](firmware/firmware.ino) targets the classic ESP32 Dev Module with AD8232 output on GPIO36 and lead-off on GPIO32/33. It samples at 360 Hz, runs the causal filter and QRS detector, and streams calibrated ECG at 921600 baud. The host bridge applies the same detector and generates JSON Lines for app integration. Measure the board gain for `AD8232_GAIN` before collecting hardware data.

```powershell
arduino-cli compile --fqbn esp32:esp32:esp32 phase10/firmware
.\.venv-gpu\Scripts\python.exe scripts\phase10_app.py --serial COM3 --seconds 0
```

The firmware includes C scoring kernels and exported weights for both CNN heads. The sketch exercises them in a startup self-test. Live feature extraction, classification, HRV and app telemetry run on the host bridge. Mobile transport and on-board timing still need verification on the intended device.

## Reproduce model training and evaluation

Use a new model and results directory for a new run. The archived test results are tied to the SHA-256 of [the selected release](models/selection.json).

```powershell
.\.venv-gpu\Scripts\python.exe scripts\phase10_fetch.py development
.\.venv-gpu\Scripts\python.exe scripts\phase10_train.py train --models phase10/data/new_models --results phase10/data/new_results
.\.venv-gpu\Scripts\python.exe scripts\phase10_fetch.py test
.\.venv-gpu\Scripts\python.exe scripts\phase10_train.py test --reproduce
.\.venv-gpu\Scripts\python.exe scripts\phase10_export.py
```

Reference labels and ECG excerpts are from the Open Data Commons Attribution-licensed MIT-BIH Arrhythmia Database v1.0.0 by George Moody and Roger Mark, DOI 10.13026/C2F305. Phase 10 also uses data contributed by Steven Swiryn and colleagues at Northwestern University. The Long Term AF Database `.atr` annotations were contributed by MEDICALgorithmics Ltd under the coordination of Michal Tadeusiak. [MIT-BIH Arrhythmia Database](https://physionet.org/content/mitdb/1.0.0/) · [Long Term AF Database](https://physionet.org/content/ltafdb/1.0.0/)
