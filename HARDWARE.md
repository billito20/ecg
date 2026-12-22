# Future acquisition contract and deployment limits

The local demo replays MIT-BIH ECG. No AD8232, ESP32-S3, serial device or optical sensor has been validated with this model.

Device firmware that produces this stream (ESP32 DevKitC + AD8232, 360 Hz, input-referred mV, 921600 baud) is in [`firmware/`](firmware/README.md). It has been compiled and contract-tested in an ESP32 simulator with a synthetic ECG only; it has **not** been validated on real hardware or electrodes, and none of the requirements below are met by it yet.

## Serial JSON lines

UTF-8, one JSON object and newline per sample, default 115200 baud:

```json
{"timestamp_s":0.002777778,"sample_value":0.132,"sampling_rate_hz":360,"signal_type":"ECG","units":"mV","lead":"MLII"}
```

`timestamp_s` is monotonically increasing acquisition time since session start, not host arrival time. `sample_value` is calibrated, input-referred ECG millivolts, **not ADC counts or AD8232 output volts**. `sampling_rate_hz` is the actual acquisition rate. Signal type, units and lead metadata are repeated for simple self-contained validation. A real packet protocol should also include sequence numbers, lead-off and saturation flags, firmware version, ADC calibration and integrity checking. These fields are not yet consumed here.

```powershell
.\.venv313\Scripts\python.exe -m ecg.serial_adapter --port COM3 --baud 115200
```

The stub rejects PPG, wrong units, wrong lead, unsupported rates, nonfinite samples and irregular timestamps (over 25% of one sampling interval). Missing/invalid packets require resetting the filter, detector, RR history and buffer, then a new two-second warmup. The stub validates packets and logs rejection; it does **not** drive the classifier. A hardware bridge must enforce those resets, detect silence/disconnection, and suppress predictions rather than produce a default normal class.

## Signal chain required before live inference

Use an ECG electrode arrangement and polarity equivalent to the training MLII morphology as closely as practical, document electrode locations and AD8232 gain/filter configuration, measure analog bandwidth and clipping, calibrate ADC scale/offset, and characterize motion/electrode noise. AD8232 wearable lead geometry differs from Holter MLII; changing lead names in metadata does not make signals equivalent. A bias offset at the ADC must be removed through calibrated input-referred conversion, with the same causal digital bandpass applied afterward.

The trained model accepts 360 Hz only. Prefer hardware acquisition at 360 Hz with stable timestamps. Other rates are rejected by the stub. Future causal rational polyphase conversion needs an anti-alias FIR, persistent delay state across packets, explicit delay accounting and separate validation. Offline `scipy.signal.resample_poly` can support dataset conversion experiments but calling it independently on streaming chunks causes boundary artifacts and is not an implemented live converter here. Never reinterpret a 250 Hz sample sequence as 360 Hz.

Keep SOS filter state across chunks; never use forward-backward filtering. Carry the peak detector and past RR state across packets. Buffer at least the 216-sample beat window plus peak confirmation and startup context. Compute the shared per-window normalization and only then call the model. Classification needs the right 350 ms of each window. Estimated BPM is derived from detected peaks separately from class scores.

## Deployment assessment

`artifacts/export_assessment.json` contains actual checkpoint sizes, CNN parameter count, CPU batch-one timings and the ONNX export outcome. The CNN export compares logits and argmax predictions with PyTorch on validation data; it does not use the test set. If the baseline wins validation, the exported CNN remains a **nonselected candidate**, not the deployed final model.

ONNX is an interchange artifact; it is not an ESP32-S3 executable. Desktop timings do not predict ESP32 latency. Before an embedded claim: select ESP-DL/TFLite Micro or another appropriate MCU runtime, check every operator, estimate and measure activation/scratch RAM and flash use, quantize with representative training data, verify quantized predictions and per-class validation degradation, build firmware, measure actual device latency/memory/power, and validate separately collected AD8232 ECG with independent labels and subject-disjoint evaluation.

The model is unsuitable for optical PPG without a separately developed, trained and validated PPG pipeline. No medical use is established by this academic prototype.

