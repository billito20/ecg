# ESP32 acquisition firmware

Firmware for the device side of the Smart ECG Monitoring and Arrhythmia Detection System: an ESP32 DevKitC reads an AD8232 ECG module, shows the live trace and heart rate on an OLED, sounds a buzzer on alarms, and streams samples to the PC in the JSON-lines format defined in [`../HARDWARE.md`](../HARDWARE.md), so the Python side (`ecg/serial_adapter.py`) can consume them.

Status: **compiled and tested in the Cirkit Designer ESP32 simulator with a synthetic ECG. Not yet validated on real hardware or with real electrodes.** See `HARDWARE.md` for everything that must be done before live ML inference.

## Hardware and wiring

| Part | ESP32 pin |
|---|---|
| AD8232 OUTPUT | GPIO34 (ADC1, input-only) |
| AD8232 LO+ / LO- | GPIO32 / GPIO33 |
| AD8232 3.3V / GND | 3V3 / GND |
| 128x64 I2C OLED (SSD1306, 0x3C) SDA / SCL | GPIO21 / GPIO22 |
| OLED VDD / GND | 3V3 / GND |
| Passive piezo buzzer + / - | GPIO18 / GND |
| TP4056 OUT+ / OUT- (3.7 V Li-ion via B+ / B-) | 5V / GND |

Breadboard layout: two half breadboards side by side with the ESP32 DevKitC bridging them (one board is too narrow for the DevKitC). Cirkit Designer project: *Smart ECG Monitoring System - Breadboard*.

Hardware notes:
- The TP4056 output follows the cell voltage (3.0 to 4.2 V). The ESP32 runs from the 5V pin, but can reset near empty. For a final build, add a low-dropout 3.3 V regulator (e.g. HT7333 or MCP1700) feeding the 3V3 pin.
- Drive only a small passive piezo directly from GPIO18. An active or magnetic buzzer needs an NPN transistor.

## What the firmware does

- Samples at **360 Hz** from a hardware `esp_timer` in a dedicated FreeRTOS task (core 0). 360 Hz is the only rate the model and `serial_adapter` accept (`config.json` `fs`).
- Converts readings to **input-referred mV**: `mV = (pin_mV - AD8232_REF_MV) / AD8232_GAIN * 1000`, defaults 1650 mV and 1100 V/V (SparkFun AD8232). Measure both on your own board.
- Streams one JSON object per sample at **921600 baud**. 360 lines/s does not fit in 115200 baud.

  ```json
  {"timestamp_s":0.239041,"sample_value":0.989,"sampling_rate_hz":360,"signal_type":"ECG","units":"mV","lead":"MLII"}
  ```

  `timestamp_s` is acquisition time from `esp_timer`. Only packets go on the wire in JSON mode, so the parser never sees text.
- **Leads off** (LO+ or LO- high): sends nothing. The PC sees a gap and resets its filter, detector and buffer, as the contract requires. The OLED shows `LEADS OFF` and the buzzer beeps once a second.
- OLED: scrolling ECG trace (-1 to +2 mV), BPM, and `ALERT!` outside 50 to 120 BPM. The buzzer beeps on each beat while the rate is abnormal.
- On-device BPM uses a simple adaptive threshold for the display only. The ML pipeline does its own detection.

`lead` is sent as `MLII` because the adapter requires it. Place the electrodes to approximate MLII (RA right shoulder, LA lower-left torso, RL right lower torso) and document the placement. Changing the metadata does not make the signal MLII (see `HARDWARE.md`).

## Build options (top of the sketch)

| Option | Default | Meaning |
|---|---|---|
| `SIMULATE_ECG` | `0` | `1` = synthetic ECG instead of the AD8232 (75 BPM, then 140 BPM every 12 s). Used for the simulator, which has no AD8232 model. |
| `SERIAL_JSON` | `1` | `0` = Arduino Serial Plotter output (`ECG:<mV>,BPM:<n>`, 10 Hz) plus status and alarm messages |
| `SERIAL_BAUD` | `921600` | Must match `--baud` on the PC |

## Build and flash

1. Arduino IDE: add the boards URL `https://espressif.github.io/arduino-esp32/package_esp32_index.json`, then install **esp32 by Espressif Systems**.
2. Library Manager: install **Adafruit SSD1306** and **Adafruit GFX Library**.
3. Open `firmware/smart_ecg_monitor/smart_ecg_monitor.ino`, select **ESP32 Dev Module**, and upload.
4. On the PC, validate the stream:

   ```powershell
   .\.venv313\Scripts\python.exe -m ecg.serial_adapter --port COM3 --baud 921600
   ```

Every change to the firmware is compiled for the ESP32 by GitHub Actions (`.github/workflows/firmware.yml`), which also runs `tests/test_firmware_contract.py`.

## Simulation test results (Cirkit Designer, `SIMULATE_ECG=1`)

- OLED found over I2C, trace and BPM drawn, buzzer self-test at boot.
- 635 consecutive packets (1.76 s) checked against `validate_packet` rules: **0 rejected**. Sample interval 2.675 to 2.878 ms (mean 2.777 ms; the tolerance is ±0.694 ms).
- R-peaks at 0.239 s and 1.042 s: RR 0.803 s = **74.8 BPM** for the 75 BPM synthetic signal.
- Plotter-mode run: BPM 75, then 137 after the switch to 140 BPM, with `ALERT!` on the OLED and a buzzer alarm on each beat. No resets.
- An earlier single-loop version read 12 to 25 BPM, because the ~25 ms OLED refresh made it miss R-peaks. Moving sampling to its own timed task fixed this.

`sim_capture_cirkit.ndjson` is a verbatim excerpt of that serial output around an R-peak. The contract test replays it through `ecg.serial_adapter.validate_packet`.
