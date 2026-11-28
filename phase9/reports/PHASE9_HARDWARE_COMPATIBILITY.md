# Phase 9 — hardware compatibility (what was and was not tested)

Research prototype for the ESP32 + AD8232 project; **not a medical device**. The five hardware levels are reported
separately, because passing one says nothing about the next.

| Level | What it means | Phase 9 status | Evidence |
|---|---|---|---|
| 1. Python simulation | the full causal pipeline (filter → QRS detector → RR → template → FB-RR) on recorded ECG | **Done** on 20 SVDB recordings (plus all 78 records secondary), ECG1 and ECG2, clean and with BW / EMG noise | `results/raw/`, `results/PHASE9_METRICS.json` |
| 2. C verification on PC | the exported C99 inference (`phase8/esp32/fbrr_infer.c`, unchanged) gives the same outputs as PyTorch | **Done, passed** on SVDB-derived inputs (below), in addition to the Phase-8 check on development beats | `esp32_check/verification_svdb_pc_msvc.txt` |
| 3. ESP32 compilation | the C code and the firmware build with the ESP32 toolchain | **Not done.** The ESP32 Arduino core / ESP-IDF is not installed on this PC; the brief forbids installing large toolchains without asking | — |
| 4. ESP32 execution | inference runs on the board; latency, RAM, flash and power are measured | **Not done.** No board attached | — |
| 5. AD8232 acquisition | real signals from the AD8232 with independent beat labels | **Not done.** No hardware, no labelled device recordings | — |

## Level 2 detail: C inference on SVDB-derived inputs (PC, MSVC 2022 x64, `/O2`)

- **Test inputs:** 600 detected beats, 30 from each of the 20 selected recordings (ECG1). They were built by the Phase 9
  pipeline: resampled to 360 Hz, detector beat positions, gain-adapted P6-T2 inputs.
- **RR path:** the C code recomputed the 14 causal RR features itself from the detector beat positions of record 892
  (2,837 beats).

| Check | Result |
|---|---|
| P6-T2 members 0 / 1 / 2: max \|Δp\| vs PyTorch | 3.87e-7 / 4.77e-7 / 5.66e-7; argmax agreement 1.0000 on all 600 beats |
| RR features (C, beat by beat) vs Python | max relative difference 2.08e-7 over 2,837 beats |
| RR-only members 0 / 1 / 2 | max \|Δp\| 2.98e-7 / 2.68e-7 / 2.98e-7; argmax agreement 1.0000 |
| Overall | `VERIFICATION PASSED` |

The sources were compiled from `phase8/esp32/` without modification. The build products and vectors are in
`phase9/esp32_check/`.

**What this shows and does not show.** On new-subject inputs the C port computes the same function as the Python
model, so the external results in this phase would carry over to the C implementation. It shows nothing about
ESP32 timing, memory, numerical behaviour of the Xtensa FPU, or AD8232 signals.

## Compatibility gaps between SVDB and the target device

| Aspect | SVDB | Model / device | Consequence |
|---|---|---|---|
| Sampling rate | 128 Hz | trained at 360 Hz; firmware samples at 360 Hz | Resampled offline (`resample_poly(x, 45, 16)`, ≈ 80 ms look-ahead). A 360 Hz device needs no resampling. The 128 Hz cost is measured separately on development data (validation report §6). |
| Lead | `ECG1` / `ECG2`, undocumented | trained on MIT-BIH MLII; AD8232 placement is user-defined | Lead mismatch is expected. The per-record QRS polarity and amplitude are listed in `PHASE9_PATIENT_LEVEL_ANALYSIS.md`. |
| Amplitude | calibrated mV (gain 200 adu/mV) | needs calibrated mV | Same contract; the gain clamp handles gross errors only. |
| Resolution | 10-bit | ESP32 ADC 12-bit (non-linear, noisy) | Not tested. |
| Noise | Holter noise; `~` / `|` quality annotations | AD8232 motion, electrode and mains noise | Synthetic BW / EMG tests only. |

## Memory and compute (from Phase 8 `budget.json`; calculated, not measured)

- **Weights:** six-member FB-RR 578 KiB of float32 weights (one P6-T2 member 188 KiB, one RR-only member 5 KiB).
- **Activations:** about 27 KiB RAM.
- **Compute:** 0.89 M multiply-accumulates per beat per P6-T2 member.
- **Still Python-only:** the template features and the QRS detector. On-device inference of the full pipeline
  therefore still needs those ports (Phase 8 README).

## Before any hardware claim

1. Install the ESP32 toolchain (with the user's agreement), compile `fbrr_infer.c` and `fbrr_acquire.ino`, and record
   flash/RAM.
2. Run the verification vectors on the board and compare with PyTorch, as in level 2.
3. Measure the per-beat latency and power.
4. Record AD8232 signals with independently labelled beats (for example a simultaneous reference ECG with expert
   annotations) and evaluate them under a pre-registered protocol.
