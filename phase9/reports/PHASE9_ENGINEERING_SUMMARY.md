# Phase 9 — engineering summary

Frozen Phase-7 FB-RR model, external test on SVDB, 2026-11-18. **Decision: FAIL.** Research prototype; not a medical
device. Details: `PHASE9_EXTERNAL_VALIDATION_REPORT.md`.

1. **Genuinely independent new patients obtained:**
   - **20 new recordings, none from the training data.** Their independence from one another **could not be
     verified**: SVDB documents no subject identity.
   - They are "presumed distinct, not verified", so this is **not** a claim of 20 independently validated patients.
   - Screening:
     - 13 of 78 recordings were excluded by the pre-registered duplicate screens (12 chance RR matches, 1 possible
       same-subject pair, 829/877).
     - There is no overlap with the 22 MIT-BIH development records.
     - The frozen MIT-BIH test records could not be screened.
2. **Recordings selected:** the top 20 eligible recordings by S + V count: 892, 854, 881, 870, 868, 860, 822, 869,
   821, 866, 861, 879, 863, 859, 855, 891, 885, 823, 880, 841.
3. **Beats evaluated (primary):** 53,021 scored reference beats, 9.98 h.
   - By class: N 40,187, S 7,015, V 5,792, F 0, Q 27.
   - Plus 129 false detections.
   - Secondary runs: ECG2, oracle beats, BW/EMG noise, all 65 eligible and all 78 recordings.
4. **All 20 evaluated?** Yes, all 20 end to end and with oracle beats, on both leads and under both noise types.
5. **External performance** (detected beats, ECG1, pooled; 95 % record-bootstrap CIs):
   - supported macro F1 (= N,S,V) **0.745** [0.673, 0.806]; record-equal mean 0.690;
   - N P/R 0.943 / 0.893; **S 0.640 / 0.550; V 0.692 / 0.763**;
   - F not evaluable (no reference beats); Q 0 / 27 correct.
   - **The macro F1 is above development (0.651) mainly because the selection is ectopy-rich.** At the development
     class mix, S precision would be 0.195.
6. **False alarms:** **441 per hour** [284, 619], of which 2,126 are N beats called F.
   - With the adopted Phase-8 output policies: 228 per hour.
   - Range across recordings: 6 to 1,523 per hour.
7. **Automatic beat detection:** yes, it worked. Sensitivity 99.87 %, positive predictivity 99.76 % (70 missed, 129
   false).
   - Detected vs oracle macro F1 +0.014 [−0.002, +0.029].
   - V recall is lower with detected beats: −0.043 [−0.071, −0.013].
8. **Promotion gates:** **not passed.** 0 of 5 met (V recall 0.763 < 0.90, V precision 0.692 < 0.80, S recall
   0.550 < 0.80, S precision 0.640 < 0.70, macro F1 0.745 < 0.80) → **FAIL**.
9. **ESP32 hardware testing:** **not completed.**
   - The C inference matches PyTorch on 600 SVDB-derived beats (PC, MSVC; max |Δp| < 6e-7).
   - ESP32 compilation, ESP32 execution and AD8232 acquisition were not done (no toolchain, no board).
10. **Remaining before Phase 10:**
    - **A new external test set.** SVDB is now consumed.
    - **Model work on development data only:** RR-fallback alarms, non-premature S beats, and patient-specific V
      failures (868, 880).
    - **Packaging:** keep the F/Q suppression; give the first beat "no output" instead of NaN → N.
    - **Device ports:** the QRS detector and template features in C.
    - **ESP32 work:** toolchain install (with your agreement), on-device verification and timing, and labelled
      AD8232 recordings.

**Integrity:**
- The model package checksums are unchanged before and after the evaluation, and no training ran.
- No Phase 6–8 file changed (protect verify: unchanged).
- Tests: 143/143 passed, 50 of them new for Phase 9 (`phase9/logs/test_execution.log`).
- The 128 Hz sampling-rate control on development data shows Δ ≈ 0, so resampling does not explain the gap.
