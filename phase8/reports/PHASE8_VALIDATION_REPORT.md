# Phase 8 validation report — real-time pipeline, bounded improvement loop, ESP32 package

Research prototype for the ESP32 + AD8232 graduation project. **Not a medical device; no diagnostic claim; not
independently validated.**
- **Data:** the 22 MIT-BIH development patients, out of fold, 5 patient-grouped folds. Headline = seeds 3/4/5.
- **Never used:** the frozen MIT-BIH test set, INCART and the reserved SVDB.
- **Protocol:** `phase8/PREREGISTRATION.md`, written before any Phase-8 result.

## 1. Executive summary

- **Phase 7 reproduced exactly** from saved predictions (supported macro F1 0.5089, macro F1 N,S,V 0.6665). The
  Phase-7 package checksums and reload check pass. It is kept unchanged as the rollback baseline.
- **A complete causal pipeline now runs without expert beat positions:** filter → QRS detector → RR → template →
  FB-RR → quality rule.
  - **Detector:** sensitivity **99.54 %**, positive predictivity **99.23 %** on 23 development records; 93 % of beats
    within 10 ms; median decision delay 233 ms.
  - **Streaming replay** gives identical labels to offline processing (no future data). Median output latency is
    0.85 s with 1-s packets.
- **Automatic detection costs little overall:** macro F1 N,S,V 0.667 → 0.651 (Δ −0.016, 95 % CI [−0.057, +0.006]).
  S recall bears the cost (0.540 → 0.460).
- **The main practical weakness is alarm burden:** about 396 false alarms per hour (detected beats, clean),
  concentrated in six patients. Noise makes it worse: motion artefacts give about 960/h.
- **Improvement loop:** 4 rounds run; the loop stopped because no evidence-supported candidate remained.

  | Round | Change | Outcome |
  |---|---|---|
  | C3 | report "uncertain" instead of the unsupported F/Q classes | **adopted**: false alarms 396 → 293 /h, no S/V loss |
  | Quality rule | flat line / saturation / extreme amplitude → "unreliable" | **adopted**: removes 62–84 alarms/h under lead-off |
  | C1 | average the template and RR paths | **experimental**: +0.022 N,S,V but patient 124's V recall 0.98 → 0.58 |
  | C4 | noise-augmented training | **experimental**: clean +0.017 [+0.003, +0.029], p = 0.02, but V recall −0.025 and patient 215 V −0.51 |
  | C2 | probability calibration | **rejected**: calibration got worse |
  | C5 | detector-aware training | not triggered |

  **No new model passed the promotion gates.** The accepted Phase-8 system is the Phase-7 weights plus the two
  adopted output policies.
- **ESP32 package:**
  - C99 inference for all six networks plus the causal RR features, verified against PyTorch on PC (identical
    classes; max |Δp| 5.4e-7).
  - Acquisition firmware example (360 Hz, lead-off, ring buffer, serial).
  - The six-member model needs 578 KiB of flash as float32.
  - **Not compiled for or measured on an ESP32** (no ESP32 core installed, no board).

## 2. The causal real-time pipeline

| Component | Implementation | Measured |
|---|---|---|
| Filter | causal 2nd-order Butterworth 0.5–40 Hz, persistent state | identical to training preprocessing |
| QRS detector | `src/ecgml/p8qrs.py`: Pan–Tompkins family, literature parameters fixed in advance (5–15 Hz, derivative, squaring, 150 ms integration, adaptive thresholds, 200 ms refractory, T-wave slope test, search-back) | Se 0.9954, +P 0.9923 (TP 52,857, FP 408, FN 242); timing error median +2.8 ms, 95th percentile 30.6 ms |
| Beat matching | EC57-style, ±150 ms | — |
| Features and model | `src/ecgml/p7deploy.py` `prepare_from_signal` + FB-RR + gain clamp | reproduces the training engine exactly (test) and the saved Phase-7 predictions exactly (argmax agreement 1.0) |
| Quality rule | flat (std < 0.02 mV over 1 s), saturation, peak-to-peak > 8 mV in [beat − 2 s, beat + 350 ms] → "unreliable" | catches lead-off of about ≥ 1.5 s; not motion, EMG or baseline wander |
| Streaming | `scripts/phase8_replay.py`: 1-s packets | streamed = offline (280/280 and 185/185 beats); latency median 0.85 s, p95 1.29 s |

**Detector weak records:**
- 207: 347 false detections in a ventricular-flutter episode, which is annotated as non-beats;
- 203: 90 missed beats (AF with multiform PVCs);
- 201: 50 missed beats;
- 118: +33 ms fiducial offset (negative-dominant QRS).

## 3. Expert vs detected beat positions (clean; seeds 3/4/5; missed beats count as misses)

| Positions | Supported macro F1 | Macro F1 N,S,V | S P / R | V P / R | N→S | N→V | N→F | False alarms/h | Answered |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Expert | 0.509 | 0.667 | 0.230 / 0.540 | 0.631 / 0.859 | 0.032 | 0.031 | 0.021 | 352 | 1.000 |
| Detected | 0.496 | 0.651 | 0.217 / 0.460 | 0.618 / 0.840 | 0.031 | 0.033 | 0.023 | 396 | 0.995 |
| Detected + adopted policies (C3) | 0.488 | 0.651 | 0.217 / 0.460 | 0.618 / 0.840 | 0.031 | 0.033 | 0 | 293 | 0.971 |

- **Detected − expert:** macro F1 N,S,V −0.016 [−0.057, +0.006]; alarms +43/h [−5, +105].
- The supported macro F1 of the policy row falls because F is no longer predicted at all; F was not learnable anyway.

## 4. Noise stress (synthetic, seeded; detected beats; seeds 3/4/5)

| Condition | Macro F1 N,S,V | Δ vs clean [95 % CI] | False alarms/h |
|---|---:|---:|---:|
| Clean | 0.651 | — | 396 |
| Baseline wander | 0.586 | −0.064 | 765 |
| 50 Hz mains | 0.648 | −0.002 | 345 |
| EMG 6 dB | 0.574 | −0.077 | 456 |
| Motion | 0.550 | −0.101 [−0.145, −0.071] | 960 |
| Lead-off 5 s/min | 0.578 → 0.586 with the quality rule | −0.073 | 487 → 414 with the rule |

Full tables with expert positions and with and without the quality rule are in `phase8/results/e2e_metrics.json`.

## 5. Improvement loop

Full leaderboard: `phase8/results/PHASE8_LEADERBOARD.csv` and `.md`.

| Round | Hypothesis (evidence) | Δ vs Phase 7, confirmation [95 % CI] | Failed gates | Decision |
|---|---|---|---|---|
| C1 GATE-AVG | RR-only right on many template errors | supported +0.010 [−0.012, +0.044]; N,S,V +0.022 [−0.005, +0.063]; S precision 0.230 → 0.284 | G3, G8 (124 V 0.98 → 0.58); G6 on selection | retain as experimental |
| C2 CAL | probabilities uncalibrated | decisions unchanged; ECE 0.021 → 0.032, Brier 0.161 → 0.168 | — | reject |
| C3 UNSUP-ABST | F/Q outputs almost always wrong | alarms 352 → 261 /h (expert), 396 → 293 /h (detected); S/V recall unchanged | — | **adopt (output policy)** |
| C4 NOISE-AUG | EMG/BW degrade classification | clean: supported +0.017 [+0.003, +0.029], p = 0.020 (selection +0.012 [+0.002, +0.021], p = 0.040) | **G6** (V recall −0.025; −0.013 on selection), **G8** (215 V −0.51) | retain as experimental |
| C5 DETECTOR-AWARE | detection degrades classification | trigger (−0.03) not met: −0.016 | — | not run |

**Notes on C4 under noise** (detected beats):
- baseline wander +0.040 [+0.016, +0.069];
- EMG no change;
- mains −0.017, with false alarms +103/h (CI excludes 0);
- V recall lower in every condition.

C4 is a real trade-off, not a free improvement, and it fails ventricular protection.

**Why the loop stopped (stop rule 3).** No candidate in the pre-registered pool remains evidence-supported. A
"patient-safe" variant of C1 or C4 would be designed around one or two patients (124, 215). Tuning on those same
patients is exactly the patient-level over-fitting the protocol forbids, so it is left as a pre-registered proposal
for new data.

## 6. Targets vs achieved (detected beats, clean, seeds 3/4/5, adopted policies)

| Metric | Target | Achieved | Status |
|---|---|---:|---|
| Supported macro F1 (N, S, V, F) | ≥ 0.80 | 0.488 (0.651 over N,S,V) | not met |
| V recall | ≥ 0.90 | 0.840 | not met |
| V precision | ≥ 0.80 | 0.618 | not met |
| S recall | ≥ 0.80 | 0.460 | not met |
| S precision | ≥ 0.70 | 0.217 | not met |
| Normal-beat false alarms | substantially lower than Phase 7 | 293/h vs 396/h (−26 %) | partly met: still far too many for practical monitoring |
| Real-time compatibility | demonstrated | causal streaming replay, identical to offline; latency 0.85 s | met in simulation; not on hardware |
| Unseen-patient performance | independently validated | out-of-fold development only | **not met**: needs new patients |
| ESP32 deployment | measured and verified | C verified on PC; firmware example | **not met**: no device measurement |

**What would be needed:**
- many more independent patients with S, F and rhythm variety (AF/flutter, pre-excitation, bundle-branch block,
  junctional rhythm);
- an untouched external test (the reserved SVDB, opened once under a frozen protocol);
- labelled ESP32 + AD8232 recordings;
- an on-device port of the detector and template features.

## 7. Limitations

- Development data only, from 22 patients reused since Phase 2; the confirmation seeds reuse them.
- The noise is synthetic, not real AD8232 artefacts.
- Detector parameters are literature values, not tuned, but the detector has only been evaluated on these 23 records.
- Device timing, RAM and power are not measured; the firmware is not compiled.

## 8. Reproduction

```powershell
.\.venv-gpu\Scripts\python.exe scripts\phase8.py detect          # QRS detector vs annotations
.\.venv-gpu\Scripts\python.exe scripts\phase8.py e2e             # out-of-fold end to end, 6 signal conditions (~15 min)
.\.venv-gpu\Scripts\python.exe scripts\phase8.py metrics
.\.venv-gpu\Scripts\python.exe scripts\phase8.py rounds          # C1-C3
.\.venv-ml\Scripts\python.exe scripts\phase8_train.py build P8-C4
foreach ($s in 42,1,2,3,4,5) { .\.venv-gpu\Scripts\python.exe scripts\phase8_train.py run P8-C4 --seed $s }
$env:PHASE8_TAG='_C4'; $env:PHASE8_T2_DIR="$PWD\phase8\runs\P8-C4"; .\.venv-gpu\Scripts\python.exe scripts\phase8.py e2e; Remove-Item Env:PHASE8_TAG, Env:PHASE8_T2_DIR
.\.venv-gpu\Scripts\python.exe scripts\phase8.py c4
.\.venv-gpu\Scripts\python.exe scripts\phase8_export.py export; .\.venv-gpu\Scripts\python.exe scripts\phase8_export.py verify
.\.venv-gpu\Scripts\python.exe scripts\phase8_replay.py --record 209 --seconds 180
.\.venv-ml\Scripts\python.exe scripts\phase8_report.py
.\.venv-ml\Scripts\python.exe -m pytest -q
```
