# Phase 7 — final FB-RR model, testing and on-device (wearer) adaptation

Research prototype for an ESP32 + AD8232 student project. **Not a medical device; no diagnostic or clinical claim.**
- **Trained on** the 22 MIT-BIH development patients.
- **Tested by** patient-grouped cross-validation and integrity checks.
- **Not used:** the frozen MIT-BIH test set, INCART, and the reserved SVDB.
- **Protocol:** `phase7/PREREGISTRATION.md`, Amendment 3, written before any adaptation result.

## 1. What the final model is

| Part | What it does | Members | Size |
|---|---|---|---|
| Template path | P6-T2: beat − own quarantine template, causal RR, template comparison features | 3 seeds (42, 1, 2), trained on all 22 patients (`phase6/final/P6-T2`, unchanged) | 48,085 parameters each |
| Fallback path | Causal RR-only model (no waveform), used whenever the template is invalid at prediction time | 3 seeds, trained on all 22 patients in Phase 7 (`phase7/final/FB-RR/rr_s*.pt`) | 1,285 parameters each |
| Wearer adaptation | Gain clamp: if the wearer's template amplitude is outside the training range (1.22–3.11 mV), the P6-T2 inputs are rescaled into it | label-free, causal, from earlier beats only | none (no learning) |

- **Decision per beat:** the mean softmax of the 3 template members if the template is valid, otherwise of the 3
  RR-only members.
- **Package:** `phase7/final/FB-RR/manifest.json` (checksums of all 12 files, configuration, adaptation settings).
- **Status:** retained as experimental; not promoted. On the selection seeds it fails the V-protection gate.

## 2. How it adapts to a new wearer without labels or retraining

1. **RR baseline.** A slow, robust RR baseline is built from the wearer's own previous intervals (rr_v2).
2. **Morphology template.** A template of the wearer's normal beat is built from earlier beats. Quarantine admission
   keeps ectopic beats out of it.
3. **Fallback.** Until the template is valid (median 10 beats ≈ 9 s), and whenever it becomes invalid (12 % of beats),
   the RR-only path classifies.
4. **Gain clamp (new, adopted).** It corrects gross amplitude-calibration errors using the wearer's own template.
5. **Polarity auto-flip (tested, rejected).** In MLII the normal QRS points down in a large share of beats for 207,
   118 and 108 (and some of 230). An automatic flip would corrupt correct recordings: it flipped 8.5 % of nominal
   beats and failed S protection. Polarity must be fixed by the electrode placement and checked at setup.

**Adaptation results** (out of fold; FB-RR with vs without adaptation; macro F1 over N, S, V; confirmation seeds):

| Signal condition | No adaptation | Gain clamp | Δ [95 % CI] | Polarity flip Δ [95 % CI] |
|---|---:|---:|---:|---:|
| Correct MLII | 0.6658 | 0.6665 | +0.0007 [+0.0000, +0.0017] | −0.0035 [−0.0151, +0.0042]; flips 8.5 % of beats |
| Inverted polarity | 0.6513 | 0.6534 | +0.0021 [−0.0000, +0.0061] | +0.0110 [−0.0105, +0.0367] |
| 0.5 × gain | 0.6709 | 0.6696 | −0.0014 [−0.0043, +0.0016] | −0.0030 [−0.0142, +0.0049] |
| **2 × gain** | 0.6397 | **0.6573** | **+0.0177 [+0.0030, +0.0369]**; normal→F 10.6 % → 2.4 % | −0.0015 [−0.0159, +0.0124] |

- **Decision (pre-registered rule): adopt the gain clamp** — safe on correct signals and it helps under a 2× gain
  error. Reject the polarity flip, and the gain + polarity combination.
- **The RR fallback already gives some robustness.** Under inverted polarity FB-RR loses only 0.015 against correct
  MLII; P6-T2 alone lost 0.033 (round 1).

## 3. Test results

**Performance estimate** (patient-grouped cross-validation, out of fold, seed means). The packaged configuration is
FB-RR + gain clamp; every patient is scored by models that never saw them.

| Seeds | Supported macro F1 (N,S,V,F) | Macro F1 N,S,V | S precision / recall | V precision / recall | N→S | N→V | N→F |
|---|---:|---:|---:|---:|---:|---:|---:|
| confirmation 3/4/5 (headline) | 0.509 ± 0.004 | 0.667 | 0.230 / 0.540 | 0.631 / 0.859 | 0.032 | 0.031 | 0.021 |
| selection 42/1/2 | 0.511 ± 0.001 | 0.665 | 0.208 / 0.585 | 0.657 / 0.846 | 0.040 | 0.027 | 0.020 |

- **Interval.** The patient-bootstrap 95 % interval of the level (FB-RR without adaptation) is 0.438–0.577.
- **Against P6-T2 alone:** +0.018 [+0.006, +0.036] on the confirmation seeds (round 2).
- **What remains weak:**
  - F is not detectable (one patient holds 90 % of F beats).
  - About 1 in 5 S predictions is correct; S precision is 0.21–0.23.
  - Patients 207, 230 and 201/202 stay weak.

**Integrity tests** (all passed):
- Fresh-process reload of all 6 members reproduces the saved reference predictions (max |Δ| 1.2e-7, argmax agreement
  1.0; `phase7/final/FB-RR/reload_verification.json`).
- The label-free signal path (`prepare_from_signal`) reproduces the training engine's arrays exactly on record 209.
- The adaptation factor and template validity at beat k never depend on beat k or later beats.
- RR-only inputs are unaffected by the waveform.
- Abstained beats stay in every denominator.
- Full suite: `pytest -q`.

**Smoke test** (integrity only, not an estimate):
`scripts/fbrr_predict.py --mitbih-dev-record 209` runs end to end on 3,005 beats. The first 84 beats and the template
gaps use the RR fallback. The final models have seen record 209 in training, so its numbers mean nothing as
performance.

## 4. How to use it

```powershell
# ECG captured from the ESP32 + AD8232: one column of calibrated millivolts at 360 Hz, one column of beat indices
.\.venv-gpu\Scripts\python.exe scripts\fbrr_predict.py --signal capture_mv.csv --beats beats.csv --out beats_pred.csv
# re-create the package from scratch
.\.venv-gpu\Scripts\python.exe scripts\phase7_final.py train
.\.venv-gpu\Scripts\python.exe scripts\phase7_final.py evaluate      # ~25 min (96 out-of-fold re-scorings)
.\.venv-gpu\Scripts\python.exe scripts\phase7_final.py package
.\.venv-gpu\Scripts\python.exe scripts\phase7_final.py verify
```

The output CSV gives, per beat: predicted class, the five probabilities, the path used (template / rr_fallback) and the
adaptation factor.

**Requirements the device data must meet:**
- 360 Hz;
- calibrated mV;
- an MLII-like placement with the normal QRS upright;
- beat positions from a QRS detector (still to be built and validated).

## 5. What this does not establish

- Performance on any new person, on another database or on AD8232 signals. No device data has been tested.
- Real-time behaviour with detected beats.
- Any F-class ability.
- Anything clinical.

The next real test is ESP32 + AD8232 recordings with independent beat labels, evaluated by person under a frozen
protocol (checklist in `PHASE7_REPORT.md` §8), or a one-time evaluation on the reserved SVDB.
