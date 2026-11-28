# Phase 7 — single-channel checks, template fallback and S/V error analysis

**Scope and rules.**
- Machine-learning pipeline only; no firmware was changed.
- MIT-BIH development patients only: 22 patients, 53,111 beats, the same 5 patient-grouped folds and seeds as
  Phase 6. The frozen MIT-BIH test set and INCART (and everything derived from INCART) were never read.
- Phase-4/5/6 files were only read. All new work lives in `phase7/`, plus new files `src/ecgml/p7.py`,
  `scripts/phase7*.py` and `tests/test_phase7.py`; no existing source file was edited.
- The protocol and an amendment were written before the results they govern (`phase7/PREREGISTRATION.md`).
- Research prototype; no clinical or diagnostic claim. No untouched external ECG dataset is approved and available,
  so **external testing remains future work.**

**Decision rule** (fixed before any Phase-7 result):
- The Phase-6 gates G3–G8 are used unchanged, against P6-T2 on matching seeds.
- A candidate is promoted only if it passes them on the **selection seeds (42/1/2) and, separately, on the
  confirmation seeds (3/4/5)**.
- A patient-bootstrap interval that excludes zero on the confirmation seeds is required before calling anything a
  "demonstrated" improvement.

## 1. Audit of the existing result (A)

Full audit: `phase6_1/reports/PHASE6_1_EVIDENCE_AUDIT.md`.

- **Reproduction.** All 33 Phase-6 metric files and 11 gate files reproduce exactly from the saved out-of-fold
  predictions. The Phase-7 harness reproduces P6-T2 seed 42 **bit-for-bit**, and its data caches are byte-identical.
- **The "inconsistent" numbers are different seed sets and statistics, not miscalculations:**
  - 0.496 / 0.564 / 0.874 / +0.020 are the selection seeds 42/1/2, the seeds used to pick P6-T2;
  - 0.493 / 0.546 / 0.863 / +0.014 pool all six seeds;
  - the paired gains are a fold-mean statistic, not the pooled difference.
  - The claims check of 167 statements found 16 minor slips (rounding, an off-by-one count, unstated definitions,
    one unsupported "real").

**Corrected P6-T2 headline (confirmation seeds 3/4/5 vs E602 on matching seeds):**

| | E602 (P6-R0R) | P6-T2 (P6-T2R) | Δ | Patient-bootstrap 95 % CI |
|---|---:|---:|---:|---:|
| Supported macro F1 (N, S, V, F) | 0.4851 ± 0.0061 | 0.4899 ± 0.0075 | **+0.0048** | [−0.0100, +0.0209]; exact p = 0.54 |
| Macro F1 over N, S, V | 0.6333 | 0.6406 | +0.0073 | [−0.0114, +0.0256] |
| S recall | 0.511 | 0.528 | +0.017 | [−0.027, +0.037] |
| V recall | 0.804 | 0.852 | +0.048 | [−0.007, +0.111] |
| N→S / N→V | 0.0329 / 0.0370 | 0.0318 / 0.0438 | −0.0012 / **+0.0068** | N→V exceeds the +0.005 gate |

**Status.**
- P6-T2 fails G3 and G6 on these seeds. Its performance gain over E602 is **not demonstrated**.
- Its V-contamination reduction (0.39 % → 0.14 % of template beats) is real.
- It stays the working reference because its template is cleaner and its performance is statistically
  indistinguishable from E602.

## 2. Experiments and decisions

Each experiment changes one thing against P6-T2. The fold models, folds, seeds and beats are the same throughout.
Δ values are against P6-T2 on matching seeds, with paired patient-cluster bootstrap intervals (20,000 replicates).

| ID | Hypothesis and exact change | Seeds | Supported macro F1 | Δ vs P6-T2 [95 % CI] | Failed gates | Decision |
|---|---|---|---:|---:|---|---|
| P7-R0 | Harness reproduction: P6-T2 config in `phase7/` | 42 | 0.4933 | bit-identical | — | **pass** (reproduction) |
| P7-H0 | Template-free model = E101 inputs (z-scored beat + causal RR + amplitude) | 42/1/2 · 3/4/5 | 0.419 · 0.430 | −0.077 [−0.163, +0.013] · −0.060 [−0.143, +0.028] | all | not usable alone (S recall 0.45 vs 0.56; N→V 0.10) |
| **P7-SW** | **Validity switch: P6-T2 where its template is valid at prediction time, else P7-H0** | 42/1/2 · 3/4/5 | 0.506 · 0.504 | +0.0099 [−0.0066, +0.0255], p = 0.18 · **+0.0141 [−0.0027, +0.0286], p = 0.056** | G3 on selection (3/5 folds) · none on confirmation | **not promoted** (fails the selection-seed gates); promising |
| P7-D1 | + `rr_ref`: RR features against a baseline that abrupt premature runs cannot pull down (amendment 1) | 42/1/2 | 0.502 | +0.0059 [−0.0041, +0.0199], p = 0.38 | G3 (fold-mean +0.0106 but 3/5 folds) | **rejected**; confirmation seeds not run, by protocol |
| P7-C2 | Same pipeline trained and tested on the second MIT-BIH channel (V1; V5/V4 in two records) | 42/1/2 | 0.433 | −0.063 [−0.109, −0.032], p < 0.001 | all | characterisation: much worse than MLII |
| P7-L1 | P6-T2 fold models (trained on MLII) applied to the second channel | 42/1/2 · 3/4/5 | 0.427 · 0.413 | −0.069 · −0.077 | all | lead mismatch is costly |
| P7-L2 | P6-T2 fold models on −1 × / 0.5 × / 2 × MLII | 42/1/2 · 3/4/5 | see §3 | macro F1 over N,S,V −0.036 / −0.007 / −0.023 (selection) | several | polarity and gain must be controlled |

Complete metrics are in the generated files:
- `PHASE7_EXPERIMENTS.csv`: per-class precision/recall, N→S/N→V/N→F, runtime, Δ and CIs.
- `PHASE7_CONFUSION_MATRICES.csv`, `PHASE7_PER_PATIENT.csv`, `PHASE7_RHYTHM_CONTEXT_ERRORS.csv`.
- `phase7/data_analysis/tables.md` and `phase7_analysis.json`: all tables and every gate value.

## 3. B — One ECG channel, and which MIT-BIH channel is closest to the AD8232

- **The pipeline already uses one channel consistently.**
  - Every Phase 1–7 model reads only MLII, selected by name; record 114 stores MLII as its second channel.
  - The data loader refuses any record without MLII.
  - There is no multi-lead input anywhere.
- **The second MIT-BIH channel is not one lead.** It is V1 in 21 records, V5 in record 114 and V4 in record 124. All
  MIT-BIH leads are *modified* Holter chest placements, recorded 1975–79.
- **Results:**
  - **Trained on MLII, tested on the second channel (P7-L1):** N/S/V macro F1 −0.09 to −0.10. V F1 drops by about
    0.2, N→V rises to about 0.10, and patient 116's V recall falls 0.97 → 0.03.
  - **Trained and tested on the second channel (P7-C2):** −0.063 against MLII (interval excludes zero). V recall is
    0.72 vs 0.87, and 10 patients lose more than 0.15 V or S recall.
  - The relative "beat − own template" representation does **not** make the model lead-independent. The second
    channel also gives a poorer template: 72.6 % valid coverage vs 87.6 % on MLII.
- **Closest channel to an AD8232 setup: MLII.**
  - MLII is a modified limb lead II: negative electrode near the right shoulder/infraclavicular area, positive
    electrode low on the left torso.
  - The common 3-electrode AD8232 arrangement (right-arm, left-side and right-leg-drive electrodes on the torso) can
    approximate it when the positive electrode is placed low on the left chest or abdomen.
  - **It will not be identical**: different electrodes, contact, amplifier, filters, sampling and people. MLII is the
    *closest available* training lead, not an equivalent one. A V1-like chest placement would need a model trained on
    V1-type data, and P7-C2 shows that such a model is weaker on these data.
- **Polarity and gain (P7-L2; same trained models):**
  - **Inverted polarity:** N/S/V macro F1 −0.036 [−0.068, −0.008]; V F1 −0.08; N→V 0.038 → 0.064.
    - The four-class score *rises* (+0.024) only because F predictions drop sharply (N→F 0.026 → 0.006, F precision
      0.025 → 0.25). The F component is not trustworthy (§1 of the Phase 6.1 audit).
    - This is why N/S/V macro F1 is reported next to the supported macro F1 from now on.
  - **0.5 × gain:** small loss (N/S/V −0.007); V recall −0.045 to −0.062; patient 106 V −0.22 to −0.39.
  - **2 × gain:** −0.023, and **12–14 % of normal beats are called F**. The two mV amplitude features drive F.
  - **Consequence for the device:** polarity must be fixed, and the AD8232 output must be converted to input-referred
    millivolts with a measured gain.

## 4. C — Causal fallback for an invalid template

- **The problem.**
  - The quarantine template is invalid for **12.3 %** of beats: 6,541 beats, made up of record starts (median first
    valid template after 10 beats ≈ 9 s), resets and long ectopic or irregular stretches (median 26 beats ≈ 20 s).
  - On those beats P6-T2 sees neutral template inputs and labels **31 % of normal beats V** (confirmation seeds).
  - The template-free model (P7-H0) needs no morphology history. Its RR baseline was ready on 98.6 % of these beats.
- **The switch rule.** "Use P6-T2 if its template is valid at prediction time, else P7-H0."
  - Validity for beat k is computed from beats before k only (tested: `tests/test_phase7.py`).
  - Nothing was tuned.
- **Effect where the switch acts (confirmation seeds):**
  - **Invalid-template beats:** N→V 0.309 → 0.206; V precision 0.48 → 0.60; V recall 0.85 → 0.89; N/S/V macro F1
    0.468 → 0.521. Cost: **N→S 0.005 → 0.044** on these beats (the risk named in advance).
  - **First ~10 beats of every record** (438 beats): V recall 0.48 → 0.77; N→V 0.31 → 0.17.
- **Overall:**
  - The point estimate improves on **all six seeds**: +0.005, +0.014, +0.011 on selection; +0.011, +0.022, +0.009 on
    confirmation.
  - V precision 0.551 → 0.614; overall N→V 0.044 → 0.034; N→S +0.0036 (within the +0.005 gate).
- **Coverage and recovery.**
  - The template path covers 87.7 % of beats and the fallback the remaining 12.3 %.
  - P6-T2 also outputs a label for 100 % of beats, but on that 12.3 % it degrades badly. With the switch, every beat is
    classified by a model built for its situation.
  - Template recovery itself is unchanged (it is the same template): median invalid stretch 26 beats, record start
    about 9 s.
- **Decision.**
  - Not promoted: G3 fails on the selection seeds (fold-mean +0.0073, 3/5 folds), and neither seed group's interval
    excludes zero (confirmation p = 0.056).
  - It is the most promising lead from this phase: mechanistically explained, consistent across seeds, and fixing a
    failure that matters on a device, where every power-up, electrode movement and noisy stretch resets the template.
  - It needs new patients to confirm.
- **Cost of the switch.** Two networks instead of one: about 0.9 M multiply-accumulates more per beat when the
  fallback runs, and about 47k extra parameters.

## 5. D — S and V errors by patient and rhythm context

Labels and MIT-BIH rhythm annotations were used only after the fact. Rhythm codes: (N normal, (SVTA
supraventricular tachyarrhythmia, (AFIB atrial fibrillation, (AFL flutter, (NOD nodal, (B bigeminy, (VT ventricular
tachycardia, (IVR idioventricular, (PREX pre-excitation. Confirmation seeds, P6-T2.

- **Missed S beats** (47 % of S beats are missed):
  - 44 % of misses are in patient 209 (SVTA), 27 % in 201/202, 15 % in 207.
  - **52 % of the missed S beats are not premature against the RR baseline** (recall 0.25 for those, vs 0.67 for
    premature S). 58 % are inside runs of ≥ 3.
  - **Mechanism, verified per beat:** in sustained SVT runs the 32-interval median baseline adapts. In 209, S beats
    at run positions 0–9 have RR/baseline 0.62–0.78; from position 10 on, 0.96, and recall falls to 0.20.
  - 124's S beats are junctional beats inside a nodal rhythm (recall 0.06).
- **Missed V beats:**
  - 85 % of misses are in 207 (bundle-branch block and an idioventricular rhythm; recall 0.11), 223 (0.65) and 106
    (0.75).
  - VT runs have recall 0.60, IVR 0.29, and late or on-time V beats 0.17 / 0.79.
- **False S** (1,521 per seed): 36 % from 201/202; 15 % of normal beats in AF are called S.
- **False V** (2,098 per seed):
  - 36 % from 203 (AF/flutter, multiform PVCs, template coverage 30 %);
  - 30 % from 230, where 47 % of pre-excited (WPW) normal beats are called V;
  - 17 % of AF normal beats are called V.
- **One justified change was tested (P7-D1, pre-registered as amendment 1).**
  - It keeps the RR reference from adapting to abrupt runs.
  - It did what it was designed to do: S beats at run position ≥ 10 called S 0.29 → 0.38; SVTA S beats 0.46 → 0.53;
    207 S 0.37 → 0.48; 209 S 0.51 → 0.57.
  - It also did the predicted harm: normal beats in atrial flutter called S 0.06 → 0.13.
  - Net: +0.006 [−0.004, +0.020]; fails G3 (3/5 folds). **Rejected.** The AF/flutter interaction must be solved
    before run-resistant baselines can help, for example with an irregularity-aware reference.
- **F is unresolved.** No Phase-7 change targeted F; 90 % of the F beats are one patient.

## 6. E — Model size, inference cost and what an ESP32 still needs

- **One P6-T2 member:**
  - 48,085 parameters: 188 KiB float32, about 47 KiB int8;
  - 0.89 M multiply-accumulates per beat;
  - largest activation 13.5 KiB; template history 16.9 KiB.
- **The frozen final model averages 3 members:** 563 KiB float32, 2.67 M MAC per beat. A single member, or int8,
  should be evaluated if memory or latency is tight.
- **Desktop references** (not ESP32 numbers): 0.86 ms per beat per member (1 CPU thread, batch 1); template update
  0.29 ms per beat in Python.
- **Still needed before any on-device claim:**
  1. **A real-time QRS detector.** Every result here uses expert beat positions. Detection errors will shift windows
     and RR features; end-to-end evaluation on detected beats is required.
  2. **360 Hz sampling** with a hardware timer, or a validated anti-aliased resampler. The model has seen nothing
     else.
  3. **The same causal filter** (2nd-order Butterworth 0.5–40 Hz, `sosfilt` with persistent state, +2-sample
     window delay compensation), z-scoring, RR history (32 intervals) and template state, carried across packets.
  4. **Calibrated millivolts and fixed polarity** (§3).
  5. **A model runtime** (e.g. ESP-DL or TensorFlow Lite Micro):
     - operator coverage for Conv1d, BatchNorm, ReLU, MaxPool, AdaptiveAvgPool → fixed average pooling, and Linear;
     - quantisation with representative data;
     - measured on-device latency, RAM and flash;
     - agreement with the PC model on the same recorded beats.
  6. **Signal-quality and lead-off handling.** Use the AD8232 lead-off outputs; suppress output instead of defaulting
     to "normal"; reset template and RR state after a disconnection.
  - The firmware was not modified, and none of this has been measured on a device.

## 7. Plain-language summary

- **What improved:**
  - The analysis is now honest about uncertainty. P6-T2's gain over E602 shrinks to +0.005 on fresh seeds, and the
    interval includes zero.
  - Quarantine really does keep ventricular beats out of the patient template (−65 %).
  - A simple, causal fallback for the moments when the template is unusable reduced false ventricular alarms there by
    about a third and improved the overall score on all six seeds. It is promising but not yet proven.
- **What got worse or was found to be fragile:**
  - Quarantine leaves the template invalid more often, and the model then over-calls V.
  - The model is lead-specific, polarity-sensitive and amplitude-sensitive. Feeding it a different lead costs about
    0.07–0.10 macro F1; doubling the gain makes it call 12–14 % of normal beats F.
  - Making the RR reference resistant to SVT runs helped S detection in runs but caused false S in atrial flutter.
- **What remains unproven:**
  - Any real performance improvement since E602.
  - Behaviour on new patients, on another database, on an AD8232 signal, or with automatically detected beats.
  - F-beat detection.
  - Anything clinical.

## 8. Next-step checklist: validating with ESP32 + AD8232 data

1. **Write the protocol first**: hypotheses, metrics, decision thresholds, and which recordings are tuning vs test,
   by person. Follow your institution's rules for recording people; this is not a medical device and gives no
   diagnosis.
2. **Fix and photograph the electrode placement** that best approximates MLII:
   - negative/right-arm electrode below the right clavicle;
   - positive electrode low on the left rib cage/abdomen;
   - right-leg-drive electrode low on the right abdomen.
   Record the placement for every session.
3. **Characterise the analogue chain on the bench.** Measure the board's real gain and pass-band with a known
   millivolt-level input. Convert ADC counts to input-referred mV, check clipping, and log the lead-off pins.
4. **Sample at 360 Hz** from a hardware timer and log timestamps. Check jitter and dropped samples. Otherwise record
   at the device rate and resample offline with a proper anti-aliasing filter, never by relabelling the rate.
5. **Polarity and amplitude acceptance test** on a resting recording: dominant R wave positive; QRS peak-to-peak and
   width within the range of MIT-BIH MLII development beats. Reject or correct the session before inference.
6. **Run the identical causal pipeline offline on the captured files first** (filter → detector → windows → template →
   model), and compare its outputs with the PC model before porting.
7. **Add and evaluate a real-time QRS detector** against hand-checked beat positions: sensitivity, positive
   predictivity, timing error.
8. **Obtain independent beat labels.** Ideally record simultaneously with a validated ECG/Holter device whose beats
   are labelled by a qualified annotator. Without labels, only signal compatibility and false-alarm rates can be
   tested.
9. **Label-light tests first:**
   - S/V/F alarms per hour on resting, sitting, standing and walking recordings from people in sinus rhythm (alarms
     there are mostly false, but not always);
   - invalid-template share and recovery time after electrode movement;
   - behaviour after lead-off.
10. **Evaluate by person, never by beat.** Freeze the model, thresholds and preprocessing before opening the test
    persons. Report every metric with person-level uncertainty and with N/S/V macro F1 next to the four-class score.
11. **Only then port to the ESP32.** Quantise, verify ≥ 99 % agreement with the PC model on the captured beats, then
    measure latency, RAM, flash and power on the device.
12. **External generalisation stays future work** until a dataset or device recording set, chosen before it is
    opened, is used once under a frozen protocol.

## 9. Code, configs and commands

- **New code** (no existing source file edited):
  - `src/ecgml/p7.py`: opt-in channel/gain options, `rr_ref`, out-of-fold re-scoring, the switch.
  - `scripts/phase7.py`: CLI = Phase-4 engine on the `phase7/` root.
  - `scripts/phase7_analysis.py`, `scripts/phase7_tables.py`.
  - `tests/test_phase7.py`: 8 tests covering default-path equivalence, channel and gain hooks, switch rule,
    template-validity causality, `rr_ref` causality and behaviour.
- **Configs:** `phase7/configs/P7-R0, P7-H0, P7-C2, P7-D1, P7-L2-INV, P7-L2-G05, P7-L2-G2.json` (`_defaults.json`
  is a byte copy of Phase 6's).
- **Runs** (`phase7/runs/<ID>/`): out-of-fold predictions, metrics, per-fold checkpoints. Logs are in
  `phase7/logs/`.

```powershell
# environment: .venv-ml (CPU tools), .venv-gpu (training / torch)
.\.venv-ml\Scripts\python.exe scripts\phase7.py build P7-R0 P7-H0 P7-C2 P7-L2-INV P7-L2-G05 P7-L2-G2
.\.venv-gpu\Scripts\python.exe scripts\phase7.py run P7-R0 --seed 42          # reproduction check
foreach ($s in 42,1,2,3,4,5) { .\.venv-gpu\Scripts\python.exe scripts\phase7.py run P7-H0 --seed $s }
foreach ($s in 42,1,2) { .\.venv-gpu\Scripts\python.exe scripts\phase7.py run P7-C2 --seed $s; .\.venv-gpu\Scripts\python.exe scripts\phase7.py run P7-D1 --seed $s }
.\.venv-gpu\Scripts\python.exe scripts\phase7_analysis.py all                 # reproduce, switch, lead, channel, rhythm, d1, cost, report
.\.venv-ml\Scripts\python.exe scripts\phase7_tables.py
.\.venv-ml\Scripts\python.exe -m pytest tests\test_phase7.py tests\test_phase6_1.py tests\test_phase6.py -q
```

Training took about 35–45 s per fold on the RTX 3050 Ti; three seeds ran in parallel without changing results. The
P7-H0 seeds 42/1/2 are bit-identical to Phase-4 E101.

## 10. Limitations

- Development data only: 22 patients from one 1970s database, re-used across seven phases of model selection.
- Fresh seeds remove training-seed noise, not patient-level selection effects.
- The patient bootstrap has only 22 clusters, and its intervals are probably too narrow.
- Expert beat positions throughout; uncalibrated scores.
- F and Q are unsupported.
- No device data; the lead, polarity and gain tests are simulations on MIT-BIH, not AD8232 measurements.
