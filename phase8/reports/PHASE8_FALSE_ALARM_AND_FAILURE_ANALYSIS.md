# Phase 8 — false-alarm and failure analysis

**How these numbers were produced.**
- Development records only, processed end to end out of fold: each record is classified only by fold models that
  never saw its patient.
- Seeds 3/4/5. 11.52 hours of recording, 53,111 annotated beats.
- **False alarm:** any S, V, F or Q output for an annotated normal beat, or for a "beat" the detector invented.
  Abstained and missed beats are never alarms, but stay in every recall denominator.
- Sources: `phase8/results/e2e_metrics.json`, `rounds_C1_C3.json`, `qrs_detector.json`.

## 1. Alarm burden is the main practical weakness

| Pipeline (Phase-7 FB-RR + gain; seeds 3/4/5) | False alarms / hour | of which V / hour | N→S | N→V | N→F |
|---|---:|---:|---:|---:|---:|
| Expert beat positions, clean | 352 | 128 | 0.032 | 0.031 | 0.021 |
| Detected beats, clean | 396 | 154 | 0.031 | 0.033 | 0.023 |
| Detected beats, clean, **+ C3 (F/Q → "uncertain")** | **293** | 154 | 0.031 | 0.033 | 0 |

- **Scale.** About 4,200 normal beats per hour pass through the classifier (47,883 normal beats in 11.52 h). Even a 3 % false-alarm rate per class adds
  up to hundreds of alarms per hour, far too many for a monitor a person would tolerate.
- **Patients with the most false alarms** (detected beats, clean, alarms per hour):

  | Patient | Alarms/h | Rhythm and cause |
  |---|---:|---|
  | 203 | 2,579 | AF/flutter, multiform PVCs: normal beats called V while the template is invalid |
  | 230 | 1,393 | intermittent pre-excitation (WPW): normal beats called V |
  | 108 | 834 | noisy recording, low-amplitude QRS |
  | 201/202 | 725 | AF: irregular timing → false S |
  | 207 | 661 | bundle-branch block; ventricular flutter episode |
  | 215 | 588 | frequent PVCs (beats near V runs) |

  Six of 22 patients produce most of the burden. They are exactly the patients the Phase-7 failure analysis
  identified.
- **The QRS detector itself adds little:** 407 invented beats in 11.5 h (35 per hour).
  - 347 of them are in record 207's ventricular-flutter episode, where the reference annotates flutter waves as
    non-beats.
  - The cost of detected positions is mostly in S recall (0.540 → 0.460): small fiducial shifts move the beat window
    and the RR intervals that S detection relies on.

## 2. Noise and electrode problems (synthetic stress on the same records, detected beats)

| Condition | Macro F1 N,S,V | False alarms / h | Quality rule effect | Main failure |
|---|---:|---:|---|---|
| Clean | 0.651 | 396 | none needed | — |
| Baseline wander (1 mV, 0.25 Hz) | 0.586 | 765 | none | fiducial and window distortion: N→F rises to 0.079 |
| 50 Hz mains (0.2 mV) | 0.648 | 345 | none | S recall falls 0.46 → 0.30, but false S also fall: the model becomes conservative |
| EMG (6 dB) | 0.574 | 456 | none | classification itself: V recall falls to 0.68 even with expert beats (0.65 with detected beats) |
| Motion steps / spikes | 0.550 | 960 | none | invented beats (3,343 false detections) and distorted windows |
| Lead-off (5 s per minute) | 0.578 → 0.586 with the rule | 487 → 414 with the rule | flags 12 % of beats as unreliable | missed beats during lead-off; the rule removes 62–84 alarms/h |

- **The fixed quality rule works only for lead-off.** It catches flat lines of about 1.5 s or more, saturation and
  extreme amplitude. Motion, EMG and baseline wander pass it.
  - Brief (< ~1.5 s) disconnections are not caught by the signal rule; the AD8232 lead-off pins must be used.
  - The firmware example streams them with every sample.
- **Noise robustness is the second largest weakness after alarm burden.** Round C4 (noise-augmented training) tests
  whether training can reduce it; see the validation report.

## 3. Why the improvement rounds stopped where they did

| Round | Evidence | Result | Lesson |
|---|---|---|---|
| C1 average template + RR paths | RR-only right on many template errors | macro F1 N,S,V +0.022 [−0.005, +0.063]; S precision 0.230 → 0.284; but **patient 124 V recall 0.98 → 0.58** | blocked by the per-patient gate. Averaging helps the pooled number while silently failing one patient; rejecting that is correct |
| C2 temperature calibration | probabilities uncalibrated? | ECE 0.021 → 0.032 (worse) | already reasonably calibrated; nested calibration from 4 heterogeneous folds does not transfer |
| C3 abstain on unsupported F/Q | F precision ≈ 0.03 | alarms −26 %; N/S/V unchanged; 2.2 % of beats answered "uncertain" | adopted. Honest output beats a wrong label |
| C5 detector-aware training | trigger: detected − expert ≥ 0.03 | not met (−0.016) | not run |

## 4. What limits further progress

- **Patient diversity, not model capacity.**
  - The remaining errors concentrate in a few patients with rhythms that appear once or twice in the 22 development
    patients: AF/flutter, intermittent pre-excitation, bundle-branch block, junctional rhythm.
  - No round changed that, and every gain was paid for by some other patient.
- **F cannot be learnt here.** 90 % of F beats belong to one patient.
- **The targets in the brief are far away:**

  | Measure | Current | Target |
  |---|---:|---:|
  | Supported macro F1 | 0.51 | 0.80 |
  | S precision | 0.23 | 0.70 |
  | V precision | 0.63 | 0.80 |

  Closing these gaps needs many more independent patients, with S, F and rhythm variety, and an untouched external
  test, not more tuning on the same 22.
