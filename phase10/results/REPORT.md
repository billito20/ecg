# Phase 10 evaluation

The pipeline produces NSR and AFib estimates from 30 seconds of rhythm history and flags PVCs at individual beats. The CNN had the higher development validation score and supplies the research replay and C export. The SVM scored higher for PVC and AFib on held-out records. AFib event sensitivity and the lack of physical device measurements prevent promotion for live alerts.

## Data and training

- The MIT-BIH split uses 18 training, five validation and 21 test records. Records 201 and 202 share one subject and remain together in training. The older AAMI experiment used the MIT-BIH test cohort with a different task. The Long Term AF Database adds 12 training, five validation and eight test records from a seeded draw fixed before waveform and label inspection. These are record-disjoint partitions. The evaluated portion is the first 90 minutes of each Long Term AF record. Each recording is analyzed independently. Phase 9's SVDB recordings were excluded from Phase 10. [MIT-BIH data source](https://physionet.org/content/mitdb/1.0.0/) · [Long Term AF data source](https://physionet.org/content/ltafdb/1.0.0/)
- The PVC target uses the annotated `V` and `r` beat symbols. NSR and AFib use `(N` and `(AFIB` rhythm change annotations. Other documented rhythms supply a separate training class and yield an unavailable rhythm label. A PVC during AFib can appear alongside the AFib estimate. The rhythm metrics score homogeneous reference windows. Episode metrics include transitions and short annotated episodes. [MIT-BIH annotation directory](https://physionet.org/files/mitdb/1.0.0/mitdbdir/intro.htm)
- Both families train on automatically detected peaks matched to reference beats within 150 ms. Each beat uses 90 samples before and 160 beginning at the detected fiducial at 360 Hz, giving 250 samples. The design retains 250 ms before the beat and allows 444 ms for the post-beat waveform. Training and replay use this same window and a causal template built from earlier detected beats. Long Term AF waveforms are resampled from 128 Hz to 360 Hz as an offline benchmark preparation step. The live code receives native 360 Hz samples.
- Of the labeled training examples, 119,445 were normal beats, 5,066 PVCs and 7,523 other beats. Rhythm training had 6,021 NSR, 7,943 AFib and 195 other windows. The SVM uses balanced weights and equal class quotas for its RBF approximation landmarks. The CNN uses inverse square-root class weights. Feature standardization and RBF landmark selection use training records. Epoch selection, the PVC decision threshold and candidate selection use validation records.
- The SVM includes four-level Db4 DWT coefficients and statistics from the normalized beat and its difference from the preceding morphology template. On labeled validation beats, PVC F1 rose from **0.614** with timing, amplitude and template summaries to **0.713** with the Db4 features included. The morphology refinement also raised the CNN's detector-inclusive validation PVC F1 from **0.507 to 0.787** and reduced false PVC flags from **96.63 to 17.29 per hour** on the same validation records.

## Held-out classification

The 29 test recordings total 22.53 hours. There are 10,263 homogeneous NSR windows, 4,189 labeled PVC beats and 2,981 homogeneous AFib windows. Missed and quality-suppressed detections count against sensitivity. Specificity and precision use the full scored reference set for each task. Metrics below are pooled across both data sources. The [full results](held_out.json) include the two confusion matrices for each model and breakdowns by database and record.

| Target | Model | Sensitivity | Specificity | Precision | F1 |
|---|---|---:|---:|---:|---:|
| NSR | SVM | 92.13% | 96.19% | 98.59% | 0.953 |
| NSR | CNN | 92.00% | 96.90% | 98.85% | 0.953 |
| PVC | SVM | 84.89% | 99.72% | 92.63% | 0.886 |
| PVC | CNN | 80.33% | 99.66% | 90.58% | 0.851 |
| AFib | SVM | 95.30% | 93.47% | 80.07% | 0.870 |
| AFib | CNN | 87.29% | 93.22% | 78.00% | 0.824 |

### CNN confusion matrices

| Reference rhythm | NSR | AFib | Other | Unavailable |
|---|---:|---:|---:|---:|
| NSR | 9,442 | 656 | 152 | 13 |
| AFib | 107 | 2,602 | 192 | 80 |
| Other | 3 | 78 | 147 | 337 |

| Reference beat | Normal beat | PVC | Other beat | Unavailable |
|---|---:|---:|---:|---:|
| Normal beat | 86,119 | 79 | 1,813 | 186 |
| PVC | 368 | 3,365 | 410 | 46 |
| Other beat | 10,250 | 177 | 667 | 175 |
| No reference beat | 3,094 | 94 | 62 | 0 |

## Event alerts

The PVC policy emits an alert at the first flag and groups further flags while the separation stays within five seconds. Individual PVC markers stay in the app stream. A cluster gets credit when a predicted beat in it matches an annotated PVC in a reference cluster. AFib confirmation requires two consecutive positive windows and resets after three consecutive other or unavailable outputs. An AFib notification earns credit when its start falls within an annotated episode. Repeat notifications within the same episode are counted separately. The baseline emits an AFib alert after one positive window and resets after one other or unavailable window.

| Measure | SVM | CNN |
|---|---:|---:|
| PVC false beat flags per hour | 12.56 | 15.53 |
| PVC false cluster alerts per hour | 5.55 | 3.51 |
| PVC reference clusters detected | 1,173 / 1,309 | 1,099 / 1,309 |
| AFib false alerts per hour, one-window baseline | 7.86 | 9.32 |
| AFib false alerts per hour, confirmed | 4.04 | 4.84 |
| AFib episodes alerted, one-window baseline | 28 / 82 | 21 / 82 |
| AFib episodes alerted, confirmed | 16 / 82 | 17 / 82 |
| AFib episodes of at least 30 seconds alerted, confirmed | 15 / 31 | 16 / 31 |
| Confirmed AFib duplicate alerts | 13 | 37 |
| Median confirmed AFib onset delay among detected episodes | 22.3 s | 27.4 s |

Confirmation missed additional AFib episodes. The results support evaluation of this alert policy in replay and leave the live-alert requirement open. Phase 9's 441 and 228 per hour count individual false AAMI beat outputs on a different test set. The Phase 10 values above count PVC flags, grouped PVC alerts and AFib episodes with the stated denominators.

### Alert policy revision, 2026-12-05

The table above is the first policy and stays as recorded. A revised notification policy was chosen on training and validation records only and [pre-registered](../ALERT_POLICY_PREREGISTRATION.md) before it was scored on the held-out records. The models, beat markers and rhythm windows are unchanged. The held-out records had already been scored once with the first policy, so this is a second look at a seen set. The decision was **PASS**: all seven pre-registered gates were met, and the first-policy counts were reproduced exactly. [Full results](held_out_alert_policy.json) · [Development results](alert_policy_development.json)

The revision targets two causes found on development records. First, a rhythm window becomes unavailable when any of its samples is quality flagged, and the first policy ended an AFib alert after 15 s of unavailable or non-AFib windows. Each later AFib window then started a new alert inside the same episode. Second, the episode measure credits only alert starts. Long Term AF annotations split long AF into fragments separated by a few seconds of other rhythm. An alert that stays active through the whole AF run is therefore credited for one fragment only.

- **AFib.** An alert starts after four available AFib windows with a mean AFib probability of at least 0.7. It ends after 12 available non-AFib windows (60 s) or 24 unavailable windows (120 s). Unavailable windows neither confirm nor clear.
- **PVC, CNN.** A cluster notifies at its first flag with a PVC probability of at least 0.95, otherwise at its second flag within the cluster. A low-confidence isolated flag still appears as a PVC marker without a notification. The SVM keeps the first policy because its probabilities use another scale.
- **Overlap measure, added.** An episode is detected when an alert is active during it, as in the ANSI/AAMI EC57 episode convention. The start-in-episode measure is still reported beside it.

CNN, 29 held-out recordings, 22.53 h. The intervals come from a paired bootstrap with the recording as the resampling unit.

| Measure | First policy | Revised | Revised minus first, 95% CI |
|---|---:|---:|---|
| AFib false alerts per hour, start-in-episode | 4.84 | **1.33** | −3.51 [−5.48, −1.79] |
| AFib duplicate alerts | 37 | **2** | −35 [−97, 0] |
| AFib episodes with an active alert (overlap) | 75 / 82 | **78 / 82** | +3 [0, +8] |
| AFib episodes of at least 30 s, overlap | 31 / 31 | 31 / 31 | 0 |
| AFib episodes alerted at onset (start-in-episode) | 17 / 82 | 8 / 82 | −9 [−20, −1] |
| AFib time covered by an alert | 89.5% | 94.5% | |
| Alert time inside annotated AFib | 69.5% | 67.1% | |
| Median AFib onset delay, start-in-episode | 27.4 s | 41.2 s | |
| PVC false cluster alerts per hour | 3.51 | **2.71** | −0.80 [−1.53, −0.27] |
| PVC reference clusters notified | 1,099 / 1,309 | 1,087 / 1,309 | −12 [−30, −1] |
| PVC beat sensitivity, AFib and NSR window sensitivity | 80.33%, 87.29%, 92.00% | unchanged | |

- The first policy already had an alert active during 75 of the 82 episodes. The 17 / 82 figure mainly reflected the start-only credit and the fragmented annotations. Under the revised policy the start-in-episode count fell to 8 / 82, as pre-registered. Most remaining episodes are continuations already covered by an open alert.
- The overlap gain of three episodes cannot be distinguished from zero. Alerts now stay open up to 60 s after AFib stops, and up to 120 s through unavailable windows. This lingering can cover a nearby short episode and lowered the share of alert time inside annotated AFib from 69.5% to 67.1%.
- The confirmation costs about 14 s of median onset delay. The PVC gate removed 12 true cluster notifications, a 1.1% loss whose interval excludes zero, in exchange for a 23% drop in false cluster alerts. The 98% retention gate was met.
- With the SVM's outputs, the revised AFib policy lowered false alerts from 4.04 to 0.84 per hour and duplicates from 13 to 0. Overlap episodes went from 77 to 78 of 82. The SVM had no gates.

The held-out recordings are now consumed for alert-policy work. A further policy change needs new recordings.

## Causal DSP, Record 106 and HRV

- The shared C front end uses persistent state for a 0.5–40 Hz Butterworth bandpass and a 50 Hz notch with Q = 30. A 60 Hz build setting is also supported. The Pan–Tompkins adaptation uses a 5–15 Hz detection band, derivative, squaring, 150 ms integration, adaptive thresholds, search-back and refractory and T-wave rules. Local maximum confirmation takes up to 100 ms after the integrated peak. [Pan and Tompkins](https://pubmed.ncbi.nlm.nih.gov/3997178/)
- C output matched SciPy's causal SOS reference within 0.00000006 mV on the test signal. Pure-tone attenuation relative to the bandpass alone was approximately 133 dB at 50 Hz and 131 dB at 60 Hz after settling. Those figures describe the synthetic tone test. Injecting a 0.2 mV, 50 Hz tone into Record 106 preserved its clean detector counts. Sample-by-sample and packet processing agreed exactly, including recovery after lead-off.
- At ±150 ms after startup, the new detector matched **52,844** beats across 23 MIT-BIH development records, with **408** false detections and **255** misses. Sensitivity was **99.52%** and positive predictivity was **99.23%**. Record 203 still missed 90 beats, including 38 ventricular beats. Record 207 had 350 false detections, concentrated in its ventricular flutter segment in the prior Phase 8 analysis.
- Replaying default WFDB XQRS on Record 106 reproduced **89 missed PVCs**. All 89 had an integrated-signal peak within 150 ms. Every candidate in those neighborhoods fell below the forward threshold. The median of the maximum candidate-to-threshold ratios was **0.31**. XQRS revisited 73 of the neighborhoods during search-back and accepted none of the missed beats. The new detector matched **2,024 of 2,026 beats**, including **518 of 520 PVCs**, with zero false detections. The two misses were at samples 310,326 and 438,974. These counts also match the existing Phase 8 result. [Verification data](verification.json) · [Phase 8 per-record baseline](../../phase8/results/qrs_detector_per_record.csv)
- HRV uses a 300-second window of acceptable normal-to-normal intervals. SDNN uses the sample standard deviation. RMSSD and pNN50 use adjacent valid interval pairs and skip pairs broken by an excluded beat. pNN50 uses a strictly greater-than-50-ms difference and the eligible pair count as its denominator. Live estimates require sufficient plausible NN intervals and NSR coverage. The reference fixture uses annotated normal beats. At second 370 in the Record 122 replay, reference and estimated HRV were **19.11 and 19.45 ms** for RMSSD, **36.78 and 36.87 ms** for SDNN, and **0.482% and 0.485%** for pNN50. [HRV reference](https://www.escardio.org/static-file/Escardio/Guidelines/Scientific-Statements/guidelines-Heart-Rate-Variability-FT-1996.pdf)

## Computational requirements and deployment

Desktop timings are single-example medians for the model entry points. The beat SVM entry point includes the Db4 computation. The table reports float32 array or learned parameter storage and excludes the front-end sample buffers. The SVM's basis contains 192 RBF landmarks per head.

| Head | Median desktop time | Parameters or model arrays | Main computation per decision |
|---|---:|---:|---|
| Beat SVM | 1.130 ms | 98,540 bytes | 23,808 squared-distance terms, 192 exponentials, 576 linear MACs |
| Rhythm SVM | 0.058 ms | 13,956 bytes | 2,880 squared-distance terms, 192 exponentials, 576 linear MACs |
| Beat CNN | 0.528 ms | 16,684 bytes | About 194,712 MACs |
| Rhythm CNN | 0.414 ms | 17,836 bytes | About 92,688 MACs |

Validation mean F1 across the three targets was 0.867 for CNN and 0.854 for SVM. This rule selected the CNN before test scoring. The portable C99 kernel and its 10,960-byte workspace reproduced all **540** PyTorch decisions tested on PC. The classic ESP32 Dev Module build with Espressif Arduino core 2.0.17 used **318,401 bytes of flash** and **38,908 bytes of static RAM**. Compile-time memory covers the filter, detector and CNN startup self-test. Runtime queue allocations and stack high-water marks require device measurement.

The app-ready stream uses the serial-to-host bridge for feature extraction, live classification, HRV and JSON Lines output. Physical ESP32 execution, ADC calibration, labelled AD8232 validation, on-device runtime measurements, and integration with the actual mobile application are pending.
