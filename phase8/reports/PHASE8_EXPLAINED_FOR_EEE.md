# Phase 8 explained simply (for an Electrical and Electronic Engineering student)

Research prototype. Not a medical device and not a diagnosis tool.

## The system as a signal chain

```
electrodes -> AD8232 (analog front end) -> ESP32 ADC @ 360 Hz -> [serial] -> PC
PC: band-pass filter -> QRS detector -> RR intervals -> beat window + patient template -> classifier -> quality check -> output
```

| Stage | What it is, in EEE terms | What Phase 8 did |
|---|---|---|
| Band-pass filter 0.5–40 Hz | 2nd-order Butterworth, run *causally* (like a real analogue filter: output depends only on past input) | the same filter the model was trained with |
| QRS detector | Pan–Tompkins: 5–15 Hz band-pass → derivative → squaring → 150 ms moving average → adaptive threshold (signal and noise peak trackers), 200 ms refractory period, search-back | **built and measured**: finds 99.5 % of annotated beats; 99.2 % of its detections are real; 93 % of beats placed within 10 ms |
| RR features | time between beats, compared with the person's own slow average (a beat that comes early suggests an S or V ectopic) | computed beat by beat; also written in C for the ESP32 and checked against Python |
| Beat template | running median of the person's own normal beats; the classifier sees "this beat minus my usual beat" | unchanged from Phase 7 |
| Classifier | small 1-D CNN (48k weights) when the template is trustworthy; tiny RR-only network (1.3k weights) otherwise | unchanged; written in C and verified against the PC version |
| Quality check | flags flat lines (lead-off), clipping and absurd amplitudes, and outputs "unreliable" instead of a label | built; it only catches lead-off, not motion or muscle noise |

## What "out of fold" and "patient-grouped" mean

We have 22 people. They are split into 5 groups. Each group is tested only with a model trained on the other four
groups, so every reported number comes from people the model never saw. Mixing beats from the same person into
training and testing would make the results look far better than they are.

## What improved in Phase 8

- **The system no longer needs expert-marked beat positions.** The detector finds the beats, and the whole pipeline
  runs causally on a live stream. Replaying a recording in 1-second packets gives exactly the same labels as
  processing it all at once. That proves no "future" samples are used.
- **We measured the honest cost of automatic detection.** The N/S/V score drops from 0.667 to 0.651, mostly for S
  beats. Small timing shifts of the detected beat move the window and the RR intervals.
- **Fewer pointless alarms.** The model was outputting "fusion beat" (F) about 2 % of the time, almost always wrongly.
  It now says "uncertain" instead. False alarms fall from about 396 to about 293 per hour, with no loss in S or V
  detection.
- **A real embedded starting point.**
  - C code for both networks and the RR features matches the Python results to about 1 part in a million.
  - Firmware samples the AD8232 at exactly 360 Hz on average, reads the lead-off pins and streams the data.
  - All six networks need about 578 KiB if stored as 32-bit floats, which fits in ESP32 flash.

## What did not improve, and why

- **Averaging the two networks** looked better on average, but made one patient's ventricular-beat detection drop from
  98 % to 58 %. A safety rule blocked it. A higher average is not worth missing V beats in a particular person.
- **Re-scaling the output probabilities ("calibration")** made them *less* reliable, so it was rejected.
- **Noise-augmented training (round C4):** see the validation report for the measured result.
- **Noise is the big practical problem:**
  - Muscle (EMG) noise and baseline wander lower the score from about 0.65 to 0.57–0.59.
  - Motion artefacts push false alarms to about 960 per hour.
  - Good electrode contact and a calm subject matter more than any algorithm change.

## Why the targets (F1 0.80, S precision 0.70) were not reached

The errors are concentrated in a few people with unusual rhythms: atrial fibrillation, intermittent pre-excitation,
bundle-branch block. Each of these occurs in only one or two of the 22 people. With so few examples, any change that
fixes one of them tends to break another. Fusion (F) beats are almost all from one person. More people's recordings,
especially with these rhythms, are what would move the numbers, not a bigger network.

## How to demo it safely

1. **Wire and flash.** Wire the AD8232 as in `phase8/esp32/fbrr_acquire/fbrr_acquire.ino`. Measure and set the board
   gain, then flash it once the ESP32 Arduino core is installed.
2. **Check the signal.** Make sure the QRS points upward. If it doesn't, swap the arm electrodes.
3. **Run the pipeline:** `scripts/phase8_replay.py --serial COMx` on the PC (needs `pyserial`).
4. **Present it honestly.** It is a research demonstration of beat classification. Expect false alarms, especially
   with movement, and never use it to judge someone's health.
