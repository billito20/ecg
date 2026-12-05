# Phase 10 alert policy revision: pre-registration

**Written 2026-12-05, before the revised policy produced any output on held-out records.**
The models do not change. Only the notification policy that turns per-beat PVC flags and 30-second rhythm
estimates into alerts changes. Every parameter below was chosen on the 30 training and 10 validation recordings.

## Status of the held-out records

The 29 held-out recordings (21 MIT-BIH, 8 Long Term AF) were scored once with the first Phase 10 policy
(`results/held_out.json`, SHA-256 `bdc0ffcaa5eb7f87d8b09e52917a9960f169229375729663bad50044d89de052`). This revision
was requested because of those event results. The new held-out run is therefore a **second look at a set that has
already been seen**, not an untouched test. No per-record held-out result was used in designing the policy. After
this run, the held-out records are consumed for alert-policy work, and any further policy change needs new recordings.

## What the development records showed

1. **Unavailable windows ended AFib alerts.** A rhythm window is unavailable when any sample in its 30 s is quality
   flagged. The first policy ended an AFib alert after three consecutive non-AFib *or unavailable* windows (15 s),
   then started a new alert when AFib was classified again. In validation record `ltafdb/49` this produced 26 duplicate
   alerts inside one annotated episode.
2. **The episode metric credited only alert starts.** Long Term AF annotations split long AF into fragments separated
   by 1–4 s of other rhythm. An alert that stays active across the fragments is credited for the first one only. On
   the training recordings, the first policy alerted at the start of 42 of 238 episodes. Its alerts were active during
   176 of them. Under this metric, removing duplicates necessarily lowers the episode count.
3. **False AFib runs are short and less confident.** Most false AFib windows come in runs of one to five windows with a
   mean AFib probability of 0.45–0.8.
4. **False PVC clusters are less confident than true ones.** On validation, false clusters had a median peak PVC
   probability of 0.97 and true clusters 0.998. Signal-quality and RR context did not separate them. Every confidence
   gate lost some true clusters, so the PVC gate trades a small loss of cluster notifications for fewer false ones. The
   user chose the 0.95 gate on 2026-12-05. PVC beat markers are not gated.

## Frozen policy

| Setting | First policy | Revised policy |
|---|---|---|
| AFib start | 2 consecutive AFib windows | 4 AFib windows among available windows, mean AFib probability ≥ 0.7 |
| Unavailable window | counts as non-AFib | ignored for confirmation and clearing |
| AFib end | 3 non-AFib or unavailable windows (15 s) | 12 available non-AFib windows (60 s), or 24 consecutive unavailable windows (120 s) |
| PVC notification (CNN) | first flag of each cluster (flags ≤ 5 s apart) | first flag with PVC probability ≥ 0.95, otherwise the cluster's second flag |
| PVC notification (SVM) | as above | unchanged: the SVM's probabilities use another scale and the gate was not tuned for it |

Code: `src/ecgml/phase10/alerts.py` SHA-256 `10f5712cc3750efa7df844c0b7dac60499370a6a4db678fa10482defab971ff4`,
`src/ecgml/phase10/evaluation.py` `fe2ca8f0df980df1dce19827af57053de501c8be016b055e67f6669f5501f633`,
`scripts/phase10_alerts.py` `681228fb23964780d999bca6be9e4d9030d0f5536333723ee45407d431eeaa7f`,
models `models/selection.json` `83b5fcc8fdb3213319ad1834d96788ff7c3ec1fdb81f51ce0e3e7e5ebee6f204`.
The script records the code and release hashes in its output.

**AFib selection rule, applied to development data.** The candidates were all combinations of start windows {2, 3, 4,
6}, end windows {3, 6, 12} and mean probability {0, 0.7, 0.8}, with the 120 s unavailable hold. A candidate was eligible
if its overlap episode count and its overlap count for episodes of at least 30 s were no lower than the first policy's,
on both training and validation records. The lowest validation false-alert rate won, with ties broken by the training
false-alert rate and then by onset delay. 13 of 36 candidates were eligible.

## Metrics

All metrics are computed by `scripts/phase10_alerts.py test` for both policies on the same frozen model outputs. The
CNN is primary because it is the validation-selected release. The SVM is reported for completeness and has no gates.

- **Start-in-episode (first-report definition, unchanged):** an alert is a true detection when its start falls inside an
  annotated AFib episode. Later alerts inside the same episode are duplicates. Alerts outside every episode are false.
- **Overlap (added):** an episode is detected when an alert's active interval, from start to end or to the end of the
  recording, overlaps it. An alert that overlaps no episode is false. One that overlaps only already-detected episodes
  is a duplicate. This follows the episode-sensitivity convention of ANSI/AAMI EC57.
- **Duration sensitivity and precision:** alert-active time inside annotated AFib divided by annotated AFib time, and
  by total alert-active time.
- **PVC clusters:** unchanged definitions. A notified cluster is credited when one of its flags matches an annotated
  PVC in a reference cluster. False cluster alerts are counted per hour.
- **Uncertainty:** paired bootstrap of revised minus first policy with the recording as the resampling unit, 10,000
  resamples and seed 42, with 95% percentile intervals. Long Term AF recordings are presumed to come from distinct
  subjects. MIT-BIH records 201 and 202 share a subject and are both in training.

## Gates (CNN, pooled held-out, point estimates)

| Gate | Requirement | First policy on held-out |
|---|---|---:|
| G1 | AFib false alerts per hour, start-in-episode definition, lower than the first policy | 4.84 |
| G2 | AFib duplicate alerts, start-in-episode definition, lower than the first policy | 37 |
| G3 | AFib episodes detected by overlap, no lower than the first policy | computed in the same run |
| G4 | AFib episodes of at least 30 s detected by overlap, no lower than the first policy | computed in the same run |
| G5 | PVC false cluster alerts per hour lower than the first policy | 3.51 |
| G6 | PVC reference clusters notified at least 98% of the first policy's count | 1,099 |
| G7 | PVC beat, NSR and AFib window sensitivities identical to `held_out.json` | 80.33%, 92.00%, 87.29% |

Integrity check: the first-policy counts recomputed in this run must equal `held_out.json`. These are 1,099 true and 79
false PVC cluster alerts, and 163 AFib alerts with 17 true, 109 false and 37 duplicates.

**PASS:** every gate met and the integrity check holds. **FAIL:** any gate missed, reported as measured. The targets
are not changed after the run.

## Expected and reported, not gated

- The start-in-episode episode count is expected to **fall** (training recordings: 42 to 18 of 238). The revised policy
  keeps one alert open across fragmented episodes, and that metric credits only alert starts.
- Median onset delay is expected to rise by about 10 s (training recordings: 26.8 to 37.8 s), because confirmation
  needs four windows instead of two.
- Development results are saved in `results/alert_policy_development.json`. CNN training recordings (27.03 h): AFib
  false alerts 1.92 to 0.81 per hour, duplicates 111 to 2, overlap episodes 176 to 196 of 238, PVC clusters 1,286 to
  1,266 of 1,437 and PVC false alerts 1.55 to 1.41 per hour. CNN validation recordings (10.01 h): AFib false alerts
  3.80 to 1.30 per hour, duplicates 26 to 4, overlap episodes 5 to 5 of 6, PVC clusters 473 to 468 of 581 and PVC false
  alerts 7.09 to 5.60 per hour. Training-record outputs come from models fitted to those records and are optimistic.
