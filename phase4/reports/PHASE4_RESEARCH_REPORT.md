# Phase 4 research report — patient-independent, causal ECG beat classification

**Data and rules.** MIT-BIH development patients only: 22 patients, 53,111 beats, 5 patient-grouped folds, each
patient held out exactly once. The frozen MIT-BIH test set was never loaded. INCART was not read by any Phase-4
training or analysis code. The protocol and decision gates were written before the first Phase-4 result
([PREREGISTRATION.md](../PREREGISTRATION.md)); one post-hoc gap is recorded as Amendment 1. Beat positions are expert
annotations. Scores are uncalibrated. No clinical claim is made.

Companion documents:
- [Leaderboard](PHASE4_EXPERIMENT_LEADERBOARD.csv): all 25 experiments.
- [Best model](PHASE4_BEST_MODEL.md).
- [Failure analysis](PHASE4_FAILURE_ANALYSIS.md).
- [External protocol](PHASE4_EXTERNAL_EVALUATION_PROTOCOL.md).
- [Per-patient tables](PHASE4_PER_PATIENT.md) and [per-class / S scorecard](PHASE4_PER_CLASS_AND_S_SCORECARD.md).
- [Research log](../RESEARCH_LOG.md): chronological, every hypothesis and decision.

## 1. Answers to the research questions
| Question | Answer |
|---|---|
| What did the model learn? | The selected model learned *how a beat deviates from this patient's own usual beat*, plus rhythm relative to the patient's own recent RR baseline. That representation transferred to unseen patients whose normal beats look abnormal in absolute terms (207, 115, 118), where all earlier models failed. |
| What improved? | Against the Phase-3 causal combined model (R-C1), E602 gives supported macro F1 0.429 → 0.479 (paired +0.029, 4/5 folds); S recall 0.360 → 0.545; S F1 0.151 → 0.267; N→S rate 0.067 → 0.046; N false-positive rate 0.163 → 0.104; seed SD stays low (0.010). S sensitivity with causal inputs now equals the non-causal original (0.545), with fewer false S. |
| What became worse? | **V recall** fell from 0.900 (R-C1) and 0.894 (E201) to **0.825**, concentrated in patients 207 (0.88 → 0.13), 118 (1.00 → 0.21) and 215 (0.53 → 0.30). **S in patients 209 and 201/202** is lower than in E201 or the non-causal model. Against E201, macro F1 is unchanged (six-seed paired −0.002). |
| Which patients remain difficult? | 209 (S in SVTA runs), 201/202 (S inside AF/flutter; false S), 207 (N vs V trade-off), 208 (F), 203 (multiform V), 124 (S), 230 (N). See the failure analysis §6. |
| Did S sensitivity improve? | **Yes, against every causal reference**: R-C1 0.360 → 0.545; six-seed mean 0.528 vs 0.483 for E201. It is not uniform: folds 1–3 gain (0.92/0.90/0.70 vs 0.16/0.84/0.44 for E201); folds 4–5 lose (0.43/0.28 vs 0.57/0.35). |
| Is F genuinely learnable from the development data? | **No.** 373 of 415 F beats come from patient 208. With 208 held out, every CNN recalls 0–12 % of its F beats; the best linear model recalls 45 % at 7.5 % precision. F needs training data from many more patients. |
| Is the candidate ready for untouched external evaluation? | **Yes, as a research test.** It passed every pre-registered gate against the primary reference; leakage, patient separation and reload checks pass; the protocol and checksums are frozen; the external pipeline is verified on a development record. Its known V-recall weakness is exactly what INCART (V in 28 patients) can test. |
| What is the next bottleneck? | **Patient diversity for minority classes**, not model capacity. Every capacity, loss and augmentation change failed; every gain came from patient-relative representation and rhythm baselines. Specifically: (1) keeping V sensitivity while staying patient-relative; (2) S inside runs and AF (needs rhythm-context modelling without future beats); (3) F needs more patients. |

## 2. Phase 1–3 → Phase 4 comparison (development CV, same folds and beats)
| Model | Causal inputs | Supported macro F1 | 5-class macro F1 | S recall | N→S | V recall | Source |
|---|---|---:|---:|---:|---:|---:|---|
| Phase 1/2 CNN (non-causal original), GPU re-run | No | 0.410 ± 0.023 | 0.328 | 0.545 | 0.078 | 0.910 | R-NC = Phase 3 `cnn_original` (bit-identical) |
| Phase 2 logistic regression | No | 0.409 | 0.328 | 0.530 | 0.077 | 0.798 | R-LR-NC = Phase 2 `lr_waveform+rr` |
| Phase 3 causal CNN | Yes | 0.382 ± 0.013 | 0.305 | 0.421 | 0.071 | 0.874 | R-C0 |
| Phase 3 causal + template v1 ("combined") | Yes | 0.429 ± 0.005 | 0.350 | 0.360 | 0.067 | 0.900 | R-C1 |
| Phase 4 E103 (+ causal RR intelligence) | Yes | 0.466 ± 0.012 | 0.373 | 0.439 | 0.063 | 0.886 | promoted over R-C1 |
| Phase 4 E201 (+ safer template v2) | Yes | 0.475 ± 0.023 | 0.380 | 0.478 | 0.052 | 0.894 | S-recovery over R-C1 |
| **Phase 4 E602 (relative-only waveform)** | **Yes** | **0.479 ± 0.010** | **0.383** | **0.545** | **0.046** | **0.825** | **selected; frozen** |
| Phase 4 L602 (relative-only logistic regression) | Yes | 0.500 | 0.403 | 0.581 | 0.031 | 0.751 | best pooled numbers; fails fold-consistency gate vs R-C1 |
| Phase 4 X701 (E602 + L602, 50/50) | Yes | 0.498 ± 0.004 | 0.404 | 0.575 | 0.035 | 0.786 | promoted vs R-C1; not over E602 (3/5 folds) |

The frozen Phase-1 MIT-BIH test result (5-class macro F1 0.408 on 21 test patients) is a different evaluation and is
not comparable to these development numbers. It remains unchanged.

## 3. Experiment engine and reproducibility
- **One JSON config per experiment** (`phase4/configs/<ID>.json`), each with a unique ID, parent, hypothesis and
  complete merged configuration (saved in each run).
- **Cached data variants** (`phase4/data/<hash>/`) with a spec, SHA-256 and template-contamination audit. The beat
  set, labels and order are asserted identical to Phases 1–3.
- **Runs** (`phase4/runs/<ID>/`) store per-seed out-of-fold predictions, scorecards (all metrics listed in the brief,
  plus training/inference time, parameter count, checkpoint size, causal/history/future flags), per-fold checkpoints
  (240 CNN + 30 LR fold models) with metadata, seed-ensemble metrics, and paired comparisons with gate results.
- **Reproduction gate:** the three Phase-3 CNN references (3 GPU seeds each) and two logistic-regression references,
  re-run through the engine, are **bit-identical** to Phases 2–3.
- **Tests:** `tests/test_phase4.py` and `tests/test_phase4_external.py` cover:
  - legacy/new input equivalence;
  - no-future checks for rr_v2 and template v2;
  - premature-run rejection;
  - weight normalisation;
  - external-pipeline equivalence on a development record;
  - the evaluation guard.
- **Seeds:** 42, 1 and 2 for every CNN experiment; E602 and E201 repeated with 3, 4 and 5.
- **Compute:** 240 GPU fold-trainings (48 seed runs × 5 folds; ~35–45 s each, 110 s for the residual CNN), plus 3 final models and 30 logistic-regression fold fits.

## 4. The research loop (cycles; details in the research log)
| Cycle | Weakness targeted | Hypothesis | Result |
|---|---|---|---|
| 0 | — | Diagnose the phase-3 S loss and 115's false S | Template v1 admitted 51 % of 209's S beats; the local RR mean adapts inside S runs |
| 1 | S recall, causal RR | Slow robust RR baseline (rr_v2) | **Kept**: E101 +0.039 vs R-C0 (5/5); E103 +0.039 vs R-C1 (5/5), S +0.079 |
| 2 | Template contamination | Template v2 (stricter admission, consensus initialisation, confidence) | Contamination 1.71 % → 0.84 % (209: 7.3 % → 2.4 %); S 0.439 → 0.478; macro F1 equal → not promoted, kept as S-favourable |
| 3 | Representation / learning | Wider window, patient balancing, focal loss, residual multi-scale CNN | **All rejected** (−0.004 to −0.036; 0–3/5 folds) |
| 4 | Combination | CNN + LR averaging; CV-chosen S threshold | Averaging rejected; threshold rule **blocked by the S gate** (it suppressed S) |
| 5 | Patients with unusual normal morphology (207, 115) | Relative-only waveform (beat − template) | **E602**: S 0.545, 207 N 0.94, 115 false S 1,019 → 39; promoted vs R-C1; V recall cost |
| 6 | Robustness | Fresh seeds; linear replication; final pre-specified combination | Confirmed on new seeds (S +0.045 over E201, 6 seeds); L602 replicates the principle; X701 not consistent over E602 |
| — | Stop | Remaining ideas need new data (F, Q) or a new representation for the V/S trade-off | Development research stopped; candidate frozen |

## 5. GO / NO-GO recommendation
- **GO: one-time external evaluation of the frozen E602 on INCART**, under the frozen protocol, as a research test of
  patient-relative causal learning. Run it only when you decide to (`python scripts/phase4_external_eval.py --execute`
  in `.venv-ml` or `.venv-gpu`). INCART is a particularly informative test of E602's known weakness: it has V beats
  in 28 patients and F beats in 14.
- **NO-GO for any claim** of improved overall abnormal-beat detection, real-time readiness or clinical use:
  - V sensitivity regressed;
  - S fails in SVTA runs and AF;
  - F and Q are unsupported;
  - beat positions come from expert annotations;
  - the result rests on 22 development patients compared across about 25 experiments (selection bias).
- **Expectation, set in advance:** external performance will probably be lower than the development estimates
  (supported macro F1 0.48, S recall 0.55). A large V-recall drop on INCART would confirm the main risk identified here.
