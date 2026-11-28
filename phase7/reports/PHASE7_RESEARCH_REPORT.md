# Phase 7 research report — causal rhythm baseline, template reliability and patient generalisation

Development research on MIT-BIH (22 patients, 53,111 beats, 5 patient-grouped folds). Not a medical device,
diagnostic system or clinically validated model. No external-generalisation claim: INCART is consumed, the MIT-BIH
test partition is frozen and was never read. Protocol: `phase7/PREREGISTRATION.md` (round 1, Amendment 1, and
**Amendment 2 for this round**, written before any round-2 model was trained). Companion reports:
- [PHASE7_TEMPLATE_RELIABILITY.md](PHASE7_TEMPLATE_RELIABILITY.md)
- [PHASE7_FAILURE_ANALYSIS.md](PHASE7_FAILURE_ANALYSIS.md)
- [PHASE7_PATIENT_GENERALISATION.md](PHASE7_PATIENT_GENERALISATION.md)
- [PHASE7_DATA_REQUIREMENTS.md](PHASE7_DATA_REQUIREMENTS.md)
- Round 1: [PHASE7_REPORT.md](PHASE7_REPORT.md)

## 1. Executive summary

- **A genuinely causal RR-only baseline now exists.**
  - It uses only past and current beat timing: no waveform, template or amplitude.
  - A 1,285-parameter MLP reaches supported macro F1 **0.445** [95 % CI 0.372, 0.520] on the confirmation seeds.
  - It sits just below the 48,085-parameter P6-T2 (0.490 [0.417, 0.559]).
- **Over RR-only, neither waveform morphology nor the patient-relative template is a demonstrated improvement at the
  patient level.**
  - RR + waveform vs RR-only: −0.015 [−0.128, +0.102].
  - Full P6-T2 vs RR-only: +0.045 [−0.034, +0.116], p = 0.28.
  - Morphology raises S recall (+0.13) and V recall (+0.18) over RR-only, but the patient effects are large and of
    opposite sign: the full stack is 0.29–0.35 worse for patients 207 and 230 and 0.4–0.5 better for others.
- **The only supported contribution is RR timing added to waveform:** +0.104 [+0.062, +0.162], Holm p < 0.001.
- **Patient-relative information is unsafe** at record start (about the first 10 beats), during invalid-template
  stretches (12.3 % of beats; median 26 beats ≈ 20 s, 10 % of stretches > 2.4 min) and in the 10 beats before them.
  There the model calls 13–31 % of normal beats V. The stretches sit in ectopy-dense segments.
- **The best tested behaviour without a template is to classify from causal RR alone (FB-RR):** +0.018 [+0.006, +0.036],
  Holm p = 0.028; record-start false V 0.31 → 0.10.
  - It passes every gate on the confirmation seeds but fails V protection on the selection seeds. By the
    pre-registered rule it is **retained as experimental**, not promoted.
  - Abstaining on invalid beats would leave 47 % of V beats unanswered.
- **Main residual errors have identified causes.** Rhythm adaptation in sustained SVT (209); irregular AF timing
  (201/202); junctional beats indistinguishable by timing and morphology (124). Morphology overriding correct timing
  evidence (207 S, 230 false V): the RR-only model is right on 99–100 % of these errors. Annotation alignment is not a
  cause.

## 2. Research questions and design

| | Question | Experiments | New this round? |
|---|---|---|---|
| RQ1 | What do causal RR features alone achieve? | A1–A3 logistic regression; P7-RR MLP | yes |
| RQ2 | What do waveform and patient-relative history add? | Ladder RR-only → waveform-only → RR+waveform → E602 → P6-T2 | RR-only and waveform-only new; the rest previously seen |
| RQ3 | When is patient-relative information unsafe, and what should the system do then? | Reliability analysis; fallback, blend and abstention rules | rules new except FB-RRWF |
| RQ4 | Why do 209, 201/202, 124, 207 and 230 fail? | Error attribution with pre-registered criteria | yes (analysis only) |

**Protocol.**
- Same folds, beats, labels and preprocessing as Phases 4–6; 12 epochs; same optimiser. Seeds 42/1/2 = selection;
  3/4/5 = confirmation (headline). The confirmation seeds re-use the same patients.
- **Statistics:**
  - paired patient-cluster bootstrap (20,000 replicates, seed 20261118);
  - exact within-patient permutation;
  - per-patient paired differences;
  - Holm correction within the pre-registered families.
- **Decision rule** (fixed before results):
  - **Promote** = G3–G8 pass vs P6-T2 on the selection AND the confirmation seeds, the confirmation interval excludes
    0, and the Holm-adjusted p < 0.05.
  - **Retain as experimental** = positive on both seed groups without that.
  - **Reject** otherwise.

## 3. Results

### 3.1 RQ1 — causal RR-only baseline (confirmation seeds; full tables in `phase7/results/round2_tables.md`)

| Model | Features | Parameters | Supported macro F1 [95 % CI] | Macro F1 N,S,V | S P / R | V P / R | N→S | N→V | N→F |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A1 LR | pre-RR | 10 | 0.317 [0.253, 0.405] | 0.422 | 0.098 / 0.534 | 0.159 / 0.377 | 0.063 | 0.144 | 0.000 |
| A2 LR | + causal baselines and ratios (7) | 40 | 0.425 [0.379, 0.469] | 0.567 | 0.160 / 0.335 | 0.539 / 0.616 | 0.022 | 0.032 | 0.093 |
| A3 LR | + variability and run context (14) | 75 | 0.423 [0.350, 0.490] | 0.564 | 0.178 / 0.364 | 0.465 / 0.605 | 0.018 | 0.045 | 0.050 |
| **P7-RR MLP** | 14 (as A3) | 1,285 | **0.445 [0.372, 0.520]** | 0.593 | 0.178 / 0.399 | 0.527 / 0.676 | 0.022 | 0.036 | 0.038 |

- **The patient's own causal RR baseline is what matters.** Previous-RR alone is weak; adding the baselines and
  ratios is the largest step (+0.108). Variability features add nothing to the linear model. The MLP adds +0.022
  [−0.003, +0.042] over A3.
- **Cost:** 13 s training per fold and 0.001 ms inference per beat.
- **Per-patient macro recall:** median 0.637 [IQR 0.516, 0.929]; worst patient 0.361.
- **F:** RR-only never detects F (recall 0).

### 3.2 RQ2 — waveform and patient-relative contributions (confirmation seeds; selection seeds agree in direction)

| Step (Δ = first − second) | Δ supported macro F1 [95 % CI] | Δ macro F1 N,S,V | Holm p | Patients better / worse / same | Verdict |
|---|---:|---:|---:|---:|---|
| waveform-only − RR-only | −0.120 [−0.231, −0.008] | −0.163 | 0.144 | 8 / 13 / 1 | waveform alone is worse; not demonstrated after Holm |
| RR + waveform − RR-only | −0.015 [−0.128, +0.102] | −0.024 | 0.817 | 12 / 6 / 4 | **not demonstrated** |
| RR + waveform − waveform-only | **+0.104 [+0.062, +0.162]** | +0.139 | **< 0.001** | 20 / 2 / 0 | **supported**: RR adds to waveform |
| E602 (+ template v2) − RR + waveform | +0.056 [−0.036, +0.139] | +0.064 | 0.542 | 10 / 8 / 4 | not demonstrated |
| *secondary:* P6-T2 − RR-only | +0.045 [−0.034, +0.116] | +0.048 | p = 0.279 (unadjusted) | 14 / 4 / 4 | not demonstrated; S recall +0.129, V recall +0.176 |
| *secondary:* P6-T2 − waveform-only | +0.165 [+0.073, +0.258] | +0.210 | p < 0.001 | 19 / 3 / 0 | large |
| *previously seen:* P6-T2 − E602 | +0.005 [−0.010, +0.021] | +0.007 | 0.54 | — | not demonstrated (Phase 6.1) |

- The waveform-only CNN has high V recall (0.890) but calls 15 % of normal beats S and 16 % V. Morphology without
  rhythm is unusable.
- **Where morphology helps and where it hurts.**
  - It helps patients whose ectopic beats are distinct but not premature: 205, 116, 109.
  - It hurts patients whose normal beats look abnormal in absolute terms: 115, 207, 118. The template repairs those,
    but it hurts 230 (bimodal normal morphology) — see the patient generalisation report.
- **Selection seeds** give the same picture: RR + waveform − RR −0.021 [−0.139, +0.105]; P6-T2 − RR +0.056
  [−0.024, +0.135].

### 3.3 RQ3 — template reliability and fallback (details in the template reliability report)

| Strategy | Confirmation Δ vs P6-T2 [95 % CI], Holm p | Selection Δ [95 % CI] | Failed gates (conf. / sel.) | Decision |
|---|---:|---:|---|---|
| FB-RR: invalid → RR-only | **+0.0179 [+0.0063, +0.0358], 0.028** | +0.0130 [+0.0053, +0.0229] | none / **G6** (V recall −0.029) | **retain as experimental** |
| FB-CONF: confidence-weighted blend | +0.0140 [−0.0094, +0.0396], 0.562 | +0.0081 [−0.0116, +0.0311] | none / G3 | retain as experimental |
| FB-RRWF (= P7-SW, round 1) | +0.0141 [−0.0027, +0.0286] | +0.0099 [−0.0066, +0.0255] | none / G3 | retain as experimental |
| FB-WF: invalid → waveform-only | +0.0059 [−0.0181, +0.0283], 0.655 | −0.0015 [−0.0282, +0.0212] | G3 G5 / G3 G4 G5 | **reject** |
| ABST-1: abstain when invalid (87.7 % answered) | −0.032 [−0.063, +0.007] | −0.039 | V recall 0.45 | **reject** as a default |
| ABST-2: fallback, abstain if max p < 0.5 (99.2 % answered) | +0.018 [+0.003, +0.031] | +0.013 [−0.003, +0.028] | descriptive only | retain as experimental |
| FB-E602 (secondary): E602 + RR/waveform fallback | vs E602 +0.014 [+0.004, +0.025] | +0.010 [+0.000, +0.021] | G3 / G3 | secondary |

### 3.4 RQ4 — failure analysis (details in the failure analysis report)

| Patient | Main cause (enrichment among errors vs correct) | Is causal rhythm information present? |
|---|---|---|
| 209 | baseline adapted inside sustained SVT (58 % vs 4 %); S beats admitted to the template | not in the current RR features (RR-only right on 2 %) |
| 201/202 | false S from irregular AF timing; missed S are aberrant (morphology unlike template 53 % vs 1 %) | weak (RR-only right on 6–8 %) |
| 124 | junctional S: not premature, template-like, admitted to the template | no |
| 207 | missed S: morphology overrides timing; missed V resemble a contaminated template | **yes**: RR-only right on 100 % of missed S |
| 230 | false V from bimodal (pre-excited / normal) morphology | **yes**: RR-only right on 99 % |

### 3.5 All variants attempted in Phase 7

| ID | Round | Change | Result | Decision |
|---|---|---|---|---|
| P7-R0 | 1 | P6-T2 reproduction | bit-identical | pass |
| P7-H0 | 1 | RR + waveform, no template | −0.06 vs P6-T2 | not usable alone |
| P7-SW (= FB-RRWF) | 1 | invalid → RR + waveform | +0.014 / +0.010 | retain as experimental |
| P7-D1 | 1 | run-resistant RR reference | +0.006; G3 | reject |
| P7-C2, P7-L1, P7-L2 | 1 | second channel; lead, polarity and gain stress | −0.06 to −0.10; polarity and gain sensitive | characterisation |
| A1–A3, P7-RR | 2 | causal RR-only | 0.317 → 0.445 | baseline established |
| P7-WF | 2 | waveform-only | 0.325 | reference point only |
| FB-WF, FB-RR, FB-CONF, ABST-1, ABST-2, FB-E602 | 2 | fallback, blend, abstention | §3.3 | see §3.3 |

## 4. Limitations

- **One population.** 22 development patients from one 1975–79 Holter database, re-used for selection since Phase 2.
  The confirmation seeds re-use them.
- **Several results were already seen** in round 1 (P6-T2, E602, P7-H0, P7-SW), so comparisons among them are not new
  evidence.
- **Wide intervals.** With 22 heterogeneous patients the morphology steps have half-widths of about ±0.11. Effects
  smaller than about 0.1 cannot be resolved; roughly 100 patients would be needed for ±0.05.
- **The headline metric includes F**, which no model learns (90 % of F beats are one patient). N/S/V macro F1 is
  reported alongside.
- **Inputs.** Expert beat positions; MLII at 360 Hz only; no detector, device or noise effects; uncalibrated scores.
- **Analysis approximations** in the attribution (contamination count; crude QRS width).

## 5. Final recommendation

- **Promote: nothing.** P6-T2 stays the working reference.
- **Retain as experimental:**
  - **FB-RR (P6-T2 with a causal RR-only fallback when the template is invalid)** — the strongest candidate. It
    passes every gate on the confirmation seeds and its interval excludes zero there, but it fails V protection on
    the selection seeds.
  - FB-CONF, FB-RRWF, ABST-2 — weaker.
- **Reject:**
  - FB-WF (waveform-only fallback);
  - ABST-1 as a default policy (47 % of V beats unanswered);
  - the waveform-only model as anything but a reference point.
- **Scientific conclusion.**
  - Causal rhythm is the dependable information source.
  - Morphology and patient-relative history change *which* patients and classes are right more than *how many*. Their
    net value is not demonstrated with 22 patients.
  - Patient-relative information must not be trusted at record start, during invalid stretches or just before them.
- **Next steps:**
  1. Pre-register a **reliability-gated RR/morphology combination**, because RR-only is right on most of the
     morphology model's worst errors.
  2. Check, as analysis, whether an irregularity indicator separates SVTA from AF before any run-aware rhythm model.
  3. Obtain patient-diverse data (`PHASE7_DATA_REQUIREMENTS.md`). The MIT-BIH Supraventricular database is now
     reserved untouched for the next external test.

## 6. Reproduction

```powershell
# round-2 models (phase7 root; .venv-gpu for training)
foreach ($s in 42,1,2,3,4,5) { .\.venv-gpu\Scripts\python.exe scripts\phase7.py run P7-RR --seed $s; .\.venv-gpu\Scripts\python.exe scripts\phase7.py run P7-WF --seed $s }
# analysis: A1-A3, ladder, secondary, reliability, fallback/abstention, attribution, figures (~6 min)
.\.venv-gpu\Scripts\python.exe scripts\phase7_r2.py all
.\.venv-ml\Scripts\python.exe scripts\phase7_r2_tables.py
.\.venv-ml\Scripts\python.exe -m pytest tests\test_phase7.py tests\test_phase7_r2.py -q
```

- **Prerequisites:** round-1 runs P7-H0 (6 seeds) and the Phase-6 out-of-fold predictions; commands in
  `PHASE7_REPORT.md`.
- **Outputs:**
  - `phase7/results/` (`round2.json`, CSVs, `round2_tables.md`, `round2_lr_oof.npz`, `RESERVED_EXTERNAL_DATASET.json`,
    `round1_manifest.json`);
  - `phase7/figures/round2_*.png`;
  - runs `phase7/runs/P7-RR`, `phase7/runs/P7-WF`;
  - configs `phase7/configs/P7-RR.json`, `P7-WF.json`.
- **Code:** `src/ecgml/p7.py` gains the opt-in side-feature-only input class `P7Inputs`, used only when a config has
  no waveform channel. Tests show that configs with channels give identical inputs.
