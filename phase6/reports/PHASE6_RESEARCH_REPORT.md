# Phase 6 research report — template integrity and minority-class learning

**Recommendation: B — PARTIAL.**
- **Contamination:** template contamination was meaningfully reduced. Quarantine admission removed 64 % of
  ventricular contamination overall and 100 % in record 208.
- **Best model:** P6-T2 (E602 + quarantine) improves development performance modestly but consistently. Six-seed
  paired supported macro F1 +0.014 (4/5 folds); V recall 0.814 → 0.863; S recall 0.528 → 0.546; no patient loses
  more than 0.15.
- **F** is **not learnable** from the available development data, and important patient weaknesses remain (207, 201/202,
  209; template dependence).
- **Development evidence only.** INCART has been used, so **no claim of improved external generalisation is possible.**

## 1. Setup and protection
- **Isolation.** The isolated `phase6/` tree (configs, data cache, runs, final models, reports, logs) uses the Phase-4
  engine with `ECG_EXP_ROOT=phase6` (`scripts/phase6.py`).
- **Data.** MIT-BIH development patients only (22 patients, 53,111 beats), the same 5 patient-grouped folds, seeds
  42/1/2 (+ 3/4/5 for selection candidates). INCART and the MIT-BIH test set were never read.
- **Integrity of earlier results.** Phase-4 E602 artefacts were verified (10 checksums). The official INCART result
  hash is unchanged. Phase-1 test files are unchanged.
- **Pre-registration** (`phase6/PREREGISTRATION.md`, before any result) adds a **V-protection gate** and a
  **per-patient regression gate** (from Phase-4 Amendment 1), a contamination success criterion and an F-learnability
  criterion.
- **Reproduction gate:** P6-R0 (E602 through the Phase-6 engine) is **bit-identical** to Phase-4 E602 on seeds
  42/1/2, and P6-R0R to E602R on seeds 3/4/5.
- **Tests:** `tests/test_phase6.py` (8). Template v3 with all switches off equals v2 on real records; every new
  mechanism is causal under real-record perturbation; the multi-cluster eviction path runs; the patient-share cap works.

## 2. Template integrity (full report: `PHASE6_TEMPLATE_INTEGRITY_REPORT.md`)
- **Mechanism (development analogues 208, 207, 223, 106):** the V beats admitted by v2 are non-premature (RR / baseline
  0.94), almost identical to an already-drifted template (correlation 0.994) and **2.4× wider** than admitted normal
  beats (78 vs 33 ms). The gate checks timing and similarity but never whether the admitted morphology is a plausible
  conducted beat.
- **Data-level results:**
  - **Quarantine:** V contamination 0.39 % → 0.14 %; record 208 62 → 0 V; coverage −4.7 pp. **Criterion met.**
  - **Multiple clusters:** V 0.39 % → 0.01 %, but S contamination +60 % and coverage −9 pp. Criterion met, with side
    effects.
  - **Strict admission:** V −10 %; criterion not met.
  - **Rollback:** never triggered (0 drift events).
  - **Confidence weighting:** template unchanged.
- **Initialisation and recovery:**
  - No method leaves a record without a template; the first valid template arrives after about 10–11 beats.
  - Recovery after invalidity is slower for every new method: median 4 beats (v2) vs 8.5 (quarantine), 16.5 (multi)
    and 22 (strict).
  - With patient history removed, every patient-relative model collapses (supported macro F1 0.26).

## 3. Experiments (leaderboard: `PHASE6_EXPERIMENT_LEADERBOARD.csv`)
| ID | One change vs E602 | Supported macro F1 (3 seeds) | S recall | V recall | N→S | N→V | N→F | F precision | Paired Δ (folds) | Decision |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| P6-R0 | — (E602 reproduction) | 0.479 ± 0.010 | 0.545 | 0.825 | 0.046 | 0.037 | 0.022 | 0.019 | — | reference |
| P6-T1 | strict admission | 0.478 ± 0.005 | 0.553 | 0.843 | 0.041 | 0.046 | 0.027 | 0.020 | −0.003 (2/5) | rejected (G3, V gate) |
| **P6-T2** | **quarantine** | **0.496 ± 0.003** | 0.564 | **0.874** | 0.040 | 0.038 | 0.026 | 0.025 | **+0.020 (5/5)** | **promoted** |
| P6-T3 | multiple clusters | 0.492 ± 0.008 | **0.635** | 0.804 | 0.041 | 0.034 | 0.018 | 0.018 | +0.007 (3/5) | rejected (G3, V gate); S-recovery |
| P6-T4 | drift rollback | — | — | — | — | — | — | — | — | null (never triggered; not trained) |
| P6-T5 | confidence weighting | 0.490 ± 0.013 | 0.546 | 0.822 | 0.044 | 0.035 | 0.020 | 0.039 | +0.008 (3/5) | rejected (G3) |
| P6-M1 | absolute QRS summary | 0.492 ± 0.007 | 0.526 | 0.865 | 0.044 | 0.041 | 0.017 | 0.042 | +0.009 (4/5) | rejected (S, per-patient: 207 S 0.47 → 0.01) |
| P6-F1 | F weight cap 50 %/patient | 0.493 ± 0.016 | 0.565 | 0.824 | 0.041 | 0.034 | 0.022 | 0.032 | +0.012 (5/5) | passes gates; no F improvement |
| P6-C1 | quarantine + F cap | 0.491 | 0.584 | 0.856 | 0.043 | 0.039 | 0.028 | 0.025 | vs T2 −0.009 (0/5) | rejected |
| P6-T2R / C1R / R0R | seeds 3/4/5 | 0.490 / 0.494 / 0.485 | 0.528 / 0.541 / 0.511 | 0.852 / 0.825 / 0.804 | | | | | T2R vs R0R +0.008 (4/5) | robustness |
Model size and speed are identical across CNN variants: 48,085 parameters (48,725 for M1), training 40–42 s per fold,
inference 0.11–0.14 ms per beat.

## 4. Answers
| Question | Answer |
|---|---|
| What improved? | Template contamination: V share −64 %, record 208 −100 %. V recall +0.049, S recall +0.018, S precision 0.18 → 0.21 and supported macro F1 +0.014, all six-seed; consistent in 4/5 folds and 5/6 seeds; no patient regression > 0.15. Patient 215 V recall 0.31 → 0.74; 208 V 0.92 → 0.99. |
| What became worse? | Template coverage −4.7 pp and slower recovery (median 8.5 vs 4 beats). N→V +0.004. 207 S 0.47 → 0.36; 118 V 0.21 → 0.10 (16 beats). On fresh seeds alone the gain is only +0.008 with N→V +0.007. |
| Is F learnable from the available development data? | **No.** The pre-registered criterion fails for every model, including a dedicated F-vs-rest classifier (208 recall 0.32, other patients 0.07, precision 0.16). Four of five training folds are 90–93 % patient 208; F morphology is part-normal and patient-dependent. More F patients are required (candidates and licences in `PHASE6_F_CLASS_ANALYSIS.md`). |
| Has template contamination been meaningfully reduced? | **Yes**, by the pre-registered criterion (quarantine; multiple clusters too, with S side effects). It is not eliminated in bundle-branch rhythms (207 still admits 44 V). |
| Were S and V protected? | Yes for the selected model (S +0.018, V +0.049, N→S −0.004, N→V +0.004 within the gate). The multi-cluster and absolute-QRS variants would have hurt V or S and were blocked by the new gates. |
| External generalisation? | **Not assessed and not claimed.** INCART was consumed in Phase 5; a new untouched external dataset would be needed. |

## 5. Next research bottleneck
1. **F needs data:** fusion beats from many patients, for example from the European ST-T or Long-Term ST databases
   after provenance, licence and compatibility review, with one database kept untouched for external testing.
2. **A safe fallback when the template is invalid.** The absolute-QRS and multi-cluster variants were more robust
   without history (0.39 vs 0.26). Gating between a template model and a history-free model on template validity is
   the logical next experiment.
3. **Bundle-branch and AF/SVTA patients (207, 201/202, 209)** need rhythm-context features beyond the slow RR baseline.

## 6. Reproducibility
```powershell
.\.venv-ml\Scripts\python.exe scripts\phase6.py build P6-T2                 # data (template v3, quarantine)
.\.venv-gpu\Scripts\python.exe scripts\phase6.py run P6-T2 --seed 42         # per seed; 1 and 2 likewise
.\.venv-ml\Scripts\python.exe scripts\phase6.py aggregate P6-T2
.\.venv-ml\Scripts\python.exe scripts\phase6_compare.py P6-T2                # Phase-6 gates vs P6-R0
.\.venv-ml\Scripts\python.exe scripts\phase6_template_audit.py; .\.venv-ml\Scripts\python.exe scripts\phase6_f_analysis.py
.\.venv-ml\Scripts\python.exe scripts\phase6_tables.py                        # leaderboard, per-patient CSV
$env:ECG_EXP_ROOT="E:\ecg\phase6"; .\.venv-gpu\Scripts\python.exe scripts\phase4_freeze.py train P6-T2; .\.venv-gpu\Scripts\python.exe scripts\phase4_freeze.py verify P6-T2
```
- **Configs:** `phase6/configs/`. **Per-run artefacts:** `phase6/runs/<ID>/` (out-of-fold predictions, metrics,
  per-fold checkpoints, gate files). **Final models:** `phase6/final/P6-T2/`. **Logs:** `phase6/logs/`.
