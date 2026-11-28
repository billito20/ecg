# PROGRESS — ECG beat-classification ML pipeline

Scope (this phase): MIT-BIH beat classification only. No dashboard, web app, hardware, serial, firmware,
Proteus or embedded export. An earlier, broader prototype from a previous session is preserved
(see "Earlier prototype" below) and is not part of this pipeline.

## Environment (2026-11-17)
- Windows 11, i7-12700H (14 cores / 20 threads), 31.7 GB RAM, NVIDIA RTX 3050 Laptop 4 GB.
- Python 3.13.12 in isolated `.venv-ml` (include-system-site-packages = false). Bare `python` is a Store alias; use `py -3.13`.
- PyTorch 2.12.0+cpu. CUDA is available in hardware, but only the CPU wheel is cached locally; an earlier session's
  126 MB wheel download stalled on this network, so a ~2.5 GB CUDA wheel was not attempted. Code selects CUDA
  automatically (`configs/cnn.json: device=auto`) if a CUDA build is installed. Training ran on CPU.
- Pinned direct deps: `requirements.txt`; full freeze: `requirements-lock.txt`.

## Milestones
- [x] **Workspace inspection.** Found earlier prototype (`ecg/`, `demo.py`, `artifacts/`, `.venv313`, logs). Its Streamlit
  demo was still running (PIDs 24468/34160) and depends on those files, so they were left in place untouched.
  Old README/PROGRESS/RESULTS/requirements copied to `legacy_prototype/`; old tests moved there.
- [x] **Data download & validation** — `scripts/download_data.py`. All 48 records (.hea/.dat/.atr) present in `data/raw`
  and match the official `SHA256SUMS.txt`; nothing re-downloaded. WFDB download path verified separately: record 100
  fetched with `wfdb.dl_database` into an empty scratch folder, all 3 files byte-identical to official checksums.
  First attempt passed `mitdb/1.0.0` and got HTTP 404 (wfdb appends the version itself); fixed by passing `mitdb` and
  asserting PhysioNet's current version equals the pinned 1.0.0.
  WFDB validation: 48/48 records, 360 Hz, 650000 samples, 2 channels, mV, finite, annotations in range.
  MLII absent in 102 and 104 (paced anyway); in 114 MLII is channel 2 (selected by name). Samples at ADC limits are
  reported (116 MLII: 928; 103 V2: 245; 223 V1: 707), not removed.
- [x] **Label mapping** — `configs/labels.json`. AAMI groups per de Chazal 2004 Table I; symbol meanings checked against
  PhysioNet annotation table. `!` (ventricular flutter wave) excluded as a non-beat (472 in record 207). No unmapped symbols.
- [x] **Split** — `scripts/prepare_data.py`, `data/splits/split_manifest.json`. Test = de Chazal DS2 minus record 202
  (202 is the same subject as DS1 record 201 → moved to development side: documented leak in the classic DS1/DS2 split).
  Validation = 5 development subjects chosen by exhaustive deterministic search on development-side counts only:
  108, 114, 205, 207, 223. Train: 17 subjects/18 records; validation 5/5; test 21/21. Disjointness asserted.
- [x] **Preprocessing** — zero-phase 0.5–40 Hz Butterworth (order 2), 256-sample window [-250 ms, +461 ms),
  per-beat z-score, RR timing (pre/post/local/avg). Beats: train 42,358; validation 10,753; test 47,534.
  Figures in `reports/figures/`.
- [x] **Baseline** — `scripts/train_baseline.py`. Logistic regression, C∈{0.01,0.1,1}; best C=0.01.
  Validation macro F1 (N,S,V,F) 0.3661, balanced accuracy 0.3917. S recall 0.086 (validation S dominated by record 207,
  whose S beats are barely premature: median pre-RR/local-RR 0.93 vs 0.78 in training).
- [x] **CNN smoke test** — `train_cnn.py --smoke` (3000/2000 beats, 2 epochs): ran end to end, saved model/card/plots.
- [x] **CNN full training, v1** (class-weight cap 100): 46,933 params, CPU, early stop at epoch 10, best epoch 2,
  validation macro F1 0.4267. Problem found on validation: 1,191 validation beats predicted Q (class with 8 training,
  0 validation beats), mainly record 207's normal beats; baseline 66. Archived in `reports/revisions/v1_weight_cap_100/`.
- [x] **Revision v2** (single change, both models): class-weight cap 10. Baseline best C=0.1, validation macro F1 0.3499.
  CNN early stop at epoch 21, best epoch 13, validation macro F1 0.4161, balanced accuracy 0.5558; false Q 42.
  v1 scored slightly higher validation macro F1; v2 kept because it fixes the Q-weight flaw (decision not reversed on score).
- [x] **Selection** — `scripts/select_model.py`: CNN (0.4161 vs 0.3499 validation macro F1). Copied to `models/selected`.
- [x] **Held-out test (once)** — `scripts/evaluate_test.py`: macro F1 0.4077, balanced accuracy 0.4659, accuracy 0.8133.
  F1: N 0.891, S 0.278, V 0.841, F 0.008, Q 0.020 (7 beats). Second run attempt refused by the guard (exit 1), as designed.
- [x] **Inference verification** — `scripts/verify_inference.py`: fresh-process reload of baseline/CNN/selected reproduces
  pre-save validation predictions (argmax agreement 1.0; max score diff 0 / 1.8e-7); 7 invalid-input cases rejected.
  `scripts/predict.py --record 100` ran (2,271 beats).
- [x] **Checks** — `pytest -q`: 36 passed (`logs/pytest.log`).
- [x] **Docs** — README.md (commands, methods), reports/RESULTS.md (results, errors, limitations).

## Phase 2 — generalization analysis (development data only; test set NOT reused)
Requested: F audit, controlled feature comparison, patient-grouped CV on development subjects, explicit Q handling.
- [x] Refactored the CNN training loop into `src/ecgml/training.py` (input modes: waveform+rr, waveform, rr,
  waveform+rr_no_amplitude). **Reproducibility check:** first refactor did NOT reproduce the test-evaluated CNN
  (validation macro F1 0.4141 vs 0.4161). Cause: column fancy-indexing returned a Fortran-ordered float32 array, changing
  summation order of the standardization mean by ~1e-6, which training amplified. Fixed with `np.ascontiguousarray`;
  re-run now reproduces the original weights exactly (all tensors equal, validation score diff 0.0).
  (A smoke-model comparison was initially misleading because the stored smoke model predated the weight-cap change.)
- [x] Supplementary supported-class metrics (classes with >= 50 beats) added next to 5-class metrics everywhere.
  Test metrics recomputed with `evaluate_test.py --rerun-identical`: per-beat predictions byte-identical (sha256 OK),
  all original values unchanged; added supported (N,S,V,F) macro F1 0.5046, balanced accuracy 0.5466.
- [x] F audit (`scripts/audit_f.py` → `reports/audit/`): mapping correct; F is 97 % one patient in train (208) and 94 % one
  patient in test (213); 50 % of 208's F beats have the next beat inside the 461 ms window (2–8 % for other groups);
  F weight = 45× N; on validation, 906 of the selected CNN's 1,086 false F are record 207 `L` beats.
- [x] 5-fold patient-grouped CV on the 22 development subjects (`data/splits/cv_folds.json`): 14 experiments completed
  (6 logistic regression, 8 CNN; CNN ~19–27 min each on CPU, 3 in parallel). Summary `reports/cv/summary.md`,
  F audit `reports/audit/f_audit.md`, write-up `reports/RESULTS.md` section 6.
  Findings: CNN ≈ logistic regression (+0.017 supported macro F1, 3/5 folds); waveform-only worse in 5/5 folds;
  RR-only ≈ same macro F1 but S recall 0.25 vs 0.53; amplitude features no effect; F recall on held-out 208 ≤ 0.051
  everywhere, lower F weights → F recall 0; CNN seed spread: S F1 0.150–0.243; Q never correct (8 beats).
- [x] `scripts/cv_progress.py` (terminal progress bars) added at user request.
- Corrections made while writing up (verified against all 14 runs): 207 N recall 0.05 holds only for models using the
  waveform (RR-only 0.84–0.95); F recall on 208 bound is ≤ 0.051, not ≤ 0.05.
- Decision: no new model was tested on the held-out set; the frozen phase-1 test result remains official.
- Unicode console fix: scripts reconfigure stdout to UTF-8 (cp1252 console crashed on "→").

## Status (phase 1)
Acceptance criteria met. All numbers are from actual runs. Results are weak for S and fail for F; see reports/RESULTS.md.

## Possible next steps (not done; any change needs a NEW independent test protocol, since this test set has now been used)
- Patient-grouped cross-validation on the development side for more stable model selection.
- Causal filtering and a variant without post-RR (lower latency), required before any real-time use.
- R-peak detector + end-to-end evaluation (currently out of scope).
- External validation on another database (e.g. INCART, MIT-BIH Supraventricular) for S and F.

## Decisions
- Patient-level split decided at record/subject level before beat extraction; test fixed by literature (DS2) rather than
  by search, so it is not tuned. 201/202 kept together.
- Previous prototype (different random split) had already reported test results on 9 different test patients. This pipeline's
  design (DS1/DS2 split, RR features, logistic baseline) follows the published inter-patient literature, not those results.
- Validation partition is small (5 subjects) and dominated in S by record 207 — high variance; accepted rather than
  re-picking the split after seeing results.
- Class weights: training-only "balanced" weights capped at 100 (Q has only 8 training beats).
- post-RR used → one-beat decision latency (see README).

## Failures and fixes
- `wfdb.dl_database('mitdb/1.0.0', ...)` → 404 (double version). Fixed as above.
- Shell heredoc with quote characters failed while writing tests; rewrote files with the editor.
- Metric unit test had a wrong hand-computed expectation (0.667 vs correct 0.583); test corrected, function unchanged.
- I overwrote the prototype `requirements.txt` before copying it; restored verbatim from the earlier printed content to
  `legacy_prototype/requirements_prototype.txt`.

## Earlier prototype (not this pipeline)
`ecg/`, `demo.py`, `artifacts/`, `.venv313`, `.venv`, `config.json`, `run_pipeline.ps1`, `HARDWARE.md`, `*.log` in the root,
`data/processed/`, and `legacy_prototype/`. Safe to archive after stopping its Streamlit server.

## Phase 3 — generalisation improvement (started 2026-11-17 ~15:50)
Scope: INCART external coverage (no model use), patient-relative features, shorter window / causal inputs.
Config: `configs/phase3.json` (version phase3-v1, all thresholds fixed before results). INCART: `configs/external/incart.json`.
- [x] INCART download: wfdb.dl_database fetches one file at a time and reached only 43 MB in ~40 min
  (single PhysioNet connection measured at ~150 kB/s). Stopped and replaced by parallel resumable range downloads of the
  same official URLs with SHA-256 verification (`scripts/download_incart.py`). Running.
- [x] Causal filter option (sosfilt, zi = sosfilt_zi·x[0]) with design group-delay compensation of 2 samples
  (group delay 2.4–2.5 samples at 10–20 Hz). Original zero-phase path unchanged.
- [x] Patient-relative template (`src/ecgml/patient_relative.py`): median of up to 20 earlier accepted beats, RR gate
  0.85–1.2 and correlation ≥ 0.9, reset after 50 rejections; no labels, no future beats.
  Post-hoc label audit: 1.4 % (non-causal) / 1.7 % (causal) of template beats are abnormal; worst record 208 (36.5 % / 28.7 %).
- [x] Variants built on the identical 53,111 development beats (`scripts/prepare_phase3.py` → `data/beats_phase3/`);
  'original' re-extraction reproduces phase-1 arrays exactly. MIT-BIH test records are not processed.
- [x] Leakage tests `tests/test_phase3.py` (8 passed): template independent of future beats and labels; causal filter
  independent of future samples; no-post-RR inputs ignore the next beat; truncated real record 208 gives bit-identical
  earlier templates/windows.
- [x] Regression checks: refactored CV runner reproduces `lr_waveform+rr` exactly; CNN smoke run identical to the
  original script. (A first comparison against a stale smoke model, produced before the layout fix, was misleading.)
- [x] Logistic-regression phase-3 runs done (`logs/phase3_logreg.log`).
- [ ] 15 CNN runs (5 variants × seeds 42/1/2), 3 processes: `logs/phase3_cnn_s{42,1,2}.log`.
  The CPU is throttled (% Processor Performance ≈ 60 % of base clock; 1-thread batch 522 ms vs ~100 ms earlier), so
  epochs take 35–53 s instead of ~17 s. Resume: `python scripts/run_phase3.py` (skips finished experiments).
  Progress: `python scripts/cv_progress.py --phase3 --watch 30`.
- [ ] INCART inspection (`scripts/inspect_incart.py`), report (`scripts/report_phase3.py`).
- Failure 1: seed-2 CNN process crashed with exit code 139 (segmentation fault) at fold 2, epoch 2 of
  cnn_patient_relative_s2 (`logs/phase3_cnn_s2_crash1.log`); 7 GB RAM free, other two processes unaffected.
  The wrapper's "completed" notification only meant the shell ended. Restarted once with `python -X faulthandler`
  so a repeat crash produces a native stack trace. The unfinished experiment restarts from fold 1 (no partial results kept).
- [x] INCART downloaded: 230/230 files verified against official SHA256SUMS.txt (75 records, 32 patients).
  Inspection (`scripts/inspect_incart.py` → `reports/incart/coverage.md`), no model used:
  N 153,671 / S 1,960 / V 20,011 / F 219 / Q 6 beats. Patients with >=10 beats: S 10 (one patient = 57 % of S),
  V 28, F 6 (largest patient share 26 %), Q 0. Extra AAMI-standard symbols outside our mapping: `n` 32, `B` 1.
  Lead II in all records, mV, 257 Hz -> resample_poly(360/257). 7 annotations at negative sample index (one per record
  I04, I17, I35, I44, I57, I72, I74) excluded from counts. Annotations mark the mid-QRS from all 12 leads and were not
  manually corrected (README); measured median offset to the lead-II peak 5.6 ms, 88 % within 10 ms.
- User request: use the GPU. CUDA PyTorch 2.12.0+cu130 (1.93 GB) downloaded with parallel range requests (the first
  attempt with curl failed: `-C -` cannot be combined with `-r`); sha256 verified against the PyTorch index; installed
  into a separate `.venv-gpu` (CPU env untouched). RTX 3050 Ti Laptop GPU, CUDA 13.0 runtime, driver 617.42.
  Benchmark: 3.6–6.3 s/epoch on GPU vs 35–53 s on the throttled CPU; a 2-epoch repeat gave bit-identical weights
  (not guaranteed: adaptive average pooling has no deterministic CUDA backward; warn_only mode).
  Config bumped to phase3-v2 (`configs/phase3_v1.json` kept): all phase-3 CNN runs on the GPU, including a GPU re-run of
  the original configuration, so every CNN comparison uses one device.
- Correction: when stopping the CPU runs I first said none had finished. In fact the CPU throttling had ended
  (runs took ~7 min each) and 9 of 15 CPU runs had completed; they are archived intact in
  `reports/phase3/_v1_cpu_partial/` (README there) and used as a device cross-check.
- [ ] 18 GPU runs (6 variants × seeds 42/1/2): `logs/phase3_cnn_gpu_s{42,1,2}.log`.
- [x] 18 GPU runs completed without errors (~25 min total; 155–195 s per experiment). `scripts/report_phase3.py` →
  `reports/phase3/PHASE3_TABLES.md`, `phase3_summary.json`, `confusion_matrices.png`; narrative
  `reports/phase3/PHASE3_REPORT.md`. Device check: GPU − CPU (original config) −0.005 supported macro F1; the 9 archived
  CPU runs agree with GPU within 0.006.
  Key results (CNN, 3 seeds, supported macro F1): original 0.410 ± 0.023; +patient-relative 0.454 ± 0.029 (paired +0.037,
  4/5 folds) but S recall 0.545 → 0.408; fully causal 0.382 ± 0.013 (−0.031, 1/5); combined 0.429 ± 0.005 (+0.036 vs
  original 4/5; +0.068 vs causal 5/5) but S recall 0.360 and balanced accuracy 0.546 vs 0.564. F/Q unsupported.
  Patient 115 (all N) increasingly called S once post-RR is removed.

## Status (phase 3)
Deliverables complete. Frozen MIT-BIH test untouched; INCART not used for evaluation. Next decision for the user:
which configuration to freeze before a one-time INCART evaluation (see PHASE3_REPORT.md §6).

## Phase 4 — patient-independent causal model research (2026-11-17)
Isolated directory `phase4/` (configs, data cache, runs, final models, reports, logs). Pre-registration written before
any result (`phase4/PREREGISTRATION.md`; Amendment 1 appended post hoc for the V-recall gap). Engine:
`scripts/phase4.py`, `src/ecgml/p4engine.py`, `p4report.py`, `p4features.py`.
- Reproduction gate: Phase-3 references (R-NC, R-C0, R-C1 × 3 GPU seeds; LR references) bit-identical through the new engine.
  Bugs found/fixed: float32 vs float64 RR gating (record 203), truncated shell here-doc in p4engine.py, background
  jobs started in the wrong working directory (relaunched with absolute paths), a syntax error in phase4_tables.py.
- 25 experiments (48 CNN seed runs, 6 LR, 4 ensembles/decision rules). Leaderboard: `phase4/reports/PHASE4_EXPERIMENT_LEADERBOARD.csv`.
- Kept: rr_v2 (causal slow RR baseline), template v2 (contamination 1.71 % → 0.84 %), relative-only waveform (E602).
  Rejected: wider window, patient balancing, focal loss, residual CNN, time-stretch, averaging, CV S threshold (blocked by S gate).
- Selected/frozen: E602 — supported macro F1 0.479 ± 0.010 (R-C1 0.429), S recall 0.545 (R-C1 0.360), N→S 0.046;
  V recall 0.825 (R-C1 0.900) — documented regression (patients 207, 118, 215). F not learnable (208 concentration); Q unsupported.
- Final models on all development patients `phase4/final/E602`, reload verified; `phase4/FROZEN_CANDIDATE.json` written.
  External INCART evaluation prepared (`scripts/phase4_external_eval.py`, protocol frozen) and NOT executed.
- Recommendation: GO for the one-time external evaluation (user decision); NO-GO for any clinical/real-time claim.

## Phase 5 — one-time external evaluation of frozen E602 on INCART (2026-11-18)
- Pre-execution checks (`phase5/pre_execution_checks.json`): 10/10 frozen checksums, protocol hash, reload verification,
  guard, INCART 230/230 official checksums (75 records, 32 patients, 257 Hz, lead II), 16 pipeline tests — all passed.
- Executed once: `.venv-ml\Scripts\python.exe scripts\phase4_external_eval.py --execute` (01:30–01:33, exit 0);
  result `phase4/external/incart_results.json` (sha256 cd98cbc5…); second run refused by the guard.
- Post-hoc analysis (`scripts/phase5_analysis.py`) rebuilt per-beat predictions with the frozen functions and verified
  them identical to the official pooled and per-patient confusion matrices before analysis.
- Results (175,804 beats, 32 patients): supported macro F1 0.520 [0.448, 0.586]; 5-class 0.416; supported balanced
  accuracy 0.795; S recall 0.880 (precision 0.199); V recall 0.855 (precision 0.728); F recall 0.562 at precision 0.016
  (7,672 F predictions); Q 0/6; N false-positive rate 11.8 %.
- V misses concentrated in patients 19, 27, 14 (70 %); mechanism: template contamination by V (patient 19: 59 % of
  admitted beats V) and non-premature template-like V → mostly predicted F.
- Correction during write-up: 20 (not 19) of 28 V patients have recall ≥ 0.9.
- Decision: **B — partial generalisation**. Deliverables in `phase5/`. E602 was not modified; INCART is now used and can
  no longer serve as an untouched test set.

## Phase 6 — template integrity and F-class learning (2026-11-18; development data only)
- Isolated `phase6/` (engine root via ECG_EXP_ROOT; `scripts/phase6.py`). Pre-registration with new V-protection and
  per-patient gates (`phase6/PREREGISTRATION.md`). INCART and the MIT-BIH test set never read.
- Reproduction: P6-R0 == Phase-4 E602 and P6-R0R == E602R bit-for-bit.
- Template v3 (`src/ecgml/p6template.py`): strict / quarantine / multi-cluster / rollback / confidence; equals v2 when
  off; causal tests pass (`tests/test_phase6.py`, 8). Bugs: dict-equality in cluster eviction (fixed + test added); a
  missing parenthesis in an engine patch (fixed before any run).
- Contamination (v2 → quarantine): V share 0.39 % → 0.14 %, record 208 62 → 0 V, coverage −4.7 pp (criterion met).
  Rollback never triggered (null, not trained).
- Models: P6-T2 (quarantine) promoted: 3-seed +0.020 (5/5), six-seed +0.014 (4/5), V recall 0.814 → 0.863, S 0.528 → 0.546.
  Rejected: strict, multi-cluster (V gate), confidence, absolute-QRS (S/per-patient gates), quarantine+F-cap.
  F-cap passed general gates without F improvement.
- F: not learnable (pre-registered criterion failed; dedicated F classifier 208 recall 0.32, others 0.07, precision 0.16).
- Final models `phase6/final/P6-T2` (reload verified). Recommendation: B — PARTIAL. Reports in `phase6/reports/`.
