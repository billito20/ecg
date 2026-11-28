# Phase-3 v1 CNN runs on CPU (archived, complete runs)

These 9 experiments ran to completion on the CPU (torch 2.12.0+cpu, `.venv-ml`) under config phase3-v1
(`configs/phase3_v1.json`) before the user asked to switch to the GPU: cnn_patient_relative, cnn_window350 and
cnn_window350_no_post_rr, each with seeds 42/1/2. The causal and causal_patient_relative CPU runs were stopped
unfinished and have no results. Logs: `logs/phase3_v1_cpu_partial/` (including the seed-2 segmentation fault).
Per-fold checkpoints: `models/phase3/_v1_cpu_partial/`.

The primary phase-3 CNN results are the GPU runs (phase3-v2) in `reports/phase3/cv/`. These CPU runs are kept only
as a device-robustness cross-check (identical data, folds, seeds and hyper-parameters).
