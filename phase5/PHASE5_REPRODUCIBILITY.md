# Phase 5 — Reproducibility record

## Frozen inputs (verified before execution; `pre_execution_checks.json`)
- **Candidate:** `phase4/FROZEN_CANDIDATE.json` (SHA-256 `5a42458a…a5`). E602; members `phase4/final/E602/s{42,1,2}.pt`
  with `.json` metadata.
- **Frozen checksums:** 10, all matching — weights, metadata, protocol, `scripts/phase4_external_eval.py`
  (SHA-256 `65ebeaf3…e9`), `configs/external/incart.json`, `configs/labels.json`, `configs/preprocess.json`.
- **Protocol:** `phase4/reports/PHASE4_EXTERNAL_EVALUATION_PROTOCOL.md`, hash matching the frozen value.
- **INCART v1.0.0** (DOI 10.13026/C2V88N): `data/external/incart/raw`, 230/230 files verified against the official
  `SHA256SUMS.txt`.

## Environment
- Python 3.13.12, numpy 2.4.3, scipy 1.17.1, scikit-learn 1.8.0, torch 2.12.0+cpu, wfdb 4.3.1.
- Windows 11. Inference ran on the CPU in `.venv-ml`. Exact package lock: `requirements-lock.txt`.

## Commands (in order)
```powershell
.\.venv-ml\Scripts\python.exe scripts\phase4_external_eval.py            # guard check: refuses without --execute
.\.venv-ml\Scripts\python.exe scripts\download_incart.py                  # re-verifies INCART checksums (no download if valid)
.\.venv-ml\Scripts\python.exe -m pytest -q tests\test_phase4_external.py tests\test_phase4.py tests\test_phase3.py
.\.venv-ml\Scripts\python.exe scripts\phase4_external_eval.py --execute  # ONE-TIME evaluation (done 2026-11-18 01:30-01:33)
.\.venv-ml\Scripts\python.exe scripts\phase5_analysis.py                  # post-hoc tables; asserts identity with the official result
```
The evaluation cannot be re-run: `--execute` refuses once `phase4/external/incart_results.json` exists (verified).
`phase5_analysis.py` can be re-run at any time. It re-verifies the frozen checksums, rebuilds the predictions, asserts
that the official confusion matrices are reproduced exactly, and regenerates the CSV and JSON files.

## Outputs and checksums
| File | SHA-256 |
|---|---|
| `phase4/external/incart_results.json` (official result) | `cd98cbc5d75110acf664df1bf94c5847f98db4f8d54b7e6af5f423f9f1a3cacc` |
| `phase5/per_beat_predictions.npz` | `0ca809c5a50ee744c3dd2e9553ca59c5360d6d599fa57aa4b0af04c458bca767` |
| `phase5/phase5_analysis.json` | `eab5bf9b2dac97a3c94308f482a91a500e9d26e5b3b42a7e5bade5e8ecd65019` |
| `phase5/PHASE5_CONFUSION_MATRIX.csv` | `5610692ce5e22a63d9d7ff3e317a10b0abb3d197a2cdc304ba16d44a00402d5c` |
| `phase5/PHASE5_PER_CLASS_RESULTS.csv` | `e2a50e5362197d00bf5cf3e164a5509159116f32fe78da84eef5897f06f7830b` |
| `phase5/PHASE5_PER_PATIENT_RESULTS.csv` | `64abf3883fea087e36b77000ae2e0de7971b86d8d7f15b382008da042a529c54` |
| `phase5/PHASE5_PER_RECORD_RESULTS.csv` | `4b459196d0d395bdc594ac0c1238f06db22841ddd0403060bbaec6d14a88f8dc` |
| `phase5/s_composition.json` | `5a8a32be844ac6751d287d0cd5209cd44a05629b7c439926f16ad6c9e8c8379d` |
Complete machine-readable metadata: `phase5/PHASE5_EVALUATION_METADATA.json`, which holds the hashes of every file
above plus the logs.

## Determinism
- **Inference:** CPU, deterministic. The post-hoc rebuild reproduced the official pooled and all 32 per-patient
  confusion matrices exactly.
- **Bootstrap intervals:** fixed seed 0, 1,000 patient resamples.

## What was NOT done
- No training, fine-tuning, recalibration, threshold selection or preprocessing change on INCART.
- No second evaluation run.
- The MIT-BIH test partition was not loaded.
- No commits, pushes, deployments or deletions.
