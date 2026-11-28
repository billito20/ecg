# SVDB dataset provenance (Phase 9)

| Item | Value |
|---|---|
| Database | MIT-BIH Supraventricular Arrhythmia Database (SVDB), version 1.0.0 |
| Source | PhysioNet, https://physionet.org/content/svdb/1.0.0/ (files from https://physionet.org/files/svdb/1.0.0/) |
| DOI | 10.13026/C2V30W |
| Licence | Open Data Commons Attribution License v1.0 (ODC-By 1.0): use allowed with attribution |
| Downloaded | 2026-11-18, about 17:01 local time (UTC+2), by `phase9/scripts/download_svdb.py` (reuses the project's `ecgml.data` fetch / verify code) |
| Location | `phase9/data/svdb/` (53 MB; 416 files; never modified after download) |
| Integrity | every file checked against the official `SHA256SUMS.txt`: 416/416 match, 0 failed, 0 invalid records (`phase9/results/DOWNLOAD_CHECKSUMS.json`) |
| Content | 78 records (800–812, 820–829, 840–894 as listed in `RECORDS`), each with `.hea`, `.dat`, `.atr`, `.xws`; reference annotator `atr` = "reference beat and signal quality annotations" |
| Signals | 2 channels named only `ECG1` and `ECG2` (the actual leads are not documented); 128 Hz; 230,400 samples = 30 min; format 212, gain 200 adu/mV, 10-bit |
| Subjects | **not documented.** No header comments, age, sex, medication or subject identifier. Recordings cannot be linked to people, so subject independence cannot be verified (see `SVDB_DATASET_AUDIT.md`). |
| Software | Python 3.13.12, wfdb 4.3.1, scipy 1.17.1, numpy 2.4.3, torch 2.12.0+cpu |

## Required attribution

When these results are reported, cite both:

- Greenwald SD. *Improved detection and classification of arrhythmias in noise-corrupted electrocardiograms using
  contextual information.* Thesis, Harvard-MIT Division of Health Sciences and Technology, 1990.
- Goldberger AL, Amaral LAN, Glass L, Hausdorff JM, Ivanov PCh, Mark RG, Mietus JE, Moody GB, Peng C-K, Stanley HE.
  PhysioBank, PhysioToolkit, and PhysioNet: Components of a new research resource for complex physiologic signals.
  *Circulation* 101(23):e215–e220, 2000.

## Status of the dataset in this project

- **Phases 2–8:** reserved and never opened (`phase7/results/RESERVED_EXTERNAL_DATASET.json`).
- **Phase 9:** opened once for external testing under `phase9/PREREGISTRATION.md`, written after the header-only
  inspection and before any annotation was read.
- **After Phase 9: consumed.** It may not be used to train, tune, calibrate or select any model. It may not be
  described as untouched again. Any future model needs a different external test set.
- **Not used:** INCART and the frozen MIT-BIH test partition were not opened in Phase 9.
