# Phase 6 — F (fusion) class analysis

MIT-BIH development patients only. Source: `f_analysis.json` (`scripts/phase6_f_analysis.py`) and the F columns of
the leaderboard.

## 1. Representation per training fold
| Fold | Held-out F beats | Training F beats | Training F patients | Largest training patient's share |
|---|---:|---:|---:|---:|
| 1 (208 held out) | 376 | **39** | 8 | 36 % |
| 2 | 17 | 398 | 7 | **93 %** |
| 3 | 2 | 413 | 9 | **90 %** |
| 4 | 6 | 409 | 8 | **91 %** |
| 5 | 14 | 401 | 8 | **93 %** |
- In four of five folds, F training is essentially one patient (208).
- When 208 is held out, the model trains on 39 F beats from 8 patients and must find 376 beats from a patient it
  has never seen.
- **F is not sufficiently represented in any training fold:** either one patient dominates, or there are too few
  beats.

## 2. Morphology across patients (median z-scored F templates, patients with ≥ 5 F beats)
| Patient (F beats) | F vs other patients' F | F vs own N | F vs own V | F vs other patients' N | F vs other patients' V |
|---|---:|---:|---:|---:|---:|
| 208 (372) | 0.89 | 0.77 | 0.70 | 0.73 | 0.30 |
| 223 (14) | 0.88 | **0.97** | 0.57 | 0.66 | 0.25 |
| 205 (11) | 0.90 | **0.93** | −0.76 | 0.74 | 0.34 |
| 124 (5) | 0.83 | 0.82 | −0.33 | 0.78 | 0.38 |
- **There is a shared F shape:** F templates correlate 0.83–0.90 across patients.
- **But it is barely distinct from N:** in 223 and 205, F is closer to the patient's own N beats (0.93–0.97) than to
  other patients' F. Fusion beats are, by definition, partly normal conduction.
- **The distinctive part varies by patient:** it depends on each patient's own ectopic focus (208's F resembles its V,
  correlation 0.70; 205's F is anti-correlated with its V).
- **What the model learns is patient-specific:** what separates F in 208 is 208's particular V morphology mixed with
  its N.

## 3. How F is confused (E602 out of fold, 3 seeds summed)
- **True F beats** (1,245 predictions) were predicted as **V 1,018**, N 111, S 40 and F 73.
- **False F** mostly comes from **normal beats** of patients 203 (1,082), 109 (530), 116 (417), 208 (271) and
  106 (250), and from V beats of 215 (312) and 223 (201).
- **F is a catch-all** for ambiguous or wide-ish beats, as on INCART, where 74 % of F predictions were normal beats.

## 4. Experiments that targeted F
| Experiment | F recall: 208 held out | F recall: other patients | F precision | F predicted | Verdict |
|---|---:|---:|---:|---:|---|
| E602 (P6-R0) | 0.03 | 0.29 | 0.019 | ~1,200 | — |
| F cap 50 % per patient (P6-F1) | 0.06 | 0.39 | 0.032 | — | passes the general gates (+0.012, 5/5; S +0.020) but **F is unchanged in practice** |
| Absolute QRS summary (P6-M1) | 0.08 | 0.40 | 0.042 | — | rejected (S and per-patient gates) |
| Quarantine + F cap (P6-C1) | 0.05 | 0.46 | 0.025 | — | adds nothing over quarantine |
| All other variants | 0.03–0.09 | 0.20–0.39 | 0.018–0.039 | — | — |
| **F-vs-rest research classifier** (logistic regression, balanced, 5 patient folds) | **0.32** | **0.07** | **0.16** | 751 | ROC AUC 0.76; average precision 0.080 (chance 0.008); best precision at recall ≥ 0.3 is 0.12 |
- **Patient-balanced sampling, focal loss and class-balanced weighting** were tested in Phase 4 (E401, E402; class
  weights in every run). None helped there, so they were not repeated. Class-balanced *sampling* matches class
  weighting in expectation and was not run separately.
- **Augmentation:** time-stretch was rejected in Phase 4 (E603). No F-specific augmentation was run: synthesising
  fusion beats would invent the very morphology the model is supposed to learn.

## 5. Is F learnable from the available development data? — **No.**
- **The pre-registered criterion** (out of fold, all three needed: recall on held-out 208 ≥ 0.30, recall on other F
  patients ≥ 0.30, pooled F precision ≥ 0.20) **is not met by any model.**
- **The best dedicated F classifier** reaches 0.32 recall on 208 but 0.07 on the other patients, at 0.16 precision.
  No CNN exceeds 0.04 precision.
- The data offer one dominant F patient and 42 F beats spread over 9 others. Fusion morphology is part-normal and
  patient-dependent. **More F patients are required.** Re-weighting, capping or loss changes cannot create patient
  diversity that is not in the data.

## 6. Candidate public datasets with F beats (provenance only; nothing downloaded)
| Database (PhysioNet) | Size / patients | Annotations | F coverage | Licence | Status |
|---|---|---|---|---|---|
| INCART 12-lead (incartdb) | 75 × 30 min, 32 patients | beat-level, AAMI-mappable | 219 F in 14 patients (measured in Phase 3) | ODC-By 1.0 | **consumed as the Phase-5 external test; must not be used for training or selection under the current protocol** |
| European ST-T (edb) | 90 × 2 h, 79 subjects | beat-level, MIT-BIH conventions (F code defined) | not verified: count `F` with `wfdb.rdann` after a provenance review | to confirm on the landing page | candidate for F training or a new external test |
| Long-Term ST (ltstdb) | 86 × 21–24 h, 80 subjects | beat-level, manually corrected `.atr` | not verified | to confirm | candidate (long recordings: many beats per patient) |
| MIT-BIH Supraventricular (svdb) | 78 × 30 min | beat-level | reported as very rare (< 5 F in published test splits) | to confirm | unlikely to help F; useful for S |
| MIT-BIH Long-Term (ltdb) | 7 recordings, 14–22 h | beat-level | not verified; only 7 patients | to confirm | low patient diversity |
| AHA database (ECRI) | 155 records | beat-level incl. fusion | not verified | **commercial licence** | requires purchase |

**Before introducing any of these:**
- Record provenance and licence.
- Verify F counts per patient from the annotation files.
- Check lead and sampling compatibility from the headers: these databases are not MLII-at-360-Hz recordings, and their lead sets and sampling rates must be confirmed before any use.
- Decide in advance which database is for training and which stays an untouched external test.

Sources consulted: [European ST-T annotations](https://physionet.org/content/edb/1.0.0/annotations.shtml),
[Long-Term ST Database](https://www.physionet.org/content/ltstdb/1.0.0/tables/),
[WFDB annotation codes](https://physionet.org/physiotools/wpg/wpg_36.htm),
[inter-patient F counts (MIT-BIH, INCART)](https://arxiv.org/html/2503.07276v1),
[DS2 fusion-beat confusion](https://arxiv.org/pdf/1810.04121).
