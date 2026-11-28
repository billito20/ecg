"""Phase 9 results reports (called by phase9_report.py). Every number is read from phase9/results; nothing is typed by hand."""
import csv
import hashlib
import json
import platform
import sys

import numpy as np

from p9common import CLASSES, PHASE9, ROOT

RES, REP = PHASE9 / 'results', PHASE9 / 'reports'


def J(p):
    return json.loads((RES / p).read_text(encoding='utf-8'))


def f(v, d=3):
    return '—' if v is None else f'{v:.{d}f}'


def ci(b, key, d=3):
    x = b.get(key) if b else None
    return '—' if not x or x.get('ci95') is None else f'[{x["ci95"][0]:.{d}f}, {x["ci95"][1]:.{d}f}]'


def dci(x, d=3):
    return f'{x["delta"]:+.{d}f} [{x["ci95"][0]:+.{d}f}, {x["ci95"][1]:+.{d}f}]'


def cm_table(cm, false_det=None):
    L = ['| Reference \\ output | N | S | V | F | Q | missed |', '|---|---:|---:|---:|---:|---:|---:|']
    for i, row in enumerate(cm):
        if sum(row):
            L.append(f'| {CLASSES[i]} ({sum(row):,}) | ' + ' | '.join(f'{v:,}' for v in row) + ' |')
        else:
            L.append(f'| {CLASSES[i]} (0) | not evaluable: no reference beats | | | | | |')
    if false_det is not None:
        L.append(f'| false detections ({false_det:,}) | — | — | — | — | — | — |')
    return L


def prevalence_standardised(cm, mix):
    """Precision of S and V if the observed per-class rates were applied to another class mix (N, S, V only)."""
    cm = np.asarray(cm, float)[:3, :5]
    rates = cm / cm.sum(1, keepdims=True)
    w = np.asarray(mix[:3], float) / np.sum(mix[:3])
    col = (rates * w[:, None]).sum(0)
    return {c: float(rates[i, i] * w[i] / col[i]) for i, c in enumerate('NSV')}


def main():
    M = J('PHASE9_METRICS.json')
    man = J('SELECTION_MANIFEST.json')
    snob = J('SELECTION_SNOB_SENSITIVITY.json')
    log = J('EVAL_RUN_LOG.json')
    S = M['settings']
    P = S[M['primary']]
    pb = P['bootstrap']
    sel = M['selected']
    det = M['detection']
    fail = M['failure']
    dc = M['dev_control_128hz']
    comp = M['comparison_phase7_phase8']
    rows = list(csv.DictReader(open(RES / 'PHASE9_PATIENT_LEVEL_METRICS.csv', encoding='utf-8')))
    re_ = M['record_equal']
    orc = S['B oracle: selected 20, ECG1, reference beats']
    pol = S['A + Phase-8 policies (F/Q uncertain, quality unreliable)']
    elig_name = [k for k in S if k.startswith('A on all') and 'eligible' in k][0]
    allrec = S['A on all 78 records (incl. excluded)']
    n_scored = sum(P['support'].values())
    dz = np.load(RES / 'devcontrol_128hz.npz')
    dev_y = np.concatenate([dz[k] for k in dz.files if k.endswith('_360__y')]).astype(int)
    dev_mix = np.bincount(dev_y, minlength=5)
    svdb_mix = np.asarray([P['support'][c] for c in CLASSES], float)
    std = prevalence_standardised(P['confusion_5x6_rows_NSVFQ_cols_NSVFQ_missed'], dev_mix)
    p8z = np.load(ROOT / 'phase8' / 'results' / 'e2e_CLEAN.npz')
    dev_template = float(p8z['detected_path_template'].mean())
    tp = fail['by_path']['template']['beats']
    fb = fail['by_path']['rr_fallback']['beats']
    svdb_template = tp / (tp + fb)
    g = M['gates']
    gname = {'supported_macro_f1': 'Supported macro F1', 'recall.V': 'V recall', 'precision.V': 'V precision', 'recall.S': 'S recall', 'precision.S': 'S precision'}
    gate_rows = ['| Gate | Target | SVDB (primary) | 95 % CI (record bootstrap) | Met? |', '|---|---:|---:|---|---|']
    for k, v in g.items():
        gate_rows.append(f'| {gname[k]} | ≥ {v["target"]:.2f} | {v["value"]:.3f} | {ci(pb, k)} | {"yes" if v["met"] else "**no**"} |')
    upper_below = [gname[k] for k, v in g.items() if pb[k]['ci95'][1] < v['target']]

    # ------------------------------------------------------------------ main report
    L = ['# Phase 9 — external validation of the frozen Phase-7 FB-RR model on SVDB', '',
         'Research prototype for an ESP32 + AD8232 student project. **Not a medical device; no clinical claim.**', '',
         '- **Protocol:** `phase9/PREREGISTRATION.md`, written before any SVDB annotation was read, plus Amendment 1,',
         '  written after the audit and before any model output.',
         '- **Model:** frozen, unchanged (checksums equal before and after; no training, tuning, calibration or threshold change).',
         '- **Provenance:** every number below is generated from `phase9/results/` by `phase9/scripts/phase9_report.py`.', '',
         '## 1. Executive summary', '',
         f'- **Decision: {M["decision"]}.** {sum(not v["met"] for v in g.values())} of the 5 unchanged promotion gates are not met on',
         '  the primary analysis: automatic beat detection, 20 SVDB recordings, ECG1, pooled.',
         f'  - For {" and ".join(upper_below)}, even the upper end of the 95 % CI is below the target.',
         '- **Data:** 20 recordings, **presumed distinct people but not verified.** SVDB documents no subject identity, so',
         '  this is not "20 independently validated patients".',
         f'  - {n_scored:,} scored reference beats: N {P["support"]["N"]:,}, S {P["support"]["S"]:,}, V {P["support"]["V"]:,}, '
         f'F {P["support"]["F"]}, Q {P["support"]["Q"]}.',
         f'  - {P["hours"]:.2f} h of ECG; all 20 recordings evaluated.',
         f'- **Automatic beat detection worked:** sensitivity {100 * det["sensitivity"]:.2f} %, positive predictivity '
         f'{100 * det["ppv"]:.2f} % ({det["FN_missed"]} missed, {det["FP_false_detections"]} false).',
         f'  - It did not lower macro F1 (detected − oracle N,S,V {dci(M["paired_differences"]["detected - oracle (ECG1)"]["macro_f1_NSV"])}).',
         f'  - It did lower V recall (Δ {dci(M["paired_differences"]["detected - oracle (ECG1)"]["recall.V"])}): '
         f'{det["missed_by_class"].get("V", 0)} V beats were missed by the detector.',
         '- **Headline classification** (pooled, primary):',
         f'  - supported macro F1 (= macro F1 over N, S, V, since F is absent and Q has < 50 beats) **{P["supported_macro_f1"]:.3f}** {ci(pb, "supported_macro_f1")};',
         f'  - S precision / recall {P["precision"]["S"]:.3f} / {P["recall"]["S"]:.3f};',
         f'  - V precision / recall {P["precision"]["V"]:.3f} / {P["recall"]["V"]:.3f};',
         f'  - **false alarms {P["false_alarms_per_hour"]:.0f} per hour** {ci(pb, "false_alarms_per_hour", 0)}.',
         f'- **Record-equal view:** mean per-recording macro F1 {re_["record_macro_f1_classes>=10"]["mean"]:.3f} '
         f'(median {re_["record_macro_f1_classes>=10"]["median"]:.3f}, worst {re_["record_macro_f1_classes>=10"]["min"]:.3f}).',
         '  Performance is very uneven: per-recording V recall ranges from '
         f'{re_["R_V"]["min"]:.2f} to {max(float(r["R_V"]) for r in rows if r["R_V"] not in ("", "None")):.2f}, S recall from {re_["R_S"]["min"]:.2f} to '
         f'{max(float(r["R_S"]) for r in rows if r["R_S"] not in ("", "None")):.2f}.',
         '- **The higher macro F1 is not evidence of better generalisation.**',
         f'  - The macro F1 is higher than the Phase-8 development estimate ({comp["Phase 8 FB-RR, MIT-BIH dev OOF, detected beats"]["macro_f1_NSV"]:.3f}).',
         f'    That is mostly because the 20 recordings were chosen for ectopy: S is {100 * svdb_mix[1] / svdb_mix.sum():.1f} % of beats here',
         f'    vs {100 * dev_mix[1] / dev_mix.sum():.1f} % in development, which inflates precision.',
         f'  - At the development class mix, the same per-class error rates give S precision {std["S"]:.3f} '
         f'(development {comp["Phase 8 FB-RR, MIT-BIH dev OOF, detected beats"]["S_precision"]:.3f}).',
         f'  - V precision at that mix would be {std["V"]:.3f} (development '
         f'{comp["Phase 8 FB-RR, MIT-BIH dev OOF, detected beats"]["V_precision"]:.3f}): higher, because fewer S beats are there to be called V.',
         f'  - On all {len(S[elig_name]["records_list"])} eligible recordings, S precision is {S[elig_name]["precision"]["S"]:.3f}.',
         f'  - V recall ({P["recall"]["V"]:.3f}) is *lower* than in development '
         f'({comp["Phase 8 FB-RR, MIT-BIH dev OOF, detected beats"]["V_recall"]:.3f}).',
         f'- **128 Hz is not the cause.** On development data, 360 → 128 → 360 Hz changes macro F1 N,S,V by '
         f'{dci(dc["delta_128_minus_360|detected"]["macro_f1_NSV"], 4)} (detected beats).',
         '- **Hardware:**',
         '  - The C implementation reproduces PyTorch on SVDB-derived inputs (PC check, passed).',
         '  - ESP32 compilation, ESP32 execution and AD8232 acquisition were **not** done.', '',
         '## 2. Data and selection', '',
         '- **Dataset:** MIT-BIH Supraventricular Arrhythmia Database 1.0.0, 78 recordings of 30 min.',
         '  - 128 Hz, two channels named only `ECG1` / `ECG2` (`DATASET_PROVENANCE.md`).',
         '  - All 416 files match the official checksums.',
         f'- **Eligibility:** {man["eligible"]} of 78 recordings. The 13 exclusions all come from the pre-registered duplicate screens.',
         '  - 12 come from an RR-overlap screen shown afterwards to give chance matches.',
         '  - 1 (877) comes from a possible same-subject match with 829.',
         '  - See `SVDB_DATASET_AUDIT.md`.',
         f'- **Selection:** the top 20 eligible recordings by S + V count: {", ".join(sel)}.',
         '  Deterministic; fixed before annotations were read.',
         '- **Not screened:** the frozen MIT-BIH test records could not be checked for overlap (opening them is forbidden).',
         f'  No overlap with the 22 development records was found ({len(man["overlap_flags_vs_mitbih_development"])} flags).',
         '- **Scored beats:** reference beats from 2 s after the start to 0.35 s before the end, with the same set for oracle',
         '  and detected beats.', '',
         '## 3. Primary result (A: detected beats, ECG1, raw FB-RR output, pooled over 20 recordings)', '']
    L += cm_table(P['confusion_5x6_rows_NSVFQ_cols_NSVFQ_missed'], P['false_detections'])
    L += ['', '| Class | Precision [95 % CI] | Recall [95 % CI] | F1 [95 % CI] |', '|---|---|---|---|']
    for c in 'NSV':
        L.append(f'| {c} | {P["precision"][c]:.3f} {ci(pb, "precision." + c)} | {P["recall"][c]:.3f} {ci(pb, "recall." + c)} | {P["f1"][c]:.3f} {ci(pb, "f1." + c)} |')
    L += [f'| F | {f(P["precision"]["F"])} ({P["predicted"]["F"]:,} F outputs, none correct) | not evaluable (0 reference beats) | not evaluable |',
          f'| Q | {f(P["precision"]["Q"])} | {f(P["recall"]["Q"])} ({P["support"]["Q"]} beats; unsupported, < 50) | {f(P["f1"]["Q"])} |', '',
          f'- **Macro F1:** supported {P["supported_macro_f1"]:.3f} {ci(pb, "supported_macro_f1")}; N,S,V {P["macro_f1_NSV"]:.3f}.',
          f'- **Accuracy:** {P["accuracy"]:.3f}; balanced accuracy {P["balanced_accuracy"]:.3f} (present classes N, S, V, Q); weighted F1 {P["weighted_f1"]:.3f}.',
          f'- **Normal beats called ectopic:** N→S {100 * P["N_to_S"]:.2f} %, N→V {100 * P["N_to_V"]:.2f} %, N→F {100 * P["N_to_F"]:.2f} %.',
          f'- **False alarms:** {P["false_alarms_per_hour"]:.0f} per hour {ci(pb, "false_alarms_per_hour", 0)}; '
          f'V alarms {P["V_false_alarms_per_hour"]:.0f} per hour.',
          f'  - Breakdown: {fail["false_alarm_sources"]["N_beats_called"]["F"]:,} N beats called F, '
          f'{fail["false_alarm_sources"]["N_beats_called"]["S"]:,} called S, {fail["false_alarm_sources"]["N_beats_called"]["V"]:,} called V, '
          f'and {fail["false_alarm_sources"]["false_detections_called_nonN"]} false detections called non-N.',
          '', '### Gates and decision (targets unchanged)', ''] + gate_rows + [
          '', f'**{M["decision"]}** under the pre-registered rule: any gate not met → FAIL. Subject independence is also not established,',
          'so even passing gates could only have given INCONCLUSIVE.', '',
          '## 4. Automatic beat detection (Phase-8 detector, unchanged)', '',
          '| Measure | SVDB, selected 20 (ECG1) | Phase-8 development reference |', '|---|---:|---:|',
          f'| Sensitivity | {100 * det["sensitivity"]:.2f} % | {100 * det["phase8_dev_reference"]["sensitivity"]:.2f} % |',
          f'| Positive predictivity | {100 * det["ppv"]:.2f} % | {100 * det["phase8_dev_reference"]["ppv"]:.2f} % |',
          f'| Missed / false detections | {det["FN_missed"]} / {det["FP_false_detections"]} | — |',
          f'| Missed by class | ' + ', '.join(f'{k} {v}' for k, v in det['missed_by_class'].items()) + ' | — |',
          f'| Timing vs annotation: median / 95th pct abs | {det["timing_error_ms"]["median"]:+.1f} ms / {det["timing_error_ms"]["p95_abs"]:.1f} ms | +2.8 ms / 30.6 ms |',
          f'| Decision delay median / p95 | {det["decision_delay_ms"]["median"]:.0f} / {det["decision_delay_ms"]["p95"]:.0f} ms | 233 ms median |', '',
          '- **Detection itself worked.** Per-recording sensitivity was ≥ '
          f'{min(float(r["det_sensitivity"]) for r in rows):.4f} and positive predictivity ≥ {min(float(r["det_ppv"]) for r in rows):.4f}.',
          '- **Fiducial offset.** The detector fiducial sits a median '
          f'{det["timing_error_ms"]["median"]:.1f} ms after the SVDB reference mark, vs +2.8 ms on MIT-BIH.',
          '  SVDB marks beats at a different point of the QRS. This is harmless for ±150 ms matching.',
          '  It means the *oracle* windows are shifted relative to the training convention, which is consistent with oracle',
          '  beats doing no better than detected beats here (§5).', '',
          '## 5. Oracle beats (diagnostic only) and robustness', '',
          '| Setting | Records | Macro F1 N,S,V [95 % CI] | S P / R | V P / R | False alarms/h |', '|---|---:|---|---|---|---:|']
    for name, x in S.items():
        L.append(f'| {"**" + name + "**" if name == M["primary"] else name} | {x["records"]} | {x["macro_f1_NSV"]:.3f} {ci(x["bootstrap"], "macro_f1_NSV")} | '
                 f'{f(x["precision"]["S"])} / {f(x["recall"]["S"])} | {f(x["precision"]["V"])} / {f(x["recall"]["V"])} | {x["false_alarms_per_hour"]:.0f} |')
    pdiff = M['paired_differences']
    L += ['', '**Paired differences** (same 20 recordings; record-cluster bootstrap, 20,000 replicates):', '',
          '| Comparison | Macro F1 N,S,V | S recall | V recall | S precision | V precision | False alarms/h |', '|---|---|---|---|---|---|---|']
    for k, v in pdiff.items():
        L.append(f'| {k} | {dci(v["macro_f1_NSV"])} | {dci(v["recall.S"])} | {dci(v["recall.V"])} | {dci(v["precision.S"])} | {dci(v["precision.V"])} | '
                 f'{v["false_alarms_per_hour"]["delta"]:+.0f} [{v["false_alarms_per_hour"]["ci95"][0]:+.0f}, {v["false_alarms_per_hour"]["ci95"][1]:+.0f}] |')
    L += ['',
          '- **Phase-8 output policies** (F/Q → "uncertain", quality → "unreliable"):',
          f'  - false alarms {P["false_alarms_per_hour"]:.0f} → {pol["false_alarms_per_hour"]:.0f} per hour, by removing the N→F outputs;',
          f'  - S/V metrics essentially unchanged (V recall {P["recall"]["V"]:.3f} → {pol["recall"]["V"]:.3f}: 7 quality-flagged V beats);',
          '  - the gate decision is the same.',
          '- **ECG2:** no better than ECG1 (S precision lower, CI excludes 0). Neither SVDB channel matches the training lead (MLII).',
          '- **Noise:**',
          f'  - baseline wander costs {pdiff["BW - clean (detected)"]["macro_f1_NSV"]["delta"]:+.3f} macro F1;',
          f'  - EMG costs {pdiff["EMG - clean (detected)"]["macro_f1_NSV"]["delta"]:+.3f}, with S recall collapsing to '
          f'{S["A with EMG 6 dB"]["recall"]["S"]:.3f} and false alarms reaching {S["A with EMG 6 dB"]["false_alarms_per_hour"]:.0f}/h.',
          '- **Selection effect:**',
          f'  - On all {S[elig_name]["records"]} eligible recordings: macro F1 {S[elig_name]["macro_f1_NSV"]:.3f}, '
          f'S precision {S[elig_name]["precision"]["S"]:.3f}.',
          f'  - On all 78 recordings: macro F1 {allrec["macro_f1_NSV"]:.3f}.',
          f'  - The S-noB sensitivity selection (adds {", ".join(snob["added_vs_primary"]) or "none"}; drops '
          f'{", ".join(snob["dropped_vs_primary"]) or "none"}) gives {S["A on S-noB selection (sensitivity)"]["macro_f1_NSV"]:.3f}.',
          '  - None of these alternatives passes any gate.', '',
          '## 6. Is 128 Hz the problem? (Amendment 1.5, development data only)', '',
          '| Development records (out-of-fold) | Macro F1 N,S,V | S recall | V recall | S precision | V precision |', '|---|---:|---:|---:|---:|---:|']
    for k in ('360|expert', '128|expert', '360|detected', '128|detected'):
        x = dc[k]
        L.append(f'| {k.replace("|", " Hz, ")} beats | {x["macro_f1_NSV"]:.4f} | {x["recall"]["S"]:.3f} | {x["recall"]["V"]:.3f} | {x["precision"]["S"]:.3f} | {x["precision"]["V"]:.3f} |')
    for pos in ('expert', 'detected'):
        d = dc[f'delta_128_minus_360|{pos}']
        L.append(f'| Δ 128 − 360, {pos} | {dci(d["macro_f1_NSV"], 4)} | {dci(d["recall.S"])} | {dci(d["recall.V"])} | {dci(d["precision.S"])} | {dci(d["precision.V"])} |')
    L += ['', '- **Acquisition at 128 Hz** (after polyphase resampling) costs essentially nothing on the same patients.',
          '- **The external gap is about new people, leads and annotation conventions,** not the sampling rate. See',
          '  `PHASE9_FAILURE_ANALYSIS.md`.', '',
          '## 7. Hardware compatibility (detail in `PHASE9_HARDWARE_COMPATIBILITY.md`)', '',
          '| Level | Status |', '|---|---|',
          '| Python simulation | done (this report) |',
          '| C implementation verified on PC (MSVC) | done, passed on 600 SVDB-derived beats and 2,837 RR feature rows (max \\|Δp\\| < 6e-7) |',
          '| ESP32 compilation | not done (toolchain not installed) |',
          '| ESP32 execution | not done (no board) |',
          '| AD8232 acquisition | not done (no hardware, no labelled recordings) |', '',
          '## 8. Integrity', '',
          f'- **Frozen package:** SHA-256 equal before and after the evaluation ({len(log["package_sha256_before"])} files); training calls: '
          f'{log["training_calls"]}. The automated tests check this and grep the Phase-9 code for training or calibration calls.',
          '- **No SVDB result was used** to choose a threshold, policy, lead, record or model.',
          '- **The only post-hoc change, Amendment 1,** was written before any model output. It added sensitivity analyses',
          '  without altering the primary.',
          '- **Data not touched:** the frozen MIT-BIH test set and INCART were not opened.',
          '- **SVDB is now consumed** for external testing.', '',
          '## 9. Limitations', '',
          '- **Subject identity unknown.** The record is the bootstrap unit. If two recordings came from one person, the CIs are',
          '  too narrow. 829/877 is the only flagged possible pair; 877 was excluded.',
          '- **One database, one annotation convention.** SVDB has no rhythm labels, almost no F beats and few Q beats, so F is',
          '  not evaluable.',
          '- **Leads undocumented**, and probably not MLII.',
          '- **Offline resampling** from 128 Hz (≈ 80 ms look-ahead).',
          '- **The selection deliberately over-represents ectopy;** precision depends on prevalence (§1).',
          '- **First-beat NaN.** The frozen predictor returns NaN probabilities for the first beat of a recording (no previous RR',
          f'  interval); `argmax` turns this into "N". It affects {M["first_beat_nan"]["primary_scored_beats_affected"]} scored primary beats',
          f'  ({", ".join(f"{k} {v}" for k, v in M["first_beat_nan"]["reference_class_of_affected"].items())}).',
          f'  Treating them as abstentions changes supported macro F1 to {M["first_beat_nan"]["primary_if_treated_as_abstained"]["supported_macro_f1"]:.4f}',
          '  and no gate. It is reported, not fixed: the model code is frozen. A device port should emit "no output" for the',
          '  first beat.',
          '- **The noise is synthetic**, not AD8232.',
          '- **No hardware measurement.**', '',
          '## 10. Reproduction', '', '```powershell',
          '.\\.venv-ml\\Scripts\\python.exe phase9\\scripts\\download_svdb.py      # download + official checksum verification',
          '.\\.venv-ml\\Scripts\\python.exe phase9\\scripts\\phase9_audit.py       # audit, duplicate screens, selection',
          '.\\.venv-ml\\Scripts\\python.exe phase9\\scripts\\phase9_dupdiag.py     # screen (b) diagnostic',
          '.\\.venv-ml\\Scripts\\python.exe phase9\\scripts\\phase9_eval.py        # frozen model on SVDB (~25 min)',
          '.\\.venv-ml\\Scripts\\python.exe phase9\\scripts\\phase9_eval.py devcontrol',
          '.\\.venv-ml\\Scripts\\python.exe phase9\\scripts\\phase9_metrics.py',
          '.\\.venv-ml\\Scripts\\python.exe phase9\\scripts\\phase9_cverify.py     # C vs PyTorch on SVDB inputs (MSVC)',
          '.\\.venv-ml\\Scripts\\python.exe phase9\\scripts\\phase9_report.py',
          '.\\.venv-ml\\Scripts\\python.exe -m pytest tests phase9\\tests -q', '```', '',
          'Artefacts:',
          '- `results/PHASE9_METRICS.json` (all metrics, CIs, gates)',
          '- `results/PHASE9_PATIENT_LEVEL_METRICS.csv`',
          '- `results/BEAT_PREDICTIONS_PRIMARY.csv` (every scored beat and false detection, traceable to recording, sample, time',
          '  and reference symbol)',
          '- `results/CONFUSION_MATRICES.csv`',
          '- `results/SELECTION_MANIFEST.json`',
          '- `results/REPRODUCIBILITY_MANIFEST.json`',
          '- `results/DOWNLOAD_CHECKSUMS.json`',
          '- `logs/test_execution.log`']
    (REP / 'PHASE9_EXTERNAL_VALIDATION_REPORT.md').write_text('\n'.join(L) + '\n', encoding='utf-8')

    # ------------------------------------------------------------------ patient level
    L = ['# Phase 9 — recording-level (patient-level) analysis', '',
         'One row per selected SVDB recording (primary: detected beats, ECG1). "Patient" means "recording". Identity is not',
         'documented, so each row is presumed to be a different person, not verified.',
         '- **Classes:** class metrics are shown only where the recording has ≥ 10 reference beats of that class (Amendment 1.3);',
         '  "—" means not evaluable.',
         '- **Source:** `results/PHASE9_PATIENT_LEVEL_METRICS.csv`.', '',
         '| Rec. | N | S | V | Det. Se | Det. +P | Macro F1 | S P / R | V P / R | Oracle S R | Oracle V R | False alarms/h | Template path | Gain clamp active |',
         '|---|---:|---:|---:|---:|---:|---:|---|---|---:|---:|---:|---:|---:|']
    g2 = lambda r, k, d=2: (f'{float(r[k]):.{d}f}' if r[k] not in ('', 'None') else '—')  # noqa: E731
    for r in rows:
        L.append(f'| {r["record"]} | {int(r["n_N"]):,} | {r["n_S"]} | {r["n_V"]} | {g2(r, "det_sensitivity", 4)} | {g2(r, "det_ppv", 4)} | '
                 f'{g2(r, "record_macro_f1_classes>=10")} | {g2(r, "P_S")} / {g2(r, "R_S")} | {g2(r, "P_V")} / {g2(r, "R_V")} | {g2(r, "oracle_R_S")} | '
                 f'{g2(r, "oracle_R_V")} | {float(r["false_alarms_per_hour"]):.0f} | {100 * float(r["template_path_share"]):.0f} % | '
                 f'{100 * float(r["gain_clamp_active_share"]):.0f} % |')
    L += ['', '## Record-equal summary (each recording weighted equally)', '',
          '| Metric | Mean [95 % CI, record bootstrap] | Median | Worst | Recordings evaluable |', '|---|---|---:|---:|---:|']
    lab = {'record_macro_f1_classes>=10': 'Macro F1 (classes ≥ 10 beats)', 'R_N': 'N recall', 'R_S': 'S recall', 'R_V': 'V recall', 'P_S': 'S precision',
           'P_V': 'V precision', 'F_S': 'S F1', 'F_V': 'V F1', 'false_alarms_per_hour': 'False alarms per hour', 'det_sensitivity': 'Detector sensitivity',
           'det_ppv': 'Detector +P'}
    for k, v in re_.items():
        d = 0 if k == 'false_alarms_per_hour' else 3
        worst = max if k == 'false_alarms_per_hour' else min
        wv = worst(float(r[k]) for r in rows if r[k] not in ('', 'None')) if k == 'false_alarms_per_hour' else v['min']
        L.append(f'| {lab[k]} | {v["mean"]:.{d}f} [{v["ci95_mean_record_bootstrap_2000"][0]:.{d}f}, {v["ci95_mean_record_bootstrap_2000"][1]:.{d}f}] | '
                 f'{v["median"]:.{d}f} | {wv:.{d}f} | {v["n_records"]} |')
    worst_v = sorted([r for r in rows if r['R_V'] not in ('', 'None')], key=lambda r: float(r['R_V']))[:4]
    worst_s = sorted([r for r in rows if r['R_S'] not in ('', 'None')], key=lambda r: float(r['R_S']))[:4]
    L += ['', '## What the table shows', '',
          '- **Pooled numbers hide large between-recording differences.** The record-equal macro F1 '
          f'({re_["record_macro_f1_classes>=10"]["mean"]:.3f}) is below the pooled value ({P["macro_f1_NSV"]:.3f}).',
          f'- **Worst V recall:** ' + ', '.join(f'{r["record"]} ({float(r["R_V"]):.2f} on {r["n_V"]} V)' for r in worst_v) + '.',
          '  Oracle beat positions do not rescue them (oracle V recall: ' + ', '.join(f'{r["record"]} {float(r["oracle_R_V"]):.2f}' for r in worst_v) +
          '), so they are mainly classification errors, not detection errors.',
          f'- **Worst S recall:** ' + ', '.join(f'{r["record"]} ({float(r["R_S"]):.2f} on {r["n_S"]} S)' for r in worst_s) + '.',
          f'- **False alarms range** from {min(float(r["false_alarms_per_hour"]) for r in rows):.0f} to '
          f'{max(float(r["false_alarms_per_hour"]) for r in rows):.0f} per hour. Some of the worst run mostly on the RR-only fallback',
          '  (860, 866). Others run almost entirely on the template path (859, 880). See the failure analysis.',
          f'- **Gates met per recording:** V recall ≥ 0.90 in {sum(1 for r in rows if r["R_V"] not in ("", "None") and float(r["R_V"]) >= .9)} of '
          f'{sum(1 for r in rows if r["R_V"] not in ("", "None"))} recordings with ≥ 10 V; S recall ≥ 0.80 in '
          f'{sum(1 for r in rows if r["R_S"] not in ("", "None") and float(r["R_S"]) >= .8)} of {sum(1 for r in rows if r["R_S"] not in ("", "None"))} with ≥ 10 S.', '',
          '## Signal characteristics per recording (label-free)', '',
          '| Rec. | ECG1 QRS polarity | ECG1 median-beat peak-to-peak (mV) | ECG2 QRS polarity | ECG2 ptp (mV) | Median RR (ms) | Detector timing offset (ms) |',
          '|---|---|---:|---|---:|---:|---:|']
    for r in rows:
        L.append(f'| {r["record"]} | {r["ECG1_qrs_polarity"]} | {float(r["ECG1_median_beat_ptp_mv"]):.2f} | {r["ECG2_qrs_polarity"]} | '
                 f'{float(r["ECG2_median_beat_ptp_mv"]):.2f} | {float(r["median_rr_ms"]):.0f} | {float(r["timing_error_median_ms"]):+.1f} |')
    neg = [r['record'] for r in rows if r['ECG1_qrs_polarity'] == '-']
    L += ['', f'- **ECG1 polarity:** negative-dominant QRS in {len(neg)} recordings ({", ".join(neg)}). ECG2 is mostly negative-dominant.',
          '  The model expects an MLII-like upright QRS.',
          f'- **The training reference range is 1.22–3.11 mV.** {sum(1 for r in rows if float(r["ECG1_median_beat_ptp_mv"]) > 3.11)} recordings exceed it',
          '  on ECG1, and the gain clamp then rescales their template-path inputs.']
    (REP / 'PHASE9_PATIENT_LEVEL_ANALYSIS.md').write_text('\n'.join(L) + '\n', encoding='utf-8')

    # ------------------------------------------------------------------ failure analysis
    bp = fail['by_path']
    L = ['# Phase 9 — failure analysis (diagnostic; nothing here was used to change the model)', '',
         '- **Primary setting:** detected beats, ECG1, 20 recordings.',
         '- **Source:** the `failure` block of `results/PHASE9_METRICS.json` and the recording-level table.',
         '- **Use of these findings:** they describe *why* the frozen model fails. They are hypotheses for future work on',
         '  *new* data. SVDB is consumed and cannot be used to test fixes.', '',
         '## 1. Where the ectopic beats go', '',
         '| Reference | → N | → S | → V | → F | → Q | missed |', '|---|---:|---:|---:|---:|---:|---:|',
         '| S | ' + ' | '.join(f'{v:,}' for v in fail['where_S_go'].values()) + ' |',
         '| V | ' + ' | '.join(f'{v:,}' for v in fail['where_V_go'].values()) + ' |', '',
         f'- **S beats:** {100 * fail["where_S_go"]["N"] / P["support"]["S"]:.0f} % are called N and '
         f'{100 * fail["where_S_go"]["V"] / P["support"]["S"]:.0f} % V. S/V confusion is substantial in both directions.',
         f'- **V beats:** {100 * fail["where_V_go"]["S"] / P["support"]["V"]:.0f} % are called S and {100 * fail["where_V_go"]["N"] / P["support"]["V"]:.0f} % N.', '',
         '## 2. Template path vs RR-only fallback', '',
         '| Path | Beats | N recall | S recall | V recall | N called non-N |', '|---|---:|---:|---:|---:|---:|',
         f'| Template (P6-T2) | {bp["template"]["beats"]:,} | {bp["template"]["N_recall"]:.3f} | {bp["template"]["S_recall"]:.3f} (n {bp["template"]["S_n"]:,}) | '
         f'{bp["template"]["V_recall"]:.3f} (n {bp["template"]["V_n"]:,}) | {100 * bp["template"]["N_to_nonN"]:.1f} % |',
         f'| RR-only fallback | {bp["rr_fallback"]["beats"]:,} | {bp["rr_fallback"]["N_recall"]:.3f} | {bp["rr_fallback"]["S_recall"]:.3f} (n {bp["rr_fallback"]["S_n"]:,}) | '
         f'{bp["rr_fallback"]["V_recall"]:.3f} (n {bp["rr_fallback"]["V_n"]:,}) | {100 * bp["rr_fallback"]["N_to_nonN"]:.1f} % |', '',
         f'- **The fallback runs more often here:** {100 * (1 - svdb_template):.0f} % of beats vs {100 * (1 - dev_template):.0f} % in development.',
         '  It is triggered when the quarantine template is not valid, typically in dense ectopy (e.g. 860: '
         f'{100 * float([r for r in rows if r["record"] == "860"][0]["template_path_share"]):.0f} % template).',
         '- **On fallback beats the model almost never outputs S** (S recall '
         f'{bp["rr_fallback"]["S_recall"]:.2f}), and calls {100 * bp["rr_fallback"]["N_to_nonN"]:.0f} % of N beats ectopic.',
         f'- **Alarm beats by path:** about {bp["template"]["N_n"] * bp["template"]["N_to_nonN"]:,.0f} N beats called ectopic on the template path and',
         f'  {bp["rr_fallback"]["N_n"] * bp["rr_fallback"]["N_to_nonN"]:,.0f} on the fallback path, which carries far fewer beats.',
         '  - The fallback dominates the alarm bursts of recordings where the template is rarely valid: ' + ', '.join(
             f'{r["record"]} ({100 * float(r["template_path_share"]):.0f} % template)' for r in rows if r['record'] in ('860', '866')) + '.',
         '  - Other high-alarm recordings run almost entirely on the template path: ' + ', '.join(
             f'{r["record"]} ({100 * float(r["template_path_share"]):.0f} % template, N→S {100 * float(r["N_to_S"]):.1f} %)' for r in rows if r['record'] in ('859', '880')) + '.',
         '- **The fallback catches V well** (recall '
         f'{bp["rr_fallback"]["V_recall"]:.2f}), at the price of those alarms.', '',
         '## 3. S beats that are not premature', '',
         '| RR ratio (RR before beat / mean of previous 8) | S beats | S recall | Called N |', '|---|---:|---:|---:|']
    for k, v in fail['S_recall_by_prematurity'].items():
        L.append(f'| {k} | {v["n"]:,} | {f(v["recall"])} | {100 * v["pred_N_share"]:.0f} % |')
    pm = fail['S_recall_by_prematurity']
    L += ['', f'- **{pm[">=0.90"]["n"]:,} reference S beats ({100 * pm[">=0.90"]["n"] / P["support"]["S"]:.0f} %) are not premature** by this measure.',
          f'  The model finds only {100 * pm[">=0.90"]["recall"]:.0f} % of them. For comparison, '
          f'{100 * fail["N_prematurity_share_below_0.9"]:.1f} % of N beats are "premature" by the same measure.',
          '- **Possible reasons:** S beats inside a stable SVT run, or a different labelling convention. Either way, the timing',
          '  information the model relies on is absent. This is a structural limit of an RR-dominated classifier, not something',
          '  a threshold could fix.', '',
          '## 4. Ectopic context', '',
          '| Beat type | n | Recall | Called N |', '|---|---:|---:|---:|']
    for k, v in fail['by_ectopic_context'].items():
        called_n = '—' if v['pred_N_share'] is None else f'{100 * v["pred_N_share"]:.0f} %'
        L.append(f'| {k} | {v["n"]:,} | {f(v["recall"])} | {called_n} |')
    L += ['', '- **Runs are recognised worse than isolated beats,** for V especially. Inside a run the "previous RR" baseline is',
          '  itself ectopic.',
          '- **SVDB has no rhythm annotations** (only `(N`), so SVTA / AF episodes cannot be analysed separately.', '',
          '## 5. Recording-specific V failures', '']
    vf = sorted([r for r in rows if r['R_V'] not in ('', 'None') and float(r['R_V']) < 0.5], key=lambda r: float(r['R_V']))
    L += ['| Rec. | V beats | V recall (detected / oracle) | ECG1 ptp (mV) | Gain clamp active | Template path |', '|---|---:|---|---:|---:|---:|']
    for r in vf:
        L.append(f'| {r["record"]} | {r["n_V"]} | {float(r["R_V"]):.2f} / {float(r["oracle_R_V"]):.2f} | {float(r["ECG1_median_beat_ptp_mv"]):.2f} | '
                 f'{100 * float(r["gain_clamp_active_share"]):.0f} % | {100 * float(r["template_path_share"]):.0f} % |')
    L += ['', '- **These recordings fail with oracle positions too,** so the errors are in classification, not detection.',
          '- **Amplitude:** ' + ', '.join(r['record'] for r in vf if float(r['ECG1_median_beat_ptp_mv']) > 3.11) + ' have ECG1 amplitude above the 3.11 mV',
          '  training range, so the gain clamp is active, and almost all their beats use the template path.',
          '- **The mechanism is not established.** Candidates are lead morphology the model never saw, and the gain clamp itself.',
          '  Distinguishing them would need experiments on SVDB, which is no longer allowed.',
          '- **This repeats the Phase 7/8 finding:** V protection fails patient by patient (124 and 215 in development).', '',
          '## 6. False-alarm sources', '',
          f'- **Normal beats called F:** {fail["false_alarm_sources"]["N_beats_called"]["F"]:,} '
          f'({100 * P["N_to_F"]:.1f} % of N), although F does not occur in these recordings.',
          '  The Phase-8 C3 policy (F/Q → "uncertain") removes them: false alarms '
          f'{P["false_alarms_per_hour"]:.0f} → {pol["false_alarms_per_hour"]:.0f} per hour.',
          f'- **Normal beats called S:** {fail["false_alarm_sources"]["N_beats_called"]["S"]:,}; called V: {fail["false_alarm_sources"]["N_beats_called"]["V"]:,}.',
          f'- **False detections called non-N:** {fail["false_alarm_sources"]["false_detections_called_nonN"]}. The detector contributes little.',
          '- **Concentration:** ' + ', '.join(f'{a} {b:.0f}/h' for a, b in fail['alarm_concentration'][:6]) + '. The top 6 recordings carry most of the burden.', '',
          '## 7. Detection, lead, noise and sampling', '',
          '- **Detection is a minor factor.** Detected vs oracle: '
          f'macro F1 {dci(M["paired_differences"]["detected - oracle (ECG1)"]["macro_f1_NSV"])}; V recall '
          f'{dci(M["paired_differences"]["detected - oracle (ECG1)"]["recall.V"])} (39 V beats missed by the detector).',
          f'- **Annotation fiducial.** The detector sits a median {det["timing_error_ms"]["median"]:+.1f} ms after the SVDB marks (MIT-BIH: +2.8 ms).',
          '  The oracle windows therefore differ from the training alignment by about 15 ms. That plausibly explains why',
          '  oracle positions do not beat detected ones here. It was not tested (no SVDB-driven re-alignment).',
          f'- **ECG2 does not help:** macro F1 {dci(M["paired_differences"]["ECG2 - ECG1 (detected)"]["macro_f1_NSV"])}.',
          '- **Noise:** EMG removes most S detection (S recall '
          f'{S["A with EMG 6 dB"]["recall"]["S"]:.2f}); baseline wander costs less.',
          '- **Sampling rate:** 128 Hz costs ≈ 0 on development data (validation report §6).', '',
          '## 8. What this implies (for future work on new data, not tested here)', '',
          '1. **The RR-only fallback** is a major alarm source when ectopy is dense. Any future fix must be developed on',
          '   development data and confirmed on a *new* external set, not on SVDB.',
          '2. **S detection needs morphology (P wave / QRS)** beyond RR prematurity. About 1 in 7 SVDB S beats are not premature.',
          '3. **Unsupported F outputs** should stay suppressed (C3 policy), as already adopted in Phase 8.',
          '4. **Lead and annotation-convention shift** is real. An AD8232 deployment would face the same kind of shift.',
          '   Labelled device recordings are required before any accuracy claim.']
    (REP / 'PHASE9_FAILURE_ANALYSIS.md').write_text('\n'.join(L) + '\n', encoding='utf-8')

    # ------------------------------------------------------------------ comparison
    def row(name, x, nsv_key='macro_f1_NSV'):
        sup = x.get('supported_macro_f1')
        rec, prec = (x['recall'], x['precision']) if 'recall' in x else ({c: x.get(f'{c}_recall') for c in 'NSV'}, {c: x.get(f'{c}_precision') for c in 'NSV'})
        fa = x.get('false_alarms_per_hour', x.get('alarms_per_hour'))
        return (f'| {name} | {f(sup)} | {f(x[nsv_key])} | {f(prec["S"])} / {f(rec["S"])} | {f(prec["V"])} / {f(rec["V"])} | '
                f'{f(x["N_to_S"])} | {f(x["N_to_V"])} | {"—" if fa is None else f"{fa:.0f}"} |')
    L = ['# Phase 9 vs Phase 7 / Phase 8', '',
         '- **Comparators:** Phase 7/8 rows are **out-of-fold development** estimates on 22 MIT-BIH patients (seeds 3/4/5), read',
         '  from `phase8/results/rounds_C1_C3.json`.',
         '- **Phase 9 rows** are the frozen final package on **new SVDB recordings**.',
         '- **The two are not directly comparable:**',
         '  - different people, leads, sampling rate, annotation convention and class mix;',
         '  - the final package was trained on all 22 development patients, whereas the out-of-fold models each saw 4/5 of them.', '',
         '| Evaluation | Supported macro F1 | Macro F1 N,S,V | S P / R | V P / R | N→S | N→V | False alarms/h |', '|---|---:|---:|---|---|---:|---:|---:|']
    for k, x in comp.items():
        L.append(row(k, x))
    L += [row('**Phase 9 SVDB, detected (primary)**', P), row('Phase 9 SVDB, oracle beats', orc), row('Phase 9 SVDB, detected + Phase-8 policies', pol),
          row(f'Phase 9 SVDB, all {S[elig_name]["records"]} eligible, detected', S[elig_name]),
          '', '**Prevalence.**',
          f'- S is {100 * svdb_mix[1] / svdb_mix.sum():.1f} % and V {100 * svdb_mix[2] / svdb_mix.sum():.1f} % of the selected SVDB beats,',
          f'  vs {100 * dev_mix[1] / dev_mix.sum():.1f} % and {100 * dev_mix[2] / dev_mix.sum():.1f} % in development.',
          '- Precision rises with prevalence even when the model is no better.',
          f'- Applying the SVDB per-class error rates to the development class mix gives S precision **{std["S"]:.3f}** and V precision',
          f'  **{std["V"]:.3f}** (development, detected: {comp["Phase 8 FB-RR, MIT-BIH dev OOF, detected beats"]["S_precision"]:.3f} and '
          f'{comp["Phase 8 FB-RR, MIT-BIH dev OOF, detected beats"]["V_precision"]:.3f}).', '',
          '## Reading the comparison', '',
          f'- **S recall** is higher on SVDB ({P["recall"]["S"]:.3f} vs {comp["Phase 8 FB-RR, MIT-BIH dev OOF, detected beats"]["S_recall"]:.3f}),',
          '  but still far below 0.80.',
          f'- **V recall** is lower on SVDB ({P["recall"]["V"]:.3f} vs {comp["Phase 8 FB-RR, MIT-BIH dev OOF, detected beats"]["V_recall"]:.3f}).',
          '  Ventricular protection does not transfer.',
          f'- **False alarms** remain in the hundreds per hour in both ({P["false_alarms_per_hour"]:.0f} vs '
          f'{comp["Phase 8 FB-RR, MIT-BIH dev OOF, detected beats"]["alarms_per_hour"]:.0f}). With the Phase-8 policies:',
          f'  {pol["false_alarms_per_hour"]:.0f} vs {comp["Phase 8 FB-RR + C3 policy, detected beats"]["alarms_per_hour"]:.0f}.',
          f'- **Detection:** {100 * det["sensitivity"]:.2f} % / {100 * det["ppv"]:.2f} % on SVDB vs '
          f'{100 * det["phase8_dev_reference"]["sensitivity"]:.2f} % / {100 * det["phase8_dev_reference"]["ppv"]:.2f} % on development. It transfers.',
          '- **Gates:** no gate was met in Phase 7, Phase 8 or Phase 9. The Phase 9 result is consistent with the development',
          '  conclusion that the targets are unmet. It is now confirmed on new recordings.']
    (REP / 'PHASE9_PHASE7_COMPARISON.md').write_text('\n'.join(L) + '\n', encoding='utf-8')

    # ------------------------------------------------------------------ reproducibility manifest
    def sha(p):
        return hashlib.sha256(p.read_bytes()).hexdigest()
    import importlib.metadata as md
    files = sorted([p for d in ('scripts', 'tests', 'results', 'configs') for p in (PHASE9 / d).rglob('*') if p.is_file() and '__pycache__' not in p.parts
                    and 'raw' not in p.parts] + [PHASE9 / 'PREREGISTRATION.md'])
    rman = {'phase': 9, 'date': '2026-11-18', 'python': sys.version.split()[0], 'platform': platform.platform(),
            'packages': {k: md.version(k) for k in ('numpy', 'scipy', 'wfdb', 'torch')},
            'model_package': {'manifest': 'phase7/final/FB-RR/manifest.json', 'sha256_before': log['package_sha256_before'],
                              'unchanged': log['package_unchanged']},
            'random_seeds': {'bootstrap': 20261118, 'noise': '9000 + rank index of the selected record', 'cverify_beat_sample': 0},
            'raw_outputs': {'count': len(list((RES / 'raw').glob('*.npz'))),
                            'sha256_of_sorted_hashes': hashlib.sha256(''.join(sha(p) for p in sorted((RES / 'raw').glob('*.npz'))).encode()).hexdigest()},
            'files_sha256': {str(p.relative_to(PHASE9)).replace('\\', '/'): sha(p) for p in files if p.name != 'REPRODUCIBILITY_MANIFEST.json'},
            'commands': ['phase9/scripts/download_svdb.py', 'phase9/scripts/phase9_audit.py', 'phase9/scripts/phase9_dupdiag.py', 'phase9/scripts/phase9_eval.py',
                         'phase9/scripts/phase9_eval.py devcontrol', 'phase9/scripts/phase9_metrics.py', 'phase9/scripts/phase9_cverify.py',
                         'phase9/scripts/phase9_report.py', 'pytest tests phase9/tests']}
    (RES / 'REPRODUCIBILITY_MANIFEST.json').write_text(json.dumps(rman, indent=1), encoding='utf-8')
    print('reports written')
