"""Phase 5: post-hoc analysis of the ONE-TIME INCART evaluation (measurement only; nothing is trained or changed).

The frozen evaluation (`scripts/phase4_external_eval.py --execute`) wrote `phase4/external/incart_results.json` but no
per-beat predictions. This script rebuilds the per-beat predictions with the frozen script's OWN functions and frozen
members, and asserts that they reproduce the official pooled and per-patient confusion matrices exactly before any
further analysis. It then writes the Phase-5 tables. It never modifies the model, preprocessing, mapping or decision rule.
"""
import csv
import json
import sys
from collections import Counter

import _bootstrap  # noqa: F401
import numpy as np

from ecgml.common import CONFIGS, REPORTS, ROOT, load_json, save_json, sha256
from ecgml.features import zscore
from ecgml.metrics import evaluate

sys.path.insert(0, str(ROOT / 'scripts'))
import phase4_external_eval as ext  # noqa: E402

OUT = ROOT / 'phase5'
CLASSES = ['N', 'S', 'V', 'F', 'Q']


def rebuild():
    frozen = ext.check_frozen()  # re-verifies every checksum
    from ecgml.p4engine import preprocess_for
    from ecgml.p4features import template_v2
    cfg_inc = json.loads((CONFIGS / 'external' / 'incart.json').read_text(encoding='utf-8'))
    cand = frozen['candidate_config']
    pre = preprocess_for(cand['data'])
    classes, mapping = ext.incart_label_map()
    raw_dir = ROOT / cfg_inc['raw_dir']
    rows, excluded, audit = [], Counter(), {}
    for record in (raw_dir / 'RECORDS').read_text().split():
        header = (raw_dir / f'{record}.hea').read_text()
        patient = header.split('# patient')[1].split()[0]
        x, s, sym, n_out = ext.load_incart_record(raw_dir / record, cfg_inc['lead'], pre['fs'])
        excluded['annotation_outside_record'] += n_out
        d = ext.process_record(x, s, sym, record, patient, pre, cand, classes, mapping, excluded)
        rows.append(d)
        # template admission audit (labels used only after the fact): which beats entered the patient's template
        _, _, _, accepted, _ = template_v2(d['windows_mv'], d['rr2'], d['timing'][:, 0].astype(np.float64), cand['template_v2'])
        audit[record] = {'admitted': int(accepted.sum()),
                         'admitted_by_class': {c: int((accepted & (d['y'] == i)).sum()) for i, c in enumerate(classes)}}
    data = {k: np.concatenate([r[k] for r in rows]) for k in rows[0]}
    probs = ext.predict_members(data, frozen['members'], pre, cand)
    return frozen, cand, pre, data, probs, dict(excluded), audit


def check_against_official(data, pred):
    official = load_json(ROOT / 'phase4' / 'external' / 'incart_results.json')
    pooled = evaluate(data['y'], pred, CLASSES)
    assert pooled['confusion_matrix'] == official['pooled']['confusion_matrix'], 'pooled confusion differs from official'
    for p, e in official['per_patient'].items():
        m = data['patient'] == p
        assert evaluate(data['y'][m], pred[m], CLASSES)['confusion_matrix'] == e['confusion_matrix'], p
    return official


def fpr(y, pred, c):
    neg = y != c
    return float((pred[neg] == c).mean())


def write_csv(path, header, rows):
    with open(path, 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def fmt(v):
    return '' if v is None else round(float(v), 4)


def main():
    OUT.mkdir(exist_ok=True)
    frozen, cand, pre, data, probs, excluded, audit = rebuild()
    mean_p = np.mean(probs, axis=0)
    pred = mean_p.argmax(1)
    official = check_against_official(data, pred)
    y, pat, rec = data['y'], data['patient'], data['record']
    np.savez_compressed(OUT / 'per_beat_predictions.npz', record=rec, patient=pat, sample=data['sample'], symbol=data['symbol'],
                        y=y, pred=pred, mean_softmax=mean_p.astype(np.float32),
                        member_pred=np.stack([p.argmax(1) for p in probs]).astype(np.int8))
    pooled = evaluate(y, pred, CLASSES)
    patients = sorted(set(pat), key=int)

    # ---- confusion matrix CSV (raw + row-normalised)
    cm = np.array(pooled['confusion_matrix'])
    write_csv(OUT / 'PHASE5_CONFUSION_MATRIX.csv', ['reference\\predicted'] + CLASSES + ['row_total'] +
              [f'row_normalised_{c}' for c in CLASSES],
              [[c] + cm[i].tolist() + [int(cm[i].sum())] + [round(v / max(cm[i].sum(), 1), 4) for v in cm[i]]
               for i, c in enumerate(CLASSES)])

    # ---- per-class CSV with patient coverage and patient-bootstrap intervals (1000 resamples, seed 0)
    rng = np.random.default_rng(0)
    idx_by_p = {p: np.flatnonzero(pat == p) for p in patients}
    boots = {c: {'precision': [], 'recall': [], 'f1': []} for c in CLASSES}
    for _ in range(1000):
        sel = np.concatenate([idx_by_p[p] for p in rng.choice(patients, size=len(patients), replace=True)])
        e = evaluate(y[sel], pred[sel], CLASSES)
        for c in CLASSES:
            for k in ('precision', 'recall', 'f1'):
                boots[c][k].append(np.nan if e['per_class'][c][k] is None else e['per_class'][c][k])
    ci = {c: {k: [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))] for k, v in boots[c].items()} for c in CLASSES}
    pc_rows = []
    for i, c in enumerate(CLASSES):
        pcl = pooled['per_class'][c]
        n_by_p = {p: int((y[pat == p] == i).sum()) for p in patients}
        pc_rows.append([c, pcl['support'], sum(v > 0 for v in n_by_p.values()), sum(v >= 10 for v in n_by_p.values()),
                        sum(v >= 50 for v in n_by_p.values()), round(max(n_by_p.values()) / max(pcl['support'], 1), 4),
                        pcl['predicted'], fmt(pcl['precision']), fmt(pcl['recall']), fmt(pcl['f1']), round(fpr(y, pred, i), 5),
                        *[round(x, 4) for x in ci[c]['precision']], *[round(x, 4) for x in ci[c]['recall']],
                        '; '.join(pcl['notes'])])
    write_csv(OUT / 'PHASE5_PER_CLASS_RESULTS.csv',
              ['class', 'support', 'patients_with_1plus', 'patients_with_10plus', 'patients_with_50plus', 'largest_patient_share',
               'predicted', 'precision', 'recall', 'f1', 'false_positive_rate_one_vs_rest', 'precision_ci_low', 'precision_ci_high',
               'recall_ci_low', 'recall_ci_high', 'notes'], pc_rows)

    # ---- per-patient CSV
    pp_rows, pp = [], {}
    for p in patients:
        m = pat == p
        e = evaluate(y[m], pred[m], CLASSES)
        recs = sorted(set(rec[m]))
        row = {'patient': p, 'records': ' '.join(recs), 'beats': int(m.sum()),
               **{f'n_{c}': e['per_class'][c]['support'] for c in CLASSES},
               **{f'recall_{c}': e['per_class'][c]['recall'] for c in CLASSES},
               **{f'precision_{c}': e['per_class'][c]['precision'] for c in CLASSES},
               'macro_f1_present': e['macro_f1'], 'N_to_S_rate': fpr_n(y[m], pred[m], 1), 'N_to_V_rate': fpr_n(y[m], pred[m], 2),
               'N_to_F_rate': fpr_n(y[m], pred[m], 3), 'S_to_N': int(((pred[m] == 0) & (y[m] == 1)).sum()),
               'V_to_N': int(((pred[m] == 0) & (y[m] == 2)).sum()), 'V_to_S': int(((pred[m] == 1) & (y[m] == 2)).sum()),
               'V_to_F': int(((pred[m] == 3) & (y[m] == 2)).sum())}
        pp[p] = row
        pp_rows.append([fmt(v) if isinstance(v, float) else ('' if v is None else v) for v in row.values()])
    write_csv(OUT / 'PHASE5_PER_PATIENT_RESULTS.csv', list(next(iter(pp.values())).keys()), pp_rows)

    # ---- per-record CSV
    rr_rows = []
    for r in sorted(set(rec)):
        m = rec == r
        e = evaluate(y[m], pred[m], CLASSES)
        rr_rows.append([r, pat[m][0], int(m.sum())] + [e['per_class'][c]['support'] for c in CLASSES] +
                       [fmt(e['per_class'][c]['recall']) for c in CLASSES] + [round(e['macro_f1'], 4), fmt(fpr_n(y[m], pred[m], 1))])
    write_csv(OUT / 'PHASE5_PER_RECORD_RESULTS.csv', ['record', 'patient', 'beats'] + [f'n_{c}' for c in CLASSES] +
              [f'recall_{c}' for c in CLASSES] + ['macro_f1_present', 'N_to_S_rate'], rr_rows)

    # ---- V failure investigation (measurement only)
    from ecgml.patient_relative import pr_features
    feats = pr_features(data['windows_mv'], data['t2_z'], data['t2_ptp'], data['t2_valid'], pre['fs'], pre['window']['pre_samples'])
    z = zscore(data['windows_mv'])
    p0 = pre['window']['pre_samples']
    qrs = np.abs(z[:, p0 - 22:p0 + 36])
    abs_width_ms = (qrs > 0.5 * qrs.max(1, keepdims=True)).sum(1) * 1000 / pre['fs']
    tq = np.abs(data['t2_z'][:, p0 - 22:p0 + 36])
    tpl_width_ms = (tq > 0.5 * tq.max(1, keepdims=True)).sum(1) * 1000 / pre['fs']
    vmask = y == 2
    hit, miss = vmask & (pred == 2), vmask & (pred != 2)
    group = lambda m: {'beats': int(m.sum()),  # noqa: E731
                       'median_corr_with_template': float(np.median(feats[m, 0])),
                       'median_rms_diff_from_template': float(np.median(feats[m, 1])),
                       'share_template_valid': float(data['t2_valid'][m].mean()),
                       'median_qrs_width_ms': float(np.median(abs_width_ms[m])),
                       'median_template_qrs_width_ms': float(np.median(tpl_width_ms[m])),
                       'median_pre_rr_over_base': float(np.median(data['rr2'][m, 0]))}
    vpat = [p for p in patients if pp[p]['n_V'] >= 10]
    v_miss_by_p = Counter(pat[miss])
    v_analysis = {
        'v_beats': int(vmask.sum()), 'v_detected': int(hit.sum()), 'v_missed': int(miss.sum()),
        'missed_predicted_as': {CLASSES[k]: int(((pred == k) & miss).sum()) for k in range(5)},
        'patients_with_10plus_V': len(vpat),
        'per_patient_V_recall': {p: pp[p]['recall_V'] for p in vpat},
        'patients_V_recall_below_0.5': sorted([p for p in vpat if pp[p]['recall_V'] < 0.5], key=int),
        'share_of_missed_V_in_top3_patients': sum(n for _, n in v_miss_by_p.most_common(3)) / max(miss.sum(), 1),
        'top_missed_patients': v_miss_by_p.most_common(6),
        'detected_vs_missed_morphology': {'detected': group(hit), 'missed': group(miss)},
        # When the template is not valid, the template channel equals the beat itself (correlation 1 by construction),
        # so template-similarity statistics are reported for valid-template beats separately.
        'detected_vs_missed_morphology_valid_template_only': {'detected': group(hit & data['t2_valid']),
                                                              'missed': group(miss & data['t2_valid'])},
        'missed_V_template_invalid': {'beats': int((miss & ~data['t2_valid']).sum()),
                                      'predicted_as': {CLASSES[k]: int(((pred == k) & miss & ~data['t2_valid']).sum()) for k in range(5)}},
        'missed_V_valid_template_corr_ge_0.9_share': float((feats[miss & data['t2_valid'], 0] >= 0.9).mean()),
        'detected_V_valid_template_corr_ge_0.9_share': float((feats[hit & data['t2_valid'], 0] >= 0.9).mean()),
        'V_recall_by_template_state': {'valid': float((pred[vmask & data['t2_valid']] == 2).mean()),
                                       'invalid': float((pred[vmask & ~data['t2_valid']] == 2).mean()),
                                       'share_of_V_with_valid_template': float(data['t2_valid'][vmask].mean())},
    }
    adm = {r: a for r, a in audit.items()}
    v_analysis['template_admitted_V_share_by_patient'] = {}
    for p in vpat:
        recs = sorted(set(rec[pat == p]))
        tot = sum(adm[r]['admitted'] for r in recs)
        v_analysis['template_admitted_V_share_by_patient'][p] = sum(adm[r]['admitted_by_class']['V'] for r in recs) / max(tot, 1)
    tot_adm = sum(a['admitted'] for a in adm.values())
    contamination = {c: sum(a['admitted_by_class'][c] for a in adm.values()) / max(tot_adm, 1) for c in CLASSES}

    # ---- S / F / Q summaries
    spat = [p for p in patients if pp[p]['n_S'] >= 10]
    fpat = [p for p in patients if pp[p]['n_F'] >= 1]
    sfq = {'S_per_patient_recall_10plus': {p: pp[p]['recall_S'] for p in spat},
           'N_to_S_top_patients': Counter(pat[(y == 0) & (pred == 1)]).most_common(6),
           'F_per_patient': {p: {'n_F': pp[p]['n_F'], 'recall_F': pp[p]['recall_F']} for p in fpat},
           'N_to_F_top_patients': Counter(pat[(y == 0) & (pred == 3)]).most_common(6),
           'V_to_F_top_patients': Counter(pat[(y == 2) & (pred == 3)]).most_common(6),
           'Q': {'support': int((y == 4).sum()), 'patients': sorted(set(pat[y == 4]), key=int),
                 'predicted_as': {CLASSES[k]: int(((pred == k) & (y == 4)).sum()) for k in range(5)}},
           'member_agreement_all_three': float((np.stack([p.argmax(1) for p in probs]) == pred).all(0).mean())}

    # ---- training (in-sample) performance of the frozen final models on the 22 development patients
    from ecgml.p4engine import build_data, load_data
    dev, _ = load_data(build_data(cand))
    dev_pred = np.mean(ext.predict_members(dev, frozen['members'], pre, cand), axis=0).argmax(1)
    training_perf = evaluate(dev['y'].astype(int), dev_pred, CLASSES)

    save_json(OUT / 'phase5_analysis.json', {
        'verified_identical_to_official_result': True, 'official_result_sha256': sha256(ROOT / 'phase4/external/incart_results.json'),
        'excluded': excluded, 'pooled': pooled, 'per_class_bootstrap_95ci': ci,
        'false_positive_rates': {c: fpr(y, pred, i) for i, c in enumerate(CLASSES)},
        'v_investigation': v_analysis, 'template_admission_share_by_class': contamination,
        's_f_q': sfq, 'training_in_sample_final_models_on_development': training_perf})
    print(json.dumps({'pooled_supported_macro_f1': pooled['macro_f1_supported_classes'], 'verified': True,
                      'v_missed_predicted_as': v_analysis['missed_predicted_as'], 'V_recall_below_0.5': v_analysis['patients_V_recall_below_0.5'],
                      'morphology': v_analysis['detected_vs_missed_morphology'], 'template_admission': contamination,
                      'training_supported_macro_f1': training_perf['macro_f1_supported_classes']}, indent=1, default=str))


def fpr_n(y, pred, c):
    n = y == 0
    return float((pred[n] == c).mean()) if n.any() else None


if __name__ == '__main__':
    main()
