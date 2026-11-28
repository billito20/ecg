"""Phase 9 step 3: metrics, record-cluster bootstrap CIs, gates, decision, failure tables, beat-level predictions.
Reads only phase9/results/raw (model outputs), the SVDB annotations and the Phase 7/8 result files (read-only).

    E:\\ecg\\.venv-ml\\Scripts\\python.exe E:\\ecg\\phase9\\scripts\\phase9_metrics.py
"""
import csv
import json
from collections import Counter

import numpy as np

from p9common import B, BOOT_SEED, CLASSES, FS, PHASE9, ROOT, SVDB, bootstrap, metrics, records, save_json
from ecgml import p8qrs as Q

RES = PHASE9 / 'results'
RAW = RES / 'raw'
GATES = {'supported_macro_f1': 0.80, 'recall.V': 0.90, 'precision.V': 0.80, 'recall.S': 0.80, 'precision.S': 0.70}
BOOT_KEYS = ['supported_macro_f1', 'macro_f1_NSV', 'recall.N', 'precision.N', 'f1.N', 'recall.S', 'precision.S', 'f1.S',
             'recall.V', 'precision.V', 'f1.V', 'false_alarms_per_hour', 'N_to_S', 'N_to_V', 'balanced_accuracy']
TOL = int(0.15 * FS)


def get(m, key):
    for part in key.split('.'):
        m = None if m is None else m.get(part)
    return m


# ----------------------------------------------------------------------------- one record, one setting
def cell(cond, lead, rec, positions, policy='raw'):
    z = np.load(RAW / f'{cond}_ECG{lead}_{rec}.npz')
    sc = z['scored']
    y = z['ref_class'][sc].astype(int)
    ref = z['ref_sample'][sc]
    span = (ref[0], ref[-1])
    hours = (span[1] - span[0]) / FS / 3600
    if positions == 'oracle':
        s = z['oracle_scores'][sc]
        pred = s.argmax(1)
        qf, tmpl, fac = z['oracle_quality'][sc], z['oracle_template'][sc], z['oracle_factor'][sc]
        matched = np.ones(len(y), bool)
        fpred, fq = np.zeros(0, int), np.zeros(0, bool)
        det_idx = np.arange(len(y))
    else:
        m = z['a2d'][sc]
        matched = m >= 0
        s = np.where(matched[:, None], z['det_scores'][np.maximum(m, 0)], np.nan)
        pred = np.where(matched, z['det_scores'][np.maximum(m, 0)].argmax(1), -1)
        qf = np.where(matched, z['det_quality'][np.maximum(m, 0)], False)
        tmpl = np.where(matched, z['det_template'][np.maximum(m, 0)], False)
        fac = np.where(matched, z['det_factor'][np.maximum(m, 0)], np.nan)
        det = z['det_sample']
        fb = np.flatnonzero((z['d2a'] < 0) & (det >= span[0] - TOL) & (det <= span[1] + TOL))
        fpred, fq = z['det_scores'][fb].argmax(1), z['det_quality'][fb]
        det_idx = m
    out_pred = pred.copy()
    if policy == 'phase8':
        out_pred[(pred == 3) | (pred == 4)] = 5
        out_pred[qf & (pred >= 0)] = 5
        f_alarm = ((fpred == 1) | (fpred == 2)) & ~fq
    else:
        f_alarm = fpred != 0
    p6 = np.where((out_pred < 0) | (out_pred > 4), 5, out_pred)
    cm = np.zeros((5, 6), np.int64)
    np.add.at(cm, (y, p6), 1)
    return {'cm': cm, 'extra_alarms': int(f_alarm.sum()), 'extra_V_alarms': int(((fpred == 2) & (~fq if policy == 'phase8' else True)).sum()),
            'hours': hours, 'n_false_det': len(fpred), 'y': y, 'pred': pred, 'out_pred': out_pred, 'scores': s, 'quality': qf,
            'template': tmpl, 'factor': fac, 'matched': matched, 'ref': ref, 'sym': z['ref_symbol'][sc], 'det_idx': det_idx, 'z': z}


def pooled(cells, boot=True):
    cm = sum(c['cm'] for c in cells)
    ex, hrs = sum(c['extra_alarms'] for c in cells), sum(c['hours'] for c in cells)
    m = metrics(cm, ex, hrs)
    m['V_false_alarms_per_hour'] = float((cm[0, 2] + sum(c['extra_V_alarms'] for c in cells)) / hrs)
    m['hours'], m['records'], m['confusion_5x6_rows_NSVFQ_cols_NSVFQ_missed'] = hrs, len(cells), cm.tolist()
    m['false_detections'] = int(sum(c['n_false_det'] for c in cells))
    if boot:
        m['bootstrap'] = bootstrap([c['cm'] for c in cells], [c['extra_alarms'] for c in cells], [c['hours'] for c in cells], BOOT_KEYS)
    return m


def record_level(c):
    """Per-record metrics using only classes with >= 10 reference beats (Amendment 1.3)."""
    m = metrics(c['cm'], c['extra_alarms'], c['hours'], min_support=10)
    sup = m['support']
    keep = {k: (v if sup[k[-1]] >= 10 else None) for k, v in [(f'{a}_{cl}', m[{'R': 'recall', 'P': 'precision', 'F': 'f1'}[a]][cl])
                                                               for a in 'RPF' for cl in 'NSV']}
    return m, keep


def gates(m):
    return {k: {'target': t, 'value': get(m, k), 'met': (get(m, k) or 0) >= t} for k, t in GATES.items()}


# ----------------------------------------------------------------------------- annotation context
def rhythm_per_beat(rec):
    import wfdb
    from ecgml.labels import LabelMap
    ann = wfdb.rdann(str(SVDB / rec), 'atr')
    lm = LabelMap()
    cur, out = '(N', []
    for s, a in zip(ann.symbol, ann.aux_note):
        if s == '+' and a.strip():
            cur = a.strip().rstrip('\x00')
        if lm.is_beat(s):
            out.append(cur)
    return np.array(out)


def run_length(cls):
    """Length of the run of identical reference classes each beat belongs to (all beats of the record)."""
    out = np.ones(len(cls), int)
    i = 0
    while i < len(cls):
        j = i
        while j + 1 < len(cls) and cls[j + 1] == cls[i]:
            j += 1
        out[i:j + 1] = j - i + 1
        i = j + 1
    return out


def prematurity(ref):
    rr = np.diff(ref).astype(float)
    pr = np.full(len(ref), np.nan)
    for i in range(9, len(ref)):
        pr[i] = rr[i - 1] / np.mean(rr[i - 9:i - 1])
    return pr


def morphology(rec, lead):
    """Median N-beat on the causal 0.5-40 Hz filtered lead: polarity of the dominant QRS deflection and peak-to-peak."""
    z = np.load(RAW / f'CLEAN_ECG{lead}_{rec}.npz')
    from p9common import load
    x = Q.bandpass_causal(load(rec, lead - 1)[0], 0.5, 40.0)
    b = z['ref_sample'][z['scored'] & (z['ref_class'] == 0)] + Q.FILTER_DELAY
    w = np.stack([x[i - 90:i + 126] for i in b if i - 90 >= 0 and i + 126 <= len(x)])
    med = np.median(w, 0)
    q = med[90 - 22:90 + 36] - np.median(med[:40])
    return {'qrs_dominant_polarity': '+' if q[np.abs(q).argmax()] > 0 else '-', 'median_beat_ptp_mv': float(np.ptp(med))}


# ----------------------------------------------------------------------------- main
def main():
    man = json.loads((RES / 'SELECTION_MANIFEST.json').read_text(encoding='utf-8'))
    sel, elig = man['selected'], man['ranked_eligible']
    audit = {r['record']: r for r in csv.DictReader(open(RES / 'SVDB_RECORD_AUDIT.csv', encoding='utf-8'))}
    # S-noB sensitivity selection (Amendment 1.1): every criterion except screen (b)
    c_excl = {b for kind, a, b in man['duplicate_flags_svdb'] if not kind.startswith('overlapping')}
    ok = lambda r: (audit[r]['files_checksum_ok'] == 'True' and abs(float(audit[r]['duration_min']) - 30) <= 0.01  # noqa: E731
                    and int(audit[r]['annotated_beats']) >= 500 and float(audit[r]['bad_1s_windows_ECG1']) < 0.10 and r not in c_excl)
    elig_nob = sorted([r for r in records() if ok(r)], key=lambda r: (-int(audit[r]['n_S_plus_V']), int(r)))
    sel_nob = elig_nob[:20]
    save_json(RES / 'SELECTION_SNOB_SENSITIVITY.json', {'rule': 'Amendment 1.1: all criteria except RR-overlap screen (b)', 'eligible': elig_nob,
                                                        'selected': sel_nob, 'added_vs_primary': sorted(set(sel_nob) - set(sel)),
                                                        'dropped_vs_primary': sorted(set(sel) - set(sel_nob))})
    R = {}
    settings = {
        'PRIMARY A: selected 20, ECG1, detected beats, raw FB-RR': ('CLEAN', 1, sel, 'detected', 'raw'),
        'B oracle: selected 20, ECG1, reference beats': ('CLEAN', 1, sel, 'oracle', 'raw'),
        'A + Phase-8 policies (F/Q uncertain, quality unreliable)': ('CLEAN', 1, sel, 'detected', 'phase8'),
        'A on ECG2': ('CLEAN', 2, sel, 'detected', 'raw'),
        'B oracle on ECG2': ('CLEAN', 2, sel, 'oracle', 'raw'),
        'A with baseline wander (BW)': ('BW', 1, sel, 'detected', 'raw'),
        'A with EMG 6 dB': ('EMG', 1, sel, 'detected', 'raw'),
        'B oracle with BW': ('BW', 1, sel, 'oracle', 'raw'),
        'B oracle with EMG': ('EMG', 1, sel, 'oracle', 'raw'),
        f'A on all {len(elig)} eligible records': ('CLEAN', 1, elig, 'detected', 'raw'),
        f'B oracle on all {len(elig)} eligible records': ('CLEAN', 1, elig, 'oracle', 'raw'),
        'A on S-noB selection (sensitivity)': ('CLEAN', 1, sel_nob, 'detected', 'raw'),
        'A on all 78 records (incl. excluded)': ('CLEAN', 1, records(), 'detected', 'raw'),
    }
    cells = {}
    for name, (cond, lead, recs, pos, pol) in settings.items():
        cells[name] = [cell(cond, lead, r, pos, pol) for r in recs]
        R[name] = pooled(cells[name])
        R[name]['records_list'] = list(recs)
        print(f"{name}: supF1 {R[name]['supported_macro_f1']:.3f} NSV {R[name]['macro_f1_NSV']:.3f} "
              f"S {R[name]['precision']['S']}/{R[name]['recall']['S']} V {R[name]['precision']['V']}/{R[name]['recall']['V']} "
              f"FA/h {R[name]['false_alarms_per_hour']:.0f}", flush=True)
    prim_name = 'PRIMARY A: selected 20, ECG1, detected beats, raw FB-RR'
    prim, prim_cells = R[prim_name], cells[prim_name]
    orc_cells = cells['B oracle: selected 20, ECG1, reference beats']
    # ---- paired differences (record-cluster bootstrap, same resamples)
    rng = np.random.default_rng(BOOT_SEED)
    W = rng.multinomial(len(sel), np.full(len(sel), 1 / len(sel)), size=B).astype(float)

    def paired(ca, cb, keys=('macro_f1_NSV', 'recall.S', 'recall.V', 'precision.S', 'precision.V', 'false_alarms_per_hour')):
        A_ = W @ np.stack([c['cm'].ravel() for c in ca]).astype(float)
        B_ = W @ np.stack([c['cm'].ravel() for c in cb]).astype(float)
        ea, eb = W @ np.array([c['extra_alarms'] for c in ca], float), W @ np.array([c['extra_alarms'] for c in cb], float)
        h = W @ np.array([c['hours'] for c in ca], float)
        d = {k: [] for k in keys}
        for i in range(B):
            ma, mb = metrics(A_[i].reshape(5, 6), ea[i], h[i]), metrics(B_[i].reshape(5, 6), eb[i], h[i])
            for k in keys:
                va, vb = get(ma, k), get(mb, k)
                d[k].append(np.nan if va is None or vb is None else va - vb)
        pa, pb = pooled(ca, False), pooled(cb, False)
        return {k: {'delta': get(pa, k) - get(pb, k), 'ci95': [float(np.nanquantile(v, 0.025)), float(np.nanquantile(v, 0.975))]} for k, v in d.items()}
    diffs = {'detected - oracle (ECG1)': paired(prim_cells, orc_cells),
             'ECG2 - ECG1 (detected)': paired(cells['A on ECG2'], prim_cells),
             'BW - clean (detected)': paired(cells['A with baseline wander (BW)'], prim_cells),
             'EMG - clean (detected)': paired(cells['A with EMG 6 dB'], prim_cells)}
    # ---- record-level table (primary) + record-equal summaries
    rows = []
    for r, c, co in zip(sel, prim_cells, orc_cells):
        m, k = record_level(c)
        _, ko = record_level(co)
        z = c['z']
        sc = z['scored']
        m2 = z['a2d'][sc]
        err = (z['det_sample'][m2[m2 >= 0]] - z['ref_sample'][sc][m2 >= 0]) * 1000 / FS
        det = z['det_sample']
        span = (z['ref_sample'][sc][0], z['ref_sample'][sc][-1])
        tp, fn, fp = int((m2 >= 0).sum()), int((m2 < 0).sum()), c['n_false_det']
        mor1, mor2 = morphology(r, 1), morphology(r, 2)
        rows.append({'record': r, 'subject_id': f'svdb_{r} (identity unverified)', 'hours': round(c['hours'], 4),
                     **{f'n_{cl}': int(c['cm'][i].sum()) for i, cl in enumerate(CLASSES)},
                     'det_sensitivity': tp / max(tp + fn, 1), 'det_ppv': tp / max(tp + fp, 1), 'missed_beats': fn, 'false_detections': fp,
                     'timing_error_median_ms': float(np.median(err)) if len(err) else None,
                     'record_macro_f1_classes>=10': m['supported_macro_f1'], **k,
                     **{f'oracle_{a}': v for a, v in ko.items() if a.startswith('R_')},
                     'false_alarms_per_hour': m['false_alarms_per_hour'], 'N_to_S': m['N_to_S'], 'N_to_V': m['N_to_V'],
                     'template_path_share': float(c['template'][c['matched']].mean()), 'gain_clamp_active_share': float(np.mean(np.abs(c['factor'][c['matched']] - 1) > 1e-6)),
                     'quality_flag_share': float(c['quality'][c['matched']].mean()), 'median_rr_ms': float(np.median(np.diff(c['ref'])) * 1000 / FS),
                     'ECG1_qrs_polarity': mor1['qrs_dominant_polarity'], 'ECG1_median_beat_ptp_mv': round(mor1['median_beat_ptp_mv'], 3),
                     'ECG2_qrs_polarity': mor2['qrs_dominant_polarity'], 'ECG2_median_beat_ptp_mv': round(mor2['median_beat_ptp_mv'], 3)})
    with open(RES / 'PHASE9_PATIENT_LEVEL_METRICS.csv', 'w', newline='', encoding='utf-8') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    def req(col):
        v = np.array([r[col] for r in rows if r[col] is not None], float)
        bs = [np.mean(rng.choice(v, len(v))) for _ in range(2000)] if len(v) else []
        return {'mean': float(v.mean()) if len(v) else None, 'median': float(np.median(v)) if len(v) else None, 'n_records': int(len(v)),
                'min': float(v.min()) if len(v) else None, 'ci95_mean_record_bootstrap_2000': [float(np.quantile(bs, .025)), float(np.quantile(bs, .975))] if len(v) else None}
    record_equal = {col: req(col) for col in ['record_macro_f1_classes>=10', 'R_N', 'R_S', 'R_V', 'P_S', 'P_V', 'F_S', 'F_V',
                                              'false_alarms_per_hour', 'det_sensitivity', 'det_ppv']}
    # ---- detection, pooled over the selected records
    tp = sum(sum(r[f'n_{cl}'] for cl in CLASSES) - r['missed_beats'] for r in rows)
    fn, fp = sum(r['missed_beats'] for r in rows), sum(r['false_detections'] for r in rows)
    errs, missed_by_class, dec = [], Counter(), []
    for c in prim_cells:
        z = c['z']
        sc = z['scored']
        m2 = z['a2d'][sc]
        errs.append((z['det_sample'][m2[m2 >= 0]] - z['ref_sample'][sc][m2 >= 0]) * 1000 / FS)
        missed_by_class.update(CLASSES[k] for k in c['y'][m2 < 0])
        dec.append((z['det_decision'] - z['det_sample']) * 1000 / FS)
    e, dl = np.concatenate(errs), np.concatenate(dec)
    sup = prim['support']
    detection = {'TP': int(tp), 'FN_missed': int(fn), 'FP_false_detections': int(fp), 'sensitivity': tp / (tp + fn), 'ppv': tp / (tp + fp),
                 'missed_by_class': dict(missed_by_class), 'class_detection_sensitivity': {k: 1 - missed_by_class.get(k, 0) / sup[k] for k in CLASSES if sup[k]},
                 'timing_error_ms': {'median': float(np.median(e)), 'p95_abs': float(np.quantile(np.abs(e), .95)), 'share_within_10ms': float(np.mean(np.abs(e) <= 10))},
                 'decision_delay_ms': {'median': float(np.median(dl)), 'p95': float(np.quantile(dl, .95))},
                 'phase8_dev_reference': {k: json.loads((ROOT / 'phase8/results/qrs_detector.json').read_text())[k] for k in ('sensitivity', 'ppv')}}
    # ---- failure tables (primary)
    fail = {}
    ctx = []
    for r, c in zip(sel, prim_cells):
        rh = rhythm_per_beat(r)[c['z']['scored']]
        pm = prematurity(c['z']['ref_sample'])[c['z']['scored']]
        ctx.append((rh, pm))
    rh_all = np.concatenate([a for a, _ in ctx])
    pm_all = np.concatenate([b for _, b in ctx])
    y_all = np.concatenate([c['y'] for c in prim_cells])
    p_all = np.concatenate([c['pred'] for c in prim_cells])
    t_all = np.concatenate([c['template'] for c in prim_cells])
    fail['rhythm_annotations'] = sorted(set(rh_all))      # SVDB .atr carries (almost) no rhythm labels
    rl_all = np.concatenate([run_length(c['z']['ref_class'])[c['z']['scored']] for c in prim_cells])
    fail['by_ectopic_context'] = {}
    for i, cl in ((1, 'S'), (2, 'V')):
        for lab, lo, hi in (('isolated', 1, 1), ('couplet', 2, 2), ('run >= 3', 3, 10 ** 9)):
            mm = (y_all == i) & (rl_all >= lo) & (rl_all <= hi)
            fail['by_ectopic_context'][f'{cl} {lab}'] = {'n': int(mm.sum()), 'recall': float((p_all[mm] == i).mean()) if mm.sum() else None,
                                                         'pred_N_share': float((p_all[mm] == 0).mean()) if mm.sum() else None}
    fail['S_recall_by_prematurity'] = {}
    for lo, hi, lab in ((0, .8, '<0.80'), (.8, .9, '0.80-0.90'), (.9, 9, '>=0.90')):
        mk = (y_all == 1) & (pm_all >= lo) & (pm_all < hi)
        fail['S_recall_by_prematurity'][lab] = {'n': int(mk.sum()), 'recall': float((p_all[mk] == 1).mean()) if mk.sum() else None,
                                                'pred_N_share': float((p_all[mk] == 0).mean()) if mk.sum() else None}
    fail['N_prematurity_share_below_0.9'] = float(np.mean(pm_all[(y_all == 0) & np.isfinite(pm_all)] < 0.9))
    fail['by_path'] = {}
    for path, mk0 in (('template', t_all), ('rr_fallback', ~t_all & (p_all >= 0))):
        d = {'beats': int(mk0.sum())}
        for i, cl in enumerate('NSV'):
            mm = mk0 & (y_all == i)
            if mm.sum():
                d[f'{cl}_n'], d[f'{cl}_recall'] = int(mm.sum()), float((p_all[mm] == i).mean())
        d['N_to_nonN'] = float((p_all[mk0 & (y_all == 0)] > 0).mean())
        fail['by_path'][path] = d
    cmp_ = np.zeros((5, 6), int)
    np.add.at(cmp_, (y_all, np.where(p_all < 0, 5, p_all)), 1)
    fail['where_S_go'] = dict(zip(CLASSES + ['missed'], cmp_[1].tolist()))
    fail['where_V_go'] = dict(zip(CLASSES + ['missed'], cmp_[2].tolist()))
    fail['false_alarm_sources'] = {'N_beats_called': dict(zip(CLASSES[1:], cmp_[0, 1:5].tolist())),
                                   'false_detections_called_nonN': int(sum(c['extra_alarms'] for c in prim_cells))}
    fail['alarm_concentration'] = sorted([(r['record'], round(r['false_alarms_per_hour'], 1)) for r in rows], key=lambda t: -t[1])
    # quality strata
    fail['by_beat_quality_flag'] = {}
    q_all = np.concatenate([c['quality'] for c in prim_cells])
    for lab, mk0 in (('flagged', q_all), ('clean', ~q_all & (p_all >= 0))):
        d = {'beats': int(mk0.sum())}
        for i, cl in enumerate('NSV'):
            mm = mk0 & (y_all == i)
            if mm.sum():
                d[f'{cl}_n'], d[f'{cl}_recall'] = int(mm.sum()), float((p_all[mm] == i).mean())
        if (mk0 & (y_all == 0)).sum():
            d['N_to_nonN'] = float((p_all[mk0 & (y_all == 0)] > 0).mean())
        fail['by_beat_quality_flag'][lab] = d
    fail['by_record_quality_stratum'] = {}
    for lab, f in (('ECG1 bad windows = 0', lambda v: v == 0), ('0 < bad <= 1 %', lambda v: 0 < v <= 0.01), ('> 1 %', lambda v: v > 0.01)):
        rs = [i for i, r in enumerate(sel) if f(float(audit[r]['bad_1s_windows_ECG1']))]
        if rs:
            mm = pooled([prim_cells[i] for i in rs], False)
            fail['by_record_quality_stratum'][lab] = {'records': [sel[i] for i in rs], 'macro_f1_NSV': mm['macro_f1_NSV'], 'S_recall': mm['recall']['S'],
                                                      'V_recall': mm['recall']['V'], 'false_alarms_per_hour': mm['false_alarms_per_hour']}
    # ---- dev control (Amendment 1.5)
    dc = {}
    p = RES / 'devcontrol_128hz.npz'
    if p.exists():
        z = np.load(p)
        recs_dc = sorted({k.split('__')[0].rsplit('_', 1)[0] for k in z.files})
        for tag in ('360', '128'):
            for pos in ('expert', 'detected'):
                cms, ex, hr = [], [], []
                for r in recs_dc:
                    y, pr = z[f'{r}_{tag}__y'], z[f'{r}_{tag}__{pos}']
                    cm = np.zeros((5, 6), int)
                    np.add.at(cm, (y.astype(int), np.where(pr < 0, 5, pr).astype(int)), 1)
                    cms.append(cm)
                    ex.append(int((z[f'{r}_{tag}__false_pred'] != 0).sum()) if pos == 'detected' else 0)
                    hr.append(float(z[f'{r}_{tag}__hours']))
                mm = metrics(sum(cms), sum(ex), sum(hr))
                dc[f'{tag}|{pos}'] = {k: mm[k] for k in ('supported_macro_f1', 'macro_f1_NSV', 'recall', 'precision', 'false_alarms_per_hour')}
                dc[f'{tag}|{pos}']['_cms'] = cms
                dc[f'{tag}|{pos}']['_ex'], dc[f'{tag}|{pos}']['_hr'] = ex, hr
        Wd = np.random.default_rng(BOOT_SEED).multinomial(len(recs_dc), np.full(len(recs_dc), 1 / len(recs_dc)), size=B).astype(float)
        for pos in ('expert', 'detected'):
            a, b = dc[f'128|{pos}'], dc[f'360|{pos}']
            Ca, Cb = Wd @ np.stack([c.ravel() for c in a['_cms']]).astype(float), Wd @ np.stack([c.ravel() for c in b['_cms']]).astype(float)
            ea, eb, h = Wd @ np.array(a['_ex'], float), Wd @ np.array(b['_ex'], float), Wd @ np.array(a['_hr'], float)
            out = {k: [] for k in ('macro_f1_NSV', 'recall.S', 'recall.V', 'precision.S', 'precision.V')}
            for i in range(B):
                ma, mb = metrics(Ca[i].reshape(5, 6), ea[i], h[i]), metrics(Cb[i].reshape(5, 6), eb[i], h[i])
                for k in out:
                    va, vb = get(ma, k), get(mb, k)
                    out[k].append(np.nan if va is None or vb is None else va - vb)
            dc[f'delta_128_minus_360|{pos}'] = {k: {'delta': get(a, k) - get(b, k), 'ci95': [float(np.nanquantile(v, .025)), float(np.nanquantile(v, .975))]}
                                                for k, v in out.items()}
        for k in list(dc):
            if isinstance(dc[k], dict):
                for kk in ('_cms', '_ex', '_hr'):
                    dc[k].pop(kk, None)
        dc['records'] = recs_dc
        dc['note'] = 'development records, out-of-fold FB-RR (3-seed mean of seeds 3/4/5 probabilities), signal 360->128->360 Hz; no SVDB data'
    # ---- comparison with Phase 7 / 8 (read from their result files)
    p8 = json.loads((ROOT / 'phase8/results/rounds_C1_C3.json').read_text(encoding='utf-8'))['rounds']['C3 UNSUP-ABST']['confirmation']
    comp = {'Phase 7 FB-RR, MIT-BIH dev OOF, expert beats (seeds 3/4/5)': p8['P7|expert'],
            'Phase 8 FB-RR, MIT-BIH dev OOF, detected beats': p8['P7|detected'],
            'Phase 8 FB-RR + C3 policy, detected beats': p8['C3|detected']}
    # ---- known package behaviour: the first beat of a recording has no previous RR -> NaN scores -> argmax 0 ("N").
    nan_info = {'rows_with_nan_scores': 'row 0 of every run only (first beat; no previous RR interval)', 'primary_scored_beats_affected': 0,
                'reference_class_of_affected': {}}
    alt = []
    for c in prim_cells:
        bad = c['matched'] & ~np.isfinite(c['scores']).all(1)
        nan_info['primary_scored_beats_affected'] += int(bad.sum())
        for k in c['y'][bad]:
            nan_info['reference_class_of_affected'][CLASSES[k]] = nan_info['reference_class_of_affected'].get(CLASSES[k], 0) + 1
        cm = c['cm'].copy()
        for k, pr in zip(c['y'][bad], c['pred'][bad]):
            cm[k, pr] -= 1
            cm[k, 5] += 1
        alt.append(dict(c, cm=cm))
    alt_m = pooled(alt, False)
    nan_info['primary_if_treated_as_abstained'] = {k: get(alt_m, k) for k in GATES}
    # ---- decision
    g = gates(prim)
    all_met = all(v['met'] for v in g.values())
    decision = 'FAIL' if not all_met else 'INCONCLUSIVE'   # identity cannot be established (PREREGISTRATION.md)
    complete = all(len(c['y']) > 0 for c in prim_cells) and len(sel) == 20
    summary = {'selected': sel, 'n_selected': len(sel), 'all_selected_evaluated': complete, 'primary': prim_name, 'gates': g, 'all_gates_met': all_met,
               'decision': decision, 'decision_rule': 'PREREGISTRATION.md: FAIL if any gate is not met (point estimate, primary A pooled ECG1)',
               'subject_identity_established': False, 'record_equal': record_equal, 'detection': detection, 'paired_differences': diffs,
               'settings': R, 'comparison_phase7_phase8': comp, 'first_beat_nan': nan_info, 'dev_control_128hz': dc, 'failure': fail,
               'bootstrap': {'unit': 'record', 'replicates': B, 'seed': BOOT_SEED, 'interval': 'percentile 95 %'}}
    save_json(RES / 'PHASE9_METRICS.json', summary)
    # ---- confusion matrices (csv)
    with open(RES / 'CONFUSION_MATRICES.csv', 'w', newline='', encoding='utf-8') as fh:
        w = csv.writer(fh)
        for name in R:
            w.writerow([name])
            w.writerow(['reference \\ output'] + CLASSES + ['missed/abstained'])
            for i, row in enumerate(R[name]['confusion_5x6_rows_NSVFQ_cols_NSVFQ_missed']):
                w.writerow([CLASSES[i]] + row)
            w.writerow(['false detections (no reference beat)', R[name]['false_detections']])
            w.writerow([])
    write_beats(sel, prim_cells, orc_cells)
    print(json.dumps({'decision': decision, 'gates': {k: (round(v['value'], 4) if v['value'] is not None else None, v['met']) for k, v in g.items()},
                      'detection': {k: detection[k] for k in ('sensitivity', 'ppv')}, 'record_equal_macro': record_equal['record_macro_f1_classes>=10']}, indent=1))


def write_beats(sel, prim_cells, orc_cells):
    """Beat-level predictions of the primary evaluation, traceable to record, subject id, time and reference annotation."""
    with open(RES / 'BEAT_PREDICTIONS_PRIMARY.csv', 'w', newline='', encoding='utf-8') as fh:
        w = csv.writer(fh)
        w.writerow(['record', 'subject_id', 'lead', 'row_type', 'ref_sample_128hz', 'ref_sample_360hz', 'time_s', 'ref_symbol', 'ref_class',
                    'rhythm', 'detected', 'det_sample_360hz', 'timing_error_ms', 'pred_class', 'pred_phase8_policy', 'path', 'gain_factor',
                    'quality_flag'] + [f'p_{c}' for c in CLASSES] + ['oracle_pred_class', 'oracle_path'])
        for r, c, co in zip(sel, prim_cells, orc_cells):
            z = c['z']
            rh = rhythm_per_beat(r)[z['scored']]
            pol = c['pred'].copy()
            pol = np.where((pol == 3) | (pol == 4), 7, pol)
            pol = np.where(c['quality'] & (c['pred'] >= 0), 8, pol)
            names = {-1: 'missed', 5: 'abstain', 7: 'uncertain', 8: 'unreliable', **dict(enumerate(CLASSES))}
            for i in range(len(c['y'])):
                s360 = int(c['ref'][i])
                s128 = int(round(s360 * 16 / 45))
                det = c['matched'][i]
                ds = int(z['det_sample'][c['det_idx'][i]]) if det else ''
                w.writerow([r, f'svdb_{r}', 'ECG1', 'reference_beat', s128, s360, f'{s128 / 128:.4f}', c['sym'][i], CLASSES[c['y'][i]], rh[i],
                            int(det), ds, f'{(ds - s360) * 1000 / FS:.1f}' if det else '', names[int(c['pred'][i])], names[int(pol[i])],
                            ('template' if c['template'][i] else 'rr_fallback') if det else '', f"{c['factor'][i]:.3f}" if det else '',
                            int(c['quality'][i])] + ([f'{v:.4f}' for v in c['scores'][i]] if det else [''] * 5) +
                           [CLASSES[int(co['pred'][i])], 'template' if co['template'][i] else 'rr_fallback'])
            sc = z['scored']
            span = (z['ref_sample'][sc][0], z['ref_sample'][sc][-1])
            fb = np.flatnonzero((z['d2a'] < 0) & (z['det_sample'] >= span[0] - TOL) & (z['det_sample'] <= span[1] + TOL))
            for j in fb:
                ds = int(z['det_sample'][j])
                pj = int(z['det_scores'][j].argmax())
                pp = 'unreliable' if z['det_quality'][j] else ('uncertain' if pj in (3, 4) else CLASSES[pj])
                w.writerow([r, f'svdb_{r}', 'ECG1', 'false_detection', '', '', f'{ds / FS:.4f}', '', '', '', 1, ds, '', CLASSES[pj], pp,
                            'template' if z['det_template'][j] else 'rr_fallback', f"{z['det_factor'][j]:.3f}", int(z['det_quality'][j])] +
                           [f'{v:.4f}' for v in z['det_scores'][j]] + ['', ''])


if __name__ == '__main__':
    main()
