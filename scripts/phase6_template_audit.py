"""Phase 6: data-level template-integrity comparison (development patients; labels used only after the fact).

Writes phase6/reports/template_integrity.json and prints a summary. No model is trained here.
"""
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ['ECG_EXP_ROOT'] = str(ROOT / 'phase6')
sys.path.insert(0, str(ROOT / 'scripts'))
import _bootstrap  # noqa: E402,F401
import numpy as np  # noqa: E402

from ecgml.common import load_json, save_json  # noqa: E402
from ecgml.p4engine import CLASSES, P4, data_id, load_data, load_experiment  # noqa: E402
from ecgml.p6template import qrs_width  # noqa: E402
from ecgml.patient_relative import pr_features  # noqa: E402

METHODS = {'A_v2 (E602)': ('P6-R0', 'v2'), 'B_strict': ('P6-T1', 'v3'), 'C_quarantine': ('P6-T2', 'v3'),
           'D_multi_cluster': ('P6-T3', 'v3'), 'E_confidence (v2 template)': ('P6-T5', 'v3'), 'F_rollback': ('P6-T4', 'v3')}
KEY_RECORDS = ['208', '207', '223', '106', '209', '119', '203', '201', '202']


def summarise(audit, v):
    recs = audit['records']
    acc = audit[f'{v}_accepted_by_class']
    n_acc = sum(acc.values())
    beats = sum(r['beats'] for r in recs.values())
    valid_beats = sum(r[f'{v}_valid_share'] * r['beats'] for r in recs.values())
    integ = [r[f'{v}_integrity'] for r in recs.values()]
    out = {'admitted_beats': n_acc, 'abnormal_share': (n_acc - acc['N']) / max(n_acc, 1),
           'share_by_class': {c: acc[c] / max(n_acc, 1) for c in CLASSES}, 'admitted_by_class': acc,
           'valid_coverage': valid_beats / beats,
           'records_never_valid': [r for r, i in zip(recs, integ) if i['never_valid']],
           'median_first_valid_beat': float(np.median([i['first_valid_beat'] for i in integ if i['first_valid_beat'] is not None])),
           'invalid_stretches_after_start_total': int(sum(i['invalid_stretches_after_start'] for i in integ)),
           'median_recovery_beats': float(np.median([i['median_recovery_beats'] for i in integ if i['median_recovery_beats'] is not None])),
           'max_recovery_beats': int(max(i['max_recovery_beats'] or 0 for i in integ)),
           'per_record': {r: {'admitted': sum(recs[r][f'{v}_accepted'].values()),
                              'V': recs[r][f'{v}_accepted']['V'], 'S': recs[r][f'{v}_accepted']['S'], 'F': recs[r][f'{v}_accepted']['F'],
                              'abnormal_share': (sum(recs[r][f'{v}_accepted'].values()) - recs[r][f'{v}_accepted']['N'])
                              / max(sum(recs[r][f'{v}_accepted'].values()), 1),
                              'valid_share': recs[r][f'{v}_valid_share']} for r in KEY_RECORDS if r in recs}}
    if v == 'v3':
        st = [r['v3_stats'] for r in recs.values()]
        out['mechanism_counters'] = {k: int(sum(s[k] for s in st)) for k in st[0]}
    return out


def mechanism_of_v2_contamination():
    """Why do V beats enter the v2 template? Inspect admitted V vs admitted N beats in the development data."""
    cfg = load_experiment('P6-R0')
    d, pre = load_data(data_id(cfg))
    p0, fs = pre['window']['pre_samples'], pre['fs']
    acc, y = d['t2_accepted'], d['y']
    f = pr_features(d['windows_mv'], d['t2_z'], d['t2_ptp'], d['t2_valid'], fs, p0)
    from ecgml.features import zscore
    width = qrs_width(zscore(d['windows_mv']), p0, fs) * 1000 / fs
    groups = {'admitted N': acc & (y == 0), 'admitted V': acc & (y == 2), 'rejected V': ~acc & (y == 2)}
    out = {}
    for g, m in groups.items():
        out[g] = {'beats': int(m.sum()), 'median_pre_rr_over_base': float(np.median(d['rr2'][m, 0])),
                  'median_prev_rr_over_base': float(np.median(d['rr2'][m, 1])),
                  'median_corr_with_template': float(np.median(f[m, 0])), 'median_qrs_width_ms': float(np.median(width[m])),
                  'by_record': {r: int(c) for r, c in zip(*np.unique(d['record'][m], return_counts=True))}}
    return out


def main():
    res = {}
    for name, (exp, v) in METHODS.items():
        res[name] = summarise(load_json(P4 / 'data' / data_id(load_experiment(exp)) / 'template_audit.json'), v)
    res['mechanism_v2_contamination'] = mechanism_of_v2_contamination()
    (P4 / 'reports').mkdir(exist_ok=True)
    save_json(P4 / 'reports' / 'template_integrity.json', res)
    print(f"{'method':28s} admitted  abn%   V%    S%    F%   valid%  never  1st-valid  stretches  med/max recov  208 V(abn%)  207 V  223 V")
    for name in METHODS:
        r = res[name]
        pr = r['per_record']
        print(f"{name:28s} {r['admitted_beats']:7d}  {100 * r['abnormal_share']:4.2f}  {100 * r['share_by_class']['V']:4.2f}  "
              f"{100 * r['share_by_class']['S']:4.2f}  {100 * r['share_by_class']['F']:4.2f}  {100 * r['valid_coverage']:5.1f}  "
              f"{len(r['records_never_valid']):5d}  {r['median_first_valid_beat']:7.0f}  {r['invalid_stretches_after_start_total']:9d}  "
              f"{r['median_recovery_beats']:5.1f}/{r['max_recovery_beats']:4d}   {pr['208']['V']:3d} ({100 * pr['208']['abnormal_share']:4.1f})  "
              f"{pr['207']['V']:4d}  {pr['223']['V']:4d}")
        if 'mechanism_counters' in r:
            print('    counters', r['mechanism_counters'])
    print(json.dumps(res['mechanism_v2_contamination'], indent=1))


if __name__ == '__main__':
    main()
