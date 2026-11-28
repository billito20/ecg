"""Phase-4 aggregation over seeds, pre-registered gate checks and the experiment leaderboard."""
import csv

import numpy as np

from .common import load_json, save_json
from .p4engine import CLASSES, P4, scorecard

SCALARS = {
    'macro_f1_5class': lambda s: s['macro_f1_5class'], 'macro_f1_supported': lambda s: s['macro_f1_supported'],
    'balanced_accuracy_5class': lambda s: s['balanced_accuracy_5class'],
    'balanced_accuracy_supported': lambda s: s['balanced_accuracy_supported'], 'accuracy': lambda s: s['accuracy'],
    'S_precision': lambda s: s['S']['precision'], 'S_recall': lambda s: s['S']['recall'], 'S_f1': lambda s: s['S']['f1'],
    'S_to_N': lambda s: s['S']['S_to_N'], 'N_false_positive_rate': lambda s: s['N_false_positive_rate'],
    'N_to_S_rate': lambda s: s['N_to_S_rate'], 'N_f1': lambda s: s['per_class']['N']['f1'],
    'V_precision': lambda s: s['per_class']['V']['precision'], 'V_recall': lambda s: s['per_class']['V']['recall'],
    'V_f1': lambda s: s['per_class']['V']['f1'], 'F_f1': lambda s: s['per_class']['F']['f1'],
    'F_recall_208': lambda s: s['F']['recall_208'], 'F_recall_other': lambda s: s['F']['recall_other_patients'],
    'F_predicted': lambda s: s['F']['predicted'], 'Q_correct': lambda s: s['Q']['correct'], 'Q_predicted': lambda s: s['Q']['predicted'],
    'N_to_V_rate': lambda s: s.get('N_to_V_rate'), 'N_to_F_rate': lambda s: s.get('N_to_F_rate'),
    'F_precision': lambda s: s['per_class']['F']['precision'], 'F_recall': lambda s: s['per_class']['F']['recall'],
    'N_precision': lambda s: s['per_class']['N']['precision'], 'N_recall': lambda s: s['per_class']['N']['recall'],
    'no_history_macro_f1_supported': lambda s: s.get('permutation', {}).get('no_history', {}).get('macro_f1_supported'),
}


def _ms(vals):
    v = np.array([np.nan if x is None else x for x in vals], dtype=float)
    return {'mean': float(np.nanmean(v)), 'sd': float(np.nanstd(v, ddof=1)) if len(v) > 1 else 0.0, 'values': v.tolist()}


def run_tags(cfg):
    return ['lr'] if cfg['model']['type'] == 'logreg' else [f's{s}' for s in cfg['seeds']]


def aggregate(exp_id):
    out = P4 / 'runs' / exp_id
    cfg = load_json(out / 'config.json')
    tags = run_tags(cfg)
    missing = [t for t in tags if not (out / f'metrics_{t}.json').exists()]
    if missing:
        raise FileNotFoundError(f'{exp_id}: missing runs {missing}')
    scs = [load_json(out / f'metrics_{t}.json')['scorecard'] for t in tags]
    summ = {'experiment': exp_id, 'runs': tags, 'flags': cfg['flags'], 'hypothesis': cfg.get('hypothesis', ''),
            'parent': cfg.get('parent'), 'cycle': cfg.get('cycle'),
            'metrics': {k: _ms([f(s) for s in scs]) for k, f in SCALARS.items()},
            'fold_supported_macro_f1': np.mean([[f['macro_f1_supported'] for f in s['folds']] for s in scs], axis=0).tolist(),
            'fold_S_recall': np.mean([[f['S_recall'] for f in s['folds']] for s in scs], axis=0).tolist(),
            'fold_N_to_S_rate': np.mean([[f['N_to_S_rate'] for f in s['folds']] for s in scs], axis=0).tolist(),
            'confusion_sum': np.sum([s['confusion'] for s in scs], axis=0).tolist(),
            'timing': {'train_s_per_fold': float(np.mean([t['train_s'] for s in scs for t in s['timing']])),
                       'infer_ms_per_beat': float(np.mean([t['infer_ms_per_beat'] for s in scs for t in s['timing']])),
                       'n_params': int(scs[0]['timing'][0]['n_params']),
                       'checkpoint_bytes': int(scs[0]['timing'][0]['checkpoint_bytes'])}}
    pp = {}
    for p in scs[0]['per_patient']:
        rows = [s['per_patient'][p] for s in scs]
        pp[p] = {'support': rows[0]['support'],
                 'recall': {c: (None if rows[0]['recall'][c] is None else float(np.mean([r['recall'][c] for r in rows])))
                            for c in CLASSES},
                 'S_to_N': float(np.mean([r['S_to_N'] for r in rows])), 'N_to_S': float(np.mean([r['N_to_S'] for r in rows])),
                 'macro_f1': float(np.mean([r['macro_f1'] for r in rows]))}
    summ['per_patient'] = pp
    if 'permutation' in scs[0]:
        summ['permutation'] = {v: {k: _ms([s['permutation'][v][k] for s in scs]) for k in scs[0]['permutation'][v]}
                               for v in scs[0]['permutation']}
    if len(tags) > 1:  # seed ensemble: mean of the seeds' OOF probabilities (no fold model ever saw its patients)
        oofs = [np.load(out / f'oof_{t}.npz') for t in tags]
        avg = np.mean([o['scores'] for o in oofs], axis=0)
        ens = scorecard(oofs[0]['y'], avg.argmax(1), oofs[0]['subject'], oofs[0]['fold'])
        summ['seed_ensemble'] = {k: f(ens) for k, f in SCALARS.items()}
        summ['seed_ensemble']['fold_supported_macro_f1'] = [f['macro_f1_supported'] for f in ens['folds']]
    save_json(out / 'summary.json', summ)
    return summ


def compare(exp_id, ref_id):
    """Pre-registered gates 3-6 (phase4/PREREGISTRATION.md). Gates 1, 2, 7, 8 are checked by tests/engine/reload."""
    x, r = load_json(P4 / 'runs' / exp_id / 'summary.json'), load_json(P4 / 'runs' / ref_id / 'summary.json')
    xm, rm = x['metrics'], r['metrics']
    d = np.array(x['fold_supported_macro_f1']) - np.array(r['fold_supported_macro_f1'])
    xs, rs = xm['macro_f1_supported']['values'], rm['macro_f1_supported']['values']
    if len(xs) == len(rs):
        seeds_ok = sum(a >= b for a, b in zip(xs, rs))
    else:  # deterministic model vs seeded model: compare against each seed of the other
        seeds_ok = sum(np.mean(xs) >= b for b in rs) if len(xs) == 1 else sum(a >= np.mean(rs) for a in xs)
    n_seeds = max(len(xs), len(rs))
    drops = {c: xm[f'{c}_f1']['mean'] - rm[f'{c}_f1']['mean'] for c in ('N', 'S', 'V')}
    gates = {
        'G3_paired_macro_f1': bool(d.mean() >= 0.010 and (d > 0).sum() >= 4),
        'G4_seed_consistency': bool(seeds_ok >= min(2, n_seeds)),
        'G5_S_protection': bool(xm['S_recall']['mean'] >= rm['S_recall']['mean'] - 0.01
                                and xm['N_to_S_rate']['mean'] <= rm['N_to_S_rate']['mean'] + 0.005),
        'G6_no_blocking_regression': bool(drops['S'] > -0.05 and drops['V'] > -0.05),
    }
    s_recovery = bool(xm['S_recall']['mean'] - rm['S_recall']['mean'] >= 0.05
                      and xm['macro_f1_supported']['mean'] >= rm['macro_f1_supported']['mean'] - 0.005
                      and xm['N_to_S_rate']['mean'] <= rm['N_to_S_rate']['mean'] + 0.005)
    changes = []
    for p, row in x['per_patient'].items():
        ref_row = r['per_patient'][p]
        for c in ('N', 'S', 'V'):
            if row['support'][c] >= 10 and row['recall'][c] is not None and ref_row['recall'][c] is not None:
                changes.append({'patient': p, 'class': c, 'support': row['support'][c], 'ref': ref_row['recall'][c],
                                'exp': row['recall'][c], 'delta': row['recall'][c] - ref_row['recall'][c]})
    changes.sort(key=lambda z: z['delta'])
    res = {'experiment': exp_id, 'reference': ref_id,
           'paired_delta_supported_macro_f1': {'mean': float(d.mean()), 'per_fold': d.tolist(), 'folds_better': int((d > 0).sum())},
           'seeds_not_worse': int(seeds_ok), 'n_seeds': n_seeds,
           'delta': {k: xm[k]['mean'] - rm[k]['mean'] for k in
                     ('macro_f1_5class', 'macro_f1_supported', 'balanced_accuracy_supported', 'S_recall', 'S_precision', 'S_f1',
                      'N_to_S_rate', 'N_false_positive_rate', 'V_f1', 'N_f1', 'F_recall_other')},
           'per_class_f1_change': drops, 'gates': gates, 'promotable': all(gates.values()), 's_recovery': s_recovery,
           'largest_patient_losses': changes[:5], 'largest_patient_gains': changes[::-1][:5]}
    save_json(P4 / 'runs' / exp_id / f'compare_vs_{ref_id}.json', res)
    return res


LB_KEYS = ('macro_f1_5class', 'macro_f1_supported', 'balanced_accuracy_5class', 'balanced_accuracy_supported', 'S_precision',
           'S_recall', 'S_f1', 'S_to_N', 'N_to_S_rate', 'N_false_positive_rate', 'N_f1', 'V_f1', 'F_recall_208', 'F_recall_other',
           'Q_correct')


def leaderboard(exp_ids, refs, path):
    rows = []
    for e in exp_ids:
        p = P4 / 'runs' / e / 'summary.json'
        if not p.exists():
            continue
        s = load_json(p)
        cfg = load_json(P4 / 'runs' / e / 'config.json')
        m = s['metrics']
        model = cfg['model']['type'] + ('/' + cfg['model'].get('arch', 'compact') if cfg['model']['type'] == 'cnn' else '')
        row = {'experiment': e, 'cycle': s.get('cycle'), 'parent': s.get('parent'), 'model': model,
               'inputs': '+'.join(cfg['inputs']['channels'] + cfg['inputs']['side_blocks']),
               'window_ms': f"-{round(cfg['data']['pre_samples'] / 0.36)}/+{round(cfg['data']['post_samples'] / 0.36)}",
               'filter': cfg['data']['filter'], 'loss': f"focal{cfg['training'].get('focal_gamma')}" if cfg['training'].get('focal_gamma') else 'weighted_ce',
               'patient_balance_alpha': cfg['training'].get('patient_balance_alpha', 0),
               'causal_inputs': s['flags']['causal_inputs'], 'future_information': s['flags']['future_information'],
               'morphology_history': s['flags']['morphology_history'], 'rr_history': s['flags']['rr_history'], 'runs': len(s['runs'])}
        for k in LB_KEYS:
            row[k] = round(m[k]['mean'], 4)
            row[k + '_sd'] = round(m[k]['sd'], 4)
        if 'seed_ensemble' in s:
            row['ensemble_macro_f1_supported'] = round(s['seed_ensemble']['macro_f1_supported'], 4)
            row['ensemble_S_recall'] = round(s['seed_ensemble']['S_recall'], 4)
            row['ensemble_N_to_S_rate'] = round(s['seed_ensemble']['N_to_S_rate'], 4)
        row.update({'train_s_per_fold': round(s['timing']['train_s_per_fold'], 1),
                    'infer_ms_per_beat': round(s['timing']['infer_ms_per_beat'], 4),
                    'n_params': s['timing']['n_params'], 'checkpoint_bytes': s['timing']['checkpoint_bytes']})
        for ref in refs:
            cp = P4 / 'runs' / e / f'compare_vs_{ref}.json'
            if cp.exists() and e != ref:
                c = load_json(cp)
                row[f'vs_{ref}_paired_delta'] = round(c['paired_delta_supported_macro_f1']['mean'], 4)
                row[f'vs_{ref}_folds_better'] = c['paired_delta_supported_macro_f1']['folds_better']
                row[f'vs_{ref}_dS_recall'] = round(c['delta']['S_recall'], 4)
                row[f'vs_{ref}_promotable'] = c['promotable']
                row[f'vs_{ref}_s_recovery'] = c['s_recovery']
        row['hypothesis'] = s.get('hypothesis', '')
        rows.append(row)
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(path, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    return rows
