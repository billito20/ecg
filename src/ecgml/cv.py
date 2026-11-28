"""Patient-grouped cross-validation on the development subjects (train + validation partitions only)."""
import math

import numpy as np

from .common import DATA, load_config, load_json, subject_id
from .metrics import evaluate
from .reporting import load_partition

MINORITY = ('S', 'V', 'F')


def development_data():
    """Train + validation beats with subject IDs. Never touches the test partition."""
    parts = [load_partition('train'), load_partition('validation')]
    data = {k: np.concatenate([p[k] for p in parts]) for k in ('windows_mv', 'timing', 'y', 'sample', 'symbol', 'record')}
    data['subject'] = np.array([subject_id(r) for r in data['record']])
    return data


def make_folds(data, k, classes):
    subjects = sorted(set(data['subject']))
    counts = {s: np.bincount(data['y'][data['subject'] == s], minlength=len(classes)) for s in subjects}
    totals = np.maximum(sum(counts.values()), 1)
    minority_idx = [classes.index(c) for c in MINORITY]
    order = sorted(subjects, key=lambda s: (-int(counts[s][minority_idx].sum()), s))
    cap = math.ceil(len(subjects) / k)
    folds = [[] for _ in range(k)]
    load = np.zeros((k, len(classes)))
    for s in order:
        open_folds = [f for f in range(k) if len(folds[f]) < cap]
        f = min(open_folds, key=lambda f: (len(folds[f]), (load[f] + counts[s] / totals)[minority_idx].sum(), f))
        folds[f].append(s)
        load[f] += counts[s] / totals
    return [sorted(f) for f in folds]


def subset(data, mask):
    return {k: v[mask] for k, v in data.items()}


def per_subject(y, pred, subjects, classes, min_class_support=10):
    rows = {}
    for s in sorted(set(subjects)):
        m = subjects == s
        e = evaluate(y[m], pred[m], classes)
        rows[s] = {'beats': int(m.sum()), 'accuracy': e['accuracy'], 'macro_f1': e['macro_f1'],
                   'support': {c: e['per_class'][c]['support'] for c in classes},
                   'recall': {c: e['per_class'][c]['recall'] for c in classes},
                   'precision': {c: e['per_class'][c]['precision'] for c in classes},
                   'f1': {c: e['per_class'][c]['f1'] for c in classes},
                   'predicted': {c: e['per_class'][c]['predicted'] for c in classes}}
    spread = {}
    for c in classes:
        vals = [r['recall'][c] for r in rows.values() if r['support'][c] >= min_class_support]
        spread[c] = ({'subjects_with_support>=%d' % min_class_support: len(vals), 'min': float(np.min(vals)),
                      'q25': float(np.percentile(vals, 25)), 'median': float(np.median(vals)),
                      'q75': float(np.percentile(vals, 75)), 'max': float(np.max(vals))}
                     if vals else {'subjects_with_support>=%d' % min_class_support: 0})
    return rows, spread


def fold_manifest():
    return load_json(DATA / 'splits' / 'cv_folds.json')


def cv_config():
    return load_config('cv')
