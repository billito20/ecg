"""Phase 9 shared code: SVDB loading at 360 Hz, AAMI mapping, metrics, record-cluster bootstrap. Read-only use of the
project modules in E:\\ecg\\src (never modified)."""
import json
import sys
from pathlib import Path

import numpy as np

PHASE9 = Path(__file__).resolve().parents[1]
ROOT = PHASE9.parent
sys.path.insert(0, str(ROOT / 'src'))

from scipy import signal  # noqa: E402

from ecgml.labels import LabelMap  # noqa: E402

SVDB = PHASE9 / 'data' / 'svdb'
FS_IN, FS = 128, 360
UP, DOWN = 45, 16                     # 360 / 128 = 45 / 16 exactly
CLASSES = ['N', 'S', 'V', 'F', 'Q']
BOOT_SEED, B = 20261118, 20000


def records():
    return (SVDB / 'RECORDS').read_text().split()


def resample(x):
    """128 Hz -> 360 Hz, polyphase FIR (Kaiser), linear phase, zero net delay."""
    return signal.resample_poly(np.asarray(x, dtype=np.float64), UP, DOWN)


def to360(samples):
    return np.rint(np.asarray(samples, dtype=np.float64) * UP / DOWN).astype(np.int64)


def load(record, channel=0):
    """Resampled signal (mV, 360 Hz) of one channel + reference beats (360-Hz positions, symbols, AAMI index or -1)."""
    import wfdb
    rec = wfdb.rdrecord(str(SVDB / record))
    assert rec.fs == FS_IN and rec.units[channel] == 'mV'
    x = rec.p_signal[:, channel]
    if not np.isfinite(x).all():
        idx = np.arange(len(x))
        x = np.interp(idx, idx[np.isfinite(x)], x[np.isfinite(x)])
    ann = wfdb.rdann(str(SVDB / record), 'atr')
    lm = LabelMap()
    sym = np.asarray(ann.symbol)
    is_beat = np.array([lm.is_beat(s) for s in sym], dtype=bool)
    cls = np.array([lm.index(s) if b else -1 for s, b in zip(sym, is_beat)])
    return resample(x), to360(ann.sample[is_beat]), sym[is_beat], cls[is_beat], {'symbols_all': sym, 'samples_all_128': np.asarray(ann.sample)}


# ----------------------------------------------------------------------------- metrics
def confusion6(y, pred, n=5):
    """y in 0..4; pred in 0..4, or -1 / 5 = missed or abstained (column 5). Kept in support, never a prediction."""
    p = np.where((pred < 0) | (pred > 4), 5, pred)
    cm = np.zeros((n, 6), dtype=np.int64)
    np.add.at(cm, (np.asarray(y, int), p.astype(int)), 1)
    return cm


def metrics(cm, extra_alarms=0, hours=None, min_support=50):
    """Metrics from a 5x6 confusion matrix. A class with no reference beats is 'not evaluable' (None), never correct.
    Supported = classes with >= min_support reference beats (same rule as Phases 2-8)."""
    cm = np.asarray(cm, dtype=float)
    tp = np.diag(cm[:, :5])
    sup, pred = cm.sum(1), cm[:, :5].sum(0)
    out = {'support': dict(zip(CLASSES, sup.astype(int).tolist())), 'predicted': dict(zip(CLASSES, pred.astype(int).tolist()))}
    f1, rec, prec = {}, {}, {}
    for i, c in enumerate(CLASSES):
        rec[c] = None if sup[i] == 0 else float(tp[i] / sup[i])
        prec[c] = None if pred[i] == 0 else float(tp[i] / pred[i])
        f1[c] = None if sup[i] == 0 else float(2 * tp[i] / (sup[i] + pred[i]))
    out.update({'recall': rec, 'precision': prec, 'f1': f1})
    nsv = [f1[c] for c in 'NSV' if f1[c] is not None]
    out['macro_f1_NSV'] = float(np.mean(nsv)) if len(nsv) == 3 else None
    supported = [c for c in 'NSVF' if sup[CLASSES.index(c)] >= min_support]
    out['supported_classes'] = supported
    out['supported_macro_f1'] = float(np.mean([f1[c] for c in supported])) if supported else None
    out['accuracy'] = float(tp.sum() / cm.sum()) if cm.sum() else None
    present = [c for c in CLASSES if sup[CLASSES.index(c)] > 0]
    out['balanced_accuracy'] = float(np.mean([rec[c] for c in present])) if present else None
    out['weighted_f1'] = float(sum(f1[c] * sup[CLASSES.index(c)] for c in present) / sup[[CLASSES.index(c) for c in present]].sum()) if present else None
    nN = sup[0]
    out['N_to_S'], out['N_to_V'], out['N_to_F'] = [float(cm[0, k] / nN) if nN else None for k in (1, 2, 3)]
    out['answered'] = float(1 - cm[:, 5].sum() / cm.sum()) if cm.sum() else None
    if hours:
        out['false_alarms_per_hour'] = float((cm[0, 1:5].sum() + extra_alarms) / hours)
    return out


def bootstrap(per_record_cm, per_record_alarms, per_record_hours, keys, seed=BOOT_SEED, b=B):
    """Record-cluster bootstrap: resample records with replacement, keep all their beats, recompute pooled metrics."""
    rng = np.random.default_rng(seed)
    n = len(per_record_cm)
    W = rng.multinomial(n, np.full(n, 1 / n), size=b).astype(float)
    C = (W @ np.asarray(per_record_cm, float).reshape(n, -1)).reshape(b, 5, 6)
    alarms, hours = W @ np.asarray(per_record_alarms, float), W @ np.asarray(per_record_hours, float)
    vals = {k: [] for k in keys}
    for i in range(b):
        m = metrics(C[i], alarms[i], hours[i])
        for k in keys:
            v = m
            for part in k.split('.'):
                v = v[part] if v is not None else None
            vals[k].append(np.nan if v is None else v)
    out = {}
    for k, v in vals.items():
        v = np.asarray(v, float)
        ok = np.isfinite(v)
        out[k] = {'ci95': [float(np.quantile(v[ok], 0.025)), float(np.quantile(v[ok], 0.975))] if ok.any() else None,
                  'valid_replicates': int(ok.sum()), 'replicates': b, 'seed': seed}
    return out


def save_json(path, obj):
    Path(path).write_text(json.dumps(obj, indent=1, default=lambda o: o.item() if hasattr(o, 'item') else str(o)), encoding='utf-8')
