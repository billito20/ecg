"""Phase-4 experiment engine (development patients only).

An experiment = one JSON config in phase4/configs/<ID>.json (merged over phase4/configs/_defaults.json).
Data variants are cached in phase4/data/<data_id>/ (data_id = hash of the data specification).
Runs are written to phase4/runs/<ID>/ (per-seed OOF predictions, metrics, per-patient tables, checkpoints, logs).
The MIT-BIH test partition and INCART are never read here.
"""
import copy
import hashlib
import json
import time
from pathlib import Path

import numpy as np

from .common import DATA, ROOT, load_config, load_json, save_json, sha256, subject_id
from .features import AMPLITUDE_NAMES, baseline_feature_names, baseline_features, class_weights, side_feature_names, side_features, zscore
from .labels import LabelMap
from .metrics import evaluate
from .p4features import PR2_EXTRA_NAMES, RR2_NAMES, rr_v2, template_v2, template_v2_features
from .patient_relative import PR_NAMES, downsampled_difference, pr_features, running_templates
from .preprocess import bandpass, load_lead, repair_invalid, rr_timing
from .reporting import load_partition

P4 = Path(__import__('os').environ.get('ECG_EXP_ROOT', str(ROOT / 'phase4')))  # phase6 sets ECG_EXP_ROOT
CLASSES = ['N', 'S', 'V', 'F', 'Q']
TIMING_V1 = {'pre_rr', 'local_rr', 'avg_rr', 'pre_over_local', 'pre_over_avg', 'post_rr', 'post_over_local', 'post_over_pre'}


# ----------------------------------------------------------------------------- configuration
def deep_merge(base, over):
    out = copy.deepcopy(base)
    for k, v in over.items():
        out[k] = deep_merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else copy.deepcopy(v)
    return out


def load_experiment(exp_id):
    defaults = load_json(P4 / 'configs' / '_defaults.json')
    cfg = deep_merge(defaults, load_json(P4 / 'configs' / f'{exp_id}.json'))
    cfg['id'] = exp_id
    d = cfg['data']
    causal = d['filter'] == 'causal' and not d['use_post_rr']
    blocks = set(cfg['inputs']['side_blocks']) | set(cfg['inputs']['channels'])
    cfg['flags'] = {'causal_inputs': causal, 'future_information': not causal,
                    'rr_history': bool(blocks & {'timing_v1', 'rr_v2', 'pr_v2'}),
                    'morphology_history': bool(blocks & {'pr_v1', 'pr_v2', 'template_v1', 'template_v2'})}
    if cfg['model']['type'] == 'ensemble':  # flags follow the members
        mf = [load_experiment(m['experiment'])['flags'] for m in cfg['model']['members']]
        cfg['flags'] = {'causal_inputs': all(f['causal_inputs'] for f in mf),
                        'future_information': any(f['future_information'] for f in mf),
                        'rr_history': any(f['rr_history'] for f in mf),
                        'morphology_history': any(f['morphology_history'] for f in mf)}
    return cfg


def preprocess_for(d):
    pre = copy.deepcopy(load_config('preprocess'))
    pre['filter']['zero_phase'] = d['filter'] == 'zero_phase'
    if not pre['filter']['zero_phase']:
        pre['filter']['delay_compensation_samples'] = d['delay_compensation_samples']
    pre['window']['pre_samples'] = d['pre_samples']
    pre['window']['post_samples'] = d['post_samples']
    pre['rr']['use_post_rr'] = d['use_post_rr']
    return pre


def data_id(cfg):
    spec = {'data': cfg['data'], 'template_v1': cfg['template_v1'], 'template_v2': cfg['template_v2'], 'rr_v2': cfg['rr_v2'],
            'code': 'p4data-2'}
    if cfg.get('template_v3') is not None:  # Phase 6 only; absent for every Phase-4 experiment (ids unchanged)
        spec['template_v3'] = cfg['template_v3']
    return hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()[:12]


# ----------------------------------------------------------------------------- data
def _windows(filtered, centers, pre, post, delay, keep_range):
    """Beat windows; rows outside the record are NaN unless the beat is in keep_range (then edge-padded)."""
    c = np.asarray(centers, dtype=np.int64) + delay
    inside = (c - pre >= 0) & (c + post <= len(filtered))
    pad = pre + post + abs(delay)
    fp = np.pad(filtered, (pad, pad), mode='edge')
    w = fp[(c + pad)[:, None] + np.arange(-pre, post)].astype(np.float32)
    padded = ~inside & keep_range
    w[~inside & ~keep_range] = np.nan
    return w, padded


def extract_record(record, cfg, pre, labels):
    raw, samples, symbols = load_lead(record, pre)
    repaired, _ = repair_invalid(raw)
    filtered = bandpass(repaired, pre)
    is_beat = np.array([labels.is_beat(s) for s in symbols], dtype=bool)
    bs = samples[is_beat]
    sym = np.asarray(symbols)[is_beat]
    timing64 = rr_timing(bs, pre)  # float64 for template gating, exactly as phase 3 (float32 flips boundary cases)
    timing = timing64.astype(np.float32)
    keep_range = (bs - 90 >= 0) & (bs + 166 <= len(filtered))  # original phase-1 beat range
    windows, padded = _windows(filtered, bs, pre['window']['pre_samples'], pre['window']['post_samples'],
                               int(pre['filter'].get('delay_compensation_samples', 0)), keep_range)
    t1, t1_ptp, t1_ready, t1_acc = running_templates(windows, timing64, cfg['template_v1'])
    rr2 = rr_v2(bs, pre['fs'], cfg['rr_v2'])
    t2, t2_ptp, t2_valid, t2_acc, t2_extra = template_v2(windows, rr2, timing64[:, 0], cfg['template_v2'])
    out = {'sample': bs, 'symbol': sym, 'windows_mv': windows, 'timing': timing, 'padded': padded,
           'template_z': t1, 'template_ptp_mv': t1_ptp, 'template_ready': t1_ready, 'template_accepted': t1_acc,
           'rr2': rr2, 't2_z': t2, 't2_ptp': t2_ptp, 't2_valid': t2_valid, 't2_accepted': t2_acc, 't2_extra': t2_extra}
    if cfg.get('template_v3') is not None:
        from .p6template import template_v3
        t3, t3_ptp, t3_valid, t3_acc, t3_extra, t3_stats = template_v3(windows, rr2, timing64[:, 0], cfg['template_v3'],
                                                                         pre['window']['pre_samples'], pre['fs'])
        out.update(t3_z=t3, t3_ptp=t3_ptp, t3_valid=t3_valid, t3_accepted=t3_acc, t3_extra=t3_extra)
        out['_t3_stats'] = t3_stats
    if not pre['rr']['use_post_rr']:
        timing[:, 1] = 0.0  # next-beat information removed from stored inputs
    return out


def build_data(cfg, force=False):
    did = data_id(cfg)
    out_dir = P4 / 'data' / did
    path = out_dir / 'development.npz'
    if path.exists() and not force:
        return did
    pre = preprocess_for(cfg['data'])
    labels = LabelMap()
    manifest = load_json(DATA / 'splits' / 'split_manifest.json')['partitions']
    chunks, audit = [], {}
    for part in ('train', 'validation'):
        orig = load_partition(part)
        for record in manifest[part]['records']:
            m = orig['record'] == record
            want = orig['sample'][m]
            ex = extract_record(record, cfg, pre, labels)
            idx = np.searchsorted(ex['sample'], want)
            assert np.array_equal(ex['sample'][idx], want), record
            t3_stats = ex.pop('_t3_stats', None)
            sel = {k: v[idx] for k, v in ex.items()}
            y = np.array([labels.index(s) for s in sel['symbol']], dtype=np.int8)
            assert np.array_equal(y, orig['y'][m]) and np.isfinite(sel['windows_mv']).all(), record
            sel.update(y=y, record=np.full(len(y), record), subject=np.full(len(y), subject_id(record)))
            chunks.append(sel)
            cls = np.array([labels.classes[labels.index(s)] for s in ex['symbol']])
            audit[record] = {'beats': int(len(cls)), 'padded_beats_in_set': int(sel['padded'].sum()),
                             'v1_accepted': {c: int((ex['template_accepted'] & (cls == c)).sum()) for c in CLASSES},
                             'v2_accepted': {c: int((ex['t2_accepted'] & (cls == c)).sum()) for c in CLASSES},
                             'v2_valid_share': float(ex['t2_valid'].mean()),
                             'v2_first_valid_beat': int(np.argmax(ex['t2_valid'])) if ex['t2_valid'].any() else None,
                             'v2_integrity': integrity(ex['t2_valid'])}
            if 't3_valid' in ex:
                audit[record].update({'v3_accepted': {c: int((ex['t3_accepted'] & (cls == c)).sum()) for c in CLASSES},
                                      'v3_valid_share': float(ex['t3_valid'].mean()),
                                      'v3_first_valid_beat': int(np.argmax(ex['t3_valid'])) if ex['t3_valid'].any() else None,
                                      'v3_integrity': integrity(ex['t3_valid']), 'v3_stats': t3_stats})
    data = {k: np.concatenate([c[k] for c in chunks]) for k in chunks[0]}
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **data)
    save_json(out_dir / 'spec.json', {'data_id': did, 'data': cfg['data'], 'template_v1': cfg['template_v1'],
                                      'template_v2': cfg['template_v2'], 'rr_v2': cfg['rr_v2'], 'preprocess': pre,
                                      'npz_sha256': sha256(path)})
    save_json(out_dir / 'template_audit.json', template_audit(audit))
    return did


def integrity(valid):
    """Initialisation and recovery behaviour of a template-validity sequence (label-free)."""
    v = np.asarray(valid, dtype=bool)
    if not v.any():
        return {'never_valid': True, 'first_valid_beat': None, 'invalid_stretches_after_start': 0,
                'median_recovery_beats': None, 'max_recovery_beats': None}
    first = int(np.argmax(v))
    rest = v[first:]
    stretches, run = [], 0
    for x in rest:
        if not x:
            run += 1
        elif run:
            stretches.append(run)
            run = 0
    if run:
        stretches.append(run)
    return {'never_valid': False, 'first_valid_beat': first, 'invalid_stretches_after_start': len(stretches),
            'median_recovery_beats': float(np.median(stretches)) if stretches else 0.0,
            'max_recovery_beats': int(max(stretches)) if stretches else 0}


def template_audit(audit):
    """Labels used ONLY here, after the fact, to measure template contamination."""
    out = {'records': audit}
    for v in ('v1', 'v2') + (('v3',) if any('v3_accepted' in a for a in audit.values()) else ()):
        tot = {c: sum(r[f'{v}_accepted'][c] for r in audit.values()) for c in CLASSES}
        n = sum(tot.values())
        out[f'{v}_abnormal_share'] = (n - tot['N']) / n if n else None
        out[f'{v}_accepted_by_class'] = tot
        out[f'{v}_per_record_abnormal_share'] = {r: (sum(a[f'{v}_accepted'].values()) - a[f'{v}_accepted']['N'])
                                                 / max(sum(a[f'{v}_accepted'].values()), 1) for r, a in audit.items()}
    return out


def load_data(did):
    with np.load(P4 / 'data' / did / 'development.npz', allow_pickle=False) as f:
        data = {k: f[k] for k in f.files}
    return data, load_json(P4 / 'data' / did / 'spec.json')['preprocess']


# ----------------------------------------------------------------------------- inputs
def block_names(block, use_post):
    names = side_feature_names(use_post)
    return {'timing_v1': [n for n in names if n not in AMPLITUDE_NAMES], 'amplitude': list(AMPLITUDE_NAMES),
            'pr_v1': list(PR_NAMES), 'rr_v2': list(RR2_NAMES), 'pr_v2': list(PR_NAMES) + list(PR2_EXTRA_NAMES),
            'pr_v3': [f'v3_{n}' for n in list(PR_NAMES) + list(PR2_EXTRA_NAMES)], 'tpl_conf': ['v3_confidence'],
            'abs_qrs': list(baseline_feature_names(32, use_post)[-10:])}[block]


def is_timing_name(n):
    return n in TIMING_V1 or n in RR2_NAMES or n == 'pr2_rr_over_template_rr'


def side_block(d, block, pre):
    p0, use_post, fs = pre['window']['pre_samples'], pre['rr']['use_post_rr'], pre['fs']
    if block in ('timing_v1', 'amplitude'):
        s = side_features(d['windows_mv'], d['timing'], p0, use_post)
        return s[:, :-2] if block == 'timing_v1' else s[:, -2:]
    if block == 'pr_v1':
        return pr_features(d['windows_mv'], d['template_z'], d['template_ptp_mv'], d['template_ready'], fs, p0)
    if block == 'rr_v2':
        return d['rr2'].astype(np.float32)
    if block == 'pr_v2':
        return template_v2_features(d['windows_mv'], d['t2_z'], d['t2_ptp'], d['t2_valid'], d['t2_extra'], fs, p0)
    if block == 'pr_v3':
        return template_v2_features(d['windows_mv'], d['t3_z'], d['t3_ptp'], d['t3_valid'], d['t3_extra'][:, :4], fs, p0)
    if block == 'tpl_conf':
        return d['t3_extra'][:, 4:5].astype(np.float32)
    if block == 'abs_qrs':  # absolute QRS/T summary of the z-scored beat (no full absolute waveform)
        return baseline_features(d['windows_mv'], d['timing'], fs, p0, use_post, 32)[:, -10:]
    raise ValueError(block)


class P4Inputs:
    """Side-feature blocks (standardised on training beats only) + waveform channels."""

    def __init__(self, train, pre, inputs_cfg):
        self.pre = pre
        self.blocks = inputs_cfg['side_blocks']
        self.channels = inputs_cfg['channels']
        self.names = [n for b in self.blocks for n in block_names(b, pre['rr']['use_post_rr'])]
        self.columns = list(range(len(self.names)))
        self.use_waveform = True
        side = self._side(train)
        self.mean, self.std = side.mean(0), side.std(0) + 1e-6

    def _side(self, d):
        return np.ascontiguousarray(np.concatenate([side_block(d, b, self.pre) for b in self.blocks], axis=1))

    def tensors(self, d, timing_perm=None, waveform_perm=None):
        import torch
        side = (self._side(d) - self.mean) / self.std
        z = zscore(d['windows_mv'])
        source = {'beat': lambda: z, 'template_v1': lambda: d['template_z'], 'template_v2': lambda: d['t2_z'],
                  'diff_v2': lambda: z - d['t2_z'], 'diff_v3': lambda: z - d['t3_z'],
                  'diff_v3_conf': lambda: (z - d['t3_z']) * d['t3_extra'][:, 4:5]}  # deviation from the patient's own (earlier-beats) template
        chans = [source[c]() for c in self.channels]
        beats = chans[0] if len(chans) == 1 else np.stack(chans, axis=1)
        timing_idx = [i for i, n in enumerate(self.names) if is_timing_name(n)]
        wave_idx = [i for i, n in enumerate(self.names) if not is_timing_name(n)]
        if timing_perm is not None:
            side[:, timing_idx] = side[timing_perm][:, timing_idx]
        if waveform_perm is not None:
            beats = beats[waveform_perm]
            side[:, wave_idx] = side[waveform_perm][:, wave_idx]
        f = lambda a: torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32))  # noqa: E731
        return f(beats), f(side)


def logreg_features(d, pre, cfg):
    """Phase-1/3-compatible baseline features (+ pr_v1 block as in phase 3) + any extra blocks."""
    p0, use_post = pre['window']['pre_samples'], pre['rr']['use_post_rr']
    blocks = cfg['inputs']['side_blocks']
    parts = [baseline_features(d['windows_mv'], d['timing'], pre['fs'], p0, use_post, cfg['model']['morphology_points'])]
    names = list(baseline_feature_names(cfg['model']['morphology_points'], use_post))
    if cfg['model'].get('relative_only'):  # keep RR timing; drop absolute morphology and mV amplitude features
        keep = [i for i, n in enumerate(names) if is_timing_name(n)]
        parts, names = [parts[0][:, keep]], [names[i] for i in keep]
    if 'pr_v1' in blocks:
        parts += [pr_features(d['windows_mv'], d['template_z'], d['template_ptp_mv'], d['template_ready'], pre['fs'], p0),
                  downsampled_difference(d['windows_mv'], d['template_z'], 16)]
        names += list(PR_NAMES) + [f'pr_diff_{i}' for i in range(16)]
    for b in blocks:
        if b in ('rr_v2', 'pr_v2'):
            parts.append(side_block(d, b, pre))
            names += block_names(b, use_post)
    if 'pr_v2' in blocks:
        parts.append(downsampled_difference(d['windows_mv'], d['t2_z'], 16))
        names += [f'pr2_diff_{i}' for i in range(16)]
    return np.ascontiguousarray(np.concatenate(parts, axis=1)), names


# ----------------------------------------------------------------------------- weights
def patient_class_weights(subject, y, alpha):
    """Per-beat multiplier so that each (patient, class) group contributes ~ n_pc^(1-alpha) instead of n_pc,
    rescaled within each class so class totals (and therefore class weights) are unchanged."""
    m = np.ones(len(y), dtype=np.float64)
    if not alpha:
        return None
    keys = np.char.add(subject.astype(str), y.astype(str))
    _, inv, counts = np.unique(keys, return_inverse=True, return_counts=True)
    m = counts[inv].astype(float) ** (-alpha)
    for c in np.unique(y):
        sel = y == c
        m[sel] *= sel.sum() / m[sel].sum()
    return m.astype(np.float32)


def no_history(d):
    """Inputs as if the patient had no history: every template is replaced by the neutral 'not ready' state."""
    e = dict(d)
    z = zscore(d['windows_mv'])
    w = np.asarray(d['windows_mv'], dtype=np.float32)
    for pfx in ('t2', 't3'):
        if f'{pfx}_z' in d:
            e[f'{pfx}_z'] = z
            e[f'{pfx}_ptp'] = (w.max(1) - w.min(1)).astype(np.float32)
            e[f'{pfx}_valid'] = np.zeros(len(z), dtype=bool)
            x = np.zeros_like(d[f'{pfx}_extra'])
            x[:, 3] = 1.0
            e[f'{pfx}_extra'] = x
    e['template_z'] = z
    e['template_ptp_mv'] = (w.max(1) - w.min(1)).astype(np.float32)
    e['template_ready'] = np.zeros(len(z), dtype=bool)
    return e


def patient_share_cap_weights(subject, y, caps):
    """Per-beat multipliers so that no single patient carries more than caps[class] of a class's training weight
    (class total unchanged). Used to stop one patient (e.g. 208 for F) dominating a class."""
    m = np.ones(len(y), dtype=np.float64)
    for cname, cap in caps.items():
        c = CLASSES.index(cname)
        sel = y == c
        if sel.sum() == 0:
            continue
        pats, counts = np.unique(subject[sel], return_counts=True)
        share = counts / counts.sum()
        if len(pats) < 2 or share.max() <= cap:
            continue
        w = np.ones(len(pats))
        for _ in range(50):  # iterate: scale dominant patients down until every share <= cap
            eff = counts * w / (counts * w).sum()
            over = eff > cap + 1e-9
            if not over.any():
                break
            w[over] *= cap / eff[over]
        for p, wp in zip(pats, w):
            m[sel & (subject == p)] = wp
        m[sel] *= sel.sum() / m[sel].sum()
    return m.astype(np.float32)


# ----------------------------------------------------------------------------- scorecard
def scorecard(y, pred, subjects, folds_of=None):
    m = evaluate(y, pred, CLASSES)
    n_mask = y == 0
    s_mask = y == 1
    sc = {
        'macro_f1_5class': m['macro_f1'], 'balanced_accuracy_5class': m['balanced_accuracy'],
        'macro_f1_supported': m['macro_f1_supported_classes'], 'balanced_accuracy_supported': m['balanced_accuracy_supported_classes'],
        'accuracy': m['accuracy'],
        'per_class': {c: {k: m['per_class'][c][k] for k in ('support', 'predicted', 'precision', 'recall', 'f1')} for c in CLASSES},
        'confusion': m['confusion_matrix'],
        'S': {'precision': m['per_class']['S']['precision'], 'recall': m['per_class']['S']['recall'], 'f1': m['per_class']['S']['f1'],
              'S_to_N': int(((pred == 0) & s_mask).sum()), 'S_to_V': int(((pred == 2) & s_mask).sum())},
        'N_false_positive_rate': float((pred[n_mask] != 0).mean()), 'N_to_S_rate': float((pred[n_mask] == 1).mean()),
        'N_to_V_rate': float((pred[n_mask] == 2).mean()), 'N_to_F_rate': float((pred[n_mask] == 3).mean()),
        'F': {'recall_208': float((pred[(y == 3) & (subjects == 'subject_208')] == 3).mean()),
              'recall_other_patients': float((pred[(y == 3) & (subjects != 'subject_208')] == 3).mean()),
              'predicted': int((pred == 3).sum())},
        'Q': {'support': int((y == 4).sum()), 'correct': int(((pred == 4) & (y == 4)).sum()), 'predicted': int((pred == 4).sum())},
    }
    per_patient = {}
    for s in sorted(set(subjects)):
        mm = subjects == s
        e = evaluate(y[mm], pred[mm], CLASSES)
        per_patient[s] = {'beats': int(mm.sum()), 'support': {c: e['per_class'][c]['support'] for c in CLASSES},
                          'recall': {c: e['per_class'][c]['recall'] for c in CLASSES},
                          'precision': {c: e['per_class'][c]['precision'] for c in CLASSES},
                          'f1': {c: e['per_class'][c]['f1'] for c in CLASSES},
                          'macro_f1': e['macro_f1'], 'N_to_S': int(((pred[mm] == 1) & (y[mm] == 0)).sum()),
                          'S_to_N': int(((pred[mm] == 0) & (y[mm] == 1)).sum())}
    sc['per_patient'] = per_patient
    if folds_of is not None:
        sc['folds'] = []
        for f in np.unique(folds_of):
            mm = folds_of == f
            e = evaluate(y[mm], pred[mm], CLASSES)
            sc['folds'].append({'fold': int(f), 'macro_f1_5class': e['macro_f1'], 'macro_f1_supported': e['macro_f1_supported_classes'],
                                'balanced_accuracy_supported': e['balanced_accuracy_supported_classes'],
                                'S_recall': e['per_class']['S']['recall'], 'S_f1': e['per_class']['S']['f1'],
                                'N_to_S_rate': float((pred[mm][y[mm] == 0] == 1).mean())})
    return sc


def folds():
    return load_json(DATA / 'splits' / 'cv_folds.json')['folds']


def run_seed(cfg, seed, log=print):
    """Train/evaluate one seed over the 5 patient-grouped folds; save OOF scores, metrics and checkpoints."""
    import torch
    from .cnn import ResMSCNN
    from .training import cnn_scores, fit_cnn
    out = P4 / 'runs' / cfg['id']
    out.mkdir(parents=True, exist_ok=True)
    tag = 'lr' if cfg['model']['type'] == 'logreg' else f's{seed}'
    if (out / f'oof_{tag}.npz').exists():
        log(f"{cfg['id']} {tag}: already done")
        return
    did = build_data(cfg)
    data, pre = load_data(did)
    fl = folds()
    assert sorted(sum(fl, [])) == sorted(set(data['subject'])), 'fold subjects differ from development subjects'
    for i, a in enumerate(fl):
        for b in fl[i + 1:]:
            assert not set(a) & set(b), 'patient in two folds'
    n = len(data['y'])
    scores = np.zeros((n, 5))
    perm_scores = {'timing_permuted': np.zeros((n, 5)), 'waveform_permuted': np.zeros((n, 5)), 'no_history': np.zeros((n, 5))}
    fold_of = np.full(n, -1)
    timings = []
    ck = out / 'checkpoints'
    ck.mkdir(exist_ok=True)
    for k, held in enumerate(fl):
        te = np.isin(data['subject'], held)
        tr = {kk: v[~te] for kk, v in data.items()}
        ho = {kk: v[te] for kk, v in data.items()}
        w = class_weights(tr['y'].astype(int), 5, cfg['training']['class_weight_cap'])
        if cfg['training'].get('f_weight') is not None:
            w[3] = cfg['training']['f_weight']
        rng = np.random.default_rng(1000 + k)
        tp, wp = rng.permutation(len(ho['y'])), rng.permutation(len(ho['y']))
        t0 = time.time()
        if cfg['model']['type'] == 'logreg':
            from sklearn.linear_model import LogisticRegression
            from sklearn.pipeline import make_pipeline
            from sklearn.preprocessing import StandardScaler
            import joblib
            x_tr, names = logreg_features(tr, pre, cfg)
            model = make_pipeline(StandardScaler(), LogisticRegression(C=cfg['model']['C'], max_iter=3000, random_state=42,
                                                                        class_weight={i: float(v) for i, v in enumerate(w) if v > 0}))
            model.fit(x_tr, tr['y'].astype(int))
            train_s = time.time() - t0
            t1 = time.time()
            x_ho, _ = logreg_features(ho, pre, cfg)
            proba = model.predict_proba(x_ho)
            infer_s = time.time() - t1
            scores[np.flatnonzero(te)[:, None], model.classes_[None, :]] = proba
            joblib.dump(model, ck / f'{tag}_fold{k + 1}.joblib')
            n_params = int(sum(est.coef_.size + est.intercept_.size for est in [model[-1]]))
            size = (ck / f'{tag}_fold{k + 1}.joblib').stat().st_size
            meta = {'feature_names': names}
        else:
            ccfg = copy.deepcopy(load_config('cnn'))
            ccfg['threads'], ccfg['device'] = cfg['training']['threads'], cfg['training']['device']
            for key in ('learning_rate', 'weight_decay', 'batch_size'):
                ccfg[key] = cfg['training'][key]
            ccfg['augmentation'] = deep_merge(ccfg['augmentation'], cfg['training'].get('augmentation', {}))
            if ccfg['augmentation'].get('time_stretch'):
                ccfg['augmentation']['time_stretch_centre'] = pre['window']['pre_samples']  # pivot on the beat
            inputs = None
            if not cfg['inputs'].get('legacy_phase3'):
                inputs = P4Inputs(tr, pre, cfg['inputs'])
            arch = cfg['model'].get('arch', 'compact')
            factory = None
            if arch == 'resms':
                n_ch = len(cfg['inputs']['channels'])
                factory = lambda n_side: ResMSCNN(n_side, 5, in_channels=n_ch, **cfg['model'].get('resms', {}))  # noqa: E731
            sw = patient_class_weights(tr['subject'], tr['y'], cfg['training'].get('patient_balance_alpha', 0))
            if cfg['training'].get('class_patient_cap'):
                cap = patient_share_cap_weights(tr['subject'], tr['y'], cfg['training']['class_patient_cap'])
                sw = cap if sw is None else sw * cap
            fit = fit_cnn(tr, ccfg, pre, CLASSES, w, mode='waveform+rr', max_epochs=cfg['training']['epochs'], monitor=ho,
                          seed=seed, log=log, patient_relative=bool(cfg['inputs'].get('legacy_phase3') and
                                                                    'template_v1' in cfg['inputs']['channels']),
                          inputs=inputs, model_factory=factory, focal_gamma=cfg['training'].get('focal_gamma', 0.0),
                          sample_weights=sw)
            train_s = time.time() - t0
            t1 = time.time()
            scores[te] = cnn_scores(fit, ho)
            infer_s = time.time() - t1
            for v, (a, b) in (('timing_permuted', (tp, None)), ('waveform_permuted', (None, wp))):
                perm_scores[v][te] = cnn_scores(fit, ho, a, b)
            perm_scores['no_history'][te] = cnn_scores(fit, no_history(ho))
            torch.save(fit['model'].state_dict(), ck / f'{tag}_fold{k + 1}.pt')
            n_params, size = fit['n_params'], (ck / f'{tag}_fold{k + 1}.pt').stat().st_size
            meta = {'architecture': fit['arch'], 'input_names': fit['inputs'].names,
                    'side_mean': np.asarray(fit['inputs'].mean).tolist(), 'side_std': np.asarray(fit['inputs'].std).tolist(),
                    'device': fit['device'], 'history': fit['history']}
        save_json(ck / f'{tag}_fold{k + 1}.json', {'experiment': cfg['id'], 'seed': seed, 'fold': k + 1, 'held_out': held,
                                                    'data_id': did, 'config': cfg, **meta})
        fold_of[te] = k
        timings.append({'fold': k + 1, 'train_s': round(train_s, 2), 'infer_s': round(infer_s, 3),
                        'infer_ms_per_beat': 1000 * infer_s / te.sum(), 'n_params': int(n_params), 'checkpoint_bytes': int(size)})
        log(f"{cfg['id']} {tag} fold {k + 1}/5 done ({train_s:.0f} s)")
    y = data['y'].astype(int)
    pred = scores.argmax(1)
    sc = scorecard(y, pred, data['subject'], fold_of)
    if cfg['model']['type'] != 'logreg':
        sc['permutation'] = {v: {'macro_f1_supported': evaluate(y, s.argmax(1), CLASSES)['macro_f1_supported_classes'],
                                 'S_recall': evaluate(y, s.argmax(1), CLASSES)['per_class']['S']['recall'],
                                 'V_recall': evaluate(y, s.argmax(1), CLASSES)['per_class']['V']['recall']}
                             for v, s in perm_scores.items()}
        tv = data['t3_valid'] if 't3_valid' in data else data['t2_valid']  # performance by template state
        sc['by_template_state'] = {state: {'beats': int(m.sum()), **({'macro_f1_supported': evaluate(y[m], pred[m], CLASSES)['macro_f1_supported_classes'],
                                                                     'S_recall': evaluate(y[m], pred[m], CLASSES)['per_class']['S']['recall'],
                                                                     'V_recall': evaluate(y[m], pred[m], CLASSES)['per_class']['V']['recall']} if m.any() else {})}
                                   for state, m in (('valid', tv), ('invalid', ~tv))}
    sc['timing'] = timings
    np.savez_compressed(out / f'oof_{tag}.npz', scores=scores, y=y, fold=fold_of, subject=data['subject'],
                        record=data['record'], sample=data['sample'])
    save_json(out / f'metrics_{tag}.json', {'experiment': cfg['id'], 'seed': seed, 'data_id': did, 'scorecard': sc})
    save_json(out / 'config.json', cfg)
    log(f"{cfg['id']} {tag}: supported macro F1 {sc['macro_f1_supported']:.4f}, S recall {sc['S']['recall']:.3f}, "
        f"N->S {sc['N_to_S_rate']:.4f}")



# ----------------------------------------------------------------------------- combinations (from saved OOF predictions)
S_SCALE_GRID = (0.5, 0.67, 0.8, 1.0, 1.25, 1.5, 2.0, 3.0)


def _member_scores(exp_id, tag):
    out = P4 / 'runs' / exp_id
    cfg = load_json(out / 'config.json')
    t = 'lr' if cfg['model']['type'] == 'logreg' else tag
    with np.load(out / f'oof_{t}.npz') as f:
        return {k: f[k] for k in f.files}, load_json(out / f'metrics_{t}.json')['scorecard']['timing']


def cv_s_scale(scores, y, fold, n_to_s_margin=0.005):
    """Class-specific decision rule chosen WITHOUT the evaluated patients: for each fold, pick the S-score multiplier
    that maximises supported macro F1 on the other four folds' OOF predictions, subject to their N->S rate rising by at
    most n_to_s_margin; apply it to the held-out fold."""
    out = scores.copy()
    chosen = []
    for k in np.unique(fold):
        other = fold != k
        base = evaluate(y[other], scores[other].argmax(1), CLASSES)
        base_ns = float((scores[other][y[other] == 0].argmax(1) == 1).mean())
        best = (base['macro_f1_supported_classes'], 1.0)
        for a in S_SCALE_GRID:
            sc = scores[other].copy()
            sc[:, 1] *= a
            p = sc.argmax(1)
            ns = float((p[y[other] == 0] == 1).mean())
            f1 = evaluate(y[other], p, CLASSES)['macro_f1_supported_classes']
            if ns <= base_ns + n_to_s_margin and f1 > best[0] + 1e-9:
                best = (f1, a)
        out[fold == k, 1] *= best[1]
        chosen.append(best[1])
    return out, chosen


def run_ensemble(cfg, log=print):
    """Weighted average of members' OOF probabilities, per CNN seed (LR members are deterministic)."""
    out = P4 / 'runs' / cfg['id']
    out.mkdir(parents=True, exist_ok=True)
    members = cfg['model']['members']
    for seed in cfg['seeds']:
        tag = f's{seed}'
        parts = [(_member_scores(m['experiment'], tag), m['weight']) for m in members]
        ref = parts[0][0][0]
        for (d, _), _w in parts:
            assert np.array_equal(d['y'], ref['y']) and np.array_equal(d['subject'], ref['subject']) and np.array_equal(d['fold'], ref['fold'])
        scores = sum(w * d['scores'] for (d, _), w in parts) / sum(w for _, w in parts)
        extra = {}
        if cfg['model'].get('decision') == 'cv_s_scale':
            scores, chosen = cv_s_scale(scores, ref['y'], ref['fold'])
            extra['cv_s_scale_per_fold'] = chosen
        sc = scorecard(ref['y'], scores.argmax(1), ref['subject'], ref['fold'])
        sc['timing'] = [{'fold': k + 1, 'train_s': sum(t[k]['train_s'] for (_, t), _ in parts),
                         'infer_s': sum(t[k]['infer_s'] for (_, t), _ in parts),
                         'infer_ms_per_beat': sum(t[k]['infer_ms_per_beat'] for (_, t), _ in parts),
                         'n_params': sum(t[k]['n_params'] for (_, t), _ in parts),
                         'checkpoint_bytes': sum(t[k]['checkpoint_bytes'] for (_, t), _ in parts)} for k in range(5)]
        sc.update(extra)
        np.savez_compressed(out / f'oof_{tag}.npz', scores=scores, y=ref['y'], fold=ref['fold'], subject=ref['subject'],
                            record=ref['record'], sample=ref['sample'])
        save_json(out / f'metrics_{tag}.json', {'experiment': cfg['id'], 'seed': seed, 'members': members, 'scorecard': sc})
        log(f"{cfg['id']} {tag}: supported macro F1 {sc['macro_f1_supported']:.4f}, S recall {sc['S']['recall']:.3f}, "
            f"N->S {sc['N_to_S_rate']:.4f}" + (f", S scale per fold {extra['cv_s_scale_per_fold']}" if extra else ''))
    save_json(out / 'config.json', cfg)
