"""Phase 6.1 - independent evidence audit of Phase 6 (read-only: no training, no new models, no checkpoint changes).

Every number is recomputed from saved artefacts:
  out-of-fold predictions  phase6/runs/<ID>/oof_s<seed>.npz   (and phase4/runs, reports/cv for the context table)
  saved gate files         phase6/runs/<ID>/gates_vs_<REF>.json (only to check that the recomputation matches)
  template audits          phase6/data/<data_id>/template_audit.json and development.npz
Nothing under phase4/, phase5/ or phase6/ is written. INCART and the MIT-BIH test partition are never read.

Seed groups: selection = 42, 1, 2 (used to choose P6-T2); confirmation = 3, 4, 5 (fresh seeds; headline evidence);
pooled = all six (exploratory/secondary only).

    .venv-ml\\Scripts\\python.exe scripts\\phase6_1_audit.py
"""
import csv
import json
import sys
import time
from math import comb
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import _bootstrap  # noqa: E402,F401

OUT = ROOT / 'phase6_1'
REP, DAT, FIG = OUT / 'reports', OUT / 'data', OUT / 'reports' / 'figures'
P6, P4 = ROOT / 'phase6' / 'runs', ROOT / 'phase4' / 'runs'
CLASSES = ['N', 'S', 'V', 'F', 'Q']
N_, S_, V_, F_ = 0, 1, 2, 3
SEL, CONF = [42, 1, 2], [3, 4, 5]
ALL6 = SEL + CONF
GROUPS = {'selection': SEL, 'confirmation': CONF, 'pooled': ALL6}
B = 20000
BOOT_SEED = 20261118
RUN = {'R0': ('P6-R0', 'P6-R0R'), 'T2': ('P6-T2', 'P6-T2R'), 'C1': ('P6-C1', 'P6-C1R'), 'T1': ('P6-T1', None),
       'T3': ('P6-T3', None), 'T5': ('P6-T5', None), 'M1': ('P6-M1', None), 'F1': ('P6-F1', None)}
CHANGE = {'R0': 'none (E602 reproduction; reference)', 'T1': 'strict template admission', 'T2': 'quarantine template admission',
          'T3': 'multiple morphology clusters', 'T4': 'drift rollback', 'T5': 'confidence-weighted template',
          'M1': 'absolute QRS summary features', 'F1': 'F weight cap 50 %/patient', 'C1': 'quarantine + F weight cap'}
PREREG = {'R0': 'reference (pre-registered)', 'T1': 'pre-registered (method B)', 'T2': 'pre-registered (method C)',
          'T3': 'pre-registered (method D)', 'T4': 'pre-registered (method F)', 'T5': 'pre-registered (method E)',
          'M1': 'pre-registered (F investigation: absolute QRS summary)', 'F1': 'pre-registered (F investigation: patient-capped F weighting)',
          'C1': 'NOT pre-registered (post-hoc cycle-2 combination of the two promotable changes)'}
HEADLINE = []


def run_id(model, seed):
    sel_id, conf_id = RUN[model]
    return sel_id if seed in SEL else conf_id


def available(model, seeds):
    return all(run_id(model, s) is not None for s in seeds)


def H(key, value, seeds, baseline, definition, source):
    HEADLINE.append({'id': key, 'value': value, 'seed_group': next((g for g, s in GROUPS.items() if s == seeds), str(seeds)),
                     'seeds': '/'.join(map(str, seeds)) if isinstance(seeds, list) else seeds, 'baseline': baseline,
                     'definition': definition, 'source': source})


# ----------------------------------------------------------------------------- metrics from confusion matrices
def cm_stats(cm):
    """cm [..., 5, 5] (rows = reference, columns = prediction) -> per-class tp, support, predicted, F1, precision, recall.
    Conventions identical to ecgml.metrics.evaluate: F1 undefined (NaN) without support; F1 = 0 when tp = 0;
    precision undefined when never predicted. F1 = 2tp / (support + predicted) (= 2PR/(P+R))."""
    cm = np.asarray(cm, dtype=float)
    tp = np.diagonal(cm, axis1=-2, axis2=-1)
    sup, pred = cm.sum(-1), cm.sum(-2)
    with np.errstate(invalid='ignore', divide='ignore'):
        f1 = np.where(sup > 0, 2 * tp / (sup + pred), np.nan)
        prec = np.where(pred > 0, tp / pred, np.nan)
        rec = np.where(sup > 0, tp / sup, np.nan)
    return tp, sup, pred, f1, prec, rec


def macro(cm, rule='fixed'):
    """Supported macro F1. fixed: N, S, V, F (the classes with >= 50 beats in the full development set; NaN if any
    has no support); dynamic50: classes with >= 50 beats in this set (the engine's rule); NSV: N, S, V only."""
    _, sup, _, f1, _, _ = cm_stats(cm)
    if rule == 'fixed':
        ok = (sup[..., :4] > 0).all(-1)
        return np.where(ok, np.nan_to_num(f1[..., :4]).mean(-1), np.nan)
    if rule == 'NSV':
        return f1[..., :3].mean(-1)
    if rule == 'dynamic50':
        m = sup >= 50
        with np.errstate(invalid='ignore'):
            return np.where(m, f1, 0).sum(-1) / m.sum(-1)
    raise ValueError(rule)


def scalars(cm):
    """Pooled scalar metrics of one confusion matrix (5, 5)."""
    tp, sup, pred, f1, prec, rec = cm_stats(cm)
    return {'macro_f1_supported': float(macro(cm, 'dynamic50')), 'macro_f1_NSV': float(macro(cm, 'NSV')),
            'S_recall': rec[S_], 'S_precision': prec[S_], 'V_recall': rec[V_], 'V_precision': prec[V_],
            'F_precision': prec[F_], 'F_recall': rec[F_], 'N_recall': rec[N_], 'N_precision': prec[N_],
            'N_to_S_rate': cm[N_, S_] / sup[N_], 'N_to_V_rate': cm[N_, V_] / sup[N_], 'N_to_F_rate': cm[N_, F_] / sup[N_],
            'N_false_positive_rate': (sup[N_] - tp[N_]) / sup[N_],
            'N_f1': f1[N_], 'S_f1': f1[S_], 'V_f1': f1[V_], 'F_f1': f1[F_]}


# ----------------------------------------------------------------------------- loading
class Store:
    def __init__(self):
        o = np.load(P6 / 'P6-R0' / 'oof_s42.npz')
        self.y, self.subject, self.fold, self.record, self.sample = (o[k] for k in ('y', 'subject', 'fold', 'record', 'sample'))
        self.patients = sorted(set(self.subject.tolist()))
        self.pid = np.searchsorted(self.patients, self.subject)
        self.p_fold = np.array([int(np.unique(self.fold[self.pid == i])[0]) for i in range(len(self.patients))])
        self.p_records = {p: sorted(set(self.record[self.subject == p].tolist())) for p in self.patients}
        self.pred, self.cm, self.scores_sha = {}, {}, {}

    def check_aligned(self, o, what):
        for k, ref in (('y', self.y), ('subject', self.subject), ('fold', self.fold), ('record', self.record), ('sample', self.sample)):
            assert np.array_equal(o[k], ref), f'{what}: {k} not aligned'

    def label(self, model, seed):
        return run_id(model, seed)

    def patient_cm(self, pred):
        cm = np.zeros((len(self.patients), 5, 5), dtype=np.int64)
        np.add.at(cm, (self.pid, self.y.astype(int), pred.astype(int)), 1)
        return cm

    def load(self, model, seed):
        key = (model, seed)
        if key not in self.cm:
            o = np.load(P6 / run_id(model, seed) / f'oof_s{seed}.npz')
            self.check_aligned(o, f'{model} s{seed}')
            self.pred[key] = o['scores'].argmax(1)
            self.cm[key] = self.patient_cm(self.pred[key])
        return self.cm[key]

    def load_path(self, key, path, score_key='scores'):
        o = np.load(path)
        self.check_aligned(o, str(path))
        self.pred[key] = o[score_key].argmax(1)
        self.cm[key] = self.patient_cm(self.pred[key])
        return self.cm[key]


def fold_f1(st, cm):
    """Engine definition: supported macro F1 within each fold (classes with >= 50 beats in that fold)."""
    return [float(macro(cm[st.p_fold == k].sum(0), 'dynamic50')) for k in range(5)]


def per_seed_table(st, model, seeds):
    rows = []
    for s in seeds:
        cm = st.load(model, s)
        r = {'model': model, 'run': st.label(model, s), 'seed': s, **scalars(cm.sum(0))}
        for k, v in enumerate(fold_f1(st, cm)):
            r[f'fold{k + 1}_supported_macro_f1'] = v
        rows.append(r)
    return rows


def seed_mean(rows, key):
    v = np.array([r[key] for r in rows], dtype=float)
    return float(np.nanmean(v)), (float(np.nanstd(v, ddof=1)) if len(v) > 1 else 0.0)


# ----------------------------------------------------------------------------- gates (re-implementation, read-only)
def per_patient_recall(st, model, seeds):
    rec = []
    for s in seeds:
        cm = st.load(model, s)
        _, sup, _, _, _, r = cm_stats(cm)
        rec.append(r)
    return np.nanmean(np.array(rec), axis=0), cm_stats(st.load(model, seeds[0]))[1]


def gates(st, x, r, seeds_x, seeds_r=None):
    """Phase-6 gates G3-G8 exactly as scripts/phase6_compare.py + ecgml.p4report.compare (seed means of pooled
    metrics; fold means for G3; seed-averaged per-patient recall for G8)."""
    seeds_r = seeds_r or seeds_x
    xr, rr = per_seed_table(st, x, seeds_x), per_seed_table(st, r, seeds_r)
    m = lambda rows, k: seed_mean(rows, k)[0]  # noqa: E731
    fx = np.mean([[row[f'fold{k + 1}_supported_macro_f1'] for k in range(5)] for row in xr], axis=0)
    fr = np.mean([[row[f'fold{k + 1}_supported_macro_f1'] for k in range(5)] for row in rr], axis=0)
    d = fx - fr
    xs, rs = [row['macro_f1_supported'] for row in xr], [row['macro_f1_supported'] for row in rr]
    seeds_ok = sum(a >= b for a, b in zip(xs, rs))
    n_seeds = max(len(xs), len(rs))
    drops = {c: m(xr, f'{c}_f1') - m(rr, f'{c}_f1') for c in ('N', 'S', 'V')}
    px, sup = per_patient_recall(st, x, seeds_x)
    pr, _ = per_patient_recall(st, r, seeds_r)
    losses, worst = [], None
    for i, p in enumerate(st.patients):
        for c in (S_, V_):
            if sup[i, c] >= 10 and np.isfinite(px[i, c]) and np.isfinite(pr[i, c]):
                dd = px[i, c] - pr[i, c]
                if worst is None or dd < worst['delta']:
                    worst = {'patient': p, 'class': CLASSES[c], 'ref': pr[i, c], 'exp': px[i, c], 'delta': dd, 'support': int(sup[i, c])}
                if dd < -0.15:
                    losses.append({'patient': p, 'class': CLASSES[c], 'ref': pr[i, c], 'exp': px[i, c], 'delta': dd, 'support': int(sup[i, c])})
    vals = {k: (m(xr, k), m(rr, k)) for k in ('macro_f1_supported', 'S_recall', 'V_recall', 'N_to_S_rate', 'N_to_V_rate',
                                              'N_to_F_rate', 'F_precision', 'S_precision', 'V_precision', 'N_f1', 'S_f1', 'V_f1', 'F_f1')}
    g = {'G3_paired_macro_f1': bool(d.mean() >= 0.010 and (d > 0).sum() >= 4),
         'G4_seed_consistency': bool(seeds_ok >= min(2, n_seeds)),
         'G5_S_protection': bool(vals['S_recall'][0] >= vals['S_recall'][1] - 0.01 and vals['N_to_S_rate'][0] <= vals['N_to_S_rate'][1] + 0.005),
         'G6_V_protection': bool(vals['V_recall'][0] >= vals['V_recall'][1] - 0.01 and vals['N_to_V_rate'][0] <= vals['N_to_V_rate'][1] + 0.005),
         'G7_per_class_F1': bool(all(v > -0.05 for v in drops.values())),
         'G8_per_patient': bool(all(l_['delta'] >= -0.30 for l_ in losses))}
    return {'experiment': x, 'reference': r, 'seeds_x': seeds_x, 'seeds_r': seeds_r, 'fold_delta': d.tolist(),
            'fold_delta_mean': float(d.mean()), 'folds_better': int((d > 0).sum()), 'seeds_not_worse': int(seeds_ok),
            'n_seeds': n_seeds, 'per_seed_x': xs, 'per_seed_r': rs, 'values': vals, 'per_class_f1_change': drops,
            'patient_losses_over_0.15': losses, 'worst_patient_change': worst, 'gates': g, 'promotable': all(g.values())}


def check_against_saved(st):
    """The recomputed gates must reproduce every saved Phase-6 gate file exactly."""
    pairs = [('T1', 'R0', SEL), ('T2', 'R0', SEL), ('T3', 'R0', SEL), ('T5', 'R0', SEL), ('M1', 'R0', SEL), ('F1', 'R0', SEL),
             ('C1', 'R0', SEL), ('C1', 'T2', SEL), ('T2', 'R0', CONF), ('C1', 'R0', CONF), ('C1', 'T2', CONF)]
    out = []
    for x, r, seeds in pairs:
        mine = gates(st, x, r, seeds)
        saved = json.loads((P6 / run_id(x, seeds[0]) / f'gates_vs_{run_id(r, seeds[0])}.json').read_text(encoding='utf-8'))
        same_g = mine['gates'] == saved['gates']
        same_d = np.allclose(mine['fold_delta'], saved['paired_delta_supported_macro_f1']['per_fold'], atol=1e-12, rtol=0)
        same_v = abs(mine['values']['V_recall'][0] - mine['values']['V_recall'][1] - saved['delta']['V_recall']) < 1e-12
        same_nv = abs(mine['values']['N_to_V_rate'][0] - mine['values']['N_to_V_rate'][1] - saved['delta']['N_to_V_rate']) < 1e-12
        out.append({'comparison': f'{run_id(x, seeds[0])} vs {run_id(r, seeds[0])}', 'gates_identical': same_g,
                    'fold_deltas_identical': bool(same_d), 'V_deltas_identical': bool(same_v and same_nv)})
    return out


# ----------------------------------------------------------------------------- patient-cluster bootstrap
def resampled(cm_p, W):
    """cm_p (22, 5, 5) per-patient counts; W (B, 22) multinomial patient multiplicities -> (B, 5, 5)."""
    return (W @ cm_p.reshape(len(cm_p), 25).astype(float)).reshape(len(W), 5, 5)


def boot_metrics(C):
    tp, sup, pred, f1, prec, rec = cm_stats(C)
    with np.errstate(invalid='ignore', divide='ignore'):
        fixed_ok = (sup[:, :4] > 0).all(1)
        fixed = np.where(fixed_ok, np.where(sup[:, :4] > 0, f1[:, :4], 0).sum(1) / 4, np.nan)
        m50 = sup >= 50
        dyn = np.where(m50, np.nan_to_num(f1), 0).sum(1) / m50.sum(1)
        return {'fixed': fixed, 'dynamic50': dyn, 'NSV': f1[:, :3].mean(1), 'S_recall': rec[:, S_], 'V_recall': rec[:, V_],
                'N_to_S_rate': C[:, N_, S_] / sup[:, N_], 'N_to_V_rate': C[:, N_, V_] / sup[:, N_],
                'F_supported_dynamic': m50[:, F_], 'fixed_valid': fixed_ok}


def jackknife(cms_x, cms_r, rule):
    """Leave-one-patient-out paired difference (seed-averaged)."""
    n = len(cms_x[0])
    out = np.zeros(n)
    for i in range(n):
        keep = np.arange(n) != i
        out[i] = np.mean([macro(a[keep].sum(0), rule) - macro(b[keep].sum(0), rule) for a, b in zip(cms_x, cms_r)])
    return out


def bca(boot, obs, jack, alpha=0.05):
    from scipy.stats import norm
    b = boot[np.isfinite(boot)]
    z0 = norm.ppf(np.clip(np.mean(b < obs) + 0.5 * np.mean(b == obs), 1e-9, 1 - 1e-9))
    jm = jack.mean()
    num, den = ((jm - jack) ** 3).sum(), 6 * (((jm - jack) ** 2).sum()) ** 1.5
    a = num / den if den > 0 else 0.0
    lo_hi = []
    for q in (alpha / 2, 1 - alpha / 2):
        zq = norm.ppf(q)
        lo_hi.append(float(np.quantile(b, norm.cdf(z0 + (z0 + zq) / (1 - a * (z0 + zq))))))
    return lo_hi, float(z0), float(a)


def paired_bootstrap(st, x, r, seeds, W, label, seeds_r=None):
    seeds_r = seeds_r or seeds
    cx = [st.load(x, s) for s in seeds]
    cr = [st.load(r, s) for s in seeds_r]
    bx = [boot_metrics(resampled(c, W)) for c in cx]
    br = [boot_metrics(resampled(c, W)) for c in cr]
    res = {'label': label, 'experiment': x, 'reference': r, 'seeds': seeds, 'seeds_reference': seeds_r, 'B': len(W),
           'bootstrap_seed': BOOT_SEED, 'n_patients': len(st.patients), 'stats': {}}
    reps = {}
    for key in ('fixed', 'dynamic50', 'NSV', 'S_recall', 'V_recall', 'N_to_S_rate', 'N_to_V_rate'):
        vx = np.mean([b[key] for b in bx], axis=0)
        vr = np.mean([b[key] for b in br], axis=0)
        dlt = vx - vr
        valid = np.isfinite(dlt)
        obs_x = np.mean([scalar_metric(c.sum(0), key) for c in cx])
        obs_r = np.mean([scalar_metric(c.sum(0), key) for c in cr])
        obs = obs_x - obs_r
        dv = dlt[valid]
        if len(dv) < 2 or not np.isfinite(obs):  # statistic undefined (a required class absent in this subset)
            res['stats'][key] = {'observed_x': obs_x, 'observed_ref': obs_r, 'observed_delta': obs, 'valid_replicates': int(valid.sum()),
                                 'invalid_replicates': int((~valid).sum()), 'note': 'undefined: a required class has no beats'}
            reps[key] = dlt
            continue
        entry = {'observed_x': obs_x, 'observed_ref': obs_r, 'observed_delta': obs, 'valid_replicates': int(valid.sum()),
                 'invalid_replicates': int((~valid).sum()), 'mean': float(dv.mean()), 'median': float(np.median(dv)),
                 'sd': float(dv.std(ddof=1)), 'ci95_percentile': [float(np.quantile(dv, 0.025)), float(np.quantile(dv, 0.975))],
                 'share_delta_le_0': float(np.mean(dv <= 0))}
        if key in ('fixed', 'NSV', 'dynamic50'):
            jk = jackknife(cx, cr, key)
            (lo, hi), z0, a = bca(dlt, obs, jk)
            n = len(jk)
            se = float(np.sqrt((n - 1) / n * ((jk - jk.mean()) ** 2).sum()))
            from scipy.stats import t as tdist
            entry.update({'ci95_bca': [lo, hi], 'bca_z0': z0, 'bca_acceleration': a, 'jackknife_se': se,
                          'ci95_jackknife_t21': [obs - tdist.ppf(0.975, n - 1) * se, obs + tdist.ppf(0.975, n - 1) * se],
                          'leave_one_patient_out_delta': dict(zip(st.patients, jk.tolist()))})
            entry['x_ci95_percentile'] = [float(np.nanquantile(vx, 0.025)), float(np.nanquantile(vx, 0.975))]
            entry['ref_ci95_percentile'] = [float(np.nanquantile(vr, 0.025)), float(np.nanquantile(vr, 0.975))]
        if key == 'dynamic50':
            entry['share_replicates_F_supported'] = float(np.mean(bx[0]['F_supported_dynamic']))
        res['stats'][key] = entry
        reps[key] = dlt
    return res, reps


def scalar_metric(cm, key):
    if key in ('fixed', 'NSV', 'dynamic50'):
        return float(macro(cm, 'dynamic50' if key == 'dynamic50' else key))
    return float(scalars(cm)[key])


# ----------------------------------------------------------------------------- exact paired patient permutation test
def permutation_test(st, x, r, seeds, rule='fixed', chunk=1 << 18):
    """Exact sign-flip test over all 2^22 within-patient swaps of the two models' predictions (all seeds of a patient
    swapped together). Statistic: seed-averaged difference in supported macro F1 (rule). Tests the sharp null that,
    for every one of these 22 patients, the two models' predictions are exchangeable."""
    cx = [st.load(x, s).reshape(len(st.patients), 25).astype(np.float64) for s in seeds]
    cr = [st.load(r, s).reshape(len(st.patients), 25).astype(np.float64) for s in seeds]
    n = len(st.patients)
    D = [a - b for a, b in zip(cx, cr)]
    totx, totr = [a.sum(0) for a in cx], [b.sum(0) for b in cr]
    obs = float(np.mean([macro(tx.reshape(5, 5), rule) - macro(tr.reshape(5, 5), rule) for tx, tr in zip(totx, totr)]))
    total = 1 << n
    ge_abs = ge = 0
    shifts = np.arange(n, dtype=np.uint32)
    for start in range(0, total, chunk):
        ids = np.arange(start, min(start + chunk, total), dtype=np.uint32)
        bits = ((ids[:, None] >> shifts) & 1).astype(np.float64)
        stat = np.zeros(len(ids))
        for d_s, tx, tr in zip(D, totx, totr):
            shift = bits @ d_s
            A = (tr + shift).reshape(-1, 5, 5)
            Bm = (tx - shift).reshape(-1, 5, 5)
            stat += macro_vec(A, rule) - macro_vec(Bm, rule)
        stat /= len(seeds)
        ge_abs += int(np.sum(np.abs(stat) >= abs(obs) - 1e-12))
        ge += int(np.sum(stat >= obs - 1e-12))
    return {'experiment': x, 'reference': r, 'seeds': seeds, 'rule': rule, 'observed_delta': obs, 'assignments': total,
            'p_two_sided': ge_abs / total, 'p_one_sided_greater': ge / total}


def macro_vec(C, rule):
    tp = np.diagonal(C, axis1=-2, axis2=-1)
    sup, pred = C.sum(-1), C.sum(-2)
    with np.errstate(invalid='ignore', divide='ignore'):
        f1 = np.where(sup > 0, 2 * tp / np.maximum(sup + pred, 1e-300), np.nan)
    if rule == 'fixed':
        return f1[:, :4].mean(1)
    if rule == 'NSV':
        return f1[:, :3].mean(1)
    raise ValueError(rule)


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(p) - rank) * p[i]))
        adj[i] = running
    return adj


def bh(p):
    p = np.asarray(p, float)
    n = len(p)
    order = np.argsort(p)[::-1]
    adj = np.empty_like(p)
    running = 1.0
    for rank, i in enumerate(order):
        running = min(running, p[i] * n / (n - rank))
        adj[i] = running
    return adj


# ----------------------------------------------------------------------------- template integrity (data level)
def template_summary(data_id, v):
    a = json.loads((ROOT / 'phase6' / 'data' / data_id / 'template_audit.json').read_text(encoding='utf-8'))
    recs = a['records']
    acc = a[f'{v}_accepted_by_class']
    n_acc = sum(acc.values())
    beats = sum(r['beats'] for r in recs.values())
    valid_beats = sum(r[f'{v}_valid_share'] * r['beats'] for r in recs.values())
    integ = [r[f'{v}_integrity'] for r in recs.values()]
    per_rec = {r: {'admitted': sum(x[f'{v}_accepted'].values()), 'V': x[f'{v}_accepted']['V'], 'S': x[f'{v}_accepted']['S'],
                   'F': x[f'{v}_accepted']['F'], 'beats': x['beats'], 'valid_share': x[f'{v}_valid_share'],
                   'median_recovery_beats': x[f'{v}_integrity']['median_recovery_beats']} for r, x in recs.items()}
    return {'data_id': data_id, 'template': v, 'records': len(recs), 'annotated_beats_in_records': beats, 'admitted_beats': n_acc,
            'admitted_by_class': acc, 'abnormal_share': (n_acc - acc['N']) / n_acc, 'V_share': acc['V'] / n_acc,
            'S_share': acc['S'] / n_acc, 'F_share': acc['F'] / n_acc, 'valid_coverage': valid_beats / beats,
            'median_first_valid_beat': float(np.median([i['first_valid_beat'] for i in integ])),
            'invalid_stretches_after_start': int(sum(i['invalid_stretches_after_start'] for i in integ)),
            'median_of_record_median_recovery_beats': float(np.median([i['median_recovery_beats'] for i in integ])),
            'max_recovery_beats': int(max(i['max_recovery_beats'] for i in integ)), 'per_record': per_rec}


def stretches(valid, record, sample, fs=360.0):
    """Invalid stretches after each record's first valid beat, on the 53,111 evaluation beats (beats and seconds)."""
    lens, secs = [], []
    for r in np.unique(record):
        m = record == r
        v, smp = valid[m], sample[m]
        if not v.any():
            continue
        i = int(np.argmax(v))
        start = None
        for j in range(i, len(v)):
            if not v[j] and start is None:
                start = j
            if v[j] and start is not None:
                lens.append(j - start)
                secs.append((smp[j] - smp[start]) / fs)
                start = None
        if start is not None:
            lens.append(len(v) - start)
            secs.append((smp[-1] - smp[start]) / fs)
    lens, secs = np.array(lens), np.array(secs)
    return {'stretches': int(len(lens)), 'pooled_median_beats': float(np.median(lens)), 'pooled_mean_beats': float(lens.mean()),
            'pooled_p90_beats': float(np.quantile(lens, 0.9)), 'pooled_median_seconds': float(np.median(secs)),
            'beats_in_stretches': int(lens.sum())}


# ----------------------------------------------------------------------------- main
def main():
    t0 = time.time()
    for d in (REP, DAT, FIG):
        d.mkdir(parents=True, exist_ok=True)
    st = Store()
    res = {'created_by': 'scripts/phase6_1_audit.py', 'bootstrap': {'B': B, 'seed': BOOT_SEED}}

    # ---- 1. reproduction of saved metrics and of the saved gate files
    repro = []
    for model in RUN:
        for g, seeds in (('selection', SEL), ('confirmation', CONF)):
            if not available(model, seeds):
                continue
            for s in seeds:
                cm = st.load(model, s).sum(0)
                saved = json.loads((P6 / run_id(model, s) / f'metrics_s{s}.json').read_text(encoding='utf-8'))['scorecard']
                repro.append({'run': run_id(model, s), 'seed': s, 'confusion_identical': cm.astype(int).tolist() == saved['confusion'],
                              'macro_f1_abs_diff': abs(scalars(cm)['macro_f1_supported'] - saved['macro_f1_supported'])})
    res['reproduction_of_saved_metrics'] = {'runs': len(repro), 'all_confusions_identical': all(r['confusion_identical'] for r in repro),
                                            'max_macro_f1_abs_diff': max(r['macro_f1_abs_diff'] for r in repro)}
    res['gate_recomputation_vs_saved_files'] = check_against_saved(st)
    for name, a, b in (('P6-R0 vs Phase-4 E602', [P6 / 'P6-R0' / f'oof_s{s}.npz' for s in SEL], [P4 / 'E602' / f'oof_s{s}.npz' for s in SEL]),
                       ('P6-R0R vs Phase-4 E602R', [P6 / 'P6-R0R' / f'oof_s{s}.npz' for s in CONF], [P4 / 'E602R' / f'oof_s{s}.npz' for s in CONF])):
        res.setdefault('reference_identity', {})[name] = all(np.array_equal(np.load(x)['scores'], np.load(y)['scores']) for x, y in zip(a, b))
    print('reproduction', res['reproduction_of_saved_metrics'], res['reference_identity'], flush=True)
    print('gate files reproduced:', all(all(v for k, v in r.items() if k != 'comparison') for r in res['gate_recomputation_vs_saved_files']), flush=True)

    # ---- 2. per-seed and per-group results (seed comparison)
    seed_rows, group_rows = [], []
    tmpl = {'R0': template_summary('7cf4b3cadb53', 'v2'), 'T2': template_summary('c182a65af0b3', 'v3'),
            'C1': template_summary('c182a65af0b3', 'v3')}
    for model in ('R0', 'T2', 'C1'):
        for s in ALL6:
            row = per_seed_table(st, model, [s])[0]
            row['seed_group'] = 'selection' if s in SEL else 'confirmation'
            if model != 'R0':
                ref = per_seed_table(st, 'R0', [s])[0]
                row['paired_delta_vs_R0_same_seed'] = row['macro_f1_supported'] - ref['macro_f1_supported']
            seed_rows.append(row)
    for model in ('R0', 'T2', 'C1'):
        for g, seeds in GROUPS.items():
            rows = [r for r in seed_rows if r['model'] == model and r['seed'] in seeds]
            out = {'model': model, 'runs': '+'.join(sorted({r['run'] for r in rows})), 'seed_group': g, 'seeds': '/'.join(map(str, seeds))}
            for k in ('macro_f1_supported', 'S_recall', 'S_precision', 'V_recall', 'V_precision', 'N_to_S_rate', 'N_to_V_rate',
                      'N_to_F_rate', 'F_precision', 'N_f1', 'S_f1', 'V_f1', 'F_f1'):
                out[k + '_mean'], out[k + '_sd'] = seed_mean(rows, k)
            if model != 'R0':
                gx = gates(st, model, 'R0', seeds)
                out.update({'paired_delta_pooled_vs_R0': gx['values']['macro_f1_supported'][0] - gx['values']['macro_f1_supported'][1],
                            'paired_delta_foldmean_vs_R0 (G3 statistic)': gx['fold_delta_mean'], 'folds_better': gx['folds_better'],
                            'seeds_not_worse': f"{gx['seeds_not_worse']}/{gx['n_seeds']}",
                            'per_seed_delta': ' '.join(f'{a - b:+.4f}' for a, b in zip(gx['per_seed_x'], gx['per_seed_r']))})
            t = tmpl[model]
            out.update({'template': 'v2' if model == 'R0' else 'v3 quarantine', 'template_abnormal_share': t['abnormal_share'],
                        'template_V_share': t['V_share'], 'template_valid_coverage': t['valid_coverage'],
                        'template_median_recovery_beats': t['median_of_record_median_recovery_beats']})
            group_rows.append(out)
    write_csv(REP / 'PHASE6_1_SEED_COMPARISON.csv', [dict(level='seed', **r) for r in seed_rows] + [dict(level='group', **r) for r in group_rows])
    res['group_rows'] = group_rows
    res['seed_rows'] = seed_rows

    # ---- 3. gates for every comparison, every seed group
    comparisons = []
    for x in ('T1', 'T2', 'T3', 'T5', 'M1', 'F1', 'C1'):
        comparisons.append(gates(st, x, 'R0', SEL))
    comparisons.append(gates(st, 'C1', 'T2', SEL))
    for x, r in (('T2', 'R0'), ('C1', 'R0'), ('C1', 'T2')):
        comparisons.append(gates(st, x, r, CONF))
        comparisons.append(gates(st, x, r, ALL6))
    for c in comparisons:
        c['seed_group'] = next(g for g, s in GROUPS.items() if s == c['seeds_x'])
    res['gates'] = comparisons
    gate_rows = []
    for c in comparisons:
        v = c['values']
        w = c['worst_patient_change']
        gate_rows.append({'experiment': c['experiment'], 'reference': c['reference'], 'seed_group': c['seed_group'],
                          'G3_fold_mean_delta (>= +0.010)': c['fold_delta_mean'], 'G3_folds_better (>= 4/5)': c['folds_better'],
                          'G3': c['gates']['G3_paired_macro_f1'],
                          'G4_seeds_not_worse (>= min(2, n))': f"{c['seeds_not_worse']}/{c['n_seeds']}", 'G4': c['gates']['G4_seed_consistency'],
                          'S_recall_x': v['S_recall'][0], 'S_recall_ref': v['S_recall'][1], 'dS_recall (>= -0.01)': v['S_recall'][0] - v['S_recall'][1],
                          'N_to_S_x': v['N_to_S_rate'][0], 'N_to_S_ref': v['N_to_S_rate'][1], 'dN_to_S (<= +0.005)': v['N_to_S_rate'][0] - v['N_to_S_rate'][1],
                          'G5': c['gates']['G5_S_protection'],
                          'V_recall_x': v['V_recall'][0], 'V_recall_ref': v['V_recall'][1], 'dV_recall (>= -0.01)': v['V_recall'][0] - v['V_recall'][1],
                          'N_to_V_x': v['N_to_V_rate'][0], 'N_to_V_ref': v['N_to_V_rate'][1], 'dN_to_V (<= +0.005)': v['N_to_V_rate'][0] - v['N_to_V_rate'][1],
                          'G6': c['gates']['G6_V_protection'],
                          'dF1_N': c['per_class_f1_change']['N'], 'dF1_S': c['per_class_f1_change']['S'], 'dF1_V': c['per_class_f1_change']['V'],
                          'G7 (all > -0.05)': c['gates']['G7_per_class_F1'],
                          'worst_patient_recall_change': f"{w['patient'][8:]} {w['class']} {w['ref']:.3f}->{w['exp']:.3f} ({w['delta']:+.3f}, n={w['support']})" if w else '',
                          'losses_over_0.15': '; '.join(f"{l_['patient'][8:]} {l_['class']} {l_['delta']:+.3f}" for l_ in c['patient_losses_over_0.15']),
                          'G8 (no loss < -0.30)': c['gates']['G8_per_patient'], 'promotable': c['promotable'],
                          'failed_gates': ' '.join(k.split('_')[0] for k, ok in c['gates'].items() if not ok)})
    write_csv(REP / 'PHASE6_1_GATE_RECOMPUTATION.csv', gate_rows)
    print('gates done', round(time.time() - t0), 's', flush=True)

    # ---- 4. patient-cluster bootstrap (one resample matrix for every comparison; same resample for both models)
    rng = np.random.default_rng(BOOT_SEED)
    W = rng.multinomial(len(st.patients), np.full(len(st.patients), 1 / len(st.patients)), size=B).astype(float)
    np.save(DAT / 'bootstrap_patient_multiplicities.npy', W.astype(np.int8))
    boots, reps_all = [], {}
    plan = [('T2', 'R0', CONF, 'PRIMARY: confirmation seeds 3/4/5'), ('T2', 'R0', SEL, 'secondary: selection seeds 42/1/2'),
            ('T2', 'R0', ALL6, 'secondary/exploratory: pooled six seeds'),
            ('C1', 'R0', CONF, 'secondary: confirmation'), ('C1', 'T2', CONF, 'secondary: confirmation')]
    plan += [(x, 'R0', SEL, 'exploratory selection-seed candidate') for x in ('T1', 'T3', 'T5', 'M1', 'F1', 'C1')]
    plan += [('C1', 'T2', SEL, 'exploratory selection-seed candidate')]
    for x, r, seeds, label in plan:
        b, reps = paired_bootstrap(st, x, r, seeds, W, label)
        boots.append(b)
        reps_all[f'{x}_vs_{r}_{"-".join(map(str, seeds))}'] = reps['fixed']
    np.savez_compressed(DAT / 'bootstrap_replicates.npz', **reps_all)
    res['bootstrap_results'] = boots
    # absolute-level intervals for the context table (same resamples)
    print('bootstrap done', round(time.time() - t0), 's', flush=True)

    # ---- 5. exact patient-level permutation tests
    perms = []
    for x, r, seeds in [('T2', 'R0', CONF), ('T2', 'R0', SEL), ('T2', 'R0', ALL6), ('C1', 'R0', CONF), ('C1', 'T2', CONF)] + \
                        [(x, 'R0', SEL) for x in ('T1', 'T3', 'T5', 'M1', 'F1', 'C1')] + [('C1', 'T2', SEL)]:
        for rule in ('fixed', 'NSV'):
            perms.append(permutation_test(st, x, r, seeds, rule))
            print('perm', x, r, seeds, rule, perms[-1]['p_two_sided'], round(time.time() - t0), 's', flush=True)
    res['permutation_tests'] = perms
    # multiplicity: the selection-seed family (7 candidates vs R0 + C1 vs T2), primary statistic
    fam = [p for p in perms if p['seeds'] == SEL and p['rule'] == 'fixed' and (p['experiment'], p['reference']) in
           {('T1', 'R0'), ('T2', 'R0'), ('T3', 'R0'), ('T5', 'R0'), ('M1', 'R0'), ('F1', 'R0'), ('C1', 'R0'), ('C1', 'T2')}]
    raw = [p['p_two_sided'] for p in fam]
    for p, h, q in zip(fam, holm(raw), bh(raw)):
        p['holm_adjusted_selection_family'] = float(h)
        p['bh_adjusted_selection_family'] = float(q)
    res['selection_family'] = [{'comparison': f"{p['experiment']} vs {p['reference']}", 'observed_delta': p['observed_delta'],
                                'p_two_sided': p['p_two_sided'], 'holm': p['holm_adjusted_selection_family'],
                                'bh': p['bh_adjusted_selection_family']} for p in fam]

    # bootstrap CSV
    brows = []
    for b in boots:
        for key, e in b['stats'].items():
            pm = next((p for p in perms if p['experiment'] == b['experiment'] and p['reference'] == b['reference']
                       and p['seeds'] == b['seeds'] and p['rule'] == key), None)
            brows.append({'analysis': b['label'], 'experiment': run_id(b['experiment'], b['seeds'][0]) + ('+' + run_id(b['experiment'], CONF[0]) if b['seeds'] == ALL6 else ''),
                          'reference': run_id(b['reference'], b['seeds'][0]) + ('+' + run_id(b['reference'], CONF[0]) if b['seeds'] == ALL6 else ''),
                          'seeds': '/'.join(map(str, b['seeds'])), 'statistic': {'fixed': 'supported macro F1 (N,S,V,F fixed)', 'dynamic50': 'supported macro F1 (classes >= 50 beats in each resample)',
                                                                               'NSV': 'macro F1 over N,S,V'}.get(key, key + ' difference'),
                          'observed_experiment': e['observed_x'], 'observed_reference': e['observed_ref'], 'observed_delta': e['observed_delta'],
                          'bootstrap_mean': e['mean'], 'bootstrap_median': e['median'], 'bootstrap_sd': e['sd'],
                          'ci95_low_percentile': e['ci95_percentile'][0], 'ci95_high_percentile': e['ci95_percentile'][1],
                          'ci95_low_bca': e.get('ci95_bca', [None, None])[0], 'ci95_high_bca': e.get('ci95_bca', [None, None])[1],
                          'ci95_low_jackknife_t': e.get('ci95_jackknife_t21', [None, None])[0], 'ci95_high_jackknife_t': e.get('ci95_jackknife_t21', [None, None])[1],
                          'share_replicates_delta_le_0': e['share_delta_le_0'], 'replicates_B': b['B'], 'valid_replicates': e['valid_replicates'],
                          'invalid_replicates': e['invalid_replicates'], 'bootstrap_seed': BOOT_SEED, 'resampling_unit': 'patient (22; all beats kept; same resample for both models and all seeds)',
                          'permutation_p_two_sided_exact': pm['p_two_sided'] if pm else '', 'share_replicates_F_supported': e.get('share_replicates_F_supported', '')})
    write_csv(REP / 'PHASE6_1_PATIENT_BOOTSTRAP.csv', brows)
    # bootstrap distribution quantiles
    qrows = []
    for name, dlt in reps_all.items():
        dv = dlt[np.isfinite(dlt)]
        qrows.append({'comparison': name, **{f'q{q:g}': float(np.quantile(dv, q / 100)) for q in (0.5, 2.5, 5, 10, 25, 50, 75, 90, 95, 97.5, 99.5)}})
    write_csv(REP / 'PHASE6_1_BOOTSTRAP_QUANTILES.csv', qrows)
    plot_bootstrap(reps_all, boots)

    # ---- 6. selection vs confirmation: decomposition and winner's curse
    res['selection_vs_confirmation'] = decompose(st, res)

    # ---- 7. absolute context
    res['absolute_context'] = absolute_context(st, W)

    # ---- 8. template integrity
    d_v2 = np.load(ROOT / 'phase6' / 'data' / '7cf4b3cadb53' / 'development.npz')
    d_v3 = np.load(ROOT / 'phase6' / 'data' / 'c182a65af0b3' / 'development.npz')
    for d in (d_v2, d_v3):
        st.check_aligned({'y': d['y'], 'subject': d['subject'], 'fold': st.fold, 'record': d['record'], 'sample': d['sample']}, 'data cache')
    ev = {}
    for name, valid, acc in (('v2 (E602 / P6-R0)', d_v2['t2_valid'], d_v2['t2_accepted']), ('v3 quarantine (P6-T2)', d_v3['t3_valid'], d_v3['t3_accepted'])):
        y = st.y
        ev[name] = {'evaluation_beats': int(len(y)), 'admitted_among_evaluation_beats': int(acc.sum()),
                    'V_admitted': int((acc & (y == V_)).sum()), 'abnormal_admitted': int((acc & (y != N_)).sum()),
                    'V_share_of_admitted': float((acc & (y == V_)).sum() / acc.sum()), 'abnormal_share_of_admitted': float((acc & (y != N_)).sum() / acc.sum()),
                    'valid_coverage_evaluation_beats': float(valid.mean()), **stretches(valid, d_v2['record'], d_v2['sample'])}
        # performance on valid / invalid template beats (seed means), per group
        ev[name]['by_template_state'] = {}
        model = 'R0' if name.startswith('v2') else 'T2'
        for g, seeds in GROUPS.items():
            for state, m in (('valid', valid), ('invalid', ~valid)):
                f1s = []
                for s in seeds:
                    st.load(model, s)
                    cm = np.zeros((5, 5), dtype=np.int64)
                    np.add.at(cm, (st.y[m].astype(int), st.pred[(model, s)][m].astype(int)), 1)
                    f1s.append(scalars(cm))
                ev[name]['by_template_state'][f'{g}:{state}'] = {'beats': int(m.sum()), **{k: float(np.mean([f[k] for f in f1s])) for k in ('macro_f1_supported', 'S_recall', 'V_recall', 'N_to_S_rate', 'N_to_V_rate')}}
    res['template'] = {'audit_all_annotated_beats': {k: {kk: vv for kk, vv in v.items() if kk != 'per_record'} for k, v in tmpl.items() if k != 'C1'},
                       'per_record_key': {k: {r: tmpl[k]['per_record'][r] for r in ('208', '207', '223', '106', '209', '119', '203')} for k in ('R0', 'T2')},
                       'evaluation_beats': ev}

    # ---- 9. per-patient results
    patient_rows(st, res)

    # ---- 10. leaderboard with explicit seed groups
    leaderboard(st, res, boots, perms)

    # ---- 11. headline numbers
    headline(res)
    write_csv(REP / 'PHASE6_1_HEADLINE_NUMBERS.csv', HEADLINE)
    (DAT / 'audit_results.json').write_text(json.dumps(res, indent=1, default=to_builtin), encoding='utf-8')
    print('done in', round(time.time() - t0), 's')


def to_builtin(v):
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating,)):
        return float(v)
    if isinstance(v, np.ndarray):
        return v.tolist()
    if isinstance(v, (np.bool_,)):
        return bool(v)
    raise TypeError(type(v))


def write_csv(path, rows):
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(path, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(v, 6) if isinstance(v, (float, np.floating)) and np.isfinite(v) else v) for k, v in r.items()})


def decompose(st, res):
    g = {(r['model'], r['seed_group']): r for r in res['group_rows']}
    out = {}
    for grp in ('selection', 'confirmation', 'pooled'):
        out[grp] = {'R0_macro_f1': g[('R0', grp)]['macro_f1_supported_mean'], 'T2_macro_f1': g[('T2', grp)]['macro_f1_supported_mean'],
                    'delta_pooled': g[('T2', grp)]['paired_delta_pooled_vs_R0'],
                    'delta_foldmean_G3': g[('T2', grp)]['paired_delta_foldmean_vs_R0 (G3 statistic)'],
                    'per_class_f1_delta': {c: g[('T2', grp)][f'{c}_f1_mean'] - g[('R0', grp)][f'{c}_f1_mean'] for c in 'NSVF'}}
    per_seed = [r['paired_delta_vs_R0_same_seed'] for r in res['seed_rows'] if r['model'] == 'T2']
    sd = float(np.std(per_seed, ddof=1))
    out['per_seed_delta'] = dict(zip([f's{s}' for s in ALL6], per_seed))
    out['per_seed_delta_sd'] = sd
    out['se_of_3_seed_mean'] = sd / np.sqrt(3)
    out['se_of_difference_between_two_3_seed_means'] = sd * np.sqrt(2 / 3)
    out['selection_minus_confirmation'] = out['selection']['delta_pooled'] - out['confirmation']['delta_pooled']
    out['reference_shift_conf_minus_sel'] = out['confirmation']['R0_macro_f1'] - out['selection']['R0_macro_f1']
    out['candidate_shift_sel_minus_conf'] = out['selection']['T2_macro_f1'] - out['confirmation']['T2_macro_f1']
    # every selection-seed candidate against the same (selection-seed) reference
    cands = {}
    for x in ('T1', 'T2', 'T3', 'T5', 'M1', 'F1', 'C1'):
        rows = per_seed_table(st, x, SEL)
        cands[x] = seed_mean(rows, 'macro_f1_supported')[0]
    out['selection_seed_candidates_macro_f1'] = cands
    out['selection_seed_reference_macro_f1'] = out['selection']['R0_macro_f1']
    out['confirmation_seed_reference_macro_f1'] = out['confirmation']['R0_macro_f1']
    out['T2_rank_among_7_selection_candidates'] = int(1 + sum(v > cands['T2'] for v in cands.values()))
    rng = np.random.default_rng(7)
    z = rng.standard_normal((200000, 7)).max(1)
    out['expected_max_of_7_standard_normals'] = float(z.mean())
    out['winner_inflation_if_7_independent_equal_candidates'] = float(z.mean() * out['se_of_3_seed_mean'])
    return out


def absolute_context(st, W):
    rows = []
    spec = [('Phase 2 logistic regression (R-LR-NC = lr_waveform+rr)', 'non-causal (zero-phase filter, post-RR)', [('lr', P4 / 'R-LR-NC' / 'oof_lr.npz', 'scores')]),
            ('Phase 2 RR-only logistic regression (lr_rr)', 'non-causal (uses the NEXT beat: post-RR)', [('lr', ROOT / 'reports' / 'cv' / 'lr_rr' / 'oof.npz', 'scores_intact')]),
            ('Phase 2 RR-only CNN/MLP (cnn_rr, seed 42)', 'non-causal (uses the NEXT beat: post-RR)', [('s42', ROOT / 'reports' / 'cv' / 'cnn_rr' / 'oof.npz', 'scores_intact')]),
            ('Phase 3 causal CNN (R-C0)', 'causal; no template', [(f's{s}', P4 / 'R-C0' / f'oof_s{s}.npz', 'scores') for s in SEL]),
            ('Phase 3 causal combined CNN (R-C1, template v1)', 'causal; template v1', [(f's{s}', P4 / 'R-C1' / f'oof_s{s}.npz', 'scores') for s in SEL]),
            ('Phase 4 E602, seeds 42/1/2 (= P6-R0, bit-identical)', 'causal; template v2', [(f's{s}', P4 / 'E602' / f'oof_s{s}.npz', 'scores') for s in SEL]),
            ('Phase 4 E602R, seeds 3/4/5 (= P6-R0R, bit-identical)', 'causal; template v2', [(f's{s}', P4 / 'E602R' / f'oof_s{s}.npz', 'scores') for s in CONF]),
            ('Phase 6 P6-T2, selection seeds 42/1/2', 'causal; template v3 quarantine', [(f's{s}', P6 / 'P6-T2' / f'oof_s{s}.npz', 'scores') for s in SEL]),
            ('Phase 6 P6-T2R, confirmation seeds 3/4/5', 'causal; template v3 quarantine', [(f's{s}', P6 / 'P6-T2R' / f'oof_s{s}.npz', 'scores') for s in CONF])]
    for name, causal, members in spec:
        cms = [st.load_path((name, tag), path, key) for tag, path, key in members]
        sc = [scalars(c.sum(0)) for c in cms]
        boot_f = np.mean([boot_metrics(resampled(c, W))['fixed'] for c in cms], axis=0)
        bf = boot_f[np.isfinite(boot_f)]
        rows.append({'model': name, 'inputs': causal, 'seeds': ' '.join(t for t, _, _ in members), 'evaluation': '5 patient-grouped folds, 22 development patients, 53,111 beats',
                     'supported_macro_f1_mean': float(np.mean([s['macro_f1_supported'] for s in sc])),
                     'supported_macro_f1_sd': float(np.std([s['macro_f1_supported'] for s in sc], ddof=1)) if len(sc) > 1 else 0.0,
                     'patient_bootstrap_ci95_low': float(np.quantile(bf, 0.025)), 'patient_bootstrap_ci95_high': float(np.quantile(bf, 0.975)),
                     **{k: float(np.mean([s[k] for s in sc])) for k in ('S_recall', 'S_precision', 'V_recall', 'V_precision', 'N_to_S_rate', 'N_to_V_rate', 'F_precision')}})
    rows.append({'model': 'Causal RR-only baseline', 'inputs': 'DOES NOT EXIST', 'seeds': '', 'evaluation': 'missing: recommended as a future controlled experiment (not trained in Phase 6.1)'})
    write_csv(REP / 'PHASE6_1_ABSOLUTE_CONTEXT.csv', rows)
    return rows


def patient_rows(st, res):
    rows = []
    jk = {(b['experiment'], b['reference'], tuple(b['seeds'])): b['stats']['fixed']['leave_one_patient_out_delta'] for b in res['bootstrap_results']}
    obs = {(b['experiment'], b['reference'], tuple(b['seeds'])): b['stats']['fixed']['observed_delta'] for b in res['bootstrap_results']}
    for i, p in enumerate(st.patients):
        cm0 = st.load('R0', 42)[i]
        sup = cm0.sum(1)
        row = {'patient': p.replace('subject_', ''), 'records': ' '.join(st.p_records[p]), 'fold': int(st.p_fold[i]) + 1, 'beats': int(sup.sum()),
               **{f'n_{c}': int(sup[k]) for k, c in enumerate(CLASSES)}}
        for g, seeds in GROUPS.items():
            for model in ('R0', 'T2'):
                recs = np.array([cm_stats(st.load(model, s)[i])[5] for s in seeds])
                nts = [st.load(model, s)[i][N_, S_] / max(sup[N_], 1) for s in seeds]
                ntv = [st.load(model, s)[i][N_, V_] / max(sup[N_], 1) for s in seeds]
                row[f'{g}_{model}_S_recall'] = float(np.nanmean(recs[:, S_])) if sup[S_] else ''
                row[f'{g}_{model}_V_recall'] = float(np.nanmean(recs[:, V_])) if sup[V_] else ''
                row[f'{g}_{model}_F_recall'] = float(np.nanmean(recs[:, F_])) if sup[F_] else ''
                row[f'{g}_{model}_N_recall'] = float(np.nanmean(recs[:, N_])) if sup[N_] else ''
                row[f'{g}_{model}_N_to_S_rate'] = float(np.mean(nts))
                row[f'{g}_{model}_N_to_V_rate'] = float(np.mean(ntv))
            key = ('T2', 'R0', tuple(seeds))
            row[f'{g}_influence_on_delta (delta_all - delta_without_patient)'] = obs[key] - jk[key][p]
        rows.append(row)
    write_csv(REP / 'PHASE6_1_PATIENT_RESULTS.csv', rows)
    res['patient_rows'] = rows


def leaderboard(st, res, boots, perms):
    rows, app = [], []
    decisions = {'T1': 'rejected (Phase 6): G3 and G6 (N->V) failed', 'T2': 'promoted in Phase 6 (all gates on selection seeds)',
                 'T3': 'rejected: G3 and G6 (V recall) failed; S-recovery flag', 'T5': 'rejected: G3 failed',
                 'M1': 'rejected: G3, G5 (S recall) and G8 (patient 207 S) failed', 'F1': 'passed all gates; not selected; no fresh seeds run',
                 'C1': 'passed all gates vs R0; vs P6-T2 failed G3, G4, G6 -> rejected'}
    gate_of = {(c['experiment'], c['reference'], c['seed_group']): c for c in res['gates']}

    def find_boot(x, r, seeds):
        return next((b for b in boots if b['experiment'] == x and b['reference'] == r and b['seeds'] == seeds), None)

    def find_perm(x, r, seeds):
        return next((p for p in perms if p['experiment'] == x and p['reference'] == r and p['seeds'] == seeds and p['rule'] == 'fixed'), None)

    entries = [(m, 'selection', SEL) for m in ('R0', 'T1', 'T2', 'T3', 'T5', 'M1', 'F1', 'C1')]
    entries += [(m, 'confirmation', CONF) for m in ('R0', 'T2', 'C1')] + [(m, 'pooled', ALL6) for m in ('R0', 'T2', 'C1')]
    for model, grp, seeds in entries:
        prow = per_seed_table(st, model, seeds)
        f, fsd = seed_mean(prow, 'macro_f1_supported')
        name = run_id(model, seeds[0]) + ('+' + run_id(model, CONF[0]) if grp == 'pooled' else '')
        row = {'experiment': name, 'change_vs_E602': CHANGE[model], 'seed_group': grp + (' (headline)' if grp == 'confirmation' else
                                                                                         ' (exploratory)' if grp == 'pooled' else ' (model selection)'),
               'seeds': '/'.join(map(str, seeds)), 'supported_macro_f1': f, 'supported_macro_f1_sd': fsd,
               'S_recall': seed_mean(prow, 'S_recall')[0], 'V_recall': seed_mean(prow, 'V_recall')[0]}
        a = {'experiment': name, 'seed_group': grp, 'seeds': row['seeds']}
        for k in ('N_to_S_rate', 'N_to_V_rate', 'N_to_F_rate', 'F_precision', 'S_precision', 'V_precision', 'N_f1', 'S_f1', 'V_f1', 'F_f1'):
            a[k] = seed_mean(prow, k)[0]
        if model != 'R0':
            c = gate_of[(model, 'R0', grp)]
            b = find_boot(model, 'R0', seeds)
            p = find_perm(model, 'R0', seeds)
            row.update({'reference': run_id('R0', seeds[0]) + ('+P6-R0R' if grp == 'pooled' else ''),
                        'paired_delta_pooled': c['values']['macro_f1_supported'][0] - c['values']['macro_f1_supported'][1],
                        'paired_delta_foldmean_G3': c['fold_delta_mean'], 'folds_better': c['folds_better'],
                        'patient_bootstrap_ci95': f"[{b['stats']['fixed']['ci95_percentile'][0]:+.4f}, {b['stats']['fixed']['ci95_percentile'][1]:+.4f}]" if b else '',
                        'permutation_p_exact': p['p_two_sided'] if p else '',
                        'holm_p_selection_family': p.get('holm_adjusted_selection_family', '') if p else '',
                        'failed_gates': ' '.join(k.split('_')[0] for k, ok in c['gates'].items() if not ok) or 'none',
                        'decision': decisions[model] if grp == 'selection' else
                        ('confirmation-seed gates: ' + ('all pass' if c['promotable'] else 'FAIL ' + ' '.join(k.split('_')[0] for k, ok in c['gates'].items() if not ok)))
                        if grp == 'confirmation' else ('six-seed gates (post-hoc pooling): ' + ('all pass' if c['promotable'] else 'FAIL ' + ' '.join(k.split('_')[0] for k, ok in c['gates'].items() if not ok)))})
        else:
            row.update({'reference': '-', 'decision': 'reference'})
        rows.append(row)
        app.append(a)
    rows.append({'experiment': 'P6-T4', 'change_vs_E602': CHANGE['T4'], 'seed_group': 'none', 'seeds': '',
                 'decision': 'null: rollback never triggered (inputs identical to E602); not trained'})
    write_csv(REP / 'PHASE6_1_LEADERBOARD.csv', rows)
    write_csv(REP / 'PHASE6_1_LEADERBOARD_APPENDIX.csv', app)
    res['leaderboard'] = rows


def headline(res):
    g = {(r['model'], r['seed_group']): r for r in res['group_rows']}
    src = 'phase6/runs/*/oof_s*.npz via scripts/phase6_1_audit.py'
    for grp, seeds in GROUPS.items():
        for model in ('R0', 'T2'):
            r = g[(model, grp)]
            base = '-' if model == 'R0' else 'P6-R0 (matching seeds)'
            H(f'{model}_{grp}_supported_macro_f1', f"{r['macro_f1_supported_mean']:.4f} ± {r['macro_f1_supported_sd']:.4f}", seeds, base,
              'mean ± SD over seeds of pooled out-of-fold supported macro F1 (N,S,V,F)', src)
            for k in ('S_recall', 'V_recall', 'N_to_S_rate', 'N_to_V_rate', 'S_precision'):
                H(f'{model}_{grp}_{k}', f"{r[k + '_mean']:.4f}", seeds, base, f'seed mean of pooled {k}', src)
        t = g[('T2', grp)]
        H(f'T2_{grp}_paired_delta_pooled', f"{t['paired_delta_pooled_vs_R0']:+.4f}", seeds, 'P6-R0 (matching seeds)',
          'seed mean of [pooled supported macro F1(T2, s) - (R0, s)]', src)
        H(f'T2_{grp}_paired_delta_foldmean', f"{t['paired_delta_foldmean_vs_R0 (G3 statistic)']:+.4f} ({t['folds_better']}/5 folds)", seeds,
          'P6-R0 (matching seeds)', 'G3 statistic: mean over folds of the seed-averaged per-fold supported macro F1 difference', src)
    for b in res['bootstrap_results']:
        if b['experiment'] == 'T2' and b['reference'] == 'R0':
            e = b['stats']['fixed']
            H(f"T2_bootstrap_{'-'.join(map(str, b['seeds']))}", f"{e['observed_delta']:+.4f} [{e['ci95_percentile'][0]:+.4f}, {e['ci95_percentile'][1]:+.4f}]",
              b['seeds'], 'P6-R0', 'paired patient-cluster bootstrap, 95 % percentile interval, B=20000, seed 20261118', 'scripts/phase6_1_audit.py')
    for p in res['permutation_tests']:
        if p['experiment'] == 'T2' and p['reference'] == 'R0' and p['rule'] == 'fixed':
            H(f"T2_permutation_{'-'.join(map(str, p['seeds']))}", f"p = {p['p_two_sided']:.4f}", p['seeds'], 'P6-R0',
              'exact paired patient-level permutation test (2^22 swaps), two-sided', 'scripts/phase6_1_audit.py')
    t = res['template']['audit_all_annotated_beats']
    for k, lab in (('R0', 'v2'), ('T2', 'quarantine')):
        H(f'template_{lab}_V_share', f"{100 * t[k]['V_share']:.3f} %", 'data-level', '-', 'admitted V beats / all admitted template beats (all annotated beats of the 23 records)',
          f"phase6/data/{t[k]['data_id']}/template_audit.json")
        H(f'template_{lab}_coverage', f"{100 * t[k]['valid_coverage']:.2f} %", 'data-level', '-', 'beats with a valid template at prediction time / all annotated beats',
          f"phase6/data/{t[k]['data_id']}/template_audit.json")
        H(f'template_{lab}_recovery', f"{t[k]['median_of_record_median_recovery_beats']:g} beats", 'data-level', '-',
          'median over the 23 records of each record\'s median invalid-stretch length after the first valid beat', f"phase6/data/{t[k]['data_id']}/template_audit.json")


def plot_bootstrap(reps_all, boots):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    blue, ink, ink2, surface = '#2a78d6', '#0b0b0b', '#52514e', '#fcfcfb'
    panels = [('T2_vs_R0_3-4-5', 'Confirmation seeds 3/4/5 (primary)', CONF), ('T2_vs_R0_42-1-2', 'Selection seeds 42/1/2', SEL),
              ('T2_vs_R0_42-1-2-3-4-5', 'All six seeds (exploratory)', ALL6)]
    fig, axes = plt.subplots(3, 1, figsize=(7.5, 7.2), sharex=True, facecolor=surface)
    every = np.concatenate([reps_all[k][np.isfinite(reps_all[k])] for k, _, _ in panels])
    bins = np.linspace(np.quantile(every, 0.0005), np.quantile(every, 0.9995), 81)  # central 99.9 % of replicates
    box = {'facecolor': surface, 'edgecolor': 'none', 'alpha': 0.9, 'pad': 1.5}
    for ax, (key, title, seeds) in zip(axes, panels):
        d = reps_all[key]
        d = d[np.isfinite(d)]
        b = next(x for x in boots if x['experiment'] == 'T2' and x['reference'] == 'R0' and x['seeds'] == seeds)['stats']['fixed']
        ax.set_facecolor(surface)
        ax.hist(d, bins=bins, color=blue, edgecolor=surface, linewidth=0.5)
        lo, hi = b['ci95_percentile']
        ax.axvline(0, color=ink2, linewidth=1, linestyle='--')
        ax.axvline(b['observed_delta'], color=ink, linewidth=1.5)
        for v in (lo, hi):
            ax.axvline(v, color=ink2, linewidth=1, linestyle=':')
        top = ax.get_ylim()[1]
        ax.set_ylim(0, top * 1.18)
        ax.text(b['observed_delta'], top * 1.15, f" observed {b['observed_delta']:+.4f}", color=ink, fontsize=8.5, va='top', bbox=box)
        ax.text(hi, top * 0.80, f" 95 % [{lo:+.4f}, {hi:+.4f}]", color=ink2, fontsize=8.5, va='top', bbox=box)
        ax.set_title(title, loc='left', fontsize=10, color=ink)
        ax.set_ylabel('replicates', fontsize=8.5, color=ink2)
        for s in ('top', 'right'):
            ax.spines[s].set_visible(False)
        for s in ('left', 'bottom'):
            ax.spines[s].set_color('#c3c2b7')
        ax.tick_params(colors=ink2, labelsize=8)
        ax.grid(axis='y', color='#e6e5e0', linewidth=0.6)
        ax.set_axisbelow(True)
    axes[-1].set_xlabel('P6-T2 − P6-R0: supported macro F1 (N, S, V, F), seed-averaged; dashed = 0', fontsize=8.5, color=ink2)
    fig.suptitle('Paired patient-cluster bootstrap (22 patients, 20,000 resamples)', x=0.01, ha='left', fontsize=11, color=ink)
    fig.tight_layout()
    fig.savefig(FIG / 'PHASE6_1_bootstrap_T2_vs_R0.png', dpi=150, facecolor=surface)
    plt.close(fig)


if __name__ == '__main__':
    main()
