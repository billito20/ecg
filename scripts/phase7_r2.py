"""Phase 7 round 2 (phase7/PREREGISTRATION.md, Amendment 2). Read-only with respect to Phases 1-6.1 and to the
round-1 Phase-7 artefacts; writes only phase7/results/round2*, phase7/figures/ and phase7/runs/P7-R2-*.

  lr           A1-A3: causal RR-only logistic-regression ladder (deterministic; trained here, out of fold)
  ladder       B: RR-only -> waveform-only -> RR+waveform -> E602 -> P6-T2, paired patient statistics
  reliability  C: template validity, invalid stretches, performance before / during / after stretches, by patient
  fallback     C: fallback, blend and abstention strategies vs P6-T2 and E602
  attribution  D: error attribution for patients 209, 201/202, 124, 207, 230
  figures      phase7/figures/*.png
  tables       phase7/results/round2_tables.md

    .venv-gpu\\Scripts\\python.exe scripts\\phase7_r2.py all
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import phase7_analysis as P  # noqa: E402  (sets ECG_EXP_ROOT=phase7 and installs the Phase-7 hooks)
import numpy as np  # noqa: E402

A = P.A
from ecgml import p7  # noqa: E402
from ecgml.features import class_weights, zscore  # noqa: E402

RES, FIG = ROOT / 'phase7' / 'results', ROOT / 'phase7' / 'figures'
JSON = RES / 'round2.json'
SEL, CONF, ALL6 = A.SEL, A.CONF, A.ALL6
GROUPS = (('confirmation', CONF), ('selection', SEL))
V2, V3 = '7cf4b3cadb53', 'c182a65af0b3'
OUT = {}
NAMES = {'A1': 'A1 LR: pre-RR', 'A2': 'A2 LR: + baselines/ratios', 'A3': 'A3 LR: all causal RR', 'RR': 'P7-RR (RR-only MLP)',
         'WF': 'P7-WF (waveform-only CNN)', 'H0': 'P7-H0 (RR + waveform)', 'R0': 'E602 (+ template v2)', 'T2': 'P6-T2 (+ quarantine)',
         'FB-WF': 'FB-WF', 'FB-RR': 'FB-RR', 'FB-RRWF': 'FB-RRWF (= P7-SW)', 'FB-CONF': 'FB-CONF', 'FB-E602': 'FB-E602'}
FOCUS = ['subject_209', 'subject_201_202', 'subject_124', 'subject_207', 'subject_230']


def cache(did, keys):
    with np.load(ROOT / 'phase7' / 'data' / did / 'development.npz') as d:
        return {k: d[k].copy() for k in keys}


def store():
    st = P.Store()
    P.load_base(st)
    for model, run in (('RR', 'P7-RR'), ('WF', 'P7-WF')):
        for s in ALL6:
            p = ROOT / 'phase7' / 'runs' / run / f'oof_s{s}.npz'
            if p.exists():
                o = np.load(p)
                st.check_aligned(o, run)
                st.put(model, s, o['scores'], f'{run} s{s}')
    p = RES / 'round2_lr_oof.npz'
    if p.exists():
        o = np.load(p)
        for m in ('A1', 'A2', 'A3'):
            for s in ALL6:  # deterministic: the same scores serve every seed slot (pairing by seed is then exact)
                st.put(m, s, o[m], f'{m} (deterministic)')
    return st


# ----------------------------------------------------------------------------- A: RR-only logistic-regression ladder
def rr_features(variant):
    d = cache(V2, ['timing', 'rr2', 'y', 'subject', 'record', 'sample'])
    t, r = d['timing'].astype(np.float64), d['rr2'].astype(np.float64)
    assert np.isfinite(t[:, [0, 2, 3]]).all() and np.isfinite(r).all()
    eps = 1e-6
    pre, local, avg = t[:, 0], t[:, 2], t[:, 3]
    cols = {'A1': [pre],
            'A2': [pre, local, avg, r[:, 6], pre / (local + eps), pre / (avg + eps), r[:, 0]],
            'A3': [pre, local, avg, pre / (local + eps), pre / (avg + eps)] + [r[:, k] for k in range(9)]}[variant]
    return np.stack(cols, axis=1), d


def cmd_lr(st):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    folds = P.E.folds()
    out, info = {}, {}
    for v in ('A1', 'A2', 'A3'):
        x, d = rr_features(v)
        assert np.array_equal(d['sample'], st.sample) and np.array_equal(d['y'].astype(int), st.y.astype(int))
        y = d['y'].astype(int)
        scores = np.zeros((len(y), 5))
        t_fit = 0.0
        for held in folds:
            te = np.isin(d['subject'], held)
            w = class_weights(y[~te], 5, 10.0)
            m = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=3000, random_state=42,
                                                                   class_weight={i: float(c) for i, c in enumerate(w) if c > 0}))
            t0 = time.time()
            m.fit(x[~te], y[~te])
            t_fit += time.time() - t0
            scores[np.flatnonzero(te)[:, None], m.classes_[None, :]] = m.predict_proba(x[te])
        out[v] = scores
        info[v] = {'features': x.shape[1], 'parameters': int(x.shape[1] * 5 + 5), 'fit_s_per_fold': t_fit / 5}
        for s in ALL6:
            st.put(v, s, scores, f'{v} (deterministic)')
        print(v, info[v], 'supported macro F1', round(P.summary_rows(st, v, CONF)['macro_f1_supported'], 4), flush=True)
    np.savez_compressed(RES / 'round2_lr_oof.npz', **out)
    OUT['lr'] = info


# ----------------------------------------------------------------------------- shared helpers
def patient_macro_recall(st, model, seeds, min_beats=10):
    """Per patient: mean recall over classes with >= min_beats beats in that patient (seed mean)."""
    vals = []
    for s in seeds:
        cm = st.load(model, s)
        sup = cm.sum(2)
        rec = np.where(sup > 0, np.diagonal(cm, axis1=1, axis2=2) / np.maximum(sup, 1), np.nan)
        ok = sup >= min_beats
        vals.append(np.array([np.nanmean(rec[i, ok[i]]) if ok[i].any() else np.nan for i in range(len(cm))]))
    return np.nanmean(vals, axis=0)


def patient_diff(st, x, r, seeds):
    a, b = patient_macro_recall(st, x, seeds), patient_macro_recall(st, r, seeds)
    d = a - b
    order = np.argsort(d)
    return {'better': int((d > 0.01).sum()), 'worse': int((d < -0.01).sum()), 'unchanged': int((np.abs(d) <= 0.01).sum()),
            'median': float(np.median(d)), 'q25': float(np.quantile(d, 0.25)), 'q75': float(np.quantile(d, 0.75)),
            'largest_losses': [(st.patients[i][8:], round(float(d[i]), 3)) for i in order[:3]],
            'largest_gains': [(st.patients[i][8:], round(float(d[i]), 3)) for i in order[::-1][:3]],
            'per_patient': {st.patients[i][8:]: float(d[i]) for i in range(len(d))}}


def level(st, model, seeds):
    W = P.W()
    s = P.summary_rows(st, model, seeds)
    bf = np.mean([A.boot_metrics(A.resampled(st.load(model, x), W))['fixed'] for x in seeds], axis=0)
    bn = np.mean([A.boot_metrics(A.resampled(st.load(model, x), W))['NSV'] for x in seeds], axis=0)
    pm = patient_macro_recall(st, model, seeds)
    s.update({'ci_supported': [float(np.nanquantile(bf, 0.025)), float(np.nanquantile(bf, 0.975))],
              'ci_NSV': [float(np.nanquantile(bn, 0.025)), float(np.nanquantile(bn, 0.975))],
              'patient_macro_recall_median': float(np.nanmedian(pm)), 'patient_macro_recall_q25': float(np.nanquantile(pm, 0.25)),
              'patient_macro_recall_q75': float(np.nanquantile(pm, 0.75)), 'patient_macro_recall_min': float(np.nanmin(pm))})
    s.pop('confusion_sum_over_seeds', None)
    return s


def comparison(st, x, r, seeds):
    c = P.compare(st, x, r, seeds)
    return {'delta': c['bootstrap']['fixed']['observed_delta'], 'ci': c['bootstrap']['fixed']['ci95_percentile'],
            'delta_NSV': c['bootstrap']['NSV']['observed_delta'], 'ci_NSV': c['bootstrap']['NSV']['ci95_percentile'],
            'p': c['permutation_fixed']['p_two_sided'], 'gates': c['gates'], 'promotable': c['promotable'],
            'fold_delta_mean': c['fold_delta_mean'], 'folds_better': c['folds_better'],
            'per_seed_delta': [a - b for a, b in zip(c['per_seed_x'], c['per_seed_r'])],
            'dS_recall': c['bootstrap']['S_recall']['observed_delta'], 'dV_recall': c['bootstrap']['V_recall']['observed_delta'],
            'dN_to_S': c['bootstrap']['N_to_S_rate']['observed_delta'], 'dN_to_V': c['bootstrap']['N_to_V_rate']['observed_delta'],
            'patients': patient_diff(st, x, r, seeds)}


def holm_family(res, keys):
    for g in res:
        ps = [res[g][k]['p'] for k in keys]
        for k, h in zip(keys, A.holm(ps)):
            res[g][k]['p_holm'] = float(h)


# ----------------------------------------------------------------------------- B: ladder
LADDER = ['A1', 'A2', 'A3', 'RR', 'WF', 'H0', 'R0', 'T2']
FAMILY_B = [('WF', 'RR'), ('H0', 'RR'), ('H0', 'WF'), ('R0', 'H0')]


def cmd_ladder(st):
    res = {'levels': {}, 'comparisons': {}}
    for g, seeds in GROUPS:
        res['levels'][g] = {m: level(st, m, seeds) for m in LADDER if st.has(m, seeds)}
        res['comparisons'][g] = {}
        for x, r in FAMILY_B + [('RR', 'A3')]:
            res['comparisons'][g][f'{x}|{r}'] = comparison(st, x, r, seeds)
            c = res['comparisons'][g][f'{x}|{r}']
            print('ladder', g, x, 'vs', r, f"{c['delta']:+.4f}", [round(v, 4) for v in c['ci']], 'p', round(c['p'], 3), flush=True)
    holm_family(res['comparisons'], [f'{x}|{r}' for x, r in FAMILY_B])
    timing = {}
    for m, run in (('RR', 'P7-RR'), ('WF', 'P7-WF'), ('H0', 'P7-H0')):
        tr, inf, npar = P.timing(run, ALL6)
        timing[m] = {'train_s_per_fold': tr, 'infer_ms_per_beat': inf, 'parameters': npar}
    res['timing'] = timing
    OUT['ladder'] = res


def cmd_secondary(st):
    """Not in the pre-registered B family (no Holm adjustment): total contribution of waveform + template over RR."""
    res = {}
    for g, seeds in GROUPS:
        res[g] = {f'{x}|{r}': comparison(st, x, r, seeds) for x, r in (('R0', 'RR'), ('T2', 'RR'), ('T2', 'WF'))}
        for k, c in res[g].items():
            print('secondary', g, k, f"{c['delta']:+.4f}", [round(v, 4) for v in c['ci']], 'p', round(c['p'], 3), flush=True)
    OUT['ladder_secondary'] = res


# ----------------------------------------------------------------------------- C: reliability
def stretch_windows(valid, record, k=10):
    """Per beat: 'init' (before the record's first valid template), 'during' (invalid stretch after it), 'pre' (the k
    valid beats before a stretch), 'post' (the first k beats after a stretch), 'steady' (other valid beats).
    Priority during > post > pre. Uses validity flags only (themselves causal); the labels are for analysis."""
    cat = np.full(len(valid), 'steady', dtype=object)
    stretches = []
    for r in np.unique(record):
        idx = np.flatnonzero(record == r)
        v = valid[idx]
        if not v.any():
            cat[idx] = 'init'
            continue
        f = int(np.argmax(v))
        cat[idx[:f]] = 'init'
        j = f
        while j < len(v):
            if not v[j]:
                s = j
                while j < len(v) and not v[j]:
                    j += 1
                stretches.append((r, idx[s], j - s))
                pre = [i for i in idx[max(f, s - k):s] if cat[i] == 'steady']
                cat[pre] = 'pre'
                cat[idx[s:j]] = 'during'
                post = [i for i in idx[j:j + k] if cat[i] in ('steady', 'pre')]
                cat[post] = 'post'
            else:
                j += 1
    return cat, stretches


def window_metrics(st, model, seeds, cat):
    out = {}
    for c in ('init', 'pre', 'during', 'post', 'steady'):
        m = cat == c
        comp = {A.CLASSES[k]: int(((st.y == k) & m).sum()) for k in range(5)}
        rows = []
        for s in seeds:
            cm = np.zeros((5, 5))
            np.add.at(cm, (st.y[m].astype(int), st.pred[(model, s)][m].astype(int)), 1)
            sc = A.scalars(cm)
            rows.append({k: sc[k] for k in ('N_to_V_rate', 'N_to_S_rate', 'V_recall', 'S_recall', 'macro_f1_NSV', 'V_precision')})
        out[c] = {'beats': int(m.sum()), 'composition': comp, **{k: float(np.nanmean([r[k] for r in rows])) for k in rows[0]}}
    return out


def cmd_reliability(st):
    v2 = cache(V2, ['t2_valid', 'sample', 'record'])
    v3 = cache(V3, ['t3_valid', 'sample', 'record'])
    assert np.array_equal(v2['sample'], st.sample) and np.array_equal(v3['sample'], st.sample)
    res = {}
    for name, valid, model in (('v2 (E602)', v2['t2_valid'], 'R0'), ('quarantine (P6-T2)', v3['t3_valid'], 'T2')):
        cat, stretches = stretch_windows(valid, st.record)
        lens = np.array([x[2] for x in stretches])
        secs = []
        for r, start, n in stretches:
            idx = np.flatnonzero(st.record == r)
            pos = int(np.searchsorted(idx, start))
            end = idx[min(pos + n, len(idx) - 1)]
            secs.append((st.sample[end] - st.sample[start]) / 360.0)
        first = {}
        for r in np.unique(st.record):
            idx = np.flatnonzero(st.record == r)
            v = valid[idx]
            k = int(np.argmax(v)) if v.any() else None
            first[r] = {'beats': k, 'seconds': None if k is None else float((st.sample[idx[k]] - st.sample[idx[0]]) / 360.0)}
        per_patient = {}
        for i, p in enumerate(st.patients):
            m = st.subject == p
            inv = m & ~valid
            nn = inv & (st.y == 0)
            per_patient[p[8:]] = {'validity_rate': float(valid[m].mean()), 'invalid_beats': int(inv.sum()),
                                  'invalid_share_of_V_beats': float((inv & (st.y == 2)).sum() / max(((st.y == 2) & m).sum(), 1)),
                                  'N_to_V_invalid_conf': float(np.mean([(st.pred[(model, s)][nn] == 2).mean() for s in CONF])) if nn.any() else None,
                                  'N_to_V_valid_conf': float(np.mean([(st.pred[(model, s)][m & valid & (st.y == 0)] == 2).mean() for s in CONF]))}
        res[name] = {'validity_rate': float(valid.mean()), 'stretches': int(len(lens)),
                     'stretch_beats': {'median': float(np.median(lens)), 'mean': float(lens.mean()), 'p90': float(np.quantile(lens, 0.9)),
                                       'max': int(lens.max()), 'histogram_edges': [1, 2, 5, 10, 20, 50, 100, 200, 500],
                                       'histogram': np.histogram(lens, bins=[1, 2, 5, 10, 20, 50, 100, 200, 500, 10000])[0].tolist()},
                     'stretch_seconds_median': float(np.median(secs)), 'stretch_seconds_p90': float(np.quantile(secs, 0.9)),
                     'first_valid_median_beats': float(np.median([f['beats'] for f in first.values() if f['beats'] is not None])),
                     'first_valid_median_seconds': float(np.median([f['seconds'] for f in first.values() if f['seconds'] is not None])),
                     'first_valid_max_seconds': float(np.max([f['seconds'] for f in first.values() if f['seconds'] is not None])),
                     'windows': {g: window_metrics(st, model, seeds, cat) for g, seeds in GROUPS},
                     'per_patient': per_patient, 'lengths': lens.tolist()}
        OUT.setdefault('_cats', {})[name] = cat
        print('reliability', name, res[name]['validity_rate'], res[name]['stretch_beats']['median'],
              {c: round(v['N_to_V_rate'], 3) for c, v in res[name]['windows']['confirmation'].items()}, flush=True)
    OUT['reliability'] = res


# ----------------------------------------------------------------------------- C: fallbacks and abstention
def abstain_scores(st, name, seeds, rule, valid):
    """6-column confusion per patient (column 5 = abstain). Abstained beats stay in every denominator."""
    cms = {}
    for s in seeds:
        pt = st.pred[('T2', s)].copy()
        if rule == 'ABST-1':
            pt[~valid] = 5
        else:
            h = st.scores[('H0', s)]
            alt = np.where(h.max(1) >= 0.5, h.argmax(1), 5)
            pt[~valid] = alt[~valid]
        cm = np.zeros((len(st.patients), 5, 6), dtype=np.int64)
        np.add.at(cm, (st.pid, st.y.astype(int), pt.astype(int)), 1)
        cms[s] = cm
    return cms


def metrics6(C):
    """C (..., 5, 6). F1 = 2tp / (support + predicted); support includes abstained beats, predicted excludes them."""
    C = np.asarray(C, dtype=float)
    tp = np.diagonal(C[..., :5], axis1=-2, axis2=-1)
    sup, pred = C.sum(-1), C[..., :5].sum(-2)
    with np.errstate(invalid='ignore', divide='ignore'):
        f1 = np.where(sup > 0, 2 * tp / (sup + pred), np.nan)
        return {'supported_macro_f1': f1[..., :4].mean(-1), 'NSV': f1[..., :3].mean(-1),
                'S_recall': tp[..., 1] / sup[..., 1], 'V_recall': tp[..., 2] / sup[..., 2],
                'N_to_S': C[..., 0, 1] / sup[..., 0], 'N_to_V': C[..., 0, 2] / sup[..., 0],
                'coverage': 1 - C[..., :, 5].sum(-1) / C.sum((-1, -2)),
                'abstained_by_class': C[..., :, 5] / np.maximum(sup, 1),
                'V_precision': tp[..., 2] / np.maximum(pred[..., 2], 1)}


def cmd_fallback(st):
    v3 = cache(V3, ['t3_valid', 't3_extra', 'sample'])
    v2 = cache(V2, ['t2_valid', 'sample'])
    assert np.array_equal(v3['sample'], st.sample)
    valid, conf, valid2 = v3['t3_valid'], v3['t3_extra'][:, 4].astype(float), v2['t2_valid']
    assert np.all(conf[~valid] == 0) and np.all((conf >= 0) & (conf <= 1))
    for s in ALL6:
        t2, h0 = st.scores[('T2', s)], st.scores[('H0', s)]
        st.put('FB-WF', s, p7.switch_scores(t2, st.scores[('WF', s)], valid), f'FB-WF s{s}')
        st.put('FB-RR', s, p7.switch_scores(t2, st.scores[('RR', s)], valid), f'FB-RR s{s}')
        st.put('FB-RRWF', s, p7.switch_scores(t2, h0, valid), f'FB-RRWF s{s}')
        st.put('FB-CONF', s, conf[:, None] * t2 + (1 - conf[:, None]) * h0, f'FB-CONF s{s}')
        st.put('FB-E602', s, p7.switch_scores(st.scores[('R0', s)], h0, valid2), f'FB-E602 s{s}')
        for m in ('T2', 'R0', 'FB-WF', 'FB-RR', 'FB-RRWF', 'FB-CONF', 'FB-E602'):
            st.put(f'{m}|inv', s, st.scores[(m, s)], '', mask=~valid)
    res = {'comparisons': {}, 'levels': {}, 'invalid_beats': {}, 'abstention': {}, 'confidence_on_valid': {
        'median': float(np.median(conf[valid])), 'q10': float(np.quantile(conf[valid], 0.1))}}
    for g, seeds in GROUPS:
        res['comparisons'][g] = {}
        for m in ('FB-WF', 'FB-RR', 'FB-CONF', 'FB-RRWF'):
            res['comparisons'][g][f'{m}|T2'] = comparison(st, m, 'T2', seeds)
        res['comparisons'][g]['FB-E602|R0'] = comparison(st, 'FB-E602', 'R0', seeds)
        res['levels'][g] = {m: level(st, m, seeds) for m in ('T2', 'R0', 'FB-WF', 'FB-RR', 'FB-RRWF', 'FB-CONF', 'FB-E602')}
        res['invalid_beats'][g] = {m: {k: v for k, v in P.summary_rows(st, f'{m}|inv', seeds).items() if k != 'confusion_sum_over_seeds'}
                                   for m in ('T2', 'R0', 'FB-WF', 'FB-RR', 'FB-RRWF', 'FB-CONF', 'FB-E602')}
        W = P.W()
        base = {s: np.concatenate([st.load('T2', s), np.zeros((len(st.patients), 5, 1), dtype=np.int64)], axis=2) for s in seeds}
        res['abstention'][g] = {}
        for rule in ('ABST-1', 'ABST-2'):
            cms = abstain_scores(st, rule, seeds, rule, valid)
            obs = {k: float(np.mean([np.asarray(metrics6(cms[s].sum(0))[k]).mean() if k != 'abstained_by_class' else 0 for s in seeds]))
                   for k in ('supported_macro_f1', 'NSV', 'S_recall', 'V_recall', 'N_to_S', 'N_to_V', 'coverage', 'V_precision')}
            obs['abstained_share_by_class'] = dict(zip(A.CLASSES, np.mean([metrics6(cms[s].sum(0))['abstained_by_class'] for s in seeds], axis=0).round(4).tolist()))
            ref = {k: float(np.mean([metrics6(base[s].sum(0))[k] for s in seeds])) for k in ('supported_macro_f1', 'NSV', 'N_to_V', 'V_recall', 'S_recall')}
            boot = {}
            for k in ('supported_macro_f1', 'NSV', 'N_to_V'):
                bx = np.mean([metrics6((W @ cms[s].reshape(22, 30).astype(float)).reshape(-1, 5, 6))[k] for s in seeds], axis=0)
                br = np.mean([metrics6((W @ base[s].reshape(22, 30).astype(float)).reshape(-1, 5, 6))[k] for s in seeds], axis=0)
                d = (bx - br)[np.isfinite(bx - br)]
                boot[k] = [float(np.quantile(d, 0.025)), float(np.quantile(d, 0.975))]
            # selective view: answered beats only (reported next to, never instead of, the full-denominator view)
            sel = {}
            for s in seeds:
                c = cms[s].sum(0)[:, :5]
                sel.setdefault('rows', []).append(A.scalars(c))
            selective = {k: float(np.nanmean([r[k] for r in sel['rows']])) for k in ('macro_f1_supported', 'macro_f1_NSV', 'N_to_V_rate', 'V_recall', 'S_recall')}
            res['abstention'][g][rule] = {'full_denominator': obs, 'T2_reference': ref, 'delta_ci95': boot, 'answered_beats_only': selective}
        for k, c in res['comparisons'][g].items():
            print('fallback', g, k, f"{c['delta']:+.4f}", [round(v, 4) for v in c['ci']], 'p', round(c['p'], 3),
                  'failed', [x.split('_')[0] for x, ok in c['gates'].items() if not ok], flush=True)
        print('abstention', g, json.dumps({r: res['abstention'][g][r]['full_denominator'] for r in res['abstention'][g]})[:600], flush=True)
    holm_family(res['comparisons'], ['FB-WF|T2', 'FB-RR|T2', 'FB-CONF|T2'])
    # per-window behaviour of the fallbacks around quarantine stretches
    cat = OUT.get('_cats', {}).get('quarantine (P6-T2)')
    if cat is None:
        cat, _ = stretch_windows(valid, st.record)
    res['windows'] = {g: {m: window_metrics(st, m, seeds, cat) for m in ('T2', 'FB-WF', 'FB-RR', 'FB-RRWF', 'FB-CONF')} for g, seeds in GROUPS}
    res['per_patient_invalid_N_to_V'] = {}
    for p in st.patients:
        m = (st.subject == p) & ~valid & (st.y == 0)
        if m.sum() >= 20:
            res['per_patient_invalid_N_to_V'][p[8:]] = {'beats': int(m.sum()), **{mm: float(np.mean([(st.pred[(mm, s)][m] == 2).mean() for s in CONF]))
                                                                                  for mm in ('T2', 'FB-WF', 'FB-RR', 'FB-RRWF', 'FB-CONF')}}
    OUT['fallback'] = res


# ----------------------------------------------------------------------------- D: error attribution
def cmd_attribution(st):
    from ecgml.p6template import qrs_width
    d = cache(V3, ['windows_mv', 't3_z', 't3_valid', 't3_accepted', 'rr2', 'timing', 'sample', 'record', 'y'])
    assert np.array_equal(d['sample'], st.sample)
    z = zscore(d['windows_mv'])
    valid = d['t3_valid']
    t = d['t3_z']
    zc, tc = z - z.mean(1, keepdims=True), t - t.mean(1, keepdims=True)
    corr = (zc * tc).sum(1) / np.maximum(np.sqrt((zc ** 2).sum(1) * (tc ** 2).sum(1)), 1e-12)
    corr[~valid] = np.nan
    ref = p7.rr_ref_block({'sample': st.sample, 'record': st.record}, 360)[:, 0]
    base = d['rr2'][:, 0]
    # non-N beats among the last 20 admitted template beats (admitted at least two beats earlier: quarantine admits j when j+1 arrives)
    contam = np.zeros(len(st.y), dtype=int)
    for r in np.unique(st.record):
        idx = np.flatnonzero(st.record == r)
        adm = []
        for k, i in enumerate(idx):  # approximation: bootstrap admissions are treated like ordinary ones
            if k >= 2 and d['t3_accepted'][idx[k - 2]]:
                adm.append(int(st.y[idx[k - 2]]))
            contam[i] = sum(1 for lab in adm[-20:] if lab != 0)
    width = qrs_width(z, 90, 360) * 1000 / 360
    ptp = d['windows_mv'].max(1) - d['windows_mv'].min(1)
    seg = np.abs(d['windows_mv'][:, 90 - 22:90 + 22] - np.median(d['windows_mv'], axis=1, keepdims=True))
    offset_ms = (seg.argmax(1) - 22) * 1000 / 360
    # patient-level distribution shift and alignment on N beats
    pat = {}
    for p in st.patients:
        m = (st.subject == p) & (st.y == 0)
        pat[p] = {'qrs_width_ms': float(np.median(width[m])), 'ptp_mv': float(np.median(ptp[m])),
                  'pre_rr_s': float(np.median(d['timing'][m, 0])), 'r_offset_ms': float(np.median(offset_ms[m]))}
    shift = {}
    for p in FOCUS:
        others = [q for q in st.patients if q != p]
        shift[p[8:]] = {}
        for k in ('qrs_width_ms', 'ptp_mv', 'pre_rr_s', 'r_offset_ms'):
            vals = np.array([pat[q][k] for q in others])
            lo, hi = np.quantile(vals, [0.05, 0.95])
            shift[p[8:]][k] = {'patient': pat[p][k], 'others_p5': float(lo), 'others_p95': float(hi), 'outside': bool(pat[p][k] < lo or pat[p][k] > hi)}
    attrs = {'rhythm adaptation (baseline adapted, reference premature)': (base >= 0.85) & (ref < 0.85),
             'not premature at all': (base >= 0.85) & (ref >= 0.85),
             'premature vs baseline': base < 0.85,
             'template invalid': ~valid,
             'morphology like template (corr >= 0.95)': corr >= 0.95,
             'morphology unlike template (corr < 0.80)': corr < 0.80,
             'template contaminated (>= 1 non-N in last 20 admitted)': contam >= 1}
    res = {'patient_shift': shift}
    for p in FOCUS:
        m_p = st.subject == p
        res[p[8:]] = {}
        for etype, cls, wrong in (('missed S', 1, None), ('missed V', 2, None), ('N->V', 0, 2), ('N->S', 0, 1)):
            base_m = m_p & (st.y == cls)
            if base_m.sum() < 10:
                continue
            err_rate, ok_rate, n_err = {}, {}, []
            for s in CONF:
                pr = st.pred[('T2', s)]
                err = base_m & ((pr != cls) if wrong is None else (pr == wrong))
                okm = base_m & ((pr == cls) if wrong is None else (pr == 0))
                n_err.append(int(err.sum()))
                for a, am in attrs.items():
                    err_rate.setdefault(a, []).append(float((am & err).sum() / max(err.sum(), 1)))
                    ok_rate.setdefault(a, []).append(float((am & okm).sum() / max(okm.sum(), 1)))
                rr_right = [(st.pred[('RR', s)][err] == (cls if wrong is None else 0)).mean() if err.any() else np.nan]
                err_rate.setdefault('_rr_only_correct_on_these_errors', []).extend(rr_right)
            res[p[8:]][etype] = {'beats': int(base_m.sum()), 'errors_per_seed': float(np.mean(n_err)),
                                 'share_among_errors': {a: float(np.mean(v)) for a, v in err_rate.items() if not a.startswith('_')},
                                 'share_among_correct': {a: float(np.mean(v)) for a, v in ok_rate.items()},
                                 'rr_only_model_correct_on_these_errors': float(np.nanmean(err_rate['_rr_only_correct_on_these_errors']))}
        print('attribution', p, json.dumps({k: (v['errors_per_seed'], round(v['rr_only_model_correct_on_these_errors'], 2)) for k, v in res[p[8:]].items()}), flush=True)
    OUT['attribution'] = res


# ----------------------------------------------------------------------------- figures
def cmd_figures(st):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    blue, orange, ink, ink2, surface, grid = '#2a78d6', '#eb6834', '#0b0b0b', '#52514e', '#fcfcfb', '#e6e5e0'

    def style(ax):
        ax.set_facecolor(surface)
        for s in ('top', 'right'):
            ax.spines[s].set_visible(False)
        for s in ('left', 'bottom'):
            ax.spines[s].set_color('#c3c2b7')
        ax.tick_params(colors=ink2, labelsize=8)
        ax.grid(axis='x', color=grid, linewidth=0.6)
        ax.set_axisbelow(True)

    # 1. forest plot (confirmation seeds), supported macro F1 and N,S,V macro F1
    lad, fb = OUT['ladder']['comparisons']['confirmation'], OUT['fallback']['comparisons']['confirmation']
    rows = [('waveform-only vs RR-only', lad['WF|RR']), ('RR + waveform vs RR-only', lad['H0|RR']), ('RR + waveform vs waveform-only', lad['H0|WF']),
            ('E602 template vs RR + waveform', lad['R0|H0']), ('FB-WF vs P6-T2', fb['FB-WF|T2']), ('FB-RR vs P6-T2', fb['FB-RR|T2']),
            ('FB-CONF vs P6-T2', fb['FB-CONF|T2']), ('FB-RRWF (= P7-SW) vs P6-T2', fb['FB-RRWF|T2'])]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True, facecolor=surface)
    for ax, (key, ci, title) in zip(axes, (('delta', 'ci', 'Supported macro F1 (N, S, V, F)'), ('delta_NSV', 'ci_NSV', 'Macro F1 over N, S, V'))):
        style(ax)
        for i, (lab, c) in enumerate(rows):
            y = len(rows) - 1 - i
            col = blue if i < 4 else orange
            ax.plot(c[ci], [y, y], color=col, linewidth=2, solid_capstyle='round')
            ax.plot([c[key]], [y], 'o', color=col, markersize=7, markeredgecolor=surface, markeredgewidth=1.5)
        ax.axvline(0, color=ink2, linewidth=1, linestyle='--')
        ax.set_title(title, loc='left', fontsize=10, color=ink)
        ax.set_xlabel('paired difference, 95 % patient-bootstrap CI', fontsize=8.5, color=ink2)
    axes[0].set_yticks(range(len(rows)))
    axes[0].set_yticklabels([r[0] for r in rows][::-1], fontsize=8.5, color=ink)
    fig.suptitle('Confirmation seeds 3/4/5 — information ladder (blue) and template fallbacks (orange)', x=0.01, ha='left', fontsize=11, color=ink)
    fig.tight_layout()
    fig.savefig(FIG / 'round2_forest_confirmation.png', dpi=150, facecolor=surface)
    plt.close(fig)

    # 2. invalid-stretch lengths and N->V around stretches
    rel = OUT['reliability']
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), facecolor=surface)
    ax = axes[0]
    style(ax)
    edges = ['1', '2–4', '5–9', '10–19', '20–49', '50–99', '100–199', '200–499', '≥500']
    x = np.arange(len(edges))
    for off, (name, col) in zip((-0.2, 0.2), (('v2 (E602)', blue), ('quarantine (P6-T2)', orange))):
        ax.bar(x + off, rel[name]['stretch_beats']['histogram'], width=0.38, color=col, label=name, edgecolor=surface)
    ax.set_xticks(x)
    ax.set_xticklabels(edges, fontsize=7.5, color=ink2, rotation=35, ha='right')
    ax.set_xlabel('invalid-stretch length (beats)', fontsize=8.5, color=ink2)
    ax.set_ylabel('stretches', fontsize=8.5, color=ink2)
    ax.grid(axis='y', color=grid)
    ax.legend(frameon=False, fontsize=8)
    ax.set_title('Invalid-template stretches', loc='left', fontsize=10, color=ink)
    ax = axes[1]
    style(ax)
    cats = ['init', 'pre', 'during', 'post', 'steady']
    fbw = OUT['fallback']['windows']['confirmation']
    for off, (m, col, lab) in zip((-0.28, 0.0, 0.28), (('T2', orange, 'P6-T2'), ('FB-RRWF', blue, 'fallback: RR + waveform (FB-RRWF)'),
                                                         ('FB-RR', '#1baf7a', 'fallback: RR-only (FB-RR)'))):
        ax.bar(np.arange(5) + off, [fbw[m][c]['N_to_V_rate'] for c in cats], width=0.26, color=col, label=lab, edgecolor=surface)
    ax.set_xticks(np.arange(5))
    ax.set_xticklabels(['record\nstart', '10 beats\nbefore', 'during\nstretch', '10 beats\nafter', 'other\nvalid'], fontsize=7.5, color=ink2)
    ax.set_ylabel('normal beats called V', fontsize=8.5, color=ink2)
    ax.set_ylim(0, 0.43)
    ax.grid(axis='y', color=grid)
    ax.legend(frameon=False, fontsize=8)
    ax.set_title('False V alarms around quarantine stretches (seeds 3/4/5)', loc='left', fontsize=10, color=ink)
    fig.tight_layout()
    fig.savefig(FIG / 'round2_template_reliability.png', dpi=150, facecolor=surface)
    plt.close(fig)

    # 3. coverage / error trade-off (confirmation)
    fig, ax = plt.subplots(figsize=(6.5, 4.2), facecolor=surface)
    style(ax)
    ax.grid(axis='y', color=grid)
    lv = OUT['fallback']['levels']['confirmation']
    pts = [(n, 1.0, lv[m]['N_to_V_rate'], lv[m]['V_recall']) for n, m in (('P6-T2', 'T2'), ('E602', 'R0'), ('FB-WF', 'FB-WF'), ('FB-RR', 'FB-RR'),
                                                                          ('FB-RRWF', 'FB-RRWF'), ('FB-CONF', 'FB-CONF'))]
    for rule in ('ABST-1', 'ABST-2'):
        o = OUT['fallback']['abstention']['confirmation'][rule]['full_denominator']
        pts.append((rule, o['coverage'], o['N_to_V'], o['V_recall']))
    offs = {'P6-T2': (6, -3, 'left'), 'E602': (6, -3, 'left'), 'FB-WF': (6, 4, 'left'), 'FB-CONF': (0, 9, 'center'), 'FB-RRWF': (6, -11, 'left'),
            'FB-RR': (-6, -11, 'right'), 'ABST-1': (6, -3, 'left'), 'ABST-2': (-6, 7, 'right')}
    for n, cov, nv, vr in pts:
        ax.plot(nv, vr, 'o', color=orange if n.startswith('ABST') else blue, markersize=7, markeredgecolor=surface, markeredgewidth=1.2)
        dx, dy, ha = offs[n]
        lab = n + (f' ({100 * cov:.0f} % answered)' if n.startswith('ABST') else '')
        ax.annotate(lab, (nv, vr), textcoords='offset points', xytext=(dx, dy), fontsize=7.5, color=ink, ha=ha)
    ax.set_xlabel('N→V false-alarm rate (all beats in the denominator)', fontsize=8.5, color=ink2)
    ax.set_ylabel('V recall (abstained V beats count as missed)', fontsize=8.5, color=ink2)
    ax.set_title('Fallback (blue, every beat answered) and abstention (orange), seeds 3/4/5', loc='left', fontsize=10, color=ink)
    fig.tight_layout()
    fig.savefig(FIG / 'round2_fallback_tradeoff.png', dpi=150, facecolor=surface)
    plt.close(fig)
    print('figures written', flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('command', choices=['all', 'lr', 'ladder', 'secondary', 'reliability', 'fallback', 'attribution', 'figures'])
    a = ap.parse_args()
    RES.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    if JSON.exists():
        OUT.update(json.loads(JSON.read_text(encoding='utf-8')))
    st = store()
    cmds = ['lr', 'ladder', 'secondary', 'reliability', 'fallback', 'attribution', 'figures'] if a.command == 'all' else [a.command]
    for c in cmds:
        t = time.time()
        globals()[f'cmd_{c}'](st)
        print(f'== {c} done in {time.time() - t:.0f} s', flush=True)
        JSON.write_text(json.dumps({k: v for k, v in OUT.items() if not k.startswith('_')}, indent=1, default=A.to_builtin), encoding='utf-8')


if __name__ == '__main__':
    main()
