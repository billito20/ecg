"""Phase 8 driver (phase8/PREREGISTRATION.md). Development records only; never the test partition, INCART or SVDB.

  detect     QRS detector vs reference annotations on the 23 development records (EC57-style, +-150 ms)
  e2e        end-to-end out-of-fold FB-RR: expert vs detected beat positions, clean and noise-stressed, +/- quality rule
  rounds     improvement candidates C1-C3 (no training) vs the Phase-7 baseline
  report     leaderboard and tables

    .venv-gpu\\Scripts\\python.exe scripts\\phase8.py detect|e2e|rounds|report
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import phase7_analysis as P  # noqa: E402  (phase7 engine root + hooks; used read-only)
import numpy as np  # noqa: E402

from ecgml import p4engine as E, p7, p7deploy as D, p8qrs as Q  # noqa: E402
from ecgml.common import load_json  # noqa: E402
from ecgml.labels import LabelMap  # noqa: E402
from ecgml.preprocess import load_lead  # noqa: E402

A = P.A
OUT = ROOT / 'phase8'
RES = OUT / 'results'
CFG = load_json(ROOT / 'phase6' / 'final' / 'P6-T2' / 's42.json')['config']
PRE = E.preprocess_for(CFG['data'])
NOISE = ['CLEAN', 'BW', 'MAINS', 'EMG', 'MOTION', 'LEADOFF']
import os  # noqa: E402
TAG = os.environ.get('PHASE8_TAG', '')          # '' = Phase-7 template models; '_C4' = round-C4 models
T2_DIR = os.environ.get('PHASE8_T2_DIR')       # run directory of the template-path fold models (default: Phase 6)


def dev_records():
    m = load_json(ROOT / 'data' / 'splits' / 'split_manifest.json')['partitions']
    return sorted(m['train']['records'] + m['validation']['records'])


def annotated(rec):
    raw, samples, sym = load_lead(rec, PRE)
    lm = LabelMap()
    ok = np.array([lm.is_beat(s) for s in sym])
    return raw, samples[ok], np.array([lm.index(s) for s in np.asarray(sym)[ok]])


def save(name, obj):
    (RES / name).write_text(json.dumps(obj, indent=1, default=A.to_builtin), encoding='utf-8')


# ----------------------------------------------------------------------------- detector evaluation
def cmd_detect():
    rows, tot = [], {'tp': 0, 'fp': 0, 'fn': 0}
    errs, lat = [], []
    for rec in dev_records():
        raw, ann, _ = annotated(rec)
        t0 = time.time()
        det, dec = Q.detect_qrs(raw)
        sec = time.time() - t0
        lo = 2 * Q.FS                                    # warm-up excluded from both sides
        ann_s, det_s, dec_s = ann[ann >= lo], det[det >= lo], dec[det >= lo]
        d2a, a2d = Q.match(det_s, ann_s)
        tp, fp, fn = int((d2a >= 0).sum()), int((d2a < 0).sum()), int((a2d < 0).sum())
        e = det_s[d2a >= 0] - ann_s[d2a[d2a >= 0]]
        errs.append(e)
        lat.append(dec_s - det_s)
        rows.append({'record': rec, 'annotated': len(ann_s), 'detected': len(det_s), 'TP': tp, 'FP': fp, 'FN': fn,
                     'sensitivity': tp / max(tp + fn, 1), 'ppv': tp / max(tp + fp, 1), 'median_error_ms': float(np.median(e) * 1000 / Q.FS),
                     'p95_abs_error_ms': float(np.quantile(np.abs(e), 0.95) * 1000 / Q.FS), 'runtime_s': round(sec, 2)})
        for k, v in (('tp', tp), ('fp', fp), ('fn', fn)):
            tot[k] += v
        print(f"{rec}: Se {rows[-1]['sensitivity']:.4f} +P {rows[-1]['ppv']:.4f} FP {fp} FN {fn} err {rows[-1]['median_error_ms']:+.1f} ms", flush=True)
    e, l = np.concatenate(errs), np.concatenate(lat)
    summ = {'records': len(rows), 'TP': tot['tp'], 'FP': tot['fp'], 'FN': tot['fn'], 'sensitivity': tot['tp'] / (tot['tp'] + tot['fn']),
            'ppv': tot['tp'] / (tot['tp'] + tot['fp']), 'timing_error_ms': {'median': float(np.median(e) * 1000 / Q.FS), 'mean': float(e.mean() * 1000 / Q.FS),
                                                                             'p95_abs': float(np.quantile(np.abs(e), 0.95) * 1000 / Q.FS),
                                                                             'share_within_10ms': float(np.mean(np.abs(e) <= 0.010 * Q.FS))},
            'decision_delay_ms': {'median': float(np.median(l) * 1000 / Q.FS), 'p95': float(np.quantile(l, 0.95) * 1000 / Q.FS), 'max': float(l.max() * 1000 / Q.FS)},
            'worst_records': sorted(rows, key=lambda r: r['sensitivity'] + r['ppv'])[:5]}
    A.write_csv(RES / 'qrs_detector_per_record.csv', rows)
    save('qrs_detector.json', summ)
    print(json.dumps({k: v for k, v in summ.items() if k != 'worst_records'}, indent=1))


# ----------------------------------------------------------------------------- end-to-end (out of fold)
MODELS = {}


def fold_models(kind, seed, k):
    key = (kind, seed, k)
    if key not in MODELS:
        run = (Path(T2_DIR) if T2_DIR else P.t2_run(seed)) if kind == 't2' else ROOT / 'phase7' / 'runs' / 'P7-RR'
        MODELS[key] = p7.fold_model(run, seed, k + 1)[:2]
    return MODELS[key]


def predict(d, k, ref, seeds):
    import torch
    fac = D.adapt_factors(d['record'], d['t3_valid'], d['t3_z'], d['t3_ptp'], ref, 'gain')
    da = D.apply_factors(d, fac)
    out = np.zeros((len(seeds), len(d['sample']), 5), dtype=np.float32)
    for j, s in enumerate(seeds):
        res = []
        for kind, dd in (('t2', da), ('rr', d)):
            net, inp = fold_models(kind, s, k)
            inp.pre = PRE
            b, sd = inp.tensors(dd)
            with torch.no_grad():
                res.append(torch.softmax(net(b, sd), 1).numpy())
        out[j] = np.where(np.asarray(d['t3_valid'], bool)[:, None], res[0], res[1])
    return out


def cmd_e2e():
    st = P.Store()
    seeds = P.ALL6
    fold_of = {p: k for k, fl in enumerate(E.folds()) for p in fl}
    nom, _ = E.load_data('c182a65af0b3')
    refs = {k: D.reference_range(nom['t3_ptp'], nom['t3_valid'], nom['subject'], [p for p in np.unique(nom['subject']) if p not in fl])
            for k, fl in enumerate(E.folds())}
    oof_ref = np.stack([np.where(nom['t3_valid'][:, None], np.load(ROOT / 'phase7' / 'runs' / 'P7-ADAPT' / f'NOM_gain_s{s}.npz')['scores'],
                                 np.load(ROOT / 'phase7' / 'runs' / 'P7-RR' / f'oof_s{s}.npz')['scores']) for s in seeds])
    n = len(st.y)
    summary = {}
    for cond in NOISE:
        t0 = time.time()
        res = {pos: {'pred': np.full((len(seeds), n), -1, np.int8), 'p': np.zeros((len(seeds), n, 5), np.float16),
                     'flag': np.zeros(n, bool), 'path_template': np.zeros(n, bool)} for pos in ('expert', 'detected')}
        false = {'record': [], 'subject': [], 'pred': [], 'flag': []}
        hours, det_stats = 0.0, {'TP': 0, 'FP': 0, 'FN': 0}
        for ri, rec in enumerate(dev_records()):
            raw, ann, _ = annotated(rec)
            x = Q.add_noise(raw, cond, seed=1000 + ri)
            ev = np.flatnonzero(st.record == rec)
            subj = st.subject[ev[0]]
            k = fold_of[subj]
            ai = np.searchsorted(ann, st.sample[ev])
            assert np.array_equal(ann[ai], st.sample[ev])
            span = (st.sample[ev[0]], st.sample[ev[-1]])
            hours += (span[1] - span[0]) / Q.FS / 3600
            # expert positions
            d, _ = D.prepare_from_signal(x, ann, Q.FS, CFG)
            pr = predict(d, k, refs[k], seeds)
            res['expert']['pred'][:, ev] = pr[:, ai].argmax(2)
            res['expert']['p'][:, ev] = pr[:, ai]
            res['expert']['flag'][ev] = Q.quality_flags(x, ann)[ai]
            res['expert']['path_template'][ev] = d['t3_valid'][ai]
            # detected positions
            det, _ = Q.detect_qrs(x)
            det = det[(det >= 0) & (det < len(x))]
            dd, _ = D.prepare_from_signal(x, det, Q.FS, CFG)
            prd = predict(dd, k, refs[k], seeds)
            qf = Q.quality_flags(x, det)
            d2a, a2d = Q.match(det, ann)
            for j, e in enumerate(ev):
                m = a2d[ai[j]]
                if m >= 0:
                    res['detected']['pred'][:, e] = prd[:, m].argmax(1)
                    res['detected']['p'][:, e] = prd[:, m]
                    res['detected']['flag'][e] = qf[m]
                    res['detected']['path_template'][e] = dd['t3_valid'][m]
            in_span = (det >= span[0] - int(0.15 * Q.FS)) & (det <= span[1] + int(0.15 * Q.FS))
            fb = np.flatnonzero((d2a < 0) & in_span)
            false['record'] += [rec] * len(fb)
            false['subject'] += [subj] * len(fb)
            false['pred'].append(prd[:, fb].argmax(2))
            false['flag'].append(qf[fb])
            det_stats['TP'] += int(((a2d[ai] >= 0)).sum())
            det_stats['FN'] += int((a2d[ai] < 0).sum())
            det_stats['FP'] += len(fb)
        false['pred'] = np.concatenate(false['pred'], axis=1) if false['pred'] else np.zeros((len(seeds), 0), np.int8)
        false['flag'] = np.concatenate(false['flag']) if false['flag'] else np.zeros(0, bool)
        if cond == 'CLEAN' and not TAG:
            diff = np.abs(res['expert']['p'].astype(np.float32) - oof_ref).max()
            agree = float((res['expert']['pred'] == oof_ref.argmax(2)).mean())
            summary['clean_expert_vs_saved_oof'] = {'max_abs_diff': float(diff), 'argmax_agreement': agree}
            print('clean expert vs saved Phase-7 OOF:', summary['clean_expert_vs_saved_oof'], flush=True)
        np.savez_compressed(RES / f'e2e_{cond}{TAG}.npz', **{f'{pos}_{k}': v for pos in res for k, v in res[pos].items()},
                            false_record=np.array(false['record']), false_subject=np.array(false['subject']),
                            false_pred=false['pred'], false_flag=false['flag'], hours=hours, seeds=np.array(seeds))
        summary[cond] = {'hours': hours, 'detector_on_eval_beats': det_stats, 'minutes': round((time.time() - t0) / 60, 1)}
        print(cond, summary[cond], flush=True)
    save(f'e2e_run{TAG}.json', summary)


# ----------------------------------------------------------------------------- metrics with missed / abstained beats
def m6(C):
    """C (..., 5, 6): column 5 = missed or abstained (kept in support, never a prediction)."""
    C = np.asarray(C, dtype=float)
    tp = np.diagonal(C[..., :5], axis1=-2, axis2=-1)
    sup, pred = C.sum(-1), C[..., :5].sum(-2)
    with np.errstate(invalid='ignore', divide='ignore'):
        f1 = np.where(sup > 0, 2 * tp / (sup + pred), np.nan)
        prec = np.where(pred > 0, tp / pred, np.nan)
        rec = tp / sup
    return {'supported_macro_f1': f1[..., :4].mean(-1), 'macro_f1_NSV': f1[..., :3].mean(-1),
            **{f'{c}_precision': prec[..., i] for i, c in enumerate('NSVF')}, **{f'{c}_recall': rec[..., i] for i, c in enumerate('NSVF')},
            'N_to_S': C[..., 0, 1] / sup[..., 0], 'N_to_V': C[..., 0, 2] / sup[..., 0], 'N_to_F': C[..., 0, 3] / sup[..., 0],
            'answered': 1 - C[..., :, 5].sum(-1) / C.sum((-1, -2))}


def patient_tables(st, pred, flag, use_quality, seeds_idx, false_pred, false_flag, false_subject):
    """Per seed: confusion (22, 5, 6) and alarms per patient (true-N beats predicted non-N + false beats predicted non-N)."""
    out = []
    for j in seeds_idx:
        p = pred[j].astype(int).copy()
        p[p < 0] = 5
        if use_quality:
            p[flag] = 5
        cm = np.zeros((len(st.patients), 5, 6), dtype=np.int64)
        np.add.at(cm, (st.pid, st.y.astype(int), p), 1)
        fp = false_pred[j].astype(int) if false_pred.size else np.zeros(0, int)
        alarm_false = (fp != 0) & ~(false_flag if use_quality else np.zeros(len(fp), bool))
        fa = np.zeros(len(st.patients))
        if len(fp):
            np.add.at(fa, np.searchsorted(st.patients, false_subject), alarm_false)
        alarms = cm[:, 0, 1:5].sum(1) + fa
        vfa = cm[:, 0, 2] + (np.bincount(np.searchsorted(st.patients, false_subject), weights=((fp == 2) & alarm_false), minlength=len(st.patients)) if len(fp) else 0)
        out.append((cm, alarms, vfa))
    return out


def patient_hours(st):
    h = np.zeros(len(st.patients))
    for r in np.unique(st.record):
        m = st.record == r
        h[st.pid[m][0]] += (st.sample[m].max() - st.sample[m].min()) / Q.FS / 3600
    return h


def summarise(st, tabs, hours):
    cm = np.mean([t[0].sum(0) for t in tabs], axis=0)
    mm = {k: float(np.mean([m6(t[0].sum(0))[k] for t in tabs])) for k in m6(cm)}
    mm['alarms_per_hour'] = float(np.mean([t[1].sum() for t in tabs]) / hours.sum())
    mm['V_alarms_per_hour'] = float(np.mean([np.sum(t[2]) for t in tabs]) / hours.sum())
    return mm


def boot_delta(st, tabs_x, tabs_r, hours, W):
    """Patient-cluster bootstrap of x - r for macro F1 N,S,V and alarms/hour (same resample for both)."""
    def stat(tabs):
        nsv = np.mean([m6((W @ t[0].reshape(len(st.patients), 30)).reshape(-1, 5, 6))['macro_f1_NSV'] for t in tabs], axis=0)
        aph = np.mean([(W @ t[1]) / (W @ hours) for t in tabs], axis=0)
        return nsv, aph
    (nx, ax), (nr, ar) = stat(tabs_x), stat(tabs_r)
    q = lambda v: [float(np.nanquantile(v, 0.025)), float(np.nanquantile(v, 0.975))]  # noqa: E731
    return {'d_NSV_ci': q(nx - nr), 'd_alarms_per_hour_ci': q(ax - ar)}


def cmd_metrics():
    st = P.Store()
    hours = patient_hours(st)
    W = P.W()
    seeds = P.ALL6
    groups = {'confirmation': [seeds.index(s) for s in P.CONF], 'selection': [seeds.index(s) for s in P.SEL]}
    out = {}
    for cond in NOISE:
        z = np.load(RES / f'e2e_{cond}{TAG}.npz')
        assert abs(float(z['hours']) - hours.sum()) < 1e-6
        for pos in ('expert', 'detected'):
            for q in (False, True):
                fp_ = z['false_pred'] if pos == 'detected' else np.zeros((len(seeds), 0), np.int8)
                ff_ = z['false_flag'] if pos == 'detected' else np.zeros(0, bool)
                fs_ = z['false_subject'] if pos == 'detected' else np.zeros(0, '<U15')
                for g, gi in groups.items():
                    tabs = patient_tables(st, z[f'{pos}_pred'], z[f'{pos}_flag'], q, gi, fp_, ff_, fs_)
                    key = f'{cond}|{pos}|{"quality" if q else "no-quality"}|{g}'
                    out[key] = summarise(st, tabs, hours)
                    out[key]['_tabs'] = tabs
        print(cond, {g: (round(out[f'{cond}|detected|no-quality|{g}']['macro_f1_NSV'], 4), round(out[f'{cond}|detected|no-quality|{g}']['alarms_per_hour'], 1)) for g in groups}, flush=True)
    comps = {}
    for g in groups:
        base = out[f'CLEAN|expert|no-quality|{g}']['_tabs']
        comps[f'detected_vs_expert|CLEAN|{g}'] = boot_delta(st, out[f'CLEAN|detected|no-quality|{g}']['_tabs'], base, hours, W)
        for cond in NOISE[1:]:
            comps[f'{cond}_vs_CLEAN|detected|{g}'] = boot_delta(st, out[f'{cond}|detected|no-quality|{g}']['_tabs'],
                                                                out[f'CLEAN|detected|no-quality|{g}']['_tabs'], hours, W)
            comps[f'{cond}|quality_vs_no-quality|detected|{g}'] = boot_delta(st, out[f'{cond}|detected|quality|{g}']['_tabs'],
                                                                             out[f'{cond}|detected|no-quality|{g}']['_tabs'], hours, W)
    # per-patient alarm burden, clean, detected, confirmation
    tabs = out['CLEAN|detected|no-quality|confirmation']['_tabs']
    per_patient = {p[8:]: {'alarms_per_hour': float(np.mean([t[1][i] for t in tabs]) / hours[i]),
                           'V_alarms_per_hour': float(np.mean([t[2][i] for t in tabs]) / hours[i])} for i, p in enumerate(st.patients)}
    save(f'e2e_metrics{TAG}.json', {'metrics': {k: {kk: vv for kk, vv in v.items() if kk != '_tabs'} for k, v in out.items()},
                              'comparisons': comps, 'per_patient_clean_detected_confirmation': per_patient, 'hours': float(hours.sum())})
    print(json.dumps({k: v for k, v in comps.items() if 'confirmation' in k}, indent=1))


# ----------------------------------------------------------------------------- improvement rounds C1-C3 (no training)
def ece(p, y, bins=15):
    conf, pred = p.max(1), p.argmax(1)
    edges = np.linspace(0, 1, bins + 1)
    e = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            e += m.mean() * abs((pred[m] == y[m]).mean() - conf[m].mean())
    return float(e)


def temp_fit(logp, y):
    grid = np.linspace(0.5, 3.0, 51)
    nll = [-np.mean(np.log(np.maximum(np.exp(logp[np.arange(len(y)), y] / T - np.log(np.exp(logp / T).sum(1))), 1e-12))) for T in grid]
    return float(grid[int(np.argmin(nll))])


def calibrate_nested(scores, y, fold):
    """Temperature per held-out fold, fitted on the other four folds' out-of-fold scores only."""
    lp = np.log(np.clip(scores, 1e-9, 1))
    out, temps = np.zeros_like(scores), []
    for k in np.unique(fold):
        T = temp_fit(lp[fold != k], y[fold != k])
        z = np.exp(lp[fold == k] / T)
        out[fold == k] = z / z.sum(1, keepdims=True)
        temps.append(T)
    return out, temps


def cmd_rounds():
    st = P.Store()
    valid = np.load(ROOT / 'phase7' / 'data' / 'c182a65af0b3' / 'development.npz')['t3_valid']
    raw = {}
    for s in P.ALL6:
        t2 = np.load(ROOT / 'phase7' / 'runs' / 'P7-ADAPT' / f'NOM_gain_s{s}.npz')['scores']
        rr = np.load(ROOT / 'phase7' / 'runs' / 'P7-RR' / f'oof_s{s}.npz')['scores']
        raw[s] = (t2, rr)
        st.put('P7', s, np.where(valid[:, None], t2, rr), f'Phase-7 FB-RR+gain s{s}')
        st.put('C1', s, np.where(valid[:, None], 0.5 * t2 + 0.5 * rr, rr), f'C1 GATE-AVG s{s}')
    res = {'rounds': {}}
    # ---- round 1: C1 GATE-AVG (model change; full promotion rule)
    r1 = {}
    for g, seeds in (('confirmation', P.CONF), ('selection', P.SEL)):
        c = P.compare(st, 'C1', 'P7', seeds)
        r1[g] = {'delta': c['bootstrap']['fixed']['observed_delta'], 'ci': c['bootstrap']['fixed']['ci95_percentile'],
                 'delta_NSV': c['bootstrap']['NSV']['observed_delta'], 'ci_NSV': c['bootstrap']['NSV']['ci95_percentile'],
                 'p': c['permutation_fixed']['p_two_sided'], 'gates': c['gates'], 'dV_recall': c['bootstrap']['V_recall']['observed_delta'],
                 'dS_recall': c['bootstrap']['S_recall']['observed_delta'], 'dN_to_V': c['bootstrap']['N_to_V_rate']['observed_delta'],
                 'dN_to_S': c['bootstrap']['N_to_S_rate']['observed_delta'], 'worst_patient': c['worst_patient_change'],
                 'levels': {m: {k: v for k, v in P.summary_rows(st, m, seeds).items() if k != 'confusion_sum_over_seeds'} for m in ('P7', 'C1')}}
        print('C1', g, f"{r1[g]['delta']:+.4f}", [round(v, 4) for v in r1[g]['ci']], 'p', round(r1[g]['p'], 3),
              'failed', [k.split('_')[0] for k, ok in c['gates'].items() if not ok], flush=True)
    promoted = all(all(r1[g]['gates'].values()) for g in r1) and r1['confirmation']['ci'][0] > 0 and r1['confirmation']['p'] < 0.05
    r1['decision'] = 'promote' if promoted else ('retain as experimental' if r1['confirmation']['delta'] > 0 and r1['selection']['delta'] > 0 else 'reject')
    res['rounds']['C1 GATE-AVG'] = r1
    # ---- round 2: C2 CAL (nested temperature scaling; decisions unchanged by construction)
    r2 = {}
    for g, seeds in (('confirmation', P.CONF), ('selection', P.SEL)):
        e_before, e_after, b_before, b_after, temps = [], [], [], [], []
        for s in seeds:
            t2, rr = raw[s]
            ct2, tt = calibrate_nested(t2, st.y, st.fold)
            crr, tr = calibrate_nested(rr, st.y, st.fold)
            before = np.where(valid[:, None], t2, rr)
            after = np.where(valid[:, None], ct2, crr)
            assert np.array_equal(before.argmax(1), after.argmax(1))
            oh = np.eye(5)[st.y]
            e_before.append(ece(before, st.y)); e_after.append(ece(after, st.y))
            b_before.append(float(((before - oh) ** 2).sum(1).mean())); b_after.append(float(((after - oh) ** 2).sum(1).mean()))
            temps.append({'t2': tt, 'rr': tr})
        r2[g] = {'ECE_before': float(np.mean(e_before)), 'ECE_after': float(np.mean(e_after)), 'Brier_before': float(np.mean(b_before)),
                 'Brier_after': float(np.mean(b_after)), 'temperatures': temps}
        print('C2', g, r2[g]['ECE_before'], '->', r2[g]['ECE_after'], flush=True)
    r2['decision'] = 'adopt (probability layer only; decisions unchanged)' if all(r2[g]['ECE_after'] < r2[g]['ECE_before'] for g in ('confirmation', 'selection')) else 'reject'
    res['rounds']['C2 CAL'] = r2
    # ---- round 3: C3 UNSUP-ABST (output policy: F/Q outputs -> "unsupported / uncertain")
    z = np.load(RES / 'e2e_CLEAN.npz')
    hours = patient_hours(st)
    seeds_all = list(z['seeds'])
    r3 = {}
    for g, seeds in (('confirmation', P.CONF), ('selection', P.SEL)):
        gi = [seeds_all.index(s) for s in seeds]
        rows = {}
        for name, mod in (('P7', False), ('C3', True)):
            for pos in ('expert', 'detected'):
                pred = z[f'{pos}_pred'].astype(int).copy()
                fp = z['false_pred'].astype(int).copy() if pos == 'detected' else np.zeros((len(seeds_all), 0), int)
                if mod:
                    pred[(pred == 3) | (pred == 4)] = -1
                    fp[(fp == 3) | (fp == 4)] = 0          # abstained false beats are not alarms
                tabs = patient_tables(st, pred, z[f'{pos}_flag'], False, gi, fp, z['false_flag'] if pos == 'detected' else np.zeros(0, bool),
                                      z['false_subject'] if pos == 'detected' else np.zeros(0, '<U15'))
                rows[f'{name}|{pos}'] = summarise(st, tabs, hours)
        r3[g] = rows
        print('C3', g, {k: (round(v['macro_f1_NSV'], 4), round(v['S_recall'], 3), round(v['V_recall'], 3), round(v['alarms_per_hour'], 1)) for k, v in rows.items()}, flush=True)
    ok = all(r3[g]['C3|detected']['alarms_per_hour'] < r3[g]['P7|detected']['alarms_per_hour']
             and r3[g]['C3|expert']['S_recall'] >= r3[g]['P7|expert']['S_recall'] - 0.01
             and r3[g]['C3|expert']['V_recall'] >= r3[g]['P7|expert']['V_recall'] - 0.01 for g in r3)
    r3['decision'] = 'adopt (output policy)' if ok else 'reject'
    res['rounds']['C3 UNSUP-ABST'] = r3
    save('rounds_C1_C3.json', res)
    print({k: v['decision'] for k, v in res['rounds'].items()})


# ----------------------------------------------------------------------------- round C4 evaluation
def cmd_c4():
    import torch
    st = P.Store()
    run = ROOT / 'phase8' / 'runs' / 'P8-C4'
    with np.load(ROOT / 'phase7' / 'data' / 'c182a65af0b3' / 'development.npz') as z:
        data = {k: z[k] for k in z.files}
    valid = data['t3_valid']
    refs = {k: D.reference_range(data['t3_ptp'], data['t3_valid'], data['subject'], [p for p in np.unique(data['subject']) if p not in fl])
            for k, fl in enumerate(E.folds())}
    for s in P.ALL6:
        sc = np.zeros((len(st.y), 5))
        for k, held in enumerate(E.folds()):
            te = np.isin(data['subject'], held)
            ho = {kk: v[te] for kk, v in data.items()}
            fac = D.adapt_factors(ho['record'], ho['t3_valid'], ho['t3_z'], ho['t3_ptp'], refs[k], 'gain')
            net, inp, _ = p7.fold_model(run, s, k + 1)
            inp.pre = PRE
            b, sd = inp.tensors(D.apply_factors(ho, fac))
            with torch.no_grad():
                sc[te] = torch.softmax(net(b, sd), 1).numpy()
        rr = np.load(ROOT / 'phase7' / 'runs' / 'P7-RR' / f'oof_s{s}.npz')['scores']
        t2 = np.load(ROOT / 'phase7' / 'runs' / 'P7-ADAPT' / f'NOM_gain_s{s}.npz')['scores']
        st.put('C4', s, np.where(valid[:, None], sc, rr), f'C4 s{s}')
        st.put('P7', s, np.where(valid[:, None], t2, rr), f'P7 s{s}')
    res = {'clean_expert_oof': {}, 'e2e': {}}
    for g, seeds in (('confirmation', P.CONF), ('selection', P.SEL)):
        c = P.compare(st, 'C4', 'P7', seeds)
        res['clean_expert_oof'][g] = {'delta': c['bootstrap']['fixed']['observed_delta'], 'ci': c['bootstrap']['fixed']['ci95_percentile'],
                                      'delta_NSV': c['bootstrap']['NSV']['observed_delta'], 'ci_NSV': c['bootstrap']['NSV']['ci95_percentile'],
                                      'p': c['permutation_fixed']['p_two_sided'], 'gates': c['gates'], 'worst_patient': c['worst_patient_change'],
                                      'dV_recall': c['bootstrap']['V_recall']['observed_delta'], 'dS_recall': c['bootstrap']['S_recall']['observed_delta'],
                                      'dN_to_V': c['bootstrap']['N_to_V_rate']['observed_delta'],
                                      'levels': {m: {k: v for k, v in P.summary_rows(st, m, seeds).items() if k != 'confusion_sum_over_seeds'} for m in ('P7', 'C4')}}
        print('C4 clean', g, f"{res['clean_expert_oof'][g]['delta']:+.4f}", [round(v, 4) for v in res['clean_expert_oof'][g]['ci']],
              'failed', [k.split('_')[0] for k, ok in c['gates'].items() if not ok], flush=True)
    hours, W = patient_hours(st), P.W()
    for cond in NOISE:
        za, zb = np.load(RES / f'e2e_{cond}_C4.npz'), np.load(RES / f'e2e_{cond}.npz')
        seeds_all = list(za['seeds'])
        for g, seeds in (('confirmation', P.CONF), ('selection', P.SEL)):
            gi = [seeds_all.index(s) for s in seeds]
            ta = patient_tables(st, za['detected_pred'], za['detected_flag'], False, gi, za['false_pred'], za['false_flag'], za['false_subject'])
            tb = patient_tables(st, zb['detected_pred'], zb['detected_flag'], False, gi, zb['false_pred'], zb['false_flag'], zb['false_subject'])
            sa, sb = summarise(st, ta, hours), summarise(st, tb, hours)
            res['e2e'][f'{cond}|{g}'] = {'C4': sa, 'P7': sb, **boot_delta(st, ta, tb, hours, W)}
        x = res['e2e'][f'{cond}|confirmation']
        print('C4 e2e', cond, f"NSV {x['P7']['macro_f1_NSV']:.4f} -> {x['C4']['macro_f1_NSV']:.4f}", [round(v, 4) for v in x['d_NSV_ci']],
              f"alarms/h {x['P7']['alarms_per_hour']:.0f} -> {x['C4']['alarms_per_hour']:.0f}", flush=True)
    cl = res['clean_expert_oof']
    promoted = (all(all(cl[g]['gates'].values()) for g in cl) and cl['confirmation']['ci'][0] > 0 and cl['confirmation']['p'] < 0.05
                and res['e2e']['CLEAN|confirmation']['C4']['alarms_per_hour'] <= res['e2e']['CLEAN|confirmation']['P7']['alarms_per_hour'])
    res['decision'] = 'promote' if promoted else ('retain as experimental' if cl['confirmation']['delta'] > 0 and cl['selection']['delta'] > 0 else 'reject')
    save('round_C4.json', res)
    print('C4 decision:', res['decision'])


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('command', choices=['detect', 'e2e', 'metrics', 'rounds', 'c4', 'report'])
    a = ap.parse_args()
    RES.mkdir(parents=True, exist_ok=True)
    globals()[f'cmd_{a.command}']()
