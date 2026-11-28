"""Phase 7 analysis. Read-only with respect to Phases 4-6; writes only under phase7/.

  reproduce  P7-R0 vs P6-T2 (seed 42) and P7-H0 vs Phase-4 E101 (seeds 42/1/2): bit-identical out-of-fold scores?
  switch     P7-SW: P6-T2 where its quarantine template is valid at prediction time, else P7-H0 (template-free)
  lead       P7-L1 / P7-L2: saved P6-T2 fold models re-scored out of fold on the second channel, inverted
             polarity and 0.5x / 2x gain (no training)
  channel    P7-C2: the P6-T2 pipeline trained on the second channel
  rhythm     D: S and V errors by patient, MIT-BIH rhythm annotation, prematurity, run context and template state
  cost       E: parameters, multiply-accumulates, memory, CPU latency (desktop reference only)

Statistics (gates G3-G8, patient-cluster bootstrap, exact patient permutation) reuse scripts/phase6_1_audit.py.
    .venv-gpu\\Scripts\\python.exe scripts\\phase7_analysis.py all
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ['ECG_EXP_ROOT'] = str(ROOT / 'phase7')
sys.path.insert(0, str(ROOT / 'scripts'))
import _bootstrap  # noqa: E402,F401
import numpy as np  # noqa: E402

import phase6_1_audit as A  # noqa: E402
from ecgml import p4engine as E  # noqa: E402
from ecgml import p7  # noqa: E402
from ecgml.common import load_json  # noqa: E402

p7.install()  # same engine hooks as scripts/phase7.py (inactive for configs without the Phase-7 options)

P7 = ROOT / 'phase7'
RUNS, REP, DAT = P7 / 'runs', P7 / 'reports', P7 / 'data_analysis'
P6RUNS = ROOT / 'phase6' / 'runs'
SEL, CONF, ALL6 = A.SEL, A.CONF, A.ALL6
T2_DATA = 'c182a65af0b3'
VARIANTS = {'L1': ('fa062b9e8705', 'second channel (V1; V5 in 114; V4 in 124)'), 'INV': ('15331e1ac730', 'MLII x -1 (polarity inverted)'),
            'G05': ('3f958f6ec7a2', 'MLII x 0.5 (gain error)'), 'G2': ('bcc173bb19ef', 'MLII x 2 (gain error)')}
OUT = {}


class Store(A.Store):
    """Score arrays by (model, seed) from any source; same patient/fold bookkeeping as the audit."""

    def __init__(self):
        super().__init__()
        self.scores, self.labels = {}, {}

    def put(self, model, seed, scores, label, mask=None):
        self.scores[(model, seed)], self.labels[(model, seed)] = scores, label
        pred = scores.argmax(1)
        self.pred[(model, seed)] = pred
        if mask is None:
            self.cm[(model, seed)] = self.patient_cm(pred)
        else:
            cm = np.zeros((len(self.patients), 5, 5), dtype=np.int64)
            np.add.at(cm, (self.pid[mask], self.y[mask].astype(int), pred[mask].astype(int)), 1)
            self.cm[(model, seed)] = cm

    def load(self, model, seed):
        return self.cm[(model, seed)]

    def label(self, model, seed):
        return self.labels[(model, seed)]

    def has(self, model, seeds):
        return all((model, s) in self.cm for s in seeds)


def t2_run(seed):
    return P6RUNS / ('P6-T2' if seed in SEL else 'P6-T2R')


def load_base(st):
    for s in ALL6:
        for model, run in (('T2', t2_run(s)), ('R0', P6RUNS / ('P6-R0' if s in SEL else 'P6-R0R'))):
            o = np.load(run / f'oof_s{s}.npz')
            st.check_aligned(o, str(run))
            st.put(model, s, o['scores'], f'{run.name} s{s}')
        p = RUNS / 'P7-H0' / f'oof_s{s}.npz'
        if p.exists():
            o = np.load(p)
            st.check_aligned(o, str(p))
            st.put('H0', s, o['scores'], f'P7-H0 s{s}')
        p = RUNS / 'P7-C2' / f'oof_s{s}.npz'
        if p.exists():
            o = np.load(p)
            st.check_aligned(o, str(p))
            st.put('C2', s, o['scores'], f'P7-C2 s{s}')


def t3_arrays(st):
    with np.load(ROOT / 'phase6' / 'data' / T2_DATA / 'development.npz') as d:
        assert np.array_equal(d['record'], st.record) and np.array_equal(d['sample'], st.sample)
        return d['t3_valid'].copy(), d['rr2'].copy()


# ----------------------------------------------------------------------------- comparisons
W_CACHE = {}


def W():
    if 'W' not in W_CACHE:
        rng = np.random.default_rng(A.BOOT_SEED)
        W_CACHE['W'] = rng.multinomial(22, np.full(22, 1 / 22), size=A.B).astype(float)
        saved = ROOT / 'phase6_1' / 'data' / 'bootstrap_patient_multiplicities.npy'
        if saved.exists():
            assert np.array_equal(np.load(saved).astype(float), W_CACHE['W']), 'bootstrap resamples differ from Phase 6.1'
    return W_CACHE['W']


def compare(st, x, r, seeds, perm=True, label=''):
    g = A.gates(st, x, r, seeds)
    b, _ = A.paired_bootstrap(st, x, r, seeds, W(), label or f'{x} vs {r}')
    out = {'experiment': x, 'reference': r, 'seeds': seeds, 'gates': g['gates'], 'promotable': g['promotable'],
           'fold_delta_mean': g['fold_delta_mean'], 'folds_better': g['folds_better'], 'seeds_not_worse': g['seeds_not_worse'],
           'values': g['values'], 'per_class_f1_change': g['per_class_f1_change'], 'patient_losses_over_0.15': g['patient_losses_over_0.15'],
           'worst_patient_change': g['worst_patient_change'], 'per_seed_x': g['per_seed_x'], 'per_seed_r': g['per_seed_r'],
           'bootstrap': {k: {kk: vv for kk, vv in v.items() if kk != 'leave_one_patient_out_delta'} for k, v in b['stats'].items()},
           'leave_one_patient_out_delta_fixed': b['stats']['fixed'].get('leave_one_patient_out_delta')}
    if perm:
        out['permutation_fixed'] = A.permutation_test(st, x, r, seeds, 'fixed')
    return out


def summary_rows(st, model, seeds):
    rows = A.per_seed_table(st, model, seeds)
    keys = ('macro_f1_supported', 'macro_f1_NSV', 'N_precision', 'N_recall', 'S_precision', 'S_recall', 'V_precision', 'V_recall',
            'F_precision', 'F_recall', 'N_to_S_rate', 'N_to_V_rate', 'N_to_F_rate', 'N_f1', 'S_f1', 'V_f1', 'F_f1')
    out = {k: A.seed_mean(rows, k)[0] for k in keys}
    out['macro_f1_supported_sd'] = A.seed_mean(rows, 'macro_f1_supported')[1]
    out['confusion_sum_over_seeds'] = np.sum([st.load(model, s).sum(0) for s in seeds], axis=0).astype(int).tolist()
    return out


# ----------------------------------------------------------------------------- reproduce
def cmd_reproduce(st):
    res = {}
    p = RUNS / 'P7-R0' / 'oof_s42.npz'
    if p.exists():
        a, b = np.load(p)['scores'], np.load(P6RUNS / 'P6-T2' / 'oof_s42.npz')['scores']
        res['P7-R0 s42 vs P6-T2 s42'] = {'bit_identical': bool(np.array_equal(a, b)), 'max_abs_diff': float(np.abs(a - b).max()),
                                         'argmax_agreement': float((a.argmax(1) == b.argmax(1)).mean())}
    for s in SEL:
        p = RUNS / 'P7-H0' / f'oof_s{s}.npz'
        if p.exists():
            a, b = np.load(p)['scores'], np.load(ROOT / 'phase4' / 'runs' / 'E101' / f'oof_s{s}.npz')['scores']
            res[f'P7-H0 s{s} vs E101 s{s}'] = {'bit_identical': bool(np.array_equal(a, b)), 'max_abs_diff': float(np.abs(a - b).max()),
                                              'argmax_agreement': float((a.argmax(1) == b.argmax(1)).mean())}
    OUT['reproduction'] = res
    print(json.dumps(res, indent=1), flush=True)


# ----------------------------------------------------------------------------- switch (C)
def cmd_switch(st):
    valid, rr2 = t3_arrays(st)
    seeds_avail = [s for s in ALL6 if ('H0', s) in st.cm]
    out_dir = RUNS / 'P7-SW'
    out_dir.mkdir(parents=True, exist_ok=True)
    for s in seeds_avail:
        sw = p7.switch_scores(st.scores[('T2', s)], st.scores[('H0', s)], valid)
        st.put('SW', s, sw, f'P7-SW s{s} (P6-T2{"R" if s in CONF else ""} s{s} | P7-H0 s{s})')
        np.savez_compressed(out_dir / f'oof_s{s}.npz', scores=sw, y=st.y, fold=st.fold, subject=st.subject, record=st.record, sample=st.sample)
        # restricted views for the invalid-template beats and the record-start (initialisation) beats
        for name, mask in (('invalid', ~valid), ('valid', valid)):
            for m in ('T2', 'H0', 'SW'):
                st.put(f'{m}|{name}', s, st.scores[(m, s)], f'{m} s{s} on {name}-template beats', mask=mask)
    init = np.zeros(len(st.y), dtype=bool)
    first_valid = {}
    for r in np.unique(st.record):
        idx = np.flatnonzero(st.record == r)
        v = valid[idx]
        k = int(np.argmax(v)) if v.any() else len(idx)
        init[idx[:k]] = True
        first_valid[r] = {'beats': k, 'seconds': float((st.sample[idx[k]] - st.sample[idx[0]]) / 360.0) if k < len(idx) else None}
    for s in seeds_avail:
        for m in ('T2', 'H0', 'SW'):
            st.put(f'{m}|init', s, st.scores[(m, s)], f'{m} s{s} on record-start beats', mask=init)
    res = {'coverage_template_path': float(valid.mean()), 'fallback_share': float((~valid).mean()), 'invalid_beats': int((~valid).sum()),
           'initialisation_beats': int(init.sum()), 'first_valid_template_per_record': first_valid,
           'median_first_valid_beats': float(np.median([v['beats'] for v in first_valid.values()])),
           'median_first_valid_seconds': float(np.median([v['seconds'] for v in first_valid.values()])),
           'invalid_stretches': A.stretches(valid, st.record, st.sample),
           'rr2_ready_share_on_invalid': float(rr2[~valid, 8].mean()), 'groups': {}}
    for g, seeds in (('selection', SEL), ('confirmation', CONF)):
        if not all(s in seeds_avail for s in seeds):
            continue
        gr = {'H0_vs_T2': compare(st, 'H0', 'T2', seeds), 'SW_vs_T2': compare(st, 'SW', 'T2', seeds),
              'summary': {m: summary_rows(st, m, seeds) for m in ('T2', 'H0', 'SW')}}
        for subset in ('invalid', 'init'):
            gr[f'{subset}_beats'] = {m: summary_rows(st, f'{m}|{subset}', seeds) for m in ('T2', 'H0', 'SW')}
            b, _ = A.paired_bootstrap(st, f'H0|{subset}', f'T2|{subset}', seeds, W(), f'H0 vs T2 on {subset} beats')
            for stat in ('NSV', 'V_recall', 'N_to_V_rate', 'S_recall', 'N_to_S_rate'):
                gr[f'{subset}_beats'][f'H0_minus_T2_bootstrap_{stat}'] = {k: v for k, v in b['stats'][stat].items() if k != 'leave_one_patient_out_delta'}
        res['groups'][g] = gr
        print('switch', g, 'SW vs T2', gr['SW_vs_T2']['gates'], f"{gr['SW_vs_T2']['bootstrap']['fixed']['observed_delta']:+.4f}",
              gr['SW_vs_T2']['bootstrap']['fixed']['ci95_percentile'], 'p', gr['SW_vs_T2']['permutation_fixed']['p_two_sided'], flush=True)
    OUT['switch'] = res


# ----------------------------------------------------------------------------- lead / polarity / gain (B, inference only)
def cmd_lead(st):
    res = {}
    data, pre = E.load_data(T2_DATA)
    check = {}
    for s in (42, 3):  # the re-scoring path must reproduce the saved out-of-fold scores on the original data
        sc = p7.rescore_oof(t2_run(s), s, data, pre)
        ref = st.scores[('T2', s)]
        check[f's{s}'] = {'max_abs_diff': float(np.abs(sc - ref).max()), 'argmax_agreement': float((sc.argmax(1) == ref.argmax(1)).mean())}
    res['rescoring_check_on_original_MLII'] = check
    print('rescore check', check, flush=True)
    del data
    for key, (did, desc) in VARIANTS.items():
        data, pre = E.load_data(did)
        assert np.array_equal(data['sample'], st.sample) and np.array_equal(data['y'].astype(int), st.y.astype(int))
        out_dir = RUNS / f'P7-{key}'
        out_dir.mkdir(parents=True, exist_ok=True)
        for s in ALL6:
            p = out_dir / f'oof_s{s}.npz'
            if p.exists():
                sc = np.load(p)['scores']
            else:
                sc = p7.rescore_oof(t2_run(s), s, data, pre)
                np.savez_compressed(p, scores=sc, y=st.y, fold=st.fold, subject=st.subject, record=st.record, sample=st.sample)
            st.put(key, s, sc, f'P6-T2{"R" if s in CONF else ""} fold models s{s} on {desc}')
        audit = load_json(P7 / 'data' / did / 'template_audit.json')
        acc = audit['v3_accepted_by_class']
        n_acc = sum(acc.values())
        recs = audit['records']
        res[key] = {'description': desc, 'data_id': did, 'template_V_share': acc['V'] / n_acc, 'template_abnormal_share': (n_acc - acc['N']) / n_acc,
                    'template_valid_coverage': sum(r['v3_valid_share'] * r['beats'] for r in recs.values()) / sum(r['beats'] for r in recs.values()),
                    'groups': {g: {'vs_T2_MLII': compare(st, key, 'T2', seeds, perm=False), 'summary': summary_rows(st, key, seeds)}
                               for g, seeds in (('selection', SEL), ('confirmation', CONF))}}
        print('lead', key, {g: round(v['vs_T2_MLII']['bootstrap']['fixed']['observed_delta'], 4) for g, v in res[key]['groups'].items()}, flush=True)
        del data
    res['leads_per_record'] = p7.channel_names(sorted(set(st.record.tolist())), 'second')
    OUT['lead'] = res


# ----------------------------------------------------------------------------- second-channel training (B)
def cmd_channel(st):
    if not st.has('C2', SEL):
        print('P7-C2 not complete; skipped', flush=True)
        return
    audit = load_json(P7 / 'data' / 'fa062b9e8705' / 'template_audit.json')
    acc = audit['v3_accepted_by_class']
    n_acc = sum(acc.values())
    OUT['channel'] = {'C2_vs_T2_selection': compare(st, 'C2', 'T2', SEL), 'summary_C2': summary_rows(st, 'C2', SEL),
                      'summary_T2': summary_rows(st, 'T2', SEL), 'summary_L1_same_seeds': summary_rows(st, 'L1', SEL) if st.has('L1', SEL) else None,
                      'template_V_share_second_channel': acc['V'] / n_acc, 'template_abnormal_share_second_channel': (n_acc - acc['N']) / n_acc,
                      'per_patient': per_patient(st, ('T2', 'C2', 'L1'), SEL)}
    c = OUT['channel']['C2_vs_T2_selection']
    print('channel C2 vs T2', c['gates'], round(c['bootstrap']['fixed']['observed_delta'], 4), c['bootstrap']['fixed']['ci95_percentile'], flush=True)


def per_patient(st, models, seeds):
    rows = []
    for i, p in enumerate(st.patients):
        sup = st.load(models[0], seeds[0])[i].sum(1)
        row = {'patient': p[8:], 'records': ' '.join(st.p_records[p]), **{f'n_{c}': int(sup[k]) for k, c in enumerate(A.CLASSES)}}
        for m in models:
            if not st.has(m, seeds):
                continue
            rec = np.array([A.cm_stats(st.load(m, s)[i])[5] for s in seeds])
            for k, c in ((0, 'N'), (1, 'S'), (2, 'V'), (3, 'F')):
                row[f'{m}_{c}_recall'] = float(np.nanmean(rec[:, k])) if sup[k] else None
            row[f'{m}_N_to_S'] = float(np.mean([st.load(m, s)[i][0, 1] / max(sup[0], 1) for s in seeds]))
            row[f'{m}_N_to_V'] = float(np.mean([st.load(m, s)[i][0, 2] / max(sup[0], 1) for s in seeds]))
        rows.append(row)
    return rows


# ----------------------------------------------------------------------------- rhythm-context error analysis (D)
def rhythm_labels(st):
    import wfdb
    from ecgml.common import load_config
    raw = ROOT / load_config('data')['raw_dir']
    lab = np.empty(len(st.y), dtype=object)
    for r in np.unique(st.record):
        ann = wfdb.rdann(str(raw / r), 'atr')
        rs = [(int(s), a.strip('\x00').strip()) for s, sym, a in zip(ann.sample, ann.symbol, ann.aux_note) if sym == '+']
        m = st.record == r
        if not rs:
            lab[m] = '(none)'
            continue
        pos = np.searchsorted([x[0] for x in rs], st.sample[m], side='right') - 1
        names = np.array([x[1] for x in rs], dtype=object)
        lab[m] = np.where(pos >= 0, names[np.maximum(pos, 0)], '(none)')
    return lab


def run_context(st):
    """Length of the run of same-class beats containing each beat (within a record, evaluation-beat order)."""
    ctx = np.zeros(len(st.y), dtype=int)
    for r in np.unique(st.record):
        idx = np.flatnonzero(st.record == r)
        y = st.y[idx]
        start = 0
        for j in range(1, len(y) + 1):
            if j == len(y) or y[j] != y[start]:
                ctx[idx[start:j]] = j - start
                start = j
    return ctx


def cmd_rhythm(st):
    valid, rr2 = t3_arrays(st)
    rh = rhythm_labels(st)
    ctx = run_context(st)
    prem = np.where(rr2[:, 0] < 0.85, 'premature (<0.85 x baseline)', np.where(rr2[:, 0] <= 1.15, 'on time (0.85-1.15)', 'late (>1.15)'))
    runc = np.where(ctx == 1, 'isolated', np.where(ctx == 2, 'couplet', 'run of >=3'))
    groups = {'confirmation': CONF, 'selection': SEL}
    models = [m for m in ('T2', 'H0', 'SW') if st.has(m, CONF)]
    rows = []
    for gname, seeds in groups.items():
        for cls, ci in (('S', 1), ('V', 2)):
            sel = st.y == ci
            for dim, values in (('patient', st.subject), ('rhythm', rh), ('prematurity', prem), ('run', runc),
                                ('template', np.where(valid, 'valid', 'invalid'))):
                for v in sorted(set(values[sel].tolist())):
                    m = sel & (values == v)
                    row = {'seed_group': gname, 'class': cls, 'dimension': dim, 'value': str(v).replace('subject_', ''), 'beats': int(m.sum()),
                           'share_of_class': float(m.sum() / sel.sum())}
                    for mod in models:
                        preds = [st.pred[(mod, s)][m] for s in seeds]
                        row[f'{mod}_recall'] = float(np.mean([(p_ == ci).mean() for p_ in preds]))
                        row[f'{mod}_missed_per_seed'] = float(np.mean([(p_ != ci).sum() for p_ in preds]))
                        if mod == 'T2':
                            wrong = np.concatenate([p_[p_ != ci] for p_ in preds])
                            row['T2_missed_as'] = ' '.join(f'{A.CLASSES[k]}:{(wrong == k).sum() / len(seeds):.0f}' for k in range(5) if (wrong == k).any())
                    rows.append(row)
        # false S / false V among N beats
        nsel = st.y == 0
        for fp, ci in (('N->S', 1), ('N->V', 2)):
            for dim, values in (('patient', st.subject), ('rhythm', rh), ('template', np.where(valid, 'valid', 'invalid'))):
                for v in sorted(set(values[nsel].tolist())):
                    m = nsel & (values == v)
                    row = {'seed_group': gname, 'class': fp, 'dimension': dim, 'value': str(v).replace('subject_', ''), 'beats': int(m.sum()),
                           'share_of_class': float(m.sum() / nsel.sum())}
                    for mod in models:
                        row[f'{mod}_rate'] = float(np.mean([(st.pred[(mod, s)][m] == ci).mean() for s in seeds]))
                        row[f'{mod}_false_per_seed'] = float(np.mean([(st.pred[(mod, s)][m] == ci).sum() for s in seeds]))
                    rows.append(row)
    A.write_csv(REP / 'PHASE7_RHYTHM_CONTEXT_ERRORS.csv', rows)
    # concentration summary on the confirmation seeds
    summ = {}
    for cls in ('S', 'V'):
        pr = [r for r in rows if r['seed_group'] == 'confirmation' and r['class'] == cls and r['dimension'] == 'patient']
        tot = sum(r['T2_missed_per_seed'] for r in pr)
        top = sorted(pr, key=lambda r: -r['T2_missed_per_seed'])[:5]
        summ[cls] = {'missed_per_seed_total': tot, 'top_patients': [(r['value'], round(r['T2_missed_per_seed'], 1), round(r['T2_missed_per_seed'] / tot, 3),
                                                                    round(r['T2_recall'], 3), r['beats']) for r in top]}
        rr = [r for r in rows if r['seed_group'] == 'confirmation' and r['class'] == cls and r['dimension'] == 'rhythm']
        summ[cls]['by_rhythm'] = [(r['value'], r['beats'], round(r['T2_recall'], 3), round(r['T2_missed_per_seed'] / tot, 3)) for r in sorted(rr, key=lambda r: -r['beats'])]
        for dim in ('prematurity', 'run', 'template'):
            rr = [r for r in rows if r['seed_group'] == 'confirmation' and r['class'] == cls and r['dimension'] == dim]
            summ[cls][f'by_{dim}'] = [(r['value'], r['beats'], round(r['T2_recall'], 3), round(r['T2_missed_per_seed'] / tot, 3)) for r in rr]
    for fp in ('N->S', 'N->V'):
        pr = [r for r in rows if r['seed_group'] == 'confirmation' and r['class'] == fp and r['dimension'] == 'patient']
        tot = sum(r['T2_false_per_seed'] for r in pr)
        summ[fp] = {'false_per_seed_total': tot, 'top_patients': [(r['value'], round(r['T2_false_per_seed'], 1), round(r['T2_false_per_seed'] / tot, 3))
                                                                  for r in sorted(pr, key=lambda r: -r['T2_false_per_seed'])[:5]]}
        rr = [r for r in rows if r['seed_group'] == 'confirmation' and r['class'] == fp and r['dimension'] == 'rhythm']
        summ[fp]['by_rhythm'] = [(r['value'], r['beats'], round(r['T2_rate'], 4), round(r['T2_false_per_seed'] / tot, 3)) for r in sorted(rr, key=lambda r: -r['beats'])]
    OUT['rhythm'] = summ
    print(json.dumps(summ, indent=1)[:6000], flush=True)


# ----------------------------------------------------------------------------- P7-D1 (Amendment 1)
def cmd_d1(st):
    seeds = [s for s in ALL6 if (RUNS / 'P7-D1' / f'oof_s{s}.npz').exists()]
    for s in seeds:
        o = np.load(RUNS / 'P7-D1' / f'oof_s{s}.npz')
        st.check_aligned(o, 'P7-D1')
        st.put('D1', s, o['scores'], f'P7-D1 s{s}')
    _, rr2 = t3_arrays(st)
    rh = rhythm_labels(st)
    # position of each S beat inside its run of consecutive S beats (0 = first)
    pos = np.full(len(st.y), -1)
    for r in np.unique(st.record):
        idx = np.flatnonzero(st.record == r)
        k = -1
        for j in idx:
            k = k + 1 if st.y[j] == 1 else -1
            pos[j] = k
    res = {'seeds': seeds, 'groups': {}}
    for g, gs in (('selection', SEL), ('confirmation', CONF)):
        if not all(s in seeds for s in gs):
            continue
        out = {'D1_vs_T2': compare(st, 'D1', 'T2', gs), 'summary': {m: summary_rows(st, m, gs) for m in ('T2', 'D1')}, 'targeted': {}}
        masks = {'S beats at run position >= 10': (st.y == 1) & (pos >= 10), 'S beats at run position 1-9': (st.y == 1) & (pos >= 1) & (pos < 10),
                 'isolated / first S beats': (st.y == 1) & (pos == 0), 'S beats in (SVTA': (st.y == 1) & (rh == '(SVTA'),
                 'N beats in (AFIB': (st.y == 0) & (rh == '(AFIB'), 'N beats in (AFL': (st.y == 0) & (rh == '(AFL'), 'N beats in (N': (st.y == 0) & (rh == '(N')}
        for name, m in masks.items():
            ci = 1
            out['targeted'][name] = {'beats': int(m.sum()), **{f'{mod}_rate_called_S': float(np.mean([(st.pred[(mod, s)][m] == ci).mean() for s in gs]))
                                                               for mod in ('T2', 'D1')}}
        out['per_patient'] = [r for r in per_patient(st, ('T2', 'D1'), gs) if r['patient'] in ('209', '201_202', '207', '203', '124', '220', '223', '215', '230')]
        res['groups'][g] = out
        c = out['D1_vs_T2']
        print('D1', g, c['gates'], f"{c['bootstrap']['fixed']['observed_delta']:+.4f}", c['bootstrap']['fixed']['ci95_percentile'],
              'p', c['permutation_fixed']['p_two_sided'], flush=True)
        print(json.dumps(out['targeted'], indent=1), flush=True)
    OUT['d1'] = res


# ----------------------------------------------------------------------------- report tables
def load_all(st):
    valid, _ = t3_arrays(st)
    for model, run in (('H0', 'P7-H0'), ('C2', 'P7-C2'), ('D1', 'P7-D1'), ('SW', 'P7-SW'), ('L1', 'P7-L1'), ('INV', 'P7-INV'),
                       ('G05', 'P7-G05'), ('G2', 'P7-G2')):
        for s in ALL6:
            p = RUNS / run / f'oof_s{s}.npz'
            if p.exists() and (model, s) not in st.cm:
                o = np.load(p)
                st.check_aligned(o, run)
                st.put(model, s, o['scores'], f'{run} s{s}')
    return valid


def timing(run, seeds):
    t = [load_json(RUNS / run / f'metrics_s{s}.json')['scorecard']['timing'] for s in seeds if (RUNS / run / f'metrics_s{s}.json').exists()]
    if not t:
        return None, None, None
    rows = [r for x in t for r in x]
    return float(np.mean([r['train_s'] for r in rows])), float(np.mean([r['infer_ms_per_beat'] for r in rows])), int(rows[0]['n_params'])


def cmd_report(st):
    load_all(st)
    rows, cms, fmt = [], [], lambda v, d=4: '' if v is None or (isinstance(v, float) and not np.isfinite(v)) else round(float(v), d)
    spec = [('T2', 'P6-T2 (reference)', 'quarantine template; relative waveform; causal RR (Phase 6)', None, 'P6-T2'),
            ('H0', 'P7-H0', 'template-free fallback: z-scored beat + causal RR (= E101)', 'H0_vs_T2', 'P7-H0'),
            ('SW', 'P7-SW', 'validity switch: P6-T2 if template valid, else P7-H0', 'SW_vs_T2', None),
            ('D1', 'P7-D1', 'P6-T2 + rr_ref (run-resistant RR reference)', 'D1_vs_T2', 'P7-D1'),
            ('C2', 'P7-C2', 'P6-T2 pipeline trained/tested on the second channel (V1/V5/V4)', 'C2_vs_T2_selection', 'P7-C2'),
            ('L1', 'P7-L1', 'P6-T2 models scored on the second channel (no retraining)', 'vs_T2_MLII', None),
            ('INV', 'P7-L2 inv', 'P6-T2 models scored on -1 x MLII (no retraining)', 'vs_T2_MLII', None),
            ('G05', 'P7-L2 x0.5', 'P6-T2 models scored on 0.5 x MLII (no retraining)', 'vs_T2_MLII', None),
            ('G2', 'P7-L2 x2', 'P6-T2 models scored on 2 x MLII (no retraining)', 'vs_T2_MLII', None)]
    for model, name, change, ckey, run in spec:
        for g, seeds in (('selection', SEL), ('confirmation', CONF)):
            if not st.has(model, seeds):
                continue
            s = summary_rows(st, model, seeds)
            comp = None
            if model in ('H0', 'SW') and g in OUT.get('switch', {}).get('groups', {}):
                comp = OUT['switch']['groups'][g][ckey]
            elif model == 'D1' and g in OUT.get('d1', {}).get('groups', {}):
                comp = OUT['d1']['groups'][g][ckey]
            elif model == 'C2' and g == 'selection':
                comp = OUT['channel'][ckey]
            elif model in ('L1', 'INV', 'G05', 'G2'):
                comp = OUT['lead'][model]['groups'][g][ckey]
            tr, inf, npar = timing(run, seeds) if run and run.startswith('P7') else (None, None, None)
            if run == 'P6-T2':
                t = [load_json(t2_run(x) / f'metrics_s{x}.json')['scorecard']['timing'] for x in seeds]
                tr, inf, npar = float(np.mean([r['train_s'] for x in t for r in x])), float(np.mean([r['infer_ms_per_beat'] for x in t for r in x])), int(t[0][0]['n_params'])
            row = {'experiment': name, 'change': change, 'seed_group': g, 'seeds': '/'.join(map(str, seeds)),
                   'supported_macro_f1': fmt(s['macro_f1_supported']), 'supported_macro_f1_sd': fmt(s['macro_f1_supported_sd']),
                   'macro_f1_NSV': fmt(s['macro_f1_NSV']),
                   **{k: fmt(s[k]) for k in ('N_precision', 'N_recall', 'S_precision', 'S_recall', 'V_precision', 'V_recall', 'F_precision', 'F_recall',
                                             'N_to_S_rate', 'N_to_V_rate', 'N_to_F_rate')},
                   'train_s_per_fold': fmt(tr, 1), 'infer_ms_per_beat_desktop_cpu_batched': fmt(inf, 4), 'parameters': npar or ''}
            if comp:
                b = comp['bootstrap']
                row.update({'delta_vs_P6T2_pooled': fmt(b['fixed']['observed_delta']),
                            'delta_ci95': f"[{b['fixed']['ci95_percentile'][0]:+.4f}, {b['fixed']['ci95_percentile'][1]:+.4f}]",
                            'delta_NSV': fmt(b['NSV']['observed_delta']),
                            'delta_NSV_ci95': f"[{b['NSV']['ci95_percentile'][0]:+.4f}, {b['NSV']['ci95_percentile'][1]:+.4f}]",
                            'fold_mean_delta_G3': fmt(comp['fold_delta_mean']), 'folds_better': comp['folds_better'],
                            'permutation_p': fmt(comp['permutation_fixed']['p_two_sided'], 3) if 'permutation_fixed' in comp else '',
                            'failed_gates': ' '.join(k.split('_')[0] for k, ok in comp['gates'].items() if not ok) or 'none'})
            rows.append(row)
            cm = s['confusion_sum_over_seeds']
            cms.append({'experiment': name, 'seed_group': g, 'note': 'rows = reference N,S,V,F,Q; columns = predicted; summed over the seeds',
                        **{f'{A.CLASSES[i]}->{A.CLASSES[j]}': cm[i][j] for i in range(5) for j in range(5)}})
    A.write_csv(REP / 'PHASE7_EXPERIMENTS.csv', rows)
    A.write_csv(REP / 'PHASE7_CONFUSION_MATRICES.csv', cms)
    pp = []
    for g, seeds in (('selection', SEL), ('confirmation', CONF)):
        for r in per_patient(st, ('T2', 'H0', 'SW', 'D1', 'C2', 'L1'), seeds):
            pp.append({'seed_group': g, **{k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}})
    A.write_csv(REP / 'PHASE7_PER_PATIENT.csv', pp)
    print(f'{len(rows)} experiment rows, {len(cms)} confusion matrices, {len(pp)} per-patient rows', flush=True)


# ----------------------------------------------------------------------------- size and cost (E)
def cmd_cost(st):
    import torch
    from ecgml.cnn import BeatCNN
    meta = load_json(ROOT / 'phase6' / 'final' / 'P6-T2' / 's42.json')
    model = BeatCNN(n_side=len(meta['input_names']), n_classes=5, **meta['architecture'])
    model.load_state_dict(torch.load(ROOT / 'phase6' / 'final' / 'P6-T2' / 's42.pt', map_location='cpu', weights_only=True))
    model.eval()
    macs, acts = [], []

    def hook(mod, inp, out):
        if isinstance(mod, torch.nn.Conv1d):
            macs.append(out.shape[1] * out.shape[2] * mod.in_channels * mod.kernel_size[0])
        elif isinstance(mod, torch.nn.Linear):
            macs.append(mod.in_features * mod.out_features)
        acts.append(int(np.prod(out.shape[1:])))
    hs = [m.register_forward_hook(hook) for m in model.modules() if len(list(m.children())) == 0]
    beat, side = torch.zeros(1, 216), torch.zeros(1, len(meta['input_names']))
    with torch.no_grad():
        model(beat, side)
    for h in hs:
        h.remove()
    n_params = sum(p.numel() for p in model.parameters())
    torch.set_num_threads(1)
    with torch.no_grad():
        for _ in range(50):
            model(beat, side)
        t = time.perf_counter()
        for _ in range(2000):
            model(beat, side)
        lat = (time.perf_counter() - t) / 2000
    # template + feature cost in this Python implementation (desktop reference, not an MCU estimate)
    from ecgml.p6template import template_v3
    cfg = E.load_experiment('P7-R0')
    d, pre = E.load_data(T2_DATA)
    m = d['record'] == '208'
    t = time.perf_counter()
    template_v3(d['windows_mv'][m], d['rr2'][m], d['timing'][m][:, 0].astype(np.float64), cfg['template_v3'], 90, 360)
    tpl = (time.perf_counter() - t) / m.sum()
    res = {'parameters': int(n_params), 'float32_weight_bytes': int(n_params * 4), 'int8_weight_bytes_estimate': int(n_params),
           'multiply_accumulates_per_beat': int(sum(macs)), 'largest_activation_values': int(max(acts)),
           'largest_activation_bytes_float32': int(max(acts) * 4),
           'side_features': len(meta['input_names']), 'input_window_samples': 216, 'template_history_values': 20 * 216,
           'template_history_bytes_float32': 20 * 216 * 4, 'desktop_cpu_single_thread_batch1_ms': lat * 1000,
           'desktop_template_v3_python_ms_per_beat': tpl * 1000, 'cpu': 'i7-12700H (development laptop); NOT an ESP32 measurement',
           'checkpoint_bytes_on_disk': (ROOT / 'phase6' / 'final' / 'P6-T2' / 's42.pt').stat().st_size,
           'ensemble_members_in_final_model': 3}
    OUT['cost'] = res
    print(json.dumps(res, indent=1), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('command', choices=['all', 'reproduce', 'switch', 'lead', 'channel', 'rhythm', 'd1', 'cost', 'report'])
    a = ap.parse_args()
    for d in (REP, DAT):
        d.mkdir(parents=True, exist_ok=True)
    st = Store()
    load_base(st)
    path = DAT / 'phase7_analysis.json'
    if path.exists():
        OUT.update(json.loads(path.read_text(encoding='utf-8')))
    cmds = ['reproduce', 'switch', 'lead', 'channel', 'rhythm', 'd1', 'cost', 'report'] if a.command == 'all' else [a.command]
    for c in cmds:
        if c == 'channel' and 'L1' not in {m for m, _ in st.cm}:
            for s in ALL6:  # make the saved lead re-scoring available without recomputing it
                p = RUNS / 'P7-L1' / f'oof_s{s}.npz'
                if p.exists():
                    st.put('L1', s, np.load(p)['scores'], f'P7-L1 s{s}')
        if c == 'rhythm' and 'SW' not in {m for m, _ in st.cm}:
            for s in ALL6:
                p = RUNS / 'P7-SW' / f'oof_s{s}.npz'
                if p.exists():
                    st.put('SW', s, np.load(p)['scores'], f'P7-SW s{s}')
        t = time.time()
        globals()[f'cmd_{c}'](st)
        print(f'== {c} done in {time.time() - t:.0f} s', flush=True)
        path.write_text(json.dumps(OUT, indent=1, default=A.to_builtin), encoding='utf-8')


if __name__ == '__main__':
    main()
