"""Phase 7, Amendment 3: final FB-RR package and label-free wearer adaptation. Development data only.

  train      final RR-only members on all 22 development patients (seeds 42, 1, 2), like phase4_freeze.py train
  evaluate   adaptation variants (none / gain / pol / gain+pol) x conditions (NOM, INV, G05, G2), out of fold
  package    phase7/final/FB-RR/manifest.json (checksums; P6-T2 finals are referenced, never copied or changed)
  verify     fresh-process reload reproduces every member's saved reference scores

    .venv-gpu\\Scripts\\python.exe scripts\\phase7_final.py train|evaluate|package|verify
"""
import argparse
import copy
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import phase7_analysis as P  # noqa: E402  (phase7 root + hooks)
import numpy as np  # noqa: E402

from ecgml import p4engine as E, p7, p7deploy as D  # noqa: E402
from ecgml.common import load_config, load_json, save_json, sha256  # noqa: E402

A = P.A
FINAL = ROOT / 'phase7' / 'final' / 'FB-RR'
T2_FINAL = ROOT / 'phase6' / 'final' / 'P6-T2'
RES = ROOT / 'phase7' / 'results'
SEEDS = [42, 1, 2]
CONDS = {'NOM': 'c182a65af0b3', 'INV': '15331e1ac730', 'G05': '3f958f6ec7a2', 'G2': 'bcc173bb19ef'}
MODES = ['none', 'gain', 'pol', 'gain+pol']


def rel(p):
    return Path(p).relative_to(ROOT).as_posix()


def train():
    import torch
    from ecgml.features import class_weights
    from ecgml.training import cnn_scores, fit_cnn
    cfg = E.load_experiment('P7-RR')
    data, pre = E.load_data(E.build_data(cfg))
    FINAL.mkdir(parents=True, exist_ok=True)
    w = class_weights(data['y'].astype(int), 5, cfg['training']['class_weight_cap'])
    ccfg = copy.deepcopy(load_config('cnn'))
    ccfg['threads'], ccfg['device'] = cfg['training']['threads'], cfg['training']['device']
    for k in ('learning_rate', 'weight_decay', 'batch_size'):
        ccfg[k] = cfg['training'][k]
    idx = np.arange(0, len(data['y']), 25)
    ref = {k: v[idx] for k, v in data.items()}
    for seed in SEEDS:
        inputs = p7.P7Inputs(data, pre, cfg['inputs'])
        t0 = time.time()
        fit = fit_cnn(data, ccfg, pre, E.CLASSES, w, mode='waveform+rr', max_epochs=cfg['training']['epochs'], seed=seed,
                      log=lambda m: print(m, flush=True), inputs=inputs)
        torch.save(fit['model'].state_dict(), FINAL / f'rr_s{seed}.pt')
        save_json(FINAL / f'rr_s{seed}.json', {'experiment': 'P7-RR', 'seed': seed, 'config': cfg, 'architecture': fit['arch'],
                                                'input_names': inputs.names, 'side_mean': inputs.mean.tolist(), 'side_std': inputs.std.tolist(),
                                                'device': fit['device'], 'train_s': round(time.time() - t0, 1),
                                                'trained_on': 'all 22 MIT-BIH development patients (train + validation partitions)'})
        np.save(FINAL / f'rr_s{seed}_reference_scores.npy', cnn_scores(fit, ref))
    np.save(FINAL / 'reference_index.npy', idx)
    print('RR finals written', flush=True)


# ----------------------------------------------------------------------------- adaptation evaluation (out of fold)
def rescore_adapted(seed, data, pre, nom, mode):
    """P6-T2 fold models on `data` after adaptation; reference range from the training patients of each fold (NOM data)."""
    import torch
    run = P.t2_run(seed)
    scores, factors = np.zeros((len(data['y']), 5)), np.ones(len(data['y']))
    for k, held in enumerate(E.folds()):
        te = np.isin(data['subject'], held)
        train_patients = [p for p in np.unique(nom['subject']) if p not in held]
        ref = D.reference_range(nom['t3_ptp'], nom['t3_valid'], nom['subject'], train_patients)
        ho = {kk: v[te] for kk, v in data.items()}
        s = D.adapt_factors(ho['record'], ho['t3_valid'], ho['t3_z'], ho['t3_ptp'], ref, mode)
        model, inp, _ = p7.fold_model(run, seed, k + 1)
        inp.pre = pre
        beats, side = inp.tensors(D.apply_factors(ho, s))
        with torch.no_grad():
            scores[te] = torch.softmax(model(beats, side), 1).numpy()
        factors[te] = s
    return scores, factors


def evaluate():
    st = P.Store()
    P.load_base(st)
    for s in P.ALL6:
        o = np.load(ROOT / 'phase7' / 'runs' / 'P7-RR' / f'oof_s{s}.npz')
        st.check_aligned(o, 'P7-RR')
        st.put('RR', s, o['scores'], f'P7-RR s{s}')
    nom, _ = E.load_data(CONDS['NOM'])
    out_dir = ROOT / 'phase7' / 'runs' / 'P7-ADAPT'
    out_dir.mkdir(parents=True, exist_ok=True)
    res = {'conditions': list(CONDS), 'modes': MODES, 'factors': {}, 'comparisons': {}, 'levels': {}}
    for cond, did in CONDS.items():
        data, pre = E.load_data(did)
        assert np.array_equal(data['t3_valid'], nom['t3_valid']), 'template validity must not depend on gain or polarity'
        for mode in MODES:
            key = f'{cond}:{mode}'
            for s in P.ALL6:
                p = out_dir / f'{cond}_{mode.replace("+", "")}_s{s}.npz'
                if p.exists():
                    o = np.load(p)
                    sc, fac = o['scores'], o['factors']
                else:
                    sc, fac = rescore_adapted(s, data, pre, nom, mode)
                    np.savez_compressed(p, scores=sc, factors=fac)
                st.put(key, s, p7.switch_scores(sc, st.scores[('RR', s)], nom['t3_valid']), f'FB-RR {key} s{s}')
            res['factors'][key] = {'share_scaled': float(np.mean(np.abs(np.abs(fac) - 1) > 1e-6)), 'share_flipped': float(np.mean(fac < 0)),
                                   'flipped_share_by_patient': {p[8:]: float(np.mean(fac[nom['subject'] == p] < 0)) for p in st.patients
                                                                if np.mean(fac[nom['subject'] == p] < 0) > 0}}
            print(key, 'scaled', round(res['factors'][key]['share_scaled'], 3), 'flipped', round(res['factors'][key]['share_flipped'], 3), flush=True)
    for cond in CONDS:
        for g, seeds in (('confirmation', P.CONF), ('selection', P.SEL)):
            res['levels'][f'{cond}:{g}'] = {m: {k: v for k, v in P.summary_rows(st, f'{cond}:{m}', seeds).items() if k != 'confusion_sum_over_seeds'} for m in MODES}
            for mode in MODES[1:]:
                c = P.compare(st, f'{cond}:{mode}', f'{cond}:none', seeds, perm=(cond == 'NOM'))
                res['comparisons'][f'{cond}:{mode}:{g}'] = {
                    'delta': c['bootstrap']['fixed']['observed_delta'], 'ci': c['bootstrap']['fixed']['ci95_percentile'],
                    'delta_NSV': c['bootstrap']['NSV']['observed_delta'], 'ci_NSV': c['bootstrap']['NSV']['ci95_percentile'],
                    'gates': c['gates'], 'worst_patient': c['worst_patient_change'],
                    'p': c.get('permutation_fixed', {}).get('p_two_sided')}
                x = res['comparisons'][f'{cond}:{mode}:{g}']
                print(cond, mode, g, f"dNSV {x['delta_NSV']:+.4f}", [round(v, 4) for v in x['ci_NSV']],
                      'failed', [k.split('_')[0] for k, ok in x['gates'].items() if not ok], flush=True)
    adopted = []
    for mode in MODES[1:]:
        nom_ok = all(all(res['comparisons'][f'NOM:{mode}:{g}']['gates'][k] for k in ('G5_S_protection', 'G6_V_protection', 'G7_per_class_F1', 'G8_per_patient'))
                     for g in ('confirmation', 'selection')) and res['comparisons'][f'NOM:{mode}:confirmation']['ci_NSV'][0] >= -0.01
        stress_ok = any(res['comparisons'][f'{c}:{mode}:confirmation']['ci_NSV'][0] > 0 for c in ('INV', 'G05', 'G2'))
        res.setdefault('adoption', {})[mode] = {'safe_on_nominal': bool(nom_ok), 'helps_a_stress_condition': bool(stress_ok), 'adopted': bool(nom_ok and stress_ok)}
        if nom_ok and stress_ok:
            adopted.append(mode)
    res['packaged_mode'] = 'gain' if 'gain' in adopted else (adopted[0] if adopted else 'none')
    (RES / 'round3_adaptation.json').write_text(json.dumps(res, indent=1, default=A.to_builtin), encoding='utf-8')
    print('adoption', json.dumps(res['adoption']), '-> packaged mode', res['packaged_mode'], flush=True)


# ----------------------------------------------------------------------------- package and verify
def package():
    ad = json.loads((RES / 'round3_adaptation.json').read_text(encoding='utf-8'))
    nom, _ = E.load_data(CONDS['NOM'])
    ref = D.reference_range(nom['t3_ptp'], nom['t3_valid'], nom['subject'], list(np.unique(nom['subject'])))
    t2 = [{'seed': s, 'weights': rel(T2_FINAL / f's{s}.pt'), 'meta': rel(T2_FINAL / f's{s}.json')} for s in SEEDS]
    rr = [{'seed': s, 'weights': rel(FINAL / f'rr_s{s}.pt'), 'meta': rel(FINAL / f'rr_s{s}.json')} for s in SEEDS]
    files = [m[k] for m in t2 + rr for k in ('weights', 'meta')]
    r2 = json.loads((RES / 'round2.json').read_text(encoding='utf-8'))
    m = {'name': 'FB-RR', 'status': 'research prototype; retained as experimental (Phase 7); not promoted, not a medical device',
         'decision_rule': 'per beat: mean softmax of the 3 P6-T2 members if the quarantine template is valid (computed from earlier beats), else mean softmax of the 3 RR-only members',
         't2_members': t2, 'rr_members': rr, 'checksums': {f: sha256(ROOT / f) for f in files},
         't2_config': load_json(T2_FINAL / 's42.json')['config'],
         'adaptation': {'packaged_mode': ad['packaged_mode'], 'reference_ptp_mv': list(ref), 'evaluation': 'phase7/results/round3_adaptation.json',
                        'adoption': ad['adoption']},
         'input_contract': 'one MLII-like lead, calibrated mV, 360 Hz, beat positions supplied; window -250..+350 ms; causal processing',
         'development_cv_estimate': {g: r2['fallback']['levels'][g]['FB-RR'] for g in ('confirmation', 'selection')},
         'not_used': ['frozen MIT-BIH test partition', 'INCART', 'reserved SVDB']}
    (FINAL / 'manifest.json').write_text(json.dumps(m, indent=1, default=A.to_builtin), encoding='utf-8')
    print('manifest written; packaged adaptation =', ad['packaged_mode'], 'reference ptp', ref, flush=True)


def fresh_scores():
    """Run in a separate process: every member from files only, on the reference subset."""
    pred = D.FBRRPredictor()
    data, pre = E.load_data(CONDS['NOM'])
    idx = np.load(FINAL / 'reference_index.npy')
    d = {k: v[idx] for k, v in data.items()}
    out = {}
    for kind in ('t2', 'rr'):
        for (net, inp), mem in zip(pred.members[kind], pred.m[f'{kind}_members']):
            import torch
            inp.pre = pre
            b, s = p7.P7Inputs.tensors(inp, d) if not inp.channels else inp.tensors(d)
            with torch.no_grad():
                out[f"{kind}_s{mem['seed']}"] = torch.softmax(net(b, s), 1).numpy()
    sc, path, fac = pred.predict(d, pre)
    out['fbrr'] = sc
    return out


def verify():
    code = (f"import sys; sys.path.insert(0, r'{ROOT / 'scripts'}'); import numpy as np; import phase7_final as F; "
            f"np.savez(sys.argv[1], **F.fresh_scores())")
    tmp = FINAL / 'fresh_scores.npz'
    r = subprocess.run([sys.executable, '-c', code, str(tmp)], capture_output=True, text=True)
    if r.returncode:
        sys.exit(r.stderr[-3000:])
    f = np.load(tmp)
    report = {}
    for s in SEEDS:
        for kind, ref in (('t2', T2_FINAL / f's{s}_reference_scores.npy'), ('rr', FINAL / f'rr_s{s}_reference_scores.npy')):
            a, b = f[f'{kind}_s{s}'], np.load(ref)
            report[f'{kind}_s{s}'] = {'max_abs_diff': float(np.abs(a - b).max()), 'argmax_agreement': float((a.argmax(1) == b.argmax(1)).mean())}
    report['passed'] = all(v['argmax_agreement'] == 1.0 and v['max_abs_diff'] < 1e-5 for v in report.values())
    report['fbrr_rows'] = int(len(f['fbrr']))
    save_json(FINAL / 'reload_verification.json', report)
    print(json.dumps(report, indent=1))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('command', choices=['train', 'evaluate', 'package', 'verify'])
    {'train': train, 'evaluate': evaluate, 'package': package, 'verify': verify}[ap.parse_args().command]()
