"""Phase 6 pre-registered gates (phase6/PREREGISTRATION.md) for candidates vs a reference (default P6-R0).

Gates 3-5 reuse p4report.compare; gates 6 (V protection), 7 (per-class F1 drop) and 8 (per-patient regression) are
the Phase-6 additions. Also reports the F-learnability criterion. Writes phase6/runs/<ID>/gates_vs_<REF>.json.
"""
import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ['ECG_EXP_ROOT'] = str(ROOT / 'phase6')
sys.path.insert(0, str(ROOT / 'scripts'))
import _bootstrap  # noqa: E402,F401

from ecgml.common import load_json, save_json  # noqa: E402
from ecgml.p4engine import P4  # noqa: E402
from ecgml.p4report import compare  # noqa: E402


def gates(exp, ref):
    c = compare(exp, ref)
    x, r = load_json(P4 / 'runs' / exp / 'summary.json'), load_json(P4 / 'runs' / ref / 'summary.json')
    xm, rm = x['metrics'], r['metrics']
    g = dict(c['gates'])
    g['G6_V_protection'] = bool(xm['V_recall']['mean'] >= rm['V_recall']['mean'] - 0.01
                                and xm['N_to_V_rate']['mean'] <= rm['N_to_V_rate']['mean'] + 0.005)
    drops = {k: xm[f'{k}_f1']['mean'] - rm[f'{k}_f1']['mean'] for k in ('N', 'S', 'V')}
    g['G7_per_class_F1'] = all(v > -0.05 for v in drops.values())
    losses = []
    for p, row in x['per_patient'].items():
        for cl in ('S', 'V'):
            if row['support'][cl] >= 10 and row['recall'][cl] is not None and r['per_patient'][p]['recall'][cl] is not None:
                d = row['recall'][cl] - r['per_patient'][p]['recall'][cl]
                if d < -0.15:
                    losses.append({'patient': p, 'class': cl, 'ref': r['per_patient'][p]['recall'][cl], 'exp': row['recall'][cl], 'delta': d})
    g['G8_per_patient'] = all(l_['delta'] >= -0.30 for l_ in losses)
    g.pop('G6_no_blocking_regression', None)  # superseded by G7 (same rule) in Phase 6 numbering
    f_ok = (xm['F_recall_208']['mean'] >= 0.30 and xm['F_recall_other']['mean'] >= 0.30 and (xm['F_precision']['mean'] or 0) >= 0.20)
    res = {'experiment': exp, 'reference': ref, 'paired_delta_supported_macro_f1': c['paired_delta_supported_macro_f1'],
           'seeds_not_worse': c['seeds_not_worse'], 'delta': c['delta'] | {
               'V_recall': xm['V_recall']['mean'] - rm['V_recall']['mean'], 'N_to_V_rate': xm['N_to_V_rate']['mean'] - rm['N_to_V_rate']['mean'],
               'N_to_F_rate': xm['N_to_F_rate']['mean'] - rm['N_to_F_rate']['mean'], 'F_precision': (xm['F_precision']['mean'] or 0) - (rm['F_precision']['mean'] or 0)},
           'per_class_f1_change': drops, 'patient_losses_over_0.15': losses, 'gates': g, 'promotable': all(g.values()),
           's_recovery': c['s_recovery'], 'F_learnability_criterion_met': bool(f_ok),
           'F': {k: xm[k]['mean'] for k in ('F_recall_208', 'F_recall_other', 'F_precision', 'F_predicted', 'N_to_F_rate')}}
    save_json(P4 / 'runs' / exp / f'gates_vs_{ref}.json', res)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('experiments', nargs='+')
    ap.add_argument('--ref', default='P6-R0')
    a = ap.parse_args()
    for e in a.experiments:
        r = gates(e, a.ref)
        d = r['paired_delta_supported_macro_f1']
        print(f"{e} vs {a.ref}: paired {d['mean']:+.4f} ({d['folds_better']}/5), seeds {r['seeds_not_worse']}/3 | "
              f"dS {r['delta']['S_recall']:+.3f} dV {r['delta']['V_recall']:+.3f} dN->S {r['delta']['N_to_S_rate']:+.4f} "
              f"dN->V {r['delta']['N_to_V_rate']:+.4f} dN->F {r['delta']['N_to_F_rate']:+.4f} | F208 {r['F']['F_recall_208']:.2f} "
              f"Fother {r['F']['F_recall_other']:.2f} Fprec {r['F']['F_precision'] or 0:.3f}")
        print(f"    gates {json.dumps({k: v for k, v in r['gates'].items()})} -> promotable={r['promotable']} S-recovery={r['s_recovery']}")
        if r['patient_losses_over_0.15']:
            print('    patient losses > 0.15:', [(l_['patient'][8:], l_['class'], round(l_['ref'], 2), round(l_['exp'], 2)) for l_ in r['patient_losses_over_0.15']])


if __name__ == '__main__':
    main()
