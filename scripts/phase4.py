"""Phase-4 experiment engine CLI (development patients only; never reads the MIT-BIH test set or INCART).

  python scripts/phase4.py build  E101 [E102 ...]          build/cached input data for experiments
  python scripts/phase4.py run    E101 [...] [--seed 42]   train + evaluate (all seeds, or one seed)
  python scripts/phase4.py aggregate E101 [...]            seed mean/SD, seed ensemble, per-patient tables
  python scripts/phase4.py compare E101 --ref R-C1         pre-registered gates vs a reference
  python scripts/phase4.py leaderboard                      phase4/reports/PHASE4_EXPERIMENT_LEADERBOARD.csv
  python scripts/phase4.py reproduce                        reference runs vs phase-3 OOF predictions
"""
import argparse
import sys

import _bootstrap  # noqa: F401
import numpy as np

from ecgml.common import REPORTS, load_json
from ecgml.p4engine import P4, build_data, load_experiment, run_ensemble, run_seed
from ecgml.p4report import aggregate, compare, leaderboard

PHASE3_EQUIV = {'R-NC': 'cnn_original', 'R-C0': 'cnn_causal', 'R-C1': 'cnn_causal_patient_relative'}
PHASE_LR_EQUIV = {'R-LR-NC': REPORTS / 'cv' / 'lr_waveform+rr' / 'oof.npz',
                  'R-LR-C1': REPORTS / 'phase3' / 'cv' / 'lr_causal_patient_relative' / 'oof.npz'}


def all_experiments():
    return sorted(p.stem for p in (P4 / 'configs').glob('*.json') if not p.stem.startswith('_'))


def reproduce():
    ok = True
    for ref, p3 in PHASE3_EQUIV.items():
        for s in (42, 1, 2):
            a = np.load(P4 / 'runs' / ref / f'oof_s{s}.npz')['scores']
            b = np.load(REPORTS / 'phase3' / 'cv' / f'{p3}_s{s}' / 'oof.npz')['scores_intact']
            same = np.array_equal(a, b)
            ok &= same
            print(f'{ref} seed {s} vs phase-3 {p3}_s{s}: identical={same} max|diff|={np.abs(a - b).max():.3g} '
                  f'argmax agreement={np.mean(a.argmax(1) == b.argmax(1)):.6f}')
    for ref, path in PHASE_LR_EQUIV.items():
        a = np.load(P4 / 'runs' / ref / 'oof_lr.npz')['scores']
        b = np.load(path)['scores_intact']
        same = np.array_equal(a, b)
        ok &= same
        print(f'{ref} vs {path.parent.name}: identical={same} max|diff|={np.abs(a - b).max():.3g}')
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('command', choices=['build', 'run', 'aggregate', 'compare', 'leaderboard', 'reproduce'])
    ap.add_argument('experiments', nargs='*')
    ap.add_argument('--seed', type=int)
    ap.add_argument('--ref', default='R-C1')
    a = ap.parse_args()
    if a.command == 'build':
        for e in a.experiments:
            print(e, '->', build_data(load_experiment(e)), flush=True)
    elif a.command == 'run':
        for e in a.experiments:
            cfg = load_experiment(e)
            if cfg['model']['type'] == 'ensemble':
                run_ensemble(cfg, log=lambda m: print(m, flush=True))
                continue
            seeds = [None] if cfg['model']['type'] == 'logreg' else ([a.seed] if a.seed is not None else cfg['seeds'])
            for s in seeds:
                run_seed(cfg, s, log=lambda m: print(m, flush=True))
    elif a.command == 'aggregate':
        for e in a.experiments:
            s = aggregate(e)
            m = s['metrics']
            print(f"{e}: supported macro F1 {m['macro_f1_supported']['mean']:.4f}±{m['macro_f1_supported']['sd']:.4f} | "
                  f"5-class {m['macro_f1_5class']['mean']:.4f} | S recall {m['S_recall']['mean']:.3f} | "
                  f"N->S {m['N_to_S_rate']['mean']:.4f} | V F1 {m['V_f1']['mean']:.3f}")
    elif a.command == 'compare':
        for e in a.experiments:
            c = compare(e, a.ref)
            d = c['paired_delta_supported_macro_f1']
            print(f"{e} vs {a.ref}: paired Δ {d['mean']:+.4f} ({d['folds_better']}/5 folds), ΔS recall {c['delta']['S_recall']:+.3f}, "
                  f"ΔN->S {c['delta']['N_to_S_rate']:+.4f}, gates {c['gates']}, promotable={c['promotable']}, S-recovery={c['s_recovery']}")
    elif a.command == 'leaderboard':
        (P4 / 'reports').mkdir(exist_ok=True)
        rows = leaderboard(all_experiments(), ['R-C1', 'R-NC'], P4 / 'reports' / 'PHASE4_EXPERIMENT_LEADERBOARD.csv')
        print(f'{len(rows)} experiments written')
    elif a.command == 'reproduce':
        sys.exit(0 if reproduce() else 1)


if __name__ == '__main__':
    main()
