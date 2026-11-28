"""Phase 3 experiments: input variants x {logistic regression, CNN x 3 seeds} on the existing 5 patient-grouped folds.

Development patients only. Outputs: reports/phase3/cv/<experiment>/ (metrics, OOF predictions, confusion matrix, log)
and models/phase3/<experiment>/fold<k>.{pt|joblib,json} (per-fold checkpoints). Finished experiments are skipped.
  python scripts/run_phase3.py --list
  python scripts/run_phase3.py --experiments lr_window350 cnn_window350_s42
"""
import argparse

import _bootstrap  # noqa: F401
import numpy as np

from ecgml.common import MODELS, REPORTS, load_config
from ecgml.phase3 import load_variant, phase3_config
from run_cv import folds_for, run


def experiments(p3):
    out = {}
    for variant, v in p3['variants'].items():
        reuse = v.get('reuse_cv', {})
        base = {'mode': 'waveform+rr', 'patient_relative': v['patient_relative'], 'variant': variant}
        if 'logreg' not in reuse:
            out[f'lr_{variant}'] = dict(base, model='logreg')
        if 'cnn' in reuse:
            continue
        for seed in p3['seeds']:
            out[f'cnn_{variant}_s{seed}'] = dict(base, model='cnn', seed=seed)
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--experiments', nargs='*')
    parser.add_argument('--list', action='store_true')
    args = parser.parse_args()
    p3 = phase3_config()
    exps = experiments(p3)
    if args.list:
        print('\n'.join(exps))
        return
    cv = load_config('cv')
    settings = {'k_folds': cv['k_folds'], 'permutation_seed': cv['permutation_seed'], 'logreg_C': p3['logreg_C'],
                'cnn_fixed_epochs': p3['cnn_fixed_epochs'], 'cnn_threads': p3['cnn_threads'],
                'cnn_device': p3.get('cnn_device', 'cpu')}
    names = args.experiments or list(exps)
    if settings['cnn_device'] == 'cuda' and any(exps[n]['model'] == 'cnn' for n in names):
        import torch
        if not torch.cuda.is_available():
            raise SystemExit(f'configs/phase3.json requests cuda but torch {torch.__version__} has no CUDA; use .venv-gpu')
    classes = load_config('labels')['classes']
    cache = {}
    for name in names:
        spec = exps[name]
        if spec['variant'] not in cache:
            cache[spec['variant']] = load_variant(spec['variant'])
        data, pre = cache[spec['variant']]
        folds = folds_for(data, settings['k_folds'], classes)  # asserts identical to data/splits/cv_folds.json
        assert all(np.isin(data['subject'], sum(folds, [])))
        run(name, spec, data, folds, classes, settings, pre=pre, out_root=REPORTS / 'phase3' / 'cv',
            ckpt_dir=MODELS / 'phase3')


if __name__ == '__main__':
    main()
