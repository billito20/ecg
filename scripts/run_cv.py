"""Patient-grouped 5-fold cross-validation on DEVELOPMENT subjects only (train + validation partitions).

Each development subject is held out exactly once; models are trained on the remaining subjects.
Also measures reliance on each input group by permuting timing features or waveforms across held-out beats.
Usage:  python scripts/run_cv.py [--experiments NAME ...]      (finished experiments are skipped)
"""
import argparse
import copy
import time

import _bootstrap  # noqa: F401
import joblib
import numpy as np
import torch

from ecgml.common import DATA, REPORTS, load_config, load_json, save_json
from ecgml.cv import cv_config, development_data, make_folds, per_subject, subset
from ecgml.features import class_weights
from ecgml.metrics import evaluate
from ecgml.reporting import plot_confusion
from ecgml.training import cnn_scores, fit_cnn, fit_logreg, logreg_scores

VARIANTS = ('intact', 'timing_permuted', 'waveform_permuted')


def folds_for(data, k, classes):
    path = DATA / 'splits' / 'cv_folds.json'
    folds = make_folds(data, k, classes)
    if path.exists():
        saved = load_json(path)['folds']
        if saved != folds:
            raise RuntimeError('Saved CV folds differ from the deterministic assignment')
    else:
        summary = []
        for f in folds:
            m = np.isin(data['subject'], f)
            summary.append({'subjects': f, 'beats': int(m.sum()),
                            'support': dict(zip(classes, np.bincount(data['y'][m], minlength=len(classes)).tolist()))})
        all_subjects = [s for f in folds for s in f]
        assert len(all_subjects) == len(set(all_subjects)), 'subject in two folds'
        save_json(path, {'policy': cv_config()['fold_assignment'], 'folds': folds, 'fold_summary': summary,
                         'note': 'Development subjects only; test subjects are not included.'})
    return folds


def save_checkpoint(ckpt_dir, fold, spec, fit, pre):
    """Per-fold model + everything needed to rebuild its inputs (phase-3 runs)."""
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    meta = {'fold': fold, 'spec': spec, 'preprocess': pre, 'input_names': fit['inputs'].names,
            'input_columns': fit['inputs'].columns, 'patient_relative': spec.get('patient_relative', False)}
    if spec['model'] == 'logreg':
        joblib.dump(fit['model'], ckpt_dir / f'fold{fold}.joblib')
    else:
        torch.save(fit['model'].state_dict(), ckpt_dir / f'fold{fold}.pt')
        meta.update(architecture=fit['arch'], side_mean=fit['inputs'].mean.tolist(), side_std=fit['inputs'].std.tolist())
    save_json(ckpt_dir / f'fold{fold}.json', meta)


def run(name, spec, data, folds, classes, cv, pre=None, out_root=None, ckpt_dir=None):
    out = (out_root or REPORTS / 'cv') / name
    if (out / 'metrics.json').exists():
        print(f'{name}: already done, skipping', flush=True)
        return
    out.mkdir(parents=True, exist_ok=True)
    pre = pre or load_config('preprocess')
    pr = spec.get('patient_relative', False)
    base_cfg = load_config('baseline' if spec['model'] == 'logreg' else 'cnn')
    n = len(data['y'])
    scores = {v: np.zeros((n, len(classes))) for v in VARIANTS}
    fold_of = np.full(n, -1)
    histories, fold_info = [], []
    start = time.time()
    log_lines = []

    def log(s):
        print(f'[{name}] {s}', flush=True)
        log_lines.append(s)

    for i, held in enumerate(folds):
        test_mask = np.isin(data['subject'], held)
        train, held_out = subset(data, ~test_mask), subset(data, test_mask)
        weights = class_weights(train['y'].astype(int), len(classes), base_cfg['max_class_weight'])
        if 'f_weight' in spec:
            weights[classes.index('F')] = weights[classes.index('N')] if spec['f_weight'] == 'N' else spec['f_weight']
        rng = np.random.default_rng(cv['permutation_seed'] + i)
        perms = {'intact': (None, None), 'timing_permuted': (rng.permutation(len(held_out['y'])), None),
                 'waveform_permuted': (None, rng.permutation(len(held_out['y'])))}
        log(f'fold {i + 1}/{len(folds)} held-out subjects {held}: train beats {len(train["y"])}, held-out {len(held_out["y"])}')
        if spec['model'] == 'logreg':
            fit = fit_logreg(train, pre, base_cfg, cv['logreg_C'], weights, mode=spec['mode'], seed=base_cfg['seed'],
                             patient_relative=pr)
            for v, (tp, wp) in perms.items():
                scores[v][test_mask] = logreg_scores(fit, held_out, len(classes), tp, wp)
        else:
            cfg = copy.deepcopy(base_cfg)
            cfg['threads'] = cv['cnn_threads']
            cfg['device'] = cv.get('cnn_device', cfg['device'])
            fit = fit_cnn(train, cfg, pre, classes, weights, mode=spec['mode'], max_epochs=cv['cnn_fixed_epochs'],
                          monitor=held_out, seed=spec.get('seed', cfg['seed']), log=log, patient_relative=pr)
            histories.append(fit['history'])
            for v, (tp, wp) in perms.items():
                scores[v][test_mask] = cnn_scores(fit, held_out, tp, wp)
        if ckpt_dir is not None:
            save_checkpoint(ckpt_dir / name, i + 1, spec, fit, pre)
        fold_of[test_mask] = i
        fm = evaluate(held_out['y'], scores['intact'][test_mask].argmax(1), classes)
        fold_info.append({'fold': i, 'subjects': held, 'class_weights': dict(zip(classes, weights.tolist())),
                          'device': fit.get('device', 'cpu'), 'torch': torch.__version__,
                          'macro_f1': fm['macro_f1'], 'macro_f1_supported_classes': fm['macro_f1_supported_classes'],
                          'balanced_accuracy': fm['balanced_accuracy'], 'classes_present': fm['classes_present'],
                          'supported_classes': fm['supported_classes'],
                          'per_class': {c: {k: fm['per_class'][c][k] for k in ('support', 'predicted', 'precision', 'recall', 'f1')}
                                        for c in classes}})
        log(f"fold {i + 1}: macro F1 {fm['macro_f1']:.4f} (present {fm['classes_present']}), "
            f"supported-class macro F1 {fm['macro_f1_supported_classes']}")
    assert (fold_of >= 0).all()

    y = data['y'].astype(int)
    pooled = {v: evaluate(y, scores[v].argmax(1), classes) for v in VARIANTS}
    rows, spread = per_subject(y, scores['intact'].argmax(1), data['subject'], classes)
    fold_f1 = np.array([f['macro_f1'] for f in fold_info])
    fold_sup = np.array([f['macro_f1_supported_classes'] for f in fold_info], dtype=float)
    result = {
        'experiment': name, 'spec': spec, 'seconds': round(time.time() - start, 1),
        'pooled_out_of_fold': pooled['intact'],
        'fold_macro_f1': {'mean': float(fold_f1.mean()), 'sd': float(fold_f1.std(ddof=1)), 'values': fold_f1.tolist()},
        'fold_macro_f1_supported_classes': {'mean': float(np.nanmean(fold_sup)), 'sd': float(np.nanstd(fold_sup, ddof=1)),
                                            'values': fold_sup.tolist()},
        'folds': fold_info,
        'per_subject': rows, 'per_subject_recall_spread': spread,
        'permutation_reliance': {v: {'macro_f1': pooled[v]['macro_f1'],
                                     'macro_f1_supported_classes': pooled[v]['macro_f1_supported_classes'],
                                     'recall': {c: pooled[v]['per_class'][c]['recall'] for c in classes}}
                                 for v in VARIANTS},
    }
    save_json(out / 'metrics.json', result)
    if ckpt_dir is not None:
        plot_confusion(pooled['intact'], f'{name}: pooled out-of-fold (development patients)', out / 'confusion_oof.png')
    if histories:
        save_json(out / 'fold_histories.json', histories)
    np.savez_compressed(out / 'oof.npz', y=y, fold=fold_of, subject=data['subject'], record=data['record'],
                        sample=data['sample'], symbol=data['symbol'], **{f'scores_{v}': scores[v] for v in VARIANTS})
    (out / 'log.txt').write_text('\n'.join(log_lines), encoding='utf-8')
    p = pooled['intact']
    log(f"pooled OOF macro F1 {p['macro_f1']:.4f}; supported-class macro F1 {p['macro_f1_supported_classes']:.4f}; "
        f"fold macro F1 {fold_f1.mean():.4f} ± {fold_f1.std(ddof=1):.4f}; {result['seconds']} s")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--experiments', nargs='*')
    args = parser.parse_args()
    cv = cv_config()
    classes = load_config('labels')['classes']
    data = development_data()
    folds = folds_for(data, cv['k_folds'], classes)
    names = args.experiments or list(cv['experiments'])
    for name in names:
        run(name, cv['experiments'][name], data, folds, classes, cv)


if __name__ == '__main__':
    main()
