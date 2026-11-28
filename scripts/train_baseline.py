"""Stage 3: feature-based baseline (multinomial logistic regression). Uses train + validation only."""
import time

import _bootstrap  # noqa: F401
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ecgml.common import MODELS, REPORTS, load_config, save_json, set_seeds
from ecgml.features import baseline_feature_names, baseline_features, class_weights
from ecgml.inference import BeatClassifier, make_card
from ecgml.metrics import evaluate
from ecgml.reporting import insufficient_threshold, load_partition, metrics_table, plot_confusion, summary_line


def main():
    cfg = load_config('baseline')
    pre = load_config('preprocess')
    classes = load_config('labels')['classes']
    set_seeds(cfg['seed'])
    train, val = load_partition('train'), load_partition('validation')
    feat = lambda d: baseline_features(d['windows_mv'], d['timing'], pre['fs'], pre['window']['pre_samples'],  # noqa: E731
                                       pre['rr']['use_post_rr'], cfg['morphology_points'])
    x_train, x_val = feat(train), feat(val)
    y_train, y_val = train['y'].astype(int), val['y'].astype(int)
    weights = class_weights(y_train, len(classes), cfg['max_class_weight'])
    weight_map = {i: float(w) for i, w in enumerate(weights) if w > 0}
    print(f'Features: {x_train.shape[1]}; training class weights (capped at {cfg["max_class_weight"]}): '
          f'{dict(zip(classes, weights.round(3).tolist()))}')

    grid, best = [], None
    for C in cfg['C_grid']:
        start = time.time()
        model = make_pipeline(StandardScaler(),  # fit on training beats only
                              LogisticRegression(C=C, class_weight=weight_map, max_iter=cfg['max_iter'],
                                                 random_state=cfg['seed']))
        model.fit(x_train, y_train)
        pred = np.asarray(model.classes_)[model.predict_proba(x_val).argmax(1)]
        m = evaluate(y_val, pred, classes, insufficient_threshold())
        iters = int(np.max(model[-1].n_iter_))
        grid.append({'C': C, 'validation_macro_f1': m['macro_f1'], 'validation_balanced_accuracy': m['balanced_accuracy'],
                     'fit_seconds': round(time.time() - start, 2), 'iterations': iters, 'converged': iters < cfg['max_iter']})
        print(f'C={C}: {summary_line(m)} ({grid[-1]["fit_seconds"]} s, {iters} iterations)')
        if best is None or m['macro_f1'] > best[1]['macro_f1']:
            best = (model, m, C)
    model, val_metrics, best_C = best

    card = make_card('logistic_regression', morphology_points=cfg['morphology_points'],
                     feature_names=baseline_feature_names(cfg['morphology_points'], pre['rr']['use_post_rr']),
                     training={'C': best_C, 'C_grid_results': grid, 'class_weights': dict(zip(classes, weights.tolist())),
                               'train_beats': int(len(y_train)), 'validation_beats': int(len(y_val)),
                               'selection_metric': 'validation macro F1 over classes present in validation'})
    clf = BeatClassifier(card, model)
    ref_scores = clf.scores(val['windows_mv'], val['timing'])
    assert (ref_scores.argmax(1) == np.asarray(model.classes_)[model.predict_proba(x_val).argmax(1)]).all()
    out = MODELS / 'baseline'
    clf.save(out)
    np.savez_compressed(out / 'reference_validation_scores.npz', scores=ref_scores)

    rep = REPORTS / 'baseline'
    save_json(rep / 'validation_metrics.json', {'model': 'baseline', 'C': best_C, 'grid': grid, 'metrics': val_metrics})
    plot_confusion(val_metrics, f'Baseline logistic regression - validation (C={best_C})', rep / 'validation_confusion.png')
    (rep / 'validation_report.md').write_text(
        f'# Baseline (logistic regression) - validation\n\nSelected C={best_C} by validation macro F1.\n\n'
        f'{summary_line(val_metrics)}\n\n{metrics_table(val_metrics)}\n', encoding='utf-8')
    print(f'Best C={best_C}. Saved model to {out}')


if __name__ == '__main__':
    main()
