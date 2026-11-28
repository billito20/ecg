"""Stage 4: compact 1D CNN. Uses train + validation only. `--smoke` runs a tiny end-to-end check first."""
import argparse

import _bootstrap  # noqa: F401
import matplotlib
import numpy as np

matplotlib.use('Agg')
import matplotlib.pyplot as plt

from ecgml.common import MODELS, REPORTS, load_config, save_json
from ecgml.features import class_weights
from ecgml.inference import BeatClassifier, make_card
from ecgml.reporting import load_partition, metrics_table, plot_confusion, summary_line
from ecgml.training import INPUT_MODES, cnn_scores, fit_cnn


def subsample(d, n, rng):
    idx = np.sort(rng.choice(len(d['y']), size=min(n, len(d['y'])), replace=False))
    return {k: v[idx] if isinstance(v, np.ndarray) and v.shape[:1] == d['y'].shape else v for k, v in d.items()}


def plot_history(history, best_epoch, path):
    e = [h['epoch'] for h in history]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(e, [h['train_loss'] for h in history], label='train loss (class-weighted, augmented)')
    axes[0].plot(e, [h['val_loss'] for h in history], label='validation loss (class-weighted)')
    axes[0].set_xlabel('epoch')
    axes[0].set_ylabel('cross-entropy')
    axes[0].legend()
    axes[1].plot(e, [h['val_macro_f1'] for h in history], label='validation macro F1 (present classes)')
    axes[1].plot(e, [h['val_balanced_accuracy'] for h in history], label='validation balanced accuracy')
    axes[1].plot(e, [h['train_macro_f1'] for h in history], '--', label='train macro F1 (eval mode)')
    axes[1].axvline(best_epoch, color='0.6', ls=':', label=f'best epoch {best_epoch}')
    axes[1].set_xlabel('epoch')
    axes[1].set_ylim(0, 1)
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--smoke', action='store_true', help='tiny subset, 2 epochs, separate output folders')
    parser.add_argument('--mode', default='waveform+rr', choices=INPUT_MODES)
    args = parser.parse_args()
    cfg = load_config('cnn')
    pre = load_config('preprocess')
    classes = load_config('labels')['classes']

    train, val = load_partition('train'), load_partition('validation')
    max_epochs = cfg['max_epochs']
    suffix = '' if args.mode == 'waveform+rr' else '_' + args.mode.replace('+', '_')
    if args.smoke:
        rng = np.random.default_rng(cfg['seed'])
        train = subsample(train, cfg['smoke']['max_train_beats'], rng)
        val = subsample(val, cfg['smoke']['max_val_beats'], rng)
        max_epochs, suffix = cfg['smoke']['max_epochs'], suffix + '_smoke'

    weights = class_weights(train['y'].astype(int), len(classes), cfg['max_class_weight'])
    fit = fit_cnn(train, cfg, pre, classes, weights, mode=args.mode, max_epochs=max_epochs, val=val,
                  patience=cfg['patience'], track_train=True, log=lambda s: print(s, flush=True))
    best, history = fit['best_metrics'], fit['history']
    card = make_card('cnn', architecture=fit['arch'], input_mode=args.mode, side_feature_names=fit['inputs'].names,
                     side_columns=fit['inputs'].columns, side_mean=fit['inputs'].mean.tolist(),
                     side_std=fit['inputs'].std.tolist(), parameters=fit['n_params'],
                     training={'config': cfg, 'best_epoch': fit['best_epoch'], 'epochs_run': len(history),
                               'device': fit['device'], 'class_weights': dict(zip(classes, weights.tolist())),
                               'smoke': args.smoke, 'train_beats': int(len(train['y'])), 'validation_beats': int(len(val['y'])),
                               'selection_metric': 'validation macro F1 over classes present in validation'})
    clf = BeatClassifier(card, fit['model'])
    ref_scores = clf.scores(val['windows_mv'], val['timing'])
    assert (ref_scores.argmax(1) == cnn_scores(fit, val).argmax(1)).all()
    out = MODELS / f'cnn{suffix}'
    clf.save(out)
    np.savez_compressed(out / 'reference_validation_scores.npz', scores=ref_scores)

    rep = REPORTS / f'cnn{suffix}'
    rep.mkdir(parents=True, exist_ok=True)
    save_json(rep / 'training_history.json', history)
    plot_history(history, fit['best_epoch'], rep / 'learning_curves.png')
    save_json(rep / 'validation_metrics.json', {'model': 'cnn', 'input_mode': args.mode, 'best_epoch': fit['best_epoch'],
                                                'parameters': fit['n_params'], 'metrics': best})
    plot_confusion(best, f'Compact 1D CNN ({args.mode}) - validation (best epoch {fit["best_epoch"]})',
                   rep / 'validation_confusion.png')
    (rep / 'validation_report.md').write_text(
        f'# Compact 1D CNN ({args.mode}) - validation\n\nBest epoch {fit["best_epoch"]} of {len(history)}; '
        f'{fit["n_params"]} parameters; device {fit["device"]}.\n\n{summary_line(best)}\n\n{metrics_table(best)}\n',
        encoding='utf-8')
    print(f'Best epoch {fit["best_epoch"]}: {summary_line(best)}. Saved model to {out}', flush=True)


if __name__ == '__main__':
    main()
