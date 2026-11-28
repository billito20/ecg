"""Stage 6: ONE-TIME held-out test evaluation of the selected model.

Refuses to run again once reports/test/metrics.json exists, unless --rerun-identical is given
(for reproducing the same numbers; never for tuning).
"""
import argparse
import csv
from collections import Counter

import _bootstrap  # noqa: F401
import matplotlib
import numpy as np

matplotlib.use('Agg')
import matplotlib.pyplot as plt

from ecgml.common import MODELS, REPORTS, load_config, load_json, save_json, subject_id
from ecgml.inference import BeatClassifier
from ecgml.metrics import evaluate
from ecgml.reporting import insufficient_threshold, load_partition, metrics_table, plot_confusion, summary_line


def write_predictions(path, data, pred, scores, classes, fs):
    with open(path, 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['record', 'subject', 'reference_sample', 'time_s', 'reference_symbol', 'reference_class',
                    'predicted_class', 'correct'] + [f'score_{c}' for c in classes])
        for i in range(len(pred)):
            w.writerow([data['record'][i], subject_id(data['record'][i]), int(data['sample'][i]),
                        f"{data['sample'][i] / fs:.3f}", data['symbol'][i], classes[data['y'][i]], classes[pred[i]],
                        int(data['y'][i] == pred[i])] + [f'{s:.6f}' for s in scores[i]])


def plot_misclassified(data, pred, scores, classes, pre_cfg, path, per_pair=4, pairs=6, seed=0):
    rng = np.random.default_rng(seed)
    wrong = data['y'] != pred
    top = Counter(zip(data['y'][wrong].tolist(), pred[wrong].tolist())).most_common(pairs)
    if not top:
        return []
    t_ms = (np.arange(data['windows_mv'].shape[1]) - pre_cfg['window']['pre_samples']) / pre_cfg['fs'] * 1000
    fig, axes = plt.subplots(len(top), per_pair, figsize=(3.4 * per_pair, 2.3 * len(top)), squeeze=False)
    listed = []
    for r, ((t, p), count) in enumerate(top):
        idx = np.flatnonzero((data['y'] == t) & (pred == p))
        chosen = np.sort(rng.choice(idx, size=min(per_pair, len(idx)), replace=False))
        for c in range(per_pair):
            ax = axes[r, c]
            ax.set_xticks([]) if r < len(top) - 1 else ax.set_xlabel('ms')
            if c >= len(chosen):
                ax.axis('off')
                continue
            i = chosen[c]
            ax.plot(t_ms, data['windows_mv'][i], lw=0.8)
            ax.axvline(0, color='0.8', lw=0.8)
            ax.set_title(f"{classes[t]}->{classes[p]} ({count} total)\nrec {data['record'][i]} @ {int(data['sample'][i])} "
                         f"score {scores[i, p]:.2f}", fontsize=8)
            listed.append({'record': str(data['record'][i]), 'sample': int(data['sample'][i]), 'reference': classes[t],
                           'predicted': classes[p], 'reference_symbol': str(data['symbol'][i]),
                           'score_of_predicted': float(scores[i, p])})
    fig.suptitle('Held-out test: examples of the most frequent misclassifications (filtered MLII, mV)')
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return listed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--rerun-identical', action='store_true')
    args = parser.parse_args()
    out = REPORTS / 'test'
    if (out / 'metrics.json').exists() and not args.rerun_identical:
        raise SystemExit('Test evaluation already done (reports/test/metrics.json). Re-running is only allowed with '
                         '--rerun-identical to reproduce the same numbers; never use it for tuning.')
    out.mkdir(parents=True, exist_ok=True)
    selection = load_json(REPORTS / 'selection.json')
    pre = load_config('preprocess')
    clf = BeatClassifier.load(MODELS / 'selected')
    classes = clf.classes
    assert clf.card['model_type'] == ('logistic_regression' if selection['selected_model'] == 'baseline' else 'cnn')

    test = load_partition('test', allow_test=True)
    scores = clf.scores(test['windows_mv'], test['timing'])
    pred = scores.argmax(1)
    thr = insufficient_threshold()
    m = evaluate(test['y'], pred, classes, thr)

    per_record = {}
    for rec in np.unique(test['record']):
        mask = test['record'] == rec
        rm = evaluate(test['y'][mask], pred[mask], classes, thr)
        per_record[str(rec)] = {'beats': int(mask.sum()), 'accuracy': rm['accuracy'],
                                'support': {c: rm['per_class'][c]['support'] for c in classes},
                                'recall': {c: rm['per_class'][c]['recall'] for c in classes}}
    summary = load_json(REPORTS / 'data' / 'partition_summary.json')
    result = {
        'model': selection['selected_model'],
        'model_weights_sha256': clf.card['weights_sha256'],
        'evaluation_conditions': 'Beats segmented at REFERENCE annotation locations; this does not measure an '
                                 'end-to-end system with R-peak detection. Scores are uncalibrated.',
        'partitions': {k: {x: v[x] for x in ('subjects', 'records', 'beats', 'support')} for k, v in summary['partitions'].items()},
        'metrics': m,
        'per_record': per_record,
    }
    save_json(out / 'metrics.json', result)
    plot_confusion(m, f"Held-out test - selected model: {selection['selected_model']}", out / 'confusion_matrix.png')
    for name, mat in (('confusion_counts.csv', m['confusion_matrix']), ('confusion_row_normalized.csv', m['confusion_matrix_row_normalized'])):
        with open(out / name, 'w', newline='') as f:
            w = csv.writer(f)
            w.writerow(['reference\\predicted'] + classes)
            for c, row in zip(classes, mat):
                w.writerow([c] + ['' if v is None else v for v in row])
    write_predictions(out / 'per_beat_predictions.csv', test, pred, scores, classes, pre['fs'])
    examples = plot_misclassified(test, pred, scores, classes, pre, out / 'misclassified_examples.png')
    save_json(out / 'misclassified_examples.json', examples)
    (out / 'test_metrics.md').write_text(
        f"# Held-out test - {selection['selected_model']}\n\n{result['evaluation_conditions']}\n\n{summary_line(m)}\n\n"
        f"{metrics_table(m)}\n", encoding='utf-8')
    print(summary_line(m))
    print(metrics_table(m))


if __name__ == '__main__':
    main()
