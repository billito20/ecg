"""Partition loading (with a test-set guard), confusion-matrix plots and metric tables."""
import matplotlib
import numpy as np

matplotlib.use('Agg')
import matplotlib.pyplot as plt

from .common import DATA, load_config


def load_partition(name, allow_test=False):
    """Load segmented beats. The test partition is only readable with allow_test=True (final evaluation)."""
    if name == 'test' and not allow_test:
        raise PermissionError('The held-out test partition is reserved for final evaluation (scripts/evaluate_test.py).')
    with np.load(DATA / 'beats' / f'{name}.npz', allow_pickle=False) as f:
        return {k: f[k] for k in f.files}


def plot_confusion(metrics, title, path):
    classes = metrics['classes']
    raw = np.array(metrics['confusion_matrix'])
    norm = np.array([[np.nan if v is None else v for v in row] for row in metrics['confusion_matrix_row_normalized']])
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, mat, label in ((axes[0], raw, 'counts'), (axes[1], norm, 'row-normalized (recall)')):
        shown = np.nan_to_num(mat.astype(float), nan=0.0)
        ax.imshow(np.log1p(shown) if label == 'counts' else shown, cmap='Blues', vmin=0)
        for i in range(len(classes)):
            for j in range(len(classes)):
                v = mat[i, j]
                text = 'n/a' if (isinstance(v, float) and np.isnan(v)) else (f'{int(v)}' if label == 'counts' else f'{v:.2f}')
                bright = (np.log1p(shown[i, j]) / max(np.log1p(shown).max(), 1e-9)) if label == 'counts' else shown[i, j]
                ax.text(j, i, text, ha='center', va='center', fontsize=9, color='white' if bright > 0.6 else 'black')
        ax.set_xticks(range(len(classes)), classes)
        ax.set_yticks(range(len(classes)), [f"{c} (n={metrics['per_class'][c]['support']})" for c in classes])
        ax.set_xlabel('predicted')
        ax.set_ylabel('reference')
        ax.set_title(label)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def metrics_table(metrics):
    def fmt(v):
        return 'undefined' if v is None else f'{v:.3f}'
    lines = ['| Class | Support | Predicted | Precision | Recall | F1 | Notes |', '|---|---:|---:|---:|---:|---:|---|']
    for c in metrics['classes']:
        p = metrics['per_class'][c]
        lines.append(f"| {c} | {p['support']} | {p['predicted']} | {fmt(p['precision'])} | {fmt(p['recall'])} | "
                     f"{fmt(p['f1'])} | {'; '.join(p['notes'])} |")
    return '\n'.join(lines)


def summary_line(metrics):
    line = (f"macro F1 (present classes {','.join(metrics['classes_present'])}) = {metrics['macro_f1']:.4f}; "
            f"balanced accuracy = {metrics['balanced_accuracy']:.4f}; accuracy = {metrics['accuracy']:.4f}; "
            f"5-class zero-filled macro F1 = {metrics['macro_f1_all_classes_zero_filled']:.4f}")
    if metrics.get('macro_f1_supported_classes') is not None and metrics['supported_classes'] != metrics['classes_present']:
        line += (f"; supplementary, supported classes only ({','.join(metrics['supported_classes'])}): macro F1 = "
                 f"{metrics['macro_f1_supported_classes']:.4f}, balanced accuracy = "
                 f"{metrics['balanced_accuracy_supported_classes']:.4f}")
    return line


def insufficient_threshold():
    return load_config('labels')['insufficient_support_threshold']
