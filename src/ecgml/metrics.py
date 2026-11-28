"""Classification metrics with explicit handling of undefined values and missing classes."""
import numpy as np


def confusion(y_true, y_pred, n_classes):
    cm = np.zeros((n_classes, n_classes), dtype=np.int64)
    np.add.at(cm, (np.asarray(y_true, dtype=int), np.asarray(y_pred, dtype=int)), 1)
    return cm


def evaluate(y_true, y_pred, classes, insufficient_threshold=50):
    """Per-class P/R/F1 (None when undefined), macro F1, balanced accuracy, accuracy.

    Conventions (stated in every report):
      precision undefined (None) when the class is never predicted;
      recall undefined (None) when the class has no reference beats;
      F1 = 0 when support > 0 and the class is never predicted (recall is 0);
      F1 undefined when support == 0.
    macro_f1 averages F1 over classes PRESENT in the reference (support > 0).
    macro_f1_all_classes_zero_filled treats undefined as 0 over all classes (secondary, pessimistic).
    balanced_accuracy = mean recall over present classes.
    *_supported_classes: same, restricted to classes with >= insufficient_threshold reference beats
    (supplementary; never a replacement for the values over all present classes).
    """
    k = len(classes)
    cm = confusion(y_true, y_pred, k)
    support = cm.sum(1)
    predicted = cm.sum(0)
    tp = np.diag(cm)
    per_class = {}
    for i, name in enumerate(classes):
        precision = tp[i] / predicted[i] if predicted[i] else None
        recall = tp[i] / support[i] if support[i] else None
        if support[i] == 0:
            f1 = None
        elif not precision or not recall:
            f1 = 0.0
        else:
            f1 = 2 * precision * recall / (precision + recall)
        notes = []
        if support[i] == 0:
            notes.append('no reference beats: recall and F1 undefined')
        elif support[i] < insufficient_threshold:
            notes.append(f'insufficient support (<{insufficient_threshold}): estimate unreliable')
        if predicted[i] == 0:
            notes.append('never predicted: precision undefined')
        per_class[name] = {'support': int(support[i]), 'predicted': int(predicted[i]),
                           'precision': _f(precision), 'recall': _f(recall), 'f1': _f(f1), 'notes': notes}
    present = [c for c in classes if per_class[c]['support'] > 0]
    supported = [c for c in present if per_class[c]['support'] >= insufficient_threshold]
    with np.errstate(invalid='ignore', divide='ignore'):
        normalized = np.where(support[:, None] > 0, cm / np.maximum(support[:, None], 1), np.nan)
    return {
        'n_beats': int(cm.sum()),
        'classes': list(classes),
        'classes_present': present,
        'classes_missing': [c for c in classes if c not in present],
        'insufficient_support_classes': [c for c in present if per_class[c]['support'] < insufficient_threshold],
        'macro_f1': float(np.mean([per_class[c]['f1'] for c in present])),
        'macro_f1_all_classes_zero_filled': float(np.mean([per_class[c]['f1'] or 0.0 for c in classes])),
        'balanced_accuracy': float(np.mean([per_class[c]['recall'] for c in present])),
        'accuracy': float(tp.sum() / cm.sum()),
        # Supplementary only; always reported next to the all-present-classes values above.
        'supported_classes': supported,
        'macro_f1_supported_classes': float(np.mean([per_class[c]['f1'] for c in supported])) if supported else None,
        'balanced_accuracy_supported_classes': float(np.mean([per_class[c]['recall'] for c in supported])) if supported else None,
        'per_class': per_class,
        'confusion_matrix': cm.tolist(),
        'confusion_matrix_row_normalized': [[None if np.isnan(v) else float(v) for v in row] for row in normalized],
    }


def _f(value):
    return None if value is None else float(value)
