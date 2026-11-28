"""Stage 5: choose the final model from VALIDATION results only and copy it to models/selected."""
import _bootstrap  # noqa: F401

from ecgml.common import MODELS, REPORTS, load_json, save_json
from ecgml.inference import copy_model


def main():
    candidates = {}
    for name in ('baseline', 'cnn'):
        v = load_json(REPORTS / name / 'validation_metrics.json')['metrics']
        candidates[name] = {
            'validation_macro_f1': v['macro_f1'],
            'validation_balanced_accuracy': v['balanced_accuracy'],
            'validation_accuracy': v['accuracy'],
            'validation_per_class_f1': {c: v['per_class'][c]['f1'] for c in v['classes']},
            'validation_per_class_recall': {c: v['per_class'][c]['recall'] for c in v['classes']},
        }
    # Highest validation macro F1; ties go to the simpler baseline.
    chosen = max(candidates, key=lambda k: (round(candidates[k]['validation_macro_f1'], 6), k == 'baseline'))
    copy_model(MODELS / chosen, MODELS / 'selected')
    selection = {'selected_model': chosen,
                 'rule': 'highest validation macro F1 over classes present in validation; tie -> baseline. '
                         'No test data was read for this decision.',
                 'candidates': candidates}
    save_json(REPORTS / 'selection.json', selection)
    for k, c in candidates.items():
        print(f"{k:8s} validation macro F1 {c['validation_macro_f1']:.4f}  balanced acc {c['validation_balanced_accuracy']:.4f}  "
              f"per-class F1 {c['validation_per_class_f1']}")
    print(f'Selected: {chosen} -> models/selected')


if __name__ == '__main__':
    main()
