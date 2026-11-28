from ecgml.metrics import evaluate


def test_undefined_metrics_are_explicit():
    m = evaluate([0, 0, 1, 1], [0, 2, 1, 0], ['N', 'S', 'V', 'F', 'Q'])
    assert m['classes_missing'] == ['V', 'F', 'Q']
    assert m['per_class']['V']['recall'] is None and m['per_class']['V']['f1'] is None
    assert m['per_class']['V']['precision'] == 0.0
    assert m['per_class']['F']['precision'] is None
    # N: P=1/2, R=1/2 -> F1 1/2; S: P=1, R=1/2 -> F1 2/3; macro over present classes N, S
    assert abs(m['macro_f1'] - (1 / 2 + 2 / 3) / 2) < 1e-9
    assert abs(m['balanced_accuracy'] - 0.5) < 1e-9


def test_supported_class_metric_is_supplementary():
    y = [0] * 60 + [1] * 60 + [4] * 3
    p = [0] * 60 + [1] * 30 + [0] * 30 + [0] * 3
    m = evaluate(y, p, ['N', 'S', 'V', 'F', 'Q'], insufficient_threshold=50)
    assert m['classes_present'] == ['N', 'S', 'Q'] and m['supported_classes'] == ['N', 'S']
    assert m['insufficient_support_classes'] == ['Q']
    assert m['per_class']['Q']['f1'] == 0.0  # still reported, never dropped
    assert m['macro_f1'] < m['macro_f1_supported_classes']  # both values present side by side
