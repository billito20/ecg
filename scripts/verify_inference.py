"""Stage 7: reload saved models in a FRESH process and confirm predictions match the pre-save in-memory ones.

The reference scores were computed by the in-memory model right before saving (reference_validation_scores.npz).
Here scripts/predict.py runs in a new Python process on the same validation inputs.
"""
import subprocess
import sys
import tempfile
from pathlib import Path

import _bootstrap  # noqa: F401
import numpy as np

from ecgml.common import DATA, MODELS, REPORTS, ROOT, save_json
from ecgml.inference import BeatClassifier


def check_model(name, tmp):
    model_dir = MODELS / name
    out = Path(tmp) / f'{name}_scores.npz'
    proc = subprocess.run([sys.executable, str(ROOT / 'scripts' / 'predict.py'), '--model', str(model_dir),
                           '--npz', str(DATA / 'beats' / 'validation.npz'), '--out', str(out)],
                          capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f'{name}: fresh-process inference failed:\n{proc.stderr}')
    with np.load(out) as f:
        fresh = f['scores']
    with np.load(model_dir / 'reference_validation_scores.npz') as f:
        ref = f['scores']
    diff = float(np.abs(fresh - ref).max())
    agree = float((fresh.argmax(1) == ref.argmax(1)).mean())
    return {'beats': int(len(ref)), 'max_abs_score_difference': diff, 'argmax_agreement': agree,
            'passed': bool(agree == 1.0 and diff < 1e-5), 'fresh_process_stdout': proc.stdout.strip()}


def check_rejections():
    clf = BeatClassifier.load(MODELS / 'selected')
    good_w, good_t = np.zeros((2, 256)) + 0.1, np.ones((2, 4))
    cases = {
        'wrong_window_length': (np.zeros((2, 200)), good_t),
        'one_dimensional_beat': (np.zeros(256), np.ones(4)),
        'timing_wrong_shape': (good_w, np.ones((2, 3))),
        'nan_in_window': (np.where(np.eye(2, 256) > 0, np.nan, good_w), good_t),
        'inf_in_timing': (good_w, np.array([[1, 1, 1, np.inf], [1, 1, 1, 1]])),
        'non_positive_rr': (good_w, np.zeros((2, 4))),
        'empty_batch': (np.zeros((0, 256)), np.zeros((0, 4))),
    }
    results = {}
    for name, (w, t) in cases.items():
        try:
            clf.scores(w, t)
            results[name] = 'NOT REJECTED'
        except ValueError as exc:
            results[name] = f'rejected: {exc}'
    return results


def main():
    report = {}
    with tempfile.TemporaryDirectory() as tmp:
        for name in ('baseline', 'cnn', 'selected'):
            report[name] = check_model(name, tmp)
            print(f"{name}: {report[name]['beats']} beats, max |score diff| {report[name]['max_abs_score_difference']:.3g}, "
                  f"argmax agreement {report[name]['argmax_agreement']:.4f}, passed={report[name]['passed']}")
    report['invalid_input_rejection'] = check_rejections()
    for k, v in report['invalid_input_rejection'].items():
        print(f'  {k}: {v}')
    report['all_passed'] = all(report[n]['passed'] for n in ('baseline', 'cnn', 'selected')) and \
        all(v.startswith('rejected') for v in report['invalid_input_rejection'].values())
    save_json(REPORTS / 'inference_verification.json', report)
    if not report['all_passed']:
        raise SystemExit('Inference verification FAILED')
    print('Inference verification passed.')


if __name__ == '__main__':
    main()
