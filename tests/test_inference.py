import shutil
import subprocess
import sys

import numpy as np
import pytest

from ecgml.common import DATA, ROOT
from ecgml.inference import BeatClassifier

GOOD_T = np.ones((3, 4))


@pytest.fixture
def clf(selected_model):
    return BeatClassifier.load(selected_model)


@pytest.mark.parametrize('w,t', [
    (np.zeros((3, 255)), GOOD_T),
    (np.zeros(256), np.ones(4)),
    (np.zeros((3, 256, 1)), GOOD_T),
    (np.zeros((3, 256)), np.ones((2, 4))),
    (np.full((3, 256), np.nan), GOOD_T),
    (np.zeros((3, 256)), np.full((3, 4), np.inf)),
    (np.zeros((3, 256)), -GOOD_T),
])
def test_invalid_inputs_rejected(clf, w, t):
    with pytest.raises(ValueError):
        clf.scores(w, t)


def test_output_shape_and_classes(clf):
    s = clf.scores(np.random.default_rng(0).normal(size=(3, 256)) * 0.2, GOOD_T)
    assert s.shape == (3, 5) and np.isfinite(s).all()
    assert clf.classes == ['N', 'S', 'V', 'F', 'Q']


def test_reloaded_model_reproduces_presave_predictions(clf, selected_model):
    with np.load(DATA / 'beats' / 'validation.npz') as f:
        w, t = f['windows_mv'][:2000], f['timing'][:2000]
    with np.load(selected_model / 'reference_validation_scores.npz') as f:
        ref = f['scores'][:2000]
    s = clf.scores(w, t)
    assert (s.argmax(1) == ref.argmax(1)).all()
    np.testing.assert_allclose(s, ref, atol=1e-5)


def test_checksum_mismatch_refused(selected_model, tmp_path):
    copy = tmp_path / 'm'
    shutil.copytree(selected_model, copy)
    weights = next(p for p in copy.iterdir() if p.suffix in ('.pt', '.joblib'))
    weights.write_bytes(weights.read_bytes() + b'0')
    with pytest.raises(ValueError):
        BeatClassifier.load(copy)


def test_cli_rejects_bad_input_in_fresh_process(selected_model, tmp_path):
    bad = tmp_path / 'bad.npz'
    np.savez(bad, windows_mv=np.zeros((2, 100)), timing=np.ones((2, 4)))
    proc = subprocess.run([sys.executable, str(ROOT / 'scripts' / 'predict.py'), '--model', str(selected_model),
                           '--npz', str(bad)], capture_output=True, text=True)
    assert proc.returncode != 0 and 'Invalid input' in proc.stderr
