"""Phase-4 checks: input equivalence with the legacy path, causality of the new feature blocks, patient weighting."""
import inspect

import numpy as np
import pytest

from ecgml.p4engine import P4, P4Inputs, data_id, load_data, load_experiment, patient_class_weights
from ecgml.p4features import rr_v2, template_v2
from ecgml.training import CNNInputs


def _data(exp):
    did = data_id(load_experiment(exp))
    if not (P4 / 'data' / did / 'development.npz').exists():
        pytest.skip('run scripts/phase4.py build first')
    return load_data(did)


def test_p4_inputs_identical_to_legacy_phase3_inputs():
    d, pre = _data('R-C1')
    idx = np.arange(0, len(d['y']), 7)
    sub = {k: v[idx] for k, v in d.items()}
    legacy = CNNInputs(sub, pre, 'waveform+rr', patient_relative=True)
    new = P4Inputs(sub, pre, {'channels': ['beat', 'template_v1'], 'side_blocks': ['timing_v1', 'amplitude', 'pr_v1']})
    assert legacy.names == new.names
    for a, b in zip(legacy.tensors(sub), new.tensors(sub)):
        assert np.array_equal(a.numpy(), b.numpy())


def _beats(n=120, seed=0):
    rng = np.random.default_rng(seed)
    samples = np.cumsum(rng.integers(260, 320, size=n))
    base = np.exp(-0.5 * ((np.arange(216) - 90) / 6.0) ** 2)
    windows = (base + 0.03 * rng.normal(size=(n, 216))).astype(np.float32)
    return samples, windows


CFG = load_experiment('R-C1')


def test_rr_v2_uses_no_future_beats():
    s, _ = _beats()
    a = rr_v2(s, 360, CFG['rr_v2'])
    s2 = s.copy()
    s2[60:] = s2[60:] + np.arange(1, len(s2) - 59) * 37  # change every interval after beat 60
    b = rr_v2(s2, 360, CFG['rr_v2'])
    np.testing.assert_array_equal(a[:60], b[:60])


def test_template_v2_uses_no_future_beats_or_labels():
    s, w = _beats()
    rr2 = rr_v2(s, 360, CFG['rr_v2'])
    pre_rr = np.r_[np.nan, np.diff(s) / 360]
    a = template_v2(w, rr2, pre_rr, CFG['template_v2'])
    w2 = w.copy()
    w2[70:] = np.random.default_rng(3).normal(size=w2[70:].shape)
    b = template_v2(w2, rr2, pre_rr, CFG['template_v2'])
    for k, (x, y) in enumerate(zip(a, b)):
        if k == 3:
            continue  # 'accepted' is an audit flag that can be set retrospectively at consensus initialisation
        np.testing.assert_array_equal(np.asarray(x)[:70], np.asarray(y)[:70])
    assert set(inspect.signature(template_v2).parameters) == {'windows_mv', 'rr2', 'pre_rr', 'cfg'}


def test_template_v2_rejects_premature_runs():
    s, w = _beats()
    s = s.copy()
    s[80:85] = s[79] + np.cumsum(np.full(5, 170))  # a run of 5 premature beats
    s[85:] = s[85:] - (s[85] - s[84]) + 290
    rr2 = rr_v2(s, 360, CFG['rr_v2'])
    pre_rr = np.r_[np.nan, np.diff(s) / 360]
    _, _, _, accepted, _ = template_v2(w, rr2, pre_rr, CFG['template_v2'])
    assert not accepted[80:85].any()
    assert rr2[83, 7] >= 2  # premature-run counter sees the run


def test_patient_class_weights_preserve_class_totals():
    subj = np.array(['a'] * 90 + ['b'] * 10 + ['a'] * 5 + ['b'] * 5)
    y = np.array([0] * 100 + [1] * 10)
    m = patient_class_weights(subj, y, 0.5)
    for c in (0, 1):
        assert np.isclose(m[y == c].sum(), (y == c).sum())
    assert m[(subj == 'b') & (y == 0)].mean() > m[(subj == 'a') & (y == 0)].mean()
