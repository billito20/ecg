"""Leakage and consistency checks for the phase-3 input variants."""
import inspect

import numpy as np
import pytest

from ecgml.patient_relative import pr_features, running_templates
from ecgml.phase3 import extract_record, phase3_config, variant_path, variant_preprocess
from ecgml.preprocess import bandpass, rr_timing
from ecgml.training import CNNInputs

PR_CFG = phase3_config()['patient_relative']


def synthetic_beats(n=80, length=216, seed=0):
    rng = np.random.default_rng(seed)
    base = np.exp(-0.5 * ((np.arange(length) - 90) / 6.0) ** 2)
    windows = base + 0.05 * rng.normal(size=(n, length))
    samples = np.cumsum(rng.integers(280, 300, size=n))
    return windows.astype(np.float32), rr_timing(samples)


def test_template_uses_no_future_beats():
    w, t = synthetic_beats()
    ref = running_templates(w, t, PR_CFG)
    w2, t2 = w.copy(), t.copy()
    w2[50:] = np.random.default_rng(1).normal(size=w2[50:].shape)  # change every beat from index 50 on
    t2[50:, :] = 0.3
    new = running_templates(w2, t2, PR_CFG)
    for a, b in zip(ref, new):
        np.testing.assert_array_equal(np.asarray(a)[:50], np.asarray(b)[:50])
    # beat 50's own template is built only from beats < 50
    np.testing.assert_array_equal(ref[0][50], new[0][50])


def test_template_function_takes_no_labels():
    params = set(inspect.signature(running_templates).parameters)
    assert params == {'windows_mv', 'timing', 'cfg'}


def test_premature_and_misshapen_beats_are_not_accepted():
    w, t = synthetic_beats()
    w[40] = -w[40]  # inverted morphology
    t[41, 0] = 0.4 * t[41, 2]  # premature by RR
    _, _, ready, accepted = running_templates(w, t, PR_CFG)
    assert ready[10:].all() and not accepted[40] and not accepted[41]


def test_pr_features_neutral_when_template_equals_beat():
    w, t = synthetic_beats(n=5)
    from ecgml.features import zscore
    f = pr_features(w, zscore(w), w.max(1) - w.min(1), np.zeros(5, bool), 360, 90)
    np.testing.assert_allclose(f[:, 0], 1, atol=1e-5)   # correlation
    np.testing.assert_allclose(f[:, 1:5], 0, atol=1e-5)  # differences
    np.testing.assert_allclose(f[:, 5:7], 1, atol=1e-5)  # ratios


def test_causal_filter_output_independent_of_future_samples():
    pre = variant_preprocess('causal')
    x = np.random.default_rng(0).normal(size=5000)
    y = x.copy()
    y[3000:] += 5.0
    np.testing.assert_array_equal(bandpass(x, pre)[:3000], bandpass(y, pre)[:3000])
    zero_phase = variant_preprocess('original')
    assert not np.array_equal(bandpass(x, zero_phase)[:3000], bandpass(y, zero_phase)[:3000])  # sanity: non-causal differs


def test_no_post_rr_inputs_ignore_the_next_beat():
    pre = variant_preprocess('window350_no_post_rr')
    w, t = synthetic_beats(n=30)
    t[:, 1] = 0.0
    d = {'windows_mv': w, 'timing': t, 'y': np.zeros(30, np.int8)}
    inputs = CNNInputs(d, pre, 'waveform+rr')
    assert not any('post' in n for n in inputs.names)
    t2 = t.copy()
    t2[:, 1] = 9.9  # any value in the post-RR column must not matter
    a = inputs.tensors(d)[1].numpy()
    b = inputs.tensors(dict(d, timing=t2))[1].numpy()
    np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize('variant', ['causal_patient_relative'])
def test_record_template_unchanged_when_record_is_truncated(variant):
    """Real record: truncating the signal after beat k must not change templates/features for beats < k."""
    pre = variant_preprocess(variant)
    full = extract_record('208', pre, PR_CFG)
    import ecgml.phase3 as p3mod
    from ecgml import preprocess as pp
    raw, samples, symbols = pp.load_lead('208', pre)
    cut = 300000
    orig_load = p3mod.load_lead
    p3mod.load_lead = lambda record, pre: (raw[:cut], samples[samples < cut - 1000], [s for s, x in zip(symbols, samples) if x < cut - 1000])
    try:
        part = extract_record('208', pre, PR_CFG)
    finally:
        p3mod.load_lead = orig_load
    k = len(part['sample']) - 2  # last beats lose post-RR / window; compare the earlier ones
    for key in ('template_z', 'template_ptp_mv', 'template_ready', 'template_accepted', 'windows_mv'):
        np.testing.assert_array_equal(full[key][:k], part[key][:k], err_msg=key)
    np.testing.assert_array_equal(full['timing'][:k][:, [0, 2, 3]], part['timing'][:k][:, [0, 2, 3]])


def test_variant_files_share_the_original_beat_set():
    names = [n for n in phase3_config()['variants'] if variant_path(n).exists()]
    if len(names) < 2:
        pytest.skip('run scripts/prepare_phase3.py first')
    keys = None
    for n in names:
        with np.load(variant_path(n)) as f:
            k = (f['record'].tolist(), f['sample'].tolist(), f['y'].tolist())
        keys = keys or k
        assert k == keys, n
