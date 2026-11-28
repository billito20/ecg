"""Phase-6 template-integrity mechanisms: equivalence, causality and the patient-share cap."""
import numpy as np
import pytest

from ecgml.labels import LabelMap
from ecgml.p4engine import _windows, load_experiment, patient_share_cap_weights, preprocess_for
from ecgml.p4features import rr_v2, template_v2
from ecgml.p6template import template_v3
from ecgml.preprocess import bandpass, load_lead, repair_invalid, rr_timing

CFG = load_experiment('E602')
V2 = CFG['template_v2']
SWITCHES = {
    'strict': {'strict': {'corr': 0.97, 'rr_stability': 0.12, 'width_ratio': 1.25, 'ptp_ratio': [0.7, 1.4]}},
    'quarantine': {'quarantine': {'post_gate': [0.85, 1.2], 'next_corr': 0.9}},
    'multi': {'multi': {'max_clusters': 3, 'join_corr': 0.95}},
    'rollback': {'rollback': {'drift_threshold': 0.85, 'refresh_consistency': 0.95, 'refresh_corr': 0.95}},
}


def _record(rec='208'):
    pre = preprocess_for(CFG['data'])
    lm = LabelMap()
    raw, samples, sym = load_lead(rec, pre)
    x, _ = repair_invalid(raw)
    f = bandpass(x, pre)
    bs = samples[np.array([lm.is_beat(s) for s in sym])]
    t64 = rr_timing(bs, pre)
    w, _ = _windows(f, bs, 90, 126, 2, (bs - 90 >= 0) & (bs + 166 <= len(f)))
    return w, rr_v2(bs, 360, CFG['rr_v2']), t64[:, 0]


def test_v3_with_all_switches_off_equals_v2():
    w, r2, pre_rr = _record('207')
    a = template_v2(w, r2, pre_rr, V2)
    b = template_v3(w, r2, pre_rr, V2)
    for x, y in zip(a[:4], b[:4]):
        assert np.array_equal(np.asarray(x), np.asarray(y), equal_nan=True)
    assert np.array_equal(a[4], b[4][:, :4])


@pytest.mark.parametrize('name', sorted(SWITCHES))
def test_v3_mechanisms_use_no_future_beats(name):
    w, r2, pre_rr = _record('208')
    cfg = dict(V2, **SWITCHES[name])
    k = 900
    a = template_v3(w, r2, pre_rr, cfg)
    w2 = w.copy()
    w2[k:] = np.random.default_rng(0).normal(size=w2[k:].shape)  # change every beat from k on
    r22, rr2_ = r2.copy(), pre_rr.copy()
    r22[k:] = 0.4
    rr2_[k:] = 0.3
    b = template_v3(w2, r22, rr2_, cfg)
    for idx in (0, 1, 2, 4):  # template, ptp, valid, extra (accepted is an audit flag set after the fact)
        assert np.array_equal(np.asarray(a[idx])[:k], np.asarray(b[idx])[:k], equal_nan=True), (name, idx)


def test_multi_cluster_eviction_runs():
    w, r2, pre_rr = _record('208')
    out = template_v3(w, r2, pre_rr, dict(V2, multi={'max_clusters': 2, 'join_corr': 0.99}))  # forces evictions
    assert out[5]['clusters_created'] > 2


def test_multi_with_quarantine_is_rejected():
    w, r2, pre_rr = _record('208')
    with pytest.raises(ValueError):
        template_v3(w[:50], r2[:50], pre_rr[:50], dict(V2, **SWITCHES['multi'], **SWITCHES['quarantine']))


def test_patient_share_cap():
    subj = np.array(['208'] * 373 + ['a'] * 20 + ['b'] * 22 + ['n'] * 100)
    y = np.array([3] * 415 + [0] * 100)
    m = patient_share_cap_weights(subj, y, {'F': 0.5})
    f = y == 3
    assert abs(m[f & (subj == '208')].sum() / m[f].sum() - 0.5) < 1e-3
    assert abs(m[f].sum() - 415) < 1e-3 and np.all(m[~f] == 1)
