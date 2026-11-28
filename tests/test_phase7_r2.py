"""Phase 7 round 2: abstained beats stay in every denominator; stretch windows are assigned as pre-registered."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import phase7_r2 as R  # noqa: E402


def test_abstention_counts_as_a_miss_not_as_an_alarm():
    C = np.zeros((5, 6))
    C[0, 0], C[0, 2], C[0, 5] = 80, 10, 10      # 100 N: 80 correct, 10 false V, 10 abstained
    C[2, 2], C[2, 5] = 30, 10                    # 40 V: 30 caught, 10 abstained
    C[1, 1], C[3, 3] = 10, 5
    m = R.metrics6(C)
    assert m['V_recall'] == 30 / 40              # abstained V beats are missed
    assert m['N_to_V'] == 10 / 100               # the denominator keeps the abstained N beats
    assert abs(m['coverage'] - (1 - 20 / 155)) < 1e-12
    assert abs(m['V_precision'] - 30 / 40) < 1e-12  # abstentions are not predictions


def test_stretch_windows():
    valid = np.array([0, 0, 1, 1, 1, 1, 0, 0, 0, 1, 1, 1, 1], dtype=bool)
    record = np.array(['a'] * 13)
    cat, stretches = R.stretch_windows(valid, record, k=2)
    assert cat.tolist() == ['init', 'init', 'steady', 'steady', 'pre', 'pre', 'during', 'during', 'during', 'post', 'post',
                            'steady', 'steady']
    assert stretches == [('a', 6, 3)]


# ----------------------------------------------------------------------------- Amendment 3: deployment and adaptation
from ecgml import p7deploy as D  # noqa: E402


def _toy(n=40, seed=0):
    rng = np.random.default_rng(seed)
    t = rng.normal(size=(n, 216)).astype(np.float32)
    t[:, 90] = 5.0  # positive dominant deflection
    return {'record': np.array(['r'] * n), 't3_valid': np.r_[np.zeros(5, bool), np.ones(n - 5, bool)],
            't3_z': t, 't3_ptp': np.full(n, 6.0, np.float32), 'windows_mv': rng.normal(size=(n, 216)).astype(np.float32)}


def test_adaptation_factors_follow_the_rule_and_hold_while_invalid():
    d = _toy()
    s = D.adapt_factors(d['record'], d['t3_valid'], d['t3_z'], d['t3_ptp'], (1.0, 3.0), 'gain+pol')
    assert np.all(s[:5] == 1.0) and np.allclose(s[5:], 0.5)           # 6 mV clamped to 3 mV; positive -> no flip
    d['t3_valid'][20:25] = False
    d['t3_z'][20:25] *= -1                                              # rows of invalid beats are ignored
    s2 = D.adapt_factors(d['record'], d['t3_valid'], d['t3_z'], d['t3_ptp'], (1.0, 3.0), 'gain+pol')
    assert np.allclose(s2[20:25], 0.5)


def test_adaptation_uses_no_later_beat():
    d = _toy()
    a = D.adapt_factors(d['record'], d['t3_valid'], d['t3_z'], d['t3_ptp'], (1.0, 3.0), 'gain+pol')
    d['t3_z'][30:] *= -1
    d['t3_ptp'][30:] = 0.5
    b = D.adapt_factors(d['record'], d['t3_valid'], d['t3_z'], d['t3_ptp'], (1.0, 3.0), 'gain+pol')
    assert np.array_equal(a[:30], b[:30])


def test_gain_adaptation_cancels_a_pure_gain_error_inside_the_clamp():
    d = _toy()
    d['t3_ptp'][:] = 4.0                                    # true 2 mV wearer recorded at 2x gain; reference range [1, 3]
    s = D.adapt_factors(d['record'], d['t3_valid'], d['t3_z'], d['t3_ptp'], (1.0, 3.0), 'gain')
    e = D.apply_factors(d, s)
    assert np.allclose(e['t3_ptp'][5:], 3.0) and np.allclose(e['windows_mv'][5:], d['windows_mv'][5:] * 0.75)


def test_prepare_from_signal_reproduces_the_engine_without_labels():
    from ecgml import p4engine as E
    from ecgml.labels import LabelMap
    from ecgml.preprocess import load_lead
    from ecgml.common import ROOT, load_json
    cfg = load_json(ROOT / 'phase6' / 'final' / 'P6-T2' / 's42.json')['config']  # exact P6-T2 config, independent of the engine root
    pre = E.preprocess_for(cfg['data'])
    raw, samples, sym = load_lead('209', pre)
    lm = LabelMap()
    bs = samples[np.array([lm.is_beat(s) for s in sym])]
    d, _ = D.prepare_from_signal(raw, bs, 360, cfg)
    ref = E.extract_record('209', cfg, pre, lm)        # the engine path (uses the annotations only to find the beats)
    assert np.array_equal(d['t3_valid'], ref['t3_valid']) and np.array_equal(d['rr2'], ref['rr2'])
    inside = np.isfinite(ref['windows_mv']).all(1)
    assert np.array_equal(d['windows_mv'][inside], ref['windows_mv'][inside])
