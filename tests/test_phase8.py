"""Phase 8: causal QRS detection, quality rule, matching, metric denominators and the C4 noise hook."""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

from ecgml import p8qrs as Q
from ecgml.preprocess import load_lead

ROOT = Path(__file__).resolve().parents[1]
PRE = {'fs': 360, 'lead': 'MLII', 'filter': {'type': 'butterworth_bandpass', 'low_hz': 0.5, 'high_hz': 40.0, 'order': 2, 'zero_phase': False}}


def _sig(rec='209', seconds=120):
    raw, samples, _ = load_lead(rec)
    return raw[: seconds * 360]


def test_detector_decisions_ignore_later_samples():
    x = _sig()
    det, dec = Q.detect_qrs(x)
    t = 80 * 360
    y = x.copy()
    y[t:] = np.random.default_rng(0).normal(0, 1.0, len(y) - t)
    det2, dec2 = Q.detect_qrs(y)
    a, b = det[dec < t], det2[dec2 < t]
    assert len(a) > 50 and np.array_equal(a, b)


def test_detector_finds_beats_on_a_development_record():
    x = _sig('101', 300)
    raw, ann, sym = load_lead('101')
    det, _ = Q.detect_qrs(x)
    ann = ann[(ann >= 720) & (ann < len(x) - 100)]
    det = det[det >= 720]
    d2a, a2d = Q.match(det, ann)
    assert (a2d >= 0).mean() > 0.97          # loose sanity bound; the measured value is reported, not asserted


def test_match_is_one_to_one_within_tolerance():
    d2a, a2d = Q.match(np.array([100, 160, 1000]), np.array([110, 150, 2000]))
    assert d2a.tolist() == [0, 1, -1] and a2d.tolist() == [0, 1, -1]


def test_quality_flags_look_ahead_only_to_the_window_end():
    x = _sig()
    beats = np.array([20 * 360, 40 * 360])
    a = Q.quality_flags(x, beats)
    y = x.copy()
    y[40 * 360 + 127:] = y[40 * 360 + 127]   # a flat line starting after the second beat's window
    assert np.array_equal(a, Q.quality_flags(y, beats))
    y = x.copy()
    y[40 * 360 - 3 * 360:40 * 360 - 18] = 0.0   # 3-s flat line (electrode off) ending just before the second beat
    assert Q.quality_flags(y, beats).tolist() == [a[0], True]
    # documented limitation: a ~1.1-s flat line is NOT caught by the signal rule (the causal filter's transient keeps
    # the 1-s spread above 0.02 mV); short disconnections must come from the AD8232 lead-off pins
    y = x.copy()
    y[40 * 360 - 500:40 * 360 - 100] = 0.0
    assert Q.quality_flags(y, beats).tolist() == [a[0], False]


def _load_phase8():
    spec = importlib.util.spec_from_file_location('phase8_drv', ROOT / 'scripts' / 'phase8.py')
    sys.path.insert(0, str(ROOT / 'scripts'))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_missed_and_abstained_beats_stay_in_the_denominator():
    m = _load_phase8()
    C = np.zeros((5, 6))
    C[2, 2], C[2, 5] = 8, 2                   # 10 V beats: 8 caught, 2 missed/abstained
    C[0, 0], C[0, 2], C[0, 5] = 90, 5, 5      # 100 N beats
    C[1, 1], C[3, 3] = 5, 5
    r = m.m6(C)
    assert r['V_recall'] == 0.8 and r['N_to_V'] == 0.05 and abs(r["answered"] - (1 - 7 / 120)) < 1e-12


def test_noise_mix_keeps_length_and_clean_blocks():
    spec = importlib.util.spec_from_file_location('p8train', ROOT / 'scripts' / 'phase8_train.py')
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    x = _sig('101', 300)
    y = m.noise_mix(x, '101', {'kinds': ['BW', 'MAINS', 'EMG'], 'block_s': 60})
    assert len(y) == len(x)
    assert np.allclose(y[2 * 360:58 * 360], x[2 * 360:58 * 360])          # first block clean (away from the ramps)
    assert not np.allclose(y[62 * 360:118 * 360], x[62 * 360:118 * 360])  # second block noisy
