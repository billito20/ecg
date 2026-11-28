import json

import numpy as np
import pytest

from ecgml.common import DATA
from ecgml.features import zscore
from ecgml.preprocess import process_record, repair_invalid, rr_timing, segment


def test_rr_timing_values():
    s = np.array([0, 360, 720, 1260, 1620])  # intervals 1.0, 1.0, 1.5, 1.0 s
    t = rr_timing(s)
    assert np.isnan(t[0, 0]) and np.isnan(t[-1, 1])
    np.testing.assert_allclose(t[3, :2], [1.5, 1.0])
    np.testing.assert_allclose(t[3, 2], np.mean([1.0, 1.0, 1.5]))
    np.testing.assert_allclose(t[2, 3], 1.0)


def test_rr_history_features_are_causal():
    a = rr_timing(np.array([0, 360, 720, 1080, 1440]))
    b = rr_timing(np.array([0, 360, 720, 1080, 1800]))  # only the last interval differs
    np.testing.assert_allclose(a[:4, [0, 2, 3]], b[:4, [0, 2, 3]])


def test_segment_boundaries():
    w, inside = segment(np.arange(1000, dtype=float), [50, 500, 900])
    assert inside.tolist() == [False, True, False]
    assert w.shape == (3, 256)
    np.testing.assert_array_equal(w[1], np.arange(500 - 90, 500 + 166))


def test_repair_invalid():
    x, bad = repair_invalid(np.array([0.0, np.nan, 2.0, np.inf, 4.0]))
    np.testing.assert_allclose(x, [0, 1, 2, 3, 4])
    assert bad.tolist() == [False, True, False, True, False]


def test_zscore_gain_and_offset_invariant():
    w = np.random.default_rng(0).normal(size=(5, 256))
    np.testing.assert_allclose(zscore(w), zscore(3.0 * w + 2.0), atol=1e-5)


@pytest.mark.parametrize('partition', ['train', 'validation'])
def test_saved_beats_match_fresh_preprocessing(partition, manifest_path):
    record = json.loads(manifest_path.read_text())['partitions'][partition]['records'][0]
    with np.load(DATA / 'beats' / f'{partition}.npz') as f:
        m = f['record'] == record
        saved = {k: f[k][m] for k in ('windows_mv', 'timing', 'y', 'sample')}
    fresh = process_record(record)
    for k in saved:
        np.testing.assert_array_equal(saved[k], fresh[k])
    assert saved['windows_mv'].shape[1] == 256
