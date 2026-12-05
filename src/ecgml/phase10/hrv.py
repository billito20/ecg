"""Short-term HRV from contiguous normal-to-normal intervals."""

import numpy as np

from .frontend import FS

WINDOW_S = 300
MIN_INTERVALS = 60
MIN_NN_FRACTION = 0.8


def unavailable(status, nn=0, pairs=0):
    return {'status': status, 'window_s': WINDOW_S, 'nn_intervals': int(nn), 'successive_pairs': int(pairs),
            'rmssd_ms': None, 'sdnn_ms': None, 'pnn50_pct': None}


def measurements(peaks, normal):
    """Calculate a 5-minute window whose time coverage and rhythm were checked by the caller."""
    intervals = np.diff(peaks)
    nn = normal[:-1] & normal[1:] & (intervals >= 0.27 * FS) & (intervals <= 2 * FS)
    if nn.any():
        median = np.median(intervals[nn])
        nn &= (intervals >= 0.55 * median) & (intervals <= 1.7 * median)
    pairs = nn[:-1] & nn[1:]
    count, pair_count = nn.sum(), pairs.sum()
    if count < MIN_INTERVALS or count < MIN_NN_FRACTION * len(nn) or pair_count < 2:
        return unavailable('insufficient_nn', count, pair_count)
    diff = np.diff(intervals)[pairs]
    ms = 1000 / FS
    return {'status': 'ok', 'window_s': WINDOW_S, 'nn_intervals': int(count), 'successive_pairs': int(pair_count),
            'rmssd_ms': float(np.sqrt(np.mean(diff.astype(float) ** 2)) * ms),
            'sdnn_ms': float(np.std(intervals[nn], ddof=1) * ms),
            'pnn50_pct': float(100 * np.mean(np.abs(diff) > FS * 0.05))}


def heart_rate(peaks):
    rr = np.diff(peaks)
    if len(rr) < 2 or (rr < 0.2 * FS).any() or (rr > 3 * FS).any():
        return None
    return float(60 * FS / rr.mean())
