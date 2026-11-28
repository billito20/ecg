"""Signal preprocessing and beat segmentation at reference annotation locations.

Model input per beat (the contract used by training and saved-model inference):
  windows_mv : (n, 256) band-pass filtered MLII samples in mV, window [beat-90, beat+166)
  timing     : (n, 4) [pre_rr, post_rr, local_rr, avg_rr] in seconds
Annotation symbols are used only for the target label and for which positions are beats;
they are never an input feature.
"""
from collections import Counter

import numpy as np
import wfdb
from scipy import signal

from .common import ROOT, load_config
from .labels import LabelMap

TIMING_NAMES = ['pre_rr', 'post_rr', 'local_rr', 'avg_rr']


def window_length(cfg):
    return cfg['window']['pre_samples'] + cfg['window']['post_samples']


def load_lead(record, cfg=None, data_cfg=None):
    """Original MLII samples (mV) and the reference annotations for one record."""
    cfg = cfg or load_config('preprocess')
    data_cfg = data_cfg or load_config('data')
    path = str(ROOT / data_cfg['raw_dir'] / record)
    rec = wfdb.rdrecord(path)
    if rec.fs != cfg['fs']:
        raise ValueError(f'{record}: fs {rec.fs} != {cfg["fs"]}')
    if cfg['lead'] not in rec.sig_name:
        raise ValueError(f'{record}: lead {cfg["lead"]} missing ({rec.sig_name})')
    ch = rec.sig_name.index(cfg['lead'])
    if rec.units[ch] != 'mV':
        raise ValueError(f'{record}: unexpected units {rec.units[ch]}')
    ann = wfdb.rdann(path, 'atr')
    return rec.p_signal[:, ch].astype(np.float64), np.asarray(ann.sample, dtype=np.int64), list(ann.symbol)


def repair_invalid(x):
    """Linearly interpolate non-finite samples; return repaired signal and the invalid mask."""
    x = np.asarray(x, dtype=np.float64).copy()
    invalid = ~np.isfinite(x)
    if invalid.all():
        raise ValueError('Signal has no finite samples')
    if invalid.any():
        idx = np.arange(len(x))
        x[invalid] = np.interp(idx[invalid], idx[~invalid], x[~invalid])
    return x, invalid


def bandpass(x, cfg=None):
    cfg = cfg or load_config('preprocess')
    f = cfg['filter']
    sos = signal.butter(f['order'], [f['low_hz'], f['high_hz']], btype='bandpass', fs=cfg['fs'], output='sos')
    if f['zero_phase']:
        return signal.sosfiltfilt(sos, x)
    # Causal: each output sample depends only on current and past input samples.
    y, _ = signal.sosfilt(sos, x, zi=signal.sosfilt_zi(sos) * x[0])
    return y


def rr_timing(beat_samples, cfg=None):
    """[pre_rr, post_rr, local_rr, avg_rr] in seconds for every beat; NaN where undefined.

    local_rr = mean of up to `local_beats` most recent pre-RR intervals (including the current one).
    avg_rr   = mean of pre-RR intervals of beats within the preceding `average_seconds`.
    Only local_rr/avg_rr/pre_rr are causal; post_rr requires the next beat.
    """
    cfg = cfg or load_config('preprocess')
    fs, rr_cfg = cfg['fs'], cfg['rr']
    s = np.asarray(beat_samples, dtype=np.int64)
    n = len(s)
    out = np.full((n, 4), np.nan)
    if n < 2:
        return out
    pre = np.r_[np.nan, np.diff(s) / fs]
    post = np.r_[np.diff(s) / fs, np.nan]
    valid_pre = np.nan_to_num(pre)
    has_pre = np.r_[0, np.ones(n - 1)]
    csum = np.r_[0, np.cumsum(valid_pre)]
    ccount = np.r_[0, np.cumsum(has_pre)]
    idx = np.arange(n)
    lo_local = np.maximum(idx - rr_cfg['local_beats'] + 1, 0)
    local = (csum[idx + 1] - csum[lo_local]) / np.maximum(ccount[idx + 1] - ccount[lo_local], 1)
    lo_avg = np.searchsorted(s, s - rr_cfg['average_seconds'] * fs, side='left')
    avg = (csum[idx + 1] - csum[lo_avg]) / np.maximum(ccount[idx + 1] - ccount[lo_avg], 1)
    out[:, 0], out[:, 1], out[:, 2], out[:, 3] = pre, post, local, avg
    out[0, 2:] = np.nan
    return out


def segment(filtered, centers, cfg=None):
    """Windows (n, L) around each centre; rows outside the record are NaN and flagged invalid."""
    cfg = cfg or load_config('preprocess')
    pre, post = cfg['window']['pre_samples'], cfg['window']['post_samples']
    # Causal filtering delays the QRS; shift windows by the design group delay (0 for zero-phase).
    centers = np.asarray(centers, dtype=np.int64) + int(cfg['filter'].get('delay_compensation_samples', 0))
    inside = (centers - pre >= 0) & (centers + post <= len(filtered))
    windows = np.full((len(centers), pre + post), np.nan, dtype=np.float32)
    offsets = np.arange(-pre, post)
    if inside.any():
        windows[inside] = filtered[centers[inside][:, None] + offsets]
    return windows, inside


def process_record(record, labels=None, cfg=None):
    """All classifiable beats of one record plus a per-reason exclusion count."""
    cfg = cfg or load_config('preprocess')
    labels = labels or LabelMap()
    raw, samples, symbols = load_lead(record, cfg)
    repaired, invalid = repair_invalid(raw)
    filtered = bandpass(repaired, cfg)

    exclusions = Counter()
    is_beat = np.array([labels.is_beat(s) for s in symbols], dtype=bool)
    for s in np.asarray(symbols)[~is_beat]:
        exclusions[f'{labels.exclusion_reason(s)}:{s}'] += 1
    beat_samples = samples[is_beat]
    beat_symbols = np.asarray(symbols)[is_beat]
    timing = rr_timing(beat_samples, cfg)
    windows, inside = segment(filtered, beat_samples, cfg)

    pre, post = cfg['window']['pre_samples'], cfg['window']['post_samples']
    touches_invalid = np.zeros(len(beat_samples), dtype=bool)
    if invalid.any():
        bad_cum = np.r_[0, np.cumsum(invalid)]
        lo = np.clip(beat_samples - pre, 0, len(raw))
        hi = np.clip(beat_samples + post, 0, len(raw))
        touches_invalid = (bad_cum[hi] - bad_cum[lo]) > 0
    needed = [0, 1, 2, 3] if cfg['rr']['use_post_rr'] else [0, 2, 3]
    rr_ok = np.isfinite(timing[:, needed]).all(1)

    keep = np.ones(len(beat_samples), dtype=bool)
    for mask, reason in ((~inside, 'window_outside_record'), (touches_invalid, 'window_has_invalid_samples'),
                         (~rr_ok, 'rr_undefined_at_record_edge')):
        hit = keep & mask
        exclusions[reason] += int(hit.sum())
        keep &= ~mask
    if not cfg['rr']['use_post_rr']:
        timing[:, 1] = np.nan_to_num(timing[:, 1], nan=0.0)
    y = np.array([labels.index(s) for s in beat_symbols[keep]], dtype=np.int8)
    return {
        'windows_mv': windows[keep], 'timing': timing[keep].astype(np.float32), 'y': y,
        'sample': beat_samples[keep], 'symbol': beat_symbols[keep],
        'record': np.full(int(keep.sum()), record), 'exclusions': {k: v for k, v in exclusions.items() if v},
        'raw': raw, 'filtered': filtered,
    }
