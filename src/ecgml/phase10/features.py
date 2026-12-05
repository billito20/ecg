"""Features shared by training and replay. All windows end at the decision time."""

from dataclasses import dataclass

import numpy as np
import pywt

from .frontend import FS, POST, PRE, RHYTHM_SAMPLES

RHYTHM_INTERVALS = 96
MIN_RHYTHM_INTERVALS = 10


@dataclass
class Inputs:
    series: np.ndarray
    side: np.ndarray

    def take(self, index):
        return Inputs(self.series[index], self.side[index])


def normalize(windows):
    mean = windows.mean(axis=-1, keepdims=True)
    scale = np.maximum(windows.std(axis=-1, keepdims=True), 0.01)
    return np.clip((windows - mean) / scale, -10, 10).astype(np.float32)


def rr_inputs(samples):
    """Past-only timing; an absent interval is represented by zero and a missingness flag."""
    rr = np.r_[0, np.diff(samples)].astype(np.float32) / FS
    past = np.lib.stride_tricks.sliding_window_view(np.r_[np.zeros(8, np.float32), rr], 9)[:, :8]
    count = (past > 0).sum(axis=1)
    average = past.sum(axis=1) / np.maximum(count, 1)
    previous = past[:, -1]
    ratio = np.divide(rr, average, out=np.ones_like(rr), where=average > 0)
    values = np.column_stack((rr, previous, average, ratio, (rr > 0), (count >= 4)))
    return np.clip(values, 0, 5).astype(np.float32)


def beat_inputs(filtered, samples, timing, include):
    """90 samples before and 160 beginning at the detected fiducial, at 360 Hz."""
    offsets = np.arange(-PRE, POST)
    windows = filtered[samples[include, None] + offsets]
    side = np.column_stack((timing[include], np.log1p(np.ptp(windows, axis=1))))
    return Inputs(normalize(windows)[:, None, :], side.astype(np.float32))


class BeatTemplate:
    """Compare each complex with a slowly updated template of earlier plausible beats."""

    def __init__(self):
        self.mean = None
        self.last = None

    def augment(self, inputs, samples):
        series = np.empty((len(samples), 2, PRE + POST), dtype=np.float32)
        side = np.zeros((len(samples), inputs.side.shape[1] + 3), dtype=np.float32)
        side[:, :inputs.side.shape[1]] = inputs.side
        qrs = slice(PRE - 28, PRE + 42)
        for i, (sample, wave, values) in enumerate(zip(samples, inputs.series[:, 0], inputs.side)):
            if self.last is not None and sample - self.last > 4 * FS:
                self.mean = None
            self.last = sample
            reference = self.mean if self.mean is not None else wave
            center = reference[qrs]
            polarity = 1 if center[np.abs(center).argmax()] >= 0 else -1
            difference = wave - reference
            series[i] = polarity * np.stack((wave, difference))
            side[i, -3:] = (
                np.sqrt(np.mean(difference[qrs] ** 2)),
                np.sqrt(np.mean(difference[:PRE-28] ** 2)),
                self.mean is not None,
            )
            rr, ratio = values[0], values[3]
            if 0.33 <= rr <= 1.6 and 0.82 <= ratio <= 1.22:
                if self.mean is None:
                    self.mean = wave.copy()
                else:
                    self.mean += 0.035 * (wave - self.mean)
        return Inputs(series, side)


def wavelet_features(windows):
    """Db4, four levels, symmetric extension. Capture energy by scale and time within the beat."""
    bands = pywt.wavedec(windows, 'db4', mode='symmetric', level=4, axis=1)
    parts = []
    for band in bands:
        parts.extend((band.mean(axis=1), np.log1p((band ** 2).mean(axis=1)), np.abs(band).max(axis=1)))
        parts.extend(np.log1p((block ** 2).mean(axis=1)) for block in np.array_split(band, 4, axis=1))
    # The approximation keeps polarity and shape; the detail energies also capture wide or sharp QRS.
    parts.extend(bands[0].T)
    return np.column_stack(parts).astype(np.float32)


def qrs_change(filtered, beats):
    """Distance between adjacent, amplitude-normalized QRS complexes."""
    offsets = np.arange(-36, 45)
    shape = np.zeros((len(beats), len(offsets)), dtype=np.float32)
    inside = (beats >= 36) & (beats + 45 <= len(filtered))
    shape[inside] = normalize(filtered[beats[inside, None] + offsets])
    change = np.zeros(len(beats), dtype=np.float32)
    change[1:] = np.sqrt(np.mean((shape[1:] - shape[:-1]) ** 2, axis=1))
    return change


def rhythm_row(beats, decisions, morphology_change, end):
    """Inputs from detected beats in the previous 30 seconds, visible before end."""
    start = end - RHYTHM_SAMPLES
    first = np.searchsorted(beats, start)
    last = np.searchsorted(beats, end - 45, side='right')
    indices = np.flatnonzero(decisions[first:last] < end) + first
    if len(indices) <= MIN_RHYTHM_INTERVALS:
        return None
    indices = indices[-(RHYTHM_INTERVALS + 1):]
    rr = np.diff(beats[indices]).astype(np.float32) / FS
    if (rr > 3.0).any():
        return None
    change = morphology_change[indices[1:]]
    delta = np.diff(rr)
    mean, sd = rr.mean(), rr.std()
    mid = np.median(rr)
    low, high = np.quantile(rr, [0.1, 0.9])
    sign_changes = np.mean(delta[1:] * delta[:-1] < 0)
    lag = np.mean((rr[1:] - mean) * (rr[:-1] - mean)) / max(sd ** 2, 1e-5)
    side = np.array([
        len(rr) / 30, mean, sd / mean, mid, (high - low) / mid,
        np.sqrt(np.mean(delta ** 2)) / mean, np.median(np.abs(delta)) / mid,
        np.mean(np.abs(delta) > 0.05), np.mean(np.abs(delta) > 0.15),
        sign_changes, lag, np.mean(change), np.quantile(change, 0.9),
        np.mean(change > 0.9), np.mean((rr[:-1] < 0.8 * mid) & (rr[1:] > 1.2 * mid)),
    ], dtype=np.float32)
    series = np.zeros((4, RHYTHM_INTERVALS), dtype=np.float32)
    series[0, -len(rr):] = rr
    series[1, -len(rr):] = np.r_[0, delta]
    series[2, -len(rr):] = change
    series[3, -len(rr):] = 1
    return series, side


def svm_inputs(inputs, task):
    if task == 'beat':
        waves = [wavelet_features(inputs.series[:, channel]) for channel in range(inputs.series.shape[1])]
        return np.concatenate((*waves, inputs.side), axis=1)
    return inputs.side
