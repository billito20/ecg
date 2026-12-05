"""Prepare detector-aligned beats and causal rhythm windows with reference labels."""

from dataclasses import dataclass

import numpy as np

from ..p8qrs import match
from .features import BeatTemplate, Inputs, RHYTHM_INTERVALS, beat_inputs, qrs_change, rhythm_row, rr_inputs
from .frontend import FS, PRE, POST, RHYTHM_SAMPLES, RHYTHM_STEP, WARMUP, Frontend
from .reference import PVC_SYMBOLS, UNKNOWN_BEATS, Reference

TARGET_BEATS = ('Normal beat', 'PVC', 'Other beat')


def reference_beat_labels(symbols):
    return np.select(
        [np.isin(symbols, UNKNOWN_BEATS), symbols == 'N', np.isin(symbols, PVC_SYMBOLS)],
        [-1, 0, 1],
        default=2,
    ).astype(np.int8)


@dataclass
class Tasks:
    reference: Reference
    beat_input: Inputs
    rhythm_input: Inputs
    beat_samples: np.ndarray
    decisions: np.ndarray
    beat_indices: np.ndarray
    beat_labels: np.ndarray
    rhythm_ends: np.ndarray
    rhythm_indices: np.ndarray
    rhythm_labels: np.ndarray
    reference_beats: np.ndarray
    reference_beat_labels: np.ndarray
    match_indices: np.ndarray
    bad_fraction: float


def beat_eligibility(samples, decisions, bad_counts):
    end = samples + POST
    return ((samples >= PRE) & (end < len(bad_counts)) &
            (decisions < len(bad_counts) - 1) &
            (bad_counts[np.minimum(end, len(bad_counts) - 1)] ==
             bad_counts[np.maximum(samples - PRE, 0)]))


def prepare(reference, mains_hz=50):
    filtered, bad, peaks = Frontend(mains_hz).process(reference.mv)
    peaks = peaks[peaks[:, 0] >= WARMUP]
    samples, decisions = peaks.T
    cumulative_bad = np.r_[0, np.cumsum(bad)]
    beat_indices = np.flatnonzero(beat_eligibility(samples, decisions, cumulative_bad))
    beats = beat_inputs(filtered, samples, rr_inputs(samples), beat_indices)
    beats = BeatTemplate().augment(beats, samples[beat_indices])
    reference_mask = reference.beat >= WARMUP
    ref_beats = reference.beat[reference_mask]
    ref_labels = reference_beat_labels(reference.symbols[reference_mask])
    matches, _ = match(samples, ref_beats)
    beat_labels = np.full(len(samples), -1, dtype=np.int8)
    matched = matches >= 0
    beat_labels[matched] = ref_labels[matches[matched]]

    ends = np.arange(RHYTHM_SAMPLES, len(filtered) + 1, RHYTHM_STEP)
    labels = reference.rhythm_windows(ends - RHYTHM_SAMPLES, ends)
    morphology_change = qrs_change(filtered, samples)
    series, side, rows = [], [], []
    for i in np.flatnonzero(cumulative_bad[ends] == cumulative_bad[ends - RHYTHM_SAMPLES]):
        row = rhythm_row(samples, decisions, morphology_change, ends[i])
        if row is not None:
            rows.append(i)
            series.append(row[0])
            side.append(row[1])
    rhythms = Inputs(np.asarray(series, dtype=np.float32).reshape(-1, 4, RHYTHM_INTERVALS),
                     np.asarray(side, dtype=np.float32).reshape(-1, 15))
    return Tasks(reference, beats, rhythms, samples, decisions, beat_indices, beat_labels, ends,
                 np.array(rows, dtype=np.int64), labels, ref_beats, ref_labels, matches, float(bad.mean()))
