"""Read expert beat labels and independent rhythm intervals from pinned records."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly
import wfdb

from ..common import ROOT, load_json

FS = 360
LTAF_SECONDS = 90 * 60
# Seeded draw from PhysioNet LTAFDB 1.0.0 RECORDS, before opening waveforms or labels.
LTAF_SPLIT = {
    'train': ('65', '44', '25', '42', '12', '203', '33', '102', '64', '38', '10', '201'),
    'validation': ('19', '49', '117', '43', '100'),
    'test': ('122', '114', '120', '208', '54', '22', '111', '16'),
}
LTAF_ROOT = ROOT / 'phase10' / 'data' / 'ltafdb'
RHYTHMS = ('NSR', 'AFib', 'Other')
PVC_SYMBOLS = ('V', 'r')
UNKNOWN_BEATS = ('Q', '/', 'f')
KNOWN_BEATS = ('N', 'L', 'R', 'B', 'A', 'a', 'J', 'S', 'V', 'r',
               'F', 'e', 'j', 'n', 'E', 'Q', '/', 'f')


@dataclass
class Reference:
    dataset: str
    record: str
    mv: np.ndarray
    beat: np.ndarray
    symbols: np.ndarray
    rhythm_start: np.ndarray
    rhythm_label: np.ndarray
    quality_markers: np.ndarray

    @property
    def name(self):
        return f'{self.dataset}/{self.record}'

    def rhythm_windows(self, start, end):
        """Class index for a homogeneous [start, end) interval; -1 for transitions or no reference."""
        a = np.searchsorted(self.rhythm_start, start, side='right') - 1
        b = np.searchsorted(self.rhythm_start, np.asarray(end) - 1, side='right') - 1
        return np.where((a == b) & (a >= 0), self.rhythm_label[np.maximum(a, 0)], -1)


def mitdb_split():
    manifest = load_json(ROOT / 'data' / 'splits' / 'split_manifest.json')['partitions']
    subjects = [subject for part in manifest.values() for subject in part['subjects']]
    if len(subjects) != len(set(subjects)):
        raise ValueError('MIT-BIH subjects overlap across partitions')
    return {part: tuple(values['records']) for part, values in manifest.items()}


def _rhythms(annotation, sample, end):
    starts, labels = [0], [-1]
    for index, symbol, note in zip(sample, annotation.symbol, annotation.aux_note):
        note = note.strip('\0 ').upper()
        if index >= end or symbol != '+' or not note.startswith('('):
            continue
        label = {'(N': 0, '(AFIB': 1}.get(note, 2)
        if index == starts[-1]:
            labels[-1] = label
        elif label != labels[-1]:
            starts.append(index)
            labels.append(label)
    return np.asarray(starts), np.asarray(labels)


def load_reference(dataset, record):
    if dataset == 'mitdb':
        path = ROOT / 'data' / 'raw' / record
        source = wfdb.rdrecord(str(path), channel_names=['MLII'])
    elif dataset == 'ltafdb':
        path = LTAF_ROOT / record
        header = wfdb.rdheader(str(path))
        source = wfdb.rdrecord(str(path), sampto=min(header.sig_len, header.fs * LTAF_SECONDS), channels=[0])
    else:
        raise ValueError(f'Unsupported dataset: {dataset}')
    if source.units != ['mV'] or source.n_sig != 1:
        raise ValueError(f'{path} does not contain the expected ECG lead in millivolts')
    annotation = wfdb.rdann(str(path), 'atr')
    raw = source.p_signal[:, 0]
    if source.fs == FS:
        sample = annotation.sample
    elif dataset == 'ltafdb' and source.fs == 128:
        # Offline rate conversion for this benchmark. Live acquisition supplies 360 Hz natively.
        invalid = ~np.isfinite(raw)
        raw = resample_poly(np.where(invalid, 0, raw), 45, 16)
        if invalid.any():
            nearest = np.minimum(np.round(np.arange(len(raw)) * 16 / 45).astype(int), len(invalid) - 1)
            raw[invalid[nearest]] = np.nan
        sample = np.rint(annotation.sample * 45 / 16).astype(np.int64)
    else:
        raise ValueError(f'Unsupported sample rate: {source.fs}')
    symbols = np.asarray(annotation.symbol)
    beat = np.isin(symbols, KNOWN_BEATS) & (sample < len(raw))
    quality = np.isin(symbols, ('~', '|')) & (sample < len(raw))
    starts, rhythms = _rhythms(annotation, sample, len(raw))
    return Reference(dataset, record, raw.astype(np.float32), sample[beat], symbols[beat],
                     starts, rhythms, sample[quality])
