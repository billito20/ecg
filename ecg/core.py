from pathlib import Path
import json
from collections import deque
import numpy as np
from scipy import signal

ROOT = Path(__file__).resolve().parents[1]
CFG = json.loads((ROOT / 'config.json').read_text())
CLASSES = ['N', 'S', 'V', 'F', 'Q']
# de Chazal et al. (2004), Table I; escape beats e/j belong to N.
GROUPS = {'N': ['N', 'L', 'R', 'e', 'j'], 'S': ['A', 'a', 'J', 'S'],
          'V': ['V', 'E'], 'F': ['F'], 'Q': ['/', 'f', 'Q']}
MAPPING = {symbol: CLASSES.index(group) for group, symbols in GROUPS.items() for symbol in symbols}
NON_BEATS = ['+', '~', '|', '!', '[', ']', 'x', '"', '^', '=', 'p', 't', 'u', 's', 'T', '*', 'D', '(', ')', '@', '`']

def save_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, allow_nan=False), encoding='utf-8')

def patient_id(record):
    return '201_202' if str(record) in ('201', '202') else str(record)

def sos():
    return signal.butter(CFG['filter_order'], CFG['filter_hz'], btype='bandpass', fs=CFG['fs'], output='sos')

class CausalFilter:
    def __init__(self):
        self.sos = sos()
        self.zi = np.zeros((len(self.sos), 2))

    def process(self, values):
        x = np.asarray(values, dtype=np.float64)
        if x.ndim != 1 or not np.isfinite(x).all():
            raise ValueError('Expected finite one-dimensional ECG samples in mV')
        y, self.zi = signal.sosfilt(self.sos, x, zi=self.zi)
        return y

def normalize(segments):
    x = np.asarray(segments, dtype=np.float32)
    return np.clip((x - x.mean(axis=-1, keepdims=True)) / np.maximum(x.std(axis=-1, keepdims=True), 1e-5), -6, 6)

def windows(filtered, peaks):
    peaks = np.asarray(peaks, dtype=np.int64)
    valid = (peaks >= max(CFG['pre_samples'], CFG['warmup_samples'])) & (peaks + CFG['post_samples'] <= len(filtered))
    keep = peaks[valid]
    offsets = np.arange(-CFG['pre_samples'], CFG['post_samples'])
    x = normalize(filtered[keep[:, None] + offsets])
    return x, valid

def rr_features(peaks):
    """Past intervals only. First interval uses a fixed 1s prior, never labels."""
    peaks = np.asarray(peaks)
    if not len(peaks):
        return np.empty((0,2),dtype=np.float32)
    rr = np.r_[1., np.diff(peaks) / CFG['fs']]
    out = []
    history = deque(maxlen=8)
    for value in rr:
        prev_mean = np.mean(history) if history else 1.
        out.append([np.clip(value, .2, 3.), np.clip(value / max(prev_mean, .2), .2, 3.)])
        history.append(value)
    return np.asarray(out, dtype=np.float32).reshape(-1, 2)

def features(x, rr):
    """54 morphology samples plus descriptive statistics and past RR features."""
    return np.c_[x[:, ::4], x.max(1), x.min(1), np.mean(np.abs(np.diff(x)), axis=1),
                 np.mean(x*x, axis=1), rr].astype(np.float32)

class PeakDetector:
    """Causal absolute-amplitude detector; trailing threshold, 80ms confirmation.

    Deliberately simple research baseline, not a validated QRS algorithm.
    A candidate is never revised after emission. Threshold recalculated every 1s
    from the preceding 2s, with a fixed .15mV startup threshold.
    """
    def __init__(self):
        self.history = deque(maxlen=720)
        self.i = -1
        self.threshold = .15
        self.candidate = None
        self.last = -10000

    def process(self, filtered):
        events = []
        for value in filtered:
            self.i += 1
            a = abs(float(value))
            if self.i % 360 == 0 and len(self.history) == 720:
                h = np.asarray(self.history)
                median = np.median(h)
                self.threshold = max(.08, median + 3.0 * np.median(np.abs(h - median)))
            self.history.append(a)
            if self.i < CFG['warmup_samples']:
                continue
            if self.candidate is None:
                if a > self.threshold and self.i - self.last >= 90:
                    self.candidate = [self.i, a]
            else:
                if a > self.candidate[1]:
                    self.candidate = [self.i, a]
                if self.i - self.candidate[0] >= 29:
                    peak = self.candidate[0]
                    events.append((peak, self.i))
                    self.last = peak
                    self.candidate = None
        return events

def detected_peaks(filtered, chunk_size=360):
    detector = PeakDetector()
    events = []
    for start in range(0, len(filtered), chunk_size):
        events.extend(detector.process(filtered[start:start+chunk_size]))
    return np.asarray(events, dtype=np.int64).reshape(-1, 2)
