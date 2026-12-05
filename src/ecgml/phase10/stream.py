"""Bounded-memory app telemetry driven by the same features as offline evaluation."""

from collections import deque

import numpy as np

from .alerts import PVC_ALERT_PROB, Alerts
from .features import BeatTemplate, Inputs, beat_inputs, qrs_change, rhythm_row, rr_inputs
from .frontend import FS, POST, PRE, RHYTHM_SAMPLES, RHYTHM_STEP, Frontend
from .hrv import WINDOW_S, heart_rate, measurements, unavailable
from .models import beat_decisions
from .reference import RHYTHMS

STATUS_STEPS = WINDOW_S * FS // RHYTHM_STEP
FILTERED_HISTORY = RHYTHM_SAMPLES + 5 * FS
MAX_FEED = FS


def session(source, first_sample=0):
    return {'type': 'session', 'schema_version': 1, 'source': source, 'first_sample': first_sample,
            'sampling_rate_hz': FS, 'signal_type': 'ECG', 'units': 'mV'}


def sample_packet(first, mv, off):
    return {'type': 'samples', 'first_sample': first,
            'sample_values_mv': [round(float(v), 4) if np.isfinite(v) else None for v in mv],
            'lead_off': np.flatnonzero(off).tolist()}


class Stream:
    def __init__(self, models, threshold, first_sample=0, pvc_alert_prob=PVC_ALERT_PROB['cnn']):
        self.models, self.threshold = models, threshold
        self.offset = first_sample
        self.frontend = Frontend()
        self.template = BeatTemplate()
        self.alerts = Alerts(pvc_prob=pvc_alert_prob)
        self.filtered = np.empty(0, np.float32)
        self.bad = np.empty(0, bool)
        self.off = np.empty(0, bool)
        self.start = self.end = 0
        self.peaks = np.empty((0, 2), np.int64)
        self.processed = 0
        self.history = deque()
        self.rhythms = deque(maxlen=STATUS_STEPS)
        self.next_status = RHYTHM_STEP

    def _beat_messages(self):
        ready = np.maximum(self.peaks[:, 0] + POST, self.peaks[:, 1] + 1)
        available = int(np.searchsorted(ready, self.end, side='right'))
        context_start = max(0, self.processed - 8)
        context = self.peaks[context_start:available, 0] - self.start
        candidates = np.arange(self.processed - context_start, available - context_start)
        good = np.array([b >= PRE and not self.bad[b-PRE:b+POST].any() for b in context[candidates]], dtype=bool)
        labels = np.full(len(candidates), -1, dtype=np.int8)
        pvc_prob = np.zeros(len(candidates), dtype=np.float32)
        if good.any():
            inputs = beat_inputs(self.filtered, context, rr_inputs(context), candidates[good])
            inputs = self.template.augment(inputs, context[candidates[good]] + self.start)
            scores = self.models['beat'].scores(inputs)
            labels[good] = beat_decisions(scores, self.threshold)
            pvc_prob[good] = scores[:, 1]

        messages = []
        for i, code, probability in zip(range(self.processed, available), labels, pvc_prob):
            peak = int(self.peaks[i, 0])
            time = int(ready[i])
            self.history.append((peak, time, int(code)))
            peak += self.offset
            time += self.offset
            messages.append({'type': 'beat', 'peak_sample': peak, 'available_sample': time,
                             'label': 'PVC' if code == 1 else None,
                             'status': 'ok' if code >= 0 else 'unreliable'})
            if code == 1 and self.alerts.pvc(peak, float(probability)):
                messages.append({'type': 'alert', 'label': 'PVC', 'state': 'occurrence', 'sample': time,
                                 'peak_sample': peak})
        self.processed = available
        return messages

    def _rhythm(self, end):
        stop = end - self.start
        if self.off[max(0, stop-FS):stop].any():
            return None, 'lead_off', None
        if self.bad[max(0, stop-FS):stop].any():
            return None, 'unreliable', None
        if end < RHYTHM_SAMPLES:
            return None, 'warming_up', None
        if self.bad[stop-RHYTHM_SAMPLES:stop].any():
            return None, 'warming_up', None
        first = np.searchsorted(self.peaks[:, 0], end-RHYTHM_SAMPLES)
        last = np.searchsorted(self.peaks[:, 0], end)
        peaks = self.peaks[first:last]
        change = qrs_change(self.filtered[:stop], peaks[:, 0] - self.start)
        prepared = rhythm_row(peaks[:, 0], peaks[:, 1], change, end)
        if prepared is None:
            return None, 'insufficient_beats', None
        series, side = prepared
        scores = self.models['rhythm'].scores(Inputs(series[None, :], side[None, :]))[0]
        code = scores.argmax()
        return (RHYTHMS[code] if code < 2 else None), 'ok', float(scores[1])

    def _status(self, end):
        label, quality, af_prob = self._rhythm(end)
        self.rhythms.append(label)
        while self.history and self.history[0][0] < end - WINDOW_S * FS:
            self.history.popleft()
        history = [(peak, beat) for peak, ready, beat in self.history if ready <= end]
        rate = None
        stop = end - self.start
        if not self.bad[max(0, stop - 10 * FS):stop].any():
            rate = heart_rate(np.array([peak for peak, beat in history if beat >= 0 and peak >= end - 10 * FS]))
        hrv = unavailable('warming_up')
        if end >= WINDOW_S * FS:
            if len(self.rhythms) < STATUS_STEPS or None in self.rhythms:
                hrv = unavailable('rhythm_unavailable')
            elif any(rhythm != 'NSR' for rhythm in self.rhythms):
                hrv = unavailable('not_nsr')
            else:
                peaks, classes = np.asarray(history, dtype=np.int64).reshape(-1, 2).T
                hrv = measurements(peaks, classes == 0)
        when = end + self.offset
        messages = [{'type': 'status', 'sample': when, 'rhythm': label, 'signal_quality': quality,
                     'heart_rate_bpm': rate, 'hrv': hrv}]
        event = self.alerts.rhythm(label, af_prob, available=quality == 'ok')
        if event:
            messages.append({'type': 'alert', 'label': 'AFib', 'state': event, 'sample': when})
        return messages

    def feed(self, mv, off=None):
        mv = np.asarray(mv, dtype=np.float32)
        off = np.zeros(len(mv), dtype=bool) if off is None else np.asarray(off, dtype=bool)
        if not 0 < len(mv) <= MAX_FEED:
            raise ValueError(f'App telemetry expects 1 to {MAX_FEED} samples per packet')
        filtered, bad, peaks = self.frontend.process(mv, off)
        samples = sample_packet(self.end + self.offset, mv, off)
        self.filtered = np.r_[self.filtered, filtered]
        self.bad = np.r_[self.bad, bad]
        self.off = np.r_[self.off, off]
        self.peaks = np.concatenate((self.peaks, peaks))
        self.end += len(mv)
        events = self._beat_messages()
        while self.next_status <= self.end:
            events.extend(self._status(self.next_status))
            self.next_status += RHYTHM_STEP
        # Hold eight earlier detections for the timing features even at a very slow rate.
        trim = min(self.processed, max(0, np.searchsorted(self.peaks[:, 0], self.end - FILTERED_HISTORY) - 8))
        self.peaks = self.peaks[trim:]
        self.processed -= trim
        drop = max(0, len(self.filtered) - FILTERED_HISTORY)
        self.filtered, self.bad, self.off = self.filtered[drop:], self.bad[drop:], self.off[drop:]
        self.start += drop
        events.sort(key=lambda item: item.get('available_sample', item.get('sample', 0)))
        return [samples] + events
