"""Verify the portable DSP, the exported CNNs and app replay against the research pipeline."""

import ctypes as ct
from dataclasses import replace
from time import perf_counter

import _bootstrap  # noqa: F401
import numpy as np
from scipy import signal
import torch
import wfdb
from wfdb import processing

from ecgml.common import ROOT, save_json
from ecgml.p8qrs import add_noise, match
from ecgml.phase10.alerts import Alerts
from ecgml.phase10.evaluation import AF_POLICIES, _af_alerts, score
from ecgml.phase10.features import Inputs
from ecgml.phase10.frontend import FS, HOST, FloatArray, Frontend, WARMUP
from ecgml.phase10.hrv import WINDOW_S, measurements
from ecgml.phase10.models import beat_decisions, load_release
from ecgml.phase10.prepare import prepare
from ecgml.phase10.reference import RHYTHMS, load_reference, mitdb_split
from ecgml.phase10.stream import Stream

PHASE = ROOT / 'phase10'


def detection(reference, peaks):
    scored = reference.beat >= WARMUP
    beats, types = reference.beat[scored], reference.symbols[scored]
    first, second = match(peaks[peaks >= WARMUP], beats)
    return {'tp': int((first >= 0).sum()), 'fp': int((first < 0).sum()), 'fn': int((second < 0).sum()),
            'ventricular_reference': int((types == 'V').sum()),
            'ventricular_missed': int(((second < 0) & (types == 'V')).sum()),
            'missed_samples': beats[second < 0][:15], 'missed_symbols': types[second < 0][:15].tolist()}


def dsp():
    # Compare against SciPy's stateful causal SOS reference and test continuous-phase interference.
    times = np.arange(20 * FS) / FS
    tone = np.sin(2 * np.pi * 10 * times).astype(np.float32)
    result = {}
    for hz in (50, 60):
        added = (0.2 * np.sin(2 * np.pi * hz * times)).astype(np.float32)
        clean = Frontend(hz).process(tone)[0]
        noisy = Frontend(hz).process(tone + added)[0]
        no_notch = Frontend(0).process(tone + added)[0] - Frontend(0).process(tone)[0]
        tail = slice(8 * FS, None)
        rms = lambda value: float(np.sqrt(np.mean(value[tail].astype(float) ** 2)))
        attenuation = 20 * np.log10(rms(noisy - clean) / rms(no_notch))
        b, a = signal.iirnotch(hz, 30, FS)
        sos = np.vstack((signal.tf2sos(b, a), signal.butter(2, [0.5, 40], 'band', fs=FS, output='sos')))
        raw = (tone + added).astype(float)
        expected, _ = signal.sosfilt(sos, raw, zi=signal.sosfilt_zi(sos) * raw[0])
        error = float(np.max(np.abs(noisy - expected)))
        assert attenuation < -45 and error < 1e-6
        result[str(hz)] = {'attenuation_vs_bandpass_only_db': attenuation, 'scipy_max_abs_mv': error}

    r = load_reference('mitdb', '106')
    n = 30 * FS
    off = np.zeros(n, dtype=bool)
    off[9*FS:11*FS] = True
    b = Frontend().process(r.mv[:n], off)
    seq = Frontend()
    source = r.mv[:n]
    parts = [seq.process(source[i:i+127], off[i:i+127]) for i in range(0, n, 127)]
    for axis in range(3):
        assert np.array_equal(b[axis], np.concatenate([part[axis] for part in parts]))
    assert b[1][9*FS:13*FS].all() and not b[1][14*FS]
    single = Frontend()
    first = [single.process(r.mv[i:i+1]) for i in range(4*FS)]
    one_batch = Frontend().process(r.mv[:4*FS])
    for axis in range(3):
        assert np.array_equal(one_batch[axis], np.concatenate([part[axis] for part in first]))
    result['packet_and_sample_parity'] = True
    result['lead_off_and_two_second_recovery'] = True
    return result


def detectors():
    rows = {}
    total_samples, seconds = 0, 0.0
    split = mitdb_split()
    for rec in split['train'] + split['validation']:
        reference = load_reference('mitdb', rec)
        start = perf_counter()
        _, bad, peaks = Frontend().process(reference.mv)
        seconds += perf_counter() - start
        total_samples += len(reference.mv)
        rows[rec] = detection(reference, peaks[:, 0])
        rows[rec]['unavailable_fraction'] = bad.mean()
        rows[rec]['median_detector_delay_ms'] = np.median(peaks[:, 1] - peaks[:, 0]) * 1000 / FS
    ref106 = load_reference('mitdb', '106')
    xqrs_result, xqrs_trace = trace_xqrs(ref106)
    sums = {k: sum(row[k] for row in rows.values()) for k in ('tp', 'fp', 'fn', 'ventricular_reference', 'ventricular_missed')}
    totals = {**sums, 'sensitivity': sums['tp'] / (sums['tp'] + sums['fn']),
              'precision': sums['tp'] / (sums['tp'] + sums['fp']),
              'desktop_batch_samples_per_second': total_samples / seconds}
    return {'mitdb_development': rows, 'pooled': totals, 'record_106_xqrs': xqrs_result,
            'record_106_xqrs_diagnosis': xqrs_trace}


def trace_xqrs(reference):
    class TracedXQRS(processing.XQRS):
        def _is_qrs(self, peak_num, backsearch=False):
            sample = self.peak_inds_i[peak_num]
            threshold = self.qrs_thr / 2 if backsearch else self.qrs_thr
            self.trace.append((sample, self.sig_i[sample] / threshold,
                               sample - self.last_qrs_ind > self.ref_period, backsearch))
            return super()._is_qrs(peak_num, backsearch)

    detector = TracedXQRS(reference.mv.astype(float), fs=FS)
    detector.trace = []
    detector.detect(verbose=False)
    scored = reference.beat[reference.beat >= WARMUP]
    _, found = match(detector.qrs_inds[detector.qrs_inds >= WARMUP], scored)
    trace = np.asarray(detector.trace)
    nearby = [trace[np.abs(trace[:, 0] - sample) <= 0.15 * FS] for sample in scored[found < 0]]
    forward_ratios = [max(rows[rows[:, 3] == 0, 1], default=0.0) for rows in nearby]
    diagnostic = {
        'wfdb_version': wfdb.__version__,
        'misses_with_candidate_within_150ms': sum(len(rows) > 0 for rows in nearby),
        'misses_with_candidate_above_forward_threshold': sum(ratio > 1 for ratio in forward_ratios),
        'median_max_neighbor_energy_over_forward_threshold': float(np.median(forward_ratios)),
        'misses_revisited_in_backsearch': sum((rows[:, 3] > 0).any() for rows in nearby),
        'misses_with_any_candidate_passing_energy_and_refractory':
            sum(((rows[:, 1] > 1) & (rows[:, 2] > 0)).any() for rows in nearby),
    }
    return detection(reference, detector.qrs_inds), diagnostic


def exported(models, threshold, prepared):
    paths = [HOST / 'Release' / 'ecg_model.dll', HOST / 'libecg_model.so', HOST / 'libecg_model.dylib']
    lib = ct.CDLL(str(next(path for path in paths if path.is_file())))
    lib.ecg_model_workspace_size.restype = ct.c_size_t
    lib.ecg_model_scores.argtypes = [ct.c_int, ct.c_void_p, FloatArray, FloatArray, FloatArray]
    lib.ecg_model_scores.restype = ct.c_bool
    lib.ecg_model_pvc_threshold.restype = ct.c_float
    lib.ecg_model_self_test.argtypes = [ct.c_void_p]
    lib.ecg_model_self_test.restype = ct.c_bool
    size = lib.ecg_model_workspace_size()
    state = (ct.c_float * (size // ct.sizeof(ct.c_float)))()
    assert lib.ecg_model_self_test(state)
    assert abs(lib.ecg_model_pvc_threshold() - threshold) <= 1e-7
    result = {'workspace_bytes': size, 'startup_vector_passed_on_pc': True}
    for index, task in enumerate(('beat', 'rhythm')):
        family = models[task]
        parts = []
        for record in prepared:
            values = getattr(record, task + '_input')
            count = min(150, len(values.side))
            parts.append(values.take(np.linspace(0, len(values.side)-1, count, dtype=int)))
        rows = Inputs(np.concatenate([part.series for part in parts]), np.concatenate([part.side for part in parts]))
        count = len(rows.side)
        expected = family.scores(rows)
        actual = np.empty_like(expected)
        for i, (series, side) in enumerate(zip(rows.series, rows.side)):
            assert lib.ecg_model_scores(index, state, series.ravel(), side, actual[i])
        error = float(np.max(np.abs(actual - expected)))
        labels = (lambda a: beat_decisions(a, threshold)) if task == 'beat' else (lambda a: a.argmax(1))
        agreement = float(np.mean(labels(actual) == labels(expected)))
        assert error < 1e-5 and agreement == 1
        result[task] = {'vectors': count, 'max_score_error': error, 'agreement': agreement}
    return result


def replay(models, threshold, ref):
    pipe = Stream(models, threshold)
    packets = []
    for start in range(0, len(ref.mv), 173):
        packets.extend(pipe.feed(ref.mv[start:start+173]))
    prepared = prepare(ref)
    expected = score(prepared, models, threshold)
    actual_pvc = [row['peak_sample'] for row in packets if row['type'] == 'beat' and row['label'] == 'PVC']
    actual_rhythm = [row for row in packets if row['type'] == 'status' and row['sample'] >= 30 * FS]
    assert np.array_equal(actual_pvc, prepared.beat_samples[expected.beats == 1])
    assert [row['rhythm'] for row in actual_rhythm] == [
        RHYTHMS[code] if 0 <= code < 2 else None for code in expected.rhythms]
    # The app's notifications must equal the offline alert policy on the same decisions.
    gate = Alerts()
    flagged = np.flatnonzero(expected.beats == 1)
    pvc_alerts = [int(prepared.beat_samples[i]) for i in flagged
                  if gate.pvc(int(prepared.beat_samples[i]), float(expected.pvc_prob[i]))]
    intervals = _af_alerts(prepared.rhythm_ends, expected.rhythms, expected.af_prob, AF_POLICIES['revised'], len(ref.mv))
    af_alerts = sorted([('start', a) for a, _ in intervals] + [('end', b) for _, b in intervals if b < len(ref.mv)])
    alerts = [row for row in packets if row['type'] == 'alert']
    assert [row['peak_sample'] for row in alerts if row['label'] == 'PVC'] == pvc_alerts
    assert sorted((row['state'], row['sample']) for row in alerts if row['label'] == 'AFib') == af_alerts
    return prepared, {'samples': len(ref.mv), 'matched_pvc_markers': len(actual_pvc),
                      'matched_pvc_alerts': len(pvc_alerts), 'matched_af_alerts': len(af_alerts),
                      'matched_status_updates': len(actual_rhythm),
                      'last_status': actual_rhythm[-1]}


def main():
    torch.set_num_threads(1)
    models, threshold = load_release(PHASE / 'models')
    refs = {name: load_reference('mitdb', name) for name in ('106', '201', '122')}
    clips = {name: replace(ref, mv=ref.mv[:seconds * FS])
             for name, ref, seconds in [('106', refs['106'], 120), ('201', refs['201'], 120), ('122', refs['122'], 370)]}
    results = {'dsp': dsp(), 'detector': detectors(), 'replays': {}}
    prepared = []
    for name, clip in clips.items():
        task, result = replay(models, threshold, clip)
        prepared.append(task)
        results['replays'][name] = result
    results['portable_cnn'] = exported(models, threshold, prepared)
    last = len(clips['122'].mv)
    r = refs['122']
    selected = (r.beat >= last - WINDOW_S * FS) & (r.beat < last)
    results['record_122_reference_hrv'] = measurements(r.beat[selected], r.symbols[selected] == 'N')
    results['record_106_interference'] = {
        mode: detection(refs['106'], Frontend().process(add_noise(refs['106'].mv, mode, 42))[2][:, 0])
        for mode in ('CLEAN', 'MAINS', 'EMG', 'LEADOFF')
    }
    save_json(PHASE / 'results' / 'verification.json', results)
    print('DSP, app replay, and portable model verification passed.')


if __name__ == '__main__':
    main()
