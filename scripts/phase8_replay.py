"""Phase 8: real-time replay of the complete causal pipeline (SIMULATION; no hardware).

signal (360 Hz, mV) -> causal filter -> QRS detection -> RR -> template / features -> FB-RR -> quality rule -> output.

Replay a DEVELOPMENT record chunk by chunk as if it arrived from the ESP32; a beat is emitted only once its window
(+350 ms) and the detector decision exist in the received data. The emitted labels must equal the offline result on
the full record (proves no future data are used), and the output latency is measured.

    .venv-gpu\\Scripts\\python.exe scripts\\phase8_replay.py --record 209 --seconds 300
    .venv-gpu\\Scripts\\python.exe scripts\\phase8_replay.py --serial COM3 --seconds 60   # ESP32 fbrr_acquire.ino (untested here)

The final FB-RR models were trained on all development patients, so labels on a development record are an integrity
demonstration, not a performance estimate.
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import _bootstrap  # noqa: E402,F401
import numpy as np  # noqa: E402

from ecgml import p7deploy as D, p8qrs as Q  # noqa: E402

CLASSES = ['N', 'S', 'V', 'F', 'Q']
WIN_POST = 126  # samples after the beat needed by the classifier window (350 ms)


def policy(p):
    """Phase-8 output policy C3: the unsupported classes F and Q are reported as 'uncertain', never as a label."""
    c = CLASSES[int(np.argmax(p))]
    return 'uncertain' if c in ('F', 'Q') else c


class Pipeline:
    def __init__(self):
        self.pred = D.FBRRPredictor()

    def run(self, x):
        """Full causal pipeline on the samples received so far; returns beats whose window is complete."""
        det, dec = Q.detect_qrs(x) if len(x) > 2 * Q.FS + 100 else (np.zeros(0, np.int64), np.zeros(0, np.int64))
        ok = (det >= 90) & (det + WIN_POST <= len(x)) & (dec <= len(x))
        det, dec = det[ok], dec[ok]
        if len(det) < 2:
            return np.zeros(0, np.int64), np.zeros((0, 5)), np.zeros(0, bool), np.zeros(0, '<U11')
        d, pre = D.prepare_from_signal(x, det, Q.FS)
        scores, path, _ = self.pred.predict(d, pre)
        flags = Q.quality_flags(x, det)
        return det, scores, flags, path


def source_record(rec, seconds):
    import json as _j
    from ecgml import p4engine as E
    from ecgml.preprocess import load_lead
    m = _j.loads((ROOT / 'data' / 'splits' / 'split_manifest.json').read_text(encoding='utf-8'))['partitions']
    if rec not in m['train']['records'] + m['validation']['records']:
        sys.exit('only development records may be replayed (the MIT-BIH test partition is frozen)')
    raw, _, _ = load_lead(rec, E.preprocess_for({'filter': 'causal', 'pre_samples': 90, 'post_samples': 126, 'use_post_rr': False,
                                                  'delay_compensation_samples': 2}))
    return raw[: int(seconds * Q.FS)], np.zeros(int(seconds * Q.FS), bool)


def source_serial(port, seconds):
    import serial  # pyserial; not installed in this project's environments by default
    x, lo, last = [], [], None
    with serial.Serial(port, 921600, timeout=1) as s:
        while len(x) < seconds * Q.FS:
            line = s.readline().decode(errors='replace').strip()
            if not line or line.startswith('#'):
                continue
            seq, mv, off = line.split(',')
            if last is not None and int(seq) != last + 1:
                print(f'gap after sample {last}: the pipeline would be reset here', flush=True)
            last = int(seq)
            x.append(float(mv))
            lo.append(off == '1')
    return np.asarray(x), np.asarray(lo)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--record')
    ap.add_argument('--serial')
    ap.add_argument('--seconds', type=float, default=300)
    ap.add_argument('--chunk', type=float, default=1.0, help='seconds of signal per arriving packet')
    ap.add_argument('--out', default=str(ROOT / 'phase8' / 'results' / 'replay.json'))
    a = ap.parse_args()
    x, lead_off = source_record(a.record, a.seconds) if a.record else source_serial(a.serial, a.seconds)
    pipe = Pipeline()
    emitted, t_emit, compute = {}, {}, []
    step = int(a.chunk * Q.FS)
    for end in range(step, len(x) + 1, step):
        t0 = time.perf_counter()
        det, scores, flags, path = pipe.run(x[:end])
        compute.append(time.perf_counter() - t0)
        for i, b in enumerate(det):
            if int(b) not in emitted:
                lab = 'unreliable' if (flags[i] or lead_off[max(0, b - 2 * Q.FS):b + WIN_POST].any()) else policy(scores[i])
                emitted[int(b)] = (lab, str(path[i]))
                t_emit[int(b)] = end
    det, scores, flags, path = pipe.run(x)          # offline result on everything received
    off = {int(b): ('unreliable' if (flags[i] or lead_off[max(0, b - 2 * Q.FS):b + WIN_POST].any()) else policy(scores[i]))
           for i, b in enumerate(det)}
    common = [b for b in emitted if b in off]
    same = sum(emitted[b][0] == off[b] for b in common)
    lat = np.array([(t_emit[b] - b) / Q.FS for b in common])
    res = {'source': a.record or a.serial, 'seconds': len(x) / Q.FS, 'chunk_s': a.chunk, 'beats_emitted': len(emitted),
           'streaming_equals_offline': f'{same}/{len(common)}',
           'beats_only_in_one_run': len(set(emitted) ^ set(off)),
           'output_latency_s': {'median': float(np.median(lat)), 'p95': float(np.quantile(lat, 0.95)), 'max': float(lat.max()),
                                'note': 'from the R peak to the end of the packet that completed it; >= 0.35 s window + packet length'},
           'labels': {c: sum(v[0] == c for v in emitted.values()) for c in ['N', 'S', 'V', 'uncertain', 'unreliable']},
           'rr_fallback_beats': sum(v[1] == 'rr_fallback' for v in emitted.values()),
           'compute_s_per_packet_max': float(max(compute)),
           'compute_note': 'each packet re-runs the pipeline on the whole buffer (simple, provably causal); a production '
                           'implementation would update incrementally. Desktop CPU, not ESP32.',
           'disclaimer': 'final models were trained on all development patients: labels here are not a performance estimate'}
    Path(a.out).write_text(json.dumps(res, indent=1), encoding='utf-8')
    print(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
