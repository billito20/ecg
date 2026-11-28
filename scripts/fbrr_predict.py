"""Run the packaged FB-RR research predictor (phase7/final/FB-RR) on one recording. Not a medical device.

  # a captured recording: one column of calibrated millivolts at 360 Hz, and one column of beat sample indices
  .venv-gpu\\Scripts\\python.exe scripts\\fbrr_predict.py --signal capture_mv.csv --beats beats.csv --out beats_pred.csv

  # smoke test on a development record (beat positions from its annotations; the final models were trained on
  # every development patient, so this is an integrity check, NOT a performance estimate)
  .venv-gpu\\Scripts\\python.exe scripts\\fbrr_predict.py --mitbih-dev-record 209 --out 209_pred.csv

Output per beat: sample, predicted class, the five class probabilities, the path used (template or rr_fallback) and the
adaptation factor applied to the P6-T2 inputs. The first beats of a recording always use the RR fallback.
"""
import argparse
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import _bootstrap  # noqa: E402,F401
import numpy as np  # noqa: E402

from ecgml import p7deploy as D  # noqa: E402

CLASSES = ['N', 'S', 'V', 'F', 'Q']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--signal', help='CSV with one column of calibrated mV samples (header allowed)')
    ap.add_argument('--beats', help='CSV with one column of beat sample indices')
    ap.add_argument('--fs', type=float, default=360)
    ap.add_argument('--mitbih-dev-record', help='smoke test on a development record (never a test-set record)')
    ap.add_argument('--adaptation', choices=['packaged', 'none', 'gain', 'pol', 'gain+pol'], default='packaged')
    ap.add_argument('--policy', choices=['phase8', 'raw'], default='phase8',
                    help='phase8: F/Q -> uncertain and signal-quality failures -> unreliable (adopted output policies)')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    if a.mitbih_dev_record:
        import json
        from ecgml.labels import LabelMap
        from ecgml.preprocess import load_lead
        from ecgml import p4engine as E
        m = json.loads((ROOT / 'data' / 'splits' / 'split_manifest.json').read_text(encoding='utf-8'))['partitions']
        if a.mitbih_dev_record not in m['train']['records'] + m['validation']['records']:
            sys.exit('only development records are allowed (the MIT-BIH test partition is frozen)')
        raw, samples, sym = load_lead(a.mitbih_dev_record, E.preprocess_for({'filter': 'causal', 'pre_samples': 90, 'post_samples': 126,
                                                                             'use_post_rr': False, 'delay_compensation_samples': 2}))
        lm = LabelMap()
        x, beats = raw, samples[np.array([lm.is_beat(s) for s in sym])]
    else:
        if not (a.signal and a.beats):
            sys.exit('give --signal and --beats, or --mitbih-dev-record')
        x = np.genfromtxt(a.signal, delimiter=',', skip_header=0, invalid_raise=False)
        x = x[np.isfinite(x)] if x.ndim == 1 else x[:, 0]
        beats = np.genfromtxt(a.beats, delimiter=',', invalid_raise=False)
        beats = np.asarray(beats[np.isfinite(beats)], dtype=np.int64)
    pred = D.FBRRPredictor()
    d, pre = D.prepare_from_signal(x, beats, a.fs)
    scores, path, factor = pred.predict(d, pre, None if a.adaptation == 'packaged' else a.adaptation)
    from ecgml import p8qrs
    quality = p8qrs.quality_flags(x, beats)
    written = []
    with open(a.out, 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['sample', 'class'] + [f'p_{c}' for c in CLASSES] + ['path', 'adaptation_factor'])
        for i in range(len(beats)):
            lab = CLASSES[int(scores[i].argmax())]
            if a.policy == 'phase8':
                lab = 'unreliable' if quality[i] else ('uncertain' if lab in ('F', 'Q') else lab)
            written.append(lab)
            w.writerow([int(beats[i]), lab] + [f'{v:.4f}' for v in scores[i]] + [path[i], f'{factor[i]:.3f}'])
    from collections import Counter
    counts = dict(Counter(written))
    print(f'{len(beats)} beats -> {a.out}; labels written ({a.policy} policy) {counts}; rr_fallback on {int((path == "rr_fallback").sum())} beats')


if __name__ == '__main__':
    main()
