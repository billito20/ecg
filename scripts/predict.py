"""Saved-model inference for segmented ECG beats.

Examples:
  python scripts/predict.py --npz my_beats.npz --out preds.csv
      my_beats.npz must hold windows_mv (n, 256) and timing (n, 4); see src/ecgml/inference.py.
  python scripts/predict.py --record 100 --out preds_100.csv
      preprocesses an original MIT-BIH record from data/raw and segments it at REFERENCE beat locations.
Scores are uncalibrated. ECG (MLII, 360 Hz) only; optical PPG is not supported.
"""
import argparse
import csv
import sys

import _bootstrap  # noqa: F401
import numpy as np

from ecgml.common import MODELS
from ecgml.inference import BeatClassifier


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--model', default=str(MODELS / 'selected'))
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument('--npz', help='file with arrays windows_mv (n,256) and timing (n,4)')
    src.add_argument('--record', help='MIT-BIH record name in data/raw (uses reference beat locations)')
    parser.add_argument('--out', help='.csv (labels + scores) or .npz (scores array); default: print summary')
    args = parser.parse_args(argv)

    clf = BeatClassifier.load(args.model)
    meta = {}
    if args.npz:
        with np.load(args.npz, allow_pickle=False) as f:
            if 'windows_mv' not in f.files or 'timing' not in f.files:
                raise SystemExit(f'{args.npz} must contain arrays "windows_mv" and "timing"; found {f.files}')
            windows, timing = f['windows_mv'], f['timing']
    else:
        from ecgml.preprocess import process_record
        r = process_record(args.record)
        windows, timing = r['windows_mv'], r['timing']
        meta = {'record': r['record'], 'sample': r['sample']}
    try:
        scores = clf.scores(windows, timing)
    except ValueError as exc:
        raise SystemExit(f'Invalid input: {exc}')
    labels = [clf.classes[i] for i in scores.argmax(1)]

    if args.out and args.out.endswith('.npz'):
        np.savez_compressed(args.out, scores=scores, predicted=scores.argmax(1), classes=np.array(clf.classes))
    elif args.out:
        with open(args.out, 'w', newline='', encoding='utf-8') as f:
            w = csv.writer(f)
            w.writerow(['index'] + list(meta) + ['predicted_class'] + [f'score_{c}' for c in clf.classes])
            for i, label in enumerate(labels):
                w.writerow([i] + [meta[k][i] for k in meta] + [label] + [f'{s:.6f}' for s in scores[i]])
    counts = {c: labels.count(c) for c in clf.classes}
    print(f"model={clf.card['model_type']} beats={len(labels)} predicted counts={counts} (scores uncalibrated)")
    return 0


if __name__ == '__main__':
    sys.exit(main())
