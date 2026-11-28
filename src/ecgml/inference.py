"""Saved-model loading and prediction for segmented ECG beats.

Input contract (see model_card.json -> input_contract):
  windows_mv : float array (n, 256) - MLII ECG at 360 Hz, band-pass filtered exactly as in preprocess.py,
               window [beat-90, beat+166) samples around the beat location, in mV
  timing     : float array (n, 4)   - [pre_rr, post_rr, local_rr, avg_rr] seconds (see preprocess.rr_timing)
Outputs are per-class scores (softmax / predict_proba). They are NOT calibrated probabilities:
calibration was not evaluated. ECG only - this model does not support optical PPG signals.
"""
import json
import shutil
from pathlib import Path

import joblib
import numpy as np

from .common import save_json, sha256
from .features import baseline_features, side_features, zscore

SCORE_SEMANTICS = ('Per-class scores from softmax (CNN) or predict_proba (logistic regression). Uncalibrated: '
                   'no calibration was evaluated, so they must not be read as probabilities of a beat class.')


class BeatClassifier:
    def __init__(self, card, estimator):
        self.card = card
        self.estimator = estimator
        self.classes = card['classes']
        pre = card['preprocessing']
        self.window = pre['window']['pre_samples'] + pre['window']['post_samples']
        self.pre_samples = pre['window']['pre_samples']
        self.use_post_rr = pre['rr']['use_post_rr']

    # ---------- input validation ----------
    def validate(self, windows_mv, timing):
        w = np.asarray(windows_mv)
        t = np.asarray(timing)
        if w.ndim != 2 or w.shape[1] != self.window:
            raise ValueError(f'windows_mv must have shape (n, {self.window}); got {w.shape}. '
                             f'For one beat use windows.reshape(1, -1).')
        if t.ndim != 2 or t.shape != (w.shape[0], 4):
            raise ValueError(f'timing must have shape ({w.shape[0]}, 4) [pre_rr, post_rr, local_rr, avg_rr]; got {t.shape}')
        if w.shape[0] == 0:
            raise ValueError('No beats supplied')
        if not np.issubdtype(w.dtype, np.number) or not np.issubdtype(t.dtype, np.number):
            raise ValueError('Inputs must be numeric')
        if not np.isfinite(w).all():
            raise ValueError('windows_mv contains NaN or infinite values')
        if not np.isfinite(t).all():
            raise ValueError('timing contains NaN or infinite values')
        used = [0, 1, 2, 3] if self.use_post_rr else [0, 2, 3]
        if (t[:, used] <= 0).any():
            raise ValueError('RR timing values must be positive seconds')
        return w.astype(np.float32), t.astype(np.float32)

    # ---------- prediction ----------
    def scores(self, windows_mv, timing):
        w, t = self.validate(windows_mv, timing)
        if self.card['model_type'] == 'logistic_regression':
            feats = baseline_features(w, t, self.card['preprocessing']['fs'], self.pre_samples, self.use_post_rr,
                                      self.card['morphology_points'])
            proba = self.estimator.predict_proba(feats)
            out = np.zeros((len(w), len(self.classes)))
            out[:, self.estimator.classes_] = proba
            return out
        import torch
        side = side_features(w, t, self.pre_samples, self.use_post_rr)
        if 'side_columns' in self.card:
            side = np.ascontiguousarray(side[:, self.card['side_columns']])
        side = (side - np.asarray(self.card['side_mean'], np.float32)) / np.asarray(self.card['side_std'], np.float32)
        beats = zscore(w)
        self.estimator.eval()
        outs = []
        with torch.no_grad():
            for i in range(0, len(beats), 4096):
                logits = self.estimator(torch.from_numpy(beats[i:i + 4096]), torch.from_numpy(side[i:i + 4096]))
                outs.append(torch.softmax(logits, dim=1).numpy())
        return np.concatenate(outs).astype(np.float64)

    def predict(self, windows_mv, timing):
        return self.scores(windows_mv, timing).argmax(1)

    def predict_labels(self, windows_mv, timing):
        return [self.classes[i] for i in self.predict(windows_mv, timing)]

    # ---------- persistence ----------
    def save(self, model_dir):
        model_dir = Path(model_dir)
        model_dir.mkdir(parents=True, exist_ok=True)
        if self.card['model_type'] == 'logistic_regression':
            weights = model_dir / 'model.joblib'
            joblib.dump(self.estimator, weights)
        else:
            import torch
            weights = model_dir / 'model.pt'
            torch.save(self.estimator.state_dict(), weights)
        card = dict(self.card, weights_file=weights.name, weights_sha256=sha256(weights))
        save_json(model_dir / 'model_card.json', card)
        self.card = card

    @classmethod
    def load(cls, model_dir):
        model_dir = Path(model_dir)
        card = json.loads((model_dir / 'model_card.json').read_text(encoding='utf-8'))
        weights = model_dir / card['weights_file']
        if sha256(weights) != card['weights_sha256']:
            raise ValueError(f'{weights} does not match the checksum in model_card.json')
        if card['model_type'] == 'logistic_regression':
            estimator = joblib.load(weights)  # trusted file produced by this pipeline (checksum verified)
        else:
            import torch
            from .cnn import build
            estimator = build(card)
            estimator.load_state_dict(torch.load(weights, map_location='cpu', weights_only=True))
            estimator.eval()
        return cls(card, estimator)


def make_card(model_type, **extra):
    """Everything needed to reproduce preprocessing and interpret outputs, stored next to the weights."""
    from .common import load_config
    from .preprocess import TIMING_NAMES
    pre = load_config('preprocess')
    labels = load_config('labels')
    card = {
        'model_type': model_type,
        'classes': labels['classes'],
        'class_names': labels['class_names'],
        'label_mapping': labels,
        'preprocessing': pre,
        'input_contract': {
            'windows_mv': f"(n, {pre['window']['pre_samples'] + pre['window']['post_samples']}) float, MLII mV at {pre['fs']} Hz, "
                          f"band-pass filtered per preprocessing.filter, samples [beat-{pre['window']['pre_samples']}, "
                          f"beat+{pre['window']['post_samples']})",
            'timing': f'(n, 4) float seconds: {TIMING_NAMES}',
            'beat_locations': 'Reference (expert) annotation locations were used for training and evaluation. '
                              'No R-peak detector is included or evaluated.',
        },
        'score_semantics': SCORE_SEMANTICS,
        'scope': 'ECG beat classification (AAMI N/S/V/F/Q) on MIT-BIH lead MLII. Not a comprehensive arrhythmia '
                 'diagnosis. Not validated for other leads, sampling rates or hardware. Does NOT support optical PPG.',
    }
    card.update(extra)
    return card


def copy_model(src_dir, dest_dir):
    dest_dir = Path(dest_dir)
    if dest_dir.exists():
        shutil.rmtree(dest_dir)
    shutil.copytree(src_dir, dest_dir)
