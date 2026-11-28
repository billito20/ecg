"""Reusable training routines (used by scripts/train_*.py and the development-set cross-validation).

Input modes for controlled comparisons:
  waveform+rr               z-scored beat + RR timing features + 2 amplitude features (the original configuration)
  waveform                  z-scored beat + 2 amplitude features (no timing information)
  rr                        RR timing features only (no waveform; CNN branch omitted -> small MLP)
  waveform+rr_no_amplitude  z-scored beat + RR timing features (no mV amplitude features)
"""
import copy
import os
import time

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')  # required for deterministic cuBLAS; no effect on CPU

import numpy as np
import torch
from torch import nn

from .cnn import BeatCNN, pick_device
from .common import set_seeds
from .features import AMPLITUDE_NAMES, baseline_feature_names, baseline_features, side_feature_names, side_features, zscore
from .metrics import evaluate
from .patient_relative import PR_NAMES, downsampled_difference, pr_features

INPUT_MODES = ('waveform+rr', 'waveform', 'rr', 'waveform+rr_no_amplitude')


def is_timing(name):
    """RR-timing feature (vs. waveform-derived: morphology, QRS/P/T statistics, mV amplitudes)."""
    return name in side_feature_names(True) and name not in AMPLITUDE_NAMES


def mode_columns(mode, names):
    """Indices into `names` used by an input mode, plus whether the CNN waveform branch is used."""
    if mode not in INPUT_MODES:
        raise ValueError(f'Unknown input mode {mode!r}; choose from {INPUT_MODES}')
    keep = {'waveform+rr': lambda n: True,
            'waveform': lambda n: not is_timing(n),
            'rr': is_timing,
            'waveform+rr_no_amplitude': lambda n: n not in AMPLITUDE_NAMES}[mode]
    return [i for i, n in enumerate(names) if keep(n)], mode != 'rr'


def time_stretch(beats, factors, centre=None):
    """Stretch each beat (all channels alike) in time about `centre` (default: middle sample) by `factors` (n,),
    linear interpolation; the fiducial sample stays fixed when centre = pre_samples."""
    length = beats.shape[-1]
    centre = (length - 1) / 2 if centre is None else float(centre)
    pos = (centre + (torch.arange(length, dtype=torch.float32)[None, :] - centre) / factors[:, None]).clamp(0, length - 1)
    lo = pos.floor().long()
    hi = (lo + 1).clamp(max=length - 1)
    frac = pos - lo
    if beats.dim() == 3:
        lo, hi, frac = lo[:, None, :].expand_as(beats), hi[:, None, :].expand_as(beats), frac[:, None, :]
    return torch.gather(beats, -1, lo) * (1 - frac) + torch.gather(beats, -1, hi) * frac


def augment(beats, cfg, gen):
    """Training-only: Gaussian noise + random linear baseline drift on a random subset of beats.
    Optional cfg['time_stretch'] = s: every beat is first stretched by a factor in [1-s, 1+s] (consumes extra random
    numbers only when enabled, so existing runs are unchanged)."""
    if cfg.get('time_stretch'):
        factors = 1 + (torch.rand(beats.shape[0], generator=gen) * 2 - 1) * cfg['time_stretch']
        beats = time_stretch(beats, factors, cfg.get('time_stretch_centre'))
        cfg = {k: v for k, v in cfg.items() if k not in ('time_stretch', 'time_stretch_centre')}
    if beats.dim() == 3:  # [beat, patient template]: perturb the beat channel only
        out = beats.clone()
        out[:, 0] = augment(beats[:, 0], cfg, gen)
        return out
    n, length = beats.shape
    apply = (torch.rand(n, 1, generator=gen) < cfg['probability']).float()
    noise = torch.randn(n, length, generator=gen) * cfg['noise_std']
    slope = (torch.rand(n, 1, generator=gen) * 2 - 1) * cfg['baseline_drift']
    drift = slope * torch.linspace(-1, 1, length)
    return beats + apply * (noise + drift)


def _t(a):
    return torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32))


def predict_logits(model, beats, side, device, batch=4096):
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(beats), batch):
            out.append(model(beats[i:i + batch].to(device), side[i:i + batch].to(device)).cpu())
    return torch.cat(out)


class CNNInputs:
    """Training-fitted side-feature standardization + column selection for one input mode."""

    def __init__(self, train, pre, mode, patient_relative=False):
        self.pre_samples = pre['window']['pre_samples']
        self.fs = pre['fs']
        self.use_post = pre['rr']['use_post_rr']
        self.patient_relative = patient_relative
        names = side_feature_names(self.use_post) + (PR_NAMES if patient_relative else [])
        self.columns, self.use_waveform = mode_columns(mode, names)
        self.names = [names[i] for i in self.columns]
        side = self._side(train)
        self.mean, self.std = side.mean(0), side.std(0) + 1e-6  # training beats only

    def _side(self, d):
        side = side_features(d['windows_mv'], d['timing'], self.pre_samples, self.use_post)
        if self.patient_relative:
            side = np.concatenate([side, pr_features(d['windows_mv'], d['template_z'], d['template_ptp_mv'],
                                                     d['template_ready'], self.fs, self.pre_samples)], axis=1)
        # C-contiguous: column fancy-indexing returns Fortran order, which changes float32 summation order
        # (and therefore training results) relative to the original script.
        return np.ascontiguousarray(side[:, self.columns])

    def tensors(self, d, timing_perm=None, waveform_perm=None):
        """Optionally permute timing columns or the waveform (incl. amplitude) across beats (reliance test)."""
        side = (self._side(d) - self.mean) / self.std
        beats = zscore(d['windows_mv'])
        if self.patient_relative:  # channel 0: beat, channel 1: the patient's own running template
            beats = np.stack([beats, d['template_z']], axis=1)
        if timing_perm is not None or waveform_perm is not None:
            timing_idx = [i for i, n in enumerate(self.names) if is_timing(n)]
            amp_idx = [i for i, n in enumerate(self.names) if not is_timing(n)]
            if timing_perm is not None:
                side[:, timing_idx] = side[timing_perm][:, timing_idx]
            if waveform_perm is not None:
                beats = beats[waveform_perm]
                side[:, amp_idx] = side[waveform_perm][:, amp_idx]
        return _t(beats), _t(side)


def weighted_focal_loss(logits, y, class_w, sample_w=None, gamma=0.0):
    """Class-(and optionally sample-)weighted cross-entropy; focal modulation (1 - p_t)^gamma when gamma > 0."""
    ce = nn.functional.cross_entropy(logits, y, reduction='none')
    if gamma > 0:
        ce = (1 - torch.exp(-ce)) ** gamma * ce
    w = class_w[y] if sample_w is None else class_w[y] * sample_w
    return (w * ce).sum() / w.sum()


def fit_cnn(train, cfg, pre, classes, weights, *, mode='waveform+rr', max_epochs=None, val=None, patience=None,
            track_train=False, monitor=None, seed=None, log=print, patient_relative=False,
            inputs=None, model_factory=None, focal_gamma=0.0, sample_weights=None):
    """Phase-4 hooks (all optional; defaults keep the phase 1-3 behaviour bit-for-bit):
    inputs        : prebuilt input object with .tensors()/.names/.mean/.std/.use_waveform (replaces CNNInputs)
    model_factory : callable(n_side) -> nn.Module (replaces BeatCNN)
    focal_gamma / sample_weights : switch from nn.CrossEntropyLoss to weighted_focal_loss."""
    """Train the CNN. With `val`: early stopping on validation macro F1 (best checkpoint kept).
    Without `val`: a fixed number of epochs; the final state is returned. `monitor` (data dict) is only
    recorded per epoch for information, never used for any choice."""
    seed = cfg['seed'] if seed is None else seed
    set_seeds(seed)
    torch.set_num_threads(cfg['threads'])
    device = pick_device(cfg['device'])
    if device.type == 'cuda':
        # Seeded, cuDNN deterministic; but adaptive average pooling has no deterministic CUDA backward kernel,
        # so GPU runs are not guaranteed bit-identical run to run (warn_only instead of an error).
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True, warn_only=True)
    else:
        torch.use_deterministic_algorithms(True)
    max_epochs = max_epochs or cfg['max_epochs']
    inputs = inputs if inputs is not None else CNNInputs(train, pre, mode, patient_relative)
    xb_tr, xs_tr = inputs.tensors(train)
    y_tr = torch.from_numpy(train['y'].astype(np.int64))
    arch = dict(cfg['architecture'], pooled_length=8, use_waveform=inputs.use_waveform)
    if patient_relative or xb_tr.dim() == 3:
        arch['in_channels'] = xb_tr.shape[1] if xb_tr.dim() == 3 else 2
    if model_factory is None:
        model = BeatCNN(n_side=xs_tr.shape[1], n_classes=len(classes), **arch).to(device)
    else:
        model = model_factory(xs_tr.shape[1]).to(device)
        arch = {'factory': getattr(model, 'spec', repr(type(model)))}
    n_params = sum(p.numel() for p in model.parameters())
    class_w = torch.tensor(weights, dtype=torch.float32, device=device)
    loss_fn = nn.CrossEntropyLoss(weight=class_w)
    sw_tr = None if sample_weights is None else torch.from_numpy(np.asarray(sample_weights, dtype=np.float32)).to(device)
    custom_loss = focal_gamma > 0 or sw_tr is not None
    opt = torch.optim.Adam(model.parameters(), lr=cfg['learning_rate'], weight_decay=cfg['weight_decay'])
    gen = torch.Generator().manual_seed(seed)
    if val is not None:
        xb_va, xs_va = inputs.tensors(val)
        y_va = val['y'].astype(np.int64)
    if monitor is not None:
        xb_mo, xs_mo = inputs.tensors(monitor)
    log(f'device={device}, mode={mode}, parameters={n_params}, train beats={len(y_tr)}, '
        f'class weights={dict(zip(classes, np.round(weights, 3).tolist()))}')

    history, best, stale = [], None, 0
    for epoch in range(1, max_epochs + 1):
        start = time.time()
        model.train()
        order = torch.randperm(len(y_tr), generator=gen)
        total = 0.0
        for i in range(0, len(order), cfg['batch_size']):
            idx = order[i:i + cfg['batch_size']]
            beats = augment(xb_tr[idx], cfg['augmentation'], gen) if inputs.use_waveform else xb_tr[idx]
            logits = model(beats.to(device), xs_tr[idx].to(device))
            if custom_loss:
                loss = weighted_focal_loss(logits, y_tr[idx].to(device), class_w,
                                           None if sw_tr is None else sw_tr[idx.to(device)], focal_gamma)
            else:
                loss = loss_fn(logits, y_tr[idx].to(device))
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        h = {'epoch': epoch, 'train_loss': total / len(y_tr)}
        if val is not None:
            val_logits = predict_logits(model, xb_va, xs_va, device)
            h['val_loss'] = loss_fn(val_logits.to(device), torch.from_numpy(y_va).to(device)).item()
            m = evaluate(y_va, val_logits.argmax(1).numpy(), classes)
            h.update(val_macro_f1=m['macro_f1'], val_balanced_accuracy=m['balanced_accuracy'], val_accuracy=m['accuracy'],
                     val_recall={c: m['per_class'][c]['recall'] for c in classes})
        if track_train:
            tm = evaluate(train['y'], predict_logits(model, xb_tr, xs_tr, device).argmax(1).numpy(), classes)
            h['train_macro_f1'] = tm['macro_f1']
        if monitor is not None:
            mm = evaluate(monitor['y'], predict_logits(model, xb_mo, xs_mo, device).argmax(1).numpy(), classes)
            h['heldout_macro_f1_info_only'] = mm['macro_f1']
        h['seconds'] = round(time.time() - start, 1)
        history.append(h)
        log(' '.join(f'{k} {v:.4f}' if isinstance(v, float) else f'{k} {v}' for k, v in h.items() if k != 'val_recall'))
        if val is None:
            continue
        if best is None or m['macro_f1'] > best['macro_f1']:
            best = {'epoch': epoch, 'macro_f1': m['macro_f1'], 'state': copy.deepcopy(model.state_dict()), 'metrics': m}
            stale = 0
        else:
            stale += 1
            if stale >= patience:
                log(f'Early stopping: no validation macro-F1 improvement for {patience} epochs.')
                break
    if best is not None:
        model.load_state_dict(best['state'])
    model = model.cpu().eval()
    return {'model': model, 'inputs': inputs, 'arch': arch, 'history': history, 'n_params': n_params,
            'best_epoch': best['epoch'] if best else len(history), 'best_metrics': best['metrics'] if best else None,
            'device': str(device)}


def cnn_scores(fit, data, timing_perm=None, waveform_perm=None):
    beats, side = fit['inputs'].tensors(data, timing_perm, waveform_perm)
    return torch.softmax(predict_logits(fit['model'], beats, side, torch.device('cpu')), dim=1).numpy()


PR_DIFF_POINTS = 16


class LogRegInputs:
    def __init__(self, pre, n_points, mode, patient_relative=False):
        self.pre = pre
        self.n_points = n_points
        self.patient_relative = patient_relative
        names = self.all_names()
        self.columns, _ = mode_columns(mode, names)
        self.names = [names[i] for i in self.columns]

    def all_names(self):
        names = baseline_feature_names(self.n_points, self.pre['rr']['use_post_rr'])
        if self.patient_relative:
            names = names + PR_NAMES + [f'pr_diff_{i}' for i in range(PR_DIFF_POINTS)]
        return names

    def features(self, d, timing_perm=None, waveform_perm=None):
        x = baseline_features(d['windows_mv'], d['timing'], self.pre['fs'], self.pre['window']['pre_samples'],
                              self.pre['rr']['use_post_rr'], self.n_points)
        if self.patient_relative:
            x = np.concatenate([x, pr_features(d['windows_mv'], d['template_z'], d['template_ptp_mv'], d['template_ready'],
                                               self.pre['fs'], self.pre['window']['pre_samples']),
                                downsampled_difference(d['windows_mv'], d['template_z'], PR_DIFF_POINTS)], axis=1)
        names = self.all_names()
        timing_cols = [i for i, n in enumerate(names) if is_timing(n)]
        wave_cols = [i for i, n in enumerate(names) if not is_timing(n)]
        if timing_perm is not None:
            x[:, timing_cols] = x[timing_perm][:, timing_cols]
        if waveform_perm is not None:
            x[:, wave_cols] = x[waveform_perm][:, wave_cols]
        return np.ascontiguousarray(x[:, self.columns])


def fit_logreg(train, pre, cfg, C, weights, mode='waveform+rr', seed=42, patient_relative=False):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    inputs = LogRegInputs(pre, cfg['morphology_points'], mode, patient_relative)
    weight_map = {i: float(w) for i, w in enumerate(weights) if w > 0}
    model = make_pipeline(StandardScaler(), LogisticRegression(C=C, class_weight=weight_map, max_iter=cfg['max_iter'],
                                                                random_state=seed))
    model.fit(inputs.features(train), train['y'].astype(int))
    return {'model': model, 'inputs': inputs}


def logreg_scores(fit, data, n_classes, timing_perm=None, waveform_perm=None):
    proba = fit['model'].predict_proba(fit['inputs'].features(data, timing_perm, waveform_perm))
    out = np.zeros((len(proba), n_classes))
    out[:, fit['model'].classes_] = proba
    return out
