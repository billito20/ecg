"""Unsupervised, causal, patient-specific dominant-beat template and comparison features.

For beat i of a record the template is the element-wise median of up to `history_beats` EARLIER beats of the same
record that passed an acceptance gate. Expert labels are never used: the gate uses only the beat's own correlation
with the current template and its pre-RR / local-RR ratio (both available when beat i is processed). Abnormal beats
are kept out of the template by that gate (premature/after-pause beats fail the RR gate; differently shaped beats
fail the correlation gate). The median is robust to the few that slip through.
"""
from collections import deque

import numpy as np

from .features import zscore

PR_NAMES = ['pr_corr', 'pr_rms_diff', 'pr_qrs_max_abs_diff', 'pr_p_region_abs_diff', 'pr_t_region_abs_diff',
            'pr_ptp_ratio', 'pr_qrs_width_ratio', 'pr_template_ready']


def _corr(a, b):
    a = a - a.mean()
    b = b - b.mean()
    den = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / den) if den > 0 else 0.0


def running_templates(windows_mv, timing, cfg):
    """Template per beat from strictly earlier beats.

    windows_mv : (n, L) beat windows of ONE record in time order (rows may be NaN for beats outside the record)
    timing     : (n, 4) [pre_rr, post_rr, local_rr, avg_rr]; only pre_rr and local_rr are used
    Returns template_z (n, L), template_ptp_mv (n,), ready (n,) bool, accepted (n,) bool.
    """
    w = np.asarray(windows_mv, dtype=np.float32)
    n, length = w.shape
    finite = np.isfinite(w).all(1)
    z = np.full_like(w, np.nan)
    z[finite] = zscore(w[finite])
    ptp = np.full(n, np.nan)
    ptp[finite] = w[finite].max(1) - w[finite].min(1)
    ratio = np.asarray(timing, dtype=float)[:, 0] / np.asarray(timing, dtype=float)[:, 2]
    lo, hi = cfg['rr_gate']
    history, history_ptp = deque(maxlen=cfg['history_beats']), deque(maxlen=cfg['history_beats'])
    template = np.full_like(w, np.nan)
    template_ptp = np.full(n, np.nan)
    ready = np.zeros(n, dtype=bool)
    accepted = np.zeros(n, dtype=bool)
    rejections = 0
    for i in range(n):
        corr = None
        if len(history) >= cfg['min_beats_for_template']:
            template[i] = np.median(np.stack(history), axis=0)
            template_ptp[i] = float(np.median(history_ptp))
            ready[i] = True
            if finite[i]:
                corr = _corr(z[i], template[i])
        elif finite[i]:
            template[i] = z[i]  # not ready: neutral comparison (documented)
            template_ptp[i] = ptp[i]
        rr_ok = bool(np.isfinite(ratio[i]) and lo <= ratio[i] <= hi)
        if finite[i] and rr_ok and (corr is None or corr >= cfg['correlation_threshold']):
            history.append(z[i])
            history_ptp.append(ptp[i])
            accepted[i] = True
            rejections = 0
        else:
            rejections += 1
            if rejections >= cfg['reset_after_rejections']:
                history.clear()
                history_ptp.clear()
                rejections = 0
    return template.astype(np.float32), template_ptp.astype(np.float32), ready, accepted


def pr_features(windows_mv, template_z, template_ptp_mv, ready, fs, pre_samples):
    """Comparison of each beat with its own template (parameter-free given the template)."""
    z = zscore(windows_mv)
    t = np.asarray(template_z, dtype=np.float32)
    zc = z - z.mean(1, keepdims=True)
    tc = t - t.mean(1, keepdims=True)
    den = np.sqrt((zc * zc).sum(1) * (tc * tc).sum(1))
    corr = np.where(den > 0, (zc * tc).sum(1) / np.maximum(den, 1e-12), 0.0)
    diff = z - t
    ms = lambda v: int(round(v * fs / 1000))  # noqa: E731
    qrs = slice(pre_samples - ms(60), pre_samples + ms(100))
    p_region = slice(pre_samples - ms(230), pre_samples - ms(60))
    t_region = slice(pre_samples + ms(150), None)

    def width(x):
        a = np.abs(x[:, qrs])
        return (a > 0.5 * a.max(1, keepdims=True)).sum(1).astype(np.float32)

    w = np.asarray(windows_mv, dtype=np.float32)
    ptp = w.max(1) - w.min(1)
    feats = np.stack([
        corr,
        np.sqrt((diff ** 2).mean(1)),
        np.abs(diff[:, qrs]).max(1),
        np.abs(diff[:, p_region]).mean(1),
        np.abs(diff[:, t_region]).mean(1),
        ptp / np.maximum(np.asarray(template_ptp_mv, dtype=np.float32), 1e-3),
        width(z) / np.maximum(width(t), 1.0),
        np.asarray(ready, dtype=np.float32),
    ], axis=1)
    return feats.astype(np.float32)


def downsampled_difference(windows_mv, template_z, n_points=16):
    diff = zscore(windows_mv) - np.asarray(template_z, dtype=np.float32)
    bounds = np.linspace(0, diff.shape[1], n_points + 1).astype(int)
    return (np.add.reduceat(diff, bounds[:-1], axis=1) / np.diff(bounds)).astype(np.float32)
