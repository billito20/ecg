"""Deterministic (parameter-free) transforms from the model input contract to model features."""
import numpy as np

EPS = 1e-6
AMPLITUDE_NAMES = ('peak_to_peak_mv', 'center_amplitude_mv')


def zscore(windows_mv):
    """Per-beat z-score; std floor 1e-3 mV; clipped to [-10, 10]. Uses only that beat."""
    x = np.asarray(windows_mv, dtype=np.float32)
    mean = x.mean(axis=1, keepdims=True)
    std = np.maximum(x.std(axis=1, keepdims=True), 1e-3)
    return np.clip((x - mean) / std, -10, 10).astype(np.float32)


def side_feature_names(use_post_rr):
    names = ['pre_rr', 'local_rr', 'avg_rr', 'pre_over_local', 'pre_over_avg']
    if use_post_rr:
        names += ['post_rr', 'post_over_local', 'post_over_pre']
    return names + ['peak_to_peak_mv', 'center_amplitude_mv']


def side_features(windows_mv, timing, pre_samples, use_post_rr):
    """RR timing ratios plus two amplitude values (mV) of the filtered window."""
    w = np.asarray(windows_mv, dtype=np.float32)
    pre, post, local, avg = np.asarray(timing, dtype=np.float32).T
    cols = [pre, local, avg, pre / (local + EPS), pre / (avg + EPS)]
    if use_post_rr:
        cols += [post, post / (local + EPS), post / (pre + EPS)]
    cols += [w.max(1) - w.min(1), w[:, pre_samples]]
    return np.stack(cols, axis=1).astype(np.float32)


def baseline_feature_names(n_points, use_post_rr):
    return ([f'morph_{i}' for i in range(n_points)] + side_feature_names(use_post_rr) +
            ['qrs_max_z', 'qrs_min_z', 'qrs_argmax_ms', 'qrs_argmin_ms', 'qrs_abs_slope', 'qrs_width_ms',
             'pre_qrs_mean_z', 't_wave_mean_z', 't_wave_max_z', 't_wave_min_z'])


def baseline_features(windows_mv, timing, fs, pre_samples, use_post_rr, n_points):
    """Hand-crafted morphology + timing features for the logistic-regression baseline."""
    z = zscore(windows_mv)
    n, length = z.shape
    if length % n_points == 0:  # original 256-sample window: unchanged code path
        morph = z.reshape(n, n_points, -1).mean(2)
    else:  # e.g. 216-sample window: near-equal segments covering the whole window
        bounds = np.linspace(0, length, n_points + 1).astype(int)
        morph = np.add.reduceat(z, bounds[:-1], axis=1) / np.diff(bounds)
    ms = lambda v: int(round(v * fs / 1000))  # noqa: E731
    qrs = z[:, pre_samples - ms(60): pre_samples + ms(100)]
    qrs_offset_ms = lambda i: (i - ms(60)) * 1000.0 / fs  # noqa: E731
    absq = np.abs(qrs)
    width = (absq > 0.5 * absq.max(1, keepdims=True)).sum(1) * 1000.0 / fs
    p_region = z[:, pre_samples - ms(230): pre_samples - ms(60)]
    t_region = z[:, pre_samples + ms(150): pre_samples + ms(420)]
    extra = np.stack([qrs.max(1), qrs.min(1), qrs_offset_ms(qrs.argmax(1)), qrs_offset_ms(qrs.argmin(1)),
                      np.abs(np.diff(qrs, axis=1)).sum(1), width, p_region.mean(1),
                      t_region.mean(1), t_region.max(1), t_region.min(1)], axis=1)
    return np.concatenate([morph, side_features(windows_mv, timing, pre_samples, use_post_rr), extra], axis=1).astype(np.float32)


def class_weights(y, n_classes, cap):
    """'Balanced' weights n / (K_present * n_c) from TRAINING labels, capped; absent classes get 0."""
    counts = np.bincount(y, minlength=n_classes).astype(float)
    present = counts > 0
    w = np.zeros(n_classes)
    w[present] = counts.sum() / (present.sum() * counts[present])
    return np.minimum(w, cap)
