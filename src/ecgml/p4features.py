"""Phase-4 causal feature blocks.

rr_v2       : rhythm features relative to a slow, robust, patient-specific RR baseline built only from PREVIOUS
              intervals (median of the last `base_beats` intervals, excluding the current one), plus variability,
              irregularity and premature-run context. Uses only the current and earlier beat positions.
template_v2 : safer running template of the patient's dominant beat: stricter admission (current AND previous interval
              near the slow RR baseline, correlation >= 0.95), consensus initialisation, confidence/staleness signals,
              disabling when not trustworthy, and the template beats' own RR as a rhythm reference.
Neither block uses labels or any information after the current beat's window.
"""
from collections import deque

import numpy as np

from .features import zscore
from .patient_relative import pr_features

RR2_NAMES = ['rr2_pre_over_base', 'rr2_prev_over_base', 'rr2_prev2_over_base', 'rr2_pre_over_prev', 'rr2_z',
             'rr2_irregularity', 'rr2_base_s', 'rr2_premature_run', 'rr2_ready']
PR2_EXTRA_NAMES = ['pr2_history_fill', 'pr2_consistency', 'pr2_staleness', 'pr2_rr_over_template_rr']


def rr_v2(beat_samples, fs, cfg):
    """(n, 9) RR features for all beats of one record in time order. Row i uses beats <= i only."""
    s = np.asarray(beat_samples, dtype=np.int64)
    n = len(s)
    rr = np.r_[np.nan, np.diff(s) / fs]
    out = np.zeros((n, len(RR2_NAMES)), dtype=np.float32)
    b, k_irr = cfg['base_beats'], cfg['irregularity_beats']
    for i in range(n):
        cur = rr[i]
        prev = rr[max(1, i - b):i]
        ready = len(prev) >= cfg['min_beats']
        if ready:
            base = float(np.median(prev))
        else:
            avail = rr[1:i + 1]
            avail = avail[np.isfinite(avail)]
            base = float(np.median(avail)) if len(avail) else cfg['default_rr_s']
        mad = max(float(np.median(np.abs(prev - base))) if len(prev) else 0.0, cfg['mad_floor_s'])
        cur = cur if np.isfinite(cur) else base
        p1 = rr[i - 1] if i >= 2 else base
        p2 = rr[i - 2] if i >= 3 else base
        recent = rr[max(1, i - k_irr):i + 1]
        irr = float(np.median(np.abs(np.diff(recent)))) / base if len(recent) >= 3 else 0.0
        run = 0
        j = i - 1
        while j >= 1 and run < 5 and rr[j] / base < cfg['premature_ratio']:
            run += 1
            j -= 1
        out[i] = [cur / base, p1 / base, p2 / base, cur / p1, np.clip((cur - base) / (1.4826 * mad), -10, 10),
                  irr, base, run, float(ready)]
    return out


def _corr_rows(a, t):
    a = a - a.mean(-1, keepdims=True)
    t = t - t.mean(-1, keepdims=True)
    den = np.sqrt((a * a).sum(-1) * (t * t).sum(-1))
    return np.where(den > 0, (a * t).sum(-1) / np.maximum(den, 1e-12), 0.0)


def template_v2(windows_mv, rr2, pre_rr, cfg):
    """Template per beat from strictly earlier admitted beats (no labels).

    Returns template_z (n, L), template_ptp (n,), valid (n,), accepted (n,), extra (n, 4) confidence/rhythm signals.
    """
    w = np.asarray(windows_mv, dtype=np.float32)
    n, length = w.shape
    finite = np.isfinite(w).all(1)
    z = np.full_like(w, np.nan)
    z[finite] = zscore(w[finite])
    ptp = np.full(n, np.nan)
    ptp[finite] = w[finite].max(1) - w[finite].min(1)
    lo, hi = cfg['rr_gate_current']
    plo, phi = cfg['rr_gate_previous']
    rr_ok = (rr2[:, 0] >= lo) & (rr2[:, 0] <= hi) & (rr2[:, 1] >= plo) & (rr2[:, 1] <= phi) & (rr2[:, 8] > 0)
    hist, hist_ptp, hist_rr = deque(maxlen=cfg['history_beats']), deque(maxlen=cfg['history_beats']), deque(maxlen=cfg['history_beats'])
    cands = deque(maxlen=cfg['bootstrap_candidates'])
    template = np.full_like(w, np.nan)
    template_ptp = np.full(n, np.nan)
    valid = np.zeros(n, dtype=bool)
    accepted = np.zeros(n, dtype=bool)
    extra = np.zeros((n, len(PR2_EXTRA_NAMES)), dtype=np.float32)
    ready, rejections, since_accept = False, 0, 0
    for i in range(n):
        corr = None
        if ready:
            stack = np.stack(hist)
            t = np.median(stack, axis=0)
            consistency = float(np.median(_corr_rows(stack, t)))
            stale = since_accept >= cfg['stale_limit']
            valid[i] = (not stale) and consistency >= cfg['min_consistency']
            if finite[i]:
                corr = float(_corr_rows(z[i], t))
            if valid[i]:
                template[i] = t
                template_ptp[i] = float(np.median(hist_ptp))
            extra[i] = [len(hist) / cfg['history_beats'], consistency, min(since_accept, 50) / 50,
                        pre_rr[i] / float(np.median(hist_rr)) if np.isfinite(pre_rr[i]) else 1.0]
        if not valid[i]:
            if finite[i]:
                template[i] = z[i]  # neutral comparison when the template is not trustworthy
                template_ptp[i] = ptp[i]
            extra[i, 3] = 1.0 if not ready else extra[i, 3]
        # admission (beat i itself, after its template was computed)
        if ready:
            if finite[i] and rr_ok[i] and corr is not None and corr >= cfg['correlation_threshold']:
                hist.append(z[i])
                hist_ptp.append(ptp[i])
                hist_rr.append(pre_rr[i])
                accepted[i] = True
                rejections, since_accept = 0, 0
            else:
                rejections += 1
                since_accept += 1
                if rejections >= cfg['reset_after_rejections']:
                    hist.clear(), hist_ptp.clear(), hist_rr.clear(), cands.clear()
                    ready, rejections, since_accept = False, 0, 0
        elif finite[i] and rr_ok[i] and np.isfinite(pre_rr[i]):
            cands.append((i, z[i], ptp[i], pre_rr[i]))
            if len(cands) >= cfg['bootstrap_min']:
                m = np.median(np.stack([c[1] for c in cands]), axis=0)
                agree = [c for c in cands if _corr_rows(c[1], m) >= cfg['correlation_threshold']]
                if len(agree) >= cfg['bootstrap_min']:  # consensus initialisation
                    for c in agree:
                        hist.append(c[1])
                        hist_ptp.append(c[2])
                        hist_rr.append(c[3])
                        accepted[c[0]] = True
                    ready, rejections, since_accept = True, 0, 0
                    cands.clear()
    return template.astype(np.float32), template_ptp.astype(np.float32), valid, accepted, extra


def template_v2_features(windows_mv, template_z, template_ptp, valid, extra, fs, pre_samples):
    """8 comparison features (pr_features with ready := valid) + 4 confidence/rhythm signals."""
    return np.concatenate([pr_features(windows_mv, template_z, template_ptp, valid, fs, pre_samples), extra], axis=1)
