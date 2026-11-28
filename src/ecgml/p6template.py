"""Phase-6 running template (v3): template v2 plus switchable integrity mechanisms.

All mechanisms are causal (they use only the current beat and earlier beats) and label-free:
  strict     (B) extra admission evidence: high correlation, stable recent rhythm, width/amplitude plausibility
  quarantine (C) a candidate is admitted only when the NEXT beat arrives and shows no compensatory pause and a
                 similar morphology; the template used for beat j never contains information from after beat j
  multi      (D) several candidate-normal morphology clusters; the reference is the narrowest well-populated
                 cluster (conducted beats are narrower than ectopic beats in the same patient)
  rollback   (F) an anchor template refreshed only while consistent; strong drift from the anchor invalidates the
                 template until it returns or is re-initialised
A fifth output column, confidence = fill * consistency * (1 - staleness) (0 when invalid), supports method E.
With every switch off the result is identical to `p4features.template_v2`.
"""
from collections import deque

import numpy as np

from .features import zscore
from .p4features import _corr_rows


def qrs_width(z, p0, fs):
    """Samples within [-60, +100] ms where |z| exceeds half its maximum (rows of a 2-D array or one 1-D beat)."""
    a = np.abs(np.atleast_2d(z)[:, p0 - int(round(0.06 * fs)):p0 + int(round(0.10 * fs))])
    w = (a > 0.5 * a.max(1, keepdims=True)).sum(1).astype(float)
    return w if np.ndim(z) == 2 else float(w[0])


def template_v3(windows_mv, rr2, pre_rr, cfg, p0=90, fs=360):
    """Returns template_z, template_ptp, valid, accepted, extra (n, 5), stats (dict of integrity counters)."""
    w = np.asarray(windows_mv, dtype=np.float32)
    n, _ = w.shape
    finite = np.isfinite(w).all(1)
    z = np.full_like(w, np.nan)
    z[finite] = zscore(w[finite])
    ptp = np.full(n, np.nan)
    ptp[finite] = w[finite].max(1) - w[finite].min(1)
    width = np.full(n, np.nan)
    width[finite] = qrs_width(z[finite], p0, fs)
    lo, hi = cfg['rr_gate_current']
    plo, phi = cfg['rr_gate_previous']
    rr_ok = (rr2[:, 0] >= lo) & (rr2[:, 0] <= hi) & (rr2[:, 1] >= plo) & (rr2[:, 1] <= phi) & (rr2[:, 8] > 0)
    strict, quar, multi, rollback = cfg.get('strict'), cfg.get('quarantine'), cfg.get('multi'), cfg.get('rollback')
    H = cfg['history_beats']
    template = np.full_like(w, np.nan)
    template_ptp = np.full(n, np.nan)
    valid = np.zeros(n, dtype=bool)
    accepted = np.zeros(n, dtype=bool)
    extra = np.zeros((n, 5), dtype=np.float32)
    stats = {'resets': 0, 'drift_events': 0, 'quarantine_rejected': 0, 'strict_rejected': 0, 'clusters_created': 0}

    if multi:
        return _multi(z, ptp, width, finite, rr_ok, pre_rr, cfg, multi, quar, template, template_ptp, valid, accepted, extra, stats)

    hist, hist_ptp, hist_rr = deque(maxlen=H), deque(maxlen=H), deque(maxlen=H)
    cands = deque(maxlen=cfg['bootstrap_candidates'])
    ready, rejections, since_accept = False, 0, 0
    anchor, pending = None, None

    def admit(i):
        """Add beat i to the history (ready) or to the bootstrap candidates (not ready)."""
        nonlocal ready, rejections, since_accept, anchor
        if ready:
            hist.append(z[i]), hist_ptp.append(ptp[i]), hist_rr.append(pre_rr[i])
            accepted[i] = True
            rejections, since_accept = 0, 0
            return
        cands.append((i, z[i], ptp[i], pre_rr[i]))
        if len(cands) >= cfg['bootstrap_min']:
            m = np.median(np.stack([c[1] for c in cands]), axis=0)
            agree = [c for c in cands if _corr_rows(c[1], m) >= cfg['correlation_threshold']]
            if len(agree) >= cfg['bootstrap_min']:
                for c in agree:
                    hist.append(c[1]), hist_ptp.append(c[2]), hist_rr.append(c[3])
                    accepted[c[0]] = True
                ready, rejections, since_accept = True, 0, 0
                anchor = None  # re-initialisation counts as recovery
                cands.clear()

    for i in range(n):
        corr = None
        t = None
        if ready:
            stack = np.stack(hist)
            t = np.median(stack, axis=0)
            consistency = float(np.median(_corr_rows(stack, t)))
            stale = since_accept >= cfg['stale_limit']
            valid[i] = (not stale) and consistency >= cfg['min_consistency']
            if rollback and valid[i]:
                if anchor is not None and float(_corr_rows(t, anchor)) < rollback['drift_threshold']:
                    valid[i] = False
                    stats['drift_events'] += 1
                elif consistency >= rollback['refresh_consistency'] and (anchor is None or float(_corr_rows(t, anchor)) >= rollback['refresh_corr']):
                    anchor = t
            if finite[i]:
                corr = float(_corr_rows(z[i], t))
            if valid[i]:
                template[i] = t
                template_ptp[i] = float(np.median(hist_ptp))
            fill = len(hist) / H
            staleness = min(since_accept, 50) / 50
            extra[i, :4] = [fill, consistency, staleness, pre_rr[i] / float(np.median(hist_rr)) if np.isfinite(pre_rr[i]) else 1.0]
            extra[i, 4] = fill * consistency * (1 - staleness) if valid[i] else 0.0
        if not valid[i]:
            if finite[i]:
                template[i] = z[i]
                template_ptp[i] = ptp[i]
            extra[i, 3] = 1.0 if not ready else extra[i, 3]
        # ---- quarantine: decide on the previous candidate using the current beat (causal for beat i)
        if quar and pending is not None:
            j = pending
            pending = None
            ok = (i == j + 1 and finite[i] and quar['post_gate'][0] <= rr2[i, 0] <= quar['post_gate'][1]
                  and float(_corr_rows(z[i], z[j])) >= quar['next_corr'])
            if ok:
                admit(j)
            else:
                stats['quarantine_rejected'] += 1
        # ---- candidate test for beat i
        if ready:
            gate = finite[i] and rr_ok[i] and corr is not None and corr >= cfg['correlation_threshold']
            if gate and strict:
                gate = (corr >= strict['corr']
                        and np.all(np.abs(rr2[i, :3] - 1) <= strict['rr_stability'])
                        and width[i] <= strict['width_ratio'] * qrs_width(t, p0, fs) + 1
                        and strict['ptp_ratio'][0] <= ptp[i] / max(float(np.median(hist_ptp)), 1e-6) <= strict['ptp_ratio'][1])
                if not gate and finite[i] and rr_ok[i] and corr is not None and corr >= cfg['correlation_threshold']:
                    stats['strict_rejected'] += 1
            if gate:
                if quar:
                    pending = i
                else:
                    admit(i)
            else:
                rejections += 1
                since_accept += 1
                if rejections >= cfg['reset_after_rejections']:
                    hist.clear(), hist_ptp.clear(), hist_rr.clear(), cands.clear()
                    ready, rejections, since_accept = False, 0, 0
                    stats['resets'] += 1
        elif finite[i] and rr_ok[i] and np.isfinite(pre_rr[i]):
            if quar:
                pending = i
            else:
                admit(i)
    return template.astype(np.float32), template_ptp.astype(np.float32), valid, accepted, extra, stats


def _multi(z, ptp, width, finite, rr_ok, pre_rr, cfg, mc, quar, template, template_ptp, valid, accepted, extra, stats):
    """(D) up to mc['max_clusters'] candidate-normal clusters; reference = narrowest cluster with >= bootstrap_min members."""
    if quar:
        raise ValueError('multi-cluster mode is not combined with quarantine (not a pre-registered combination)')
    H = cfg['history_beats']
    clusters = []  # each: {'z', 'ptp', 'rr', 'width': deques, 'last': index of the last member}

    def reference():
        good = [c for c in clusters if len(c['z']) >= cfg['bootstrap_min']]
        if not good:
            return None
        return min(good, key=lambda c: (float(np.median(c['width'])), -len(c['z'])))

    def admit(i):
        best, best_c = None, -2.0
        for c in clusters:
            cc = float(_corr_rows(z[i], np.median(np.stack(c['z']), axis=0)))
            if cc > best_c:
                best, best_c = c, cc
        if best is None or best_c < mc['join_corr']:
            if len(clusters) >= mc['max_clusters']:  # evict the smallest (then least recently used) cluster
                clusters.pop(min(range(len(clusters)), key=lambda k: (len(clusters[k]['z']), clusters[k]['last'])))
            best = {'z': deque(maxlen=H), 'ptp': deque(maxlen=H), 'rr': deque(maxlen=H), 'width': deque(maxlen=H), 'last': i}
            clusters.append(best)
            stats['clusters_created'] += 1
        best['z'].append(z[i]), best['ptp'].append(ptp[i]), best['rr'].append(pre_rr[i]), best['width'].append(width[i])
        best['last'] = i
        accepted[i] = reference() is best  # audit: admitted into the current reference cluster

    for i in range(len(z)):
        ref = reference()
        if ref is not None:
            stack = np.stack(ref['z'])
            t = np.median(stack, axis=0)
            consistency = float(np.median(_corr_rows(stack, t)))
            since = i - ref['last']
            valid[i] = since < cfg['stale_limit'] and consistency >= cfg['min_consistency']
            if valid[i]:
                template[i] = t
                template_ptp[i] = float(np.median(ref['ptp']))
            fill, staleness = len(ref['z']) / H, min(since, 50) / 50
            extra[i, :4] = [fill, consistency, staleness, pre_rr[i] / float(np.median(ref['rr'])) if np.isfinite(pre_rr[i]) else 1.0]
            extra[i, 4] = fill * consistency * (1 - staleness) if valid[i] else 0.0
        if not valid[i]:
            if finite[i]:
                template[i] = z[i]
                template_ptp[i] = ptp[i]
            if ref is None:
                extra[i, 3] = 1.0
        if finite[i] and rr_ok[i] and np.isfinite(pre_rr[i]):
            admit(i)
    return template.astype(np.float32), template_ptp.astype(np.float32), valid, accepted, extra, stats
