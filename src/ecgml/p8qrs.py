"""Phase 8: causal QRS detection, signal-quality rule, noise stress models and beat matching (phase8/PREREGISTRATION.md).

Every decision about sample n uses samples <= n + a stated, fixed delay. Parameters are literature values fixed before
any result (Pan & Tompkins 1985 family); nothing here is tuned on the evaluation data.
"""
import numpy as np
from scipy import signal
from scipy.ndimage import maximum_filter1d

FS = 360
FILTER_DELAY = 2  # samples; the classifier windows already add this delay compensation


def bandpass_causal(x, lo, hi, fs=FS, order=2):
    sos = signal.butter(order, [lo, hi], btype='bandpass', fs=fs, output='sos')
    y, _ = signal.sosfilt(sos, x, zi=signal.sosfilt_zi(sos) * x[0])
    return y


def detect_qrs(x_mv, fs=FS):
    """Causal Pan-Tompkins-style detector. Returns (beat_samples, decision_samples): the beat position in annotation
    convention and the sample at which the decision was available (always >= the beat)."""
    x = np.asarray(x_mv, dtype=np.float64)
    b = bandpass_causal(x, 5.0, 15.0, fs)
    d = np.zeros_like(b)
    d[4:] = (2 * b[4:] + b[3:-1] - b[1:-3] - 2 * b[:-4]) / 8.0          # causal 5-point derivative
    w = int(round(0.150 * fs))
    integ = np.convolve(d * d, np.ones(w) / w)[:len(d)]                  # causal moving-window integration
    h = int(round(0.100 * fs))
    mx = maximum_filter1d(integ, size=2 * h + 1, mode='nearest')          # confirmation needs h samples after the peak
    cand = np.flatnonzero((integ == mx) & (integ > 0))
    if len(cand):
        cand = cand[np.r_[True, np.diff(cand) > h]]                       # one candidate per plateau
    f = bandpass_causal(x, 0.5, 40.0, fs)                                 # the classifier's own causal filter
    warm = int(2 * fs)
    spki = 0.25 * integ[:warm].max()
    npki = 0.5 * integ[:warm].mean()
    thr1 = npki + 0.25 * (spki - npki)
    qrs, decided, rrs, store = [], [], [], []
    last_slope = None
    refr, twin = int(0.2 * fs), int(0.36 * fs)

    def accept(c, t, peak, searchback=False):
        nonlocal spki, last_slope
        if qrs:
            rrs.append(c - qrs[-1])
        qrs.append(c)
        decided.append(t)
        spki = (0.25 if searchback else 0.125) * peak + (0.75 if searchback else 0.875) * spki
        last_slope = np.abs(d[max(0, c - w):c + 1]).max()

    for c in cand:
        if c < warm:
            continue
        t = c + h                                                         # decision time
        if qrs and rrs:
            rr_avg = np.mean(rrs[-8:])
            if c - qrs[-1] > 1.66 * rr_avg:
                thr2 = 0.5 * thr1
                elig = [n for n in store if integ[n] > thr2 and n - qrs[-1] > refr]
                if elig:
                    n = max(elig, key=lambda k: integ[k])
                    accept(n, t, integ[n], searchback=True)
                    store = [k for k in store if k > n]
        if qrs and c - qrs[-1] < refr:
            continue
        peak = integ[c]
        slope = np.abs(d[max(0, c - w):c + 1]).max()
        if peak > thr1:
            if qrs and c - qrs[-1] < twin and last_slope is not None and slope < 0.5 * last_slope:
                npki = 0.125 * peak + 0.875 * npki                       # T wave
                store.append(c)
            else:
                accept(c, t, peak)
                store = []
        else:
            npki = 0.125 * peak + 0.875 * npki
            store.append(c)
        thr1 = npki + 0.25 * (spki - npki)
    order = np.argsort(qrs)
    qrs, decided = np.asarray(qrs)[order], np.asarray(decided)[order]
    # fiducial: max |filtered| in the 250 ms up to the integrated peak; annotation convention = filtered peak - delay
    back = int(round(0.25 * fs))
    fid = np.array([max(0, c - back) + int(np.argmax(np.abs(f[max(0, c - back):c + 1]))) for c in qrs], dtype=np.int64) - FILTER_DELAY
    keep = np.r_[True, np.diff(fid) > int(0.2 * fs)] if len(fid) else np.zeros(0, bool)
    return fid[keep], decided[keep]


# ----------------------------------------------------------------------------- matching (EC57-style, +-150 ms)
def match(det, ann, fs=FS, tol_s=0.150):
    """Greedy one-to-one nearest matching. Returns (det_to_ann index or -1, ann_to_det index or -1)."""
    tol = int(round(tol_s * fs))
    det, ann = np.asarray(det), np.asarray(ann)
    d2a, a2d = np.full(len(det), -1), np.full(len(ann), -1)
    if not len(det) or not len(ann):
        return d2a, a2d
    j = np.searchsorted(ann, det)
    pairs = []
    for i, k in enumerate(j):
        for a in (k - 1, k):
            if 0 <= a < len(ann) and abs(int(det[i]) - int(ann[a])) <= tol:
                pairs.append((abs(int(det[i]) - int(ann[a])), i, a))
    for _, i, a in sorted(pairs):
        if d2a[i] < 0 and a2d[a] < 0:
            d2a[i], a2d[a] = a, i
    return d2a, a2d


# ----------------------------------------------------------------------------- signal quality (label-free, causal)
def quality_flags(x_mv, beats, fs=FS):
    """True = unreliable beat: flat line (std < 0.02 mV over 1 s), saturation (>= 20 equal extreme samples) or
    peak-to-peak > 8 mV, anywhere in [beat - 2 s, beat + 350 ms] (the beat's own window end bounds the look-ahead)."""
    x = np.asarray(x_mv, dtype=np.float64)
    f = bandpass_causal(x, 0.5, 40.0, fs)
    n1 = fs
    c1, c2 = np.r_[0, np.cumsum(f)], np.r_[0, np.cumsum(f * f)]
    idx = np.arange(len(f))
    lo = np.maximum(idx - n1 + 1, 0)
    cnt = idx - lo + 1
    var = (c2[idx + 1] - c2[lo]) / cnt - ((c1[idx + 1] - c1[lo]) / cnt) ** 2
    flat = (np.sqrt(np.maximum(var, 0)) < 0.02) & (idx >= n1)
    mx, mn = maximum_filter1d(x, 20, origin=9), -maximum_filter1d(-x, 20, origin=9)
    sat = (mx == mn) & ((x >= np.max(x) - 1e-9) | (x <= np.min(x) + 1e-9))  # 20 equal samples at the record's extreme
    bad = flat | sat
    cb = np.r_[0, np.cumsum(bad)]
    out = np.zeros(len(beats), dtype=bool)
    for i, b in enumerate(np.asarray(beats)):
        a, e = max(0, b - 2 * fs), min(len(x), b + int(0.35 * fs) + 1)
        out[i] = (cb[e] - cb[a]) > 0 or (np.ptp(f[max(0, b - 90):min(len(f), b + 126)]) > 8.0)
    return out


# ----------------------------------------------------------------------------- noise stress (seeded, synthetic)
def add_noise(x_mv, kind, seed, fs=FS):
    rng = np.random.default_rng(seed)
    x = np.asarray(x_mv, dtype=np.float64).copy()
    n = len(x)
    t = np.arange(n) / fs
    qrs_amp = np.quantile(np.abs(bandpass_causal(x, 0.5, 40, fs)), 0.995)
    if kind == 'BW':
        walk = np.cumsum(rng.normal(0, 1, n)) / np.sqrt(fs * 60)
        walk = signal.sosfiltfilt(signal.butter(2, 0.5, fs=fs, output='sos'), walk)
        x += 1.0 * np.sin(2 * np.pi * 0.25 * t + rng.uniform(0, 2 * np.pi)) + walk / max(np.abs(walk).max(), 1e-9) * 0.5
    elif kind == 'MAINS':
        x += 0.2 * np.sin(2 * np.pi * 50 * t + rng.uniform(0, 2 * np.pi))
    elif kind == 'EMG':
        e = signal.sosfilt(signal.butter(4, [20, 150], btype='bandpass', fs=fs, output='sos'), rng.normal(0, 1, n))
        x += e / e.std() * qrs_amp / (2 * 10 ** (6 / 20))
    elif kind == 'MOTION':
        for k in np.flatnonzero(rng.random(n) < 1 / (20 * fs)):
            x[k:] += rng.choice([-1, 1]) * rng.uniform(1, 3) * np.exp(-(np.arange(n - k)) / (2.0 * fs))  # decaying step
        for k in np.flatnonzero(rng.random(n) < 1 / (10 * fs)):
            m = int(0.02 * fs)
            x[k:k + 2 * m] += rng.choice([-1, 1]) * 2.0 * np.r_[np.linspace(0, 1, m), np.linspace(1, 0, m)][:max(0, min(2 * m, n - k))]
    elif kind == 'LEADOFF':
        for s0 in range(int(30 * fs), n, int(60 * fs)):
            x[s0:s0 + int(5 * fs)] = x[s0]                               # flat: electrode off, output held
    elif kind != 'CLEAN':
        raise ValueError(kind)
    return x
