"""FB-RR research predictor (Phase 7, Amendment 3): P6-T2 when its quarantine template is valid, otherwise the causal
RR-only model; optional label-free, causal wearer adaptation of the P6-T2 inputs (gain clamp, polarity).

Research prototype; not a medical device. Inputs must follow the training contract: one ECG lead (MLII-like),
calibrated millivolts, 360 Hz, beat positions supplied by the caller (expert or detector).
"""
import json
from pathlib import Path

import numpy as np

from .common import ROOT
from .features import zscore

QRS = (90 - 22, 90 + 36)  # -60 ... +100 ms around the beat at 360 Hz (window starts 90 samples before the beat)


# ----------------------------------------------------------------------------- label-free wearer adaptation
def reference_range(t3_ptp, t3_valid, subject, patients):
    """5th / 95th percentile of the patients' median valid-template peak-to-peak (mV); training patients only."""
    meds = [float(np.median(t3_ptp[(subject == p) & t3_valid])) for p in patients if ((subject == p) & t3_valid).any()]
    return float(np.quantile(meds, 0.05)), float(np.quantile(meds, 0.95))


def adapt_factors(record, t3_valid, t3_z, t3_ptp, ref, mode):
    """Per-beat factor s_i from the template state before beat i (t3_* at row i are built from earlier beats only).
    mode: 'none' | 'gain' | 'pol' | 'gain+pol'. Held while the template is invalid; 1 before the first valid template."""
    s = np.ones(len(record))
    if mode == 'none':
        return s
    lo, hi = ref
    q = t3_z[:, QRS[0]:QRS[1]]
    dom = q[np.arange(len(q)), np.abs(q).argmax(1)]
    rec = np.asarray(record)
    for r in dict.fromkeys(rec.tolist()):
        cur = 1.0
        for i in np.flatnonzero(rec == r):
            if t3_valid[i]:
                g = float(np.clip(t3_ptp[i], lo, hi) / max(t3_ptp[i], 1e-6)) if 'gain' in mode else 1.0
                sign = (-1.0 if dom[i] < 0 else 1.0) if 'pol' in mode else 1.0
                cur = sign * g
            s[i] = cur
    return s


def apply_factors(d, s):
    """Scale/flip the P6-T2 inputs of every beat. Everything downstream is linear or sign-equivariant: the z-scored
    beat and template flip with sign(s); peak-to-peak scales with |s|; template admission and validity are unchanged."""
    e = dict(d)
    s = np.asarray(s, dtype=np.float32)
    e['windows_mv'] = d['windows_mv'] * s[:, None]
    e['t3_z'] = d['t3_z'] * np.sign(s)[:, None]
    e['t3_ptp'] = d['t3_ptp'] * np.abs(s)
    return e


# ----------------------------------------------------------------------------- signal -> model inputs (no labels)
def prepare_from_signal(x_mv, beat_samples, fs=360, cfg=None):
    """Causal input arrays for beats at `beat_samples` of one recording, exactly as the engine computes them, but
    without annotations: repair -> causal band-pass -> windows -> RR timing -> rr_v2 -> quarantine template."""
    from . import p4engine as E
    from .p4features import rr_v2
    from .p6template import template_v3
    from .preprocess import bandpass, repair_invalid, rr_timing
    cfg = cfg or json.loads((ROOT / 'phase7' / 'final' / 'FB-RR' / 'manifest.json').read_text(encoding='utf-8'))['t2_config']
    pre = E.preprocess_for(cfg['data'])
    if fs != pre['fs']:
        raise ValueError(f'model trained at {pre["fs"]} Hz; got {fs} Hz (resample with a validated anti-aliasing filter first)')
    bs = np.asarray(beat_samples, dtype=np.int64)
    filtered = bandpass(repair_invalid(np.asarray(x_mv, dtype=np.float64))[0], pre)
    timing64 = rr_timing(bs, pre)
    keep = np.ones(len(bs), dtype=bool)
    windows, _ = E._windows(filtered, bs, pre['window']['pre_samples'], pre['window']['post_samples'],
                            int(pre['filter'].get('delay_compensation_samples', 0)), keep)
    rr2 = rr_v2(bs, fs, cfg['rr_v2'])
    t3, t3_ptp, t3_valid, _, t3_extra, _ = template_v3(windows, rr2, timing64[:, 0], cfg['template_v3'], pre['window']['pre_samples'], fs)
    timing = timing64.astype(np.float32)
    timing[:, 1] = 0.0  # no next-beat information
    return {'windows_mv': windows, 'timing': timing, 'rr2': rr2, 't3_z': t3, 't3_ptp': t3_ptp, 't3_valid': t3_valid, 't3_extra': t3_extra,
            'record': np.full(len(bs), 'rec'), 'sample': bs}, pre


# ----------------------------------------------------------------------------- the packaged predictor
class FBRRPredictor:
    """Loads the frozen FB-RR package (phase7/final/FB-RR/manifest.json) from files only."""

    def __init__(self, manifest=None):
        import torch
        from . import p4engine as E
        from .cnn import BeatCNN
        from .common import sha256
        path = Path(manifest or ROOT / 'phase7' / 'final' / 'FB-RR' / 'manifest.json')
        self.m = json.loads(path.read_text(encoding='utf-8'))
        for rel, h in self.m['checksums'].items():
            if sha256(ROOT / rel) != h:
                raise ValueError(f'checksum mismatch: {rel}')
        self.members = {}
        for kind in ('t2', 'rr'):
            ms = []
            for mem in self.m[f'{kind}_members']:
                meta = json.loads((ROOT / mem['meta']).read_text(encoding='utf-8'))
                inp = E.P4Inputs.__new__(E.P4Inputs)
                inp.blocks, inp.channels = meta['config']['inputs']['side_blocks'], meta['config']['inputs']['channels']
                inp.names, inp.columns = meta['input_names'], list(range(len(meta['input_names'])))
                inp.use_waveform = bool(inp.channels)
                inp.mean, inp.std = np.asarray(meta['side_mean'], np.float32), np.asarray(meta['side_std'], np.float32)
                net = BeatCNN(n_side=len(meta['input_names']), n_classes=5, **meta['architecture'])
                net.load_state_dict(torch.load(ROOT / mem['weights'], map_location='cpu', weights_only=True))
                net.eval()
                ms.append((net, inp))
            self.members[kind] = ms
        self.adaptation = self.m['adaptation']['packaged_mode']
        self.ref = tuple(self.m['adaptation']['reference_ptp_mv'])

    def _ensemble(self, kind, d, pre):
        import torch
        from . import p7
        out = []
        for net, inp in self.members[kind]:
            inp.pre = pre
            beats, side = (p7.P7Inputs.tensors(inp, d) if not inp.channels else inp.tensors(d))
            with torch.no_grad():
                out.append(torch.softmax(net(beats, side), 1).numpy())
        return np.mean(out, axis=0)

    def predict(self, d, pre, adaptation=None):
        """Returns softmax scores (n, 5) over N,S,V,F,Q, the path used per beat ('template' / 'rr_fallback') and the
        adaptation factor applied to the P6-T2 inputs."""
        mode = self.adaptation if adaptation is None else adaptation
        s = adapt_factors(d['record'], d['t3_valid'], d['t3_z'], d['t3_ptp'], self.ref, mode)
        t2 = self._ensemble('t2', apply_factors(d, s), pre)
        rr = self._ensemble('rr', d, pre)
        valid = np.asarray(d['t3_valid'], dtype=bool)
        return np.where(valid[:, None], t2, rr), np.where(valid, 'template', 'rr_fallback'), s
