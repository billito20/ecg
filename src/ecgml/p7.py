"""Phase-7 additions, kept outside the Phase-4/6 engine files (which are not edited).

1. Channel selection and signal transforms (opt-in): a Phase-7 config may set data.channel to "MLII" (the default
   behaviour) or "second" (the record's other channel: V1 in 21 of the 23 development records, V5 in 114, V4 in 124),
   and data.transform = {"gain": g} (inference-only robustness tests). `install()` wraps the engine's `load_lead` and
   `preprocess_for`; configs without these keys take the original code path unchanged (same data ids, same arrays).
2. Read-only re-scoring of saved per-fold checkpoints on transformed inputs (lead mismatch, polarity, gain), always
   out of fold: the fold-k model scores only the patients held out in fold k.
3. The causal validity switch: template model where its template is valid at prediction time, template-free model
   otherwise.
"""
import numpy as np

from . import p4engine
from .common import ROOT, load_config, load_json

_ORIG_LOAD_LEAD = p4engine.load_lead
_ORIG_PREPROCESS_FOR = p4engine.preprocess_for


def load_lead_channel(record, cfg=None, data_cfg=None):
    """Optional data.transform = {"gain": g}: the raw mV signal is multiplied by g before repair and filtering
    (g = -1 inverts polarity; 0.5 / 2 emulate an amplitude-calibration error). Filtering is linear, so this equals
    transforming the filtered signal; template admission is unchanged by construction."""
    x, samples, symbols = _load_channel(record, cfg, data_cfg)
    tr = (cfg or {}).get('transform')
    if tr:
        x = x * float(tr['gain'])
    return x, samples, symbols


def _load_channel(record, cfg=None, data_cfg=None):
    channel = (cfg or {}).get('channel')
    if channel in (None, 'MLII'):
        return _ORIG_LOAD_LEAD(record, cfg, data_cfg)
    import wfdb
    cfg = cfg or load_config('preprocess')
    data_cfg = data_cfg or load_config('data')
    path = str(ROOT / data_cfg['raw_dir'] / record)
    rec = wfdb.rdrecord(path)
    if rec.fs != cfg['fs']:
        raise ValueError(f'{record}: fs {rec.fs} != {cfg["fs"]}')
    if channel == 'second':
        idx = [i for i, n in enumerate(rec.sig_name) if n != 'MLII']
        if len(idx) != 1:
            raise ValueError(f'{record}: expected exactly one non-MLII channel, got {rec.sig_name}')
        ch = idx[0]
    else:
        if channel not in rec.sig_name:
            raise ValueError(f'{record}: channel {channel} missing ({rec.sig_name})')
        ch = rec.sig_name.index(channel)
    if rec.units[ch] != 'mV':
        raise ValueError(f'{record}: unexpected units {rec.units[ch]}')
    ann = wfdb.rdann(path, 'atr')
    return rec.p_signal[:, ch].astype(np.float64), np.asarray(ann.sample, dtype=np.int64), list(ann.symbol)


def preprocess_for_channel(d):
    pre = _ORIG_PREPROCESS_FOR(d)
    for key in ('channel', 'transform'):
        if key in d:
            pre[key] = d[key]
    return pre


def install():
    """Activate the opt-in Phase-7 options inside the engine module (this process only)."""
    p4engine.load_lead = load_lead_channel
    p4engine.preprocess_for = preprocess_for_channel
    p4engine.block_names = _block_names
    p4engine.side_block = _side_block
    p4engine.is_timing_name = _is_timing_name
    p4engine.P4Inputs = P7Inputs


# ----------------------------------------------------------------------------- rr_ref (P7-D1, Amendment 1)
RRREF_NAMES = ['rrref_pre_over_ref', 'rrref_since_ref']
RRREF = {'base_beats': 32, 'premature_ratio': 0.85, 'min_beats': 4, 'release_after': 64, 'release_keep': 8, 'default_rr_s': 0.8}
_ORIG_BLOCK_NAMES, _ORIG_SIDE_BLOCK, _ORIG_IS_TIMING = p4engine.block_names, p4engine.side_block, p4engine.is_timing_name


def rr_ref(beat_samples, fs, cfg=RRREF):
    """(n, 2) for the beats of ONE record in time order; row i uses beat times <= i only.
    Reference baseline = median of the last `base_beats` reference intervals; an interval is a reference interval when
    it is >= premature_ratio x the reference baseline in force when it occurs (abruptly premature runs cannot pull the
    baseline down; gradual rate changes can). After `release_after` consecutive non-reference intervals the history is
    replaced by the last `release_keep` intervals."""
    from collections import deque
    s = np.asarray(beat_samples, dtype=np.int64)
    n = len(s)
    rr = np.r_[np.nan, np.diff(s) / fs] if n else np.zeros(0)
    hist, recent = deque(maxlen=cfg['base_beats']), deque(maxlen=cfg['release_keep'])
    out = np.zeros((n, 2), dtype=np.float32)
    since = 0
    for i in range(n):
        base = float(np.median(hist)) if hist else cfg['default_rr_s']
        cur = rr[i]
        finite = np.isfinite(cur)
        ratio = cur / base if finite else 1.0
        out[i, 0] = ratio
        if finite:
            recent.append(cur)
            if len(hist) < cfg['min_beats'] or ratio >= cfg['premature_ratio']:
                hist.append(cur)
                since = 0
            else:
                since += 1
                if since >= cfg['release_after']:
                    hist.clear()
                    hist.extend(recent)
                    since = 0
        out[i, 1] = min(since, cfg['release_after']) / cfg['release_after']
    return out


def rr_ref_block(d, fs):
    """rr_ref for every beat of a data dict (complete records in time order, as stored by the engine)."""
    out = np.zeros((len(d['sample']), 2), dtype=np.float32)
    rec = np.asarray(d['record'])
    for r in dict.fromkeys(rec.tolist()):  # preserves order of first appearance
        m = np.flatnonzero(rec == r)
        assert np.all(np.diff(np.asarray(d['sample'])[m]) > 0), f'record {r}: beats not in time order'
        out[m] = rr_ref(np.asarray(d['sample'])[m], fs)
    return out


def _block_names(block, use_post):
    return list(RRREF_NAMES) if block == 'rr_ref' else _ORIG_BLOCK_NAMES(block, use_post)


def _side_block(d, block, pre):
    return rr_ref_block(d, pre['fs']) if block == 'rr_ref' else _ORIG_SIDE_BLOCK(d, block, pre)


def _is_timing_name(n):
    return n in RRREF_NAMES or _ORIG_IS_TIMING(n)


def channel_names(records, channel):
    import wfdb
    data_cfg = load_config('data')
    out = {}
    for r in records:
        names = wfdb.rdheader(str(ROOT / data_cfg['raw_dir'] / r)).sig_name
        out[r] = 'MLII' if channel in (None, 'MLII') else ([n for n in names if n != 'MLII'][0] if channel == 'second' else channel)
    return out


# ----------------------------------------------------------------------------- out-of-fold re-scoring
def fold_model(run_dir, seed, fold):
    """Rebuild the fold-k CNN and its training-fitted input standardisation from saved files only."""
    import torch
    from .cnn import BeatCNN
    meta = load_json(run_dir / 'checkpoints' / f's{seed}_fold{fold}.json')
    cfg = meta['config']
    inp = p4engine.P4Inputs.__new__(p4engine.P4Inputs)
    inp.blocks, inp.channels = cfg['inputs']['side_blocks'], cfg['inputs']['channels']
    inp.names, inp.columns, inp.use_waveform = meta['input_names'], list(range(len(meta['input_names']))), bool(inp.channels)
    inp.mean, inp.std = np.asarray(meta['side_mean'], np.float32), np.asarray(meta['side_std'], np.float32)
    model = BeatCNN(n_side=len(meta['input_names']), n_classes=5, **meta['architecture'])
    model.load_state_dict(torch.load(run_dir / 'checkpoints' / f's{seed}_fold{fold}.pt', map_location='cpu', weights_only=True))
    model.eval()
    return model, inp, meta


def rescore_oof(run_dir, seed, data, pre):
    """Out-of-fold softmax scores of a saved run's fold models on `data` (any input transform of the same beats)."""
    import torch
    folds = p4engine.folds()
    scores = np.zeros((len(data['y']), 5))
    for k, held in enumerate(folds):
        te = np.isin(data['subject'], held)
        model, inp, meta = fold_model(run_dir, seed, k + 1)
        assert sorted(meta['held_out']) == sorted(held)
        inp.pre = pre
        ho = {kk: v[te] for kk, v in data.items()}
        beats, side = inp.tensors(ho)
        with torch.no_grad():
            out = []
            for i in range(0, len(beats), 4096):
                out.append(torch.softmax(model(beats[i:i + 4096], side[i:i + 4096]), 1))
        scores[te] = torch.cat(out).numpy()
    return scores


def switch_scores(template_scores, fallback_scores, template_valid):
    """Causal validity switch. template_valid[i] depends only on beats before i (template_v3 computes validity from
    the history before beat i is processed), so the rule uses only information available at prediction time."""
    v = np.asarray(template_valid, dtype=bool)[:, None]
    return np.where(v, template_scores, fallback_scores)


# ----------------------------------------------------------------------------- side-feature-only models (round 2, P7-RR)
_ORIG_P4INPUTS = p4engine.P4Inputs


class P7Inputs(_ORIG_P4INPUTS):
    """P4Inputs plus one opt-in case: `channels: []` gives a side-feature-only model. The beat tensor is a constant
    zero placeholder, the CNN's waveform branch is not built (use_waveform=False) and no waveform-derived value
    reaches the model. With one or more channels the original class behaves exactly as before."""

    def __init__(self, train, pre, inputs_cfg):
        super().__init__(train, pre, inputs_cfg)
        self.use_waveform = bool(self.channels)

    def tensors(self, d, timing_perm=None, waveform_perm=None):
        if self.channels:
            return super().tensors(d, timing_perm, waveform_perm)
        import torch
        side = (self._side(d) - self.mean) / self.std
        timing_idx = [i for i, n in enumerate(self.names) if p4engine.is_timing_name(n)]
        wave_idx = [i for i, n in enumerate(self.names) if not p4engine.is_timing_name(n)]
        if timing_perm is not None:
            side[:, timing_idx] = side[timing_perm][:, timing_idx]
        if waveform_perm is not None and wave_idx:
            side[:, wave_idx] = side[waveform_perm][:, wave_idx]
        f = lambda a: torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32))  # noqa: E731
        return f(np.zeros((len(side), 1))), f(side)
