"""Phase 8 training CLI: the unchanged Phase-4 engine on the isolated phase8/ root, with the Phase-7 hooks plus one
opt-in Phase-8 data option (round C4, phase8/PREREGISTRATION.md):

  data.noise_mix = {"kinds": ["BW", "MAINS", "EMG"], "block_s": 60}
      the raw mV signal of every development record gets synthetic noise in every second 60-s block (kind cycling
      BW -> MAINS -> EMG, 1-s raised-cosine ramps); labels, beat set and order are unchanged. Noise seeds (5000+)
      differ from the evaluation stress seeds (1000+), and MOTION / LEADOFF are never used for training.

    .venv-ml\\Scripts\\python.exe scripts\\phase8_train.py build P8-C4
    .venv-gpu\\Scripts\\python.exe scripts\\phase8_train.py run P8-C4 --seed 42
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ['ECG_EXP_ROOT'] = str(ROOT / 'phase8')
sys.path.insert(0, str(Path(__file__).resolve().parent))

import phase4  # noqa: E402
import numpy as np  # noqa: E402
from ecgml import p4engine, p7, p8qrs  # noqa: E402

p7.install()
_LOAD, _PRE = p4engine.load_lead, p4engine.preprocess_for


def noise_mix(x, record, spec, fs=360):
    out = np.asarray(x, dtype=np.float64).copy()
    blk = int(spec['block_s'] * fs)
    ramp = int(fs)
    mask = np.zeros(len(out))
    kind_of = np.zeros(len(out), dtype=int) - 1
    for j, s0 in enumerate(range(0, len(out), blk)):
        if j % 2 == 1:
            mask[s0:s0 + blk] = 1.0
            kind_of[s0:s0 + blk] = (j // 2) % len(spec['kinds'])
    win = np.convolve(mask, np.hanning(2 * ramp) / np.hanning(2 * ramp).sum(), mode='same')  # smooth on/off ramps
    for k, kind in enumerate(spec['kinds']):
        noise = p8qrs.add_noise(x, kind, seed=5000 + 97 * int(record) + k) - np.asarray(x, dtype=np.float64)
        sel = np.convolve((kind_of == k).astype(float), np.hanning(2 * ramp) / np.hanning(2 * ramp).sum(), mode='same')
        out += noise * np.minimum(sel, win)
    return out


def load_lead_p8(record, cfg=None, data_cfg=None):
    x, samples, symbols = _LOAD(record, cfg, data_cfg)
    spec = (cfg or {}).get('noise_mix')
    if spec:
        x = noise_mix(x, record, spec)
    return x, samples, symbols


def preprocess_for_p8(d):
    pre = _PRE(d)
    if 'noise_mix' in d:
        pre['noise_mix'] = d['noise_mix']
    return pre


p4engine.load_lead = load_lead_p8
p4engine.preprocess_for = preprocess_for_p8

if __name__ == '__main__':
    phase4.main()
