"""Phase 9: verify the Phase-8 C inference code (unchanged, read from phase8/esp32) against PyTorch on SVDB-derived inputs.
Vectors and the PC build go to phase9/esp32_check/. This is a PC (MSVC x64) check, NOT an ESP32 compilation or run.

    E:\\ecg\\.venv-ml\\Scripts\\python.exe E:\\ecg\\phase9\\scripts\\phase9_cverify.py
"""
import json
import struct
import subprocess

import numpy as np
import torch

from p9common import FS, PHASE9, ROOT
from ecgml import p7deploy as D
from ecgml.p4features import rr_v2
from ecgml.preprocess import rr_timing

OUT = PHASE9 / 'esp32_check'
SRC = ROOT / 'phase8' / 'esp32'


def main():
    OUT.mkdir(exist_ok=True)
    sel = json.loads((PHASE9 / 'results' / 'SELECTION_MANIFEST.json').read_text(encoding='utf-8'))['selected']
    pred = D.FBRRPredictor()
    cfg = pred.m['t2_config']
    rng = np.random.default_rng(0)
    rows = []                                   # (record, d_adapted, pre, row indices)
    for r in sel:
        z = np.load(PHASE9 / 'results' / 'raw' / f'CLEAN_ECG1_{r}.npz')
        from p9common import load
        x = load(r, 0)[0]
        d, pre = D.prepare_from_signal(x, z['det_sample'], FS)
        s = D.adapt_factors(d['record'], d['t3_valid'], d['t3_z'], d['t3_ptp'], pred.ref, 'gain')
        da = D.apply_factors(d, s)
        rows.append((r, da, pre, np.sort(rng.choice(len(d['sample']), 30, replace=False)), z['det_sample']))
    n = sum(len(i) for *_, i, _ in rows)
    with open(OUT / 'vectors_t2.bin', 'wb') as f:
        f.write(struct.pack('<ii', n, 3))
        for net, inp in pred.members['t2']:
            B, S, P = [], [], []
            for r, da, pre, idx, _ in rows:
                inp.pre = pre
                dd = {k: (v[idx] if hasattr(v, '__len__') and len(v) == len(da['sample']) else v) for k, v in da.items()}
                beats, side = inp.tensors(dd)
                with torch.no_grad():
                    P.append(torch.softmax(net(beats, side), 1).numpy().astype(np.float32))
                B.append(beats.numpy().astype(np.float32))
                S.append(inp._side(dd).astype(np.float32))
            f.write(np.concatenate(B).tobytes()); f.write(np.concatenate(S).tobytes()); f.write(np.concatenate(P).tobytes())
    # RR path: detector beat positions of the most ectopic selected record; C computes the 14 features itself
    r, _, pre, _, smp = rows[0]
    smp = np.asarray(smp, np.int64)
    timing = rr_timing(smp, pre).astype(np.float32)
    feats = np.concatenate([np.stack([timing[:, 0], timing[:, 2], timing[:, 3], timing[:, 0] / (timing[:, 2] + 1e-6),
                                      timing[:, 0] / (timing[:, 3] + 1e-6)], 1), rr_v2(smp, FS, cfg['rr_v2'])], 1)
    with open(OUT / 'vectors_rr.bin', 'wb') as f:
        f.write(struct.pack('<ii', len(smp), 3))
        f.write(smp.tobytes())
        f.write(np.nan_to_num(feats, nan=-1.0).astype(np.float32).tobytes())
        for net, inp in pred.members['rr']:
            side = (np.nan_to_num(feats, nan=0.0).astype(np.float32) - inp.mean) / inp.std
            with torch.no_grad():
                f.write(torch.softmax(net(torch.zeros(len(smp), 1), torch.from_numpy(side.astype(np.float32))), 1).numpy().astype(np.float32).tobytes())
    vc = r'C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat'
    build = (f'"{vc}" >nul && cd /d "{OUT}" && cl /nologo /O2 /std:c11 /W3 /D_CRT_SECURE_NO_WARNINGS /I"{SRC}" '
             f'"{SRC / "fbrr_infer.c"}" "{SRC / "fbrr_verify.c"}" /Fe:fbrr_verify_svdb.exe > build.log 2>&1')
    b = subprocess.run(build, shell=True, capture_output=True, text=True)
    if b.returncode:
        print((OUT / 'build.log').read_text(errors='replace')[-3000:])
        raise SystemExit(b.returncode)
    run = subprocess.run([str(OUT / 'fbrr_verify_svdb.exe')], cwd=OUT, capture_output=True, text=True)
    text = (f'SVDB-derived vectors: {n} detected beats (30 from each of the 20 selected records, ECG1, gain-adapted P6-T2 inputs); '
            f'RR path: record {r} ({len(smp)} detected beats). The harness prints a hard-coded "record 209" label; it is '
            f'replaced below by the actual SVDB record.\n' + run.stdout.replace('record 209', f'SVDB record {r}'))
    (OUT / 'verification_svdb_pc_msvc.txt').write_text(text, encoding='utf-8')
    print(text)
    raise SystemExit(run.returncode)


if __name__ == '__main__':
    main()
