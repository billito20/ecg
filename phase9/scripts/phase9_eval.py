"""Phase 9 step 2: run the FROZEN Phase-7 FB-RR package on SVDB. No training, tuning, calibration or threshold change.

Writes raw per-record outputs to phase9/results/raw/ (model outputs only; metrics are computed by phase9_metrics.py).
    E:\\ecg\\.venv-ml\\Scripts\\python.exe E:\\ecg\\phase9\\scripts\\phase9_eval.py            # SVDB runs
    E:\\ecg\\.venv-ml\\Scripts\\python.exe E:\\ecg\\phase9\\scripts\\phase9_eval.py devcontrol # Amendment 1.5 (dev data only)
"""
import hashlib
import json
import sys
import time

import numpy as np

from p9common import FS, PHASE9, ROOT, load, records, resample, save_json
from ecgml import p7deploy as D
from ecgml import p8qrs as Q

RAW = PHASE9 / 'results' / 'raw'
RES = PHASE9 / 'results'


def package_hashes():
    m = json.loads((ROOT / 'phase7' / 'final' / 'FB-RR' / 'manifest.json').read_text(encoding='utf-8'))
    out = {rel: hashlib.sha256((ROOT / rel).read_bytes()).hexdigest() for rel in m['checksums']}
    out['phase7/final/FB-RR/manifest.json'] = hashlib.sha256((ROOT / 'phase7/final/FB-RR/manifest.json').read_bytes()).hexdigest()
    return out, all(out[k] == v for k, v in m['checksums'].items())


def run_positions(pred, x, beats):
    d, pre = D.prepare_from_signal(x, beats, FS)
    scores, path, factor = pred.predict(d, pre)
    return scores.astype(np.float32), path == 'template', factor.astype(np.float32), Q.quality_flags(x, beats)


def run_record(pred, rec, lead, cond, seed):
    x, ref, sym, cls, _ = load(rec, lead)
    if cond != 'CLEAN':
        x = Q.add_noise(x, cond, seed=seed)
    lo, hi = 2 * FS, len(x) - int(0.35 * FS)
    scored = (ref >= lo) & (ref <= hi)
    o = {}
    o['ref_sample'], o['ref_symbol'], o['ref_class'], o['scored'], o['n_samples'] = ref, sym, cls, scored, len(x)
    # (B) oracle: reference positions (diagnostic only)
    s, p, f, q = run_positions(pred, x, ref)
    o.update(oracle_scores=s, oracle_template=p, oracle_factor=f, oracle_quality=q)
    # (A) end to end: detector positions
    t0 = time.time()
    det, dec = Q.detect_qrs(x)
    keep = (det >= 0) & (det < len(x))
    det, dec = det[keep], dec[keep]
    o['detect_seconds'] = time.time() - t0
    s, p, f, q = run_positions(pred, x, det) if len(det) >= 2 else (np.zeros((len(det), 5), np.float32), np.zeros(len(det), bool), np.ones(len(det), np.float32), np.zeros(len(det), bool))
    d2a, a2d = Q.match(det, ref)
    o.update(det_sample=det, det_decision=dec, det_scores=s, det_template=p, det_factor=f, det_quality=q, d2a=d2a, a2d=a2d)
    np.savez_compressed(RAW / f'{cond}_ECG{lead + 1}_{rec}.npz', **o)
    return int(scored.sum()), len(det)


def main_svdb():
    RAW.mkdir(parents=True, exist_ok=True)
    before, ok = package_hashes()
    assert ok, 'FB-RR package checksum mismatch before evaluation'
    pred = D.FBRRPredictor()                                     # verifies the manifest checksums again
    sel = json.loads((RES / 'SELECTION_MANIFEST.json').read_text(encoding='utf-8'))['selected']
    plan = [('CLEAN', 0, r) for r in records()] + [('CLEAN', 1, r) for r in records()]
    plan += [(c, 0, r) for c in ('BW', 'EMG') for r in sel]
    log = []
    for k, (cond, lead, rec) in enumerate(plan):
        t0 = time.time()
        seed = 9000 + sel.index(rec) if cond != 'CLEAN' else None
        n, nd = run_record(pred, rec, lead, cond, seed)
        log.append({'cond': cond, 'lead': f'ECG{lead + 1}', 'record': rec, 'scored_ref_beats': n, 'detections': nd, 'noise_seed': seed,
                    'seconds': round(time.time() - t0, 1)})
        print(k + 1, len(plan), log[-1], flush=True)
    after, ok2 = package_hashes()
    assert ok2 and after == before, 'FB-RR package changed during evaluation'
    save_json(RES / 'EVAL_RUN_LOG.json', {'runs': log, 'package_sha256_before': before, 'package_sha256_after': after,
                                          'package_unchanged': after == before, 'model': 'phase7/final/FB-RR (frozen)',
                                          'training_calls': 0, 'resampling': 'scipy.signal.resample_poly(x, 45, 16)'})
    print('package unchanged:', after == before)


def main_devcontrol():
    """Amendment 1.5: development records 360 -> 128 -> 360 Hz through the Phase-8 out-of-fold pipeline. No SVDB."""
    from scipy import signal
    sys.path.insert(0, str(ROOT / 'scripts'))
    import phase8 as P8                                          # read-only import of the Phase-8 driver
    from ecgml import p4engine as E
    seeds = [3, 4, 5]
    st = P8.P.Store()
    fold_of = {p: k for k, fl in enumerate(E.folds()) for p in fl}
    nom, _ = E.load_data('c182a65af0b3')
    refs = {k: D.reference_range(nom['t3_ptp'], nom['t3_valid'], nom['subject'], [p for p in np.unique(nom['subject']) if p not in fl])
            for k, fl in enumerate(E.folds())}
    out = {}
    for rec in P8.dev_records():
        raw, ann, _ = P8.annotated(rec)
        ev = np.flatnonzero(st.record == rec)
        if not len(ev):
            continue
        k = fold_of[st.subject[ev[0]]]
        ai = np.searchsorted(ann, st.sample[ev])
        span = (st.sample[ev[0]], st.sample[ev[-1]])
        for tag, x in (('360', raw), ('128', resample(signal.resample_poly(raw, 16, 45))[:len(raw)])):
            d, _ = D.prepare_from_signal(x, ann, FS, P8.CFG)
            pe = P8.predict(d, k, refs[k], seeds).mean(0)[ai]
            det, _ = Q.detect_qrs(x)
            dd, _ = D.prepare_from_signal(x, det, FS, P8.CFG)
            pd = P8.predict(dd, k, refs[k], seeds).mean(0)
            d2a, a2d = Q.match(det, ann)
            m = a2d[ai]
            in_span = (det >= span[0] - int(0.15 * FS)) & (det <= span[1] + int(0.15 * FS))
            out[f'{rec}_{tag}'] = {'y': st.y[ev], 'expert': pe.argmax(1), 'detected': np.where(m >= 0, pd[np.maximum(m, 0)].argmax(1), -1),
                                   'false_pred': pd[(d2a < 0) & in_span].argmax(1), 'hours': (span[1] - span[0]) / FS / 3600}
        print(rec, len(ev), flush=True)
    np.savez_compressed(RES / 'devcontrol_128hz.npz', **{f'{r}__{k}': v for r, dct in out.items() for k, v in dct.items()})


if __name__ == '__main__':
    main_devcontrol() if sys.argv[1:] == ['devcontrol'] else main_svdb()
