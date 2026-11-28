"""ONE-TIME external evaluation on INCART (prepared in Phase 4; NOT executed in Phase 4).

Refuses to run unless:
  * phase4/FROZEN_CANDIDATE.json exists (written by `scripts/phase4_freeze.py` after the development work is finished),
  * every checkpoint listed there matches its recorded SHA-256,
  * the protocol file phase4/reports/PHASE4_EXTERNAL_EVALUATION_PROTOCOL.md matches the recorded SHA-256, and
  * `--execute` is given.
It writes phase4/external/incart_results.json once and refuses a second run.
Nothing here trains, tunes, calibrates, thresholds or selects anything: model, preprocessing, class mapping and decision
rule are all read from the frozen candidate file.
"""
import argparse
import json
import sys
from collections import Counter

import _bootstrap  # noqa: F401
import numpy as np

from ecgml.common import CONFIGS, ROOT, save_json, sha256

FROZEN = ROOT / 'phase4' / 'FROZEN_CANDIDATE.json'
PROTOCOL = ROOT / 'phase4' / 'reports' / 'PHASE4_EXTERNAL_EVALUATION_PROTOCOL.md'
OUT = ROOT / 'phase4' / 'external' / 'incart_results.json'

# Protocol section 2: INCART symbol -> AAMI class. Identical to configs/labels.json plus the two AAMI-standard symbols
# that do not occur in MIT-BIH ('n' supraventricular escape -> N, 'B' bundle branch block, unspecified -> N).
EXTRA_SYMBOLS = {'n': 'N', 'B': 'N'}


def incart_label_map():
    from ecgml.labels import LabelMap
    lm = LabelMap()
    mapping = {s: lm.classes[i] for s, i in lm.symbol_to_index.items()}
    mapping.update(EXTRA_SYMBOLS)
    return lm.classes, mapping


def load_incart_record(path, lead, fs_out):
    """Lead II resampled 257 -> 360 Hz; annotation positions rescaled; negative/out-of-range annotations dropped."""
    import wfdb
    from scipy import signal
    rec = wfdb.rdrecord(str(path), channel_names=[lead])
    ann = wfdb.rdann(str(path), 'atr')
    x = rec.p_signal[:, 0]
    y = signal.resample_poly(x, fs_out, rec.fs)
    s = np.round(np.asarray(ann.sample) * fs_out / rec.fs).astype(np.int64)
    ok = (np.asarray(ann.sample) >= 0) & (s < len(y))
    return y, s[ok], [sym for sym, k in zip(ann.symbol, ok) if k], int((~ok).sum())


def process_record(x, s, sym, record, patient, pre, cand, classes, mapping, excluded):
    """Candidate preprocessing for one record (signal x already at the model rate, beat annotations s/sym).
    Histories (RR baseline, templates) start fresh at every record, exactly as in development."""
    from ecgml.p4engine import _windows
    from ecgml.p4features import rr_v2, template_v2
    from ecgml.patient_relative import running_templates
    from ecgml.preprocess import bandpass, rr_timing
    is_beat = np.array([k in mapping for k in sym], dtype=bool)
    for k in np.asarray(sym)[~is_beat]:
        excluded[f'non_beat:{k}'] += 1
    bs, bsym = np.asarray(s)[is_beat], np.asarray(sym)[is_beat]
    filtered = bandpass(x, pre)
    timing64 = rr_timing(bs, pre)
    delay = int(pre['filter'].get('delay_compensation_samples', 0))
    inside = (bs + delay - pre['window']['pre_samples'] >= 0) & (bs + delay + pre['window']['post_samples'] <= len(filtered))
    windows, _ = _windows(filtered, bs, pre['window']['pre_samples'], pre['window']['post_samples'], delay,
                          np.zeros(len(bs), bool))
    t1, t1p, t1r, _ = running_templates(windows, timing64, cand['template_v1'])
    rr2 = rr_v2(bs, pre['fs'], cand['rr_v2'])
    t2, t2p, t2v, _, t2x = template_v2(windows, rr2, timing64[:, 0], cand['template_v2'])
    timing = timing64.astype(np.float32)
    need = [0, 2, 3] + ([1] if pre['rr']['use_post_rr'] else [])
    keep = inside & np.isfinite(timing[:, need]).all(1) & np.isfinite(windows).all(1)
    excluded['window_or_rr_undefined'] += int((~keep).sum())
    if not pre['rr']['use_post_rr']:
        timing[:, 1] = 0.0
    return {'windows_mv': windows[keep], 'timing': timing[keep], 'template_z': t1[keep], 'template_ptp_mv': t1p[keep],
            'template_ready': t1r[keep], 'rr2': rr2[keep], 't2_z': t2[keep], 't2_ptp': t2p[keep], 't2_valid': t2v[keep],
            't2_extra': t2x[keep], 'y': np.array([classes.index(mapping[k]) for k in bsym[keep]], dtype=np.int64),
            'symbol': bsym[keep], 'sample': bs[keep], 'record': np.full(int(keep.sum()), record),
            'patient': np.full(int(keep.sum()), patient)}


def predict_members(data, members, pre, cand):
    """Softmax scores of every frozen member (final models trained on all development patients)."""
    import torch
    from ecgml.cnn import BeatCNN, ResMSCNN
    from ecgml.p4engine import P4Inputs
    probs = []
    for member in members:
        meta = json.loads((ROOT / member['meta']).read_text(encoding='utf-8'))
        inp = P4Inputs.__new__(P4Inputs)
        inp.pre, inp.blocks, inp.channels = pre, cand['inputs']['side_blocks'], cand['inputs']['channels']
        inp.names, inp.columns, inp.use_waveform = meta['input_names'], list(range(len(meta['input_names']))), True
        inp.mean, inp.std = np.asarray(meta['side_mean'], np.float32), np.asarray(meta['side_std'], np.float32)
        beats, side = inp.tensors(data)
        spec = meta['architecture']
        model = (ResMSCNN(**{k: v for k, v in spec['factory'].items() if k != 'type'}) if 'factory' in spec
                 else BeatCNN(n_side=side.shape[1], n_classes=5, **spec))
        model.load_state_dict(torch.load(ROOT / member['weights'], map_location='cpu', weights_only=True))
        model.eval()
        with torch.no_grad():
            probs.append(torch.softmax(model(beats, side), 1).numpy())
    return probs


def check_frozen():
    if not FROZEN.exists():
        sys.exit(f'{FROZEN} does not exist: the candidate is not frozen. External evaluation is not allowed yet.')
    frozen = json.loads(FROZEN.read_text(encoding='utf-8'))
    for path, digest in frozen['checksums'].items():
        if sha256(ROOT / path) != digest:
            sys.exit(f'Checksum mismatch for {path}: frozen candidate was modified.')
    if sha256(PROTOCOL) != frozen['protocol_sha256']:
        sys.exit('The external evaluation protocol changed after freezing.')
    return frozen


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--execute', action='store_true', help='actually run the one-time external evaluation')
    args = ap.parse_args()
    frozen = check_frozen()
    if not args.execute:
        sys.exit('Frozen candidate verified. Re-run with --execute to perform the ONE-TIME external evaluation.')
    if OUT.exists():
        sys.exit(f'{OUT} exists: the external evaluation has already been performed.')
    from ecgml.metrics import evaluate
    from ecgml.p4engine import preprocess_for
    cfg_inc = json.loads((CONFIGS / 'external' / 'incart.json').read_text(encoding='utf-8'))
    cand = frozen['candidate_config']
    pre = preprocess_for(cand['data'])
    classes, mapping = incart_label_map()
    raw_dir = ROOT / cfg_inc['raw_dir']
    rows, excluded = [], Counter()
    for record in (raw_dir / 'RECORDS').read_text().split():
        header = (raw_dir / f'{record}.hea').read_text()
        patient = header.split('# patient')[1].split()[0] if '# patient' in header else record
        x, s, sym, n_out = load_incart_record(raw_dir / record, cfg_inc['lead'], pre['fs'])
        excluded['annotation_outside_record'] += n_out
        rows.append(process_record(x, s, sym, record, patient, pre, cand, classes, mapping, excluded))
    data = {k: np.concatenate([r[k] for r in rows]) for k in rows[0]}
    probs = predict_members(data, frozen['members'], pre, cand)
    pred = np.mean(probs, axis=0).argmax(1)
    y, patients = data['y'], data['patient']
    not_nb = ~np.isin(data['symbol'], list(EXTRA_SYMBOLS))
    result = {'protocol_sha256': frozen['protocol_sha256'], 'candidate': frozen['candidate_id'], 'excluded': dict(excluded),
              'beats_evaluated': int(len(y)), 'patients': len(set(patients)),
              'pooled': evaluate(y, pred, classes),  # primary analysis (protocol section 7)
              'supplementary_excluding_n_B': evaluate(y[not_nb], pred[not_nb], classes),
              'extra_symbols_n_B': {k: int((data['symbol'] == k).sum()) for k in EXTRA_SYMBOLS},
              's_scorecard': {'S_to_N': int(((pred == 0) & (y == 1)).sum()), 'N_to_S_rate': float((pred[y == 0] == 1).mean()),
                              'N_false_positive_rate': float((pred[y == 0] != 0).mean())},
              'per_patient': {p: evaluate(y[patients == p], pred[patients == p], classes)
                              for p in sorted(set(patients), key=int)}}
    rng = np.random.default_rng(0)  # patient-level bootstrap, 1000 resamples (protocol section 8)
    plist = np.array(sorted(set(patients), key=int))
    idx_by_p = {p: np.flatnonzero(patients == p) for p in plist}
    boot = {'macro_f1_supported': [], 'balanced_accuracy_supported': [], 'S_recall': [], 'V_recall': []}
    for _ in range(1000):
        sel = np.concatenate([idx_by_p[p] for p in rng.choice(plist, size=len(plist), replace=True)])
        e = evaluate(y[sel], pred[sel], classes)
        boot['macro_f1_supported'].append(e['macro_f1_supported_classes'])
        boot['balanced_accuracy_supported'].append(e['balanced_accuracy_supported_classes'])
        boot['S_recall'].append(e['per_class']['S']['recall'])
        boot['V_recall'].append(e['per_class']['V']['recall'])
    result['patient_bootstrap_95ci'] = {k: [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))] for k, v in boot.items()}
    save_json(OUT, result)
    print(f'External evaluation written to {OUT}')


if __name__ == '__main__':
    main()
