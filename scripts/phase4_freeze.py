"""Freeze a Phase-4 candidate for the one-time external evaluation (does NOT read INCART).

  python scripts/phase4_freeze.py train  E201      # final models on ALL development patients (pre-registered seeds)
  python scripts/phase4_freeze.py verify E201      # fresh-process reload reproduces predictions (gate 8)
  python scripts/phase4_freeze.py freeze E201      # write phase4/FROZEN_CANDIDATE.json (checksums + protocol hash)

Final models use exactly the candidate's configuration (same epochs, seeds, preprocessing); nothing is tuned here.
"""
import argparse
import json
import subprocess
import sys

import _bootstrap  # noqa: F401
import numpy as np

from ecgml.common import ROOT, load_json, save_json, sha256
from ecgml.p4engine import CLASSES, P4, P4Inputs, build_data, load_data, load_experiment

FINAL = P4 / 'final'
PROTOCOL = P4 / 'reports' / 'PHASE4_EXTERNAL_EVALUATION_PROTOCOL.md'


def train(exp_id):
    import copy
    import torch
    from ecgml.common import load_config
    from ecgml.features import class_weights
    from ecgml.training import cnn_scores, fit_cnn
    cfg = load_experiment(exp_id)
    if cfg['model']['type'] != 'cnn' or cfg['inputs'].get('legacy_phase3') or cfg['model'].get('arch', 'compact') != 'compact':
        sys.exit('freeze currently supports compact-CNN Phase-4 candidates built with P4Inputs')
    data, pre = load_data(build_data(cfg))
    out = FINAL / exp_id
    out.mkdir(parents=True, exist_ok=True)
    w = class_weights(data['y'].astype(int), 5, cfg['training']['class_weight_cap'])
    ccfg = copy.deepcopy(load_config('cnn'))
    ccfg['threads'], ccfg['device'] = cfg['training']['threads'], cfg['training']['device']
    for key in ('learning_rate', 'weight_decay', 'batch_size'):
        ccfg[key] = cfg['training'][key]
    idx = np.arange(0, len(data['y']), 25)  # fixed reference subset for the reload check
    ref = {k: v[idx] for k, v in data.items()}
    for seed in cfg['seeds']:
        inputs = P4Inputs(data, pre, cfg['inputs'])
        fit = fit_cnn(data, ccfg, pre, CLASSES, w, mode='waveform+rr', max_epochs=cfg['training']['epochs'], seed=seed,
                      log=lambda m: print(m, flush=True), inputs=inputs, focal_gamma=cfg['training'].get('focal_gamma', 0.0))
        torch.save(fit['model'].state_dict(), out / f's{seed}.pt')
        save_json(out / f's{seed}.json', {'experiment': exp_id, 'seed': seed, 'config': cfg, 'architecture': fit['arch'],
                                          'input_names': inputs.names, 'side_mean': inputs.mean.tolist(),
                                          'side_std': inputs.std.tolist(), 'device': fit['device'],
                                          'trained_on': 'all 22 MIT-BIH development patients (train + validation partitions)'})
        np.save(out / f's{seed}_reference_scores.npy', cnn_scores(fit, ref))
    np.save(out / 'reference_index.npy', idx)
    print(f'final models written to {out}')


def predict_fresh(exp_id, seed):
    """Run in a separate process: rebuild the model from files only and score the reference subset."""
    import torch
    from ecgml.cnn import BeatCNN
    meta = load_json(FINAL / exp_id / f's{seed}.json')
    cfg = meta['config']
    data, pre = load_data(build_data(cfg))
    idx = np.load(FINAL / exp_id / 'reference_index.npy')
    d = {k: v[idx] for k, v in data.items()}
    inp = P4Inputs.__new__(P4Inputs)
    inp.pre, inp.blocks, inp.channels = pre, cfg['inputs']['side_blocks'], cfg['inputs']['channels']
    inp.names, inp.columns, inp.use_waveform = meta['input_names'], list(range(len(meta['input_names']))), True
    inp.mean, inp.std = np.asarray(meta['side_mean'], np.float32), np.asarray(meta['side_std'], np.float32)
    beats, side = inp.tensors(d)
    model = BeatCNN(n_side=side.shape[1], n_classes=5, **meta['architecture'])
    model.load_state_dict(torch.load(FINAL / exp_id / f's{seed}.pt', map_location='cpu', weights_only=True))
    model.eval()
    with torch.no_grad():
        return torch.softmax(model(beats, side), 1).numpy()


def verify(exp_id):
    cfg = load_experiment(exp_id)
    report = {}
    for seed in cfg['seeds']:
        code = (f"import sys; sys.path.insert(0, r'{ROOT / 'scripts'}'); import _bootstrap, numpy as np; "
                f"from phase4_freeze import predict_fresh; np.save(sys.argv[1], predict_fresh('{exp_id}', {seed}))")
        tmp = FINAL / exp_id / f's{seed}_fresh_scores.npy'
        r = subprocess.run([sys.executable, '-c', code, str(tmp)], capture_output=True, text=True)
        if r.returncode:
            sys.exit(r.stderr)
        a, b = np.load(tmp), np.load(FINAL / exp_id / f's{seed}_reference_scores.npy')
        report[f's{seed}'] = {'max_abs_diff': float(np.abs(a - b).max()), 'argmax_agreement': float((a.argmax(1) == b.argmax(1)).mean())}
    report['passed'] = all(v['argmax_agreement'] == 1.0 and v['max_abs_diff'] < 1e-5 for v in report.values())
    save_json(FINAL / exp_id / 'reload_verification.json', report)
    print(report)
    return report['passed']


def freeze(exp_id):
    cfg = load_experiment(exp_id)
    if not load_json(FINAL / exp_id / 'reload_verification.json')['passed']:
        sys.exit('reload verification has not passed')
    if not PROTOCOL.exists():
        sys.exit(f'{PROTOCOL} missing')
    members, checks = [], {}
    for seed in cfg['seeds']:
        for ext in ('pt', 'json'):
            rel = str((FINAL / exp_id / f's{seed}.{ext}').relative_to(ROOT)).replace('\\', '/')
            checks[rel] = sha256(ROOT / rel)
        members.append({'seed': seed, 'weights': f'phase4/final/{exp_id}/s{seed}.pt', 'meta': f'phase4/final/{exp_id}/s{seed}.json'})
    for rel in ('scripts/phase4_external_eval.py', 'configs/external/incart.json', 'configs/labels.json', 'configs/preprocess.json'):
        checks[rel] = sha256(ROOT / rel)
    frozen = {'candidate_id': exp_id, 'candidate_config': cfg, 'members': members, 'decision_rule': 'argmax of the mean of the seed members\' softmax scores',
              'checksums': checks, 'protocol_sha256': sha256(PROTOCOL), 'frozen_by': 'scripts/phase4_freeze.py'}
    (P4 / 'FROZEN_CANDIDATE.json').write_text(json.dumps(frozen, indent=2), encoding='utf-8')
    print('frozen:', P4 / 'FROZEN_CANDIDATE.json')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('command', choices=['train', 'verify', 'freeze'])
    ap.add_argument('experiment')
    a = ap.parse_args()
    {'train': train, 'verify': verify, 'freeze': freeze}[a.command](a.experiment)
