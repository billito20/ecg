"""Train both model families with development data, then evaluate the selected release."""

import argparse
from pathlib import Path
import platform
from time import perf_counter

import _bootstrap  # noqa: F401
import joblib
import numpy as np
from sklearn.metrics import f1_score
from threadpoolctl import threadpool_limits
import torch

from ecgml.common import ROOT, load_json, save_json, sha256
from ecgml.cnn import pick_device
from ecgml.phase10.alerts import PVC_ALERT_PROB
from ecgml.phase10.evaluation import score, summarize
from ecgml.phase10.features import Inputs
from ecgml.phase10.models import (
    FAMILIES, TASKS, SEED, beat_decisions, benchmark, fit_cnn, fit_svm, load_model, pvc_threshold,
)
from ecgml.phase10.prepare import prepare
from ecgml.phase10.reference import LTAF_ROOT, LTAF_SPLIT, load_reference, mitdb_split

RELEASE = ROOT / 'phase10' / 'models'
RESULTS = ROOT / 'phase10' / 'results'


def recordings(part):
    provenance = load_json(LTAF_ROOT / ('test.json' if part == 'test' else 'development.json'))
    if len(set().union(*LTAF_SPLIT.values())) != sum(map(len, LTAF_SPLIT.values())):
        raise ValueError('LTAFDB records overlap between partitions')
    for dataset, playlist in (('mitdb', mitdb_split()[part]), ('ltafdb', LTAF_SPLIT[part])):
        for record in playlist:
            if dataset == 'ltafdb':
                for name, checksum in provenance[record]['sha256'].items():
                    if sha256(LTAF_ROOT / name) != checksum:
                        raise ValueError(f'LTAFDB cache checksum mismatch: {name}')
            yield dataset, record


def partition(part):
    output = []
    for dataset, rec in recordings(part):
        data = prepare(load_reference(dataset, rec))
        print(f'{part} {dataset}/{rec}: {len(data.beat_input.side)} beats, '
              f'{len(data.rhythm_input.side)} rhythm windows', flush=True)
        output.append(data)
    return output


def labeled(records, task):
    parts, targets = [], []
    for data in records:
        if task == 'beat':
            inputs, labels = data.beat_input, data.beat_labels[data.beat_indices]
        else:
            inputs, labels = data.rhythm_input, data.rhythm_labels[data.rhythm_indices]
        valid = labels >= 0
        parts.append(inputs.take(valid))
        targets.append(labels[valid])
    labels = np.concatenate(targets)
    if not np.all(np.bincount(labels, minlength=3) > 0):
        raise ValueError(f'{task} is missing a reference class in the partition')
    return Inputs(np.concatenate([e.series for e in parts]), np.concatenate([e.side for e in parts])), labels


def subsets(records):
    return {'pooled': records, **{dataset: [row for row in records if row.task.reference.dataset == dataset]
                                 for dataset in ('mitdb', 'ltafdb')}}


def metrics(records, models, threshold, pvc_alert_prob=PVC_ALERT_PROB['cnn']):
    scored = [score(data, models, threshold, pvc_alert_prob) for data in records]
    return {name: summarize(rows) for name, rows in subsets(scored).items()}


def train(out, results, device_name, epochs):
    device = pick_device(device_name)
    development, validation = partition('train'), partition('validation')
    out.mkdir(parents=True, exist_ok=True)
    families = {family: {'tasks': {}} for family in FAMILIES}
    counts = {}
    ablation = None
    for task in TASKS:
        x, y = labeled(development, task)
        vx, vy = labeled(validation, task)
        counts[task] = {'train': np.bincount(y, minlength=3), 'validation': np.bincount(vy, minlength=3)}
        for family in FAMILIES:
            print(f'Training {task} {family} on {len(y)} eligible examples', flush=True)
            started = perf_counter()
            history = []
            if family == 'svm':
                model = fit_svm(task, x, y)
                name = f'{task}_svm.joblib'
                joblib.dump(model, out / name, compress=3)
            else:
                model, history = fit_cnn(x, y, vx, vy, device, epochs)
                name = f'{task}_cnn.pt'
                model.save(out / name)
            config = families[family]
            config['tasks'][task] = {'filename': name, 'sha256': sha256(out / name),
                                      'fit_seconds': perf_counter() - started, 'history': history}
            if task == 'beat':
                scores = model.scores(vx)
                threshold = pvc_threshold(vy, scores)
                config['pvc_threshold'] = threshold
                if family == 'svm':
                    side = fit_svm(task, x, y, use_db4=False).scores(vx)
                    ablation = {}
                    for key, values, floor in (('db4_and_timing', scores, threshold),
                                                ('without_wavelet_coefficients', side, pvc_threshold(vy, side))):
                        labels = beat_decisions(values, floor)
                        ablation[key] = {'pvc_f1': float(f1_score(vy == 1, labels == 1)),
                                         'three_beat_class_macro_f1': float(f1_score(vy, labels, average='macro'))}
            config['tasks'][task]['compute'] = benchmark(load_model(out, family, task), vx, out / name)

    for family in FAMILIES:
        config = families[family]
        models = {task: load_model(out, family, task) for task in TASKS}
        val = metrics(validation, models, config['pvc_threshold'])
        config['validation_target_mean_f1'] = np.mean([val['pooled'][k]['f1'] for k in ('PVC', 'AFib', 'NSR')])
        save_json(results / f'validation_{family}.json', val)
        print(f'{family} validation target mean F1 {config["validation_target_mean_f1"]:.4f}', flush=True)
    selected = max(FAMILIES, key=lambda f: families[f]['validation_target_mean_f1'])
    save_json(out / 'selection.json', {
        'selected': selected, 'selection': 'highest validation mean F1 for NSR, PVC and AFib',
        'seed': SEED, 'families': families, 'class_counts': counts, 'db4_ablation': ablation,
        'mitdb_split': mitdb_split(), 'ltafdb_split': LTAF_SPLIT, 'training_device': str(device),
        'platform': platform.platform(), 'torch_version': torch.__version__,
    })
    print(f'Validation-selected model {selected}. Saved to {out}', flush=True)


def test(out, results, reproduce):
    release = load_json(out / 'selection.json')
    destination = results / 'held_out.json'
    released_hash = sha256(out / 'selection.json')
    if destination.exists():
        if not reproduce or load_json(destination)['selection_sha256'] != released_hash:
            raise SystemExit('Held-out results already exist. Use --reproduce to verify the same frozen release.')
    holdout = partition('test')
    result = {'selected': release['selected'], 'selection_sha256': released_hash, 'families': {}}
    for family in FAMILIES:
        selection = release['families'][family]
        for config in selection['tasks'].values():
            if sha256(out / config['filename']) != config['sha256']:
                raise ValueError(f'Model differs from the selected release: {config["filename"]}')
        models = {task: load_model(out, family, task) for task in TASKS}
        result['families'][family] = metrics(holdout, models, selection['pvc_threshold'])
    save_json(destination, result)
    print(f'Held-out metrics saved to {destination}', flush=True)


def validate(out, results):
    release = load_json(out / 'selection.json')
    records = partition('validation')
    for family in FAMILIES:
        config = release['families'][family]
        models = {task: load_model(out, family, task) for task in TASKS}
        val = metrics(records, models, config['pvc_threshold'])
        save_json(results / f'validation_{family}.json', val)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('train', 'validate', 'test'))
    parser.add_argument('--models', type=Path, default=RELEASE)
    parser.add_argument('--results', type=Path, default=RESULTS)
    parser.add_argument('--device', default='auto')
    parser.add_argument('--epochs', type=int, default=18)
    parser.add_argument('--reproduce', action='store_true')
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error('--epochs must be positive')
    torch.set_num_threads(1)
    with threadpool_limits(4):
        if args.stage == 'train':
            if (args.results / 'held_out.json').exists():
                parser.error('This results directory already holds a test release. Use a different run directory.')
            train(args.models, args.results, args.device, args.epochs)
        elif args.stage == 'test':
            test(args.models, args.results, args.reproduce)
        else:
            validate(args.models, args.results)


if __name__ == '__main__':
    main()
