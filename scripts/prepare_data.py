"""Stage 2: patient-level split (before beat extraction), then preprocessing and beat segmentation."""
from collections import Counter

import _bootstrap  # noqa: F401
import matplotlib
import numpy as np

matplotlib.use('Agg')
import matplotlib.pyplot as plt

from ecgml.common import DATA, REPORTS, load_config, load_json, save_json
from ecgml.labels import LabelMap
from ecgml.preprocess import TIMING_NAMES, process_record
from ecgml.split import make_split


def plot_record_example(result, record, cfg, path):
    fs = cfg['fs']
    lo, hi = 10 * fs, 16 * fs
    t = np.arange(lo, hi) / fs
    fig, axes = plt.subplots(2, 1, figsize=(12, 5), sharex=True)
    axes[0].plot(t, result['raw'][lo:hi], lw=0.8, color='0.3')
    axes[0].set_title(f'MIT-BIH record {record}, lead MLII: original signal')
    axes[0].set_ylabel('mV')
    axes[1].plot(t, result['filtered'][lo:hi], lw=0.8, color='tab:blue')
    in_view = (result['sample'] >= lo) & (result['sample'] < hi)
    s = result['sample'][in_view]
    axes[1].scatter(s / fs, result['filtered'][s], color='tab:red', s=16, zorder=3, label='reference beat location')
    axes[1].set_title('Zero-phase 0.5-40 Hz Butterworth band-pass (order 2)')
    axes[1].set_ylabel('mV')
    axes[1].set_xlabel('time (s)')
    axes[1].legend(loc='upper right')
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_class_beats(data, classes, cfg, path, per_class=20, seed=0):
    rng = np.random.default_rng(seed)
    pre = cfg['window']['pre_samples']
    t_ms = (np.arange(data['windows_mv'].shape[1]) - pre) / cfg['fs'] * 1000
    fig, axes = plt.subplots(1, len(classes), figsize=(16, 3.4), sharey=True)
    for k, (ax, name) in enumerate(zip(axes, classes)):
        idx = np.flatnonzero(data['y'] == k)
        ax.set_title(f'{name} (n={len(idx)})')
        ax.axvline(0, color='0.8', lw=0.8)
        for i in rng.choice(idx, size=min(per_class, len(idx)), replace=False) if len(idx) else []:
            ax.plot(t_ms, data['windows_mv'][i], lw=0.6, alpha=0.6)
        ax.set_xlabel('ms from reference beat')
    axes[0].set_ylabel('filtered mV')
    fig.suptitle('Segmented training beats by AAMI class (random examples, before per-beat z-score)')
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main():
    cfg = load_config('preprocess')
    labels = LabelMap()
    audit = load_json(REPORTS / 'data' / 'data_audit.json')['records']
    manifest = make_split(audit)
    save_json(DATA / 'splits' / 'split_manifest.json', manifest)
    print('Split (patient-level, asserted disjoint):')
    for name, part in manifest['partitions'].items():
        print(f"  {name}: {len(part['subjects'])} subjects, {len(part['records'])} records {part['records']}")

    figures = REPORTS / 'figures'
    figures.mkdir(parents=True, exist_ok=True)
    threshold = load_config('labels')['insufficient_support_threshold']
    summary = {'classes': labels.classes, 'insufficient_support_threshold': threshold, 'partitions': {}}
    for name, part in manifest['partitions'].items():
        chunks, exclusions, per_record = [], Counter(), {}
        for record in part['records']:
            result = process_record(record, labels, cfg)
            chunks.append(result)
            exclusions.update(result['exclusions'])
            per_record[record] = {'beats': int(len(result['y'])), 'exclusions': result['exclusions'],
                                  'support': dict(zip(labels.classes, np.bincount(result['y'], minlength=5).tolist()))}
            if name == 'train' and record == part['records'][0]:
                plot_record_example(result, record, cfg, figures / f'preprocessing_example_{record}.png')
        data = {key: np.concatenate([c[key] for c in chunks]) for key in ('windows_mv', 'timing', 'y', 'sample', 'symbol', 'record')}
        assert np.isfinite(data['windows_mv']).all() and np.isfinite(data['timing'][:, [0, 2, 3]]).all()
        (DATA / 'beats').mkdir(parents=True, exist_ok=True)
        np.savez_compressed(DATA / 'beats' / f'{name}.npz', **data, timing_names=np.array(TIMING_NAMES))
        support = dict(zip(labels.classes, np.bincount(data['y'], minlength=5).tolist()))
        summary['partitions'][name] = {
            'subjects': len(part['subjects']), 'records': len(part['records']), 'beats': int(len(data['y'])),
            'support': support,
            'records_with_class': {c: sum(1 for r in per_record.values() if r['support'][c] > 0) for c in labels.classes},
            'insufficient_support_classes': [c for c, n in support.items() if n < threshold],
            'exclusions': dict(sorted(exclusions.items())),
            'per_record': per_record,
        }
        if name == 'train':
            plot_class_beats(data, labels.classes, cfg, figures / 'segmented_beats_by_class_train.png')
        print(f"  {name}: {len(data['y'])} beats, support {support}, excluded {dict(exclusions)}")
    summary['excluded_records'] = manifest['excluded_records']
    save_json(REPORTS / 'data' / 'partition_summary.json', summary)
    save_json(REPORTS / 'data' / 'preprocessing_settings.json', cfg)


if __name__ == '__main__':
    main()
