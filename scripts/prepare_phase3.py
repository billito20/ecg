"""Phase 3: build the input variants for the development beats (MIT-BIH train + validation only).

Writes data/beats_phase3/<variant>/development.npz and reports/phase3/data/<variant>.json.
The 'original' variant must reproduce the phase-1 arrays exactly (asserted).
"""
import argparse
import json

import _bootstrap  # noqa: F401
import matplotlib
import numpy as np

matplotlib.use('Agg')
import matplotlib.pyplot as plt

from ecgml.common import REPORTS, load_config, save_json
from ecgml.cv import development_data
from ecgml.phase3 import build_development, phase3_config, template_contamination, variant_path


def plot_templates(data, pre, path, records=('207', '208', '119', '223')):
    t_ms = (np.arange(data['windows_mv'].shape[1]) - pre['window']['pre_samples']) / pre['fs'] * 1000
    from ecgml.features import zscore
    fig, axes = plt.subplots(1, len(records), figsize=(4.2 * len(records), 3.6), sharey=True)
    classes = load_config('labels')['classes']
    for ax, rec in zip(axes, records):
        m = np.flatnonzero(data['record'] == rec)
        if not len(m):
            continue
        i_mid = m[len(m) // 2]
        ax.plot(t_ms, data['template_z'][i_mid], 'k', lw=2, label='running template (earlier beats only)')
        abnormal = m[(data['y'][m] != 0)]
        normal = m[(data['y'][m] == 0)]
        for i, style in ((normal[len(normal) // 2] if len(normal) else None, 'tab:blue'),
                         (abnormal[len(abnormal) // 2] if len(abnormal) else None, 'tab:red')):
            if i is not None:
                ax.plot(t_ms, zscore(data['windows_mv'][i:i + 1])[0], color=style, lw=1,
                        label=f'beat (reference {classes[data["y"][i]]})')
        ax.set_title(f'record {rec}')
        ax.set_xlabel('ms')
        ax.legend(fontsize=7)
    axes[0].set_ylabel('z-score')
    fig.suptitle('Patient-relative template vs individual beats (labels shown only for illustration)')
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--variants', nargs='*')
    args = parser.parse_args()
    p3 = phase3_config()
    classes = load_config('labels')['classes']
    reference = development_data()
    out_dir = REPORTS / 'phase3' / 'data'
    out_dir.mkdir(parents=True, exist_ok=True)
    for name in args.variants or list(p3['variants']):
        data, pre, audit = build_development(name, p3)
        for key in ('record', 'sample', 'y', 'subject'):
            assert np.array_equal(data[key], reference[key]), f'{name}: {key} differs from the original development set'
        if name == 'original':
            assert np.array_equal(data['windows_mv'], reference['windows_mv']), 'original windows not reproduced'
            assert np.array_equal(data['timing'], reference['timing']), 'original timing not reproduced'
            print('original: re-extraction reproduces the phase-1 development arrays exactly')
        path = variant_path(name)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, **data, variant_preprocess=np.array(json.dumps(pre)))
        summary = {'variant': name, 'config': p3['variants'][name], 'preprocess': pre, 'beats': int(len(data['y'])),
                   'window_samples': int(data['windows_mv'].shape[1]),
                   'decision_latency_ms_after_beat': (pre['window']['post_samples'] + pre['filter'].get('delay_compensation_samples', 0))
                   / pre['fs'] * 1000 if not pre['rr']['use_post_rr'] else 'one RR interval (post-RR needs the next beat)'}
        if audit:
            summary['template_audit'] = template_contamination(audit, classes)
            summary['template_audit']['records'] = audit
            plot_templates(data, pre, out_dir / f'{name}_templates.png')
            ta = summary['template_audit']
            print(f"{name}: template accepted {ta['accepted_beats']} beats; abnormal share {ta['abnormal_share']:.4f} "
                  f"{ta['by_reference_class']}")
        save_json(out_dir / f'{name}.json', summary)
        print(f"{name}: {summary['beats']} beats, window {summary['window_samples']} samples, latency {summary['decision_latency_ms_after_beat']}")


if __name__ == '__main__':
    main()
