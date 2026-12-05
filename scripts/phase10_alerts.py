"""Score the revised Phase 10 alert policy against the first-report policy on the same frozen models.

dev   train and validation records only, for development.
test  the held-out records, once, after phase10/ALERT_POLICY_PREREGISTRATION.md is written.
"""

import argparse

import _bootstrap  # noqa: F401
import numpy as np
from threadpoolctl import threadpool_limits
import torch

from ecgml.common import ROOT, load_json, save_json, sha256
from ecgml.phase10 import alerts as alert_policy
from ecgml.phase10.models import FAMILIES, TASKS, load_model
from phase10_train import metrics, partition

PHASE = ROOT / 'phase10'
MODELS = PHASE / 'models'
PREREGISTRATION = PHASE / 'ALERT_POLICY_PREREGISTRATION.md'
DEVELOPMENT = PHASE / 'results' / 'alert_policy_development.json'
HELD_OUT = PHASE / 'results' / 'held_out_alert_policy.json'
FIRST_REPORT = PHASE / 'results' / 'held_out.json'
BOOTSTRAP = 10_000
SEED = 42


def frozen_models():
    release = load_json(MODELS / 'selection.json')
    out = {}
    for family in FAMILIES:
        selection = release['families'][family]
        for config in selection['tasks'].values():
            if sha256(MODELS / config['filename']) != config['sha256']:
                raise ValueError(f'Model differs from the selected release: {config["filename"]}')
        out[family] = ({task: load_model(MODELS, family, task) for task in TASKS}, selection['pvc_threshold'])
    return out


def policy():
    return {'pvc_gap_s': alert_policy.PVC_GAP / 360, 'pvc_alert_probability': alert_policy.PVC_ALERT_PROB,
            'af_confirm_windows': alert_policy.AF_CONFIRM, 'af_confirm_mean_probability': alert_policy.AF_CONFIRM_PROB,
            'af_clear_windows': alert_policy.AF_CLEAR, 'af_hold_unavailable_windows': alert_policy.AF_HOLD,
            'legacy_af': alert_policy.LEGACY_AF}


def compare(pooled):
    """The old (first-report) and revised alert measures side by side for one subset."""
    pvc, af = pooled['pvc_events'], pooled['afib_events']
    old, new = af['confirmed'], af['revised']
    rows = {
        'pvc_true_clusters': (pvc['true_clusters'], pvc['gated_true_clusters']),
        'pvc_false_alerts_per_hour': (pvc['false_alerts_per_hour'], pvc['gated_false_alerts_per_hour']),
        'af_false_alerts_per_hour': (old['false_alerts_per_hour'], new['false_alerts_per_hour']),
        'af_duplicate_alerts': (old['duplicate_alerts'], new['duplicate_alerts']),
        'af_episodes_start_in_episode': (old['true_events'], new['true_events']),
        'af_episodes_overlap': (old['overlap_true_events'], new['overlap_true_events']),
        'af_episodes_overlap_at_least_30s': (old['overlap_true_events_at_least_30s'],
                                             new['overlap_true_events_at_least_30s']),
        'af_overlap_false_alerts_per_hour': (old['overlap_false_alerts_per_hour'], new['overlap_false_alerts_per_hour']),
        'af_duration_sensitivity': (old['af_duration_sensitivity'], new['af_duration_sensitivity']),
        'af_duration_precision': (old['af_duration_precision'], new['af_duration_precision']),
        'af_median_onset_delay_s': (old['median_onset_delay_s'], new['median_onset_delay_s']),
    }
    return {key: {'first_report_policy': a, 'revised_policy': b} for key, (a, b) in rows.items()} | {
        'af_reference_episodes': af['reference_events'],
        'af_reference_episodes_at_least_30s': af['reference_events_at_least_30s'],
        'pvc_reference_clusters': pvc['reference_clusters'], 'hours': pooled['hours'], 'records': pooled['records']}


def record_bootstrap(per_record):
    """Paired recording-level bootstrap (recording = resampling unit) of revised minus first-report policy."""
    hours = np.array([r['hours'] for r in per_record])
    pvc = lambda key: np.array([r['events']['pvc'][key] for r in per_record], dtype=float)
    af = lambda policy, key: np.array([r['events']['afib'][policy][key] for r in per_record], dtype=float)
    pairs = {
        'pvc_false_alerts_per_hour': (pvc('false_alerts'), pvc('gated_false_alerts'), True),
        'pvc_true_clusters': (pvc('true_clusters'), pvc('gated_true_clusters'), False),
        'af_false_alerts_per_hour': (af('confirmed', 'false_alerts'), af('revised', 'false_alerts'), True),
        'af_duplicate_alerts': (af('confirmed', 'duplicate_alerts'), af('revised', 'duplicate_alerts'), False),
        'af_episodes_overlap': (af('confirmed', 'overlap_true_events'), af('revised', 'overlap_true_events'), False),
        'af_episodes_overlap_at_least_30s': (af('confirmed', 'overlap_true_events_at_least_30s'),
                                             af('revised', 'overlap_true_events_at_least_30s'), False),
        'af_episodes_start_in_episode': (af('confirmed', 'true_events'), af('revised', 'true_events'), False),
    }
    rng = np.random.default_rng(SEED)
    draws = rng.integers(0, len(per_record), size=(BOOTSTRAP, len(per_record)))
    out = {}
    for key, (old, new, rate) in pairs.items():
        stat = (lambda x, idx: x[idx].sum(axis=-1) / hours[idx].sum(axis=-1)) if rate else (
            lambda x, idx: x[idx].sum(axis=-1))
        everything = np.arange(len(per_record))
        point = float(stat(new, everything) - stat(old, everything))
        low, high = np.percentile(stat(new, draws) - stat(old, draws), [2.5, 97.5])
        out[key] = {'difference_revised_minus_first': point, 'ci95': [float(low), float(high)],
                    'ci_includes_zero': bool(low <= 0 <= high)}
    return {'unit': 'recording', 'resamples': BOOTSTRAP, 'seed': SEED, 'statistics': out}


def gates(cnn, first_report):
    pooled = cnn['pooled']
    pvc, af = pooled['pvc_events'], pooled['afib_events']
    old, new = af['confirmed'], af['revised']
    published = first_report['families']['cnn']['pooled']
    checks = {
        'G1_af_false_alerts_per_hour_lower': new['false_alerts_per_hour'] < old['false_alerts_per_hour'],
        'G2_af_duplicate_alerts_lower': new['duplicate_alerts'] < old['duplicate_alerts'],
        'G3_af_overlap_episodes_not_lower': new['overlap_true_events'] >= old['overlap_true_events'],
        'G4_af_overlap_episodes_30s_not_lower':
            new['overlap_true_events_at_least_30s'] >= old['overlap_true_events_at_least_30s'],
        'G5_pvc_false_alerts_per_hour_lower': pvc['gated_false_alerts_per_hour'] < pvc['false_alerts_per_hour'],
        'G6_pvc_true_clusters_at_least_98_percent': pvc['gated_true_clusters'] >= 0.98 * pvc['true_clusters'],
        'G7_markers_and_windows_unchanged': all(
            pooled[target]['sensitivity'] == published[target]['sensitivity'] for target in ('PVC', 'AFib', 'NSR')),
    }
    integrity = {
        'first_report_alert_counts_reproduced': (
            pvc['true_clusters'] == published['pvc_events']['true_clusters'] and
            pvc['false_alerts'] == published['pvc_events']['false_alerts'] and
            all(old[k] == published['afib_events']['confirmed'][k]
                for k in ('alerts', 'true_events', 'false_alerts', 'duplicate_alerts'))),
    }
    passed = all(checks.values()) and all(integrity.values())
    return {'gates': checks, 'integrity': integrity, 'decision': 'PASS' if passed else 'FAIL'}


def run(part):
    frozen = frozen_models()
    records = []
    for name in (('train', 'validation') if part == 'dev' else ('test',)):
        records.append((name, partition(name)))
    result = {'policy': policy(), 'alerts_sha256': sha256(ROOT / 'src' / 'ecgml' / 'phase10' / 'alerts.py'),
              'evaluation_sha256': sha256(ROOT / 'src' / 'ecgml' / 'phase10' / 'evaluation.py'),
              'selection_sha256': sha256(MODELS / 'selection.json'), 'families': {}}
    for family, (models, threshold) in frozen.items():
        for name, rows in records:
            scored = metrics(rows, models, threshold, alert_policy.PVC_ALERT_PROB[family])
            entry = {subset: compare(values) for subset, values in scored.items()}
            entry['bootstrap'] = record_bootstrap(scored['pooled']['per_record'])
            result['families'].setdefault(family, {})[name] = entry
            if part == 'test':
                result['families'][family][name]['full'] = scored
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('dev', 'test'))
    args = parser.parse_args()
    torch.set_num_threads(1)
    with threadpool_limits(4):
        if args.stage == 'dev':
            save_json(DEVELOPMENT, run('dev'))
            print(f'Development comparison saved to {DEVELOPMENT}')
            return
        if HELD_OUT.exists():
            raise SystemExit(f'{HELD_OUT} exists. The held-out alert comparison runs once.')
        if not PREREGISTRATION.is_file():
            raise SystemExit(f'Write {PREREGISTRATION} before scoring held-out records.')
        prereg = sha256(PREREGISTRATION)
        result = run('test')
        result['preregistration_sha256'] = prereg
        result['decision'] = gates(result['families']['cnn']['test']['full'], load_json(FIRST_REPORT))
        save_json(HELD_OUT, result)
        print(f'Held-out comparison saved to {HELD_OUT}: {result["decision"]["decision"]}')


if __name__ == '__main__':
    main()
