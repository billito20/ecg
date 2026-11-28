"""Patient-disjoint train/validation/test partitions, decided at record/subject level before any beat extraction."""
from itertools import combinations

import numpy as np

from .common import load_config, subject_id


def make_split(audit_records, split_cfg=None, data_cfg=None):
    split_cfg = split_cfg or load_config('split')
    data_cfg = data_cfg or load_config('data')
    by_record = {r['record']: r for r in audit_records}
    excluded = {}
    for record in sorted(by_record):
        if record in data_cfg['paced_records']:
            excluded[record] = 'paced record (excluded from the whole experiment)'
        elif not by_record[record]['has_lead']:
            excluded[record] = f"lead {data_cfg['lead']} not present"

    moved = set(split_cfg['leak_correction']['move_to_development'])
    test_records = [r for r in split_cfg['ds2'] if r not in moved and r not in excluded]
    dev_records = [r for r in split_cfg['ds1'] + sorted(moved) if r not in excluded]
    listed = set(split_cfg['ds1']) | set(split_cfg['ds2'])
    unlisted = sorted(set(by_record) - listed - set(excluded))
    if unlisted:
        raise ValueError(f'Records neither in DS1/DS2 nor excluded: {unlisted}')

    # Validation patients: exhaustive deterministic search using development-side counts only.
    vcfg = split_cfg['validation']
    classes = vcfg['classes_considered']
    dev_subjects = sorted({subject_id(r, data_cfg) for r in dev_records})
    counts = np.zeros((len(dev_subjects), len(classes)))
    for r in dev_records:
        i = dev_subjects.index(subject_id(r, data_cfg))
        counts[i] += [by_record[r]['aami']['classes'][c] for c in classes]
    totals = counts.sum(0)
    best = None
    for combo in combinations(range(len(dev_subjects)), vcfg['n_patients']):
        share = counts[list(combo)].sum(0) / totals
        val_counts = counts[list(combo)].sum(0)
        if np.any(val_counts[1:] == 0) or np.any(1 - share < vcfg['min_train_fraction']):
            continue
        score = float(np.abs(share - vcfg['target_fraction']).sum())
        if best is None or score < best[0] - 1e-12:
            best = (score, combo, share)
    if best is None:
        raise RuntimeError('No validation subset satisfies the constraints')
    val_subjects = [dev_subjects[i] for i in best[1]]
    val_records = [r for r in dev_records if subject_id(r, data_cfg) in val_subjects]
    train_records = [r for r in dev_records if r not in val_records]

    partitions = {'train': sorted(train_records), 'validation': sorted(val_records), 'test': sorted(test_records)}
    manifest = {
        'strategy': split_cfg['strategy'],
        'leak_correction': split_cfg['leak_correction'],
        'excluded_records': excluded,
        'partitions': {},
        'validation_search': {'objective': float(best[0]), 'class_share_in_validation': dict(zip(classes, best[2].round(4).tolist())),
                              'candidates_searched_from_subjects': dev_subjects},
    }
    for name, records in partitions.items():
        subjects = sorted({subject_id(r, data_cfg) for r in records})
        manifest['partitions'][name] = {'records': records, 'subjects': subjects,
                                        'record_to_subject': {r: subject_id(r, data_cfg) for r in records}}
    assert_patient_disjoint(manifest)
    return manifest


def assert_patient_disjoint(manifest):
    parts = manifest['partitions']
    names = list(parts)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            shared_subjects = set(parts[a]['subjects']) & set(parts[b]['subjects'])
            shared_records = set(parts[a]['records']) & set(parts[b]['records'])
            if shared_subjects or shared_records:
                raise AssertionError(f'{a}/{b} share subjects {shared_subjects} records {shared_records}')
    data_cfg = load_config('data')
    for part in parts.values():
        for record, subject in part['record_to_subject'].items():
            if subject != subject_id(record, data_cfg):
                raise AssertionError(f'Record {record} has inconsistent subject {subject}')
