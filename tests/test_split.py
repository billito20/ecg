import json

import numpy as np

from ecgml.common import DATA, load_config, subject_id
from ecgml.split import assert_patient_disjoint, make_split


def test_no_subject_or_record_in_two_partitions(manifest_path):
    manifest = json.loads(manifest_path.read_text())
    assert_patient_disjoint(manifest)
    subjects = [s for p in manifest['partitions'].values() for s in p['subjects']]
    assert len(subjects) == len(set(subjects))


def test_shared_subject_records_stay_together(manifest_path):
    parts = json.loads(manifest_path.read_text())['partitions']
    homes = {r: name for name, p in parts.items() for r in p['records']}
    assert homes['201'] == homes['202']
    assert subject_id('201') == subject_id('202')


def test_paced_records_excluded(manifest_path):
    manifest = json.loads(manifest_path.read_text())
    used = {r for p in manifest['partitions'].values() for r in p['records']}
    assert not used & set(load_config('data')['paced_records'])
    assert len(used) == 44


def test_split_is_reproducible(manifest_path, audit_path):
    audit = json.loads(audit_path.read_text())['records']
    assert make_split(audit) == json.loads(manifest_path.read_text())


def test_beat_files_only_contain_their_partition_records(manifest_path):
    parts = json.loads(manifest_path.read_text())['partitions']
    for name, part in parts.items():
        with np.load(DATA / 'beats' / f'{name}.npz') as f:
            assert set(np.unique(f['record'])) == set(part['records'])


def test_assert_catches_leak():
    bad = {'partitions': {
        'train': {'records': ['201'], 'subjects': ['subject_201_202'], 'record_to_subject': {'201': 'subject_201_202'}},
        'test': {'records': ['202'], 'subjects': ['subject_201_202'], 'record_to_subject': {'202': 'subject_201_202'}}}}
    try:
        assert_patient_disjoint(bad)
    except AssertionError:
        return
    raise AssertionError('leak not detected')
