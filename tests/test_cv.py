import json

import numpy as np
import pytest

from ecgml.common import DATA
from ecgml.features import baseline_feature_names, side_feature_names
from ecgml.training import mode_columns


def test_input_modes_split_timing_and_waveform():
    names = side_feature_names(True)
    both, _ = mode_columns('waveform+rr', names)
    wave, uses_wave = mode_columns('waveform', names)
    rr, rr_uses_wave = mode_columns('rr', names)
    noamp, _ = mode_columns('waveform+rr_no_amplitude', names)
    assert sorted(wave + rr) == both and not set(wave) & set(rr)
    assert [names[i] for i in wave] == ['peak_to_peak_mv', 'center_amplitude_mv']
    assert uses_wave and not rr_uses_wave
    assert [names[i] for i in noamp] == [names[i] for i in rr]


def test_baseline_waveform_mode_has_no_timing():
    names = baseline_feature_names(32, True)
    wave, _ = mode_columns('waveform', names)
    rr, _ = mode_columns('rr', names)
    assert not any('rr' in names[i] for i in wave)
    assert {names[i] for i in rr} == {'pre_rr', 'local_rr', 'avg_rr', 'pre_over_local', 'pre_over_avg', 'post_rr',
                                      'post_over_local', 'post_over_pre'}


def test_unknown_mode_rejected():
    with pytest.raises(ValueError):
        mode_columns('everything', side_feature_names(True))


def test_cv_folds_are_patient_disjoint_and_exclude_test():
    path = DATA / 'splits' / 'cv_folds.json'
    if not path.exists():
        pytest.skip('run scripts/run_cv.py first')
    folds = json.loads(path.read_text())['folds']
    subjects = [s for f in folds for s in f]
    assert len(subjects) == len(set(subjects)) == 22
    parts = json.loads((DATA / 'splits' / 'split_manifest.json').read_text())['partitions']
    assert not set(subjects) & set(parts['test']['subjects'])
    assert set(subjects) == set(parts['train']['subjects']) | set(parts['validation']['subjects'])


def test_development_data_never_contains_test_records():
    from ecgml.cv import development_data
    parts = json.loads((DATA / 'splits' / 'split_manifest.json').read_text())['partitions']
    dev = development_data()
    assert not set(np.unique(dev['record'])) & set(parts['test']['records'])
