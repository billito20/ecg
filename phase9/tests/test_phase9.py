"""Phase 9 tests: data integrity, parsing, separation, duplicates, mapping, resampling, preprocessing, detection,
inference, metrics, missing classes, aggregation, CIs, reproducibility and contamination protection.

    E:\\ecg\\.venv-ml\\Scripts\\python.exe -m pytest E:\\ecg\\phase9\\tests -q
"""
import csv
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np
import pytest

PHASE9 = Path(__file__).resolve().parents[1]
ROOT = PHASE9.parent
sys.path.insert(0, str(PHASE9 / 'scripts'))

import p9common as C  # noqa: E402
from ecgml import p8qrs as Q  # noqa: E402
from ecgml.labels import LabelMap  # noqa: E402

RES = PHASE9 / 'results'
needs_eval = pytest.mark.skipif(not (RES / 'PHASE9_METRICS.json').exists(), reason='evaluation outputs not present')


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


# ----------------------------------------------------------------------------- download integrity
def test_download_matches_official_checksums():
    official = {}
    for line in (C.SVDB / 'SHA256SUMS.txt').read_text().splitlines():
        h, name = line.split(maxsplit=1)
        official[name.strip()] = h
    recs = C.records()
    assert len(recs) == 78
    for r in recs:
        for ext in ('hea', 'dat', 'atr'):
            assert sha(C.SVDB / f'{r}.{ext}') == official[f'{r}.{ext}'], f'{r}.{ext}'


def test_saved_checksum_file_agrees_with_official():
    saved = json.loads((RES / 'DOWNLOAD_CHECKSUMS.json').read_text(encoding='utf-8'))['checksums']
    official = dict(reversed(l.split(maxsplit=1)) for l in (C.SVDB / 'SHA256SUMS.txt').read_text().splitlines())
    official = {k.strip(): v for k, v in official.items()}
    assert all(official[k] == v for k, v in saved.items())


# ----------------------------------------------------------------------------- annotation parsing
def test_annotation_parsing_record_800():
    x, ref, sym, cls, extra = C.load('800', 0)
    audit = {r['record']: r for r in csv.DictReader(open(RES / 'SVDB_RECORD_AUDIT.csv', encoding='utf-8'))}
    assert len(ref) == int(audit['800']['annotated_beats'])
    assert np.all(np.diff(ref) > 0)
    assert len(x) == 230400 * 45 // 16
    assert set(np.unique(cls)) <= {0, 1, 2, 3, 4}
    lm = LabelMap()
    assert all(lm.is_beat(s) for s in sym)
    assert ref.max() < len(x)


def test_annotation_distribution_totals_match_audit():
    rows = list(csv.DictReader(open(RES / 'ANNOTATION_DISTRIBUTION.csv', encoding='utf-8')))
    assert len(rows) == 78
    man = json.loads((RES / 'SELECTION_MANIFEST.json').read_text(encoding='utf-8'))
    for c in C.CLASSES:
        assert sum(int(r[f'n_{c}']) for r in rows) == man['class_totals_all_records'][c]


# ----------------------------------------------------------------------------- patient / record separation
def test_svdb_records_disjoint_from_mitbih_and_training():
    split = json.loads((ROOT / 'data' / 'splits' / 'split_manifest.json').read_text(encoding='utf-8'))['partitions']
    mit = set()
    for part in split.values():
        mit |= set(part['records'])
    sel = json.loads((RES / 'SELECTION_MANIFEST.json').read_text(encoding='utf-8'))['selected']
    assert not set(sel) & mit
    assert all(800 <= int(r) <= 894 for r in sel)
    for rel in json.loads((ROOT / 'phase7/final/FB-RR/manifest.json').read_text(encoding='utf-8'))['checksums']:
        if rel.endswith('.json'):
            meta = json.loads((ROOT / rel).read_text(encoding='utf-8'))
            assert 'MIT-BIH development' in meta['trained_on']
            assert 'svdb' not in json.dumps(meta).lower()


def test_selection_is_deterministic_and_respects_exclusions():
    man = json.loads((RES / 'SELECTION_MANIFEST.json').read_text(encoding='utf-8'))
    audit = {r['record']: r for r in csv.DictReader(open(RES / 'SVDB_RECORD_AUDIT.csv', encoding='utf-8'))}
    elig = [r for r in C.records() if r not in man['excluded']]
    ranked = sorted(elig, key=lambda r: (-int(audit[r]['n_S_plus_V']), int(r)))
    assert ranked[:20] == man['selected'] and len(set(man['selected'])) == 20
    assert not set(man['selected']) & set(man['excluded'])
    sel_rows = [r for r in csv.DictReader(open(RES / 'PATIENT_SELECTION.csv', encoding='utf-8')) if r['selected'] == 'True']
    assert [r['record'] for r in sel_rows] == man['selected']
    assert all('identity unverified' in r['subject_id'] for r in sel_rows)


# ----------------------------------------------------------------------------- duplicate detection
def test_shared_run_detects_copied_excerpt_and_not_independent_rhythm():
    from phase9_audit import shared_run
    rng = np.random.default_rng(0)
    a = 800 + rng.normal(0, 60, 500)
    b = np.r_[700 + rng.normal(0, 60, 100), a[200:260] + rng.normal(0, 2, 60), 700 + rng.normal(0, 60, 100)]
    assert shared_run(a, b)
    assert not shared_run(a, 800 + rng.normal(0, 60, 500))


def test_identical_files_would_be_flagged():
    man = json.loads((RES / 'SELECTION_MANIFEST.json').read_text(encoding='utf-8'))
    audit = list(csv.DictReader(open(RES / 'SVDB_RECORD_AUDIT.csv', encoding='utf-8')))
    hashes = [r['dat_sha256'] for r in audit]
    assert len(set(hashes)) == len(hashes)       # no identical .dat in SVDB ...
    assert not [f for f in man['duplicate_flags_svdb'] if f[0] == 'identical .dat']   # ... and none flagged


# ----------------------------------------------------------------------------- class mapping
@pytest.mark.parametrize('sym,cls', [('N', 0), ('L', 0), ('R', 0), ('e', 0), ('j', 0), ('A', 1), ('a', 1), ('J', 1), ('S', 1),
                                     ('V', 2), ('E', 2), ('F', 3), ('Q', 4), ('/', 4), ('f', 4)])
def test_aami_mapping(sym, cls):
    lm = LabelMap()
    assert lm.is_beat(sym) and lm.index(sym) == cls


@pytest.mark.parametrize('sym', ['+', '~', '|', 'x', '"', '!'])
def test_non_beats_not_mapped(sym):
    assert not LabelMap().is_beat(sym)


# ----------------------------------------------------------------------------- resampling
def test_resampling_preserves_in_band_sinusoid_without_delay():
    t_in = np.arange(128 * 20) / 128
    for f in (1.0, 10.0, 25.0, 40.0):
        y = C.resample(np.sin(2 * np.pi * f * t_in))
        t_out = np.arange(len(y)) / 360
        assert len(y) == len(t_in) * 45 // 16
        mid = slice(360 * 2, len(y) - 360 * 2)
        assert np.max(np.abs(y[mid] - np.sin(2 * np.pi * f * t_out[mid]))) < 0.01, f


def test_annotation_position_mapping_is_exact_and_invertible():
    s128 = np.arange(0, 230400, 37)
    s360 = C.to360(s128)
    assert np.all(np.abs(s360 / 360 - s128 / 128) <= 0.5 / 360 + 1e-12)
    assert np.array_equal(np.rint(s360 * 16 / 45).astype(int), s128)


# ----------------------------------------------------------------------------- preprocessing consistency
def test_preprocessing_rejects_wrong_rate_and_is_deterministic():
    from ecgml import p7deploy as D
    x, ref, *_ = C.load('800', 0)
    seg, beats = x[:360 * 60], ref[ref < 360 * 60 - 200]
    with pytest.raises(ValueError):
        D.prepare_from_signal(seg, beats, fs=128)
    a, _ = D.prepare_from_signal(seg, beats, 360)
    b, _ = D.prepare_from_signal(seg, beats, 360)
    for k in ('windows_mv', 'timing', 'rr2', 't3_z', 't3_valid'):
        assert np.array_equal(a[k], b[k], equal_nan=a[k].dtype.kind == 'f')   # first beats have NaN RR history


def test_preprocessing_is_causal_on_svdb_signal():
    from ecgml import p7deploy as D
    x, ref, *_ = C.load('800', 0)
    seg, beats = x[:360 * 60].copy(), ref[ref < 360 * 50]
    a, _ = D.prepare_from_signal(seg, beats, 360)
    seg2 = seg.copy()
    seg2[360 * 55:] += 5.0                      # change the future only
    b, _ = D.prepare_from_signal(seg2, beats, 360)
    assert np.allclose(a['windows_mv'], b['windows_mv']) and np.array_equal(a['t3_valid'], b['t3_valid'])


# ----------------------------------------------------------------------------- QRS detection
@needs_eval
def test_detector_on_svdb_record_800():
    z = np.load(RES / 'raw' / 'CLEAN_ECG1_800.npz')
    sc = z['scored']
    m = z['a2d'][sc]
    assert (m >= 0).mean() > 0.99
    x, *_ = C.load('800', 0)
    det, _ = Q.detect_qrs(x)
    assert np.array_equal(det[(det >= 0) & (det < len(x))], z['det_sample'])      # reproducible


def test_matching_tolerance():
    d2a, a2d = Q.match(np.array([100, 500, 1000]), np.array([110, 560, 2000]))
    assert d2a.tolist() == [0, -1, -1] and a2d.tolist() == [0, -1, -1]


# ----------------------------------------------------------------------------- model inference
@needs_eval
def test_frozen_model_inference_reproduces_saved_scores():
    from ecgml import p7deploy as D
    z = np.load(RES / 'raw' / 'CLEAN_ECG1_800.npz')
    x, ref, *_ = C.load('800', 0)
    pred = D.FBRRPredictor()
    d, pre = D.prepare_from_signal(x, ref, 360)
    s, path, fac = pred.predict(d, pre)
    # known frozen-package behaviour: the first beat has no previous RR interval -> NaN scores (reported, not fixed)
    assert not np.isfinite(s[0]).any() and np.isfinite(s[1:]).all()
    assert np.allclose(s[1:].sum(1), 1, atol=1e-5)
    assert np.allclose(s, z['oracle_scores'], atol=1e-5, equal_nan=True)
    assert np.array_equal(path == 'template', z['oracle_template'])


# ----------------------------------------------------------------------------- confusion matrix and metrics
def test_confusion_matrix_counts_missed_in_support():
    cm = C.confusion6(np.array([0, 0, 1, 2, 2]), np.array([0, 1, -1, 2, 5]))
    assert cm.sum() == 5 and cm[1, 5] == 1 and cm[2, 5] == 1 and cm[0, 1] == 1
    m = C.metrics(cm)
    assert m['recall']['S'] == 0.0 and m['recall']['V'] == 0.5 and m['precision']['V'] == 1.0


def test_missing_class_is_not_evaluable_not_correct():
    cm = C.confusion6(np.array([0] * 100 + [2] * 60), np.array([0] * 100 + [2] * 60))
    m = C.metrics(cm)
    assert m['f1']['S'] is None and m['recall']['F'] is None and m['macro_f1_NSV'] is None
    assert m['supported_classes'] == ['N', 'V'] and m['supported_macro_f1'] == 1.0
    assert m['balanced_accuracy'] == 1.0     # mean over PRESENT classes only


def test_false_alarm_rate_counts_false_detections():
    cm = C.confusion6(np.array([0] * 10), np.array([0] * 8 + [1, 2]))
    assert C.metrics(cm, extra_alarms=3, hours=0.5)['false_alarms_per_hour'] == 10.0


# ----------------------------------------------------------------------------- patient-level aggregation
@needs_eval
def test_patient_level_table_consistent_with_pooled():
    rows = list(csv.DictReader(open(RES / 'PHASE9_PATIENT_LEVEL_METRICS.csv', encoding='utf-8')))
    m = json.loads((RES / 'PHASE9_METRICS.json').read_text(encoding='utf-8'))
    prim = m['settings'][m['primary']]
    assert [r['record'] for r in rows] == m['selected']
    for i, c in enumerate(C.CLASSES):
        assert sum(int(r[f'n_{c}']) for r in rows) == prim['support'][c]
    for r in rows:                               # record-level class metrics only where >= 10 reference beats
        for c in 'SV':
            if int(r[f'n_{c}']) < 10:
                assert r[f'R_{c}'] == ''


# ----------------------------------------------------------------------------- CI calculation
def test_bootstrap_is_seeded_and_brackets_point_estimate():
    rng = np.random.default_rng(1)
    cms = [C.confusion6(rng.integers(0, 3, 300), rng.integers(0, 3, 300)) for _ in range(8)]
    a = C.bootstrap(cms, [0] * 8, [0.5] * 8, ['macro_f1_NSV'], b=500)
    b = C.bootstrap(cms, [0] * 8, [0.5] * 8, ['macro_f1_NSV'], b=500)
    assert a == b
    pt = C.metrics(sum(cms))['macro_f1_NSV']
    lo, hi = a['macro_f1_NSV']['ci95']
    assert lo <= pt <= hi


def test_bootstrap_of_identical_records_has_zero_width():
    cm = C.confusion6(np.array([0, 0, 1, 2]), np.array([0, 1, 1, 2]))
    r = C.bootstrap([cm] * 5, [1] * 5, [0.5] * 5, ['recall.N'], b=200)
    assert r['recall.N']['ci95'][0] == pytest.approx(r['recall.N']['ci95'][1])


# ----------------------------------------------------------------------------- reproducibility
@needs_eval
def test_primary_metrics_recomputed_from_raw_outputs():
    from phase9_metrics import cell, pooled
    m = json.loads((RES / 'PHASE9_METRICS.json').read_text(encoding='utf-8'))
    p = pooled([cell('CLEAN', 1, r, 'detected', 'raw') for r in m['selected']], boot=False)
    prim = m['settings'][m['primary']]
    assert p['confusion_5x6_rows_NSVFQ_cols_NSVFQ_missed'] == prim['confusion_5x6_rows_NSVFQ_cols_NSVFQ_missed']
    assert p['false_alarms_per_hour'] == pytest.approx(prim['false_alarms_per_hour'])


@needs_eval
def test_decision_follows_preregistered_rule():
    m = json.loads((RES / 'PHASE9_METRICS.json').read_text(encoding='utf-8'))
    targets = {'supported_macro_f1': .80, 'recall.V': .90, 'precision.V': .80, 'recall.S': .80, 'precision.S': .70}
    assert {k: v['target'] for k, v in m['gates'].items()} == targets       # gates not relaxed
    met = all(v['met'] for v in m['gates'].values())
    assert m['decision'] == ('FAIL' if not met else 'INCONCLUSIVE')       # identity is not established
    assert m['subject_identity_established'] is False


@needs_eval
def test_beat_predictions_traceable():
    rows = list(csv.DictReader(open(RES / 'BEAT_PREDICTIONS_PRIMARY.csv', encoding='utf-8')))
    m = json.loads((RES / 'PHASE9_METRICS.json').read_text(encoding='utf-8'))
    ref = [r for r in rows if r['row_type'] == 'reference_beat']
    assert len(ref) == sum(m['settings'][m['primary']]['support'].values())
    assert len(rows) - len(ref) == m['settings'][m['primary']]['false_detections']
    for r in ref[:500]:
        assert int(r['ref_sample_360hz']) == int(round(int(r['ref_sample_128hz']) * 45 / 16))
        assert r['record'] in m['selected'] and r['ref_symbol']


# ----------------------------------------------------------------------------- contamination protection
def test_frozen_package_checksums_unchanged():
    man = json.loads((ROOT / 'phase7/final/FB-RR/manifest.json').read_text(encoding='utf-8'))
    for rel, h in man['checksums'].items():
        assert sha(ROOT / rel) == h, rel


@needs_eval
def test_eval_log_shows_package_unchanged_and_no_training():
    log = json.loads((RES / 'EVAL_RUN_LOG.json').read_text(encoding='utf-8'))
    assert log['package_unchanged'] and log['training_calls'] == 0
    assert log['package_sha256_before'] == log['package_sha256_after']


def test_phase9_code_contains_no_training_or_tuning_calls():
    pat = re.compile(r'\.backward\(|optim\.|\.step\(\)|fit\(|train\(|load_state_dict\(.*svdb|torch\.save|calibrate\w*\(', re.I)    # calls only, not prose
    for p in (PHASE9 / 'scripts').glob('*.py'):
        assert not pat.search(p.read_text(encoding='utf-8')), p.name


def test_no_project_code_outside_phase9_reads_svdb():
    for d in ('src', 'scripts'):
        for p in (ROOT / d).rglob('*.py'):
            t = p.read_text(encoding='utf-8', errors='ignore')
            assert 'phase9/data' not in t.replace('\\', '/') and "'svdb'" not in t.lower(), p


def test_preregistration_precedes_and_is_append_only():
    t = (PHASE9 / 'PREREGISTRATION.md').read_text(encoding='utf-8')
    assert 'before any SVDB annotation was read' in t
    assert '## Amendment 1 — 2026-11-18' in t
    assert t.index('## Gates and decision') < t.index('## Amendment 1')
