"""Phase-3 input variants (window length, causal filtering, post-RR, patient-relative template) for DEVELOPMENT beats.

Every variant uses exactly the original development beat set (same records, beats, labels, order), so variants are
compared on identical patients and beats. The MIT-BIH test partition is never processed here.
"""
import copy
import json
from collections import Counter

import numpy as np

from .common import DATA, load_config, load_json, subject_id
from .labels import LabelMap
from .patient_relative import running_templates
from .preprocess import bandpass, load_lead, repair_invalid, rr_timing, segment
from .reporting import load_partition


def phase3_config():
    return load_config('phase3')


def variant_preprocess(name, p3=None):
    """Full preprocessing dict for a variant: configs/preprocess.json + the variant's overrides."""
    p3 = p3 or phase3_config()
    pre = copy.deepcopy(load_config('preprocess'))
    for key, value in p3['variants'][name]['overrides'].items():
        section, field = key.split('.')
        pre[section][field] = value
    if not pre['filter']['zero_phase']:
        pre['filter']['delay_compensation_samples'] = p3['causal_filter']['delay_compensation_samples']
    return pre


def extract_record(record, pre, pr_cfg=None, labels=None):
    """Inputs for ALL classifiable beats of one record, in time order (no beat selection yet)."""
    labels = labels or LabelMap()
    raw, samples, symbols = load_lead(record, pre)
    repaired, _ = repair_invalid(raw)
    filtered = bandpass(repaired, pre)
    is_beat = np.array([labels.is_beat(s) for s in symbols], dtype=bool)
    beat_samples = samples[is_beat]
    beat_symbols = np.asarray(symbols)[is_beat]
    timing = rr_timing(beat_samples, pre)
    windows, _ = segment(filtered, beat_samples, pre)
    out = {'sample': beat_samples, 'symbol': beat_symbols, 'windows_mv': windows, 'timing': timing.astype(np.float32)}
    if pr_cfg is not None:
        t, tp, ready, accepted = running_templates(windows, timing, pr_cfg)
        out.update(template_z=t, template_ptp_mv=tp, template_ready=ready, template_accepted=accepted)
    if not pre['rr']['use_post_rr']:
        out['timing'][:, 1] = 0.0  # next-beat information removed from the stored inputs
    return out


def build_development(name, p3=None):
    """Development beats (train then validation partitions, original order) for one variant."""
    p3 = p3 or phase3_config()
    pre = variant_preprocess(name, p3)
    pr_cfg = p3['patient_relative'] if p3['variants'][name]['patient_relative'] else None
    labels = LabelMap()
    manifest = load_json(DATA / 'splits' / 'split_manifest.json')['partitions']
    chunks, audit = [], {}
    for part in ('train', 'validation'):
        orig = load_partition(part)
        for record in manifest[part]['records']:
            m = orig['record'] == record
            want = orig['sample'][m]
            ex = extract_record(record, pre, pr_cfg, labels)
            idx = np.searchsorted(ex['sample'], want)
            assert np.array_equal(ex['sample'][idx], want), f'{record}: beat set mismatch'
            sel = {k: v[idx] for k, v in ex.items()}
            y = np.array([labels.index(s) for s in sel['symbol']], dtype=np.int8)
            assert np.array_equal(y, orig['y'][m]), f'{record}: label mismatch'
            assert np.isfinite(sel['windows_mv']).all(), f'{record}: non-finite window'
            sel.update(y=y, record=np.full(len(y), record), subject=np.full(len(y), subject_id(record)))
            chunks.append(sel)
            if pr_cfg is not None:
                acc_symbols = Counter(labels.classes[labels.index(s)] for s in ex['symbol'][ex['template_accepted']])
                audit[record] = {'beats': int(len(ex['sample'])), 'accepted_into_template': int(ex['template_accepted'].sum()),
                                 'accepted_by_reference_class': dict(acc_symbols),
                                 'not_ready_beats': int((~ex['template_ready']).sum())}
    data = {k: np.concatenate([c[k] for c in chunks]) for k in chunks[0]}
    return data, pre, audit


def template_contamination(audit, classes):
    """Labels are used here ONLY to audit the unsupervised template after the fact."""
    total = Counter()
    for r in audit.values():
        total.update(r['accepted_by_reference_class'])
    accepted = sum(total.values())
    return {'accepted_beats': accepted, 'by_reference_class': {c: total.get(c, 0) for c in classes},
            'abnormal_share': (accepted - total.get('N', 0)) / accepted if accepted else None,
            'per_record_abnormal_share': {rec: (r['accepted_into_template'] - r['accepted_by_reference_class'].get('N', 0))
                                          / max(r['accepted_into_template'], 1) for rec, r in audit.items()}}


def variant_path(name):
    return DATA / 'beats_phase3' / name / 'development.npz'


def load_variant(name):
    with np.load(variant_path(name), allow_pickle=False) as f:
        data = {k: f[k] for k in f.files if k != 'variant_preprocess'}
        pre = json.loads(str(f['variant_preprocess']))
    return data, pre
