"""Inspect INCART (external evaluation data): headers, annotations, per-patient class coverage, lead/resampling compatibility.

No model is loaded or run here, and nothing is fitted to INCART.
Outputs reports/incart/coverage.{json,md} and figures.
"""
import json
import re
from collections import Counter, defaultdict

import _bootstrap  # noqa: F401
import matplotlib
import numpy as np
import wfdb
from scipy import signal

matplotlib.use('Agg')
import matplotlib.pyplot as plt

from ecgml.common import CONFIGS, REPORTS, ROOT, load_config, save_json
from ecgml.labels import LabelMap

# Symbols that do not occur in MIT-BIH but have a standard AAMI EC57 class. Listed here BEFORE any evaluation;
# they are reported separately and must be adopted (or not) explicitly in the external-evaluation protocol.
PROPOSED_EXTRA = {'B': ('N', 'bundle branch block beat (unspecified)'), 'n': ('N', 'supraventricular escape beat'),
                  'r': ('V', 'R-on-T premature ventricular contraction')}
CLASSES = ['N', 'S', 'V', 'F', 'Q']


def parse_comments(comments):
    text = ' '.join(comments)
    out = {}
    m = re.search(r'<age>:\s*(\S+)', text)
    out['age'] = m.group(1) if m else None
    m = re.search(r'<sex>:\s*(\S+)', text)
    out['sex'] = m.group(1) if m else None
    m = re.search(r'<diagnoses>\s*(.*?)(?:#|$)', comments[0] if comments else '')
    out['diagnoses'] = m.group(1).strip() if m else None
    m = re.search(r'patient\s+(\d+)', text)
    out['patient'] = int(m.group(1)) if m else None
    out['notes'] = [c.strip() for c in comments[2:]] if len(comments) > 2 else []
    return out


def alignment_check(path, lead, ann_samples, fs_in, fs_out, pre_cfg):
    """Resample lead to 360 Hz, filter as in the pipeline, and measure where the QRS peak lies vs the annotation."""
    rec = wfdb.rdrecord(path, channel_names=[lead])
    x = rec.p_signal[:, 0]
    finite = np.isfinite(x)
    y = signal.resample_poly(np.where(finite, x, 0.0), fs_out, fs_in)
    f = pre_cfg['filter']
    sos = signal.butter(f['order'], [f['low_hz'], f['high_hz']], btype='bandpass', fs=fs_out, output='sos')
    y = signal.sosfiltfilt(sos, y)
    s = np.round(np.asarray(ann_samples) * fs_out / fs_in).astype(int)
    half = int(0.15 * fs_out)
    pre_s, post_s = pre_cfg['window']['pre_samples'], pre_cfg['window']['post_samples']
    s = s[(s >= max(half, pre_s)) & (s < len(y) - max(half, post_s))]
    offsets = np.abs(y[s[:, None] + np.arange(-half, half)]).argmax(1) - half
    ptp = np.ptp(y[s[:, None] + np.arange(-pre_s, post_s)], axis=1)
    return {'non_finite_samples': int((~finite).sum()), 'units': rec.units[0],
            'median_abs_peak_offset_ms': float(np.median(np.abs(offsets)) * 1000 / fs_out),
            'share_peak_within_10ms': float(np.mean(np.abs(offsets) <= round(0.010 * fs_out))),
            'median_peak_to_peak_mv': float(np.median(ptp)), 'resampled_length': int(len(y))}


def main():
    cfg = json.loads((CONFIGS / 'external' / 'incart.json').read_text(encoding='utf-8'))
    raw = ROOT / cfg['raw_dir']
    labels = LabelMap()
    pre = load_config('preprocess')
    records = (raw / 'RECORDS').read_text().split()
    per_record, failures = {}, []
    for r in records:
        path = str(raw / r)
        h = wfdb.rdheader(path)
        ann = wfdb.rdann(path, 'atr')
        info = parse_comments(h.comments)
        in_range = (ann.sample >= 0) & (ann.sample < h.sig_len)
        out_of_range = [(int(s), sym) for s, sym, ok in zip(ann.sample, ann.symbol, in_range) if not ok]
        ann.sample = ann.sample[in_range]
        ann.symbol = [s for s, ok in zip(ann.symbol, in_range) if ok]
        checks = {'fs': h.fs == cfg['expected_fs'], 'samples': h.sig_len == cfg['expected_samples'],
                  'channels': h.n_sig == cfg['expected_channels'], 'has_lead_II': cfg['lead'] in h.sig_name}
        if not all(checks.values()):
            failures.append({'record': r, 'failed': [k for k, v in checks.items() if not v]})
        sym = Counter(ann.symbol)
        mapped = labels.summarize(ann.symbol)
        extra = {s: n for s, n in mapped['unmapped_symbols'].items() if s in PROPOSED_EXTRA}
        per_record[r] = {**info, 'fs': h.fs, 'samples': h.sig_len, 'leads': h.sig_name, 'units': h.units,
                         'out_of_range_annotations_excluded': out_of_range,
                         'adc_gain_lead_II': h.adc_gain[h.sig_name.index(cfg['lead'])] if cfg['lead'] in h.sig_name else None,
                         'checks': checks, 'symbol_counts': dict(sym), 'aami_mitbih_mapping': mapped['classes'],
                         'excluded_symbols': mapped['excluded_symbols'], 'unmapped_symbols': mapped['unmapped_symbols'],
                         'unmapped_with_standard_aami_class': extra}
        beat_mask = np.array([labels.is_beat(s) or s in PROPOSED_EXTRA for s in ann.symbol])
        per_record[r]['alignment'] = alignment_check(path, cfg['lead'], ann.sample[beat_mask], h.fs, pre['fs'], pre)
    # per patient
    patients = defaultdict(lambda: {'records': [], 'classes': Counter(), 'extra_symbols': Counter(), 'unmapped': Counter()})
    for r, v in per_record.items():
        p = patients[v['patient']]
        p['records'].append(r)
        p['classes'].update(v['aami_mitbih_mapping'])
        p['extra_symbols'].update(v['unmapped_with_standard_aami_class'])
        p['unmapped'].update({s: n for s, n in v['unmapped_symbols'].items() if s not in PROPOSED_EXTRA})
        for k in ('age', 'sex', 'diagnoses'):
            p.setdefault(k, v[k])
    pat_rows = {str(k): {'records': v['records'], 'age': v.get('age'), 'sex': v.get('sex'), 'diagnoses': v.get('diagnoses'),
                         'classes': {c: v['classes'].get(c, 0) for c in CLASSES},
                         'symbols_with_standard_aami_class_not_in_mitbih_mapping': dict(v['extra_symbols']),
                         'other_unmapped_symbols': dict(v['unmapped'])}
                for k, v in sorted(patients.items(), key=lambda kv: (kv[0] is None, kv[0]))}
    totals = Counter()
    for v in pat_rows.values():
        totals.update(v['classes'])
    coverage = {c: {'beats': totals.get(c, 0),
                    'patients_with_any': sum(v['classes'][c] > 0 for v in pat_rows.values()),
                    'patients_with_10_or_more': sum(v['classes'][c] >= 10 for v in pat_rows.values()),
                    'patients_with_50_or_more': sum(v['classes'][c] >= 50 for v in pat_rows.values()),
                    'largest_patient_share': (max(v['classes'][c] for v in pat_rows.values()) / totals[c]) if totals.get(c) else None}
                for c in CLASSES}
    all_extra = Counter()
    all_unmapped = Counter()
    all_excluded = Counter()
    for v in per_record.values():
        all_extra.update(v['unmapped_with_standard_aami_class'])
        all_unmapped.update({s: n for s, n in v['unmapped_symbols'].items() if s not in PROPOSED_EXTRA})
        all_excluded.update(v['excluded_symbols'])
    align = [v['alignment'] for v in per_record.values() if 'alignment' in v]
    result = {
        'role': cfg['role'], 'records': len(per_record), 'patients': len(pat_rows), 'validation_failures': failures,
        'out_of_range_annotations_excluded': {r: v['out_of_range_annotations_excluded'] for r, v in per_record.items()
                                              if v['out_of_range_annotations_excluded']},
        'class_coverage_mitbih_mapping': coverage,
        'symbols_with_standard_aami_class_not_in_mitbih_mapping': {s: {'count': n, 'aami_class': PROPOSED_EXTRA[s][0],
                                                                       'meaning': PROPOSED_EXTRA[s][1]} for s, n in all_extra.items()},
        'other_unmapped_symbols': dict(all_unmapped), 'excluded_non_beat_symbols': dict(all_excluded),
        'lead_compatibility': {
            'lead_used': cfg['lead'], 'records_with_lead': sum(v['checks']['has_lead_II'] for v in per_record.values()),
            'units': sorted({v['alignment']['units'] for v in per_record.values() if 'alignment' in v}),
            'fs_in': cfg['expected_fs'], 'fs_model': pre['fs'],
            'resampling': f"scipy.signal.resample_poly(x, {pre['fs']}, {cfg['expected_fs']}); annotation samples scaled by {pre['fs']}/{cfg['expected_fs']}",
            'median_abs_peak_offset_ms': float(np.median([a['median_abs_peak_offset_ms'] for a in align])),
            'share_peak_within_10ms_median_over_records': float(np.median([a['share_peak_within_10ms'] for a in align])),
            'median_peak_to_peak_mv_over_records': float(np.median([a['median_peak_to_peak_mv'] for a in align])),
            'non_finite_samples_total': int(sum(a['non_finite_samples'] for a in align)),
        },
        'per_patient': pat_rows, 'per_record': per_record,
    }
    out = REPORTS / 'incart'
    out.mkdir(parents=True, exist_ok=True)
    save_json(out / 'coverage.json', result)
    write_md(result, out / 'coverage.md')
    plot_coverage(pat_rows, out / 'abnormal_beats_per_patient.png')
    print((out / 'coverage.md').read_text(encoding='utf-8'))


def write_md(r, path):
    c = r['class_coverage_mitbih_mapping']
    lc = r['lead_compatibility']
    lines = ['# INCART external dataset — coverage and compatibility', '',
             f"**Role:** {r['role']}", '',
             f"{r['records']} records, {r['patients']} patients (patient IDs from the record headers). "
             f"Header validation failures: {r['validation_failures'] or 'none'}.",
             f"Annotations outside the signal (negative sample index, i.e. before the record starts) were excluded from "
             f"all counts: {sum(len(v) for v in r['out_of_range_annotations_excluded'].values())} in "
             f"{len(r['out_of_range_annotations_excluded'])} records "
             f"({', '.join(f'{k}: {v}' for k, v in r['out_of_range_annotations_excluded'].items())}).", '',
             '## Class coverage (MIT-BIH/AAMI mapping of configs/labels.json)', '',
             '| Class | Beats | Patients with ≥1 | ≥10 | ≥50 | Largest single-patient share |', '|---|---:|---:|---:|---:|---:|']
    for k, v in c.items():
        share = 'n/a' if v['largest_patient_share'] is None else f"{v['largest_patient_share']:.0%}"
        lines.append(f"| {k} | {v['beats']} | {v['patients_with_any']} | {v['patients_with_10_or_more']} | "
                     f"{v['patients_with_50_or_more']} | {share} |")
    lines += ['', '**Symbols outside the MIT-BIH mapping that have a standard AAMI class** (not counted above; the external '
              'protocol must decide explicitly whether to include them): ' +
              (', '.join(f"`{s}` {v['meaning']} → {v['aami_class']}: {v['count']}"
                         for s, v in r['symbols_with_standard_aami_class_not_in_mitbih_mapping'].items()) or 'none') + '.',
              f"Other unmapped symbols: {r['other_unmapped_symbols'] or 'none'}. Excluded non-beat symbols: {r['excluded_non_beat_symbols']}.",
              '', '## Lead and sampling compatibility', '',
              f"- Lead {lc['lead_used']} present in {lc['records_with_lead']}/{r['records']} records; units {lc['units']}.",
              f"- INCART is sampled at {lc['fs_in']} Hz; the models expect {lc['fs_model']} Hz. Resampling: {lc['resampling']}.",
              f"- After resampling + the pipeline's band-pass filter, the largest |sample| within ±150 ms lies a median "
              f"{lc['median_abs_peak_offset_ms']:.1f} ms from the annotation; per record, a median "
              f"{lc['share_peak_within_10ms_median_over_records']:.0%} of beats have it within 10 ms.",
              f"- Median beat peak-to-peak amplitude {lc['median_peak_to_peak_mv_over_records']:.2f} mV (MIT-BIH development N beats: 1.96 mV).",
              f"- Non-finite samples: {lc['non_finite_samples_total']}.",
              '- INCART lead II is a standard limb lead II recorded by a 12-lead Holter; MIT-BIH uses a modified lead II (MLII) '
              'with torso electrode placement. Similar axis, not identical: morphology and amplitude can differ.',
              f"- Annotation fiducial: {json.loads((CONFIGS / 'external' / 'incart.json').read_text())['annotation_note']}",
              '- Population: 32 patients (17 M, 15 F, 18–80 y) undergoing tests for coronary artery disease; no pacemakers '
              '(dataset README). Licence ODC-By 1.0, DOI 10.13026/C2V88N.',
              '', '## Per-patient counts (N, S, V, F, Q)', '', '| Patient | Records | Age/Sex | N | S | V | F | Q | Extra AAMI symbols |',
              '|---|---|---|---:|---:|---:|---:|---:|---|']
    for p, v in r['per_patient'].items():
        cl = v['classes']
        lines.append(f"| {p} | {' '.join(v['records'])} | {v['age']}/{v['sex']} | {cl['N']} | {cl['S']} | {cl['V']} | {cl['F']} | "
                     f"{cl['Q']} | {v['symbols_with_standard_aami_class_not_in_mitbih_mapping'] or ''} |")
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def plot_coverage(pat_rows, path):
    pats = list(pat_rows)
    fig, axes = plt.subplots(1, 4, figsize=(16, 4), sharey=False)
    for ax, c in zip(axes, ['S', 'V', 'F', 'Q']):
        vals = [pat_rows[p]['classes'][c] for p in pats]
        ax.bar(range(len(pats)), vals, color='tab:blue')
        ax.set_title(f'{c} beats per INCART patient (total {sum(vals)})')
        ax.set_xticks(range(len(pats)), pats, rotation=90, fontsize=6)
        ax.set_yscale('symlog')
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


if __name__ == '__main__':
    main()
