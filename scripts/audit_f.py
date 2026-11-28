"""Audit of the F (fusion) class: label mapping, patient concentration, preprocessing, class weights, confusion.

Uses development data (train + validation) for everything that involves signals or model predictions.
Test-partition information is limited to annotation COUNTS per record (from the data audit), not signals or predictions.
"""
from collections import Counter

import _bootstrap  # noqa: F401
import matplotlib
import numpy as np

matplotlib.use('Agg')
import matplotlib.pyplot as plt

from ecgml.common import DATA, MODELS, REPORTS, load_config, load_json, save_json
from ecgml.cv import development_data
from ecgml.features import class_weights, zscore
from ecgml.inference import BeatClassifier
from ecgml.labels import LabelMap
from ecgml.reporting import load_partition

F = 3


def main():
    out = REPORTS / 'audit'
    out.mkdir(parents=True, exist_ok=True)
    pre = load_config('preprocess')
    labels = LabelMap()
    audit = {r['record']: r for r in load_json(REPORTS / 'data' / 'data_audit.json')['records']}
    manifest = load_json(DATA / 'splits' / 'split_manifest.json')['partitions']
    result, md = {}, ['# F (fusion) class audit', '']

    # 1. Label mapping
    f_symbols = [s for s, i in labels.symbol_to_index.items() if i == F]
    other_fusion = {s: labels.exclusion_reason(s) or labels.classes[labels.index(s)] for s in ('f',)}
    result['mapping'] = {'symbols_mapped_to_F': f_symbols, 'paced_fusion_f_maps_to': other_fusion['f']}
    md += ['## 1. Label mapping', '',
           f"Only symbol `F` (fusion of ventricular and normal beat) maps to class F: {f_symbols}. "
           f"Symbol `f` (fusion of paced and normal) maps to {other_fusion['f']}, as in de Chazal et al. (2004) Table I. "
           'This matches the configuration and the unit test `test_exact_aami_mapping`.', '']

    # 2. Where the F beats are (annotation counts; all partitions)
    per_part = {}
    for part, p in manifest.items():
        counts = {r: audit[r]['symbol_counts'].get('F', 0) for r in p['records']}
        total = sum(counts.values())
        top = max(counts, key=counts.get)
        per_part[part] = {'F_annotations': total, 'records_with_F': sum(v > 0 for v in counts.values()),
                          'largest_record': top, 'largest_share': counts[top] / total if total else None,
                          'by_record': {r: v for r, v in sorted(counts.items(), key=lambda x: -x[1]) if v}}
    result['concentration'] = per_part
    md += ['## 2. Patient concentration (annotation counts)', '',
           '| Partition | F annotations | Records with F | Largest record | Its share |', '|---|---:|---:|---|---:|']
    for part, v in per_part.items():
        md.append(f"| {part} | {v['F_annotations']} | {v['records_with_F']} | {v['largest_record']} | {v['largest_share']:.0%} |")
    md += ['', 'F is dominated by a single patient on **both** sides of the split: record 208 in training and record 213 in the test set. '
           'The effective number of independent F "examples" is about one patient per side, so neither training nor '
           'evaluation of F generalization is well supported by MIT-BIH under a patient-disjoint split.', '']

    # 3. Preprocessing checks on development beats
    dev = development_data()
    windows, y, rec = dev['windows_mv'], dev['y'], dev['record']
    p0 = pre['window']['pre_samples']
    lo, hi = p0 - int(0.15 * pre['fs']), p0 + int(0.15 * pre['fs'])
    peak_offset_ms = (np.abs(windows[:, lo:hi]).argmax(1) + lo - p0) * 1000 / pre['fs']
    ptp = windows.max(1) - windows.min(1)
    groups = {'F, record 208': (y == F) & (rec == '208'), 'F, other development records': (y == F) & (rec != '208'),
              'N, record 208': (y == 0) & (rec == '208'), 'N, all development records': y == 0,
              'V, all development records': y == 2}
    prep = {}
    for name, m in groups.items():
        prep[name] = {'beats': int(m.sum()), 'median_peak_offset_ms': float(np.median(peak_offset_ms[m])),
                      'iqr_peak_offset_ms': [float(np.percentile(peak_offset_ms[m], 25)), float(np.percentile(peak_offset_ms[m], 75))],
                      'median_peak_to_peak_mv': float(np.median(ptp[m])),
                      'median_post_rr_s': float(np.median(dev['timing'][m, 1])),
                      'share_next_beat_inside_window': float(np.mean(dev['timing'][m, 1] * 1000 < 461)),
                      'windows_finite': bool(np.isfinite(windows[m]).all())}
    result['preprocessing'] = prep
    md += ['## 3. Preprocessing checks (development beats)', '',
           'Offset of the largest absolute filtered sample within ±150 ms of the annotation, and peak-to-peak amplitude.', '',
           '| Group | Beats | Median peak offset (ms) [IQR] | Median peak-to-peak (mV) | Median post-RR (s) | Next beat inside window |',
           '|---|---:|---|---:|---:|---:|']
    for name, v in prep.items():
        md.append(f"| {name} | {v['beats']} | {v['median_peak_offset_ms']:.1f} [{v['iqr_peak_offset_ms'][0]:.1f}, "
                  f"{v['iqr_peak_offset_ms'][1]:.1f}] | {v['median_peak_to_peak_mv']:.2f} | {v['median_post_rr_s']:.3f} | "
                  f"{v['share_next_beat_inside_window']:.0%} |")
    md += ['', 'The 256-sample window ends 461 ms after the beat. When the next beat comes sooner, part of it is inside the '
           'window (see `f_templates_development.png`: the record-208 F template rises again near +420 ms). '
           'The window therefore also carries patient-specific rhythm context, not only the fusion morphology.']
    off208 = prep['F, record 208']
    md += ['', f"All windows are finite. Peaks lie within a few samples of the annotation in every group; record 208's F beats "
           f"sit slightly later (median {off208['median_peak_offset_ms']:.1f} ms, upper quartile {off208['iqr_peak_offset_ms'][1]:.1f} ms; "
           '1 sample = 2.8 ms), a small patient-specific difference rather than a preprocessing fault. The same filter and '
           'window are applied to every class and record; nothing in preprocessing depends on the label.', '']
    plot_templates(windows, y, rec, pre, out / 'f_templates_development.png')

    # 4. Class weights
    train = load_partition('train')
    w10 = class_weights(train['y'].astype(int), 5, load_config('cnn')['max_class_weight'])
    raw = class_weights(train['y'].astype(int), 5, np.inf)
    result['class_weights'] = {'uncapped_balanced': dict(zip(labels.classes, raw.tolist())),
                               'used_cap_10': dict(zip(labels.classes, w10.tolist()))}
    md += ['## 4. Class weights (training partition)', '',
           f"Uncapped balanced weights: {', '.join(f'{c} {v:.2f}' for c, v in zip(labels.classes, raw))}. "
           f"Used (cap 10): {', '.join(f'{c} {v:.2f}' for c, v in zip(labels.classes, w10))}. "
           f"Each F beat therefore counts {w10[F] / w10[0]:.0f}× an N beat, and almost all of that weight lands on one patient's beats (208). "
           'Lower F weights are compared in the development cross-validation (section 6).', '']

    # 5. Validation confusion of the selected model (development data, no test)
    val = load_partition('validation')
    clf = BeatClassifier.load(MODELS / 'selected')
    pred = clf.predict(val['windows_mv'], val['timing'])
    false_f = Counter(zip(val['record'][(pred == F) & (val['y'] != F)], val['symbol'][(pred == F) & (val['y'] != F)]))
    result['validation_false_F_sources'] = {f'{r}:{s}': n for (r, s), n in false_f.most_common()}
    md += ['## 5. Selected CNN on the validation partition', '',
           f"F predicted {int((pred == F).sum())} times for {int((val['y'] == F).sum())} reference F beats "
           f"({int(((pred == F) & (val['y'] == F)).sum())} correct). False-F sources (record: reference symbol → beats): " +
           ', '.join(f'{r}:{s} → {n}' for (r, s), n in false_f.most_common(6)) + '.',
           'Bundle-branch-block beats (`L`, `R`) and normal beats of patients whose QRS looks unlike the training N beats '
           'are pushed into F, the class with the largest weight per beat and the least patient diversity. The same '
           'pattern appeared on the held-out test set (233, 117, 234, 231 `R`, 214 `L`; see reports/RESULTS.md).', '']

    # 6. Cross-validation F comparison (if available)
    cv_rows = []
    for name in load_config('cv')['experiments']:
        p = REPORTS / 'cv' / name / 'metrics.json'
        if not p.exists():
            continue
        r = load_json(p)
        pc = r['pooled_out_of_fold']['per_class']['F']
        cv_rows.append({'experiment': name, 'F_weight_fold1': r['folds'][0]['class_weights']['F'],
                        'F_predicted': pc['predicted'], 'F_precision': pc['precision'], 'F_recall': pc['recall'], 'F_f1': pc['f1'],
                        'F_recall_subject_208': r['per_subject']['subject_208']['recall']['F'],
                        'macro_f1_5class': r['pooled_out_of_fold']['macro_f1'],
                        'macro_f1_supported': r['pooled_out_of_fold']['macro_f1_supported_classes']})
    result['cv_f_comparison'] = cv_rows
    ref = REPORTS / 'cv' / 'cnn_waveform+rr' / 'oof.npz'
    if ref.exists():
        with np.load(ref) as o:
            pred_f = {v: o[f'scores_{v}'].argmax(1) == F for v in ('intact', 'timing_permuted', 'waveform_permuted')}
            false_f = pred_f['intact'] & (o['y'] != F)
            subj, n = Counter(o['subject'][false_f]).most_common(1)[0]
            m = o['subject'] == subj
            result['cv_largest_false_F_subject'] = {
                'subject': str(subj), 'beats': int(m.sum()), 'false_F': int(n),
                'reference_classes': dict(Counter(np.array(labels.classes)[o['y'][m]].tolist())),
                'predicted_F_when_timing_permuted': int(pred_f['timing_permuted'][m].sum()),
                'predicted_F_when_waveform_permuted': int(pred_f['waveform_permuted'][m].sum())}
    if cv_rows:
        md += ['## 6. Lower F weights — development cross-validation (each subject held out once)', '',
               '| Experiment | F weight | F predicted | F precision | F recall | F recall, 208 held out | 5-class macro F1 | Supported macro F1 |',
               '|---|---:|---:|---:|---:|---:|---:|---:|']
        fmt = lambda v: 'undef.' if v is None else f'{v:.3f}'  # noqa: E731
        for c in cv_rows:
            md.append(f"| {c['experiment']} | {c['F_weight_fold1']:.2f} | {c['F_predicted']} | {fmt(c['F_precision'])} | "
                      f"{fmt(c['F_recall'])} | {fmt(c['F_recall_subject_208'])} | {c['macro_f1_5class']:.3f} | {c['macro_f1_supported']:.3f} |")
        lf = result.get('cv_largest_false_F_subject')
        if lf:
            md += ['', f"Largest false-F source for the reference CNN (waveform+rr) in CV: {lf['subject']} — {lf['false_F']} of "
                   f"{lf['beats']} beats called F (reference classes {lf['reference_classes']}). With timing permuted the model "
                   f"still calls {lf['predicted_F_when_timing_permuted']} of them F; with waveforms permuted, "
                   f"{lf['predicted_F_when_waveform_permuted']}. The false F is driven mainly by this patient's waveform shape "
                   '(see the record-122 N template in `f_templates_development.png`), i.e. the learned "F" is a '
                   'patient-specific morphology, not fusion.']
    save_json(out / 'f_audit.json', result)
    (out / 'f_audit.md').write_text('\n'.join(md) + '\n', encoding='utf-8')
    print('\n'.join(md))


def plot_templates(windows, y, rec, pre, path):
    z = zscore(windows)
    t = (np.arange(z.shape[1]) - pre['window']['pre_samples']) / pre['fs'] * 1000
    f_records = [r for r, n in Counter(rec[y == F]).most_common() if n >= 5]
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.5), sharey=True)
    for r in f_records:
        m = (y == F) & (rec == r)
        axes[0].plot(t, z[m].mean(0), lw=1.2, label=f'F, rec {r} (n={m.sum()})')
    axes[0].set_title('Mean z-scored F beat per development record (>= 5 F beats)')
    for label, m in (('N, rec 208', (y == 0) & (rec == '208')), ('N, all dev', y == 0), ('V, all dev', y == 2),
                     ('F, rec 208', (y == F) & (rec == '208')), ('N, rec 122', (y == 0) & (rec == '122'))):
        axes[1].plot(t, z[m].mean(0), lw=1.2, label=f'{label} (n={m.sum()})')
    axes[1].set_title('Record 208 F vs class templates')
    for ax in axes:
        ax.axvline(0, color='0.8', lw=0.8)
        ax.set_xlabel('ms from reference beat')
        ax.legend(fontsize=8)
    axes[0].set_ylabel('z-score')
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


if __name__ == '__main__':
    main()
