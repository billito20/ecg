"""Phase 3 comparison report from saved metrics: reports/phase3/PHASE3_REPORT.md + phase3_summary.json.

Original baseline = reports/cv/{lr_waveform+rr, cnn_waveform+rr[,_seed1,_seed2]} (same folds, beats, code path).
Phase-3 variants  = reports/phase3/cv/{lr_<variant>, cnn_<variant>_s<seed>}.
Development patients only; INCART coverage is read from reports/incart/coverage.json if present.
"""
import _bootstrap  # noqa: F401
import matplotlib
import numpy as np

matplotlib.use('Agg')
import matplotlib.pyplot as plt

from ecgml.common import REPORTS, load_config, load_json, save_json

CLASSES = ['N', 'S', 'V', 'F', 'Q']
LABEL = {'original': 'Original (zero-phase, +461 ms, post-RR)', 'patient_relative': 'Original + patient-relative',
         'window350': 'Window +350 ms', 'window350_no_post_rr': 'Window +350 ms, no post-RR',
         'causal': 'Causal (causal filter, +350 ms, no post-RR)', 'causal_patient_relative': 'Combined: causal + patient-relative'}
STEPS = [('patient_relative', 'original', 'Patient-relative features (non-causal inputs)'),
         ('window350', 'original', 'Shorter window (+461 → +350 ms)'),
         ('window350_no_post_rr', 'window350', 'Remove post-RR (next-beat timing)'),
         ('causal', 'window350_no_post_rr', 'Causal filter instead of zero-phase'),
         ('causal', 'original', 'All causal changes together'),
         ('causal_patient_relative', 'causal', 'Patient-relative features (causal inputs)'),
         ('causal_patient_relative', 'original', 'Combined vs original')]


def runs(variant, model, p3):
    reuse = p3['variants'].get(variant, {}).get('reuse_cv', {})
    if variant == 'original_cpu_reference':
        paths = [REPORTS / 'cv' / n / 'metrics.json' for n in p3['variants']['original']['cpu_reference_cnn']]
    elif model in reuse:
        paths = [REPORTS / 'cv' / n / 'metrics.json' for n in reuse[model]]
    elif model == 'logreg':
        paths = [REPORTS / 'phase3' / 'cv' / f'lr_{variant}' / 'metrics.json']
    else:
        paths = [REPORTS / 'phase3' / 'cv' / f'cnn_{variant}_s{s}' / 'metrics.json' for s in p3['seeds']]
    return [load_json(p) for p in paths if p.exists()], len(paths)


def stats(values):
    v = np.array([np.nan if x is None else x for x in values], dtype=float)
    return {'mean': float(np.nanmean(v)) if np.isfinite(v).any() else None,
            'sd': float(np.nanstd(v, ddof=1)) if np.isfinite(v).sum() > 1 else (0.0 if np.isfinite(v).sum() == 1 else None),
            'n': int(np.isfinite(v).sum())}


def summarize(rs):
    p = [r['pooled_out_of_fold'] for r in rs]
    out = {'runs': len(rs),
           'macro_f1_5class': stats([x['macro_f1'] for x in p]),
           'balanced_accuracy_5class': stats([x['balanced_accuracy'] for x in p]),
           'macro_f1_supported': stats([x['macro_f1_supported_classes'] for x in p]),
           'balanced_accuracy_supported': stats([x['balanced_accuracy_supported_classes'] for x in p]),
           'accuracy': stats([x['accuracy'] for x in p]),
           'per_class': {c: {m: stats([x['per_class'][c][m] for x in p]) for m in ('precision', 'recall', 'f1', 'predicted')}
                         for c in CLASSES},
           'support': {c: p[0]['per_class'][c]['support'] for c in CLASSES} if p else {},
           'fold_supported': np.mean([r['fold_macro_f1_supported_classes']['values'] for r in rs], axis=0).tolist() if rs else None,
           'fold_5class': np.mean([r['fold_macro_f1']['values'] for r in rs], axis=0).tolist() if rs else None,
           'confusion_sum': np.sum([x['confusion_matrix'] for x in p], axis=0).tolist() if p else None}
    subj = {}
    for r in rs:
        for s, row in r['per_subject'].items():
            d = subj.setdefault(s, {'support': row['support'], 'recall': {c: [] for c in CLASSES}, 'macro_f1': []})
            d['macro_f1'].append(row['macro_f1'])
            for c in CLASSES:
                d['recall'][c].append(row['recall'][c])
    out['per_subject'] = {s: {'support': d['support'], 'macro_f1': float(np.mean(d['macro_f1'])),
                              'recall': {c: (None if any(v is None for v in d['recall'][c]) else float(np.mean(d['recall'][c])))
                                         for c in CLASSES}} for s, d in subj.items()}
    return out


def fmt(s, digits=3):
    if s is None or s.get('mean') is None:
        return 'n/a'
    return f"{s['mean']:.{digits}f}" + (f" ± {s['sd']:.{digits}f}" if s['n'] > 1 else '')


def main():
    p3 = load_config('phase3')
    variants = list(p3['variants'])
    summary, missing = {}, []
    for model in ('logreg', 'cnn'):
        for v in variants:
            rs, expected = runs(v, model, p3)
            if len(rs) < expected:
                missing.append(f'{model}/{v}: {len(rs)}/{expected} runs')
            if rs:
                summary[f'{model}/{v}'] = summarize(rs)

    L = ['# Phase 3 — generalisation experiments (development patients, 5-fold patient-grouped CV)', '',
         'All numbers are pooled out-of-fold predictions on the 22 MIT-BIH development patients (53,111 beats; identical '
         'beats, labels and folds in every row). The frozen MIT-BIH test result is unchanged and was not re-used. '
         'INCART was not used for any experiment. Reference beat locations; uncalibrated scores; not a medical device, '
         'not validated for real-time use.', '',
         f"Config version {p3['version']}. CNN rows: mean ± SD over 3 seeds (42, 1, 2), trained on the "
         f"{p3.get('cnn_device', 'cpu').upper()} (all CNN rows on the same device). Logistic regression (CPU) is deterministic (one run; SD 0 by construction). "
         '"5-class" averages all classes present (Q: 8 beats). "Supported" (N, S, V, F) is supplementary.', '']
    if missing:
        L += [f'**Incomplete:** {"; ".join(missing)}.', '']
    for model, title in (('logreg', 'Logistic regression'), ('cnn', 'Compact CNN')):
        L += [f'## {title}', '', '| Configuration | 5-class macro F1 | 5-class bal. acc. | Supported macro F1 | '
              'Supported bal. acc. | Accuracy |', '|---|---:|---:|---:|---:|---:|']
        for v in variants:
            s = summary.get(f'{model}/{v}')
            if s:
                L.append(f"| {LABEL[v]} | {fmt(s['macro_f1_5class'])} | {fmt(s['balanced_accuracy_5class'])} | "
                         f"{fmt(s['macro_f1_supported'])} | {fmt(s['balanced_accuracy_supported'])} | {fmt(s['accuracy'])} |")
        L += ['', f'Per-class precision / recall / F1 ({title}); support N 47,883, S 998, V 3,807, F 415, Q 8:', '',
              '| Configuration | Class | Precision | Recall | F1 | Predicted |', '|---|---|---:|---:|---:|---:|']
        for v in variants:
            s = summary.get(f'{model}/{v}')
            if not s:
                continue
            for c in CLASSES:
                pc = s['per_class'][c]
                L.append(f"| {LABEL[v] if c == 'N' else ''} | {c} | {fmt(pc['precision'])} | {fmt(pc['recall'])} | "
                         f"{fmt(pc['f1'])} | {fmt(pc['predicted'], 0)} |")
        L += ['', f'Paired per-fold differences ({title}; supported macro F1, same held-out patients; CNN seed-averaged per fold):',
              '', '| Change | Compared with | Mean Δ | Folds better | Per-fold Δ | Δ 5-class macro F1 (pooled) |',
              '|---|---|---:|---:|---|---:|']
        for a, b, desc in STEPS:
            sa, sb = summary.get(f'{model}/{a}'), summary.get(f'{model}/{b}')
            if not (sa and sb):
                continue
            d = np.array(sa['fold_supported']) - np.array(sb['fold_supported'])
            d5 = sa['macro_f1_5class']['mean'] - sb['macro_f1_5class']['mean']
            L.append(f"| {desc} | {LABEL[b]} | {d.mean():+.3f} | {(d > 0).sum()}/5 | {', '.join(f'{x:+.3f}' for x in d)} | {d5:+.3f} |")
        L.append('')

    cpu_rs, _ = runs('original_cpu_reference', 'cnn', p3)
    if cpu_rs and summary.get('cnn/original'):
        cpu = summarize(cpu_rs)
        summary['cnn/original_cpu_reference'] = cpu
        g = summary['cnn/original']
        d = np.array(g['fold_supported']) - np.array(cpu['fold_supported'])
        L += ['## Device effect (original configuration, CNN, same seeds/folds/data)', '',
              '| Device | 5-class macro F1 | Supported macro F1 | Supported bal. acc. | F1 S | F1 V |', '|---|---:|---:|---:|---:|---:|',
              f"| CPU (phase 2, deterministic) | {fmt(cpu['macro_f1_5class'])} | {fmt(cpu['macro_f1_supported'])} | "
              f"{fmt(cpu['balanced_accuracy_supported'])} | {fmt(cpu['per_class']['S']['f1'])} | {fmt(cpu['per_class']['V']['f1'])} |",
              f"| GPU (phase 3) | {fmt(g['macro_f1_5class'])} | {fmt(g['macro_f1_supported'])} | "
              f"{fmt(g['balanced_accuracy_supported'])} | {fmt(g['per_class']['S']['f1'])} | {fmt(g['per_class']['V']['f1'])} |",
              '', f"Paired per-fold difference GPU − CPU (supported macro F1, seed-averaged): {d.mean():+.3f} "
              f"({', '.join(f'{x:+.3f}' for x in d)}). All CNN comparisons above use GPU runs only.", '']

    # per-patient
    L += ['## Per-patient results (out-of-fold, CNN seed-averaged)', '',
          'Recall per patient for classes with ≥ 10 beats in that patient; class counts in brackets.', '']
    a, b = summary.get('cnn/original'), summary.get('cnn/causal_patient_relative')
    c_ = summary.get('cnn/patient_relative')
    if a:
        L += ['| Patient | N | S | V | F | Q | N recall: original / +PR / combined | S recall: original / +PR / combined | '
              'V recall: original / +PR / combined | macro F1: original / combined |', '|---|---:|---:|---:|---:|---:|---|---|---|---|']
        def rec(s, subj, cl):
            if not s or subj not in s['per_subject']:
                return 'n/a'
            r = s['per_subject'][subj]
            return 'n/a' if r['support'][cl] < 10 or r['recall'][cl] is None else f"{r['recall'][cl]:.2f}"
        for subj in sorted(a['per_subject'], key=lambda x: x):
            sup = a['per_subject'][subj]['support']
            L.append(f"| {subj.replace('subject_', '')} | " + ' | '.join(str(sup[c]) for c in CLASSES) + ' | ' +
                     ' | '.join(f'{rec(a, subj, cl)} / {rec(c_, subj, cl)} / {rec(b, subj, cl)}' for cl in 'NSV') +
                     f" | {a['per_subject'][subj]['macro_f1']:.2f} / " +
                     (f"{b['per_subject'][subj]['macro_f1']:.2f}" if b else 'n/a') + ' |')
        L.append('')

    # unsupported classes
    L += ['## Unsupported classes', '',
          '- **F**: 415 development beats, 373 from one patient (208). F results below are reported but cannot establish '
          'fusion-beat detection.', '- **Q**: 8 development beats. No Q performance can be established.', '',
          '| Model | Configuration | F precision | F recall | F predicted | Q recall | Q predicted |', '|---|---|---:|---:|---:|---:|---:|']
    for key, s in summary.items():
        model, v = key.split('/')
        if v not in LABEL:
            continue
        L.append(f"| {model} | {LABEL[v]} | {fmt(s['per_class']['F']['precision'])} | {fmt(s['per_class']['F']['recall'])} | "
                 f"{fmt(s['per_class']['F']['predicted'], 0)} | {fmt(s['per_class']['Q']['recall'])} | {fmt(s['per_class']['Q']['predicted'], 0)} |")
    L.append('')

    inc = REPORTS / 'incart' / 'coverage.json'
    if inc.exists():
        r = load_json(inc)
        L += ['## INCART external dataset (coverage only; no model evaluated)', '',
              f"{r['records']} records from {r['patients']} patients. Details: [incart/coverage.md](../incart/coverage.md).", '',
              '| Class | Beats | Patients ≥1 | ≥10 | ≥50 | Largest single-patient share |', '|---|---:|---:|---:|---:|---:|']
        for k, v in r['class_coverage_mitbih_mapping'].items():
            share = 'n/a' if v['largest_patient_share'] is None else f"{v['largest_patient_share']:.0%}"
            L.append(f"| {k} | {v['beats']} | {v['patients_with_any']} | {v['patients_with_10_or_more']} | {v['patients_with_50_or_more']} | {share} |")
        L.append('')
    out = REPORTS / 'phase3'
    (out / 'PHASE3_TABLES.md').write_text('\n'.join(L) + '\n', encoding='utf-8')
    save_json(out / 'phase3_summary.json', {'summary': summary, 'missing': missing})
    plot_confusions(summary, out / 'confusion_matrices.png')
    print('\n'.join(L))


def plot_confusions(summary, path):
    keys = [k for k in ('logreg/original', 'logreg/causal_patient_relative', 'cnn/original', 'cnn/causal_patient_relative')
            if k in summary]
    if not keys:
        return
    fig, axes = plt.subplots(1, len(keys), figsize=(4.3 * len(keys), 4))
    axes = np.atleast_1d(axes)
    for ax, k in zip(axes, keys):
        cm = np.array(summary[k]['confusion_sum'], dtype=float)
        norm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
        ax.imshow(norm, cmap='Blues', vmin=0, vmax=1)
        for i in range(5):
            for j in range(5):
                ax.text(j, i, f'{norm[i, j]:.2f}', ha='center', va='center', fontsize=8, color='white' if norm[i, j] > 0.6 else 'black')
        ax.set_xticks(range(5), CLASSES)
        ax.set_yticks(range(5), CLASSES)
        ax.set_title(f"{k}\n(row-normalised, summed over {summary[k]['runs']} run(s))", fontsize=9)
        ax.set_xlabel('predicted')
        ax.set_ylabel('reference')
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


if __name__ == '__main__':
    main()
