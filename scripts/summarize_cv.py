"""Summarize development-set CV experiments into reports/cv/summary.{md,json} and figures."""
import _bootstrap  # noqa: F401
import matplotlib
import numpy as np

matplotlib.use('Agg')
import matplotlib.pyplot as plt

from ecgml.common import REPORTS, load_config, load_json, save_json

CLASSES = ['N', 'S', 'V', 'F', 'Q']


def f3(v):
    return 'undef.' if v is None else f'{v:.3f}'


def load_all():
    out = {}
    for name in load_config('cv')['experiments']:
        p = REPORTS / 'cv' / name / 'metrics.json'
        if p.exists():
            out[name] = load_json(p)
    return out


def false_f_by_subject(res):
    rows = res['per_subject']
    false_f = {s: r['predicted']['F'] - round((r['recall']['F'] or 0) * r['support']['F']) for s, r in rows.items()}
    return sorted(((s, n) for s, n in false_f.items() if n > 0), key=lambda x: -x[1])


def main():
    res = load_all()
    lines = ['# Development-set patient-grouped cross-validation', '',
             'Development subjects only (train + validation partitions, 22 subjects, 53,111 beats); 5 folds, each subject '
             'held out exactly once (`data/splits/cv_folds.json`). **The held-out test set is not used here.** '
             'Reference beat locations; uncalibrated scores.', '',
             '"5-class" values average over all classes present in the reference (N, S, V, F and Q; Q has only 8 beats '
             'in the whole development set). "Supported" values (N, S, V, F: classes with >= 50 beats) are supplementary '
             'and always shown next to the 5-class values. Q per-class results are listed separately in section 5.', '',
             '## 1. Pooled out-of-fold results', '',
             '| Experiment | Model | Inputs | F weight | 5-class macro F1 | 5-class bal. acc. | Supported macro F1 | '
             'Supported bal. acc. | Fold macro F1 (mean ± sd) | F1 N | F1 S | F1 V | F1 F | Recall S | Recall V | Recall F |',
             '|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for name, r in res.items():
        p = r['pooled_out_of_fold']
        pc = p['per_class']
        fw = r['folds'][0]['class_weights']['F']
        lines.append(f"| {name} | {r['spec']['model']} | {r['spec']['mode']} | {fw:.2f} | {p['macro_f1']:.3f} | "
                     f"{p['balanced_accuracy']:.3f} | {p['macro_f1_supported_classes']:.3f} | "
                     f"{p['balanced_accuracy_supported_classes']:.3f} | {r['fold_macro_f1']['mean']:.3f} ± "
                     f"{r['fold_macro_f1']['sd']:.3f} | " + ' | '.join(f3(pc[c]['f1']) for c in 'NSVF') + ' | ' +
                     ' | '.join(f3(pc[c]['recall']) for c in 'SVF') + ' |')
    lines += ['', 'F weight shown for fold 1 (weights are recomputed from each fold\'s training subjects; N weight ≈ 0.22).']

    seeds = [n for n in ('cnn_waveform+rr', 'cnn_waveform+rr_seed1', 'cnn_waveform+rr_seed2') if n in res]
    seed_summary = {}
    if len(seeds) > 1:
        def stat(key_fn):
            v = np.array([key_fn(res[n]) for n in seeds], dtype=float)
            return float(v.mean()), float(v.std(ddof=1)), float(v.min()), float(v.max())
        seed_summary = {
            'experiments': seeds,
            'macro_f1_5class': stat(lambda r: r['pooled_out_of_fold']['macro_f1']),
            'macro_f1_supported': stat(lambda r: r['pooled_out_of_fold']['macro_f1_supported_classes']),
            **{f'f1_{c}': stat(lambda r, c=c: r['pooled_out_of_fold']['per_class'][c]['f1']) for c in 'NSVF'},
        }
        lines += ['', f'**Seed variation** (CNN waveform+rr, seeds 42/1/2, identical folds and data): ' + '; '.join(
            f"{k} {m:.3f} ± {s:.3f} (range {lo:.3f}–{hi:.3f})" for k, (m, s, lo, hi) in
            ((k, v) for k, v in seed_summary.items() if k != 'experiments')) +
            '. Differences between CNN variants smaller than this seed spread are not meaningful.']

    paired = paired_fold_differences(res, seeds)
    if paired:
        lines += ['', '**Paired per-fold comparison** (same held-out patients). Each variant minus the reference; reference = '
                  f'mean of the {len(seeds)} waveform+rr seeds for CNN variants, lr_waveform+rr for logistic-regression variants. '
                  'Supported-class (N,S,V,F) macro F1 per fold.', '',
                  '| Variant | Reference | Mean difference | Folds better / 5 | Per-fold differences |', '|---|---|---:|---:|---|']
        for name, p in paired.items():
            lines.append(f"| {name} | {p['reference']} | {p['mean']:+.3f} | {p['better']} | "
                         + ', '.join(f'{d:+.3f}' for d in p['diffs']) + ' |')

    lines += ['', '## 2. Variation between patients (per-subject recall, out-of-fold)', '',
              'Subjects with at least 10 beats of the class. Median [min – max] (number of subjects).', '',
              '| Experiment | N | S | V | F |', '|---|---|---|---|---|']
    for name, r in res.items():
        cells = []
        for c in 'NSVF':
            s = r['per_subject_recall_spread'][c]
            k = s['subjects_with_support>=10']
            cells.append(f"{s['median']:.2f} [{s['min']:.2f} – {s['max']:.2f}] ({k})" if k else 'n/a (0)')
        lines.append(f'| {name} | ' + ' | '.join(cells) + ' |')

    lines += ['', '## 3. Reliance on timing vs waveform (permutation within each held-out fold)', '',
              'Timing features (or waveform + amplitude features) are shuffled across held-out beats; the trained model is unchanged.',
              '', '| Experiment | Variant | 5-class macro F1 | Supported macro F1 | Recall N | Recall S | Recall V | Recall F |',
              '|---|---|---:|---:|---:|---:|---:|---:|']
    for name, r in res.items():
        if r['spec']['mode'] not in ('waveform+rr', 'waveform+rr_no_amplitude') or 'f_weight' in r['spec'] or 'seed' in r['spec']:
            continue
        for v, m in r['permutation_reliance'].items():
            lines.append(f"| {name} | {v} | {m['macro_f1']:.3f} | {m['macro_f1_supported_classes']:.3f} | " +
                         ' | '.join(f3(m['recall'][c]) for c in 'NSVF') + ' |')

    lines += ['', '## 4. F class audit across folds', '',
              'Subject 208 holds 373 of the 415 development F beats; when it is held out, the model sees only ~42 F beats from other subjects.', '',
              '| Experiment | F support | F predicted | F precision | F recall | F recall, subject 208 held out | '
              'F recall, other subjects | Largest false-F sources (subject: beats) |', '|---|---:|---:|---:|---:|---:|---:|---|']
    for name, r in res.items():
        pc = r['pooled_out_of_fold']['per_class']['F']
        s208 = r['per_subject']['subject_208']
        others = [(x['support']['F'], x['recall']['F']) for s, x in r['per_subject'].items() if s != 'subject_208' and x['support']['F']]
        other_rec = sum(n * (rc or 0) for n, rc in others) / max(sum(n for n, _ in others), 1)
        top = ', '.join(f'{s.replace("subject_", "")}: {n}' for s, n in false_f_by_subject(r)[:3])
        lines.append(f"| {name} | {pc['support']} | {pc['predicted']} | {f3(pc['precision'])} | {f3(pc['recall'])} | "
                     f"{f3(s208['recall']['F'])} | {other_rec:.3f} (n={sum(n for n, _ in others)}) | {top} |")

    lines += ['', '## 5. Q (inadequately supported)', '',
              'The development set has 8 Q beats (subjects 101, 203, 208). No reliable Q performance can be established; '
              'counts are shown so that Q is not hidden.', '',
              '| Experiment | Q support | Q predicted | Q precision | Q recall | Q F1 |', '|---|---:|---:|---:|---:|---:|']
    for name, r in res.items():
        q = r['pooled_out_of_fold']['per_class']['Q']
        lines.append(f"| {name} | {q['support']} | {q['predicted']} | {f3(q['precision'])} | {f3(q['recall'])} | {f3(q['f1'])} |")

    out = REPORTS / 'cv'
    (out / 'summary.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    save_json(out / 'summary.json', {'experiments': {n: {'pooled': r['pooled_out_of_fold'], 'fold_macro_f1': r['fold_macro_f1'],
                                                         'per_subject_recall_spread': r['per_subject_recall_spread'],
                                                         'permutation_reliance': r['permutation_reliance']}
                                                     for n, r in res.items()}, 'seed_variation': seed_summary,
                                     'paired_fold_differences_supported_macro_f1': paired})
    plot_subjects(res, out / 'per_subject_recall.png')
    print('\n'.join(lines))


def paired_fold_differences(res, seeds):
    def fold_values(r):
        return np.array(r['fold_macro_f1_supported_classes']['values'], dtype=float)
    out = {}
    cnn_ref = np.mean([fold_values(res[s]) for s in seeds], axis=0) if seeds else None
    for name, r in res.items():
        if name in seeds or name == 'lr_waveform+rr':
            continue
        if r['spec']['model'] == 'cnn' and cnn_ref is not None:
            ref, ref_name = cnn_ref, f'cnn_waveform+rr (mean of {len(seeds)} seeds)'
        elif r['spec']['model'] == 'logreg' and 'lr_waveform+rr' in res:
            ref, ref_name = fold_values(res['lr_waveform+rr']), 'lr_waveform+rr'
        else:
            continue
        d = fold_values(r) - ref
        out[name] = {'reference': ref_name, 'diffs': d.tolist(), 'mean': float(d.mean()), 'better': int((d > 0).sum())}
    if cnn_ref is not None and 'lr_waveform+rr' in res:
        d = cnn_ref - fold_values(res['lr_waveform+rr'])
        out[f'cnn_waveform+rr (mean of {len(seeds)} seeds)'] = {'reference': 'lr_waveform+rr', 'diffs': d.tolist(),
                                                                'mean': float(d.mean()), 'better': int((d > 0).sum())}
    return out


def plot_subjects(res, path):
    names = [n for n in ('lr_waveform', 'lr_rr', 'lr_waveform+rr', 'cnn_waveform', 'cnn_rr', 'cnn_waveform+rr') if n in res]
    if not names:
        return
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), sharey=True)
    for ax, c in zip(axes, 'SVF'):
        for i, n in enumerate(names):
            vals = [(s, x['recall'][c], x['support'][c]) for s, x in res[n]['per_subject'].items() if x['support'][c] >= 10]
            ax.scatter([i] * len(vals), [v for _, v, _ in vals], s=[8 + 3 * np.sqrt(k) for *_, k in vals], alpha=0.6)
            if vals:
                ax.hlines(np.median([v for _, v, _ in vals]), i - 0.3, i + 0.3, color='k')
        ax.set_xticks(range(len(names)), names, rotation=35, ha='right', fontsize=8)
        ax.set_title(f'{c}: per-subject recall (subjects with >= 10 {c} beats)')
        ax.set_ylim(-0.05, 1.05)
    axes[0].set_ylabel('out-of-fold recall (dot size ~ sqrt(support); bar = median)')
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


if __name__ == '__main__':
    main()
