"""Phase-4 per-patient / per-class / S-scorecard tables and confusion figures from saved run summaries."""
import csv

import _bootstrap  # noqa: F401
import matplotlib
import numpy as np

matplotlib.use('Agg')
import matplotlib.pyplot as plt

from ecgml.common import load_json, save_json
from ecgml.p4engine import CLASSES, P4

KEY = ['R-NC', 'R-C0', 'R-C1', 'E103', 'E201', 'E602', 'L201', 'L602', 'X701']
OUT = P4 / 'reports'


def main():
    (OUT / 'per_patient').mkdir(parents=True, exist_ok=True)
    s = {e: load_json(P4 / 'runs' / e / 'summary.json') for e in KEY}
    # per-patient CSV per experiment (seed-averaged recall, class counts)
    for e, summ in s.items():
        with open(OUT / 'per_patient' / f'{e}.csv', 'w', newline='', encoding='utf-8') as f:
            w = csv.writer(f)
            w.writerow(['patient'] + [f'n_{c}' for c in CLASSES] + [f'recall_{c}' for c in CLASSES] + ['S_to_N', 'N_to_S', 'macro_f1'])
            for p, r in summ['per_patient'].items():
                w.writerow([p.replace('subject_', '')] + [r['support'][c] for c in CLASSES] +
                           ['' if r['recall'][c] is None else round(r['recall'][c], 4) for c in CLASSES] +
                           [round(r['S_to_N'], 1), round(r['N_to_S'], 1), round(r['macro_f1'], 4)])
    # cross-experiment per-patient comparison (key classes)
    lines = ['# Per-patient comparison (out-of-fold, seed-averaged recall; patients with >= 10 beats of the class)', '',
             '| Patient | n N/S/V/F | ' + ' | '.join(KEY) + ' |', '|---|---|' + '---|' * len(KEY)]
    patients = list(s['R-NC']['per_patient'])
    for c in ('S', 'N', 'V'):
        lines.append(f'| **{c} recall** | | ' + ' | '.join('' for _ in KEY) + ' |')
        for p in patients:
            sup = s['R-NC']['per_patient'][p]['support']
            if sup[c] < 10:
                continue
            vals = [s[e]['per_patient'][p]['recall'][c] for e in KEY]
            lines.append(f"| {p.replace('subject_', '')} | {sup['N']}/{sup['S']}/{sup['V']}/{sup['F']} | " +
                         ' | '.join('' if v is None else f'{v:.2f}' for v in vals) + ' |')
    lines += ['', '**False S on normal beats (N→S beats, seed-averaged)** for patients with the most:', '',
              '| Patient | ' + ' | '.join(KEY) + ' |', '|---|' + '---|' * len(KEY)]
    worst = sorted(patients, key=lambda p: -max(s[e]['per_patient'][p]['N_to_S'] for e in KEY))[:8]
    for p in worst:
        lines.append(f"| {p.replace('subject_', '')} | " + ' | '.join(f"{s[e]['per_patient'][p]['N_to_S']:.0f}" for e in KEY) + ' |')
    (OUT / 'PHASE4_PER_PATIENT.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    # per-class + S scorecard
    pc = ['# Per-class and S-sensitivity scorecard (out-of-fold, development patients; mean ± SD over seeds)', '',
          '| Experiment | Class | Precision | Recall | F1 |', '|---|---|---:|---:|---:|']
    for e in KEY:
        m = s[e]['metrics']
        for c, keys in (('N', (None, None, 'N_f1')), ('S', ('S_precision', 'S_recall', 'S_f1')), ('V', ('V_precision', 'V_recall', 'V_f1'))):
            vals = ['' if k is None else f"{m[k]['mean']:.3f} ± {m[k]['sd']:.3f}" for k in keys]
            pc.append(f'| {e if c == "N" else ""} | {c} | ' + ' | '.join(vals) + ' |')
        pc.append(f"| | F | | 208 held out {m['F_recall_208']['mean']:.3f}; other patients {m['F_recall_other']['mean']:.3f} | {m['F_f1']['mean']:.3f} |")
        pc.append(f"| | Q | | correct {m['Q_correct']['mean']:.1f} of 8 | predicted {m['Q_predicted']['mean']:.0f} |")
    pc += ['', '## S scorecard', '', '| Experiment | S precision | S recall | S F1 | S→N beats | N→S rate | N false-positive rate | S recall per fold |',
           '|---|---:|---:|---:|---:|---:|---:|---|']
    for e in KEY:
        m = s[e]['metrics']
        pc.append(f"| {e} | {m['S_precision']['mean']:.3f} | {m['S_recall']['mean']:.3f} ± {m['S_recall']['sd']:.3f} | "
                  f"{m['S_f1']['mean']:.3f} | {m['S_to_N']['mean']:.0f} | {m['N_to_S_rate']['mean']:.4f} | "
                  f"{m['N_false_positive_rate']['mean']:.3f} | {', '.join(f'{x:.2f}' for x in s[e]['fold_S_recall'])} |")
    (OUT / 'PHASE4_PER_CLASS_AND_S_SCORECARD.md').write_text('\n'.join(pc) + '\n', encoding='utf-8')
    # confusion figure
    show = ['R-NC', 'R-C1', 'E201', 'E602', 'L602', 'X701']
    fig, axes = plt.subplots(1, len(show), figsize=(4 * len(show), 4))
    for ax, e in zip(axes, show):
        cm = np.array(s[e]['confusion_sum'], float)
        norm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
        ax.imshow(norm, cmap='Blues', vmin=0, vmax=1)
        for i in range(5):
            for j in range(5):
                ax.text(j, i, f'{norm[i, j]:.2f}', ha='center', va='center', fontsize=8, color='white' if norm[i, j] > 0.6 else 'black')
        ax.set_xticks(range(5), CLASSES)
        ax.set_yticks(range(5), CLASSES)
        ax.set_title(f"{e} (row-normalised, {len(s[e]['runs'])} run(s))", fontsize=9)
        ax.set_xlabel('predicted')
    axes[0].set_ylabel('reference')
    fig.tight_layout()
    fig.savefig(OUT / 'PHASE4_confusion_matrices.png', dpi=110)
    plt.close(fig)
    save_json(OUT / 'phase4_key_summaries.json', {e: {'metrics': s[e]['metrics'], 'fold_supported_macro_f1': s[e]['fold_supported_macro_f1'],
                                                      'fold_S_recall': s[e]['fold_S_recall'], 'timing': s[e]['timing'],
                                                      'flags': s[e]['flags']} for e in KEY})
    print('tables written to', OUT)


if __name__ == '__main__':
    main()
