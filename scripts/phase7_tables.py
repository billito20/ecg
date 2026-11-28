"""Phase 7: Markdown tables for the report, generated from phase7/reports/*.csv and the analysis JSON.

    .venv-ml\\Scripts\\python.exe scripts\\phase7_tables.py   -> phase7/data_analysis/tables.md
"""
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REP, DAT = ROOT / 'phase7' / 'reports', ROOT / 'phase7' / 'data_analysis'
J = json.loads((DAT / 'phase7_analysis.json').read_text(encoding='utf-8'))
out = []


def rd(name):
    with open(REP / name, encoding='utf-8') as f:
        return list(csv.DictReader(f))


def f(x, d=4, sign=False):
    if x in ('', None):
        return '—'
    x = float(x)
    return f'{x:+.{d}f}' if sign else f'{x:.{d}f}'


def table(title, header, rows):
    out.append(f'\n### {title}\n')
    out.append('| ' + ' | '.join(header) + ' |')
    out.append('|' + '|'.join('---' if i == 0 else '---:' for i in range(len(header))) + '|')
    out.extend('| ' + ' | '.join(str(c) for c in r) + ' |' for r in rows)


DECISION = {
    ('P7-H0', 'selection'): 'reject as a stand-alone model', ('P7-H0', 'confirmation'): 'reject as a stand-alone model',
    ('P7-SW', 'selection'): 'gates fail on selection (G3)', ('P7-SW', 'confirmation'): 'gates pass on confirmation',
    ('P7-D1', 'selection'): 'reject (G3: 3/5 folds); confirmation not run',
    ('P7-C2', 'selection'): 'characterisation; worse than MLII',
}
ex = rd('PHASE7_EXPERIMENTS.csv')
rows = []
for r in ex:
    p = r['permutation_p']
    p = '< 0.001' if p not in ('', None) and float(p) < 0.001 else (f(p, 3) if p else '—')
    rows.append([r['experiment'], r['seed_group'], f"{f(r['supported_macro_f1'])} ± {f(r['supported_macro_f1_sd'], 3)}", f(r['macro_f1_NSV']),
                 f(r['S_recall'], 3), f(r['V_recall'], 3), f(r['N_to_S_rate']), f(r['N_to_V_rate']), f(r['N_to_F_rate']),
                 (f"{f(r['delta_vs_P6T2_pooled'], sign=True)} {r['delta_ci95']}" if r['delta_ci95'] else '—'),
                 (f"{f(r['delta_NSV'], sign=True)} {r['delta_NSV_ci95']}" if r['delta_NSV_ci95'] else '—'),
                 (f"{f(r['fold_mean_delta_G3'], sign=True)} ({r['folds_better']}/5)" if r['fold_mean_delta_G3'] else '—'), p,
                 r['failed_gates'] or '—', DECISION.get((r['experiment'], r['seed_group']), 'reference' if 'reference' in r['experiment'] else 'robustness test (no training)')])
table('All Phase-7 results vs P6-T2 on matching seeds (seed means; Δ with paired patient-bootstrap 95 % CI)',
      ['Experiment', 'Seeds', 'Supported macro F1', 'Macro F1 N,S,V', 'S recall', 'V recall', 'N→S', 'N→V', 'N→F', 'Δ supported macro F1 [95 % CI]',
       'Δ macro F1 N,S,V [95 % CI]', 'G3 fold-mean Δ (folds)', 'Exact p', 'Failed gates', 'Decision'], rows)

rows = [[r['experiment'], r['seed_group'], f(r['N_precision'], 3), f(r['N_recall'], 3), f(r['S_precision'], 3), f(r['S_recall'], 3),
         f(r['V_precision'], 3), f(r['V_recall'], 3), f(r['F_precision'], 3), f(r['F_recall'], 3), f(r['train_s_per_fold'], 1),
         f(r['infer_ms_per_beat_desktop_cpu_batched'], 3), r['parameters'] or '—'] for r in ex]
table('Per-class precision / recall and runtime (seed means; runtime = training s per fold on the GPU, inference ms per beat on the desktop CPU, batched)',
      ['Experiment', 'Seeds', 'N P', 'N R', 'S P', 'S R', 'V P', 'V R', 'F P', 'F R', 'Train s/fold', 'Infer ms/beat', 'Parameters'], rows)

sw = J['switch']
rows = []
for g in ('selection', 'confirmation'):
    for sub, lab in (('invalid_beats', f"invalid-template beats ({sw['invalid_beats']:,})"), ('init_beats', f"record-start beats before the first valid template ({sw['initialisation_beats']})")):
        x = sw['groups'][g][sub]
        for m, name in (('T2', 'P6-T2'), ('H0', 'P7-H0 = P7-SW here')):
            y = x[m]
            rows.append([g, lab, name, f(y['macro_f1_NSV'], 3) if y['macro_f1_NSV'] == y['macro_f1_NSV'] else '—', f(y['S_recall'], 3) if y['S_recall'] == y['S_recall'] else '—',
                         f(y['V_recall'], 3), f(y['V_precision'], 3), f(y['N_to_S_rate'], 3), f(y['N_to_V_rate'], 3)])
table('Where the switch acts (P7-SW = P7-H0 on these beats, = P6-T2 elsewhere)',
      ['Seeds', 'Beats', 'Model', 'Macro F1 N,S,V', 'S recall', 'V recall', 'V precision', 'N→S', 'N→V'], rows)

ld = J['lead']
rows = []
for k in ('L1', 'INV', 'G05', 'G2'):
    for g in ('selection', 'confirmation'):
        c = ld[k]['groups'][g]['vs_T2_MLII']
        b = c['bootstrap']
        s = ld[k]['groups'][g]['summary']
        rows.append([ld[k]['description'], g, f(b['fixed']['observed_delta'], sign=True), f"{f(b['NSV']['observed_delta'], sign=True)} [{f(b['NSV']['ci95_percentile'][0], sign=True)}, {f(b['NSV']['ci95_percentile'][1], sign=True)}]",
                     ' / '.join(f(c['per_class_f1_change'][x], 3, True) for x in ('N', 'S', 'V')), f(s['N_to_V_rate'], 3), f(s['N_to_F_rate'], 3),
                     f(s['F_precision'], 3), f"{c['worst_patient_change']['patient'][8:]} {c['worst_patient_change']['class']} {f(c['worst_patient_change']['delta'], 2, True)}"])
table('Lead, polarity and gain sensitivity of the trained P6-T2 fold models (no retraining; Δ vs P6-T2 on MLII)',
      ['Input', 'Seeds', 'Δ supported macro F1', 'Δ macro F1 N,S,V [95 % CI]', 'Δ F1 N / S / V', 'N→V', 'N→F', 'F precision', 'Worst patient change'], rows)

rh = J['rhythm']
rows = []
for cls in ('S', 'V'):
    for v, n, rec, share in rh[cls]['by_rhythm']:
        rows.append([cls, 'rhythm ' + v, n, f(rec, 3), f'{100 * share:.0f} %'])
    for dim in ('prematurity', 'run', 'template'):
        for v, n, rec, share in rh[cls][f'by_{dim}']:
            rows.append([cls, f'{dim}: {v}', n, f(rec, 3), f'{100 * share:.0f} %'])
    for p, missed, share, rec, n in rh[cls]['top_patients']:
        rows.append([cls, f'patient {p}', n, f(rec, 3), f'{100 * share:.0f} %'])
table('D: where P6-T2 misses S and V beats (confirmation seeds; share = share of all missed beats of the class)',
      ['Class', 'Context', 'Beats', 'Recall', 'Share of misses'], rows)
rows = []
for fp in ('N->S', 'N->V'):
    for v, n, rate, share in rh[fp]['by_rhythm']:
        if n >= 100:
            rows.append([fp.replace('->', '→'), 'rhythm ' + v, n, f(rate, 3), f'{100 * share:.0f} %'])
    for p, false, share in rh[fp]['top_patients']:
        rows.append([fp.replace('->', '→'), f'patient {p}', '', '', f'{100 * share:.0f} %'])
table('D: where P6-T2 raises false S and V alarms (confirmation seeds)', ['Error', 'Context', 'Normal beats', 'Rate', 'Share of false alarms'], rows)

d1 = J['d1']['groups']['selection']['targeted']
rows = [[k, v['beats'], f(v['T2_rate_called_S'], 3), f(v['D1_rate_called_S'], 3)] for k, v in d1.items()]
table('P7-D1 targeted check (selection seeds): share of beats called S', ['Beats', 'Count', 'P6-T2', 'P7-D1'], rows)

c = J['cost']
rows = [['Parameters (one member)', f"{c['parameters']:,}"], ['Weights float32 / int8 (one member)', f"{c['float32_weight_bytes'] / 1024:.0f} KiB / ≈ {c['int8_weight_bytes_estimate'] / 1024:.0f} KiB"],
        ['Multiply-accumulates per beat (one member)', f"{c['multiply_accumulates_per_beat'] / 1e6:.2f} M"],
        ['Final P6-T2 = mean of 3 seed members', f"{3 * c['float32_weight_bytes'] / 1024:.0f} KiB float32, {3 * c['multiply_accumulates_per_beat'] / 1e6:.2f} M MAC per beat"],
        ['Largest activation (one member)', f"{c['largest_activation_values']:,} values = {c['largest_activation_bytes_float32'] / 1024:.1f} KiB float32"],
        ['Template history (20 beats × 216 samples)', f"{c['template_history_values']:,} values = {c['template_history_bytes_float32'] / 1024:.1f} KiB float32"],
        ['Inputs per beat', f"216-sample window at 360 Hz (−250 … +350 ms) + {c['side_features']} side features"],
        ['Desktop CPU, 1 thread, batch 1 (i7-12700H)', f"{c['desktop_cpu_single_thread_batch1_ms']:.2f} ms per beat per member (NOT an ESP32 figure)"],
        ['Template v3 update, this Python code (desktop)', f"{c['desktop_template_v3_python_ms_per_beat']:.2f} ms per beat (NOT an ESP32 figure)"]]
table('E: model size and cost', ['Quantity', 'Value'], rows)

(DAT / 'tables.md').write_text('\n'.join(out) + '\n', encoding='utf-8')
print(f'{len(out)} lines -> {DAT / "tables.md"}')
