"""Phase 7 round 2: CSV results and Markdown tables generated from phase7/results/round2.json.

    .venv-ml\\Scripts\\python.exe scripts\\phase7_r2_tables.py  -> phase7/results/round2_*.csv, round2_tables.md
"""
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / 'phase7' / 'results'
J = json.loads((RES / 'round2.json').read_text(encoding='utf-8'))
NAMES = {'A1': 'A1 LR: pre-RR only', 'A2': 'A2 LR: + causal baselines and ratios', 'A3': 'A3 LR: all causal RR (14)',
         'RR': 'P7-RR: RR-only MLP (new)', 'WF': 'P7-WF: waveform-only CNN (new)', 'H0': 'P7-H0: RR + waveform (seen)',
         'R0': 'E602: + template v2 (seen)', 'T2': 'P6-T2: + quarantine (seen)', 'FB-WF': 'FB-WF (new)', 'FB-RR': 'FB-RR (new)',
         'FB-RRWF': 'FB-RRWF = P7-SW (seen)', 'FB-CONF': 'FB-CONF (new)', 'FB-E602': 'FB-E602 (secondary)'}
md = []


def f(x, d=4, sign=False):
    if x is None or x != x:
        return '—'
    return f'{x:+.{d}f}' if sign else f'{x:.{d}f}'


def table(title, header, rows, path=None):
    md.append(f'\n### {title}\n')
    md.append('| ' + ' | '.join(header) + ' |')
    md.append('|' + '|'.join('---' if i == 0 else '---:' for i in range(len(header))) + '|')
    md.extend('| ' + ' | '.join(str(c) for c in r) + ' |' for r in rows)
    if path:
        with open(RES / path, 'w', newline='', encoding='utf-8') as fh:
            w = csv.writer(fh)
            w.writerow(header)
            w.writerows(rows)


def ci(c, key='ci'):
    return f"[{f(c[key][0], sign=True)}, {f(c[key][1], sign=True)}]"


# ---- levels (absolute)
for which, models in (('ladder', ['A1', 'A2', 'A3', 'RR', 'WF', 'H0', 'R0', 'T2']), ('fallback', ['T2', 'R0', 'FB-WF', 'FB-RR', 'FB-RRWF', 'FB-CONF', 'FB-E602'])):
    rows = []
    for g in ('confirmation', 'selection'):
        for m in models:
            x = J[which]['levels'][g].get(m)
            if not x:
                continue
            rows.append([NAMES[m], g, f"{f(x['macro_f1_supported'])} ± {f(x['macro_f1_supported_sd'], 3)}", ci(x, 'ci_supported'),
                         f(x['macro_f1_NSV']), ci(x, 'ci_NSV'), f(x['N_precision'], 3), f(x['N_recall'], 3), f(x['S_precision'], 3), f(x['S_recall'], 3),
                         f(x['V_precision'], 3), f(x['V_recall'], 3), f(x['F_precision'], 3), f(x['F_recall'], 3), f(x['N_f1'], 3), f(x['S_f1'], 3), f(x['V_f1'], 3),
                         f(x['F_f1'], 3), f(x['N_to_S_rate']), f(x['N_to_V_rate']), f(x['N_to_F_rate']),
                         f"{f(x['patient_macro_recall_median'], 3)} [{f(x['patient_macro_recall_q25'], 3)}, {f(x['patient_macro_recall_q75'], 3)}]; min {f(x['patient_macro_recall_min'], 3)}"])
    table(f'Absolute results — {which} (seed means; 95 % patient-bootstrap interval of the level)',
          ['Model', 'Seeds', 'Supported macro F1', '95 % CI', 'Macro F1 N,S,V', '95 % CI', 'N P', 'N R', 'S P', 'S R', 'V P', 'V R', 'F P', 'F R',
           'N F1', 'S F1', 'V F1', 'F F1', 'N→S', 'N→V', 'N→F', 'Per-patient macro recall: median [IQR]; min'], rows, f'round2_{which}_levels.csv')

# ---- comparisons
for which, keys in (('ladder', ['WF|RR', 'H0|RR', 'H0|WF', 'R0|H0', 'RR|A3']), ('fallback', ['FB-WF|T2', 'FB-RR|T2', 'FB-CONF|T2', 'FB-RRWF|T2', 'FB-E602|R0'])):
    rows = []
    for g in ('confirmation', 'selection'):
        for k in keys:
            c = J[which]['comparisons'][g][k]
            x, r = k.split('|')
            pp = c['patients']
            failed = ' '.join(a.split('_')[0] for a, ok in c['gates'].items() if not ok) or 'none'
            rows.append([f'{NAMES[x]} vs {NAMES[r]}', g, f(c['delta'], sign=True), ci(c), f(c['delta_NSV'], sign=True), ci(c, 'ci_NSV'),
                         ('< 0.001' if c['p'] < 0.001 else f(c['p'], 3)), (('< 0.001' if c['p_holm'] < 0.001 else f(c['p_holm'], 3)) if 'p_holm' in c else '—'), ' '.join(f'{v:+.3f}' for v in c['per_seed_delta']),
                         f"{f(c['fold_delta_mean'], sign=True)} ({c['folds_better']}/5)", f(c['dS_recall'], 3, True), f(c['dV_recall'], 3, True),
                         f(c['dN_to_S'], 4, True), f(c['dN_to_V'], 4, True),
                         f"{pp['better']}/{pp['worse']}/{pp['unchanged']}; median {f(pp['median'], 3, True)} [{f(pp['q25'], 3, True)}, {f(pp['q75'], 3, True)}]",
                         ', '.join(f'{p} {v:+.2f}' for p, v in pp['largest_losses']), failed])
    table(f'Paired comparisons — {which} (Δ = first − second, matching seeds; patients better/worse/unchanged by per-patient macro recall, |Δ| ≤ 0.01 = unchanged)',
          ['Comparison', 'Seeds', 'Δ supported macro F1', '95 % CI', 'Δ macro F1 N,S,V', '95 % CI', 'Exact p', 'Holm p', 'Per-seed Δ', 'Fold-mean Δ (folds)',
           'ΔS rec', 'ΔV rec', 'ΔN→S', 'ΔN→V', 'Patients better/worse/same', 'Largest patient losses', 'Gates failed (vs second)'], rows, f'round2_{which}_comparisons.csv')

# ---- secondary (not in the pre-registered family; no multiplicity adjustment)
rows = []
for g in ('confirmation', 'selection'):
    for k, c in J['ladder_secondary'][g].items():
        x, r = k.split('|')
        pp = c['patients']
        rows.append([f'{NAMES[x]} vs {NAMES[r]}', g, f(c['delta'], sign=True), ci(c), f(c['delta_NSV'], sign=True), ci(c, 'ci_NSV'), ('< 0.001' if c['p'] < 0.001 else f(c['p'], 3)),
                     f(c['dS_recall'], 3, True), f(c['dV_recall'], 3, True), f(c['dN_to_S'], 4, True), f(c['dN_to_V'], 4, True),
                     f"{pp['better']}/{pp['worse']}/{pp['unchanged']}; median {f(pp['median'], 3, True)}", ', '.join(f'{p} {v:+.2f}' for p, v in pp['largest_losses'])])
table('Secondary (added after the B family was fixed; descriptive, not multiplicity-adjusted): total contribution over RR-only and waveform-only',
      ['Comparison', 'Seeds', 'Δ supported macro F1', '95 % CI', 'Δ macro F1 N,S,V', '95 % CI', 'Exact p', 'ΔS rec', 'ΔV rec', 'ΔN→S', 'ΔN→V',
       'Patients better/worse/same', 'Largest patient losses'], rows, 'round2_secondary_comparisons.csv')

# ---- per-patient differences (confirmation)
pats = sorted(J['ladder']['comparisons']['confirmation']['WF|RR']['patients']['per_patient'])
rows = []
for p in pats:
    rows.append([p] + [f(J[w]['comparisons']['confirmation'][k]['patients']['per_patient'][p], 3, True)
                       for w, k in (('ladder', 'WF|RR'), ('ladder', 'H0|RR'), ('ladder', 'H0|WF'), ('ladder', 'R0|H0'), ('fallback', 'FB-RRWF|T2'), ('fallback', 'FB-CONF|T2'))])
table('Per-patient paired differences in macro recall (classes with ≥ 10 beats), confirmation seeds',
      ['Patient', 'WF − RR', 'RR+WF − RR', 'RR+WF − WF', 'E602 − RR+WF', 'FB-RRWF − P6-T2', 'FB-CONF − P6-T2'], rows, 'round2_per_patient_differences.csv')

# ---- reliability
rel = J['reliability']
rows = []
for name, x in rel.items():
    rows.append([name, f"{100 * x['validity_rate']:.1f} %", x['stretches'], f"{x['stretch_beats']['median']:g} / {x['stretch_beats']['mean']:.0f} / {x['stretch_beats']['p90']:.0f} / {x['stretch_beats']['max']}",
                 f"{x['stretch_seconds_median']:.1f} / {x['stretch_seconds_p90']:.0f}", f"{x['first_valid_median_beats']:g} beats, {x['first_valid_median_seconds']:.1f} s (max {x['first_valid_max_seconds']:.0f} s)"])
table('Template validity and recovery (53,111 evaluation beats; stretches after the first valid beat)',
      ['Template', 'Valid beats', 'Invalid stretches', 'Stretch length beats: median / mean / p90 / max', 'Stretch seconds: median / p90', 'First valid template (median)'], rows, 'round2_reliability.csv')
rows = []
for name, model in (('v2 (E602)', 'E602'), ('quarantine (P6-T2)', 'P6-T2')):
    for c, x in rel[name]['windows']['confirmation'].items():
        comp = x['composition']
        rows.append([model, c, x['beats'], f"{comp['N']}/{comp['S']}/{comp['V']}/{comp['F']}", f"{100 * comp['V'] / max(x['beats'], 1):.1f} %",
                     f(x['N_to_V_rate'], 3), f(x['N_to_S_rate'], 3), f(x['V_recall'], 3), f(x['S_recall'], 3), f(x['macro_f1_NSV'], 3)])
fw = J['fallback']['windows']['confirmation']
for m in ('FB-WF', 'FB-RR', 'FB-RRWF', 'FB-CONF'):
    for c, x in fw[m].items():
        comp = x['composition']
        rows.append([m, c, x['beats'], f"{comp['N']}/{comp['S']}/{comp['V']}/{comp['F']}", f"{100 * comp['V'] / max(x['beats'], 1):.1f} %",
                     f(x['N_to_V_rate'], 3), f(x['N_to_S_rate'], 3), f(x['V_recall'], 3), f(x['S_recall'], 3), f(x['macro_f1_NSV'], 3)])
table('Performance before, during and after invalid stretches (confirmation seeds; init = before the first valid template; pre = 10 valid beats before a stretch; post = first 10 beats after)',
      ['Model', 'Window', 'Beats', 'N/S/V/F beats', 'V share', 'N→V', 'N→S', 'V recall', 'S recall', 'Macro F1 N,S,V'], rows, 'round2_windows.csv')
rows = []
for p, x in sorted(rel['quarantine (P6-T2)']['per_patient'].items(), key=lambda kv: kv[1]['validity_rate']):
    fb = J['fallback']['per_patient_invalid_N_to_V'].get(p, {})
    rows.append([p, f"{100 * x['validity_rate']:.1f} %", x['invalid_beats'], f"{100 * x['invalid_share_of_V_beats']:.0f} %", f(x['N_to_V_valid_conf'], 3),
                 f(x['N_to_V_invalid_conf'], 3), f(fb.get('FB-RRWF'), 3), f(fb.get('FB-WF'), 3), f(fb.get('FB-RR'), 3), f(fb.get('FB-CONF'), 3)])
table('Per patient, quarantine template (confirmation seeds): validity and false V on valid vs invalid beats',
      ['Patient', 'Valid beats', 'Invalid beats', 'V beats with invalid template', 'P6-T2 N→V valid', 'P6-T2 N→V invalid', 'FB-RRWF N→V invalid',
       'FB-WF N→V invalid', 'FB-RR N→V invalid', 'FB-CONF N→V invalid'], rows, 'round2_reliability_per_patient.csv')

# ---- abstention
rows = []
for g in ('confirmation', 'selection'):
    for rule, x in J['fallback']['abstention'][g].items():
        o, r, d, s = x['full_denominator'], x['T2_reference'], x['delta_ci95'], x['answered_beats_only']
        rows.append([rule, g, f"{100 * o['coverage']:.1f} %", f(o['supported_macro_f1']), f"{f(o['supported_macro_f1'] - r['supported_macro_f1'], sign=True)} [{f(d['supported_macro_f1'][0], sign=True)}, {f(d['supported_macro_f1'][1], sign=True)}]",
                     f(o['NSV']), f(o['S_recall'], 3), f(o['V_recall'], 3), f(o['N_to_S']), f"{f(o['N_to_V'])} (P6-T2 {f(r['N_to_V'])})",
                     ' '.join(f'{k}:{100 * v:.0f}%' for k, v in o['abstained_share_by_class'].items() if k != 'Q'),
                     f"{f(s['macro_f1_supported'])} / {f(s['N_to_V_rate'])}"])
table('Abstention (full denominators: abstained beats count as missed and are not alarms; answered-only view shown for contrast)',
      ['Rule', 'Seeds', 'Answered', 'Supported macro F1', 'Δ vs P6-T2 [95 % CI]', 'Macro F1 N,S,V', 'S recall', 'V recall', 'N→S', 'N→V',
       'Abstained share by class', 'Answered-only: macro F1 / N→V'], rows, 'round2_abstention.csv')

# ---- attribution
at = J['attribution']
rows = []
for p in ('209', '201_202', '124', '207', '230'):
    for et, x in at.get(p, {}).items():
        se, sc = x['share_among_errors'], x['share_among_correct']
        rows.append([p, et, x['beats'], f(x['errors_per_seed'], 1)] + [f"{100 * se[a]:.0f} % ({100 * sc[a]:.0f} %)" for a in se] +
                    [f"{100 * x['rr_only_model_correct_on_these_errors']:.0f} %" if x['errors_per_seed'] > 0 else '—'])
attr_names = list(next(iter(at['209'].values()))['share_among_errors'].keys())
table('Error attribution, P6-T2, confirmation seeds: share of errors with each attribute (share among correctly handled beats of the same class in brackets)',
      ['Patient', 'Error', 'Beats', 'Errors/seed'] + attr_names + ['RR-only model right on these errors'], rows, 'round2_attribution.csv')
rows = []
for p, x in at['patient_shift'].items():
    rows.append([p] + [f"{v['patient']:.3g} [{v['others_p5']:.3g}, {v['others_p95']:.3g}]{' **outside**' if v['outside'] else ''}" for v in x.values()])
table('Patient-level shift of N beats vs the other 21 patients (patient median [5th, 95th percentile of other patients\' medians])',
      ['Patient', 'QRS width (ms)', 'Peak-to-peak (mV)', 'Pre-RR (s)', 'R-peak offset from window centre (ms)'], rows, 'round2_patient_shift.csv')

(RES / 'round2_tables.md').write_text('\n'.join(md) + '\n', encoding='utf-8')
print(len(md), 'lines ->', RES / 'round2_tables.md')
