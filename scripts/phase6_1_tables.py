"""Phase 6.1: Markdown tables for the reports, generated from the audit outputs (no hand transcription).

    .venv-ml\\Scripts\\python.exe scripts\\phase6_1_tables.py   -> phase6_1/data/tables.md
"""
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REP, DAT = ROOT / 'phase6_1' / 'reports', ROOT / 'phase6_1' / 'data'
R = json.loads((DAT / 'audit_results.json').read_text(encoding='utf-8'))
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
    for r in rows:
        out.append('| ' + ' | '.join(str(c) for c in r) + ' |')


# ---- primary / secondary paired results
boot = rd('PHASE6_1_PATIENT_BOOTSTRAP.csv')
seedc = rd('PHASE6_1_SEED_COMPARISON.csv')
grp = {(r['model'], r['seed_group']): r for r in seedc if r['level'] == 'group'}


def b(analysis_prefix, stat):
    return next(r for r in boot if r['analysis'].startswith(analysis_prefix) and r['statistic'].startswith(stat))


rows = []
for g, pre in (('confirmation', 'PRIMARY'), ('selection', 'secondary: selection'), ('pooled', 'secondary/exploratory')):
    t, r0 = grp[('T2', g)], grp[('R0', g)]
    bb = b(pre, 'supported macro F1 (N,S,V,F fixed)')
    rows.append([{'confirmation': '**Confirmation 3/4/5 (primary)**', 'selection': 'Selection 42/1/2', 'pooled': 'All six (exploratory)'}[g],
                 f"{f(r0['macro_f1_supported_mean'])} ± {f(r0['macro_f1_supported_sd'])}", f"{f(t['macro_f1_supported_mean'])} ± {f(t['macro_f1_supported_sd'])}",
                 f(t['paired_delta_pooled_vs_R0'], sign=True), t['per_seed_delta'],
                 f"{f(t['paired_delta_foldmean_vs_R0 (G3 statistic)'], sign=True)} ({t['folds_better']}/5)",
                 f"[{f(bb['ci95_low_percentile'], sign=True)}, {f(bb['ci95_high_percentile'], sign=True)}]",
                 f(bb['permutation_p_two_sided_exact'], 3)])
table('Supported macro F1 (N, S, V, F): P6-T2 vs P6-R0 on matching seeds',
      ['Seed group', 'P6-R0 (mean ± SD)', 'P6-T2 (mean ± SD)', 'Paired Δ (pooled OOF)', 'Per-seed Δ', 'Fold-mean Δ (G3; folds better)',
       'Patient bootstrap 95 % CI', 'Exact permutation p'], rows)

rows = []
for g, pre in (('confirmation', 'PRIMARY'), ('selection', 'secondary: selection'), ('pooled', 'secondary/exploratory')):
    for stat, key in (('S_recall', 'S recall'), ('V_recall', 'V recall'), ('N_to_S_rate', 'N→S rate'), ('N_to_V_rate', 'N→V rate'),
                      ('macro F1 over N,S,V', 'Macro F1 over N, S, V')):
        bb = b(pre, stat)
        rows.append([g, key, f(bb['observed_reference']), f(bb['observed_experiment']), f(bb['observed_delta'], sign=True),
                     f"[{f(bb['ci95_low_percentile'], sign=True)}, {f(bb['ci95_high_percentile'], sign=True)}]",
                     f(bb['share_replicates_delta_le_0'], 3)])
table('Secondary metrics (seed means; patient-cluster bootstrap of the paired difference)',
      ['Seed group', 'Metric', 'P6-R0', 'P6-T2', 'Δ', 'Bootstrap 95 % CI', 'Share of replicates Δ ≤ 0'], rows)

rows = []
for g, pre in (('confirmation', 'PRIMARY'), ('selection', 'secondary: selection'), ('pooled', 'secondary/exploratory')):
    for stat in ('supported macro F1 (N,S,V,F fixed)', 'supported macro F1 (classes >= 50', 'macro F1 over N,S,V'):
        bb = b(pre, stat)
        rows.append([g, stat.replace('(classes >= 50', '(classes ≥ 50 beats in each resample)'), f(bb['observed_delta'], sign=True),
                     f(bb['bootstrap_mean'], sign=True), f(bb['bootstrap_median'], sign=True), f(bb['bootstrap_sd']),
                     f"[{f(bb['ci95_low_percentile'], sign=True)}, {f(bb['ci95_high_percentile'], sign=True)}]",
                     f"[{f(bb['ci95_low_bca'], sign=True)}, {f(bb['ci95_high_bca'], sign=True)}]",
                     f"[{f(bb['ci95_low_jackknife_t'], sign=True)}, {f(bb['ci95_high_jackknife_t'], sign=True)}]",
                     f"{bb['valid_replicates']}/{bb['replicates_B']}", f(bb['permutation_p_two_sided_exact'], 3) if bb['permutation_p_two_sided_exact'] else '—'])
table('Bootstrap details (P6-T2 − P6-R0; B = 20,000; seed 20261118; patient = resampling unit)',
      ['Seed group', 'Statistic', 'Observed Δ', 'Boot mean', 'Boot median', 'Boot SD', 'Percentile 95 %', 'BCa 95 %', 'Jackknife-t 95 % (21 df)',
       'Valid replicates', 'Exact permutation p'], rows)

# ---- leaderboard
lb = rd('PHASE6_1_LEADERBOARD.csv')
rows = []
for r in lb:
    if r['seed_group'] == 'none':
        rows.append([r['experiment'], r['change_vs_E602'], '—', '—', '—', '—', '—', '—', r['decision']])
        continue
    rows.append([r['experiment'], r['change_vs_E602'], r['seed_group'].replace(' (model selection)', '').replace(' (headline)', ' **(headline)**').replace(' (exploratory)', ' (exploratory)'),
                 f"{f(r['supported_macro_f1'])} ± {f(r['supported_macro_f1_sd'], 3)}", f(r['S_recall'], 3), f(r['V_recall'], 3),
                 (f"{f(r['paired_delta_pooled'], sign=True)} / {f(r['paired_delta_foldmean_G3'], sign=True)} ({r['folds_better']}/5)" if r.get('paired_delta_pooled') else '—'),
                 (r['patient_bootstrap_ci95'] or '—') + (f"; p = {f(r['permutation_p_exact'], 3)}" if r.get('permutation_p_exact') else ''),
                 r['decision']])
table('Leaderboard with explicit seed groups (reference = P6-R0 / P6-R0R on matching seeds)',
      ['Experiment', 'Change vs E602', 'Seed group', 'Supported macro F1', 'S recall', 'V recall', 'Paired Δ: pooled / fold-mean (folds)',
       'Patient bootstrap 95 % CI; exact p', 'Decision'], rows)

app = rd('PHASE6_1_LEADERBOARD_APPENDIX.csv')
rows = [[r['experiment'], r['seed_group'], f(r['N_to_S_rate']), f(r['N_to_V_rate']), f(r['N_to_F_rate']), f(r['F_precision'], 3),
         f(r['S_precision'], 3), f(r['V_precision'], 3), f(r['N_f1'], 3), f(r['S_f1'], 3), f(r['V_f1'], 3), f(r['F_f1'], 3)] for r in app]
table('Appendix: false-alarm rates, precision and per-class F1 (seed means)',
      ['Experiment', 'Seed group', 'N→S', 'N→V', 'N→F', 'F precision', 'S precision', 'V precision', 'N F1', 'S F1', 'V F1', 'F F1'], rows)

# ---- gates
gr = rd('PHASE6_1_GATE_RECOMPUTATION.csv')
rows = []
for r in gr:
    rows.append([f"{r['experiment']} vs {r['reference']}", r['seed_group'],
                 f"{f(r['G3_fold_mean_delta (>= +0.010)'], sign=True)} ({r['G3_folds_better (>= 4/5)']}/5) {'✓' if r['G3'] == 'True' else '✗'}",
                 f"{r['G4_seeds_not_worse (>= min(2, n))']} {'✓' if r['G4'] == 'True' else '✗'}",
                 f"{f(r['dS_recall (>= -0.01)'], sign=True)} / {f(r['dN_to_S (<= +0.005)'], sign=True)} {'✓' if r['G5'] == 'True' else '✗'}",
                 f"{f(r['dV_recall (>= -0.01)'], sign=True)} / {f(r['dN_to_V (<= +0.005)'], sign=True)} {'✓' if r['G6'] == 'True' else '✗'}",
                 f"{f(r['dF1_N'], 3, True)} / {f(r['dF1_S'], 3, True)} / {f(r['dF1_V'], 3, True)} {'✓' if r['G7 (all > -0.05)'] == 'True' else '✗'}",
                 f"{r['worst_patient_recall_change']} {'✓' if r['G8 (no loss < -0.30)'] == 'True' else '✗'}",
                 'yes' if r['promotable'] == 'True' else f"no ({r['failed_gates']})"])
table('All gates, recomputed from the out-of-fold predictions (Model short names: R0 = E602 reference, T1 strict, T2 quarantine, T3 multi-cluster, T5 confidence, M1 absolute QRS, F1 F-cap, C1 quarantine + F-cap)',
      ['Comparison', 'Seeds', 'G3 fold-mean Δ ≥ +0.010 and ≥ 4/5 folds', 'G4 seeds not worse', 'G5 ΔS recall ≥ −0.01 / ΔN→S ≤ +0.005',
       'G6 ΔV recall ≥ −0.01 / ΔN→V ≤ +0.005', 'G7 ΔF1 N / S / V > −0.05', 'G8 worst patient S/V recall change (≥ −0.30)', 'Promotable'], rows)

# ---- absolute context
ac = rd('PHASE6_1_ABSOLUTE_CONTEXT.csv')
rows = []
for r in ac:
    if r['inputs'] == 'DOES NOT EXIST':
        rows.append([r['model'], '—', '—', '**missing**: not trained (no authorisation in Phase 6.1); recommended', '—', '—', '—', '—'])
        continue
    rows.append([r['model'], r['inputs'], r['seeds'], f"{f(r['supported_macro_f1_mean'], 3)} ± {f(r['supported_macro_f1_sd'], 3)}",
                 f"[{f(r['patient_bootstrap_ci95_low'], 3)}, {f(r['patient_bootstrap_ci95_high'], 3)}]", f(r['S_recall'], 3), f(r['V_recall'], 3),
                 f"{f(r['N_to_S_rate'], 3)} / {f(r['N_to_V_rate'], 3)}"])
table('Absolute performance, same 22 patients, 53,111 beats, same 5 patient-grouped folds (out of fold)',
      ['Model', 'Inputs', 'Seeds', 'Supported macro F1 (mean ± SD)', 'Patient bootstrap 95 % CI (level)', 'S recall', 'V recall', 'N→S / N→V'], rows)

# ---- template
t = R['template']['audit_all_annotated_beats']
ev = R['template']['evaluation_beats']
v2, v3 = t['R0'], t['T2']
e2, e3 = ev['v2 (E602 / P6-R0)'], ev['v3 quarantine (P6-T2)']
rows = [
    ['Admitted template beats', f"{v2['admitted_beats']:,}", f"{v3['admitted_beats']:,}", f"{v3['admitted_beats'] - v2['admitted_beats']:+,}", ''],
    ['V beats admitted (count)', v2['admitted_by_class']['V'], v3['admitted_by_class']['V'], f"{v3['admitted_by_class']['V'] - v2['admitted_by_class']['V']:+d}",
     f"{100 * (v3['admitted_by_class']['V'] / v2['admitted_by_class']['V'] - 1):+.0f} %"],
    ['**V share of admitted beats**', f"{100 * v2['V_share']:.3f} %", f"{100 * v3['V_share']:.3f} %", f"{100 * (v3['V_share'] - v2['V_share']):+.3f} pp",
     f"{100 * (v3['V_share'] / v2['V_share'] - 1):+.1f} %"],
    ['Abnormal (S+V+F+Q) share of admitted beats', f"{100 * v2['abnormal_share']:.3f} %", f"{100 * v3['abnormal_share']:.3f} %",
     f"{100 * (v3['abnormal_share'] - v2['abnormal_share']):+.3f} pp", f"{100 * (v3['abnormal_share'] / v2['abnormal_share'] - 1):+.1f} %"],
    ['S share of admitted beats', f"{100 * v2['S_share']:.3f} %", f"{100 * v3['S_share']:.3f} %", f"{100 * (v3['S_share'] - v2['S_share']):+.3f} pp",
     f"{100 * (v3['S_share'] / v2['S_share'] - 1):+.1f} %"],
    ['**Valid-template coverage** (beats with a valid template / all annotated beats)', f"{100 * v2['valid_coverage']:.2f} %", f"{100 * v3['valid_coverage']:.2f} %",
     f"{100 * (v3['valid_coverage'] - v2['valid_coverage']):+.2f} pp", ''],
    ['Median first valid beat of a record', f"{v2['median_first_valid_beat']:g}", f"{v3['median_first_valid_beat']:g}", '', ''],
    ['Invalid stretches after the first valid beat', v2['invalid_stretches_after_start'], v3['invalid_stretches_after_start'], '', ''],
    ['Recovery as reported in Phase 6: median over 23 records of each record\'s median stretch (records without stretches count 0)',
     f"{v2['median_of_record_median_recovery_beats']:g} beats", f"{v3['median_of_record_median_recovery_beats']:g} beats", '', ''],
    ['Recovery, pooled over all stretches (evaluation beats): median', f"{e2['pooled_median_beats']:g} beats ({e2['pooled_median_seconds']:.1f} s)",
     f"{e3['pooled_median_beats']:g} beats ({e3['pooled_median_seconds']:.1f} s)", '', ''],
    ['Recovery, pooled: mean / 90th percentile', f"{e2['pooled_mean_beats']:.0f} / {e2['pooled_p90_beats']:.0f} beats",
     f"{e3['pooled_mean_beats']:.0f} / {e3['pooled_p90_beats']:.0f} beats", '', ''],
    ['Beats inside invalid stretches (evaluation beats)', f"{e2['beats_in_stretches']:,}", f"{e3['beats_in_stretches']:,}",
     f"{e3['beats_in_stretches'] - e2['beats_in_stretches']:+,}", f"{100 * (e3['beats_in_stretches'] / e2['beats_in_stretches'] - 1):+.0f} %"],
    ['Longest stretch (beats)', v2['max_recovery_beats'], v3['max_recovery_beats'], '', ''],
]
table(f"Template integrity, v2 (E602) vs quarantine (P6-T2); denominators: {v2['annotated_beats_in_records']:,} annotated beats of the 23 development records (labels used only after the fact)",
      ['Quantity', 'v2', 'Quarantine', 'Absolute change', 'Relative change'], rows)
pr = R['template']['per_record_key']
rows = [[r, pr['R0'][r]['V'], pr['T2'][r]['V'], f"{100 * pr['R0'][r]['valid_share']:.1f} %", f"{100 * pr['T2'][r]['valid_share']:.1f} %",
         f"{pr['R0'][r]['median_recovery_beats']:g}", f"{pr['T2'][r]['median_recovery_beats']:g}"] for r in ('208', '207', '223', '106', '203', '119', '209')]
table('Key records', ['Record', 'V admitted v2', 'V admitted quarantine', 'Coverage v2', 'Coverage quarantine', 'Median stretch v2', 'Median stretch quarantine'], rows)
rows = []
for name, model in (('v2 (E602 / P6-R0)', 'P6-R0'), ('v3 quarantine (P6-T2)', 'P6-T2')):
    for g in ('confirmation', 'selection'):
        for state in ('valid', 'invalid'):
            x = ev[name]['by_template_state'][f'{g}:{state}']
            rows.append([model, g, state, f"{x['beats']:,}", f(x['macro_f1_supported'], 3), f(x['S_recall'], 3), f(x['V_recall'], 3),
                         f(x['N_to_S_rate'], 3), f(x['N_to_V_rate'], 3)])
table('Performance by template state at prediction time (seed means)',
      ['Model', 'Seeds', 'Template', 'Beats', 'Supported macro F1', 'S recall', 'V recall', 'N→S', 'N→V'], rows)

# ---- patients
pt = rd('PHASE6_1_PATIENT_RESULTS.csv')
rows = []
for r in sorted(pt, key=lambda r: -float(r['confirmation_influence_on_delta (delta_all - delta_without_patient)'])):
    rows.append([r['patient'], r['fold'], r['n_N'], r['n_S'], r['n_V'], r['n_F'],
                 f(r['confirmation_influence_on_delta (delta_all - delta_without_patient)'], sign=True),
                 f(r['selection_influence_on_delta (delta_all - delta_without_patient)'], sign=True),
                 f"{f(r['confirmation_R0_S_recall'], 2)} → {f(r['confirmation_T2_S_recall'], 2)}" if r['confirmation_R0_S_recall'] else '—',
                 f"{f(r['confirmation_R0_V_recall'], 2)} → {f(r['confirmation_T2_V_recall'], 2)}" if r['confirmation_R0_V_recall'] else '—',
                 f"{f(r['confirmation_R0_N_to_V_rate'], 3)} → {f(r['confirmation_T2_N_to_V_rate'], 3)}",
                 f"{f(r['selection_R0_S_recall'], 2)} → {f(r['selection_T2_S_recall'], 2)}" if r['selection_R0_S_recall'] else '—',
                 f"{f(r['selection_R0_V_recall'], 2)} → {f(r['selection_T2_V_recall'], 2)}" if r['selection_R0_V_recall'] else '—'])
table('Per patient, P6-R0 → P6-T2 (seed means). Influence = Δ(all patients) − Δ(patient left out); positive = the patient adds to the gain',
      ['Patient', 'Fold', 'N', 'S', 'V', 'F', 'Influence (conf.)', 'Influence (sel.)', 'S recall (conf.)', 'V recall (conf.)', 'N→V (conf.)',
       'S recall (sel.)', 'V recall (sel.)'], rows)

# ---- multiplicity
rows = [[x['comparison'], f(x['observed_delta'], sign=True), f(x['p_two_sided'], 3), f(x['holm'], 3), f(x['bh'], 3)] for x in R['selection_family']]
table('Selection-seed family (8 comparisons on seeds 42/1/2; exact patient permutation, supported macro F1)',
      ['Comparison', 'Pooled Δ', 'Raw p (two-sided)', 'Holm-adjusted', 'Benjamini–Hochberg'], rows)
perm = R['permutation_tests']
rows = [[f"{p['experiment']} vs {p['reference']}", '/'.join(map(str, p['seeds'])), p['rule'].replace('fixed', 'N,S,V,F').replace('NSV', 'N,S,V'),
         f(p['observed_delta'], sign=True), f(p['p_two_sided'], 3), f(p['p_one_sided_greater'], 3)] for p in perm]
table('All exact permutation tests (2^22 = 4,194,304 within-patient swaps)', ['Comparison', 'Seeds', 'Macro over', 'Observed Δ', 'p two-sided', 'p one-sided (Δ > 0)'], rows)

# ---- claim check
cc = rd('PHASE6_1_CLAIM_CHECK.csv')
rows = [[r['document'], r['location'], r['claim'], r['reported'] if r['verdict'] not in ('incomplete', 'unsupported') else '—',
         r['recomputed'] if r['verdict'] not in ('incomplete', 'unsupported') else '—', r['seed_set_of_recomputation'], r['verdict'], r['note']]
        for r in cc if r['verdict'] != 'correct']
table(f"Original-report claims that are not plainly correct ({len(rows)} of {len(cc)} checked)",
      ['Document', 'Where', 'Claim', 'Reported', 'Recomputed', 'Seeds', 'Verdict', 'Note'], rows)

(DAT / 'tables.md').write_text('\n'.join(out) + '\n', encoding='utf-8')
print(f'{len(out)} lines -> {DAT / "tables.md"}')
