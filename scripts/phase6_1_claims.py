"""Phase 6.1: check every quantitative claim of the original Phase 6 reports against values recomputed from the saved
out-of-fold predictions and data caches. Read-only. Writes phase6_1/reports/PHASE6_1_CLAIM_CHECK.csv.

Verdicts: correct (within rounding), correct-but-seed-set-unstated, definition-issue, rounding, wrong.
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import phase6_1_audit as A  # noqa: E402

st = A.Store()
R = json.loads((ROOT / 'phase6_1' / 'data' / 'audit_results.json').read_text(encoding='utf-8'))
SEL, CONF, ALL6 = A.SEL, A.CONF, A.ALL6
rows = []


def m(model, seeds, key):
    return A.seed_mean(A.per_seed_table(st, model, seeds), key)[0]


def sd(model, seeds, key='macro_f1_supported'):
    return A.seed_mean(A.per_seed_table(st, model, seeds), key)[1]


def pat(model, seeds, patient, cls):
    i = st.patients.index(f'subject_{patient}')
    c = A.CLASSES.index(cls)
    return float(np.nanmean([A.cm_stats(st.load(model, s)[i])[5][c] for s in seeds]))


def five_class(model, seeds):
    vals = []
    for s in seeds:
        _, sup, _, f1, _, rec = A.cm_stats(st.load(model, s).sum(0))
        vals.append((np.nanmean(f1[sup > 0]), np.nanmean(rec[sup > 0]), np.nanmean(rec[:4])))
    return np.mean(vals, axis=0)


def claim(doc, where, text, reported, value, seeds, decimals, verdict=None, note=''):
    if verdict is None:
        verdict = 'correct' if abs(round(value, decimals) - reported) < 0.5 * 10 ** -decimals + 1e-12 else (
            'rounding' if abs(value - reported) <= 10 ** -decimals + 1e-12 else 'wrong')
    rows.append({'document': doc, 'location': where, 'claim': text, 'reported': reported, 'recomputed': round(value, 6),
                 'seed_set_of_recomputation': seeds, 'verdict': verdict, 'note': note})


RR, BM, TI = 'PHASE6_RESEARCH_REPORT.md', 'PHASE6_BEST_MODEL.md', 'PHASE6_TEMPLATE_INTEGRITY_REPORT.md'
tm = R['template']['audit_all_annotated_beats']
pr = R['template']['per_record_key']
g = {(c['experiment'], c['reference'], c['seed_group']): c for c in R['gates']}

# ---- executive summary of the research report
claim(RR, 'summary', 'V contamination removed overall (%)', 64, 100 * (1 - tm['T2']['V_share'] / tm['R0']['V_share']), 'data-level', 0,
      note='relative reduction of the V share of admitted template beats (0.393 % -> 0.138 %); the count fell 145 -> 48 (-67 %)')
claim(RR, 'summary', 'V contamination removed in record 208 (%)', 100, 100 * (1 - pr['T2']['208']['V'] / pr['R0']['208']['V']), 'data-level', 0)
claim(RR, 'summary', 'six-seed paired supported macro F1', 0.014, g[('T2', 'R0', 'pooled')]['fold_delta_mean'], '42/1/2/3/4/5', 3,
      verdict='correct-but-definition-unstated',
      note='fold-mean (G3) statistic; the pooled-OOF difference on the same six seeds is +0.011; neither is a confirmation estimate')
claim(RR, 'summary', 'V recall E602 (six seeds)', 0.814, m('R0', ALL6, 'V_recall'), '42/1/2/3/4/5', 3)
claim(RR, 'summary', 'V recall P6-T2 (six seeds)', 0.863, m('T2', ALL6, 'V_recall'), '42/1/2/3/4/5', 3)
claim(RR, 'summary', 'S recall E602 (six seeds)', 0.528, m('R0', ALL6, 'S_recall'), '42/1/2/3/4/5', 3)
claim(RR, 'summary', 'S recall P6-T2 (six seeds)', 0.546, m('T2', ALL6, 'S_recall'), '42/1/2/3/4/5', 3)
w6 = g[('T2', 'R0', 'pooled')]['worst_patient_change']
claim(RR, 'summary', 'no patient loses more than 0.15 (worst loss, six seeds)', -0.15, w6['delta'], '42/1/2/3/4/5', 2, verdict='correct',
      note=f"worst: {w6['patient']} {w6['class']} {w6['delta']:+.3f}")
# ---- leaderboard table of the research report (selection seeds)
for x, f1, s_, v_, ns, nv, nf, fp in (('R0', 0.479, 0.545, 0.825, 0.046, 0.037, 0.022, 0.019), ('T1', 0.478, 0.553, 0.843, 0.041, 0.046, 0.027, 0.020),
                                      ('T2', 0.496, 0.564, 0.874, 0.040, 0.038, 0.026, 0.025), ('T3', 0.492, 0.635, 0.804, 0.041, 0.034, 0.018, 0.018),
                                      ('T5', 0.490, 0.546, 0.822, 0.044, 0.035, 0.020, 0.039), ('M1', 0.492, 0.526, 0.865, 0.044, 0.041, 0.017, 0.042),
                                      ('F1', 0.493, 0.565, 0.824, 0.041, 0.034, 0.022, 0.032), ('C1', 0.491, 0.584, 0.856, 0.043, 0.039, 0.028, 0.025)):
    for key, rep in (('macro_f1_supported', f1), ('S_recall', s_), ('V_recall', v_), ('N_to_S_rate', ns), ('N_to_V_rate', nv),
                     ('N_to_F_rate', nf), ('F_precision', fp)):
        claim(RR, 'section 3 table', f'P6-{x} {key}', rep, m(x, SEL, key), '42/1/2', 3)
for x, rep, folds in (('T1', -0.003, 2), ('T2', 0.020, 5), ('T3', 0.007, 3), ('T5', 0.008, 3), ('M1', 0.009, 4), ('F1', 0.012, 5)):
    c = g[(x, 'R0', 'selection')]
    claim(RR, 'section 3 table', f'P6-{x} paired delta ({folds}/5 folds)', rep, c['fold_delta_mean'], '42/1/2', 3,
          note=f"folds better recomputed: {c['folds_better']}/5")
claim(RR, 'section 3 table', 'P6-C1 vs P6-T2 paired delta (0/5)', -0.009, g[('C1', 'T2', 'selection')]['fold_delta_mean'], '42/1/2', 3)
claim(RR, 'section 3 table', 'P6-M1 decision: rejected for S and per-patient gates', 0, 0, '42/1/2', 0, verdict='incomplete',
      note='M1 also failed G3 (fold-mean +0.0085 < +0.010); failed gates G3, G5, G8')
claim(RR, 'section 3 table', 'P6-F1 "passes gates; no F improvement"', 0, 0, '42/1/2', 0, verdict='correct',
      note='F1 passed every gate vs P6-R0 but was never run on the fresh seeds required for selection candidates')
for x, rep_f, rep_s, rep_v in (('T2', 0.490, 0.528, 0.852), ('C1', 0.494, 0.541, 0.825), ('R0', 0.485, 0.511, 0.804)):
    claim(RR, 'section 3 table (robustness row)', f'P6-{x}R supported macro F1', rep_f, m(x, CONF, 'macro_f1_supported'), '3/4/5', 3)
    claim(RR, 'section 3 table (robustness row)', f'P6-{x}R S recall', rep_s, m(x, CONF, 'S_recall'), '3/4/5', 3)
    claim(RR, 'section 3 table (robustness row)', f'P6-{x}R V recall', rep_v, m(x, CONF, 'V_recall'), '3/4/5', 3)
claim(RR, 'section 3 table (robustness row)', 'T2R vs R0R paired delta (4/5)', 0.008, g[('T2', 'R0', 'confirmation')]['fold_delta_mean'], '3/4/5', 3)
# ---- answers section
claim(RR, 'section 4', 'V recall gain (six seeds)', 0.049, m('T2', ALL6, 'V_recall') - m('R0', ALL6, 'V_recall'), '42/1/2/3/4/5', 3)
claim(RR, 'section 4', 'S recall gain (six seeds)', 0.018, m('T2', ALL6, 'S_recall') - m('R0', ALL6, 'S_recall'), '42/1/2/3/4/5', 3)
claim(RR, 'section 4', 'S precision E602 (six seeds)', 0.18, m('R0', ALL6, 'S_precision'), '42/1/2/3/4/5', 2, note='0.1886 rounds to 0.19')
claim(RR, 'section 4', 'S precision P6-T2 (six seeds)', 0.21, m('T2', ALL6, 'S_precision'), '42/1/2/3/4/5', 2)
claim(RR, 'section 4', 'N->V change (six seeds)', 0.004, m('T2', ALL6, 'N_to_V_rate') - m('R0', ALL6, 'N_to_V_rate'), '42/1/2/3/4/5', 3)
claim(RR, 'section 4', 'N->S change (six seeds)', -0.004, m('T2', ALL6, 'N_to_S_rate') - m('R0', ALL6, 'N_to_S_rate'), '42/1/2/3/4/5', 3)
claim(RR, 'section 4', 'patient 215 V recall E602 (six seeds)', 0.31, pat('R0', ALL6, 215, 'V'), '42/1/2/3/4/5', 2)
claim(RR, 'section 4', 'patient 215 V recall P6-T2 (six seeds)', 0.74, pat('T2', ALL6, 215, 'V'), '42/1/2/3/4/5', 2)
claim(RR, 'section 4', 'patient 208 V recall E602', 0.92, pat('R0', SEL, 208, 'V'), '42/1/2', 2, note='selection seeds (unstated in the report)')
claim(RR, 'section 4', 'patient 208 V recall P6-T2', 0.99, pat('T2', SEL, 208, 'V'), '42/1/2', 2)
claim(RR, 'section 4', 'patient 207 S recall E602', 0.47, pat('R0', SEL, 207, 'S'), '42/1/2', 2)
claim(RR, 'section 4', 'patient 207 S recall P6-T2', 0.36, pat('T2', SEL, 207, 'S'), '42/1/2', 2)
claim(RR, 'section 4', 'patient 118 V recall E602', 0.21, pat('R0', SEL, 118, 'V'), '42/1/2', 2)
claim(RR, 'section 4', 'patient 118 V recall P6-T2', 0.10, pat('T2', SEL, 118, 'V'), '42/1/2', 2)
claim(RR, 'section 4', 'fresh-seed gain', 0.008, g[('T2', 'R0', 'confirmation')]['fold_delta_mean'], '3/4/5', 3,
      note='fold-mean statistic; pooled-OOF difference on 3/4/5 is +0.0048')
claim(RR, 'section 4', 'fresh-seed N->V change', 0.007, m('T2', CONF, 'N_to_V_rate') - m('R0', CONF, 'N_to_V_rate'), '3/4/5', 3)
claim(RR, 'section 2 / template report', 'recovery median v2 (beats)', 4, tm['R0']['median_of_record_median_recovery_beats'], 'data-level', 1,
      verdict='definition-issue', note='median over 23 records of per-record median stretch; records without any invalid stretch count as 0. '
                                       f"Pooled median stretch: {R['template']['evaluation_beats']['v2 (E602 / P6-R0)']['pooled_median_beats']} beats")
claim(RR, 'section 2 / template report', 'recovery median quarantine (beats)', 8.5, tm['T2']['median_of_record_median_recovery_beats'], 'data-level', 1,
      verdict='definition-issue', note=f"pooled median stretch: {R['template']['evaluation_beats']['v3 quarantine (P6-T2)']['pooled_median_beats']} beats; "
                                       f"beats inside invalid stretches 3,744 -> 6,103 (+63 %)")
claim(RR, 'section 2', 'coverage change (pp)', -4.7, 100 * (tm['T2']['valid_coverage'] - tm['R0']['valid_coverage']), 'data-level', 1)
claim(RR, 'section 2', 'V contamination v2 (%)', 0.39, 100 * tm['R0']['V_share'], 'data-level', 2)
claim(RR, 'section 2', 'V contamination quarantine (%)', 0.14, 100 * tm['T2']['V_share'], 'data-level', 2)
t1, t3 = A.template_summary('7813047b0bda', 'v3'), A.template_summary('53cfb096e558', 'v3')
claim(RR, 'section 2', 'strict admission: V contamination change (%)', -10, 100 * (t1['V_share'] / tm['R0']['V_share'] - 1), 'data-level', 0,
      note='-11.0 % (truncated to -10 %)')
claim(RR, 'section 2', 'multiple clusters: coverage change (pp)', -9, 100 * (t3['valid_coverage'] - tm['R0']['valid_coverage']), 'data-level', 0)
claim(RR, 'section 2', 'multiple clusters: S contamination change (%)', 60, 100 * (t3['S_share'] / tm['R0']['S_share'] - 1), 'data-level', 0)
lb6 = {r['experiment']: r for r in __import__('csv').DictReader(open(ROOT / 'phase6' / 'reports' / 'PHASE6_EXPERIMENT_LEADERBOARD.csv', encoding='utf-8'))}
claim(RR, 'section 3 note', 'parameters identical across CNN variants: 48,085 (48,725 for M1)', 0, 0, 'all', 0, verdict='incomplete',
      note=f"P6-T5 has {lb6['P6-T5']['n_params']} parameters (one extra side feature)")
inf = [float(r['infer_ms_per_beat']) for r in lb6.values()]
claim(RR, 'section 3 note', 'inference 0.11-0.14 ms per beat', 0.11, min(inf), 'all', 2, verdict='rounding',
      note=f'range over runs {min(inf):.3f}-{max(inf):.3f} ms per beat (desktop CPU, batched)')
# ---- best-model report (selection seeds unless stated)
for key, r0, t2 in (('S_precision', 0.177, 0.205), ('S_recall', 0.545, 0.565), ('S_f1', 0.267, 0.301), ('V_precision', 0.575, 0.587),
                    ('V_recall', 0.825, 0.874), ('V_f1', 0.677, 0.702), ('N_precision', 0.992, 0.992), ('N_recall', 0.896, 0.896),
                    ('N_f1', 0.941, 0.942), ('F_precision', 0.019, 0.025), ('F_recall', 0.059, 0.085), ('N_false_positive_rate', 0.104, 0.104)):
    claim(BM, 'results table', f'E602 {key}', r0, m('R0', SEL, key), '42/1/2', 3)
    claim(BM, 'results table', f'P6-T2 {key}', t2, m('T2', SEL, key), '42/1/2', 3)
fc_r0, fc_t2 = five_class('R0', SEL), five_class('T2', SEL)
claim(BM, 'results table', 'E602 5-class macro F1', 0.383, fc_r0[0], '42/1/2', 3)
claim(BM, 'results table', 'P6-T2 5-class macro F1', 0.397, fc_t2[0], '42/1/2', 3)
claim(BM, 'results table', 'E602 balanced accuracy (supported)', 0.581, m('R0', SEL, 'N_recall') * 0 + np.mean([np.mean(A.cm_stats(st.load('R0', s).sum(0))[5][:4]) for s in SEL]), '42/1/2', 3)
claim(BM, 'results table', 'P6-T2 balanced accuracy (supported)', 0.605, np.mean([np.mean(A.cm_stats(st.load('T2', s).sum(0))[5][:4]) for s in SEL]), '42/1/2', 3)
claim(BM, 'results table', 'E602 six-seed supported macro F1', 0.482, m('R0', ALL6, 'macro_f1_supported'), '42/1/2/3/4/5', 3)
claim(BM, 'results table', 'P6-T2 six-seed supported macro F1', 0.493, m('T2', ALL6, 'macro_f1_supported'), '42/1/2/3/4/5', 3)
for k, (a, b) in enumerate(zip((0.47, 0.63, 0.63, 0.66, 0.64), (0.50, 0.67, 0.65, 0.67, 0.64))):
    fr = np.mean([A.fold_f1(st, st.load('R0', s))[k] for s in SEL])
    ft = np.mean([A.fold_f1(st, st.load('T2', s))[k] for s in SEL])
    claim(BM, 'results table', f'E602 fold {k + 1} supported macro F1', a, fr, '42/1/2', 2,
          note='fold 1 averages N,S,V,F; folds 2-5 average N,S,V only (F < 50 beats in those folds)')
    claim(BM, 'results table', f'P6-T2 fold {k + 1} supported macro F1', b, ft, '42/1/2', 2)
claim(BM, 'results table', 'valid-template coverage E602 (%)', 92.3, 100 * tm['R0']['valid_coverage'], 'data-level', 1)
claim(BM, 'results table', 'valid-template coverage P6-T2 (%)', 87.6, 100 * tm['T2']['valid_coverage'], 'data-level', 1)
claim(BM, 'gates', 'fresh-seed statement: "The gain is real but modest"', 0, 0, '3/4/5', 0, verdict='unsupported',
      note='fresh-seed paired gain +0.0048 (pooled) with a patient-bootstrap 95 % interval that includes zero; "real" is not demonstrated')
claim(BM, 'per patient', 'patient 215 V recall E602 -> P6-T2 (3 seeds)', 0.30, pat('R0', SEL, 215, 'V'), '42/1/2', 2)
claim(BM, 'per patient', 'patient 215 V recall P6-T2 (3 seeds)', 0.67, pat('T2', SEL, 215, 'V'), '42/1/2', 2)
claim(BM, 'per patient', 'patient 106 V recall E602 -> P6-T2', 0.87, pat('R0', SEL, 106, 'V'), '42/1/2', 2)
claim(BM, 'per patient', 'patient 106 V recall P6-T2', 0.95, pat('T2', SEL, 106, 'V'), '42/1/2', 2)
claim(BM, 'per patient', 'patient 208 N recall E602', 0.71, pat('R0', SEL, 208, 'N'), '42/1/2', 2)
claim(BM, 'per patient', 'patient 208 N recall P6-T2', 0.81, pat('T2', SEL, 208, 'N'), '42/1/2', 2)
claim(BM, 'per patient', 'patient 207 V recall P6-T2', 0.23, pat('T2', SEL, 207, 'V'), '42/1/2', 2)
claim(BM, 'per patient', 'patient 209 S recall E602', 0.46, pat('R0', SEL, 209, 'S'), '42/1/2', 2)
claim(BM, 'per patient', 'patient 209 S recall P6-T2', 0.51, pat('T2', SEL, 209, 'S'), '42/1/2', 2)
claim(BM, 'per patient', 'patient 223 V recall E602', 0.66, pat('R0', SEL, 223, 'V'), '42/1/2', 2)
claim(BM, 'per patient', 'patient 223 V recall P6-T2', 0.62, pat('T2', SEL, 223, 'V'), '42/1/2', 2)
claim(BM, 'per patient', 'patient 201/202 S recall P6-T2', 0.30, float(np.nanmean([A.cm_stats(st.load('T2', s)[st.patients.index('subject_201_202')])[5][1] for s in SEL])), '42/1/2', 2)
claim(BM, 'per patient', 'patient 230 N recall P6-T2', 0.65, pat('T2', SEL, 230, 'N'), '42/1/2', 2)
# ---- F
f_by_patient = {p: int(((st.y == 3) & (st.subject == p)).sum()) for p in st.patients}
claim('PHASE6_F_CLASS_ANALYSIS.md', 'section 5', 'F beats outside patient 208', 42, sum(v for p, v in f_by_patient.items() if p != 'subject_208'),
      'data-level', 0, verdict='wrong (off by one)', note='415 F beats in total; 372 in patient 208, 43 in 9 other patients (the Phase-4 report states 373 for 208)')
# explanatory notes for the rounding verdicts
NOTES = {'P6-R0 macro_f1_supported': 'double rounding: 0.478481 -> 0.4785 (leaderboard, 4 d.p.) -> 0.479',
         'V contamination removed overall (%)': '64.8 % truncated to 64 %; 65 % when rounded. Count fell 145 -> 48 (-67 %)',
         'coverage change (pp)': 'computed from the rounded coverages 92.3 % and 87.6 %; unrounded 92.26 % -> 87.65 % = -4.62 pp',
         'S precision E602 (six seeds)': '0.1886 rounds to 0.19',
         'P6-T2 S_recall': '0.564462 rounds to 0.564 (the leaderboard and research report give 0.564)'}
for r in rows:
    if r['claim'] in NOTES and r['verdict'] == 'rounding':
        r['note'] = NOTES[r['claim']]
claim('PHASE6_F_CLASS_ANALYSIS.md', 'section 5', 'F patients other than 208', 9, sum(1 for p, v in f_by_patient.items() if p != 'subject_208' and v > 0), 'data-level', 0)
A.write_csv(ROOT / 'phase6_1' / 'reports' / 'PHASE6_1_CLAIM_CHECK.csv', rows)
bad = [r for r in rows if r['verdict'] != 'correct']
print(f'{len(rows)} claims checked; {len(bad)} not plainly correct:')
for r in bad:
    print(f"  [{r['verdict']}] {r['document']} {r['location']}: {r['claim']} reported {r['reported']} recomputed {r['recomputed']} ({r['seed_set_of_recomputation']}) {r['note']}")
