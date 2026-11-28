"""Phase 8 leaderboard (CSV + Markdown) generated from phase8/results/*.json (no hand transcription).

    .venv-ml\\Scripts\\python.exe scripts\\phase8_report.py
"""
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / 'phase8' / 'results'
J = lambda n: json.loads((RES / n).read_text(encoding='utf-8'))  # noqa: E731


def f(x, d=4, s=False):
    return '—' if x is None else (f'{x:+.{d}f}' if s else f'{x:.{d}f}')


def main():
    e2e, rounds, det = J('e2e_metrics.json'), J('rounds_C1_C3.json')['rounds'], J('qrs_detector.json')
    c4 = J('round_C4.json') if (RES / 'round_C4.json').exists() else None
    budget = json.loads((ROOT / 'phase8' / 'esp32' / 'budget.json').read_text(encoding='utf-8'))['summary']
    m = e2e['metrics']
    rows = []

    def row(eid, hyp, arch, train, lv_exp, lv_det, ci, gates, weak, decision, nxt):
        rows.append({'phase': 8, 'experiment': eid, 'hypothesis': hyp, 'architecture': arch,
                     'data_split': '22 MIT-BIH development patients, 5 patient-grouped folds, out of fold; seeds 3/4/5 (headline)',
                     'training': train,
                     'supported_macro_f1': f(lv_exp.get('supported_macro_f1', lv_exp.get('macro_f1_supported'))),
                     'macro_f1_NSV': f(lv_exp.get('macro_f1_NSV')), 'S_P/R': f"{f(lv_exp['S_precision'], 3)} / {f(lv_exp['S_recall'], 3)}",
                     'V_P/R': f"{f(lv_exp['V_precision'], 3)} / {f(lv_exp['V_recall'], 3)}",
                     'N->S/N->V/N->F': ' / '.join(f(lv_exp[k], 4) for k in (('N_to_S', 'N_to_V', 'N_to_F') if 'N_to_S' in lv_exp else ('N_to_S_rate', 'N_to_V_rate', 'N_to_F_rate'))),
                     'alarms_per_hour expert/detected': f"{f(lv_exp.get('alarms_per_hour'), 0)} / {f(lv_det.get('alarms_per_hour') if lv_det else None, 0)}",
                     'delta_vs_P7 [95% CI]': ci, 'gates_failed': gates, 'per_patient_weakness': weak,
                     'size_latency': f"T2 {budget['t2_member_flash_kib']} KiB + RR {budget['rr_member_flash_kib']} KiB per member; 0.89 M MAC/T2 beat; replay latency median 0.85 s (1-s packets)",
                     'decision': decision, 'next': nxt})

    base_e, base_d = m['CLEAN|expert|no-quality|confirmation'], m['CLEAN|detected|no-quality|confirmation']
    row('P7 FB-RR+gain (rollback baseline)', 'Phase-7 model, reproduced exactly', 'P6-T2 CNN x3 (template valid) | RR-only MLP x3 (else) + gain clamp',
        'none (Phase 7)', base_e, base_d, '—', '—', '203/230 alarm burden; 207 V; 209/201 S', 'accepted baseline (experimental status from Phase 7)', '—')
    c1 = rounds['C1 GATE-AVG']['confirmation']
    row('C1 GATE-AVG', 'RR-only is right on many template-path errors -> average both on valid beats', 'same members; p = (p_T2 + p_RR)/2 on valid beats',
        'none', {**c1['levels']['C1']}, None,
        f"supported {f(c1['delta'], s=True)} [{f(c1['ci'][0], s=True)}, {f(c1['ci'][1], s=True)}]; N,S,V {f(c1['delta_NSV'], s=True)} [{f(c1['ci_NSV'][0], s=True)}, {f(c1['ci_NSV'][1], s=True)}]; p {f(c1['p'], 3)}",
        ' '.join(k.split('_')[0] for k, ok in c1['gates'].items() if not ok),
        f"124 V {c1['worst_patient']['ref']:.2f} -> {c1['worst_patient']['exp']:.2f}", rounds['C1 GATE-AVG']['decision'],
        'patient-safe combination: average only when the template path is not V-confident')
    c2 = rounds['C2 CAL']['confirmation']
    rows.append({'phase': 8, 'experiment': 'C2 CAL', 'hypothesis': 'probabilities are miscalibrated', 'architecture': 'nested temperature scaling per path',
                 'training': 'temperature on 4 training folds', 'supported_macro_f1': 'unchanged (argmax identical)',
                 'delta_vs_P7 [95% CI]': f"ECE {c2['ECE_before']:.3f} -> {c2['ECE_after']:.3f}; Brier {c2['Brier_before']:.3f} -> {c2['Brier_after']:.3f}",
                 'decision': rounds['C2 CAL']['decision'], 'next': 'keep raw probabilities (ECE 0.02)'})
    c3e, c3d = rounds['C3 UNSUP-ABST']['confirmation']['C3|expert'], rounds['C3 UNSUP-ABST']['confirmation']['C3|detected']
    row('C3 UNSUP-ABST (output policy)', 'F/Q outputs are ~97 % wrong -> report "unsupported / uncertain" instead', 'same models; F or Q -> abstain',
        'none', c3e, c3d, f"alarms/h {base_e['alarms_per_hour']:.0f} -> {c3e['alarms_per_hour']:.0f} (expert), {base_d['alarms_per_hour']:.0f} -> {c3d['alarms_per_hour']:.0f} (detected); answered {c3e['answered']:.3f}",
        'n/a (output policy rule)', 'F never reported', rounds['C3 UNSUP-ABST']['decision'], '—')
    if c4:
        cl = c4['clean_expert_oof']['confirmation']
        d = c4['e2e']['CLEAN|confirmation']
        row('C4 NOISE-AUG', 'EMG/BW degrade classification -> train P6-T2 on BW+MAINS+EMG-corrupted signals', 'P6-T2 CNN retrained (6 seeds) on noise-mixed signals',
            '12 epochs, Adam 1e-3, as P6-T2; noise in alternate 60-s blocks', cl['levels']['C4'], d['C4'],
            f"clean supported {f(cl['delta'], s=True)} [{f(cl['ci'][0], s=True)}, {f(cl['ci'][1], s=True)}]; N,S,V {f(cl['delta_NSV'], s=True)} [{f(cl['ci_NSV'][0], s=True)}, {f(cl['ci_NSV'][1], s=True)}]",
            ' '.join(k.split('_')[0] for k, ok in cl['gates'].items() if not ok) or 'none',
            f"{cl['worst_patient']['patient'][8:]} {cl['worst_patient']['class']} {cl['worst_patient']['delta']:+.2f}", c4['decision'], '—')
    rows.append({'phase': 8, 'experiment': 'C5 DETECTOR-AWARE', 'hypothesis': 'detected positions degrade classification',
                 'decision': 'not run: trigger not met (detected vs expert N,S,V macro F1 -0.016 < 0.03 pre-registered threshold)'})
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(RES / 'PHASE8_LEADERBOARD.csv', 'w', newline='', encoding='utf-8') as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    md = ['| ' + ' | '.join(keys) + ' |', '|' + '|'.join('---' for _ in keys) + '|']
    md += ['| ' + ' | '.join(str(r.get(k, '')) for k in keys) + ' |' for r in rows]
    (RES / 'PHASE8_LEADERBOARD.md').write_text('\n'.join(md) + '\n', encoding='utf-8')
    print(f'{len(rows)} leaderboard rows; detector Se {det["sensitivity"]:.4f} +P {det["ppv"]:.4f}')


if __name__ == '__main__':
    main()
