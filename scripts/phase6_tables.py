"""Phase 6 leaderboard and per-patient results (from saved runs; development patients only)."""
import csv
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ['ECG_EXP_ROOT'] = str(ROOT / 'phase6')
sys.path.insert(0, str(ROOT / 'scripts'))
import _bootstrap  # noqa: E402,F401

from ecgml.common import load_json  # noqa: E402
from ecgml.p4engine import CLASSES, P4  # noqa: E402
from ecgml.p4report import leaderboard  # noqa: E402

EXPS = ['P6-R0', 'P6-T1', 'P6-T2', 'P6-T3', 'P6-T5', 'P6-M1', 'P6-F1', 'P6-C1', 'P6-R0R', 'P6-T2R', 'P6-C1R']
REF_OF = {'P6-T2R': 'P6-R0R', 'P6-C1R': 'P6-R0R'}


def main():
    out = P4 / 'reports'
    path = out / 'PHASE6_EXPERIMENT_LEADERBOARD.csv'
    rows = leaderboard(EXPS, ['P6-R0', 'P6-R0R'], path)
    # append Phase-6 gate verdicts, template mechanism and F/N->V/N->F columns
    for r in rows:
        e = r['experiment']
        s = load_json(P4 / 'runs' / e / 'summary.json')
        m = s['metrics']
        cfg = load_json(P4 / 'runs' / e / 'config.json')
        t3 = cfg.get('template_v3') or {}
        r['template'] = next((k for k in ('strict', 'quarantine', 'multi', 'rollback') if t3.get(k)), 'v2' if not t3 else 'v2 (+confidence)')
        r['class_patient_cap'] = cfg['training'].get('class_patient_cap', '')
        for k in ('V_recall', 'V_precision', 'N_to_V_rate', 'N_to_F_rate', 'F_precision', 'F_recall', 'no_history_macro_f1_supported'):
            r[k] = round(m[k]['mean'], 4) if m.get(k) and m[k]['mean'] is not None else ''
        ref = REF_OF.get(e, 'P6-R0')
        g = P4 / 'runs' / e / f'gates_vs_{ref}.json'
        if g.exists() and e != ref:
            gj = load_json(g)
            r['phase6_gates_reference'] = ref
            r['phase6_promotable'] = gj['promotable']
            r['phase6_failed_gates'] = ' '.join(k for k, v in gj['gates'].items() if not v)
            r['F_learnability_criterion_met'] = gj['F_learnability_criterion_met']
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(path, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    # per-patient results (seed-averaged recall) for the reference, all single-change candidates and the combination
    pp_exps = ['P6-R0', 'P6-T1', 'P6-T2', 'P6-T3', 'P6-T5', 'P6-M1', 'P6-F1', 'P6-C1']
    summ = {e: load_json(P4 / 'runs' / e / 'summary.json') for e in pp_exps}
    with open(out / 'PHASE6_PER_PATIENT_RESULTS.csv', 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['patient'] + [f'n_{c}' for c in CLASSES] + [f'{e}_recall_{c}' for e in pp_exps for c in 'NSVF']
                   + [f'{e}_N_to_S' for e in pp_exps] + [f'{e}_macro_f1' for e in pp_exps])
        for p in summ['P6-R0']['per_patient']:
            sup = summ['P6-R0']['per_patient'][p]['support']
            row = [p.replace('subject_', '')] + [sup[c] for c in CLASSES]
            for e in pp_exps:
                for c in 'NSVF':
                    v = summ[e]['per_patient'][p]['recall'][c]
                    row.append('' if v is None else round(v, 4))
            row += [round(summ[e]['per_patient'][p]['N_to_S'], 1) for e in pp_exps]
            row += [round(summ[e]['per_patient'][p]['macro_f1'], 4) for e in pp_exps]
            w.writerow(row)
    print(f'{len(rows)} leaderboard rows; per-patient table for {len(pp_exps)} experiments written to {out}')


if __name__ == '__main__':
    main()
