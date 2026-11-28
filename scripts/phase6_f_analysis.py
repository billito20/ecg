"""Phase 6: F-class investigation on MIT-BIH development patients only (no INCART, no MIT-BIH test set).

1. F representation per training fold.  2. F morphology across patients (patient-specific or shared?).
3. F confusions in E602 out-of-fold predictions.  4. F-versus-rest research classifier (logistic regression,
5 patient-grouped folds) with the pre-registered learnability criterion.
Writes phase6/reports/f_analysis.json.
"""
import os
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ['ECG_EXP_ROOT'] = str(ROOT / 'phase6')
sys.path.insert(0, str(ROOT / 'scripts'))
import _bootstrap  # noqa: E402,F401
import numpy as np  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

from ecgml.common import ROOT as R, load_json, save_json  # noqa: E402
from ecgml.features import zscore  # noqa: E402
from ecgml.p4engine import CLASSES, P4, data_id, folds, load_data, load_experiment, logreg_features  # noqa: E402

F = 3


def corr(a, b):
    a, b = a - a.mean(), b - b.mean()
    return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum()))


def main():
    cfg = load_experiment('P6-R0')
    d, pre = load_data(data_id(cfg))
    y, subj = d['y'].astype(int), d['subject']
    fl = folds()
    out = {}

    # 1. representation per training fold
    rep = []
    for k, held in enumerate(fl):
        tr = ~np.isin(subj, held)
        c = Counter(subj[tr & (y == F)])
        rep.append({'fold': k + 1, 'held_out': held, 'train_F_beats': int(sum(c.values())), 'train_F_patients': len(c),
                    'largest_train_patient_share': max(c.values()) / max(sum(c.values()), 1) if c else None,
                    'held_out_F_beats': int((~tr & (y == F)).sum())})
    out['f_per_fold'] = rep

    # 2. morphology: per-patient median templates (z-scored beats)
    z = zscore(d['windows_mv'])
    tmpl = {}
    for p in sorted(set(subj)):
        for c in (0, 2, 3):
            m = (subj == p) & (y == c)
            if m.sum() >= 5:
                tmpl[(p, CLASSES[c])] = np.median(z[m], axis=0)
    f_pats = [p for (p, c) in tmpl if c == 'F']
    sim = {}
    for p in f_pats:
        f = tmpl[(p, 'F')]
        other_f = [corr(f, tmpl[(q, 'F')]) for q in f_pats if q != p]
        own = {c: corr(f, tmpl[(p, c)]) for c in ('N', 'V') if (p, c) in tmpl}
        other_v = [corr(f, tmpl[(q, 'V')]) for (q, c) in tmpl if c == 'V' and q != p]
        other_n = [corr(f, tmpl[(q, 'N')]) for (q, c) in tmpl if c == 'N' and q != p]
        sim[p] = {'F_beats': int(((subj == p) & (y == F)).sum()), 'mean_corr_to_other_patients_F': float(np.mean(other_f)) if other_f else None,
                  'corr_to_own_N': own.get('N'), 'corr_to_own_V': own.get('V'),
                  'mean_corr_to_other_patients_V': float(np.mean(other_v)), 'mean_corr_to_other_patients_N': float(np.mean(other_n))}
    out['f_template_similarity'] = sim

    # 3. confusions of E602 (phase-4 out-of-fold predictions, 3 seeds)
    conf = Counter()
    false_f = Counter()
    for s in (42, 1, 2):
        o = np.load(R / 'phase4' / 'runs' / 'E602' / f'oof_s{s}.npz')
        p_, yy, ss = o['scores'].argmax(1), o['y'], o['subject']
        conf.update(CLASSES[k] for k in p_[yy == F])
        false_f.update(f'{CLASSES[t]}:{q}' for t, q in zip(yy[(p_ == F) & (yy != F)], ss[(p_ == F) & (yy != F)]))
    out['e602_true_F_predicted_as_sum3seeds'] = dict(conf)
    out['e602_false_F_sources_top_sum3seeds'] = false_f.most_common(10)

    # 4. F-vs-rest research classifier (out of fold), relative + absolute summary features
    lcfg = dict(cfg, model={'type': 'logreg', 'morphology_points': 32, 'C': 0.1},
                inputs={'channels': ['diff_v2'], 'side_blocks': ['timing_v1', 'pr_v2', 'rr_v2']})
    x, names = logreg_features(d, pre, lcfg)
    yb = (y == F).astype(int)
    oof = np.zeros(len(y))
    per_fold = []
    for k, held in enumerate(fl):
        te = np.isin(subj, held)
        m = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, class_weight='balanced', max_iter=3000, random_state=42))
        m.fit(x[~te], yb[~te])
        oof[te] = m.predict_proba(x[te])[:, 1]
        tr_scores = m.predict_proba(x[~te])[:, 1]
        # operating threshold chosen on the TRAINING folds: the score giving 50 % F recall there
        thr = float(np.quantile(tr_scores[yb[~te] == 1], 0.5))
        pred = oof[te] >= thr
        tp = int((pred & (yb[te] == 1)).sum())
        per_fold.append({'fold': k + 1, 'held_out_F': int(yb[te].sum()), 'threshold_from_training_folds': thr,
                         'recall': tp / max(int(yb[te].sum()), 1), 'precision': tp / max(int(pred.sum()), 1),
                         'predicted_F': int(pred.sum()),
                         'average_precision': float(average_precision_score(yb[te], oof[te])) if yb[te].any() else None})
    pooled_pred = np.zeros(len(y), dtype=bool)
    for k, held in enumerate(fl):
        te = np.isin(subj, held)
        pooled_pred[te] = oof[te] >= per_fold[k]['threshold_from_training_folds']
    is208 = subj == 'subject_208'
    res = {'roc_auc': float(roc_auc_score(yb, oof)), 'average_precision': float(average_precision_score(yb, oof)),
           'prevalence (chance AP)': float(yb.mean()), 'per_fold': per_fold,
           'pooled_at_training_fold_thresholds': {
               'precision': float((pooled_pred & (yb == 1)).sum() / max(pooled_pred.sum(), 1)),
               'recall_208': float(pooled_pred[is208 & (yb == 1)].mean()),
               'recall_other_patients': float(pooled_pred[~is208 & (yb == 1)].mean()),
               'predicted_F': int(pooled_pred.sum())}}
    prec, rec, _ = precision_recall_curve(yb, oof)
    res['best_precision_at_recall_ge_0.3'] = float(prec[rec >= 0.3].max())
    res['best_precision_at_recall_ge_0.5'] = float(prec[rec >= 0.5].max())
    pa = res['pooled_at_training_fold_thresholds']
    res['meets_preregistered_learnability'] = bool(pa['recall_208'] >= 0.30 and pa['recall_other_patients'] >= 0.30 and pa['precision'] >= 0.20)
    out['f_vs_rest_classifier'] = res
    (P4 / 'reports').mkdir(exist_ok=True)
    save_json(P4 / 'reports' / 'f_analysis.json', out)
    import json
    print(json.dumps(out, indent=1, default=str))


if __name__ == '__main__':
    main()
