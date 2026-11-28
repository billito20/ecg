"""Phase 6.1 audit statistics: the vectorised confusion-matrix metrics equal ecgml.metrics.evaluate; the bootstrap and
the permutation machinery give the observed statistic at the identity resample / identity assignment; the
multiplicity adjustments match hand-computed values."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import phase6_1_audit as A  # noqa: E402
from ecgml.metrics import evaluate  # noqa: E402


def _cm(y, p):
    cm = np.zeros((5, 5))
    np.add.at(cm, (y, p), 1)
    return cm


def test_confusion_metrics_equal_evaluate():
    rng = np.random.default_rng(0)
    for _ in range(25):
        y = rng.choice(5, 4000, p=[.8, .08, .07, .04, .01])
        p = rng.choice(5, 4000, p=[.7, .1, .1, .08, .02])
        agree = rng.random(4000) < 0.6  # correlated predictions so that every F1 value is non-trivial
        p[agree] = y[agree]
        cm = _cm(y, p)
        e = evaluate(y, p, A.CLASSES)
        assert abs(float(A.macro(cm, 'dynamic50')) - e['macro_f1_supported_classes']) < 1e-12
        _, _, _, f1, prec, rec = A.cm_stats(cm)
        for i, c in enumerate(A.CLASSES):
            ref = e['per_class'][c]
            for mine, theirs in ((f1[i], ref['f1']), (prec[i], ref['precision']), (rec[i], ref['recall'])):
                assert (theirs is None and np.isnan(mine)) or abs(mine - theirs) < 1e-12


def test_f1_zero_when_class_never_predicted():
    y = np.array([0] * 90 + [1] * 10)
    p = np.zeros(100, dtype=int)
    _, _, _, f1, prec, _ = A.cm_stats(_cm(y, p))
    assert f1[1] == 0 and np.isnan(prec[1]) and np.isnan(f1[2])


def test_identity_resample_and_assignment_reproduce_observed():
    rng = np.random.default_rng(1)
    n_pat = 6
    cms_x = [rng.integers(0, 30, size=(n_pat, 5, 5)) for _ in range(2)]
    cms_r = [rng.integers(0, 30, size=(n_pat, 5, 5)) for _ in range(2)]
    obs = np.mean([A.macro(a.sum(0), 'fixed') - A.macro(b.sum(0), 'fixed') for a, b in zip(cms_x, cms_r)])
    W = np.ones((1, n_pat))
    bx = np.mean([A.boot_metrics(A.resampled(c, W))['fixed'] for c in cms_x], axis=0)
    br = np.mean([A.boot_metrics(A.resampled(c, W))['fixed'] for c in cms_r], axis=0)
    assert abs((bx - br)[0] - obs) < 1e-12
    # all-ones swap assignment = the models as observed; all-zeros = swapped (statistic negated)
    D = [(a - b).reshape(n_pat, 25).astype(float) for a, b in zip(cms_x, cms_r)]
    tx = [a.sum(0).reshape(25).astype(float) for a in cms_x]
    tr = [b.sum(0).reshape(25).astype(float) for b in cms_r]
    for bits, sign in ((np.ones((1, n_pat)), 1), (np.zeros((1, n_pat)), -1)):
        stat = np.mean([A.macro_vec((t_r + bits @ d).reshape(-1, 5, 5), 'fixed') - A.macro_vec((t_x - bits @ d).reshape(-1, 5, 5), 'fixed')
                        for d, t_x, t_r in zip(D, tx, tr)])
        assert abs(stat - sign * obs) < 1e-12


def test_holm_and_bh():
    p = [0.01, 0.04, 0.03, 0.20]
    assert np.allclose(A.holm(p), [0.04, 0.09, 0.09, 0.20])
    assert np.allclose(A.bh(p), [0.04, 0.0533333333, 0.0533333333, 0.20])
