import numpy as np
import pytest
from sklearn.metrics import cohen_kappa_score

from dr_grade.metrics import DEFAULT_THRESHOLDS, apply_thresholds, optimize_thresholds, qwk


def test_qwk_matches_sklearn():
    rng = np.random.default_rng(0)
    y_true = rng.integers(0, 5, 300)
    y_pred = np.clip(y_true + rng.integers(-1, 2, 300), 0, 4)
    expected = cohen_kappa_score(y_true, y_pred, weights="quadratic")
    assert qwk(y_true, y_pred) == pytest.approx(expected)


def test_qwk_perfect_and_degenerate():
    y = np.array([0, 1, 2, 3, 4])
    assert qwk(y, y) == pytest.approx(1.0)
    assert qwk(np.zeros(5), np.zeros(5)) == 0.0


def test_apply_thresholds_default_rounding():
    preds = np.array([-1.0, 0.49, 0.5, 1.4, 2.6, 3.49, 3.5, 9.0])
    assert apply_thresholds(preds).tolist() == [0, 0, 1, 1, 3, 3, 4, 4]


def test_optimize_thresholds_improves_and_stays_sorted():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 5, 400)
    # A biased regressor: everything predicted 0.4 too low.
    preds = y - 0.4 + rng.normal(0, 0.25, 400)
    base = qwk(y, apply_thresholds(preds, DEFAULT_THRESHOLDS))
    thr, tuned = optimize_thresholds(preds, y)
    assert tuned > base
    assert tuned == pytest.approx(qwk(y, apply_thresholds(preds, thr)))
    assert thr == sorted(thr) and len(thr) == 4
