"""Phase 8 operating point: threshold rule and referral metrics (synthetic numbers only)."""

import numpy as np
import pytest

from dr_grade.operating_point import (
    bootstrap_referral,
    compare_rules,
    pick_threshold,
    referral_metrics,
)


def _sensitivity(y, s, t):
    ref = np.asarray(y) >= 2
    return (np.asarray(s)[ref] >= t).mean()


def test_pick_threshold_is_highest_with_target_sensitivity():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 5, 400)
    s = np.round(np.clip(y + rng.normal(0, 0.8, y.size), 0, 4), 4)
    t = pick_threshold(y, s, 0.95)
    assert _sensitivity(y, s, t) >= 0.95
    # Any higher candidate (the next distinct referable score above t) misses the target.
    above = np.unique(s[(y >= 2) & (s > t)])
    assert above.size and _sensitivity(y, s, above.min()) < 0.95


def test_pick_threshold_exact_count_and_float_edge():
    # 20 referable images: ceil(0.95 * 20) = 19, so t is the 19th highest (0.95 * 20
    # is 19.000000000000004 in floating point, which must not become 20).
    ref_scores = np.arange(20, 0, -1) / 10  # 2.0, 1.9, ..., 0.1
    y = np.r_[np.full(20, 3), np.zeros(5, int)]
    s = np.r_[ref_scores, np.zeros(5)]
    assert pick_threshold(y, s, 0.95) == pytest.approx(0.2)


def test_pick_threshold_ties_and_rounding():
    y = np.array([2, 2, 2, 2, 0])
    s = np.array([3.00004, 3.0, 1.0, 1.0, 0.5])  # rounds to 3.0, 3.0, 1.0, 1.0
    assert pick_threshold(y, s, 0.5) == 3.0
    assert pick_threshold(y, s, 0.75) == 1.0


def test_pick_threshold_needs_referable_images():
    with pytest.raises(ValueError):
        pick_threshold([0, 1, 0], [0.1, 0.2, 0.3])


def test_referral_metrics_counts():
    y = np.array([0, 0, 1, 2, 3, 4])
    referred = np.array([False, True, False, True, True, False])
    m = referral_metrics(y, referred)
    assert (m["tp"], m["fn"], m["fp"], m["tn"]) == (2, 1, 1, 2)
    assert m["sensitivity"] == pytest.approx(2 / 3)
    assert m["specificity"] == pytest.approx(2 / 3)
    assert m["referral_rate"] == pytest.approx(0.5)


def test_bootstrap_is_seeded_and_brackets_point():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 5, 300)
    referred = (y >= 2) ^ (rng.random(300) < 0.1)
    a = bootstrap_referral(y, referred, n_boot=200, seed=0)
    assert a == bootstrap_referral(y, referred, n_boot=200, seed=0)
    point = referral_metrics(y, referred)
    for key, (lo, hi) in a.items():
        assert lo <= point[key] <= hi


def test_compare_rules_reports_both_decisions():
    y = np.array([0, 1, 2, 3, 4, 0, 2])
    pred = np.array([0, 2, 1, 3, 4, 0, 2])
    s = np.array([0.2, 1.6, 1.4, 3.1, 3.9, 0.1, 2.2])
    out = compare_rules(y, s, pred, threshold=1.4, n_boot=50, seed=0)
    assert out["threshold"]["sensitivity"] == 1.0  # all four referable scores >= 1.4
    assert out["count_rule"]["sensitivity"] == pytest.approx(3 / 4)
    assert set(out["threshold"]["ci95"]) == {"sensitivity", "specificity", "referral_rate"}
