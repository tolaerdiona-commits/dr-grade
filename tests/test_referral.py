"""Phase 9 referral policies (synthetic numbers only)."""

import math

import numpy as np
import pytest

from dr_grade.referral import compare_extra_referrals, local_calibration, local_threshold


def _clinic(n=2000, seed=0, shift=0.0):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 5, n)
    return y, y + shift + rng.normal(0, 0.8, n)


def test_same_number_of_photos_sent_by_both_policies():
    y, s = _clinic()
    r = compare_extra_referrals(y, s, np.random.default_rng(1).random(y.size), 1.5, 0.1, 50)
    assert r["extra_sent"] == 200
    for policy in ("unsure", "lower_threshold"):
        sent = r[policy]["tp"] + r[policy]["fp"]
        assert sent == r["base"]["tp"] + r["base"]["fp"] + 200


def test_perfect_signal_wins_and_random_signal_loses():
    y, s = _clinic()
    missed = ((y >= 2) & (s < 1.5)).astype(float)
    good = compare_extra_referrals(y, s, missed, 1.5, 0.1, 200)
    assert good["sensitivity_gain"] > 0 and good["sensitivity_gain_ci95"][0] > 0
    rand = compare_extra_referrals(y, s, np.random.default_rng(1).random(y.size), 1.5, 0.1, 200)
    assert rand["sensitivity_gain"] < 0


def test_score_as_signal_equals_lower_threshold():
    y, s = _clinic()
    r = compare_extra_referrals(y, s, s, 1.5, 0.1, 50)
    assert r["sensitivity_gain"] == 0
    assert r["unsure"] == r["lower_threshold"]


def test_budget_is_capped_at_the_cleared_photos():
    r = compare_extra_referrals([0, 2, 3], [0.1, 0.2, 3.0], [0, 1, 0], 1.0, 1.0, 10)
    assert r["extra_sent"] == 2
    assert r["unsure"]["sensitivity"] == 1.0


def test_bad_inputs():
    with pytest.raises(ValueError):
        compare_extra_referrals([0, 2], [0.1, 0.2], [0, 1], 1.0, 1.5)
    with pytest.raises(ValueError):
        compare_extra_referrals([0, 2], [0.1, 0.2], [0], 1.0, 0.1)
    with pytest.raises(ValueError):
        compare_extra_referrals([0, 1], [0.1, 0.2], [0, 1], 1.0, 0.1)
    with pytest.raises(ValueError):
        local_calibration([0, 2], [0.1, 0.2], 2)


def test_local_threshold_needs_19_referable_photos_for_95_percent():
    assert local_threshold(np.arange(18.0)) == -math.inf
    assert local_threshold(np.arange(19.0)) == 0.0
    assert local_threshold(np.arange(39.0)) == 1.0


def test_local_calibration_restores_sensitivity_after_a_shift():
    y, s = _clinic(shift=-0.8)
    assert (s[y >= 2] >= 0.7).mean() < 0.93  # a threshold from another clinic misses the target
    r = local_calibration(y, s, 200, n_draws=300)
    assert r["sensitivity_mean"] >= 0.945
    assert r["share_send_everyone"] == 0
    assert r["sensitivity_p5"] < r["sensitivity_mean"]


def test_local_calibration_small_sample_sends_everyone():
    y, s = _clinic()
    r = local_calibration(y, s, 10, n_draws=50)
    assert r["share_send_everyone"] == 1.0
    assert r["referral_rate_mean"] == 1.0
