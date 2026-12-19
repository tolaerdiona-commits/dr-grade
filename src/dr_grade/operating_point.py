"""Referable-DR operating point (Phase 8, docs/plan.md).

The referable score is the CORN expected grade s = sum_k P(grade > k), rounded to 4
decimals as in the saved predictions. An image is referred if s >= t, where t is the
highest value that gives at least the target referable sensitivity on val: with the n
referable val images sorted by s from high to low, t is the s of the ceil(target * n)-th
one. Every number is reported next to the default count-rule decision (grade >= 2).
"""

from __future__ import annotations

import math

import numpy as np

from dr_grade.evaluate import REFERABLE_FROM

SCORE_DECIMALS = 4  # the saved predictions.csv stores the score rounded to 4 decimals


def pick_threshold(y_true, scores, target_sensitivity: float = 0.95) -> float:
    """Highest t with referable sensitivity (scores >= t) of at least the target."""
    if not 0 < target_sensitivity <= 1:
        raise ValueError(f"target_sensitivity must be in (0, 1], got {target_sensitivity}")
    y_true = np.asarray(y_true, int)
    scores = np.round(np.asarray(scores, float), SCORE_DECIMALS)
    ref = np.sort(scores[y_true >= REFERABLE_FROM])[::-1]
    if ref.size == 0:
        raise ValueError("no referable images: the threshold is undefined")
    # Small epsilon: 0.95 * 20 is 19.000000000000004 in floating point, not 19.
    k = math.ceil(target_sensitivity * ref.size - 1e-9)
    return float(ref[k - 1])


def referral_metrics(y_true, referred) -> dict[str, float]:
    """Referable sensitivity, specificity and referral rate of a binary decision."""
    y_ref = np.asarray(y_true, int) >= REFERABLE_FROM
    referred = np.asarray(referred, bool)
    n_pos, n_neg = int(y_ref.sum()), int((~y_ref).sum())
    tp = int((referred & y_ref).sum())
    tn = int((~referred & ~y_ref).sum())
    return {
        "sensitivity": tp / n_pos if n_pos else math.nan,
        "specificity": tn / n_neg if n_neg else math.nan,
        "referral_rate": float(referred.mean()) if referred.size else math.nan,
        "tp": tp,
        "fn": n_pos - tp,
        "fp": n_neg - tn,
        "tn": tn,
    }


def bootstrap_referral(
    y_true, referred, n_boot: int = 2000, seed: int = 0, level: float = 0.95
) -> dict[str, tuple[float, float]]:
    """Percentile-bootstrap CIs (images resampled) for sensitivity, specificity, rate."""
    y_true, referred = np.asarray(y_true, int), np.asarray(referred, bool)
    rng = np.random.default_rng(seed)
    keys = ("sensitivity", "specificity", "referral_rate")
    samples = {k: [] for k in keys}
    for _ in range(n_boot):
        idx = rng.integers(0, len(y_true), len(y_true))
        m = referral_metrics(y_true[idx], referred[idx])
        for k in keys:
            samples[k].append(m[k])
    alpha = (1 - level) / 2
    out = {}
    for k in keys:
        arr = np.asarray(samples[k], float)
        arr = arr[~np.isnan(arr)]
        out[k] = (float(np.quantile(arr, alpha)), float(np.quantile(arr, 1 - alpha)))
    return out


def compare_rules(
    y_true, scores, y_pred, threshold: float, n_boot: int = 2000, seed: int = 0
) -> dict[str, dict]:
    """Metrics + CIs for 'score >= t' and for the count rule (grade >= 2), same images.

    Both rules get the same bootstrap seed, so they are scored on the same resamples.
    """
    scores = np.round(np.asarray(scores, float), SCORE_DECIMALS)
    rules = {
        "threshold": scores >= threshold,
        "count_rule": np.asarray(y_pred, int) >= REFERABLE_FROM,
    }
    return {
        name: {
            **referral_metrics(y_true, referred),
            "ci95": bootstrap_referral(y_true, referred, n_boot, seed),
        }
        for name, referred in rules.items()
    }
