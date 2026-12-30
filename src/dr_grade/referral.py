"""Can the model tell when not to trust itself? (Phase 9, docs/plan.md)

In screening, "I'm not sure" and "this looks bad" end the same way: a doctor looks at the
photo. So a photo is either *sent* or *cleared*, and saying "unsure" always catches more
disease simply because it sends more photos. Two fair questions remain:

1. `compare_extra_referrals`: with the same number of extra photos sent, does an unsure
   signal catch more disease than just lowering the referral threshold?
2. `local_calibration`: if a new clinic labels n of its own photos, how close does the
   promised sensitivity come to the real one on the rest of its photos?
"""

from __future__ import annotations

import math

import numpy as np

from dr_grade.evaluate import REFERABLE_FROM
from dr_grade.operating_point import referral_metrics


def _send_more(sent: np.ndarray, priority: np.ndarray, k: int) -> np.ndarray:
    """Also send the k not-yet-sent photos with the highest priority (ties: file order)."""
    cleared = np.flatnonzero(~sent)
    order = cleared[np.argsort(-priority[cleared], kind="stable")]
    out = sent.copy()
    out[order[:k]] = True
    return out


def compare_extra_referrals(
    y_true, scores, unsure, threshold: float, budget: float, n_boot: int = 2000, seed: int = 0
) -> dict:
    """Send `budget` (share of all photos) extra: most unsure first vs highest score first.

    Both policies start from `scores >= threshold` and send the same number of photos.
    `sensitivity_gain` is unsure minus lower-threshold, with a paired-bootstrap 95% CI.
    """
    if not 0 <= budget <= 1:
        raise ValueError(f"budget must be in [0, 1], got {budget}")
    y_true = np.asarray(y_true, int)
    scores, unsure = np.asarray(scores, float), np.asarray(unsure, float)
    if not len(y_true) == len(scores) == len(unsure):
        raise ValueError("y_true, scores and unsure must have the same length")
    base = scores >= threshold
    k = min(round(budget * len(y_true)), int((~base).sum()))
    by_unsure = _send_more(base, unsure, k)
    by_score = _send_more(base, scores, k)

    ref = y_true >= REFERABLE_FROM
    # Per referable photo: +1 caught only by unsure, -1 caught only by the lower threshold.
    diff = by_unsure[ref].astype(float) - by_score[ref].astype(float)
    if diff.size == 0:
        raise ValueError("no referable images: sensitivity is undefined")
    rng = np.random.default_rng(seed)
    boots = [diff[rng.integers(0, diff.size, diff.size)].mean() for _ in range(n_boot)]
    return {
        "extra_sent": k,
        "base": referral_metrics(y_true, base),
        "unsure": referral_metrics(y_true, by_unsure),
        "lower_threshold": referral_metrics(y_true, by_score),
        "sensitivity_gain": float(diff.mean()),
        "sensitivity_gain_ci95": [float(q) for q in np.quantile(boots, [0.025, 0.975])],
    }


def local_threshold(referable_scores, target: float = 0.95) -> float:
    """Threshold from a clinic's own referable photos (split conformal, refer if s >= t).

    A new referable photo from the same clinic is missed with probability at most
    1 - target, on average over calibration sets. Below 1 / (1 - target) - 1 referable
    photos (19 for 95%) nothing can be promised, so the answer is -inf: send everyone.
    """
    if not 0 < target < 1:
        raise ValueError(f"target must be in (0, 1), got {target}")
    s = np.sort(np.asarray(referable_scores, float))
    k = math.floor((s.size + 1) * (1 - target) + 1e-9)
    return float(s[k - 1]) if k >= 1 else -math.inf


def local_calibration(
    y_true, scores, n_labelled: int, target: float = 0.95, n_draws: int = 1000, seed: int = 0
) -> dict:
    """Repeatedly label `n_labelled` random photos, set the threshold, score the rest."""
    y_true, scores = np.asarray(y_true, int), np.asarray(scores, float)
    if not 0 < n_labelled < len(y_true):
        raise ValueError(f"n_labelled must be in (0, {len(y_true)}), got {n_labelled}")
    rng = np.random.default_rng(seed)
    sens, spec, rate, send_all = [], [], [], 0
    for _ in range(n_draws):
        idx = rng.permutation(len(y_true))
        cal, rest = idx[:n_labelled], idx[n_labelled:]
        t = local_threshold(scores[cal][y_true[cal] >= REFERABLE_FROM], target)
        send_all += t == -math.inf
        m = referral_metrics(y_true[rest], scores[rest] >= t)
        sens.append(m["sensitivity"])
        spec.append(m["specificity"])
        rate.append(m["referral_rate"])
    return {
        "n_labelled": n_labelled,
        "target": target,
        "sensitivity_mean": float(np.nanmean(sens)),
        "sensitivity_p5": float(np.nanquantile(sens, 0.05)),
        "specificity_mean": float(np.nanmean(spec)),
        "referral_rate_mean": float(np.mean(rate)),
        "share_send_everyone": send_all / n_draws,
    }
