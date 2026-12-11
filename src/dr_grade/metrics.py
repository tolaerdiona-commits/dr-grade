"""Quadratic weighted kappa, per-class recall and threshold rounding for a regression head."""

from __future__ import annotations

import numpy as np

from dr_grade import NUM_CLASSES

DEFAULT_THRESHOLDS = (0.5, 1.5, 2.5, 3.5)


def qwk(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int = NUM_CLASSES) -> float:
    """Quadratic weighted Cohen's kappa for integer grades.

    Returns 0.0 when kappa is undefined (e.g. a single class in both inputs).
    """
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    observed = np.zeros((num_classes, num_classes))
    np.add.at(observed, (y_true, y_pred), 1)
    grades = np.arange(num_classes)
    weights = (grades[:, None] - grades[None, :]) ** 2 / (num_classes - 1) ** 2
    expected = np.outer(observed.sum(1), observed.sum(0)) / max(len(y_true), 1)
    denom = (weights * expected).sum()
    if denom == 0:
        return 0.0
    return float(1 - (weights * observed).sum() / denom)


def per_class_recall(y_true, y_pred, num_classes: int = NUM_CLASSES) -> list[float | None]:
    """Recall per grade (None for a grade with no images)."""
    y_true, y_pred = np.asarray(y_true, dtype=int), np.asarray(y_pred, dtype=int)
    return [
        float(np.mean(y_pred[y_true == g] == g)) if np.any(y_true == g) else None
        for g in range(num_classes)
    ]


def apply_thresholds(preds: np.ndarray, thresholds=DEFAULT_THRESHOLDS) -> np.ndarray:
    """Map continuous predictions to grades 0..len(thresholds)."""
    return np.digitize(np.asarray(preds, dtype=float), np.asarray(thresholds, dtype=float))


def optimize_thresholds(
    preds: np.ndarray,
    y_true: np.ndarray,
    init=DEFAULT_THRESHOLDS,
    step: float = 0.01,
    rounds: int = 3,
) -> tuple[list[float], float]:
    """Coordinate search for the thresholds that maximise QWK.

    Each threshold is searched on a grid between its neighbours, so the result stays
    sorted. A move is kept only if it strictly improves QWK, so the result is never
    worse than `init`. Fit on validation predictions only.
    """
    thr = [float(t) for t in init]
    best = qwk(y_true, apply_thresholds(preds, thr))
    lo_bound, hi_bound = float(np.min(preds)) - step, float(np.max(preds)) + step
    for _ in range(rounds):
        improved = False
        for i in range(len(thr)):
            lo = thr[i - 1] + step if i > 0 else min(lo_bound, thr[i])
            hi = thr[i + 1] - step if i < len(thr) - 1 else max(hi_bound, thr[i])
            for cand in np.arange(lo, hi + step / 2, step):
                trial = thr.copy()
                trial[i] = float(cand)
                score = qwk(y_true, apply_thresholds(preds, trial))
                if score > best + 1e-12:
                    best, thr, improved = score, trial, True
        if not improved:
            break
    return thr, best
