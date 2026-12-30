"""Signals for "the model should not trust itself on this photo" (Phase 9).

A system is the three seeds of one recipe. Its score is the mean of the seeds' expected
grades, because the disagreement signal needs all three seeds anyway: the plain
lower-threshold rule it is compared with must get to use the same three models.
"""

from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import DataLoader

from dr_grade.dataset import FundusDataset
from dr_grade.heads import corn_cumprobs
from dr_grade.operating_point import SCORE_DECIMALS, compare_rules, pick_threshold
from dr_grade.referral import compare_extra_referrals, local_calibration

SIGNALS = ("disagreement", "distance", "entropy")
N_LABELLED = (25, 50, 100, 200)
NEIGHBOURS = 10


@torch.no_grad()
def outputs_and_features(model, df, image_dir, device, batch_size=32, num_workers=2):
    """CORN P(grade > k), shape (N, 4), and L2-normalised pooled features, in fp32."""
    ds = FundusDataset(
        df.id_code, df.diagnosis, image_dir, model.pretrained_cfg["mean"],
        model.pretrained_cfg["std"],
    )  # fmt: skip
    model.eval()
    probs, feats = [], []
    for x, _ in DataLoader(ds, batch_size=batch_size, num_workers=num_workers):
        maps = model.forward_features(x.to(device))
        feat = model.forward_head(maps, pre_logits=True)
        probs.append(corn_cumprobs(model.get_classifier()(feat)).cpu())
        feats.append(torch.nn.functional.normalize(feat.float(), dim=1).cpu())
    return torch.cat(probs).numpy(), torch.cat(feats).numpy()


def grade_entropy(cumprobs: np.ndarray) -> np.ndarray:
    """Entropy of the 5-grade distribution implied by P(grade > k)."""
    n = len(cumprobs)
    edges = np.hstack([np.ones((n, 1)), cumprobs, np.zeros((n, 1))])
    p = np.clip(edges[:, :-1] - edges[:, 1:], 1e-12, 1)
    return -(p * np.log(p)).sum(1)


def neighbour_distance(features: np.ndarray, train_features: np.ndarray, k: int = NEIGHBOURS):
    """Mean cosine distance to the k nearest training photos."""
    k = min(k, len(train_features))
    sims = features @ train_features.T
    return 1 - np.partition(sims, -k, axis=1)[:, -k:].mean(1)


def combine_seeds(seeds: list[dict]) -> dict[str, np.ndarray]:
    """Score and unsure signals from per-seed `probs`, `features`, `train_features`."""
    if len(seeds) < 2:
        raise ValueError("disagreement needs at least two seeds")
    scores = np.stack([s["probs"].sum(1) for s in seeds])
    return {
        "score": np.round(scores.mean(0), SCORE_DECIMALS),
        "disagreement": scores.std(0),
        "distance": np.mean(
            [neighbour_distance(s["features"], s["train_features"]) for s in seeds], axis=0
        ),
        "entropy": grade_entropy(np.mean([s["probs"] for s in seeds], axis=0)),
    }


def evaluate_system(
    y_val, val_scores, y_new, new: dict[str, np.ndarray], budget: float = 0.10,
    target: float = 0.95, n_boot: int = 2000, seed: int = 0,
) -> dict:  # fmt: skip
    """Threshold from val, then everything the plan reports for one held-out clinic."""
    val_scores = np.round(np.asarray(val_scores, float), SCORE_DECIMALS)
    t = pick_threshold(y_val, val_scores, target)
    score = new["score"]
    # The count rule needs one grade per photo; the mean score rounded at 0.5, 1.5, ...
    # stands in for it here and is reported only for reference.
    grades = np.digitize(score, [0.5, 1.5, 2.5, 3.5])
    return {
        "n": int(len(score)),
        "threshold": t,
        "referral": compare_rules(y_new, score, grades, t, n_boot, seed)["threshold"],
        "budget": budget,
        "signals": {
            name: compare_extra_referrals(y_new, score, new[name], t, budget, n_boot, seed)
            for name in SIGNALS
        },
        "local_calibration": [
            local_calibration(y_new, score, n, target) for n in N_LABELLED if n < len(score)
        ],
    }


def choose_signal(result: dict) -> dict:
    """Gate B rule: the signal with the highest sensitivity gain (ties: order of SIGNALS)."""
    gains = {name: result["signals"][name]["sensitivity_gain"] for name in SIGNALS}
    best = max(SIGNALS, key=gains.get)
    return {"signal": best, "gain": gains[best], "beats_lower_threshold": gains[best] > 0}
