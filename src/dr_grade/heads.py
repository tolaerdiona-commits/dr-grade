"""Output heads: how the network's outputs become a loss, a continuous score and a grade.

- `RegressionHead` (v1): one output, the grade as a number; MSE (or smooth L1) loss;
  grade = score rounded at the fixed thresholds 0.5 / 1.5 / 2.5 / 3.5.
- `CornHead` (Phase 7): CORN ordinal regression (Shi, Cao & Raschka 2023, "Deep neural
  networks for rank-consistent ordinal regression based on conditional probabilities",
  Pattern Analysis and Applications 26, 941-955, doi:10.1007/s10044-023-01181-9).
  K-1 outputs for K grades; output k is the logit of P(grade > k | grade > k-1).
  Task k is trained only on images with grade >= k. The chained probabilities
  P(grade > k) = prod_{j<=k} sigmoid(logit_j) never increase with k, so the head is
  rank-consistent by construction. Grade = number of k with P(grade > k) > 0.5;
  score = expected grade = sum_k P(grade > k).

Own implementation (a few lines, unit-tested) instead of `coral-pytorch`, whose last
release is 1.4.0 from July 2022. The loss matches its `corn_loss` reduction: the sum
of binary cross-entropies over all task/example pairs used, divided by their count.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from dr_grade import NUM_CLASSES
from dr_grade.metrics import DEFAULT_THRESHOLDS

LOSSES = ("mse", "smooth_l1", "corn")


# --- CORN -------------------------------------------------------------------------------


def corn_loss(logits: torch.Tensor, y: torch.Tensor, num_classes: int = NUM_CLASSES):
    """CORN loss for `logits` (N, K-1) and integer grades `y` (N,) in 0..K-1."""
    if logits.ndim != 2 or logits.shape[1] != num_classes - 1:
        raise ValueError(f"expected logits (N, {num_classes - 1}), got {tuple(logits.shape)}")
    y = y.long()
    k = torch.arange(num_classes - 1, device=logits.device)
    used = y[:, None] >= k[None, :]  # task k sees only images with grade >= k
    target = (y[:, None] > k[None, :]).float()
    bce = F.binary_cross_entropy_with_logits(logits.float(), target, reduction="none")
    return (bce * used).sum() / used.sum().clamp(min=1)


def corn_cumprobs(logits: torch.Tensor) -> torch.Tensor:
    """P(grade > k) for k = 0..K-2, shape (N, K-1); non-increasing along dim 1."""
    return torch.cumprod(torch.sigmoid(logits.float()), dim=1)


def corn_grades(logits: torch.Tensor) -> torch.Tensor:
    """CORN's decoding rule: the number of k with P(grade > k) > 0.5."""
    return (corn_cumprobs(logits) > 0.5).sum(dim=1)


def corn_expected_grade(logits: torch.Tensor) -> torch.Tensor:
    """Expected grade sum_k P(grade > k), a continuous score in [0, K-1]."""
    return corn_cumprobs(logits).sum(dim=1)


# --- Heads ------------------------------------------------------------------------------


class RegressionHead:
    """One output read as the grade; rounded at the fixed default thresholds."""

    def __init__(self, criterion: nn.Module) -> None:
        self.criterion = criterion
        self.num_outputs = 1
        self._thresholds = torch.tensor(DEFAULT_THRESHOLDS)

    def loss(self, out: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return self.criterion(out.float()[:, 0], y.float())

    def score(self, out: torch.Tensor) -> torch.Tensor:
        return out.float()[:, 0]

    def grades(self, out: torch.Tensor) -> torch.Tensor:
        # right=True gives np.digitize's convention, i.e. metrics.apply_thresholds.
        thresholds = self._thresholds.to(out.device)
        return torch.bucketize(self.score(out), thresholds, right=True)


class CornHead:
    """K-1 conditional logits (see module docstring)."""

    def __init__(self, num_classes: int = NUM_CLASSES) -> None:
        self.num_classes = num_classes
        self.num_outputs = num_classes - 1

    def loss(self, out: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return corn_loss(out, y, self.num_classes)

    def score(self, out: torch.Tensor) -> torch.Tensor:
        return corn_expected_grade(out)

    def grades(self, out: torch.Tensor) -> torch.Tensor:
        return corn_grades(out)


def make_head(loss: str) -> RegressionHead | CornHead:
    """The head for a config's `loss` value."""
    if loss == "mse":
        return RegressionHead(nn.MSELoss())
    if loss == "smooth_l1":
        return RegressionHead(nn.SmoothL1Loss())
    if loss == "corn":
        return CornHead()
    raise ValueError(f"loss must be one of {LOSSES}, got {loss!r}")
