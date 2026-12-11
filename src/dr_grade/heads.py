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
# How an evaluation turns outputs into grades (see `make_decoder`).
DECODINGS = ("saved", "fixed")
# Written into every checkpoint trained from Phase 7 on (`ckpt["decoding"]`, carried into
# the HF export's config.json): the rule the checkpoint is reported with, fixed in
# docs/plan.md before any run. Weights without it (v1) are reported with "saved".
REGISTERED_DECODING = "fixed"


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
    """One output read as the grade; rounded at `thresholds` (default 0.5/1.5/2.5/3.5)."""

    def __init__(self, criterion: nn.Module, thresholds=DEFAULT_THRESHOLDS) -> None:
        if len(thresholds) != NUM_CLASSES - 1 or list(thresholds) != sorted(thresholds):
            raise ValueError(f"need {NUM_CLASSES - 1} sorted thresholds, got {thresholds}")
        self.criterion = criterion
        self.num_outputs = 1
        self.thresholds = [float(t) for t in thresholds]
        # float64, so a float32 score on a threshold rounds as metrics.apply_thresholds does.
        self._thresholds = torch.tensor(self.thresholds, dtype=torch.float64)

    def loss(self, out: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return self.criterion(out.float()[:, 0], y.float())

    def score(self, out: torch.Tensor) -> torch.Tensor:
        return out.float()[:, 0]

    def grades(self, out: torch.Tensor) -> torch.Tensor:
        # right=True gives np.digitize's convention, i.e. metrics.apply_thresholds.
        thresholds = self._thresholds.to(out.device)
        return torch.bucketize(self.score(out).double(), thresholds, right=True)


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


def make_head(loss: str, thresholds=DEFAULT_THRESHOLDS) -> RegressionHead | CornHead:
    """The head for a config's `loss` value (`thresholds` only apply to regression)."""
    if loss == "mse":
        return RegressionHead(nn.MSELoss(), thresholds)
    if loss == "smooth_l1":
        return RegressionHead(nn.SmoothL1Loss(), thresholds)
    if loss == "corn":
        return CornHead()
    raise ValueError(f"loss must be one of {LOSSES}, got {loss!r}")


def resolve_decoding(registered: str | None, requested: str | None = None) -> str:
    """The decoding an evaluation must use, given the weights' registered rule.

    - Nothing requested: the registered rule (Phase 7 checkpoints: "fixed"), else
      "saved" (v1, whose pre-registered decoding was its val-tuned thresholds).
    - A request that contradicts a registered rule is an error, so a Phase 7 checkpoint
      cannot be reported with val-tuned thresholds by mistake.
    """
    for name, value in (("registered", registered), ("requested", requested)):
        if value is not None and value not in DECODINGS:
            raise ValueError(f"{name} decoding must be one of {DECODINGS}, got {value!r}")
    if requested is None:
        return registered or "saved"
    if registered is not None and requested != registered:
        raise ValueError(
            f"these weights are registered for decoding={registered!r} (docs/plan.md); "
            f"refusing decoding={requested!r}"
        )
    return requested


def make_decoder(
    loss: str, saved_thresholds=None, decoding: str = "saved"
) -> RegressionHead | CornHead:
    """The head an evaluation decodes with, from a checkpoint's loss and thresholds.

    - CORN: always its count rule, the rule training selected epochs with (CORN
      checkpoints store no thresholds).
    - Regression, `decoding="saved"`: the thresholds stored with the weights (val-tuned
      in Phase 3; v1's pre-registered decoding, the default so v1 numbers reproduce).
    - Regression, `decoding="fixed"`: 0.5 / 1.5 / 2.5 / 3.5, the rule training selected
      epochs with and the one Phase 7 reports v2 with (docs/plan.md).
    """
    if decoding not in DECODINGS:
        raise ValueError(f"decoding must be one of {DECODINGS}, got {decoding!r}")
    if loss == "corn":
        return make_head(loss)
    if decoding == "fixed":
        return make_head(loss, DEFAULT_THRESHOLDS)
    if saved_thresholds is None:
        raise ValueError("regression weights without saved thresholds: use decoding='fixed'")
    return make_head(loss, saved_thresholds)
