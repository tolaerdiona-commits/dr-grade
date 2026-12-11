"""Output heads: CORN loss/decoding and the regression head (synthetic tensors only)."""

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from dr_grade.heads import (
    CornHead,
    RegressionHead,
    corn_cumprobs,
    corn_expected_grade,
    corn_grades,
    corn_loss,
    make_head,
)
from dr_grade.metrics import apply_thresholds

K = 5


def reference_corn_loss(logits, y, num_classes=K):
    """Loop version of coral-pytorch's `corn_loss`, written independently as an oracle."""
    total, n_used = 0.0, 0
    for k in range(num_classes - 1):
        mask = y > k - 1
        if mask.sum() == 0:
            continue
        target = (y[mask] > k).float()
        pred = logits[mask, k]
        total += -torch.sum(
            F.logsigmoid(pred) * target + (F.logsigmoid(pred) - pred) * (1 - target)
        )
        n_used += int(mask.sum())
    return total / n_used


def test_corn_loss_matches_reference():
    gen = torch.Generator().manual_seed(0)
    logits = torch.randn(64, K - 1, generator=gen) * 3
    y = torch.randint(0, K, (64,), generator=gen)
    assert corn_loss(logits, y).item() == pytest.approx(reference_corn_loss(logits, y).item())


def test_corn_loss_uses_only_conditional_subsets():
    # A grade-0 image only trains task 0 (target 0); a grade-2 image trains tasks 0-2.
    logits = torch.zeros(1, K - 1)
    assert corn_loss(logits, torch.tensor([0])).item() == pytest.approx(np.log(2))
    # Changing the logits of tasks a grade-0 image doesn't belong to has no effect.
    logits_other = torch.tensor([[0.0, 9.0, -9.0, 5.0]])
    assert corn_loss(logits_other, torch.tensor([0])).item() == pytest.approx(np.log(2))
    # Grade 2: tasks 0 and 1 have target 1, task 2 target 0, task 3 unused.
    logits = torch.tensor([[2.0, 1.0, -1.0, 7.0]])
    expected = (F.softplus(-torch.tensor([2.0, 1.0])).sum() + F.softplus(torch.tensor(-1.0))) / 3
    assert corn_loss(logits, torch.tensor([2])).item() == pytest.approx(expected.item())


def test_corn_loss_edge_cases():
    # Only grade-0 images: tasks 1-3 have no examples, the loss must stay finite.
    logits = torch.randn(8, K - 1, requires_grad=True)
    loss = corn_loss(logits, torch.zeros(8, dtype=torch.long))
    loss.backward()
    assert torch.isfinite(loss) and torch.isfinite(logits.grad).all()
    assert logits.grad[:, 1:].abs().sum() == 0  # unused tasks get no gradient
    # Float targets (what FundusDataset yields) work like integers; huge logits stay finite.
    big = torch.full((4, K - 1), 80.0)
    assert torch.isfinite(corn_loss(big, torch.tensor([0.0, 1.0, 2.0, 4.0])))
    with pytest.raises(ValueError, match="logits"):
        corn_loss(torch.zeros(4, K), torch.zeros(4))


def test_corn_rank_consistent_and_expected_grade():
    logits = torch.randn(256, K - 1, generator=torch.Generator().manual_seed(1)) * 4
    cum = corn_cumprobs(logits)
    assert (cum[:, 1:] <= cum[:, :-1] + 1e-7).all()  # P(grade > k) never increases
    # Expected grade from the class probabilities equals the sum of cumulative probs.
    ones, zeros = torch.ones(len(cum), 1), torch.zeros(len(cum), 1)
    probs = torch.cat([ones, cum], 1) - torch.cat([cum, zeros], 1)  # P(grade = j)
    assert torch.allclose(probs.sum(1), torch.ones(len(cum)))
    expected = (probs * torch.arange(K)).sum(1)
    assert torch.allclose(corn_expected_grade(logits), expected, atol=1e-5)
    assert (corn_expected_grade(logits) >= 0).all() and (corn_expected_grade(logits) <= 4).all()


def test_corn_grades_count_rule():
    big = 10.0
    logits = torch.tensor(
        [
            [-big, -big, -big, -big],  # P(>0) ~ 0 -> 0
            [big, -big, big, big],  # stops at task 1 -> 1, even though later logits are high
            [big, big, big, -big],  # -> 3
            [big, big, big, big],  # -> 4
            [0.1, 0.1, 0.1, 0.1],  # P(>0)=0.525, P(>1)=0.276 -> 1
        ]
    )
    assert corn_grades(logits).tolist() == [0, 1, 3, 4, 1]


def test_corn_learns_a_toy_ordinal_problem():
    # 1-D feature with ordered grades: a linear CORN head should rank them well.
    gen = torch.Generator().manual_seed(0)
    y = torch.randint(0, K, (500,), generator=gen)
    x = (y.float() + 0.3 * torch.randn(500, generator=gen))[:, None]
    layer = torch.nn.Linear(1, K - 1)
    opt = torch.optim.Adam(layer.parameters(), lr=0.05)
    first = None
    for _ in range(400):
        loss = corn_loss(layer(x), y)
        first = first if first is not None else loss.item()
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert loss.item() < 0.5 * first
    accuracy = (corn_grades(layer(x)) == y).float().mean().item()
    assert accuracy > 0.85


def test_regression_head_matches_apply_thresholds():
    head = make_head("mse")
    scores = torch.tensor([[-1.0], [0.49], [0.5], [1.5], [2.49], [3.5], [9.0]])
    assert head.grades(scores).tolist() == apply_thresholds(scores[:, 0].numpy()).tolist()
    assert head.num_outputs == 1
    y = torch.tensor([0.0, 0.0, 1.0, 2.0, 2.0, 4.0, 4.0])
    assert head.loss(scores, y).item() == pytest.approx(F.mse_loss(scores[:, 0], y).item())


def test_make_head():
    assert isinstance(make_head("smooth_l1"), RegressionHead)
    corn = make_head("corn")
    assert isinstance(corn, CornHead) and corn.num_outputs == K - 1
    out = torch.randn(3, K - 1)
    assert torch.equal(corn.grades(out), corn_grades(out))
    with pytest.raises(ValueError, match="loss"):
        make_head("l1")
