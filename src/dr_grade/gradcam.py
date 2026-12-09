"""Grad-CAM for the single-output regression model.

The target is the predicted score itself, so the map shows regions whose activations
push the score towards a *higher* grade. For images graded 0 the map can be weak or
empty: nothing pushes the score up, which is the expected behaviour, not a bug.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

# Last convolutional block per architecture family (timm names).
CAM_LAYERS = ("bn2", "layer4")


def default_cam_layer(model: nn.Module) -> tuple[str, nn.Module]:
    """Return the last conv block: `bn2` for EfficientNet, `layer4` for ResNet."""
    for name in CAM_LAYERS:
        if hasattr(model, name):
            return name, getattr(model, name)
    raise ValueError(f"no Grad-CAM layer found; expected one of {CAM_LAYERS}")


def grad_cam(model: nn.Module, layer: nn.Module, x: torch.Tensor) -> tuple[np.ndarray, float]:
    """Grad-CAM map for one image `x` of shape (1, 3, H, W).

    Returns the map resized to (H, W) and scaled to [0, 1] (all zeros if no region
    increases the score), and the model's score for `x`.
    """
    if x.ndim != 4 or x.shape[0] != 1:
        raise ValueError(f"expected one image of shape (1, 3, H, W), got {tuple(x.shape)}")
    store: dict[str, torch.Tensor] = {}

    def hook(_module, _inputs, out):
        store["act"] = out
        out.register_hook(lambda grad: store.__setitem__("grad", grad))

    handle = layer.register_forward_hook(hook)
    try:
        model.eval()
        model.zero_grad(set_to_none=True)
        with torch.enable_grad():
            score = model(x).squeeze()
            score.backward()
    finally:
        handle.remove()
    act, grad = store["act"].detach(), store["grad"].detach()
    weights = grad.mean(dim=(2, 3), keepdim=True)  # global-average-pooled gradients
    cam = torch.relu((weights * act).sum(dim=1, keepdim=True))
    cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
    peak = cam.max()
    cam = cam / peak if peak > 0 else torch.zeros_like(cam)
    model.zero_grad(set_to_none=True)
    return cam.float().cpu().numpy(), float(score.detach())
