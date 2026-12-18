"""Single-image inference: grade, score and Grad-CAM overlay.

Weight formats:
- a training checkpoint (`best.pt`: state dict + config + thresholds), regression (v1)
  or CORN (Phase 7); the config's `loss` says which;
- the Hugging Face export (`model.safetensors` + `config.json`), written by
  `Predictor.save_pretrained` and loaded by `Predictor.from_pretrained`. safetensors holds
  tensors only (no pickle), so loading the published weights cannot run code;
- `model.onnx` for the browser demo (onnxruntime-web), written by `export_onnx`.

ONNX graph: raw RGB in [0, 255] -> (score, CAM), plus `cumprobs` for CORN. With global
average pooling and a linear head W, the gradient of the score S with respect to the
feature map A is (dS/dz)^T W / (H*W) at every position, where z are the head outputs.
So the Grad-CAM channel weights are sum_k (dS/dz_k) * W[k, c] (the 1/(H*W) cancels in
the peak scaling), and dS/dz has a closed form:
- regression: S = z, so dS/dz = 1 and the weights are the head weights (v1);
- CORN: S = sum_k P_k with P_k = prod_{j<=k} s_j and s_j = sigmoid(z_j), so
  dS/dz_j = (1 - s_j) * sum_{k>=j} P_k.
The browser therefore gets the same map as PyTorch Grad-CAM without a backward pass;
tests check this for both heads.

Decoding follows `dr_grade.heads.make_decoder`: CORN uses its count rule; a regression
head uses the saved thresholds (`decoding="saved"`, v1) or the fixed 0.5/1.5/2.5/3.5
(`decoding="fixed"`, Phase 7). By default the rule registered with the weights is used
(`config["decoding"]`, written by Phase 7 training; absent in v1, which means "saved"),
see `dr_grade.heads.resolve_decoding`. Configs without `loss` (the published v1
config.json) are regression.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import timm
import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file
from torch import nn

from dr_grade import GRADE_NAMES
from dr_grade.gradcam import default_cam_layer, grad_cam_with_output
from dr_grade.heads import make_decoder, make_head, resolve_decoding
from dr_grade.plots import overlay_cam
from dr_grade.preprocess import preprocess

WEIGHTS_FILE = "model.safetensors"
CONFIG_FILE = "config.json"
ONNX_FILE = "model.onnx"
MIN_SIDE = 32  # smaller uploads carry no usable retinal detail


@dataclass(frozen=True)
class Prediction:
    grade: int
    grade_name: str
    score: float  # continuous grade (regression output; CORN: expected grade)
    image: np.ndarray  # preprocessed RGB uint8 (what the model saw)
    cam: np.ndarray  # Grad-CAM in [0, 1], same height/width as `image`
    overlay: np.ndarray  # `image` tinted where `cam` is high


def _build(model_name: str, drop_rate: float, loss: str = "mse") -> nn.Module:
    num_outputs = make_head(loss).num_outputs
    return timm.create_model(
        model_name, pretrained=False, num_classes=num_outputs, drop_rate=drop_rate
    )


class Predictor:
    """Wraps the model with its preprocessing and its decoding rule (see module docstring)."""

    def __init__(self, model: nn.Module, config: dict, decoding: str | None = None) -> None:
        self.model = model.eval()
        self.config = config
        self.loss = config.get("loss", "mse")
        self.decoding = decoding = resolve_decoding(config.get("decoding"), decoding)
        self.head = make_decoder(self.loss, config.get("thresholds"), decoding)
        if model.num_classes != self.head.num_outputs:
            raise ValueError(
                f"model has {model.num_classes} outputs, loss {self.loss!r} needs "
                f"{self.head.num_outputs}"
            )
        self.thresholds = getattr(self.head, "thresholds", None)  # None for CORN
        self.image_size = int(config["image_size"])
        self.ben_graham = bool(config["ben_graham"])
        self.mean = np.asarray(config["mean"], np.float32) * 255
        self.std = np.asarray(config["std"], np.float32) * 255
        _, self.cam_layer = default_cam_layer(self.model)

    @classmethod
    def from_checkpoint(cls, path: str | Path, decoding: str | None = None) -> Predictor:
        """Load a training checkpoint (`best.pt`), regression or CORN."""
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        cfg = ckpt["config"]
        loss = cfg.get("loss", "mse")
        model = _build(cfg["model_name"], cfg["drop_rate"], loss)
        model.load_state_dict(ckpt["model"])
        saved = ckpt.get("thresholds")
        config = {
            "model_name": cfg["model_name"],
            "drop_rate": cfg["drop_rate"],
            "loss": loss,
            # The registered rule (None for v1). Phase 7 grid checkpoints predate the
            # marker; CORN always decodes with its count rule, which Phase 7 calls "fixed".
            "decoding": ckpt.get("decoding") or ("fixed" if loss == "corn" else None),
            "image_size": cfg["image_size"],
            "ben_graham": cfg["ben_graham"],
            "thresholds": None if saved is None else [float(t) for t in saved],
            "mean": list(model.pretrained_cfg["mean"]),
            "std": list(model.pretrained_cfg["std"]),
            "grade_names": list(GRADE_NAMES),
            "epoch": ckpt.get("epoch"),
            "val_qwk": ckpt.get("val_qwk"),
            "val_qwk_tuned": ckpt.get("val_qwk_tuned"),
        }
        return cls(model, config, decoding)

    @classmethod
    def from_pretrained(cls, directory: str | Path, decoding: str | None = None) -> Predictor:
        """Load the Hugging Face export (`model.safetensors` + `config.json`)."""
        directory = Path(directory)
        config = json.loads((directory / CONFIG_FILE).read_text())
        model = _build(config["model_name"], config["drop_rate"], config.get("loss", "mse"))
        model.load_state_dict(load_file(directory / WEIGHTS_FILE))
        return cls(model, config, decoding)

    def save_pretrained(self, directory: str | Path, extra: dict | None = None) -> Path:
        """Write `model.safetensors` + `config.json` (plus any `extra` config keys)."""
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        state = {k: v.detach().cpu().contiguous() for k, v in self.model.state_dict().items()}
        save_file(state, directory / WEIGHTS_FILE, metadata={"format": "pt"})
        config = {**self.config, **(extra or {})}
        (directory / CONFIG_FILE).write_text(json.dumps(config, indent=2) + "\n")
        return directory

    def export_onnx(self, path: str | Path) -> Path:
        """Write the browser model: input `image` (1, 3, S, S) float RGB in [0, 255];
        outputs `score` (1,) and `cam` (1, S, S) in [0, 1]. CORN weights also output
        `cumprobs` (1, K-1) = P(grade > k), which the count rule decodes."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        size = self.image_size
        corn = self.loss == "corn"
        wrapper = _CamModel(self.model, self.config["mean"], self.config["std"], corn).eval()
        torch.onnx.export(
            wrapper,
            (torch.zeros(1, 3, size, size),),
            path,
            input_names=["image"],
            output_names=["score", "cam", "cumprobs"] if corn else ["score", "cam"],
            external_data=False,  # one self-contained file (~16 MB) for the browser
        )
        return path

    def predict(self, img: np.ndarray) -> Prediction:
        """Grade one RGB photo (any size; grayscale and RGBA are converted)."""
        img = _to_rgb_uint8(img)
        if min(img.shape[:2]) < MIN_SIDE:
            raise ValueError(f"image too small: {img.shape[1]}x{img.shape[0]} px")
        image = preprocess(img, size=self.image_size, use_ben_graham=self.ben_graham)
        x = (image.astype(np.float32) - self.mean) / self.std
        x = torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1)))[None]
        cam, score, out = grad_cam_with_output(
            self.model, self.cam_layer, x, score_fn=self.head.score
        )
        grade = int(self.head.grades(out)[0])
        return Prediction(
            grade=grade,
            grade_name=GRADE_NAMES[grade],
            score=score,
            image=image,
            cam=cam,
            overlay=overlay_cam(image, cam),
        )


class _CamModel(nn.Module):
    """Normalisation + model + forward-only Grad-CAM, for the ONNX export."""

    def __init__(self, model: nn.Module, mean, std, corn: bool = False) -> None:
        super().__init__()
        if not isinstance(getattr(model, "classifier", None), nn.Linear):
            raise ValueError("CAM export needs a model with a linear `classifier` head")
        if getattr(model.global_pool, "pool_type", "avg") != "avg":
            raise ValueError("CAM export needs global average pooling")
        self.model = model
        self.corn = corn
        self.register_buffer("mean", torch.tensor(mean).view(1, 3, 1, 1) * 255)
        self.register_buffer("std", torch.tensor(std).view(1, 3, 1, 1) * 255)

    def forward(self, image: torch.Tensor) -> tuple[torch.Tensor, ...]:
        x = (image - self.mean) / self.std
        feats = self.model.forward_features(x)  # (1, C, h, w), after bn2 + activation
        z = self.model.forward_head(feats)  # (1, K)
        if self.corn:
            # Unrolled cumprod and a triangular matmul for the suffix sums: the ONNX
            # exporter does not convert cumprod or flip.
            s = torch.sigmoid(z)
            probs = [s[:, :1]]
            for k in range(1, z.shape[1]):
                probs.append(probs[-1] * s[:, k : k + 1])
            cumprobs = torch.cat(probs, dim=1)  # P(grade > k)
            score = cumprobs.sum(dim=1)  # expected grade
            k = z.shape[1]
            tail = cumprobs @ torch.tril(torch.ones(k, k, dtype=z.dtype, device=z.device))
            dscore_dz = (1 - s) * tail  # tail_j = sum_{k>=j} P_k
        else:
            score, dscore_dz = z[:, 0], torch.ones_like(z)
        weight = dscore_dz @ self.model.classifier.weight  # (1, C) Grad-CAM channel weights
        cam = torch.relu(torch.einsum("bc,bchw->bhw", weight, feats))[:, None]
        cam = F.interpolate(cam, size=image.shape[-2:], mode="bilinear", align_corners=False)
        peak = cam.amax(dim=(2, 3), keepdim=True)
        cam = (cam / peak.clamp_min(1e-12))[:, 0]  # all zeros if no positive region
        return (score, cam, cumprobs) if self.corn else (score, cam)


def _to_rgb_uint8(img: np.ndarray) -> np.ndarray:
    img = np.asarray(img)
    if img.ndim == 2:
        img = np.repeat(img[..., None], 3, axis=2)
    if img.ndim != 3 or img.shape[2] not in (3, 4):
        raise ValueError(f"expected an RGB image, got shape {img.shape}")
    img = img[..., :3]
    if img.dtype != np.uint8:
        scale = 255.0 if img.max() <= 1.0 else 1.0
        img = np.clip(img.astype(np.float32) * scale, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(img)
