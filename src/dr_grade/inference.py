"""Single-image inference: grade, score and Grad-CAM overlay.

Weight formats:
- the Phase 3 training checkpoint (`best.pt`: state dict + config + thresholds);
- the Hugging Face export (`model.safetensors` + `config.json`), written by
  `export_pretrained` and loaded by `Predictor.from_pretrained`. safetensors holds
  tensors only (no pickle), so loading the published weights cannot run code;
- `model.onnx` for the browser demo (onnxruntime-web), written by `export_onnx`.

ONNX graph: raw RGB in [0, 255] -> (score, CAM). With global average pooling and a
linear head, the Grad-CAM channel weights are the head weights divided by H*W, so
Grad-CAM equals the forward-only CAM relu(sum_c w_c * A_c) after peak scaling. The
browser therefore gets the same map without a backward pass; a test checks this.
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
from dr_grade.gradcam import default_cam_layer, grad_cam
from dr_grade.metrics import apply_thresholds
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
    score: float  # continuous regression output; thresholds turn it into `grade`
    image: np.ndarray  # preprocessed RGB uint8 (what the model saw)
    cam: np.ndarray  # Grad-CAM in [0, 1], same height/width as `image`
    overlay: np.ndarray  # `image` tinted where `cam` is high


def _build(model_name: str, drop_rate: float) -> nn.Module:
    return timm.create_model(model_name, pretrained=False, num_classes=1, drop_rate=drop_rate)


class Predictor:
    """Wraps the regression model with its preprocessing and rounding thresholds."""

    def __init__(self, model: nn.Module, config: dict) -> None:
        self.model = model.eval()
        self.config = config
        self.image_size = int(config["image_size"])
        self.ben_graham = bool(config["ben_graham"])
        self.thresholds = [float(t) for t in config["thresholds"]]
        self.mean = np.asarray(config["mean"], np.float32) * 255
        self.std = np.asarray(config["std"], np.float32) * 255
        _, self.cam_layer = default_cam_layer(self.model)

    @classmethod
    def from_checkpoint(cls, path: str | Path) -> Predictor:
        """Load a Phase 3 training checkpoint (`best.pt`)."""
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        cfg = ckpt["config"]
        model = _build(cfg["model_name"], cfg["drop_rate"])
        model.load_state_dict(ckpt["model"])
        config = {
            "model_name": cfg["model_name"],
            "drop_rate": cfg["drop_rate"],
            "image_size": cfg["image_size"],
            "ben_graham": cfg["ben_graham"],
            "thresholds": [float(t) for t in ckpt["thresholds"]],
            "mean": list(model.pretrained_cfg["mean"]),
            "std": list(model.pretrained_cfg["std"]),
            "grade_names": list(GRADE_NAMES),
            "epoch": ckpt.get("epoch"),
            "val_qwk": ckpt.get("val_qwk"),
            "val_qwk_tuned": ckpt.get("val_qwk_tuned"),
        }
        return cls(model, config)

    @classmethod
    def from_pretrained(cls, directory: str | Path) -> Predictor:
        """Load the Hugging Face export (`model.safetensors` + `config.json`)."""
        directory = Path(directory)
        config = json.loads((directory / CONFIG_FILE).read_text())
        model = _build(config["model_name"], config["drop_rate"])
        model.load_state_dict(load_file(directory / WEIGHTS_FILE))
        return cls(model, config)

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
        outputs `score` (1,) and `cam` (1, S, S) in [0, 1]."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        size = self.image_size
        wrapper = _CamModel(self.model, self.config["mean"], self.config["std"]).eval()
        torch.onnx.export(
            wrapper,
            (torch.zeros(1, 3, size, size),),
            path,
            input_names=["image"],
            output_names=["score", "cam"],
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
        cam, score = grad_cam(self.model, self.cam_layer, x)
        grade = int(apply_thresholds(np.array([score]), self.thresholds)[0])
        return Prediction(
            grade=grade,
            grade_name=GRADE_NAMES[grade],
            score=score,
            image=image,
            cam=cam,
            overlay=overlay_cam(image, cam),
        )


class _CamModel(nn.Module):
    """Normalisation + model + forward-only CAM, for the ONNX export."""

    def __init__(self, model: nn.Module, mean, std) -> None:
        super().__init__()
        if not isinstance(getattr(model, "classifier", None), nn.Linear):
            raise ValueError("CAM export needs a model with a linear `classifier` head")
        if getattr(model.global_pool, "pool_type", "avg") != "avg":
            raise ValueError("CAM export needs global average pooling")
        self.model = model
        self.register_buffer("mean", torch.tensor(mean).view(1, 3, 1, 1) * 255)
        self.register_buffer("std", torch.tensor(std).view(1, 3, 1, 1) * 255)

    def forward(self, image: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = (image - self.mean) / self.std
        feats = self.model.forward_features(x)  # (1, C, h, w), after bn2 + activation
        score = self.model.forward_head(feats)[:, 0]
        weight = self.model.classifier.weight[0]
        cam = torch.relu(torch.einsum("c,bchw->bhw", weight, feats))[:, None]
        cam = F.interpolate(cam, size=image.shape[-2:], mode="bilinear", align_corners=False)
        peak = cam.amax(dim=(2, 3), keepdim=True)
        return score, (cam / peak.clamp_min(1e-12))[:, 0]  # all zeros if no positive region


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


def export_pretrained(checkpoint: str | Path, out_dir: str | Path, extra: dict | None = None):
    """Convert a training checkpoint to the Hugging Face format; returns `out_dir`."""
    return Predictor.from_checkpoint(checkpoint).save_pretrained(out_dir, extra)
