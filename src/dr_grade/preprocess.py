"""Fundus image preprocessing and augmentation.

All functions take and return RGB `uint8` arrays of shape (H, W, 3).
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

IMAGE_SIZE = 512


def load_image(path: str | Path) -> np.ndarray:
    """Read an image file as RGB uint8."""
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"cannot read image: {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def crop_black_borders(img: np.ndarray, threshold: int = 10) -> np.ndarray:
    """Crop to the bounding box of pixels brighter than `threshold`.

    Returns the image unchanged if no pixel passes (e.g. an all-black image).
    """
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    mask = gray > threshold
    rows, cols = np.flatnonzero(mask.any(axis=1)), np.flatnonzero(mask.any(axis=0))
    if rows.size == 0:
        return img
    return img[rows[0] : rows[-1] + 1, cols[0] : cols[-1] + 1]


def pad_to_square(img: np.ndarray, value: int = 0) -> np.ndarray:
    """Pad the shorter side symmetrically so the image is square."""
    h, w = img.shape[:2]
    size = max(h, w)
    top, left = (size - h) // 2, (size - w) // 2
    return cv2.copyMakeBorder(
        img,
        top,
        size - h - top,
        left,
        size - w - left,
        cv2.BORDER_CONSTANT,
        value=(value, value, value),
    )


def resize(img: np.ndarray, size: int = IMAGE_SIZE) -> np.ndarray:
    """Resize to (size, size): area interpolation to shrink, cubic to enlarge."""
    interp = cv2.INTER_AREA if max(img.shape[:2]) > size else cv2.INTER_CUBIC
    return cv2.resize(img, (size, size), interpolation=interp)


def ben_graham(img: np.ndarray, sigma: float | None = None, threshold: int = 10) -> np.ndarray:
    """Ben Graham's local colour normalisation (Kaggle DR 2015 winner).

    Computes `4 * (img - blur(img)) + 128`, which removes lighting differences and maps
    the local mean to grey. The original subtracts a plain blur, so black background
    leaks in and leaves bright bands at the fundus rim and at cut-off edges. Here the
    blur is averaged over fundus pixels only (normalised convolution), and the
    background is set to 128.
    """
    sigma = sigma if sigma is not None else min(img.shape[:2]) / 60
    fundus = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY) > threshold
    fundus = cv2.erode(fundus.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    weight = fundus.astype(np.float32)
    masked = img.astype(np.float32) * weight[..., None]
    blurred = cv2.GaussianBlur(masked, (0, 0), sigma)
    norm = cv2.GaussianBlur(weight, (0, 0), sigma)[..., None]
    local_mean = blurred / np.maximum(norm, 1e-6)
    out = np.clip(4 * (img - local_mean) + 128, 0, 255).astype(np.uint8)
    out[~fundus] = 128
    return out


def preprocess(img: np.ndarray, size: int = IMAGE_SIZE, use_ben_graham: bool = False) -> np.ndarray:
    """Crop black borders, pad to square, resize, optionally Ben Graham normalise."""
    out = resize(pad_to_square(crop_black_borders(img)), size)
    return ben_graham(out) if use_ben_graham else out


def augment(
    img: np.ndarray,
    rng: np.random.Generator,
    max_brightness: float = 20.0,
    max_contrast: float = 0.2,
    fill: int = 0,
) -> np.ndarray:
    """Random flips, a full-circle rotation and brightness/contrast jitter.

    Fundus photos have no canonical orientation, so any rotation and both flips keep
    the label. `fill` colours the corners a rotation exposes (use 128 after Ben Graham).
    """
    out = img
    if rng.random() < 0.5:
        out = out[:, ::-1]
    if rng.random() < 0.5:
        out = out[::-1, :]
    h, w = out.shape[:2]
    matrix = cv2.getRotationMatrix2D((w / 2, h / 2), rng.uniform(0, 360), 1.0)
    out = cv2.warpAffine(
        np.ascontiguousarray(out),
        matrix,
        (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(fill, fill, fill),
    )
    alpha = 1.0 + rng.uniform(-max_contrast, max_contrast)
    beta = rng.uniform(-max_brightness, max_brightness)
    return np.clip(out.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)
