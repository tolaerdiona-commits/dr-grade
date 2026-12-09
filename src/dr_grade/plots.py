"""Result plots (matplotlib, headless): confusion matrix and Grad-CAM galleries."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

from dr_grade import GRADE_NAMES  # noqa: E402

# One-hue sequential ramp (light -> dark blue) for magnitude.
BLUE_RAMP = ["#f7fbff", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]
SEQUENTIAL = LinearSegmentedColormap.from_list("dr_blue", BLUE_RAMP)
CAM_COLOR = np.array([0x33, 0x8C, 0xED], np.float32)  # blue: contrasts with the orange fundus
INK, INK_MUTED = "#1f1f1f", "#5c5c5c"


def plot_confusion_matrix(cm: np.ndarray, path: str | Path) -> Path:
    """Counts annotated with the row share (= recall on the diagonal).

    Cells are shaded by row share, not raw count, so the small grades 1, 3 and 4 are
    as readable as grade 0.
    """
    cm = np.asarray(cm, dtype=int)
    rows = cm.sum(axis=1, keepdims=True)
    share = np.divide(cm, rows, out=np.zeros(cm.shape), where=rows > 0)
    k = cm.shape[0]
    labels = [f"{g} {GRADE_NAMES[g]}" for g in range(k)]

    fig, ax = plt.subplots(figsize=(6.4, 5.4), dpi=150)
    im = ax.imshow(share, cmap=SEQUENTIAL, vmin=0, vmax=1)
    for i in range(k):
        for j in range(k):
            color = "white" if share[i, j] > 0.55 else INK
            ax.text(j, i, f"{cm[i, j]}\n{share[i, j]:.0%}", ha="center", va="center",
                    fontsize=9, color=color)  # fmt: skip
    ax.set_xticks(range(k), labels, rotation=30, ha="right", fontsize=9, color=INK)
    ax.set_yticks(range(k), [f"{lab} (n={rows[i, 0]})" for i, lab in enumerate(labels)],
                  fontsize=9, color=INK)  # fmt: skip
    ax.set_xlabel("Predicted grade", color=INK)
    ax.set_ylabel("True grade", color=INK)
    ax.set_title("Confusion matrix (count, share of true grade)", color=INK, fontsize=11)
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, format=lambda v, _: f"{v:.0%}")
    cbar.outline.set_visible(False)
    cbar.ax.tick_params(labelsize=8, colors=INK_MUTED, length=0)
    path = Path(path)
    fig.savefig(path, facecolor="white", bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
    return path


def overlay_cam(img: np.ndarray, cam: np.ndarray, max_alpha: float = 0.75) -> np.ndarray:
    """Tint `img` blue where `cam` is high; low-attention areas keep the photo as is."""
    alpha = (np.clip(cam, 0, 1) * max_alpha)[..., None]
    out = img.astype(np.float32) * (1 - alpha) + CAM_COLOR * alpha
    return np.clip(out, 0, 255).astype(np.uint8)


def plot_gradcam_gallery(
    images: list[np.ndarray],
    cams: list[np.ndarray],
    titles: list[str],
    path: str | Path,
    title: str = "Grad-CAM",
) -> Path:
    """Two rows per gallery: the preprocessed photo on top, the Grad-CAM tint below."""
    if not (len(images) == len(cams) == len(titles)) or not images:
        raise ValueError("need the same, non-zero number of images, cams and titles")
    n = len(images)
    fig, axes = plt.subplots(2, n, figsize=(2.4 * n, 5.6), dpi=150, squeeze=False)
    for j, (img, cam, sub) in enumerate(zip(images, cams, titles, strict=True)):
        axes[0, j].imshow(img)
        axes[0, j].set_title(sub, fontsize=9, color=INK)
        axes[1, j].imshow(overlay_cam(img, cam))
    for ax in axes.flat:
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)
    axes[0, 0].set_ylabel("Photo (preprocessed)", fontsize=9, color=INK_MUTED)
    axes[1, 0].set_ylabel("Grad-CAM", fontsize=9, color=INK_MUTED)
    fig.suptitle(title, color=INK, fontsize=11)
    fig.text(0.5, 0.01, "Blue = regions that raise the predicted grade (scaled per image)",
             ha="center", fontsize=8, color=INK_MUTED)  # fmt: skip
    fig.subplots_adjust(left=0.04, right=0.99, top=0.84, bottom=0.05, wspace=0.05, hspace=0.06)
    path = Path(path)
    fig.savefig(path, facecolor="white", bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
    return path
