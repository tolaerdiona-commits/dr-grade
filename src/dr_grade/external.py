"""External validation: score the v1 model on a dataset it never saw, nothing re-tuned.

Dataset: IDRiD disease grading (Porwal et al., IEEE Dataport 2018, doi:10.21227/H25W98,
CC BY 4.0), 516 fundus photos from one eye clinic in Nanded, India, one Kowa camera,
graded on the same 0-4 international scale as APTOS. Read from the Hugging Face mirror
`amin-nejad/idrid-disease-grading` (parquet, original JPEGs), pinned to a commit.

The model is the published v1 weights (also pinned) or any `best.pt` / HF export,
regression or CORN, decoded as in `dr_grade.heads.make_decoder` with the rule registered
with the weights (v1: its saved thresholds; Phase 7: fixed). No retraining, no tuning,
and all 516 images are scored (the official IDRiD train/test split only matters for
models trained on IDRiD). Metrics and bootstrap CIs
come from `dr_grade.evaluate.summarize`, as in the Phase 4 APTOS test run.
"""

from __future__ import annotations

import json
import time
from collections.abc import Iterable, Iterator
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from dr_grade import NUM_CLASSES
from dr_grade.dataset import cache_images
from dr_grade.evaluate import (
    _json_safe,
    _outputs,
    bootstrap_ci,
    decode,
    decoding_info,
    file_sha256,
    summarize,
)
from dr_grade.inference import WEIGHTS_FILE, Predictor
from dr_grade.metrics import DEFAULT_THRESHOLDS, apply_thresholds, qwk
from dr_grade.train import _git_commit

IDRID_REPO = "amin-nejad/idrid-disease-grading"
IDRID_REVISION = "6dc04fe342e1051f1e289a7d902359b4140d50e8"
MODEL_REPO = "erdionatola/dr-grade-efficientnet-b0"
MODEL_REVISION = "1d9c396a85e6fbcb0d7e6f3b6ff39f90fb1cc14d"  # v1, as in the Phase 5 demo
IDRID_CITATION = (
    "P. Porwal, S. Pachade, R. Kamble, M. Kokare, G. Deshmukh, V. Sahasrabuddhe, "
    "F. Meriaudeau. Indian Diabetic Retinopathy Image Dataset (IDRiD). IEEE Dataport, "
    "2018. doi:10.21227/H25W98. CC BY 4.0."
)


# --- Data -------------------------------------------------------------------------------


def download_idrid(dest: str | Path, revision: str = IDRID_REVISION) -> Path:
    """Fetch the pinned parquet snapshot of the HF mirror into `dest` (~200 MB)."""
    from huggingface_hub import snapshot_download

    path = snapshot_download(
        IDRID_REPO, repo_type="dataset", revision=revision, local_dir=str(dest)
    )
    return Path(path)


def download_model(dest: str | Path, revision: str = MODEL_REVISION) -> Path:
    """Fetch the pinned v1 weights (`model.safetensors` + `config.json`) into `dest`."""
    from huggingface_hub import snapshot_download

    path = snapshot_download(
        MODEL_REPO,
        revision=revision,
        local_dir=str(dest),
        allow_patterns=["model.safetensors", "config.json"],
    )
    return Path(path)


def read_idrid_parquet(snapshot_dir: str | Path) -> Iterator[tuple[str, str, bytes, int]]:
    """Yield `(split, file_name, jpeg_bytes, grade)` from the mirror's parquet files.

    Needs pyarrow (`uv sync --group data`).
    """
    files = sorted(Path(snapshot_dir).glob("data/*.parquet"))
    if not files:
        raise FileNotFoundError(f"no parquet files under {snapshot_dir}/data")
    for file in files:
        split = file.name.split("-", 1)[0]  # "train-00000-of-00001-....parquet"
        df = pd.read_parquet(file)
        for image, label in zip(df["image"], df["label"], strict=True):
            yield split, image["path"], image["bytes"], int(label)


def write_images(
    records: Iterable[tuple[str, str, bytes, int]], image_dir: str | Path
) -> pd.DataFrame:
    """Write each image's bytes unchanged to `<image_dir>/<id_code>.jpg`.

    IDRiD reuses file names across its train and test folders (both have
    `IDRiD_001.jpg`), so `id_code` is `<split>_<stem>`, e.g. `test_IDRiD_001`.
    Returns `id_code`, `diagnosis`, `source_split`, sorted by `id_code`.
    """
    image_dir = Path(image_dir)
    image_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for split, file_name, data, grade in records:
        if not 0 <= grade < NUM_CLASSES:
            raise ValueError(f"{file_name}: grade {grade} outside 0-{NUM_CLASSES - 1}")
        id_code = f"{split}_{Path(file_name).stem}"
        rows.append({"id_code": id_code, "diagnosis": grade, "source_split": split})
        (image_dir / f"{id_code}.jpg").write_bytes(data)
    labels = pd.DataFrame(rows, columns=["id_code", "diagnosis", "source_split"])
    if labels["id_code"].duplicated().any():
        dup = labels.loc[labels["id_code"].duplicated(), "id_code"].tolist()
        raise ValueError(f"duplicate id_code: {dup[:5]}")
    return labels.sort_values("id_code").reset_index(drop=True)


# --- Evaluation -------------------------------------------------------------------------


def within_one_grade(cm) -> float:
    """Share of predictions at most one grade from the label, from a confusion matrix."""
    cm = np.asarray(cm)
    i, j = np.indices(cm.shape)
    return float(cm[np.abs(i - j) <= 1].sum() / cm.sum())


def load_predictor(weights: str | Path, decoding: str | None = None) -> Predictor:
    """The HF export directory (`model.safetensors` + `config.json`) or a `best.pt`."""
    weights = Path(weights)
    return (
        Predictor.from_pretrained(weights, decoding)
        if weights.is_dir()
        else Predictor.from_checkpoint(weights, decoding)
    )


def evaluate_external(
    weights: str | Path,
    labels: pd.DataFrame,
    image_dir: str | Path,
    out_dir: str | Path,
    cache_dir: str | Path,
    dataset: str = "IDRiD",
    image_ext: str = ".jpg",
    n_boot: int = 2000,
    seed: int = 42,
    batch_size: int = 32,
    num_workers: int = 2,
    overwrite: bool = False,
    provenance: dict | None = None,
    decoding: str | None = None,
) -> dict:
    """Score `labels` (`id_code`, `diagnosis`[, `source_split`]); nothing is tuned.

    `decoding`: None (default) uses the rule registered with the weights (v1: "saved",
    which reproduces the Phase 6 run; Phase 7: "fixed"); see
    `dr_grade.heads.resolve_decoding`.

    Writes `metrics.json` (aggregates only), `confusion_matrix.png` and `predictions.csv`
    to `out_dir` and returns the metrics.
    """
    from dr_grade.plots import plot_confusion_matrix

    out_dir = Path(out_dir)
    metrics_path = out_dir / "metrics.json"
    if metrics_path.exists() and not overwrite:
        raise FileExistsError(f"{metrics_path} exists: pass overwrite=True to replace it")
    out_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    predictor = load_predictor(weights, decoding)
    model, config = predictor.model.to(device), predictor.config
    # `_outputs` normalises with the timm defaults; they must be the ones the model saw.
    for key in ("mean", "std"):
        if not np.allclose(model.pretrained_cfg[key], config[key]):
            raise ValueError(f"model {key} {model.pretrained_cfg[key]} != config {config[key]}")

    cached = cache_images(
        list(labels.id_code), image_dir, cache_dir, predictor.image_size, predictor.ben_graham,
        workers=max(num_workers, 1), ext=image_ext,
    )  # fmt: skip
    outputs = _outputs(model, labels, cached, device, batch_size, num_workers)
    scores, y_pred = decode(predictor.head, outputs)
    y_true = labels.diagnosis.to_numpy()
    labels.assign(score=np.round(scores, 4), pred=y_pred).to_csv(
        out_dir / "predictions.csv", index=False
    )

    metrics = {"split": dataset, **summarize(y_true, y_pred, n_boot, seed)}
    metrics["within_one_grade"] = within_one_grade(metrics["confusion_matrix"])
    metrics["decoding"] = decoding_info(predictor.head, predictor.decoding, predictor.loss)
    metrics["thresholds"] = predictor.thresholds
    # Secondary: the score (CORN: expected grade) rounded at the defaults.
    metrics["qwk_default_thresholds"] = qwk(y_true, apply_thresholds(scores, DEFAULT_THRESHOLDS))
    # Mean score per true grade: shows a calibration shift that QWK alone hides.
    metrics["mean_score_by_grade"] = {
        str(g): float(scores[y_true == g].mean()) if (y_true == g).any() else None
        for g in range(NUM_CLASSES)
    }
    if "source_split" in labels:
        # The dataset's own train/test folders, for comparison with papers that report
        # only the official test images. Secondary: same model, same thresholds.
        metrics["by_source_split"] = {}
        for split in sorted(labels.source_split.unique()):
            mask = (labels.source_split == split).to_numpy()
            ci = bootstrap_ci(y_true[mask], y_pred[mask], n_boot, seed)
            metrics["by_source_split"][split] = {
                "n": int(mask.sum()),
                "qwk": {"value": qwk(y_true[mask], y_pred[mask]), "ci95": list(ci["qwk"])},
                "accuracy": float(np.mean(y_true[mask] == y_pred[mask])),
            }
    metrics["model"] = {
        k: config.get(k) for k in ("model_name", "image_size", "ben_graham", "epoch", "val_qwk")
    } | {"loss": predictor.loss}
    weights_file = Path(weights) / WEIGHTS_FILE if Path(weights).is_dir() else Path(weights)
    metrics["model"]["sha256"] = file_sha256(weights_file)
    metrics["provenance"] = provenance or {}
    metrics["device"] = str(device)
    metrics["git_commit"] = _git_commit()
    plot_confusion_matrix(np.asarray(metrics["confusion_matrix"]), out_dir / "confusion_matrix.png")
    metrics["seconds"] = round(time.time() - t_start, 1)
    metrics = _json_safe(metrics)
    metrics_path.write_text(json.dumps(metrics, indent=2))
    return metrics
