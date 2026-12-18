"""Evaluate a checkpoint once on the held-out test split (Phase 4; Phase 7 for v2).

Order of operations, so the test split is never spent on a broken pipeline:
1. Re-predict the val split and check it reproduces the val QWK stored in the
   checkpoint, decoded with the rule training used (regression: 0.5/1.5/2.5/3.5;
   CORN: its count rule). If it does not, stop before the test split is read.
2. Predict the test split and decode with `dr_grade.heads.make_decoder`: CORN uses its
   count rule; a regression head uses the thresholds saved in the checkpoint
   (`decoding="saved"`, v1's pre-registered choice) or the fixed defaults
   (`decoding="fixed"`, Phase 7). Nothing is tuned here.
3. Metrics with percentile-bootstrap 95% CIs, a confusion-matrix plot and Grad-CAM
   galleries of correct and wrong test cases (target: the head's continuous score).

`metrics.json` holds aggregates only. Per-image labels and predictions go to
`predictions.csv` and `gallery.csv`, which stay in the run's output (never commit
them: the competition rules forbid redistributing the data).
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader

from dr_grade import GRADE_NAMES, NUM_CLASSES
from dr_grade.config import TrainConfig
from dr_grade.data import load_split
from dr_grade.dataset import FundusDataset, cache_images
from dr_grade.gradcam import default_cam_layer, grad_cam
from dr_grade.heads import CornHead, make_decoder, make_head, resolve_decoding
from dr_grade.metrics import DEFAULT_THRESHOLDS, apply_thresholds, qwk
from dr_grade.preprocess import load_image
from dr_grade.train import _git_commit, build_model

REFERABLE_FROM = 2  # referable DR: grade >= 2 (moderate or worse)


# --- Metrics --------------------------------------------------------------------------


def confusion_matrix(y_true, y_pred, num_classes: int = NUM_CLASSES) -> np.ndarray:
    """Counts with true grades as rows and predicted grades as columns."""
    cm = np.zeros((num_classes, num_classes), dtype=int)
    np.add.at(cm, (np.asarray(y_true, int), np.asarray(y_pred, int)), 1)
    return cm


def _ratio(num: float, den: float) -> float:
    return num / den if den else math.nan


def grade_metrics(y_true, y_pred, num_classes: int = NUM_CLASSES) -> dict[str, float]:
    """Point metrics as a flat dict (NaN where undefined, e.g. a class with no images).

    Keys: qwk, accuracy, recall_<grade>, sensitivity, specificity. Sensitivity and
    specificity are for referable DR (grade >= 2) derived from the 5-class prediction.
    """
    y_true, y_pred = np.asarray(y_true, int), np.asarray(y_pred, int)
    cm = confusion_matrix(y_true, y_pred, num_classes)
    out = {"qwk": qwk(y_true, y_pred, num_classes), "accuracy": float(np.mean(y_true == y_pred))}
    for g in range(num_classes):
        out[f"recall_{g}"] = _ratio(cm[g, g], cm[g].sum())
    ref_true, ref_pred = y_true >= REFERABLE_FROM, y_pred >= REFERABLE_FROM
    out["sensitivity"] = _ratio(np.sum(ref_true & ref_pred), np.sum(ref_true))
    out["specificity"] = _ratio(np.sum(~ref_true & ~ref_pred), np.sum(~ref_true))
    return out


def bootstrap_ci(
    y_true, y_pred, n_boot: int = 2000, seed: int = 42, level: float = 0.95
) -> dict[str, tuple[float, float]]:
    """Percentile-bootstrap CIs for every `grade_metrics` key (images resampled)."""
    y_true, y_pred = np.asarray(y_true, int), np.asarray(y_pred, int)
    rng = np.random.default_rng(seed)
    samples: dict[str, list[float]] = defaultdict(list)
    for _ in range(n_boot):
        idx = rng.integers(0, len(y_true), len(y_true))
        for key, value in grade_metrics(y_true[idx], y_pred[idx]).items():
            samples[key].append(value)
    alpha = (1 - level) / 2
    cis = {}
    for key, values in samples.items():
        arr = np.asarray(values, dtype=float)
        arr = arr[~np.isnan(arr)]
        cis[key] = (
            (float(np.quantile(arr, alpha)), float(np.quantile(arr, 1 - alpha)))
            if arr.size
            else (math.nan, math.nan)
        )
    return cis


def paired_bootstrap_diff(
    y_true, pred_a, pred_b, n_boot: int = 10_000, seed: int = 0, level: float = 0.95
) -> dict[str, dict[str, float | list[float]]]:
    """Paired percentile bootstrap of `grade_metrics(b) - grade_metrics(a)`.

    Both models are scored on the same images, so each resample of image indices is
    applied to both, and the CI is taken over the per-resample differences. Returns, per
    metric key, the two point values, their difference and the difference's CI.
    """
    y_true, pred_a, pred_b = (np.asarray(v, int) for v in (y_true, pred_a, pred_b))
    if not len(y_true) == len(pred_a) == len(pred_b):
        raise ValueError("y_true, pred_a and pred_b must have the same length")
    point_a, point_b = grade_metrics(y_true, pred_a), grade_metrics(y_true, pred_b)
    rng = np.random.default_rng(seed)
    diffs: dict[str, list[float]] = defaultdict(list)
    for _ in range(n_boot):
        idx = rng.integers(0, len(y_true), len(y_true))
        a, b = grade_metrics(y_true[idx], pred_a[idx]), grade_metrics(y_true[idx], pred_b[idx])
        for key in a:
            diffs[key].append(b[key] - a[key])
    alpha = (1 - level) / 2
    out = {}
    for key, values in diffs.items():
        arr = np.asarray(values, dtype=float)
        arr = arr[~np.isnan(arr)]  # a resample without any image of a grade
        ci = (
            [float(np.quantile(arr, alpha)), float(np.quantile(arr, 1 - alpha))]
            if arr.size
            else [math.nan, math.nan]
        )
        out[key] = {
            "a": point_a[key],
            "b": point_b[key],
            "diff": point_b[key] - point_a[key],
            "ci95": ci,
            "n_resamples": int(arr.size),
        }
    return out


def summarize(y_true, y_pred, n_boot: int = 2000, seed: int = 42) -> dict:
    """Nested, JSON-ready metrics with 95% CIs (aggregates only, no per-image data)."""
    y_true, y_pred = np.asarray(y_true, int), np.asarray(y_pred, int)
    point, ci = grade_metrics(y_true, y_pred), bootstrap_ci(y_true, y_pred, n_boot, seed)

    def stat(key: str) -> dict:
        return {"value": point[key], "ci95": list(ci[key])}

    cm = confusion_matrix(y_true, y_pred)
    ref_true, ref_pred = y_true >= REFERABLE_FROM, y_pred >= REFERABLE_FROM
    return {
        "n": int(len(y_true)),
        "qwk": stat("qwk"),
        "accuracy": stat("accuracy"),
        "per_class_recall": {
            str(g): {"name": GRADE_NAMES[g], "n": int(cm[g].sum()), **stat(f"recall_{g}")}
            for g in range(NUM_CLASSES)
        },
        "referable_dr": {
            "definition": f"grade >= {REFERABLE_FROM}",
            "sensitivity": stat("sensitivity"),
            "specificity": stat("specificity"),
            "tp": int(np.sum(ref_true & ref_pred)),
            "fn": int(np.sum(ref_true & ~ref_pred)),
            "tn": int(np.sum(~ref_true & ~ref_pred)),
            "fp": int(np.sum(~ref_true & ref_pred)),
        },
        "confusion_matrix": cm.tolist(),
        "bootstrap": {"n_resamples": n_boot, "seed": seed, "method": "percentile"},
    }


def file_sha256(path: str | Path) -> str:
    """Hex SHA-256 of a file, to tie a metrics file to the exact weights it scored."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _json_safe(obj):
    """Replace NaN with None so the output is strict JSON."""
    if isinstance(obj, dict):
        return {k: _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, list | tuple):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, float) and math.isnan(obj):
        return None
    return obj


# --- Grad-CAM case selection ------------------------------------------------------------


def select_cases(pred_df: pd.DataFrame, n_wrong: int = 5, seed: int = 42) -> pd.DataFrame:
    """Pick gallery cases from a frame with `diagnosis`, `pred`, `score`.

    Correct: one random correctly graded image per true grade (not the most confident,
    to avoid cherry-picking). Wrong: the `n_wrong` largest |score - true grade| errors.
    Returns the picks with a `kind` column ("correct" / "wrong").
    """
    ok = pred_df[pred_df["diagnosis"] == pred_df["pred"]]
    correct = [
        ok[ok["diagnosis"] == g].sample(1, random_state=seed)
        for g in range(NUM_CLASSES)
        if (ok["diagnosis"] == g).any()
    ]
    bad = pred_df[pred_df["diagnosis"] != pred_df["pred"]]
    err = (bad["score"] - bad["diagnosis"]).abs()
    wrong = bad.loc[err.sort_values(ascending=False, kind="stable").index[:n_wrong]]
    parts = [*(c.assign(kind="correct") for c in correct), wrong.assign(kind="wrong")]
    return pd.concat(parts).reset_index(drop=True)


# --- Pipeline ---------------------------------------------------------------------------


def load_model(checkpoint: str | Path, device: torch.device) -> tuple[nn.Module, TrainConfig, dict]:
    """Rebuild the model from a training checkpoint (no pretrained download)."""
    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=True)
    cfg = dataclasses.replace(TrainConfig(**ckpt["config"]), pretrained=False)
    model = build_model(cfg)  # 1 output (regression) or 4 (CORN), from cfg.loss
    model.load_state_dict(ckpt["model"])
    return model.to(device).eval(), cfg, ckpt


@torch.no_grad()
def _outputs(model, df, image_dir, device, batch_size, num_workers) -> np.ndarray:
    """Raw model outputs (N, K) for the cached images of `df`, in fp32."""
    mean, std = model.pretrained_cfg["mean"], model.pretrained_cfg["std"]
    ds = FundusDataset(df.id_code, df.diagnosis, image_dir, mean, std)
    loader = DataLoader(ds, batch_size=batch_size, num_workers=num_workers)
    model.eval()
    # fp32 (no AMP): evaluation runs once, so exact numbers beat a few seconds saved.
    outs = [model(x.to(device)).float().cpu() for x, _ in loader]
    return torch.cat(outs).numpy()


def decode(head, outputs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(continuous scores, integer grades) of raw outputs under `head`'s rule."""
    out = torch.from_numpy(np.asarray(outputs, np.float32))
    return head.score(out).numpy(), head.grades(out).numpy()


def decoding_info(head, mode: str, loss: str) -> dict:
    """How grades were decoded, for metrics.json."""
    if isinstance(head, CornHead):
        rule = "CORN count rule: grade = number of k with P(grade > k) > 0.5"
    else:
        rule = f"score rounded at thresholds {[round(t, 4) for t in head.thresholds]}"
    return {"loss": loss, "mode": mode, "rule": rule}


def evaluate_test(
    checkpoint: str | Path,
    data_dir: str | Path,
    out_dir: str | Path,
    cache_dir: str | Path,
    splits_csv: str | Path = "data/splits.csv",
    n_boot: int = 2000,
    seed: int = 42,
    n_wrong: int = 5,
    val_tolerance: float = 0.01,
    batch_size: int = 32,
    num_workers: int = 2,
    overwrite: bool = False,
    decoding: str | None = None,
) -> dict:
    """Run the one-off test evaluation; write metrics.json, plots and per-image CSVs.

    `decoding`: None (default) uses the rule registered in the checkpoint ("fixed" for
    Phase 7 checkpoints; "saved" for v1, which has none); an explicit value that
    contradicts it is refused (`dr_grade.heads.resolve_decoding`). CORN checkpoints use
    their count rule either way.
    """
    from dr_grade.plots import plot_confusion_matrix, plot_gradcam_gallery

    data_dir, out_dir = Path(data_dir), Path(out_dir)
    metrics_path = out_dir / "metrics.json"
    if metrics_path.exists() and not overwrite:
        raise FileExistsError(f"{metrics_path} exists: the test split is evaluated once")
    out_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, cfg, ckpt = load_model(checkpoint, device)
    decoding = resolve_decoding(ckpt.get("decoding"), decoding)  # before any data is read
    decoder = make_decoder(cfg.loss, ckpt.get("thresholds"), decoding)
    training_head = make_head(cfg.loss)  # the rule ckpt["val_qwk"] was computed with
    thresholds = getattr(decoder, "thresholds", None)
    labels_csv = data_dir / "train.csv"

    def cached(ids):
        return cache_images(
            ids, data_dir / "train_images", cache_dir, cfg.image_size, cfg.ben_graham,
            workers=max(num_workers, 1),
        )  # fmt: skip

    # 1. Val check: the pipeline must reproduce the Phase 3 val QWK before test is read.
    val_df = load_split("val", splits_csv, labels_csv)
    val_out = _outputs(model, val_df, cached(list(val_df.id_code)), device, batch_size, num_workers)
    y_val = val_df.diagnosis.to_numpy()
    tuned = ckpt.get("val_qwk_tuned")
    val_check = {
        "qwk_training_decoding": qwk(y_val, decode(training_head, val_out)[1]),
        "expected_qwk_training": float(ckpt["val_qwk"]),
        "qwk_reported_decoding": qwk(y_val, decode(decoder, val_out)[1]),
        # Known only for a regression checkpoint decoded with its saved thresholds.
        "expected_qwk_reported": (
            float(tuned)
            if tuned is not None and decoding == "saved" and not isinstance(decoder, CornHead)
            else None
        ),
    }
    diff = abs(val_check["qwk_training_decoding"] - val_check["expected_qwk_training"])
    print(f"val check: {json.dumps(val_check)}", flush=True)
    if diff > val_tolerance:
        raise RuntimeError(
            f"val QWK {val_check['qwk_training_decoding']:.4f} differs from the checkpoint's "
            f"{val_check['expected_qwk_training']:.4f} by {diff:.4f} > {val_tolerance}: "
            "eval pipeline does not match training. Test split was not read."
        )

    # 2. Test split, decoded with the chosen rule, no re-tuning.
    test_df = load_split("test", splits_csv, labels_csv, allow_test=True)
    test_dir = cached(list(test_df.id_code))
    outputs = _outputs(model, test_df, test_dir, device, batch_size, num_workers)
    scores, y_pred = decode(decoder, outputs)
    y_true = test_df.diagnosis.to_numpy()
    pred_df = test_df.assign(score=np.round(scores, 4), pred=y_pred)
    pred_df.to_csv(out_dir / "predictions.csv", index=False)

    # 3. Metrics + plots.
    metrics = {
        "split": "test",
        **summarize(y_true, y_pred, n_boot, seed),
        "decoding": decoding_info(decoder, decoding, cfg.loss),
        "thresholds": thresholds,
        # Secondary: the continuous score (CORN: expected grade) rounded at the defaults,
        # to show how much the decoding rule matters.
        "qwk_default_thresholds": qwk(y_true, apply_thresholds(scores, DEFAULT_THRESHOLDS)),
        "val_check": val_check,
        "checkpoint": {
            "sha256": file_sha256(checkpoint),
            "epoch": ckpt.get("epoch"),
            "loss": cfg.loss,
            "model_name": cfg.model_name,
            "image_size": cfg.image_size,
            "ben_graham": cfg.ben_graham,
        },
        "device": str(device),
        "git_commit": _git_commit(),
    }
    plot_confusion_matrix(np.asarray(metrics["confusion_matrix"]), out_dir / "confusion_matrix.png")

    cases = select_cases(pred_df, n_wrong=n_wrong, seed=seed)
    layer_name, layer = default_cam_layer(model)
    mean = np.asarray(model.pretrained_cfg["mean"], np.float32) * 255
    std = np.asarray(model.pretrained_cfg["std"], np.float32) * 255
    cams, images = [], []
    for id_code in cases.id_code:
        img = load_image(test_dir / f"{id_code}.png")
        x = torch.from_numpy(((img.astype(np.float32) - mean) / std).transpose(2, 0, 1).copy())
        cam, _ = grad_cam(model, layer, x[None].to(device), score_fn=decoder.score)
        images.append(img)
        cams.append(cam)
    cases.to_csv(out_dir / "gallery.csv", index=False)
    for kind in ("correct", "wrong"):
        idx = [i for i, k in enumerate(cases.kind) if k == kind]
        if idx:
            titles = [
                f"true {cases.diagnosis[i]} / pred {cases.pred[i]}\nscore {cases.score[i]:.2f}"
                for i in idx
            ]
            plot_gradcam_gallery(
                [images[i] for i in idx],
                [cams[i] for i in idx],
                titles,
                out_dir / f"gradcam_{kind}.png",
                title=f"Grad-CAM, {kind} test predictions ({layer_name})",
            )
    metrics["gradcam"] = {
        "layer": layer_name,
        "n_correct": int((cases.kind == "correct").sum()),
        "n_wrong": int((cases.kind == "wrong").sum()),
    }
    metrics["seconds"] = round(time.time() - t_start, 1)
    metrics = _json_safe(metrics)
    metrics_path.write_text(json.dumps(metrics, indent=2))
    return metrics
