"""External validation (IDRiD): image extraction and the scoring pipeline.

Synthetic JPEGs and a randomly initialised 64 px EfficientNet-B0 only: no IDRiD images,
no weight download, no pyarrow.
"""

import json

import cv2
import numpy as np
import pandas as pd
import pytest
import timm
import torch

from dr_grade import GRADE_NAMES
from dr_grade.dataset import cache_images
from dr_grade.evaluate import summarize
from dr_grade.external import evaluate_external, within_one_grade, write_images
from dr_grade.inference import Predictor
from dr_grade.metrics import apply_thresholds

THRESHOLDS = [0.7, 1.5, 2.3, 3.4]
SIZE = 64


def jpeg_bytes(grade: int, seed: int = 0) -> bytes:
    rng = np.random.default_rng(seed)
    img = np.zeros((80, 120, 3), np.uint8)
    cv2.circle(img, (60, 40), 36, (40 + 30 * grade, 90, 180), thickness=-1)
    img = np.clip(img + rng.integers(0, 30, img.shape), 0, 255).astype(np.uint8)
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    return buf.tobytes()


@pytest.fixture(scope="module")
def model_dir(tmp_path_factory):
    """An HF-style export (safetensors + config.json) with random weights."""
    torch.manual_seed(0)
    model = timm.create_model("efficientnet_b0", pretrained=False, num_classes=1)
    config = {
        "model_name": "efficientnet_b0",
        "drop_rate": 0.2,
        "image_size": SIZE,
        "ben_graham": False,
        "thresholds": THRESHOLDS,
        "mean": list(model.pretrained_cfg["mean"]),
        "std": list(model.pretrained_cfg["std"]),
        "grade_names": list(GRADE_NAMES),
        "epoch": 3,
        "val_qwk": 0.5,
    }
    return Predictor(model, config).save_pretrained(tmp_path_factory.mktemp("hf") / "model")


@pytest.fixture
def idrid(tmp_path):
    """IDRiD-like records: train and test reuse the same file names."""
    records = [
        (split, f"IDRiD_{k:03d}.jpg", jpeg_bytes(k % 5, seed=k), k % 5)
        for split, n in (("train", 10), ("test", 5))
        for k in range(1, n + 1)
    ]
    image_dir = tmp_path / "images"
    return write_images(records, image_dir), image_dir


def test_write_images_prefixes_split(idrid):
    labels, image_dir = idrid
    assert list(labels.columns) == ["id_code", "diagnosis", "source_split"]
    assert len(labels) == 15 and labels.id_code.is_unique
    assert {"train_IDRiD_001", "test_IDRiD_001"} <= set(labels.id_code)
    assert labels.id_code.is_monotonic_increasing
    for id_code in labels.id_code:
        assert (image_dir / f"{id_code}.jpg").exists()


def test_write_images_keeps_bytes(tmp_path):
    data = jpeg_bytes(2)
    write_images([("test", "IDRiD_007.jpg", data, 2)], tmp_path)
    assert (tmp_path / "test_IDRiD_007.jpg").read_bytes() == data


def test_write_images_rejects_bad_input(tmp_path):
    with pytest.raises(ValueError, match="grade 5"):
        write_images([("train", "a.jpg", jpeg_bytes(0), 5)], tmp_path)
    dup = [("train", "a.jpg", jpeg_bytes(0), 0), ("train", "a.jpg", jpeg_bytes(1), 1)]
    with pytest.raises(ValueError, match="duplicate"):
        write_images(dup, tmp_path)


def test_cache_images_reads_jpeg(idrid, tmp_path):
    labels, image_dir = idrid
    out = cache_images(list(labels.id_code), image_dir, tmp_path / "cache", SIZE, ext=".jpg")
    assert len(list(out.glob("*.png"))) == len(labels)
    with pytest.raises(FileNotFoundError):  # default extension is still .png
        cache_images(["train_IDRiD_001"], image_dir, tmp_path / "cache2", SIZE)


def test_within_one_grade():
    cm = np.zeros((5, 5), int)
    cm[0, 0], cm[1, 2], cm[4, 1] = 6, 3, 1  # 9 of 10 within one grade
    assert within_one_grade(cm) == pytest.approx(0.9)


def test_evaluate_external(model_dir, idrid, tmp_path):
    labels, image_dir = idrid
    out = tmp_path / "eval"
    m = evaluate_external(
        model_dir, labels, image_dir, out, tmp_path / "cache", n_boot=50, num_workers=0,
        provenance={"data": {"repo": "fake"}},
    )  # fmt: skip
    assert m["split"] == "IDRiD" and m["n"] == 15
    assert m["thresholds"] == THRESHOLDS  # saved thresholds, untouched
    assert m["by_source_split"]["train"]["n"] == 10 and m["by_source_split"]["test"]["n"] == 5
    lo, hi = m["by_source_split"]["test"]["qwk"]["ci95"]
    assert lo <= m["by_source_split"]["test"]["qwk"]["value"] <= hi
    assert m["provenance"] == {"data": {"repo": "fake"}}
    assert set(m["mean_score_by_grade"]) == {"0", "1", "2", "3", "4"}

    # The metrics are dr_grade.evaluate.summarize on the thresholded scores.
    pred = pd.read_csv(out / "predictions.csv")
    assert list(pred.id_code) == list(labels.id_code)
    np.testing.assert_array_equal(pred.pred, apply_thresholds(pred.score.to_numpy(), THRESHOLDS))
    expected = summarize(pred.diagnosis, pred.pred, n_boot=50)
    assert m["confusion_matrix"] == expected["confusion_matrix"]
    assert m["qwk"]["value"] == pytest.approx(expected["qwk"]["value"])
    assert m["within_one_grade"] == pytest.approx(within_one_grade(expected["confusion_matrix"]))

    text = (out / "metrics.json").read_text()
    json.loads(text)
    assert "IDRiD_0" not in text  # aggregates only, no per-image ids
    assert (out / "confusion_matrix.png").exists()
    with pytest.raises(FileExistsError):
        evaluate_external(model_dir, labels, image_dir, out, tmp_path / "cache", n_boot=10)
