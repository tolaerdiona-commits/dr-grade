"""Phase 4 evaluation: metrics, bootstrap CIs, Grad-CAM, plots (synthetic data only)."""

import hashlib
import json

import numpy as np
import pandas as pd
import pytest
import timm
import torch
from sklearn.metrics import confusion_matrix as sk_confusion_matrix

from dr_grade.config import TrainConfig
from dr_grade.evaluate import (
    _json_safe,
    bootstrap_ci,
    confusion_matrix,
    evaluate_test,
    grade_metrics,
    select_cases,
    summarize,
)
from dr_grade.gradcam import default_cam_layer, grad_cam
from dr_grade.plots import overlay_cam, plot_confusion_matrix, plot_gradcam_gallery
from dr_grade.train import train


def test_confusion_matrix_matches_sklearn():
    rng = np.random.default_rng(0)
    y_true, y_pred = rng.integers(0, 5, 200), rng.integers(0, 5, 200)
    expected = sk_confusion_matrix(y_true, y_pred, labels=range(5))
    np.testing.assert_array_equal(confusion_matrix(y_true, y_pred), expected)


def test_grade_metrics_by_hand():
    y_true = [0, 0, 1, 2, 2, 3, 4]
    y_pred = [0, 1, 1, 2, 1, 2, 4]
    m = grade_metrics(y_true, y_pred)
    assert m["accuracy"] == pytest.approx(4 / 7)
    assert m["recall_0"] == 0.5 and m["recall_1"] == 1.0 and m["recall_3"] == 0.0
    # Referable (>= 2): true 2,2,3,4 -> predicted 2,1,2,4: one miss (2 -> 1).
    assert m["sensitivity"] == pytest.approx(3 / 4)
    # Non-referable 0,0,1 -> predicted 0,1,1: all stay below 2.
    assert m["specificity"] == 1.0


def test_grade_metrics_undefined_is_nan():
    m = grade_metrics([0, 0, 1], [0, 1, 1])
    assert np.isnan(m["recall_4"]) and np.isnan(m["sensitivity"])


def test_bootstrap_perfect_and_reproducible():
    y = np.array([0, 1, 2, 3, 4] * 10)
    cis = bootstrap_ci(y, y, n_boot=50)
    assert cis["qwk"] == (1.0, 1.0) and cis["sensitivity"] == (1.0, 1.0)

    rng = np.random.default_rng(1)
    y_pred = np.clip(y + rng.integers(-1, 2, len(y)), 0, 4)
    a, b = bootstrap_ci(y, y_pred, n_boot=200, seed=3), bootstrap_ci(y, y_pred, n_boot=200, seed=3)
    assert a == b
    point = grade_metrics(y, y_pred)
    for key in ("qwk", "accuracy", "sensitivity", "specificity"):
        lo, hi = a[key]
        assert lo <= point[key] <= hi


def test_summarize_is_strict_json():
    y_true, y_pred = [0, 0, 1, 2], [0, 1, 1, 2]  # no grade 3 or 4: recall undefined
    s = _json_safe(summarize(y_true, y_pred, n_boot=20))
    text = json.dumps(s, allow_nan=False)  # raises if a NaN slipped through
    assert s["per_class_recall"]["4"]["value"] is None
    assert s["referable_dr"]["tp"] == 1 and s["referable_dr"]["tn"] == 3
    assert "id_code" not in text  # aggregates only


def test_select_cases():
    df = pd.DataFrame(
        {
            "id_code": [f"i{k}" for k in range(8)],
            "diagnosis": [0, 0, 1, 2, 3, 4, 4, 2],
            "pred": [0, 0, 1, 2, 1, 4, 1, 3],
            "score": [0.1, 0.2, 1.0, 2.1, 1.2, 3.9, 0.9, 2.6],
        }
    )
    cases = select_cases(df, n_wrong=2)
    correct = cases[cases.kind == "correct"]
    assert sorted(correct.diagnosis) == [0, 1, 2, 4]  # one per grade that has a hit
    assert (correct.diagnosis == correct.pred).all()
    assert list(cases[cases.kind == "wrong"].id_code) == ["i6", "i4"]  # errors 3.1, 1.8


@pytest.fixture(scope="module")
def tiny_model():
    torch.manual_seed(0)
    return timm.create_model("efficientnet_b0", pretrained=False, num_classes=1).eval()


def test_grad_cam_shape_and_range(tiny_model):
    name, layer = default_cam_layer(tiny_model)
    assert name == "bn2"
    x = torch.randn(1, 3, 64, 64)
    cam, score = grad_cam(tiny_model, layer, x)
    assert cam.shape == (64, 64) and np.isfinite(cam).all()
    assert cam.min() >= 0 and cam.max() <= 1
    with torch.no_grad():
        assert score == pytest.approx(tiny_model(x).item(), abs=1e-5)
    assert all(p.grad is None for p in tiny_model.parameters())  # leaves no gradients
    with pytest.raises(ValueError):
        grad_cam(tiny_model, layer, torch.randn(2, 3, 64, 64))


def test_default_cam_layer_unknown():
    with pytest.raises(ValueError):
        default_cam_layer(torch.nn.Linear(2, 1))


def test_plots(tmp_path):
    cm = np.array([[5, 1, 0, 0, 0], [1, 2, 1, 0, 0], [0, 1, 4, 1, 0], [0, 0, 1, 1, 0], [0] * 5])
    path = plot_confusion_matrix(cm, tmp_path / "cm.png")
    assert path.stat().st_size > 0

    img = np.full((32, 32, 3), 100, np.uint8)
    np.testing.assert_array_equal(overlay_cam(img, np.zeros((32, 32))), img)
    assert overlay_cam(img, np.ones((32, 32))).dtype == np.uint8
    out = plot_gradcam_gallery([img, img], [np.zeros((32, 32))] * 2, ["a", "b"], tmp_path / "g.png")
    assert out.stat().st_size > 0
    with pytest.raises(ValueError):
        plot_gradcam_gallery([], [], [], tmp_path / "empty.png")


@pytest.fixture
def checkpoint(fake_data, tmp_path):
    cfg = TrainConfig(
        pretrained=False, image_size=64, batch_size=2, epochs=1, max_steps_per_epoch=2,
        num_workers=0,
    )  # fmt: skip
    train(cfg, fake_data, tmp_path / "run", tmp_path / "cache", fake_data / "splits.csv")
    return tmp_path / "run" / "best.pt"


def test_evaluate_test_end_to_end(fake_data, checkpoint, tmp_path):
    # The Phase 4 (v1) path: a checkpoint without a registered decoding uses its saved
    # thresholds. Phase 7 checkpoints are covered in test_eval_corn.py.
    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=True)
    ckpt.pop("decoding")
    torch.save(ckpt, checkpoint)
    out = tmp_path / "eval"
    kw = {"splits_csv": fake_data / "splits.csv", "n_boot": 50, "num_workers": 0}
    metrics = evaluate_test(checkpoint, fake_data, out, tmp_path / "cache", **kw)

    assert metrics["split"] == "test" and metrics["n"] == 10
    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=True)
    assert metrics["thresholds"] == pytest.approx(ckpt["thresholds"])  # saved, not re-tuned
    assert metrics["val_check"]["qwk_training_decoding"] == pytest.approx(ckpt["val_qwk"])
    assert metrics["decoding"]["mode"] == "saved" and metrics["checkpoint"]["loss"] == "mse"
    assert metrics["checkpoint"]["sha256"] == hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    assert np.asarray(metrics["confusion_matrix"]).sum() == 10
    assert json.loads((out / "metrics.json").read_text()) == metrics
    assert len(pd.read_csv(out / "predictions.csv")) == 10
    assert (out / "confusion_matrix.png").exists()
    n_cases = metrics["gradcam"]["n_correct"] + metrics["gradcam"]["n_wrong"]
    assert n_cases == len(pd.read_csv(out / "gallery.csv")) > 0
    for kind in ("correct", "wrong"):
        assert (out / f"gradcam_{kind}.png").exists() == (metrics["gradcam"][f"n_{kind}"] > 0)

    with pytest.raises(FileExistsError):  # the test split is evaluated once
        evaluate_test(checkpoint, fake_data, out, tmp_path / "cache", **kw)


def test_val_check_failure_stops_before_test(fake_data, checkpoint, tmp_path):
    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=True)
    ckpt["val_qwk"] = ckpt["val_qwk"] + 0.5
    torch.save(ckpt, checkpoint)
    out = tmp_path / "eval"
    with pytest.raises(RuntimeError, match="Test split was not read"):
        evaluate_test(
            checkpoint, fake_data, out, tmp_path / "cache",
            splits_csv=fake_data / "splits.csv", n_boot=10, num_workers=0,
        )  # fmt: skip
    assert not (out / "predictions.csv").exists()
