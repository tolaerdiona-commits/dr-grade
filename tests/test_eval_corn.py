"""CORN support in the evaluation path: decoding, Grad-CAM, evaluate_test, Predictor and
the external (IDRiD) pipeline. Synthetic images and tiny random-init models only.
"""

import hashlib
import json

import cv2
import numpy as np
import pandas as pd
import pytest
import timm
import torch

from dr_grade.config import TrainConfig
from dr_grade.evaluate import evaluate_test
from dr_grade.external import evaluate_external, write_images
from dr_grade.gradcam import default_cam_layer, grad_cam, grad_cam_with_output
from dr_grade.heads import (
    REGISTERED_DECODING,
    CornHead,
    RegressionHead,
    corn_cumprobs,
    corn_expected_grade,
    corn_grades,
    make_decoder,
    resolve_decoding,
)
from dr_grade.inference import Predictor
from dr_grade.metrics import DEFAULT_THRESHOLDS, apply_thresholds
from dr_grade.preprocess import load_image, preprocess
from dr_grade.train import train

SAVED = [0.7, 1.4, 2.3, 3.3]


# --- make_decoder -----------------------------------------------------------------------


def test_make_decoder_rules():
    for decoding in ("saved", "fixed"):
        assert isinstance(make_decoder("corn", None, decoding), CornHead)
    saved = make_decoder("mse", SAVED, "saved")
    assert isinstance(saved, RegressionHead) and saved.thresholds == SAVED
    assert make_decoder("mse", SAVED, "fixed").thresholds == list(DEFAULT_THRESHOLDS)
    assert make_decoder("smooth_l1", None, "fixed").thresholds == list(DEFAULT_THRESHOLDS)
    with pytest.raises(ValueError, match="saved thresholds"):
        make_decoder("mse", None, "saved")
    with pytest.raises(ValueError, match="decoding"):
        make_decoder("mse", SAVED, "tuned")
    with pytest.raises(ValueError, match="sorted"):
        make_decoder("mse", [1.0, 0.5, 2.5, 3.5], "saved")


def test_resolve_decoding():
    assert REGISTERED_DECODING == "fixed"
    assert resolve_decoding(None) == "saved"  # v1 weights: their val-tuned thresholds
    assert resolve_decoding("fixed") == "fixed"  # Phase 7 weights: automatic
    assert resolve_decoding(None, "fixed") == "fixed"  # v1 may be re-decoded explicitly
    assert resolve_decoding("fixed", "fixed") == "fixed"
    with pytest.raises(ValueError, match="registered for decoding='fixed'"):
        resolve_decoding("fixed", "saved")
    with pytest.raises(ValueError, match="decoding"):
        resolve_decoding("tuned")
    with pytest.raises(ValueError, match="decoding"):
        resolve_decoding(None, "tuned")


def test_saved_thresholds_decode_like_apply_thresholds():
    head = make_decoder("mse", SAVED, "saved")
    scores = torch.linspace(-1, 5, 61)[:, None]
    expected = apply_thresholds(scores[:, 0].numpy(), SAVED)
    assert head.grades(scores).tolist() == expected.tolist()


# --- Grad-CAM ---------------------------------------------------------------------------


def test_grad_cam_corn_targets_expected_grade():
    torch.manual_seed(0)
    model = timm.create_model("efficientnet_b0", pretrained=False, num_classes=4).eval()
    _, layer = default_cam_layer(model)
    x = torch.randn(1, 3, 64, 64)
    cam, score, out = grad_cam_with_output(model, layer, x, score_fn=corn_expected_grade)
    with torch.no_grad():
        ref = model(x)
    assert torch.allclose(out, ref, atol=1e-5)
    assert score == pytest.approx(corn_expected_grade(ref).item(), abs=1e-5)
    assert cam.shape == (64, 64) and cam.min() >= 0 and cam.max() <= 1
    assert grad_cam(model, layer, x, score_fn=corn_expected_grade)[1] == pytest.approx(score)
    with pytest.raises(RuntimeError):  # 4 outputs without a score_fn: not a scalar target
        grad_cam(model, layer, x, score_fn=lambda o: o)


# --- evaluate_test (fake APTOS layout; its "test" split is synthetic) -------------------


def tiny_train(fake_data, tmp_path, loss):
    cfg = TrainConfig(
        pretrained=False, image_size=64, batch_size=2, epochs=1, max_steps_per_epoch=2,
        num_workers=0, loss=loss,
    )  # fmt: skip
    run = tmp_path / f"run_{loss}"
    train(cfg, fake_data, run, tmp_path / "cache", fake_data / "splits.csv")
    return run / "best.pt"


def cached_outputs(checkpoint, ids, cache_dir):
    """Forward pass on the cached test images, outside the evaluation code."""
    predictor = Predictor.from_checkpoint(checkpoint)
    xs = []
    for id_code in ids:
        img = load_image(cache_dir / f"{id_code}.png")
        xs.append(((img.astype(np.float32) - predictor.mean) / predictor.std).transpose(2, 0, 1))
    with torch.no_grad():
        return predictor.model(torch.from_numpy(np.stack(xs)))


@pytest.mark.parametrize("decoding", [None, "fixed"])
def test_evaluate_test_corn(fake_data, tmp_path, decoding):
    ckpt_path = tiny_train(fake_data, tmp_path, "corn")
    out = tmp_path / "eval"
    m = evaluate_test(
        ckpt_path, fake_data, out, tmp_path / "cache", splits_csv=fake_data / "splits.csv",
        n_boot=20, num_workers=0, decoding=decoding,
    )  # fmt: skip
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    # Same decoding as training: re-scored val reproduces the checkpoint's val QWK.
    assert m["val_check"]["qwk_training_decoding"] == pytest.approx(ckpt["val_qwk"], abs=1e-9)
    assert m["val_check"]["qwk_reported_decoding"] == m["val_check"]["qwk_training_decoding"]
    assert m["val_check"]["expected_qwk_reported"] is None
    assert m["thresholds"] is None and "CORN count rule" in m["decoding"]["rule"]
    assert m["checkpoint"]["loss"] == "corn"

    pred = pd.read_csv(out / "predictions.csv")
    ref = cached_outputs(ckpt_path, pred.id_code, tmp_path / "cache" / "64")
    assert pred.pred.tolist() == corn_grades(ref).tolist()
    np.testing.assert_allclose(pred.score, corn_expected_grade(ref).numpy(), atol=1e-3)
    json.loads((out / "metrics.json").read_text(), parse_constant=pytest.fail)  # strict JSON
    assert len(pd.read_csv(out / "gallery.csv")) > 0


def phase7_mse_checkpoint(fake_data, tmp_path):
    """A Phase 7 MSE checkpoint whose saved (val-tuned) thresholds differ from the defaults,
    so using them by mistake would change the grades."""
    ckpt_path = tiny_train(fake_data, tmp_path, "mse")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    assert ckpt["decoding"] == "fixed"  # written by training
    ckpt["thresholds"] = SAVED
    torch.save(ckpt, ckpt_path)
    return ckpt_path


def test_training_registers_fixed_decoding(fake_data, tmp_path):
    for loss in ("mse", "corn"):
        ckpt_path = tiny_train(fake_data, tmp_path, loss)
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        assert ckpt["decoding"] == REGISTERED_DECODING
        summary = json.loads((ckpt_path.parent / "summary.json").read_text())
        assert summary["decoding"] == REGISTERED_DECODING


def test_phase7_mse_refuses_saved_thresholds_before_reading_data(fake_data, tmp_path):
    ckpt_path = phase7_mse_checkpoint(fake_data, tmp_path)
    out = tmp_path / "eval"
    with pytest.raises(ValueError, match="registered for decoding='fixed'"):
        evaluate_test(
            ckpt_path, fake_data, out, tmp_path / "cache", splits_csv=fake_data / "splits.csv",
            n_boot=20, num_workers=0, decoding="saved",
        )  # fmt: skip
    assert not (out / "predictions.csv").exists()
    assert not (tmp_path / "cache" / "64" / "img013.png").exists()  # no test image cached
    with pytest.raises(ValueError, match="registered"):
        Predictor.from_checkpoint(ckpt_path, decoding="saved")


@pytest.mark.parametrize("decoding", [None, "fixed"])
def test_evaluate_test_regression_fixed_decoding(fake_data, tmp_path, decoding):
    ckpt_path = phase7_mse_checkpoint(fake_data, tmp_path)
    out = tmp_path / "eval"
    m = evaluate_test(
        ckpt_path, fake_data, out, tmp_path / "cache", splits_csv=fake_data / "splits.csv",
        n_boot=20, num_workers=0, decoding=decoding,
    )  # fmt: skip
    # Automatic: the Phase 7 rule, not the saved SAVED thresholds.
    assert m["thresholds"] == list(DEFAULT_THRESHOLDS) and m["decoding"]["mode"] == "fixed"
    assert m["val_check"]["expected_qwk_reported"] is None  # tuned QWK doesn't apply
    pred = pd.read_csv(out / "predictions.csv")
    ref = cached_outputs(ckpt_path, pred.id_code, tmp_path / "cache" / "64")[:, 0].numpy()
    assert pred.pred.tolist() == apply_thresholds(ref, DEFAULT_THRESHOLDS).tolist()


# --- Predictor --------------------------------------------------------------------------


def fundus(seed=0, h=90, w=120):
    rng = np.random.default_rng(seed)
    img = np.zeros((h, w, 3), np.uint8)
    cv2.circle(img, (w // 2, h // 2), min(h, w) // 2 - 4, (200, 90, 40), thickness=-1)
    return np.clip(img + rng.integers(0, 60, img.shape), 0, 255).astype(np.uint8)


@pytest.fixture
def corn_checkpoint(tmp_path):
    """Random CORN model whose grades depend on the image.

    A freshly initialised EfficientNet gives nearly the same output for every image
    (pooled features ~1e-5), so a consistency check would pass trivially. Calibrating
    the BatchNorm statistics on a few synthetic photos gives input-dependent features;
    a scaled-down classifier with spread biases then yields several grades.
    """
    torch.manual_seed(1)
    cfg = TrainConfig(pretrained=False, image_size=64, loss="corn")
    model = timm.create_model(cfg.model_name, pretrained=False, num_classes=4)
    mean = np.asarray(model.pretrained_cfg["mean"], np.float32) * 255
    std = np.asarray(model.pretrained_cfg["std"], np.float32) * 255
    calib = [preprocess(fundus(s), size=64).astype(np.float32) for s in range(100, 116)]
    x = torch.from_numpy(np.stack([((im - mean) / std).transpose(2, 0, 1) for im in calib]))
    for module in model.modules():
        if isinstance(module, torch.nn.BatchNorm2d):
            module.momentum = None  # cumulative average over the calibration batch
            module.reset_running_stats()
    with torch.no_grad():
        model.train()(x)
        model.eval()
        model.classifier.weight.mul_(0.1)
        model.classifier.bias.copy_(torch.tensor([1.5, 0.5, -0.5, -1.5]))
    path = tmp_path / "corn.pt"
    torch.save(
        {"model": model.state_dict(), "config": cfg.to_dict(), "epoch": 1, "val_qwk": 0.5,
         "thresholds": None},
        path,
    )  # fmt: skip
    return path


def test_predictor_corn(corn_checkpoint, tmp_path):
    p = Predictor.from_checkpoint(corn_checkpoint)
    assert p.loss == "corn" and p.thresholds is None and isinstance(p.head, CornHead)
    grades = set()
    for seed in range(6):
        img = fundus(seed)
        r = p.predict(img)
        grades.add(r.grade)
        x = (r.image.astype(np.float32) - p.mean) / p.std
        with torch.no_grad():
            out = p.model(torch.from_numpy(x.transpose(2, 0, 1).copy())[None])
        assert r.grade == int(corn_grades(out)[0])
        assert r.score == pytest.approx(corn_expected_grade(out).item(), abs=1e-5)
    assert len(grades) > 1  # not trivially one grade for every image

    # Round trip through the HF export keeps the head and the predictions.
    q = Predictor.from_pretrained(p.save_pretrained(tmp_path / "hf"))
    assert q.config["loss"] == "corn" and q.config["thresholds"] is None
    assert q.predict(fundus(0)).grade == p.predict(fundus(0)).grade
    # A grid-era checkpoint has no decoding marker; CORN's count rule is registered.
    assert p.decoding == "fixed" and q.config["decoding"] == "fixed"


@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_onnx_corn_matches_pytorch(corn_checkpoint, tmp_path, seed):
    """The CORN ONNX graph: expected grade, P(grade > k) and the closed-form Grad-CAM
    equal PyTorch (backward-pass Grad-CAM on the expected grade)."""
    import onnxruntime as ort

    p = Predictor.from_checkpoint(corn_checkpoint)
    path = p.export_onnx(tmp_path / "model.onnx")
    session = ort.InferenceSession(str(path))
    assert [o.name for o in session.get_outputs()] == ["score", "cam", "cumprobs"]
    r = p.predict(fundus(seed))
    score, cam, cumprobs = session.run(
        None, {"image": r.image.astype(np.float32).transpose(2, 0, 1)[None]}
    )
    x = (r.image.astype(np.float32) - p.mean) / p.std
    with torch.no_grad():
        out = p.model(torch.from_numpy(x.transpose(2, 0, 1).copy())[None])
    assert np.abs(cumprobs - corn_cumprobs(out).numpy()).max() < 1e-5
    assert float(score[0]) == pytest.approx(r.score, abs=1e-5)
    assert int((cumprobs[0] > 0.5).sum()) == r.grade
    assert np.abs(cam[0] - r.cam).max() < 1e-4


def test_predictor_rejects_mismatched_head(tmp_path):
    model = timm.create_model("efficientnet_b0", pretrained=False, num_classes=1)
    config = {"model_name": "efficientnet_b0", "drop_rate": 0.2, "loss": "corn",
              "image_size": 64, "ben_graham": False, "thresholds": None,
              "mean": [0.5] * 3, "std": [0.25] * 3}  # fmt: skip
    with pytest.raises(ValueError, match="outputs"):
        Predictor(model, config)


def test_predictor_phase7_mse_round_trip(fake_data, tmp_path):
    # The registered rule travels into the HF export's config.json and back.
    ckpt_path = phase7_mse_checkpoint(fake_data, tmp_path)
    p = Predictor.from_checkpoint(ckpt_path)
    assert p.decoding == "fixed" and p.thresholds == list(DEFAULT_THRESHOLDS)
    d = p.save_pretrained(tmp_path / "hf")
    assert json.loads((d / "config.json").read_text())["decoding"] == "fixed"
    q = Predictor.from_pretrained(d)
    assert q.decoding == "fixed" and q.thresholds == list(DEFAULT_THRESHOLDS)
    with pytest.raises(ValueError, match="registered"):
        Predictor.from_pretrained(d, decoding="saved")


def test_predictor_v1_config_and_fixed_decoding(tmp_path):
    # A v1-style config.json has no "loss" key: regression with its saved thresholds.
    model = timm.create_model("efficientnet_b0", pretrained=False, num_classes=1)
    config = {"model_name": "efficientnet_b0", "drop_rate": 0.2, "image_size": 64,
              "ben_graham": False, "thresholds": SAVED,
              "mean": list(model.pretrained_cfg["mean"]),
              "std": list(model.pretrained_cfg["std"])}  # fmt: skip
    d = Predictor(model, config).save_pretrained(tmp_path / "v1")
    assert Predictor.from_pretrained(d).thresholds == SAVED
    assert Predictor.from_pretrained(d).decoding == "saved"
    assert "decoding" not in json.loads((d / "config.json").read_text())
    assert Predictor.from_pretrained(d, decoding="fixed").thresholds == list(DEFAULT_THRESHOLDS)


# --- External (IDRiD-style) pipeline ----------------------------------------------------


def idrid_like(tmp_path):
    records = []
    for k in range(10):
        ok, buf = cv2.imencode(".jpg", cv2.cvtColor(fundus(k), cv2.COLOR_RGB2BGR))
        records.append(("test", f"IDRiD_{k:03d}.jpg", buf.tobytes(), k % 5))
    return write_images(records, tmp_path / "images")


def test_evaluate_external_phase7_mse_defaults_to_fixed(fake_data, tmp_path):
    ckpt_path = phase7_mse_checkpoint(fake_data, tmp_path)
    labels = idrid_like(tmp_path)
    m = evaluate_external(
        ckpt_path, labels, tmp_path / "images", tmp_path / "out", tmp_path / "ext_cache",
        n_boot=20, num_workers=0,
    )  # fmt: skip
    assert m["decoding"]["mode"] == "fixed" and m["thresholds"] == list(DEFAULT_THRESHOLDS)
    assert m["model"]["sha256"] == hashlib.sha256(ckpt_path.read_bytes()).hexdigest()
    with pytest.raises(ValueError, match="registered"):
        evaluate_external(
            ckpt_path, labels, tmp_path / "images", tmp_path / "out2", tmp_path / "ext_cache",
            n_boot=20, num_workers=0, decoding="saved",
        )  # fmt: skip


def test_grid_era_corn_checkpoint_with_explicit_fixed(fake_data, tmp_path):
    """The Phase 7 grid ran before checkpoints recorded a decoding: no "decoding" key.
    The one-time reads pass --decoding fixed; CORN still uses its count rule."""
    ckpt_path = tiny_train(fake_data, tmp_path, "corn")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    ckpt.pop("decoding")
    torch.save(ckpt, ckpt_path)
    m = evaluate_test(
        ckpt_path, fake_data, tmp_path / "eval", tmp_path / "cache",
        splits_csv=fake_data / "splits.csv", n_boot=20, num_workers=0, decoding="fixed",
    )  # fmt: skip
    assert m["decoding"]["mode"] == "fixed" and "CORN count rule" in m["decoding"]["rule"]
    assert m["val_check"]["qwk_training_decoding"] == pytest.approx(ckpt["val_qwk"], abs=1e-9)


def test_evaluate_external_corn_matches_predictor(corn_checkpoint, tmp_path):
    labels = idrid_like(tmp_path)
    m = evaluate_external(
        corn_checkpoint, labels, tmp_path / "images", tmp_path / "out", tmp_path / "cache",
        n_boot=20, num_workers=0, decoding="fixed",
    )  # fmt: skip
    assert m["thresholds"] is None and m["model"]["loss"] == "corn"
    assert m["decoding"] == {
        "loss": "corn",
        "mode": "fixed",
        "rule": "CORN count rule: grade = number of k with P(grade > k) > 0.5",
    }
    pred = pd.read_csv(tmp_path / "out" / "predictions.csv")
    p = Predictor.from_checkpoint(corn_checkpoint)
    single = [p.predict(load_image(tmp_path / "images" / f"{i}.jpg")) for i in pred.id_code]
    assert pred.pred.tolist() == [r.grade for r in single]  # batch path == single image
    np.testing.assert_allclose(pred.score, [r.score for r in single], atol=1e-3)
    assert len(set(pred.pred)) > 1  # the check is not trivially passing on one grade
