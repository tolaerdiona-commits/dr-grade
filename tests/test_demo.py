"""Inference, HF export/staging and a smoke test of the Space app.

Randomly initialised EfficientNet-B0 at 64 px and synthetic images only: no weight
download, no network, no real data.
"""

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import cv2
import gradio as gr
import numpy as np
import pytest
import timm
import torch
from gradio_client import Client, handle_file

from dr_grade.config import TrainConfig
from dr_grade.demo import EXAMPLES, build_demo, make_handler
from dr_grade.hub import SPACE_MODULES, stage_model, stage_space
from dr_grade.inference import CONFIG_FILE, WEIGHTS_FILE, Predictor, export_pretrained

ROOT = Path(__file__).resolve().parents[1]
THRESHOLDS = [0.7, 1.5, 2.3, 3.4]


def fundus(h=90, w=120, seed=0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    img = np.zeros((h, w, 3), np.uint8)
    cv2.circle(img, (w // 2, h // 2), min(h, w) // 2 - 4, (200, 90, 40), thickness=-1)
    return np.clip(img + rng.integers(0, 30, img.shape), 0, 255).astype(np.uint8)


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory) -> Path:
    """A checkpoint in the Phase 3 `best.pt` format, random weights, 64 px input."""
    torch.manual_seed(0)
    cfg = TrainConfig(pretrained=False, image_size=64)
    model = timm.create_model(cfg.model_name, pretrained=False, num_classes=1)
    path = tmp_path_factory.mktemp("ckpt") / "best.pt"
    torch.save(
        {
            "model": model.state_dict(),
            "config": cfg.to_dict(),
            "epoch": 3,
            "val_qwk": 0.5,
            "thresholds": THRESHOLDS,
            "val_qwk_tuned": 0.6,
        },
        path,
    )
    return path


@pytest.fixture(scope="module")
def model_dir(checkpoint, tmp_path_factory) -> Path:
    return export_pretrained(checkpoint, tmp_path_factory.mktemp("export"))


def test_export_round_trip(checkpoint, model_dir):
    assert (model_dir / WEIGHTS_FILE).is_file()
    config = json.loads((model_dir / CONFIG_FILE).read_text())
    assert config["image_size"] == 64 and config["thresholds"] == THRESHOLDS
    assert config["model_name"] == "efficientnet_b0" and len(config["mean"]) == 3
    img = fundus()
    a = Predictor.from_checkpoint(checkpoint).predict(img)
    b = Predictor.from_pretrained(model_dir).predict(img)
    assert a.score == pytest.approx(b.score, abs=1e-5)
    assert a.grade == b.grade


def test_predict_outputs(model_dir):
    pred = Predictor.from_pretrained(model_dir).predict(fundus())
    assert 0 <= pred.grade <= 4
    assert pred.grade == int(np.digitize(pred.score, THRESHOLDS))
    assert pred.image.shape == pred.overlay.shape == (64, 64, 3)
    assert pred.overlay.dtype == np.uint8
    assert pred.cam.shape == (64, 64)
    assert 0.0 <= pred.cam.min() <= pred.cam.max() <= 1.0


def test_predict_accepts_gray_rgba_and_float(model_dir):
    predictor = Predictor.from_pretrained(model_dir)
    img = fundus()
    rgba = np.concatenate([img, np.full(img.shape[:2] + (1,), 255, np.uint8)], axis=2)
    base = predictor.predict(img).score
    assert predictor.predict(rgba).score == pytest.approx(base, abs=1e-5)
    assert predictor.predict(img.astype(np.float32) / 255).score == pytest.approx(base, abs=0.05)
    assert predictor.predict(img[..., 0]).overlay.shape == (64, 64, 3)


def test_predict_rejects_bad_input(model_dir):
    predictor = Predictor.from_pretrained(model_dir)
    with pytest.raises(ValueError, match="too small"):
        predictor.predict(fundus(10, 10))
    with pytest.raises(ValueError, match="RGB"):
        predictor.predict(np.zeros((64, 64, 2), np.uint8))


def test_handler_errors_are_shown_in_the_ui(model_dir):
    handler = make_handler(Predictor.from_pretrained(model_dir))
    with pytest.raises(gr.Error):
        handler(None)
    with pytest.raises(gr.Error, match="too small"):
        handler(fundus(10, 10))
    label, score, overlay = handler(fundus())
    assert label[0] in "01234" and isinstance(score, float) and overlay.shape == (64, 64, 3)


def test_examples_are_cited_and_optional(model_dir, tmp_path):
    for ex in EXAMPLES:
        assert ex.license and ex.author and ex.source.startswith("https://commons.wikimedia")
        assert "aptos" not in (ex.url + ex.source).lower()
    # Missing example files are skipped, so the demo also builds without them.
    assert isinstance(build_demo(Predictor.from_pretrained(model_dir), tmp_path), gr.Blocks)


def test_stage_model(checkpoint, tmp_path):
    out = stage_model(checkpoint, tmp_path / "model")
    assert sorted(p.name for p in out.iterdir()) == ["README.md", CONFIG_FILE, WEIGHTS_FILE]
    config = json.loads((out / CONFIG_FILE).read_text())
    assert config["test_metrics"]["qwk"] == pytest.approx(0.8716, abs=1e-4)
    assert "Not for clinical use" in (out / "README.md").read_text()
    assert "license: cc-by-nc-4.0" in (out / "README.md").read_text()


def test_stage_space(model_dir, tmp_path):
    out = stage_space(tmp_path / "space", download_examples=False)
    assert {p.stem for p in (out / "dr_grade").glob("*.py")} == set(SPACE_MODULES)
    reqs = (out / "requirements.txt").read_text()
    assert "--extra-index-url https://download.pytorch.org/whl/cpu" in reqs
    assert "+cpu" in next(line for line in reqs.splitlines() if line.startswith("torch=="))
    assert "gradio" not in reqs  # installed by Spaces from sdk_version
    card = (out / "README.md").read_text()
    assert "GRADIO_VERSION" not in card and "sdk: gradio" in card
    # The copied modules are enough to build the app (nothing else from the package).
    code = (
        "import sys; sys.path.insert(0, sys.argv[1]); import dr_grade.demo as d; "
        "assert d.__file__.startswith(sys.argv[1]), d.__file__; "
        "from dr_grade.inference import Predictor; "
        "d.build_demo(Predictor.from_pretrained(sys.argv[2]))"
    )
    subprocess.run([sys.executable, "-c", code, str(out), str(model_dir)], check=True)


def test_space_app_smoke(model_dir, tmp_path, monkeypatch):
    """Launch the real Space entry point and grade a synthetic photo over HTTP."""
    monkeypatch.setenv("DR_GRADE_MODEL_DIR", str(model_dir))
    spec = importlib.util.spec_from_file_location("space_app", ROOT / "hf/space/app.py")
    app = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(app)  # loads weights from DR_GRADE_MODEL_DIR, no download

    photo = tmp_path / "photo.png"
    cv2.imwrite(str(photo), fundus()[..., ::-1])
    app.demo.launch(prevent_thread_lock=True, quiet=True, server_name="127.0.0.1")
    try:
        client = Client(app.demo.local_url, verbose=False)
        label, score, overlay = client.predict(handle_file(str(photo)), api_name="/grade")
    finally:
        app.demo.close()
    grade = int(label.split(" ")[0])
    assert 0 <= grade <= 4 and grade == int(np.digitize(score, THRESHOLDS))
    assert cv2.imread(overlay).shape == (64, 64, 3)
