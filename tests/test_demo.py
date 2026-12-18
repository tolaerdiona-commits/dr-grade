"""Inference, HF export, the browser port and a smoke test of the static Space.

Randomly initialised EfficientNet-B0 at 64 px and synthetic images only: no weight
download, no real data. Needs Node.js (JS parity test) and headless Chromium
(`playwright install chromium-headless-shell`) and network access to jsDelivr for
onnxruntime-web.
"""

import functools
import http.server
import json
import shutil
import subprocess
import threading
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
import pytest
import timm
import torch

from dr_grade.config import TrainConfig
from dr_grade.hub import SPACE_FILES, stage_model, stage_space
from dr_grade.inference import CONFIG_FILE, ONNX_FILE, WEIGHTS_FILE, Predictor
from dr_grade.preprocess import preprocess

ROOT = Path(__file__).resolve().parents[1]
THRESHOLDS = [0.7, 1.5, 2.3, 3.4]
SIZE = 64


def fundus(h=90, w=120, seed=0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    img = np.zeros((h, w, 3), np.uint8)
    cv2.circle(img, (w // 2, h // 2), min(h, w) // 2 - 4, (200, 90, 40), thickness=-1)
    return np.clip(img + rng.integers(0, 60, img.shape), 0, 255).astype(np.uint8)


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory) -> Path:
    """A checkpoint in the Phase 3 `best.pt` format, random weights, 64 px input."""
    torch.manual_seed(0)
    cfg = TrainConfig(pretrained=False, image_size=SIZE)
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
    """The staged model repo: safetensors + config + ONNX + model card."""
    return stage_model(checkpoint, tmp_path_factory.mktemp("hf") / "model")


@pytest.fixture(scope="module")
def predictor(model_dir) -> Predictor:
    return Predictor.from_pretrained(model_dir)


@pytest.fixture(scope="module")
def corn_model_dir(tmp_path_factory) -> Path:
    """A staged CORN model (Phase 7 v2 format: 4 outputs, no thresholds, no marker)."""
    torch.manual_seed(0)
    cfg = TrainConfig(pretrained=False, image_size=SIZE, loss="corn")
    model = timm.create_model(cfg.model_name, pretrained=False, num_classes=4)
    with torch.no_grad():  # spread the grades over the scale on synthetic photos
        model.classifier.weight.mul_(0.1)
        model.classifier.bias.copy_(torch.tensor([1.5, 0.5, -0.5, -1.5]))
    path = tmp_path_factory.mktemp("corn_ckpt") / "best.pt"
    ckpt = {"model": model.state_dict(), "config": cfg.to_dict(), "epoch": 8, "val_qwk": 0.5}
    torch.save({**ckpt, "thresholds": None}, path)
    return stage_model(path, tmp_path_factory.mktemp("hf_corn") / "model")


# --- Python inference and export --------------------------------------------------------


def test_stage_model(model_dir):
    names = sorted(p.name for p in model_dir.iterdir())
    assert names == ["README.md", CONFIG_FILE, ONNX_FILE, WEIGHTS_FILE]
    config = json.loads((model_dir / CONFIG_FILE).read_text())
    assert config["image_size"] == SIZE and config["thresholds"] == THRESHOLDS
    # default metrics file: docs/metrics_test_v2.json (the published v2)
    assert config["test_metrics"]["qwk"] == pytest.approx(0.8917, abs=1e-4)
    card = (model_dir / "README.md").read_text()
    assert "Not for clinical use" in card and "license: cc-by-nc-4.0" in card


def test_safetensors_matches_checkpoint(checkpoint, predictor):
    img = fundus()
    a = Predictor.from_checkpoint(checkpoint).predict(img)
    b = predictor.predict(img)
    assert a.score == pytest.approx(b.score, abs=1e-5) and a.grade == b.grade


def test_predict_outputs(predictor):
    pred = predictor.predict(fundus())
    assert 0 <= pred.grade <= 4
    assert pred.grade == int(np.digitize(pred.score, THRESHOLDS))
    assert pred.image.shape == pred.overlay.shape == (SIZE, SIZE, 3)
    assert pred.cam.shape == (SIZE, SIZE)
    assert 0.0 <= pred.cam.min() <= pred.cam.max() <= 1.0


def test_predict_accepts_gray_rgba_and_float(predictor):
    img = fundus()
    rgba = np.concatenate([img, np.full(img.shape[:2] + (1,), 255, np.uint8)], axis=2)
    base = predictor.predict(img).score
    assert predictor.predict(rgba).score == pytest.approx(base, abs=1e-5)
    assert predictor.predict(img.astype(np.float32) / 255).score == pytest.approx(base, abs=0.05)
    assert predictor.predict(img[..., 0]).overlay.shape == (SIZE, SIZE, 3)


def test_predict_rejects_bad_input(predictor):
    with pytest.raises(ValueError, match="too small"):
        predictor.predict(fundus(10, 10))
    with pytest.raises(ValueError, match="RGB"):
        predictor.predict(np.zeros((SIZE, SIZE, 2), np.uint8))


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_onnx_matches_pytorch_grad_cam(model_dir, predictor, seed):
    """The forward-only CAM in the ONNX graph equals Grad-CAM for this architecture."""
    img = fundus(seed=seed)
    pred = predictor.predict(img)
    x = preprocess(img, SIZE).astype(np.float32).transpose(2, 0, 1)[None]
    session = ort.InferenceSession(str(model_dir / ONNX_FILE))
    score, cam = session.run(["score", "cam"], {"image": x})
    assert float(score[0]) == pytest.approx(pred.score, abs=1e-4)
    assert np.abs(cam[0] - pred.cam).max() < 1e-4


# --- Browser port -----------------------------------------------------------------------


@pytest.mark.parametrize(
    ("h", "w", "size"),
    [(90, 120, 64), (300, 451, 128), (655, 1000, 512), (857, 1009, 512), (40, 50, 64)],
)
def test_js_preprocess_matches_python(tmp_path, h, w, size):
    """preprocess.js (crop, pad, area/cubic resize) reproduces the OpenCV pipeline."""
    img = fundus(h, w)
    img[:3] = 0  # black border rows to crop
    (tmp_path / "in.rgb").write_bytes(img.tobytes())
    subprocess.run(
        [
            "node", str(ROOT / "tests/js/preprocess_runner.mjs"),
            str(ROOT / "hf/space/preprocess.js"), str(tmp_path / "in.rgb"),
            str(w), str(h), str(size), str(tmp_path / "out.rgb"),
        ],
        check=True,
    )  # fmt: skip
    js = np.frombuffer((tmp_path / "out.rgb").read_bytes(), np.uint8).reshape(size, size, 3)
    diff = np.abs(js.astype(int) - preprocess(img, size).astype(int))
    assert diff.max() <= 1 and (diff > 0).mean() < 1e-3


def test_stage_space(tmp_path):
    out = stage_space(tmp_path / "space", download_examples=False)
    assert sorted(p.name for p in out.iterdir()) == sorted(SPACE_FILES)
    card = (out / "README.md").read_text()
    assert "sdk: static" in card and "Not for clinical use" in card
    assert "Not for clinical use" in (out / "index.html").read_text()
    for ex in json.loads((out / "examples.json").read_text()):
        assert ex["license"] and ex["author"]
        assert ex["source"].startswith("https://commons.wikimedia.org/wiki/File:")
        assert "aptos" not in (ex["url"] + ex["source"]).lower()


@pytest.fixture(params=["mse", "corn"])
def site(request, tmp_path):
    """Staged Space + a tiny model (regression or CORN) under /model/ + one synthetic
    example, served locally. Yields the URL, the example and the model's Predictor."""
    model_dir = request.getfixturevalue("model_dir" if request.param == "mse" else "corn_model_dir")
    root = stage_space(tmp_path / "site", download_examples=False)
    shutil.copytree(model_dir, root / "model")
    (root / "examples").mkdir()
    example = json.loads((root / "examples.json").read_text())[1]
    cv2.imwrite(str(root / "examples" / example["file"]), fundus(seed=7)[..., ::-1])
    handler = functools.partial(QuietHandler, directory=str(root))
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}", example, Predictor.from_pretrained(model_dir)
    server.shutdown()


class QuietHandler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *args):
        pass


def test_space_browser_smoke(site, tmp_path):
    """Load the page in headless Chromium, grade an upload and an example."""
    sync_api = pytest.importorskip("playwright.sync_api")
    url, example, predictor = site
    photo = fundus(seed=3)
    cv2.imwrite(str(tmp_path / "photo.png"), photo[..., ::-1])
    errors = []
    with sync_api.sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page()
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.goto(f"{url}/index.html?model=/model/")
        assert "Not for clinical use" in page.locator(".banner").inner_text()
        page.wait_for_selector("body[data-ready=true]", timeout=90_000)

        page.set_input_files("#file", str(tmp_path / "photo.png"))
        page.wait_for_selector("#result[data-state=done]", timeout=30_000)
        score = float(page.get_attribute("#result", "data-score"))
        grade = int(page.get_attribute("#result", "data-grade"))
        label = page.inner_text("#grade")
        overlay_sum = page.evaluate(
            "() => { const c = document.getElementById('overlay');"
            " return c.getContext('2d').getImageData(0, 0, c.width, c.height)"
            ".data.reduce((a, b) => a + b, 0); }"
        )

        # The example button whose photo exists is shown; the missing ones are dropped.
        button = page.locator("#examples button", has_text=example["title"])
        button.click()
        page.wait_for_function(
            "t => document.getElementById('status').textContent.startsWith('Graded ' + t)",
            arg=example["title"],
            timeout=30_000,
        )
        n_buttons = page.locator("#examples button").count()
        credits = page.inner_text("#credits")
        browser.close()

    assert not errors, errors
    # Browser pipeline (JS preprocessing + ONNX in wasm) matches PyTorch Grad-CAM inference.
    expected = predictor.predict(photo)
    assert score == pytest.approx(expected.score, abs=1e-3)
    assert grade == expected.grade
    if predictor.loss == "mse":
        assert grade == int(np.digitize(score, THRESHOLDS))
    assert label.startswith(f"{grade} · ")
    assert overlay_sum > 0
    assert n_buttons == 1
    assert example["license"] in credits
