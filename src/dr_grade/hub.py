"""Stage and upload the Hugging Face model repo and the static demo Space.

Staging writes plain folders (default `outputs/hf/model` and `outputs/hf/space`), so
both can be inspected before anything is uploaded:

- model: `model.safetensors` + `config.json` (Python), `model.onnx` (browser demo) and
  `README.md` (model card from hf/model/)
- space: the static page from hf/space/ (index.html, app.js, preprocess.js, style.css,
  examples.json, README.md) and the openly licensed example photos listed in
  examples.json, downloaded here because images are never committed to git.
"""

from __future__ import annotations

import json
import shutil
import urllib.request
from pathlib import Path

from dr_grade.inference import ONNX_FILE, Predictor

ROOT = Path(__file__).resolve().parents[2]
SPACE_FILES = ("index.html", "app.js", "preprocess.js", "style.css", "examples.json", "README.md")
USER_AGENT = "dr-grade-space-deploy/0.1"


def headline_metrics(metrics_json: str | Path) -> dict:
    """Headline test metrics (aggregates only) for the exported config.json."""
    m = json.loads(Path(metrics_json).read_text())
    return {
        "split": m["split"],
        "n": m["n"],
        **{k: round(m[k]["value"], 4) for k in ("qwk", "accuracy")},
        **{
            f"referable_{k}": round(m["referable_dr"][k]["value"], 4)
            for k in ("sensitivity", "specificity")
        },
    }


def _fresh(out_dir: str | Path) -> Path:
    out_dir = Path(out_dir)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)
    return out_dir


def stage_model(
    checkpoint: str | Path,
    out_dir: str | Path,
    model_card: str | Path | None = ROOT / "hf/model/README.md",
    metrics_json: str | Path | None = ROOT / "docs/metrics_test_v2.json",
) -> Path:
    out_dir = _fresh(out_dir)
    predictor = Predictor.from_checkpoint(checkpoint)
    extra = {"test_metrics": headline_metrics(metrics_json)} if metrics_json else None
    predictor.save_pretrained(out_dir, extra)
    predictor.export_onnx(out_dir / ONNX_FILE)
    if model_card:
        shutil.copy(model_card, out_dir / "README.md")
    return out_dir


def stage_space(
    out_dir: str | Path,
    space_dir: str | Path = ROOT / "hf/space",
    download_examples: bool = True,
) -> Path:
    out_dir, space_dir = _fresh(out_dir), Path(space_dir)
    for name in SPACE_FILES:
        shutil.copy(space_dir / name, out_dir / name)
    if download_examples:
        (out_dir / "examples").mkdir()
        for ex in json.loads((space_dir / "examples.json").read_text()):
            req = urllib.request.Request(ex["url"], headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=60) as resp:
                (out_dir / "examples" / ex["file"]).write_bytes(resp.read())
    return out_dir


def upload(folder: str | Path, repo_id: str, repo_type: str, token: str, message: str) -> str:
    """Create the repo if needed (public) and upload `folder`; returns the commit URL."""
    from huggingface_hub import HfApi

    api = HfApi(token=token)
    extra = {"space_sdk": "static"} if repo_type == "space" else {}
    api.create_repo(repo_id, repo_type=repo_type, private=False, exist_ok=True, **extra)
    info = api.upload_folder(
        folder_path=str(folder), repo_id=repo_id, repo_type=repo_type, commit_message=message
    )
    return info.commit_url
