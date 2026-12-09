"""Stage and upload the Hugging Face model repo and the demo Space.

Staging writes plain folders (default `outputs/hf/model` and `outputs/hf/space`), so
both can be inspected before anything is uploaded:

- model: `model.safetensors`, `config.json`, `README.md` (model card from hf/model/)
- space: `app.py`, `README.md` (from hf/space/), the `dr_grade` modules the app needs,
  a pinned CPU-only `requirements.txt` and the openly licensed example photos.
"""

from __future__ import annotations

import json
import shutil
import urllib.request
from importlib.metadata import version
from pathlib import Path

from dr_grade.inference import export_pretrained

ROOT = Path(__file__).resolve().parents[2]
PACKAGE_DIR = Path(__file__).resolve().parent

# Modules imported by the Space app (dr_grade.demo and its imports).
SPACE_MODULES = ("__init__", "demo", "inference", "gradcam", "metrics", "plots", "preprocess")

# Pinned to the versions in uv.lock. torch/torchvision come from the PyTorch CPU index:
# the default Linux wheels pull several GB of CUDA libraries a CPU Space can't use.
# Gradio itself is installed by Spaces from `sdk_version` in the Space README.
SPACE_REQUIREMENTS = (
    "torch",
    "torchvision",
    "timm",
    "numpy",
    "opencv-python-headless",
    "matplotlib",
    "safetensors",
    "huggingface-hub",
)
CPU_INDEX = "https://download.pytorch.org/whl/cpu"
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


def stage_model(
    checkpoint: str | Path,
    out_dir: str | Path,
    model_card: str | Path = ROOT / "hf/model/README.md",
    metrics_json: str | Path | None = ROOT / "docs/metrics_test.json",
) -> Path:
    out_dir = Path(out_dir)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    extra = {"test_metrics": headline_metrics(metrics_json)} if metrics_json else None
    export_pretrained(checkpoint, out_dir, extra)
    shutil.copy(model_card, out_dir / "README.md")
    return out_dir


def space_requirements() -> str:
    lines = [f"--extra-index-url {CPU_INDEX}"]
    lines += [f"{name}=={version(name)}" for name in SPACE_REQUIREMENTS]
    return "\n".join(lines) + "\n"


def stage_space(
    out_dir: str | Path,
    space_dir: str | Path = ROOT / "hf/space",
    download_examples: bool = True,
) -> Path:
    from dr_grade.demo import EXAMPLES

    out_dir, space_dir = Path(out_dir), Path(space_dir)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    (out_dir / "dr_grade").mkdir(parents=True)
    shutil.copy(space_dir / "app.py", out_dir / "app.py")
    card = (space_dir / "README.md").read_text()
    (out_dir / "README.md").write_text(card.replace("GRADIO_VERSION", version("gradio")))
    for name in SPACE_MODULES:
        shutil.copy(PACKAGE_DIR / f"{name}.py", out_dir / "dr_grade" / f"{name}.py")
    (out_dir / "requirements.txt").write_text(space_requirements())
    if download_examples:
        (out_dir / "examples").mkdir()
        for ex in EXAMPLES:
            req = urllib.request.Request(ex.url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=60) as resp:
                (out_dir / "examples" / ex.file).write_bytes(resp.read())
    return out_dir


def upload(folder: str | Path, repo_id: str, repo_type: str, token: str, message: str) -> str:
    """Create the repo if needed (public) and upload `folder`; returns the commit URL."""
    from huggingface_hub import HfApi

    api = HfApi(token=token)
    extra = {"space_sdk": "gradio"} if repo_type == "space" else {}
    api.create_repo(repo_id, repo_type=repo_type, private=False, exist_ok=True, **extra)
    info = api.upload_folder(
        folder_path=str(folder), repo_id=repo_id, repo_type=repo_type, commit_message=message
    )
    return info.commit_url
