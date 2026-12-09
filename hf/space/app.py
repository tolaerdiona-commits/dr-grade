"""Hugging Face Space entry point (CPU). Not for clinical use.

Deployed by `scripts/publish_hf.py`, which copies this file next to the `dr_grade`
package. Weights come from the model repo; set DR_GRADE_MODEL_DIR to a local export
(model.safetensors + config.json) to skip the download, as the CI smoke test does.
"""

from __future__ import annotations

import os
from pathlib import Path

import torch
from huggingface_hub import snapshot_download

from dr_grade.demo import CSS, build_demo
from dr_grade.inference import Predictor

MODEL_REPO = os.environ.get("DR_GRADE_MODEL_REPO", "erdionatola/dr-grade-efficientnet-b0")
HERE = Path(__file__).resolve().parent

torch.set_num_threads(max(os.cpu_count() or 1, 1))
model_dir = os.environ.get("DR_GRADE_MODEL_DIR") or snapshot_download(MODEL_REPO)
predictor = Predictor.from_pretrained(model_dir)
demo = build_demo(predictor, examples_dir=HERE / "examples")

if __name__ == "__main__":
    demo.queue(max_size=16).launch(css=CSS)
