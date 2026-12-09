"""Gradio demo: upload a retina photo, get the DR grade, the score and a Grad-CAM overlay.

`build_demo` takes a ready `Predictor`, so tests can pass a randomly initialised model
and never download weights. The Hugging Face Space entry point is `hf/space/app.py`.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import gradio as gr
import numpy as np

from dr_grade import GRADE_NAMES
from dr_grade.inference import Predictor

BANNER = (
    "**Not for clinical use.** This is a portfolio project, not a medical device. "
    "Do not use it to diagnose, screen or treat anyone."
)

GITHUB_URL = "https://github.com/tolaerdiona-commits/dr-grade"
MODEL_URL = "https://huggingface.co/erdionatola/dr-grade-efficientnet-b0"


@dataclass(frozen=True)
class Example:
    """An openly licensed example photo (never an APTOS image), with its source."""

    file: str
    url: str  # direct download, used by the deploy script
    title: str
    author: str
    license: str
    source: str  # page that states the license


# Not from APTOS (whose rules forbid republishing its photos). Downloaded into the
# Space by scripts/publish_hf.py; never committed to git.
EXAMPLES = (
    Example(
        file="normal_left_eye.jpg",
        url="https://upload.wikimedia.org/wikipedia/commons/4/48/Fundus_photograph_of_normal_left_eye.jpg",
        title="Fundus photograph of normal left eye",
        author="Mikael Häggström",
        license="CC0 1.0",
        source="https://commons.wikimedia.org/wiki/File:Fundus_photograph_of_normal_left_eye.jpg",
    ),
    Example(
        file="diabetic_retinopathy.png",
        url="https://upload.wikimedia.org/wikipedia/commons/0/07/Fundus_-_diabetic_retinopathy.png",
        title="Fundus - diabetic retinopathy",
        author="Hao S. et al. (2022), PLoS One 17(10): e0275983",
        license="CC BY 4.0",
        source="https://commons.wikimedia.org/wiki/File:Fundus_-_diabetic_retinopathy.png",
    ),
    Example(
        file="proliferative_retinopathy.jpg",
        url="https://upload.wikimedia.org/wikipedia/commons/9/9f/Fundus_Proliferative_retinopathy_EDA01.JPG",
        title="Fundus Proliferative retinopathy EDA01",
        author="National Eye Institute, National Institutes of Health",
        license="Public domain",
        source="https://commons.wikimedia.org/wiki/File:Fundus_Proliferative_retinopathy_EDA01.JPG",
    ),
)

CSS = """
.banner { background: #fdecea; border: 1px solid #d93025; border-radius: 8px; padding: 10px 14px; }
.banner p { color: #8c1d18; margin: 0; }
"""


def _about(predictor: Predictor) -> str:
    t = ", ".join(f"{x:.2f}" for x in predictor.thresholds)
    return (
        "Predicts the diabetic retinopathy grade (0 No DR, 1 Mild, 2 Moderate, 3 Severe, "
        "4 Proliferative DR) of a colour fundus photo. EfficientNet-B0 with a regression "
        f"head; the score is rounded to a grade with thresholds {t} (tuned on validation). "
        "Grad-CAM tints blue the regions that pushed the score **up**; for grade 0 the map "
        "can be empty.\n\n"
        "Trained on APTOS 2019 (one camera population from India). Photos from other "
        "cameras, phone pictures or non-fundus images give meaningless grades. "
        "Held-out test QWK 0.872, referable-DR sensitivity 91.0% / specificity 92.0%. "
        f"[Code]({GITHUB_URL}) · [Model card]({MODEL_URL})"
    )


def _credits(examples: list[Example]) -> str:
    lines = [f"- *{e.title}*: {e.author}, {e.license} ([source]({e.source}))" for e in examples]
    return (
        "**Example images** (not from the training data). They come from other cameras "
        "than APTOS, and the model tends to under-grade them: an example of the "
        "domain-shift limitation above, not a reference result.\n" + "\n".join(lines)
    )


def make_handler(predictor: Predictor):
    def grade_photo(img: np.ndarray | None):
        if img is None:
            raise gr.Error("Upload a retina photo first.")
        try:
            pred = predictor.predict(img)
        except ValueError as e:
            raise gr.Error(str(e)) from e
        label = f"{pred.grade} · {pred.grade_name}"
        return label, round(pred.score, 2), pred.overlay

    return grade_photo


def build_demo(predictor: Predictor, examples_dir: str | Path | None = None) -> gr.Blocks:
    """The demo UI. Examples are shown only for files present in `examples_dir`."""
    examples = []
    if examples_dir is not None:
        examples = [e for e in EXAMPLES if (Path(examples_dir) / e.file).is_file()]

    with gr.Blocks(title="DR Grade: diabetic retinopathy grading demo") as demo:
        gr.Markdown("# DR Grade")
        gr.Markdown(BANNER, elem_classes="banner")
        gr.Markdown(_about(predictor))
        with gr.Row():
            with gr.Column():
                photo = gr.Image(label="Retina photo", type="numpy", sources=["upload"])
                button = gr.Button("Grade", variant="primary")
            with gr.Column():
                grade = gr.Textbox(label="Predicted grade (0-4)", interactive=False)
                score = gr.Number(label="Score (continuous, before rounding)", interactive=False)
                overlay = gr.Image(label="Grad-CAM overlay", type="numpy", interactive=False)
        handler = make_handler(predictor)
        button.click(handler, photo, [grade, score, overlay], api_name="grade")
        if examples:
            gr.Examples(
                [[str(Path(examples_dir) / e.file)] for e in examples],
                inputs=photo,
                example_labels=[e.title for e in examples],
            )
            gr.Markdown(_credits(examples))
        gr.Markdown(f"Grades: {', '.join(f'{i} {n}' for i, n in enumerate(GRADE_NAMES))}.")
    return demo
