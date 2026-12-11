# DR Grade

Grades diabetic retinopathy (0-4) from a retina photo and shows where the model looked, entirely in the browser. An end-to-end ML project: Kaggle data, a fine-tuned CNN, a held-out test evaluation with confidence intervals, and a free public demo.

> **Not for clinical use.** This is a portfolio project. It is not a medical device and must not be used to diagnose, screen or treat anyone.

[![CI](https://github.com/tolaerdiona-commits/dr-grade/actions/workflows/ci.yml/badge.svg)](https://github.com/tolaerdiona-commits/dr-grade/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/code-MIT-blue.svg)](LICENSE)
[![Weights: CC BY-NC 4.0](https://img.shields.io/badge/weights-CC%20BY--NC%204.0-lightgrey.svg)](https://huggingface.co/erdionatola/dr-grade-efficientnet-b0)

## Demo

**[Live demo on Hugging Face Spaces](https://huggingface.co/spaces/erdionatola/dr-grade)**: pick a fundus photo or one of three openly licensed examples. You get the grade, the raw score against the rounding thresholds, and a Grad-CAM overlay. The model runs in your browser (onnxruntime-web), so photos are never uploaded.

![Demo: a normal fundus photo graded 0 (No DR) in 0.6 s, with the Grad-CAM overlay](docs/assets/demo.jpg)

<sub>Example photos in the screenshot: *Normal left eye* by Mikael Häggström (CC0), *Diabetic retinopathy* from Hao S. et al. (2022), PLoS One 17(10): e0275983 (CC BY 4.0), *Proliferative retinopathy* by the National Eye Institute (public domain), all via Wikimedia Commons. None are from the training data.</sub>

**Weights and model card:** [huggingface.co/erdionatola/dr-grade-efficientnet-b0](https://huggingface.co/erdionatola/dr-grade-efficientnet-b0) (CC BY-NC 4.0, because the APTOS training data is for non-commercial use only).

## Features

- **5-class grading** (0 No DR, 1 Mild, 2 Moderate, 3 Severe, 4 Proliferative): EfficientNet-B0 with a regression head, because the grades are ordered. Thresholds turn the score into a grade.
- **Grad-CAM heatmaps** in Python and in the browser. The browser version needs no backward pass: with global average pooling and a linear head, Grad-CAM equals the forward-only CAM, so it is built into the ONNX graph.
- **Honest evaluation:** the test split is locked in code and was read once. A val re-check must pass before test is touched, and every metric has a 95% bootstrap CI.
- **Static, private demo:** a 16.5 MB ONNX model plus a JavaScript port of the OpenCV preprocessing that reproduces the Python pixels. Tests check it pixel by pixel.
- **Reproducible:** seeded split (ids only, no labels), YAML config, uv lockfile, Kaggle notebooks for training and evaluation, and CI with a headless-browser smoke test of the demo.

## Architecture

```mermaid
flowchart LR
    A[APTOS 2019<br/>3,662 photos] --> B[Preprocess<br/>crop, pad, 512 px]
    B --> C[Train on Kaggle GPU<br/>EfficientNet-B0 regression]
    C --> D[best.pt +<br/>thresholds tuned on val]
    D --> E[Evaluate once on test<br/>QWK, sens/spec, bootstrap CIs]
    D --> F[Export<br/>safetensors + ONNX with CAM]
    F --> G[HF Hub<br/>model repo]
    G --> H[Static HF Space<br/>onnxruntime-web + JS preprocessing]
```

## Results

Held-out test split (550 images, read once; thresholds fixed on val, not re-tuned):

| Metric | Test | 95% CI |
|---|---:|---:|
| Quadratic weighted kappa (QWK) | **0.872** | 0.842-0.895 |
| Referable DR (grade >= 2) sensitivity | **91.0%** | 87.1-94.6% |
| Referable DR (grade >= 2) specificity | 92.0% | 89.1-95.0% |
| Accuracy (5-class) | 70.2% | 66.4-74.0% |
| Within one grade | 96.5% | |

![Confusion matrix on the test split](docs/assets/confusion_matrix.png)

- **Weakest grade:** only 34% of proliferative DR (grade 4) images are graded 4, and most are called severe. All but 2 are still flagged as referable.
- **Threshold tuning:** it added +0.012 QWK on val and nothing on test (0.8716 tuned vs 0.8723 default), so the val gain was noise.
- **Speed and size:** training takes ~9.5 min (15 epochs on a Kaggle GPU). In the browser, grading takes 0.3-0.6 s per photo (single-threaded wasm) with a 16.5 MB model.
- **Parity:** browser scores match PyTorch to about 1e-4 (0.0365 / 0.3632 / 1.1029 vs 0.0365 / 0.3633 / 1.1028 on the three examples). The ONNX CAM matches the PyTorch Grad-CAM within 3e-6.

**Heatmap gallery:** Grad-CAM on correct and wrong test cases is in the public [Kaggle evaluation notebook](https://www.kaggle.com/code/erdiona/dr-grade-test-evaluation-grad-cam). It is not in this repo because the competition rules forbid republishing the photos. Full write-up with per-class recall and error analysis: [docs/results.md](docs/results.md).

## Tech stack

Python 3.11, PyTorch + timm, OpenCV, scikit-learn, ONNX + onnxruntime-web, safetensors, Hugging Face Hub and Spaces (static), uv, pytest + Playwright, ruff, pre-commit, GitHub Actions.

## Quick start

```bash
git clone https://github.com/tolaerdiona-commits/dr-grade && cd dr-grade
uv sync                      # Python 3.11 + CPU torch, fetched by uv
cp .env.example .env         # only needed for data download / HF upload
uv run ruff check . && uv run pytest
```

Grade a photo with the published weights (no training or data needed):

```python
from huggingface_hub import snapshot_download
from dr_grade.inference import Predictor
from dr_grade.preprocess import load_image

predictor = Predictor.from_pretrained(snapshot_download("erdionatola/dr-grade-efficientnet-b0"))
pred = predictor.predict(load_image("fundus.png"))
print(pred.grade, pred.grade_name, pred.score)  # pred.overlay is the Grad-CAM tint
```

## Reproduce

### Data

[APTOS 2019 Blindness Detection](https://www.kaggle.com/competitions/aptos2019-blindness-detection) (Kaggle): 3,662 labelled fundus photos, heavily imbalanced (49% grade 0). The rules allow non-commercial and academic use only and forbid redistribution, so no images or labels are stored here: `data/splits.csv` holds only image ids and the seeded 70/15/15 split. Details: [docs/data.md](docs/data.md).

```bash
uv sync --group data
uv run python scripts/download_data.py   # reads KAGGLE_API_TOKEN from .env; accept the rules on Kaggle first
```

### Training

EfficientNet-B0 (timm, ImageNet weights), 1-output regression head, MSE loss, AdamW with warmup + cosine, mixed precision, seed 42. The best epoch is chosen by val QWK, then the rounding thresholds are tuned on val. Config: [configs/baseline.yaml](configs/baseline.yaml).

- **Kaggle (GPU):** [notebooks/train_kaggle.ipynb](notebooks/train_kaggle.ipynb) with the APTOS data attached, GPU and internet on, Run All.
- **Local:** `uv run python scripts/train.py --data-dir data/raw --out-dir checkpoints/baseline` (override with `--set epochs=5 batch_size=8`).

### Evaluation

- **Kaggle:** [notebooks/evaluate_kaggle.ipynb](notebooks/evaluate_kaggle.ipynb) with the APTOS data and the training output (`best.pt`) attached, Run All.
- **Local:** `uv run python scripts/evaluate.py --checkpoint checkpoints/baseline/best.pt --data-dir data/raw --out-dir outputs/eval`

Only `metrics.json` (aggregates) is committed. Grad-CAM images and per-image CSVs contain competition photos or labels and stay out of the repo.

### Demo deployment

```bash
uv run python scripts/publish_hf.py model --checkpoint best.pt   # stage safetensors + ONNX in outputs/hf/model
uv run python scripts/publish_hf.py space                        # stage the static page in outputs/hf/space
# add --upload (with: uv run --env-file .env ...) to push; needs HF_TOKEN
```

## Limitations and next steps

- **Single dataset, no external validation.** All images come from APTOS (rural clinics in India, a few cameras, one grader). The demo examples come from other cameras and are under-graded: the proliferative example scores 1.10 (Mild). Next: validate on Messidor-2 or IDRiD.
- **Grade 4 is under-called**, the usual pull towards the middle of an MSE regression head. Next: an ordinal loss (CORN/CORAL) or a score stretch fitted on val.
- **Test scores are likely somewhat optimistic.** APTOS has no patient ids, so a patient's two eyes can land in different splits. Small rare classes (29 grade-3 test images) also give wide CIs.
- **Grad-CAM is coarse (16x16) and only correlational**, and the model grades any image, even one that isn't a fundus photo. Next: a sharper target layer and an "is this a fundus photo" quality check.

More ideas are listed under "Ideas" in [docs/progress.md](docs/progress.md). Full limitations: [docs/results.md](docs/results.md#limitations).

## License

Code: MIT, see [LICENSE](LICENSE). Model weights: CC BY-NC 4.0 (inherits the non-commercial limit of the APTOS data).
