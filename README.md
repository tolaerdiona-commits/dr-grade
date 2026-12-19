# DR Grade

Grades diabetic retinopathy (0-4) from a retina photo and shows where the model looked, entirely in the browser. An end-to-end ML project: Kaggle data, a fine-tuned CNN, a held-out test evaluation with confidence intervals, and a free public demo.

> **Not for clinical use.** This is a portfolio project. It is not a medical device and must not be used to diagnose, screen or treat anyone.

[![CI](https://github.com/tolaerdiona-commits/dr-grade/actions/workflows/ci.yml/badge.svg)](https://github.com/tolaerdiona-commits/dr-grade/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/code-MIT-blue.svg)](LICENSE)
[![Weights: CC BY-NC 4.0](https://img.shields.io/badge/weights-CC%20BY--NC%204.0-lightgrey.svg)](https://huggingface.co/erdionatola/dr-grade-efficientnet-b0)

## Demo

**[Live demo on Hugging Face Spaces](https://huggingface.co/spaces/erdionatola/dr-grade)**: pick a fundus photo or one of three openly licensed examples. You get:
- the grade;
- the model's P(grade > k) and its expected grade;
- a Grad-CAM overlay.

The model runs in your browser (onnxruntime-web), so photos are never uploaded. The demo uses the v2 weights, pinned to one model revision. v1 stays available under the model repo's `v1` tag.

![Demo (v2): the Wikimedia "Diabetic retinopathy" example graded 2 (Moderate), expected grade 1.80, with P(grade > k) and the Grad-CAM overlay](docs/assets/demo.jpg)

<sub>The screenshot shows v2 grading the Wikimedia *Diabetic retinopathy* example (Hao S. et al. 2022, CC BY 4.0). Example photos in the screenshot: *Normal left eye* by Mikael Häggström (CC0), *Diabetic retinopathy* from Hao S. et al. (2022), PLoS One 17(10): e0275983 (CC BY 4.0), *Proliferative retinopathy* by the National Eye Institute (public domain), all via Wikimedia Commons. None are from the training data.</sub>

**Weights and model card:** [huggingface.co/erdionatola/dr-grade-efficientnet-b0](https://huggingface.co/erdionatola/dr-grade-efficientnet-b0) (CC BY-NC 4.0, because the APTOS training data is for non-commercial use only).

## Features

- **5-class grading** (0 No DR, 1 Mild, 2 Moderate, 3 Severe, 4 Proliferative): EfficientNet-B0 with an ordinal head, because the grades are ordered.
  - **v2:** a CORN head, picked from a 2x2 grid on val by a rule fixed in advance. It outputs P(grade > k), and the grade is the number of these above 0.5.
  - **v1:** a regression head with thresholds tuned on val.
- **Grad-CAM heatmaps** in Python and in the browser. The browser version needs no backward pass. With global average pooling and a linear head, the Grad-CAM channel weights are the head weights times the score's derivative with respect to the head outputs. For the CORN expected grade that derivative has a closed form, so the heatmap is built into the ONNX graph.
- **Honest evaluation:**
  - The test split is locked in code. It was scored three times: once for v1 and twice for the single pre-selected v2 checkpoint, with identical results (see the correction in docs/results.md).
  - A val re-check must pass before test is touched.
  - Every metric has a 95% bootstrap CI, and v2 − v1 differences have paired CIs.
  - An external test on IDRiD (another clinic and camera, nothing re-tuned) measures how much of that holds up.
- **Static, private demo:** a 16.5 MB ONNX model plus a JavaScript port of the OpenCV preprocessing that reproduces the Python pixels. Tests check it pixel by pixel.
- **Reproducible:** seeded split (ids only, no labels), YAML config, uv lockfile, Kaggle notebooks for training and evaluation, and CI with a headless-browser smoke test of the demo.

## Architecture

```mermaid
flowchart LR
    A[APTOS 2019<br/>3,662 photos] --> B[Preprocess<br/>crop, pad, 512 px]
    B --> C[Train on Kaggle GPU<br/>v1 regression, v2 CORN<br/>2x2 grid on val]
    C --> D[best.pt<br/>picked by a fixed rule]
    D --> E[Evaluate on test, no tuning<br/>QWK, sens/spec, bootstrap CIs]
    D --> F[Export<br/>safetensors + ONNX with CAM]
    F --> G[HF Hub<br/>model repo]
    G --> H[Static HF Space<br/>onnxruntime-web + JS preprocessing]
    G --> I[External test<br/>IDRiD, 516 photos]
```

## Results

Both models were scored on the held-out APTOS test split (550 images) and on IDRiD. v2 was scored twice on each, with identical results (see the correction in docs/results.md). IDRiD has 516 photos from another Indian eye clinic and camera (Porwal et al., IEEE Dataport 2018, [doi:10.21227/H25W98](https://doi.org/10.21227/H25W98), CC BY 4.0). Nothing was re-tuned on either set. 95% bootstrap CIs:

| Metric | APTOS test v1 | APTOS test v2 | IDRiD v1 | IDRiD v2 |
|---|---:|---:|---:|---:|
| QWK | 0.872 (0.842-0.895) | **0.892** (0.863-0.916) | 0.733 (0.691-0.769) | **0.726** (0.677-0.768) |
| Accuracy (5-class) | 70.2% | **82.0%** | 51.6% | **50.4%** |
| Referable DR (grade >= 2) sensitivity | 91.0% (87.1-94.6%) | **90.1%** (85.6-93.7%) | 65.9% (60.8-71.0%) | **74.3%** (69.4-79.0%) |
| Referable DR (grade >= 2) specificity | 92.0% (89.1-95.0%) | **93.6%** (90.7-96.2%) | 96.9% (94.3-99.0%) | **96.9%** (94.4-99.0%) |
| Recall, grade 0 | 95.2% | 97.8% | 87.5% | **70.2%** |
| Recall, grade 4 | 34.1% | 52.3% | 17.7% | 25.8% |

**Paired bootstrap of v2 − v1** (same images, 10,000 resamples, from saved predictions):
- **QWK:** the difference includes 0 on both sets: +0.020 (−0.008 to +0.051) on APTOS test, −0.006 (−0.052 to +0.037) on IDRiD.
- **CI excludes 0 on APTOS test:** accuracy +11.8 points, grade-4 recall +18.2 points, grade-0 recall +2.6 points.
- **CI excludes 0 on IDRiD:** referable sensitivity +8.4 points, grade-0 recall −17.3 points.
- **Caveats:** this comparison was added after the reads, with no correction for multiple comparisons.

> **Caveat: v2 over-calls mild DR on healthy eyes from a new camera.** On IDRiD only 70% of no-DR eyes are graded 0 (v1: 87.5%); 44 of 168 are called mild. Mild is below the referral line, so referable specificity is unchanged (96.9%), but a "Mild" result on a healthy photo from another camera is not a finding.

- **What v2 fixed on APTOS:** v1 often over-called moderate as severe (54 of 150 moderate eyes); v2 does it for 9. Grade 4 is still weak: 52% of proliferative eyes are graded 4.
- **What it did not fix:** the drop on a new site. On IDRiD both models under-grade (76-82% of errors are below the true grade), and QWK stays about 0.73.
- **Speed and size:** training takes ~9.5 min (15 epochs on a Kaggle GPU). In the browser, grading takes 0.2-0.6 s per photo (single-threaded wasm) with a 16.5 MB model.
- **Parity (v2):** on the three example photos, browser scores match the PyTorch checkpoint to 3e-5 and the grades agree, and the ONNX Grad-CAM matches PyTorch's backward-pass Grad-CAM within 6e-5.
- **Confusion matrices:** [v1 on test](docs/assets/confusion_matrix.png), [v1 on IDRiD](docs/assets/confusion_matrix_idrid.png). v2's counts are in [docs/metrics_test_v2.json](docs/metrics_test_v2.json) and [docs/metrics_idrid_v2.json](docs/metrics_idrid_v2.json).
- **Write-up:** [docs/results.md](docs/results.md#phase-7-v2-vs-v1-aptos-test-and-idrid).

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
- **Phase 7 grid (v2):** MSE vs CORN ordinal head x Ben Graham off/on, 3 seeds each, selected on val by a rule fixed in advance ([docs/plan.md](docs/plan.md)). It picked CORN with Ben Graham off, seed 44.
  - Kaggle: [notebooks/train_grid_kaggle.ipynb](notebooks/train_grid_kaggle.ipynb).
  - Local: `uv run python scripts/train_grid.py --data-dir data/raw`.
  - The one-time v2 reads: [notebooks/evaluate_v2_kaggle.ipynb](notebooks/evaluate_v2_kaggle.ipynb).

### Evaluation

- **Kaggle:** [notebooks/evaluate_kaggle.ipynb](notebooks/evaluate_kaggle.ipynb) with the APTOS data and the training output (`best.pt`) attached, Run All.
- **Local:** `uv run python scripts/evaluate.py --checkpoint checkpoints/baseline/best.pt --data-dir data/raw --out-dir outputs/eval`
- **Decoding:** automatic by default. Checkpoints trained from Phase 7 on record their rule (`fixed`: a regression score rounded at 0.5/1.5/2.5/3.5), and v1 weights, which record none, use their saved thresholds. `--decoding saved|fixed` can only confirm the recorded rule; a conflicting value is refused. CORN checkpoints always use their own rule. The same flag exists on `scripts/evaluate_idrid.py`.

Only `metrics.json` (aggregates) is committed. Grad-CAM images and per-image CSVs contain competition photos or labels and stay out of the repo.

- **External validation (IDRiD):** `uv sync --group data && uv run python scripts/evaluate_idrid.py --out-dir outputs/eval_idrid` (CPU, ~2 min). Downloads the pinned IDRiD mirror and the pinned v1 weights from the Hugging Face Hub.

### Demo deployment

```bash
uv run python scripts/publish_hf.py model --checkpoint checkpoints/phase7/corn_bgoff_s44/best.pt   # stage v2 in outputs/hf/model
uv run python scripts/publish_hf.py space                        # stage the static page in outputs/hf/space
# add --upload (with: uv run --env-file .env ...) to push; needs HF_TOKEN
```

## Limitations and next steps

- **Trained on a single dataset.** All training images come from APTOS (rural clinics in India, a few cameras, one grader).
  - On IDRiD, v2 reaches QWK 0.726 and referable sensitivity 74.3%. It under-grades diseased eyes and calls 3 in 10 healthy eyes mild.
  - The demo examples show the same: the proliferative example is graded mild.
  - Next: recalibrate on part of a new site's data, or train on several datasets.
- **Rare grades stay weak.** The CORN head raised grade-4 recall (34% to 52% on test), but severe recall fell (48% to 31%), and the CIs for both are wide.
- **Test scores are likely somewhat optimistic.** APTOS has no patient ids, so a patient's two eyes can land in different splits. Small rare classes (29 grade-3 test images) also give wide CIs.
- **Grad-CAM is coarse (16x16) and only correlational**, and the model grades any image, even one that isn't a fundus photo. Next: a sharper target layer and an "is this a fundus photo" quality check.

More ideas are listed under "Ideas" in [docs/progress.md](docs/progress.md). Full limitations: [docs/results.md](docs/results.md#limitations).

## License

Code: MIT, see [LICENSE](LICENSE). Model weights: CC BY-NC 4.0 (inherits the non-commercial limit of the APTOS data).
