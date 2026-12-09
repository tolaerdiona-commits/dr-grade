# DR Grade

Predicts the diabetic retinopathy (DR) grade (0-4) of a retina photo and shows where the model looked with Grad-CAM.

> **Not for clinical use.** This is a portfolio project. It is not a medical device and must not be used to diagnose, screen or treat anyone.

## Demo

**Live demo: [huggingface.co/spaces/erdionatola/dr-grade](https://huggingface.co/spaces/erdionatola/dr-grade)** (not for clinical use)

Choose a fundus photo or one of three openly licensed examples (none from APTOS, sources cited on the page). You get the predicted grade, the continuous score against the rounding thresholds, and a Grad-CAM overlay. The model runs in the browser with onnxruntime-web, so photos are never uploaded.

**Weights and model card: [huggingface.co/erdionatola/dr-grade-efficientnet-b0](https://huggingface.co/erdionatola/dr-grade-efficientnet-b0)** (CC BY-NC 4.0: trained on APTOS data, which may be used for non-commercial purposes only).

## Features

- 5-class DR grading (0 No DR, 1 Mild, 2 Moderate, 3 Severe, 4 Proliferative), trained as regression with threshold rounding
- Grad-CAM heatmaps showing which regions drove the prediction
- Evaluation on a held-out test split: quadratic weighted kappa (QWK), confusion matrix, referable-DR (grade >= 2) sensitivity/specificity

## Data

[APTOS 2019 Blindness Detection](https://www.kaggle.com/competitions/aptos2019-blindness-detection) (Kaggle): 3,662 labelled fundus photos, heavily imbalanced (49% grade 0). The competition rules allow non-commercial and academic use only and forbid redistribution, so no images or labels are stored here; `data/splits.csv` holds only image ids and the seeded 70/15/15 split. See [docs/data.md](docs/data.md) for source, terms, class counts, the split and preprocessing.

```bash
uv sync --group data
uv run python scripts/download_data.py   # needs KAGGLE_API_TOKEN in .env and the rules accepted
```

## Training

Baseline: EfficientNet-B0 (timm, ImageNet weights) with a 1-output regression head, MSE loss, AdamW with warmup + cosine, mixed precision, seed 42. The best epoch is chosen by validation QWK; rounding thresholds are then tuned on validation only. Config: [configs/baseline.yaml](configs/baseline.yaml).

- **Kaggle (GPU):** open [notebooks/train_kaggle.ipynb](notebooks/train_kaggle.ipynb) in a Kaggle notebook with the APTOS competition data attached, GPU and internet on, then Run All.
- **Local:** `uv run python scripts/train.py --data-dir data/raw --out-dir checkpoints/baseline` (override values with `--set epochs=5 batch_size=8`).

Outputs: `log.csv` (per-epoch loss, val QWK), `summary.json` (best val QWK, tuned thresholds), `best.pt` (checkpoint, never committed).

## Evaluation

The test split (550 images) is read once, in Phase 4, with the thresholds tuned on val in Phase 3 (no re-tuning). Before touching test, the val split is re-scored and must reproduce the checkpoint's val QWK. Metrics come with 95% bootstrap CIs; Grad-CAM shows one correct case per grade and the five largest errors.

- **Kaggle:** open [notebooks/evaluate_kaggle.ipynb](notebooks/evaluate_kaggle.ipynb) with the APTOS data and the training notebook's output (`best.pt`) attached, then Run All.
- **Local:** `uv run python scripts/evaluate.py --checkpoint checkpoints/baseline/best.pt --data-dir data/raw --out-dir outputs/eval`

Outputs: `metrics.json` (aggregates only), `confusion_matrix.png`, `gradcam_correct.png`, `gradcam_wrong.png`, `predictions.csv`, `gallery.csv`. The Grad-CAM images and CSVs contain competition photos or per-image labels and are never committed. Full write-up: [docs/results.md](docs/results.md).

## Demo deployment

The Phase 3 checkpoint is exported to `model.safetensors` + `config.json` (Python) and `model.onnx` (browser). The ONNX graph returns the score and the CAM: with global average pooling and a linear head, Grad-CAM equals the forward-only CAM, so the browser needs no backward pass. The page ([hf/space/](hf/space/)) ports the OpenCV preprocessing to JavaScript. Tests check it against Python pixel by pixel, check the ONNX outputs against PyTorch Grad-CAM, and run the page in headless Chromium in CI.

```bash
uv run python scripts/publish_hf.py model --checkpoint best.pt   # stage in outputs/hf/model
uv run python scripts/publish_hf.py space                        # stage in outputs/hf/space
# add --upload (with: uv run --env-file .env ...) to push; needs HF_TOKEN
```

Python inference without the browser: `Predictor.from_pretrained(dir).predict(rgb_image)` in [src/dr_grade/inference.py](src/dr_grade/inference.py).

## Tech stack

Python 3.11, PyTorch + timm, ONNX + onnxruntime-web on a static Hugging Face Space, pytest + ruff + Playwright, GitHub Actions.

## Setup

```bash
uv sync                      # install (Python 3.11 is fetched by uv if needed)
uv run pre-commit install    # lint/format on commit
cp .env.example .env         # add Kaggle / HF credentials (never commit .env)
uv run ruff check . && uv run pytest
```

## Results

Held-out test split (550 images, read once; thresholds from val, not re-tuned):

| Metric | Test | 95% CI |
|---|---:|---:|
| Quadratic weighted kappa (QWK) | **0.872** | 0.842-0.895 |
| Referable DR (grade >= 2) sensitivity | **91.0%** | 87.1-94.6% |
| Referable DR (grade >= 2) specificity | 92.0% | 89.1-95.0% |
| Accuracy (5-class) | 70.2% | 66.4-74.0% |

![Confusion matrix on the test split](docs/assets/confusion_matrix.png)

96.5% of predictions are within one grade. The main weakness is the top grade: only 34% of proliferative DR images are graded 4 (most are called severe), though all but 2 are still flagged as referable.

**Heatmap gallery:** Grad-CAM on correct and wrong test cases is in the public [Kaggle evaluation notebook](https://www.kaggle.com/code/erdiona/notebook97f32d76cd). It is not in this repo because the competition rules forbid republishing the photos.

Full write-up with per-class recall, error analysis and limitations: [docs/results.md](docs/results.md).

## License

MIT, see [LICENSE](LICENSE).
