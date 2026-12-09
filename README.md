# DR Grade

Predicts the diabetic retinopathy (DR) grade (0-4) of a retina photo and shows where the model looked with Grad-CAM.

> **Not for clinical use.** This is a portfolio project. It is not a medical device and must not be used to diagnose, screen or treat anyone.

## Demo

_Coming in Phase 5: public Gradio demo on Hugging Face Spaces._

## Features

- 5-class DR grading (0 No DR, 1 Mild, 2 Moderate, 3 Severe, 4 Proliferative), trained as regression with threshold rounding
- Grad-CAM heatmaps showing which regions drove the prediction
- Evaluation on a held-out test split: quadratic weighted kappa (QWK), confusion matrix, referable-DR (grade >= 2) sensitivity/specificity

## Data

APTOS 2019 Blindness Detection (Kaggle). Images are not stored in this repo; see `docs/data.md` (Phase 2) for source, license, class counts and the split.

## Tech stack

Python 3.11, PyTorch + timm, Gradio on Hugging Face Spaces, pytest + ruff, GitHub Actions.

## Setup

```bash
uv sync                      # install (Python 3.11 is fetched by uv if needed)
uv run pre-commit install    # lint/format on commit
cp .env.example .env         # add Kaggle / HF credentials (never commit .env)
uv run ruff check . && uv run pytest
```

## Results

_Coming in Phase 4: test-set QWK, referable-DR sensitivity, and a heatmap gallery._

## License

MIT, see [LICENSE](LICENSE).
