# Results (Phase 4: held-out test split)

> **Not for clinical use.** These numbers describe a portfolio model on one public dataset. They are not evidence that it is safe for screening or diagnosis.

_Numbers marked "pending" are filled in from the Kaggle run's `metrics.json`._

## Setup

- **Model:** EfficientNet-B0 (timm, ImageNet-pretrained), 1-output regression head, 512 px, trained on the train split (2,562 images). Details: [progress.md](progress.md), Phase 3.
- **Checkpoint:** best epoch by val QWK (epoch 12, val QWK 0.878 at default thresholds).
- **Rounding thresholds:** 0.772 / 1.482 / 2.302 / 3.352, tuned on val in Phase 3 and used unchanged here. No re-tuning on test.
- **Test split:** 550 images (271 / 56 / 150 / 29 / 44 for grades 0-4), held out since Phase 2 and read **once**, by `scripts/evaluate.py` in [notebooks/evaluate_kaggle.ipynb](../notebooks/evaluate_kaggle.ipynb).
- **Pipeline check:** before the test split is read, the val split is re-scored and must reproduce the checkpoint's val QWK (within 0.01). Result: pending.
- **Confidence intervals:** 95% percentile bootstrap, 2,000 resamples of test images, seed 42.
- **Run:** commit pending, date pending, device pending.

## Headline metrics

| Metric | Test | 95% CI |
|---|---:|---:|
| Quadratic weighted kappa (QWK) | pending | pending |
| Accuracy (5-class) | pending | pending |
| Referable DR sensitivity (grade >= 2) | pending | pending |
| Referable DR specificity (grade >= 2) | pending | pending |

Accuracy is shown for completeness, but always predicting grade 0 already scores 49%. QWK is the headline: it uses the grade order and penalises far-off grades more.

**Val vs test.** Val QWK was 0.878 (default thresholds) and 0.890 (tuned thresholds, optimistic because they were tuned on the same images). Test QWK with tuned thresholds: pending; with default thresholds (secondary, shows whether the tuned thresholds transfer): pending.

## Referable DR (grade >= 2)

Derived from the 5-class prediction (predicted grade >= 2), not from a separate operating point chosen for screening.

| | Predicted referable | Predicted non-referable |
|---|---:|---:|
| **Truly referable** (n = 223) | TP pending | FN pending |
| **Truly non-referable** (n = 327) | FP pending | TN pending |

## Per-class recall

| Grade | n (test) | Recall | 95% CI |
|---|---:|---:|---:|
| 0 No DR | 271 | pending | pending |
| 1 Mild | 56 | pending | pending |
| 2 Moderate | 150 | pending | pending |
| 3 Severe | 29 | pending | pending |
| 4 Proliferative DR | 44 | pending | pending |

## Confusion matrix

_Pending: `docs/assets/confusion_matrix.png`, drawn from the counts in `metrics.json` with `scripts/plot_results.py`._

## Grad-CAM

- **Method:** Grad-CAM on the last conv block (`bn2`, 16x16 at 512 px input). The target is the regression score, so a map shows regions that push the prediction towards a *higher* grade. For grade-0 images the map can be weak or empty, which is expected.
- **Cases:** one randomly drawn correct test image per grade (random, not the most confident, to avoid cherry-picking) and the 5 test images with the largest |score - true grade|.
- **Where:** `gradcam_correct.png` and `gradcam_wrong.png` in the Kaggle notebook output. They are not committed: they show the competition photos themselves, and rule 7.B forbids publishing the data outside the competition.
- **Observations:** pending.

## Limitations

- **No patient ids.** APTOS has one row per image and no patient id, so the two eyes of one patient (and repeat photos) can sit in different splits. The model may have seen the fellow eye of a test image during training, so test scores are likely somewhat optimistic.
- **Noisy validation.** Val has 550 images. Val QWK swung by up to 0.04 between neighbouring late epochs, and both the best epoch and the thresholds were chosen on that set. The +0.012 from threshold tuning on val is within that noise.
- **Small rare classes.** Test has 29 severe (grade 3) and 44 proliferative (grade 4) images, so their recall CIs are wide. One image moves grade-3 recall by 3.4 points.
- **Single dataset.** All images come from APTOS 2019: rural screening clinics in India, several cameras, one grade per image from one clinician. There is no external validation (e.g. Messidor-2, IDRiD; out of scope), so performance on other populations, cameras or grading protocols is unknown.
- **Label and image noise.** The data page warns of noisy labels and of blurred, under- or over-exposed images. No image-quality filter is applied, and there is no second grader to measure label agreement against.
- **Referable DR is a by-product.** Sensitivity and specificity come from the 5-class thresholds, which were tuned for QWK. A screening tool would pick its operating point for a target sensitivity instead.
- **Grad-CAM is coarse and correlational.** A 16x16 map shows where the score is sensitive, not why. It does not prove the model uses lesions rather than camera or exposure artefacts.
- **Not a medical device.** No prospective or clinical validation and no regulatory review. Not for clinical use.

## Reproduce

1. Kaggle notebook with the APTOS competition data and the Phase 3 notebook output (`best.pt`) attached, internet on: [notebooks/evaluate_kaggle.ipynb](../notebooks/evaluate_kaggle.ipynb), Run All.
2. Or locally: `uv run python scripts/evaluate.py --checkpoint best.pt --data-dir data/raw --out-dir outputs/eval` (needs all train images).
3. Redraw the committed confusion matrix from the metrics: `uv run python scripts/plot_results.py --metrics docs/metrics_test.json --out-dir docs/assets`.
