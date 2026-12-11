# Results (Phase 4: held-out test split)

> **Not for clinical use.** These numbers describe a portfolio model on one public dataset. They are not evidence that it is safe for screening or diagnosis.

**Test QWK 0.872 (95% CI 0.842-0.895). Referable DR (grade >= 2): sensitivity 91.0% (87.1-94.6%) at specificity 92.0% (89.1-95.0%).**

All numbers come from [metrics_test.json](metrics_test.json) (aggregates only).

## Setup

- **Model:** EfficientNet-B0 (timm, ImageNet-pretrained), 1-output regression head, 512 px, trained on the train split (2,562 images). Details: [progress.md](progress.md), Phase 3.
- **Checkpoint:** best epoch by val QWK (epoch 12, val QWK 0.878 at default thresholds).
- **Rounding thresholds:** 0.772 / 1.482 / 2.302 / 3.352, tuned on val in Phase 3 and used unchanged here. No re-tuning on test.
- **Test split:** 550 images (271 / 56 / 150 / 29 / 44 for grades 0-4), held out since Phase 2 and read **once**, by `scripts/evaluate.py` in [notebooks/evaluate_kaggle.ipynb](../notebooks/evaluate_kaggle.ipynb).
- **Pipeline check (passed):** before the test split was read, the val split was re-scored. Val QWK was 0.8764 vs 0.8780 in the checkpoint (difference 0.0016, tolerance 0.01). With tuned thresholds it was 0.8894 vs 0.8901. The small gap is expected: training scored val with fp16 autocast on GPU, and evaluation ran in fp32 on CPU.
- **Confidence intervals:** 95% percentile bootstrap, 2,000 resamples of test images, seed 42.
- **Run:** Kaggle notebook, commit `dabe061` (merge of PR #5), 2026-12-09, CPU, 546 s.

## Headline metrics

| Metric | Test | 95% CI |
|---|---:|---:|
| Quadratic weighted kappa (QWK) | **0.872** | 0.842-0.895 |
| Accuracy (5-class) | 70.2% | 66.4-74.0% |
| Referable DR sensitivity (grade >= 2) | **91.0%** | 87.1-94.6% |
| Referable DR specificity (grade >= 2) | **92.0%** | 89.1-95.0% |

Accuracy is shown for completeness, but always predicting grade 0 already scores 49%. QWK is the headline: it uses the grade order and penalises far-off grades more. 531 of 550 predictions (96.5%) are within one grade of the label.

**Val vs test.** Test QWK (0.872) is close to val QWK at default thresholds (0.878) and well inside its CI, so model selection on val did not overfit much.

**Tuned thresholds gave no gain on test.** QWK was 0.8716 with the val-tuned thresholds and 0.8723 with the defaults (0.5 / 1.5 / 2.5 / 3.5). The +0.012 they added on val (0.878 -> 0.890) came from fitting val noise, as suspected in Phase 3. The tuned thresholds are the pre-registered choice, so they stay the reported number.

## Referable DR (grade >= 2)

Derived from the 5-class prediction (predicted grade >= 2), not from a separate operating point chosen for screening.

| | Predicted referable | Predicted non-referable |
|---|---:|---:|
| **Truly referable** (n = 223) | TP 203 | FN 20 |
| **Truly non-referable** (n = 327) | FP 26 | TN 301 |

- **Misses (20):** 17 are moderate (grade 2) called mild (13) or no DR (4). The other 3 are more severe: one severe called mild, one proliferative called mild and one proliferative called no DR.
- **False alarms (26):** 25 are mild (grade 1) called moderate or severe; only 1 of 271 no-DR images was flagged.
- 36 of the 46 referable errors are mild/moderate mix-ups at the grade 1/2 boundary.

## Per-class recall

| Grade | n (test) | Recall | 95% CI |
|---|---:|---:|---:|
| 0 No DR | 271 | 95.2% | 92.4-97.7% |
| 1 Mild | 56 | 35.7% | 24.0-49.0% |
| 2 Moderate | 150 | 52.7% | 44.7-60.7% |
| 3 Severe | 29 | 48.3% | 29.6-66.7% |
| 4 Proliferative DR | 44 | 34.1% | 20.0-48.8% |

## Confusion matrix

![Confusion matrix on the test split](assets/confusion_matrix.png)

- **Severe is over-predicted and proliferative under-predicted.** The model predicts grade 3 for 88 images (29 truly are) and grade 4 for only 22 (44 truly are). 54 of 150 moderate images (36%) are called severe, and 27 of 44 proliferative images (61%) are called severe or moderate.
- This is the usual pull towards the middle of an MSE regression head: scores for the rarest, top grade tend to stay below the grade-4 threshold (3.35). The tuned grade 2/3 threshold (2.30 vs the default 2.5) likely adds to the moderate -> severe shift.
- QWK stays high despite low recall for grades 1-4 because almost all errors are one grade off, which QWK penalises lightly.

## Grad-CAM

- **Method:** Grad-CAM on the last conv block (`bn2`, 16x16 at 512 px input). The target is the regression score, so a map shows regions that push the prediction towards a *higher* grade.
- **Cases:** one randomly drawn correct test image per grade (random, not the most confident, to avoid cherry-picking) and the 5 test images with the largest |score - true grade|.
- **Where:** the gallery is in the public [Kaggle evaluation notebook](https://www.kaggle.com/code/erdiona/dr-grade-test-evaluation-grad-cam). It is not committed here: the images show the competition photos themselves, and rule 7.B forbids publishing the data outside the competition.
- **Observations:**
  - The maps are faint and diffuse, not sharp spots on individual lesions. At 16x16 resolution, small lesions (microaneurysms, small haemorrhages) cannot show up as distinct spots.
  - All 5 worst errors are proliferative (grade 4) images that were under-called. This matches the confusion matrix: the model's main failure is not reaching grade 4.

## Limitations

- **No patient ids.** APTOS has one row per image and no patient id, so the two eyes of one patient (and repeat photos) can sit in different splits. The model may have seen the fellow eye of a test image during training, so test scores are likely somewhat optimistic.
- **Noisy validation.** Val has 550 images. Val QWK swung by up to 0.04 between neighbouring late epochs, and both the best epoch and the thresholds were chosen on that set. The test run confirmed it: the thresholds tuned on val added nothing on test.
- **Small rare classes.** Test has 29 severe (grade 3) and 44 proliferative (grade 4) images, so their recall CIs are wide (grade 3: 29.6-66.7%). One image moves grade-3 recall by 3.4 points.
- **Weak on the top grade.** Only 34% of proliferative images are graded 4. For a referral decision this matters less (all but 2 are still flagged referable), but the grade itself is unreliable at the top of the scale.
- **Single dataset.** All images come from APTOS 2019: rural screening clinics in India, several cameras, one grade per image from one clinician. There is no external validation (e.g. Messidor-2, IDRiD; out of scope), so performance on other populations, cameras or grading protocols is unknown.
- **Label and image noise.** The data page warns of noisy labels and of blurred, under- or over-exposed images. No image-quality filter is applied, and there is no second grader to measure label agreement against.
- **Referable DR is a by-product.** Sensitivity and specificity come from the 5-class thresholds, which were tuned for QWK. A screening tool would pick its operating point for a target sensitivity instead.
- **Grad-CAM is coarse and correlational.** A diffuse 16x16 map shows where the score is sensitive, not why. It does not prove the model uses lesions rather than camera or exposure artefacts.
- **Not a medical device.** No prospective or clinical validation and no regulatory review. Not for clinical use.

## Reproduce

1. Kaggle notebook with the APTOS competition data and the Phase 3 `best.pt` attached, internet on: [notebooks/evaluate_kaggle.ipynb](../notebooks/evaluate_kaggle.ipynb), Run All.
2. Or locally: `uv run python scripts/evaluate.py --checkpoint best.pt --data-dir data/raw --out-dir outputs/eval` (needs all train images).
3. Redraw the confusion matrix from the metrics: `uv run python scripts/plot_results.py --metrics docs/metrics_test.json --out-dir docs/assets`.
