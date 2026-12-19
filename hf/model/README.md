---
license: cc-by-nc-4.0
library_name: timm
pipeline_tag: image-classification
base_model: timm/efficientnet_b0.ra_in1k
tags:
  - medical-imaging
  - diabetic-retinopathy
  - fundus
  - grad-cam
  - ordinal-regression
  - not-for-clinical-use
metrics:
  - cohen_kappa
model-index:
  - name: dr-grade-efficientnet-b0
    results:
      - task:
          type: image-classification
          name: Diabetic retinopathy grading (0-4)
        dataset:
          type: aptos2019-blindness-detection
          name: APTOS 2019 Blindness Detection (held-out 15% of train.csv)
          split: test
        metrics:
          - type: cohen_kappa
            name: Quadratic weighted kappa
            value: 0.892
          - type: accuracy
            value: 0.820
      - task:
          type: image-classification
          name: Diabetic retinopathy grading (0-4)
        dataset:
          type: amin-nejad/idrid-disease-grading
          name: IDRiD disease grading (external validation, all 516 images)
          split: train+test
        metrics:
          - type: cohen_kappa
            name: Quadratic weighted kappa
            value: 0.726
          - type: accuracy
            value: 0.504
---

# DR Grade: EfficientNet-B0 for diabetic retinopathy grading

> **Not for clinical use.** This is a portfolio project. It is not a medical device, has had no clinical validation or regulatory review, and must not be used to diagnose, screen or treat anyone.

Predicts the diabetic retinopathy (DR) grade of a colour fundus photo on the 0-4 scale (0 No DR, 1 Mild, 2 Moderate, 3 Severe, 4 Proliferative DR).

The current weights are **v2**: EfficientNet-B0 with a CORN ordinal head. It outputs P(grade > k) for k = 0-3, and the grade is the number of these above 0.5. The earlier **v1** weights (a regression head with rounding thresholds) stay available under the tag [`v1`](https://huggingface.co/erdionatola/dr-grade-efficientnet-b0/tree/v1).

- **Code (MIT):** https://github.com/tolaerdiona-commits/dr-grade
- **Demo (runs in the browser, uses v2):** https://huggingface.co/spaces/erdionatola/dr-grade
- **Weights license:** CC BY-NC 4.0, non-commercial use only (see [License](#license))

## Versions

| | v2 (`main`, this card) | v1 (tag `v1`) |
|---|---|---|
| Head | CORN ordinal, 4 outputs | Regression, 1 output |
| Decoding | grade = number of k with P(grade > k) > 0.5 (no tuning) | score rounded at 0.772 / 1.482 / 2.302 / 3.352 (tuned on val) |
| Selected by | a rule fixed before a 2x2 grid on APTOS val (see [Model](#model)) | best val QWK epoch |
| APTOS test QWK | **0.892** (0.863-0.916) | 0.872 (0.842-0.895) |
| IDRiD QWK | **0.726** (0.677-0.768) | 0.733 (0.691-0.769) |

Load v1 with `snapshot_download("erdionatola/dr-grade-efficientnet-b0", revision="v1")`.

## Results

**Test split:** 550 images, 15% of the APTOS 2019 `train.csv`, stratified by grade, seed 42. v1 was evaluated on it once in Phase 4. v2 was evaluated on it twice in Phase 7, on 2026-12-11 and 2026-12-18, with the same checkpoint and fixed decoding and identical results. The reported metrics are from the second run. The split was scored three times in total. For each model, the decoding was fixed before its read.

**External set:** IDRiD disease grading, all 516 images. They come from one eye clinic in Nanded, India, taken on one camera (Kowa VX-10α, 50° field), and are graded on the same 0-4 scale. Nothing was trained or tuned on it.

**Confidence intervals:** 95% percentile bootstrap, 2,000 resamples.

| Metric | APTOS test v1 | APTOS test v2 | IDRiD v1 | IDRiD v2 |
|---|---:|---:|---:|---:|
| Quadratic weighted kappa (QWK) | 0.872 (0.842-0.895) | **0.892** (0.863-0.916) | 0.733 (0.691-0.769) | **0.726** (0.677-0.768) |
| Accuracy (5-class) | 70.2% (66.4-74.0%) | **82.0%** (78.7-85.1%) | 51.6% (47.3-55.6%) | **50.4%** (45.9-54.7%) |
| Referable DR (grade >= 2) sensitivity | 91.0% (87.1-94.6%) | **90.1%** (85.6-93.7%) | 65.9% (60.8-71.0%) | **74.3%** (69.4-79.0%) |
| Referable DR (grade >= 2) specificity | 92.0% (89.1-95.0%) | **93.6%** (90.7-96.2%) | 96.9% (94.3-99.0%) | **96.9%** (94.4-99.0%) |
| Within one grade | 96.5% | **95.8%** | 86.6% | **89.5%** |

| Recall by grade | APTOS test v1 | APTOS test v2 | IDRiD v1 | IDRiD v2 |
|---|---:|---:|---:|---:|
| 0 No DR | 95.2% | 97.8% | 87.5% | **70.2%** |
| 1 Mild | 35.7% | 53.6% | 32.0% | 48.0% |
| 2 Moderate | 52.7% | 82.7% | 36.9% | 55.4% |
| 3 Severe | 48.3% | 31.0% | 40.9% | 22.6% |
| 4 Proliferative DR | 34.1% | 52.3% | 17.7% | 25.8% |

### Paired comparison (v2 − v1)

Both models scored the same images, so the difference is bootstrapped directly: 10,000 resamples of image ids, seed 0, with each resample applied to both models. It is computed from the saved per-image predictions, with no new reads. Bold: the 95% CI excludes 0.

| v2 − v1 (95% paired CI) | APTOS test | IDRiD |
|---|---:|---:|
| QWK | +0.020 (−0.008 to +0.051) | −0.006 (−0.052 to +0.037) |
| Accuracy | **+11.8 pts (+7.8 to +15.6)** | −1.2 pts (−5.8 to +3.5) |
| Referable sensitivity | −0.9 pts (−5.6 to +3.9) | **+8.4 pts (+3.6 to +13.2)** |
| Referable specificity | +1.5 pts (−1.2 to +4.1) | 0.0 pts (−2.6 to +2.6) |
| Recall, grade 0 | **+2.6 pts (+0.4 to +5.1)** | **−17.3 pts (−23.5 to −11.1)** |
| Recall, grade 4 | **+18.2 pts (+5.1 to +31.7)** | +8.1 pts (−4.1 to +20.3) |

- **QWK is not clearly better:** the difference includes 0 on both sets.
- **APTOS test:** v2 gets more grades exactly right (accuracy +11.8 points), mainly because v1 often over-called moderate eyes as severe and v2 rarely does (9 of 150 moderate eyes graded above 2, against 54 for v1). It also grades more proliferative eyes as grade 4.
- **IDRiD:** v2 flags more referable eyes (sensitivity +8.4 points) at the same specificity.
- **Caveats:** this comparison was added after the reads, and it reports 12 intervals with no correction for multiple comparisons.

> **Caveat: v2 over-calls mild DR on healthy eyes from a new camera.** On IDRiD, only 70.2% of no-DR eyes are graded 0, against 87.5% for v1. v2 calls 44 of the 168 healthy eyes mild. Mild is below the referral line, so referable specificity is unchanged (96.9%). But a "1 · Mild" result on a healthy photo from another camera should not be read as a finding.

- **Under-grading on IDRiD remains.** 195 of v2's 256 IDRiD errors (76%) are below the true grade (v1: 82%). Severe recall falls to 22.6%.
- **IDRiD's official test folder:** on its 103 images, QWK is 0.662 (0.549-0.753) for v2 and 0.604 (0.474-0.716) for v1. On the 413 train-folder images it is 0.742 (0.689-0.791) for v2 and 0.763 (0.721-0.800) for v1.
- **The grade mix differs:** 62.6% of IDRiD images are referable, against 40.5% of APTOS test. Accuracy, sensitivity and specificity depend on that mix; per-class recall does not.
- **Full write-up:** [docs/results.md, Phase 7](https://github.com/tolaerdiona-commits/dr-grade/blob/main/docs/results.md#phase-7-v2-vs-v1-aptos-test-and-idrid).

**IDRiD data:** Porwal P, Pachade S, Kamble R, Kokare M, Deshmukh G, Sahasrabuddhe V, Meriaudeau F. *Indian Diabetic Retinopathy Image Dataset (IDRiD).* IEEE Dataport, 2018. [doi:10.21227/H25W98](https://doi.org/10.21227/H25W98). CC BY 4.0. The runs used the Hugging Face mirror [amin-nejad/idrid-disease-grading](https://huggingface.co/datasets/amin-nejad/idrid-disease-grading) at commit `6dc04fe`.

## Model

- **Architecture:** `efficientnet_b0` (timm), dropout 0.2, initialised from ImageNet weights `timm/efficientnet_b0.ra_in1k` (Apache-2.0). The head has 4 outputs (CORN, Shi et al. 2023): the conditional logits of P(grade > k | grade > k−1). Their running product gives P(grade > k).
- **Decoding:** grade = number of k with P(grade > k) > 0.5. The score shown in the demo is the expected grade, sum_k P(grade > k). The two can disagree when the model is unsure. For example, an expected grade of 1.73 with P(grade > 1) = 0.32 is graded 1.
- **Training:** CORN loss, AdamW (lr 5e-4, weight decay 1e-5), 1 warmup epoch + cosine decay, 15 epochs, batch 16, mixed precision, seed 44, one Kaggle GPU. No Ben Graham filter. Otherwise the same as v1, which used MSE loss and seed 42.
- **Selection:** a 2x2 grid on the APTOS **val** split, loss {MSE, CORN} × Ben Graham {off, on}, 3 seeds each. The selection rule was fixed before any run:
  - It takes the highest mean val QWK; recipes within 0.01 of it count as tied, and mean val grade-4 recall decides between them.
  - The two CORN recipes tied (0.913 and 0.910). Grade-4 recall chose Ben Graham off.
  - The checkpoint is that recipe's median-QWK seed, `corn_bgoff_s44`: epoch 8, val QWK 0.915.
- **Input preprocessing:** crop black borders (gray > 10), pad to square with black, resize to 512x512, scale to [0, 1], normalise with ImageNet mean/std.

## Files

- `model.safetensors`: weights (state dict; safetensors cannot run code when loaded)
- `config.json`: architecture, `loss: corn`, `decoding: fixed`, input size, normalisation, grade names, checkpoint metadata, headline test metrics
- `model.onnx`: the same weights for the browser demo (onnxruntime-web).
  - **Input:** `image` (1, 3, 512, 512), the preprocessed RGB photo as float in [0, 255], with normalisation built in.
  - **Outputs:** `score` (1,), the expected grade; `cam` (1, 512, 512) in [0, 1]; `cumprobs` (1, 4) = P(grade > k).
  - **Heatmap:** with global average pooling and a linear head, the Grad-CAM channel weights are sum_k (dS/dz_k) · W[k, c]. Here dS/dz is in closed form for the CORN expected grade, so the graph computes Grad-CAM without a backward pass.
  - **Parity:** on the three demo photos, ONNX matches the PyTorch checkpoint to 1e-5 (score) and 6e-5 (Grad-CAM).

## Usage

```python
# pip install "dr-grade @ git+https://github.com/tolaerdiona-commits/dr-grade"
from huggingface_hub import snapshot_download
from dr_grade.inference import Predictor
from dr_grade.preprocess import load_image

predictor = Predictor.from_pretrained(snapshot_download("erdionatola/dr-grade-efficientnet-b0"))
pred = predictor.predict(load_image("fundus.png"))  # RGB uint8, any size
print(pred.grade, pred.grade_name, pred.score)  # score = expected grade
# pred.overlay = Grad-CAM tint
```

**Without the package:**
1. Build `timm.create_model("efficientnet_b0", num_classes=4)` and load `model.safetensors`.
2. Preprocess as above.
3. Take `p = torch.cumprod(torch.sigmoid(logits), dim=1)`; the grade is `(p > 0.5).sum()`.

## Training data

[APTOS 2019 Blindness Detection](https://www.kaggle.com/competitions/aptos2019-blindness-detection) (Kaggle, Asia Pacific Tele-Ophthalmology Society): 3,662 labelled fundus photos from rural screening clinics in India, taken with several cameras and graded by one clinician. Split 70/15/15 (2,562 train / 550 val / 550 test), stratified by grade. Grade 0/1/2/3/4 = 49.3 / 10.1 / 27.3 / 5.3 / 8.1%.

The competition rules allow the data to be used for non-commercial purposes only (including academic research and education) and forbid redistributing it. This repo contains **no images and no labels**, only weights trained on them.

## Intended use

- Learning, teaching and portfolio demonstration of DR grading and Grad-CAM.
- Non-commercial research on the APTOS data distribution.

**Out of scope:**
- any clinical, screening or triage use, or any decision about a real patient;
- commercial use;
- images from other cameras, populations or modalities (smartphone photos, OCT, non-fundus images) without new validation.

The IDRiD results above show why: on photos from one new clinic and camera, referable sensitivity is 74% instead of 90%, and healthy eyes are often called mild.

## Limitations

- **Trained on a single dataset; does not transfer as-is.** On IDRiD (another clinic and camera in India), QWK drops from 0.892 to 0.726 and referable sensitivity from 90.1% to 74.3%.
  - The errors still lean towards under-grading, while healthy eyes are over-called as mild.
  - Possible causes, not tested: camera and image appearance, and differences in how graders draw the mild/moderate line.
  - A new site would need at least recalibration on its own data. Other populations, cameras and grading protocols (e.g. Messidor-2, EyePACS) are untested.
- **No patient ids.** Both eyes of one patient can land in different splits, so test scores are likely somewhat optimistic.
- **Weak on rare grades.** There are only 29 grade-3 and 44 grade-4 test images, so their recall CIs are wide.
  - v2 grades 52% of proliferative eyes as 4 (v1: 34%), but only 31% of severe eyes as 3 (v1: 48%).
  - 4 of the 44 proliferative test images are called mild, so they are not flagged as referable (v1: 2).
- **Label and image noise.** APTOS warns of noisy labels and poor-quality images. No image-quality check is done; the model always returns a grade, even for a non-fundus image.
- **Referable DR is a by-product.** Sensitivity and specificity come from the 5-class decoding, not from an operating point chosen for screening.
- **Grad-CAM is coarse and correlational.** It is a 16x16 map from the last block (`bn2`), targeting the expected grade. It shows which regions raise it, not why. It does not prove the model looks at lesions rather than artefacts.

## License

The weights are released under **CC BY-NC 4.0** (attribution, non-commercial). They are derived from APTOS 2019 data, which may be used for non-commercial purposes only. The code is MIT. The ImageNet initialisation `timm/efficientnet_b0.ra_in1k` is Apache-2.0.
