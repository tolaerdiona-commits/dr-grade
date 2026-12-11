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
            value: 0.872
          - type: accuracy
            value: 0.702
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
            value: 0.733
          - type: accuracy
            value: 0.516
---

# DR Grade: EfficientNet-B0 for diabetic retinopathy grading

> **Not for clinical use.** This is a portfolio project. It is not a medical device, has had no clinical validation or regulatory review, and must not be used to diagnose, screen or treat anyone.

Predicts the diabetic retinopathy (DR) grade of a colour fundus photo on the 0-4 scale (0 No DR, 1 Mild, 2 Moderate, 3 Severe, 4 Proliferative DR). The model outputs one continuous score; fixed thresholds round it to a grade.

- **Code (MIT):** https://github.com/tolaerdiona-commits/dr-grade
- **Demo (runs in the browser):** https://huggingface.co/spaces/erdionatola/dr-grade
- **Weights license:** CC BY-NC 4.0, non-commercial use only (see [License](#license))

## Results

Held-out test split: 550 images (15% of the APTOS 2019 `train.csv`, stratified by grade, seed 42). It was evaluated **once**, with thresholds fixed on validation beforehand. 95% CIs come from a percentile bootstrap (2,000 resamples).

| Metric | Test | 95% CI |
|---|---:|---:|
| Quadratic weighted kappa (QWK) | **0.872** | 0.842-0.895 |
| Referable DR (grade >= 2) sensitivity | **91.0%** | 87.1-94.6% |
| Referable DR (grade >= 2) specificity | 92.0% | 89.1-95.0% |
| Accuracy (5-class) | 70.2% | 66.4-74.0% |
| Within one grade | 96.5% | |

Recall by grade 0-4: 95.2 / 35.7 / 52.7 / 48.3 / 34.1%. Only 34% of grade-4 (proliferative) images are graded 4, but all except 2 are still flagged as referable. Full write-up: [docs/results.md](https://github.com/tolaerdiona-commits/dr-grade/blob/main/docs/results.md).

### External validation (IDRiD)

The same weights and thresholds on a dataset the model never saw: all 516 images of IDRiD disease grading, from one eye clinic in Nanded, India, taken on one camera (Kowa VX-10α, 50° field) and graded on the same 0-4 scale. Nothing was retrained or re-tuned. Same metrics and bootstrap as above.

| Metric | APTOS test (n = 550) | IDRiD (n = 516) |
|---|---:|---:|
| Quadratic weighted kappa (QWK) | **0.872** (0.842-0.895) | **0.733** (0.691-0.769) |
| Referable DR sensitivity | **91.0%** (87.1-94.6%) | **65.9%** (60.8-71.0%) |
| Referable DR specificity | 92.0% (89.1-95.0%) | 96.9% (94.3-99.0%) |
| Accuracy (5-class) | 70.2% (66.4-74.0%) | 51.6% (47.3-55.6%) |
| Within one grade | 96.5% | 86.6% |

- **The model under-grades IDRiD photos.** 206 of the 250 errors are below the true grade. For every grade from 1 up, the mean score falls below that grade's lower threshold (mean scores 0.30 / 0.53 / 1.42 / 2.28 / 2.65 for grades 0-4).
- **Most missed referrals are moderate DR.** 91 of the 110 missed referable images are moderate (grade 2) called mild or no DR. Specificity rises for the same reason: a model that scores low flags fewer images.
- **Recall by grade 0-4:** 87.5 / 32.0 / 36.9 / 40.9 / 17.7%, lower than on APTOS test for every grade.
- **The thresholds are not the cause:** the default thresholds give a lower QWK still (0.713). On IDRiD's official 103-image test folder alone, QWK is 0.604 (0.474-0.716).
- **The grade mix differs:** 62.6% of IDRiD images are referable, against 40.5% of APTOS test. Accuracy, sensitivity and specificity depend on that mix; per-class recall does not.

Data: Porwal P, Pachade S, Kamble R, Kokare M, Deshmukh G, Sahasrabuddhe V, Meriaudeau F. *Indian Diabetic Retinopathy Image Dataset (IDRiD).* IEEE Dataport, 2018. [doi:10.21227/H25W98](https://doi.org/10.21227/H25W98). CC BY 4.0. The run used the Hugging Face mirror [amin-nejad/idrid-disease-grading](https://huggingface.co/datasets/amin-nejad/idrid-disease-grading) at commit `6dc04fe` and these weights at commit `1d9c396`. Write-up: [docs/results.md, External validation](https://github.com/tolaerdiona-commits/dr-grade/blob/main/docs/results.md#external-validation-idrid).

## Model

- **Architecture:** `efficientnet_b0` (timm) with a 1-output regression head, dropout 0.2. Initialised from ImageNet weights `timm/efficientnet_b0.ra_in1k` (Apache-2.0).
- **Training:** MSE loss, AdamW (lr 5e-4, weight decay 1e-5), 1 warmup epoch + cosine decay, 15 epochs, batch 16, mixed precision, seed 42, one Kaggle GPU.
- **Checkpoint:** epoch 12, the best validation QWK (0.878 at default thresholds 0.5/1.5/2.5/3.5).
- **Thresholds:** 0.772 / 1.482 / 2.302 / 3.352, tuned on validation (val QWK 0.890, which is optimistic). They gave no gain on test: QWK 0.8716 vs 0.8723 with the defaults.
- **Input preprocessing:** crop black borders (gray > 10), pad to square with black, resize to 512x512, scale to [0, 1], normalise with ImageNet mean/std. No Ben Graham filter.

## Files

- `model.safetensors`: weights (state dict; safetensors cannot run code when loaded)
- `config.json`: architecture, input size, normalisation, thresholds, grade names, checkpoint metadata, headline test metrics
- `model.onnx`: the same weights for the browser demo (onnxruntime-web). Input `image` (1, 3, 512, 512): the preprocessed RGB photo as float in [0, 255], with normalisation built in. Outputs `score` (1,) and `cam` (1, 512, 512) in [0, 1]. With global average pooling and a linear head, Grad-CAM equals the forward-only CAM, so the graph computes the heatmap without a backward pass (matches the PyTorch Grad-CAM to 1e-5).

## Usage

```python
# pip install "dr-grade @ git+https://github.com/tolaerdiona-commits/dr-grade"
from huggingface_hub import snapshot_download
from dr_grade.inference import Predictor
from dr_grade.preprocess import load_image

predictor = Predictor.from_pretrained(snapshot_download("erdionatola/dr-grade-efficientnet-b0"))
pred = predictor.predict(load_image("fundus.png"))  # RGB uint8, any size
print(pred.grade, pred.grade_name, pred.score)  # pred.overlay = Grad-CAM tint
```

Without the package: build `timm.create_model("efficientnet_b0", num_classes=1)`, load `model.safetensors`, preprocess as above and use `numpy.digitize(score, thresholds)` to get the grade.

## Training data

[APTOS 2019 Blindness Detection](https://www.kaggle.com/competitions/aptos2019-blindness-detection) (Kaggle, Asia Pacific Tele-Ophthalmology Society): 3,662 labelled fundus photos from rural screening clinics in India, taken with several cameras and graded by one clinician. Split 70/15/15 (2,562 train / 550 val / 550 test), stratified by grade. Grade 0/1/2/3/4 = 49.3 / 10.1 / 27.3 / 5.3 / 8.1%.

The competition rules allow the data to be used for non-commercial purposes only (including academic research and education) and forbid redistributing it. This repo contains **no images and no labels**, only weights trained on them.

## Intended use

- Learning, teaching and portfolio demonstration of DR grading and Grad-CAM.
- Non-commercial research on the APTOS data distribution.

**Out of scope:** any clinical, screening or triage use; any decision about a real patient; commercial use; images from other cameras, populations or modalities (smartphone photos, OCT, non-fundus images) without new validation. The IDRiD results above show why: on photos from one new clinic and camera, sensitivity fell from 91% to 66%.

## Limitations

- **Trained on a single dataset; does not transfer as-is.** On IDRiD (another clinic and camera in India), QWK drops from 0.872 to 0.733 and referable sensitivity from 91.0% to 65.9%, with systematic under-grading. Possible causes, not tested: camera and image appearance, and differences in how graders draw the mild/moderate line. A new site would need at least recalibration on its own data. Other populations, cameras and grading protocols (e.g. Messidor-2, EyePACS) are untested.
- **No patient ids.** Both eyes of one patient can land in different splits, so test scores are likely somewhat optimistic.
- **Weak on rare grades.** Only 29 grade-3 and 44 grade-4 test images, so their recall CIs are wide. Grade 4 is often under-called as grade 3, a typical pull towards the middle for an MSE regression head.
- **Label and image noise.** APTOS warns of noisy labels and poor-quality images. No image-quality check is done; the model always returns a grade, even for a non-fundus image.
- **Referable DR is a by-product.** Sensitivity and specificity come from thresholds tuned for QWK, not from an operating point chosen for screening.
- **Grad-CAM is coarse and correlational.** It is a 16x16 map from the last block (`bn2`), targeting the regression score. It shows which regions raise the score, not why, and does not prove the model looks at lesions rather than artefacts.

## License

The weights are released under **CC BY-NC 4.0** (attribution, non-commercial). They are derived from APTOS 2019 data, which may be used for non-commercial purposes only. The code is MIT. The ImageNet initialisation `timm/efficientnet_b0.ra_in1k` is Apache-2.0.
