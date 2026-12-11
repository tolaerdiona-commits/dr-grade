# Data card: APTOS 2019 Blindness Detection

## Source

- **Dataset:** APTOS 2019 Blindness Detection, a Kaggle competition (featured, 2019).
- **Page:** https://www.kaggle.com/competitions/aptos2019-blindness-detection
- **Data page:** https://www.kaggle.com/competitions/aptos2019-blindness-detection/data
- **Rules:** https://www.kaggle.com/competitions/aptos2019-blindness-detection/rules
- **Sponsor:** Aravind Eye Hospital & PG Institute of Ophthalmology (Madurai, India), in support of the 4th Asia Pacific Tele-Ophthalmology Society (APTOS) Symposium.
- **Collection** (from the data page): fundus photographs from rural screening in India, "gathered from multiple clinics using a variety of cameras over an extended period of time". The page warns of noise in both images and labels: artefacts, blur, under- and over-exposure.
- **Labels:** one clinician grade per image, on the international DR severity scale.

| Grade | Meaning |
|---|---|
| 0 | No DR |
| 1 | Mild |
| 2 | Moderate |
| 3 | Severe |
| 4 | Proliferative DR |

## License and terms of use

There is no open data license. Use is governed by the competition rules (section 7, "Competition Data"):

> *Competition Use and Non-Commercial & Academic Research*: You may access and use the Competition Data for non-commercial purposes only, including for participating in the Competition and on Kaggle.com forums, and for academic research and education.

> You agree not to transmit, duplicate, publish, redistribute or otherwise provide or make available the Competition Data to any party not participating in the Competition.

What this means for this repo:
- No images and no per-image labels are committed. You download the data yourself after accepting the rules on Kaggle.
- `data/splits.csv` holds only `id_code` and `split`. Labels are joined at load time from your local `train.csv`.
- This doc reports only aggregate class counts.
- The MIT license covers the code only, not the data. The model trained on this data (Phase 5) is a non-commercial educational demo.

## Contents

| File | What | Used here |
|---|---|---|
| `train.csv` | `id_code`, `diagnosis` (0-4) | yes: labels for all three splits |
| `train_images/` | PNG fundus photos, one per `train.csv` row | yes |
| `test.csv`, `test_images/` | 1,928 public test images, **no labels** | no |
| `sample_submission.csv` | Kaggle submission format | no |

Kaggle's test set has no public labels, so our own test split is carved out of `train.csv`.

Image sizes vary widely (e.g. 3216x2136, 2416x1736, 1050x1050). Some photos show the full fundus circle and others are cut off at the top and bottom.

## Class counts (train.csv)

3,662 images, one label each, no missing values, no duplicate ids.

| Grade | Images | Share |
|---|---:|---:|
| 0 No DR | 1,805 | 49.3% |
| 1 Mild | 370 | 10.1% |
| 2 Moderate | 999 | 27.3% |
| 3 Severe | 193 | 5.3% |
| 4 Proliferative DR | 295 | 8.1% |

**Class imbalance.** Half the images are grade 0, and the rarest class (3, Severe) is 9x smaller than grade 0. Referable DR (grade >= 2) is 1,487 images (40.6%). What follows from this:
- Accuracy is misleading (always predicting 0 scores 49%). The headline metric is quadratic weighted kappa (QWK), which also penalises far-off grades more.
- The regression head with tuned thresholds (Phase 3) uses the order of the grades, so the rare classes borrow strength from their neighbours.
- Per-class recall and the confusion matrix (Phase 4) show whether grades 1 and 3 are being absorbed into 0 and 2.

## Split

Seeded (`seed=42`), stratified by grade, 70/15/15. Made by `scripts/make_splits.py` with `dr_grade.data.make_splits` (two-stage `train_test_split`) and saved to `data/splits.csv`.

| Grade | train | val | test | total |
|---|---:|---:|---:|---:|
| 0 | 1,263 | 271 | 271 | 1,805 |
| 1 | 258 | 56 | 56 | 370 |
| 2 | 699 | 150 | 150 | 999 |
| 3 | 135 | 29 | 29 | 193 |
| 4 | 207 | 44 | 44 | 295 |
| **all** | **2,562** | **550** | **550** | **3,662** |

- The split is frozen: `make_splits.py` refuses to overwrite `data/splits.csv` without `--force`.
- The test split is held out until Phase 4: `dr_grade.data.load_split("test")` raises unless called with `allow_test=True`.
- Known limitation: APTOS has no patient ids, so both eyes of one patient (or repeat photos) can land in different splits. Scores may be slightly optimistic as a result.

## Preprocessing (`dr_grade.preprocess`)

1. **Crop black borders:** bounding box of pixels with grey value > 10.
2. **Pad to square** with black, centred, so the aspect ratio is kept (cut-off photos are not stretched).
3. **Resize to 512x512:** area interpolation to shrink, cubic to enlarge.
4. **Ben Graham normalisation (optional):** `4 * (img - local_mean) + 128`, with a Gaussian local mean (sigma = side / 60). The local mean is computed over fundus pixels only (normalised convolution), and the background is set to 128. The plain version subtracts a blur that includes the black background, which leaves bright bands at the rim and at cut-off edges.
5. **Augmentations (train only):** random horizontal and vertical flip, a rotation of any angle (fundus photos have no canonical orientation), brightness ±20 and contrast ±20%. Seeded through a `numpy.random.Generator`.

## How to reproduce

```bash
# 1. Accept the rules on the competition page, then create an API token at
#    https://www.kaggle.com/settings/api and put it in .env as KAGGLE_API_TOKEN=...
uv sync --group data
uv run python scripts/download_data.py            # train.csv only (enough for the split)
uv run python scripts/download_data.py --images   # all images (train + test), several GB
uv run python scripts/make_splits.py              # refuses to overwrite the committed split
```

Training (Phase 3) runs in a Kaggle notebook with the competition data attached, so the images don't need to be on a local machine.

# External test set: IDRiD disease grading (Phase 6)

Used only to evaluate the finished v1 model: nothing is trained or tuned on it. Results: [results.md](results.md#external-validation-idrid).

- **Dataset:** Indian Diabetic Retinopathy Image Dataset (IDRiD), disease-grading part, 516 images.
- **Original:** Porwal P, Pachade S, Kamble R, Kokare M, Deshmukh G, Sahasrabuddhe V, Meriaudeau F. *Indian Diabetic Retinopathy Image Dataset (IDRiD).* IEEE Dataport, 2018. [doi:10.21227/H25W98](https://doi.org/10.21227/H25W98). Data descriptor: *Data* 2018, 3(3):25, [doi:10.3390/data3030025](https://doi.org/10.3390/data3030025).
- **License:** CC BY 4.0 (attribution required; republishing is allowed, unlike APTOS).
- **Copy used:** Hugging Face mirror [amin-nejad/idrid-disease-grading](https://huggingface.co/datasets/amin-nejad/idrid-disease-grading), pinned to commit `6dc04fe` (the IEEE Dataport download needs a login). It holds the original JPEGs in two parquet files (train 413, test 103) with one `label` (0-4) per image.
- **Collection** (from the data descriptor): an eye clinic in Nanded, Maharashtra, India, 2009-2017; Kowa VX-10α camera, 50° field of view, dilated pupils; 4288×2848 JPEG. Graded by medical experts on the international clinical DR scale, the same 0-4 scale as APTOS. The data descriptor does not say how many experts graded each image. The macular-edema risk grade (0-2) is not in the mirror and not used.
- **In this repo:** no images or per-image labels. `scripts/evaluate_idrid.py` downloads the mirror into `data/external/idrid/` (gitignored). Ids are `<split>_<file stem>`, because the train and test folders reuse file names.

| Grade | train | test | total | share |
|---|---:|---:|---:|---:|
| 0 No DR | 134 | 34 | 168 | 32.6% |
| 1 Mild | 20 | 5 | 25 | 4.8% |
| 2 Moderate | 136 | 32 | 168 | 32.6% |
| 3 Severe | 74 | 19 | 93 | 18.0% |
| 4 Proliferative DR | 49 | 13 | 62 | 12.0% |
| **all** | **413** | **103** | **516** | |

Referable DR (grade >= 2) is 323 images (62.6%), against 40.6% in APTOS. The counts match the official split.
